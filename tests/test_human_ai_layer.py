"""Unit and integration tests for human-ai-layer (stdlib unittest only)."""

from __future__ import annotations

from collections.abc import Callable
import json
from pathlib import Path
import sys
import tempfile
import time
import unittest
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from human_ai_layer.ambient.filesystem import FilesystemWatchAdapter
from human_ai_layer.ambient.system import SystemTelemetryAdapter
from human_ai_layer.config import AppConfig
from human_ai_layer.daemon import HalDaemon
from human_ai_layer.kernel import (
    AttentionScheduler,
    CognitiveKernel,
    CommonGroundCompactor,
    IntentCodec,
)
from human_ai_layer.models.base import ModelCapabilities, ModelDriver, ModelError
from human_ai_layer.models.mock import MockModelDriver
from human_ai_layer.models.ollama import OllamaDriver
from human_ai_layer.models.router import ModelRouter
from human_ai_layer.privacy import is_blocked_window, redact_text, sanitize_event
from human_ai_layer.protocol import (
    AgencyLevel,
    AmbientEvent,
    DeliveryChannel,
    IntentSignal,
    ModelRequest,
    ModelResponse,
    PrivacyTier,
)
from human_ai_layer.store import CommonGroundStore


class _FakeCloudDriver(ModelDriver):
    def __init__(self, name: str = "cloud_fake") -> None:
        self.name = name
        self.called = False

    def capabilities(self) -> ModelCapabilities:
        return ModelCapabilities(name=self.name, default_model="cloud-v1", is_local=False)

    def is_available(self) -> bool:
        return True

    def generate(self, request: ModelRequest) -> ModelResponse:
        self.called = True
        return ModelResponse(
            text="Cloud reply.",
            driver=self.name,
            model="cloud-v1",
            latency_ms=10.0,
            is_local=False,
            confidence=0.88,
        )


class _OfflineOllamaDriver(OllamaDriver):
    def is_available(self) -> bool:
        return False

    def generate(self, request: ModelRequest) -> ModelResponse:
        raise ModelError("Ollama offline")


class _CountingMockDriver(MockModelDriver):
    def __init__(self, reply_text: str = "Mock response ready.", confidence: float = 0.78) -> None:
        super().__init__(reply_text=reply_text, confidence=confidence)
        self.calls = 0

    def generate(self, request: ModelRequest) -> ModelResponse:
        self.calls += 1
        return super().generate(request)


class _EchoLocalDriver(ModelDriver):
    def __init__(self) -> None:
        self.last_request: ModelRequest | None = None

    def capabilities(self) -> ModelCapabilities:
        return ModelCapabilities(name="echo_local", default_model="echo-v1", is_local=True)

    def is_available(self) -> bool:
        return True

    def generate(self, request: ModelRequest) -> ModelResponse:
        self.last_request = request
        return ModelResponse(
            text=request.prompt,
            driver="echo_local",
            model="echo-v1",
            latency_ms=0.5,
            is_local=True,
            confidence=0.85,
        )


class _StopDuringGenerateDriver(ModelDriver):
    def __init__(self, on_generate: Callable[[], None]) -> None:
        self._on_generate = on_generate

    def capabilities(self) -> ModelCapabilities:
        return ModelCapabilities(name="stop_hook", default_model="hook-v1", is_local=True)

    def is_available(self) -> bool:
        return True

    def generate(self, request: ModelRequest) -> ModelResponse:
        self._on_generate()
        return ModelResponse(
            text="Late post-stop summary.",
            driver="stop_hook",
            model="hook-v1",
            latency_ms=0.5,
            is_local=True,
            confidence=0.80,
        )


class _RemoteOllamaDriver(OllamaDriver):
    def __init__(self, host: str = "https://ollama.example.com") -> None:
        super().__init__(host=host)
        self.called = False

    def is_available(self) -> bool:
        return True

    def generate(self, request: ModelRequest) -> ModelResponse:
        self.called = True
        return super().generate(request)


class TestPrivacyAndRedaction(unittest.TestCase):
    def test_redacts_secrets_and_tokens(self) -> None:
        raw = "key=AIzaSy1234567890abcdefghijklmno password=hunter2 Bearer abc.def.ghi"
        out = redact_text(raw)
        self.assertNotIn("AIzaSy", out)
        self.assertNotIn("hunter2", out)
        self.assertNotIn("abc.def.ghi", out)
        self.assertIn("[REDACTED", out)

    def test_blocks_private_windows(self) -> None:
        self.assertTrue(is_blocked_window("1Password - Vault"))
        self.assertTrue(is_blocked_window("New Tab - Google Chrome (Incognito)"))
        self.assertFalse(is_blocked_window("human-ai-layer - Visual Studio Code"))

    def test_sanitize_event_drops_blocked_window(self) -> None:
        ev = AmbientEvent(source="win", kind="window", summary="Bitwarden Vault")
        self.assertIsNone(sanitize_event(ev))


class TestModelRouter(unittest.TestCase):
    def test_local_only_never_hits_cloud(self) -> None:
        cloud = _FakeCloudDriver()
        router = ModelRouter(drivers=[cloud], order=("cloud_fake",))
        with self.assertRaises(ModelError):
            router.generate(ModelRequest(prompt="secret", privacy=PrivacyTier.LOCAL_ONLY))
        self.assertFalse(cloud.called)

    def test_routes_to_preferred_driver_and_falls_back(self) -> None:
        mock = MockModelDriver(reply_text="Local fallback.")
        cloud = _FakeCloudDriver()
        router = ModelRouter(drivers=[mock, cloud], order=("mock", "cloud_fake"))
        resp = router.generate(
            ModelRequest(prompt="hello", preferred_driver="cloud_fake", privacy=PrivacyTier.CLOUD_REDACTED)
        )
        self.assertEqual(resp.driver, "cloud_fake")
        self.assertTrue(cloud.called)


class TestKernelAndAttention(unittest.TestCase):
    def test_attention_scheduler_channels(self) -> None:
        sched = AttentionScheduler()
        self.assertEqual(sched.select_channel(0.92, 0.95, 100)[0], DeliveryChannel.INTERRUPT)
        self.assertEqual(sched.select_channel(0.50, 0.90, 500)[0], DeliveryChannel.QUEUE)
        self.assertEqual(sched.select_channel(0.55, 0.40, 20_000)[0], DeliveryChannel.INLINE)
        self.assertEqual(sched.select_channel(0.25, 0.30, 5_000)[0], DeliveryChannel.AMBIENT)
        self.assertEqual(sched.select_channel(0.05, 0.30, 5_000)[0], DeliveryChannel.SILENT)

    def test_kernel_expands_common_ground_and_respects_agency_ceiling(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = CommonGroundStore(Path(tmp) / "cg.db")
            mock = MockModelDriver(reply_text="First sentence. Second sentence adds detail.", confidence=0.92)
            router = ModelRouter(drivers=[mock], order=("mock",))
            kernel = CognitiveKernel(router=router, store=store)

            kernel.ingest(
                AmbientEvent(
                    source="windows_desktop",
                    kind="window",
                    summary="Editor - kernel.py",
                    payload={"title": "Editor - kernel.py", "pid": 4242},
                )
            )
            delta = kernel.handle_intent(
                IntentSignal(
                    prompt="What am I editing?",
                    surface="cli",
                    urgency=0.80,
                    agency_ceiling=AgencyLevel.PROPOSE,
                )
            )
            self.assertEqual(delta.agency_level, AgencyLevel.PROPOSE)
            self.assertIsNotNone(mock.last_request)
            assert mock.last_request is not None
            self.assertIn("Editor - kernel.py", mock.last_request.prompt)
            self.assertIsNotNone(store.load_snapshot())


class TestAmbientAdapters(unittest.TestCase):
    def test_system_and_filesystem_adapters(self) -> None:
        sys_adapter = SystemTelemetryAdapter(interval_s=60.0)
        events = sys_adapter.poll()
        self.assertEqual(len(events), 1)
        self.assertEqual(events[0].kind, "host")
        self.assertEqual(sys_adapter.poll(), [])

        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            f = d / "notes.txt"
            f.write_text("v1", encoding="utf-8")
            watcher = FilesystemWatchAdapter(watch_dirs=(d,))
            self.assertEqual(watcher.poll(), [])  # baseline scan
            f.write_text("v2", encoding="utf-8")
            # bump mtime deterministically
            import os

            stat = f.stat()
            os.utime(f, (stat.st_atime, stat.st_mtime + 2.0))
            changed = watcher.poll()
            self.assertEqual(len(changed), 1)
            self.assertEqual(changed[0].kind, "file_change")


class TestDaemonHTTP(unittest.TestCase):
    def test_end_to_end_http_api(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cfg = AppConfig(host="127.0.0.1", port=0, poll_seconds=5.0, data_dir=Path(tmp))
            mock = MockModelDriver(reply_text="Kernel online.")
            router = ModelRouter(drivers=[mock], order=("mock",))
            daemon = HalDaemon(config=cfg, router=router)
            host, port = daemon.start_background()
            try:
                base = f"http://{host}:{port}"
                with urllib.request.urlopen(f"{base}/health", timeout=3.0) as resp:
                    health = json.loads(resp.read().decode("utf-8"))
                    self.assertEqual(health["status"], "ok")

                req = urllib.request.Request(
                    f"{base}/event",
                    data=json.dumps(
                        {"source": "browser", "kind": "window", "summary": "Docs Tab"}
                    ).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=3.0) as resp:
                    ev_resp = json.loads(resp.read().decode("utf-8"))
                    self.assertTrue(ev_resp["accepted"])

                req2 = urllib.request.Request(
                    f"{base}/intent",
                    data=json.dumps({"prompt": "Summarize focus", "urgency": 0.6}).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(req2, timeout=3.0) as resp:
                    intent_resp = json.loads(resp.read().decode("utf-8"))
                    self.assertEqual(intent_resp["driver"], "mock")
                    self.assertEqual(intent_resp["summary"], "Kernel online.")
            finally:
                daemon.stop()


class TestCommonGroundCompactor(unittest.TestCase):
    def test_compactor_condenses_ring_locally_and_updates_get_state(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cfg = AppConfig(
                host="127.0.0.1",
                port=0,
                poll_seconds=10.0,
                compact_seconds=0.05,
                data_dir=Path(tmp),
            )
            cloud = _FakeCloudDriver()
            mock = MockModelDriver(reply_text="Editing kernel.py on AC power.")
            router = ModelRouter(drivers=[cloud, mock], order=("cloud_fake", "mock"))
            daemon = HalDaemon(config=cfg, router=router)
            host, port = daemon.start_background()
            try:
                base = f"http://{host}:{port}"
                for payload in (
                    {
                        "source": "windows_desktop",
                        "kind": "window",
                        "summary": "Editor - kernel.py",
                        "payload": {"title": "Editor - kernel.py", "pid": 4242},
                    },
                    {
                        "source": "filesystem",
                        "kind": "file_change",
                        "summary": "modified kernel.py",
                        "payload": {"path": "src/human_ai_layer/kernel.py"},
                    },
                ):
                    req = urllib.request.Request(
                        f"{base}/event",
                        data=json.dumps(payload).encode("utf-8"),
                        headers={"Content-Type": "application/json"},
                        method="POST",
                    )
                    with urllib.request.urlopen(req, timeout=3.0) as resp:
                        self.assertEqual(resp.status, 201)

                state: dict[str, object] = {}
                persisted: dict[str, object] | None = None
                deadline = time.monotonic() + 5.0
                while time.monotonic() < deadline:
                    with urllib.request.urlopen(f"{base}/state", timeout=3.0) as resp:
                        state = json.loads(resp.read().decode("utf-8"))
                    persisted = daemon.store.load_snapshot()
                    has_event = (
                        mock.last_request is not None
                        and "Editor - kernel.py" in mock.last_request.prompt
                    )
                    if (
                        state.get("rolling_summary")
                        and has_event
                        and persisted is not None
                        and persisted.get("rolling_summary")
                    ):
                        break
                    time.sleep(0.03)

                self.assertEqual(state.get("rolling_summary"), "Editing kernel.py on AC power.")
                self.assertFalse(cloud.called)
                self.assertIsNotNone(mock.last_request)
                assert mock.last_request is not None
                self.assertEqual(mock.last_request.privacy, PrivacyTier.LOCAL_ONLY)
                self.assertIn("Editor - kernel.py", mock.last_request.prompt)
                persisted = daemon.store.load_snapshot()
                self.assertIsNotNone(persisted)
                assert persisted is not None
                self.assertEqual(persisted.get("rolling_summary"), "Editing kernel.py on AC power.")
            finally:
                daemon.stop()

    def test_compactor_never_invokes_cloud_when_ollama_offline(self) -> None:
        offline_ollama = _OfflineOllamaDriver()
        cloud = _FakeCloudDriver()
        router = ModelRouter(drivers=[offline_ollama, cloud], order=("ollama", "cloud_fake"))
        kernel = CognitiveKernel(router=router)
        kernel.ingest(
            AmbientEvent(
                source="windows_desktop",
                kind="window",
                summary="Terminal - pytest",
                payload={"title": "Terminal - pytest"},
            )
        )
        kernel.ingest(
            AmbientEvent(
                source="windows_desktop",
                kind="clipboard",
                summary="clipboard updated (abc12345)",
                payload={"sha256": "abc12345", "preview": "secret_clip_text"},
                privacy=PrivacyTier.LOCAL_ONLY,
            )
        )
        compactor = CommonGroundCompactor(kernel=kernel, router=router)
        self.assertIsNone(compactor.compact_once())
        self.assertFalse(cloud.called)
        self.assertEqual(kernel.snapshot().rolling_summary, "")

    def test_compactor_excludes_clipboard_previews_and_blocks_direct_cloud_driver(self) -> None:
        mock = MockModelDriver(reply_text="Running unittest in Terminal.")
        router = ModelRouter(drivers=[mock], order=("mock",))
        kernel = CognitiveKernel(router=router)
        kernel.ingest(
            AmbientEvent(
                source="windows_desktop",
                kind="clipboard",
                summary="clipboard updated (deadbeef)",
                payload={"sha256": "deadbeef", "preview": "private_clipboard_snippet"},
                privacy=PrivacyTier.LOCAL_ONLY,
            )
        )
        kernel.ingest(
            AmbientEvent(
                source="windows_desktop",
                kind="window",
                summary="Terminal - unittest",
            )
        )
        compactor = CommonGroundCompactor(kernel=kernel, router=router)
        self.assertEqual(compactor.compact_once(), "Running unittest in Terminal.")
        self.assertIsNotNone(mock.last_request)
        assert mock.last_request is not None
        self.assertNotIn("private_clipboard_snippet", mock.last_request.prompt)

        encoded = IntentCodec().encode(
            IntentSignal(prompt="Next step?", privacy=PrivacyTier.CLOUD_REDACTED),
            kernel.snapshot(),
        )
        self.assertIn("rolling_summary=Running unittest in Terminal.", encoded.prompt)
        self.assertNotIn("private_clipboard_snippet", encoded.prompt)

        cloud = _FakeCloudDriver()
        direct = CommonGroundCompactor(kernel=kernel, driver=cloud)
        self.assertIsNone(direct.compact_once(force=True))
        self.assertFalse(cloud.called)

    def test_compactor_skips_unchanged_ring_and_rolls_forward_on_new_event(self) -> None:
        mock = _CountingMockDriver(reply_text="Working on issue 2.")
        router = ModelRouter(drivers=[mock], order=("mock",))
        kernel = CognitiveKernel(router=router)
        compactor = CommonGroundCompactor(kernel=kernel, router=router)

        kernel.ingest(AmbientEvent(source="cli", kind="window", summary="Editor - main"))
        self.assertEqual(compactor.compact_once(), "Working on issue 2.")
        self.assertEqual(mock.calls, 1)

        self.assertEqual(compactor.compact_once(), "Working on issue 2.")
        self.assertEqual(mock.calls, 1)

        mock.reply_text = "Tests updated."
        kernel.ingest(AmbientEvent(source="cli", kind="file_change", summary="edited tests"))
        self.assertEqual(compactor.compact_once(), "Tests updated.")
        self.assertEqual(mock.calls, 2)
        assert mock.last_request is not None
        self.assertIn("Prior summary:", mock.last_request.prompt)

    def test_non_clipboard_local_only_events_never_launder_into_cloud_prompt(self) -> None:
        echo = _EchoLocalDriver()
        router = ModelRouter(drivers=[echo], order=("echo_local",))
        kernel = CognitiveKernel(router=router)
        kernel.ingest(
            AmbientEvent(
                source="vault",
                kind="note",
                summary="Project Phoenix private acquisition",
                privacy=PrivacyTier.LOCAL_ONLY,
            )
        )
        kernel.ingest(
            AmbientEvent(
                source="ide",
                kind="window",
                summary="Editor - protocol.py",
                privacy=PrivacyTier.CLOUD_REDACTED,
            )
        )
        compactor = CommonGroundCompactor(kernel=kernel, router=router)
        summary = compactor.compact_once()
        self.assertIsNotNone(summary)
        assert echo.last_request is not None
        self.assertNotIn("Project Phoenix private acquisition", echo.last_request.prompt)
        self.assertNotIn("Project Phoenix private acquisition", kernel.snapshot().rolling_summary)

        encoded = IntentCodec().encode(
            IntentSignal(prompt="Next?", privacy=PrivacyTier.CLOUD_REDACTED),
            kernel.snapshot(),
        )
        self.assertIn("Editor - protocol.py", encoded.prompt)
        self.assertNotIn("Project Phoenix private acquisition", encoded.prompt)

    def test_compactor_never_persists_local_only_events_or_clipboard_preview_to_sqlite(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = CommonGroundStore(Path(tmp) / "cg.db")
            mock = MockModelDriver(reply_text="Working on store.py.")
            router = ModelRouter(drivers=[mock], order=("mock",))
            kernel = CognitiveKernel(router=router, store=store)
            kernel.ingest(
                AmbientEvent(
                    source="windows_desktop",
                    kind="clipboard",
                    summary="clipboard updated (feedface)",
                    payload={"sha256": "feedface", "preview": "secret_clip_ram_only"},
                    privacy=PrivacyTier.LOCAL_ONLY,
                )
            )
            kernel.ingest(
                AmbientEvent(
                    source="vault",
                    kind="note",
                    summary="local_vault_note",
                    privacy=PrivacyTier.LOCAL_ONLY,
                )
            )
            kernel.ingest(
                AmbientEvent(
                    source="ide",
                    kind="window",
                    summary="Editor - store.py",
                    privacy=PrivacyTier.CLOUD_REDACTED,
                )
            )
            compactor = CommonGroundCompactor(kernel=kernel, router=router)
            self.assertEqual(compactor.compact_once(), "Working on store.py.")

            persisted = store.load_snapshot()
            self.assertIsNotNone(persisted)
            assert persisted is not None
            self.assertEqual(persisted.get("rolling_summary"), "Working on store.py.")
            self.assertEqual(persisted.get("clipboard_preview"), "")
            for ev in persisted.get("recent_events", []):
                self.assertNotEqual(ev.get("privacy"), PrivacyTier.LOCAL_ONLY.value)
                self.assertNotIn("local_vault_note", str(ev))
                self.assertNotIn("secret_clip_ram_only", str(ev))
            for ev in store.recent_events():
                self.assertNotEqual(ev.get("privacy"), PrivacyTier.LOCAL_ONLY.value)

    def test_compactor_aborts_post_stop_in_flight_compaction(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = CommonGroundStore(Path(tmp) / "cg.db")
            holder: dict[str, CommonGroundCompactor] = {}
            driver = _StopDuringGenerateDriver(lambda: holder["c"]._stop.set())
            router = ModelRouter(drivers=[driver], order=("stop_hook",))
            kernel = CognitiveKernel(router=router, store=store)
            compactor = CommonGroundCompactor(kernel=kernel, router=router)
            holder["c"] = compactor

            kernel.ingest(AmbientEvent(source="ide", kind="window", summary="Editor - main.py"))
            self.assertIsNone(compactor.compact_once())
            self.assertEqual(kernel.snapshot().rolling_summary, "")
            persisted = store.load_snapshot()
            self.assertIsNotNone(persisted)
            assert persisted is not None
            self.assertEqual(persisted.get("rolling_summary"), "")

    def test_remote_ollama_host_is_marked_non_local_and_blocked_by_compactor(self) -> None:
        remote_ollama = _RemoteOllamaDriver(host="https://ollama.example.com")
        self.assertFalse(remote_ollama.capabilities().is_local)
        router = ModelRouter(drivers=[remote_ollama], order=("ollama",))
        kernel = CognitiveKernel(router=router)
        kernel.ingest(AmbientEvent(source="ide", kind="window", summary="Editor - app.py"))
        compactor = CommonGroundCompactor(kernel=kernel, router=router)
        self.assertIsNone(compactor.compact_once())
        self.assertFalse(remote_ollama.called)


if __name__ == "__main__":
    unittest.main()
