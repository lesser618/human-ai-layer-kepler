"""Core Human-AI abstraction kernel: CommonGround, IntentCodec, AttentionScheduler, AgencyGate."""

from __future__ import annotations

import logging
import threading
import time
from typing import Any

from .models.base import ModelDriver, ModelError
from .models.router import ModelRouter
from .privacy import VolatileRingBuffer, redact_text, sanitize_event
from .protocol import (
    AgencyLevel,
    AmbientEvent,
    CognitiveDelta,
    CommonGroundSnapshot,
    DeliveryChannel,
    IntentSignal,
    ModelRequest,
    ModelResponse,
    PrivacyTier,
)
from .store import CommonGroundStore

_LOG = logging.getLogger(__name__)

_AGENCY_ORDER: tuple[AgencyLevel, ...] = (
    AgencyLevel.INFORM,
    AgencyLevel.PROPOSE,
    AgencyLevel.ACT_WITH_ROLLBACK,
    AgencyLevel.AUTONOMOUS,
)


def _clamp_agency(desired: AgencyLevel, ceiling: AgencyLevel) -> AgencyLevel:
    return (
        desired
        if _AGENCY_ORDER.index(desired) <= _AGENCY_ORDER.index(ceiling)
        else ceiling
    )


class AttentionScheduler:
    """Decides when and how to surface AI output based on human cognitive load & urgency."""

    def select_channel(
        self, urgency: float, cognitive_load: float, idle_ms: int
    ) -> tuple[DeliveryChannel, str]:
        if urgency >= 0.85:
            return DeliveryChannel.INTERRUPT, "high urgency bypasses load gating"
        if cognitive_load >= 0.80 and idle_ms < 15_000 and urgency < 0.70:
            return DeliveryChannel.QUEUE, "active high load; deferred to queue"
        if urgency >= 0.45:
            return DeliveryChannel.INLINE, "balanced urgency and cognitive headroom"
        if urgency >= 0.20:
            return DeliveryChannel.AMBIENT, "low urgency routed to ambient surface"
        return DeliveryChannel.SILENT, "below interruption threshold"


class IntentCodec:
    """Translates bidirectionally between sparse human intent and verbose model output."""

    SYSTEM_PREAMBLE = (
        "You are operating behind a Human-AI abstraction layer. "
        "Be concise, calibrated, and directly actionable. "
        "Use the provided ambient CommonGround only where relevant."
    )

    def encode(self, signal: IntentSignal, snapshot: CommonGroundSnapshot) -> ModelRequest:
        include_local = signal.privacy == PrivacyTier.LOCAL_ONLY
        context_block = snapshot.to_context_block(
            max_events=8,
            include_local_only=include_local,
        )
        expanded = (
            f"### Ambient CommonGround\n{context_block}\n\n"
            f"### Human Intent ({signal.surface})\n{signal.prompt.strip()}"
        )
        return ModelRequest(
            prompt=expanded,
            system=self.SYSTEM_PREAMBLE,
            privacy=signal.privacy,
            preferred_driver=signal.preferred_model,
            metadata={"surface": signal.surface, "urgency": signal.urgency},
        )

    def decode_summary(self, text: str, max_chars: int = 240) -> str:
        """Compress verbose model output to its minimum viable cognitive delta."""
        cleaned = " ".join(text.strip().split())
        if len(cleaned) <= max_chars:
            return cleaned
        # Prefer first complete sentence boundary inside the budget
        cutoff = cleaned[:max_chars]
        for sep in (". ", "! ", "? "):
            idx = cutoff.rfind(sep)
            if idx >= 40:
                return cutoff[: idx + 1]
        return cutoff.rstrip() + "..."


class AgencyGate:
    """Enforces clean, domain-agnostic delegation ceilings."""

    def resolve(
        self, response: ModelResponse, signal: IntentSignal
    ) -> AgencyLevel:
        if response.confidence >= 0.85 and signal.urgency >= 0.7:
            desired = AgencyLevel.ACT_WITH_ROLLBACK
        elif response.confidence >= 0.55:
            desired = AgencyLevel.PROPOSE
        else:
            desired = AgencyLevel.INFORM
        return _clamp_agency(desired, signal.agency_ceiling)


class CognitiveKernel:
    """Orchestrates ambient CommonGround, privacy gating, routing, and attention scheduling."""

    def __init__(
        self,
        router: ModelRouter,
        store: CommonGroundStore | None = None,
        ring_size: int = 128,
    ) -> None:
        self.router = router
        self.store = store
        self.ring = VolatileRingBuffer(maxlen=ring_size)
        self.scheduler = AttentionScheduler()
        self.codec = IntentCodec()
        self.agency_gate = AgencyGate()
        self._lock = threading.Lock()
        self._active_window = ""
        self._active_pid: int | None = None
        self._idle_ms = 0
        self._power_source = "unknown"
        self._battery_pct: int | None = None
        self._recent_files: list[str] = []
        self._clipboard_hash = ""
        self._clipboard_preview = ""
        self._rolling_summary = ""
        self._updated_at = time.time()

    def ingest(self, raw_event: AmbientEvent) -> AmbientEvent | None:
        """Sanitize and merge an ambient event into CommonGround."""
        event = sanitize_event(raw_event)
        if event is None:
            return None

        with self._lock:
            self.ring.append(event)
            self._updated_at = event.timestamp
            self._apply_event_locked(event)
            snap = self._snapshot_locked()
            if self.store is not None and event.privacy != PrivacyTier.LOCAL_ONLY:
                self.store.record_event(event)
                self.store.save_snapshot(snap)
        return event

    def _apply_event_locked(self, event: AmbientEvent) -> None:
        payload: dict[str, Any] = event.payload
        if event.kind == "clipboard":
            self._clipboard_hash = str(payload.get("sha256", ""))
            self._clipboard_preview = str(payload.get("preview", event.summary))[:160]
            return
        if event.privacy == PrivacyTier.LOCAL_ONLY:
            return
        if event.kind == "window":
            self._active_window = str(payload.get("title") or event.summary)
            pid = payload.get("pid")
            self._active_pid = int(pid) if isinstance(pid, int) else None
        elif event.kind == "idle":
            ms = payload.get("idle_ms")
            if isinstance(ms, (int, float)):
                self._idle_ms = max(0, int(ms))
        elif event.kind == "power":
            self._power_source = str(payload.get("source", self._power_source))
            pct = payload.get("battery_pct")
            self._battery_pct = int(pct) if isinstance(pct, (int, float)) else None
        elif event.kind == "file_change":
            path = str(payload.get("path") or event.summary)
            if path in self._recent_files:
                self._recent_files.remove(path)
            self._recent_files.insert(0, path)
            self._recent_files = self._recent_files[:12]

    def _estimate_load_locked(self) -> float:
        # Simple domain-agnostic proxy: active input + bursty recent events => higher load
        base = 0.72 if self._idle_ms < 5_000 else (0.45 if self._idle_ms < 30_000 else 0.18)
        now = time.time()
        burst = sum(1 for ev in self.ring.recent(24) if now - ev.timestamp < 20.0)
        return min(1.0, base + min(0.28, burst * 0.03))

    def _snapshot_locked(self) -> CommonGroundSnapshot:
        recent = [ev.to_dict() for ev in self.ring.recent(16)]
        return CommonGroundSnapshot(
            active_window=self._active_window,
            active_pid=self._active_pid,
            idle_ms=self._idle_ms,
            power_source=self._power_source,
            battery_pct=self._battery_pct,
            recent_files=tuple(self._recent_files),
            clipboard_hash=self._clipboard_hash,
            clipboard_preview=self._clipboard_preview,
            cognitive_load=self._estimate_load_locked(),
            rolling_summary=self._rolling_summary,
            recent_events=tuple(recent),
            updated_at=self._updated_at,
        )

    def snapshot(self) -> CommonGroundSnapshot:
        with self._lock:
            return self._snapshot_locked()

    def ring_state(self, max_events: int = 24) -> tuple[list[AmbientEvent], str]:
        """Return recent ring events and the current rolling summary under lock."""
        with self._lock:
            return self.ring.recent(max_events), self._rolling_summary

    def clear_volatile(self) -> None:
        """Clear volatile ring buffer and clipboard preview under lock."""
        with self._lock:
            self.ring.clear()
            self._clipboard_preview = ""

    def update_rolling_summary(
        self, summary: str, max_chars: int = 320
    ) -> CommonGroundSnapshot:
        """Sanitize and persist a compacted rolling summary into CommonGround."""
        condensed = self.codec.decode_summary(summary, max_chars=max_chars)
        clean = redact_text(condensed, max_chars=max_chars)
        with self._lock:
            self._rolling_summary = clean
            self._updated_at = time.time()
            snap = self._snapshot_locked()
            if self.store is not None:
                self.store.save_snapshot(snap)
        return snap

    def handle_intent(self, signal: IntentSignal) -> CognitiveDelta:
        snap = self.snapshot()
        request = self.codec.encode(signal, snap)
        response = self.router.generate(request)
        channel, rationale = self.scheduler.select_channel(
            urgency=signal.urgency,
            cognitive_load=snap.cognitive_load,
            idle_ms=snap.idle_ms,
        )
        agency = self.agency_gate.resolve(response, signal)
        summary = self.codec.decode_summary(response.text)
        return CognitiveDelta(
            summary=summary,
            full_text=response.text,
            channel=channel,
            agency_level=agency,
            confidence=response.confidence,
            driver=response.driver,
            model=response.model,
            latency_ms=response.latency_ms,
            is_local=response.is_local,
            privacy=signal.privacy,
            rationale=rationale,
        )


class CommonGroundCompactor:
    """Periodically condenses VolatileRingBuffer events using a strictly local ModelDriver."""

    SYSTEM_PROMPT = (
        "Condense the human's recent local ambient activity into 1-2 concise sentences. "
        "Preserve active focus, recent files or tools, and key state changes. "
        "Omit secrets and do not invent unobserved facts."
    )

    def __init__(
        self,
        kernel: CognitiveKernel,
        router: ModelRouter | None = None,
        *,
        driver: ModelDriver | None = None,
        interval_s: float = 30.0,
        min_events: int = 1,
        max_events: int = 24,
        preferred_driver: str | None = "ollama",
        max_summary_chars: int = 320,
        timeout_s: float = 15.0,
    ) -> None:
        self.kernel = kernel
        self._router = router
        self._driver = driver
        self.interval_s = max(0.05, float(interval_s))
        self.min_events = max(1, int(min_events))
        self.max_events = max(1, int(max_events))
        self.preferred_driver = preferred_driver
        self.max_summary_chars = max(80, int(max_summary_chars))
        self.timeout_s = max(1.0, float(timeout_s))
        self._compact_lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._last_event_id = ""

    @staticmethod
    def _format_event_line(event: AmbientEvent) -> str:
        if event.kind == "clipboard":
            digest = str(event.payload.get("sha256") or "redacted")
            return f"- [{event.source}/clipboard] clipboard updated ({digest})"
        if event.privacy == PrivacyTier.LOCAL_ONLY:
            return f"- [{event.source}/{event.kind}] local-only activity ({event.event_id})"
        return f"- [{event.source}/{event.kind}] {event.summary}"

    def _build_request(self, events: list[AmbientEvent], prior_summary: str) -> ModelRequest:
        parts: list[str] = []
        if prior_summary:
            parts.append(f"Prior summary: {prior_summary}")
        parts.append("Recent ambient events:")
        parts.extend(self._format_event_line(ev) for ev in events)
        return ModelRequest(
            prompt="\n".join(parts),
            system=self.SYSTEM_PROMPT,
            privacy=PrivacyTier.LOCAL_ONLY,
            preferred_driver=self.preferred_driver,
            max_tokens=160,
            temperature=0.1,
            timeout_s=self.timeout_s,
            metadata={"task": "common_ground_compaction", "event_count": len(events)},
        )

    def _invoke_local(self, request: ModelRequest) -> ModelResponse:
        if request.privacy != PrivacyTier.LOCAL_ONLY:
            raise ModelError("CommonGroundCompactor requires PrivacyTier.LOCAL_ONLY.")
        if self._driver is not None:
            caps = self._driver.capabilities()
            if not caps.is_local:
                raise ModelError(f"Blocked non-local driver '{caps.name}' for compaction.")
            if not self._driver.is_available():
                raise ModelError(f"Local driver '{caps.name}' unavailable.")
            response = self._driver.generate(request)
        else:
            router = self._router if self._router is not None else self.kernel.router
            response = router.generate(request)
        if not response.is_local:
            raise ModelError(f"Blocked non-local response from '{response.driver}'.")
        return response

    def compact_once(self, *, force: bool = False) -> str | None:
        """Condense recent ring events into CommonGround using a local-only model."""
        with self._compact_lock:
            if self._stop.is_set():
                return None
            events, prior_summary = self.kernel.ring_state(self.max_events)
            if len(events) < self.min_events:
                return None
            latest_id = events[-1].event_id
            if not force and latest_id == self._last_event_id:
                return prior_summary or None
            request = self._build_request(events, prior_summary)
            try:
                response = self._invoke_local(request)
            except ModelError as exc:
                _LOG.debug("compaction skipped: %s", exc)
                return None
            if self._stop.is_set():
                return None
            text = response.text.strip()
            if not text:
                return None
            snap = self.kernel.update_rolling_summary(text, max_chars=self.max_summary_chars)
            self._last_event_id = latest_id
            return snap.rolling_summary

    def _loop(self) -> None:
        while not self._stop.wait(self.interval_s):
            try:
                self.compact_once()
            except Exception as exc:
                _LOG.debug("compactor loop error: %s", exc)

    def start(self) -> None:
        """Start periodic background compaction thread if not already running."""
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(
            target=self._loop,
            name="hal-common-ground-compactor",
            daemon=True,
        )
        self._thread.start()

    def stop(self, timeout: float | None = None) -> None:
        """Signal the background compactor thread to stop and join."""
        self._stop.set()
        if self._thread is not None:
            wait_s = timeout if timeout is not None else min(5.0, self.timeout_s + 0.5)
            self._thread.join(timeout=max(0.1, wait_s))
            if not self._thread.is_alive():
                self._thread = None
