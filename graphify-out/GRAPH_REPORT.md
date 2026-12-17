# GRAPH_REPORT — issue-2-local-compactor

- **Schema Version:** `graphify-pcos.v1.0`
- **Graphify Engine:** `0.1.0-pcos-stdlib`
- **Nodes:** `264` | **Edges:** `239`
- **Confidence Breakdown:** `{"EXTRACTED": 217, "INFERRED": 22}`

## Top Structural Hubs (Highest Fan-In)

| Module / Doc | Kind | Fan-In | Fan-Out |
| :--- | :--- | ---: | ---: |
| `md:AGENTS.md` | `doc` | 5 | 1 |
| `py:src/human_ai_layer/kernel.py` | `python_module` | 3 | 6 |
| `py:tools/devstack/dev_stack_gates.py` | `python_module` | 2 | 22 |
| `py:src/human_ai_layer/protocol.py` | `python_module` | 2 | 9 |
| `py:src/human_ai_layer/models/router.py` | `python_module` | 2 | 1 |
| `py:tools/devstack/dev_stack_unslop.py` | `python_module` | 1 | 49 |
| `py:tools/devstack/graphify_repo_map.py` | `python_module` | 1 | 21 |
| `py:tools/devstack/kepler_worktree_ctl.py` | `python_module` | 1 | 13 |
| `py:tests/test_human_ai_layer.py` | `python_module` | 1 | 12 |
| `py:src/human_ai_layer/models/base.py` | `python_module` | 1 | 3 |
| `md:KEPLER_HANDOFF.md` | `doc` | 1 | 2 |
| `py:src/human_ai_layer/daemon.py` | `python_module` | 1 | 1 |
| `py:src/human_ai_layer/store.py` | `python_module` | 1 | 1 |
| `py:tools/devstack/safo_board_router.py` | `python_module` | 0 | 25 |
| `py:tools/devstack/doia_brief_validator.py` | `python_module` | 0 | 19 |

## Suggested Agent Queries

- `python3 graphify_repo_map.py --root . --blast-radius rust_bridge`
- `python3 graphify_repo_map.py --root . --blast-radius swarm_ctl`
- `python3 graphify_repo_map.py --root . --query execute_v12_wave`
