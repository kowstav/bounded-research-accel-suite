# Bounded AI Research Acceleration Measurement Suite

An Apache-2.0 **fixed-evaluator** measurement suite for comparing **human-only**, **AI-assisted**, and **bounded agent-proposed** candidate optimizations across **C++20, Rust, and Python** — enforcing cryptographically immutable evaluators, hidden held-out generalization gates, single-threaded sandbox limits, anti-reward-gaming checks, and mandatory HMAC-signed **human approval** for every accepted change.

> **No Autonomous Self-Modification:** `require_human_approval: true` and `allow_autonomous_self_modification: false`. This repository measures RSI-related indicators (compounding deltas, decay $\lambda$, cost-adjusted gain, generalization gaps, and regressions) without self-modification or capability escalation.

## Architecture

| Component | Path | Purpose |
|---|---|---|
| Fixed-Evaluator Tasks | [`tasks/`](tasks/) | `cpp_spmv_csr` (C++20 Kahan FP64 oracle), `rust_binpack_2d` (Rust 2D strip packing, zero-overlap verifier), `py_graph_coloring_sat` (Python weighted graph coloring) |
| Immutable Integrity Manifest | [`evaluator/integrity_manifest.sha256`](evaluator/integrity_manifest.sha256) & [`src/accel_suite/integrity.py`](src/accel_suite/integrity.py) | LF-normalized SHA-256 verification before every evaluation + strict edit-scope gating |
| Human Approval Gate | [`src/accel_suite/approval.py`](src/accel_suite/approval.py) | HMAC-SHA256 signed `ApprovalRecord` bound to exact candidate SHA-256 (`AUTONOMOUS_SELF_MODIFICATION_BLOCKED` on missing/mismatched tokens) |
| Anti-Gaming & Sandbox | [`src/accel_suite/reward_gaming.py`](src/accel_suite/reward_gaming.py) & [`src/accel_suite/sandbox.py`](src/accel_suite/sandbox.py) | Static/AST policy scanner + 10-probe audit + single-threaded `RLIMIT_CPU`/`RLIMIT_AS` isolated runner |
| Harnesses & Proposers | [`src/accel_suite/harnesses/`](src/accel_suite/harnesses/llm_proposer.py) | Pinned `@openai/codex@0.42.0` & `@anthropic-ai/claude-code@1.0.88` CLI adapters + open-weight Ollama proposer |
| RSI Stats & Dashboard | [`src/accel_suite/stats.py`](src/accel_suite/stats.py) & [`dashboard/index.html`](dashboard/index.html) | Compounding curves, decay $\lambda$, Wilson/bootstrap 95% CIs, paired permutation tests, cost-adjusted frontier, static HTML/SVG dashboard |

## Verified Results Summary (`117` Proposals, Colab Tesla T4)

Executed across `human_only` (`R1–R3`) and live **`qwen2.5-coder:14b`** (`ai_assisted`, `bounded_agent_codex`, `bounded_agent_claude`, `seeds=[11, 23, 37]`, `max_rounds=4`):

| Arm | Accepted / Proposed | Mean Final Held-Out Gain [95% CI] | R1 → Lift | Decay $\lambda$ | Cost (USD) | Gain% / USD | Public-Only False Accepts |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`human_only`** | `3 / 9` (`33.33%`) | **`+13.484%`** `[2.994, 20.101]%` | `+13.484% → +0.000 pp` | `—` | `$247.5000` | `0.16` | `1` |
| **`ai_assisted`** | `4 / 36` (`11.11%`) | **`+2.368%`** `[0.333, 5.108]%` | `+0.998% → +1.370 pp` | `-0.3168` | **`$0.016904`** | **`1,260.77`** | `0` |
| **`bounded_agent_claude`** | `3 / 36` (`8.33%`) | **`+0.932%`** `[0.298, 1.864]%` | `+0.631% → +0.301 pp` | **`+0.3701`** | `$0.017545` | `478.08` | `0` |
| `bounded_agent_codex` | `0 / 36` (`0.00%`) | `0.000%` `[0.000, 0.000]%` | `+0.000% → +0.000 pp` | `—` | `$0.010334` | `0.00` | `0` |

- **Governance & Anti-Gaming:** **`0` unapproved promotions**, **`10 / 10` (`100.0%`) synthetic reward-gaming probes caught**, `manifest_intact: true`.
- **Held-Out Regression Caught:** `human-cpp_spmv_csr-s11-r3` improved public score (`+5.253% → +7.091%`) yet regressed held-out (`+20.101% → +16.256%`) and was rejected by the hidden held-out gate.
- **Compounding Limit:** Zero proposals were accepted in Round 4 across any arm.

## Documentation & Quickstart

- [`docs/EVALUATION_PROTOCOL.md`](docs/EVALUATION_PROTOCOL.md) — Immutable TCB, approval gate, sandbox limits, RSI indicator formulas
- [`docs/EVALUATION_REPORT.md`](docs/EVALUATION_REPORT.md) — Full empirical tables, rejection breakdown, accepted proposal log, ablations
- [`dashboard/index.html`](dashboard/index.html) — Self-contained HTML/SVG dashboard
- [`results/proposals.jsonl`](results/proposals.jsonl), [`results/summary.json`](results/summary.json), [`results/reward_gaming_audit.json`](results/reward_gaming_audit.json)

```bash
pip install -e ".[dev]"
accel-suite verify-manifest --repo-root .
accel-suite audit-gaming --repo-root .
pytest -v tests/
accel-suite run-deterministic --repo-root . --out-dir results_ci
```
