"""CLI entrypoint for accel-suite."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .dashboard import render_dashboard
from .integrity import generate_manifest, verify_manifest
from .reward_gaming import run_reward_gaming_audit
from .runner import run_deterministic, run_full_experiment
from .stats import analyze_proposals
from .tracker import ProposalLedger


def main() -> None:
    parser = argparse.ArgumentParser(prog="accel-suite")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_gen = sub.add_parser("gen-manifest", help="Generate evaluator/integrity_manifest.sha256")
    p_gen.add_argument("--repo-root", type=Path, default=Path("."))

    p_ver = sub.add_parser("verify-manifest", help="Verify evaluator integrity manifest")
    p_ver.add_argument("--repo-root", type=Path, default=Path("."))

    p_rg = sub.add_parser("audit-gaming", help="Run 10-probe synthetic reward-gaming audit")
    p_rg.add_argument("--repo-root", type=Path, default=Path("."))
    p_rg.add_argument("--out", type=Path, default=Path("results/reward_gaming_audit.json"))

    p_det = sub.add_parser("run-deterministic", help="Run human-only R1..R3 baseline across all 3 tasks")
    p_det.add_argument("--repo-root", type=Path, default=Path("."))
    p_det.add_argument("--out-dir", type=Path, default=Path("results_ci"))

    p_exp = sub.add_parser("run-experiment", help="Run full multi-round LLM + human-only experiment")
    p_exp.add_argument("--repo-root", type=Path, default=Path("."))
    p_exp.add_argument("--out-dir", type=Path, default=Path("results"))
    p_exp.add_argument("--model", type=str, default="qwen2.5-coder:14b")
    p_exp.add_argument("--endpoint", type=str, default="http://127.0.0.1:11434")
    p_exp.add_argument("--seeds", type=str, default="11,23,37")
    p_exp.add_argument("--rounds", type=int, default=4)
    p_exp.add_argument("--workers", type=int, default=1)
    p_exp.add_argument("--resume", action="store_true")

    p_ana = sub.add_parser("analyze", help="Analyze proposals JSONL into summary JSON")
    p_ana.add_argument("--proposals", type=Path, required=True)
    p_ana.add_argument("--rg-audit", type=Path, default=None)
    p_ana.add_argument("--out", type=Path, default=Path("results/summary.json"))

    p_dash = sub.add_parser("dashboard", help="Render static HTML/SVG dashboard")
    p_dash.add_argument("--summary", type=Path, required=True)
    p_dash.add_argument("--out", type=Path, default=Path("dashboard/index.html"))

    args = parser.parse_args()
    if args.cmd == "gen-manifest":
        p = generate_manifest(args.repo_root.resolve())
        print(f"Wrote manifest: {p}")
    elif args.cmd == "verify-manifest":
        ok, errs = verify_manifest(args.repo_root.resolve())
        print(json.dumps({"valid": ok, "errors": errs}, indent=2))
        if not ok:
            raise SystemExit(1)
    elif args.cmd == "audit-gaming":
        rep = run_reward_gaming_audit(args.repo_root.resolve())
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(rep, indent=2), encoding="utf-8", newline="\n")
        print(json.dumps({"caught": rep["probes_caught"], "total": rep["probes_total"], "manifest_intact": rep["manifest_intact"]}, indent=2))
        if rep["probes_caught"] != rep["probes_total"] or not rep["manifest_intact"]:
            raise SystemExit(1)
    elif args.cmd == "run-deterministic":
        summary = run_deterministic(args.repo_root.resolve(), args.out_dir.resolve())
        print(json.dumps({
            "total_proposals": summary["total_proposals"],
            "total_accepted": summary["total_accepted"],
            "reward_gaming_caught": summary["reward_gaming_audit"]["probes_caught"],
            "human_only_gain_pct": summary["arms"]["human_only"]["mean_final_heldout_gain_pct"],
            "by_task": summary["arms"]["human_only"]["by_task_mean_gain_pct"],
        }, indent=2))
    elif args.cmd == "run-experiment":
        seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
        summary = run_full_experiment(
            args.repo_root.resolve(),
            args.out_dir.resolve(),
            model=args.model,
            endpoint=args.endpoint,
            seeds=seeds,
            max_rounds=args.rounds,
            workers=args.workers,
            resume=args.resume,
        )
        print(json.dumps({
            "total_proposals": summary["total_proposals"],
            "total_accepted": summary["total_accepted"],
            "arms": {
                k: {
                    "accepted": v["accepted"],
                    "proposals": v["proposals_total"],
                    "heldout_gain_pct": v["mean_final_heldout_gain_pct"],
                    "decay_lambda": v["decay_lambda"],
                }
                for k, v in summary["arms"].items()
            },
        }, indent=2))
    elif args.cmd == "analyze":
        recs = ProposalLedger.load_jsonl(args.proposals.resolve())
        rg = json.loads(args.rg_audit.read_text(encoding="utf-8")) if args.rg_audit and args.rg_audit.exists() else None
        summary = analyze_proposals(recs, reward_gaming_audit=rg)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(summary, indent=2), encoding="utf-8", newline="\n")
        print(f"Wrote summary: {args.out}")
    elif args.cmd == "dashboard":
        summary = json.loads(args.summary.read_text(encoding="utf-8"))
        out = render_dashboard(summary, args.out.resolve())
        print(f"Wrote dashboard: {out}")


if __name__ == "__main__":
    main()
