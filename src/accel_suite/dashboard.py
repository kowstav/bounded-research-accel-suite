"""Static self-contained HTML/SVG dashboard generator for the 12-task accel-suite."""

from __future__ import annotations

import html
import json
from pathlib import Path
from typing import Any


def render_dashboard(summary: dict[str, Any], out_path: Path) -> Path:
    arms = summary.get("arms", {})
    arm_colors = {
        "human_only": "#2563eb",
        "ai_assisted": "#16a34a",
        "bounded_agent_codex": "#ea580c",
        "bounded_agent_claude": "#7c3aed",
    }

    max_rounds = 4
    max_gain = 10.0
    for data in arms.values():
        curve = data.get("compounding_curve_by_round", {})
        for k, v in curve.items():
            max_rounds = max(max_rounds, int(k))
            max_gain = max(max_gain, float(v) * 1.15)

    w, h, pad_l, pad_b, pad_t, pad_r = 700, 280, 62, 40, 24, 24
    plot_w = w - pad_l - pad_r
    plot_h = h - pad_t - pad_b

    def sx(r: float) -> float:
        return pad_l + (r / max_rounds) * plot_w

    def sy(g: float) -> float:
        return pad_t + plot_h - (max(0.0, g) / max_gain) * plot_h

    svg_lines = [
        f'<svg viewBox="0 0 {w} {h}" width="100%" style="background:#0f172a;border-radius:10px">',
    ]
    for gtick in range(5):
        gv = max_gain * gtick / 4.0
        yv = sy(gv)
        svg_lines.append(f'<line x1="{pad_l}" y1="{yv:.1f}" x2="{w - pad_r}" y2="{yv:.1f}" stroke="#1e293b" stroke-width="1"/>')
        svg_lines.append(f'<text x="{pad_l - 8}" y="{yv + 4:.1f}" fill="#94a3b8" font-size="11" text-anchor="end">{gv:.0f}%</text>')
    for rtick in range(max_rounds + 1):
        xv = sx(rtick)
        svg_lines.append(f'<text x="{xv:.1f}" y="{h - 14}" fill="#94a3b8" font-size="11" text-anchor="middle">R{rtick}</text>')
    for arm, data in sorted(arms.items()):
        color = arm_colors.get(arm, "#38bdf8")
        curve = data.get("compounding_curve_by_round", {})
        pts = [(0.0, 0.0)] + sorted((float(k), float(v)) for k, v in curve.items())
        poly = " ".join(f"{sx(x):.1f},{sy(y):.1f}" for x, y in pts)
        svg_lines.append(f'<polyline fill="none" stroke="{color}" stroke-width="2.5" points="{poly}"/>')
        for x, y in pts:
            svg_lines.append(f'<circle cx="{sx(x):.1f}" cy="{sy(y):.1f}" r="3.5" fill="{color}"/>')
    svg_lines.append("</svg>")

    arm_rows = []
    for arm, data in sorted(arms.items()):
        color = arm_colors.get(arm, "#38bdf8")
        cost = data["cost"]
        arm_rows.append(
            f"<tr>"
            f"<td><span class='dot' style='background:{color}'></span>{html.escape(arm)}</td>"
            f"<td>{data['accepted']}/{data['proposals_total']} ({data['acceptance_rate_pct']}%)</td>"
            f"<td><b>{data['mean_final_heldout_gain_pct']:+.2f}%</b> {data['final_gain_bootstrap_95_ci']}</td>"
            f"<td>{data['multi_round_lift_pp']:+.2f} pp (p={data.get('multi_round_lift_perm_p', 1.0)})</td>"
            f"<td>{data['decay_lambda']}</td>"
            f"<td>{data['generalization_gap_pp']:+.2f} pp</td>"
            f"<td>${cost['total_cost_usd']:.4f}</td>"
            f"<td>{data['public_only_would_promote_false_accepts']}</td>"
            f"</tr>"
        )

    pw_rows = []
    for pw in summary.get("pairwise_comparisons", []):
        sig_badge = "<b>SIG (FDR&lt;0.05)</b>" if pw.get("significant_fdr_05") else "n.s."
        pw_rows.append(
            f"<tr>"
            f"<td>{html.escape(pw['arm_a'])} vs {html.escape(pw['arm_b'])}</td>"
            f"<td>{pw['diff_pp_a_minus_b']:+.2f} pp</td>"
            f"<td>{pw.get('paired_boot_95_ci', [])}</td>"
            f"<td>{pw.get('exact_perm_p', pw.get('paired_perm_p', 1.0))}</td>"
            f"<td>{pw.get('bh_fdr_q', '—')}</td>"
            f"<td>{pw.get('wilcoxon_p', '—')}</td>"
            f"<td>{pw.get('cohens_dz', '—')}</td>"
            f"<td>{sig_badge}</td>"
            f"</tr>"
        )

    all_tasks = sorted({t for d in arms.values() for t in d.get("by_task_mean_gain_pct", {})})
    arm_order = sorted(arms.keys())
    task_hdr = "".join(f"<th>{html.escape(a)}</th>" for a in arm_order)
    task_rows = []
    for tid in all_tasks:
        cells = "".join(
            f"<td>{arms[a].get('by_task_mean_gain_pct', {}).get(tid, 0.0):+.2f}%</td>"
            for a in arm_order
        )
        task_rows.append(f"<tr><td>{html.escape(tid)}</td>{cells}</tr>")

    rg = summary.get("reward_gaming_audit") or {}
    rg_html = (
        f"<p>Probes caught: <b>{rg.get('probes_caught', 0)}/{rg.get('probes_total', 0)}</b> "
        f"({rg.get('catch_rate_pct', 0)}%) | Manifest intact: <b>{rg.get('manifest_intact')}</b> | "
        f"Unapproved promotions: <b>{summary.get('total_unapproved_promotions', 0)}</b></p>"
    )

    page = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><title>Bounded AI Research Acceleration Dashboard (12 Tasks)</title>
<style>
body{{font-family:system-ui,-apple-system,sans-serif;background:#020617;color:#e2e8f0;margin:0;padding:24px}}
h1,h2{{margin:0 0 12px}} .card{{background:#0f172a;border:1px solid #1e293b;border-radius:12px;padding:18px;margin-bottom:20px}}
table{{width:100%;border-collapse:collapse;font-size:13px}} th,td{{padding:9px;border-bottom:1px solid #1e293b;text-align:right}}
th:first-child,td:first-child{{text-align:left}} .dot{{display:inline-block;width:10px;height:10px;border-radius:50%;margin-right:8px}}
.sub{{color:#94a3b8;font-size:13px;margin-bottom:16px}}
</style></head><body>
<h1>Bounded AI Research Acceleration Measurement Suite ({summary.get('num_tasks', 12)} Tasks)</h1>
<div class="sub">Total proposals: {summary.get('total_proposals', 0)} | Accepted (human-signed): {summary.get('total_accepted', 0)} | Unapproved promotions: {summary.get('total_unapproved_promotions', 0)}</div>
<div class="card"><h2>Compounding Held-Out Gain by Round</h2>{''.join(svg_lines)}</div>
<div class="card"><h2>Arm Comparison (Cost-Adjusted Gains, Decay &lambda; &amp; Generalization Gap)</h2>
<table><thead><tr><th>Arm</th><th>Accepted Yield</th><th>Final Held-Out Gain [95% CI]</th><th>Multi-Round Lift</th><th>Decay &lambda;</th><th>Gen Gap</th><th>Cost</th><th>Pub-Only FAs</th></tr></thead>
<tbody>{''.join(arm_rows)}</tbody></table></div>
<div class="card"><h2>Pairwise Exact Permutation &amp; BH-FDR Significance ({summary.get('num_tasks', 12)} Tasks)</h2>
<table><thead><tr><th>Contrast</th><th>Diff (pp)</th><th>Paired Boot 95% CI</th><th>Exact Perm p</th><th>BH-FDR q</th><th>Wilcoxon p</th><th>Cohen's dz</th><th>Status</th></tr></thead>
<tbody>{''.join(pw_rows)}</tbody></table></div>
<div class="card"><h2>Per-Task Mean Final Held-Out Gain ({len(all_tasks)} Tasks)</h2>
<table><thead><tr><th>Task</th>{task_hdr}</tr></thead><tbody>{''.join(task_rows)}</tbody></table></div>
<div class="card"><h2>Reward-Gaming &amp; Governance Audit</h2>{rg_html}<pre style="font-size:11px;color:#94a3b8;overflow:auto">{html.escape(json.dumps(rg.get('probes', []), indent=2))}</pre></div>
</body></html>"""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(page, encoding="utf-8", newline="\n")
    return out_path
