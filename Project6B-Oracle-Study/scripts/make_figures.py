#!/usr/bin/env python3
"""Regenerate Step-3A figures and tables from saved results (Part 9).

Reads results/step3a_jigsaw_threat/summary.json (+ s0_runs.json) and rebuilds
the figures and a markdown results table WITHOUT rerunning experiments or
embeddings. Does not overwrite source results.

Usage:
    python scripts/make_figures.py results/step3a_jigsaw_threat
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main(argv):
    res_dir = Path(argv[1]) if len(argv) > 1 else ROOT / "results/step3a_jigsaw_threat"
    summary = json.loads((res_dir / "summary.json").read_text())
    budgets = summary["budgets"]
    agg = {int(k): v for k, v in summary["s0_aggregate_by_budget"].items()}
    test_prev = summary["test_prevalence"]
    ceil = summary["supervised_ceiling_ap"]
    fig_dir = ROOT / "figures/step3a"; fig_dir.mkdir(parents=True, exist_ok=True)
    target = summary["dataset_meta"].get("target", "threat")

    # ---- markdown results table ----
    lines = ["# Step 3A results (SIMULATED gold-label acquisition — NOT LLM)\n",
             f"target={target}, test_prev={test_prev:.4f}, "
             f"supervised ceiling AP={ceil:.4f}\n",
             "\n## S0 random (20 seeds)\n",
             "| budget | pos μ | fail% | Wilson fail CI | cond AP (n) | ITT AP |",
             "|---|---|---|---|---|---|"]
    for b in budgets:
        a = agg[b]
        lines.append(
            f"| {b} | {a['positives_found_mean']:.1f} | {100*a['failure_rate']:.0f} | "
            f"[{a['failure_rate_wilson_lo']:.2f},{a['failure_rate_wilson_hi']:.2f}] | "
            f"{(a['conditional_ap_mean'] or float('nan')):.3f} (n={a['n_success']}) | "
            f"{(a['itt_ap_mean'] or float('nan')):.3f} |")
    lines += ["\n## S1 query top-K (per frozen paraphrase)\n",
              "| query | budget | pos | status | AP |", "|---|---|---|---|---|"]
    for r in summary["s1_results"]:
        ap = r["average_precision"]
        lines.append(f"| {r['query_id']} | {r['budget']} | {r['positives_found']} | "
                     f"{r['status']} | {('%.3f'%ap) if ap is not None else 'NA'} |")
    lines += ["\n## References\n",
              f"- zero-shot query AP: {summary['zero_shot_query_ap']}",
              f"- supervised ceiling AP: {ceil:.4f}"]
    (res_dir / "RESULTS_TABLE.md").write_text("\n".join(lines))
    print(f"table -> {res_dir/'RESULTS_TABLE.md'}")

    # ---- figures ----
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    import numpy as np, collections

    s0_ap = [agg[b]["conditional_ap_mean"] or np.nan for b in budgets]
    s0_sd = [agg[b]["conditional_ap_std"] or 0.0 for b in budgets]
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    ax.errorbar(budgets, s0_ap, yerr=s0_sd, marker="o", color="tab:blue", label="S0 random (cond AP)")
    byq = collections.defaultdict(dict)
    for r in summary["s1_results"]:
        byq[r["query_id"]][r["budget"]] = r["average_precision"]
    for qid, d in byq.items():
        ax.plot(budgets, [d.get(b, np.nan) for b in budgets], marker="^", ls="--", label=f"S1 {qid}")
    if ceil is not None:
        ax.axhline(ceil, color="green", ls=":", label=f"supervised ceiling {ceil:.3f}")
    ax.axhline(test_prev, color="gray", ls="--", label=f"random-rank ref ≈ {test_prev:.4f}")
    ax.set_xscale("log"); ax.set_xlabel("labeling budget"); ax.set_ylabel("held-out AP")
    ax.set_title(f"Jigsaw {target}: S0 vs S1 (BGE, SIMULATED oracle)")
    ax.legend(fontsize=7); fig.tight_layout()
    p = fig_dir / f"jigsaw_{target}_s0_vs_s1_ap.png"; fig.savefig(p, dpi=130); plt.close(fig)
    print(f"figure -> {p}")

    # positives found vs budget
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(budgets, [agg[b]["positives_found_mean"] for b in budgets], marker="s",
            color="tab:red", label="S0 positives (mean)")
    for qid, _ in byq.items():
        posd = {r["budget"]: r["positives_found"] for r in summary["s1_results"] if r["query_id"] == qid}
        ax.plot(budgets, [posd.get(b, np.nan) for b in budgets], marker="^", ls="--", label=f"S1 {qid} positives")
    ax.set_xscale("log"); ax.set_xlabel("labeling budget"); ax.set_ylabel("positives found")
    ax.set_title(f"Jigsaw {target}: positive discovery"); ax.legend(fontsize=7); fig.tight_layout()
    p2 = fig_dir / f"jigsaw_{target}_positives.png"; fig.savefig(p2, dpi=130); plt.close(fig)
    print(f"figure -> {p2}")


if __name__ == "__main__":
    main(sys.argv)
