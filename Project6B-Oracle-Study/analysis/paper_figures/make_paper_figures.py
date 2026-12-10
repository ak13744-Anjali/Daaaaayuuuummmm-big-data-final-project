#!/usr/bin/env python3
"""Draw the two Track B summary figures used in the paper from the saved result files.

Figure 3: Jigsaw threat, gold positives acquired and test AP versus label budget for S0, S2, S3 and FAST-LTS.
Figure 4: differences from S2 at 1000 labels (S3 - S2 and FAST-LTS - S2) with 95% bootstrap intervals, three datasets.

Reads only committed result files; no embeddings or dataset downloads. Writes the PNGs and the plotted values (CSV)
next to this script. Usage (from the project folder): python analysis/paper_figures/make_paper_figures.py
"""
import csv
import json
import statistics as st
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
BUDGETS = [100, 250, 500, 1000]
COL = {"S0": "#888888", "S2": "#1f4e9c", "S3": "#d17a1f", "FAST_LTS": "#2a9d8f"}
LAB = {"S0": "S0 random", "S2": "S2 greedy", "S3": "S3 greedy+explore", "FAST_LTS": "FAST-LTS"}


def load(p):
    return json.loads((ROOT / p).read_text())


def fig3():
    summ = load("results/step3b_study_jigsaw/summary.json")
    metrics = load("results/fastlts_eval/jigsaw/metrics.json")
    fallback = metrics["fallback_ap"]  # intention-to-treat score of a single-class run

    def itt(row):
        return row["ap"] if row["status"] == "ok" and row["ap"] is not None else fallback

    ap = defaultdict(lambda: defaultdict(list))  # method -> (query, budget) -> per-seed AP
    for r in metrics["rows"]:
        ap[r["method"]][(r["query_id"], r["budget"])].append(itt(r))
    pos = defaultdict(lambda: defaultdict(list))
    for m in ("S2", "S3", "FAST_LTS"):
        for run in summ[m]:
            for c in run["checkpoints"]:
                pos[m][(run["query_id"], c["budget"])].append(c["positives_found"])
    s0_pos = {b: [r["positives_found"] for r in summ["S0"] if r["budget"] == b] for b in BUDGETS}
    s0_ap = {b: [itt(r) for r in metrics["rows"] if r["method"] == "S0" and r["budget"] == b] for b in BUDGETS}
    queries = sorted({q for q, _ in ap["S2"]})
    full_pool = load("results/step3b3_diagnostics/full_pool_reference.json")["jigsaw"]["regularization_sensitivity"]["C=1.0"]["ap"]

    rows, series = [], {}
    for m in ("S2", "S3", "FAST_LTS"):
        for kind, src in (("positives", pos[m]), ("ap", ap[m])):
            mean, lo, hi = [], [], []
            for b in BUDGETS:
                per_q = [st.mean(src[(q, b)]) for q in queries]
                mean.append(st.mean(per_q)); lo.append(min(per_q)); hi.append(max(per_q))
                rows.append((m, kind, b, st.mean(per_q), min(per_q), max(per_q)))
            series[(m, kind)] = (mean, lo, hi)
    for kind, src in (("positives", s0_pos), ("ap", s0_ap)):
        mean = [st.mean(src[b]) for b in BUDGETS]; sd = [st.stdev(src[b]) for b in BUDGETS]
        series[("S0", kind)] = (mean, [a - s for a, s in zip(mean, sd)], [a + s for a, s in zip(mean, sd)])
        for b, a, s in zip(BUDGETS, mean, sd):
            rows.append(("S0", kind, b, a, a - s, a + s))

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.0))
    for ax, kind, ylab, title in ((axes[0], "positives", "Gold positives acquired", "S2 acquires most positives"),
                                  (axes[1], "ap", "Test average precision", "Proxy quality follows acquisition")):
        for m in ("S0", "S2", "S3", "FAST_LTS"):
            mean, lo, hi = series[(m, kind)]
            ax.fill_between(BUDGETS, [max(0, v) for v in lo], hi, color=COL[m], alpha=0.15, lw=0)
            ax.plot(BUDGETS, mean, "-o", color=COL[m], lw=2.4 if m == "S2" else 1.6, label=LAB[m])
        ax.set_xscale("symlog", linthresh=100); ax.set_xticks(BUDGETS); ax.set_xticklabels(BUDGETS)
        ax.set_xlabel("Labels acquired (budget)"); ax.set_ylabel(ylab); ax.set_title(title, fontsize=11)
        ax.spines[["top", "right"]].set_visible(False)
    axes[1].axhline(full_pool, color="#444444", ls="--", lw=1.3)
    axes[1].text(100, full_pool + 0.012, "full-pool LR reference", fontsize=8, color="#444444")
    axes[0].legend(frameon=False, fontsize=8, loc="upper left")
    fig.tight_layout(); fig.savefig(OUT / "fig3_jigsaw_trajectories.png", dpi=300); plt.close(fig)
    return rows


def fig4():
    panels = [("jigsaw", "Jigsaw threat\n(test AP)", ["q1_plain", "q2_intent", "q3_direct"]),
              ("civil", "Civil Comments, 0.3%\n(prevalence-adjusted AP)", ["q1_plain", "q2_hostile", "q3_attack"]),
              ("20ng", "20 Newsgroups rec., 1%\n(prevalence-adjusted AP)", ["q1_plain", "q2_hobby", "q3_fan"])]
    rows = []
    fig, axes = plt.subplots(1, 3, figsize=(10, 4.2))
    for ax, (ds, title, qs) in zip(axes, panels):
        s3 = load(f"results/step3b_study_{ds}/summary.json")["primary_comparison_S3_minus_S2"]
        fl = load(f"results/fastlts_eval/{ds}/bootstrap.json")["by_query_budget"]
        for i, q in enumerate(qs):
            t = s3[q]["1000"]["two_level_bootstrap"]
            lo, hi = (t["ci95_lo"], t["ci95_hi"]) if "ci95_lo" in t else tuple(t["ci95"])
            f = fl[q]["1000"]["FASTLTS_minus_S2_AP"]
            for k, (name, d, a, b, color, mk, off) in enumerate((("S3-S2", s3[q]["1000"]["delta_itt"], lo, hi, COL["S3"], "o", -0.12),
                                                               ("FAST-LTS-S2", f["observed_diff"], f["ci95_lo"], f["ci95_hi"], COL["FAST_LTS"], "s", 0.12))):
                y = -i + off
                excl = a > 0 or b < 0
                ax.plot([a, b], [y, y], color=color, lw=2)
                ax.plot([d], [y], mk, color=color, mfc=color if excl else "white", mew=2, ms=8)
                rows.append((ds, q, name, d, a, b, excl))
        ax.axvline(0, color="#444444", lw=1)
        ax.set_yticks([-i for i in range(3)]); ax.set_yticklabels([q.replace("_", " ") for q in qs])
        ax.set_title(title, fontsize=10); ax.spines[["top", "right"]].set_visible(False)
    from matplotlib.lines import Line2D
    fig.legend(handles=[Line2D([0], [0], color=COL["S3"], marker="o", lw=2, label="S3 - S2"),
                        Line2D([0], [0], color=COL["FAST_LTS"], marker="s", lw=2, label="FAST-LTS - S2 (conditional on saved partition)")],
               loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 1.0))
    fig.supxlabel("Difference from S2 at 1,000 labels (95% CI); open marker = interval includes 0", fontsize=10)
    fig.tight_layout(rect=(0, 0.04, 1, 0.92)); fig.savefig(OUT / "fig4_differences_from_s2.png", dpi=300); plt.close(fig)
    return rows


if __name__ == "__main__":
    r3, r4 = fig3(), fig4()
    with open(OUT / "fig3_data.csv", "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["method", "quantity", "budget", "value", "band_low", "band_high"]); w.writerows(r3)
    with open(OUT / "fig4_data.csv", "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["dataset", "paraphrase", "comparison", "difference", "ci_low", "ci_high", "excludes_zero"]); w.writerows(r4)
    print("wrote fig3_jigsaw_trajectories.png, fig4_differences_from_s2.png and the plotted values (CSV)")
