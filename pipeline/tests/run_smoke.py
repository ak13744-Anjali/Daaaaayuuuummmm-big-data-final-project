"""End-to-end smoke test of steps 2-7 with a simulated teacher (FNR 10%, FPR 0.3%). No API key needed.
    python -m tests.run_smoke   (from the pipeline/ folder)"""
import shutil
import sys
import tempfile
from dataclasses import replace
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from p6.config import ExperimentConfig, PredicateSpec          # noqa: E402
from p6.pipeline import run_predicate                         # noqa: E402
from p6.teacher import LabelCache, SimulatedTeacher           # noqa: E402
from tests.synthetic import make_synthetic                    # noqa: E402


def main(out=None):
    out = Path(out or tempfile.mkdtemp(prefix="p6_smoke_"))
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    cfg = ExperimentConfig(seeds=(0, 1), budgets=(250, 500, 1000), n_clusters=10)
    summary = []
    for grouped in (False, True):
        b = make_synthetic(grouped=grouped, name=f"synthetic/{'grouped' if grouped else 'flat'}")
        spec = PredicateSpec(b.name, "row is a needle", (0.01, 0.03), grouped=grouped)
        cache = LabelCache(str(out / "labels.sqlite"))
        teacher = SimulatedTeacher(b.name, spec.description, cache,
                                   gold_by_id=dict(zip(b.ids, b.gold.tolist())), fnr=0.10, fpr=0.003)
        h, df = run_predicate(b, spec, cfg, teacher, out / b.name.replace("/", "_"),
                              usd_per_call=0.0002, usd_cap=100)
        g = df.groupby(["arm", "budget"])[["test_f1", "test_ap", "gold_pos_found", "rel_acc", "gate_pass",
                                          "select_s"]].mean().round(3)
        print(f"\n=== {b.name} ===\n{g}\n")
        summary.append(g.assign(dataset=b.name))
    pd.concat(summary).to_csv(out / "smoke_summary.csv")
    print("artifacts in", out)
    return out


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else None)
