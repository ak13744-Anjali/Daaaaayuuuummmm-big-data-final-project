#!/usr/bin/env python3
"""Component-level timing of FAST-LTS (C1-C4, C6), recorded
SEPARATELY instead of a single total run_time_s.

This is a TIMING-ONLY rerun. It re-executes the FAST-LTS acquisition algorithm
with wall-clock timers wrapped around each cost component, then PROVES the timed
variant is behaviorally identical to the committed FAST-LTS acquisition history
(same acquired-id trajectory) for every (dataset, paraphrase, seed) measured, so
the instrumentation does not change acquisition behavior. It does NOT acquire new
labels beyond re-walking the same GoldLabelStore, and it does not touch S0-S3 or
FAST-LTS parameters.

Cost components:
  C1  embedding build/load + k-means clustering build/load (predicate-independent,
      amortized ONCE per dataset across all paraphrases/seeds).
  C2  query setup: query-embedding lookup + cosine ranking of the pool.
  C3  selection: cold-start query-order fill + Thompson bandit draws + within-
      cluster best-score pick (the acquisition decision logic).
  C4  retraining: the per-batch LR proxy .fit on acquired (embedding, gold) rows.
  C6  inference: the per-batch LR .predict_proba over the unlabeled pool.
  (C5 = the paid LLM teacher call; N/A for the SIMULATED gold-label oracle, so it
   is not applicable here and is reported as such, not zero.)

Usage: python scripts/run_timing.py [jigsaw|civil|20ng]  (default: all three)

SIMULATED GOLD-LABEL ACQUISITION — NOT LLM labeling. No paid calls, no remote,
no new acquisition decisions.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402

from src.data.loaders import load_jigsaw, load_civil_comments, load_20newsgroups  # noqa: E402
from src.embeddings.clustering import kmeans_labels  # noqa: E402
from src.embeddings.embedder import BGEEmbedder  # noqa: E402
from src.experiment import step3a as S3A  # noqa: E402
from src.experiment.gold_store import GoldLabelStore  # noqa: E402
from src.sampling.query_sampler import cosine_rank  # noqa: E402
from src.utils.config import load_config  # noqa: E402
from src.utils.provenance import git_provenance  # noqa: E402
from src.utils.seeds import set_global_seed  # noqa: E402

DATASETS = {
    "jigsaw": dict(loader=lambda: load_jigsaw(target="threat", source="hf",
                                              conflict_policy="drop_conflicts"),
                   query_cfg="configs/queries_jigsaw_threat.yaml"),
    "civil": dict(loader=lambda: load_civil_comments(n_subsample=120000, subsample_seed=0,
                                                     split_seed=0, test_frac=0.35,
                                                     pool_target_prevalence=0.003, thinning_seed=0),
                  query_cfg="configs/queries_civil_comments_toxic.yaml"),
    "20ng": dict(loader=lambda: load_20newsgroups(split_seed=0, test_frac=0.35,
                                                  pool_target_prevalence=0.01),
                 query_cfg="configs/queries_20newsgroups_rec.yaml"),
}
PROXY = {"class_weight": "balanced", "C": 1.0, "max_iter": 1000}
BATCH = 25
MAX_BUDGET = 1000
SEEDS = [0]  # one representative seed per paraphrase for timing (algorithm is identical across seeds)


class _Timer:
    """Accumulates wall-clock seconds per named component."""
    def __init__(self):
        self.t = {}

    def add(self, key, dt):
        self.t[key] = self.t.get(key, 0.0) + dt

    def section(self, key):
        tm = self

        class _Ctx:
            def __enter__(self_):
                self_.t0 = time.perf_counter(); return self_
            def __exit__(self_, *a):
                tm.add(key, time.perf_counter() - self_.t0)
        return _Ctx()


def timed_fast_lts(feats, cluster_lbl, query_vec, *, seed, store, timer):
    """Instrumented re-implementation of FastLTS.acquire that records C2/C3/C4/C6
    into `timer` and returns the acquired-id trajectory. Mirrors
    src/sampling/fast_lts.py exactly; any divergence is caught by the trajectory
    equality check against the committed history.
    """
    pool_ids = feats.pool_ids
    X = feats.X_pool
    idx = feats.pool_index
    rng = np.random.default_rng(seed)

    # --- C2: query setup (query vector + cosine ranking of pool) ---
    with timer.section("C2_query_setup_s"):
        clusters = np.asarray(cluster_lbl)
        n_c = int(clusters.max()) + 1
        cluster_members = {c: [] for c in range(n_c)}
        for rid, c in zip(pool_ids, clusters):
            cluster_members[int(c)].append(rid)
        query_order, query_sim = cosine_rank(query_vec, X, pool_ids)
        sim_of = {rid: float(query_sim[idx[rid]]) for rid in pool_ids}

    acquired: set[str] = set()
    acquired_order: list[str] = []
    labels_by_id: dict[str, int] = {}
    alpha = np.ones(n_c)
    beta = np.ones(n_c)
    query_ptr = 0
    remaining = MAX_BUDGET

    def both_classes_seen():
        s = set(labels_by_id.values())
        return len(s) >= 2

    def take(rid):
        nonlocal remaining
        if rid is None or rid in acquired or remaining <= 0:
            return None
        y = int(store.reveal(rid))
        acquired.add(rid); acquired_order.append(rid); labels_by_id[rid] = y
        remaining -= 1
        c = int(clusters[idx[rid]])
        if y == 1:
            alpha[c] += 1
        else:
            beta[c] += 1
        return y

    def cluster_unlabeled(c):
        lst = cluster_members[c]
        if lst and any(r in acquired for r in lst):
            cluster_members[c] = [r for r in lst if r not in acquired]
        return cluster_members[c]

    def best_in_cluster(c, score_fn):
        members = cluster_unlabeled(c)
        if not members:
            return None
        return min(members, key=lambda r: (-score_fn(r), r))

    while remaining > 0:
        cold = not both_classes_seen()
        if cold:
            with timer.section("C3_selection_s"):
                n = min(BATCH, remaining)
                picked = 0
                picks = []
                while picked < n and query_ptr < len(query_order):
                    rid = query_order[query_ptr]; query_ptr += 1
                    if rid not in acquired:
                        picks.append(rid); picked += 1
            # the reveal() cost is the oracle, not a FAST-LTS compute component;
            # keep it out of C3 by taking labels outside the timed section.
            for rid in picks:
                take(rid)
            continue

        # --- C4: retrain LR on acquired gold rows ---
        with timer.section("C4_retrain_s"):
            ids_acq = list(acquired_order)
            y = np.array([labels_by_id[i] for i in ids_acq], dtype=int)
            clf = LogisticRegression(
                class_weight=PROXY["class_weight"], C=PROXY["C"],
                max_iter=PROXY["max_iter"], random_state=seed)
            clf.fit(X[[idx[i] for i in ids_acq]], y)
            pos_col = list(clf.classes_).index(1)

        # --- C6: inference over unlabeled pool ---
        with timer.section("C6_inference_s"):
            rem_ids = [r for r in pool_ids if r not in acquired]
            if not rem_ids:
                break
            proba = clf.predict_proba(X[[idx[r] for r in rem_ids]])[:, pos_col]
            score = {r: float(p) for r, p in zip(rem_ids, proba)}

        # --- C3: selection (Thompson bandit + within-cluster pick) ---
        # The real sampler calls take() per slot, which updates alpha/beta DURING
        # the batch, so slot k+1's Thompson draw sees slot k's posterior. We
        # reproduce that exactly: reveal the label inside the loop (so posteriors
        # update identically), but charge ONLY the compute (draw + argmax + pick)
        # to C3 and the store.reveal() wall time to the oracle overhead bucket.
        score_fn = lambda r: score.get(r, sim_of[r])
        slots = min(BATCH, remaining)
        for _ in range(slots):
            t_sel = time.perf_counter()
            live = [c for c in range(n_c) if cluster_unlabeled(c)]
            if not live:
                timer.add("C3_selection_s", time.perf_counter() - t_sel)
                break
            theta = {c: rng.beta(alpha[c], beta[c]) for c in live}
            c_star = max(live, key=lambda c: (theta[c], -c))
            rid = best_in_cluster(c_star, score_fn)
            timer.add("C3_selection_s", time.perf_counter() - t_sel)
            if rid is None:
                continue
            take(rid)  # reveal + posterior update (reveal time -> oracle overhead)

    return acquired_order


def run_dataset(name, spec):
    print(f"\n===== timing: {name} =====", flush=True)
    bundle = spec["loader"]()
    emb = BGEEmbedder(batch_size=64, max_length=256, device="cpu")

    # committed FAST-LTS acquisition histories for the behavior-equality check
    hist = json.loads((ROOT / f"results/step3b_study_{name}/acquisition_histories.json").read_text())
    fast_runs = {(r["query_id"], r["seed"]): r["acquired_ids"] for r in hist["FAST_LTS"]}

    # ---- C1: embedding + clustering (amortized once per dataset) ----
    c1 = {}
    t0 = time.perf_counter()
    feats, etime = S3A.embed_bundle(bundle, emb, ROOT / ".cache_embeddings")
    c1["embed_load_s"] = time.perf_counter() - t0
    c1["embed_detail"] = etime
    t0 = time.perf_counter()
    cluster_lbl = kmeans_labels(
        feats.pool_ids, feats.X_pool, n_clusters=50,
        cache_dir=ROOT / ".cache_embeddings",
        dataset_key=f"{name}_{bundle.meta['split_fingerprint']}",
        embed_meta=feats.embed_meta)
    c1["cluster_load_s"] = time.perf_counter() - t0
    c1["note"] = ("C1 is amortized ONCE across all paraphrases/seeds; embeddings + "
                  "k-means are cached (load time shown). A cold build re-embeds the "
                  "pool (recorded in embed_detail) + fits k-means.")

    qcfg = load_config(ROOT / spec["query_cfg"])
    paraphrases = qcfg["paraphrases"]; instr = qcfg.get("bge_query_instruction", "")
    qvecs = {p["id"]: emb.embed([instr + p["text"]])[0] for p in paraphrases}

    per_run = []
    for p in paraphrases:
        for seed in SEEDS:
            set_global_seed(seed)
            store = GoldLabelStore.from_bundle(bundle, budget=MAX_BUDGET)
            timer = _Timer()
            t_total = time.perf_counter()
            traj = timed_fast_lts(feats, cluster_lbl, qvecs[p["id"]],
                                  seed=seed, store=store, timer=timer)
            total_s = time.perf_counter() - t_total

            committed = fast_runs.get((p["id"], seed))
            matches = committed is not None and list(committed) == list(traj)
            comp = timer.t
            acc_components = sum(comp.values())
            per_run.append({
                "query_id": p["id"], "seed": seed, "budget": MAX_BUDGET,
                "n_acquired": len(traj),
                "trajectory_matches_committed_history": bool(matches),
                "components_s": comp,
                "sum_components_s": acc_components,
                "measured_total_s": total_s,
                "oracle_reveal_overhead_s": total_s - acc_components,
            })
            mk = "OK" if matches else "MISMATCH"
            print(f"  {p['id']} seed{seed}: traj={mk} "
                  f"C2={comp.get('C2_query_setup_s',0):.3f} C3={comp.get('C3_selection_s',0):.3f} "
                  f"C4={comp.get('C4_retrain_s',0):.3f} C6={comp.get('C6_inference_s',0):.3f} "
                  f"(sum={acc_components:.3f}s)")
            if not matches:
                print(f"    WARNING: timed trajectory != committed FAST-LTS history "
                      f"for {name}/{p['id']}/seed{seed}; timing not behavior-faithful.",
                      file=sys.stderr)

    return {
        "dataset": name,
        "oracle": "SIMULATED GOLD-LABEL ACQUISITION — NOT LLM LABELING",
        "note": ("Component timings C1 (embed+cluster, amortized once), C2 (query "
                 "setup), C3 (selection), C4 (retraining), C6 (inference). C5 (paid "
                 "LLM teacher call) is N/A under the simulated gold oracle. Oracle "
                 "reveal overhead is reported separately from the compute components."),
        "C5_note": "N/A — no LLM teacher call in the simulated gold-label oracle.",
        "C1_embed_cluster": c1,
        "per_run": per_run,
        "all_trajectories_match_committed": all(r["trajectory_matches_committed_history"] for r in per_run),
    }


def main(argv):
    only = argv[1] if len(argv) > 1 else None
    items = {only: DATASETS[only]}.items() if only in DATASETS else DATASETS.items()
    out_dir = ROOT / "results/fastlts_eval/timings"; out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "provenance.json").write_text(json.dumps(
        {"git": git_provenance(),
         "note": "timing-only rerun; re-walks committed FAST-LTS trajectory with per-component timers; NO new acquisition decisions"},
        indent=2, default=str))
    for name, spec in items:
        res = run_dataset(name, spec)
        (out_dir / f"{name}.json").write_text(json.dumps(res, indent=2, default=str))
        print(f"  -> {out_dir / (name + '.json')}  all_match={res['all_trajectories_match_committed']}")
    print(f"\nDONE -> {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
