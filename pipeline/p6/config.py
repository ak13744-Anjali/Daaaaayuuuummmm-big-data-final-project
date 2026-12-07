"""Experiment configuration. One frozen object per study; its hash is written into every run manifest."""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field


@dataclass(frozen=True)
class PredicateSpec:
    key: str                      # "jigsaw/threat"
    description: str              # natural-language predicate handed to the teacher (the AI.IF prompt)
    expected_rate: tuple          # (lo, hi) sanity range for the gold positive rate of the whole dataset
    grouped: bool = False         # split by group: CUAD contract, SciFact claim
    role: str = "needle"          # "anchor" (reproduces Chung) or "needle" (rare-positive regime)


PREDICATES = {
    "jigsaw/toxic": PredicateSpec(
        "jigsaw/toxic",
        "The comment is toxic: rude, disrespectful, or likely to make someone leave a discussion.",
        (0.090, 0.101), role="anchor"),           # 15,294 / 159,571 = 9.58%
    "jigsaw/threat": PredicateSpec(
        "jigsaw/threat",
        "The comment contains a threat of violence or harm against a person or group.",
        (0.0025, 0.0035)),                        # 478 / 159,571 = 0.30%
    "jigsaw/identity_hate": PredicateSpec(
        "jigsaw/identity_hate",
        "The comment attacks or demeans people based on an identity such as race, religion, gender, or sexual orientation.",
        (0.0080, 0.0096)),                        # 1,405 / 159,571 = 0.88%
    "civil/toxicity": PredicateSpec(
        "civil/toxicity",
        "The comment is toxic: rude, disrespectful, or likely to make someone leave a discussion.",
        (0.04, 0.12), role="anchor"),             # soft label >= 0.5; freeze observed value on first run
    "civil/threat": PredicateSpec(
        "civil/threat",
        "The comment contains a threat of violence or harm against a person or group.",
        (0.0005, 0.01)),
    "cuad/clause": PredicateSpec(
        "cuad/clause",
        "<filled after the clause is chosen in step 2: the CUAD category definition, verbatim>",
        (0.005, 0.06), grouped=True),
    "scifact/evidence": PredicateSpec(
        "scifact/evidence",
        "The abstract contains evidence that supports or refutes the claim.",
        (0.002, 0.03), grouped=True),             # over top-K candidate pairs, not the full cross product
}


# Main study (decided 2026-11-19). jigsaw/identity_hate only if budget remains; civil/threat unused.
STUDY_PREDICATES = ("civil/toxicity", "jigsaw/toxic", "jigsaw/threat", "cuad/clause", "scifact/evidence")
STUDY_USD_CAP = 60.0
FIRST_RUN = "jigsaw/threat"   # run to the C5 teacher pilot first

# Ablations (decided 2026-11-19), each on jigsaw/threat unless noted
ABLATIONS = {
    "lts_yield": {"ts_reward": "yield"},     # label-free LTS: no gold dev set needed
    "lts_k20": {"n_clusters": 20},
}


@dataclass(frozen=True)
class ExperimentConfig:
    # --- budgets (LLM label requests per arm) ---
    seeds: tuple = (0, 1, 2, 3, 4)
    budgets: tuple = (250, 500, 1000, 2000)       # nested: evaluated as snapshots of one trajectory per seed
    seed_batch: int = 100                         # shared random seed batch, identical across arms for a seed
    batch: int = 50                               # labels per adaptive round -> 38 rounds to 2,000
    # --- splits ---
    split_seed: int = 13
    test_frac: float = 0.20
    dev_pos: int = 150                            # gold dev set (LTS reward validation + teacher pilot)
    dev_neg: int = 850
    pilot_pos: int = 100                          # teacher pilot, a subset of dev
    pilot_neg: int = 400
    test_llm_pos: int = 300                       # enriched test subsample labelled once by the teacher
    test_llm_neg: int = 1700
    # --- clustering (LTS) ---
    n_clusters: int = 10                          # decided 2026-11-19: 38 rounds / K=10 = 3.8 pulls per cluster; K=20 is an ablation
    cluster_seed: int = 0
    # --- LTS Thompson sampling ---
    ts_alpha: float = 1.0
    ts_beta: float = 1.0
    ts_decay: float = 0.99                        # LTS Algorithm 1 delta
    ts_max_pos_frac: float = 0.5                  # "positives prioritised up to a maximum"
    ts_reward: str = "improve"                    # "improve" (LTS) or "yield" (label-free ablation)
    ts_val_metric: str = "ap"                     # "ap" (prevalence-weighted average precision) or "f1" (LTS literal)
    ts_baseline: float = 0.5                      # LTS initial baseline score
    ts_fill: str = "cluster"                      # "cluster" (LTS literal) or "global": non-prioritised slots drawn pool-wide
    # --- Chung-style stratified AL ---
    al_minority_frac: float = 0.5                 # share of each batch drawn from the predicted-positive stratum
    # --- student (identical across arms) ---
    lr_C: float = 1.0
    # --- gate (Chung Definition 4.1) ---
    gate_t: float = 0.1
    extra: dict = field(default_factory=dict)

    def validate(self) -> None:
        b0, b = self.seed_batch, self.batch
        for B in self.budgets:
            assert B >= b0 and (B - b0) % b == 0, f"budget {B} unreachable with seed_batch={b0}, batch={b}"
        assert list(self.budgets) == sorted(self.budgets), "budgets must be ascending"
        assert self.pilot_pos <= self.dev_pos and self.pilot_neg <= self.dev_neg, "pilot must fit inside dev"
        assert self.ts_reward in ("improve", "yield") and self.ts_val_metric in ("ap", "f1")
        assert self.ts_fill in ("cluster", "global")
        assert 0 < self.ts_decay <= 1 and 0 <= self.ts_max_pos_frac <= 1 and 0 <= self.al_minority_frac <= 1

    def hash(self) -> str:
        return hashlib.sha256(json.dumps(asdict(self), sort_keys=True, default=str).encode()).hexdigest()[:12]
