# Jigsaw Stage 3B-1 v1 — recorded deviations (preserved unchanged)

These are the **preliminary** Stage 3B-1 S2/S3 results. They are preserved for
provenance and are **superseded** by the corrected v2 run in
`results/step3b_jigsaw_threat/` (and documented in `docs/EXPERIMENT_LOG.md`).

## Deviation 1 — S3 cold-start composition bug
In v1, during the cold-start phase (before both classes are acquired), **S3 took
all 25 picks from the frozen query-similarity order**, i.e. it behaved like S2
until both classes were seen. The frozen Step-3B protocol requires S3 to use
**19 query-guided + 6 uniform-random** in *every* full batch, including cold
start.

Impact: at `threat`'s extreme rarity, cold start can span several batches
(q1/q2 found 0 positives in the first 100 query-ranked rows), so v1 S3 and S2
were identical for a larger prefix than intended, understating S3's exploration.
Fixed in `src/sampling/feedback_samplers.py` (D-031); verified by
`tests/test_feedback_samplers.py::test_s3_coldstart_19_6_composition`.

## Deviation 2 — confidence-interval statistic mismatch
v1 reported an S3−S2 point estimate **averaged over 10 S3 seeds**, but its
bootstrap CI used **only S3 seed 0**. The point estimate and the interval
therefore described different statistics.

Fixed with a two-level bootstrap (`src/evaluation/bootstrap.py`, D-032): the
statistic is `mean_over_10_S3_seeds(AP) − deterministic_S2_AP` on **shared,
paired** stratified test resamples, resampling the 10 seeds with replacement.

## v1 headline numbers (for the record — DO NOT reuse as findings)
S3−S2 ITT AP @1000 (v1): q1_plain −0.016, q2_intent −0.012, q3_direct −0.006.
These reflect the bug above and the seed-0-only interval; use v2 instead.

## Files
- `summary.json`, `acquisition_histories.json` — unchanged copies of v1.
- `raw_trajectories.json` — unchanged copy (gitignored; large, regenerable).
