# Errata for `docs/PROTOCOL.md`

`docs/PROTOCOL.md` is kept byte-identical to the version used for the runs. Every saved result records its SHA-256
(`provenance.protocol_sha256` in `results/*/summary.json`), so the file cannot be edited without breaking that link.
This note corrects one statement in it.

| Location | Statement in PROTOCOL.md | Correction |
|---|---|---|
| §2, sampler table, row S3 | "Greedy relevance feedback + 25% reserved random exploration" | The implementation reserves **6 of every 25 labels (24%)** for uniform random exploration and takes the other 19 greedily (`S3ExploreBalanced._n_explore` returns 6 and the batch size is 25 in `src/sampling/feedback_samplers.py`). |

All S3 results in `results/` and `docs/RESULTS_PACKAGE.md` were produced by the implementation, so they use 24%. The sampler
code and the saved results are unchanged. The same table lists S1 to S4 as "planned"; S4 was never built, and S1 to S3 and
FAST-LTS were implemented and run as described in `README.md`.
