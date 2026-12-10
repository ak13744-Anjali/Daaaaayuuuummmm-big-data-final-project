# Evidence logs

Logs from earlier verification runs of the oracle study, kept as recorded. Scratch paths and user names were replaced by placeholders.

| Path | Shows |
|---|---|
| `clean_checkout/` | Runs from a fresh clone: environment, input checksums, claim check, cold 20NG regeneration, cold CUAD v2 regeneration, cache-backed 20NG/Jigsaw/Civil runs |
| `round2/01_*`, `round2/02_*` | Environment and claim checks; extraction and verification of the cache archive |
| `kmeans_*`, `partition_sensitivity_*`, `civil_bootstrap_cold_kmeans_refit_round1.json` | Civil k-means partition sensitivity of the FAST-LTS results (`kmeans_diag*.py` are one-off diagnostics) |
| `negative_test_tampered_claims.txt` | The claim checker rejecting a tampered artifact |

Test counts printed in these logs refer to the original development suite, which also tested teacher code that is not part of this repository.
