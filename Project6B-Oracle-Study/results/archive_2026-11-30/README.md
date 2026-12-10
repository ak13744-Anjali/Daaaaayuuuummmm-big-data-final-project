# Archive — Nov-30 study snapshot (provenance corrected Dec-5)

This directory preserves the Nov-30 three-dataset S0–S3 study summaries and
acquisition histories.

## Archival error found by the Dec-5 Final Methodological Checkpoint

The first archival pass (Dec-5, earlier) **mislabeled** the summary files. The
files written as `*_summary_1ddc490.json` did **not** contain the corrected
run generated at commit `1ddc490`; they contained the **pre-correction** run
from commit `15884ab` (a dirty tree), which still carries the old ITT-fallback
bug. Evidence:

- Their internal provenance records `git.commit = 15884abd2f…`, not `1ddc490…`.
- They have `itt_fallback_ap = null` (the corrected runs set it: 0.003 Civil,
  0.01 20NG, test-prevalence 0.00294 Jigsaw).
- Buggy S0 ITT values, e.g. **Civil S0 ITT@100 = 0.0539** (and 0.0317 / 0.0169
  at 250 / 500; 20NG 0.250 @100). The corrected values are **0.00398 / 0.00475 /
  0.00542** (Civil) and **0.1796** (20NG @100).

How the mislabeling happened: the summary.json *committed in the tree at commit
`1ddc490`* was itself still the stale `15884ab` content — the ITT-fallback fix
only reached the saved summaries one commit later, at `872113c` ("P0-P4: …
corrected ITT fallback …"), whose summary.json files record internal provenance
`1ddc490` and carry the corrected values. The earlier archival step copied the
summary bytes sitting in the `1ddc490` tree (stale) instead of the corrected
summaries generated at `1ddc490` (which landed at `872113c`).

## Current, corrected contents

| file | provenance (internal) | status |
|---|---|---|
| `step3b_study_{civil,20ng,jigsaw}_summary_1ddc490.json` | git.commit `1ddc490…`, corrected ITT fallback | **authoritative Nov-30 corrected summary** (bytes from the `872113c` tree, which holds the run generated at `1ddc490`) |
| `step3b_study_{civil,20ng,jigsaw}_summary_15884ab_preP0.json` | git.commit `15884ab…`, `itt_fallback_ap=null` | **superseded** — pre-P0-correction run, kept for the record only; do NOT cite |
| `step3b_study_{civil,20ng,jigsaw}_histories_1ddc490.json` | — | acquisition histories; **byte-identical** to the `1ddc490`/`872113c` tree (verified Dec-5), unchanged |

Do not use the `_15884ab_preP0.json` files for any result or figure. They exist
solely to document the error and the difference.
