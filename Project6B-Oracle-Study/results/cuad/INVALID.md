# results/cuad/ — SUPERSEDED AND INVALID

The Dec-6 review (`Project 6B Review of CUAD, Timing, Teacher and Chung
Artifacts`) found two defects that invalidate **every** number in this
directory. Do NOT cite any result here.

1. **Wrong CUAD kind labels.** The loader mapped categories by substring-matching
   the question *text*. CUAD's "Competitive Restriction Exception" question text
   names all three frozen kinds as carve-outs, so its expert spans were wrongly
   counted as **No-Solicit Of Customers**. That inflated No-Solicit from the true
   **36** pool positives to 118; pool union positives were 408 instead of **384**,
   test union 229 instead of **218**. Fixed in `src/data/cuad.py` by matching the
   exact question-id suffix (`qa["id"].split("__")[-1]`), so the exception maps to
   no kind.

2. **Wrong prevalence for F1_π.** The frozen protocol evaluates deployment F1 at
   the natural **pool** prevalence (2.383%). This run used the **test** prevalence
   (2.871%) and mislabeled it "F1_π". At pool prevalence the median S2 F1_π@1000
   is **0.2465 < 0.25**, so CUAD is **ineligible** and H2 is **NOT TESTED** — the
   earlier "H2 FAIL 0/3" / "eligible" statements are withdrawn.

The corrected rerun is in **`results/cuad_v2/`** (same passages, contract split
and cached embeddings; corrected labels + pool-prevalence F1_π). Use that.
