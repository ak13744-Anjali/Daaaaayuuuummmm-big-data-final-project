# Project 6 pipeline (team Dayummmm)

Start with **[PIPELINE.md](../docs/PIPELINE.md)**. It is the full design: diagram, 8 steps, a checkpoint table per step, plain-language overviews, a jargon glossary, and the decisions we fixed on 2026-11-19. It is Obsidian markdown: the mermaid diagram and the `> [!info]-` callouts render best in Obsidian, and GitHub/VS Code also render them.

## Contents
- `../docs/PIPELINE.md`: the design doc
- `p6/`: the pipeline code (config, data builders, splits, clustering, Gemini teacher + label cache, 3 samplers, loop, eval, checkpoints C0–C7)
- `tests/run_smoke.py`: synthetic dress rehearsal of steps 2–7. No API key needed, ~25 s on CPU
- `tests/test_harness.py`: 7 fault-injection tests (deliberately broken inputs that must be caught)
- `smoke/`: log and summary of the last smoke run. Synthetic data, NOT results

## Quick check
```bash
uv sync                            # from the repo root
cd pipeline
uv run python -m tests.test_harness    # expect: all fault-injection tests passed
uv run python -m tests.run_smoke       # expect: 146 PASS, 0 FAIL
```
The Gemini teacher needs `GEMINI_API_KEY`. The first real run is jigsaw/threat to the C5 teacher pilot (see "How to run" in PIPELINE.md).
