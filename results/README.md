# Results

Produced by stage 6 of the notebook from the 57 runs (Tesla T4, 28 Nov - 3 Dec 2026).

| Folder | Content |
|---|---|
| `tables/` | T1 core perplexity, T2 cost, T3 storage estimate, T4 per-layer errors, T5 calibration domain, T6 calibration amount, T7 calibration-seed variability, T8 column order; `all_runs.csv`; provenance tables (model and dataset revisions, software environments, code versions); `tests_summary.csv` |
| `figures/` | F1-F6 as PNG and PDF (the README shows the PNGs) |
| `tests/` | Unit test report, end-to-end checks (fixed order and act-order), environment check, GPU mismatch diagnosis, calibration/evaluation overlap check |
| `raw/` | `runs.csv` (one row per run and evaluation set), `layer_errors.csv`, `status.json`, the full configuration of every run (`configs.jsonl`, one line per run), pinned revisions and session environments (`meta/`) |

All perplexities come from simulated quantization (weights rounded to the grid and stored in FP16). Storage figures are estimates; no packed storage or inference speed was measured.
