# GPTQ vs. round-to-nearest quantization on OPT-125M and OPT-1.3B

Course project, COE749 Advanced Large Language Models, Lebanese American University, Fall 2026.
Author: Nassif Riachi. Instructor: Dr. Samer Said Saab Jr.

**Research question.** How much does GPTQ improve on round-to-nearest (RTN) quantization at 3 and 4 bits, and how does that improvement depend on the calibration data and the column order?

## Repository contents

| Path | Content |
|---|---|
| `notebooks/GPTQ_experiments.ipynb` | The complete experiment notebook for Google Colab, stages 1–6 (setup and tests, baselines, GPTQ, calibration, column order, exports and figures) |
| `src/gptq_core.py` | Quantization grid, RTN, Hessian accumulation, GPTQ for one layer, column orders, reconstruction errors, storage estimate |
| `src/gptq_data.py` | Data sources, calibration and evaluation splits, calibration sampling, overlap checks |
| `src/gptq_pipeline.py` | Model loading, perplexity evaluation, whole-model RTN and GPTQ, timing and memory, run logging |
| `results/tables/` | Result tables T1–T8 (CSV), all runs, provenance (revisions, environments, code versions), test summary |
| `results/figures/` | Figures F1–F6 (PNG and PDF) |
| `results/tests/` | Test outputs: unit test, end-to-end checks, environment check, data overlap check |
| `results/raw/` | Raw run log, per-layer errors, the configuration of every run (`configs.jsonl`), pinned revisions, session environments |

The notebook writes the three `src/` files itself (`%%writefile` cells), so it runs on its own. The files in `src/` are identical copies for reading.

## What is implemented

- **GPTQ, Algorithm 1 of Frantar et al. (ICLR 2023):** fixed column order, lazy batch updates in blocks of 128 columns, 1% dampening of the Hessian diagonal, and the Cholesky form of the inverse Hessian. The Hessian H = 2XXᵀ is accumulated from the calibration inputs of each layer.
- **Model-level procedure:** each transformer block is processed in turn. Its six linear layers (q, k, v, out projections, fc1, fc2) are quantized using inputs that come from the already quantized previous blocks, as in the authors' `opt_sequential`.
- **RTN on the same grid:** per-output-row asymmetric min–max grid, 3 or 4 bits, no grouping. GPTQ and RTN differ only in how weights are rounded.
- **Column-order variants:**
  - **act-order** (columns with the largest Hessian diagonal first) is a later addition to the authors' repository, not part of the paper.
  - **random order** is a control.
- **Not used:** grouping (group size −1 throughout), static groups, `--true-sequential`, packed low-bit kernels.

## Verification

The reference is [IST-DASLab/gptq](https://github.com/IST-DASLab/gptq) at commit `2d65066eeb06a5c9ff5184d8cebdf33662c67faf`. The notebook downloads it at run time for the tests only; it is not redistributed here. All tests below passed on a Tesla T4 (`results/tables/tests_summary.csv`).

- **Unit test (cell 1.3):** single layers of four shapes, the same inputs through both implementations. 26/26 GPTQ cases (including act-order) and 6/6 RTN cases were bit-identical.
- **End-to-end tests (cells 3.1 and 5.4a):** the authors' `opt_sequential` and this pipeline on the full OPT-125M with the same 128 calibration segments. All 72 quantized weight matrices were bit-identical at 3 and 4 bits, both with fixed order and with act-order.
- **Environment check (cell 6.0):** Colab updated `transformers` from 5.22.1 to 5.23.0 during the project, and the code had small bookkeeping changes. Re-running a stored configuration with the new library and code reproduced all four perplexities bit for bit.
- **Data overlap:** documents present in both the calibration and the evaluation part were removed from evaluation (38 for PubMed, 0 for code).
- **Reproduction of the paper:**
  - On WikiText-2, FP16 and RTN match Table 3 to within 0.1%. GPTQ is within −2.2% to +3.9%.
  - For OPT-125M, the paper's GPTQ values lie inside the range of our three calibration draws. For OPT-1.3B at 3 bits, the paper's value is 0.7% below our best draw.
  - The C4 values of Table 11 are reproduced (within 0.4% on OPT-125M) only with the authors' later C4 evaluation protocol (`--new-eval`), not the original one.

## Results

All numbers are perplexities from simulated quantization (see the measurement protocol below). GPTQ uses the paper's setting unless stated otherwise: 128 C4 calibration segments of 2,048 tokens, calibration seed 0, fixed order.

### 1. GPTQ vs. RTN

WikiText-2 perplexity; the paper's Table 3 values are in parentheses.

| Setting | OPT-125M | OPT-1.3B |
|---|---|---|
| FP16 | 27.65 (27.65) | 14.63 (14.63) |
| RTN 4-bit | 37.28 (37.28) | 48.19 (48.17) |
| GPTQ 4-bit | 31.33 (31.12) | 15.71 (15.47) |
| RTN 3-bit | 1,276.95 (≈1.3e3) | 13,345.57 (≈1.3e4) |
| GPTQ 3-bit | 52.68 (53.85) | 21.78 (20.97) |

- **GPTQ beats RTN in all 16 comparisons** (2 models × 2 bit widths × 4 evaluation sets: WikiText-2, C4, Python code, PubMed).
- **At 4 bits, GPTQ removes most of RTN's perplexity increase over FP16:** 54–65% of it on OPT-125M and 89–97% on OPT-1.3B.
- **At 3 bits, RTN collapses** (perplexity 92 to 13,346), while GPTQ stays at 1.3–2.1× the FP16 perplexity.

![Perplexity of FP16, RTN and GPTQ](results/figures/F1_core_perplexity.png)

### 2. Calibration data

- **Domain:** calibrating on the evaluation domain itself gives the lowest perplexity in all 12 columns of the three grids. A mismatched calibration domain costs:
  - +11.8% to +77.3% for OPT-125M at 3 bits
  - +8.3% to +47.7% for OPT-1.3B at 3 bits
  - +1.6% to +8.6% for OPT-125M at 4 bits

  Python code is the most domain-specific source in both directions. C4 has the lowest average penalty on the other domains in every grid.
- **GPTQ never fell below RTN** in any of the 48 domain combinations. The worst 4-bit case (code calibration, WikiText-2 evaluation) still removes 41% of RTN's increase over FP16.
- **Amount** (8, 32, 128 and 512 segments; OPT-125M, 3-bit):
  - **Returns diminish:** going from 128 to 512 segments improves natural-text perplexity by only 1.5–3.1%. Code keeps improving (−12.1%).
  - **Cost:** statistics collection and propagation grow linearly with the amount, while the GPTQ solves stay at about 28–32 s. Preparation time grows from 31 s to 214 s and peak GPU memory from 0.8 to 4.0 GB.
- **Calibration draw:** with everything else fixed, three calibration seeds give perplexities spanning 1.0–8.9% (OPT-125M, 3-bit), 0.9–2.0% (OPT-125M, 4-bit) and 0.6–5.7% (OPT-1.3B, 3-bit) of the mean.

![Calibration domain](results/figures/F2_calibration_domain.png)
![Calibration amount](results/figures/F3_calibration_amount_OPT-125M_3bit_c4.png)
![Cost of calibration amount](results/figures/F4_calibration_cost_OPT-125M_3bit_c4.png)

### 3. Column order

- **Act-order's effect depends on model size.**
  - **OPT-1.3B:** it lowers perplexity by 4.9–5.3% at 3 bits (larger than the calibration-draw spread on 3 of 4 evaluation sets; one draw) and by 0.9–2.0% at 4 bits.
  - **OPT-125M:** it is worse on WikiText-2, C4 and PubMed in all 6 paired comparisons per set (3 calibration draws × 2 bit widths): on average +3.4% to +7.2% at 3 bits and +1.2% to +2.8% at 4 bits. It is better on code at 3 bits in 3 of 3 draws.
- **Random order is consistently worse than the natural order on OPT-125M:** +4.6% to +22.3% at 3 bits and +2.9% to +6.3% at 4 bits.
- **GPTQ's own layer-wise objective does not predict these effects on OPT-125M.** Act-order lowers the summed layer loss by 13–15% yet raises perplexity, and random order leaves it almost unchanged.
- **Cost:** act-order adds 4–7% to the solve time.

![Column order](results/figures/F5_column_order.png)

### 4. Per-layer errors

On 12 layers, with held-out inputs, GPTQ's weights end up further from the originals than RTN's: 1.24–3.0× the relative weight error, median about 1.33×. Yet GPTQ's layer outputs are much closer to the originals: 0.009–0.86× the relative output error, median about 0.5×. This is GPTQ's objective made visible: it minimizes the output error ‖WX − ŴX‖², not the weight error.

![Per-layer errors](results/figures/F6_layer_errors.png)

### 5. Cost and estimated storage

| Model | Method | Preparation time (T4) | Peak GPU memory, preparation | Estimated bits per parameter, 4-bit / 3-bit |
|---|---|---|---|---|
| OPT-125M | RTN | 0.04–0.17 s | 0.37 GB | 7.88 / 7.20 |
| OPT-125M | GPTQ | 73.5–73.7 s | 1.61 GB | 7.88 / 7.20 |
| OPT-1.3B | RTN | 0.41 s | 3.19 GB | 4.99 / 4.07 |
| OPT-1.3B | GPTQ | 569.2–569.5 s | 6.53 GB | 4.99 / 4.07 |

- **Where GPTQ's time goes:** most of it is collecting statistics. For OPT-1.3B that is 330 s of statistics collection, 160 s of solves and 79 s of propagation.
- **Why OPT-125M stays near 7–8 bits per parameter:** the embeddings and other unquantized parts stay in FP16, which keeps the whole small model at 7–8 bits even when its linear layers use 3–4 bits.

## Measurement protocol

- **Perplexity:** the authors' `opt_eval` protocol. The held-out token stream is cut into non-overlapping 2,048-token windows, and perplexity is the exponential of the mean next-token cross-entropy.
- **Evaluation sets:**
  - WikiText-2 test split
  - C4 validation, 256 windows; also the later "new" protocol
  - Python code: second half of `codeparrot/codeparrot-clean-valid`
  - PubMed abstracts: test file
- **Calibration data** is drawn from parts that are disjoint from the evaluation data.
- **Simulated quantization:** weights are rounded to the low-bit grid and stored back in FP16, and the model runs in FP16.
  - Nothing is packed and no low-bit kernel is used, so **no compression or inference speed-up is measured**.
  - Storage figures are estimates: b bits per weight, plus an FP16 scale and a b-bit zero point per row, plus all unquantized parameters at 16 bits.
- **Preparation time:** wall-clock time with GPU synchronization at each boundary, split into statistics collection, GPTQ solves and propagation through the quantized block. Loading the calibration data is excluded.
- **Peak GPU memory:** peak memory allocated by PyTorch, measured separately for preparation and for evaluation.
- **Reconstruction errors:** relative weight error ‖W − Ŵ‖²/‖W‖² and relative layer-output error ‖(W − Ŵ)X‖²/‖WX‖² on 12 layers (q_proj, out_proj, fc1, fc2 in the first, middle and last block). X comes from the first 4 WikiText-2 test windows passed through the FP16 model.
- **Reproducibility:**
  - Model and dataset revisions are pinned on first use.
  - Seeds are fixed, CUDA is in deterministic mode with TF32 off, and every run's configuration is saved.
  - Every session's software and GPU are recorded, and each result row carries a fingerprint of the code version (`results/tables/provenance_*.csv`).

## How to run

1. Open `notebooks/GPTQ_experiments.ipynb` in Google Colab (File → Open notebook → GitHub, then paste this repository's URL).
2. Select a T4 GPU runtime. The free tier works.
3. Run the notebook stage by stage. Each stage starts with a table of its cells and time estimates.
4. Results are written to Google Drive under `MyDrive/gptq_project/`.
   - Finished runs are skipped, so a disconnected session can resume.
   - In a new session, rerun cells 1.1, 1.2, 1.4, 2.1 and 2.2 before continuing.
5. Stage 6 regenerates every table and figure in `results/` from the saved runs. It needs no GPU.

The results in this repository come from a Tesla T4 with Python 3.13.16, torch 2.14.1+cu130, transformers 5.22.1 (5.23.0 for 3 runs) and datasets 4.8.5.

## Citation

```bibtex
@article{frantar-gptq,
  title={{GPTQ}: Accurate Post-training Compression for Generative Pretrained Transformers},
  author={Elias Frantar and Saleh Ashkboos and Torsten Hoefler and Dan Alistarh},
  year={2022},
  journal={arXiv preprint arXiv:2210.17323}
}
```

## License

Apache License 2.0, the same license as the reference implementation. See `LICENSE` and `NOTICE`.

## AI assistance

The code and documentation were developed with the help of an AI assistant (Claude, Anthropic). All experiments were run and checked by the author.
