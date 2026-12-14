# NERF — QMER-7 Benchmark Modifications & Reproduction Guide

## 1. Upstream Provenance
- **Upstream Repository**: `https://github.com/20171130/NERF.git`
- **Base Commit**: `58b6791` ("updated README about topk sampling")
- **Upstream Code Diff**: **0 lines modified** in the 8 upstream Python files (`model.py`, `layer.py`, `dataset.py`, `config.py`, `optimization.py`, `preprocess.py`, `utils.py`, `main.py`). All adaptations are implemented as clean, auditable overlay modules under `qmer7_scripts/`.

---

## 2. Summary of Modifications & Benchmark Integration

We retained the exact upstream `MoleculeVAE` architecture (`dim=256`, `depth=6`, `dropout=0.1`, element vocab size 100), non-autoregressive edge-prediction head, and VAE loss. Four minimal protocol adaptations were required for explicit-H elementary reaction prediction on QMER-7:

| File (under `qmer7_scripts/`) | Exact Change & Rationale |
|---|---|
| `audit.py`, `pipeline.py`, `cache_val.py` | **Explicit-H (`NERF-allH`) Graph Construction & R-only Contract**: Builds `MoleculeVAE` node/edge tensors strictly from the canonical explicit-H reactant graph (`../shared/r_only_adapter.py`) without collapsing H atoms, preserving $\mathrm{H}_2$ and H-transfer elementary reactions. Product alignment uses `align_archived_pair` for training supervision only; test/OOD inference consumes R-only inputs. |
| `allh_decoder_explicit.py` | **Explicit-H Serialization Decoder (`allh_decoder_explicit`)**: Dynamically wraps upstream `utils.result2mol` with two exact changes: (1) `a.SetNoImplicit(True)` when creating every atom; (2) `Chem.MolToSmiles(mol, allHsExplicit=True)` so under-coordinated heavy atoms serialize in bracket notation (e.g. `[O]`) rather than bare organic-subset symbols that RDKit would silently backfill with implicit hydrogens upon re-parsing. Upstream `utils.py` stays byte-identical. |
| `common.py`, `train.py`, `evaluate.py` | **Fixed KL Weight ($\beta = 0.1$) & Deterministic Multi-Seed Training**: Replaces upstream adaptive $\beta$-annealing (which caused posterior collapse on QMER-7's multi-product elementary reactions) with fixed $\beta = 0.1$ throughout 300 epochs (`batch_size=512`, `peak_lr=1e-4`, `warmup_steps=5000`, `WarmupLinearSchedule`, FP32 with TF32 disabled, `CUBLAS_WORKSPACE_CONFIG=:4096:8`, `seed` $\in \{2025, 2026, 2027\}$). Saves full resumable epoch checkpoints + exact RNG state. |
| `single07/run_single07_4gpu.py` | **Final Sampling & Frequency-Ranked Decoding**: Draws 128 stochastic samples per query at single temperature $T = 0.7$ (4 blocks × 32 draws, deterministic per-query SHA-256 seed schedule `sampling_seed=2019`), decodes via `allh_decoder_explicit`, and ranks deduplicated valid whole-system products by descending empirical draw frequency (tie-broken by first occurrence). (Also included: `test/{run.py,score.py}` and `freq_rescore/rescore_freq_3seeds.py` for the multi-temperature `[0.7, 0.91, 1.183, 1.5379]` comparison.) |

---

## 3. Final Training Hyperparameters & Checkpoints

All 3 seeds were trained from scratch on QMER-7-2M (2,808,778 directed rows, `MAX_N=23` explicit-H atoms) for **300 epochs** (`5,486` steps/epoch = `1,645,800` total steps), `batch=512`, `peak_lr=1e-4`, `warmup_steps=5000`, fixed $\beta = 0.1$, FP32 (AMP/TF32 off), 1× NVIDIA L40S. Epoch 300 achieved the minimum full-validation ELBO (`reconstruction_loss + 0.1 * KL`) across all 3 seeds.

| Seed | Checkpoint Path (relative to `NERF/`) | Epoch | Step | Size | SHA-256 |
|---|---|---|---|---|---|
| 2025 | `checkpoints/seed_2025/epoch_300.pt` | 300 | 1,645,800 | 165 MB | `9b89acc20c3e148be59f942e9f7eda4595d95fed5fd5b5eed9c2b16b9e1358ac` |
| 2026 | `checkpoints/seed_2026/epoch_300.pt` | 300 | 1,645,800 | 165 MB | `ae9aedc86be7b554e9edc3664aec2d170860c82bc170deef141048ed493ed663` |
| 2027 | `checkpoints/seed_2027/epoch_300.pt` | 300 | 1,645,800 | 165 MB | `60d195087141306ca9162858b67de3f003693d5e7f287682531495565cfe5c9e` |

**Verified Full-Dataset Performance ($T=0.7$, 128 draws, frequency-ranked, mean ± s.d. across 3 seeds)**:
- **ID test** ($N=73{,}720$): Hit@1 `20.49 ± 0.78%`, Hit@10 `55.93 ± 1.19%`, Hit@50 `71.91 ± 1.02%`, MacroRecall@10 `28.28 ± 1.01%`
- **OOD-size** ($N=20{,}000$): Hit@1 `9.04 ± 0.91%`, Hit@10 `37.77 ± 1.32%`, Hit@50 `55.14 ± 0.62%`
- **OOD-element** ($N=20{,}000$): Hit@1 `7.85 ± 1.33%`, Hit@10 `30.76 ± 2.81%`, Hit@50 `45.17 ± 3.44%`

---

## 4. Environment & Exact Package Versions

- **Python**: `3.10` / `3.12`
- **PyTorch / CUDA**: `torch==2.6.0+cu124` (CUDA 12.4, tested on NVIDIA L40S)
- **RDKit (pinned)**: `rdkit==2026.3.1`
- **Other Core Packages**: `numpy`, `pandas==2.2.3`, `tqdm==4.70.1`, `tensorboard==2.21.0`, `absl-py==2.5.1`
- See [`requirements.txt`](./requirements.txt).

---

## 5. How to Run

### A. Public 3k Inference & Evaluation (Recommended Verification)
`infer_3k.py` loads `checkpoints/seed_<SEED>/epoch_300.pt`, runs single-temperature $T=0.7 \times 128$ draws (4 blocks × 32 draws with exact `query_id`-bound SHA-256 RNG seeding), decodes via `allh_decoder_explicit`, and ranks unique valid candidates by descending draw frequency:

```bash
# Run from inside NERF/ after installing requirements.txt
export CUBLAS_WORKSPACE_CONFIG=:4096:8
python infer_3k.py --seed 2025 --limit 10 \
  --queries ../data/qmer7_random3k/id_test/queries.jsonl \
  --out ./outputs/smoke_id_seed2025.jsonl

# Full 1,000-query split (id_test / ood_size / ood_element; seeds 2025 / 2026 / 2027):
python infer_3k.py --seed 2025 \
  --queries ../data/qmer7_random3k/id_test/queries.jsonl \
  --out ./outputs/id_test_seed2025.jsonl
python ../shared/evaluate_predictions.py \
  --targets ../data/qmer7_random3k/id_test/targets.jsonl \
  --predictions ./outputs/id_test_seed2025.jsonl \
  --out ./outputs/id_test_seed2025_metrics.json
```
Expected `QMER-7-random3k` Hit@10 (mean ± s.d., 3 seeds): ID `58.87 ± 2.06%`, OOD-size `37.47 ± 2.14%`, OOD-element `29.47 ± 3.59%`.

### B. Full QMER-7-2M Training from Scratch (Requires Full 2.81M Dataset)
`qmer7_scripts/common.py` isolates each seed's run artifacts (`CONFIG.json`, `checkpoints/`, `recovery/`, `epochs/`, logs) into `NERF_RUN_DIR` (defaulting to `qmer7_scripts/runs/seed_<NERF_SEED>`) so multi-seed runs never collide with the archived `qmer7_scripts/CONFIG.json` or `test_protocol.json` provenance metadata:
```bash
export QMER_DATA_DIR=/path/to/qmer7_splits
export CUBLAS_WORKSPACE_CONFIG=:4096:8
# Build both train and val explicit-H memmap caches:
python qmer7_scripts/cache_val.py --split train --workers 8
python qmer7_scripts/cache_val.py --split val --workers 8
# Train 300 epochs (fixed beta=0.1) and select best validation checkpoint per seed (all isolated under NERF_RUN_DIR):
NERF_SEED=2025 python qmer7_scripts/train.py && NERF_SEED=2025 python qmer7_scripts/evaluate.py
NERF_SEED=2026 python qmer7_scripts/train.py && NERF_SEED=2026 python qmer7_scripts/evaluate.py
NERF_SEED=2027 python qmer7_scripts/train.py && NERF_SEED=2027 python qmer7_scripts/evaluate.py
```
