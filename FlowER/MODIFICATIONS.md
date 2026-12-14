# FlowER — QMER-7 Benchmark Modifications & Reproduction Guide

## 1. Upstream Provenance
- **Upstream Repository**: `https://github.com/FongMunHong/FlowER.git`
- **Upstream Tag / Commit**: Tag `2.0.0`, commit `00b93aa7f46c266a94d249066edfb1ee833cb1bc`
- **Exact Core Diff Patch**: Included verbatim in [`upstream_core_diff.patch`](./upstream_core_diff.patch) and [`provenance/core_changes.patch`](./provenance/core_changes.patch).

---

## 2. Summary of Modifications vs. Upstream

### A. Scientific / Architectural Modification (Must Be Disclosed in Paper)
QMER-7 contains bidirectional elementary reactions ($R \leftrightarrow P$) where an unconditional bond-electron (BE) matrix trajectory $x_t$ can suffer directional cancellation at intermediate times $t \in (0, 1)$. We applied the minimal conditioning adaptation to disambiguate the starting endpoint:

| File | Exact Change |
|---|---|
| `model/attn_encoder.py` | Added a bias-free linear projection `self.initial_r_projection = nn.Linear(self.rbf.dim, self.d_model, bias=False)` initialized to exact zeros (`nn.init.zeros_`), preserving the upstream RNG stream via `torch.random.fork_rng`. In `forward(src, lengths, bond_matrix, timestep, initial_r_matrix, quantum=None)`, embeds the un-noised initial reactant BE matrix `initial_r_matrix` through `self.rbf` and adds `self.initial_r_projection(initial_r_features)` into `rel_emb`. (An optional `quantum_condition` hook is present in the codebase for ablation studies, disabled with `quantum_enabled=False` in all reported `R-only` benchmark models.) |
| `train.py` | Passes un-noised initial reactant matrix `x0` into `model(y_emb, y_len, xt, t, x0, quantum=quantum)`. Skips `initial_r_projection.*` (and `quantum_condition.*`) during Xavier initialization so the conditioning branch stays strictly zero-initialized at step 0. Records `quantum_enabled` flag in saved checkpoints. |
| `eval_multiGPU.py` | Passes the fixed un-noised `x0_repeated` at every ODE integration step inside `torchdiffeq.odeint_adjoint(...)` so training and inference interfaces match identically. Guards `dist.get_rank()` with `dist.is_available() and dist.is_initialized()` so single-process `infer_3k.py` (`local_rank=-1`) runs without initializing `torch.distributed`. Product `P` never enters inference. |

**Unchanged**: Flow matching objective, $\sigma = 0.15$, `AttnEncoderXL` depth/width/heads (12 layers, 32 heads, $d = 256$, FFN $2048$, ~16.25M params), AdamW optimizer, Noam-like warmup/decay schedule, gradient clipping (`clip_norm=200`), and exact electron/mass conservation decoder.

### B. Engineering & Performance Optimizations (Mathematically Equivalent)
| File | Exact Change |
|---|---|
| `model/attn_encoder.py` | Replaced per-sample Python loop for diagonal assignment with vectorized `out.diagonal(dim1=-2, dim2=-1).copy_(diag)`. |
| `utils/train_utils.py` | Vectorized `param_norm()` and `grad_norm()` via `torch.linalg.vector_norm(torch.stack(...))` to avoid per-parameter host-device synchronization. |
| `utils/data_utils.py` | Added `non_blocking=True` in `ReactionBatch.to(device)`; made multiprocessing worker pool size configurable via `FLOWER_PARSE_WORKERS` (default `16`). |
| `settings.py` | Added environment toggles `FLOWER_QUANTUM` (default `"0"`) and `FLOWER_QUANTUM_CACHE`. |

### C. QMER-7 Data, Training & Evaluation Scripts Added
- `utils/r_only_adapter.py`: Strict reactant-only (`R-only`) explicit-H canonicalization adapter (matching [`../shared/r_only_adapter.py`](../shared/r_only_adapter.py)).
- `benchmark/templates/full_train.py`, `scripts/run_quantum_ablation.py`, `configs/quantum_ablation/r_only.json`: Deterministic multi-seed training launcher (`seed` $\in \{2025, 2026, 2027\}$), 200-epoch schedule, atomic checkpoint saving, fixed validation loss tracking, and `TRAINING_COMPLETED.json` markers.
- `qmer7_scripts/`: Full-validation checkpoint selector (`full_val/evaluate.py`, `finish.py`) and full-dataset 128-draw evaluation suite (`eval_full128/{infer.py,score_chunk.py,set_metrics.py,finalize.py,aggregate.py}`).

---

## 3. Final Training Hyperparameters & Checkpoints

All 3 seeds were trained from scratch on QMER-7-2M (2,808,778 directed rows) under `R-only` (`quantum_enabled=False`) for **200 epochs** (~1.64M steps), `batch_type=tokens_sum`, `train_batch_size=8192`, `lr=7.071e-5`, `warmup_steps=15000`, `weight_decay=0.01`, `dropout=0.0`, `sigma=0.15`, FP32 (no AMP), 1× NVIDIA L40S. Best checkpoint per seed was selected by minimum full-validation flow-matching loss (`val`, 351,080 rows).

| Seed | Checkpoint Path (relative to `FlowER/`) | Selected Step | Size | SHA-256 |
|---|---|---|---|---|
| 2025 | `checkpoints/seed_2025/model.1485000_98.pt` | 1,485,000 | 187 MB | `3fcac9884fe527329c6fc76087eda7b7af01d27482a22329b73be2e154c92092` |
| 2026 | `checkpoints/seed_2026/model.1485000_98.pt` | 1,485,000 | 187 MB | `9c1f3509b82dd759c0659b90f83d2c48ea901265fe776c9cce9ac34cd336770f` |
| 2027 | `checkpoints/seed_2027/model.1470000_97.pt` | 1,470,000 | 187 MB | `b0a08023477c48a52360d9cb0dbd90e0f4670dc457397db30d8a49e1a9e899e0` |

**Verified Full-Dataset Performance (128 draws/query, mean ± s.d. across 3 seeds)**:
- **ID test** ($N=73{,}720$): Hit@1 `41.14 ± 0.14%`, Hit@10 `79.90 ± 0.09%`, Hit@50 `90.05 ± 0.01%`, MacroRecall@10 `53.78 ± 0.07%`
- **OOD-size** ($N=20{,}000$): Hit@1 `10.77 ± 0.92%`, Hit@10 `45.11 ± 2.54%`, Hit@50 `67.91 ± 1.34%`
- **OOD-element** ($N=20{,}000$): Hit@1 `5.43 ± 0.79%`, Hit@10 `23.48 ± 1.18%`, Hit@50 `38.58 ± 1.25%`

---

## 4. Environment & Exact Package Versions

- **OS / Python**: Ubuntu 22.04, Python `3.10.20`
- **PyTorch / CUDA**: `torch==2.4.0` (CUDA 12.1 runtime)
- **RDKit (pinned for all QMER-7 training & scoring)**: `rdkit==2026.3.1` (installed over base FlowER image's `rdkit==2024.3.3`)
- **Core Packages**: `torchdiffeq==0.2.4`, `numpy==1.26.4`, `scipy==1.15.3`, `iteround==1.0.4`, `networkx==3.3`, `matplotlib==3.9.1`, `pillow==12.3.0`, `h5py==3.11.0`
- See [`requirements_qmer7.txt`](./requirements_qmer7.txt) and full base freeze in [`provenance/gpu_pip_freeze.txt`](./provenance/gpu_pip_freeze.txt).

---

## 5. How to Run

### A. Public 3k Inference & Evaluation (Recommended Verification)
```bash
# Run from inside FlowER/ after installing requirements_qmer7.txt
# 10-query smoke test first:
python infer_3k.py --seed 2025 --limit 10 \
  --queries ../data/qmer7_random3k/id_test/queries.jsonl \
  --out ./outputs/smoke_id_seed2025.jsonl
python ../shared/evaluate_predictions.py --allow-partial \
  --targets ../data/qmer7_random3k/id_test/targets.jsonl \
  --predictions ./outputs/smoke_id_seed2025.jsonl

# Full 1,000-query split (repeat for id_test, ood_size, ood_element and seeds 2025/2026/2027):
python infer_3k.py --seed 2025 \
  --queries ../data/qmer7_random3k/id_test/queries.jsonl \
  --out ./outputs/id_test_seed2025.jsonl
python ../shared/evaluate_predictions.py \
  --targets ../data/qmer7_random3k/id_test/targets.jsonl \
  --predictions ./outputs/id_test_seed2025.jsonl \
  --out ./outputs/id_test_seed2025_metrics.json
```
Expected `QMER-7-random3k` reference Hit@10 (from archived full-dataset chunked GPU runs, mean ± s.d., 3 seeds): ID `81.30 ± 0.26%`, OOD-size `44.73 ± 3.51%`, OOD-element `23.07 ± 0.95%`.
- *Sampling & scoring notes*: `infer_3k.py` emits both deduplicated valid/conserved `candidates` and raw draw counts (`raw_draws`, `valid_conserved_draws`) so `shared/evaluate_predictions.py` reports raw draw validity separately from output-candidate validity. Because the archived full-dataset runs seeded each split chunk with `2026 + chunk_index` on GPU while `infer_3k.py` seeds once per standalone 3k run, individual stochastic trajectories can vary slightly from the archived 3k reference subset. In addition, archived `qmer7_scripts/eval_full128/score_chunk.py` includes a Kekulé graph-isomorphism fallback whereas `shared/evaluate_predictions.py` compares unified RDKit `2026.03.1` explicit-H canonical SMILES directly.

### B. Full QMER-7-2M Training from Scratch (Requires Full 2.81M Dataset)
```bash
# 1. One-command conversion of full QMER-7-2M CSV.gz splits into native FlowER text files + PREPARATION.json:
python scripts/prepare_r_only_text.py \
  --split-dir /path/to/qmer7_splits \
  --output /path/to/prepared_flower_text_data
# (For quantum-descriptor ablations, use scripts/prepare_quantum_ablation.py --split-dir ... --h5 ... --output ...)

# 2. Launch fresh 200-epoch training (seed 2025 / 2026 / 2027):
export QMER_FLOWER_DATA=/path/to/prepared_flower_text_data
bash qmer7_scripts/run.sh 2025   # passes --seed 2025 to scripts/run_quantum_ablation.py
# To resume from a checkpoint, invoke scripts/run_quantum_ablation.py with --resume-from <ckpt.pt>.
# Note: benchmark/templates/full_train.py applies plan['ablation'].get('resume_epoch_offset', 120) only when resuming
# (0 for fresh runs from scratch), matching the archived 120->200 epoch extension schedule.
```
