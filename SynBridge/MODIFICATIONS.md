# SynBridge — QMER-7 Benchmark Modifications & Reproduction Guide

## 1. Upstream Provenance
- **Upstream Repository**: `https://github.com/EDAPINENUT/synbridge`
- **Branch / Commit**: `separate` branch (single-task forward model), commit `9120fefd3ba9e5e9671d1deb5bbd070f52981754`
- **Upstream Code Diff**: **0 lines modified** in the upstream `synflow/` package and `configs/` tree. All QMER-7 adaptations reside cleanly in `qmer7_scripts/`.

---

## 2. Summary of Modifications & Benchmark Integration

We used the upstream single-task forward Discrete Flow Matching (`get_vae_diffusion`) model from the `separate` branch without modifying its neural modules. To adapt SynBridge cleanly to explicit-H elementary reactions on QMER-7 without target leakage, we added `qmer7_scripts/`:

| File (under `qmer7_scripts/`) | Exact Change & Rationale |
|---|---|
| `integration_v1/qmer.py` | **Explicit-H Kekulé Encoding & `NoImplicit` Decoder**: (1) Encodes QMER-7 reactants strictly via `../shared/r_only_adapter.py` with explicit H retained, `Chem.Kekulize(mol, clearAromaticFlags=True)`, 6 neighbor bond slots per atom, `aromas=[0]*n`, and `max_atoms=192`. Achieves 99.99982% (2,808,773/2,808,778) exact train reconstruction and 100.0% on ID val/test, OOD-size, and OOD-element. (2) Re-implements `decode(...)` with `a.SetNoImplicit(True)` and `public.canonical_graph(mol)` so explicit-H multi-fragment products sanitize and canonicalize faithfully without implicit-H backfilling. |
| `integration_v1/shards.py`, `prepare_eval.py`, `score.py`, `verify_ready.py` | Sharded `.npz` cache builder replacing monolithic pickle loading, plus strict R-only whole-system multi-label scoring (replacing upstream `test.py` which accepted extra fragments via substring/fragment containment). |
| `train_ddp.py` & `resolved.json` | **Shallow-Width / Noise-Schedule Configuration & 8-GPU DDP Trainer**: Trains the forward discrete flow-matching model (`sigma_max=1.0`, `shallow_s10` configuration stored verbatim inside every checkpoint's `state["identity"]["config"]`, ~19.78M parameters) across 8× L40S GPUs (`local_batch=64`, `global_batch=512`, 200 epochs with early-stopping patience 10 on full-val loss, `seed` $\in \{2025, 2026, 2027\}$). |
| `full_test/{infer.py,protocol.py,score_full.py,select_checkpoint.py}` | **R-only 128-Draw Full Evaluation**: Calls `model.sample(data, sample_steps=100, mode='forward')` strictly on source-only tensors (`assert not any(k.startswith('product_') for k in data)`), 128 draws per query, decoded via `qmer.decode` and scored on ID test, OOD-size, and OOD-element. |

---

## 3. Final Training Hyperparameters & Checkpoints

All 3 seeds were trained from scratch on QMER-7-2M (2,808,778 directed rows) on 8× NVIDIA L40S GPUs (`global_batch=512`, `5,486` steps/epoch, up to 200 epochs, `sigma.max=1.0`, `patience=10`). Exact resolved model & optimizer config is embedded inside each checkpoint (`state["identity"]["config"]`) and duplicated in [`qmer7_scripts/resolved.json`](./qmer7_scripts/resolved.json). Best checkpoint per seed was selected by minimum full-validation flow-matching loss (`best_val_loss.pt`).

| Seed | Checkpoint Path (relative to `SynBridge/`) | Size | SHA-256 |
|---|---|---|---|
| 2025 | `checkpoints/seed_2025/best_val_loss.pt` | 76 MB | `e29a518549d16bc4e81e3849309863cafb009a9f055bf7e255e8983ad663f430` |
| 2026 | `checkpoints/seed_2026/best_val_loss.pt` | 76 MB | `1b83ff2209874172165a52853cb5beebde90886fa71b0fe69b5de466bd91a142` |
| 2027 | `checkpoints/seed_2027/best_val_loss.pt` | 76 MB | `4f1d6c25a42349db4e68cd2dc5312ab74f287feec4865f687785a3e4083dbf05` |

**Verified Full-Dataset Performance (128 draws × 100 flow steps, mean ± s.d. across 3 seeds)**:
- **ID test** ($N=73{,}720$): Hit@1 `36.05 ± 0.05%`, Hit@10 `75.66 ± 0.17%`, Hit@50 `87.82 ± 0.09%`, MacroRecall@10 `48.17 ± 0.18%`
- **OOD-size** ($N=20{,}000$): Hit@1 `11.70 ± 0.26%`, Hit@10 `37.41 ± 0.41%`, Hit@50 `49.86 ± 0.44%`
- **OOD-element** ($N=20{,}000$): Hit@1 `6.78 ± 0.74%`, Hit@10 `25.05 ± 2.81%`, Hit@50 `34.13 ± 4.72%`

---

## 4. Environment & Exact Package Versions

- **Python**: `3.12`
- **PyTorch / CUDA**: `torch==2.6.0` (CUDA 12.4, tested on NVIDIA L40S)
- **RDKit (pinned)**: `rdkit==2026.3.1`
- **Core Packages** (see [`requirements.txt`](./requirements.txt)):
  - `omegaconf==2.3.0`, `antlr4-python3-runtime==4.9.3`, `numpy==1.26.4`, `scipy==1.18.1`, `pandas==3.1.1`, `joblib==1.6.0`, `pillow==12.3.0`, `tqdm==4.70.1`, `PyYAML>=5.1.0`

---

## 5. How to Run

### A. Public 3k Inference & Evaluation (Recommended Verification)
`infer_3k.py` loads `checkpoints/seed_<SEED>/best_val_loss.pt`, iterates from index 0 over every query in `queries.jsonl` (strictly R-only, 128 draws × 100 flow steps), decodes via explicit-H `qmer.decode`, and ranks unique valid candidates by descending draw frequency:

```bash
# Run from inside SynBridge/ after installing requirements.txt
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
Expected `QMER-7-random3k` reference Hit@10 (from archived full-dataset GPU runs, mean ± s.d., 3 seeds): ID `75.67 ± 0.15%`, OOD-size `34.57 ± 0.78%`, OOD-element `22.40 ± 3.06%`.
- *Sampling trajectory note*: Archived `qmer7_scripts/full_test/infer.py` seeded draws using each query's sorted full-split index and padded batches to a fixed length of 192 on GPU, whereas standalone `infer_3k.py` seeds by 3k row index and pads compactly to the current molecule's atom count. Both are valid R-only 128-draw runs, so minor stochastic sampling variance (especially in multi-label Recall@50 or on CPU vs. GPU) is expected relative to the archived full-dataset 3k subset.

### B. Full QMER-7-2M Training from Scratch (Requires Full 2.81M Dataset)
```bash
export SYNBRIDGE_ROOT="$(pwd)"
export QMER_ID_DIR=/path/to/qmer7_splits
export QMER_OOD_DIR=/path/to/reaction_qm_ood
export PYTHONPATH="$SYNBRIDGE_ROOT:$SYNBRIDGE_ROOT/qmer7_scripts:$SYNBRIDGE_ROOT/qmer7_scripts/integration_v1"
# 1. Prepare validation gold & inputs (writes eval_v1/val.gold.jsonl.gz and eval_v1/val.inputs.jsonl):
python qmer7_scripts/integration_v1/prepare_eval.py
# 2. Build sharded .npz caches under id_cache_all_rows_v1/ using qmer.py encoding (packed/unpacked via shards.py).
# 3. Point train_ddp.py to your cache & validation subset paths (or use defaults) and launch 8-GPU DDP training:
export SYNBRIDGE_CACHE_DIR="$SYNBRIDGE_ROOT/id_cache_all_rows_v1"
export SYNBRIDGE_VAL_SUBSET="$SYNBRIDGE_ROOT/eval_v1/val1024.inputs.jsonl"
export SYNBRIDGE_VAL_GOLD="$SYNBRIDGE_ROOT/eval_v1/val.gold.jsonl.gz"
# (Set SYNBRIDGE_SKIP_DIGEST=1 if using a newly sampled val1024 subset rather than the frozen QMER-7 subset.)
bash qmer7_scripts/launch.sh 2025
```
