# MEGAN — QMER-7 Benchmark Modifications & Reproduction Guide

## 1. Upstream Provenance
- **Upstream Repository**: `https://github.com/molecule-one/megan.git`
- **Base Commit**: `bd6179e42052521e46728adb2bb80dea6905bf40` (2023-03-07)
- **Additional Documentation**: [`QMER_ADAPTATION.md`](./QMER_ADAPTATION.md) and [`qmer7_scripts/compatibility.patch`](./qmer7_scripts/compatibility.patch).

---

## 2. Summary of Modifications vs. Upstream

The MEGAN graph-edit encoder-decoder architecture (`Megan`, 6-layer encoder, 2-layer decoder, `hidden_dim=1024`, 8 attention heads, `stateful=True`), forward DFS edit ordering, native action types, loss function, Adam optimizer, and beam search remain **unchanged** from upstream. All changes fall into three clean categories:

### A. Explicit-H Elementary Reaction Representation & Wide-Element Vocabulary
| File | Exact Change |
|---|---|
| `src/feat/reaction_actions.py` | Two localized fixes: (1) non-aromatic atom-edit actions do not prematurely index the aromaticity class; (2) bond-order edits synchronize RDKit bond aromaticity flags so explicit-H elementary graphs round-trip without silent aromatic/Kekulé mismatch. |
| `src/qmer/core.py`, `src/qmer/public_adapter.py`, `src/qmer/cache.py`, `src/qmer/scoring.py` | Added explicit-H (`mode="explicit"`, `NoImplicit=True`) forward edit replay and decoding for QMER-7, retaining all mapped H atoms and $\mathrm{H}_2$ fragments (`max_steps=24`, `max_nodes=24`). Expanded the `atomic_num` one-hot table in `prop2oh.json` (`checkpoints/vocab/prop2oh.json`) to cover wide chemical elements (including F, Cl, S, P, Si alongside CHNO) so OOD-element reactants encode without crashing, while keeping all unseen element embeddings strictly untrained (zero OOD leakage). |
| `src/datasets/qmer7.py`, `src/config.py` | Registered the `qmer7` dataset & featurizer keys without altering the frozen train/val/test split. |
| `configs/qmer7_forward.gin` & `checkpoints/vocab/config.gin` | Forward USPTO-MIT-style gin config adapted to `dataset_key="qmer7"`, `featurizer_key="qmer7"`, `reaction_type_given=False`. |

### B. Modern PyTorch / Pandas / TensorBoard Compatibility Fixes
(Recorded in [`qmer7_scripts/compatibility.patch`](./qmer7_scripts/compatibility.patch)):
| File | Exact Change |
|---|---|
| `bin/train.py`, `src/model/utils.py` | Replaced TensorFlow scalar writer with `torch.utils.tensorboard.SummaryWriter` (eliminating TensorFlow runtime dependency while preserving exact scalar names and steps). |
| `bin/train.py`, `bin/eval.py`, `src/feat/megan_graph.py` | Wrapped Pandas boolean Series with `np.asarray(...)` before `np.argwhere(...)` for NumPy/Pandas compatibility. |

### C. Deterministic Seeding, Atomic Epoch Checkpointing & Evaluation Suite
| File | Exact Change |
|---|---|
| `bin/train.py` | Added explicit seeding, strict refusal to silently resume incompatible checkpoints (`resume_schema == 'qmer-epoch-state-v1'`), full RNG/optimizer/scheduler atomic epoch commits via `training_support.epoch_commit`, and saving the first evaluated checkpoint even if exact-path accuracy starts at 0. |
| `qmer_prepare.py`, `qmer_endpoints.py`, `qmer_build_cache.py`, `qmer_predict.py`, `qmer_evaluate.py`, `qmer_regression.py` | End-to-end QMER-7 vocabulary fitting, strict replay/mask validation, sparse cache construction, R-only beam inference, and multi-label scoring. |
| `qmer7_scripts/` | Production multi-seed training workers (`prepare_cache.py`, `train_worker.py`, `training_support.py`, `reference_train.py`) and sharded beam-128 ID/OOD evaluation (`eval/evaluate.py`, `eval/shard_worker.py`, `eval/shard_supervisor.py`). |

---

## 3. Final Training Hyperparameters & Checkpoints

All 3 seeds were trained from scratch on QMER-7-2M (explicit-H `wide_elements` vocab in [`checkpoints/vocab/`](./checkpoints/vocab/)) using `config.gin`:
- `batch_size=64`, `train_samples_per_epoch=160000`, `valid_samples_per_epoch=5000`, `max_n_epochs=200`
- `learning_rate=1e-4`, `megan_warmup_epochs=1`, `gen_lr_factor=0.05`, `gen_lr_patience=6`, `early_stopping=16`
- Selection: Minimum validation loss checkpoint per seed.
- Inference: `beam_size=128`, `max_gen_steps=24`.

| Seed | Checkpoint Path (relative to `MEGAN/`) | Selected Epoch | Size | SHA-256 |
|---|---|---|---|---|
| 2025 | `checkpoints/seed_2025/epoch_0058.pt` | 58 | 113 MB | `9192eebc6edb416f86a8a74850fa52097e2bacc2da47b96b5b67c80fef6f9d4e` |
| 2026 | `checkpoints/seed_2026/epoch_0050.pt` | 50 | 113 MB | `d186762b5a19e0debb9ab7b127031a3a5ebea0ca1d1282d54f88888be9aea986` |
| 2027 | `checkpoints/seed_2027/epoch_0051.pt` | 51 | 113 MB | `0a163e40a305dc5fdf5c7a340592a5bca493d38c05c82875fbba0d0cccdd0942` |

**Essential Auxiliary Files Included**:
- `checkpoints/vocab/all_actions.json` (frozen action vocabulary)
- `checkpoints/vocab/prop2oh.json` (wide-element property one-hot mapping)
- `checkpoints/vocab/config.gin` & `checkpoints/vocab/qmer_cache_config.json`

**Verified Full-Dataset Performance (beam-128, mean ± s.d. across 3 seeds)**:
- **ID test** ($N=73{,}720$): Hit@1 `32.78 ± 1.40%`, Hit@10 `73.10 ± 1.57%`, Hit@50 `89.80 ± 0.93%`, MacroRecall@10 `45.73 ± 1.71%`
- **OOD-size** ($N=20{,}000$): Hit@1 `15.56 ± 0.89%`, Hit@10 `54.00 ± 0.48%`, Hit@50 `76.84 ± 0.07%`
- **OOD-element** ($N=20{,}000$): Hit@1 `2.29 ± 0.21%`, Hit@10 `9.25 ± 0.60%`, Hit@50 `14.42 ± 0.82%`

---

## 4. Environment & Exact Package Versions

- **Python**: `3.10`
- **Core Packages** (full lockfile in [`requirements.txt`](./requirements.txt)):
  - `torch==2.4.0+cu124`, `gin-config==0.3.0`, `numpy==1.23.5`, `pandas==1.5.3`, `scipy==1.14.1`, `networkx==3.3`, `tensorboard==2.15.2`, `tqdm==4.67.1`, `argh==0.26.2`, `checksumdir==1.2.0`
- **RDKit (pinned for all QMER-7 runs)**: `rdkit==2026.3.1` (overlaid at runtime over base environment's `rdkit==2024.3.3`).

---

## 5. How to Run

### A. Public 3k Inference & Evaluation (Recommended Verification)
`infer_3k.py` automatically maps `--seed 2025/2026/2027` to `checkpoints/seed_2025/epoch_0058.pt`, `seed_2026/epoch_0050.pt`, `seed_2027/epoch_0051.pt`, verifies all vocabulary SHA-256 digests against `checkpoints/vocab/vocab_sha256.json`, and runs native beam-128 inference:

```bash
# Run from inside MEGAN/ (with RDKit 2026.03.1 active)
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

# Or directly via qmer_predict.py:
python qmer_predict.py --checkpoint checkpoints/seed_2025/epoch_0058.pt \
  --vocab-dir checkpoints/vocab --queries ../data/qmer7_random3k/id_test/queries.jsonl \
  --out ./outputs/id_test_seed2025.jsonl --beam 128
```
Expected `QMER-7-random3k` Hit@10 (mean ± s.d., 3 seeds): ID `74.30 ± 1.75%`, OOD-size `53.40 ± 1.08%`, OOD-element `10.17 ± 0.67%`.

### B. Full QMER-7-2M Training from Scratch (Requires Full 2.81M Dataset)
- *Wide-element vocabulary note*: `checkpoints/vocab/prop2oh.json` freezes an expanded `atomic_num` one-hot table so OOD-element reactants encode without crashing; **zero OOD rows ever enter training** (`qmer7_scripts/prepare_cache.py` / `cpu_entry.sh` are archived cluster provenance wrappers).
```bash
export PROJECT_ROOT="$(pwd)"
export PYTHONPATH="$PROJECT_ROOT:$PROJECT_ROOT/qmer7_scripts"
export QMER_CACHE_CONFIG="$PROJECT_ROOT/checkpoints/vocab/qmer_cache_config.json"
# 1. Build standalone train/val sparse cache from full QMER-7-2M splits:
python qmer_prepare.py --source /path/to/qmer7_splits --out ./work/data
python qmer_build_cache.py --data ./work/data --config "$QMER_CACHE_CONFIG"
# 2. Train each seed (bin/train.py reads RANDOM_SEED; defaults to 0 if unset!):
DATA_DIR=./work/data RANDOM_SEED=2025 python bin/train.py checkpoints/vocab/config.gin ./runs/seed_2025
DATA_DIR=./work/data RANDOM_SEED=2026 python bin/train.py checkpoints/vocab/config.gin ./runs/seed_2026
DATA_DIR=./work/data RANDOM_SEED=2027 python bin/train.py checkpoints/vocab/config.gin ./runs/seed_2027
```
