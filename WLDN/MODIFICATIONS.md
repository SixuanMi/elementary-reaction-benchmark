# WLDN (Coley et al. Two-Stage WLN + WLDN) — QMER-7 Benchmark Modifications & Reproduction Guide

## 1. Upstream Provenance
- **Upstream Repository**: `https://github.com/connorcoley/rexgen_direct.git` (Coley et al. 2019 Chem. Sci. two-stage Core Finder + Candidate Ranker implementation of Jin et al. 2017 WLDN)
- **Base Commit**: `5905475` ("Create coverage.py")
- **Exact Runtime Diff Patch**: Included verbatim in [`upstream_rexgen_diff.patch`](./upstream_rexgen_diff.patch).

---

## 2. Summary of Modifications vs. Upstream

### A. Modern TensorFlow 2.15 (`compat.v1`) & Explicit-H Parsing in `rexgen_direct/`
(Recorded in [`upstream_rexgen_diff.patch`](./upstream_rexgen_diff.patch)):
| File | Exact Change |
|---|---|
| `rexgen_direct/smiles.py` & `qmer_settings.py` | Added `parse_smiles(s)` helper controlled by `WLDN_KEEP_H=1` (`Chem.SmilesParserParams(); removeHs=False`), preventing RDKit from stripping explicit hydrogens needed for elementary reactions. Replaced direct `Chem.MolFromSmiles(...)` calls across `core_wln_global/` and `rank_diff_wln/` with `parse_smiles(...)`. |
| `rexgen_direct/core_wln_global/{models.py,nn.py,nntest_direct.py,nntrain_direct.py}` & `rank_diff_wln/{models.py,nn.py,nntest_direct_useScores.py,nntrain_direct_useScores.py}` | Migrated TensorFlow 1.x imports to `import tensorflow.compat.v1 as tf; tf.disable_v2_behavior()` so the exact original static graph runs on TensorFlow 2.15.1 + CUDA 12 / L40S GPUs. Added Python 3 `functools.reduce` import and clamped `tf.nn.top_k(..., k=tf.minimum(NK3, tf.shape(score)[1]))` for small elementary molecules with fewer than `NK3` atom pairs. |

### B. Formal-Charge Action Extension & Wide Candidate Search (`charged/` & `wide_search_impl/`)
Elementary reactions in QMER-7 involve explicit formal-charge changes (zwitterions, proton transfers, heterolytic cleavages) and multi-product enumerations that upstream USPTO-MIT `rexgen_direct` (bond-order changes only, small beam) cannot represent:

| Module | Exact Change |
|---|---|
| `charged/edits.py` & `charged/chemistry.py` | Extended the action space with **6 signed formal-charge delta actions** `(-3, -2, -1, +1, +2, +3)` alongside the 5 bond-order actions `(0.0, 1.0, 2.0, 3.0, 1.5)`, decoded with `SetNoImplicit(True)` and unified QMER-7 explicit-H canonical identity (`RDKit 2026.03.1`). |
| `charged/core.py`, `charged/formal_core.py`, `charged/full_core_train.py`, `charged/graph.py`, `charged/symmetry.py` | **Stage-1 Core Finder (`hidden=300`, `depth=3`)**: Extends Coley's pairwise WLN Core with the 6 per-atom formal-charge heads trained jointly via BCE loss (`batch_size=128`, Adam `lr=0.001`, 0.9× decay per full epoch of 21,944 steps, 50 epochs). Includes canonical symmetry tie-breaking (`symmetry="canonical"`). Best Core epoch per seed selected strictly by minimum full-validation (351,080 rows) bond+charge BCE. |
| `wide_search_impl/{search.py,ranker.py,edits.py}` | **Wide Combinatorial Candidate Enumerator**: Expands candidate enumeration budget to `per_size=100`, `ncore=16`, `budget=1500`, `attempt_limit=18000`, `lambda_q=1.0` so multi-product elementary reactions have high candidate coverage while strictly conserving atom inventory. |
| `charged/formal_rank_train.py`, `charged/full_rank_train.py`, `charged/full_rank_data.py`, `charged/medium_rank_graph.py` | **Stage-2 Candidate Ranker (`hidden=500`, `depth=3`, ~1.80M params)**: Batched graph-difference WLN ranker with Core-score prior bias (`lambda_q=1.0`), trained for 3 epochs (`batch=4` reactions / 24,000-atom budget, Adam `lr=0.001`, 0.9× decay every 35,000 updates, global grad norm clip `50`, multi-GPU accumulation). Best Ranker epoch selected strictly by full-validation (74,041 unique R) multi-reference Hit@1 (epoch 2 for all 3 seeds). |
| `charged/final_infer/{gate.py,prepare.py,rank.py}` & `charged/formal_infer.sh` | Strict formal evaluation pipeline verifying checkpoint provenance and scoring on ID test, OOD-size, and OOD-element with unified RDKit aromatic/Kekulé deduplication. |

---

## 3. Final Training Hyperparameters & Checkpoints

All 3 seeds (2025, 2026, 2027) consist of **paired Stage-1 Core + Stage-2 Ranker TensorFlow checkpoints** trained from scratch on QMER-7-2M (2,808,778 directed rows):
- **Core**: 300-dim, 3-layer WLN, batch 128, Adam `lr=1e-3` × `0.9`/epoch, 50 epochs; selected by min full-val BCE (seed 2025: step 373,048 / ep 17; seed 2026: step 438,880 / ep 20; seed 2027: step 526,656 / ep 24).
- **Ranker**: 500-dim, 3-layer diff-WLN, batch 4 queries (24k atom cap), Adam `lr=1e-3` × `0.9`/35k steps, 3 epochs; epoch 2 selected on full val for all 3 seeds.

| Seed | Stage | Checkpoint Prefix (relative to `WLDN/`) | Data Size | SHA-256 (`.data-00000-of-00001`) |
|---|---|---|---|---|
| 2025 | Core | `checkpoints/seed_2025/core/model-373048` | 3.1 MB | `2c020b5baa86c201955be87da21540c25f31cbe8d2b477ed6906861e212fd7bf` |
| 2025 | Ranker | `checkpoints/seed_2025/ranker/model` | 21 MB | `83f969b4d9c388712517f95831a9958cc49d8afe33ebbd155aa8d636c9d574b0` |
| 2026 | Core | `checkpoints/seed_2026/core/model-438880` | 3.1 MB | `b5acae9918ef5c988dc61a06fb595d9ae9431cde37e9c9797bb17052aaa3e7af` |
| 2026 | Ranker | `checkpoints/seed_2026/ranker/model` | 21 MB | `bcfb1efecda3c92de99a6c40c35c744627a27816085c5952f9048d9d588dfe5e` |
| 2027 | Core | `checkpoints/seed_2027/core/model-526656` | 3.1 MB | `dce8ed4add8c5264fe3769d72163f5a3197946488d3ef9ab2ab666b335df80d7` |
| 2027 | Ranker | `checkpoints/seed_2027/ranker/model` | 21 MB | `b2f27745a0dc00931fe7beaaa21b6a0b813e116720517905c28e40621d6657ba` |

**Verified Full-Dataset Performance (mean ± s.d. across 3 seeds, full details in [`wldn_3seeds_allK_verified.json`](./wldn_3seeds_allK_verified.json))**:
- **ID test** ($N=73{,}720$): Hit@1 `25.27 ± 0.18%`, Hit@10 `45.44 ± 0.07%`, Hit@50 `45.54 ± 0.08%`, MacroRecall@10 `22.69 ± 0.08%`
- **OOD-size** ($N=20{,}000$): Hit@1 `5.15 ± 0.59%`, Hit@10 `8.77 ± 0.88%`, Hit@50 `8.80 ± 0.87%`
- **OOD-element** ($N=20{,}000$): Hit@1 `0.90 ± 0.27%`, Hit@10 `2.56 ± 0.36%`, Hit@50 `4.33 ± 0.63%`

---

## 4. Environment & Exact Package Versions

- **Python**: `3.10.12`
- **TensorFlow / CUDA**: `tensorflow==2.15.1`, `keras==2.15.0`, `nvidia-cuda-runtime-cu12==12.2.140`, `nvidia-cudnn-cu12==8.9.4.25`
- **RDKit & Chemistry**: `rdkit==2026.3.1`, `MolVS==0.1.1`
- **Core Scientific**: `numpy==1.26.4`, `scipy==1.13.1`, `h5py==3.16.0`, `protobuf==4.25.9`
- Exact pinned lockfile: [`requirements.txt`](./requirements.txt) (identical to [`requirements.lock.txt`](./requirements.lock.txt)).

---

## 5. How to Run

### A. Public 3k Inference & Evaluation (Recommended Verification)
`infer_3k.py` binds the paired Stage-1 Core (`checkpoints/seed_<SEED>/core/model-*`) and Stage-2 Ranker (`checkpoints/seed_<SEED>/ranker/model`) TensorFlow checkpoints directly with zero dependency on training caches, `selection.json`, or `targets.jsonl`:

```bash
# Run from inside WLDN/ after installing requirements.txt
export WLDN_KEEP_H=1
python infer_3k.py --seed 2025 --limit 10 \
  --queries ../data/qmer7_random3k/id_test/queries.jsonl \
  --out ./outputs/smoke_id_seed2025.jsonl

# Full 1,000-query split (id_test / ood_size / ood_element; seeds 2025 / 2026 / 2027):
python infer_3k.py --seed 2025 --workers 8 \
  --queries ../data/qmer7_random3k/id_test/queries.jsonl \
  --out ./outputs/id_test_seed2025.jsonl
python ../shared/evaluate_predictions.py \
  --targets ../data/qmer7_random3k/id_test/targets.jsonl \
  --predictions ./outputs/id_test_seed2025.jsonl \
  --out ./outputs/id_test_seed2025_metrics.json
```
Expected `QMER-7-random3k` reference Hit@10 (mean ± s.d., 3 seeds): ID `46.73 ± 0.25%`, OOD-size `9.63 ± 0.49%`, OOD-element `2.83 ± 0.60%`.
- *Scoring identity note*: All benchmark reference metrics (`reference_metrics_3seeds.json` and `shared/evaluate_predictions.py`) rank candidates by descending Ranker score and deduplicate by **public explicit-H canonical molecular identity** (removing atom maps and stereochemistry, preserving explicit H and formal charges). This differs slightly from internal reaction-index target matching (e.g., on OOD-element seed 2025: Hit@10 `2.9%` / Hit@50 `3.7%` under public identity vs. `2.8%` / `3.5%` under internal target index) because distinct atom-mapped candidate trees can map to the same canonical molecule. Always use `shared/evaluate_predictions.py` for cross-model comparability.

### B. Full Two-Stage QMER-7-2M Training from Scratch (Requires Full 2.81M Dataset)
First export atom-mapped explicit-H `train.proc` / `val.proc` reaction files from the full QMER-7-2M splits and build the Stage-1 Core cache (`python -m charged.full_core_train --prepare ...` or `charged/formal_core.py`), then run the 4 stages (`core` → `index` → `prepare` → `train`):
```bash
export WLDN_KEEP_H=1
export PYTHONPATH="$(pwd)"
export COLEY_RUNTIME="$(pwd)"
export WLDN_PROC_DIR=/path/to/proc_files       # containing train.proc and val.proc
export CORE_CACHE=/path/to/core_cache          # containing manifest.json + Core training cache
export WLDN_WIDE_DIR="$(pwd)/wide_search_impl" # bundled wide candidate enumerator
RUN_DIR=./runs/seed_2025
CORE_SEED=2025 bash charged/run_full_rank.sh "$(pwd)" "$RUN_DIR" core
bash charged/run_full_rank.sh "$(pwd)" "$RUN_DIR" index
bash charged/run_full_rank.sh "$(pwd)" "$RUN_DIR" prepare
bash charged/run_full_rank.sh "$(pwd)" "$RUN_DIR" train
```
