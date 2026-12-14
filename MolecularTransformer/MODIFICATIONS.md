# MolecularTransformer (OriginMT) — QMER-7 Benchmark Modifications & Reproduction Guide

## 1. Upstream Provenance
- **Upstream Repository**: `https://github.com/pschwllr/MolecularTransformer.git` (OpenNMT-py 0.4.1 fork)
- **Base Commit**: `aeb339daf0a029b391f8307fb3f467f461605dd2`
- **Upstream Code Diff**: **0 lines modified** in the upstream `MolecularTransformer` / `onmt/` tree (verified clean git working tree).

---

## 2. Summary of Modifications & Benchmark Integration

To guarantee a 100% faithful reproduction of Schwaller et al.'s original Molecular Transformer implementation on modern Ada Lovelace GPUs (RTX 4090 / L40S) while enforcing the unified QMER-7 `RDKit 2026.03.1` explicit-H chemical identity contract, we kept the upstream neural source untouched and built a **two-environment wrapper pipeline** under `qmer7_scripts/`:

| Component / File | Purpose & Adaptation |
|---|---|
| Upstream `onmt/`, `preprocess.py`, `train.py`, `translate.py` | **Strictly unmodified** (`aeb339d`). Original 4-layer Transformer (`rnn_size=256`, `word_vec_size=256`, `heads=8`, `transformer_ff=2048`, `share_embeddings=True`, `max_generator_batches=32`, Adam + Noam schedule, label smoothing `0.0`). |
| `qmer7_scripts/train/train_full_origin.py` & `checkpoint_retention.py` | Outer training harness wrapping upstream `train.py` with deterministic seeding (`seed` $\in \{2025, 2026, 2027\}$), periodic validation tracking, best-checkpoint selection by minimum full-validation cross-entropy, and disk-safe rolling checkpoint retention (`test_checkpoint_retention.py`). |
| `qmer7_scripts/eval/prepare.py`, `infer.py`, `score.py` | Decoupled R-only evaluation pipeline: `prepare.py` tokenizes unmapped canonical explicit-H reactant SMILES using the standard Molecular Transformer regex (`SMILES_PAT`), `infer.py` runs upstream `translate.py` (`beam_size=128`, `n_best=128`, `max_length=200`, `replace_unk`, `fast`), and `score.py` scores predictions in the isolated `RDKit 2026.03.1` environment against full multi-label ground truth. |
| `qmer7_scripts/env/configure_image_runtime.py` & `runtime_manifest.json` | **Critical Modern-GPU Compatibility Shim**: PyTorch 0.4.1 (`cu92`) triggers cuBLAS SGEMM failures on Ada Lovelace GPUs (RTX 4090 / L40S). Preloading `libcublasLt.so.11` and `libcublas.so.11` (from `cudatoolkit==11.3.1`, cuBLAS `11.5.1.109`) with `NVIDIA_TF32_OVERRIDE=0` restores exact FP32 execution without altering a single line of model code. |

---

## 3. Final Training Hyperparameters & Checkpoints

All 3 seeds were trained from scratch on QMER-7-2M (2,808,778 directed rows, train-only 37-token SMILES vocabulary) using exact upstream Molecular Transformer options (recorded in [`qmer7_scripts/train/effective_train_options.json`](./qmer7_scripts/train/effective_train_options.json)):
- Encoder/Decoder: 4 Transformer layers, 8 heads, `d_model=256`, `d_ff=2048`, `share_embeddings=True`, `dropout=0.1`
- Optimization: Adam ($\beta_1=0.9, \beta_2=0.998$), Noam decay (`learning_rate=2.0`, `warmup_steps=8000`), `batch_type=tokens`, `batch_size=4096`, `accum_count=4`, `train_steps=250000`, FP32 (`NVIDIA_TF32_OVERRIDE=0`)
- Selection: Minimum full-validation cross-entropy checkpoint (`best.pt`).
- Inference: `beam_size=128`, `n_best=128`, `max_length=200`, `replace_unk=True`.

| Seed | Checkpoint Path (relative to `MolecularTransformer/`) | Size | SHA-256 |
|---|---|---|---|
| 2025 | `checkpoints/seed_2025/best.pt` | 453 MB | `124a751a08789cef5f617597f6376266cb5232fa129975940c9da1ec4981630d` |
| 2026 | `checkpoints/seed_2026/best.pt` | 453 MB | `61484e9bbffff2223c013ecabcd7d2c9b0da0b56bb3898db1848244cfee7b8ee` |
| 2027 | `checkpoints/seed_2027/best.pt` | 453 MB | `d49a31e3fabeeaaa74a249380d7cd5f647d0758393e1bed40d5ccf390b7f3e13` |

*(Note: OpenNMT-py 0.4.1 checkpoints embed the full vocabulary inside `ckpt["vocab"]` and model options inside `ckpt["opt"]`.)*

**Verified Full-Dataset Performance (beam-128, mean ± s.d. across 3 seeds)**:
- **ID test** ($N=73{,}720$): Hit@1 `36.16 ± 0.18%`, Hit@10 `75.24 ± 0.15%`, Hit@50 `89.66 ± 0.10%`, MacroRecall@10 `47.94 ± 0.24%`
- **OOD-size** ($N=20{,}000$): Hit@1 `0.14 ± 0.08%`, Hit@10 `0.54 ± 0.32%`, Hit@50 `1.47 ± 0.76%`
- **OOD-element** ($N=20{,}000$): Hit@1 `0.00%`, Hit@10 `0.00%`, Hit@50 `0.00%`

---

## 4. Dual Isolated Environments & Exact Package Versions

Because upstream OpenNMT-py 0.4.1 requires Python 3.5 / PyTorch 0.4.1 while QMER-7 canonical identity requires `RDKit 2026.03.1`, **two isolated conda environments** are used:

1. **Neural Training/Inference Environment** ([`environment_neural.yml`](./environment_neural.yml), [`qmer7_scripts/env/neural_pip_freeze.txt`](./qmer7_scripts/env/neural_pip_freeze.txt)):
   - `python==3.5.5`, `torch==0.4.1` (CUDA 9.2.148 wheel), `torchtext==0.3.1`, `numpy==1.18.5`, `six`, `tqdm`
   - Editable install: `pip install -e .` inside `MolecularTransformer/`
   - For Ada Lovelace / Ampere GPUs: preload `libcublasLt.so.11` + `libcublas.so.11` (`11.5.1.109` from `cudatoolkit=11.3.1`) and export `NVIDIA_TF32_OVERRIDE=0` (see [`qmer7_scripts/env/runtime_manifest.json`](./qmer7_scripts/env/runtime_manifest.json)).

2. **Chemistry Preprocessing & Scoring Environment** ([`environment_chemistry.yml`](./environment_chemistry.yml), [`qmer7_scripts/env/chemistry_pip_freeze.txt`](./qmer7_scripts/env/chemistry_pip_freeze.txt)):
   - `python==3.12.10`, `rdkit==2026.3.1`, `numpy==2.5.4`, `pillow==13.0.0`

---

## 5. How to Run

### A. Public 3k Inference & Evaluation (Recommended Verification)
`infer_3k.py` is Python 3.5-compatible (runs inside `origin_mt_py35` with zero RDKit dependency), tokenizes `queries.jsonl`, runs OpenNMT-py 0.4.1 beam-128 translation while hooking `TranslationBuilder.from_batch` to enforce the exact `ended_with_eos` + finite-score termination filter from `qmer7_scripts/eval/score.py`, and outputs standardized `predictions.jsonl` for scoring in the isolated `RDKit 2026.03.1` chemistry environment:

```bash
# Step 1: Inference (inside origin_mt_py35 neural env, from inside MolecularTransformer/)
# (With cuBLAS 11.5.1.109 shim active on Ampere/Ada GPUs and NVIDIA_TF32_OVERRIDE=0)
python infer_3k.py --seed 2025 --limit 10 \
  --queries ../data/qmer7_random3k/id_test/queries.jsonl \
  --out ./outputs/smoke_id_seed2025.jsonl

# Full 1,000-query split (id_test / ood_size / ood_element; seeds 2025 / 2026 / 2027):
python infer_3k.py --seed 2025 \
  --queries ../data/qmer7_random3k/id_test/queries.jsonl \
  --out ./outputs/id_test_seed2025.jsonl

# Step 2: Scoring (inside qmer_chem_2026 RDKit 2026.03.1 env)
python ../shared/evaluate_predictions.py \
  --targets ../data/qmer7_random3k/id_test/targets.jsonl \
  --predictions ./outputs/id_test_seed2025.jsonl \
  --out ./outputs/id_test_seed2025_metrics.json
```
Expected `QMER-7-random3k` Hit@10 (mean ± s.d., 3 seeds): ID `77.97 ± 0.95%`, OOD-size `0.33 ± 0.31%`, OOD-element `0.00 ± 0.00%`.

### B. Full QMER-7-2M Training from Scratch (Requires Full 2.81M Dataset)
Tokenize `R_unmapped_smiles` / `P_unmapped_smiles` with `SMILES_PAT` (`qmer7_scripts/eval/prepare.py`), run upstream `preprocess.py` (train-only vocabulary), then launch upstream `train.py` using the exact options archived in [`qmer7_scripts/train/effective_train_options.json`](./qmer7_scripts/train/effective_train_options.json) (4 layers, 8 heads, `d_model=256`, `d_ff=2048`, `share_embeddings`, `batch_type=tokens`, `batch_size=4096`, `accum_count=4`, `train_steps=250000`, `seed` $\in \{2025, 2026, 2027\}$). *(Note: `qmer7_scripts/train/train_full_origin.py` is the archived cluster wrapper that expects pre-generated provenance manifests inside its run directory; standalone reproductions should invoke upstream `preprocess.py` and `train.py` directly.)*
