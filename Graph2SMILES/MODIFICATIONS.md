# Graph2SMILES — QMER-7 Benchmark Modifications & Reproduction Guide

## 1. Upstream Provenance
- **Upstream Repository**: `https://github.com/coleygroup/Graph2SMILES.git`
- **Base Commit**: `1b87f9ffdb739346b94853dfe8e5d63ac0198a38`
- **Working Branch / Commits**: `benchmark/interface-decoding-evaluation-fixes` (`4119d5f` → `41a8082`) + full training-state checkpoint patch ([`qmer7_scripts/training_state_save.patch`](./qmer7_scripts/training_state_save.patch))
- **Exact Diff Patch**: [`upstream_diff.patch`](./upstream_diff.patch) and [`BENCHMARK_FIXES.md`](./BENCHMARK_FIXES.md).

---

## 2. Summary of Modifications vs. Upstream

We preserved the exact upstream `g2s_series_rel` (D-MPNN graph encoder + Transformer SMILES decoder) architecture, atom/bond feature definitions, model dimensions, Noam optimizer schedule, and cross-entropy loss. Modifications strictly address correctness bugs, explicit-H elementary reaction data contracts, and multi-label benchmark evaluation:

| File | Exact Change |
|---|---|
| `models/graph2seq_series_rel.py` | Fixed beam-search decoder cache reordering bug: reorder cache whenever `beam_size > 1` (including steps before any EOS is emitted). |
| `utils/data_utils.py` | Fixed zero-edge (single-atom / disconnected atom) molecular graphs: empty bond features and adjacency arrays now have shape `(0, 11)` matching non-empty arrays, preventing crash on elementary single-atom species. |
| `preprocess.py` | Enforced strict train-only vocabulary construction (`vocab_smiles.txt`, 37 tokens on QMER-7-2M); fail loudly on empty source/target, row mismatch, or overlength instead of silently falling back to `"CC"` or truncating targets; removed small-molecule trimming; consumed multiprocessing pool results before `join()`; added explicit `Pool` initializer (`_init_seq_worker`) and serial `num_workers<=1` execution so `spawn`-based platforms (macOS/Windows) work identically to Linux `fork`. Added `allow_dummy_target=True` for strict R-only inference binarization. |
| `predict.py` | Stripped only real terminal EOS tokens; wrote structured `.jsonl` raw candidates with `query_id`, rank, log-probability score, and termination flag (non-finite scores serialized as JSON `null`); wrote `.partial` files until atomic completion; verified vocabulary SHA-256 consistency against checkpoints. |
| `train.py` | Embedded `vocab_sha256` into every saved checkpoint; added full `training_state` (optimizer, scheduler, scaler, Python/NumPy/Torch/CUDA RNG states, dataset indices & sampler order) for exact resumability ([`qmer7_scripts/training_state_save.patch`](./qmer7_scripts/training_state_save.patch)); skipped expensive inline beam decoding during training checkpoints so full validation is decoupled. |
| `qmer_adapter.py`, `benchmark_io.py`, `benchmark_prepare.py`, `benchmark_binarize.py`, `benchmark_score.py` | Added QMER-7 R-only export, train-only vocab hashing, strict NPZ binarization, and multi-label explicit-H whole-system evaluation (replacing legacy `--do_score`). |
| `tests/` | Added 23 unit/contract tests (`test_benchmark_contracts.py`, `chemistry_runtime_check.py`, `gpu_pipeline.py`). |

---

## 3. Final Training Hyperparameters & Checkpoints

All 3 seeds were trained from scratch on QMER-7-2M (2,808,778 directed rows, `max_len=64`, 37-token train-only vocabulary in [`checkpoints/vocab_smiles.txt`](./checkpoints/vocab_smiles.txt)) for **200,000 counted optimizer updates** (~192.5 epochs) in FP32 on 1× RTX 4090 (48 GB):
- Architecture: `g2s_series_rel` (D-MPNN encoder + Transformer decoder, upstream default dimensions)
- Optimizer & Schedule: Adam with Noam schedule (`lr=2.0`, `warmup_steps=2000`, peak LR $\approx 2.795 \times 10^{-3}$), gradient accumulation = 4 (~2,703 reactions/update)
- Selection: Minimum full-validation teacher-forced cross-entropy across all 160 saved checkpoints per seed.
- Inference: `beam_size=128`, `n_best=128`, `temperature=1.0`, `predict_max_len=64` (or `128` for OOD-size).

| Seed | Checkpoint Path (relative to `Graph2SMILES/`) | Selected Step | Size | SHA-256 |
|---|---|---|---|---|
| 2025 | `checkpoints/seed_2025/model.185000_147.pt` | 185,000 | 75 MB | `b72b71e9fe3e6cca13256c64e4f9d6c6c4b137d05b031e9b99849739a36c9d8d` |
| 2026 | `checkpoints/seed_2026/model.171250_136.pt` | 171,250 | 75 MB | `c10248be478c7884fb8f09f019cdb7eb823139dbe26f0c82d4f761141a86eeac` |
| 2027 | `checkpoints/seed_2027/model.182500_145.pt` | 182,500 | 75 MB | `cf9e1eca992f1caeee59ed8b82ce147794c2f62cdfcba7c569657e97aef0fbf6` |

**Verified Full-Dataset Performance (beam-128, mean ± s.d. across 3 seeds)**:
- **ID test** ($N=73{,}720$): Hit@1 `37.86 ± 0.09%`, Hit@10 `76.83 ± 0.07%`, Hit@50 `90.96 ± 0.06%`, MacroRecall@10 `50.03 ± 0.05%`
- **OOD-size** ($N=20{,}000$): Hit@1 `0.04 ± 0.02%`, Hit@10 `0.07 ± 0.04%`, Hit@50 `0.18 ± 0.07%`
- **OOD-element** ($N=20{,}000$): Hit@1 `0.00%`, Hit@10 `0.00%`, Hit@50 `0.00%` (unseen element tokens OOV in closed 37-token decoder vocab)

---

## 4. Environment & Exact Package Versions

- **Model Training & Inference Environment** (full lockfile in [`requirements.txt`](./requirements.txt)):
  - Python `3.10`, `torch==2.4.0+cu124`, `OpenNMT-py==1.2.0`, `torchtext==0.4.0`, `rdkit==2024.3.3`, `numpy==1.23.5`, `networkx==2.5`, `selfies==1.0.3`, `scipy==1.14.1`, `ConfigArgParse==1.9.0`
- **Canonical Chemical Scoring Environment** (for `benchmark_prepare.py` and `benchmark_score.py`):
  - `rdkit==2026.3.1` (no PyTorch required; ensures identical explicit-H canonicalization across all 7 models).

---

## 5. How to Run

### A. Public 3k Inference & Evaluation (Recommended Verification)
`infer_3k.py` always binds local `checkpoints/vocab_smiles.txt` (overriding any training-time path embedded in the checkpoint and verifying `vocab_sha256`), checks every query strictly against the frozen 37-token train-only vocabulary (any query containing an unseen element token—all 1,000 queries in `ood_element`—is emitted as `status="unsupported_oov_source"` with `candidates=[]` and retained in the full 1,000-query denominator as 0 hits, matching `benchmark_binarize.py` / `qmer7_scripts/eval/config.json`), runs beam-128 decoding (`predict_batch_size=1024`, `predict_max_len=128`), enforces the exact `benchmark_score.py` candidate filter (`ended_with_eos`, `valid_token_ids`, finite `score`), and writes standardized `predictions.jsonl`:

```bash
# Step 1: Inference (G2S model environment, from inside Graph2SMILES/)
python infer_3k.py --seed 2025 --limit 10 \
  --queries ../data/qmer7_random3k/id_test/queries.jsonl \
  --out ./outputs/smoke_id_seed2025.jsonl

# Full split (id_test / ood_size / ood_element; seeds 2025 / 2026 / 2027):
python infer_3k.py --seed 2025 \
  --queries ../data/qmer7_random3k/id_test/queries.jsonl \
  --out ./outputs/id_test_seed2025.jsonl

# Step 2: Scoring (RDKit 2026.03.1 environment)
python ../shared/evaluate_predictions.py \
  --targets ../data/qmer7_random3k/id_test/targets.jsonl \
  --predictions ./outputs/id_test_seed2025.jsonl \
  --out ./outputs/id_test_seed2025_metrics.json
```
Expected `QMER-7-random3k` Hit@10 (mean ± s.d., 3 seeds): ID `79.00 ± 0.30%`, OOD-size `0.13 ± 0.06%`, OOD-element `0.00 ± 0.00%`.

### B. Full QMER-7-2M Data Preparation & Training (Requires Full 2.81M Dataset)
```bash
# 1. Identity interpreter (RDKit 2026.03.1): export train/val/test and frozen train-only vocab_smiles.txt
python benchmark_prepare.py --train /path/to/train.csv.gz --val /path/to/val.csv.gz \
  --test /path/to/test.csv.gz --output ./work/export

# 2. Model interpreter (G2S environment): binarize train and val into NPZ
python benchmark_binarize.py --export ./work/export --split train --output ./work/train
python benchmark_binarize.py --export ./work/export --split val --output ./work/val

# 3. Launch full 200k-update training for a chosen seed (2025 / 2026 / 2027),
#    using the exact hyperparameters archived in qmer7_scripts/config.json:
SEED=2025
python train.py --model=g2s_series_rel --task=reaction_prediction --representation_end=smiles \
  --mpn_type=dgat --encoder_num_layers=4 --encoder_hidden_size=256 --encoder_attn_heads=8 \
  --encoder_norm= --encoder_skip_connection= --encoder_positional_encoding=none \
  --encoder_emb_scale=sqrt --attn_enc_num_layers=6 --attn_enc_hidden_size=256 \
  --attn_enc_heads=8 --attn_enc_filter_size=2048 --embed_size=256 \
  --decoder_num_layers=6 --decoder_hidden_size=256 --decoder_attn_heads=8 \
  --decoder_filter_size=2048 --rel_pos=emb_only --rel_pos_buckets=11 --max_relative_positions=4 \
  --dropout=0.3 --attn_dropout=0.3 --compute_graph_distance \
  --lr=2 --warmup_steps=2000 --beta1=0.9 --beta2=0.998 --eps=1e-9 --weight_decay=0 --clip_norm=20 \
  --batch_type=tokens --train_batch_size=16384 --valid_batch_size=4096 --predict_batch_size=4096 \
  --accumulation_count=4 --beam_size=5 --predict_max_len=128 --seed="$SEED" --num_workers=0 \
  --max_src_len=64 --max_tgt_len=64 --epoch=1000 --max_steps=199999 \
  --log_iter=100 --eval_iter=500 --save_iter=1250 \
  --data_name="QMER7_scratch200k_seed${SEED}" \
  --vocab_file=./work/export/vocab_smiles.txt \
  --train_bin=./work/train/train.npz --valid_bin=./work/val/val.npz \
  --save_dir="./runs/seed_${SEED}/checkpoints" --log_file="./runs/seed_${SEED}/formal.log"

# 4. Select the best checkpoint per seed by minimum full-validation cross-entropy
#    (recorded in formal.log every --eval_iter=500 steps, or re-evaluated via validate.py).
```
