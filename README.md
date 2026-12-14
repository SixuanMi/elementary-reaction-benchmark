# Elementary Reaction Benchmark (QMER-7)

This repository ([`SixuanMi/elementary-reaction-benchmark`](https://github.com/SixuanMi/elementary-reaction-benchmark)) contains the complete, self-contained source code, exact modification documentation, environment lockfiles, unified `RDKit 2026.03.1` multi-label evaluator, and the public **3,000-query test subset (`QMER-7-random3k`)** for all **7 specialist architectures** (trained across 3 independent seeds: `2025`, `2026`, `2027`).

> **Checkpoints Policy (Available Upon Request)**: Pretrained weight binaries (~3.3 GB total across 21 model checkpoints / 30 files) are excluded from Git via [`.gitignore`](./.gitignore) and are not publicly hosted in this repository. Authorized recipients who receive the private checkpoint archive (`qmer7_benchmark_checkpoints_3seeds.tar.gz`) can extract it directly inside the repository root and verify all 30 files against [`CHECKPOINTS_SHA256.txt`](./CHECKPOINTS_SHA256.txt):
> ```bash
> tar -xzf qmer7_benchmark_checkpoints_3seeds.tar.gz
> python3 verify_checkpoints.py
> ```

---

## Scope: Public 3k Verification vs. Full QMER-7-2M Retraining

1. **Public 3k Inference & Evaluation (Ready Out of the Box)**
   - Data included in [`data/qmer7_random3k/`](./data/qmer7_random3k/) consists strictly of the 6 clean JSONL files (`id_test`, `ood_size`, `ood_element` × `queries.jsonl` & `targets.jsonl`; 1,000 unique reactant queries per split, 11,526 ground-truth product entries total; verified in [`data/qmer7_random3k/manifest.json`](./data/qmer7_random3k/manifest.json)).
   - **Evaluation-only rule**: Never use `QMER-7-random3k` for training, early stopping, hyperparameter tuning, vocabulary fitting, or few-shot prompting, and preserve `query_id` values (stochastic models such as NERF derive deterministic RNG seeds from `query_id`).
   - Every model folder provides a standalone, label-isolated `infer_3k.py` that reads **only** `queries.jsonl` and writes standardized `predictions.jsonl`, scored by [`shared/evaluate_predictions.py`](./shared/evaluate_predictions.py).
2. **Full QMER-7-2M Retraining (Requires Full Dataset)**
   - Training scripts and configs for reproducing all 7 models from scratch on the full 2.81M-row QMER-7-2M split are preserved in each model's `qmer7_scripts/` (or `charged/` for WLDN) and documented in each model's `MODIFICATIONS.md`.

---

## Directory Structure

```text
benchmark/
├── README.md                            # This overview
├── .gitignore                           # Excludes large checkpoint binaries from Git
├── CHECKPOINTS_SHA256.txt               # Relative-path SHA-256 checksums for all 30 checkpoint files
├── verify_checkpoints.py                # One-command SHA-256 verification script
├── data/
│   └── qmer7_random3k/                  # Public 3k test subset (queries.jsonl + targets.jsonl per split)
│       ├── manifest.json                # Exact counts, schema, and SHA-256 digests
│       ├── reference_metrics_3seeds.json# Per-seed expected metrics on QMER-7-random3k
│       ├── id_test/{queries,targets}.jsonl
│       ├── ood_size/{queries,targets}.jsonl
│       └── ood_element/{queries,targets}.jsonl
├── shared/
│   ├── r_only_adapter.py                # Shared RDKit 2026.03.1 reactant-only canonicalization contract
│   └── evaluate_predictions.py          # Unified label-isolated multi-label scorer (Hit@K, MacroRecall@K)
├── FlowER/                              # Continuous BE Flow Matching (+ initial-R conditioning)
├── Graph2SMILES/                        # D-MPNN graph encoder + Transformer SMILES decoder
├── MEGAN/                               # Autoregressive graph-edit encoder-decoder (explicit-H, wide elements)
├── MolecularTransformer/                # SMILES-to-SMILES Transformer (OpenNMT-py 0.4.1, OriginMT)
├── NERF/                                # Non-autoregressive graph VAE (explicit-H, fixed beta=0.1)
├── SynBridge/                           # Discrete flow matching on molecular graphs (forward separate branch)
└── WLDN/                                # Two-stage WLN Core + Diff-WLN Ranker (Coley et al., +charge edits)
```

---

## Quickstart: Run Any Model on `QMER-7-random3k`

All 7 models share the exact same 2-step label-isolated workflow (pass `--limit 10` + `--allow-partial` for a quick smoke test before running all 1,000 queries):

```bash
# Step 1: Inference (strictly reads queries.jsonl only — never touches targets.jsonl)
cd FlowER   # or Graph2SMILES / MEGAN / MolecularTransformer / NERF / SynBridge / WLDN
python infer_3k.py --seed 2025 \
  --queries ../data/qmer7_random3k/id_test/queries.jsonl \
  --out ./outputs/id_test_seed2025.jsonl

# Step 2: Scoring (in RDKit 2026.03.1 environment)
python ../shared/evaluate_predictions.py \
  --targets ../data/qmer7_random3k/id_test/targets.jsonl \
  --predictions ./outputs/id_test_seed2025.jsonl \
  --out ./outputs/id_test_seed2025_metrics.json
```

See each model's `MODIFICATIONS.md` for full details. For quick Linux environment setup (GPU CUDA 12.x or CPU-only):

| Model / Role | Python | Install Command & Notes |
|---|---|---|
| **Unified Scorer** (`shared/evaluate_predictions.py`) | 3.10–3.12 | `pip install rdkit==2026.3.1` (exact pinned chemistry version for all 7 models) |
| **FlowER** | 3.10 | `pip install --extra-index-url https://download.pytorch.org/whl/cu121 -r FlowER/requirements_qmer7.txt` (or `/cpu` for CPU-only; requires `rdkit==2026.3.1`) |
| **Graph2SMILES** | 3.10 | `pip install --extra-index-url https://download.pytorch.org/whl/cu124 -r Graph2SMILES/requirements.txt` (for CPU-only, replace `torch==2.4.0+cu124` with `torch==2.4.0+cpu` via `/whl/cpu`; score in the `rdkit==2026.3.1` scorer env) |
| **MEGAN** | 3.10 | `pip install --extra-index-url https://download.pytorch.org/whl/cu124 -r MEGAN/requirements.txt && pip install --force-reinstall rdkit==2026.3.1` (`gin-config==0.3.0` + `rdkit==2026.3.1` overlay) |
| **MolecularTransformer** | 3.5 + 3.12 | Neural env: `conda env create -f MolecularTransformer/environment_neural.yml && pip install -e MolecularTransformer/` (on Ampere/Ada GPUs, preload cuBLAS `11.5.1.109` per `qmer7_scripts/env/runtime_manifest.json`); Chemistry/Scoring env: `conda env create -f MolecularTransformer/environment_chemistry.yml` (`rdkit==2026.3.1`) |
| **NERF** | 3.10–3.12 | `pip install --extra-index-url https://download.pytorch.org/whl/cu124 -r NERF/requirements.txt` (includes `rdkit==2026.3.1`, `pandas==2.2.3`, `tqdm==4.70.1`) |
| **SynBridge** | 3.10–3.12 | `pip install --extra-index-url https://download.pytorch.org/whl/cu124 -r SynBridge/requirements.txt` (`antlr4-python3-runtime==4.9.3` builds from sdist; do not pass `--only-binary :all:`) |
| **WLDN** | 3.10 | `pip install -r WLDN/requirements.txt` (`tensorflow==2.15.1`, `rdkit==2026.3.1`, `MolVS==0.1.1`) |

Verify the installed chemistry version in any environment with:
```bash
python -c "from rdkit import rdBase; print(rdBase.rdkitVersion)"  # expect 2026.03.1
```

---

## Reference Performance Tables

### A. Public `QMER-7-random3k` Reference Metrics (1,000 queries/split, 3 seeds: 2025/2026/2027)
Exact per-seed values are stored in [`data/qmer7_random3k/reference_metrics_3seeds.json`](./data/qmer7_random3k/reference_metrics_3seeds.json).

> **Provenance & Verification Note**: These reference numbers are computed by subsetting the archived full-dataset GPU benchmark predictions to the exact 3,000 `QMER-7-random3k` query IDs (and scoring with unified public explicit-H molecular identity). Formal verification runs MUST omit `--allow-partial`, inspect `status_counts` (failed/OOV rows must emit `candidates: []` and count as 0 hits in the full 1,000-query denominator), and note that stochastic samplers (`FlowER`, `SynBridge`) run standalone on 3k use standalone RNG/batching streams (or CPU vs. GPU kernels) that can introduce minor sampling-trajectory variance relative to full-dataset chunked GPU runs. Use these 3k numbers (not the full-dataset Table 1 below) as the reference baseline for 3k runs:

| Model | Folder | ID-1k Hit@10 (%) | OOD-size-1k Hit@10 (%) | OOD-element-1k Hit@10 (%) | Docs |
|---|---|---:|---:|---:|---|
| **FlowER** | `FlowER/` | 81.30 ± 0.26 | 44.73 ± 3.51 | 23.07 ± 0.95 | [`MODIFICATIONS.md`](./FlowER/MODIFICATIONS.md) |
| **Graph2SMILES** | `Graph2SMILES/` | 79.00 ± 0.30 | 0.13 ± 0.06 | 0.00 ± 0.00 | [`MODIFICATIONS.md`](./Graph2SMILES/MODIFICATIONS.md) |
| **MolecularTransformer** | `MolecularTransformer/` | 77.97 ± 0.95 | 0.33 ± 0.31 | 0.00 ± 0.00 | [`MODIFICATIONS.md`](./MolecularTransformer/MODIFICATIONS.md) |
| **SynBridge** | `SynBridge/` | 75.67 ± 0.15 | 34.57 ± 0.78 | 22.40 ± 3.06 | [`MODIFICATIONS.md`](./SynBridge/MODIFICATIONS.md) |
| **MEGAN** | `MEGAN/` | 74.30 ± 1.75 | 53.40 ± 1.08 | 10.17 ± 0.67 | [`MODIFICATIONS.md`](./MEGAN/MODIFICATIONS.md) |
| **NERF** | `NERF/` | 58.87 ± 2.06 | 37.47 ± 2.14 | 29.47 ± 3.59 | [`MODIFICATIONS.md`](./NERF/MODIFICATIONS.md) |
| **WLDN** | `WLDN/` | 46.73 ± 0.25 | 9.63 ± 0.49 | 2.83 ± 0.60 | [`MODIFICATIONS.md`](./WLDN/MODIFICATIONS.md) |

### B. Full-Dataset Benchmark Results (Paper Table 1: ID $N=73{,}720$, OOD-size $N=20{,}000$, OOD-element $N=20{,}000$)

| Model | Paradigm | Atom/Electron Conservation | ID Hit@10 (%) | OOD-size Hit@10 (%) | OOD-element Hit@10 (%) |
|---|---|---|---:|---:|---:|
| **FlowER** | Continuous BE Flow Matching | Strict | 79.90 ± 0.09 | 45.11 ± 2.54 | 23.48 ± 1.18 |
| **Graph2SMILES** | Graph-to-SMILES Seq2Seq | Unconstrained | 76.83 ± 0.07 | 0.07 ± 0.04 | 0.00 ± 0.00 |
| **SynBridge** | Discrete Graph Flow Matching | Atom-conserving | 75.66 ± 0.17 | 37.41 ± 0.41 | 25.05 ± 2.81 |
| **MolecularTransformer** | SMILES-to-SMILES Seq2Seq | Unconstrained | 75.24 ± 0.15 | 0.54 ± 0.32 | 0.00 ± 0.00 |
| **MEGAN** | Autoregressive Graph Edits | Atom-conserving | 73.10 ± 1.57 | 54.00 ± 0.48 | 9.25 ± 0.60 |
| **NERF** | Non-Autoregressive Graph VAE | Atom-conserving | 55.93 ± 1.19 | 37.77 ± 1.32 | 30.76 ± 2.81 |
| **WLDN** | Two-Stage WLN Core + Ranker | Atom-conserving | 45.44 ± 0.07 | 8.77 ± 0.88 | 2.56 ± 0.36 |

---

## License

All original benchmark adaptation scripts, evaluation harnesses, documentation, and `QMER-7-random3k` tooling in this repository are released under the [MIT License](./LICENSE). Each model subdirectory (`FlowER/`, `Graph2SMILES/`, `MEGAN/`, `MolecularTransformer/`, `NERF/`, `SynBridge/`, `WLDN/`) retains its respective upstream copyright and open-source license (see [`LICENSE`](./LICENSE) and each model's `MODIFICATIONS.md`).
