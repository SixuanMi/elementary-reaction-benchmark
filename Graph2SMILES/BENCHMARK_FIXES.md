# Benchmark interface, decoding and evaluation fixes

Base commit: `1b87f9ffdb739346b94853dfe8e5d63ac0198a38`.
Branch: `benchmark/interface-decoding-evaluation-fixes`.

This branch changes data contracts, decoder-cache correctness and evaluation.
It does not change atom feature categories, model dimensions, optimizer/loss,
gradient accumulation, precision, training budgets or sampling.

## Changes and evidence

1. `preprocess.py` builds a new vocabulary from train R/P only. Missing vocabularies,
   duplicates and missing special tokens fail. Existing vocabulary reuse is explicit.
   `benchmark_prepare.py` independently builds and hashes a train-only vocabulary.
2. Empty source/true target, row mismatch and overlength fail instead of becoming CC
   or truncated labels. Default canonicalization no longer trims small molecules.
   Pool results are consumed before join, and workers terminate on failure.
   Export records failed row IDs; incomplete directories lack `READY`.
3. `predict.py` removes only a real terminal EOS, and writes `.jsonl` raw candidates
   with IDs, rank, score and termination state. Nonfinite scores become JSON null.
   Existing results are never silently reused. Incomplete output has `.partial` suffix.
   Each new native training checkpoint records its vocabulary SHA256.
4. `benchmark_score.py` replaces legacy `--do_score` (which now fails with guidance).
   Unique R is predicted once against all its labels. Missing/unencodable queries
   remain in the full gold denominator. Complete fragment multiplicity, hydrogen,
   charge, isotope and radical identity are retained. CC is a normal valid product.
5. Decoder cache is reordered whenever beam_size > 1, including before any EOS.
6. Empty bond features/adjacency have shape `(0, 11)`, matching nonempty arrays.

The core cache/zero-edge changes already passed controlled 4090 tests before this
branch. Branch-level tests additionally exercise native train -> predict -> scorer.
Tests exclude generated PAD/SOS only in the numerical cache comparator; production
decoding is unchanged in that respect. Full special-token semantics are not claimed
to be completely verified by that comparator.

## Identity runtime and source

`qmer_adapter.py` is vendored from the frozen
`QMER-7-2.3M_query_cold_no_strict_spectators_20261104/r_only_adapter.py`.
The one compatibility edit parses RDKit's `_smilesAtomOutputOrder` with
`ast.literal_eval`: RDKit 2024 emits a trailing comma, while 2026 emits JSON.
The atom order and hashing rules are unchanged.

Before applying that adapter, `benchmark_io.endpoint` uses `Chem.AddHs` to expand
implicit/bracket H into the benchmark's complete explicit-H graph. Thus CC and its
fully explicit-H spelling match; fragment multiplicity/isotopes/radicals do not
collapse. Existing fully explicit QMER endpoints must match the upstream adapter
exactly. Both adapter hash and this identity policy are bound in export manifests.

Formal chemistry export/scoring defaults to **RDKit 2026.03.1**, as used by the
existing benchmark. These commands have no Torch dependency and can use a separate
identity-runtime interpreter. Model featurization/training continues to use the
saved G2S image's RDKit 2024.03.3. Cross-version model feature coverage is a separate
data audit, not silently waived by these fixes. Synthetic image tests explicitly
select RDKit 2024.03.3 and do not constitute formal benchmark evaluation.

## Workflow (fresh output directories)

Use the existing frozen CSV split; do not regenerate reverse reactions or remove
more fragments. Currently train contains 2,808,778 directed rows, not 2M train rows.
Only `R_unmapped_smiles` / `P_unmapped_smiles` enter export; archived pre-spectator
`source_reaction_smiles` is not input. Train-P visibility is also checked against
held-out R, matching this query-cold split's fit policy.

```bash
# Identity interpreter: RDKit 2026.03.1; no Torch required.
python benchmark_prepare.py --train /data/train.csv.gz --val /data/val.csv.gz \
  --test /data/test.csv.gz --output /work/export

# Model interpreter: /root/miniforge3/envs/g2s/bin/python in the saved image.
python benchmark_binarize.py --export /work/export --split train --output /work/train
python benchmark_binarize.py --export /work/export --split val --output /work/val
python benchmark_binarize.py --export /work/export --split val --queries --output /work/val_queries
python benchmark_binarize.py --export /work/export --split test --queries --output /work/test_queries
```

Train/val supervised encoding is strict: target OOV or overlength stops and leaves
gold unchanged. Export's sequence audits identify rows. This branch does not silently
replace validation targets with UNK. A further diagnostic-only target-UNK policy,
if needed by actual data, must be chosen explicitly.

R-only query encoding records every query in `query_status.jsonl`, and writes an
NPZ for the encodable subset with an explicit `encoded_queries.jsonl`. Targets
are EOS-only dummy arrays. Optional `--allow-source-unk` affects auxiliary source
token IDs only; graph construction still reads the original complete source.
OOV is recorded either way. With zero encodable queries no NPZ is produced; score
an empty prediction JSONL against the full gold manifest to retain zero hits.

Train with the agreed release configuration, supplying the exported vocabulary
and supervised NPZ paths. This branch does not choose a new training configuration.
The existing checkpoint remains weights+args, with vocabulary hash added; **full
optimizer/RNG resume is not implemented**. Do not call that a resumable checkpoint.

```bash
python predict.py --do_predict --model g2s_series_rel --task reaction_prediction \
  --load_from /work/checkpoint.pt --test_bin /work/test_queries/queries.npz \
  --query_manifest /work/test_queries/encoded_queries.jsonl \
  --result_file /work/prediction.txt --batch_type tokens --predict_batch_size 4096 \
  --beam_size 30 --n_best 30 --temperature 1 --predict_max_len 512

# Back in the identity runtime:
python benchmark_score.py --gold /work/export/test-gold.jsonl \
  --predictions /work/prediction.txt.jsonl --prediction-meta /work/prediction.txt.meta.json \
  --export-manifest /work/export/manifest.json --output /work/scores.json --budget 30
```

Default scoring accepts finite, EOS-completed, parseable candidates, then graph-
deduplicates in raw rank order and takes K. Rejected/duplicate candidates consume
the raw budget; no search replenishment. Optional `--allow-unfinished` is an explicit
protocol override recorded in results. Metrics are MacroRecall, MicroRecall, Hit,
and Fill for the requested K (which cannot exceed the metadata-bound raw budget).
Per-query hit counts are also written. This branch does not add conservation-based
filtering/reranking or silently change checkpoint-selection rules.

For a completely missing inference run, supply an empty prediction JSONL and
`--missing-inference-reason "all inputs unencodable"` instead of `--prediction-meta`.
The scorer retains every gold query at zero hits, records the reason, and rejects
this option if the prediction file is nonempty. No completed-job metadata is forged.

## Validation

```bash
python -m unittest discover -s tests -v
python tests/chemistry_runtime_check.py /data/frozen_split /work/chemistry_check.json
# GPU-only through qzcli, never on the login node:
python tests/gpu_pipeline.py /work/fresh_gpu_fixture
```

These are synthetic and small train-only checks. Full-data representation/OOV/
length/resource audits and formal long training remain separate work. No test
labels were used to tune the fixes.
