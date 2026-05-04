# Reproducibility Guide

This bundle is the anonymized public-code supplement for the Pandora-RAG paper.
It includes the Pandora-authored method code, analysis utilities, deterministic
split manifests, compact result summaries, and license/notice files. It does
not redistribute benchmark datasets, model weights, generated caches,
checkpoints, raw rollouts, or copied third-party baseline trees.

## Release Boundary

- Included under the bundle-level Apache-2.0 license: `pandora_rag/`,
  `analysis_tools/`, and helper scripts authored for Pandora-RAG.
- Included as reproducibility aids: `repro/splits/*_seed42_manifest.json`,
  compact CSV/JSON summaries in `results/`, and
  `results/alias_metric_aligned/`.
- Excluded by design: benchmark data, Llama/Contriever/reranker weights,
  hidden-state caches, checkpoints, logs, raw result dumps, credentials, and
  `baselines/stop_rag_pandora/`.
- Documented but not relicensed: upstream datasets, models, and the Stop-RAG
  comparison code. See `THIRD_PARTY.md`.

## Environment

Use Python 3.12 when possible. Python 3.10+ should work for the lightweight
analysis utilities, but the reported runs used Python 3.12.2.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -U pip
python -m pip install -r requirements.txt
```

On Linux/macOS:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -U pip
python -m pip install -r requirements.txt
```

For the full Stage-1 trajectory pass, run an OpenAI-compatible LLM server such
as vLLM for `meta-llama/Meta-Llama-3.1-8B-Instruct`, then set the variables
shown in `.env.example`. The public bundle intentionally contains only an
example environment file and no credentials.

## Data and Model Preparation

The code obtains benchmark examples from upstream providers and applies the
seed-42 manifests in `repro/splits/`:

- HotpotQA: upstream benchmark release.
- MuSiQue: MuSiQue v1.0-style benchmark files.
- 2WikiMultiHopQA: public 2Wiki release.

Model assets are also obtained from upstream providers:

- Generator / hidden-state backbone: `meta-llama/Meta-Llama-3.1-8B-Instruct`.
- Dense retriever: `facebook/contriever-msmarco`.
- Reranker: `BAAI/bge-reranker-v2-m3`.

Users must comply with the upstream terms for each dataset and model. The
bundle provides manifests and preparation code, not redistributed copies.

Optional asset prefetch:

```powershell
python analysis_tools/download_stage1_assets.py --model
```

## Full Paper Reproduction Path

Run the main pipeline from inside `pandora_rag/` so imports such as `stage1`,
`stage2`, `stage3`, `pretest`, and `qa_shared` resolve consistently.

```powershell
cd pandora_rag
python -m stage1.run_stage1 --datasets hotpotqa,musique,2wiki --max-k 5 --train-quota 4000 --calib-quota 1000 --dev-quota 1000 --test-quota 1000 --retriever-backend contriever_bge
python -m stage2.run_stage2 --datasets hotpotqa,musique,2wiki --max-k 5 --per-dataset-optimal --artifact-suffix alias_metric_aligned
python -m stage3.run_stage3 --datasets hotpotqa,musique,2wiki --max-k 5 --artifact-suffix alias_metric_aligned --gammas 0.5 --alphas 0.1,0.2 --betting-strategy predictive
cd ..
python analysis_tools/stage3_significance.py --root-dir pandora_rag --artifact-suffix alias_metric_aligned --datasets hotpotqa,musique,2wiki
python analysis_tools/stage3_export_tables.py
python analysis_tools/stage3_make_final_pareto.py
```

Expected high-level outputs:

- Stage 1 writes processed splits, trajectories, hidden-state features, oracle
  labels, and oracle summary tables under `pandora_rag/cache/`,
  `pandora_rag/artifacts/`, `pandora_rag/results/`, and `pandora_rag/docs/`.
- Stage 2 writes probe checkpoints and threshold/evaluation tables under
  `pandora_rag/artifacts/probe/`, `pandora_rag/results/`, and
  `pandora_rag/docs/`.
- Stage 3 writes E-value/CP summaries, JSON reports, plots, and markdown
  reports under `pandora_rag/results/` and `pandora_rag/docs/`.
- Analysis scripts reconstruct the uncertainty summaries and paper-facing
  tables/figures from the generated artifacts.

The reported full run used a local Ubuntu 22.04 workstation with four
24 GB RTX 4090 D GPUs. Stage 1 is the expensive pass: roughly 7-9 wall-clock
hours for the prepared K=5 splits, plus oracle labeling and reporting. Stage 2
and Stage 3 reuse the Stage-1 artifacts and are much cheaper.

## Tiny Smoke Reproduction

This mode is intended to verify the code path, schemas, deterministic splits,
Bellman labels, probe training, monitoring, and export scripts. It does not
reproduce the exact paper numbers.

```powershell
cd pandora_rag
python -m stage1.run_stage1 --datasets hotpotqa,musique,2wiki --max-k 3 --train-quota 100 --calib-quota 100 --dev-quota 100 --test-quota 100 --retriever-backend bm25 --skip-self-eval
python -m stage2.run_stage2 --datasets hotpotqa,musique,2wiki --max-k 3 --per-dataset-optimal --artifact-suffix tiny_smoke
python -m stage3.run_stage3 --datasets hotpotqa,musique,2wiki --max-k 3 --artifact-suffix tiny_smoke --gammas 0.5 --alphas 0.1,0.2
cd ..
python analysis_tools/stage3_significance.py --root-dir pandora_rag --artifact-suffix tiny_smoke --datasets hotpotqa,musique,2wiki --n-bootstrap 1000 --n-permutation 1000
```

## Stop-RAG Comparison Boundary

The public bundle does not redistribute the copied Stop-RAG comparison subtree.
It includes Pandora-authored summaries such as
`results/stop_rag_online_threshold_sweep.csv`,
`results/stop_rag_online_pareto_frontier.csv`, and
`results/stop_rag_matched_budget.csv`. To regenerate those summaries from raw
Stop-RAG online-test artifacts, obtain the upstream Stop-RAG code under its own
terms and run:

```powershell
python analysis_tools/stop_rag_make_pareto.py --input-root <path-to-stop-rag-online-test-results>
```

The paper treats this comparison as a diagnostic matched-budget frontier rather
than a claim that the third-party baseline code is redistributed by this bundle.

## Freezing the Public Bundle

From this directory, stage a fresh public-release-shaped copy:

```powershell
powershell -ExecutionPolicy Bypass -File scripts/freeze_public_bundle.ps1 -OutputDir ..\pandora_rag_public_release
```

The helper copies only the public release contents and fails if forbidden paths
such as `baselines/`, `.env`, `__pycache__`, or `.pytest_cache` appear in the
staged output.
