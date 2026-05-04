# Pandora-RAG

[![License](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](LICENSE)

This repository contains the official code for **Pandora-RAG**, an adaptive stopping framework for multi-hop retrieval-augmented generation with anytime-valid risk monitoring.

> **📄 Paper**: Submitted for anonymous peer review (NeurIPS 2026).

## Overview

Pandora-RAG formulates iterative multi-hop RAG stopping as a finite-horizon optimal stopping problem. It combines three components:

1. **Bellman Oracle** — derives optimal stop/continue decisions from fully rolled-out trajectories, serving as both a structural upper bound and supervision source.
2. **Neural Probe** — a lightweight classifier trained on LLM hidden states and retrieval features that predicts whether to continue or stop at each step.
3. **E-value Monitor** — an anytime-valid risk monitor that tracks the adaptively stopped answer stream when delayed or audited outcomes become available.

On HotpotQA, MuSiQue, and 2WikiMultiHopQA, Pandora-RAG recovers 77.9–84.7% of oracle F1 while using only 1.70–3.32 retrieval steps on average.

## Repository Layout

```
├── pandora_rag/          # Main method code (Stage 1–3 pipelines)
│   ├── stage1/           # Trajectory collection & Bellman oracle labels
│   ├── stage2/           # Probe training & threshold selection
│   ├── stage3/           # E-value monitoring & evaluation
│   ├── pretest/          # LLM client, retriever, utilities
│   └── qa_shared/        # QA metrics & prompt templates
├── analysis_tools/       # Paper analysis scripts (tables, plots, significance)
├── repro/splits/         # Deterministic seed-42 split manifests
├── results/              # Compact CSV/JSON summaries for paper tables
├── REPRODUCIBILITY.md    # Full reproduction guide
├── requirements.txt      # Python dependencies
└── .env.example          # Environment variable template
```

## Quick Start

```bash
# Create virtual environment
python -m venv .venv
source .venv/bin/activate  # or .\.venv\Scripts\Activate.ps1 on Windows

# Install dependencies
pip install -r requirements.txt

# Run a smoke test (K=3, 100 examples per split)
cd pandora_rag
python -m stage1.run_stage1 --datasets hotpotqa --max-k 3 --train-quota 100 --calib-quota 100 --dev-quota 100 --test-quota 100
```

See **[REPRODUCIBILITY.md](REPRODUCIBILITY.md)** for the full reproduction path, environment setup, data/model preparation, and Stop-RAG comparison details.

## Key Entry Points

| Stage | Entry Point | Purpose |
|-------|------------|---------|
| Stage 1 | `pandora_rag/stage1/run_stage1.py` | Trajectory rollouts & Bellman labels |
| Stage 2 | `pandora_rag/stage2/run_stage2.py` | Probe training & threshold tuning |
| Stage 3 | `pandora_rag/stage3/run_stage3.py` | E-value monitoring & CP comparison |
| Analysis | `analysis_tools/stage3_make_final_pareto.py` | Pareto frontier plots |
| Analysis | `analysis_tools/stage3_significance.py` | Paired bootstrap & randomization tests |

## License

The Pandora-authored code in `pandora_rag/` and `analysis_tools/` is released under the [Apache License 2.0](LICENSE). See [NOTICE](NOTICE) and [THIRD_PARTY.md](THIRD_PARTY.md) for details on third-party assets.

**Note**: This repository does **not** redistribute benchmark datasets, model weights, or the Stop-RAG comparison subtree. Users must obtain these from their respective upstream providers under their own terms. See [REPRODUCIBILITY.md](REPRODUCIBILITY.md) for access instructions.

## Citation

If you use this code in your research, please cite the corresponding paper (to be updated upon publication).

