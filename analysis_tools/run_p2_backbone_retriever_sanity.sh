#!/usr/bin/env bash
# P2: Small cross-retriever sanity check (bm25 vs Contriever+BGE) using the same generator as the main experiment, default Llama-3.1-8B.
# Use isolated --root-dir values to avoid mixing cache/trajectories with the main run.
#
# Prerequisite: vLLM is running at OPENAI_API_BASE, default http://127.0.0.1:8000/v1; Contriever+BGE requires a GPU via RETRIEVER_DEVICE.
#
# Usage:
#   chmod +x scripts/run_p2_backbone_retriever_sanity.sh
#   ./scripts/run_p2_backbone_retriever_sanity.sh
#
# Optional environment variables:
#   P2_REPO_ROOT        Repository root, default: parent of the script directory
#   P2_BASE             Isolated run root, default: runs/p2_backbone_sanity
#   P2_DATASETS         Comma-separated list, default: hotpotqa; 2wiki can be added
#   P2_TRAIN_QUOTA and related vars    Small-sample quotas, default train=200 calib=80 dev=80 test=120
#   P2_COPY_DATA_FROM   If set to the current repo root, cp -a data into each root-dir to avoid repeated dataset downloads; each run still needs its own cache.
#   RETRIEVER_DEVICE    Used by contriever_bge, default cuda:2
#   HIDDEN_STATE_DEVICE Per-step hidden extraction, default cuda:1, separate from RETRIEVER_DEVICE

set -euo pipefail

P2_REPO_ROOT="${P2_REPO_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
cd "${P2_REPO_ROOT}"

P2_BASE="${P2_BASE:-runs/p2_backbone_sanity}"
P2_DATASETS="${P2_DATASETS:-hotpotqa}"
TRAIN_Q="${P2_TRAIN_QUOTA:-200}"
CALIB_Q="${P2_CALIB_QUOTA:-80}"
DEV_Q="${P2_DEV_QUOTA:-80}"
TEST_Q="${P2_TEST_QUOTA:-120}"

ROOT_BM25="${P2_BASE}/bm25"
ROOT_DENSE="${P2_BASE}/contriever_bge"

if [[ -n "${P2_COPY_DATA_FROM:-}" ]]; then
  for R in "${ROOT_BM25}" "${ROOT_DENSE}"; do
    mkdir -p "${R}"
    if [[ ! -d "${R}/data/processed" ]]; then
      echo "Copying data from ${P2_COPY_DATA_FROM} -> ${R}/data"
      cp -a "${P2_COPY_DATA_FROM}/data" "${R}/"
    fi
  done
fi

export PYTHONPATH="${P2_REPO_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"

# Give vLLM its own physical GPU; avoid putting Contriever+BGE and per-step hidden extraction on the same GPU due to OOM risk.
# Defaults: retrieval cuda:2 and hidden cuda:1 unless explicitly set.
export RETRIEVER_DEVICE="${RETRIEVER_DEVICE:-cuda:2}"
export HIDDEN_STATE_DEVICE="${HIDDEN_STATE_DEVICE:-cuda:1}"

run_stage1() {
  local root_dir="$1"
  local backend="$2"
  echo "=== Stage1 root=${root_dir} retriever-backend=${backend} ==="
  python -m stage1.run_stage1 \
    --root-dir "${root_dir}" \
    --datasets "${P2_DATASETS}" \
    --train-quota "${TRAIN_Q}" \
    --calib-quota "${CALIB_Q}" \
    --dev-quota "${DEV_Q}" \
    --test-quota "${TEST_Q}" \
    --retriever-backend "${backend}" \
    --skip-self-eval \
    --collect-splits train,calib,dev,test
}

run_stage1 "${ROOT_BM25}" "bm25"
run_stage1 "${ROOT_DENSE}" "contriever_bge"

echo "=== Aggregate P2 table ==="
python scripts/p2_backbone_retriever_aggregate.py \
  --bm25-root "${ROOT_BM25}" \
  --dense-root "${ROOT_DENSE}" \
  --datasets "${P2_DATASETS}" \
  --out results/p2_backbone_retriever_sanity.csv

echo "Done. See results/p2_backbone_retriever_sanity.csv and docs/p2_backbone_retriever_sanity.md"
