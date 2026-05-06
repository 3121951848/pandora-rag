#!/usr/bin/env python3
"""
Pre-download Stage 1 resources:
  - The three multi-hop QA datasets (Hugging Face Parquet)
  - Llama-3.1-8B-Instruct weights (requires accepting Meta terms on Hugging Face and setting HF_TOKEN)

Datasets default to the China-accessible mirror https://hf-mirror.com.
Model weights: first try official https://huggingface.co by default (requires access; HTTPS_PROXY can be set). If it times out or only config files are present without
model-*.safetensors，the script automatically falls back to ModelScope (LLM-Research/Meta-Llama-3.1-8B-Instruct, usually faster in China).
You can also run directly: python ... --model --via-modelscope

Usage:
  python -u scripts/download_stage1_assets.py --datasets
  python -u scripts/download_stage1_assets.py --model
  python -u scripts/download_stage1_assets.py --model --via-modelscope
  python -u scripts/download_stage1_assets.py --all
  # Faster path (requires pip install hf_transfer):
  python -u scripts/download_stage1_assets.py --all --hf-transfer
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

# Keep this consistent with stage1.run_stage1.
# Hotpot distractor and MuSiQue only provide train/validation on the Hub; prepare_data slices test from the tail of validation.
# Calib+Dev quotas are sampled from the remaining validation pool after seed-based shuffling, with IDs disjoint from Test.
# If validation is small, as in MuSiQue, prepare_data shrinks test and prioritizes full Calib+Dev quotas; see docs/experiments.md A2.
HF_SPECS = {
    "hotpotqa": ("hotpot_qa", None, ("train", "validation"), "refs/convert/parquet", "distractor"),
    "musique": ("dgslibisey/MuSiQue", None, ("train", "validation"), None, None),
    "2wiki": ("framolfese/2WikiMultihopQA", None, ("train", "validation", "test"), None, None),
}

LLAMA_ID = "meta-llama/Meta-Llama-3.1-8B-Instruct"
# Compatible with the HF weight layout for environments that cannot reach huggingface.co directly.
MODELSCOPE_LLAMA_ID = "LLM-Research/Meta-Llama-3.1-8B-Instruct"

# Common China-accessible HF mirror; hf-mirror is Hub API path compatible and datasets/hub honor HF_ENDPOINT.
DEFAULT_CN_HF_ENDPOINT = "https://hf-mirror.com"
# Gated model: mirrors usually return 403, so use the official endpoint plus token.
OFFICIAL_HF_ENDPOINT = "https://huggingface.co"

# Shard files smaller than this are treated as incomplete/corrupt; 8B shards are several GB each.
_MIN_SHARD_BYTES = 100 * 1024 * 1024


def _configure_download_env(*, cn_mirror: bool, hf_transfer: bool) -> None:
    """Call this before importing datasets / huggingface_hub."""
    if cn_mirror:
        os.environ["HF_ENDPOINT"] = DEFAULT_CN_HF_ENDPOINT
        print(f"[hub] Using China-accessible mirror HF_ENDPOINT={DEFAULT_CN_HF_ENDPOINT}")
    if hf_transfer:
        try:
            import hf_transfer  # noqa: F401

            os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "1"
            print("[hub] Enabled hf_transfer parallel download")
        except ImportError:
            print(
                "[hub] hf_transfer is not installed; skipping parallel acceleration (run: pip install hf_transfer)",
                file=sys.stderr,
            )


def download_datasets() -> None:
    from datasets import load_dataset

    for name, (repo, config, splits, revision, data_dir) in HF_SPECS.items():
        print(f"[datasets] {name} <- {repo}" + (f" ({config})" if config else ""))
        if revision:
            print(f"  revision={revision}")
        if data_dir:
            print(f"  data_dir={data_dir}")
        for sp in splits:
            try:
                kw: dict = {}
                if revision:
                    kw["revision"] = revision
                if data_dir:
                    kw["data_dir"] = data_dir
                if config:
                    load_dataset(repo, config, split=sp, **kw)
                else:
                    load_dataset(repo, split=sp, **kw)
                print(f"  ok split={sp}")
            except Exception as e:
                print(f"  FAIL split={sp}: {e}", file=sys.stderr)
                raise


def _expected_safetensor_shards(local_dir: Path) -> set[str]:
    idx = local_dir / "model.safetensors.index.json"
    if not idx.is_file():
        return set()
    try:
        data = json.loads(idx.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return set()
    wm = data.get("weight_map")
    if not isinstance(wm, dict):
        return set()
    return {str(v) for v in wm.values() if isinstance(v, str) and v.endswith(".safetensors")}


def llama_weights_complete(local_dir: Path) -> bool:
    """Check for usable Llama safetensors shards to avoid false success after Hub timeouts."""
    local_dir = local_dir.resolve()
    single = local_dir / "model.safetensors"
    if single.is_file() and single.stat().st_size >= _MIN_SHARD_BYTES:
        return True
    shards = _expected_safetensor_shards(local_dir)
    if shards:
        for name in shards:
            p = local_dir / name
            if not p.is_file() or p.stat().st_size < _MIN_SHARD_BYTES:
                return False
        return True
    for p in local_dir.glob("model-*-of-*.safetensors"):
        if p.is_file() and p.stat().st_size >= _MIN_SHARD_BYTES:
            return True
    return False


def _download_model_hf(local_dir: Path, token: str | bool) -> None:
    from huggingface_hub import snapshot_download

    os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "600")
    os.environ.setdefault("HF_HUB_ETAG_TIMEOUT", "120")
    print(f"[model] Hugging Face: {LLAMA_ID} -> {local_dir}")
    print(f"[model] endpoint={OFFICIAL_HF_ENDPOINT}(set HTTPS_PROXY if needed for network access)")
    if token is True:
        print("[model] HF_TOKEN is not set; using the saved token under HF_HOME")
    snapshot_download(
        repo_id=LLAMA_ID,
        local_dir=str(local_dir),
        token=token,
        endpoint=OFFICIAL_HF_ENDPOINT,
    )


def _download_model_modelscope(local_dir: Path) -> None:
    from modelscope import snapshot_download as ms_snapshot_download

    print(f"[model] ModelScope: {MODELSCOPE_LLAMA_ID} -> {local_dir}")
    ms_snapshot_download(MODELSCOPE_LLAMA_ID, local_dir=str(local_dir))


def download_model(local_dir: Path, *, via_modelscope: bool) -> None:
    raw = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    token: str | bool = raw.strip() if (raw or "").strip() else True
    local_dir = local_dir.resolve()
    local_dir.parent.mkdir(parents=True, exist_ok=True)

    if via_modelscope:
        _download_model_modelscope(local_dir)
    else:
        try:
            _download_model_hf(local_dir, token)
        except Exception as e:
            print(f"[model] Hugging Face download failed; trying ModelScope: {e}", file=sys.stderr)
        if not llama_weights_complete(local_dir):
            print(
                "[model] Complete safetensors shards were not detected, often due to huggingface.co timeouts; "
                "falling back to ModelScope for weights...",
                file=sys.stderr,
            )
            _download_model_modelscope(local_dir)

    if not llama_weights_complete(local_dir):
        raise RuntimeError(
            "Model weights are still incomplete. Try:"
            "1) export HTTPS_PROXY=... and retry the official Hub;"
            "2) python -u scripts/download_stage1_assets.py --model --via-modelscope；"
            "3) pip install -U modelscope"
        )
    print("  ok")


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description="Download Stage-1 datasets and Llama 3.1 8B weights")
    parser.add_argument("--datasets", action="store_true", help="Download HotpotQA, MuSiQue, 2WikiMultihopQA")
    parser.add_argument("--model", action="store_true", help=f"Download {LLAMA_ID} (needs HF_TOKEN + license)")
    parser.add_argument("--all", action="store_true", help="Both --datasets and --model")
    parser.add_argument(
        "--no-cn-mirror",
        action="store_true",
        help="Do not force the China-accessible mirror; use official huggingface.co or the HF_ENDPOINT you exported.",
    )
    parser.add_argument(
        "--hf-transfer",
        action="store_true",
        help="Enable Hugging Face hf_transfer multi-connection download; requires pip install hf_transfer.",
    )
    parser.add_argument(
        "--model-dir",
        type=str,
        default=str(root / "models" / "Meta-Llama-3.1-8B-Instruct"),
        help="Directory for Llama weights",
    )
    parser.add_argument(
        "--via-modelscope",
        action="store_true",
        help="Download only from ModelScope, skipping Hugging Face; useful when huggingface.co is unreachable.",
    )
    args = parser.parse_args()
    if not args.datasets and not args.model and not args.all:
        parser.print_help()
        sys.exit(1)

    from pretest.hf_env import init_pandora_hf_home

    init_pandora_hf_home(root=root)

    _configure_download_env(cn_mirror=not args.no_cn_mirror, hf_transfer=args.hf_transfer)

    if args.all or args.datasets:
        download_datasets()
    if args.all or args.model:
        try:
            download_model(Path(args.model_dir), via_modelscope=args.via_modelscope)
        except Exception as e:
            print(
                "\nModel download failed.\n"
                "- If huggingface.co is unreachable from your network, use\n"
                f"    python -u scripts/download_stage1_assets.py --model --via-modelscope --model-dir {args.model_dir}\n"
                "- If using the official Hub, ensure huggingface.co is reachable (HTTPS_PROXY may help),\n"
                "  accept the license at https://huggingface.co/meta-llama/Meta-Llama-3.1-8B-Instruct, and export HF_TOKEN=...\n"
                f"Details: {e}\n",
                file=sys.stderr,
            )
            raise SystemExit(1) from e


if __name__ == "__main__":
    main()
