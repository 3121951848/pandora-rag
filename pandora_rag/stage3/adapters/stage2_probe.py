"""
Stage 2 probe loading and per-step continuation-probability inference; this is the only recommended place to import Stage 2 internals heavily.

If Stage 2 changes:
  - checkpoint fields, Probe architecture, shallow-feature concatenation, or serialized StandardScaler format,
align those changes here first; the rest of Stage 3 only uses returned ``continue_prob`` values and numpy features.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
from sklearn.preprocessing import StandardScaler

from stage2.run_stage2 import (
    ProbeMLP,
    ProbeMLP_v2,
    ProbeSequenceGRU,
    Stage2Config,
    _build_autoreg_step_feature_map,
    _build_step_feature_map,
    _infer_hidden_dim,
    _load_hidden_map,
    _load_trajectories,
    _precompute_probe_probs_autoreg_mlp,
    _precompute_probe_probs_from_map,
    _precompute_probe_probs_gru,
    _simulate_probe_policy_from_probs,
    _stage2_artifact_tag,
)


@dataclass(frozen=True)
class Stage2ProbeBundle:
    model: torch.nn.Module
    scaler: StandardScaler
    probe_threshold: float
    shallow_feature_dim: int
    dual_input: bool
    shallow_only: bool
    hidden_state_key: str
    seq_history_features: bool = False
    sequence_gru: bool = False
    probe_feature_mode: str = "full"


def default_probe_checkpoint_path(cfg: Stage2Config, dataset: str) -> Path:
    tag = _stage2_artifact_tag(cfg)
    return cfg.artifacts_probe_dir / dataset / f"probe_mlp{tag}.pt"


PER_DATASET_BEST_SUFFIX: Dict[str, str] = {
    "hotpotqa": "pdopt_binary_last_token",
    "musique": "pdopt_binary_last_token",
    "2wiki": "pdopt_binary_hidden_residual",
}


def find_best_probe_checkpoint(
    artifacts_dir: Path,
    dataset: str,
    preferred_suffix: str = "pdopt_best",
) -> Optional[Path]:
    """
    Automatically search for the best checkpoint under artifacts/probe/{dataset}/.
    Priority: preferred_suffix -> per-dataset optimum -> pdopt_best -> default empty suffix.
    """
    base = artifacts_dir / dataset
    if not base.is_dir():
        return None

    ds_best = PER_DATASET_BEST_SUFFIX.get(dataset.lower(), "pdopt_binary_last_token")
    candidates = [
        f"probe_mlp_{preferred_suffix}.pt",
        f"probe_mlp_{ds_best}.pt",
        "probe_mlp_pdopt_best.pt",
        "probe_mlp_pdopt_binary_last_token.pt",
        "probe_mlp.pt",
    ]
    for name in candidates:
        p = base / name
        if p.exists():
            return p
    pts = sorted(base.glob("probe_mlp*.pt"), key=lambda x: x.stat().st_mtime, reverse=True)
    return pts[0] if pts else None


def load_stage2_probe_bundle(checkpoint: Path, device: torch.device) -> Stage2ProbeBundle:
    try:
        ckpt = torch.load(str(checkpoint), map_location=device, weights_only=False)
    except TypeError:
        ckpt = torch.load(str(checkpoint), map_location=device)
    shallow_only = bool(ckpt.get("shallow_only", False))
    sdim = int(ckpt["shallow_feature_dim"])
    dropout = float(ckpt["dropout"])
    arch = str(ckpt.get("probe_arch", "mlp_v2"))
    seq_hist = bool(ckpt.get("seq_history_features", False))
    seq_gru = bool(ckpt.get("sequence_gru", False))
    state_dict = ckpt["model_state_dict"]

    # Some newer Stage2 checkpoints carry stale width metadata even though the
    # saved weights are correct; infer runtime dims from state_dict when needed.
    compress_dim = int(ckpt.get("compress_dim") or 0)
    if "lin_h.weight" in state_dict:
        compress_dim = int(state_dict["lin_h.weight"].shape[0])

    fuse_dim = int(ckpt.get("fuse_dim") or 0)
    if "classifier.0.weight" in state_dict:
        fuse_dim = int(state_dict["classifier.0.weight"].shape[0])

    gru_hidden_dim = int(ckpt.get("gru_hidden_dim") or 0)
    if "gru.weight_hh_l0" in state_dict:
        gru_hidden_dim = int(state_dict["gru.weight_hh_l0"].shape[1])
    hidden_branch_residual = bool(ckpt.get("hidden_branch_residual", False))
    if any(k.startswith("residual_h.") for k in state_dict):
        hidden_branch_residual = True

    if shallow_only:
        model = ProbeMLP(sdim, int(ckpt["mlp_hidden_dim"]), dropout).to(device)
    elif arch == "mlp_v2":
        model = ProbeMLP_v2(
            int(ckpt["stage1_hidden_dim"]),
            sdim,
            compress_dim,
            fuse_dim,
            dropout,
            hidden_branch_residual=hidden_branch_residual,
        ).to(device)
    elif arch == "mlp_v2_gru":
        model = ProbeSequenceGRU(
            int(ckpt["stage1_hidden_dim"]),
            sdim,
            compress_dim,
            fuse_dim,
            gru_hidden_dim or 128,
            dropout,
            hidden_branch_residual=hidden_branch_residual,
        ).to(device)
    else:
        raise ValueError(
            f"Unsupported Stage 2 checkpoint probe_arch={arch!r}; supported: mlp / mlp_v2 / mlp_v2_gru."
        )

    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    scaler = StandardScaler()
    scaler.mean_ = np.asarray(ckpt["scaler_mean"], dtype=np.float64)
    scaler.scale_ = np.asarray(ckpt["scaler_scale"], dtype=np.float64)
    scaler.var_ = scaler.scale_ ** 2
    scaler.n_features_in_ = int(scaler.mean_.shape[0])
    scaler.n_samples_seen_ = 1

    dual = isinstance(model, (ProbeMLP_v2, ProbeSequenceGRU))
    return Stage2ProbeBundle(
        model=model,
        scaler=scaler,
        probe_threshold=float(ckpt["threshold"]),
        shallow_feature_dim=sdim,
        dual_input=dual,
        shallow_only=shallow_only,
        hidden_state_key=str(ckpt.get("hidden_state_key", "last_token")),
        seq_history_features=seq_hist,
        sequence_gru=seq_gru,
        probe_feature_mode=str(ckpt.get("probe_feature_mode", "full")),
    )


def load_trajectories_and_step_features(
    cfg: Stage2Config,
    dataset: str,
    split: str,
    bundle: Stage2ProbeBundle,
) -> Tuple[List[Dict[str, Any]], Dict[Tuple[str, int], np.ndarray], Dict[Tuple[str, int], np.ndarray], int]:
    trajs = _load_trajectories(cfg, dataset, split)
    if bundle.shallow_only:
        hd = 0
        hmap: Dict[Tuple[str, int], np.ndarray] = {}
    else:
        hd = _infer_hidden_dim(cfg, dataset, split, bundle.hidden_state_key)
        hmap = _load_hidden_map(cfg, dataset, split, hd, bundle.hidden_state_key)
    if bundle.seq_history_features and not bundle.shallow_only:
        feat_map = _build_autoreg_step_feature_map(trajs, hmap, hd, cfg, bundle.model, bundle.scaler)
    else:
        feat_map = _build_step_feature_map(trajs, hmap, hd, cfg)
    return trajs, feat_map, hmap, hd


def precompute_continue_probabilities(
    trajectories: List[Dict[str, Any]],
    feat_map: Dict[Tuple[str, int], np.ndarray],
    hidden_map: Dict[Tuple[str, int], np.ndarray],
    hidden_dim: int,
    bundle: Stage2ProbeBundle,
    cfg: Stage2Config,
) -> Dict[Tuple[str, int], float]:
    if bundle.sequence_gru:
        return _precompute_probe_probs_gru(
            trajectories,
            hidden_map,
            hidden_dim,
            cfg,
            bundle.model,
            bundle.scaler,
        )
    if bundle.seq_history_features:
        return _precompute_probe_probs_autoreg_mlp(
            trajectories,
            hidden_map,
            hidden_dim,
            cfg,
            bundle.model,
            bundle.scaler,
        )
    return _precompute_probe_probs_from_map(feat_map, bundle.model, bundle.scaler, cfg)


def shallow_features_from_map(
    feat_map: Dict[Tuple[str, int], np.ndarray],
    shallow_dim: int,
) -> Dict[Tuple[str, int], np.ndarray]:
    """Extract the shallow subvector from the Stage 2 per-step concatenated vector for the quality model."""
    return {k: np.asarray(v[:shallow_dim], dtype=np.float32) for k, v in feat_map.items()}


def simulate_probe_baseline(
    trajectories: List[Dict[str, Any]],
    continue_probs: Dict[Tuple[str, int], float],
    probe_threshold: float,
    cfg: Stage2Config,
) -> List[Dict[str, Any]]:
    """No E-value; matches Stage 2 test-set Probe behavior for the same precomputed probabilities."""
    return _simulate_probe_policy_from_probs(trajectories, probe_threshold, cfg, continue_probs)
