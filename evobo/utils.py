from __future__ import annotations
import yaml
import torch
from torch import Tensor
from evobo.types import DesignSpace, Observation
from evobo.kernel import compute_kappa_zz

def normalize(value: float, bounds: tuple[float, float]) -> float:
    return (value - bounds[0]) / (bounds[1] - bounds[0])

def denormalize(value: float, bounds: tuple[float, float]) -> float:
    return value * (bounds[1] - bounds[0]) + bounds[0]

from pathlib import Path

def load_yaml(path: str | Path) -> dict:
    with open(path, "r") as f:
        return yaml.safe_load(f)

_CONFIG_PATH = Path(__file__).parent.parent / "config" / "hyperparameters.yaml"
_config: dict | None = None

def get_config() -> dict:
    global _config
    if _config is None:
        _config = load_yaml(_CONFIG_PATH)
    return _config

###################
# Surrogate stuff #
###################
def _safe_cholesky(A: Tensor) -> Tensor:
    """Cholesky with adaptive jitter. Differentiable."""
    import warnings
    cfg = get_config()
    max_iters = cfg["safe_cholesky"]["max_iters"]
    jitter = cfg["safe_cholesky"]["init_jitter"]
    applied_jitter = 0.0
    for _ in range(max_iters):
        try:
            L = torch.linalg.cholesky(A)
            if applied_jitter > 0.0:
                warnings.warn(
                    f"Kernel matrix required jitter={applied_jitter:.2e} to be positive definite. "
                    "This may indicate numerical instability or near-duplicate observations.",
                    RuntimeWarning,
                    stacklevel=3,
                )
            return L
        except RuntimeError:
            A = A + jitter * torch.eye(A.shape[0], dtype=A.dtype, device=A.device)
            applied_jitter += jitter
            jitter *= 10
    raise RuntimeError("Matrix not positive definite after jitter augmentation.")



def observations_to_tensors(
    observations: list[Observation],
    design_space: DesignSpace,
) -> tuple[Tensor, Tensor, list[list[str]]]:
    """
    Convert observations to normalized tensors for GP fitting.
    """
    n = len(observations)
    param_names = design_space.get_ordered_param_names()
    d = len(param_names)

    train_x = torch.zeros(n, d, dtype=torch.float64)
    train_y = torch.zeros(n, dtype=torch.float64)
    marginal_masks: list[list[str]] = []

    for i, obs in enumerate(observations):
        train_y[i] = obs.outcome
        marginal_masks.append(list(obs.marginal_for))
        for j, param_name in enumerate(param_names):
            param = design_space.parameters[param_name]
            if param_name in obs.marginal_for:
                train_x[i, j] = float("nan")
            elif param_name in obs.values:
                train_x[i, j] = normalize(obs.values[param_name], param.bounds)
    return train_x, train_y, marginal_masks


def stratified_initial_conditions(
    n_restarts: int,
    active_dim: int,
    new_dim_indices: list[int],
    n_bins: int,
    device: torch.device | None = None,
    dtype: torch.dtype = torch.float64,
) -> Tensor:
    """
    Generate initial conditions for multi-start acquisition optimization
    with stratified starts along new dimensions.
    """
    # Start with uniform random in [0, 1]
    X = torch.rand(n_restarts, 1, active_dim, device=device, dtype=dtype)

    # For each new dimension, stratify
    for dim_idx in new_dim_indices:
        bin_edges = torch.linspace(0, 1, n_bins + 1, device=device, dtype=dtype)
        for i in range(n_restarts):
            bin_idx = i % n_bins
            low = bin_edges[bin_idx]
            high = bin_edges[bin_idx + 1]
            # Sample uniformly within the bin
            X[i, 0, dim_idx] = low + (high - low) * torch.rand(1, device=device, dtype=dtype)
    return X
