"""
Arc kernel for the Conditional baseline (Hutter & Osborne 2013; Swersky et al. 2014).

For parameters that are recorded in every observation, uses the standard ARD-RBF
factor (delegated to ``compute_rbf_1d`` from the main kernel module).

For parameters that are missing in at least one observation, uses the Arc kernel:

    g(x) = (0, 0)                                           if x is missing
    g(x) = omega * (sin(pi * rho * x), cos(pi * rho * x))   if x is recorded

    k_arc(x, x') = exp(-||g(x) - g(x')||^2 / 2)

Three cases for a pair (i, j):
    both missing   :  d^2 = 0                                      -> factor = 1
    one missing    :  d^2 = omega^2                                 -> factor = exp(-omega^2 / 2)
    both recorded  :  d^2 = 2*omega^2*(1 - cos(pi*rho*(x_i - x_j))) -> factor = exp(-d^2 / 2)

This is positive semi-definite because it is an RBF kernel on the 2-D embedding g.
"""
from __future__ import annotations

import math
import torch
from torch import Tensor
from evobo.types import DesignSpace, Observation
from evobo.kernel import compute_rbf_1d


# ------------------------------------------------------------------
# Per-dimension Arc kernel factor
# ------------------------------------------------------------------

def arc_dimension_covariance(
    dim_name: str,
    omega: Tensor,
    rho: Tensor,
    observations: list[Observation],
    train_x_col: Tensor,
) -> Tensor:
    """
    Per-dimension covariance factor using the Arc kernel.

    Used only for dimensions that have at least one marginal observation.
    """
    n = len(observations)
    marginal_mask = torch.tensor(
        [dim_name in obs.marginal_for for obs in observations],
        dtype=torch.bool,
        device=train_x_col.device,
    )
    x_safe = train_x_col.nan_to_num(nan=0.5)

    # Pre-compute all pairwise Arc kernel values (both-recorded case)
    diff = x_safe.unsqueeze(1) - x_safe.unsqueeze(0)  # (n, n)
    d2 = 2 * omega ** 2 * (1 - torch.cos(math.pi * rho * diff))
    K_arc = torch.exp(-d2 / 2)

    # One-missing factor (symmetric)
    factor_one_missing = torch.exp(-omega ** 2 / 2)

    K_dim = torch.zeros(n, n, dtype=train_x_col.dtype, device=train_x_col.device)

    marginal_i = marginal_mask.unsqueeze(1).expand(n, n)
    marginal_j = marginal_mask.unsqueeze(0).expand(n, n)

    # Case 1: both marginal -> factor = 1
    both_marginal = marginal_i & marginal_j
    K_dim[both_marginal] = 1.0

    # Case 2: i marginal, j pointwise -> exp(-omega^2/2)
    i_marg_j_pw = marginal_i & ~marginal_j
    K_dim[i_marg_j_pw] = factor_one_missing.to(K_dim.dtype)

    # Case 3: j marginal, i pointwise -> exp(-omega^2/2)
    j_marg_i_pw = ~marginal_i & marginal_j
    K_dim[j_marg_i_pw] = factor_one_missing.to(K_dim.dtype)

    # Case 4: both pointwise -> arc kernel
    both_pw = ~marginal_i & ~marginal_j
    K_dim[both_pw] = K_arc[both_pw].to(K_dim.dtype)

    return K_dim


# ------------------------------------------------------------------
# Full training covariance
# ------------------------------------------------------------------

def compute_K_conditional(
    train_x: Tensor,
    observations: list[Observation],
    design_space: DesignSpace,
    lengthscales: Tensor,
    outputscale: Tensor,
    omega: Tensor,
    rho: Tensor,
    has_missing: list[bool],
) -> Tensor:
    """Product kernel K(X, X) using Arc kernel for dims with missing obs."""
    n = train_x.shape[0]
    param_names = design_space.get_ordered_param_names()
    K = torch.ones(n, n, dtype=train_x.dtype, device=train_x.device)

    for j, param_name in enumerate(param_names):
        if has_missing[j]:
            K_dim = arc_dimension_covariance(
                param_name, omega[j], rho[j], observations, train_x[:, j],
            )
        else:
            x_safe = train_x[:, j].nan_to_num(nan=0.5)
            K_dim = compute_rbf_1d(x_safe, x_safe, lengthscales[j])
        K = K * K_dim

    return outputscale * K


# ------------------------------------------------------------------
# Cross-covariance k(X*, X)
# ------------------------------------------------------------------

def compute_kstar_conditional(
    x_query: Tensor,
    train_x: Tensor,
    observations: list[Observation],
    design_space: DesignSpace,
    lengthscales: Tensor,
    outputscale: Tensor,
    omega: Tensor,
    rho: Tensor,
    has_missing: list[bool],
) -> Tensor:
    """Cross-covariance k*(X_query, X_train)."""
    m = x_query.shape[0]
    n = train_x.shape[0]
    param_names = design_space.get_ordered_param_names()
    removed_params = design_space.get_removed_param_names()

    K_star = torch.ones(m, n, dtype=x_query.dtype, device=x_query.device)

    for j, param_name in enumerate(param_names):
        z_query = x_query[:, j]
        z_train = train_x[:, j]
        z_train_safe = z_train.nan_to_num(nan=0.5)
        query_marginal = param_name in removed_params

        train_marginal_mask = torch.tensor(
            [param_name in obs.marginal_for for obs in observations],
            dtype=torch.bool, device=x_query.device,
        )
        marginal_idx = train_marginal_mask.nonzero(as_tuple=True)[0]
        pointwise_idx = (~train_marginal_mask).nonzero(as_tuple=True)[0]

        K_dim = torch.zeros(m, n, dtype=x_query.dtype, device=x_query.device)

        if has_missing[j]:
            # This dimension uses the Arc kernel
            om = omega[j]
            rh = rho[j]
            factor_one_missing = torch.exp(-om ** 2 / 2)

            if query_marginal:
                # Query marginal, train marginal -> 1
                if len(marginal_idx) > 0:
                    K_dim[:, marginal_idx] = 1.0
                # Query marginal, train pointwise -> exp(-omega^2/2)
                if len(pointwise_idx) > 0:
                    K_dim[:, pointwise_idx] = factor_one_missing.to(K_dim.dtype)
            else:
                # Query pointwise, train marginal -> exp(-omega^2/2)
                if len(marginal_idx) > 0:
                    K_dim[:, marginal_idx] = factor_one_missing.to(K_dim.dtype)
                # Query pointwise, train pointwise -> arc kernel
                if len(pointwise_idx) > 0:
                    diff = z_query.unsqueeze(1) - z_train_safe.unsqueeze(0)
                    d2 = 2 * om ** 2 * (1 - torch.cos(math.pi * rh * diff))
                    K_arc = torch.exp(-d2 / 2)
                    K_dim[:, pointwise_idx] = K_arc[:, pointwise_idx]
        else:
            # Standard RBF dimension
            ell = lengthscales[j]
            if query_marginal:
                # Removed dim with no missing obs (shouldn't normally happen,
                # but handle for safety): use kappa_z / kappa_zz from main kernel
                from evobo.kernel import compute_kappa_z, compute_kappa_zz
                kappa_zz = compute_kappa_zz(ell)
                kappa_z_train = compute_kappa_z(z_train_safe, ell)
                if len(marginal_idx) > 0:
                    K_dim[:, marginal_idx] = kappa_zz.to(K_dim.dtype)
                if len(pointwise_idx) > 0:
                    K_dim[:, pointwise_idx] = kappa_z_train[pointwise_idx].unsqueeze(0).expand(m, -1)
            else:
                # Standard query-pointwise, train-pointwise RBF
                diff = z_query.unsqueeze(1) - z_train_safe.unsqueeze(0)
                K_rbf = torch.exp(-diff ** 2 / (2 * ell ** 2))
                if len(marginal_idx) > 0:
                    from evobo.kernel import compute_kappa_z
                    kappa_z_query = compute_kappa_z(z_query, ell)
                    K_dim[:, marginal_idx] = kappa_z_query.unsqueeze(1).expand(-1, len(marginal_idx))
                if len(pointwise_idx) > 0:
                    K_dim[:, pointwise_idx] = K_rbf[:, pointwise_idx]

        K_star = K_star * K_dim

    return outputscale * K_star


# ------------------------------------------------------------------
# Query-query diagonal  k(x*, x*)  for posterior variance
# ------------------------------------------------------------------

def query_diag_conditional(
    x_query: Tensor,
    design_space: DesignSpace,
    lengthscales: Tensor,
    outputscale: Tensor,
    omega: Tensor,
    rho: Tensor,
    has_missing: list[bool],
) -> Tensor:
    """Diagonal of k(X*, X*) for the Conditional kernel.

    Active dims: both-recorded at x=x' -> d^2=0 -> factor=1 (Arc or RBF).
    Removed dims with has_missing: both-marginal -> factor=1.
    Removed dims without has_missing: kappa_zz (standard marginalization behaviour).
    """
    m = x_query.shape[0]
    removed = set(design_space.get_removed_param_names())
    param_names = design_space.get_ordered_param_names()

    diag_val = outputscale
    for j, name in enumerate(param_names):
        if name in removed and not has_missing[j]:
            from evobo.kernel import compute_kappa_zz
            diag_val = diag_val * compute_kappa_zz(lengthscales[j])
        # For removed dims WITH has_missing: Arc kernel -> both marginal -> 1
        # For active dims: k(x,x) = 1 for both RBF and Arc -> no multiplication
    return diag_val.expand(m)
