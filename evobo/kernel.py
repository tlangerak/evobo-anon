from __future__ import annotations
import math
import torch
from torch import Tensor
from evobo.types import DesignSpace, Observation


def compute_kappa_z(
    z_prime: Tensor,
    ell_z: Tensor,
) -> Tensor:
    
    
    """
    Mathematical Form:
    kappa_z(z') = integral_{a}^{b} k(z, z') * p(z) dz
                = ell * sqrt(pi/2) / (b-a) * [erf((b-z')/(ell*sqrt(2)))
                                                - erf((a-z')/(ell*sqrt(2)))]

    """
    
    sqrt2 = math.sqrt(2)
    coeff = ell_z * math.sqrt(math.pi / 2) 
    arg_upper = (1 - z_prime) / (ell_z * sqrt2)
    arg_lower = - z_prime / (ell_z * sqrt2)
    result = coeff * (torch.erf(arg_upper) - torch.erf(arg_lower))
    return torch.clamp(result, min=1e-6)


def compute_kappa_zz(ell_z: Tensor) -> Tensor:
    """
    Mathematical Form:
        kappa_zz = integral_{a}^{b} integral_{a}^{b} k(z, z') p(z) p(z') dz dz'
                 = ell * sqrt(2*pi) / delta * erf(delta / (ell*sqrt(2))) + 2*ell^2/delta^2 * (exp(-delta^2 / (2*ell^2)) - 1)
    """
    sqrt2 = math.sqrt(2)

    erf_arg = 1 / (ell_z * sqrt2)
    term1 = ell_z * math.sqrt(2 * math.pi) / 1 * torch.erf(erf_arg)

    exp_arg = -1 / (2 * ell_z**2)
    term2 = 2 * ell_z**2 / 1 * (torch.exp(exp_arg) - 1)

    result = term1 + term2

    return torch.clamp(result, min=1e-6)


def compute_rbf_1d(z_i: Tensor, z_j: Tensor, ell: Tensor) -> Tensor:
    """
    Mathematical Form:
        k(z_i, z_j) = exp(-(z_i - z_j)^2 / (2 * ell^2))
    """
    # Compute pairwise differences: (n, 1) - (1, m) -> (n, m)
    diff = z_i.unsqueeze(1) - z_j.unsqueeze(0)
    return torch.exp(-diff**2 / (2 * ell**2))


def design_dimension_covariance(
    dim_name: str,
    lengthscale: Tensor,
    observations: list[Observation],
    train_x_col: Tensor,
) -> Tensor:
    """
    PER DIMENSION COVARIANCE. DIMENSION REFERS TO DESIGN DIMENSION, NOT DIMENSIONOF K 

    For each pair of observations (i, j), we have four cases depending on
    whether each observation is marginal (z-averaged) or pointwise for this dimension:

    Case 1: Both marginal      -> K[i,j] = kappa_zz
    Case 2: i marginal, j not  -> K[i,j] = kappa_z(z_j)
    Case 3: j marginal, i not  -> K[i,j] = kappa_z(z_i)
    Case 4: Both pointwise     -> K[i,j] = k(z_i, z_j)  [standard RBF]

    
    basically a n x n matrics of kappa for thaat dimension given (x, x')
    
    """
    n = len(observations)

    # Determine which observations are marginal for this dimension
    # marginal_mask[i] = True if observation i was made without knowing z
    marginal_mask = torch.tensor(
        [dim_name in obs.marginal_for for obs in observations],
        dtype=torch.bool,
        device=train_x_col.device,
    )
    
    # NaN entries in train_x_col are placeholders for marginal observations.
    # They don't affect the forward pass (masked away), but autograd propagates
    # NaN gradients through them back to the lengthscale parameter. Replace with
    # 0.5 so gradients are clean; the value itself is never used.
    x_safe = train_x_col.nan_to_num(nan=0.5)
    kappa_zz = compute_kappa_zz(lengthscale)
    kappa_z_vals = compute_kappa_z(x_safe, lengthscale)
    K_rbf = compute_rbf_1d(x_safe, x_safe, lengthscale)
    K_dim = torch.zeros(n, n, dtype=train_x_col.dtype, device=train_x_col.device)

    # masks
    marginal_i = marginal_mask.unsqueeze(1).expand(n, n)
    marginal_j = marginal_mask.unsqueeze(0).expand(n, n)

    # case 1
    both_marginal = marginal_i & marginal_j
    K_dim[both_marginal] = kappa_zz.to(K_dim.dtype)

    # case 2
    i_marginal_j_pointwise = marginal_i & ~marginal_j
    kappa_z_j = kappa_z_vals.unsqueeze(0).expand(n, n)  # Broadcast along rows
    K_dim[i_marginal_j_pointwise] = kappa_z_j[i_marginal_j_pointwise].to(K_dim.dtype)

    # case 3
    j_marginal_i_pointwise = ~marginal_i & marginal_j
    kappa_z_i = kappa_z_vals.unsqueeze(1).expand(n, n)  # Broadcast along columns
    K_dim[j_marginal_i_pointwise] = kappa_z_i[j_marginal_i_pointwise].to(K_dim.dtype)

    #case 4
    both_pointwise = ~marginal_i & ~marginal_j
    K_dim[both_pointwise] = K_rbf[both_pointwise].to(K_dim.dtype)
    return K_dim


def compute_K(
    train_x: Tensor,
    observations: list[Observation],
    design_space: DesignSpace,
    lengthscales: Tensor,
    outputscale: Tensor,
) -> Tensor:
    """
    K in the GP formulation. 
    
    This is used for GP prediction:
        mu_* = k_star @ K^{-1} @ y
        var_* = k(x_*, x_*) - k_star @ K^{-1} @ k_star^T

    Uses the product kernel structure:
        K(x, x') = outputscale * prod_{d=1}^{D} K_d(x_d, x'_d)

    n_train x n_train
    
    """
    n = train_x.shape[0]
    param_names = design_space.get_ordered_param_names()

    # Product kernel: start with identity (ones matrix)
    K = torch.ones(n, n, dtype=train_x.dtype, device=train_x.device)

    for j, param_name in enumerate(param_names):
        K_dim = design_dimension_covariance(
            dim_name=param_name,
            lengthscale=lengthscales[j],
            observations=observations,
            train_x_col=train_x[:, j],
        )
        K = K * K_dim

    # Apply output scale
    K = outputscale * K
    return K


def compute_kstar(
    x_query: Tensor,
    train_x: Tensor,
    observations: list[Observation],
    design_space: DesignSpace,
    lengthscales: Tensor,
    outputscale: Tensor,
) -> Tensor:
    """
    k_star in the GP formulation 
    
    n_query x n_train

    This is used for GP prediction:
        mu_* = k_star @ K^{-1} @ y
        var_* = k(x_*, x_*) - k_star @ K^{-1} @ k_star^T

    four cases:
    1. Query pointwise, Train pointwise: use k(x*_d, x_d_i)  [standard RBF]
    2. Query pointwise, Train marginal:  use kappa_z(x*_d)   [train is averaged]
    3. Query marginal, Train pointwise:  use kappa_z(x_d_i)  [query is averaged]
    4. Query marginal, Train marginal:   use kappa_zz        [both averaged]
    """
    
    m = x_query.shape[0]
    n = train_x.shape[0]
    param_names = design_space.get_ordered_param_names()
    removed_params = design_space.get_removed_param_names()

    # Product kernel: start with ones
    K_star = torch.ones(m, n, dtype=x_query.dtype, device=x_query.device)

    for j, param_name in enumerate(param_names):
        ell = lengthscales[j]

        # Is query marginal for this dimension? (True for removed parameters)
        query_marginal = param_name in removed_params

        # Which training observations are marginal for this dimension?
        train_marginal_mask = torch.tensor(
            [param_name in obs.marginal_for for obs in observations],
            dtype=torch.bool,
            device=x_query.device,
        )

        # Extract dimension j values
        z_query = x_query[:, j]  # (m,) - query locations (placeholder for removed)
        z_train = train_x[:, j]  # (n,) - training locations

        # Same NaN-safety as in design_dimension_covariance: replace NaN
        # placeholders for gradient cleanliness (forward values are masked away).
        z_train_safe = z_train.nan_to_num(nan=0.5)

        # Pre-compute values we might need
        kappa_zz = compute_kappa_zz(ell)
        kappa_z_query = compute_kappa_z(z_query, ell)
        kappa_z_train = compute_kappa_z(z_train_safe, ell)

        # Standard RBF for all (query, train) pairs
        diff = z_query.unsqueeze(1) - z_train_safe.unsqueeze(0)
        K_rbf = torch.exp(-diff**2 / (2 * ell**2))

        # Build this dimension's contribution to k_star
        K_dim = torch.zeros(m, n, dtype=x_query.dtype, device=x_query.device)

        if query_marginal:
            # Query is marginal for this dimension (it's a removed parameter)
            # Case 3: Query marginal, Train pointwise -> kappa_z(z_train)
            # Case 4: Query marginal, Train marginal  -> kappa_zz

            marginal_idx = train_marginal_mask.nonzero(as_tuple=True)[0]
            pointwise_idx = (~train_marginal_mask).nonzero(as_tuple=True)[0]

            # Train pointwise: use kappa_z(z_train_i) for each training point
            if len(pointwise_idx) > 0:
                # kappa_z_train[pointwise_idx] broadcasts to (m, len(pointwise_idx))
                K_dim[:, pointwise_idx] = kappa_z_train[pointwise_idx].unsqueeze(0).expand(m, -1)

            # Train marginal: use kappa_zz (constant)
            if len(marginal_idx) > 0:
                K_dim[:, marginal_idx] = kappa_zz.to(K_dim.dtype)

        else:
            # Query is pointwise for this dimension
            # Case 1: Query pointwise, Train pointwise -> k(z_query, z_train)
            # Case 2: Query pointwise, Train marginal  -> kappa_z(z_query)

            marginal_idx = train_marginal_mask.nonzero(as_tuple=True)[0]
            pointwise_idx = (~train_marginal_mask).nonzero(as_tuple=True)[0]

            # Train marginal: use kappa_z(z_query)
            if len(marginal_idx) > 0:
                K_dim[:, marginal_idx] = kappa_z_query.unsqueeze(1).expand(-1, len(marginal_idx))

            # Train pointwise: use standard RBF
            if len(pointwise_idx) > 0:
                K_dim[:, pointwise_idx] = K_rbf[:, pointwise_idx]

        # Multiply into product kernel
        K_star = K_star * K_dim

    # Apply output scale
    K_star = outputscale * K_star
    return K_star


def compute_query_query(
    x_query: Tensor,
    design_space: DesignSpace,
    lengthscales: Tensor,
    outputscale: Tensor,
) -> Tensor:
    """
    query-query covariance matrix k(X*, X*) accounting for removed dimensions.
    """
    m = x_query.shape[0]
    param_names = design_space.get_ordered_param_names()
    removed_params = design_space.get_removed_param_names()

    # Product kernel: start with ones
    K_query = torch.ones(m, m, dtype=x_query.dtype, device=x_query.device)

    for j, param_name in enumerate(param_names):
        ell = lengthscales[j]
        if param_name in removed_params:
            # Removed dimension: both queries are marginal -> use kappa_zz
            kappa_zz = compute_kappa_zz(ell)
            K_dim = torch.full((m, m), kappa_zz.item(), dtype=x_query.dtype, device=x_query.device)
        else:
            # Active dimension: both queries are pointwise -> use standard RBF
            z_query = x_query[:, j]
            K_dim = compute_rbf_1d(z_query, z_query, ell)

        K_query = K_query * K_dim
    
    # Apply output scale
    K_query = outputscale * K_query
    return K_query
