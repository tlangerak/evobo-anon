"""
ConditionalGaussianProcess — GP surrogate using the Arc kernel for
parameters that have at least one missing observation.

Inherits from GaussianProcess for code reuse (noise, outputscale, mean,
predict skeleton), but overrides log_marginal_likelihood, _cache_solve,
predict, and fit to use the Conditional kernel and the extra omega/rho
hyperparameters.
"""
from __future__ import annotations

from copy import deepcopy
import math
import warnings

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from evobo.types import DesignSpace, Observation
from evobo.kernel_conditional import (
    compute_K_conditional,
    compute_kstar_conditional,
    query_diag_conditional,
)
from evobo.utils import _safe_cholesky, get_config


# ------------------------------------------------------------------
# Hyperparameter bounds for omega and rho
# ------------------------------------------------------------------
OMEGA_MIN = 0.1
OMEGA_MAX = 5.0
OMEGA_INIT = 1.0

RHO_MIN = 0.05
RHO_MAX = 1.0
RHO_INIT = 0.5


class ConditionalGaussianProcess(nn.Module):
    """GP with Arc kernel on dims that have missing observations."""

    def __init__(
        self,
        train_x: Tensor,
        train_y: Tensor,
        observations: list[Observation],
        design_space: DesignSpace,
    ) -> None:
        super().__init__()
        d = design_space.dim

        self.train_x = train_x
        self.train_y = train_y
        self.observations = deepcopy(observations)
        self.design_space = design_space

        # Standard hyperparameters
        self.raw_lengthscales = nn.Parameter(torch.zeros(d, dtype=train_x.dtype))
        self.raw_outputscale = nn.Parameter(torch.zeros(1, dtype=train_x.dtype))
        self.raw_noise = nn.Parameter(torch.zeros(1, dtype=train_x.dtype))
        self.mean_const = nn.Parameter(
            train_y.mean().reshape(1).to(train_x.dtype)
        )

        # Arc kernel hyperparameters (one per dimension)
        self.raw_omega = nn.Parameter(torch.zeros(d, dtype=train_x.dtype))
        self.raw_rho = nn.Parameter(torch.zeros(d, dtype=train_x.dtype))

        # Which dims have at least one marginal observation?
        param_names = design_space.get_ordered_param_names()
        self._has_missing: list[bool] = [
            any(dim in obs.marginal_for for obs in observations)
            for dim in param_names
        ]

        # Cached after fit()
        self._L: Tensor | None = None
        self._alpha: Tensor | None = None

    # ------------------------------------------------------------------
    # Hyperparameter accessors
    # ------------------------------------------------------------------

    @property
    def lengthscales(self) -> Tensor:
        cfg = get_config()["gaussian_process"]["fit"]
        ell_min = cfg["lengthscale_min"]
        ell_max = cfg["lengthscale_max"]
        return ell_min + (ell_max - ell_min) * torch.sigmoid(self.raw_lengthscales)

    @property
    def outputscale(self) -> Tensor:
        bounds = get_config()["gaussian_process"]["hyperparameter_bounds"]
        os_min = bounds.get("outputscale_min", 0.0)
        return F.softplus(self.raw_outputscale).squeeze() + os_min

    @property
    def noise(self) -> Tensor:
        bounds = get_config()["gaussian_process"]["hyperparameter_bounds"]
        noise_floor = bounds["noise_floor"]
        noise_max = bounds.get("noise_max", float("inf"))
        raw = F.softplus(self.raw_noise).squeeze() + noise_floor
        return raw.clamp(max=noise_max)

    @property
    def omega(self) -> Tensor:
        """omega_m in [OMEGA_MIN, OMEGA_MAX] via sigmoid."""
        return OMEGA_MIN + (OMEGA_MAX - OMEGA_MIN) * torch.sigmoid(self.raw_omega)

    @property
    def rho(self) -> Tensor:
        """rho_m in [RHO_MIN, RHO_MAX] via sigmoid."""
        return RHO_MIN + (RHO_MAX - RHO_MIN) * torch.sigmoid(self.raw_rho)

    # ------------------------------------------------------------------
    # Marginal likelihood
    # ------------------------------------------------------------------

    def log_marginal_likelihood(self) -> Tensor:
        n = self.train_x.shape[0]
        K = compute_K_conditional(
            self.train_x,
            self.observations,
            self.design_space,
            self.lengthscales,
            self.outputscale,
            self.omega,
            self.rho,
            self._has_missing,
        )
        K_noisy = K + self.noise * torch.eye(n, dtype=K.dtype, device=K.device)
        L = _safe_cholesky(K_noisy)
        y_c = self.train_y - self.mean_const
        alpha = torch.cholesky_solve(y_c.unsqueeze(-1), L).squeeze(-1)
        log_det = 2.0 * L.diagonal().log().sum()
        return -0.5 * (y_c @ alpha) - 0.5 * log_det

    # ------------------------------------------------------------------
    # Fitting
    # ------------------------------------------------------------------

    def fit(self, max_iter: int | None = None, n_restarts: int | None = None) -> None:
        """MLL maximisation with L-BFGS and random restarts.

        Gradient freezing:
        - Dims with no missing obs: freeze omega/rho, optimise lengthscale.
        - Dims with missing obs: freeze lengthscale, optimise omega/rho.
        - Dims where ALL observations are marginal: freeze lengthscale at prior
          AND freeze omega/rho (no signal at all).
        """
        cfg = get_config()["gaussian_process"]["fit"]
        max_iter_: int = max_iter if max_iter is not None else int(cfg["max_iter"])
        n_restarts_: int = n_restarts if n_restarts is not None else int(cfg["n_restarts"])
        ell_min = cfg["lengthscale_min"]
        ell_max = cfg["lengthscale_max"]
        ell_init = cfg["ell_init"]
        noise_init = cfg["noise_init"]

        param_names = self.design_space.get_ordered_param_names()
        has_pointwise = [
            any(dim not in obs.marginal_for for obs in self.observations)
            for dim in param_names
        ]

        # Masks for gradient freezing
        has_missing_t = torch.tensor(self._has_missing)
        has_pointwise_t = torch.tensor(has_pointwise)

        # Dims that use RBF: has_pointwise AND NOT has_missing -> optimise ell
        optimise_ell = has_pointwise_t & ~has_missing_t
        # Dims that use Arc: has_missing -> optimise omega/rho (if has_pointwise)
        optimise_arc = has_missing_t & has_pointwise_t

        # Prior values for frozen params
        raw_ell_prior = float(torch.tensor((ell_init - ell_min) / (ell_max - ell_min)).logit())
        raw_omega_init = float(torch.tensor((OMEGA_INIT - OMEGA_MIN) / (OMEGA_MAX - OMEGA_MIN)).logit())
        raw_rho_init = float(torch.tensor((RHO_INIT - RHO_MIN) / (RHO_MAX - RHO_MIN)).logit())

        def _freeze_grads() -> None:
            """Zero gradients for parameters that should not be optimised."""
            if self.raw_lengthscales.grad is not None:
                # Freeze lengthscales for: dims with missing obs, or all-marginal dims
                self.raw_lengthscales.grad[~optimise_ell] = 0.0
            if self.raw_omega.grad is not None:
                self.raw_omega.grad[~optimise_arc] = 0.0
            if self.raw_rho.grad is not None:
                self.raw_rho.grad[~optimise_arc] = 0.0

        def _set_frozen_values() -> None:
            """Reset frozen parameters to their prior/init values."""
            with torch.no_grad():
                for j in range(len(param_names)):
                    if not optimise_ell[j]:
                        self.raw_lengthscales[j] = raw_ell_prior
                    if not optimise_arc[j]:
                        self.raw_omega[j] = raw_omega_init
                        self.raw_rho[j] = raw_rho_init

        def _fit_single_with_freeze(max_iter: int) -> float:
            _set_frozen_values()
            optimizer = torch.optim.LBFGS(
                self.parameters(),
                max_iter=max_iter,
                line_search_fn="strong_wolfe",
                tolerance_grad=1e-5,
                tolerance_change=1e-9,
            )

            def closure():
                optimizer.zero_grad()
                loss = -self.log_marginal_likelihood()
                loss.backward()
                _freeze_grads()
                return loss

            try:
                optimizer.step(closure)
                with torch.no_grad():
                    mll = self.log_marginal_likelihood().item()
            except RuntimeError as e:
                if "out of memory" in str(e).lower():
                    raise
                warnings.warn(
                    f"Conditional GP fitting restart failed: {e}",
                    RuntimeWarning, stacklevel=2,
                )
                mll = float("-inf")
            return mll

        # --- Restart 0: data-informed initialisation ---
        with torch.no_grad():
            self.raw_lengthscales.fill_(raw_ell_prior)
            self.raw_omega.fill_(raw_omega_init)
            self.raw_rho.fill_(raw_rho_init)
            y_var = float(self.train_y.var())
            target = max(y_var, 0.01)
            self.raw_outputscale.fill_(float(torch.tensor(target).expm1().log()))
            raw_noise_init = float(torch.tensor(noise_init).expm1().log())
            self.raw_noise.fill_(raw_noise_init)
            self.mean_const.fill_(self.train_y.mean().item())

        best_mll = _fit_single_with_freeze(max_iter_)
        best_state = deepcopy(self.state_dict())

        log_ell_min, log_ell_max = math.log(ell_min), math.log(ell_max)
        log_os_min, log_os_max = math.log(0.01), math.log(10.0)
        log_omega_min, log_omega_max = math.log(OMEGA_MIN), math.log(OMEGA_MAX)

        for _ in range(n_restarts_ - 1):
            with torch.no_grad():
                # Random lengthscale init
                ell = math.exp(log_ell_min + torch.rand(1).item() * (log_ell_max - log_ell_min))
                raw_ell = float(torch.tensor((ell - ell_min) / (ell_max - ell_min)).logit())
                self.raw_lengthscales.fill_(raw_ell)
                # Random outputscale init
                log_os = log_os_min + torch.rand(1).item() * (log_os_max - log_os_min)
                self.raw_outputscale.fill_(float(torch.tensor(math.exp(log_os)).expm1().log()))
                # Random omega init
                om = math.exp(log_omega_min + torch.rand(1).item() * (log_omega_max - log_omega_min))
                self.raw_omega.fill_(float(torch.tensor((om - OMEGA_MIN) / (OMEGA_MAX - OMEGA_MIN)).logit()))
                # Random rho init
                rh = RHO_MIN + torch.rand(1).item() * (RHO_MAX - RHO_MIN)
                self.raw_rho.fill_(float(torch.tensor((rh - RHO_MIN) / (RHO_MAX - RHO_MIN)).logit()))
                self.raw_noise.fill_(raw_noise_init)
                self.mean_const.fill_(self.train_y.mean().item())

            mll = _fit_single_with_freeze(max_iter_)
            if mll > best_mll:
                best_mll = mll
                best_state = deepcopy(self.state_dict())

        if best_mll == float("-inf"):
            warnings.warn(
                "All Conditional GP fitting restarts failed numerically.",
                RuntimeWarning, stacklevel=2,
            )
        self.load_state_dict(best_state)
        self._cache_solve()

    # ------------------------------------------------------------------
    # Cache solve
    # ------------------------------------------------------------------

    def _cache_solve(self) -> None:
        with torch.no_grad():
            n = self.train_x.shape[0]
            K = compute_K_conditional(
                self.train_x,
                self.observations,
                self.design_space,
                self.lengthscales,
                self.outputscale,
                self.omega,
                self.rho,
                self._has_missing,
            )
            K_noisy = K + self.noise * torch.eye(n, dtype=K.dtype, device=K.device)
            self._L = _safe_cholesky(K_noisy)
            y_c = self.train_y - self.mean_const
            self._alpha = torch.cholesky_solve(
                y_c.unsqueeze(-1), self._L
            ).squeeze(-1)

    # ------------------------------------------------------------------
    # Prediction
    # ------------------------------------------------------------------

    def predict(self, x_query: Tensor) -> tuple[Tensor, Tensor]:
        if self._L is None or self._alpha is None:
            raise RuntimeError("Call fit() before predict().")

        k_star = compute_kstar_conditional(
            x_query,
            self.train_x,
            self.observations,
            self.design_space,
            self.lengthscales,
            self.outputscale,
            self.omega,
            self.rho,
            self._has_missing,
        )

        k_diag = query_diag_conditional(
            x_query,
            self.design_space,
            self.lengthscales,
            self.outputscale,
            self.omega,
            self.rho,
            self._has_missing,
        )

        mean = k_star @ self._alpha + self.mean_const
        v = torch.linalg.solve_triangular(self._L, k_star.T, upper=False)
        var_floor = get_config()["gaussian_process"]["predict"]["var_floor"]
        raw_var = k_diag - (v * v).sum(dim=0)
        var = raw_var.clamp(min=var_floor)
        return mean, var
