from __future__ import annotations

from copy import deepcopy
import math
import warnings

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from evobo.types import DesignSpace, Observation
from evobo.kernel import compute_K, compute_kstar, compute_kappa_zz
from evobo.utils import _safe_cholesky, get_config


class GaussianProcess(nn.Module):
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

        # Raw unconstrained parameters
        self.raw_lengthscales = nn.Parameter(
            torch.zeros(d, dtype=train_x.dtype)
        )
        self.raw_outputscale = nn.Parameter(
            torch.zeros(1, dtype=train_x.dtype)
        )
        self.raw_noise = nn.Parameter(
            torch.zeros(1, dtype=train_x.dtype)
        )
        self.mean_const = nn.Parameter(
            train_y.mean().reshape(1).to(train_x.dtype)
        )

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

    # ------------------------------------------------------------------
    # Fitting
    # ------------------------------------------------------------------

    def log_marginal_likelihood(self) -> Tensor:
        """
        log p(y | X, theta) = -0.5 y_c^T K^{-1} y_c - 0.5 log|K_noisy|
        """
        n = self.train_x.shape[0]
        K = compute_K(
            self.train_x,
            self.observations,
            self.design_space,
            self.lengthscales,
            self.outputscale,
        )
        K_noisy = K + self.noise * torch.eye(n, dtype=K.dtype, device=K.device)
        L = _safe_cholesky(K_noisy)
        y_c = self.train_y - self.mean_const
        alpha = torch.cholesky_solve(y_c.unsqueeze(-1), L).squeeze(-1)
        log_det = 2.0 * L.diagonal().log().sum()
        return -0.5 * (y_c @ alpha) - 0.5 * log_det
    
    def _fit_single(self, max_iter: int) -> float:
        """
        One L-BFGS run from the current parameter state.
        """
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
            return loss

        try:
            optimizer.step(closure)
            with torch.no_grad():
                mll = self.log_marginal_likelihood().item()
        except RuntimeError as e:
            if "out of memory" in str(e).lower():
                raise
            # numerical failure — treat this restart as non-viable
            warnings.warn(
                f"GP fitting restart failed with numerical error: {e}",
                RuntimeWarning,
                stacklevel=2,
            )
            mll = float("-inf")

        return mll
    
    def fit(self, max_iter: int | None = None, n_restarts: int | None = None) -> None:
        """
        Maximize log marginal likelihood with L-BFGS and multiple random restarts.

        Dimensions where every observation is marginal have no pointwise signal
        for their lengthscale. We freeze those lengthscales at the prior value
        (ell_init) during fitting so they don't corrupt the MLL gradient for the
        informed dimensions. They are excluded from the L-BFGS parameter list.
        """
        cfg = get_config()["gaussian_process"]["fit"]
        max_iter_: int = max_iter if max_iter is not None else int(cfg["max_iter"])
        n_restarts_: int = n_restarts if n_restarts is not None else int(cfg["n_restarts"])
        ell_min = cfg["lengthscale_min"]
        ell_max = cfg["lengthscale_max"]
        ell_init = cfg["ell_init"]
        noise_init = cfg["noise_init"]

        # Identify which dimensions have at least one pointwise observation.
        param_names = self.design_space.get_ordered_param_names()
        has_pointwise = [
            any(dim not in obs.marginal_for for obs in self.observations)
            for dim in param_names
        ]
        # Freeze lengthscales for all-marginal dims at the prior value.
        raw_ell_prior = float(torch.tensor((ell_init - ell_min) / (ell_max - ell_min)).logit())
        with torch.no_grad():
            for j, informed in enumerate(has_pointwise):
                if not informed:
                    self.raw_lengthscales[j] = raw_ell_prior
        # Require grad only for informed dims.
        informed_mask = torch.tensor(has_pointwise)
        self.raw_lengthscales.requires_grad_(True)

        def _freeze_uninformed() -> None:
            """Zero out gradients for all-marginal dims after each backward pass."""
            if self.raw_lengthscales.grad is not None:
                self.raw_lengthscales.grad[~informed_mask] = 0.0

        # Patch _fit_single to zero out uninformed gradients each step.
        original_fit_single = self._fit_single

        def _fit_single_with_freeze(max_iter: int) -> float:
            # Restore frozen values before each restart's optimisation.
            with torch.no_grad():
                for j, informed in enumerate(has_pointwise):
                    if not informed:
                        self.raw_lengthscales[j] = raw_ell_prior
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
                _freeze_uninformed()
                return loss

            try:
                optimizer.step(closure)
                with torch.no_grad():
                    mll = self.log_marginal_likelihood().item()
            except RuntimeError as e:
                if "out of memory" in str(e).lower():
                    raise
                warnings.warn(
                    f"GP fitting restart failed with numerical error: {e}",
                    RuntimeWarning,
                    stacklevel=2,
                )
                mll = float("-inf")
            return mll

        # --- data-informed initialization (restart 0) ---
        with torch.no_grad():
            self.raw_lengthscales.fill_(raw_ell_prior)
            # outputscale ≈ y_var
            y_var = float(self.train_y.var())
            target = max(y_var, 0.01)
            self.raw_outputscale.fill_(
                float(torch.tensor(target).expm1().log())
            )
            raw_noise_init = float(torch.tensor(noise_init).expm1().log())
            self.raw_noise.fill_(raw_noise_init)
            self.mean_const.fill_(self.train_y.mean().item())

        best_mll = _fit_single_with_freeze(max_iter_)
        best_state = deepcopy(self.state_dict())

        log_ell_min, log_ell_max = math.log(ell_min), math.log(ell_max)
        log_os_min, log_os_max = math.log(0.01), math.log(10.0)

        for i in range(n_restarts_ - 1):
            ell = math.exp(log_ell_min + torch.rand(1).item() * (log_ell_max - log_ell_min))
            raw_ell = float(torch.tensor((ell - ell_min) / (ell_max - ell_min)).logit())
            with torch.no_grad():
                self.raw_lengthscales.fill_(raw_ell)
                log_os = log_os_min + torch.rand(1).item() * (log_os_max - log_os_min)
                self.raw_outputscale.fill_(float(torch.tensor(math.exp(log_os)).expm1().log()))
                self.raw_noise.fill_(raw_noise_init)
                self.mean_const.fill_(self.train_y.mean().item())

            mll = _fit_single_with_freeze(max_iter_)
            if mll > best_mll:
                best_mll = mll
                best_state = deepcopy(self.state_dict())

        if best_mll == float("-inf"):
            warnings.warn(
                "All GP fitting restarts failed numerically. "
                "Predictions may be unreliable.",
                RuntimeWarning,
                stacklevel=2,
            )
        self.load_state_dict(best_state)
        self._cache_solve()


    def _cache_solve(self) -> None:
        """
        Precompute and cache L (Cholesky of K_noisy) and alpha = K_noisy^{-1} y_c.
        """
        with torch.no_grad():
            n = self.train_x.shape[0]
            K = compute_K(
                self.train_x,
                self.observations,
                self.design_space,
                self.lengthscales,
                self.outputscale,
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
        """
            mu_*  = k_star @ alpha + mean_const
            var_* = diag(k(**)) - ||L^{-1} k_star^T||^2_col
        """
        def _query_diag(
            x_query: Tensor,
            design_space: DesignSpace,
            lengthscales: Tensor,
            outputscale: Tensor,
        ) -> Tensor:
            """
            Diagonal of k(x*, x*) — needed for posterior variance.
            """
            m = x_query.shape[0]
            removed = set(design_space.get_removed_param_names())
            param_names = design_space.get_ordered_param_names()

            # Start from outputscale; multiply in kappa_zz for each removed dim
            diag_val = outputscale
            for j, name in enumerate(param_names):
                if name in removed:
                    diag_val = diag_val * compute_kappa_zz(lengthscales[j])
            return diag_val.expand(m)
        
        if self._L is None or self._alpha is None:
            raise RuntimeError("Call fit() before predict().")

        k_star = compute_kstar(
            x_query,
            self.train_x,
            self.observations,
            self.design_space,
            self.lengthscales,
            self.outputscale,
        )  # (m, n)

        k_diag = _query_diag(
            x_query, self.design_space, self.lengthscales, self.outputscale
        )  # (m,)

        mean = k_star @ self._alpha + self.mean_const  # (m,)
        v = torch.linalg.solve_triangular(self._L, k_star.T, upper=False)
        var_floor = get_config()["gaussian_process"]["predict"]["var_floor"]
        raw_var = k_diag - (v * v).sum(dim=0)
        var = raw_var.clamp(min=var_floor)
        return mean, var

    def loo_predictions(self) -> tuple[Tensor, Tensor]:
        """
        Analytic leave-one-out predictions (no refitting).

        Uses the identity:
            K_inv = L^{-T} L^{-1}
            LOO mean_i     = y_i - alpha_i / K_inv_ii
            LOO variance_i = 1   / K_inv_ii

        Returns (loo_mean, loo_std) both shape (n,), in the same standardized
        space as train_y.
        """
        if self._L is None or self._alpha is None:
            raise RuntimeError("Call fit() before loo_predictions().")

        with torch.no_grad():
            # K_inv diagonal via L^{-1}
            L_inv = torch.linalg.solve_triangular(
                self._L, torch.eye(self._L.shape[0], dtype=self._L.dtype), upper=False
            )
            K_inv_diag = (L_inv * L_inv).sum(dim=0)  # (n,)

            loo_var = 1.0 / K_inv_diag.clamp(min=1e-9)
            loo_mean = self.train_y - self._alpha / K_inv_diag + self.mean_const

        return loo_mean, loo_var.clamp(min=0).sqrt()
