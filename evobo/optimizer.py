from __future__ import annotations
from typing import List, Tuple

import torch
from torch import Tensor
from torch.quasirandom import SobolEngine

from evobo.types import Parameter, Observation, DesignSpace
from evobo.surrogate import GaussianProcess
from evobo.bt import fit_bradley_terry
from evobo.utils import (
    load_yaml,
    normalize,
    denormalize,
    observations_to_tensors,
    stratified_initial_conditions,
)


# ---------------------------------------------------------------------------
# Acquisition function
# ---------------------------------------------------------------------------

def _expected_improvement(
    mean: Tensor,
    var: Tensor,
    best_y: float,
    minimize: bool,
) -> Tensor:
    """
    Expected Improvement in original (standardized) y-space.
    """
    sigma = var.clamp(min=0.0).sqrt().clamp(min=1e-6)
    if minimize:
        z = (best_y - mean) / sigma
    else:
        z = (mean - best_y) / sigma
    normal = torch.distributions.Normal(0.0, 1.0, validate_args=False)
    ei = sigma * (z * normal.cdf(z) + torch.exp(normal.log_prob(z)))
    return ei.nan_to_num(nan=0.0).clamp(min=0.0)


# ---------------------------------------------------------------------------
# Thompson sampling
# ---------------------------------------------------------------------------

def _thompson_sample(
    gp: GaussianProcess,
    active_dim: int,
    active_indices: list[int],
    frozen_fill: Tensor,
    minimize: bool,
    raw_samples: int,
    dtype: torch.dtype,
) -> Tensor:
    """
    Draw one Thompson sample from the GP posterior and return the argmax/argmin.

    Draws raw_samples Sobol points, computes the posterior at all of them, then
    adds a single shared noise vector (one draw from the joint posterior) to get
    a sample path. Returns the active-dim point with the best sampled value.
    """
    sobol = SobolEngine(dimension=active_dim, scramble=True)
    X_active = sobol.draw(raw_samples).to(dtype=dtype)  # (raw_samples, active_dim)
    X_full = _expand_to_full(X_active, active_indices, frozen_fill)  # (raw_samples, full_dim)

    with torch.no_grad():
        mean, var = gp.predict(X_full)  # (raw_samples,), (raw_samples,)

        # Joint posterior sample: mu + L_diag * z  (diagonal approximation is
        # fast and sufficient for diverse batch generation)
        std = var.clamp(min=0.0).sqrt()
        z = torch.randn(raw_samples, dtype=dtype)
        sample = mean + std * z

        best_idx = int(sample.argmin() if minimize else sample.argmax())

    return X_active[best_idx]


# ---------------------------------------------------------------------------
# Acquisition optimizer
# ---------------------------------------------------------------------------

def _optimize_ei(
    gp: GaussianProcess,
    best_y_std: float,
    minimize: bool,
    active_dim: int,
    active_indices: list[int],
    frozen_fill: Tensor,
    n_restarts: int,
    raw_samples: int,
    new_dim_indices: list[int],
    n_bins: int,
    dtype: torch.dtype,
) -> Tensor:
    """
    Maximize EI via multi-start L-BFGS in [0, 1]^active_dim.
    """

    def ei_from_active(x_active: Tensor) -> Tensor:
        """Evaluate EI for a batch of active-dim points (n, active_dim)."""
        x_full = _expand_to_full(x_active, active_indices, frozen_fill)
        mean, var = gp.predict(x_full)
        return _expected_improvement(mean, var, best_y_std, minimize)

    # --- 1. Sobol candidates (no grad needed) ---
    with torch.no_grad():
        sobol = SobolEngine(dimension=active_dim, scramble=True)
        X_raw = sobol.draw(raw_samples).to(dtype=dtype)  # (raw_samples, active_dim)

        # Overlay stratified starts for new dims
        if new_dim_indices:
            strat = stratified_initial_conditions(
                n_restarts=n_restarts,
                active_dim=active_dim,
                new_dim_indices=new_dim_indices,
                n_bins=n_bins,
                dtype=dtype,
            ).squeeze(1)  # (n_restarts, active_dim)
            X_raw = torch.cat([strat, X_raw], dim=0)

        ei_raw = ei_from_active(X_raw)
        _, top_idx = ei_raw.topk(n_restarts)
        X_starts = X_raw[top_idx].clone()  # (n_restarts, active_dim)

    # --- 2. L-BFGS refinement ---
    best_ei = float("-inf")
    best_x = X_starts[0].clone()

    for i in range(n_restarts):
        x = X_starts[i].clone().requires_grad_(True)
        opt = torch.optim.LBFGS(
            [x],
            max_iter=50,
            line_search_fn="strong_wolfe",
            tolerance_grad=1e-6,
            tolerance_change=1e-9,
        )

        def closure(x=x, opt=opt):
            opt.zero_grad()
            x_clamped = x.clamp(0.0, 1.0)
            ei_val = ei_from_active(x_clamped.unsqueeze(0)).squeeze()
            loss = -ei_val
            loss.backward()
            return loss

        try:
            opt.step(closure)
        except RuntimeError as e:
            if "out of memory" in str(e).lower():
                raise
            continue  # numerical failure — skip this restart

        with torch.no_grad():
            x_clamped = x.clamp(0.0, 1.0)
            ei_val = ei_from_active(x_clamped.unsqueeze(0)).squeeze().item()

        if not (ei_val != ei_val) and ei_val > best_ei:  # guard NaN
            best_ei = ei_val
            best_x = x.detach().clamp(0.0, 1.0)

    return best_x


def _expand_to_full(
    x_active: Tensor,
    active_indices: list[int],
    frozen_fill: Tensor,
) -> Tensor:
    """
    Expand (n, active_dim) -> (n, full_dim) by inserting frozen/removed values.

    frozen_fill: (full_dim,) tensor with frozen/removed values pre-filled at
                 non-active positions (0.5 for removed, normalized frozen val
                 for frozen). Active positions are ignored (overwritten).
    """
    n, full_dim = x_active.shape[0], frozen_fill.shape[0]
    x_full = frozen_fill.unsqueeze(0).expand(n, -1).clone()
    for j, idx in enumerate(active_indices):
        x_full[:, idx] = x_active[:, j]
    return x_full


# ---------------------------------------------------------------------------
# Optimizer
# ---------------------------------------------------------------------------

class BayesianOptimizer:
    """
    Bayesian optimizer with dynamic design space, using surrogate.

    """

    def __init__(self, config_path: str):
        self.config = load_yaml(config_path)
        self.design_space = DesignSpace()
        self.observations: List[Observation] = []

        self.model: GaussianProcess | None = None

        self._needs_refit: bool = True
        self._new_dims: List[str] = []

        # Bradley-Terry comparison history.
        # Each entry is (winner_obs_index, [loser_obs_indices]).
        self._comparisons: List[Tuple[int, List[int]]] = []
        self._round_counter: int = 0

        # y standardization stats (set in _build_model, used in predict)
        self._y_mean: float = 0.0
        self._y_std: float = 1.0

        self._sobol_engine: SobolEngine | None = None

        # Per-parameter observation counts since they became active.
        # Used to decide when a newly-added dim still needs Sobol exploration.
        self._param_obs_count: dict[str, int] = {}
        for name in self.config["initial_parameters"]:
            self._param_obs_count[name] = 0

        for name in self.config["initial_parameters"]:
            bounds = tuple(self.config["parameters"][name]["bounds"])
            self.design_space.parameters[name] = Parameter(name=name, bounds=bounds)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def ask(self, n_candidates: int = 1) -> List[dict[str, float]]:
        """
        Suggest the next configuration(s) to evaluate.

        Returns Sobol samples during initial exploration (total obs < n_initial_sobol),
        then Sobol along any newly-added dims that have fewer than n_sobol_new
        pointwise observations, then EI-maximizing candidates.
        """
        n_initial = self.config["optimizer"]["n_initial_sobol"]

        if self.observation_count < n_initial:
            return self._generate_initial_candidates(n_candidates)

        n_sobol_new = self.config["optimizer"].get("n_sobol_new", 0)
        under_explored = []
        if n_sobol_new > 0:
            under_explored = [
                name for name in self._new_dims
                if self._param_obs_count.get(name, 0) < n_sobol_new
            ]

        if self._needs_refit:
            self._build_model()

        candidates = self._optimize_acquisition(n_candidates)

        # For under-explored new dims, override the GP's choice with a Sobol
        # draw so we explore the new dimension while keeping GP-optimal values
        # for the already-learned dimensions.
        if under_explored:
            active_names = self.design_space.get_active_param_names()
            under_explored_in_active = [n for n in under_explored if n in active_names]
            if under_explored_in_active:
                sobol = SobolEngine(dimension=len(under_explored_in_active), scramble=True)
                sobol_draws = sobol.draw(len(candidates)).to(torch.float64)
                for i, candidate in enumerate(candidates):
                    for j, name in enumerate(under_explored_in_active):
                        param = self.design_space.parameters[name]
                        candidate[name] = denormalize(sobol_draws[i, j].item(), param.bounds)

        return candidates

    def tell(self, values: dict[str, float], outcome: float) -> None:
        """Record an observation with an explicit scalar outcome (legacy / direct use)."""
        marginal_for = list(self.design_space.get_removed_param_names())
        obs = Observation(
            values=dict(values),
            outcome=outcome,
            marginal_for=marginal_for,
        )
        self.observations.append(obs)
        self._needs_refit = True
        for name in values:
            if name in self._param_obs_count:
                self._param_obs_count[name] += 1

        # Promote new dims once they have enough observations
        n_sobol_new = self.config["optimizer"].get("n_sobol_new", 0)
        self._new_dims = [
            name for name in self._new_dims
            if self._param_obs_count.get(name, 0) < n_sobol_new
        ]

    def tell_comparison(
        self,
        winner: dict[str, float],
        losers: List[dict[str, float]],
    ) -> None:
        """Record a preference comparison and update BT utility scores.

        All designs (winner + losers) are added as observations. Their
        outcome values are placeholder 0s until _build_model rewrites them
        with the BT-estimated utilities over the full comparison history.
        """
        round_id = self._round_counter
        self._round_counter += 1

        marginal_for = list(self.design_space.get_removed_param_names())

        winner_idx = len(self.observations)
        self.observations.append(Observation(
            values=dict(winner),
            outcome=0.0,
            marginal_for=list(marginal_for),
            round_id=round_id,
        ))
        for name in winner:
            if name in self._param_obs_count:
                self._param_obs_count[name] += 1

        loser_indices = []
        for loser in losers:
            loser_idx = len(self.observations)
            loser_indices.append(loser_idx)
            self.observations.append(Observation(
                values=dict(loser),
                outcome=0.0,
                marginal_for=list(marginal_for),
                round_id=round_id,
            ))
            for name in loser:
                if name in self._param_obs_count:
                    self._param_obs_count[name] += 1

        self._comparisons.append((winner_idx, loser_indices))
        self._needs_refit = True

        # Promote new dims once they have enough observations
        n_sobol_new = self.config["optimizer"].get("n_sobol_new", 0)
        self._new_dims = [
            name for name in self._new_dims
            if self._param_obs_count.get(name, 0) < n_sobol_new
        ]

    def add_parameter(
        self,
        name: str,
        bounds: tuple[float, float],
        point_estimate: bool | float | list[float] = False,
    ) -> None:
        """Add a new parameter to the design space.

        point_estimate:
          False         – marginal (integrate out over bounds)
          True          – independent uniform random draw from bounds for each observation
          float         – that value for all observations
          list[float]   – one value per existing observation (must match len)
        """
        param = Parameter(name=name, bounds=bounds)
        self.design_space.parameters[name] = param

        if point_estimate is not False:
            if isinstance(point_estimate, list):
                if len(point_estimate) != len(self.observations):
                    raise ValueError(
                        f"point_estimate list length {len(point_estimate)} != "
                        f"number of observations {len(self.observations)}"
                    )
                for obs, value in zip(self.observations, point_estimate):
                    obs.values[name] = float(value)
            else:
                if point_estimate is True:
                    for obs in self.observations:
                        obs.values[name] = float(torch.empty(1).uniform_(bounds[0], bounds[1]).item())
                else:
                    for obs in self.observations:
                        obs.values[name] = float(point_estimate)

        lo, hi = bounds
        for obs in self.observations:
            value = obs.values.get(name)
            if value is None or not (lo <= value <= hi):
                # No known value, or value falls outside the new bounds — integrate out.
                if name not in obs.marginal_for:
                    obs.marginal_for.append(name)
            else:
                # Value is within bounds — remove from marginal_for if present.
                if name in obs.marginal_for:
                    obs.marginal_for.remove(name)

        if name not in self._param_obs_count:
            self._new_dims.append(name)
            self._param_obs_count[name] = 0
        self._needs_refit = True
        self._sobol_engine = None

    def remove_parameter(self, name: str) -> None:
        """Remove a parameter from the design space.

        Existing observations are retroactively marked as marginal for this
        dimension. This prevents the product kernel from using their known
        z-values to build spurious covariance structure in the removed dim,
        which would corrupt lengthscale fitting for the surviving dimensions.
        """
        self.design_space.parameters[name].removed = True
        for obs in self.observations:
            if name not in obs.marginal_for:
                obs.marginal_for.append(name)
        if name in self._new_dims:
            self._new_dims.remove(name)
        self._needs_refit = True
        self._sobol_engine = None

    def update_parameter(self, name: str, new_bounds: tuple[float, float]) -> None:
        """Update the bounds of an existing active parameter.

        Observations whose recorded value falls outside the new bounds are
        marginalized (same logic as add_parameter). Observations that were
        previously marginal but now fall inside the new bounds are restored
        to pointwise.
        """
        param = self.design_space.parameters.get(name)
        if param is None or param.removed:
            raise ValueError(f"Parameter '{name}' is not an active parameter.")
        param.bounds = new_bounds
        lo, hi = new_bounds
        for obs in self.observations:
            value = obs.values.get(name)
            if value is None or not (lo <= value <= hi):
                if name not in obs.marginal_for:
                    obs.marginal_for.append(name)
            else:
                if name in obs.marginal_for:
                    obs.marginal_for.remove(name)
        self._needs_refit = True

    def freeze_parameter(self, name: str, value: float) -> None:
        """Freeze a parameter to a fixed value."""
        self.design_space.parameters[name].frozen_value = value
        self._needs_refit = True
        self._sobol_engine = None

    def unfreeze_parameter(self, name: str) -> None:
        """Unfreeze a previously frozen parameter."""
        self.design_space.parameters[name].frozen_value = None
        self._needs_refit = True
        self._sobol_engine = None

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def best_observation(self) -> Tuple[dict[str, float], float] | None:
        if not self.observations:
            return None
        if self.config["problem"]["minimize"]:
            best = min(self.observations, key=lambda o: o.outcome)
        else:
            best = max(self.observations, key=lambda o: o.outcome)
        return best.values, best.outcome

    @property
    def observation_count(self) -> int:
        return len(self.observations)

    # ------------------------------------------------------------------
    # Internal: model building
    # ------------------------------------------------------------------

    def _build_model(self) -> None:
        """
        Build and fit the GP from current observations.

        If Bradley-Terry comparisons exist, overwrites each observation's
        outcome with the BT-estimated utility score before fitting.

        y standardization:
            Compute mean and std over all outcomes. Standardize to N(0,1)
            before fitting. Store stats for un-standardizing predictions.
            If std < 1e-6 (all identical outcomes), skip standardization.
        """
        if self._comparisons:
            bt_scores = fit_bradley_terry(
                comparisons=self._comparisons,
                n_items=len(self.observations),
            )
            for i, obs in enumerate(self.observations):
                obs.outcome = float(bt_scores[i])

        train_x, train_y, _ = observations_to_tensors(
            self.observations, self.design_space
        )

        # Standardize y
        self._y_mean = float(train_y.mean())
        self._y_std = float(train_y.std())
        if self._y_std < 1e-6:
            self._y_std = 1.0
        train_y_std = (train_y - self._y_mean) / self._y_std

        self.model = GaussianProcess(
            train_x=train_x,
            train_y=train_y_std,
            observations=self.observations,
            design_space=self.design_space,
        )

        n_restarts = self.config["optimizer"].get("n_restarts_surrogate", 5)
        self.model.fit(n_restarts=n_restarts)
        self._needs_refit = False
        self._new_dims_after_fit = list(self._new_dims)  # snapshot for acq

    # ------------------------------------------------------------------
    # Internal: initial candidates
    # ------------------------------------------------------------------

    def _generate_initial_candidates(self, n: int) -> List[dict[str, float]]:
        """Sobol quasi-random samples for initial exploration."""
        active_params = self.design_space.active_parameters
        active_dim = len(active_params)

        if active_dim == 0:
            result = {name: p.frozen_value for name, p in self.design_space.frozen_parameters.items()}
            return [result] * n

        if self._sobol_engine is None or self._sobol_engine.dimension != active_dim:
            self._sobol_engine = SobolEngine(dimension=active_dim, scramble=True)

        samples = self._sobol_engine.draw(n).to(torch.float64)
        active_names = self.design_space.get_active_param_names()

        candidates = []
        for i in range(n):
            candidate = {
                name: denormalize(samples[i, j].item(), active_params[name].bounds)
                for j, name in enumerate(active_names)
            }
            for name, param in self.design_space.frozen_parameters.items():
                candidate[name] = param.frozen_value
            candidates.append(candidate)

        return candidates

    # ------------------------------------------------------------------
    # Internal: acquisition optimization
    # ------------------------------------------------------------------

    def _optimize_acquisition(self, n_candidates: int = 1) -> List[dict[str, float]]:
        """
        Suggest next candidate(s) using EI + Thompson sampling.

        The first candidate maximizes Expected Improvement. Additional
        candidates are drawn via Thompson sampling — each is the argmax of an
        independent sample path from the current GP posterior — which naturally
        spreads the batch across promising but diverse regions.
        """
        active_params = self.design_space.active_parameters
        active_dim = len(active_params)
        active_names = self.design_space.get_active_param_names()

        if active_dim == 0:
            result = {name: p.frozen_value for name, p in self.design_space.frozen_parameters.items()}
            return [result]

        all_param_names = self.design_space.get_ordered_param_names()
        active_indices = [all_param_names.index(name) for name in active_names]

        # Build frozen_fill: full-dim tensor with placeholder values for
        # non-active dims. Active slots are overwritten in _expand_to_full.
        frozen_fill = self._build_frozen_fill(all_param_names)

        minimize = self.config["problem"]["minimize"]

        # best_y in standardized space
        outcomes = torch.tensor(
            [o.outcome for o in self.observations], dtype=torch.float64
        )
        outcomes_std = (outcomes - self._y_mean) / self._y_std
        best_y_std = float(outcomes_std.min() if minimize else outcomes_std.max())

        n_restarts_acq = self.config["optimizer"]["n_restarts"]
        raw_samples = self.config["optimizer"]["raw_samples"]
        n_bins = self.config["optimizer"].get("stratified_bins", 5)

        new_dim_indices = [
            active_names.index(name)
            for name in self._new_dims_after_fit
            if name in active_names
        ]

        results = []

        # --- First candidate: maximize EI ---
        x_best_active = _optimize_ei(
            gp=self.model,
            best_y_std=best_y_std,
            minimize=minimize,
            active_dim=active_dim,
            active_indices=active_indices,
            frozen_fill=frozen_fill,
            n_restarts=n_restarts_acq,
            raw_samples=raw_samples,
            new_dim_indices=new_dim_indices,
            n_bins=n_bins,
            dtype=torch.float64,
        )
        candidate = {
            name: denormalize(x_best_active[j].item(), active_params[name].bounds)
            for j, name in enumerate(active_names)
        }
        for name, param in self.design_space.frozen_parameters.items():
            candidate[name] = param.frozen_value
        results.append(candidate)

        # --- Remaining candidates: Thompson sampling ---
        for _ in range(n_candidates - 1):
            x_ts_active = _thompson_sample(
                gp=self.model,
                active_dim=active_dim,
                active_indices=active_indices,
                frozen_fill=frozen_fill,
                minimize=minimize,
                raw_samples=raw_samples,
                dtype=torch.float64,
            )
            candidate = {
                name: denormalize(x_ts_active[j].item(), active_params[name].bounds)
                for j, name in enumerate(active_names)
            }
            for name, param in self.design_space.frozen_parameters.items():
                candidate[name] = param.frozen_value
            results.append(candidate)

        return results

    def _build_frozen_fill(self, all_param_names: list[str]) -> Tensor:
        """
        Build a (full_dim,) tensor of placeholder values for non-active dims.

        - Removed dims:  0.5  (midpoint in normalized space; kernel uses kappa)
        - Frozen dims:   normalized frozen value
        - Active dims:   0.0  (will be overwritten by _expand_to_full)
        """
        full_dim = len(all_param_names)
        fill = torch.zeros(full_dim, dtype=torch.float64)

        for i, name in enumerate(all_param_names):
            param = self.design_space.parameters[name]
            if param.removed:
                fill[i] = 0.5
            elif param.frozen_value is not None:
                fill[i] = normalize(param.frozen_value, param.bounds)

        return fill
