"""
ConditionalBayesianOptimizer — drop-in replacement for BayesianOptimizer
that uses the Arc (Conditional) kernel instead of the marginalisation kernel.

Everything else (bookkeeping, acquisition, Sobol, add/remove) is inherited.
Only _build_model is overridden to instantiate ConditionalGaussianProcess.
"""
from __future__ import annotations

from evobo.optimizer import BayesianOptimizer
from evobo.surrogate_conditional import ConditionalGaussianProcess
from evobo.utils import observations_to_tensors
from evobo.bt import fit_bradley_terry


class ConditionalBayesianOptimizer(BayesianOptimizer):
    """Same as BayesianOptimizer but with the Arc (Conditional) kernel."""

    def _build_model(self) -> None:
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

        self._y_mean = float(train_y.mean())
        self._y_std = float(train_y.std())
        if self._y_std < 1e-6:
            self._y_std = 1.0
        train_y_std = (train_y - self._y_mean) / self._y_std

        self.model = ConditionalGaussianProcess(
            train_x=train_x,
            train_y=train_y_std,
            observations=self.observations,
            design_space=self.design_space,
        )

        n_restarts = self.config["optimizer"].get("n_restarts_surrogate", 5)
        self.model.fit(n_restarts=n_restarts)
        self._needs_refit = False
        self._new_dims_after_fit = list(self._new_dims)
