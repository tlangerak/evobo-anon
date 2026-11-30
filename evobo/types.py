from __future__ import annotations
from dataclasses import dataclass, field


@dataclass
class Parameter:
    """
    Parameters can be in one of three states:
    - Active: Being optimized (frozen_value=None, removed=False)
    - Frozen: Fixed at a specific value (frozen_value!=None, removed=False)
    - Removed: No longer in design space, observations become marginal (removed=True)
    """

    name: str
    bounds: tuple[float, float]  # (lower, upper) in original space
    frozen_value: float | None = None  # If set, parameter is frozen at this value
    removed: bool = False  # If True, parameter is removed (new obs become marginal)


@dataclass
class Observation:
    values: dict[str, float]  # parameter_name -> value (original space)
    outcome: float  # measured objective value; overwritten by BT utilities when used
    marginal_for: list[str] = field(default_factory=list)
    round_id: int = -1  # which comparison round this observation came from
    # List of parameter names this observation is marginal (z-averaged) for.
    # Empty = fully pointwise observation.
    # When a parameter is added, all existing observations get that name appended here.
    # When a parameter is removed, all existing observations also get that name appended,
    # so the product kernel uses kappa_zz (constant) rather than k(z_i, z_j) for that
    # dim — preventing spurious covariance structure from corrupting lengthscale fitting.


@dataclass
class DesignSpace:
    parameters: dict[str, Parameter] = field(default_factory=dict)

    @property
    def active_parameters(self) -> dict[str, Parameter]:
        """Parameters that are being optimized (not frozen or removed)."""
        return {
            k: v for k, v in self.parameters.items()
            if v.frozen_value is None and not v.removed
        }

    @property
    def frozen_parameters(self) -> dict[str, Parameter]:
        """Parameters frozen at a fixed value."""
        return {
            k: v for k, v in self.parameters.items()
            if v.frozen_value is not None and not v.removed
        }

    @property
    def removed_parameters(self) -> dict[str, Parameter]:
        """
        Removed parameters are still tracked in the GP for correct covariance
        computation. All observations (old and new) are marginal for these
        dimensions — the product kernel uses kappa_zz uniformly, which cancels
        out and leaves covariance structure purely over the surviving dimensions.
        """
        return {k: v for k, v in self.parameters.items() if v.removed}

    @property
    def dim(self) -> int:
        """Total number of parameters including removed (for GP dimension)."""
        return len(self.parameters)

    @property
    def active_dim(self) -> int:
        """Number of active (non-frozen, non-removed) parameters."""
        return len(self.active_parameters)

    def get_ordered_param_names(self) -> list[str]:
        """Get ALL parameter names in consistent order (including removed)."""
        return sorted(self.parameters.keys())

    def get_active_param_names(self) -> list[str]:
        """Get active parameter names in a consistent order."""
        return sorted(self.active_parameters.keys())

    def get_removed_param_names(self) -> list[str]:
        """Get removed parameter names in a consistent order."""
        return sorted(self.removed_parameters.keys())
