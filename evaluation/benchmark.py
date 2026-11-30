"""
Synthetic objective for the design-space-edit studies.

Each active component c contributes  w_c * g_c(x_c)  to the total:

    F(x) = sum over active components of  w_c * g_c(x_c)

    g_c(x_c) = 1 / (1 + f_c(u_c) / s_c)     in (0, 1]
    u_c = axis_scales_c * (x_c - delta_c)

where f_c is the component's base function, s_c is the per-component
reward scale, and w_c is the component weight.

WHY 1/(1+f/s) INSTEAD OF exp(-f/s):
    Rosenbrock on [-2,2]^3 produces values from 0 to ~10,000.
    With s=10:  exp(-100)  ~ 0.00005  vs  1/(1+10)  = 0.09
                exp(-1000) ~ 0.0      vs  1/(1+100) = 0.01
    The exp form maps 95%+ of the domain to ~0, crushing the GP's
    gradient signal. The inverse form decays hyperbolically, keeping
    curvature visible across a much wider basin. This is why point-embed
    and marginalization produce nearly identical results under exp: both
    kernel entries land in the flat region where the GP cannot distinguish them.

    When the design space is static, both transforms yield the same optima
    (same level sets). The difference only matters for surrogate quality,
    which is exactly what separates our method from baselines.

WEIGHTS:
    w_c > 0  -> beneficial component (contributes up to +w_c at optimum)
    w_c < 0  -> harmful component (contributes down to w_c at optimum;
                the optimizer should push f_c large to minimize penalty)
    Inactive components contribute exactly 0.

REGRET TARGETS:
    Option A (global): F* = sum of max(w_c, 0) over ALL components.
        Fixed target. Measures distance from best possible design.
    Option B (active):  F*(A) = sum of max(w_c, 0) over active components in A.
        Moving target. Measures distance from best achievable in current space.
    Use Option A for main results, Option B for supplementary.

Loads all parameters from config/benchmark.yaml.
"""
from __future__ import annotations
from pathlib import Path

import numpy as np
import yaml

# ---------------------------------------------------------------------------
# Config loading
# ---------------------------------------------------------------------------
_HERE = Path(__file__).parent
_CONFIG_PATH = _HERE.parent / "config" / "benchmark.yaml"


def load_config(path: str | Path = _CONFIG_PATH) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def _build_constants(cfg: dict):
    bounds = tuple(cfg["bounds"])
    components = [c["indices"] for c in cfg["components"]]
    weights = [float(c["weight"]) for c in cfg["components"]]
    axis_scales = [np.array(c["axis_scales"], dtype=float) for c in cfg["components"]]
    base_fns = [c["base_fn"] for c in cfg["components"]]
    # Per-component reward_scale; falls back to global default.
    global_rs = float(cfg["reward_scale"])
    reward_scales = [float(c.get("reward_scale", global_rs)) for c in cfg["components"]]
    reward_type = cfg.get("reward_type", "inverse")
    d_total = max(i for comp in components for i in comp) + 1
    return (bounds, components, weights, axis_scales,
            base_fns, reward_scales, reward_type, d_total)


# ---------------------------------------------------------------------------
# Reward transforms
# ---------------------------------------------------------------------------
def _reward_inverse(f: float, s: float) -> float:
    """1/(1 + f/s). Hyperbolic decay; preserves curvature."""
    return 1.0 / (1.0 + f / s)


def _reward_exp(f: float, s: float) -> float:
    """exp(-f/s). Flattens landscape for large f. Legacy, not recommended."""
    return float(np.exp(-f / s))


_REWARD_REGISTRY = {
    "inverse": _reward_inverse,
    "exp": _reward_exp,
}


# ---------------------------------------------------------------------------
# Base functions  (f >= 0, minimum 0)
# ---------------------------------------------------------------------------
def _rosenbrock(u: np.ndarray) -> float:
    """Min 0 at u = (1, ..., 1). Banana-shaped valley with strong
    within-module coupling (u_{j+1} ~ u_j^2)."""
    val = 0.0
    for j in range(len(u) - 1):
        val += 100.0 * (u[j + 1] - u[j] ** 2) ** 2 + (1.0 - u[j]) ** 2
    return val



def _ellipsoid(u: np.ndarray) -> float:
    """Min 0 at u = (1, ..., 1). Axis-aligned quadratic bowl with
    distinct curvatures per axis (weighted by dimension index)."""
    return float(np.sum(np.arange(1, len(u) + 1) * (u - 1.0) ** 2))


def _styblinski(u: np.ndarray) -> float:
    """Shifted Styblinski-Tang. Min 0 at u_j ~ -2.9035.
    Multi-modal with local minima; harder than ellipsoid.
    NOTE: optimum at ~ -2.9 sits near the lower boundary of [-2,2],
    far from the midpoint 0. Good for separating marginalization
    from midpoint imputation."""
    raw = 0.5 * float(np.sum(u ** 4 - 16.0 * u ** 2 + 5.0 * u))
    d = len(u)
    f_min_per_dim = -39.16599 / 2.0
    return raw - d * f_min_per_dim


def _branin(u: np.ndarray) -> float:
    """Branin-Hoo, 2D only. Min ~ 0 (shifted) at three global minima.
    Inputs are in raw u-space; the standard Branin domain [-5,10]x[0,15]
    should be reached via axis_scales and domain bounds.
    Use for 2-parameter modules."""
    if len(u) != 2:
        raise ValueError(f"Branin requires exactly 2 inputs, got {len(u)}")
    x1, x2 = u
    a, b = 1.0, 5.1 / (4 * np.pi ** 2)
    c, r = 5.0 / np.pi, 6.0
    s, t = 10.0, 1.0 / (8 * np.pi)
    raw = a * (x2 - b * x1 ** 2 + c * x1 - r) ** 2 + s * (1 - t) * np.cos(x1) + s
    return raw - 0.397887  # shift so global min ~ 0


_FN_REGISTRY = {
    "rosenbrock": _rosenbrock,
    "ellipsoid": _ellipsoid,
    "styblinski": _styblinski,
    "branin": _branin,
}


# ---------------------------------------------------------------------------
# Load module-level defaults
# ---------------------------------------------------------------------------
_cfg = load_config()
(BOUNDS, COMPONENTS, WEIGHTS, AXIS_SCALES,
 BASE_FNS, REWARD_SCALES, REWARD_TYPE, D_TOTAL) = _build_constants(_cfg)

TRANSLATION_SCALE: float = _cfg["translation_scale"]
NOISE_STD: float = _cfg["noise_std"]
T: int = _cfg["optimizer"]["T"]
N_SOBOL: int = _cfg["optimizer"]["n_sobol"]
N_COMPONENTS: int = len(COMPONENTS)


# ---------------------------------------------------------------------------
# Regret targets
# ---------------------------------------------------------------------------
def true_optimum_global(cfg: dict | None = None) -> float:
    """Option A: fixed global target.
    Sum of max(w_c, 0) over all components. This is the value achieved
    when every beneficial component is active and at its optimum, and
    every harmful component is inactive (contributing 0).
    Use for main regret curves."""
    weights = WEIGHTS if cfg is None else [float(c["weight"]) for c in cfg["components"]]
    return sum(w for w in weights if w > 0)


def true_optimum_active(active_component_indices: list[int],
                        cfg: dict | None = None) -> float:
    """Option B: moving target tied to current active set.
    Sum of max(w_c, 0) over components in the active set.
    Harmful active components contribute ~0 at best (f pushed large).
    Use for supplementary per-space-change analysis."""
    weights = WEIGHTS if cfg is None else [float(c["weight"]) for c in cfg["components"]]
    return sum(weights[c] for c in active_component_indices if weights[c] > 0)


TRUE_OPTIMUM = true_optimum_global()


# ---------------------------------------------------------------------------
# Objective
# ---------------------------------------------------------------------------
def modular_objective(
    x_dict: dict,
    delta: np.ndarray,
    cfg: dict | None = None,
) -> float:
    """
    F(x) = sum over active components of  w_c * g_c(x_c).

    A component is active iff ALL its parameter keys are in x_dict.
    Inactive components contribute 0.

    Parameters
    ----------
    x_dict : dict
        Mapping from parameter name (e.g. "x0") to scalar value.
        Only parameters in the current design space should appear.
    delta : np.ndarray
        Per-trial translation vector, length D_TOTAL.
    cfg : dict or None
        Override config. Uses module defaults if None.

    Returns
    -------
    float
        Objective value (higher is better).
    """
    if cfg is None:
        components = COMPONENTS
        weights = WEIGHTS
        axis_scales = AXIS_SCALES
        base_fns = BASE_FNS
        reward_scales = REWARD_SCALES
        reward_type = REWARD_TYPE
    else:
        (_, components, weights, axis_scales,
         base_fns, reward_scales, reward_type, _) = _build_constants(cfg)

    reward_fn = _REWARD_REGISTRY[reward_type]
    total = 0.0

    for c_idx, comp in enumerate(components):
        keys = [f"x{i}" for i in comp]
        if not all(k in x_dict for k in keys):
            continue

        x_vals = np.array([x_dict[k] for k in keys])
        u = axis_scales[c_idx] * (x_vals - delta[comp])
        f = _FN_REGISTRY[base_fns[c_idx]](u)
        g = reward_fn(f, reward_scales[c_idx])
        total += weights[c_idx] * g

    return total


# ---------------------------------------------------------------------------
# Diagnostics
# ---------------------------------------------------------------------------
def landscape_summary(
    delta: np.ndarray,
    n_samples: int = 10_000,
    cfg: dict | None = None,
) -> dict:
    """Sample the full landscape and report per-component statistics.
    Use this to verify that the reward transform preserves curvature
    and that optima sit far from domain midpoints.

    Returns dict with keys: per_component (list of dicts with
    f_min, f_max, f_median, g_min, g_max, g_median, optimum_x)
    and global (F_min, F_max, F_median).
    """
    if cfg is None:
        bounds = BOUNDS
        components = COMPONENTS
        weights = WEIGHTS
        axis_scales = AXIS_SCALES
        base_fns = BASE_FNS
        reward_scales = REWARD_SCALES
        reward_type = REWARD_TYPE
        d_total = D_TOTAL
    else:
        (bounds, components, weights, axis_scales,
         base_fns, reward_scales, reward_type, d_total) = _build_constants(cfg)

    reward_fn = _REWARD_REGISTRY[reward_type]
    lo, hi = bounds
    rng = np.random.default_rng(42)
    X = rng.uniform(lo, hi, size=(n_samples, d_total))

    per_comp = []
    for c_idx, comp in enumerate(components):
        f_vals = np.empty(n_samples)
        g_vals = np.empty(n_samples)
        for i in range(n_samples):
            x_vals = X[i, comp]
            u = axis_scales[c_idx] * (x_vals - delta[comp])
            f_vals[i] = _FN_REGISTRY[base_fns[c_idx]](u)
            g_vals[i] = reward_fn(f_vals[i], reward_scales[c_idx])

        best_idx = np.argmin(f_vals)
        per_comp.append({
            "component": c_idx,
            "weight": weights[c_idx],
            "f_min": float(f_vals.min()),
            "f_max": float(f_vals.max()),
            "f_median": float(np.median(f_vals)),
            "g_min": float(g_vals.min()),
            "g_max": float(g_vals.max()),
            "g_median": float(np.median(g_vals)),
            "best_sample_x": X[best_idx, comp].tolist(),
        })

    # Full objective with all components active
    F_vals = np.empty(n_samples)
    for i in range(n_samples):
        x_dict = {f"x{j}": X[i, j] for j in range(d_total)}
        F_vals[i] = modular_objective(x_dict, delta, cfg)

    return {
        "per_component": per_comp,
        "global": {
            "F_min": float(F_vals.min()),
            "F_max": float(F_vals.max()),
            "F_median": float(np.median(F_vals)),
            "TRUE_OPTIMUM": true_optimum_global(cfg),
        },
    }
