"""
Shared benchmark utilities for the design-space-edit studies.

All functions defined at module level for subprocess pickling via ProcessPoolExecutor.
"""
from __future__ import annotations

import importlib.util
import os
import tempfile

import numpy as np
import torch
import yaml

from evobo import BayesianOptimizer
from evobo.utils import normalize as _normalize

from evobo.optimizer_conditional import ConditionalBayesianOptimizer

from tqdm import tqdm
from concurrent.futures import ProcessPoolExecutor, as_completed
# ---------------------------------------------------------------------------
# Load objective from evaluation/benchmark.py (single source of truth)
# ---------------------------------------------------------------------------

def _load_eval_module():
    here = os.path.dirname(os.path.abspath(__file__))
    path = os.path.join(here, "..", "evaluation", "benchmark.py")
    spec = importlib.util.spec_from_file_location("eval_benchmark", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_eval = _load_eval_module()
modular_objective = _eval.modular_objective

# ---------------------------------------------------------------------------
# Constants — pulled from benchmark config via the eval module
# ---------------------------------------------------------------------------

BOUNDS: tuple[float, float] = _eval.BOUNDS
D_TOTAL: int = _eval.D_TOTAL
COMPONENTS: list = _eval.COMPONENTS
N_COMPONENTS: int = _eval.N_COMPONENTS
TRUE_OPTIMUM: float = _eval.TRUE_OPTIMUM
T: int = _eval.T
N_SOBOL: int = _eval.N_SOBOL
N_SOBOL_NEW: int = _eval._cfg["optimizer"].get("n_sobol_new", 0)
TRANSLATION_SCALE: float = _eval.TRANSLATION_SCALE
NOISE_STD: float = _eval.NOISE_STD


# ---------------------------------------------------------------------------
# Noisy wrapper
# ---------------------------------------------------------------------------

def noisy_objective(
    x_dict: dict,
    delta: np.ndarray,
    rng: np.random.Generator,
) -> float:
    return modular_objective(x_dict, delta) + rng.normal(0.0, NOISE_STD)


# ---------------------------------------------------------------------------
# Config helper
# ---------------------------------------------------------------------------

_TMP_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".tmp_configs")
os.makedirs(_TMP_DIR, exist_ok=True)


def make_config(initial_params: list[str]) -> str:
    """Write a temporary YAML config and return the path."""
    all_params = {f"x{i}": {"bounds": list(BOUNDS)} for i in range(D_TOTAL)}
    cfg = {
        "problem": {"name": "benchmark", "minimize": False},
        "parameters": all_params,
        "initial_parameters": initial_params,
        "optimizer": {
            "n_initial_sobol": N_SOBOL,
            "n_sobol_new": N_SOBOL_NEW,
            "n_restarts": 5,
            "raw_samples": 128,
        },
    }
    fd, path = tempfile.mkstemp(suffix=".yaml", dir=_TMP_DIR)
    with os.fdopen(fd, "w") as f:
        yaml.dump(cfg, f)
    return path


# ---------------------------------------------------------------------------
# Surrogate RMSE
# ---------------------------------------------------------------------------

def _surrogate_predictions(
    opt: "BayesianOptimizer",
    eval_params: list[str],
    delta: np.ndarray,
    grid_size: int = 200,
) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """
    Return (true_vals, pred_mean, pred_std) on a fixed random grid over eval_params.
    Returns None if the model is not ready.
    Uses a fixed internal RNG so it never advances the caller's rng state.
    """
    import torch

    eval_rng = np.random.default_rng(0)
    grid_dicts = [{p: eval_rng.uniform(*BOUNDS) for p in eval_params} for _ in range(grid_size)]
    true_vals = np.array([modular_objective(pt, delta) for pt in grid_dicts])

    if opt._needs_refit and opt.observation_count >= N_SOBOL:
        opt._build_model()
    if opt.model is None:
        return None

    param_names = opt.design_space.get_ordered_param_names()
    removed = set(opt.design_space.get_removed_param_names())
    x_tensor = torch.tensor(
        [[0.0 if p in removed else _normalize(pt[p], BOUNDS) for p in param_names] for pt in grid_dicts],
        dtype=torch.float64,
    )
    with torch.no_grad():
        mean_std, var = opt.model.predict(x_tensor)
    pred_mean = mean_std.numpy() * opt._y_std + opt._y_mean
    pred_std = var.clamp(min=0).sqrt().numpy() * opt._y_std
    return true_vals, pred_mean, pred_std


def surrogate_rmse(
    opt: "BayesianOptimizer",
    eval_params: list[str],
    delta: np.ndarray,
    grid_size: int = 200,
) -> float:
    """Estimate surrogate RMSE on a fixed random grid over eval_params."""
    result = _surrogate_predictions(opt, eval_params, delta, grid_size)
    if result is None:
        return float("nan")
    true_vals, pred_mean, _ = result
    return float(np.sqrt(np.mean((pred_mean - true_vals) ** 2)))


def surrogate_nlpd(
    opt: "BayesianOptimizer",
    eval_params: list[str],
    delta: np.ndarray,
    grid_size: int = 200,
) -> float:
    """
    Average negative log predictive density on a fixed random grid.

    NLPD = mean_i [ 0.5 * log(2π σ_i²) + (y_i - μ_i)² / (2 σ_i²) ]

    Lower is better. Penalises both prediction error *and* overconfidence:
    a method with low RMSE but artificially small σ (fake confidence) will
    score worse than one with higher RMSE but calibrated uncertainty.
    """
    result = _surrogate_predictions(opt, eval_params, delta, grid_size)
    if result is None:
        return float("nan")
    true_vals, pred_mean, pred_std = result
    sigma = np.maximum(pred_std, 1e-6)
    nlpd = 0.5 * np.log(2 * np.pi * sigma ** 2) + (true_vals - pred_mean) ** 2 / (2 * sigma ** 2)
    return float(nlpd.mean())


# ---------------------------------------------------------------------------
# Diagnostic: 1-D slice of surrogate vs ground truth along new dimensions
# ---------------------------------------------------------------------------

def surrogate_slice_diagnostic(
    opt: "BayesianOptimizer",
    new_params: list[str],
    fixed_params: dict[str, float],
    delta: np.ndarray,
    n_points: int = 100,
) -> dict:
    """
    For each new parameter, sweep it over BOUNDS while holding all other
    parameters (old AND new) fixed at fixed_params.

    fixed_params must include ALL parameters except the one being swept,
    including all other new params, so that components are fully active
    and the ground truth is non-flat.

    Returns dict with keys:
      "params" : new_params
      "grid"   : (n_points,) array of x values (original scale)
      "true"   : dict param -> (n_points,) ground truth F values
      "mean"   : dict param -> (n_points,) GP posterior mean
      "std"    : dict param -> (n_points,) GP posterior std
    """
    import torch

    if opt._needs_refit and opt.observation_count >= N_SOBOL:
        opt._build_model()
    if opt.model is None:
        return {}

    grid = np.linspace(BOUNDS[0], BOUNDS[1], n_points)
    param_names = opt.design_space.get_ordered_param_names()

    true_out, mean_out, std_out = {}, {}, {}

    for sweep_param in new_params:
        true_vals, pred_means, pred_stds = [], [], []

        for val in grid:
            # All params fixed except the one being swept — component is fully active
            pt = dict(fixed_params)
            pt[sweep_param] = float(val)
            true_vals.append(modular_objective(pt, delta))

            # GP query: use fixed_params for known dims; marginal dims (NaN in train_x)
            # stay as-is in the model — we query at the sweep value for sweep_param
            # and fixed_params values for everything else.
            x_norm = [_normalize(pt.get(p, 0.0), BOUNDS) for p in param_names]
            x_tensor = torch.tensor([x_norm], dtype=torch.float64)
            with torch.no_grad():
                mean_std, var = opt.model.predict(x_tensor)
            pred_means.append(float(mean_std[0]) * opt._y_std + opt._y_mean)
            pred_stds.append(float(var[0].clamp(min=0).sqrt()) * opt._y_std)

        true_out[sweep_param] = np.array(true_vals)
        mean_out[sweep_param] = np.array(pred_means)
        std_out[sweep_param] = np.array(pred_stds)

    return {
        "params": new_params,
        "grid": grid,
        "true": true_out,
        "mean": mean_out,
        "std": std_out,
    }


# ---------------------------------------------------------------------------
# Method runners
#
# Each runner returns (outcomes, rmse_after) where:
#   outcomes    — list of T noisy objective values, one per iteration
#   rmse_after  — surrogate RMSE evaluated immediately after the edit
# ---------------------------------------------------------------------------

def run_marginal(
    seed: int,
    t_edit: int,
    delta: np.ndarray,
    params_before: list[str],
    params_after: list[str],
    edit_type: str,
    capture_diagnostic: bool = False,
) -> tuple:
    """Our method: marginalization over missing/added dimensions."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    config_path = make_config(params_before)
    opt = BayesianOptimizer(config_path)
    outcomes = []
    rmse_before = float("nan")
    rmse_after = float("nan")
    nlpd_after = float("nan")
    diagnostic = {}
    first_candidate_after = None
    new_params: list[str] = []

    for t in range(T):
        if t == t_edit:
            rmse_before = surrogate_rmse(opt, params_before, delta)
            if edit_type == "add":
                for p in params_after:
                    if p not in params_before:
                        opt.add_parameter(p, bounds=BOUNDS, point_estimate=False)
                        new_params.append(p)
            else:
                for p in params_before:
                    if p not in params_after:
                        opt.remove_parameter(p)
            rmse_after = surrogate_rmse(opt, params_after, delta)
            nlpd_after = surrogate_nlpd(opt, params_after, delta)

        candidate = opt.ask()[0]
        if t == t_edit and first_candidate_after is None:
            first_candidate_after = dict(candidate)
        y = noisy_objective(candidate, delta, rng)
        opt.tell(candidate, y)
        outcomes.append(y)

        # Capture diagnostic after Sobol phase for new dims is complete —
        # at this point the GP has been fitted with N_SOBOL_NEW real observations
        # in the new dims, so the posterior reflects actual data rather than the prior.
        if capture_diagnostic and new_params and t == t_edit + N_SOBOL_NEW:
            best_vals, _ = opt.best_observation or ({p: 0.0 for p in params_before}, 0.0)
            fixed = {p: best_vals.get(p, 0.0) for p in params_before}
            for p in new_params:
                fixed[p] = 0.0  # midpoint; overwritten per sweep_param
            diagnostic = surrogate_slice_diagnostic(opt, new_params, fixed, delta)

    rmse_end = surrogate_rmse(opt, params_after, delta)
    nlpd_end = surrogate_nlpd(opt, params_after, delta)
    os.unlink(config_path)
    if capture_diagnostic:
        return outcomes, rmse_before, rmse_after, rmse_end, nlpd_after, nlpd_end, diagnostic, first_candidate_after
    return outcomes, rmse_before, rmse_after, rmse_end, nlpd_after, nlpd_end


def run_fixed(
    seed: int,
    t_edit: int,
    delta: np.ndarray,
    params_before: list[str],
    params_after: list[str],
    edit_type: str,
) -> tuple:
    """Fixed: ignore the edit, always optimize params_before."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    config_path = make_config(params_before)
    opt = BayesianOptimizer(config_path)
    outcomes = []

    for t in range(T):
        candidate = opt.ask()[0]
        y = noisy_objective(candidate, delta, rng)
        opt.tell(candidate, y)
        outcomes.append(y)

    rmse_end = surrogate_rmse(opt, params_after, delta)
    nlpd_end = surrogate_nlpd(opt, params_after, delta)
    os.unlink(config_path)
    return outcomes, float("nan"), float("nan"), rmse_end, float("nan"), nlpd_end


def run_reset(
    seed: int,
    t_edit: int,
    delta: np.ndarray,
    params_before: list[str],
    params_after: list[str],
    edit_type: str,
) -> tuple:
    """Reset: discard all observations and reinitialize from Sobol on edit."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    config_path = make_config(params_before)
    opt = BayesianOptimizer(config_path)
    outcomes = []
    rmse_before = float("nan")
    rmse_after = float("nan")

    for t in range(T):
        if t == t_edit:
            rmse_before = surrogate_rmse(opt, params_before, delta)
            os.unlink(config_path)
            config_path = make_config(params_after)
            opt = BayesianOptimizer(config_path)
            rmse_after = surrogate_rmse(opt, params_after, delta)

        candidate = opt.ask()[0]
        y = noisy_objective(candidate, delta, rng)
        opt.tell(candidate, y)
        outcomes.append(y)

    rmse_end = surrogate_rmse(opt, params_after, delta)
    nlpd_end = surrogate_nlpd(opt, params_after, delta)
    os.unlink(config_path)
    return outcomes, rmse_before, rmse_after, rmse_end, float("nan"), nlpd_end


def run_point_embed(
    seed: int,
    t_edit: int,
    delta: np.ndarray,
    params_before: list[str],
    params_after: list[str],
    edit_type: str,
    capture_diagnostic: bool = False,
) -> tuple:
    """Point Embed: impute new dimensions at a random draw per observation."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    config_path = make_config(params_before)
    opt = BayesianOptimizer(config_path)
    outcomes = []
    rmse_before = float("nan")
    rmse_after = float("nan")
    nlpd_after = float("nan")
    diagnostic = {}
    first_candidate_after = None
    new_params: list[str] = []

    for t in range(T):
        if t == t_edit:
            rmse_before = surrogate_rmse(opt, params_before, delta)
            if edit_type == "add":
                for p in params_after:
                    if p not in params_before:
                        opt.add_parameter(p, bounds=BOUNDS, point_estimate=True)
                        new_params.append(p)
            else:
                for p in params_before:
                    if p not in params_after:
                        opt.remove_parameter(p)
            rmse_after = surrogate_rmse(opt, params_after, delta)
            nlpd_after = surrogate_nlpd(opt, params_after, delta)

        candidate = opt.ask()[0]
        if t == t_edit and first_candidate_after is None:
            first_candidate_after = dict(candidate)
        y = noisy_objective(candidate, delta, rng)
        opt.tell(candidate, y)
        outcomes.append(y)

        if capture_diagnostic and new_params and t == t_edit + N_SOBOL_NEW:
            best_vals, _ = opt.best_observation or ({p: 0.0 for p in params_before}, 0.0)
            fixed = {p: best_vals.get(p, 0.0) for p in params_before}
            for p in new_params:
                fixed[p] = 0.0
            diagnostic = surrogate_slice_diagnostic(opt, new_params, fixed, delta)

    rmse_end = surrogate_rmse(opt, params_after, delta)
    nlpd_end = surrogate_nlpd(opt, params_after, delta)
    os.unlink(config_path)
    if capture_diagnostic:
        return outcomes, rmse_before, rmse_after, rmse_end, nlpd_after, nlpd_end, diagnostic, first_candidate_after
    return outcomes, rmse_before, rmse_after, rmse_end, nlpd_after, nlpd_end


def run_oracle(
    seed: int,
    t_edit: int,
    delta: np.ndarray,
    params_before: list[str],
    params_after: list[str],
    edit_type: str,
) -> tuple:
    """Oracle: always optimizes params_after from iteration 0 (knows the final space upfront)."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    config_path = make_config(params_after)
    opt = BayesianOptimizer(config_path)
    outcomes = []
    rmse_after = float("nan")
    nlpd_after = float("nan")

    for t in range(T):
        if t == t_edit:
            rmse_after = surrogate_rmse(opt, params_after, delta)
            nlpd_after = surrogate_nlpd(opt, params_after, delta)

        candidate = opt.ask()[0]
        y = noisy_objective(candidate, delta, rng)
        opt.tell(candidate, y)
        outcomes.append(y)

    rmse_end = surrogate_rmse(opt, params_after, delta)
    nlpd_end = surrogate_nlpd(opt, params_after, delta)
    os.unlink(config_path)
    return outcomes, float("nan"), rmse_after, rmse_end, nlpd_after, nlpd_end


def run_random(
    seed: int,
    t_edit: int,
    delta: np.ndarray,
    params_before: list[str],
    params_after: list[str],
    edit_type: str,
) -> tuple:
    """Random: uniform random samples over params_after throughout; no model."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    outcomes = []
    for t in range(T):
        params = params_after if t >= t_edit else params_before
        candidate = {p: rng.uniform(*BOUNDS) for p in params}
        y = noisy_objective(candidate, delta, rng)
        outcomes.append(y)
    return outcomes, float("nan"), float("nan"), float("nan"), float("nan"), float("nan")


def run_point_embed_mid(
    seed: int,
    t_edit: int,
    delta: np.ndarray,
    params_before: list[str],
    params_after: list[str],
    edit_type: str,
) -> tuple:
    """Point Embed Mid: impute new dimensions at the midpoint of their domain."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    config_path = make_config(params_before)
    opt = BayesianOptimizer(config_path)
    outcomes = []
    rmse_before = float("nan")
    rmse_after = float("nan")
    nlpd_after = float("nan")

    for t in range(T):
        if t == t_edit:
            rmse_before = surrogate_rmse(opt, params_before, delta)
            if edit_type == "add":
                for p in params_after:
                    if p not in params_before:
                        lo, hi = BOUNDS
                        mid = (lo + hi) / 2.0
                        opt.add_parameter(p, bounds=BOUNDS, point_estimate=mid)
            else:
                for p in params_before:
                    if p not in params_after:
                        opt.remove_parameter(p)
            rmse_after = surrogate_rmse(opt, params_after, delta)
            nlpd_after = surrogate_nlpd(opt, params_after, delta)

        candidate = opt.ask()[0]
        y = noisy_objective(candidate, delta, rng)
        opt.tell(candidate, y)
        outcomes.append(y)

    rmse_end = surrogate_rmse(opt, params_after, delta)
    nlpd_end = surrogate_nlpd(opt, params_after, delta)
    os.unlink(config_path)
    return outcomes, rmse_before, rmse_after, rmse_end, nlpd_after, nlpd_end


def run_conditional(
    seed: int,
    t_edit: int,
    delta: np.ndarray,
    params_before: list[str],
    params_after: list[str],
    edit_type: str,
) -> tuple:
    """Conditional: Arc kernel for parameters with missing observations."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    config_path = make_config(params_before)
    opt = ConditionalBayesianOptimizer(config_path)
    outcomes = []
    rmse_before = float("nan")
    rmse_after = float("nan")
    nlpd_after = float("nan")

    for t in range(T):
        if t == t_edit:
            rmse_before = surrogate_rmse(opt, params_before, delta)
            if edit_type == "add":
                for p in params_after:
                    if p not in params_before:
                        opt.add_parameter(p, bounds=BOUNDS, point_estimate=False)
            else:
                for p in params_before:
                    if p not in params_after:
                        opt.remove_parameter(p)
            rmse_after = surrogate_rmse(opt, params_after, delta)
            nlpd_after = surrogate_nlpd(opt, params_after, delta)

        candidate = opt.ask()[0]
        y = noisy_objective(candidate, delta, rng)
        opt.tell(candidate, y)
        outcomes.append(y)

    rmse_end = surrogate_rmse(opt, params_after, delta)
    nlpd_end = surrogate_nlpd(opt, params_after, delta)
    os.unlink(config_path)
    return outcomes, rmse_before, rmse_after, rmse_end, nlpd_after, nlpd_end


# ---------------------------------------------------------------------------
# Trial dispatcher (top-level for subprocess pickling)
# ---------------------------------------------------------------------------

RUNNERS = {
    "Ours": run_marginal,
    "Reset": run_reset,
    "Point Embed": run_point_embed,
    "Oracle": run_oracle,
    "Random": run_random,
    "Conditional": run_conditional,
}



def _run_single_method(method_name, runner_fn, seed, t_edit, delta, params_before, params_after, edit_type):
    return method_name, runner_fn(
        seed=seed,
        t_edit=t_edit,
        delta=delta,
        params_before=params_before,
        params_after=params_after,
        edit_type=edit_type,
    )

def run_trial(
    trial_seed: int,
    t_edit: int,
    delta: np.ndarray,
    params_before: list[str],
    params_after: list[str],
    edit_type: str,
    method_names: list[str],
) -> dict[str, tuple[list[float], float]]:
    """Run all methods for a single trial."""
    result = {}
    with ProcessPoolExecutor(max_workers=len(method_names)) as pool:
        futures = {}
        for m_idx, method_name in enumerate(method_names):
            method_seed = trial_seed + m_idx * 100_000
            f = pool.submit(
                _run_single_method,
                method_name,
                RUNNERS[method_name],
                method_seed,
                t_edit,
                delta,
                params_before,
                params_after,
                edit_type,
            )
            futures[f] = method_name

        for f in as_completed(futures):
            method_name, outcome = f.result()
            result[method_name] = outcome

    return result

# ---------------------------------------------------------------------------
# Poisson edit schedule (Study 3)
# ---------------------------------------------------------------------------

def _sample_poisson_edits(
    rng: np.random.Generator,
    active: list[str],
    inactive: list[str],
    lam: float,
) -> tuple[list[str], list[str]]:
    """Sample Poisson(lam) component additions and removals, clamped to pool size.
    At least 1 active component is always kept."""
    active_comps = [
        [f"x{i}" for i in COMPONENTS[c]]
        for c in range(N_COMPONENTS)
        if all(f"x{i}" in active for i in COMPONENTS[c])
    ]
    inactive_comps = [
        [f"x{i}" for i in COMPONENTS[c]]
        for c in range(N_COMPONENTS)
        if all(f"x{i}" in inactive for i in COMPONENTS[c])
    ]

    n_add = min(rng.poisson(lam), len(inactive_comps))
    n_rem = min(rng.poisson(lam), max(0, len(active_comps) - 1))

    add_idx = rng.choice(len(inactive_comps), size=n_add, replace=False) if n_add > 0 else []
    rem_idx = rng.choice(len(active_comps), size=n_rem, replace=False) if n_rem > 0 else []

    adds = [p for i in add_idx for p in inactive_comps[i]]
    rems = [p for i in rem_idx for p in active_comps[i]]
    return adds, rems


def _run_poisson_marginal(
    seed: int,
    lam: float,
    delta: np.ndarray,
    initial_params: list[str],
) -> tuple[list[float], list[tuple]]:
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    config_path = make_config(initial_params)
    opt = BayesianOptimizer(config_path)
    active = list(initial_params)
    inactive = [f"x{i}" for i in range(D_TOTAL) if f"x{i}" not in active]
    outcomes = []
    edit_log = []

    for t in range(T):
        adds, rems = _sample_poisson_edits(rng, active, inactive, lam)
        for p in adds:
            opt.add_parameter(p, bounds=BOUNDS, point_estimate=False)
            active.append(p)
            inactive.remove(p)
            edit_log.append((t, "add", p))
        for p in rems:
            opt.remove_parameter(p)
            active.remove(p)
            inactive.append(p)
            edit_log.append((t, "remove", p))

        candidate = opt.ask()[0]
        y = noisy_objective(candidate, delta, rng)
        opt.tell(candidate, y)
        outcomes.append(y)

    os.unlink(config_path)
    return outcomes, edit_log


def _run_poisson_reset(
    seed: int,
    lam: float,
    delta: np.ndarray,
    initial_params: list[str],
) -> tuple[list[float], list[tuple]]:
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    config_path = make_config(initial_params)
    opt = BayesianOptimizer(config_path)
    active = list(initial_params)
    inactive = [f"x{i}" for i in range(D_TOTAL) if f"x{i}" not in active]
    outcomes = []
    edit_log = []

    for t in range(T):
        adds, rems = _sample_poisson_edits(rng, active, inactive, lam)
        if adds or rems:
            for p in adds:
                active.append(p)
                inactive.remove(p)
                edit_log.append((t, "add", p))
            for p in rems:
                active.remove(p)
                inactive.append(p)
                edit_log.append((t, "remove", p))
            os.unlink(config_path)
            config_path = make_config(active)
            opt = BayesianOptimizer(config_path)

        candidate = opt.ask()[0]
        y = noisy_objective(candidate, delta, rng)
        opt.tell(candidate, y)
        outcomes.append(y)

    os.unlink(config_path)
    return outcomes, edit_log


def _run_poisson_point_embed(
    seed: int,
    lam: float,
    delta: np.ndarray,
    initial_params: list[str],
) -> tuple[list[float], list[tuple]]:
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    config_path = make_config(initial_params)
    opt = BayesianOptimizer(config_path)
    active = list(initial_params)
    inactive = [f"x{i}" for i in range(D_TOTAL) if f"x{i}" not in active]
    outcomes = []
    edit_log = []

    for t in range(T):
        adds, rems = _sample_poisson_edits(rng, active, inactive, lam)
        for p in adds:
            opt.add_parameter(p, bounds=BOUNDS, point_estimate=True)
            active.append(p)
            inactive.remove(p)
            edit_log.append((t, "add", p))
        for p in rems:
            opt.remove_parameter(p)
            active.remove(p)
            inactive.append(p)
            edit_log.append((t, "remove", p))

        candidate = opt.ask()[0]
        y = noisy_objective(candidate, delta, rng)
        opt.tell(candidate, y)
        outcomes.append(y)

    os.unlink(config_path)
    return outcomes, edit_log


def _run_poisson_fixed(
    seed: int,
    lam: float,
    delta: np.ndarray,
    initial_params: list[str],
) -> tuple[list[float], list[tuple]]:
    """Fixed: always optimize initial_params, ignore all edits."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    config_path = make_config(initial_params)
    opt = BayesianOptimizer(config_path)
    outcomes = []

    for t in range(T):
        candidate = opt.ask()[0]
        y = noisy_objective(candidate, delta, rng)
        opt.tell(candidate, y)
        outcomes.append(y)

    os.unlink(config_path)
    return outcomes, []


def _run_poisson_oracle(
    seed: int,
    lam: float,
    delta: np.ndarray,
    initial_params: list[str],
) -> tuple[list[float], list[tuple]]:
    """Oracle: always optimizes the full parameter space from iteration 0."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    all_params = [f"x{i}" for i in range(D_TOTAL)]
    config_path = make_config(all_params)
    opt = BayesianOptimizer(config_path)
    outcomes = []

    for t in range(T):
        candidate = opt.ask()[0]
        y = noisy_objective(candidate, delta, rng)
        opt.tell(candidate, y)
        outcomes.append(y)

    os.unlink(config_path)
    return outcomes, []


def _run_poisson_point_embed_mid(
    seed: int,
    lam: float,
    delta: np.ndarray,
    initial_params: list[str],
) -> tuple[list[float], list[tuple]]:
    """Point Embed Mid (Poisson): impute added dimensions at the midpoint."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    config_path = make_config(initial_params)
    opt = BayesianOptimizer(config_path)
    active = list(initial_params)
    inactive = [f"x{i}" for i in range(D_TOTAL) if f"x{i}" not in active]
    outcomes = []
    edit_log = []

    for t in range(T):
        adds, rems = _sample_poisson_edits(rng, active, inactive, lam)
        for p in adds:
            lo, hi = BOUNDS
            mid = (lo + hi) / 2.0
            opt.add_parameter(p, bounds=BOUNDS, point_estimate=mid)
            active.append(p)
            inactive.remove(p)
            edit_log.append((t, "add", p))
        for p in rems:
            opt.remove_parameter(p)
            active.remove(p)
            inactive.append(p)
            edit_log.append((t, "remove", p))

        candidate = opt.ask()[0]
        y = noisy_objective(candidate, delta, rng)
        opt.tell(candidate, y)
        outcomes.append(y)

    os.unlink(config_path)
    return outcomes, edit_log


def _run_poisson_conditional(
    seed: int,
    lam: float,
    delta: np.ndarray,
    initial_params: list[str],
) -> tuple[list[float], list[tuple]]:
    """Conditional (Poisson): Arc kernel for parameters with missing observations."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    config_path = make_config(initial_params)
    opt = ConditionalBayesianOptimizer(config_path)
    active = list(initial_params)
    inactive = [f"x{i}" for i in range(D_TOTAL) if f"x{i}" not in active]
    outcomes = []
    edit_log = []

    for t in range(T):
        adds, rems = _sample_poisson_edits(rng, active, inactive, lam)
        for p in adds:
            opt.add_parameter(p, bounds=BOUNDS, point_estimate=False)
            active.append(p)
            inactive.remove(p)
            edit_log.append((t, "add", p))
        for p in rems:
            opt.remove_parameter(p)
            active.remove(p)
            inactive.append(p)
            edit_log.append((t, "remove", p))

        candidate = opt.ask()[0]
        y = noisy_objective(candidate, delta, rng)
        opt.tell(candidate, y)
        outcomes.append(y)

    os.unlink(config_path)
    return outcomes, edit_log


def _run_poisson_random(
    seed: int,
    lam: float,
    delta: np.ndarray,
    initial_params: list[str],
) -> tuple[list[float], list[tuple]]:
    """Random: follows the same Poisson edit schedule but samples candidates uniformly."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    active = list(initial_params)
    inactive = [f"x{i}" for i in range(D_TOTAL) if f"x{i}" not in active]
    outcomes = []
    edit_log = []

    for t in range(T):
        adds, rems = _sample_poisson_edits(rng, active, inactive, lam)
        for p in adds:
            active.append(p)
            inactive.remove(p)
            edit_log.append((t, "add", p))
        for p in rems:
            active.remove(p)
            inactive.append(p)
            edit_log.append((t, "remove", p))

        candidate = {p: float(rng.uniform(BOUNDS[0], BOUNDS[1])) for p in active}
        y = noisy_objective(candidate, delta, rng)
        outcomes.append(y)

    return outcomes, edit_log


_POISSON_RUNNERS = {
    "Ours": _run_poisson_marginal,
    "Reset": _run_poisson_reset,
    "Point Embed": _run_poisson_point_embed,
    "Oracle": _run_poisson_oracle,
    "Random": _run_poisson_random,
    "Conditional": _run_poisson_conditional,
}


def _run_single_method_poisson(method_name, runner_fn, seed, lam, delta, initial_params):
    return method_name, runner_fn(
        seed=seed,
        lam=lam,
        delta=delta,
        initial_params=initial_params,
    )

def run_trial_poisson(
    trial_seed: int,
    lam: float,
    delta: np.ndarray,
    initial_params: list[str],
    method_names: list[str],
) -> dict[str, tuple[list[float], list[tuple]]]:
    """Run all methods for one Poisson-schedule trial."""
    result = {}
    with ProcessPoolExecutor(max_workers=len(method_names)) as pool:
        futures = {}
        for m_idx, method_name in enumerate(method_names):
            method_seed = trial_seed + m_idx * 100_000
            f = pool.submit(
                _run_single_method_poisson,
                method_name,
                _POISSON_RUNNERS[method_name],
                method_seed,
                lam,
                delta,
                initial_params,
            )
            futures[f] = method_name
        for f in as_completed(futures):
            method_name, outcome = f.result()
            result[method_name] = outcome
    return result