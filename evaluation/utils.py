import numpy as np
from tqdm import tqdm

from evaluation.runners import (
    run_trial, run_trial_poisson,
    COMPONENTS, TRUE_OPTIMUM
)

def run_condition(
    trial_seeds: np.ndarray,
    deltas: np.ndarray,
    condition_config: dict,
    method_names: list[str],
    run_trial_fn: callable,
    result_keys: tuple[str, ...] = ("outcomes", "rmse"),
    desc: str = "",
) -> dict[str, dict]:
    """Run all trials for one condition sequentially."""
    condition_results = {m: {k: [] for k in result_keys} for m in method_names}

    for trial_idx in tqdm(range(condition_config["N_TRIALS"]), desc=desc, leave=False):
        trial_result = run_trial_fn(trial_idx)
        for method_name, values in trial_result.items():
            for k, v in zip(result_keys, values):
                condition_results[method_name][k].append(v)
    return condition_results

def _regret_final(outcomes: list[float], start: int, end: int, target: float) -> float:
    """Best-so-far regret at the last iteration of window [start, end)."""
    window = outcomes[start:end]
    if not window:
        return float("nan")
    return max(target - max(window), 1e-6)


def compute_regrets(
    outcomes_list: list[list[float]],
    t_edit: int,
    opt_before: float,
    opt_after: float,
) -> np.ndarray:
    """
    Returns (n_trials, 5) array with columns:
      0  before_global  TRUE_OPTIMUM - best over [0, t_edit)
      1  before_local   opt_before   - best over [0, t_edit)
      2  post_global    TRUE_OPTIMUM - best over [t_edit, T)
      3  post_local     opt_after    - best over [t_edit, T)
      4  cum_global     TRUE_OPTIMUM - best over [0, T)
    All are final values (last iteration of the respective window).
    """
    T = len(outcomes_list[0])
    arr = np.empty((len(outcomes_list), 5))
    for i, outcomes in enumerate(outcomes_list):
        arr[i, 0] = _regret_final(outcomes, 0,      t_edit, TRUE_OPTIMUM)
        arr[i, 1] = _regret_final(outcomes, 0,      t_edit, opt_before)
        arr[i, 2] = _regret_final(outcomes, t_edit, T,      TRUE_OPTIMUM)
        arr[i, 3] = _regret_final(outcomes, t_edit, T,      opt_after)
        arr[i, 4] = _regret_final(outcomes, 0,      T,      TRUE_OPTIMUM)
    return arr


def compute_regret_cumulative(outcomes_list: list[list[float]], target: float | None = None) -> np.ndarray:
    """(n_trials, T) cumulative best-so-far regret over all iterations."""
    if target is None:
        target = TRUE_OPTIMUM
    arr = []
    for outcomes in outcomes_list:
        best = np.maximum.accumulate(outcomes)
        arr.append(np.maximum(target - best, 1e-6))
    return np.array(arr)


def compute_regret_local(
    outcomes_list: list[list[float]],
    t_edit: int,
    opt_before: float,
    opt_after: float,
) -> np.ndarray:
    """
    (n_trials, T) local regret with incumbent reset at t_edit.
    Pre-edit  [0, t_edit): best-so-far vs opt_before, accumulator starts fresh.
    Post-edit [t_edit, T): best-so-far vs opt_after,  accumulator resets at t_edit.
    """
    arr = []
    for outcomes in outcomes_list:
        pre  = np.maximum.accumulate(outcomes[:t_edit])
        post = np.maximum.accumulate(outcomes[t_edit:])
        reg_pre  = np.maximum(opt_before - pre,  1e-6)
        reg_post = np.maximum(opt_after  - post, 1e-6)
        arr.append(np.concatenate([reg_pre, reg_post]))
    return np.array(arr)


def compute_regret_post_edit(outcomes_list: list[list[float]], t_edit: int, target: float | None = None) -> np.ndarray:
    """(n_trials, T - t_edit) post-edit regret. Incumbent reset at t_edit."""
    if target is None:
        target = TRUE_OPTIMUM
    arr = []
    for outcomes in outcomes_list:
        post = outcomes[t_edit:]
        best = np.maximum.accumulate(post)
        arr.append(np.maximum(target - best, 1e-6))
    return np.array(arr)


def median_iqr(arr: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    return np.median(arr, axis=0), np.percentile(arr, 25, axis=0), np.percentile(arr, 75, axis=0)