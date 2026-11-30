"""
Study 3: Poisson-scheduled edits with phase-averaged local regret.

- METHODS = ["Ours", "Reset", "Point Embed", "Conditional"]
- N_TRIALS = 100
- Metric: phase_local (phase-averaged local regret, see compute_phase_local)
- Thread pinning via initializer
- Output: raw.pkl, processed.csv
"""
import sys, os

# Thread pinning — before torch import
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import torch; torch.set_num_threads(1)
sys.path.insert(0, os.path.join(os.path.dirname(os.getcwd()), ''))

import json
import time
import numpy as np
from tqdm import tqdm
from concurrent.futures import ProcessPoolExecutor, as_completed

from evaluation.runners import (
    _POISSON_RUNNERS,
    BOUNDS, D_TOTAL, COMPONENTS, N_COMPONENTS, T, N_SOBOL, TRANSLATION_SCALE,
)
from evaluation.benchmark import true_optimum_active
from evaluation.utils import compute_regret_cumulative
import pickle
import pandas as pd
import yaml


LAM_VALUES:     list[float] = [0.05, 0.1, 0.15, 0.2, 0.25]
N_TRIALS:       int         = 100
METHODS:        list[str]   = ["Ours", "Reset", "Point Embed", "Conditional"]
INITIAL_PARAMS: list[str]   = [f"x{i}" for i in COMPONENTS[0] + COMPONENTS[1]]

RAW_PATH       = "study_3/raw.pkl"
PROCESSED_PATH = "study_3/processed.csv"
METADATA_PATH  = "study_3/metadata.json"


# ---------------------------------------------------------------------------
# Process-pool initializer: pin threads in every worker
# ---------------------------------------------------------------------------
def _worker_init():
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    torch.set_num_threads(1)


# ---------------------------------------------------------------------------
# Phase-averaged local regret
# ---------------------------------------------------------------------------
def compute_phase_local(
    outcomes: list[float],
    edit_log: list[tuple],
    initial_params: list[str],
) -> float:
    """
    Phase-averaged local regret.

    A phase is a maximal stretch of consecutive iterations with the same
    active component set.  For each phase p:
        r_p = max(opt_p - best_p, 1e-6)
    phase_local = sum(len_p * r_p) / sum(len_p)
    """
    T = len(outcomes)
    if T == 0:
        return float("nan")

    # Build per-iteration active set via edit log
    # edit_log entries: (t, action, param) — edits happen at the START of iteration t
    active = set(initial_params)
    edits_at = {}  # t -> list of (action, param)
    for t, action, param in edit_log:
        edits_at.setdefault(t, []).append((action, param))

    # Walk through iterations, track phases
    phases = []  # list of (start, end, active_comp_indices)
    current_active = set(initial_params)
    phase_start = 0

    def _comp_indices(active_set):
        return tuple(sorted(
            c for c, comp in enumerate(COMPONENTS)
            if all(f"x{i}" in active_set for i in comp)
        ))

    current_comps = _comp_indices(current_active)

    for t in range(T):
        # Apply edits at the start of this iteration
        if t in edits_at:
            for action, param in edits_at[t]:
                if action == "add":
                    current_active.add(param)
                else:
                    current_active.discard(param)
            new_comps = _comp_indices(current_active)
            if new_comps != current_comps:
                # Close the current phase (if it has iterations)
                if t > phase_start:
                    phases.append((phase_start, t, current_comps))
                phase_start = t
                current_comps = new_comps

    # Close the last phase
    if T > phase_start:
        phases.append((phase_start, T, current_comps))

    # Compute weighted regret
    total_len = 0
    total_weighted = 0.0
    for start, end, comp_indices in phases:
        length = end - start
        if length == 0:
            continue
        opt_p = true_optimum_active(list(comp_indices))
        best_p = max(outcomes[start:end])
        r_p = max(opt_p - best_p, 1e-6)
        total_len += length
        total_weighted += length * r_p

    if total_len == 0:
        return float("nan")
    return total_weighted / total_len


# ---------------------------------------------------------------------------
# Runner (top-level for pickling)
# ---------------------------------------------------------------------------
def _run_lam_method(lam, method, trial_seeds, deltas, initial_params):
    """Run all trials for one (lam, method) pair."""
    _worker_init()
    runner = _POISSON_RUNNERS[method]
    outcomes_all, edit_log_all = [], []
    method_idx = list(_POISSON_RUNNERS.keys()).index(method)
    desc = f"λ={lam} {method}"
    for seed, delta in tqdm(zip(trial_seeds, deltas), total=len(trial_seeds),
                            desc=desc, position=method_idx, leave=True):
        method_seed = int(seed) + method_idx * 100_000
        outcomes, edit_log = runner(seed=method_seed, lam=lam, delta=delta,
                                    initial_params=initial_params)
        outcomes_all.append(outcomes)
        edit_log_all.append(edit_log)
    return lam, method, outcomes_all, edit_log_all


# ---------------------------------------------------------------------------
# Metadata
# ---------------------------------------------------------------------------
def write_metadata():
    import scipy
    with open(os.path.join(os.path.dirname(__file__), "..", "..", "config", "hyperparameters.yaml")) as f:
        hyperparams = yaml.safe_load(f)

    meta = {
        "commit": os.popen("git rev-parse HEAD 2>/dev/null").read().strip() or "unknown",
        "python": sys.version,
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "torch": torch.__version__,
        "threads": {
            "torch_num_threads": 1,
            "OMP_NUM_THREADS": "1",
            "MKL_NUM_THREADS": "1",
        },
        "N_TRIALS": N_TRIALS,
        "T": T,
        "LAM_VALUES": LAM_VALUES,
        "METHODS": METHODS,
        "INITIAL_PARAMS": INITIAL_PARAMS,
        "hyperparameters": hyperparams,
    }
    with open(METADATA_PATH, "w") as f:
        json.dump(meta, f, indent=2)
    print(f"Metadata written to {METADATA_PATH}")


# ---------------------------------------------------------------------------
# Run
# ---------------------------------------------------------------------------
def run(n_trials=None, smoke=False):
    if n_trials is None:
        n_trials = N_TRIALS

    master_rng  = np.random.default_rng(42)
    # Always generate seeds/deltas for the full N_TRIALS so the RNG state
    # is consistent regardless of whether we run a subset.
    trial_seeds = master_rng.integers(0, 100_000, size=N_TRIALS)
    deltas      = master_rng.uniform(-TRANSLATION_SCALE, TRANSLATION_SCALE,
                                     size=(N_TRIALS, D_TOTAL))
    # Subset for smoke test
    trial_seeds = trial_seeds[:n_trials]
    deltas      = deltas[:n_trials]

    raw_path = RAW_PATH if not smoke else None
    results = {lam: {m: {"outcomes": [], "edit_log": []} for m in METHODS}
               for lam in LAM_VALUES}

    # Load checkpoint
    if raw_path and os.path.exists(raw_path):
        with open(raw_path, 'rb') as f:
            results = pickle.load(f)
        # Ensure all current methods have entries (handles adding a method after a prior run)
        for lam in LAM_VALUES:
            if lam not in results:
                results[lam] = {}
            for m in METHODS:
                if m not in results[lam]:
                    results[lam][m] = {"outcomes": [], "edit_log": []}
        done = sum(1 for lam in LAM_VALUES for m in METHODS
                   if lam in results and m in results[lam] and
                   len(results.get(lam, {}).get(m, {}).get("outcomes", [])) >= n_trials)
        total = len(LAM_VALUES) * len(METHODS)
        print(f"Loaded checkpoint ({done}/{total} complete)")

    todo = [
        (lam, method) for lam in LAM_VALUES for method in METHODS
        if len(results.get(lam, {}).get(method, {}).get("outcomes", [])) < n_trials
    ]

    if todo:
        print(f"Running {len(todo)} (lam, method) pairs, {n_trials} trials each...")
        n_workers = min(len(todo), 15)
        with ProcessPoolExecutor(max_workers=n_workers, initializer=_worker_init) as pool:
            futures = {
                pool.submit(_run_lam_method, lam, method, trial_seeds, deltas, INITIAL_PARAMS): (lam, method)
                for lam, method in todo
            }
            for f in as_completed(futures):
                lam, method, outcomes_all, edit_log_all = f.result()
                results[lam][method]["outcomes"]  = outcomes_all
                results[lam][method]["edit_log"]  = edit_log_all
                if raw_path:
                    with open(raw_path, 'wb') as fh:
                        pickle.dump(results, fh, protocol=pickle.HIGHEST_PROTOCOL)
                    tqdm.write(f"  Checkpoint: λ={lam} {method} done")

    print(f"\nAll trials complete.")
    if raw_path:
        print(f"Data saved to {raw_path}")
    return results


# ---------------------------------------------------------------------------
# Evaluate
# ---------------------------------------------------------------------------
def evaluate(results=None):
    if results is None:
        with open(RAW_PATH, 'rb') as f:
            results = pickle.load(f)

    rows = []
    for lam in LAM_VALUES:
        n_trials = len(results[lam]["Ours"]["outcomes"])
        for trial_idx in range(n_trials):
            for m in METHODS:
                outcomes = results[lam][m]["outcomes"][trial_idx]
                edit_log = results[lam][m]["edit_log"][trial_idx]
                pl = compute_phase_local(outcomes, edit_log, INITIAL_PARAMS)

                # Also compute cum_active for reference
                active = set(INITIAL_PARAMS)
                for _, action, param in edit_log:
                    if action == "add":
                        active.add(param)
                    else:
                        active.discard(param)
                comp_idx = [c for c, comp in enumerate(COMPONENTS)
                            if all(f"x{i}" in active for i in comp)]
                opt_final = true_optimum_active(comp_idx)

                rows.append({
                    "lam":          lam,
                    "trial":        trial_idx,
                    "method":       m,
                    "n_edits":      len(edit_log),
                    "opt_final":    opt_final,
                    "phase_local":  pl,
                    "cum_active":   max(opt_final - max(outcomes), 1e-6),
                })

    df = pd.DataFrame(rows)
    df.to_csv(PROCESSED_PATH, index=False)
    print(f"Processed data saved to {PROCESSED_PATH}")
    return df


# ---------------------------------------------------------------------------
# Hand-check: print one run's phases in detail
# ---------------------------------------------------------------------------
def hand_check(results, lam=0.1, method="Ours", trial_idx=0):
    """Print the phases, active sets, opt, best, r_p for one run."""
    outcomes = results[lam][method]["outcomes"][trial_idx]
    edit_log = results[lam][method]["edit_log"][trial_idx]

    print(f"\n{'='*60}")
    print(f"Hand check: λ={lam}, {method}, trial {trial_idx}")
    print(f"{'='*60}")
    print(f"Edit log ({len(edit_log)} edits): {edit_log}")
    print()

    # Reconstruct phases manually
    active = set(INITIAL_PARAMS)
    edits_at = {}
    for t, action, param in edit_log:
        edits_at.setdefault(t, []).append((action, param))

    def _comp_indices(a):
        return tuple(sorted(c for c, comp in enumerate(COMPONENTS)
                            if all(f"x{i}" in a for i in comp)))

    current_comps = _comp_indices(active)
    phase_start = 0
    phases = []

    for t in range(len(outcomes)):
        if t in edits_at:
            for action, param in edits_at[t]:
                if action == "add":
                    active.add(param)
                else:
                    active.discard(param)
            new_comps = _comp_indices(active)
            if new_comps != current_comps:
                if t > phase_start:
                    phases.append((phase_start, t, current_comps))
                phase_start = t
                current_comps = new_comps

    if len(outcomes) > phase_start:
        phases.append((phase_start, len(outcomes), current_comps))

    total_len = 0
    total_weighted = 0.0
    for i, (start, end, comp_idx) in enumerate(phases):
        length = end - start
        opt_p = true_optimum_active(list(comp_idx))
        window = outcomes[start:end]
        best_p = max(window)
        r_p = max(opt_p - best_p, 1e-6)
        total_len += length
        total_weighted += length * r_p
        print(f"  Phase {i}: iters [{start},{end}), len={length}, "
              f"comps={list(comp_idx)}, opt={opt_p:.2f}, "
              f"best={best_p:.4f}, r_p={r_p:.4f}")

    manual_pl = total_weighted / total_len if total_len > 0 else float("nan")
    fn_pl = compute_phase_local(outcomes, edit_log, INITIAL_PARAMS)
    print(f"\n  Manual phase_local = {manual_pl:.6f}")
    print(f"  Function phase_local = {fn_pl:.6f}")
    print(f"  Match: {abs(manual_pl - fn_pl) < 1e-10}")
    print()


# ---------------------------------------------------------------------------
# Reproducibility check
# ---------------------------------------------------------------------------
def reproducibility_check(full_results):
    """Rerun trials 0 and 1 at λ=0.25 and compare bit-for-bit."""
    print("=" * 60)
    print("Reproducibility check: λ=0.25, trials 0-1, all methods")
    print("=" * 60)

    master_rng  = np.random.default_rng(42)
    trial_seeds = master_rng.integers(0, 100_000, size=N_TRIALS)
    deltas      = master_rng.uniform(-TRANSLATION_SCALE, TRANSLATION_SCALE,
                                     size=(N_TRIALS, D_TOTAL))
    # Only trials 0 and 1
    sub_seeds  = trial_seeds[:2]
    sub_deltas = deltas[:2]

    max_diff = 0.0
    for method in METHODS:
        method_idx = list(_POISSON_RUNNERS.keys()).index(method)
        runner = _POISSON_RUNNERS[method]
        for t_idx in range(2):
            _worker_init()
            method_seed = int(sub_seeds[t_idx]) + method_idx * 100_000
            outcomes, edit_log = runner(
                seed=method_seed, lam=0.25, delta=sub_deltas[t_idx],
                initial_params=INITIAL_PARAMS)
            stored = full_results[0.25][method]["outcomes"][t_idx]
            diff = max(abs(a - b) for a, b in zip(outcomes, stored))
            max_diff = max(max_diff, diff)
            match = diff < 1e-15
            if not match:
                print(f"  {method} trial {t_idx}: MISMATCH max_diff={diff:.2e}")
            else:
                print(f"  {method} trial {t_idx}: match ✓")

    print(f"\n  Maximum absolute difference: {max_diff:.2e}")
    return max_diff


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true", help="Smoke test only (1 trial per λ)")
    parser.add_argument("--full", action="store_true", help="Full run (100 trials per λ)")
    parser.add_argument("--evaluate", action="store_true", help="Evaluate existing raw.pkl")
    parser.add_argument("--repro", action="store_true", help="Reproducibility check")
    args = parser.parse_args()

    write_metadata()

    if args.smoke or (not args.full and not args.evaluate and not args.repro):
        print("\n--- Smoke test (1 trial per λ) ---")
        t0 = time.time()
        smoke_results = run(n_trials=1, smoke=True)
        smoke_time = time.time() - t0
        n_runs = len(LAM_VALUES) * len(METHODS)
        per_run = smoke_time / n_runs
        projected = per_run * len(LAM_VALUES) * len(METHODS) * N_TRIALS
        print(f"Smoke test: {smoke_time:.0f}s total, {per_run:.1f}s/run")
        print(f"Projected full run: {projected:.0f}s = {projected/60:.0f}min = {projected/3600:.1f}h")
        hand_check(smoke_results, lam=0.1, method="Ours", trial_idx=0)

    if args.full:
        print("\n--- Full run ---")
        t0 = time.time()
        full_results = run()
        full_time = time.time() - t0
        print(f"Full run: {full_time:.0f}s ({full_time/60:.1f}min)")
        evaluate(full_results)

    if args.evaluate:
        evaluate()

    if args.repro:
        with open(RAW_PATH, 'rb') as f:
            full_results = pickle.load(f)
        reproducibility_check(full_results)


if __name__ == "__main__":
    main()
