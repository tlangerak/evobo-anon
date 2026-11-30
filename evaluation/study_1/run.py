import sys, os
import torch; torch.set_num_threads(4)
sys.path.insert(0, os.path.join(os.path.dirname(os.getcwd()), ''))
import numpy as np
import click
import pandas as pd
from tqdm import tqdm
from evaluation.runners import (
    run_trial,
    BOUNDS, D_TOTAL, COMPONENTS, N_COMPONENTS, T, N_SOBOL, TRANSLATION_SCALE,
    run_marginal, run_point_embed,
)
from evaluation.utils import run_condition, compute_regrets
from evaluation.benchmark import true_optimum_active
import pickle

T_EDIT_VALUES = [5, 10, 15, 20, 25]
N_TRIALS = 100
N_EDIT = 2

METHODS_ADD: list[str]    = ["Oracle", "Ours", "Reset", "Point Embed", "Random", "Conditional"]
METHODS_REMOVE: list[str] = ["Oracle", "Ours", "Reset", "Point Embed", "Random", "Conditional"]
BASE_PARAMS: list[str]    = [f"x{i}" for c in COMPONENTS[:2] for i in c]


def _paths(edit_type: str) -> tuple[str, str]:
    return f"study_1/raw_{edit_type}.pkl", f"study_1/processed_{edit_type}.csv"


def condition_runner(edit_type: str):
    raw_path, _ = _paths(edit_type)
    extra        = [f"x{i}" for c in COMPONENTS[2:2 + N_EDIT] for i in c]
    params_before = BASE_PARAMS         if edit_type == "add" else BASE_PARAMS + extra
    params_after  = BASE_PARAMS + extra if edit_type == "add" else BASE_PARAMS
    method_names  = METHODS_ADD         if edit_type == "add" else METHODS_REMOVE

    condition_config = dict(
        N_EDIT   = N_EDIT,
        N_TRIALS = N_TRIALS,
        METHODS_ADD    = METHODS_ADD,
        METHODS_REMOVE = METHODS_REMOVE,
        BASE_PARAMS    = BASE_PARAMS,
        EXTRA_PARAMS   = [f"x{i}" for c in COMPONENTS[2 + N_EDIT:] for i in c],
    )

    master_rng  = np.random.default_rng(42)
    trial_seeds = master_rng.integers(0, 100_000, size=N_TRIALS)
    deltas      = master_rng.uniform(-TRANSLATION_SCALE, TRANSLATION_SCALE, size=(N_TRIALS, D_TOTAL))

    # Load existing checkpoint if available
    if os.path.exists(raw_path):
        with open(raw_path, "rb") as f:
            results = pickle.load(f)
        print(f"Loaded checkpoint from {raw_path} ({len(results)}/{len(T_EDIT_VALUES)} conditions)")
    else:
        results = {}

    for t_edit in tqdm(T_EDIT_VALUES, desc=f"t_edit ({edit_type})"):
        if t_edit in results and set(method_names) <= set(results[t_edit]):
            tqdm.write(f"  Skipping t_edit={t_edit} (already completed)")
            continue
        condition_config["T_EDIT"] = t_edit
        results[t_edit] = run_condition(
            trial_seeds, deltas, condition_config,
            method_names=method_names,
            run_trial_fn=lambda i: run_trial(
                int(trial_seeds[i]), condition_config["T_EDIT"], deltas[i],
                params_before, params_after, edit_type, method_names,
            ),
            result_keys=("outcomes", "rmse_before", "rmse_after", "rmse_end", "nlpd_after", "nlpd_end"),
        )
        # Checkpoint after each condition
        with open(raw_path, "wb") as f:
            pickle.dump(results, f, protocol=pickle.HIGHEST_PROTOCOL)
        tqdm.write(f"  Checkpoint saved ({len(results)}/{len(T_EDIT_VALUES)} conditions)")

    print("\nAll trials complete.")
    print(f"Data saved to {raw_path}")


def run_diagnostic(edit_type: str):
    """Surrogate slice diagnostic for Ours vs Point Embed at t_edit=10, trial 0."""
    DIAG_T_EDIT = 10
    DIAG_TRIAL  = 0
    extra         = [f"x{i}" for c in COMPONENTS[2:2 + N_EDIT] for i in c]
    params_before = BASE_PARAMS         if edit_type == "add" else BASE_PARAMS + extra
    params_after  = BASE_PARAMS + extra if edit_type == "add" else BASE_PARAMS

    master_rng  = np.random.default_rng(42)
    trial_seeds = master_rng.integers(0, 100_000, size=N_TRIALS)
    deltas      = master_rng.uniform(-TRANSLATION_SCALE, TRANSLATION_SCALE, size=(N_TRIALS, D_TOTAL))

    seed  = int(trial_seeds[DIAG_TRIAL])
    delta = deltas[DIAG_TRIAL]

    ours_result = run_marginal(
        seed=seed, t_edit=DIAG_T_EDIT, delta=delta,
        params_before=params_before, params_after=params_after,
        edit_type=edit_type, capture_diagnostic=True,
    )
    pe_result = run_point_embed(
        seed=seed, t_edit=DIAG_T_EDIT, delta=delta,
        params_before=params_before, params_after=params_after,
        edit_type=edit_type, capture_diagnostic=True,
    )

    from evaluation.runners import N_SOBOL_NEW
    diag = {
        "t_edit":      DIAG_T_EDIT,
        "trial":       DIAG_TRIAL,
        "delta":       delta,
        "new_params":  extra,
        "n_sobol_new": N_SOBOL_NEW,
        "Ours":        {"diagnostic": ours_result[6], "first_candidate": ours_result[7]},
        "Point Embed": {"diagnostic": pe_result[6],   "first_candidate": pe_result[7]},
    }
    diag_path = f"study_1/diagnostic_{edit_type}.pkl"
    with open(diag_path, "wb") as f:
        pickle.dump(diag, f, protocol=pickle.HIGHEST_PROTOCOL)
    print(f"Diagnostic saved to {diag_path}")


def evaluate(edit_type: str):
    raw_path, csv_path = _paths(edit_type)
    with open(raw_path, "rb") as f:
        results = pickle.load(f)

    extra         = [f"x{i}" for c in COMPONENTS[2:2 + N_EDIT] for i in c]
    params_before = BASE_PARAMS         if edit_type == "add" else BASE_PARAMS + extra
    params_after  = BASE_PARAMS + extra if edit_type == "add" else BASE_PARAMS
    methods       = METHODS_ADD         if edit_type == "add" else METHODS_REMOVE

    opt_before = true_optimum_active([c for c, comp in enumerate(COMPONENTS) if all(f"x{i}" in params_before for i in comp)])
    opt_after  = true_optimum_active([c for c, comp in enumerate(COMPONENTS) if all(f"x{i}" in params_after  for i in comp)])

    rows = []
    for t_edit in T_EDIT_VALUES:
        n_trials = len(results[t_edit]["Ours"]["outcomes"])
        for m in methods:
            cond = results[t_edit][m]
            reg  = compute_regrets(cond["outcomes"], t_edit, opt_before, opt_after)
            for trial_idx in range(n_trials):
                rows.append({
                    "edit_type":     edit_type,
                    "t_edit":        t_edit,
                    "trial":         trial_idx,
                    "method":        m,
                    "opt_before":    opt_before,
                    "opt_after":     opt_after,
                    "before_global": reg[trial_idx, 0],
                    "before_local":  reg[trial_idx, 1],
                    "post_global":   reg[trial_idx, 2],
                    "post_local":    reg[trial_idx, 3],
                    "cum_global":    reg[trial_idx, 4],
                    "rmse_before":   cond["rmse_before"][trial_idx],
                    "rmse_after":    cond["rmse_after"][trial_idx],
                    "rmse_end":      cond["rmse_end"][trial_idx],
                    "nlpd_after":    cond["nlpd_after"][trial_idx],
                    "nlpd_end":      cond["nlpd_end"][trial_idx],
                })

    pd.DataFrame(rows).to_csv(csv_path, index=False)
    print(f"Processed data saved to {csv_path}")


@click.command()
@click.argument("edit_type", type=click.Choice(["add", "remove"]))
def main(edit_type: str):
    os.makedirs("study_1", exist_ok=True)
    condition_runner(edit_type)
    evaluate(edit_type)
    run_diagnostic(edit_type)


if __name__ == "__main__":
    main()
