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
)
from evaluation.utils import run_condition, compute_regrets
from evaluation.benchmark import true_optimum_active
import pickle

N_TRIALS      = 100
N_EDIT_VALUES = [1, 2, 3, 4]
T_EDIT        = 15

METHODS_ADD: list[str]    = ["Oracle", "Ours", "Reset", "Point Embed", "Random", "Conditional"]
METHODS_REMOVE: list[str] = ["Oracle", "Ours", "Reset", "Point Embed", "Random", "Conditional"]
BASE_PARAMS: list[str]    = [f"x{i}" for c in COMPONENTS[:2] for i in c]


def _paths(edit_type: str) -> tuple[str, str]:
    return f"study_2/raw_{edit_type}.pkl", f"study_2/processed_{edit_type}.csv"


def condition_runner(edit_type: str):
    raw_path, _ = _paths(edit_type)
    method_names = METHODS_ADD if edit_type == "add" else METHODS_REMOVE

    condition_config = dict(
        N_TRIALS       = N_TRIALS,
        T_EDIT         = T_EDIT,
        METHODS_ADD    = METHODS_ADD,
        METHODS_REMOVE = METHODS_REMOVE,
        BASE_PARAMS    = BASE_PARAMS,
        EXTRA_PARAMS   = [f"x{i}" for c in COMPONENTS[2:] for i in c],
    )

    master_rng  = np.random.default_rng(42)
    trial_seeds = master_rng.integers(0, 100_000, size=N_TRIALS)
    deltas      = master_rng.uniform(-TRANSLATION_SCALE, TRANSLATION_SCALE, size=(N_TRIALS, D_TOTAL))

    # Load existing checkpoint if available
    if os.path.exists(raw_path):
        with open(raw_path, "rb") as f:
            results = pickle.load(f)
        print(f"Loaded checkpoint from {raw_path} ({len(results)}/{len(N_EDIT_VALUES)} conditions)")
    else:
        results = {}

    for n_edit in tqdm(N_EDIT_VALUES, desc=f"n_edit ({edit_type})"):
        if n_edit in results and set(method_names) <= set(results[n_edit]):
            tqdm.write(f"  Skipping n_edit={n_edit} (already completed)")
            continue
        condition_config["N_EDIT"] = n_edit
        extra         = [f"x{i}" for c in COMPONENTS[2:2 + n_edit] for i in c]
        params_before = BASE_PARAMS         if edit_type == "add" else BASE_PARAMS + extra
        params_after  = BASE_PARAMS + extra if edit_type == "add" else BASE_PARAMS

        results[n_edit] = run_condition(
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
        tqdm.write(f"  Checkpoint saved ({len(results)}/{len(N_EDIT_VALUES)} conditions)")

    print("\nAll trials complete.")
    print(f"Data saved to {raw_path}")


def evaluate(edit_type: str):
    raw_path, csv_path = _paths(edit_type)
    with open(raw_path, "rb") as f:
        results = pickle.load(f)

    methods = METHODS_ADD if edit_type == "add" else METHODS_REMOVE

    rows = []
    for n_edit in N_EDIT_VALUES:
        extra         = [f"x{i}" for c in COMPONENTS[2:2 + n_edit] for i in c]
        params_before = BASE_PARAMS         if edit_type == "add" else BASE_PARAMS + extra
        params_after  = BASE_PARAMS + extra if edit_type == "add" else BASE_PARAMS

        opt_before = true_optimum_active([c for c, comp in enumerate(COMPONENTS) if all(f"x{i}" in params_before for i in comp)])
        opt_after  = true_optimum_active([c for c, comp in enumerate(COMPONENTS) if all(f"x{i}" in params_after  for i in comp)])

        n_trials = len(results[n_edit]["Ours"]["outcomes"])
        for m in methods:
            cond = results[n_edit][m]
            reg  = compute_regrets(cond["outcomes"], T_EDIT, opt_before, opt_after)
            for trial_idx in range(n_trials):
                rows.append({
                    "edit_type":     edit_type,
                    "n_edit":        n_edit,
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
    os.makedirs("study_2", exist_ok=True)
    condition_runner(edit_type)
    evaluate(edit_type)


if __name__ == "__main__":
    main()
