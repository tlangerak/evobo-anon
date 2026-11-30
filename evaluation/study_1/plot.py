"""Study 1 figures: local regret over iterations (Fig. 5) and diagnostic slices (Fig. 6)."""
import os
import sys
sys.path.insert(0, os.path.join(os.path.dirname(os.getcwd()), ''))

import matplotlib.pyplot as plt
import numpy as np
import pickle

from evaluation.plotting import Plotter, method_color, method_display, METHOD_ORDER
from evaluation.utils import compute_regret_local
from evaluation.benchmark import true_optimum_active
from evaluation.runners import COMPONENTS

FIGURES_DIR = "figures"
os.makedirs(FIGURES_DIR, exist_ok=True)

N_EDIT      = 2
BASE_PARAMS = [f"x{i}" for c in COMPONENTS[:2] for i in c]
extra_params = [f"x{i}" for c in COMPONENTS[2:2 + N_EDIT] for i in c]

opt_add_before = true_optimum_active([c for c, comp in enumerate(COMPONENTS) if all(f"x{i}" in BASE_PARAMS for i in comp)])
opt_add_after  = true_optimum_active([c for c, comp in enumerate(COMPONENTS) if all(f"x{i}" in (BASE_PARAMS + extra_params) for i in comp)])

p_double = Plotter(column="double")
p        = Plotter(column="single")
FIG_H    = 2.198

# ---------------------------------------------------------------------------
# Fig. 5: Local regret over iterations (addition only)
# ---------------------------------------------------------------------------
raw_path = "study_1/raw_add.pkl"
if not os.path.exists(raw_path):
    print(f"{raw_path} not found, skipping Fig. 5.")
else:
    with open(raw_path, "rb") as f:
        raw = pickle.load(f)

    import pandas as pd
    df = pd.read_csv("study_1/processed_add.csv")
    methods = [m for m in METHOD_ORDER if m in df["method"].unique()]

    t_edits_line = sorted(raw.keys())

    fig, axes = p_double.panels(len(t_edits_line), ncols=len(t_edits_line), aspect=1.1)
    ymin_all, ymax_all = np.inf, -np.inf
    for t_edit in t_edits_line:
        cond = raw[t_edit]
        for method in methods:
            regret = compute_regret_local(cond[method]["outcomes"], t_edit, opt_add_before, opt_add_after)
            mean, std = regret.mean(axis=0), regret.std(axis=0)
            ymin_all = min(ymin_all, (mean - std).min())
            ymax_all = max(ymax_all, (mean + std).max())
    for idx, t_edit in enumerate(t_edits_line):
        r, c = divmod(idx, axes.shape[1])
        ax   = axes[r, c]
        cond = raw[t_edit]
        for method in methods:
            regret = compute_regret_local(cond[method]["outcomes"], t_edit, opt_add_before, opt_add_after)
            mean   = regret.mean(axis=0)
            std    = regret.std(axis=0)
            iters  = np.arange(len(mean))
            col    = method_color(method)
            ax.plot(iters, mean, color=col, linewidth=1.2, label=method_display(method))
            ax.fill_between(iters, mean - std, mean + std, alpha=0.15, color=col)
        ax.axvline(t_edit - 0.5, color="#888888", linestyle="--", linewidth=0.8)
        ax.set_title(f"$t_{{\\mathrm{{edit}}}}={t_edit}$")
        ax.set_xlabel("Iteration")
        ax.set_ylim(ymin_all, ymax_all)
        if c == 0:
            ax.set_ylabel("Local Regret")
            p_double.lower_is_better(ax)
        p_double.apply(ax)
    p_double.add_shared_legend(fig, axes, ncol=len(methods))
    fig.tight_layout(rect=[0, 0.10, 1, 1])
    p_double.save(fig, f"{FIGURES_DIR}/figure5.pdf")
    plt.close(fig)
    print(f"Saved {FIGURES_DIR}/figure5.pdf")

# ---------------------------------------------------------------------------
# Fig. 6: Surrogate slice diagnostic (Ours vs Impute) — addition only
#         The paper shows the slice along x10.
# ---------------------------------------------------------------------------
diag_path = "study_1/diagnostic_add.pkl"
FIGURE6_PARAM = "x9"

if not os.path.exists(diag_path):
    print(f"Diagnostic file not found ({diag_path}), skipping Fig. 6.")
else:
    with open(diag_path, "rb") as f:
        diag = pickle.load(f)

    diag_methods = ["Ours", "Point Embed"]

    param = FIGURE6_PARAM
    slc_check = diag[diag_methods[0]]["diagnostic"]
    if param not in slc_check["mean"]:
        print(f"Parameter {param} not found in diagnostic data, skipping Fig. 6.")
    else:
        ymin, ymax = float("inf"), float("-inf")
        for method in diag_methods:
            slc = diag[method]["diagnostic"]
            m_ = slc["mean"][param]; s_ = slc["std"][param]; t_ = slc["true"][param]
            ymin = min(ymin, (m_ - 2*s_).min(), t_.min())
            ymax = max(ymax, (m_ + 2*s_).max(), t_.max())
        pad  = 0.05 * (ymax - ymin)
        ylim = (ymin - pad, ymax + pad)

        fig6, axes6 = p.panels(len(diag_methods), ncols=len(diag_methods), figsize=(p.width, FIG_H))
        for col, method in enumerate(diag_methods):
            ax         = axes6[0, col]
            slc        = diag[method]["diagnostic"]
            grid       = slc["grid"]
            true_      = slc["true"][param]
            mean_      = slc["mean"][param]
            std_       = slc["std"][param]
            c          = method_color(method)
            ax.plot(grid, true_, color="black", linewidth=1.0, linestyle="--", label="Ground truth")
            ax.plot(grid, mean_, color=c, linewidth=1.2, label="GP mean")
            ax.fill_between(grid, np.maximum(mean_ - 2*std_, 0), mean_ + 2*std_,
                            alpha=0.2, color=c, label="±2σ")
            ax.set_xlabel(param)
            ax.set_ylabel("F")
            ax.set_ylim(ylim)
            ax.set_title(method_display(method))
            p.apply(ax)
        p.add_shared_legend(fig6, axes6, ncol=4)
        fig6.tight_layout(rect=[0, 0.08, 1, 1])
        p.fix_width(fig6)
        p.save(fig6, f"{FIGURES_DIR}/figure6.pdf")
        plt.close(fig6)
        print(f"Saved {FIGURES_DIR}/figure6.pdf")
