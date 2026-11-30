"""
Combined figure: Study 2 (add, remove) + Study 3 side by side.
Three square panels in one row with study-level suptitles.
"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.getcwd()), ''))

import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

from evaluation.plotting import (
    Plotter, method_color, method_display, METHOD_ORDER,
    add_sig_bars, parse_sig, half_violin,
)

os.makedirs("study_2/figures", exist_ok=True)
os.makedirs("study_3/figures", exist_ok=True)

p = Plotter(column="single")

# -----------------------------------------------------------------------
# Load data
# -----------------------------------------------------------------------
df2_add = pd.read_csv("study_2/processed_add.csv")
df2_rem = pd.read_csv("study_2/processed_remove.csv")
df3     = pd.read_csv("study_3/processed.csv")

all_methods = [m for m in METHOD_ORDER if m in
               set(df2_add["method"].unique()) | set(df2_rem["method"].unique()) | set(df3["method"].unique())]
n_m  = len(all_methods)
_bw  = 0.12
offs = (np.arange(n_m) - (n_m - 1) / 2) * _bw

# -----------------------------------------------------------------------
# Shared y limits
# -----------------------------------------------------------------------
_ymin, _ymax = np.inf, -np.inf
for df_e, cond_col in [(df2_add, "n_edit"), (df2_rem, "n_edit")]:
    for c in df_e[cond_col].unique():
        for method in all_methods:
            v = df_e[(df_e["method"] == method) & (df_e[cond_col] == c)]["post_local"]
            if len(v) > 0:
                _ymin = min(_ymin, v.mean() - 1.96 * v.sem())
                _ymax = max(_ymax, v.mean() + 1.96 * v.sem())
for lam in df3["lam"].unique():
    for method in all_methods:
        v = df3[(df3["method"] == method) & (df3["lam"] == lam)]["phase_local"]
        if len(v) > 0:
            _ymin = min(_ymin, v.mean() - 1.96 * v.sem())
            _ymax = max(_ymax, v.mean() + 1.96 * v.sem())
_pad  = 0.08 * (_ymax - _ymin)
_ymin = max(0, _ymin - _pad)
_ymax = _ymax + _pad

# -----------------------------------------------------------------------
# Helper: draw one bar panel
# -----------------------------------------------------------------------
def _bar_panel(ax, df_e, cond_col, cond_vals, xlabel):
    x = np.arange(len(cond_vals))
    resp = "phase_local" if cond_col == "lam" else "post_local"
    for i, method in enumerate(all_methods):
        if method not in df_e["method"].unique():
            continue
        means = [df_e[(df_e["method"] == method) & (df_e[cond_col] == c)][resp].mean() for c in cond_vals]
        sems  = [1.96 * df_e[(df_e["method"] == method) & (df_e[cond_col] == c)][resp].sem() for c in cond_vals]
        ax.bar(x + offs[i], means, _bw, label=method_display(method),
               color=method_color(method), yerr=sems, capsize=2, linewidth=0,
               error_kw=dict(lw=0.10, capthick=0.10))
    ax.set_ylim(_ymin, _ymax)
    ax.set_xticks(x)
    ax.set_xticklabels(cond_vals)
    ax.set_xlabel(xlabel)
    ax.set_box_aspect(1)
    p.apply(ax)

def _violin_panel(ax, df_e, cond_col, cond_vals, xlabel):
    x = np.arange(len(cond_vals))
    resp = "phase_local" if cond_col == "lam" else "post_local"
    _vw = 0.12
    _v_offs = (np.arange(n_m) - (n_m - 1) / 2) * _vw
    for i, method in enumerate(all_methods):
        if method not in df_e["method"].unique():
            continue
        for ci, c in enumerate(cond_vals):
            vals = df_e[(df_e["method"] == method) & (df_e[cond_col] == c)][resp].dropna().values
            half_violin(ax, vals, x[ci] + _v_offs[i], method_color(method),
                        width=_vw * 0.45,
                        label=method_display(method) if ci == 0 else None)
    ax.set_xticks(x)
    ax.set_xticklabels(cond_vals)
    ax.set_xlabel(xlabel)
    ax.set_box_aspect(1)
    p.apply(ax)

# -----------------------------------------------------------------------
# Data for each panel
# -----------------------------------------------------------------------
n_edits   = sorted(df2_add["n_edit"].unique())
n_edits_r = sorted(df2_rem["n_edit"].unique())
lams      = sorted(df3["lam"].unique())

panels = [
    (df2_add, "n_edit", n_edits,   "$n_{\\mathrm{edit}}$", "Add"),
    (df2_rem, "n_edit", n_edits_r, "$n_{\\mathrm{edit}}$", "Remove"),
    (df3,     "lam",    lams,      "$\\lambda$",            "Poisson"),
]

# -----------------------------------------------------------------------
# Bar chart
# -----------------------------------------------------------------------
FIG_H = 2.198
FIG_W = p.width * 3 / 2   # 3 panels at the same per-panel width as Study 2's 2 panels
fig, axes = p.panels(3, ncols=3, figsize=(FIG_W, FIG_H))

_subtitles = ["Add", "Remove", "Frequency"]
for col, (df_e, cond_col, cond_vals, xlabel, _) in enumerate(panels):
    ax = axes[0, col]
    _bar_panel(ax, df_e, cond_col, cond_vals, xlabel)
    ax.set_title(_subtitles[col])
    if col == 0:
        ax.set_ylabel("Local Regret")
        p.lower_is_better(ax)

p.add_shared_legend(fig, axes, ncol=n_m, bottom=0.0)
fig.tight_layout(rect=[0, 0.10, 1, 0.92])

# Bracket-style study labels: centred over their panels, above the subtitles
ax0_pos = axes[0, 0].get_position()
ax1_pos = axes[0, 1].get_position()
ax2_pos = axes[0, 2].get_position()
s2_centre = (ax0_pos.x0 + ax1_pos.x1) / 2
s3_centre = (ax2_pos.x0 + ax2_pos.x1) / 2
_y_label = 0.96
fig.text(s2_centre, _y_label, r"$\bf{Study\ 2}$", ha="center", va="top",
         fontsize=7.5, transform=fig.transFigure)
fig.text(s3_centre, _y_label, r"$\bf{Study\ 3}$", ha="center", va="top",
         fontsize=7.5, transform=fig.transFigure)

os.makedirs("figures", exist_ok=True)
p.save(fig, "figures/figure7.pdf")
plt.close(fig)

print("Saved figures/figure7.pdf")
