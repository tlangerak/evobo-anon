"""
Statistical analysis for Study 1: Variable timing of design space edit.

Factors:
  - method  (levels: Oracle, Ours, Reset, Point Embed, Random, Conditional)
  - t_edit  (5 levels: 5, 10, 15, 20, 25)

Response:
  post_local  (post-edit regret relative to active-space optimum)

Design: two-way fully-crossed between-subjects (100 independent trials per cell).

Analysis plan:
  1. Assumption checks:
       - Shapiro-Wilk normality per cell (method × t_edit)
       - Levene's test for homogeneity of variance across each factor
  2. If ALL cells pass normality AND both Levene tests pass:
       → 2-way ANOVA (statsmodels, Type II SS)
       → Post-hoc: Tukey HSD on method
  3. Otherwise:
       → Kruskal-Wallis on each main effect
       → Post-hoc: pairwise Mann-Whitney U with Bonferroni correction

Outputs (written to study_1/):
  analysis_add.txt    — full printed results for add
  analysis_remove.txt — full printed results for remove
"""

import os
import sys
sys.path.insert(0, os.path.join(os.path.dirname(os.getcwd()), ""))

from itertools import combinations

import pandas as pd
import numpy as np
from scipy import stats
from statsmodels.stats.multicomp import pairwise_tukeyhsd
from statsmodels.formula.api import ols
from statsmodels.stats.anova import anova_lm


# ---------------------------------------------------------------------------
# Tee: write to stdout and file simultaneously
# ---------------------------------------------------------------------------
class _Tee:
    def __init__(self, path):
        self._file = open(path, "w")
        self._stdout = sys.stdout
    def write(self, msg):
        self._stdout.write(msg)
        self._file.write(msg)
    def flush(self):
        self._stdout.flush()
        self._file.flush()
    def close(self):
        self._file.close()

ALPHA = 0.05


def section(title: str) -> None:
    print("\n" + "=" * 72)
    print(f"  {title}")
    print("=" * 72)


def pairwise_mwu_bonferroni(data: pd.DataFrame, dv: str, between: str) -> pd.DataFrame:
    """Pairwise Mann-Whitney U tests with Bonferroni correction."""
    groups = {k: g[dv].values for k, g in data.groupby(between, observed=True)}
    keys   = sorted(groups.keys(), key=str)
    pairs  = list(combinations(keys, 2))
    rows   = []
    for a, b in pairs:
        U, p_unc = stats.mannwhitneyu(groups[a], groups[b], alternative="two-sided")
        rows.append({"A": a, "B": b, "U": U, "p-unc": p_unc})
    result       = pd.DataFrame(rows)
    result["p-corr"] = np.minimum(result["p-unc"] * len(pairs), 1.0)  # Bonferroni
    result["sig"]    = result["p-corr"] < ALPHA
    return result



def run_analysis(df: pd.DataFrame, edit_type: str, responses: dict) -> None:
    """Run the full analysis for one edit_type, writing to {out_prefix}_analysis.txt."""
    tee = _Tee(f"study_1/analysis_{edit_type}.txt")
    _prev = sys.stdout
    sys.stdout = tee

    section(f"STUDY 1  —  edit_type = {edit_type.upper()}")

    for resp, (label, method_subset) in responses.items():
        section(f"RESPONSE: {label}  ({resp})")
        sub = df[df["edit_type"] == edit_type][["method", "t_edit", resp]].dropna().copy()
        sub["method"] = sub["method"].astype("category")
        sub["t_edit"]  = sub["t_edit"].astype("category")
        if method_subset is not None:
            sub = sub[sub["method"].isin(method_subset)].copy()
        sub["method"] = sub["method"].cat.remove_unused_categories()

        # -------------------------------------------------------------------
        # 0. Descriptive statistics (method × t_edit)
        # -------------------------------------------------------------------
        print("\n--- Means (method × t_edit) ---")
        means = sub.groupby(["method", "t_edit"], observed=True)[resp].mean().unstack("t_edit")
        print(means.round(4).to_string())

        print("\n--- SDs (method × t_edit) ---")
        sds = sub.groupby(["method", "t_edit"], observed=True)[resp].std().unstack("t_edit")
        print(sds.round(4).to_string())

        # -------------------------------------------------------------------
        # 1. Normality: Shapiro-Wilk per cell
        # -------------------------------------------------------------------
        print("\n--- Shapiro-Wilk normality (per method × t_edit cell) ---")
        sw_rows = []
        for (method, t_edit), grp in sub.groupby(["method", "t_edit"], observed=True):
            W, p = stats.shapiro(grp[resp].values)
            sw_rows.append({"method": method, "t_edit": t_edit, "W": W, "p": p,
                            "normal": p > ALPHA})
        sw_df = pd.DataFrame(sw_rows)
        n_fail_norm = (~sw_df["normal"]).sum()
        print(sw_df.to_string(index=False))
        print(f"  → Cells failing normality (p ≤ {ALPHA}): {n_fail_norm}/{len(sw_df)}")
        normality_ok = n_fail_norm == 0

        # -------------------------------------------------------------------
        # 2. Homogeneity of variance: Levene's test
        # -------------------------------------------------------------------
        print("\n--- Levene's test for homogeneity of variance ---")
        groups_method = [g[resp].values for _, g in sub.groupby("method", observed=True)]
        W_m, p_m = stats.levene(*groups_method)
        groups_t = [g[resp].values for _, g in sub.groupby("t_edit", observed=True)]
        W_t, p_t = stats.levene(*groups_t)
        homo_ok = (p_m > ALPHA) and (p_t > ALPHA)
        print(f"  Levene (across methods):  W={W_m:.4f}, p={p_m:.4f}  "
              f"{'EQUAL variances' if p_m > ALPHA else 'UNEQUAL variances'}")
        print(f"  Levene (across t_edit):   W={W_t:.4f}, p={p_t:.4f}  "
              f"{'EQUAL variances' if p_t > ALPHA else 'UNEQUAL variances'}")

        # -------------------------------------------------------------------
        # 3. Branch: parametric or non-parametric
        # -------------------------------------------------------------------
        if normality_ok and homo_ok:
            print("\n  → Assumptions hold: using 2-way ANOVA + Tukey HSD")

            print("\n--- 2-way ANOVA (Type II SS) ---")
            model = ols(
                f"{resp} ~ C(method) + C(t_edit) + C(method):C(t_edit)", data=sub
            ).fit()
            print(anova_lm(model, typ=2).to_string())

            print("\n--- Post-hoc: Tukey HSD on method ---")
            tukey = pairwise_tukeyhsd(endog=sub[resp], groups=sub["method"], alpha=ALPHA)
            print(tukey.summary())

        else:
            print("\n  → Assumptions violated: using Kruskal-Wallis + Mann-Whitney U (Bonferroni)")

            print("\n--- Kruskal-Wallis (main effects) ---")
            H_m, p_kw_m = stats.kruskal(*groups_method)
            H_t, p_kw_t = stats.kruskal(*groups_t)
            print(f"  Method:  H={H_m:.4f}, p={p_kw_m:.4e}  "
                  f"{'*SIGNIFICANT*' if p_kw_m < ALPHA else 'not significant'}")
            print(f"  t_edit:  H={H_t:.4f}, p={p_kw_t:.4e}  "
                  f"{'*SIGNIFICANT*' if p_kw_t < ALPHA else 'not significant'}")

            print("\n--- Post-hoc: pairwise MWU (Bonferroni) – method within each t_edit ---")
            for t, grp in sub.groupby("t_edit", observed=True):
                print(f"\n  t_edit = {t}")
                print(pairwise_mwu_bonferroni(grp, resp, "method").to_string(index=False))

            print("\n--- Post-hoc: pairwise MWU (Bonferroni) – t_edit within each method ---")
            for method, grp in sub.groupby("method", observed=True):
                print(f"\n  method = {method}")
                print(pairwise_mwu_bonferroni(grp, resp, "t_edit").to_string(index=False))

    tee.close()
    sys.stdout = _prev
    print(f"Saved study_1/analysis_{edit_type}.txt")


# ---------------------------------------------------------------------------
# Load data and run for both edit types
# ---------------------------------------------------------------------------
df = pd.concat([
    pd.read_csv("study_1/processed_add.csv"),
    pd.read_csv("study_1/processed_remove.csv"),
], ignore_index=True)

# Keep only methods reported in the paper.
_PAPER_METHODS = {"Oracle", "Ours", "Reset", "Point Embed", "Random", "Conditional"}
df = df[df["method"].isin(_PAPER_METHODS)].copy()

RESPONSES = {
    "post_local": ("Post-Edit Local Regret", None),
}

for edit_type in ("add", "remove"):
    run_analysis(df, edit_type, RESPONSES)
