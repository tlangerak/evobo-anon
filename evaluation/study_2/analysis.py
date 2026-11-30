"""
Statistical analysis for Study 2: Variable number of design space edits.

Factors:
  - method  (levels: Oracle, Ours, Reset, Point Embed, Random, Conditional)
  - n_edit  (levels: 1, 2, 3, 4)

Response:
  post_local  (post-edit regret relative to active-space optimum)

Design: two-way fully-crossed between-subjects (50 independent trials per cell).

Analysis plan:
  1. Assumption checks per response:
       - Shapiro-Wilk normality per cell (method × n_edit)
       - Levene's test for homogeneity of variance across each factor
  2. If ALL cells pass normality AND both Levene tests pass:
       → 2-way ANOVA (statsmodels, Type II SS)
       → Post-hoc: Tukey HSD on method
  3. Otherwise:
       → Kruskal-Wallis on each main effect
       → Post-hoc: pairwise Mann-Whitney U with Bonferroni correction

Outputs (written to study_2/):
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
    result           = pd.DataFrame(rows)
    result["p-corr"] = np.minimum(result["p-unc"] * len(pairs), 1.0)
    result["sig"]    = result["p-corr"] < ALPHA
    return result


def run_analysis(df: pd.DataFrame, edit_type: str, responses: dict) -> None:
    """Run the full analysis for one edit_type, writing to study_2/analysis_{edit_type}.txt."""
    tee = _Tee(f"study_2/analysis_{edit_type}.txt")
    _prev = sys.stdout
    sys.stdout = tee

    section(f"STUDY 2  —  edit_type = {edit_type.upper()}")

    for resp, (label, method_subset) in responses.items():
        section(f"RESPONSE: {label}  ({resp})")
        sub = df[df["edit_type"] == edit_type][["method", "n_edit", resp]].dropna().copy()
        sub["method"] = sub["method"].astype("category")
        sub["n_edit"]  = sub["n_edit"].astype("category")
        if method_subset is not None:
            sub = sub[sub["method"].isin(method_subset)].copy()
        sub["method"] = sub["method"].cat.remove_unused_categories()

        # -------------------------------------------------------------------
        # 0. Descriptive statistics (method × n_edit)
        # -------------------------------------------------------------------
        print("\n--- Means (method × n_edit) ---")
        means = sub.groupby(["method", "n_edit"], observed=True)[resp].mean().unstack("n_edit")
        print(means.round(4).to_string())

        print("\n--- SDs (method × n_edit) ---")
        sds = sub.groupby(["method", "n_edit"], observed=True)[resp].std().unstack("n_edit")
        print(sds.round(4).to_string())

        # -------------------------------------------------------------------
        # 1. Normality: Shapiro-Wilk per cell
        # -------------------------------------------------------------------
        print("\n--- Shapiro-Wilk normality (per method × n_edit cell) ---")
        sw_rows = []
        for (method, n_edit), grp in sub.groupby(["method", "n_edit"], observed=True):
            W, p = stats.shapiro(grp[resp].values)
            sw_rows.append({"method": method, "n_edit": n_edit, "W": W, "p": p,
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
        groups_n = [g[resp].values for _, g in sub.groupby("n_edit", observed=True)]
        W_n, p_n = stats.levene(*groups_n)
        homo_ok = (p_m > ALPHA) and (p_n > ALPHA)
        print(f"  Levene (across methods):  W={W_m:.4f}, p={p_m:.4f}  "
              f"{'EQUAL variances' if p_m > ALPHA else 'UNEQUAL variances'}")
        print(f"  Levene (across n_edit):   W={W_n:.4f}, p={p_n:.4f}  "
              f"{'EQUAL variances' if p_n > ALPHA else 'UNEQUAL variances'}")

        # -------------------------------------------------------------------
        # 3. Branch: parametric or non-parametric
        # -------------------------------------------------------------------
        if normality_ok and homo_ok:
            print("\n  → Assumptions hold: using 2-way ANOVA + Tukey HSD")

            print("\n--- 2-way ANOVA (Type II SS) ---")
            model = ols(
                f"{resp} ~ C(method) + C(n_edit) + C(method):C(n_edit)", data=sub
            ).fit()
            print(anova_lm(model, typ=2).to_string())

            print("\n--- Post-hoc: Tukey HSD on method ---")
            tukey = pairwise_tukeyhsd(endog=sub[resp], groups=sub["method"], alpha=ALPHA)
            print(tukey.summary())

        else:
            print("\n  → Assumptions violated: using Kruskal-Wallis + Mann-Whitney U (Bonferroni)")

            print("\n--- Kruskal-Wallis (main effects) ---")
            H_m, p_kw_m = stats.kruskal(*groups_method)
            H_n, p_kw_n = stats.kruskal(*groups_n)
            print(f"  Method:  H={H_m:.4f}, p={p_kw_m:.4e}  "
                  f"{'*SIGNIFICANT*' if p_kw_m < ALPHA else 'not significant'}")
            print(f"  n_edit:  H={H_n:.4f}, p={p_kw_n:.4e}  "
                  f"{'*SIGNIFICANT*' if p_kw_n < ALPHA else 'not significant'}")

            print("\n--- Post-hoc: pairwise MWU (Bonferroni) – method within each n_edit ---")
            for n, grp in sub.groupby("n_edit", observed=True):
                print(f"\n  n_edit = {n}")
                print(pairwise_mwu_bonferroni(grp, resp, "method").to_string(index=False))

            print("\n--- Post-hoc: pairwise MWU (Bonferroni) – n_edit within each method ---")
            for method, grp in sub.groupby("method", observed=True):
                print(f"\n  method = {method}")
                print(pairwise_mwu_bonferroni(grp, resp, "n_edit").to_string(index=False))

    tee.close()
    sys.stdout = _prev
    print(f"Saved study_2/analysis_{edit_type}.txt")


# ---------------------------------------------------------------------------
# Load data and run for both edit types
# ---------------------------------------------------------------------------
df = pd.concat([
    pd.read_csv("study_2/processed_add.csv"),
    pd.read_csv("study_2/processed_remove.csv"),
], ignore_index=True)

# Keep only methods reported in the paper.
_PAPER_METHODS = {"Oracle", "Ours", "Reset", "Point Embed", "Random", "Conditional"}
df = df[df["method"].isin(_PAPER_METHODS)].copy()

RESPONSES = {
    "post_local": ("Post-Edit Local Regret", None),
}

for edit_type in ("add", "remove"):
    run_analysis(df, edit_type, RESPONSES)
