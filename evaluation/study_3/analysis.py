"""
Study 3 v2 analysis: phase-averaged local regret, no trimming.

Response: phase_local
Factors: method (3 levels), lam (5 levels)
Tests: Shapiro-Wilk, Levene, Kruskal-Wallis, pairwise MWU (Bonferroni)
"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.getcwd()), ""))

from itertools import combinations
import pandas as pd
import numpy as np
from scipy import stats

ALPHA = 0.05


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


def pairwise_mwu_bonferroni(data, dv, between):
    groups = {k: g[dv].values for k, g in data.groupby(between, observed=True)}
    keys = sorted(groups.keys(), key=str)
    pairs = list(combinations(keys, 2))
    rows = []
    for a, b in pairs:
        U, p_unc = stats.mannwhitneyu(groups[a], groups[b], alternative="two-sided")
        rows.append({"A": a, "B": b, "U": U, "p-unc": p_unc})
    result = pd.DataFrame(rows)
    result["p-corr"] = np.minimum(result["p-unc"] * len(pairs), 1.0)
    result["sig"] = result["p-corr"] < ALPHA
    return result


def main():
    df = pd.read_csv("study_3/processed.csv")
    df["method"] = df["method"].astype("category")
    df["lam"] = df["lam"].astype("category")

    RESP = "phase_local"
    LABEL = "Phase-Averaged Local Regret"

    tee = _Tee("study_3/analysis.txt")
    _prev = sys.stdout
    sys.stdout = tee

    print("=" * 72)
    print(f"  STUDY 3 v2 — {LABEL} ({RESP})")
    print("=" * 72)

    sub = df[["method", "lam", RESP]].dropna().copy()

    # --- Means ---
    print("\n--- Means (method × lam) ---")
    means = sub.groupby(["method", "lam"], observed=True)[RESP].mean().unstack("lam")
    print(means.round(4).to_string())

    print("\n--- SDs (method × lam) ---")
    sds = sub.groupby(["method", "lam"], observed=True)[RESP].std().unstack("lam")
    print(sds.round(4).to_string())

    print("\n--- N per cell (method × lam) ---")
    counts = sub.groupby(["method", "lam"], observed=True)[RESP].count().unstack("lam")
    print(counts.to_string())

    # --- Shapiro-Wilk ---
    print("\n--- Shapiro-Wilk normality (per method × lam cell) ---")
    sw_rows = []
    for (method, lam), grp in sub.groupby(["method", "lam"], observed=True):
        W, p = stats.shapiro(grp[RESP].values)
        sw_rows.append({"method": method, "lam": lam, "W": W, "p": p, "normal": p > ALPHA})
    sw_df = pd.DataFrame(sw_rows)
    n_fail = (~sw_df["normal"]).sum()
    print(sw_df.to_string(index=False))
    print(f"  → Cells failing normality: {n_fail}/{len(sw_df)}")

    # --- Levene ---
    print("\n--- Levene's test ---")
    groups_method = [g[RESP].values for _, g in sub.groupby("method", observed=True)]
    W_m, p_m = stats.levene(*groups_method)
    groups_lam = [g[RESP].values for _, g in sub.groupby("lam", observed=True)]
    W_l, p_l = stats.levene(*groups_lam)
    print(f"  Method: W={W_m:.4f}, p={p_m:.4f}")
    print(f"  lam:    W={W_l:.4f}, p={p_l:.4f}")

    # --- Kruskal-Wallis ---
    print("\n--- Kruskal-Wallis ---")
    H_m, p_kw_m = stats.kruskal(*groups_method)
    H_l, p_kw_l = stats.kruskal(*groups_lam)
    print(f"  Method: H={H_m:.4f}, p={p_kw_m:.4e}  "
          f"{'*SIGNIFICANT*' if p_kw_m < ALPHA else 'not significant'}")
    print(f"  lam:    H={H_l:.4f}, p={p_kw_l:.4e}  "
          f"{'*SIGNIFICANT*' if p_kw_l < ALPHA else 'not significant'}")

    # --- Post-hoc: method within each lam ---
    print("\n--- Post-hoc: pairwise MWU (Bonferroni) – method within each lam ---")
    for lam, grp in sub.groupby("lam", observed=True):
        print(f"\n  lam = {lam}")
        print(pairwise_mwu_bonferroni(grp, RESP, "method").to_string(index=False))

    # --- Post-hoc: lam within each method ---
    print("\n--- Post-hoc: pairwise MWU (Bonferroni) – lam within each method ---")
    for method, grp in sub.groupby("method", observed=True):
        print(f"\n  method = {method}")
        print(pairwise_mwu_bonferroni(grp, RESP, "lam").to_string(index=False))

    # --- Floor and phase statistics ---
    print("\n--- Floor hits and phase statistics ---")
    print(f"  {'method':>12} {'lam':>5} | {'floor%':>6} {'mean_phases':>12} {'mean_phase_len':>15}")
    for m in sorted(df["method"].unique()):
        for lam in sorted(df["lam"].unique()):
            subset = df[(df["method"] == m) & (df["lam"] == lam)]
            n = len(subset)
            n_floor = (subset[RESP] <= 1e-6 + 1e-10).sum()

            # Compute number of phases per run
            from evaluation.study_3.run import compute_phase_local, INITIAL_PARAMS
            import pickle
            # We need the raw data for phase counts; compute from processed if possible
            # phase_local at floor means ALL phases had best >= opt
            # For phase count, we need the edit log — use a simpler proxy
            n_edits_mean = subset["n_edits"].mean()

            print(f"  {m:>12} {lam:>5} | {n_floor/n:>5.0%} {n_edits_mean+1:>12.1f} {'':>15}")

    tee.close()
    sys.stdout = _prev
    print(f"\nSaved study_3/analysis.txt")


if __name__ == "__main__":
    main()
