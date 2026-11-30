"""Analyze Flappy Bird experiment data across participants and conditions.

Loads all session JSON files, groups by participant × condition (bo_mode),
and computes:
  1. Mean outcome in the K trials after each parameter change (adaptation)
  2. Mean outcome in the final phase
  3. Mean outcome across all trials

Results are printed per participant and as condition-level summaries.
"""

import argparse
import json
import os
import glob
from collections import defaultdict

import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
from scipy import stats

DATA_DIR = os.path.join(os.path.dirname(__file__), "data")
FIGURES_DIR = os.path.join(os.path.dirname(__file__), "figures")

# How many trials after each change to include in adaptation metric
K_ADAPTATION = 3

# Standard session length — sessions longer than this are truncated so that
# every participant contributes the same number of trials and changes.
MAX_TRIALS = 25


def load_sessions(data_dir: str) -> list[dict]:
    """Load all JSON session files from the data directory."""
    files = sorted(glob.glob(os.path.join(data_dir, "*.json")))
    sessions = []
    for f in files:
        with open(f) as fh:
            data = json.load(fh)
            data["_file"] = os.path.basename(f)
            sessions.append(data)
    return sessions


def truncate_session(session: dict, max_trials: int) -> dict:
    """Truncate a session to at most *max_trials* trials.

    Removes trials whose round exceeds *max_trials* and drops any
    param_change_log entries at or beyond *max_trials* (those changes
    would start a phase with no remaining trials).
    """
    trials = session.get("trials", [])
    if len(trials) <= max_trials:
        return session
    session = dict(session)  # shallow copy to avoid mutating the original
    session["trials"] = [t for t in trials if t["round"] <= max_trials]
    session["param_change_log"] = [
        e for e in session.get("param_change_log", [])
        if e["trial"] <= max_trials - session.get("phase_interval", 5) + 1
    ]
    return session


def analyze_session(session: dict, k: int, metric: str = "outcome") -> dict:
    """Compute metrics for a single session.

    Returns dict with:
      - adaptation_scores: list of outcome values in k trials after each change
      - final_phase_scores: list of outcome values in the last phase
      - all_scores: list of all outcome values
      - participant_id, bo_mode
    """
    trials = session.get("trials", [])
    change_log = session.get("param_change_log", [])
    phase_interval = session.get("phase_interval", 5)
    schedule = session.get("schedule", [])

    if not trials:
        return None

    # Build round -> score lookup using selected metric
    def _score(t):
        return t.get(metric, t.get("outcome", t.get("avg_score", 0)))

    score_by_round = {t["round"]: _score(t) for t in trials}
    all_rounds = sorted(score_by_round.keys())
    max_round = max(all_rounds) if all_rounds else 0

    # All scores
    all_scores = [_score(t) for t in trials]

    # Adaptation: k trials after each parameter change
    change_trials = [entry["trial"] for entry in change_log]
    adaptation_scores = []
    for ct in change_trials:
        for r in range(ct, ct + k):
            if r in score_by_round:
                adaptation_scores.append(score_by_round[r])

    # Transfer: best score in phase A minus first trial of phase B
    boundaries = [min(all_rounds)] + change_trials
    transfer_scores = []
    for i, ct in enumerate(change_trials):
        phase_start = boundaries[i]
        phase_scores = [score_by_round[r] for r in range(phase_start, ct)
                        if r in score_by_round]
        if phase_scores and ct in score_by_round:
            transfer_scores.append(max(phase_scores) - score_by_round[ct])

    # Recovery: best-so-far in k trials minus score at 1st iteration of new phase
    recovery_scores = []
    for ct in change_trials:
        first_k = [score_by_round[r] for r in range(ct, ct + k) if r in score_by_round]
        if len(first_k) == k:
            recovery_scores.append(max(first_k) - first_k[0])

    # Final phase: last phase_interval trials
    final_phase_start = max_round - phase_interval + 1
    final_phase_scores = [
        score_by_round[r] for r in all_rounds if r >= final_phase_start
    ]

    return {
        "participant_id": session.get("participant_id", "?"),
        "bo_mode": session.get("bo_mode", "?"),
        "file": session.get("_file", ""),
        "n_trials": len(trials),
        "n_changes": len(change_trials),
        "adaptation_scores": adaptation_scores,
        "transfer_scores": transfer_scores,
        "recovery_scores": recovery_scores,
        "final_phase_scores": final_phase_scores,
        "all_scores": all_scores,
    }


def build_trial_dataframe(sessions: list[dict], metric: str) -> pd.DataFrame:
    """Build a long-form DataFrame with one row per trial for plotting."""
    rows = []
    for session in sessions:
        pid = session.get("participant_id", "?")
        condition = session.get("bo_mode", "?")
        change_log = session.get("param_change_log", [])
        trials = session.get("trials", [])
        change_trials = sorted(entry["trial"] for entry in change_log)

        # Assign each trial to a phase (0-based) using change boundaries
        boundaries = [1] + change_trials  # phase starts at trial 1, then each change
        for t in trials:
            r = t["round"]
            val = t.get(metric, t.get("outcome", t.get("avg_score", 0)))
            phase = sum(1 for b in boundaries if b <= r) - 1
            rows.append({
                "participant": pid,
                "condition": condition,
                "trial": r,
                "value": val,
                "phase": phase,
                "is_change_trial": r in change_trials,
            })
    return pd.DataFrame(rows)


def _plotter_palette() -> dict[str, str]:
    """Map flappy conditions to evaluation colour scheme."""
    import sys as _sys
    _sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
    from evaluation.plotting import method_color
    return {"bodyn": method_color("Ours"), "normal": method_color("Reset")}


CONDITION_LABELS = {"bodyn": "Ours", "normal": "Reset"}


def plot_boxplots(results: list[dict], metric: str, output_dir: str) -> None:
    """Fig. 9: boxplots (adapt / final / all)."""
    import sys as _sys
    _sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
    from evaluation.plotting import Plotter, _apply_axis_offset, method_color

    os.makedirs(output_dir, exist_ok=True)
    palette = _plotter_palette()

    # Build per-participant means
    rows = []
    for r in results:
        pid = r["participant_id"]
        cond = r["bo_mode"]
        label = CONDITION_LABELS.get(cond, cond)
        for metric_name, key in [("Adapt", "adaptation_scores"),
                                 ("Final", "final_phase_scores"),
                                 ("All", "all_scores")]:
            vals = r[key]
            rows.append({
                "participant": pid,
                "condition": cond,
                "label": label,
                "metric": metric_name,
                "value": np.mean(vals) if vals else np.nan,
            })
    df = pd.DataFrame(rows).dropna(subset=["value"])

    label_palette = {CONDITION_LABELS[k]: v for k, v in palette.items()}

    # Compute paired Wilcoxon p-values for significance brackets
    by_pid: dict[str, dict] = {}
    for r in results:
        by_pid.setdefault(r["participant_id"], {})[r["bo_mode"]] = r
    paired_pids = [pid for pid, d in by_pid.items()
                   if "bodyn" in d and "normal" in d]
    score_keys = {"Adapt": "adaptation_scores",
                  "Final": "final_phase_scores",
                  "All":   "all_scores"}
    p_values: dict[str, float] = {}
    for metric_name, key in score_keys.items():
        v1 = [np.mean(by_pid[p]["bodyn"][key]) for p in paired_pids
              if by_pid[p]["bodyn"][key]]
        v2 = [np.mean(by_pid[p]["normal"][key]) for p in paired_pids
              if by_pid[p]["normal"][key]]
        if len(v1) == len(v2) and len(v1) >= 2:
            try:
                p_values[metric_name] = stats.wilcoxon(v1, v2).pvalue
            except ValueError:
                pass

    p = Plotter(column="double")
    fig, axes = p.fig_axes(1, 3, aspect=0.9)

    metric_label = metric.replace("_", " ").title()
    subplot_titles = {
        "Adapt": f"Post-transition ({K_ADAPTATION} trials)",
        "Final": "Final Phase",
        "All":   "All Trials",
    }
    for i, metric_name in enumerate(["Adapt", "Final", "All"]):
        ax = axes[0, i]
        sub = df[df["metric"] == metric_name]
        order = [CONDITION_LABELS["bodyn"], CONDITION_LABELS["normal"]]
        sns.boxplot(
            data=sub, x="label", y="value", hue="label",
            palette=label_palette, order=order,
            width=0.5, linewidth=0.8, fliersize=0, ax=ax,
        )
        sns.stripplot(
            data=sub, x="label", y="value", hue="label",
            palette=label_palette, order=order,
            size=4, alpha=0.7, jitter=0.08, ax=ax,
            edgecolor="white", linewidth=0.5,
        )
        ax.set_title(subplot_titles[metric_name])
        ax.set_xlabel("")
        ax.set_ylabel(metric_label if i == 0 else "")
        p.apply(ax)

        # Significance bracket
        pval = p_values.get(metric_name)
        if pval is not None and pval < 0.05:
            stars = "p<0.001" if pval < 0.001 else ("p<0.01" if pval < 0.01 else "p<0.05")
            ylim = ax.get_ylim()
            yrange = ylim[1] - ylim[0]
            ax.set_ylim(ylim[0], ylim[1] + 0.12 * yrange)
            ylim = ax.get_ylim()
            yrange = ylim[1] - ylim[0]
            y_bar = ylim[1] - 0.06 * yrange
            x0, x1 = 0, 1  # bar positions for the two groups
            ax.plot([x0, x0, x1, x1], [y_bar - 0.01 * yrange, y_bar, y_bar, y_bar - 0.01 * yrange],
                    color="#333333", lw=0.8)
            ax.text((x0 + x1) / 2, y_bar + 0.005 * yrange, stars,
                    ha="center", va="bottom", fontsize=6, color="#333333")

    fig.tight_layout()
    p.fix_width(fig)

    p.save(fig, os.path.join(output_dir, "figure9.pdf"))
    plt.close(fig)


def plot_best_so_far(df: pd.DataFrame, metric: str, output_dir: str):
    """Fig. 10: Best-so-far within each phase, clipped to 25 trials."""
    import sys as _sys
    _sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
    from evaluation.plotting import Plotter

    os.makedirs(output_dir, exist_ok=True)
    palette = _plotter_palette()
    metric_label = metric.replace("_", " ").title()

    # --- Best-so-far within each phase, clipped to 25 trials ---
    df_clip = df[df["trial"] <= 25].copy()

    # Compute cumulative best within each (participant, condition, phase)
    df_clip = df_clip.sort_values("trial")
    df_clip["best_so_far"] = (
        df_clip.groupby(["participant", "condition", "phase"])["value"]
        .cummax()
    )

    p3 = Plotter(column="double")
    fig, axes = p3.fig_axes(1, 1, aspect=0.35)
    ax = axes[0, 0]
    # Determine phase boundaries
    change_trials = sorted(df_clip.loc[df_clip["is_change_trial"], "trial"].unique())
    phase_starts = [int(df_clip["trial"].min())] + [int(ct) for ct in change_trials]

    # Individual participant traces (broken per phase)
    for (_, cond, _), grp in df_clip.groupby(["participant", "condition", "phase"]):
        grp_sorted = grp.sort_values("trial")
        ax.plot(grp_sorted["trial"], grp_sorted["best_so_far"], "-",
                color=palette.get(cond, "#333"), alpha=0.15, linewidth=0.6)
    # Condition means (broken per phase)
    labeled = set()
    for (cond, _), grp in df_clip.groupby(["condition", "phase"]):
        means = grp.groupby("trial")["best_so_far"].mean()
        lbl = CONDITION_LABELS.get(cond, cond) if cond not in labeled else None
        labeled.add(cond)
        ax.plot(means.index, means.values, "o-", color=palette.get(cond, "#333"),
                label=lbl,
                markersize=3, linewidth=1.5, alpha=0.9, zorder=3)
    # Mark phase transitions
    for ct in change_trials:
        ax.axvline(ct, color="#bbb", linewidth=0.6, linestyle="--", zorder=0)
    ax.set_xlabel("Trial")
    ax.set_ylabel(metric_label)
    ax.set_title("Best-so-far Within Phase")
    ax.legend(frameon=False, fontsize=6.5)
    phase_ends = [ct - 1 for ct in change_trials]
    if not df_clip.empty:
        phase_ends.append(int(df_clip["trial"].max()))
    tick_positions = sorted(set(phase_starts + phase_ends))
    ax.xaxis.set_major_locator(ticker.FixedLocator(tick_positions))
    p3.apply(ax)
    fig.tight_layout()
    p3.fix_width(fig)
    p3.save(fig, os.path.join(output_dir, "figure10.pdf"))
    plt.close(fig)


def print_results(results: list[dict]):
    """Print per-participant and condition-level summary."""
    # Group by condition
    by_condition = defaultdict(list)

    print("=" * 115)
    print(f"{'Participant':<14} {'Condition':<10} {'Trials':>6}  "
          f"{'Adapt\u2191':>11} {'Transfer\u2193':>11} {'Recovery\u2191':>11} "
          f"{'Final\u2191':>11} {'All\u2191':>10} {'Max\u2191':>7} {'Median\u2191':>7}")
    print("-" * 115)

    for r in sorted(results, key=lambda x: (x["participant_id"], x["bo_mode"])):
        adapt_mean = np.mean(r["adaptation_scores"]) if r["adaptation_scores"] else float("nan")
        transfer_mean = np.mean(r["transfer_scores"]) if r["transfer_scores"] else float("nan")
        recovery_mean = np.mean(r["recovery_scores"]) if r["recovery_scores"] else float("nan")
        final_mean = np.mean(r["final_phase_scores"]) if r["final_phase_scores"] else float("nan")
        all_mean = np.mean(r["all_scores"]) if r["all_scores"] else float("nan")
        all_max = np.max(r["all_scores"]) if r["all_scores"] else float("nan")
        all_median = np.median(r["all_scores"]) if r["all_scores"] else float("nan")

        print(f"{r['participant_id']:<14} {r['bo_mode']:<10} {r['n_trials']:>6}  "
              f"{adapt_mean:>11.3f} {transfer_mean:>11.3f} {recovery_mean:>11.3f} "
              f"{final_mean:>11.3f} {all_mean:>10.3f} {all_max:>7.3f} {all_median:>7.3f}")

        by_condition[r["bo_mode"]].append(r)

    print("=" * 80)
    print("\nCondition-level summary (mean ± std across participants):")
    print("-" * 80)
    print(f"{'Condition':<10} {'N':>3}  "
          f"{'Adapt\u2191':>16} {'Transfer\u2193':>16} {'Recovery\u2191':>16} "
          f"{'Final\u2191':>16} {'All\u2191':>16}")
    print("-" * 105)

    for cond in sorted(by_condition.keys()):
        entries = by_condition[cond]
        n = len(entries)

        # Per-participant means
        adapt_means = [np.mean(r["adaptation_scores"]) for r in entries if r["adaptation_scores"]]
        transfer_means = [np.mean(r["transfer_scores"]) for r in entries if r["transfer_scores"]]
        recovery_means = [np.mean(r["recovery_scores"]) for r in entries if r["recovery_scores"]]
        final_means = [np.mean(r["final_phase_scores"]) for r in entries if r["final_phase_scores"]]
        all_means = [np.mean(r["all_scores"]) for r in entries if r["all_scores"]]

        def fmt(vals):
            if not vals:
                return "          n/a"
            return f"{np.mean(vals):>7.3f} \u00b1 {np.std(vals):.3f}"

        print(f"{cond:<10} {n:>3}  {fmt(adapt_means):>16} {fmt(transfer_means):>16} "
              f"{fmt(recovery_means):>16} {fmt(final_means):>16} {fmt(all_means):>16}")

    # Paired statistical tests (within-subjects: same participant, both conditions)
    conditions = sorted(by_condition.keys())
    if len(conditions) == 2:
        c1, c2 = conditions
        # Match participants present in both conditions
        pids_1 = {r["participant_id"]: r for r in by_condition[c1]}
        pids_2 = {r["participant_id"]: r for r in by_condition[c2]}
        paired_pids = sorted(set(pids_1) & set(pids_2))

        if len(paired_pids) < 2:
            print(f"\nPaired tests: need ≥2 paired participants, have {len(paired_pids)}. Skipping.\n")
        else:
            print(f"\nPaired tests ({c1} vs {c2}, n={len(paired_pids)} paired participants):")
            print("-" * 80)
            print(f"{'Metric':<12} {'Mean diff':>10} {'t-stat':>8} {'p (t)':>8}"
                  f" {'W-stat':>8} {'p (W)':>8}")
            print("-" * 80)

            for label, score_key in [("Adapt", "adaptation_scores"),
                                     ("Transfer", "transfer_scores"),
                                     ("Recovery", "recovery_scores"),
                                     ("Final", "final_phase_scores"),
                                     ("All", "all_scores")]:
                vals_1 = [np.mean(pids_1[p][score_key]) for p in paired_pids
                          if pids_1[p][score_key]]
                vals_2 = [np.mean(pids_2[p][score_key]) for p in paired_pids
                          if pids_2[p][score_key]]

                if len(vals_1) != len(vals_2) or len(vals_1) < 2:
                    print(f"{label:<12}   insufficient paired data")
                    continue

                a1, a2 = np.array(vals_1), np.array(vals_2)
                mean_diff = np.mean(a1 - a2)

                t_stat, t_p = stats.ttest_rel(a1, a2)
                try:
                    w_res = stats.wilcoxon(a1, a2)
                    w_stat, w_p = w_res.statistic, w_res.pvalue
                except ValueError:
                    w_stat, w_p = float("nan"), float("nan")

                print(f"{label:<12} {mean_diff:>+10.3f} {t_stat:>8.3f} {t_p:>8.4f}"
                      f" {w_stat:>8.1f} {w_p:>8.4f}")

            print()
    else:
        print()


def main():
    parser = argparse.ArgumentParser(description="Analyze Flappy Bird experiment data")
    parser.add_argument("--data-dir", default=DATA_DIR, help="Directory with session JSON files")
    parser.add_argument("-k", type=int, default=K_ADAPTATION,
                        help=f"Number of trials after each change to use for adaptation metric (default: {K_ADAPTATION})")
    parser.add_argument("--metric", default="points_per_life",
                        help="Metric field to plot (default: points_per_life). "
                             "Options: points_per_life, distance_per_life, max_score_metric, outcome")
    parser.add_argument("--no-plot", action="store_true", help="Skip figure generation")
    args = parser.parse_args()

    sessions = load_sessions(args.data_dir)
    sessions = [truncate_session(s, MAX_TRIALS) for s in sessions]
    if not sessions:
        print(f"No session files found in {args.data_dir}")
        return

    results = []
    for s in sessions:
        r = analyze_session(s, k=args.k, metric=args.metric)
        if r:
            results.append(r)

    if not results:
        print("No valid sessions found.")
        return

    print(f"\nLoaded {len(results)} sessions from {args.data_dir}")
    print(f"Adaptation window: k={args.k} trials after each parameter change\n")
    print_results(results)

    if not args.no_plot:
        df = build_trial_dataframe(sessions, metric=args.metric)
        plot_boxplots(results, metric=args.metric, output_dir=FIGURES_DIR)
        plot_best_so_far(df, metric=args.metric, output_dir=FIGURES_DIR)


if __name__ == "__main__":
    main()
