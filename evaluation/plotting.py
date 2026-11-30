"""
evaluation/plotting.py — Publication-quality figure formatting for EvoBO.

Usage
-----
    from evaluation.plotting import Plotter, METHOD_COLORS, method_color

    p = Plotter(column="single")   # 3.33 in wide
    p = Plotter(column="double")   # 7.00 in wide

    fig, axes = plt.subplots(1, 3, figsize=(p.width, p.height(aspect=0.6)))
    for ax in axes:
        p.apply(ax)

    fig.legend(*p.collect_legend(axes), ncol=..., **p.legend_kw)
    p.save(fig, "study_1/figures/result.pdf")
"""

from __future__ import annotations

import os
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.font_manager as _fm
import numpy as np
import seaborn as sns

# ---------------------------------------------------------------------------
# Register bundled Roboto fonts
# ---------------------------------------------------------------------------
_FONTS_DIR = os.path.join(os.path.dirname(__file__), "other", "fonts")
if os.path.isdir(_FONTS_DIR):
    for _f in os.listdir(_FONTS_DIR):
        if _f.lower().endswith((".ttf", ".otf")):
            _fm.fontManager.addfont(os.path.join(_FONTS_DIR, _f))

_roboto_ok = any("Roboto" in f.name for f in _fm.fontManager.ttflist)
_FONT = "Roboto" if _roboto_ok else "DejaVu Sans"

# ---------------------------------------------------------------------------
# Global rcParams — applied once at import time
# ---------------------------------------------------------------------------
matplotlib.rcParams.update({
    "font.family":        _FONT,
    "font.size":          7.0,
    "axes.titlesize":     8.0,
    "axes.titleweight":   "bold",
    "axes.labelsize":     7.0,
    "xtick.labelsize":    6.0,
    "ytick.labelsize":    6.0,
    "legend.fontsize":    6.5,
    "figure.dpi":         150,
    "savefig.dpi":        300,
    "axes.spines.top":    False,
    "axes.spines.right":  False,
    "axes.grid":          False,
    "axes.facecolor":     "white",
    "figure.facecolor":   "white",
    "legend.frameon":     False,
    "pdf.fonttype":       42,   # embed fonts as TrueType in PDF
    "ps.fonttype":        42,
})

# ---------------------------------------------------------------------------
# Method colour palette
# ---------------------------------------------------------------------------
METHOD_COLORS: dict[str, str] = {
    "Oracle":      "#2196F3",   # blue
    "Ours":        "#4CAF50",   # green
    "Point Embed": "#FF9800",   # orange
    "Reset":       "#9C27B0",   # purple
    "Random":      "#607D8B",   # blue-grey
    "Conditional": "#795548",   # brown
}

# Canonical display order for legends across all studies.
METHOD_ORDER: list[str] = ["Ours", "Oracle", "Point Embed", "Conditional", "Reset", "Random"]

# Display names used in legends and tick labels.
METHOD_DISPLAY: dict[str, str] = {
    "Oracle":      "Final",
    "Ours":        "Ours",
    "Point Embed": "Impute",
    "Conditional": "Conditional",
    "Reset":       "Reset",
    "Random":      "Random",
}


def method_display(method: str) -> str:
    """Return the display name for *method*."""
    return METHOD_DISPLAY.get(method, method)


# ---------------------------------------------------------------------------
# NLPD outlier trimming
# ---------------------------------------------------------------------------

def trim_nlpd(df, nlpd_cols=("nlpd_after", "nlpd_end"), q=0.95):
    """Drop the top (1-q) fraction of NLPD values per method column.

    Trimming is applied independently per method so that a single method's
    numerical failures don't set the threshold for other methods.  Rows where
    any of *nlpd_cols* is NaN are left untouched (they are already excluded
    from NLPD aggregation via dropna()).

    Returns a copy of *df* with outlier rows removed.
    """
    import pandas as _pd
    import numpy as _np
    mask = _pd.Series(True, index=df.index)
    for col in nlpd_cols:
        if col not in df.columns:
            continue
        col_mask = _pd.Series(True, index=df.index)
        for method, grp in df.groupby("method", observed=True):
            vals = grp[col].dropna()
            if len(vals) == 0:
                continue
            threshold = _np.quantile(vals, q)
            col_mask.loc[grp.index] = (grp[col].isna()) | (grp[col] <= threshold)
        mask &= col_mask
    return df[mask].copy()


# ---------------------------------------------------------------------------
# Significance bar helper
# ---------------------------------------------------------------------------

def add_sig_bars(
    ax: plt.Axes,
    bar_positions: list[float],   # x centres of every bar group (one per condition)
    ours_idx: int,                 # index into bar_positions for "Ours" bar
    other_idxs: list[int],         # indices of other method bars to annotate
    p_corr_values: list[float],    # p-corr for Ours vs each other method (same order as other_idxs)
    bar_width: float,
    ax_height: float | None = None,
    gap: float = 0.015,            # fraction of y-range between bar top and bracket
    step: float = 0.04,            # fraction of y-range between stacked brackets
) -> None:
    """
    Draw significance brackets between the Ours bar and each other bar
    at a given x position (one condition level).

    Only draws brackets where p_corr < 0.05. Stars: * <0.05, ** <0.01, *** <0.001.
    """
    n_sig = sum(1 for p in p_corr_values if p < 0.05)
    if n_sig == 0:
        return

    # Expand ylim to make room for brackets above the bars
    ylim = ax.get_ylim()
    yrange = ylim[1] - ylim[0]
    extra  = gap * yrange + n_sig * step * yrange + 0.06 * yrange
    ax.set_ylim(ylim[0], ylim[1] + extra)

    ylim    = ax.get_ylim()
    yrange  = ylim[1] - ylim[0]
    gap_abs  = gap  * yrange
    step_abs = step * yrange

    drawn = 0
    for other_idx, p in zip(other_idxs, p_corr_values):
        if p >= 0.05:
            continue
        stars = "***" if p < 0.001 else ("**" if p < 0.01 else "*")

        x_ours  = bar_positions[ours_idx]
        x_other = bar_positions[other_idx]
        y_bracket = ylim[0] + (1.0 - gap * (drawn + 1) - step * drawn) * yrange

        ax.annotate(
            "", xy=(x_other, y_bracket), xytext=(x_ours, y_bracket),
            arrowprops=dict(arrowstyle="-", color="#333333", lw=0.8),
        )
        ax.plot([x_ours,  x_ours],  [y_bracket - gap_abs * 0.4, y_bracket], color="#333333", lw=0.8)
        ax.plot([x_other, x_other], [y_bracket - gap_abs * 0.4, y_bracket], color="#333333", lw=0.8)
        ax.text(
            (x_ours + x_other) / 2, y_bracket + gap_abs * 0.2,
            stars, ha="center", va="bottom", fontsize=6, color="#333333",
        )
        drawn += 1


# ---------------------------------------------------------------------------
# Significance parsing
# ---------------------------------------------------------------------------

_KNOWN_METHODS: list[str] = ["Point Embed", "Conditional", "Oracle", "Ours", "Reset", "Random"]


def parse_sig(
    txt_path: str,
    response: str,
    condition_col: str,
    vs_method: str = "Ours",
) -> dict:
    """
    Parse p-corr values for 'Ours vs vs_method' from a post-hoc MWU block
    in an analysis .txt file.

    Looks specifically in the 'method within each <condition_col>' block.
    Returns dict mapping condition_value (int or float) -> p_corr (float).
    """
    result: dict = {}
    if not os.path.exists(txt_path):
        return result

    with open(txt_path) as f:
        lines = f.readlines()

    posthoc_header = f"method within each {condition_col}"
    in_response = False
    just_entered = False
    in_method_posthoc = False
    current_cond = None

    for line in lines:
        stripped = line.strip()

        # Enter the right response section
        if f"({response})" in line:
            in_response = True
            just_entered = True
            in_method_posthoc = False
            current_cond = None
            continue

        # Skip the === separator line right after the section header
        if just_entered:
            just_entered = False
            continue

        # Leave section on next section header
        if in_response and stripped.startswith("=" * 10):
            in_response = False
            in_method_posthoc = False
            continue

        if not in_response:
            continue

        # Find the post-hoc block for method within condition
        if posthoc_header in line:
            in_method_posthoc = True
            continue

        if not in_method_posthoc:
            continue

        # Stop at next post-hoc block header
        if "pairwise MWU" in line and condition_col not in line:
            in_method_posthoc = False
            continue

        # Detect condition header line: "  t_edit = 5"  or  "  lam = 0.05"
        if f"{condition_col} =" in stripped:
            val_str = stripped.split("=", 1)[1].strip()
            try:
                current_cond = int(val_str)
            except ValueError:
                try:
                    current_cond = float(val_str)
                except ValueError:
                    current_cond = val_str
            continue

        if current_cond is None:
            continue

        # Skip header rows and blank/separator lines
        if not stripped or stripped.startswith("-") or stripped.startswith("A "):
            continue

        # Data row: last 4 tokens are  U  p-unc  p-corr  sig
        tokens = stripped.split()
        if len(tokens) < 5:
            continue
        try:
            p_corr = float(tokens[-2])
        except ValueError:
            continue

        # Reconstruct A+B by removing the last 4 tokens, then match method names
        ab_str = " ".join(tokens[:-4])
        found_a, found_b = None, None
        for m in _KNOWN_METHODS:
            if ab_str.startswith(m):
                found_a = m
                found_b = ab_str[len(m):].strip()
                break
        if found_a is None:
            continue

        pair = {found_a, found_b}
        if "Ours" in pair and vs_method in pair:
            result[current_cond] = p_corr

    return result

_FALLBACK = sns.color_palette("tab10")


def method_color(method: str) -> str:
    """Return the hex colour for *method*, falling back to tab10 if unknown."""
    if method in METHOD_COLORS:
        return METHOD_COLORS[method]
    idx = hash(method) % len(_FALLBACK)
    r, g, b = _FALLBACK[idx]
    return f"#{int(r*255):02x}{int(g*255):02x}{int(b*255):02x}"


# ---------------------------------------------------------------------------
# Axis offset (seaborn-style outward spine shift)
# ---------------------------------------------------------------------------
_OFFSET_PT = 5.0


def _apply_axis_offset(ax: plt.Axes) -> None:
    """Outward 10 pt offset on left/bottom spines; hide top/right; no grid."""
    for spine in ("left", "bottom"):
        ax.spines[spine].set_position(("outward", _OFFSET_PT))
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(False)
    ax.set_facecolor("white")


# ---------------------------------------------------------------------------
# Plotter class
# ---------------------------------------------------------------------------
class Plotter:
    """
    Factory for consistent, paper-ready matplotlib figures.

    Parameters
    ----------
    column : {"single", "double"}
        ``"single"`` → 3.33 in wide  (one journal column).
        ``"double"`` → 7.00 in wide  (full page / two columns).
    """

    SINGLE_WIDTH = 3.33
    DOUBLE_WIDTH = 7.00

    legend_kw: dict = dict(
        loc="lower center",
        ncol=99,
        frameon=False,
        fontsize=6.5,
        handlelength=1.2,
        handletextpad=0.4,
        columnspacing=0.8,
        borderaxespad=0.0,
    )

    def __init__(self, column: str = "double") -> None:
        if column not in ("single", "double"):
            raise ValueError(f"column must be 'single' or 'double', got {column!r}")
        self.column = column
        self.width  = self.DOUBLE_WIDTH if column == "double" else self.SINGLE_WIDTH

    # ------------------------------------------------------------------
    # Layout constants
    # ------------------------------------------------------------------

    MAX_COLS   = 5      # never more than 5 subplots per row
    ASPECT     = 0.60   # default cell height / cell width — landscape/short
    LEGEND_PAD = 0.20   # inches reserved at bottom for the shared legend

    # ------------------------------------------------------------------
    # Sizing helpers
    # ------------------------------------------------------------------

    def _cell_w(self, ncols: int) -> float:
        return self.width / max(ncols, 1)

    def _grid(self, n: int) -> tuple[int, int]:
        """Return (nrows, ncols) for *n* panels: max MAX_COLS per row."""
        ncols = min(n, self.MAX_COLS)
        nrows = int(np.ceil(n / ncols))
        return nrows, ncols

    def _figsize(self, nrows: int, ncols: int, aspect: float | None = None) -> tuple[float, float]:
        asp = aspect if aspect is not None else self.ASPECT
        h = self._cell_w(ncols) * asp * nrows + self.LEGEND_PAD
        return self.width, h

    # ------------------------------------------------------------------
    # Per-axis styling
    # ------------------------------------------------------------------

    def apply(self, ax: plt.Axes) -> None:
        """Apply clean, paper-ready styling to a single axes."""
        _apply_axis_offset(ax)

    def apply_all(self, axes) -> None:
        """Apply styling to every axes in *axes* (any nested iterable)."""
        for ax in np.asarray(axes).ravel():
            self.apply(ax)

    # ------------------------------------------------------------------
    # Legend helpers
    # ------------------------------------------------------------------

    @staticmethod
    def collect_legend(axes, dedup: bool = True):
        """
        Collect (handles, labels) from all axes for a shared figure legend.
        Labels are sorted by METHOD_ORDER; any unknown labels follow after.

        Returns
        -------
        handles, labels  — ready for ``fig.legend(handles, labels, ...)``
        """
        seen: dict[str, object] = {}
        for ax in np.asarray(axes).ravel():
            for h, l in zip(*ax.get_legend_handles_labels()):
                if not dedup or l not in seen:
                    seen[l] = h
        def _sort_key(label):
            try:
                return METHOD_ORDER.index(label)
            except ValueError:
                return len(METHOD_ORDER)
        labels = sorted(seen.keys(), key=_sort_key)
        return [seen[l] for l in labels], labels

    # ------------------------------------------------------------------
    # Figure / layout helpers
    # ------------------------------------------------------------------

    def panels(
        self,
        n: int,
        *,
        aspect: float | None = None,
        ncols: int | None = None,
        **subplots_kw,
    ) -> tuple[plt.Figure, np.ndarray]:
        """
        Create a figure for *n* panels, automatically wrapping into rows of
        at most MAX_COLS (4).  Always landscape: width is fixed, height is
        derived from cell width × aspect.

        Returns axes as a 2-D array of shape (nrows, ncols_actual).
        Unused cells in the last row are hidden automatically.
        """
        auto_rows, auto_cols = self._grid(n)
        nc = ncols if ncols is not None else auto_cols
        nr = int(np.ceil(n / nc))
        figsize = subplots_kw.pop("figsize", None) or self._figsize(nr, nc, aspect)
        subplots_kw.setdefault("squeeze", False)
        fig, axes = plt.subplots(nr, nc, figsize=figsize, **subplots_kw)
        axes = np.asarray(axes)
        if axes.ndim == 1:
            axes = axes.reshape(nr, nc)
        # Hide any padding cells beyond n panels
        for idx in range(n, nr * nc):
            r, c = divmod(idx, nc)
            axes[r, c].set_visible(False)
        return fig, axes

    def fig_axes(
        self,
        nrows: int = 1,
        ncols: int = 1,
        aspect: float | None = None,
        legend_pad: float | None = None,   # kept for backward compat, ignored
        **subplots_kw,
    ) -> tuple[plt.Figure, np.ndarray]:
        """Create a figure with an explicit *nrows* × *ncols* grid."""
        w, h = self._figsize(nrows, ncols, aspect)
        subplots_kw.setdefault("squeeze", False)
        fig, axes = plt.subplots(nrows, ncols, figsize=(w, h), **subplots_kw)
        return fig, np.asarray(axes).reshape(nrows, ncols)

    def add_shared_legend(
        self,
        fig: plt.Figure,
        axes,
        ncol: int | None = None,
        bottom: float = 0.02,
        **extra_kw,
    ) -> None:
        """Add a single shared legend centred at the bottom of *fig*."""
        handles, labels = self.collect_legend(axes)
        if not handles:
            return
        # Sort legend to match METHOD_ORDER using display names
        display_order = [METHOD_DISPLAY.get(m, m) for m in METHOD_ORDER]
        paired = sorted(
            zip(labels, handles),
            key=lambda x: display_order.index(x[0]) if x[0] in display_order else len(display_order),
        )
        labels, handles = zip(*paired) if paired else ([], [])
        kw = {**self.legend_kw, **extra_kw}
        kw["ncol"] = ncol if ncol is not None else len(handles)
        fig.legend(handles, labels,
                   bbox_to_anchor=(0.5, bottom),
                   bbox_transform=fig.transFigure,
                   **kw)

    # ------------------------------------------------------------------
    # Export
    # ------------------------------------------------------------------

    def fix_width(self, fig: plt.Figure) -> None:
        """Clamp figure width back to column width after tight_layout."""
        _, h = fig.get_size_inches()
        fig.set_size_inches(self.width, h)

    # ------------------------------------------------------------------
    # Metric direction annotation
    # ------------------------------------------------------------------

    @staticmethod
    def lower_is_better(ax: plt.Axes, label: str | None = None) -> None:
        """Append a downward arrow to the y-axis label of *ax*.

        Uses mathtext (r"$\leftarrow$") which, when the ylabel is rotated 90°,
        points downward.  If *label* is given it replaces the current y-axis
        label before appending the arrow.
        """
        current = label if label is not None else ax.get_ylabel()
        ax.set_ylabel(r"%s $\leftarrow$" % current)

    @staticmethod
    def save(fig: plt.Figure, path: str | os.PathLike) -> None:
        """Save *fig* to *path* as a PDF (or other format by extension)."""
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        fig.savefig(path)
        print(f"Saved → {path}")


# ---------------------------------------------------------------------------
# Half-violin (split violin) helper
# ---------------------------------------------------------------------------

def half_violin(
    ax: plt.Axes,
    data: np.ndarray,
    center: float,
    color: str,
    width: float = 0.3,
    side: str = "right",
    alpha: float = 0.75,
    bw_method: str | float = "scott",
    label: str | None = None,
    show_median: bool = True,
) -> None:
    """
    Draw a single half-violin (kernel density estimate) on *ax*.

    Parameters
    ----------
    ax      : target axes
    data    : 1-D array of values
    center  : x-position (categorical position) of the violin centre
    color   : fill colour
    width   : half-width of the violin at its widest point (data units on x)
    side    : ``"right"`` → density extends to the right of *center*;
              ``"left"``  → extends to the left.
    alpha   : fill transparency
    bw_method : bandwidth selector passed to ``scipy.stats.gaussian_kde``
    label   : legend label (attached to the fill patch)
    show_median : if True, draw a thin horizontal line at the median
    """
    from scipy.stats import gaussian_kde

    data = np.asarray(data, dtype=float)
    data = data[np.isfinite(data)]
    if len(data) < 2:
        return

    kde   = gaussian_kde(data, bw_method=bw_method)
    y_min = data.min()
    y_max = data.max()
    ys    = np.linspace(y_min, y_max, 200)
    dens  = kde(ys)
    dens  = dens / dens.max() * width     # normalise to [0, width]

    sign  = 1.0 if side == "right" else -1.0
    xs    = center + sign * dens

    patch = ax.fill_betweenx(ys, center, xs, alpha=alpha, color=color, label=label)

    if show_median:
        med = np.median(data)
        ax.plot(
            [center, center + sign * kde(med)[0] / dens.max() * width],
            [med, med],
            color="white", linewidth=1.0, solid_capstyle="round",
        )
