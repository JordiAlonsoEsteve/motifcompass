"""Biplots and triplots of a fitted RDA (or PCA) model."""

from __future__ import annotations

from collections.abc import Sequence

import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from adjustText import adjust_text
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.lines import Line2D

__all__ = ["triplot"]

RED, BLUE = "#A93226", "#1F5FA8"
MARKERS = ["o", "s", "^", "D", "v", "P", "X", "*", "<", ">"]
HALO = pe.withStroke(linewidth=2.5, foreground="white", alpha=0.9)


# ------------------------------------------------------------------------------ checks
def _examples(names: Sequence[object], n: int = 3) -> str:
    shown = ", ".join(map(repr, list(names)[:n]))
    return shown + (", ..." if len(names) > n else "")


def _frame(name: str, value: object, what: str) -> pd.DataFrame:
    if not isinstance(value, pd.DataFrame):
        raise TypeError(
            f"{name} must be a DataFrame ({what}), not {type(value).__name__}. "
            "Its row and column names are what the plot is labelled with."
        )
    return value


def _whole_number(name: str, value: object, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise TypeError(f"{name} must be a whole number, not {value!r}.")
    if value < minimum:
        raise ValueError(f"{name} must be {minimum} or more, got {value}.")
    return int(value)


def _levels(s: pd.Series) -> list:
    """Level order: categorical order; numeric order for numeric-looking values ("0","1","10"); else appearance."""
    if isinstance(s.dtype, pd.CategoricalDtype):
        return list(s.cat.categories)
    num = pd.to_numeric(s, errors="coerce")
    if num.notna().all():
        return list(s.iloc[np.argsort(num.to_numpy(), kind="stable")].unique())
    return list(s.unique())


# --------------------------------------------------------------------------- drawing
def _arrows(
    ax: Axes,
    M: np.ndarray,
    labels: Sequence[object],
    color: str,
    ref: float,
    fill: float,
    n: int | None,
) -> tuple[np.ndarray, list]:
    """Draw the n longest rows of M as labelled arrows, rescaled so the longest reaches fill * ref."""
    norm = np.linalg.norm(M, axis=1)
    top = np.argsort(-norm)[:n]
    top = top[norm[top] > 0]
    tips = M[top] * fill * ref / norm[top].max() if len(top) else np.empty((0, 2))
    texts = []
    for (x, y), lab in zip(tips, np.asarray(labels)[top]):
        ax.annotate(
            "",
            (x, y),
            (0, 0),
            annotation_clip=False,
            zorder=3,
            arrowprops={
                "arrowstyle": "-|>",
                "color": color,
                "lw": 1.5,
                "shrinkA": 0,
                "shrinkB": 0,
                "alpha": 0.9,
            },
        )
        texts.append(
            ax.text(
                x, y, lab, color=color, fontsize=10, fontweight="500", path_effects=[HALO], zorder=4
            )
        )
    return tips, texts


def triplot(
    A: pd.DataFrame,
    B: pd.DataFrame,
    meta: pd.DataFrame,
    variance_explained: Sequence[float] | np.ndarray,
    *,
    color: str | None = None,
    shape: str | None = None,
    size: str | None = None,
    Y: pd.DataFrame | None = None,
    tfs: Sequence[str] | int | None = None,
    n_features: int = 10,
    palette: str | dict | None = None,
    size_range: tuple[float, float] = (35, 250),
    arrow_fill: float = 0.65,
    components: Sequence[tuple[int, int]] = ((1, 2),),
) -> tuple[Figure, np.ndarray]:
    """Biplot, or with ``tfs`` a triplot, of a fitted sparse RDA (or PCA) model.

    The samples are the points, placed by their scores in ``B``. The features with the
    largest weights in ``A`` are red arrows. With ``tfs``, the genes are added as blue arrows:
    their scores on the components are the rows of ``Y @ B.T``.

    Parameters
    ----------
    A : DataFrame
        Feature weights, features x components, with the feature names as the index. All-zero
        rows (features a sparse model left out) are not drawn.
    B : DataFrame
        Sample loadings, components x samples, with the sample names as the columns.
    meta : DataFrame
        Information on the samples, with the sample names as the index. It may list more
        samples than ``B`` and in another order.
    variance_explained : sequence of float
        Percent of the variance each component explains, in the order of the components of
        ``A`` and ``B``.
    color, shape : str, optional
        Columns of ``meta`` (categorical) that colour and shape the points.
    size : str, optional
        Column of ``meta`` (numeric) that sizes the points.
    Y : DataFrame, optional
        Expression, genes x samples, centered as it was for the fit. Needed for ``tfs``.
    tfs : list of str or int, optional
        Genes (rows of ``Y``) to draw as blue arrows on every panel, or a number n: the n genes
        with the longest arrow on each panel.
    n_features : int, default 10
        Red arrows per panel (the features with the longest arrows); 0 for none.
    palette : str or dict, optional
        Name of a colormap, or {level of ``color``: colour}. Default "Set2", or "tab20"
        for more than 8 levels.
    size_range : (float, float), default (35, 250)
        Smallest and largest marker area, when ``size`` is given.
    arrow_fill : float, default 0.65
        The longest arrow of each colour reaches this fraction of the extent of the points.
    components : sequence of (int, int), default ((1, 2),)
        The panels, as pairs of component numbers counted from 1: ``((1, 2),)`` is one panel,
        ``((1, 2), (2, 3))`` two.

    Returns
    -------
    fig : Figure
    axes : ndarray of Axes
        One per panel. The legends sit to the right of the last one.

    Examples
    --------
    >>> fig, axes = mc.triplot(A, B, meta, variance_explained, color="treatment")
    >>> fig.savefig("triplot.pdf")
    """
    # ---- check what came in
    A = _frame("A", A, "features x components")
    B = _frame("B", B, "components x samples")
    meta = _frame("meta", meta, "one row per sample")
    pct = np.asarray(variance_explained, float)
    if not len(pct) == A.shape[1] == B.shape[0]:
        raise ValueError(
            f"variance_explained ({len(pct)}), A ({A.shape[1]} components) and "
            f"B ({B.shape[0]} components) disagree"
        )
    for name, table in (("A", A), ("B", B)):
        if not np.isfinite(table.to_numpy(float)).all():
            raise ValueError(f"{name} contains NaN or infinite values.")

    for pair in components:
        if len(pair) != 2 or any(
            isinstance(c, bool) or not isinstance(c, (int, np.integer)) for c in pair
        ):
            raise ValueError(f"components must be pairs of component numbers, got {pair!r}")
        if any(not 1 <= c <= len(pct) for c in pair):
            raise ValueError(f"components must be between 1 and {len(pct)}, got {components}")
    if not len(components):
        raise ValueError("components must name at least one panel.")

    missing = B.columns.difference(meta.index)
    if len(missing):
        raise ValueError(
            f"{len(missing)} samples of B are not in the index of meta, for example "
            f"{_examples(list(missing))}."
        )
    for argument, column in (("color", color), ("shape", shape), ("size", size)):
        if column is not None and column not in meta.columns:
            raise ValueError(
                f"{argument}={column!r} is not a column of meta. Columns: {_examples(list(meta.columns), 8)}."
            )

    n_features = _whole_number("n_features", n_features, 0)
    if not arrow_fill > 0:
        raise ValueError(f"arrow_fill must be above 0, got {arrow_fill}.")
    if not 0 < size_range[0] <= size_range[1]:
        raise ValueError(f"size_range must be (smallest, largest) areas above 0, got {size_range}.")

    n_tfs: int | None = None
    if tfs is not None:
        if isinstance(tfs, str):
            raise TypeError(
                f"tfs must be a list of gene names or a number, not the string {tfs!r}."
            )
        if Y is None:
            raise ValueError("tfs needs Y (the blue arrows are Y @ B.T)")
        Y = _frame("Y", Y, "genes x samples")
        lacking = B.columns.difference(Y.columns)
        if len(lacking):
            raise ValueError(
                f"{len(lacking)} samples of B are not columns of Y, for example "
                f"{_examples(list(lacking))}."
            )
        if isinstance(tfs, (int, np.integer)):
            n_tfs = _whole_number("tfs", tfs, 0)
            rows = list(Y.index)
        else:
            rows = list(tfs)
            unknown = [gene for gene in rows if gene not in Y.index]
            if unknown:
                raise ValueError(
                    f"{len(unknown)} genes of tfs are not in the index of Y, for example "
                    f"{_examples(unknown)}."
                )

    # ---- numbers to draw
    S = B.to_numpy(float).T  # sample scores (samples x components)
    meta = meta.loc[B.columns].copy()

    # red arrows: features of A, without all-zero rows (sparse models)
    A_ = A.to_numpy(float)
    keep = (A_ != 0).any(axis=1)
    A_, names = A_[keep], np.asarray(A.index)[keep]

    # blue arrows: gene scores Y @ B.T
    if tfs is not None:
        assert Y is not None
        G = Y[B.columns].loc[rows].to_numpy(float) @ S  # genes x components
        keep = (G != 0).any(axis=1)
        G, tf_names = G[keep], np.asarray(rows)[keep]

    # ---- aesthetics: fixed level order (numeric-looking levels sort numerically)
    aes = {k: c for k, c in (("hue", color), ("style", shape), ("size", size)) if c is not None}
    for c in (color, shape):
        if c is not None:
            meta[c] = pd.Categorical(meta[c], categories=_levels(meta[c]))
    if shape is not None and len(meta[shape].cat.categories) > len(MARKERS):
        raise ValueError(
            f"shape={shape!r} has {len(meta[shape].cat.categories)} levels, "
            f"but there are only {len(MARKERS)} marker shapes."
        )
    if size is not None:
        try:
            meta[size] = pd.to_numeric(meta[size])
        except (ValueError, TypeError) as error:
            raise ValueError(f"size={size!r} must be a numeric column of meta.") from error
    if color is not None and palette is None:
        palette = "Set2" if meta[color].nunique() <= 8 else "tab20"
    extra: dict = {"palette": palette} if color is not None else {"color": "#4C72B0"}
    extra |= {"markers": MARKERS[: len(meta[shape].cat.categories)]} if shape is not None else {}
    extra |= {"sizes": size_range} if size is not None else {"s": np.mean(size_range)}

    # ---- panels
    fig, axes = plt.subplots(
        1,
        len(components),
        figsize=(7.5 * len(components) + 2, 6),
        dpi=150,
        layout="constrained",
        squeeze=False,
    )
    axes = axes[0]

    for ax, pair in zip(axes, components):
        cols = [c - 1 for c in pair]
        pts = S[:, cols]
        ax.grid(color="#f0f0f0", linestyle="--", linewidth=1, zorder=0)
        ax.axhline(0, color="#d0d0d0", lw=1.2, zorder=1)
        ax.axvline(0, color="#d0d0d0", lw=1.2, zorder=1)
        sns.scatterplot(
            data=meta.assign(x=pts[:, 0], y=pts[:, 1]),
            x="x",
            y="y",
            ax=ax,
            legend="auto" if ax is axes[-1] else False,
            alpha=0.85,
            edgecolor="white",
            linewidth=0.8,
            zorder=2,
            **aes,
            **extra,
        )

        ref = np.abs(pts).max()
        tips, texts = _arrows(ax, A_[:, cols], names, RED, ref, arrow_fill, n_features)
        if tfs is not None:
            tf_tips, tf_texts = _arrows(ax, G[:, cols], tf_names, BLUE, ref, arrow_fill, n_tfs)
            tips, texts = np.vstack([tips, tf_tips]), texts + tf_texts

        ax.set_aspect("equal", adjustable="datalim")
        if len(tips):  # autoscaling ignores annotations: make room for the tips
            ax.update_datalim(tips)
            ax.autoscale_view()
            ax.set_aspect("equal", adjustable="datalim")
        if texts:
            adjust_text(
                texts,
                x=pts[:, 0],
                y=pts[:, 1],
                target_x=tips[:, 0],
                target_y=tips[:, 1],
                ax=ax,
                expand=(1.2, 1.35),
                ensure_inside_axes=True,
                expand_axes=True,
                arrowprops={"arrowstyle": "-", "color": "#777777", "lw": 0.7, "alpha": 0.65},
            )

        for set_label, k in zip((ax.set_xlabel, ax.set_ylabel), cols):
            set_label(
                f"Component {k + 1} (R² = {pct[k]:.1f}%, Prop. Var = {100 * pct[k] / pct.sum():.2f}%)",
                fontsize=11,
                fontweight="bold",
                color="#444444",
            )
        ax.tick_params(colors="#666666", labelsize=9)
        for s in ax.spines.values():
            s.set_color("#bbbbbb")
            s.set_linewidth(1.2)

    # ---- legends outside, right of the last panel
    ax = axes[-1]
    if ax.get_legend() is not None:
        sns.move_legend(ax, "upper left", bbox_to_anchor=(1.02, 1), frameon=False)
        ax.add_artist(ax.get_legend())
    keys = [Line2D([], [], color=RED, lw=1.5, label="Feature (A)")] * (n_features > 0)
    if tfs is not None:
        keys.append(Line2D([], [], color=BLUE, lw=1.5, label="TF (Y Bᵀ)"))
    if keys:
        ax.legend(
            handles=keys, title="Arrows", frameon=False, loc="lower left", bbox_to_anchor=(1.02, 0)
        )
    return fig, axes