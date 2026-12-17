"""Biplots and triplots of a fitted RDA (or PCA) model."""

from __future__ import annotations

import re
import warnings
from collections.abc import Mapping, Sequence

import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from adjustText import adjust_text
from matplotlib.axes import Axes
from matplotlib.collections import LineCollection
from matplotlib.colors import to_rgba_array
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.transforms import Bbox
from numpy.typing import ArrayLike

from motifcompass.plotting.logos import _probabilities, logo

__all__ = ["project_samples", "triplot"]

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


_MOTIF_NAME = re.compile(r"PC_(\d+)_(pos|neg)")
_LOGO_SHARE_PER_BASE = (0.018, 0.022)  # of the span of the data, on the x and on the y axis
_LOGO_MAX_SHARE = 0.22  # of the span of the data, for one logo
_LOGO_THICKNESS = 0.18  # of the span of the data on the y axis, for both kinds of logo
_LOGO_OVERLAP = 0.5  # how much of a logo may lie over the data (behind the points)
_LOGO_GAP = 0.012  # between a logo and the edge of the plot, as a share of the span


def _check_motifs(motifs: object, n_components: int) -> dict[tuple[int, str], np.ndarray]:
    """{'PC_1_pos': matrix, ...} -> {(1, 'pos'): matrix, ...}, with everything checked."""
    if not isinstance(motifs, Mapping):
        raise TypeError(
            f"motifs must be a dict of name -> probability matrix, not {type(motifs).__name__}."
        )
    found = {}
    for name, pwm in motifs.items():
        match = _MOTIF_NAME.fullmatch(str(name))
        if match is None:
            raise ValueError(
                f"motifs: the name {name!r} must look like 'PC_1_pos' or 'PC_1_neg': the "
                "component number and the end of the axis. A motif without a sign cannot be "
                "placed; make the motifs with signed=True."
            )
        component = int(match[1])
        if not 1 <= component <= n_components:
            raise ValueError(
                f"motifs: {name!r} is for component {component}, but the model has "
                f"{n_components} components."
            )
        try:
            found[(component, match[2])] = _probabilities(pwm)
        except ValueError as error:
            raise ValueError(f"motifs[{name!r}]: {error}") from error
    return found


def _locator(ax: Axes, axis: int, pos: bool, length: float, gap: float, thick: float):
    """Where a logo goes, worked out at draw time, when the limits are final.

    Sizes are in data units. The logo stands on the line through the origin (kept inside
    the plot), at the end of the axis that its side belongs to.
    """

    def locate(_small: Axes, _renderer: object) -> Bbox:
        (x0, x1), (y0, y1) = ax.get_xlim(), ax.get_ylim()
        if axis == 1:
            bottom = y1 - gap - length if pos else y0 + gap
            right = min(max(0.0, x0 + thick), x1)
            corners = [(right - thick, bottom), (right, bottom + length)]
        else:
            left = x1 - gap - length if pos else x0 + gap
            base = min(max(0.0, y0), y1 - thick)
            corners = [(left, base), (left + length, base + thick)]
        (left_px, low_px), (right_px, high_px) = ax.transData.transform(corners)
        box = Bbox([[left_px, low_px], [right_px, high_px]])
        return box.transformed(ax.figure.transFigure.inverted())

    return locate


def _draw_logos(ax: Axes, pair: tuple[int, int], found: dict[tuple[int, str], np.ndarray]) -> None:
    """Logos of the motifs of the two components of a panel, on the axes through the origin.

    Positive scores are to the right and at the top, negative ones to the left and at the
    bottom, so the ``pos`` motif of a component goes at that end of its axis, with an arrowhead.
    The logos are sized in data units. Half of each may lie over the data, behind the points, and
    the limits are widened at those ends for the other half, so the plot stays as large as it can.
    """
    wanted = [
        (axis, side, found[(component, side)])
        for axis, component in enumerate(pair)
        for side in ("neg", "pos")
        if (component, side) in found
    ]
    if not wanted:
        return

    spans = (np.ptp(ax.get_xlim()), np.ptp(ax.get_ylim()))
    gap = [_LOGO_GAP * span for span in spans]
    thick = _LOGO_THICKNESS * spans[1]
    along = {
        (axis, side): min(_LOGO_SHARE_PER_BASE[axis] * len(pwm), _LOGO_MAX_SHARE) * spans[axis]
        for axis, side, pwm in wanted
    }
    # Room for the logos. The aspect is fixed on the data limits, so that is where it goes:
    # a point beyond the current end of each axis that has a logo at that end.
    (x0, x1), (y0, y1) = ax.dataLim.intervalx, ax.dataLim.intervaly
    middle = ((x0 + x1) / 2, (y0 + y1) / 2)
    room = []
    for (axis, side), length in along.items():
        beyond = (1 - _LOGO_OVERLAP) * length + gap[axis]
        low, high = ((x0, x1), (y0, y1))[axis]
        end = high + beyond if side == "pos" else low - beyond
        room.append((end, middle[1]) if axis == 0 else (middle[0], end))
    ax.update_datalim(room)
    ax.set_autoscale_on(True)
    ax.autoscale_view()
    ax.set_aspect("equal", adjustable="datalim")

    sign = {"pos": "+", "neg": "\u2212"}
    arrow = {"arrowstyle": "-|>", "color": "#8c8c8c", "lw": 1.3, "shrinkA": 0, "shrinkB": 0}
    for axis, side, pwm in wanted:
        vertical, pos = axis == 1, side == "pos"
        length = along[(axis, side)]

        small = ax.inset_axes((0, 0, 1, 1))
        small.set_zorder(1.5)  # above the grid and the axes, behind the samples and the arrows
        small.set_axes_locator(_locator(ax, axis, pos, length, gap[axis], thick))
        logo(pwm, small, vertical=vertical, ticks=False)

        # an arrowhead on the axis, along the baseline of the logo, and which end it is
        # (in the coordinates of the logo: x runs along a horizontal one, y along a vertical one)
        tail, tip = ((1, 0), (1, 1)) if vertical else ((0, 0), (1, 0))
        if not pos:
            tail, tip = tip, tail
        small.annotate(
            "", tip, tail, xycoords="axes fraction", textcoords="axes fraction",
            annotation_clip=False, arrowprops=arrow,
        )  # fmt: skip
        small.annotate(
            f"PC{pair[axis]} {sign[side]}", tip, xycoords="axes fraction", color="#666666",
            fontsize=8, textcoords="offset points", annotation_clip=False,
            xytext=(5, -2 if pos else 2) if vertical else (-2 if pos else 2, -4),
            ha="left" if vertical or not pos else "right",
            va=("top" if pos else "bottom") if vertical else "top",
        )  # fmt: skip


# --------------------------------------------------------------------------- drawing
def _arrows(
    ax: Axes,
    M: np.ndarray,
    labels: Sequence[object],
    color: str,
    ref: float,
    fill: float,
    n: int | None,
) -> tuple[np.ndarray, list, np.ndarray]:
    """Draw the n longest rows of M as labelled arrows, rescaled so the longest reaches fill * ref.

    Returns the tips, the text objects and the labels of the arrows drawn.
    """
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
    return tips, texts, np.asarray(labels)[top]


def project_samples(X: ArrayLike | None, A: ArrayLike, Y: ArrayLike) -> np.ndarray:
    """Scores of the samples (columns of ``Y``) on the components of a fitted model.

    Least-squares regression of every sample's expression on the gene scores ``Z = X @ A``
    of the components, ``B_Y = (Z'Z)^-1 Z'Y`` (components x samples). ``X`` and ``Y`` must be
    prepared exactly as for the fit, genes in the same order. With ``X=None`` the features are
    the rows of ``Y`` themselves (plain PCA: ``Z = A``).
    """
    A = np.asarray(A, float)
    Z = A if X is None else np.asarray(X, float) @ A
    return np.linalg.lstsq(Z, np.asarray(Y, float), rcond=None)[0]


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
    tfs: Sequence[str] | int | bool | None = None,
    n_features: int = 10,
    palette: str | dict | None = None,
    size_range: tuple[float, float] = (35, 250),
    arrow_fill: float = 0.65,
    components: Sequence[tuple[int, int]] = ((1, 2),),
    motifs: Mapping[str, ArrayLike] | None = None,
    residuals: pd.DataFrame | None = None,
    X: pd.DataFrame | None = None,
    group_by: str | Sequence[str] | None = None,
    spider: bool = True,
    trajectory: str | None = None,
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
        Expression, genes x samples, centered as it was for the fit (for ``select_terms``, its
        first output). Needed for ``tfs`` and for ``residuals``. ``SparseRDA`` makes ``B`` from
        ``G = Y'Z`` as ``B' = G (G'G)^(-1/2)`` (orthonormal rows); that same map is applied to
        the residuals, so ``Y`` must be the matrix the model was fitted on. A warning is raised
        if ``B`` is not what this gives for (``X``, ``A``, ``Y``).
    tfs : list of str, int or True, optional
        Genes (rows of ``Y``) to draw as blue arrows on every panel; a number n: the n genes
        with the longest arrow on each panel; or ``True``: on each panel, the genes of ``Y``
        named like the red arrows drawn there (the features with the longest arrows in ``A``).
        Names missing from ``Y`` get no blue arrow. ``False`` is the same as ``None``.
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
    motifs : dict, optional
        Sequence logos for the ends of the axes: ``{"PC_1_pos": matrix, "PC_1_neg": matrix, ...}``
        with a probability matrix (positions x 4, for A, C, G, T) per entry, as made by
        ``generate_PWMs_from_A(..., signed=True)``. On each panel, the motif of the positive
        side of a component sits on its axis at the right end of the x-axis (or the top of the
        y-axis), with an arrowhead, and that of the negative side at the left end (or the
        bottom). Components without a motif are left empty.
    residuals : DataFrame, optional
        Residuals to show as a spider, genes x samples, e.g. the second output of
        ``select_terms``. Each sample is then drawn twice: the fitted point (its score in
        ``B``) and a small dim point at fitted + residual, joined by a thin line. The residual's
        scores are ``E'Z W``, with ``Z = X @ A`` and the map ``W`` that the model applies to get ``B``
        (see ``Y``).
    X : DataFrame, optional
        The feature matrix the model was fitted with, genes x features (columns = the index of
        ``A``). Only used to project the dim points. Its columns are centred over the genes here,
        as the model does; if the model also rescaled ``X`` (e.g. ``standardize_x=True``), pass
        the rescaled matrix.
    group_by : str or list of str, optional
        Columns of ``meta`` (a list, or ``"treatment:time"``) that define groups of samples.
        Each group is drawn as one large marker at the mean of its samples' scores, with the
        samples as small dim points joined to it. ``color``, ``shape`` and ``size`` must be
        constant within a group. Without ``group_by`` every sample is its own group.
    spider : bool, default True
        Draw the thin lines from the dim points to their group marker.
    trajectory : str, optional
        One of the ``group_by`` columns (e.g. ``"time"``). Group markers that share all the
        other ``group_by`` values are joined in the order of this column, with an arrowhead.

    Returns
    -------
    fig : Figure
    axes : ndarray of Axes
        One per panel. The legends sit to the right of the last one.

    Examples
    --------
    >>> fig, axes = mc.triplot(A, B, meta, variance_explained, color="treatment")
    >>> fig.savefig("triplot.pdf")

    Residuals around a treatment-only fit, as a spider per treatment:

    >>> Y_fit, resid = mc.select_terms(Y, meta, "treatment")
    >>> # ... fit the model on (X, Y_fit) ...
    >>> fig, axes = mc.triplot(A, B, meta, ve, color="treatment",
    ...                        X=X, residuals=resid, group_by="treatment")
    """
    # ---- check what came in
    A = _frame("A", A, "features x components")
    B = _frame("B", B, "components x samples")
    meta = _frame("meta", meta, "one row per sample")
    pct = np.asarray(variance_explained, float)
    # if X is present, make sure is centered
    X = X - X.mean(axis=0) if X is not None else None
    Y = Y - Y.mean(axis=0) if Y is not None else None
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

    found = _check_motifs(motifs, len(pct)) if motifs is not None else {}

    if isinstance(group_by, str):
        group_by = group_by.split(":")
    group_by = list(group_by) if group_by is not None else None
    if group_by is not None:
        absent = [c for c in group_by if c not in meta.columns]
        if absent:
            raise ValueError(
                f"group_by columns {absent} are not columns of meta. "
                f"Columns: {_examples(list(meta.columns), 8)}."
            )
    if trajectory is not None and (group_by is None or trajectory not in group_by):
        raise ValueError("trajectory must be one of the group_by columns.")
    if (residuals is None) != (X is None):
        raise ValueError(
            "residuals and X go together: the residuals are projected on the components "
            "through the gene scores X @ A."
        )
    if residuals is not None and Y is None:
        raise ValueError(
            "residuals needs Y (the fitted expression the model was fitted on, e.g. the first "
            "output of select_terms): Y gives the map the model uses to make B (B' = Y'Z (Z'Y Y'Z)^(-1/2)), which is applied to the residuals."
        )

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

    # tfs=True: blue arrows for the genes of Y named like the red arrows of each panel.
    # (bool is a subclass of int, so it has to be told apart before the number case.)
    follow = isinstance(tfs, (bool, np.bool_)) and bool(tfs)
    if isinstance(tfs, (bool, np.bool_)):
        tfs = True if follow else None

    n_tfs: int | None = None
    if tfs is not None:
        if isinstance(tfs, str):
            raise TypeError(
                f"tfs must be a list of gene names, a number or True, not the string {tfs!r}."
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
        if follow:
            if n_features == 0:
                raise ValueError(
                    "tfs=True draws the genes named like the red arrows, but n_features=0 draws none."
                )
            wanted = set(A.index[(A.to_numpy(float) != 0).any(axis=1)])
            rows = [gene for gene in Y.index if gene in wanted]
            if not rows:
                raise ValueError(
                    "tfs=True: no feature of A (with a non-zero weight) is in the index of Y."
                )
        elif isinstance(tfs, (int, np.integer)):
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
        # .loc[...] returns every row of a repeated label: the scores would not match the names
        repeated = pd.Index(rows).intersection(Y.index[Y.index.duplicated()])
        if len(repeated):
            raise ValueError(
                f"{len(repeated)} genes have a duplicated name in the index of Y, for example "
                f"{_examples(list(repeated))}. Make them unique first, e.g. "
                "Y = Y[~Y.index.duplicated()]."
            )

    # ---- numbers to draw
    S = B.to_numpy(float).T  # sample scores (samples x components)
    meta = meta.loc[B.columns].copy()

    # residual scores, mapped like B
    R = None
    if residuals is not None:
        residuals = _frame("residuals", residuals, "genes x samples")
        X = _frame("X", X, "genes x features")
        lacking = B.columns.difference(residuals.columns)
        if len(lacking):
            raise ValueError(
                f"{len(lacking)} samples of B are not columns of residuals, for example "
                f"{_examples(list(lacking))}."
            )
        lacking = A.index.difference(X.columns)
        if len(lacking):
            raise ValueError(
                f"{len(lacking)} features of A are not columns of X, for example "
                f"{_examples(list(lacking))}."
            )
        if not (X.index.is_unique and residuals.index.is_unique):
            raise ValueError("X and residuals need unique gene names in their index.")
        Yf = _frame("Y", Y, "genes x samples")
        lacking = B.columns.difference(Yf.columns)
        if len(lacking):
            raise ValueError(
                f"{len(lacking)} samples of B are not columns of Y, for example "
                f"{_examples(list(lacking))}."
            )
        if not Yf.index.is_unique:
            raise ValueError("Y needs unique gene names in its index.")
        genes = residuals.index[residuals.index.isin(X.index) & residuals.index.isin(Yf.index)]
        if not len(genes):
            raise ValueError("residuals, X and Y have no gene in common.")
        if len(genes) < len(residuals.index):
            warnings.warn(
                f"{len(residuals.index) - len(genes)} genes of residuals are not in X and Y "
                "and are ignored for the projection."
            )
        Z = X.loc[genes, A.index].to_numpy(float) @ A.to_numpy(float)
        Z = Z - Z.mean(axis=0, keepdims=True)  # the model centres X over genes; so must this
        E = residuals.loc[genes, B.columns].to_numpy(float)
        F = Yf.loc[genes, B.columns].to_numpy(float)
        if not (np.isfinite(Z).all() and np.isfinite(E).all() and np.isfinite(F).all()):
            raise ValueError("X @ A, Y and residuals must be finite.")
        # SparseRDA gets B from the polar factor of G = Y'Z: B' = G (G'G)^(-1/2). Apply the same
        # linear map W = (G'G)^(-1/2) to the residuals, so that fit + residual lands where the
        # model would have put it: dots - B = E'Z W.
        G = F.T @ Z  # samples x components
        _, sv, Vt = np.linalg.svd(G, full_matrices=False)
        ok = sv > 1e-8 * max(sv.max(), 1e-300)
        W = Vt[ok].T @ np.diag(1 / sv[ok]) @ Vt[ok]
        # B is only determined where G has rank: compare on that subspace
        keep_dirs = Vt[ok].T @ Vt[ok]
        gap = np.linalg.norm(G @ W - S @ keep_dirs) / max(np.linalg.norm(S @ keep_dirs), 1e-300)
        if gap > 1e-3:
            warnings.warn(
                f"B is not the Procrustes solution for (X, A, Y) (relative difference {gap:.2g}): "
                "X or Y are not what the model was fitted on (centring, scaling such as "
                "standardize_x, genes, or the term of select_terms). The residual dots may be "
                "on the wrong scale."
            )
        R = E.T @ Z @ W  # samples x components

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
        tf_row = {gene: i for i, gene in enumerate(tf_names)}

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
    grouped = group_by is not None or R is not None  # group markers and / or residual spider
    if grouped and color is not None and not isinstance(palette, dict):
        # one colour per level, shared by the markers, dim points and lines of every group
        levels = list(meta[color].cat.categories)
        palette = dict(zip(levels, sns.color_palette(palette, len(levels))))

    def style(scale: float = 1.0) -> dict:
        out: dict = {"palette": palette} if color is not None else {"color": "#4C72B0"}
        if shape is not None:
            out["markers"] = MARKERS[: len(meta[shape].cat.categories)]
        if size is not None:
            out["sizes"] = (size_range[0] * scale, size_range[1] * scale)
        else:
            out["s"] = np.mean(size_range) * scale
        return out

    extra = style()

    if grouped:
        P = S + R if R is not None else S  # the dim points: fit + residual, samples x components
        if group_by is None:
            gid = np.arange(len(S))  # every sample is its own group
        else:
            gid, _ = pd.factorize(meta[group_by].astype(str).agg("|".join, axis=1))
        n_groups = int(gid.max()) + 1
        members = [np.flatnonzero(gid == g) for g in range(n_groups)]
        first = np.array([m[0] for m in members])
        centroids = np.array([S[m].mean(axis=0) for m in members])  # groups x components
        gmeta = meta.iloc[first]
        for column in (color, shape, size):
            if column is not None and group_by is not None:
                values = meta[column].astype(str).to_numpy()
                if any(len(set(values[m])) > 1 for m in members):
                    raise ValueError(
                        f"{column!r} is not constant within the groups of group_by={group_by}: "
                        f"add it to group_by, or colour/shape/size by a column that is."
                    )
        if color is not None:
            sample_colors = [palette[v] for v in meta[color]]
        else:
            sample_colors = ["#4C72B0"] * len(meta)
        group_colors = [sample_colors[i] for i in first]
        paths = []  # groups to join, in the order of the trajectory column
        if trajectory is not None:
            rank = {str(v): i for i, v in enumerate(_levels(meta[trajectory]))}
            other = [c for c in group_by if c != trajectory]
            keys = (
                gmeta[other].astype(str).agg("|".join, axis=1).to_numpy()
                if other
                else np.array([""] * n_groups)
            )
            for key in pd.unique(keys):
                chain = [g for g in range(n_groups) if keys[g] == key]
                chain.sort(key=lambda g: rank[str(gmeta[trajectory].iloc[g])])
                if len(chain) > 1:
                    paths.append(chain)
        big = 2.0 if group_by is not None else 1.0  # group markers are larger than samples

    def draw_groups(ax: Axes, cols: list[int]) -> np.ndarray:
        """Spider lines, dim points, trajectories and group markers; returns all the points."""
        cen, dots = centroids[:, cols], P[:, cols]
        if spider:
            segments = [[dots[i], cen[gid[i]]] for i in range(len(dots))]
            ax.add_collection(
                LineCollection(
                    segments,
                    colors=to_rgba_array(sample_colors, 0.35),
                    linewidths=0.7,
                    zorder=1.5,
                )
            )
        sns.scatterplot(
            data=meta.assign(x=dots[:, 0], y=dots[:, 1]), x="x", y="y", ax=ax, legend=False,
            alpha=0.4, linewidth=0, zorder=1.8, **aes, **style(0.5),
        )  # fmt: skip
        for chain in paths:
            ax.plot(cen[chain, 0], cen[chain, 1], color=group_colors[chain[0]], lw=1.4,
                    alpha=0.7, zorder=2.2)  # fmt: skip
            ax.annotate(
                "", xy=cen[chain[-1]], xytext=cen[chain[-2]], zorder=2.2,
                arrowprops={"arrowstyle": "-|>", "color": group_colors[chain[0]], "lw": 1.4,
                            "alpha": 0.9, "shrinkA": 0, "shrinkB": 0, "mutation_scale": 12},
            )  # fmt: skip
        marker_edge = {"edgecolor": "#333333", "linewidth": 1.2} if big > 1 else {
            "edgecolor": "white", "linewidth": 0.8}  # fmt: skip
        sns.scatterplot(
            data=gmeta.assign(x=cen[:, 0], y=cen[:, 1]), x="x", y="y", ax=ax,
            legend="auto" if ax is axes[-1] else False, alpha=0.9, zorder=2.5,
            **marker_edge, **aes, **style(big),
        )  # fmt: skip
        return np.vstack([cen, dots])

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
        ax.grid(color="#f0f0f0", linestyle="--", linewidth=1, zorder=0)
        ax.axhline(0, color="#d0d0d0", lw=1.2, zorder=1)
        ax.axvline(0, color="#d0d0d0", lw=1.2, zorder=1)
        if grouped:
            pts = draw_groups(ax, cols)
        else:
            pts = S[:, cols]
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
        tips, texts, shown = _arrows(ax, A_[:, cols], names, RED, ref, arrow_fill, n_features)
        if tfs is not None:
            if follow:  # only the genes named like the red arrows drawn on this panel
                idx = np.array([tf_row[g] for g in shown if g in tf_row], dtype=int)
                tf_tips, tf_texts, _ = _arrows(
                    ax, G[idx][:, cols], tf_names[idx], BLUE, ref, arrow_fill, None
                )
            else:
                tf_tips, tf_texts, _ = _arrows(
                    ax, G[:, cols], tf_names, BLUE, ref, arrow_fill, n_tfs
                )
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
        _draw_logos(ax, pair, found)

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
