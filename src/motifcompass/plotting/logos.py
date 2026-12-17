"""Sequence logos of motifs."""

from __future__ import annotations

from functools import lru_cache

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.font_manager import FontProperties
from matplotlib.patches import PathPatch
from matplotlib.path import Path
from matplotlib.textpath import TextPath
from matplotlib.transforms import Affine2D
from numpy.typing import ArrayLike

__all__ = ["logo"]

COLORS = {"A": "#2E9B4B", "C": "#2B5FA5", "G": "#F2A93B", "T": "#CC3340"}
_FONT = FontProperties(family="DejaVu Sans", weight="bold")
_LETTER_WIDTH = 0.96  # of the width of one position, so that neighbours do not touch


@lru_cache(maxsize=4)
def _glyph(base: str) -> Path:
    """The outline of a letter, stretched to fill the unit square."""
    path = TextPath((0, 0), base, size=1, prop=_FONT)
    box = path.get_extents()
    stretch = Affine2D().translate(-box.x0, -box.y0).scale(1 / box.width, 1 / box.height)
    return stretch.transform_path(path)


def _probabilities(pwm: ArrayLike) -> np.ndarray:
    matrix = np.asarray(pwm, dtype=float)
    if matrix.ndim != 2 or matrix.shape[0] == 0 or matrix.shape[1] != 4:
        raise ValueError(
            "pwm must have one row per position and 4 columns (A, C, G, T), "
            f"but its shape is {matrix.shape}."
        )
    if not np.isfinite(matrix).all() or (matrix < 0).any():
        raise ValueError("pwm must hold probabilities: finite and not negative.")
    totals = matrix.sum(axis=1)
    if not np.allclose(totals, 1.0, atol=0.01):
        raise ValueError("every row of pwm must sum to 1.")
    return matrix / totals[:, None]


def logo(
    pwm: ArrayLike, ax: Axes | None = None, *, vertical: bool = False, ticks: bool = True
) -> Axes:
    """Draw a motif as a sequence logo.

    Each position is a stack of letters. The height of the stack is the information of the
    position, in bits (2 for a position that is always the same base, 0 for equal chances),
    and each letter takes its share of it, the most frequent one on top.

    Parameters
    ----------
    pwm : array-like
        Probabilities with one row per position and the columns A, C, G, T, such as the motifs
        returned by :func:`read_meme`.
    ax : Axes, optional
        Where to draw. By default a new figure.
    vertical : bool, default False
        Turn the logo a quarter turn counter-clockwise, so that it reads from the bottom to the
        top and its baseline is on the right. It has no axes. For labelling a y-axis.
    ticks : bool, default True
        Show the bits axis and the position numbers. Horizontal logos only.

    Returns
    -------
    Axes
    """
    matrix = _probabilities(pwm)
    length = len(matrix)
    if ax is None:
        size = (2.2, 1.6 + 0.25 * length) if vertical else (1.6 + 0.25 * length, 2.2)
        _, ax = plt.subplots(figsize=size, layout="constrained")

    information = np.clip(
        2 + np.sum(matrix * np.log2(np.where(matrix > 0, matrix, 1)), axis=1), 0, 2
    )
    for position, (row, bits) in enumerate(zip(matrix, information)):
        bottom = 0.0
        for base in np.argsort(row):  # the most frequent letter ends up on top
            height = row[base] * bits
            if height < 1e-3:
                continue
            letter = "ACGT"[base]
            placed = Affine2D().scale(_LETTER_WIDTH, height)
            placed = placed.translate(position + (1 - _LETTER_WIDTH) / 2, bottom)
            if vertical:
                placed = placed.rotate_deg(90)  # (x, y) -> (-y, x)
            ax.add_patch(
                PathPatch(placed.transform_path(_glyph(letter)), fc=COLORS[letter], ec="none")
            )
            bottom += height

    if vertical:
        ax.set_xlim(-2, 0)
        ax.set_ylim(0, length)
        ax.axis("off")
    else:
        ax.set_xlim(0, length)
        ax.set_ylim(0, 2)
        if ticks:
            ax.set_yticks([0, 1, 2])
            ax.set_ylabel("bits")
            ax.set_xticks(np.arange(length) + 0.5, np.arange(1, length + 1))
            ax.tick_params(length=2)
            for side in ("top", "right"):
                ax.spines[side].set_visible(False)
        else:
            ax.axis("off")
    return ax
