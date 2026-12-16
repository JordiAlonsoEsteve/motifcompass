"""Reading the two bioinformatics file formats, and aligning genes.

read_fasta   gene -> sequence    (input of the representations)
read_meme    motif -> matrix     (input of PWMRepresentation)
match_genes  keep the genes that X and Y share, in the same order
"""

from __future__ import annotations

import gzip
import os
import re
import warnings
from collections.abc import Mapping
from pathlib import Path
from typing import IO, Union

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike

PathLike = Union[str, "os.PathLike[str]"]

__all__ = ["match_genes", "read_fasta", "read_meme"]


# ----------------------------------------------------------------------- helpers
def _open(path: PathLike) -> IO[str]:
    """Open a text file for reading; ``.gz`` files are decompressed on the fly."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"File not found: {path}")
    if path.suffix == ".gz":
        return gzip.open(path, "rt", encoding="utf-8-sig")
    return open(path, "rt", encoding="utf-8-sig")  # utf-8-sig drops the BOM Excel adds


def _preview(names: object, n: int = 5) -> str:
    """'a, b, c, ... (12 in total)' for error messages."""
    names = [str(x) for x in names]  # type: ignore[attr-defined]
    text = ", ".join(names[:n])
    return text + (f", ... ({len(names)} in total)" if len(names) > n else "")


# ------------------------------------------------------------------------- FASTA
def read_fasta(path: PathLike) -> pd.Series:
    """Read promoter sequences as a Series: gene name -> sequence.

    The gene name is the first word of each header, so ``>AT1G01010 promoter chr1:3631``
    becomes ``AT1G01010``. Sequences may span several lines. They are returned exactly as
    written (no case change); the representations deal with case and unknown letters.

    Duplicate gene names, empty sequences and text before the first header are errors.
    ``.gz`` files are read directly.
    """
    names: list[str] = []
    chunks: list[list[str]] = []
    with _open(path) as handle:
        for line_number, raw in enumerate(handle, start=1):
            line = raw.strip()
            if not line or line.startswith(";"):
                continue
            if line.startswith(">"):
                words = line[1:].split()
                if not words:
                    raise ValueError(f"{Path(path).name}, line {line_number}: empty header.")
                names.append(words[0])
                chunks.append([])
            else:
                if not names:
                    raise ValueError(
                        f"{Path(path).name}, line {line_number}: sequence before the first "
                        "'>' header. Is this a FASTA file?"
                    )
                chunks[-1].append("".join(line.split()))

    if not names:
        raise ValueError(f"{Path(path).name}: no sequences found.")

    index = pd.Index(names, name="gene")
    if not index.is_unique:
        repeated = index[index.duplicated()].unique()
        raise ValueError(
            f"{Path(path).name}: gene names must be unique, but these are repeated: "
            f"{_preview(repeated)}"
        )
    sequences = ["".join(c) for c in chunks]
    empty = [n for n, s in zip(names, sequences) if not s]
    if empty:
        raise ValueError(
            f"{Path(path).name}: these genes have an empty sequence: {_preview(empty)}"
        )
    return pd.Series(sequences, index=index, name="sequence", dtype=object)


# -------------------------------------------------------------------------- MEME
_MEME_ROW = 4  # A, C, G, T


def read_meme(path: PathLike) -> dict[str, np.ndarray]:
    """Read the motifs of a MEME-format file: motif name -> probability matrix.

    Each matrix has one row per motif position and four columns, in the order A, C, G, T.
    The motif name is the first word after ``MOTIF``. Only DNA (``alength= 4``) and
    ``letter-probability matrix`` blocks are supported; rows must sum to 1 (within 0.01).
    """
    name_of_file = Path(path).name
    with _open(path) as handle:
        lines = handle.read().splitlines()

    motifs: dict[str, np.ndarray] = {}
    declared: list[str] = []
    current: str | None = None
    i = 0
    while i < len(lines):
        line = lines[i].strip()
        i += 1
        if line.startswith("ALPHABET"):
            letters = line.split("=", 1)[-1].replace(" ", "")
            if letters != "ACGT":
                raise ValueError(f"{name_of_file}: only the DNA alphabet ACGT is supported.")
        elif line.startswith("MOTIF"):
            words = line.split()
            if len(words) < 2:
                raise ValueError(f"{name_of_file}: a MOTIF line has no name.")
            current = words[1]
            if current in declared:
                # raise ValueError(f"{name_of_file}: motif name {current!r} is used twice.")
                # rather we just ignore the second declaration, because MEME files sometimes have duplicates.
                warnings.warn(
                    f"{name_of_file}: motif name {current!r} is used twice. Ignoring the second declaration.",
                    UserWarning,
                    stacklevel=2,
                )
            else:
                declared.append(current)
        elif line.startswith("letter-probability matrix"):
            if current is None:
                raise ValueError(f"{name_of_file}: a matrix appears before any MOTIF line.")
            alength = re.search(r"alength=\s*(\d+)", line)
            if alength and int(alength.group(1)) != _MEME_ROW:
                raise ValueError(
                    f"{name_of_file}, motif {current!r}: only alength= 4 is supported."
                )
            width = re.search(r"\bw=\s*(\d+)", line)

            rows: list[list[float]] = []
            while i < len(lines):
                parts = lines[i].split()
                if len(parts) != _MEME_ROW:
                    break
                try:
                    rows.append([float(p) for p in parts])
                except ValueError:
                    break
                i += 1

            if not rows:
                raise ValueError(f"{name_of_file}, motif {current!r}: the matrix is empty.")
            if width and int(width.group(1)) != len(rows):
                raise ValueError(
                    f"{name_of_file}, motif {current!r}: the header says w= {width.group(1)} "
                    f"but {len(rows)} rows follow."
                )
            matrix = np.array(rows, dtype=float)
            if (matrix < 0).any() or not np.allclose(matrix.sum(axis=1), 1.0, atol=0.01):
                raise ValueError(
                    f"{name_of_file}, motif {current!r}: rows must be probabilities that sum to 1."
                )
            motifs[current] = matrix

    if not declared:
        raise ValueError(f"{name_of_file}: no MOTIF found. Is this a MEME-format file?")
    missing = [m for m in declared if m not in motifs]
    if missing:
        raise ValueError(
            f"{name_of_file}: no 'letter-probability matrix' for motif(s): {_preview(missing)}"
        )
    return motifs


def write_meme(motifs: Mapping[str, ArrayLike | pd.DataFrame], path: PathLike) -> None:
    """Write motifs to a MEME-format file, the inverse of :func:`read_meme`.

    Parameters
    ----------
    motifs : dict
        Motif name -> probability matrix with one row per position and four columns in the
        order A, C, G, T (what :func:`read_meme` and ``motifs_from_loadings`` return). A
        DataFrame is also fine if its columns are named A, C, G and T, in any order.
        Each row must sum to 1 (within 0.01, as :func:`read_meme` requires).
    path : str or path
        Where to write the file. An existing file is overwritten.

    The file has the uniform background (0.25 for each letter) that MEME-suite tools such as
    TOMTOM expect, and both strands. Probabilities are written with six decimals.
    """
    if not isinstance(motifs, Mapping):
        raise TypeError(
            "motifs must be a dict of motif name -> probability matrix, "
            f"not {type(motifs).__name__}."
        )
    if not motifs:
        raise ValueError("There are no motifs to write.")

    matrices: dict[str, np.ndarray] = {}
    for name, matrix in motifs.items():
        if not isinstance(name, str) or not name or name != "".join(name.split()):
            raise ValueError(
                f"Motif names must be non-empty text without spaces (read_meme takes the first "
                f"word after MOTIF as the name), but got {name!r}."
            )
        if isinstance(matrix, pd.DataFrame):
            if sorted(map(str, matrix.columns)) != list("ACGT"):
                raise ValueError(
                    f"Motif {name!r}: a DataFrame needs the columns A, C, G and T, "
                    f"but has {_preview(matrix.columns)}."
                )
            matrix = matrix[["A", "C", "G", "T"]]
        values = np.asarray(matrix, dtype=float)
        if values.ndim != 2 or values.shape[0] == 0 or values.shape[1] != _MEME_ROW:
            raise ValueError(
                f"Motif {name!r}: the matrix must have one row per position and 4 columns "
                f"(A, C, G, T), but its shape is {values.shape}."
            )
        if not np.isfinite(values).all() or (values < 0).any():
            raise ValueError(f"Motif {name!r}: probabilities must be finite and not negative.")
        if not np.allclose(values.sum(axis=1), 1.0, atol=0.01):
            raise ValueError(f"Motif {name!r}: every row must sum to 1.")
        matrices[name] = values

    lines = [
        "MEME version 4",
        "",
        "ALPHABET= ACGT",
        "",
        "strands: + -",
        "",
        "Background letter frequencies",
        "A 0.25 C 0.25 G 0.25 T 0.25",
        "",
    ]
    for name, values in matrices.items():
        lines.append(f"MOTIF {name}")
        lines.append(f"letter-probability matrix: alength= {_MEME_ROW} w= {len(values)}")
        lines.extend(" " + "  ".join(f"{p:.6f}" for p in row) for row in values)
        lines.append("")

    path = Path(path)
    if not path.parent.is_dir():
        raise FileNotFoundError(f"The folder {path.parent} does not exist.")
    path.write_text("\n".join(lines), encoding="utf-8")


# ----------------------------------------------------------------- aligning genes
def match_genes(X: pd.DataFrame, Y: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Keep the genes present in both X and Y, in the same order (the order of X).

    A warning says how many genes were dropped from each table, with examples, so that
    a naming mismatch (for example ``AT1G01010`` against ``AT1G01010.1``) is not silent.
    It is an error if the two tables have no gene in common.
    """
    for label, table in (("X", X), ("Y", Y)):
        if not table.index.is_unique:
            repeated = table.index[table.index.duplicated()].unique()
            raise ValueError(
                f"{label}: gene names must be unique, but these are repeated: {_preview(repeated)}"
            )

    common = X.index.intersection(Y.index, sort=False)
    if len(common) == 0:
        raise ValueError(
            "X and Y have no gene in common. "
            f"Examples of gene names in X: {_preview(X.index, 3)}; in Y: {_preview(Y.index, 3)}."
        )

    only_x = X.index.difference(common, sort=False)
    only_y = Y.index.difference(common, sort=False)
    if len(only_x) or len(only_y):
        warnings.warn(
            f"match_genes kept {len(common)} genes. "
            f"Dropped from X (not in Y): {len(only_x)}"
            f"{' (' + _preview(only_x, 3) + ')' if len(only_x) else ''}. "
            f"Dropped from Y (not in X): {len(only_y)}"
            f"{' (' + _preview(only_y, 3) + ')' if len(only_y) else ''}.",
            UserWarning,
            stacklevel=2,
        )
    return X.loc[common], Y.loc[common]
