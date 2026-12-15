"""Promoter representations: turn promoter sequences into a genes x features table.

    KmerRepresentation   counts of every k-mer, optionally merged by CD-HIT clustering
    PWMRepresentation    how strongly each promoter matches each motif of a MEME file

A representation takes a Series of sequences named by gene (see ``read_fasta``) and returns
a DataFrame with the same gene names as rows, ready for ``match_genes`` and the model.
"""

from __future__ import annotations

import shutil
import tempfile
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.base import BaseEstimator
from sklearn.exceptions import NotFittedError
from tqdm.auto import tqdm

from motifcompass.io import read_meme

__all__ = ["KmerRepresentation", "PWMRepresentation"]

_MAX_K = 10  # 4**10 lookup entries; a table with more than ~500k columns is unusable anyway
_WARN_BYTES = 2 * 1024**3  # warn before building a table larger than this
_CDHIT_MIN_IDENTITY = 0.8  # cd-hit-est cannot cluster below this
_CDHIT_MEMORY_MB = 20480

# Bases are numbered A=0, C=1, G=2, T=3. Then the complement of a base b is 3 - b, and the
# numeric order of k-mer codes is their alphabetical order.
_ACGT = np.frombuffer(b"ACGT", dtype=np.uint8)
_BASE_TO_CODE = np.full(256, -1, dtype=np.int8)  # -1 = not A, C, G or T
_BASE_TO_CODE[_ACGT] = np.arange(4)


# ------------------------------------------------------------------ k-mer codes
# A k-mer is stored as one integer with 2 bits per base, first base in the highest bits.
def _reverse_complement_codes(codes: np.ndarray, k: int) -> np.ndarray:
    """The code of the reverse complement of each k-mer code."""
    reverse_complement = np.zeros_like(codes)
    for position in range(k):
        base = (codes >> (2 * position)) & 3  # the base `position` places from the right
        reverse_complement |= (3 - base) << (2 * (k - 1 - position))  # complemented, mirrored
    return reverse_complement


def _kmer_table(k: int, canonical: bool) -> tuple[np.ndarray, np.ndarray]:
    """Number the k-mers that become features.

    Returns ``code_to_kmer`` (for each of the 4**k codes, the index of its k-mer) and
    ``kmer_codes`` (the code of each k-mer, ascending). With ``canonical`` a k-mer and its
    reverse complement are one k-mer: the alphabetically smaller of the two.
    """
    codes = np.arange(4**k, dtype=np.int64)
    if canonical:
        codes = np.minimum(codes, _reverse_complement_codes(codes, k))
    kmer_codes, code_to_kmer = np.unique(codes, return_inverse=True)
    return code_to_kmer.astype(np.int32), kmer_codes


def _decode(codes: np.ndarray, k: int) -> np.ndarray:
    """k-mer codes -> k-mer strings."""
    shifts = 2 * np.arange(k - 1, -1, -1)
    bases = _ACGT[(codes[:, None] >> shifts) & 3]  # (n, k) ASCII letters
    return np.ascontiguousarray(bases).view(f"S{k}").ravel().astype(str)


def _encode(sequence: str) -> np.ndarray:
    """Sequence -> base numbers (A=0, C=1, G=2, T=3, anything else -1); case is ignored."""
    letters = np.frombuffer(sequence.upper().encode("ascii", errors="replace"), dtype=np.uint8)
    return _BASE_TO_CODE[letters]


def _window_codes(bases: np.ndarray, k: int) -> np.ndarray:
    """The code of every k-long window of a sequence, skipping windows with a non-ACGT base."""
    n_windows = len(bases) - k + 1
    if n_windows <= 0:
        return np.empty(0, dtype=np.int64)
    invalid = np.concatenate(([0], np.cumsum(bases < 0)))
    clean = invalid[k:] - invalid[:-k] == 0  # no invalid base inside the window
    codes = np.zeros(n_windows, dtype=np.int64)
    for offset in range(k):
        codes = codes * 4 + bases[offset : offset + n_windows]
    return codes[clean]


# -------------------------------------------------------------------- clustering
def _word_size(identity: float, k: int) -> int:
    """CD-HIT's recommended word size (option -n) for an identity threshold, capped by k."""
    recommended = next(
        (n for t, n in ((0.90, 8), (0.88, 7), (0.85, 6), (0.80, 5)) if identity >= t), 4
    )
    return max(2, min(recommended, k - 1, 10))


def _cluster_kmers(
    kmers: np.ndarray, identity: float, both_strands: bool, n_jobs: int
) -> tuple[np.ndarray, np.ndarray]:
    """Cluster k-mers with cd-hit-est.

    Returns the cluster number of each k-mer (0, 1, 2, ... in the order of ``kmers``) and
    the representative k-mer of each cluster.
    """
    try:
        from pycdhit import cd_hit_est, read_clstr
    except ImportError as error:
        raise ImportError(
            "Clustering k-mers needs the py-cdhit package: pip install 'motifcompass[cluster]'"
        ) from error
    if shutil.which("cd-hit-est") is None:
        raise RuntimeError(
            "Clustering k-mers needs the CD-HIT program, which pip cannot install. "
            "With conda: conda install -c bioconda cd-hit"
        )

    k = len(kmers[0])
    with tempfile.TemporaryDirectory() as folder:
        fasta, output = Path(folder) / "kmers.fasta", Path(folder) / "clustered"
        fasta.write_text("".join(f">{kmer}\n{kmer}\n" for kmer in kmers))
        cd_hit_est(
            i=str(fasta),
            o=str(output),
            c=identity,
            n=_word_size(identity, k),
            d=0,  # keep the whole header: the k-mer itself
            sc=1,  # sort clusters by size
            r=int(both_strands),  # also compare against the reverse complement
            T=0 if n_jobs == -1 else n_jobs,  # 0 = all CPUs
            M=_CDHIT_MEMORY_MB,
            l=k - 1,  # the default minimum length (10) would discard every short k-mer
        )
        table = read_clstr(str(output) + ".clstr")

    cluster_of = table.set_index("identifier")["cluster"].reindex(kmers)
    if cluster_of.isna().any():
        lost = list(cluster_of.index[cluster_of.isna()])
        raise RuntimeError(f"{len(lost)} k-mers were dropped by cd-hit-est, for example {lost[:3]}")
    cluster_ids = cluster_of.to_numpy(dtype=np.int64)

    representatives = table.loc[table["is_representative"]].set_index("cluster")["identifier"]
    n_clusters = int(cluster_ids.max()) + 1
    if len(representatives) != n_clusters or not representatives.index.is_unique:
        raise RuntimeError("Could not match every cd-hit cluster to exactly one representative.")
    return cluster_ids.astype(np.int32), representatives.sort_index().to_numpy(dtype=str)


# ---------------------------------------------------------------- the representation
def _as_sequences(promoters: pd.Series | dict[str, str]) -> pd.Series:
    if isinstance(promoters, dict):
        promoters = pd.Series(promoters, dtype=object)
    if not isinstance(promoters, pd.Series):
        raise TypeError(
            "promoters must be a pandas Series of sequences named by gene "
            f"(for example from read_fasta), not {type(promoters).__name__}."
        )
    if promoters.empty:
        raise ValueError("promoters is empty.")
    if not promoters.index.is_unique:
        raise ValueError("Gene names (the index of promoters) must be unique.")
    if not all(isinstance(sequence, str) for sequence in promoters):
        raise TypeError("Every promoter must be a string.")
    return promoters


class KmerRepresentation(BaseEstimator):
    """Count the k-mers in each promoter: a genes x k-mers table.

    Counts are raw (not divided by promoter length) and cover the sequence as written, so a
    k-mer and its reverse complement are added together when ``canonical`` is true. Windows
    that contain anything other than A, C, G or T (such as N) are skipped; case is ignored.

    Parameters
    ----------
    k : int, default 6
        k-mer length, from 1 to 10. The table has 4**k columns (about half with
        ``canonical``): 2,080 for k=6, 32,896 for k=8.
    canonical : bool, default True
        Treat a k-mer and its reverse complement as one feature, named by the alphabetically
        smaller of the two. Use this when the strand of the promoter does not matter.
    min_similarity : float, optional
        Merge look-alike k-mers into one feature, so that a motif with a variable base is
        one column instead of several. CD-HIT-EST starts a group with one k-mer (its
        representative) and adds every k-mer in which at least this fraction of the bases
        match it. The value runs from 0.8 (CD-HIT's lowest) to 1.0 (merge nothing). For
        k=8, 0.8 lets a k-mer differ from the representative at one position (7 of 8 bases
        = 0.875), and 0.9 or more merges nothing; for k=10, 0.8 allows two positions.
        Groups are built around the representative, so two k-mers in one group can be less
        alike than this. A feature is named by the representative and its value is the mean
        count of the k-mers in the group. With ``canonical``, the reverse complement is
        compared as well. Needs ``pip install 'motifcompass[cluster]'`` and the CD-HIT
        program (``conda install -c bioconda cd-hit``). Default None: no merging.
    n_jobs : int, default 1
        Threads for CD-HIT (-1 = all). Counting itself is not parallel.
    progress : bool, default True
        Show a progress bar while the promoters are counted. (CD-HIT, which runs in
        ``fit`` when ``min_similarity`` is set, reports no progress.)

    Attributes
    ----------
    feature_names_ : ndarray of str
        The k-mer (or the representative k-mer of the cluster) behind each column.
    feature_of_kmer_ : Series
        For every k-mer used (the canonical ones, if ``canonical``), the feature it
        counts towards. Use it to see which k-mers a cluster contains.
    """

    def __init__(
        self,
        k: int = 6,
        canonical: bool = True,
        min_similarity: float | None = None,
        n_jobs: int = 1,
        progress: bool = True,
    ):
        self.k = k
        self.canonical = canonical
        self.min_similarity = min_similarity
        self.n_jobs = n_jobs
        self.progress = progress

    def _check_params(self) -> None:
        if isinstance(self.k, bool) or not isinstance(self.k, (int, np.integer)):
            raise TypeError(f"k must be an integer, not {self.k!r}.")
        if not 1 <= self.k <= _MAX_K:
            raise ValueError(f"k must be between 1 and {_MAX_K}, got {self.k}.")
        identity = self.min_similarity
        if identity is not None and not _CDHIT_MIN_IDENTITY <= identity <= 1.0:
            raise ValueError(
                f"min_similarity must be between {_CDHIT_MIN_IDENTITY} and 1.0 "
                f"(cd-hit-est cannot merge below {_CDHIT_MIN_IDENTITY}), got {identity}."
            )

    def fit(self, promoters: pd.Series | dict[str, str] | None = None) -> KmerRepresentation:
        """Build the list of features (and run the clustering). ``promoters`` is not used:
        the features depend only on the settings, so the same table of features is used
        for any set of promoters."""
        self._check_params()
        code_to_kmer, kmer_codes = _kmer_table(self.k, self.canonical)
        kmers = _decode(kmer_codes, self.k)

        if self.min_similarity is None:
            cluster_of_kmer = np.arange(len(kmers), dtype=np.int32)
            feature_names = kmers
        else:
            cluster_of_kmer, feature_names = _cluster_kmers(
                kmers, self.min_similarity, both_strands=self.canonical, n_jobs=self.n_jobs
            )

        self.feature_names_ = feature_names
        self.feature_of_kmer_ = pd.Series(
            feature_names[cluster_of_kmer], index=kmers, name="feature"
        )
        self._code_to_feature = cluster_of_kmer[code_to_kmer]
        self._feature_sizes = np.bincount(cluster_of_kmer, minlength=len(feature_names))
        return self

    def transform(self, promoters: pd.Series | dict[str, str]) -> pd.DataFrame:
        """Count the features in each promoter. Returns a DataFrame, genes x features."""
        if not hasattr(self, "feature_names_"):
            raise NotFittedError("Call fit first, or use fit_transform.")
        sequences = _as_sequences(promoters)
        n_features = len(self.feature_names_)

        size = len(sequences) * n_features * 8
        if size > _WARN_BYTES:
            warnings.warn(
                f"The table of {len(sequences)} genes x {n_features} features will take "
                f"about {size / 1024**3:.1f} GB. A smaller k, or min_similarity, shrinks it.",
                UserWarning,
                stacklevel=2,
            )

        counts = np.zeros((len(sequences), n_features))
        n_windows = np.zeros(len(sequences), dtype=np.int64)
        bar = tqdm(sequences, desc="Counting k-mers", unit="promoter", disable=not self.progress)
        for row, sequence in enumerate(bar):
            windows = _window_codes(_encode(sequence), self.k)
            n_windows[row] = len(windows)
            counts[row] = np.bincount(self._code_to_feature[windows], minlength=n_features)
        if self.min_similarity is not None:
            counts /= self._feature_sizes  # mean count over the k-mers of the cluster

        empty = sequences.index[n_windows == 0]
        if len(empty):
            shown = ", ".join(map(str, empty[:5])) + (", ..." if len(empty) > 5 else "")
            warnings.warn(
                f"{len(empty)} promoters have no valid {self.k}-mer (shorter than {self.k}, or "
                f"only N and other non-ACGT letters), so their rows are all zero: {shown}",
                UserWarning,
                stacklevel=2,
            )
        return pd.DataFrame(
            counts, index=sequences.index, columns=pd.Index(self.feature_names_, name="feature")
        )

    def fit_transform(self, promoters: pd.Series | dict[str, str]) -> pd.DataFrame:
        """Fit, then count the features in ``promoters``."""
        return self.fit(promoters).transform(promoters)


# ======================================================================= PWM activation
_N = 4  # base number of N, and of anything else that is not A, C, G or T
_CHUNK_BASES = 2_000_000  # promoters are scored in batches of about this many bases
_Chunk = tuple[np.ndarray, np.ndarray]  # (bases, starts), see _encode_promoters


def _encode_promoters(sequences: pd.Series) -> list[_Chunk]:
    """Cut the promoters into chunks of about ``_CHUNK_BASES`` bases, never splitting one.

    A chunk is ``(bases, starts)``: the base numbers (A=0, C=1, G=2, T=3, N=4) of its promoters
    one after the other, with an N between neighbours so that no window can run from one
    promoter into the next, and the position at which each promoter begins.
    """
    chunks: list[_Chunk] = []
    pieces: list[np.ndarray] = []
    starts: list[int] = []
    position = 0
    gap = np.array([_N], dtype=np.intp)
    for sequence in sequences:
        bases = _encode(sequence).astype(np.intp)
        bases[bases < 0] = _N
        if pieces and position + len(bases) > _CHUNK_BASES:
            chunks.append((np.concatenate(pieces), np.array(starts, dtype=np.intp)))
            pieces, starts, position = [], [], 0
        starts.append(position)
        pieces += [bases, gap]
        position += len(bases) + 1
    chunks.append((np.concatenate(pieces), np.array(starts, dtype=np.intp)))
    return chunks


def _background(chunks: list[_Chunk]) -> np.ndarray:
    """Frequencies of A, C, G, T in the promoters, made equal for the two strands (A=T, C=G)."""
    counts = np.sum([np.bincount(bases, minlength=_N + 1)[:_N] for bases, _ in chunks], axis=0)
    if counts.sum() == 0:
        raise ValueError("The promoters contain no A, C, G or T.")
    frequencies = counts / counts.sum()
    frequencies = (frequencies + frequencies[::-1]) / 2
    absent = [base for base, f in zip("ACGT", frequencies) if f == 0]
    if absent:
        raise ValueError(
            f"The promoters contain no {' or '.join(absent)}, so the background frequencies "
            "cannot be used to score motifs."
        )
    return frequencies


def _log_odds(pfm: np.ndarray, background: np.ndarray, pseudocount: float) -> np.ndarray:
    """log2 of (motif probability / background probability) for each position and base."""
    return np.log2((pfm + pseudocount * background) / (1 + pseudocount) / background)


def _window_scores(bases: np.ndarray, log_odds: np.ndarray, both_strands: bool) -> np.ndarray:
    """The score (log2 odds, motif against background) of the window starting at each position.

    -inf where the window runs past the end or contains an N. With ``both_strands`` a window
    gets the better of its forward score and its reverse-complement score.
    """
    width = len(log_odds)
    scores = np.full(len(bases), -np.inf)
    n_windows = len(bases) - width + 1
    if n_windows <= 0:
        return scores
    # table[j, b, strand]: the score of base b at motif position j (the last row is N)
    table = np.full((width, _N + 1, 2), -np.inf)
    table[:, :_N, 0] = log_odds
    table[:, :_N, 1] = log_odds[::-1, ::-1]  # reverse complement: positions and bases mirrored
    if not both_strands:
        table = table[:, :, :1]
    total = np.zeros((n_windows, table.shape[2]))
    for position in range(width):
        total += table[position][bases[position : position + n_windows]]
    scores[:n_windows] = total.max(axis=1)
    return scores


def _score_motif(
    log_odds: np.ndarray, chunks: list[_Chunk], pooling: str, both_strands: bool
) -> tuple[np.ndarray, np.ndarray]:
    """Score every promoter for one motif.

    A window with an N has activation 0 (score -inf): it adds nothing to a promoter's score
    but still counts as a window. Returns one score per promoter (-inf if no window has any
    activation) and the number of windows without an N that each promoter had.
    """
    values, counts = [], []
    for bases, starts in chunks:
        scores = _window_scores(bases, log_odds, both_strands)
        valid = np.isfinite(scores)
        n_valid = np.add.reduceat(valid, starts, dtype=np.int64)
        lengths = np.diff(np.append(starts, len(bases))) - 1  # an N follows each promoter
        n_windows = np.maximum(lengths - len(log_odds) + 1, 0)
        if pooling == "max":
            value = np.maximum.reduceat(scores, starts)
        else:  # log2 of the mean activation over all windows, masked ones counting as 0
            top = scores[valid].max() if valid.any() else 0.0  # subtracted to keep exp2 in range
            total = np.add.reduceat(np.exp2(scores - top), starts)
            mean = np.divide(total, n_windows, out=np.zeros_like(total), where=n_windows > 0)
            with np.errstate(divide="ignore"):
                value = top + np.log2(mean)
        values.append(value)
        counts.append(n_valid)
    return np.concatenate(values), np.concatenate(counts)


class PWMRepresentation(BaseEstimator):
    """How strongly each promoter matches each motif: a genes x motifs table.

    Each motif is a position weight matrix (PWM) from a MEME file. A window of the promoter
    gets a score: the log2 of how much more likely the motif is to produce that window than
    the background is. The promoter's score for the motif combines its windows (``pooling``).
    The scores are then made comparable between motifs: a score below 0 (the motif matches
    worse than chance) is set to 0, and each motif is scaled so that its lowest promoter is 0
    and its highest is 1. The scaling is learned from the promoters given to ``fit``.

    Parameters
    ----------
    motifs : str or path
        A MEME-format file (``.gz`` is fine) with the motifs, as DNA probability matrices.
        The column of each motif is named by its identifier (the first word after MOTIF).
    pooling : {"logmeanexp", "max"}, default "logmeanexp"
        How the windows of a promoter are combined. ``"logmeanexp"``: the log2 of the mean
        activation (2 to the power of the score) over all windows, so a promoter with many
        weak sites scores higher than one with a single weak site. ``"max"``: the best
        window only.
    both_strands : bool, default True
        Score each window on both strands and keep the better one.
    pseudocount : float, default 0.01
        Added to every probability of the motif (as a fraction of the background) so that
        a base the motif never shows does not give an impossible window. Must be above 0.
    n_jobs : int, default 1
        Processes used to score the motifs (-1 = all CPUs).
    progress : bool, default True
        Show a progress bar, one step per motif. Scoring takes a while with many motifs or
        long promoters.

    Attributes
    ----------
    feature_names_ : ndarray of str
        The motif ID behind each column: the first word after ``MOTIF`` in the MEME file
        (``MA0001.1``), not the TF name. Mapping IDs to names is up to you. Motifs that no
        promoter matches above chance are dropped (a column that is the same for every
        promoter cannot be scaled).
    background_ : ndarray of float
        Frequencies of A, C, G, T in the promoters given to ``fit``, equal for both strands.
    data_min_, data_max_ : Series
        The lowest and highest score of each motif in the promoters given to ``fit``.

    Notes
    -----
    Masking: a window that contains an N (or any letter other than A, C, G, T) has activation
    0, so masked sequence, such as repeats you replaced by N, contributes nothing to the score.
    The masked window still counts in the mean: a promoter that is half N scores about half
    as high as the same promoter unmasked. A promoter with no unmasked window at all (all N,
    or shorter than the motif) scores 0 for that motif and is reported in a warning.

    ``transform`` scales new promoters with the minimum and maximum seen in ``fit``, so
    their values can fall outside 0 to 1.
    """

    def __init__(
        self,
        motifs: str | Path,
        pooling: str = "logmeanexp",
        both_strands: bool = True,
        pseudocount: float = 0.01,
        n_jobs: int = 1,
        progress: bool = True,
    ):
        self.motifs = motifs
        self.pooling = pooling
        self.both_strands = both_strands
        self.pseudocount = pseudocount
        self.n_jobs = n_jobs
        self.progress = progress

    def _check_params(self) -> None:
        if self.pooling not in ("logmeanexp", "max"):
            raise ValueError(f"pooling must be 'logmeanexp' or 'max', got {self.pooling!r}.")
        if not self.pseudocount > 0:
            raise ValueError(f"pseudocount must be above 0, got {self.pseudocount}.")

    def _pooled(
        self, chunks: list[_Chunk], log_odds: list[np.ndarray]
    ) -> tuple[np.ndarray, np.ndarray]:
        """Score all promoters for all motifs: two tables, promoters x motifs."""
        jobs = Parallel(n_jobs=self.n_jobs, return_as="generator")(  # in the order of the motifs
            delayed(_score_motif)(motif, chunks, self.pooling, self.both_strands)
            for motif in log_odds
        )
        results = list(
            tqdm(
                jobs,
                total=len(log_odds),
                desc="Scoring motifs",
                unit="motif",
                disable=not self.progress,
            )
        )
        return (
            np.column_stack([scores for scores, _ in results]),
            np.column_stack([n_valid for _, n_valid in results]),
        )

    def _fit(self, sequences: pd.Series) -> np.ndarray:
        """Learn the background and the scaling; return the scores of ``sequences`` (unscaled)."""
        self._check_params()
        motifs = read_meme(self.motifs)
        chunks = _encode_promoters(sequences)
        background = _background(chunks)
        log_odds = [_log_odds(pfm, background, self.pseudocount) for pfm in motifs.values()]

        raw, n_valid = self._pooled(chunks, log_odds)
        _warn_without_window(sequences.index, n_valid == 0)
        scores = np.maximum(raw, 0.0)  # below chance counts as no match; -inf becomes 0
        low, high = scores.min(axis=0), scores.max(axis=0)
        keep = high > low
        names = np.array(list(motifs))
        if not keep.any():
            raise ValueError("No motif scores above chance in any of these promoters.")
        if not keep.all():
            dropped = names[~keep]
            warnings.warn(
                f"{len(dropped)} motifs never score above chance in these promoters and were "
                f"dropped: {_first(dropped)}",
                UserWarning,
                stacklevel=3,
            )

        self.background_ = background
        self.feature_names_ = names[keep]
        self.data_min_ = pd.Series(low[keep], index=self.feature_names_)
        self.data_max_ = pd.Series(high[keep], index=self.feature_names_)
        self._log_odds = [motif for motif, kept in zip(log_odds, keep) if kept]
        return scores[:, keep]

    def _table(self, scores: np.ndarray, genes: pd.Index) -> pd.DataFrame:
        scaled = (scores - self.data_min_.to_numpy()) / (
            self.data_max_.to_numpy() - self.data_min_.to_numpy()
        )
        return pd.DataFrame(
            scaled, index=genes, columns=pd.Index(self.feature_names_, name="feature")
        )

    def fit(self, promoters: pd.Series | dict[str, str]) -> PWMRepresentation:
        """Learn the background frequencies and each motif's scaling from ``promoters``."""
        self._fit(_as_sequences(promoters))
        return self

    def transform(self, promoters: pd.Series | dict[str, str]) -> pd.DataFrame:
        """Score ``promoters`` for every motif. Returns a DataFrame, genes x motifs."""
        if not hasattr(self, "feature_names_"):
            raise NotFittedError("Call fit first, or use fit_transform.")
        sequences = _as_sequences(promoters)
        raw, n_valid = self._pooled(_encode_promoters(sequences), self._log_odds)
        _warn_without_window(sequences.index, n_valid == 0)
        return self._table(np.maximum(raw, 0.0), sequences.index)

    def fit_transform(self, promoters: pd.Series | dict[str, str]) -> pd.DataFrame:
        """Fit on ``promoters``, then score them (the promoters are scored once)."""
        sequences = _as_sequences(promoters)
        return self._table(self._fit(sequences), sequences.index)


def _first(names: object, n: int = 5) -> str:
    names = [str(x) for x in names]  # type: ignore[attr-defined]
    return ", ".join(names[:n]) + (", ..." if len(names) > n else "")


def _warn_without_window(genes: pd.Index, missing: np.ndarray) -> None:
    """Warn about promoters with no window free of N for some motif (too short, or all N)."""
    affected = genes[missing.any(axis=1)]
    if len(affected):
        warnings.warn(
            f"{len(affected)} promoters have no window free of N for at least one motif "
            f"(shorter than the motif, or all N), so they score 0 for it: {_first(affected)}",
            UserWarning,
            stacklevel=3,
        )
