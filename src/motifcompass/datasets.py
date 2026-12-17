"""Synthetic demo data for motifcompass.

``make_demo`` builds a small, fully reproducible dataset with a known answer:
two short motifs are planted into the promoters of two gene groups, and the
expression of those groups responds to two "treatments". A correct analysis
should therefore recover the planted motifs, which also makes this a handy
fixture for tests.
"""

from __future__ import annotations

from typing import NamedTuple

import numpy as np
import pandas as pd

__all__ = ["Demo", "make_demo"]

_BASES = np.array(list("ACGT"))
_COMPLEMENT = str.maketrans("ACGT", "TGCA")

# Not palindromic, so the reverse-complement (canonical k-mer) handling is exercised.
DEFAULT_MOTIFS = {"motif_A": "GATAAGGC", "motif_B": "CACGTGTT"}


class Demo(NamedTuple):
    """Container returned by :func:`make_demo`."""

    Y: pd.DataFrame  # genes x samples, TPM-like expression
    meta: pd.DataFrame  # samples x (treatment, time)
    promoters: pd.Series  # gene -> promoter sequence
    planted: dict  # motif name -> {"consensus": str, "genes": list[str]}


def _revcomp(seq: str) -> str:
    return seq.translate(_COMPLEMENT)[::-1]


def _mutate(seq: str, rng: np.random.Generator, p_mismatch: float) -> str:
    """With probability ``p_mismatch`` change one random position of ``seq``."""
    if rng.random() >= p_mismatch:
        return seq
    chars = list(seq)
    i = int(rng.integers(len(chars)))
    chars[i] = str(rng.choice([b for b in "ACGT" if b != chars[i]]))
    return "".join(chars)


def make_demo(
    n_genes: int = 800,
    promoter_length: int = 500,
    frac_with_motif: float = 0.12,
    n_replicates: int = 3,
    motifs: dict[str, str] | None = None,
    seed: int = 0,
) -> Demo:
    """Generate promoters, expression and metadata with two planted motifs.

    Design
    ------
    * Promoters are random ACGT strings. ``motif_A`` and ``motif_B`` are planted
      (1-2 copies, random strand, at most one mismatch) into two disjoint gene groups.
    * Samples are ``treatment`` (mock, treatA, treatB) x ``time`` (1h, 6h) x replicates.
    * ``treatA`` induces the motif_A genes. ``treatB`` induces the motif_B genes and
      represses the motif_A genes. Effects grow from 1h to 6h. ``mock`` has no effect.

    Parameters
    ----------
    n_genes, promoter_length : size of the dataset.
    frac_with_motif : fraction of genes receiving each motif.
    n_replicates : replicates per treatment x time combination.
    motifs : mapping of exactly two names to equal-length ACGT consensus strings;
        the first acts as motif_A and the second as motif_B in the design above.
    seed : random seed; the output is identical for the same arguments.

    Returns
    -------
    Demo
        ``Y`` (genes x samples), ``meta`` (samples x treatment/time),
        ``promoters`` (Series indexed by gene) and ``planted`` (ground truth).
    """
    motifs = dict(motifs or DEFAULT_MOTIFS)
    if len(motifs) != 2:
        raise ValueError("motifs must contain exactly two entries")
    if len({len(m) for m in motifs.values()}) != 1:
        raise ValueError("planted motifs must have equal length")
    n_per = int(round(frac_with_motif * n_genes))
    if 2 * n_per > n_genes:
        raise ValueError("frac_with_motif is too large: groups would overlap")

    rng = np.random.default_rng(seed)
    genes = [f"GENE{i:04d}" for i in range(1, n_genes + 1)]
    (name_a, cons_a), (name_b, cons_b) = motifs.items()

    # ---------------------------------------------------------------- promoters
    codes = rng.integers(0, 4, size=(n_genes, promoter_length))
    seqs = ["".join(_BASES[row]) for row in codes]

    order = rng.permutation(n_genes)
    group = {name_a: order[:n_per], name_b: order[n_per : 2 * n_per]}
    width = len(cons_a)
    n_slots = promoter_length // width  # non-overlapping slots for planting

    for name, cons in motifs.items():
        for g in group[name]:
            n_copies = int(rng.choice([1, 2], p=[0.7, 0.3]))
            seq = seqs[g]
            for slot in rng.choice(n_slots, size=n_copies, replace=False):
                site = _mutate(cons, rng, p_mismatch=0.5)
                if rng.random() < 0.5:  # random strand
                    site = _revcomp(site)
                start = int(slot) * width
                seq = seq[:start] + site + seq[start + width :]
            seqs[g] = seq

    promoters = pd.Series(seqs, index=pd.Index(genes, name="gene"), name="sequence")

    # --------------------------------------------------------------- expression
    treatments = ["mock", "treatA", "treatB"]
    times = {"1": 0.5, "6": 1.5}  # effect size (log2) at each time point
    samples, meta_rows = [], []
    for tr in treatments:
        for t in times:
            for r in range(1, n_replicates + 1):
                samples.append(f"{tr}_{t}_rep{r}")
                meta_rows.append((tr, t))
    meta = pd.DataFrame(meta_rows, columns=["treatment", "time"], index=samples)

    in_a = np.zeros(n_genes)
    in_a[group[name_a]] = 1.0
    in_b = np.zeros(n_genes)
    in_b[group[name_b]] = 1.0
    strength = 1 + 0.3 * rng.standard_normal(n_genes)  # gene-specific response size

    baseline = rng.normal(4.0, 1.5, size=n_genes)  # log2 TPM
    log2_expr = np.empty((n_genes, len(samples)))
    for j, (tr, t) in enumerate(meta_rows):
        amp = times[t]
        if tr == "treatA":
            effect = amp * in_a
        elif tr == "treatB":
            effect = amp * (in_b - in_a)
        else:
            effect = np.zeros(n_genes)
        sample_offset = rng.normal(0, 0.1)  # library-size-like shift
        noise = rng.normal(0, 0.4, size=n_genes)
        log2_expr[:, j] = baseline + effect * strength + sample_offset + noise

    Y = pd.DataFrame(np.round(2.0**log2_expr, 3), index=pd.Index(genes, name="gene"), columns=samples)

    planted = {
        name: {"consensus": cons, "genes": sorted(genes[g] for g in group[name])}
        for name, cons in motifs.items()
    }
    return Demo(Y=Y, meta=meta, promoters=promoters, planted=planted)