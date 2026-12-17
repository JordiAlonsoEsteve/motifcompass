import numpy as np
import pandas as pd
from Bio import Align
from Bio.Seq import Seq


def calculate_motif_ic(pwm, background=None):
    """
    Calculates the total information content of a motif from its PWM.

    Parameters:
    ----------
    pwm : numpy.ndarray or list of lists
        A 2D array of shape (L, 4) where L is the motif length.
        Each row must sum to 1.0 (representing probabilities for A, C, G, T).
    background : list or numpy.ndarray, optional
        Background frequencies for [A, C, G, T].
        Defaults to uniform distribution [0.25, 0.25, 0.25, 0.25].

    Returns:
    -------
    float
        The total information content of the motif in bits.
    """
    pwm = np.asarray(pwm)
    L, num_alphabet = pwm.shape

    if num_alphabet != 4:
        raise ValueError("PWM must have 4 columns corresponding to A, C, G, T.")

    if background is None:
        background = np.array([0.25, 0.25, 0.25, 0.25])
    else:
        background = np.asarray(background)
        if len(background) != 4 or not np.isclose(np.sum(background), 1.0):
            raise ValueError("Background must be a distribution summing to 1 over 4 bases.")

    # To handle 0 probabilities without throwing log2(0) errors, we use a mask
    # or use np.where to evaluate only elements where pwm > 0
    # 0 * log2(0) is mathematically defined as 0 in information theory

    ic_per_position = np.zeros(L)
    for i in range(L):
        pos_freqs = pwm[i, :]
        nonzero = pos_freqs > 0

        # Calculate individual position IC: sum( P_ij * log2(P_ij / B_j) )
        ic_per_position[i] = np.sum(
            pos_freqs[nonzero] * np.log2(pos_freqs[nonzero] / background[nonzero])
        )

    # Return the sum over all positions
    total_ic = np.sum(ic_per_position)
    # divide by sqrt of length
    # total_ic = total_ic / np.sqrt(L)
    return total_ic


def _get_alingment(kmer_list, weights, treshold_increase=0.25):
    """
    Performs optimal sliding alignment on a cluster of k-mers with
    Reverse Complement awareness and coefficient weighting.

    """
    # --- 1. SET UP THE ALIGNER ---
    aligner = Align.PairwiseAligner()
    aligner.mode = "global"
    aligner.wildcard = "_"  # Treat gaps as wildcards for gapped k-mers
    # Prohibit internal gaps to prevent "breaking" k-mers
    aligner.internal_insertion_score = -100
    aligner.internal_deletion_score = -100

    # Requires at least 1 overlap. To prevent trivial non-overlapping alingments
    aligner.end_insertion_score = -0.2
    aligner.end_deletion_score = -0.2

    # --- 2. SELECT ANCHOR (Highest Weight) ---
    anchor_idx = np.argmax(weights)
    anchor = str(kmer_list[anchor_idx])
    self_score = aligner.align(anchor, anchor)[0].score
    # Profile stores: {position: {base: sum_of_weights}}
    profile = {}
    # --- 3. ALIGN AND MAP TO PROFILE (Strand-Aware) ---
    for seq_str, w in zip(kmer_list, weights):
        seq_obj = Seq(str(seq_str))
        # Check Forward and Reverse Complement
        variants = [str(seq_obj), str(seq_obj.reverse_complement())]

        best_variant = variants[0]
        best_shift = 0
        max_score = -float("inf")

        for variant in variants:
            try:
                alignments = aligner.align(anchor, variant)
                if alignments:
                    aln = alignments[0]
                    # Check if there's an actual alignment path
                    if len(aln.aligned) > 0 and len(aln.aligned[0]) > 0 and aln.score > max_score:
                        max_score = aln.score
                        t_indices, q_indices = aln.aligned
                        # Shift = Target start - Query start
                        best_shift = t_indices[0][0] - q_indices[0][0]
                        best_variant = variant
            except (IndexError, ValueError):
                print("Error!")
                continue
        if max_score < treshold_increase * self_score:
            continue
        # Map the chosen variant to the weighted profile
        for i, base in enumerate(best_variant):
            pos = i + best_shift
            if pos not in profile:
                profile[pos] = {"A": 0.0, "C": 0.0, "G": 0.0, "T": 0.0}

            b = base.upper()
            if b in "ACGT":
                profile[pos][b] += w
            else:
                # Handle 'N' by distributing weight equally
                for canonical in "ACGT":
                    profile[pos][canonical] += w / 4

    # --- 4. CALCULATE PPM ---
    sorted_positions = sorted(profile.keys())
    bases = ["A", "C", "G", "T"]
    n_pos = len(sorted_positions)

    ppm_matrix = np.zeros((n_pos, 4))
    coverage = np.zeros(n_pos)

    for idx, pos in enumerate(sorted_positions):
        for b_idx, base in enumerate(bases):
            # Sum of weights + pseudocount
            ppm_matrix[idx, b_idx] = profile[pos][base]

        # Coverage here is the sum of weights at this position
        coverage[idx] = sum(profile[pos].values())

    consensus_seq = "".join([bases[np.argmax(row)] for row in ppm_matrix])

    # Normalize to probabilities
    ppm_matrix = ppm_matrix / ppm_matrix.sum(axis=1, keepdims=True)

    # --- 5. GENERATE OUTPUTS ---
    consensus_list = [bases[np.argmax(row)] for row in ppm_matrix]
    consensus_seq = "".join(consensus_list)

    return consensus_seq, ppm_matrix, coverage


def generate_PWMs_from_A(
    A_motif: pd.DataFrame, ic_threshold=10, signed=False, threshold_increase=0.25
) -> dict:
    """Turn the k-mer loadings of a fitted model into one sequence motif per component.

    The model gives every k-mer a loading on each component, and a sparse model gives a non-zero
    loading to only a few of them. Those k-mers are fragments of the same underlying binding site:
    shifted by a base or two, read from the other strand, or differing at one variable position.
    This function reassembles them into a single motif by anchored, strand-aware alignment.
    The k-mer with the strongest loading is the anchor, and every other k-mer is slid along it, 
    in both orientations, to the shift where it overlaps best. The aligned k-mers then vote for the
    base at each position, each with a weight equal to its loading, and the votes become a 
    position probability matrix.

    For each component (column of ``A_motif``):

    1. Keep the k-mers with a non-zero loading. With ``signed=True`` the positive and the
       negative k-mers are handled separately, so one component can give two motifs.
    2. Take the k-mer with the largest absolute loading as the anchor.
    3. Align every other k-mer to the anchor. Both the k-mer and its reverse complement
       are tried and the better one is kept. Gaps inside a k-mer are not allowed, but a
       k-mer may hang over the ends of the anchor, so a motif can be longer than k. A
       k-mer that aligns poorly (see ``threshold_increase``) is ignored.
    4. At each position, add up the absolute loadings of the bases that fall there and
       divide by the total. K-mers with larger loadings count for more. This gives a
       position probability matrix: each row sums to 1.
    5. Compute the total information content of the matrix (in bits, against a uniform
       background of 0.25 per base) and keep the motif only if it is above
       ``ic_threshold``.

    Parameters
    ----------
    A_motif : DataFrame
        Loadings of the k-mers on the components, usually the ``A_`` attribute of a fitted
        model. Rows are named by the k-mer (a string of A, C, G, T), columns are the
        components. Must not be empty. A component whose loadings are all zero is skipped.
    ic_threshold : float, default 10
        Minimum total information content of a motif, in bits. A position that is always
        the same base contributes 2 bits and a position with no preference contributes 0,
        so the most a motif of length L can reach is 2 * L bits; 10 bits is about five
        fully conserved positions. The total is used (not the average per position), so
        longer motifs pass more easily. Lower it to keep weaker motifs and raise it to
        keep only sharp ones.
    signed : bool, default False
        How the sign of the loadings is used. If False, every k-mer with a non-zero loading
        goes into one motif per component, weighted by its absolute loading. If True, the
        k-mers with a positive loading and those with a negative loading give two separate
        motifs, so that k-mers pulling in opposite directions are not mixed into one motif.
    threshold_increase : float, default 0.25
        How well a k-mer must align to the anchor to be added to the motif, as a fraction of
        the score of the anchor aligned with itself (between 0 and 1). K-mers scoring below
        ``threshold_increase`` times that score are left out. Low values admit k-mers that
        barely overlap the anchor and blur the motif, high values keep only close matches.
        The quickstart uses 0.75.

    Returns
    -------
    dict of str to ndarray
        One entry per motif that passed ``ic_threshold``. The key is ``"PC_<n>"`` when
        ``signed=False`` and ``"PC_<n>_pos"`` or ``"PC_<n>_neg"`` when ``signed=True``,
        where ``n`` counts the components from 1 in the order of the columns of
        ``A_motif`` (it is the position of the column, not its label). The value is the
        position probability matrix, an array of shape (motif length, 4) with the columns
        in the order A, C, G, T; every row sums to 1. The dict is empty when no component
        gives a motif above the threshold. It can be passed to ``write_meme`` and to the
        ``motifs`` argument of ``triplot``.

    Raises
    ------
    ValueError
        If ``A_motif`` is not a non-empty DataFrame.

    Notes
    -----
    Each k-mer is aligned twice (forward and reverse complement) for every component, so
    the run time grows with the number of non-zero loadings. A sparse model, which keeps
    few k-mers per component, makes this fast.

    Examples
    --------
    ::

        model = mc.SparseRDA(n_components=2, alpha=0).fit(X, Y)
        pwms = mc.generate_PWMs_from_A(
            model.A_, ic_threshold=10, threshold_increase=0.75, signed=True
        )
        pwms.keys()                 # for example: PC_1_pos, PC_1_neg, PC_2_pos
        pwms["PC_1_pos"].shape      # (motif length, 4), columns A, C, G, T
        mc.write_meme(pwms, "results/motifs.meme")
    """
    # Assert is a dataframe with non empty index otherwise raise an error
    if not isinstance(A_motif, pd.DataFrame) or A_motif.empty:
        raise ValueError(
            "A_motif must be a non-empty pandas DataFrame, with "
            "rows as k-mers (indexed) and columns as PCs."
        )
    kmers = list(A_motif.index)
    A_values = A_motif.to_numpy(dtype=float)
    pwms = {}
    for c_idx in range(A_motif.shape[1]):
        # The k-mers that the model "picked" for this component: those with a non-zero loading
        coefs = A_values[:, c_idx]
        if np.all(coefs == 0):
            continue  # Skip if all coefficients are zero

        # Which k-mers make up each motif. signed: positive and negative loadings give two
        # motifs; unsigned: every non-zero loading goes into one motif.
        if signed:
            groups = [("_pos", coefs > 0), ("_neg", coefs < 0)]
        else:
            groups = [("", coefs != 0)]

        for suffix, selected in groups:
            if not selected.any():
                continue  # e.g. a component with only positive loadings has no "neg" motif
            # the k-mers and their weights are filtered with the same mask, so they stay paired
            members = [kmer for kmer, keep in zip(kmers, selected) if keep]
            weights = np.abs(coefs[selected])
            _, ppm, _ = _get_alingment(members, weights, threshold_increase)

            if calculate_motif_ic(ppm) > ic_threshold:
                pwms[f"PC_{c_idx+1}{suffix}"] = ppm

    return pwms