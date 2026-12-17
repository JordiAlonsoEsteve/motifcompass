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
    aligner.target_internal_gap_score = -100
    aligner.query_internal_gap_score = -100

    # Requires at least 1 overlap. To prevent trivial non-overlapping alingments
    aligner.target_end_gap_score = -0.2
    aligner.query_end_gap_score = -0.2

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
    """
    Transforms the A_motif matrix into a dictionary of PWMs for each PC.
    """
    # Assert is a dataframe with non empty index otherwise raise an error
    if not isinstance(A_motif, pd.DataFrame) or A_motif.empty:
        raise ValueError(
            "A_motif must be a non-empty pandas DataFrame, with "
            "rows as k-mers (indexed) and columns as PCs."
        )
    kmers = list(A_motif.index)
    A_values = A_motif.values
    pwms = {}
    coverages = {}
    ic_distribution = {}
    for c_idx in range(A_motif.shape[1]):
        # 1. Get non-zero rows for this specific TF column
        # These are the k-mers that the model "picked" for this TF
        coefs = A_values[:, c_idx]
        if np.all(coefs == 0):
            continue  # Skip if all coefficients are zero

        if signed:
            # separate k-mers into positive and negative contributions
            pos_kmers = [kmer for kmer, coef in zip(kmers, coefs) if coef > 0]
            neg_kmers = [kmer for kmer, coef in zip(kmers, coefs) if coef < 0]
            pos_coefs = [coef for coef in coefs if coef > 0]
            neg_coefs = [-coef for coef in coefs if coef < 0]

            if len(pos_kmers) != 0:
                _, ppm_df_pos, coverage_pos = _get_alingment(
                    pos_kmers, pos_coefs, threshold_increase
                )
                ic_pos = calculate_motif_ic(ppm_df_pos)
            if len(neg_kmers) != 0:
                _, ppm_df_neg, coverage_neg = _get_alingment(
                    neg_kmers, neg_coefs, threshold_increase
                )
                ic_neg = calculate_motif_ic(ppm_df_neg)

            if ic_pos > ic_threshold and len(pos_kmers) != 0:
                pwms[f"PC_{c_idx+1}_pos"] = ppm_df_pos
                coverages[f"PC_{c_idx+1}_pos"] = np.mean(coverage_pos)
                ic_distribution[f"PC_{c_idx+1}_pos"] = ic_pos

            if ic_neg > ic_threshold and len(neg_kmers) != 0:
                pwms[f"PC_{c_idx+1}_neg"] = ppm_df_neg
                coverages[f"PC_{c_idx+1}_neg"] = np.mean(coverage_neg)
                ic_distribution[f"PC_{c_idx+1}_neg"] = ic_neg

        else:  # just look at the magnitude of the coefficients
            coefs = np.abs(coefs)
            coefs = coefs[coefs > 0]
            _, ppm_df, coverage = _get_alingment(kmers, coefs, threshold_increase)

            ic = calculate_motif_ic(ppm_df)

            if ic > ic_threshold:
                pwms[f"PC_{c_idx+1}"] = ppm_df
                coverages[f"PC_{c_idx+1}"] = np.mean(coverage)
                ic_distribution[f"PC_{c_idx+1}"] = ic

    return pwms
