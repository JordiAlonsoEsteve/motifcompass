"""Tests for KmerRepresentation (motifcompass.representations).

The clustering tests do not need CD-HIT or py-cdhit: a stand-in for ``cd-hit-est`` writes
real .clstr files. Two tests use the real parser and the real program, and are skipped
where those are not installed.
"""

import itertools
import shutil
import sys
import types
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone
from sklearn.exceptions import NotFittedError

from motifcompass import representations
from motifcompass.representations import KmerRepresentation, PWMRepresentation

# Promoters with no valid k-mer give a warning; tests that include them on purpose ignore it.
no_valid_kmer = pytest.mark.filterwarnings("ignore:.*have no valid")


# ---------------------------------------------------------------------- helpers
def reverse_complement(sequence):
    return sequence[::-1].translate(str.maketrans("ACGT", "TGCA"))


def brute_force_counts(sequence, k, canonical):
    """Count k-mers the slow, obvious way: one string window at a time."""
    counts = {}
    sequence = sequence.upper()
    for start in range(len(sequence) - k + 1):
        kmer = sequence[start : start + k]
        if set(kmer) <= set("ACGT"):
            if canonical:
                kmer = min(kmer, reverse_complement(kmer))
            counts[kmer] = counts.get(kmer, 0) + 1
    return counts


def random_sequence(rng, length, letters="ACGT"):
    return "".join(rng.choice(list(letters), length))


@pytest.fixture
def promoters():
    rng = np.random.default_rng(0)
    series = pd.Series(
        {f"gene{i}": random_sequence(rng, int(rng.integers(40, 400))) for i in range(25)}
    )
    series.index.name = "gene"
    return series


# ----------------------------------------------------------------------- counts
@no_valid_kmer
@pytest.mark.parametrize("canonical", [True, False])
@pytest.mark.parametrize("k", [1, 3, 4, 6])
def test_counts_match_brute_force(k, canonical):
    rng = np.random.default_rng(k)
    sequences = pd.Series(
        {
            "plain": random_sequence(rng, 300),
            "lowercase": random_sequence(rng, 200).lower(),
            "with_N": random_sequence(rng, 80) + "NNNN" + random_sequence(rng, 80) + "n",
            "other_letters": random_sequence(rng, 100, "ACGTRYKM"),
            "shorter_than_k": "ACG"[: max(k - 1, 1)],
            "exactly_k": random_sequence(rng, k),
            "all_N": "N" * 20,
        }
    )
    table = KmerRepresentation(k=k, canonical=canonical).fit_transform(sequences)
    for gene, sequence in sequences.items():
        row = table.loc[gene]
        # the whole non-zero profile is right, and everything else is zero
        assert row[row > 0].to_dict() == brute_force_counts(sequence, k, canonical), gene


def test_small_example_by_hand():
    # ACGT has the 2-mers AC, CG and GT; GT is the reverse complement of AC, and CG is its own
    sequences = pd.Series({"a": "ACGT"})
    canonical = KmerRepresentation(k=2).fit_transform(sequences).loc["a"]
    assert canonical[canonical > 0].to_dict() == {"AC": 2, "CG": 1}
    strand_specific = KmerRepresentation(k=2, canonical=False).fit_transform(sequences).loc["a"]
    assert strand_specific[strand_specific > 0].to_dict() == {"AC": 1, "CG": 1, "GT": 1}


def test_windows_with_other_letters_are_skipped():
    # the 3-mers are ACG, CGN, GNA, NAC, ACG: only the two ACG are valid
    row = KmerRepresentation(k=3).fit_transform(pd.Series({"a": "ACGNACG"})).loc["a"]
    assert row[row > 0].to_dict() == {"ACG": 2}


def test_row_sum_is_the_number_of_windows(promoters):
    table = KmerRepresentation(k=5).fit_transform(promoters)
    assert (table.sum(axis=1) == promoters.str.len() - 4).all()


def test_progress_bar_counts_the_promoters(promoters, capsys):
    KmerRepresentation(k=3).fit_transform(promoters)
    err = capsys.readouterr().err
    assert "Counting k-mers" in err
    assert f"{len(promoters)}/{len(promoters)}" in err


def test_progress_off_is_silent_and_gives_the_same_table(promoters, capsys):
    shown = KmerRepresentation(k=3).fit_transform(promoters)
    capsys.readouterr()
    quiet = KmerRepresentation(k=3, progress=False).fit_transform(promoters)
    assert capsys.readouterr().err == ""
    pd.testing.assert_frame_equal(shown, quiet)


def test_sequence_and_its_reverse_complement_count_the_same(promoters):
    reverse = promoters.map(reverse_complement)
    model = KmerRepresentation(k=5).fit()
    pd.testing.assert_frame_equal(model.transform(promoters), model.transform(reverse))


def test_strand_specific_counts_move_to_the_reverse_complement(promoters):
    model = KmerRepresentation(k=3, canonical=False).fit()
    forward = model.transform(promoters)
    reverse = model.transform(promoters.map(reverse_complement))
    mirrored = reverse[[reverse_complement(kmer) for kmer in forward.columns]]
    assert np.array_equal(forward.to_numpy(), mirrored.to_numpy())
    assert not np.array_equal(forward.to_numpy(), reverse.to_numpy())


# --------------------------------------------------------------------- features
@pytest.mark.parametrize(
    "k, canonical, n_features",
    [
        (1, True, 2),
        (2, True, 10),
        (5, True, 512),
        (6, True, 2080),
        (6, False, 4096),
        (8, True, 32896),
    ],
)
def test_feature_list(k, canonical, n_features):
    features = list(KmerRepresentation(k=k, canonical=canonical).fit().feature_names_)
    assert len(features) == n_features
    assert features == sorted(features)  # alphabetical, no duplicates
    assert len(set(features)) == n_features
    assert all(len(f) == k and set(f) <= set("ACGT") for f in features)
    if canonical:  # named by the smaller of the k-mer and its reverse complement
        assert all(f <= reverse_complement(f) for f in features)
    else:
        assert set(features) == {"".join(p) for p in itertools.product("ACGT", repeat=k)}


def test_table_layout(promoters):
    table = KmerRepresentation(k=4).fit_transform(promoters)
    assert isinstance(table, pd.DataFrame)
    assert table.index.equals(promoters.index) and table.index.name == "gene"  # genes, same order
    assert table.columns.name == "feature"
    assert (table.dtypes == np.float64).all() and (table.to_numpy() >= 0).all()


def test_a_dict_works_like_a_series(promoters):
    from_dict = KmerRepresentation(k=3).fit_transform(promoters.to_dict())
    from_series = KmerRepresentation(k=3).fit_transform(promoters.rename_axis(None))
    pd.testing.assert_frame_equal(from_dict, from_series)


def test_fit_does_not_look_at_the_promoters(promoters):
    other = pd.Series({"x": "ACGTTGCAAC"})
    fitted = KmerRepresentation(k=3).fit()
    pd.testing.assert_frame_equal(
        fitted.transform(other), KmerRepresentation(k=3).fit(promoters).transform(other)
    )
    pd.testing.assert_frame_equal(
        KmerRepresentation(k=3).fit_transform(promoters), fitted.transform(promoters)
    )


# -------------------------------------------------------------------- validation
@pytest.mark.parametrize("k", [0, -1, 11])
def test_k_out_of_range(k):
    with pytest.raises(ValueError, match="between 1 and 10"):
        KmerRepresentation(k=k).fit()


@pytest.mark.parametrize("k", [True, 6.0, "6", None])
def test_k_must_be_an_integer(k):
    with pytest.raises(TypeError, match="integer"):
        KmerRepresentation(k=k).fit()


@pytest.mark.parametrize("min_similarity", [0.5, 0.79, 1.1, 0.0])
def test_min_similarity_out_of_range(min_similarity):
    with pytest.raises(ValueError, match="cannot merge below 0.8"):
        KmerRepresentation(min_similarity=min_similarity).fit()


def test_transform_before_fit(promoters):
    with pytest.raises(NotFittedError):
        KmerRepresentation().transform(promoters)


@pytest.mark.parametrize(
    "bad, error, message",
    [
        (["ACGTACGT"], TypeError, "pandas Series"),
        (np.array(["ACGTACGT"]), TypeError, "pandas Series"),
        (pd.Series([], dtype=object), ValueError, "empty"),
        (pd.Series(["ACGTACGT", "ACGTACGT"], index=["a", "a"]), ValueError, "unique"),
        (pd.Series(["ACGTACGT", 5], index=["a", "b"]), TypeError, "string"),
    ],
    ids=["list", "array", "empty", "duplicate_genes", "not_a_string"],
)
def test_bad_promoters(bad, error, message):
    with pytest.raises(error, match=message):
        KmerRepresentation(k=3).fit_transform(bad)


# ----------------------------------------------------------------------- warnings
def test_promoters_without_a_valid_kmer_warn_and_give_zero_rows():
    sequences = pd.Series({"ok": "ACGTACGT", "short": "AC", "all_N": "NNNNNN"})
    with pytest.warns(UserWarning, match=r"2 promoters have no valid 3-mer.*short, all_N"):
        table = KmerRepresentation(k=3).fit_transform(sequences)
    assert table.loc[["short", "all_N"]].to_numpy().sum() == 0
    assert table.loc["ok"].sum() == 6


def test_a_very_large_table_warns_before_it_is_built(promoters, monkeypatch):
    monkeypatch.setattr(representations, "_WARN_BYTES", 1000)
    with pytest.warns(UserWarning, match=r"table of 25 genes x 2080 features will take"):
        KmerRepresentation(k=6).fit_transform(promoters)


def test_normal_input_is_silent(promoters, recwarn):
    KmerRepresentation(k=6).fit_transform(promoters)
    assert len(recwarn) == 0


# ------------------------------------------------------------------- scikit-learn
def test_get_params_and_clone():
    model = KmerRepresentation(k=5, canonical=False, min_similarity=0.85, n_jobs=2, progress=False)
    copy = clone(model)
    assert copy.get_params() == {
        "k": 5,
        "canonical": False,
        "min_similarity": 0.85,
        "n_jobs": 2,
        "progress": False,
    }
    assert copy is not model


def test_clone_forgets_the_fit():
    assert not hasattr(clone(KmerRepresentation().fit()), "feature_names_")


# ---------------------------------------------------------------------- clustering
# The stand-in program groups k-mers by their first three letters (the first k-mer of a group is
# its representative) and writes the result in CD-HIT's .clstr format.
CLSTR_EXAMPLE = """>Cluster 0
0\t6nt, >ACGTAC... *
1\t6nt, >ACGTAA... at +/83.33%
>Cluster 1
0\t6nt, >TTTTTT... *
"""


def parse_clstr(path):
    """Read a .clstr file into the three columns that motifcompass uses."""
    rows, cluster = [], -1
    for line in Path(path).read_text().splitlines():
        if line.startswith(">Cluster"):
            cluster = int(line.split()[1])
            continue
        fields = line.split()
        rows.append(
            {
                "identifier": fields[2][1:-3],  # '>ACGTAC...' -> 'ACGTAC'
                "cluster": cluster,
                "is_representative": fields[3] == "*",
            }
        )
    return pd.DataFrame(rows)


@pytest.fixture
def fake_cdhit(monkeypatch):
    """Install the stand-in program; returns ``install(...)`` and records the options used."""
    calls = []

    def install(drop=(), representatives="one"):
        def cd_hit_est(**options):
            calls.append(options)
            lines = Path(options["i"]).read_text().splitlines()
            groups = {}
            for kmer in (line[1:] for line in lines if line.startswith(">")):
                if kmer not in drop:
                    groups.setdefault(kmer[:3], []).append(kmer)
            out = []
            for number, members in enumerate(groups.values()):
                out.append(f">Cluster {number}")
                for position, member in enumerate(members):
                    is_rep = position == 0
                    if number == 0 and position == 1 and representatives != "one":
                        is_rep = True  # a second representative in cluster 0
                    if number == 1 and position == 0 and representatives == "two_and_none":
                        is_rep = False  # and none in cluster 1: the counts still add up
                    out.append(
                        f"{position}\t{len(member)}nt, >{member}... "
                        + ("*" if is_rep else "at +/83.33%")
                    )
            Path(options["o"] + ".clstr").write_text("\n".join(out) + "\n")

        module = types.ModuleType("pycdhit")
        module.cd_hit_est = cd_hit_est
        module.read_clstr = parse_clstr
        monkeypatch.setitem(sys.modules, "pycdhit", module)
        monkeypatch.setattr(shutil, "which", lambda name: "/fake/cd-hit-est")
        return calls

    return install


def test_clustered_features_are_representatives_with_mean_counts(promoters, fake_cdhit):
    fake_cdhit()
    plain = KmerRepresentation(k=4).fit_transform(promoters)
    groups = {}
    for kmer in plain.columns:
        groups.setdefault(kmer[:3], []).append(kmer)

    model = KmerRepresentation(k=4, min_similarity=0.8)
    merged = model.fit_transform(promoters)

    assert list(merged.columns) == [members[0] for members in groups.values()]
    assert list(model.feature_names_) == list(merged.columns)
    for representative, members in zip(merged.columns, groups.values()):
        np.testing.assert_allclose(merged[representative], plain[members].mean(axis=1))


def test_feature_of_kmer_says_which_kmers_a_cluster_holds(fake_cdhit):
    fake_cdhit()
    model = KmerRepresentation(k=4, min_similarity=0.8).fit()
    mapping = model.feature_of_kmer_
    assert list(mapping.index) == list(KmerRepresentation(k=4).fit().feature_names_)
    assert mapping["AAAC"] == "AAAA" and mapping["AAAA"] == "AAAA"
    assert mapping[model.feature_names_].tolist() == list(
        model.feature_names_
    )  # reps map to themselves
    assert set(mapping) == set(model.feature_names_)  # nothing maps to a non-feature


def test_without_clustering_every_kmer_is_its_own_feature():
    model = KmerRepresentation(k=3).fit()
    assert (model.feature_of_kmer_.index == model.feature_of_kmer_.to_numpy()).all()


@pytest.mark.parametrize(
    "k, canonical, n_jobs, similarity, strands, threads, word_size",
    [
        (6, True, -1, 0.8, 1, 0, 5),  # canonical: also compare reverse complements; -1 = all CPUs
        (6, False, 3, 0.9, 0, 3, 5),  # strand-specific; word size cannot exceed k - 1
        (8, True, 1, 0.86, 1, 1, 6),
    ],
)
def test_options_passed_to_cd_hit_est(
    fake_cdhit, k, canonical, n_jobs, similarity, strands, threads, word_size
):
    calls = fake_cdhit()
    KmerRepresentation(k=k, canonical=canonical, min_similarity=similarity, n_jobs=n_jobs).fit()
    options = calls[-1]
    assert options["c"] == similarity
    assert (options["r"], options["T"], options["n"]) == (strands, threads, word_size)
    assert options["l"] == k - 1  # the default minimum length would drop every short k-mer
    assert (options["d"], options["sc"]) == (0, 1)


@pytest.mark.parametrize(
    "similarity, k, word_size",
    [
        (0.80, 10, 5),
        (0.85, 10, 6),
        (0.88, 10, 7),
        (0.90, 10, 8),
        (1.0, 10, 8),
        (0.9, 6, 5),
        (0.8, 2, 2),
    ],
)
def test_word_size_follows_cd_hits_rule(similarity, k, word_size):
    assert representations._word_size(similarity, k) == word_size


def test_clustering_without_the_cd_hit_program(fake_cdhit, monkeypatch):
    fake_cdhit()
    monkeypatch.setattr(shutil, "which", lambda name: None)
    with pytest.raises(RuntimeError, match="conda install -c bioconda cd-hit"):
        KmerRepresentation(k=4, min_similarity=0.8).fit()


def test_clustering_without_py_cdhit(monkeypatch):
    monkeypatch.setitem(sys.modules, "pycdhit", None)  # makes `import pycdhit` fail
    with pytest.raises(ImportError, match=r"motifcompass\[cluster\]"):
        KmerRepresentation(k=4, min_similarity=0.8).fit()


def test_kmers_lost_by_cd_hit_are_reported(fake_cdhit):
    fake_cdhit(drop=("AAAC",))
    with pytest.raises(RuntimeError, match=r"1 k-mers were dropped.*AAAC"):
        KmerRepresentation(k=4, min_similarity=0.8).fit()


@pytest.mark.parametrize("representatives", ["two", "two_and_none"])
def test_a_cluster_without_exactly_one_representative_is_refused(fake_cdhit, representatives):
    fake_cdhit(representatives=representatives)
    with pytest.raises(RuntimeError, match="exactly one representative"):
        KmerRepresentation(k=4, min_similarity=0.8).fit()


def test_the_stand_in_writes_what_the_real_parser_reads(tmp_path):
    pycdhit = pytest.importorskip("pycdhit")
    path = tmp_path / "example.clstr"
    path.write_text(CLSTR_EXAMPLE)
    real = pycdhit.read_clstr(path)[["identifier", "cluster", "is_representative"]]
    pd.testing.assert_frame_equal(real, parse_clstr(path), check_dtype=False)


@pytest.mark.skipif(
    shutil.which("cd-hit-est") is None, reason="the CD-HIT program is not installed"
)
def test_with_the_real_cd_hit(promoters):
    pytest.importorskip("pycdhit")
    plain = KmerRepresentation(k=6).fit()
    model = KmerRepresentation(k=6, min_similarity=0.8).fit()

    assert len(model.feature_names_) < len(plain.feature_names_)  # something was merged
    assert set(model.feature_of_kmer_.index) == set(plain.feature_names_)  # every k-mer placed
    assert set(model.feature_names_) <= set(plain.feature_names_)
    assert model.feature_of_kmer_[model.feature_names_].tolist() == list(model.feature_names_)

    plain_table = KmerRepresentation(k=6).fit_transform(promoters)
    feature_of_column = model.feature_of_kmer_[plain_table.columns].to_numpy()
    expected = plain_table.T.groupby(feature_of_column).mean().T[list(model.feature_names_)]
    np.testing.assert_allclose(model.transform(promoters).to_numpy(), expected.to_numpy())


# ==================================================================== PWMRepresentation
SITE = "TTGACAATGCAT"  # a made-up 12-base binding site


def write_meme(path, pfms):
    lines = ["MEME version 4", "", "ALPHABET= ACGT", "", "strands: + -", ""]
    for name, pfm in pfms.items():
        lines += [
            f"MOTIF {name} alt_{name}",
            f"letter-probability matrix: alength= 4 w= {len(pfm)} nsites= 20 E= 0",
        ]
        lines += [" ".join(f"{x:.4f}" for x in row) for row in pfm] + [""]
    path.write_text("\n".join(lines))


def random_pfm(rng, width):
    return np.round(rng.dirichlet(np.full(4, 0.4), size=width), 4)


def strong_pfm(site, weight=0.97):
    """A motif that wants exactly ``site``: 0.97 on the right base, 0.01 on each other."""
    pfm = np.full((len(site), 4), (1 - weight) / 3)
    for position, base in enumerate(site):
        pfm[position, "ACGT".index(base)] = weight
    return np.round(pfm, 4)


def insert(sequence, site, at=40):
    return sequence[:at] + site + sequence[at + len(site) :]


def expected_background(sequences):
    counts = np.array([sum(s.upper().count(b) for s in sequences) for b in "ACGT"], dtype=float)
    frequencies = counts / counts.sum()
    return (frequencies + frequencies[::-1]) / 2


def reference_score(sequence, pfm, background, pooling, both_strands, pseudocount=0.01):
    """The score of one promoter for one motif, looking at one window at a time.

    A window with an N has activation 0; the mean is over all windows."""
    width = len(pfm)
    log_odds = np.log2((pfm + pseudocount * background) / (1 + pseudocount) / background)

    def score(window):
        return sum(log_odds[position, "ACGT".index(base)] for position, base in enumerate(window))

    sequence = sequence.upper()
    activations = []
    for start in range(len(sequence) - width + 1):
        window = sequence[start : start + width]
        if set(window) <= set("ACGT"):
            best = score(window)
            if both_strands:
                best = max(best, score(reverse_complement(window)))
            activations.append(2.0**best)
        else:
            activations.append(0.0)
    if not any(activations):
        return -np.inf
    if pooling == "max":
        return float(np.log2(max(activations)))
    return float(np.log2(sum(activations) / len(activations)))


def expected_table(sequences, pfms, pooling, both_strands):
    """What PWMRepresentation should return, computed the slow way."""
    background = expected_background(list(sequences))
    raw = np.array(
        [
            [reference_score(s, pfm, background, pooling, both_strands) for pfm in pfms.values()]
            for s in sequences
        ]
    )
    scores = np.maximum(raw, 0.0)
    low, high = scores.min(axis=0), scores.max(axis=0)
    keep = high > low
    scaled = (scores - low) / np.where(keep, high - low, 1)
    names = np.array(list(pfms))[keep]
    return pd.DataFrame(scaled[:, keep], index=sequences.index, columns=names)


@pytest.fixture
def pfms():
    rng = np.random.default_rng(11)
    return {"m3": random_pfm(rng, 3), "m5": random_pfm(rng, 5), "m8": random_pfm(rng, 8)}


@pytest.fixture
def meme_file(tmp_path, pfms):
    path = tmp_path / "motifs.meme"
    write_meme(path, pfms)
    return path


@pytest.fixture
def pwm_promoters():
    """Twenty promoters; some have masked stretches (N), one is lowercase."""
    rng = np.random.default_rng(5)
    sequences = {}
    for i in range(20):
        bases = rng.choice(list("ACGT"), int(rng.integers(60, 120)), p=(0.3, 0.2, 0.2, 0.3))
        if i % 4 == 0:
            bases[rng.random(len(bases)) < 0.05] = "N"
        sequence = "".join(bases)
        sequences[f"g{i}"] = sequence.lower() if i % 7 == 3 else sequence
    return pd.Series(sequences)


@pytest.fixture
def site_data(tmp_path):
    """A motif for SITE, and promoters with the site on either strand, masked, or absent."""
    rng = np.random.default_rng(2)
    template = random_sequence(rng, 100)
    sequences = {f"other{i}": random_sequence(rng, 100) for i in range(12)}
    sequences |= {
        "forward": insert(template, SITE),
        "reverse": insert(template, reverse_complement(SITE)),
        "masked": insert(template, "N" * len(SITE)),
        "plain": template,
    }
    path = tmp_path / "site.meme"
    write_meme(path, {"site": strong_pfm(SITE)})
    return path, pd.Series(sequences)


# ---------------------------------------------------------------------------- the scores
@pytest.mark.parametrize("both_strands", [True, False])
@pytest.mark.parametrize("pooling", ["logmeanexp", "max"])
def test_pwm_scores_match_brute_force(meme_file, pfms, pwm_promoters, pooling, both_strands):
    model = PWMRepresentation(meme_file, pooling=pooling, both_strands=both_strands)
    table = model.fit_transform(pwm_promoters)
    expected = expected_table(pwm_promoters, pfms, pooling, both_strands)
    assert list(table.columns) == list(expected.columns) == ["m3", "m5", "m8"]
    np.testing.assert_allclose(table.to_numpy(), expected.to_numpy(), atol=1e-9)
    assert table.to_numpy().max() == pytest.approx(1.0)


def test_a_perfect_site_scores_one_and_a_miss_scores_zero(tmp_path):
    # both promoters have equal amounts of A, C, G and T, so the background is uniform
    sequences = pd.Series({"hit": "ACGTACGT", "miss": "GGCCTTAA"})
    path = tmp_path / "ac.meme"
    write_meme(path, {"ac": np.array([[1.0, 0, 0, 0], [0, 1.0, 0, 0]])})  # the 2-mer AC
    model = PWMRepresentation(path, pooling="max", both_strands=False)
    table = model.fit_transform(sequences)
    assert table.loc["hit", "ac"] == 1.0 and table.loc["miss", "ac"] == 0.0
    np.testing.assert_allclose(model.background_, 0.25)
    assert model.data_max_["ac"] == pytest.approx(2 * np.log2(1.0025 / 1.01 / 0.25))  # 2 bases


@pytest.mark.parametrize("pooling", ["logmeanexp", "max"])
def test_a_site_on_the_other_strand_is_found_only_with_both_strands(site_data, pooling):
    path, sequences = site_data
    both = PWMRepresentation(path, pooling=pooling).fit_transform(sequences)["site"]
    assert both["forward"] > 0.9 and both["reverse"] > 0.9
    assert both.drop(["forward", "reverse"]).max() < 0.5

    one = PWMRepresentation(path, pooling=pooling, both_strands=False).fit_transform(sequences)
    assert one.loc["forward", "site"] == pytest.approx(1.0)
    assert one.loc["reverse", "site"] < 0.5


def test_a_promoter_and_its_reverse_complement_score_the_same(meme_file, pwm_promoters):
    reverse = pwm_promoters.map(lambda s: reverse_complement(s.upper().replace("N", "A")))
    forward = pwm_promoters.map(lambda s: s.upper().replace("N", "A"))
    a = PWMRepresentation(meme_file).fit_transform(forward)
    b = PWMRepresentation(meme_file).fit_transform(reverse)
    np.testing.assert_allclose(a.to_numpy(), b.to_numpy(), atol=1e-9)


def test_max_pooling_is_never_below_mean_pooling(pfms):
    rng = np.random.default_rng(4)
    chunks = representations._encode_promoters(
        pd.Series([random_sequence(rng, 90) for _ in range(30)])
    )
    log_odds = representations._log_odds(pfms["m5"], np.full(4, 0.25), 0.01)
    best, _ = representations._score_motif(log_odds, chunks, "max", True)
    mean, _ = representations._score_motif(log_odds, chunks, "logmeanexp", True)
    assert (best >= mean).all() and (best > mean).any()


# ------------------------------------------------------------------------------ masking
@pytest.mark.parametrize("pooling", ["logmeanexp", "max"])
def test_masking_a_site_removes_its_activation(site_data, pooling):
    path, sequences = site_data
    table = PWMRepresentation(path, pooling=pooling).fit_transform(sequences)["site"]
    assert table["forward"] > 0.9
    assert table["masked"] < 0.5  # the same promoter with the site replaced by N


def test_masked_windows_count_as_zero_activation_in_the_mean():
    rng = np.random.default_rng(1)
    pfm, core = random_pfm(rng, 6), random_sequence(rng, 100)
    log_odds = representations._log_odds(pfm, np.full(4, 0.25), 0.01)

    def score(sequence, pooling):
        chunks = representations._encode_promoters(pd.Series({"g": sequence}))
        return representations._score_motif(log_odds, chunks, pooling, True)[0][0]

    padded = core + "N" * 100  # 95 windows without N become 95 of 195 windows
    expected = score(core, "logmeanexp") + np.log2(95 / 195)
    assert score(padded, "logmeanexp") == pytest.approx(expected)
    assert score(padded, "max") == pytest.approx(score(core, "max"))  # the best window is unchanged


def test_promoters_without_any_window_free_of_n_score_zero_and_are_reported(tmp_path):
    rng = np.random.default_rng(8)
    path = tmp_path / "site.meme"
    write_meme(path, {"site": strong_pfm(SITE)})
    sequences = pd.Series(
        {
            "ok": insert(random_sequence(rng, 100), SITE),
            "short1": SITE[
                :4
            ],  # together with short2 they would read SITE if nothing separated them
            "short2": SITE[4:],
            "all_N": "N" * 50,
        }
    )
    with pytest.warns(
        UserWarning, match=r"3 promoters have no window free of N.*short1, short2, all_N"
    ):
        table = PWMRepresentation(path).fit_transform(sequences)
    assert table.loc["ok", "site"] == 1.0
    assert (table.loc[["short1", "short2", "all_N"], "site"] == 0).all()


# ------------------------------------------------------------------ background and scaling
def test_background_is_equal_on_both_strands_and_ignores_n_and_case():
    sequences = pd.Series({"a": "AAAAAC", "b": "ggNN"})  # A 5, C 1, G 2, T 0
    chunks = representations._encode_promoters(sequences)
    np.testing.assert_allclose(representations._background(chunks), np.array([5, 3, 3, 5]) / 16)


def test_the_background_is_kept_on_the_fitted_model(meme_file, pwm_promoters):
    model = PWMRepresentation(meme_file).fit(pwm_promoters)
    np.testing.assert_allclose(model.background_, expected_background(list(pwm_promoters)))
    assert model.background_.sum() == pytest.approx(1.0)
    before = model.background_.copy()
    model.transform(pwm_promoters.iloc[:5])
    np.testing.assert_array_equal(model.background_, before)  # transform does not refit it


@pytest.mark.parametrize(
    "sequences, message",
    [({"a": "NNNN"}, "no A, C, G or T"), ({"a": "AAAA", "b": "TTT"}, "no C or G")],
)
def test_background_needs_all_four_bases(meme_file, sequences, message):
    with pytest.raises(ValueError, match=message):
        PWMRepresentation(meme_file).fit(pd.Series(sequences))


def test_scores_are_scaled_from_0_to_1_per_motif(meme_file, pfms, pwm_promoters):
    model = PWMRepresentation(meme_file)
    table = model.fit_transform(pwm_promoters)
    assert (table.min() == 0).all() and np.allclose(table.max(), 1.0)
    background = expected_background(list(pwm_promoters))
    raw = np.array(
        [
            [reference_score(s, pfm, background, "logmeanexp", True) for pfm in pfms.values()]
            for s in pwm_promoters
        ]
    )
    np.testing.assert_allclose(model.data_max_, np.maximum(raw, 0).max(axis=0), atol=1e-9)
    np.testing.assert_allclose(model.data_min_, np.maximum(raw, 0).min(axis=0), atol=1e-9)


def test_transform_scales_new_promoters_like_the_fitted_ones(site_data):
    path, sequences = site_data
    model = PWMRepresentation(path).fit(sequences)
    rng = np.random.default_rng(9)
    base = random_sequence(rng, 100)
    triple = insert(insert(insert(base, SITE, 10), SITE, 40), SITE, 70)
    new = model.transform(pd.Series({"triple": triple, "plain": base}))
    assert new.loc["triple", "site"] > 1.0  # more sites than any promoter seen in fit
    assert 0 <= new.loc["plain", "site"] < 0.5
    pd.testing.assert_frame_equal(
        model.transform(sequences), PWMRepresentation(path).fit_transform(sequences)
    )


def test_a_motif_that_never_scores_above_chance_is_dropped(tmp_path, site_data):
    _, sequences = site_data  # promoters are 100 bases; a 200-wide motif fits in none of them
    path = tmp_path / "two.meme"
    write_meme(path, {"site": strong_pfm(SITE), "too_wide": strong_pfm("A" * 200)})
    with pytest.warns(UserWarning) as record:
        model = PWMRepresentation(path).fit(sequences)
    messages = [str(w.message) for w in record]
    assert any("1 motifs never score above chance" in m and "too_wide" in m for m in messages)
    assert list(model.feature_names_) == ["site"]
    assert list(model.transform(sequences).columns) == ["site"]


def test_no_motif_scoring_above_chance_is_an_error(tmp_path, site_data):
    _, sequences = site_data
    path = tmp_path / "wide.meme"
    write_meme(path, {"too_wide": strong_pfm("A" * 200)})
    with pytest.warns(UserWarning), pytest.raises(ValueError, match="No motif scores above chance"):
        PWMRepresentation(path).fit(sequences)


# ----------------------------------------------------------------------- layout and options
def test_pwm_table_layout(meme_file, pwm_promoters, recwarn):
    table = PWMRepresentation(meme_file).fit_transform(pwm_promoters)
    assert list(table.columns) == ["m3", "m5", "m8"]  # the motif ids, in file order
    assert table.columns.name == "feature"
    assert table.index.equals(pwm_promoters.index)
    assert (table.dtypes == np.float64).all() and (table.to_numpy() >= 0).all()
    assert len(recwarn) == 0


def test_fit_transform_is_fit_then_transform(meme_file, pwm_promoters):
    together = PWMRepresentation(meme_file).fit_transform(pwm_promoters)
    apart = PWMRepresentation(meme_file).fit(pwm_promoters).transform(pwm_promoters)
    pd.testing.assert_frame_equal(together, apart)


def test_many_small_chunks_give_the_same_table(meme_file, pwm_promoters, monkeypatch):
    whole = PWMRepresentation(meme_file).fit_transform(pwm_promoters)
    monkeypatch.setattr(representations, "_CHUNK_BASES", 300)
    assert len(representations._encode_promoters(pwm_promoters)) > 4
    pieces = PWMRepresentation(meme_file).fit_transform(pwm_promoters)
    np.testing.assert_allclose(whole.to_numpy(), pieces.to_numpy(), atol=1e-12)


def test_n_jobs_does_not_change_the_result(meme_file, pwm_promoters):
    one = PWMRepresentation(meme_file, n_jobs=1).fit_transform(pwm_promoters)
    two = PWMRepresentation(meme_file, n_jobs=2).fit_transform(pwm_promoters)
    pd.testing.assert_frame_equal(one, two)


# ------------------------------------------------------------------------------ progress
def test_pwm_progress_bar_counts_the_motifs(meme_file, pwm_promoters, capsys):
    PWMRepresentation(meme_file).fit_transform(pwm_promoters)
    err = capsys.readouterr().err
    assert "Scoring motifs" in err
    assert "3/3" in err  # three motifs, the bar ends complete


def test_pwm_progress_bar_with_several_processes(meme_file, pwm_promoters, capsys):
    shown = PWMRepresentation(meme_file, n_jobs=2).fit_transform(pwm_promoters)
    assert "3/3" in capsys.readouterr().err
    silent = PWMRepresentation(meme_file, n_jobs=2, progress=False).fit_transform(pwm_promoters)
    pd.testing.assert_frame_equal(shown, silent)


def test_pwm_progress_off_is_silent_and_gives_the_same_table(meme_file, pwm_promoters, capsys):
    bar = PWMRepresentation(meme_file).fit_transform(pwm_promoters)
    capsys.readouterr()
    quiet = PWMRepresentation(meme_file, progress=False).fit_transform(pwm_promoters)
    assert capsys.readouterr().err == ""
    pd.testing.assert_frame_equal(bar, quiet)


# ------------------------------------------------------------------------------ validation
@pytest.mark.parametrize("pooling", ["mean", "Max", None])
def test_pooling_must_be_known(meme_file, pwm_promoters, pooling):
    with pytest.raises(ValueError, match="pooling must be 'logmeanexp' or 'max'"):
        PWMRepresentation(meme_file, pooling=pooling).fit(pwm_promoters)


@pytest.mark.parametrize("pseudocount", [0, -0.1])
def test_pseudocount_must_be_above_zero(meme_file, pwm_promoters, pseudocount):
    with pytest.raises(ValueError, match="pseudocount must be above 0"):
        PWMRepresentation(meme_file, pseudocount=pseudocount).fit(pwm_promoters)


def test_the_motif_file_is_read_in_fit_not_when_the_object_is_made(tmp_path, pwm_promoters):
    model = PWMRepresentation(tmp_path / "nowhere.meme")  # no error yet: nothing is read here
    assert clone(model).get_params()["motifs"] == tmp_path / "nowhere.meme"
    with pytest.raises(FileNotFoundError, match="File not found"):
        model.fit(pwm_promoters)


def test_pwm_transform_before_fit(meme_file, pwm_promoters):
    with pytest.raises(NotFittedError):
        PWMRepresentation(meme_file).transform(pwm_promoters)


def test_pwm_get_params_and_clone(meme_file):
    model = PWMRepresentation(
        meme_file, pooling="max", both_strands=False, pseudocount=0.1, n_jobs=2, progress=False
    )
    assert clone(model).get_params() == {
        "motifs": meme_file,
        "pooling": "max",
        "both_strands": False,
        "pseudocount": 0.1,
        "n_jobs": 2,
        "progress": False,
    }
