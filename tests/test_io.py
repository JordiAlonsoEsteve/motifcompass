"""Tests for motifcompass.io: read_fasta, read_meme and match_genes."""

import gzip

import numpy as np
import pandas as pd
import pytest

from motifcompass.io import match_genes, read_fasta, read_meme
from motifcompass.representations import KmerRepresentation


@pytest.fixture
def write(tmp_path):
    """write(name, text_or_bytes) -> path of a new file in a temporary folder."""

    def _write(name, content):
        path = tmp_path / name
        if isinstance(content, bytes):
            path.write_bytes(content)
        else:
            path.write_text(content, encoding="utf-8")
        return path

    return _write


# --------------------------------------------------------------------- read_fasta
def test_read_fasta_basic(write):
    path = write(
        "promoters.fa",
        ">g1 promoter chr1:1-20 plus strand\nACGT\nacgt\n\n>g2\nTTTT\n>g3 x\nNNAC\n",
    )
    promoters = read_fasta(path)
    assert list(promoters.index) == ["g1", "g2", "g3"]  # first word of the header, in file order
    assert promoters.index.name == "gene" and promoters.name == "sequence"
    assert promoters.to_dict() == {"g1": "ACGTacgt", "g2": "TTTT", "g3": "NNAC"}  # as written


def test_read_fasta_windows_line_endings_and_bom(write):
    path = write("win.fa", b"\xef\xbb\xbf>g1\r\nAC\r\nGT\r\n>g2\r\nTT\r\n")  # BOM + CRLF
    assert read_fasta(path).to_dict() == {"g1": "ACGT", "g2": "TT"}


def test_read_fasta_gzipped(write):
    path = write("promoters.fa.gz", gzip.compress(b">a\nAC\nGT\n>b\nTT\n"))
    assert read_fasta(path).to_dict() == {"a": "ACGT", "b": "TT"}


def test_read_fasta_ignores_comment_lines(write):
    path = write("c.fa", "; an old-style comment\n>g1\nACGT\n; another\nAC\n")
    assert read_fasta(path)["g1"] == "ACGTAC"


def test_read_fasta_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError, match="File not found"):
        read_fasta(tmp_path / "nope.fa")


def test_read_fasta_duplicate_genes(write):
    path = write("d.fa", ">g1\nAC\n>g2\nGG\n>g1\nGT\n")
    with pytest.raises(ValueError, match=r"d\.fa: gene names must be unique.*repeated: g1"):
        read_fasta(path)


def test_read_fasta_empty_sequence(write):
    path = write("e.fa", ">g1\nAC\n>g2\n>g3\nGT\n")
    with pytest.raises(ValueError, match=r"e\.fa: these genes have an empty sequence: g2"):
        read_fasta(path)


def test_read_fasta_sequence_before_a_header(write):
    path = write("n.fa", "ACGT\n>g1\nAC\n")
    with pytest.raises(ValueError, match=r"n\.fa, line 1: sequence before the first '>'"):
        read_fasta(path)


def test_read_fasta_empty_header_names_the_line(write):
    path = write("h.fa", ">g1\nAC\n>\nGT\n")
    with pytest.raises(ValueError, match=r"h\.fa, line 3: empty header"):
        read_fasta(path)


@pytest.mark.parametrize("text", ["", "\n\n  \n"])
def test_read_fasta_nothing_in_the_file(write, text):
    with pytest.raises(ValueError, match="no sequences found"):
        read_fasta(write("blank.fa", text))


def test_read_fasta_many_repeated_genes_are_abbreviated(write):
    text = "".join(f">g{i}\nAC\n" for i in range(8)) * 2
    with pytest.raises(ValueError, match=r"g0, g1, g2, g3, g4, \.\.\. \(8 in total\)"):
        read_fasta(write("many.fa", text))


# ---------------------------------------------------------------------- read_meme
MEME = """MEME version 4

ALPHABET= ACGT

strands: + -

Background letter frequencies
A 0.25 C 0.25 G 0.25 T 0.25

MOTIF MA0001.1 AGL3
letter-probability matrix: alength= 4 w= 3 nsites= 20 E= 0
 0.1 0.2 0.3 0.4
 1.0 0.0 0.0 0.0
 0.25 0.25 0.25 0.25

URL http://example.org/MA0001.1

MOTIF second
letter-probability matrix: alength= 4 w= 2
0.5 0.5 0 0
0 0 0.5 0.5
"""


def test_read_meme_basic(write):
    motifs = read_meme(write("m.meme", MEME))
    assert list(motifs) == ["MA0001.1", "second"]  # the first word after MOTIF, in file order
    assert motifs["MA0001.1"].shape == (3, 4) and motifs["second"].shape == (2, 4)
    np.testing.assert_allclose(motifs["MA0001.1"][0], [0.1, 0.2, 0.3, 0.4])  # columns A, C, G, T
    np.testing.assert_allclose(motifs["second"], [[0.5, 0.5, 0, 0], [0, 0, 0.5, 0.5]])


def test_read_meme_gzipped(write):
    motifs = read_meme(write("m.meme.gz", gzip.compress(MEME.encode())))
    assert list(motifs) == ["MA0001.1", "second"]


def test_read_meme_without_the_width_in_the_header(write):
    motifs = read_meme(write("m.meme", MEME.replace(" w= 3 nsites= 20 E= 0", "")))
    assert motifs["MA0001.1"].shape == (3, 4)  # the rows are counted instead


@pytest.mark.parametrize("total, accepted", [(0.995, True), (1.005, True), (0.98, False)])
def test_read_meme_rows_must_sum_to_one_within_rounding(write, total, accepted):
    text = f"MOTIF m\nletter-probability matrix: alength= 4 w= 1\n{total} 0 0 0\n"
    path = write("m.meme", text)
    if accepted:
        assert read_meme(path)["m"].sum() == pytest.approx(total)
    else:
        with pytest.raises(ValueError, match=r"motif 'm': rows must be probabilities that sum"):
            read_meme(path)


def test_read_meme_negative_probability(write):
    text = "MOTIF m\nletter-probability matrix: alength= 4 w= 1\n1.5 -0.5 0 0\n"
    with pytest.raises(ValueError, match="rows must be probabilities"):
        read_meme(write("m.meme", text))


def test_read_meme_width_does_not_match_the_rows(write):
    with pytest.raises(ValueError, match=r"motif 'MA0001.1': the header says w= 3 but 2 rows"):
        read_meme(write("m.meme", MEME.replace(" 0.25 0.25 0.25 0.25\n", "")))


def test_read_meme_protein_alength(write):
    text = MEME.replace("alength= 4 w= 3", "alength= 20 w= 3")
    with pytest.raises(ValueError, match=r"motif 'MA0001.1': only alength= 4 is supported"):
        read_meme(write("m.meme", text))


def test_read_meme_other_alphabet(write):
    with pytest.raises(ValueError, match="only the DNA alphabet ACGT is supported"):
        read_meme(write("m.meme", MEME.replace("ACGT", "ACDEFGHIKLMNPQRSTVWY", 1)))


def test_read_meme_duplicate_motif_names(write):
    text = MEME + "\nMOTIF second\nletter-probability matrix: alength= 4 w= 1\n1 0 0 0\n"
    with pytest.raises(ValueError, match="motif name 'second' is used twice"):
        read_meme(write("m.meme", text))


def test_read_meme_motif_without_a_matrix(write):
    text = MEME + "\nMOTIF lonely\nURL http://example.org\n"
    with pytest.raises(ValueError, match=r"no 'letter-probability matrix' for motif\(s\): lonely"):
        read_meme(write("m.meme", text))


def test_read_meme_motif_line_without_a_name(write):
    with pytest.raises(ValueError, match="a MOTIF line has no name"):
        read_meme(write("m.meme", "MOTIF\nletter-probability matrix: alength= 4 w= 1\n1 0 0 0\n"))


def test_read_meme_matrix_before_any_motif(write):
    text = "letter-probability matrix: alength= 4 w= 1\n1 0 0 0\n"
    with pytest.raises(ValueError, match="a matrix appears before any MOTIF line"):
        read_meme(write("m.meme", text))


def test_read_meme_empty_matrix(write):
    text = "MOTIF m\nletter-probability matrix: alength= 4 w= 2\n\nURL x\n"
    with pytest.raises(ValueError, match=r"motif 'm': the matrix is empty"):
        read_meme(write("m.meme", text))


def test_read_meme_no_motifs_at_all(write):
    with pytest.raises(ValueError, match="no MOTIF found. Is this a MEME-format file"):
        read_meme(write("not_meme.txt", "MEME version 4\n\nstrands: + -\n"))


def test_read_meme_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError, match="File not found"):
        read_meme(tmp_path / "nope.meme")


# -------------------------------------------------------------------- match_genes
@pytest.fixture
def tables():
    X = pd.DataFrame(
        np.arange(8.0).reshape(4, 2), index=["g3", "g1", "g2", "gX"], columns=["f1", "f2"]
    )
    Y = pd.DataFrame(np.arange(6.0).reshape(3, 2), index=["g1", "g2", "g3"], columns=["s1", "s2"])
    return X, Y


def test_match_genes_keeps_shared_genes_in_the_order_of_x(tables):
    X, Y = tables
    with pytest.warns(UserWarning):
        X2, Y2 = match_genes(X, Y)
    assert list(X2.index) == list(Y2.index) == ["g3", "g1", "g2"]
    assert X2.loc["g1", "f2"] == X.loc["g1", "f2"] and Y2.loc["g3", "s1"] == Y.loc["g3", "s1"]
    assert list(X2.columns) == ["f1", "f2"] and list(Y2.columns) == ["s1", "s2"]


def test_match_genes_does_not_change_its_inputs(tables):
    X, Y = tables
    X_before, Y_before = X.copy(), Y.copy()
    with pytest.warns(UserWarning):
        match_genes(X, Y)
    pd.testing.assert_frame_equal(X, X_before)
    pd.testing.assert_frame_equal(Y, Y_before)


def test_match_genes_reports_what_was_dropped_on_both_sides(tables):
    X, Y = tables
    Y = Y.rename(index={"g2": "g2_other"})
    with pytest.warns(UserWarning) as record:
        match_genes(X, Y)
    message = str(record[0].message)
    assert "kept 2 genes" in message
    assert "Dropped from X (not in Y): 2 (g2, gX)" in message
    assert "Dropped from Y (not in X): 1 (g2_other)" in message
    assert record[0].filename == __file__  # the warning points at the caller, not at io.py


def test_match_genes_is_silent_when_nothing_is_dropped(tables, recwarn):
    X, Y = tables
    X2, _ = match_genes(X.loc[["g1", "g2", "g3"]], Y)
    assert len(recwarn) == 0
    assert list(X2.index) == ["g1", "g2", "g3"]


def test_match_genes_no_gene_in_common_shows_examples():
    X = pd.DataFrame({"a": [1, 2]}, index=["AT1G01010.1", "AT1G01020.1"])
    Y = pd.DataFrame({"b": [1, 2]}, index=["AT1G01010", "AT1G01020"])
    with pytest.raises(
        ValueError, match=r"no gene in common.*in X: AT1G01010\.1.*in Y: AT1G01010,"
    ):
        match_genes(X, Y)


@pytest.mark.parametrize("which", ["X", "Y"])
def test_match_genes_duplicate_gene_names(tables, which):
    X, Y = tables
    duplicated = pd.DataFrame({"a": [1, 2]}, index=["g1", "g1"])
    args = (duplicated, Y) if which == "X" else (X, duplicated)
    with pytest.raises(ValueError, match=rf"{which}: gene names must be unique.*repeated: g1"):
        match_genes(*args)


# ----------------------------------------------------------- the whole quickstart path
@pytest.mark.filterwarnings("ignore:.*match_genes kept")
def test_fasta_to_kmers_to_matched_tables(write):
    rng = np.random.default_rng(0)
    sequences = {f"g{i}": "".join(rng.choice(list("ACGT"), 120)) for i in range(6)}
    fasta = "".join(f">{gene} promoter\n{seq}\n" for gene, seq in sequences.items())
    promoters = read_fasta(write("promoters.fa", fasta))

    expression = (
        pd.DataFrame(  # an expression table from pandas, with two genes missing from the FASTA
            rng.normal(size=(6, 3)),
            index=["g5", "g0", "g3", "other1", "g1", "other2"],
            columns=["s1", "s2", "s3"],
        )
    )
    X = KmerRepresentation(k=3).fit_transform(promoters)
    X, Y = match_genes(X, expression)

    assert list(X.index) == list(Y.index) == ["g0", "g1", "g3", "g5"]  # the order of X (the FASTA)
    assert X.shape == (4, 32) and Y.shape == (4, 3)
