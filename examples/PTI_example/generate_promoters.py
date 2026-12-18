from __future__ import annotations

import argparse
import gzip
import re
import sys
import tempfile
import warnings
from collections.abc import Mapping
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
from pyfaidx import Fasta

_BED_COLS = ["chrom", "start", "end", "gene", "score", "strand"]
# reverse-complement table, IUPAC aware, case preserving
_COMP = str.maketrans("ACGTRYMKBDHVNacgtrymkbdhvn", "TGCAYRKMVHDBNtgcayrkmvhdbn")


# --------------------------------------------------------------------------- #
# Reading inputs
# --------------------------------------------------------------------------- #
def chrom_lengths(genome: str | Path) -> dict[str, int]:
    """{sequence name: length} from the genome FASTA (creates a .fai index next to it)."""
    fa = Fasta(str(genome))
    try:
        return {name: len(fa[name]) for name in fa.keys()}
    finally:
        fa.close()


def read_gff_genes(
    gff: str | Path, feature: str = "gene", id_attr: str = "ID"
) -> pd.DataFrame:
    """
    Rows of the GFF whose type is `feature`, as columns chrom, start (0-based), end, gene, strand.
    The gene name is the value of attribute `id_attr` (ID, Name, gene_id, ...).
    """
    cols = [
        "chrom",
        "source",
        "type",
        "start1",
        "end",
        "score",
        "strand",
        "phase",
        "attrs",
    ]
    df = pd.read_csv(
        gff,
        sep="\t",
        header=None,
        names=cols,
        comment="#",
        usecols=["chrom", "type", "start1", "end", "strand", "attrs"],
        dtype={"chrom": str, "type": str, "strand": str, "attrs": str},
    )
    df = df[df["type"] == feature].copy()
    if df.empty:
        raise ValueError(f"No {feature!r} rows found in {gff}.")

    ids = df["attrs"].str.extract(
        rf"(?:^|;)\s*{re.escape(id_attr)}=([^;]+)", expand=False
    )
    if ids.isna().any():
        bad = df.loc[ids.isna(), "attrs"].head(3).tolist()
        raise ValueError(
            f"{int(ids.isna().sum())} {feature} rows have no {id_attr!r} attribute, e.g. {bad}. "
            "Use id_attr= to pick another attribute."
        )
    if ids.duplicated().any():
        raise ValueError(
            f"Duplicate gene names for id_attr={id_attr!r}, e.g. {ids[ids.duplicated()].head(3).tolist()}."
        )
    df["gene"] = ids.str.strip()
    df["start"] = (
        df["start1"].astype(np.int64) - 1
    )  # GFF is 1-based inclusive -> BED 0-based
    df["end"] = df["end"].astype(np.int64)
    return df[["chrom", "start", "end", "gene", "strand"]].reset_index(drop=True)


def _check_chroms(chroms, lengths: Mapping[str, int], what: str) -> None:
    missing = sorted(set(chroms) - set(lengths))
    if missing:
        raise ValueError(
            f"{what} uses sequence names not found in the genome: {missing[:5]}. "
            f"Genome has e.g. {list(lengths)[:5]} (names are case-sensitive)."
        )


# --------------------------------------------------------------------------- #
# Step 1: annotation -> regions
# --------------------------------------------------------------------------- #
def _tss_regions(genes: pd.DataFrame, upstream: int, downstream: int) -> pd.DataFrame:
    """Window = `upstream` bases before the TSS, the TSS base, `downstream` bases after (strand-aware)."""
    stranded = genes["strand"].isin(["+", "-"])
    if not stranded.all():
        warnings.warn(f"Dropping {int((~stranded).sum())} genes without a +/- strand.")
    g = genes[stranded].copy()
    plus = (g["strand"] == "+").to_numpy()
    tss = np.where(plus, g["start"], g["end"] - 1)  # 0-based position of the TSS base
    g["start"] = np.where(plus, tss - upstream, tss - downstream)
    g["end"] = np.where(plus, tss + 1 + downstream, tss + 1 + upstream)
    return g


def _gtg_regions(
    genes: pd.DataFrame, flank: int, max_span: int, lengths: Mapping[str, int] | None
) -> pd.DataFrame:
    """
    Each gene is stretched left to the end of everything before it and right to the start of the
    next gene, but by at most `max_span`. Where it overlaps a neighbour it extends by `flank`
    instead. The first/last gene of a chromosome is bounded by 0 / the chromosome length
    (or by its own end if lengths are not given).
    """
    g = genes.sort_values(["chrom", "start", "end"], kind="stable").reset_index(
        drop=True
    )
    by = g.groupby("chrom", sort=False)

    # running maximum of earlier ends: robust to nested / overlapping genes
    prev_end = (
        by["end"]
        .cummax()
        .groupby(g["chrom"], sort=False)
        .shift(1)
        .fillna(0)
        .astype(np.int64)
    )
    right_bound = (
        g["chrom"].map(lengths) if lengths is not None else by["end"].transform("max")
    )
    next_start = by["start"].shift(-1).fillna(right_bound).astype(np.int64)

    start, end = g["start"].to_numpy(), g["end"].to_numpy()
    left = np.where(start < prev_end, start - flank, prev_end)
    right = np.where(end > next_start, end + flank, next_start)
    g["start"] = np.maximum(left, start - max_span)
    g["end"] = np.minimum(right, end + max_span)
    return g


def make_regions_bed(
    gff: str | Path,
    out_bed: str | Path,
    mode: Literal["TSS", "GtG"] = "TSS",
    *,
    upstream: int | None = None,
    downstream: int | None = None,
    flank: int = 500,
    max_span: int = 3000,
    genome: str | Path | None = None,
    feature: str = "gene",
    id_attr: str = "ID",
) -> pd.DataFrame:
    """
    Write a 6-column BED of one region per gene and return it as a DataFrame.

    mode="TSS" : needs `upstream` and `downstream` (bp). Strand-aware window around the TSS.
    mode="GtG" : gene-to-gene region, see `_gtg_regions`; uses `flank` and `max_span`.
    genome     : optional genome FASTA; used to clip regions to the chromosome ends (strongly
                 recommended) and to bound the last gene of each chromosome in GtG mode.
    id_attr    : GFF attribute used as gene name (ID, Name, gene_id, ...).
    """
    mode = mode.upper()
    if mode not in ("TSS", "GTG"):
        raise ValueError("mode must be 'TSS' or 'GtG'.")
    if mode == "TSS" and (upstream is None or downstream is None):
        raise ValueError("mode='TSS' needs upstream= and downstream=.")

    genes = read_gff_genes(gff, feature=feature, id_attr=id_attr)
    lengths = chrom_lengths(genome) if genome is not None else None
    if lengths is not None:
        _check_chroms(genes["chrom"], lengths, "The GFF")

    out = (
        _tss_regions(genes, upstream, downstream)
        if mode == "TSS"
        else _gtg_regions(genes, flank, max_span, lengths)
    )

    out["start"] = out["start"].clip(lower=0)
    if lengths is not None:
        out["end"] = np.minimum(out["end"], out["chrom"].map(lengths))
    empty = out["end"] <= out["start"]
    if empty.any():
        warnings.warn(f"Dropping {int(empty.sum())} empty regions.")
        out = out[~empty]

    out["score"] = "."
    out = out[_BED_COLS].reset_index(drop=True)
    Path(out_bed).parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(out_bed, sep="\t", header=False, index=False)
    return out


# --------------------------------------------------------------------------- #
# Step 2: genome + BED -> FASTA
# --------------------------------------------------------------------------- #
def extract_sequences(
    genome: str | Path,
    bed: str | Path,
    out_fasta: str | Path,
    use_strand: bool = False,
    uppercase: bool = True,
) -> Path:
    """
    Write one FASTA record per BED row (>=4 columns: chrom, start, end, name).

    Headers are `name::chrom:start-end`, plus `(+)`/`(-)` when use_strand=True, exactly like
    `bedtools getfasta -name [-s]`. With use_strand=True minus-strand rows (6th column) are
    reverse-complemented. uppercase=True drops soft-masking so downstream code only sees ACGTN.
    Rows are clamped to the chromosome; rows that end up empty are skipped with a warning.
    """

    rows = pd.read_csv(bed, sep="\t", header=None, comment="#", dtype={0: str, 3: str})
    if rows.shape[1] < 4:
        raise ValueError(
            "The BED file needs at least 4 columns (chrom, start, end, name)."
        )
    if use_strand and rows.shape[1] < 6:
        raise ValueError("use_strand=True needs a strand in the 6th BED column.")
    strands = (
        rows[5].astype(str) if rows.shape[1] >= 6 else pd.Series("+", index=rows.index)
    )

    fa = Fasta(str(genome))
    try:
        lengths = {c: len(fa[c]) for c in rows[0].unique() if c in fa}
        (
            _check_chroms(rows[0], lengths, "The BED file")
            if len(lengths) < rows[0].nunique()
            else None
        )

        skipped = 0
        Path(out_fasta).parent.mkdir(parents=True, exist_ok=True)
        with open(out_fasta, "w") as out:
            for chrom, start, end, name, strand in zip(
                rows[0], rows[1], rows[2], rows[3], strands
            ):
                start, end = max(int(start), 0), min(int(end), lengths[chrom])
                if end <= start:
                    skipped += 1
                    continue
                seq = fa[chrom][start:end].seq
                if uppercase:
                    seq = seq.upper()
                tag = ""
                if use_strand:
                    tag = f"({strand})"
                    if strand == "-":
                        seq = seq.translate(_COMP)[::-1]
                out.write(f">{name}::{chrom}:{start}-{end}{tag}\n{seq}\n")
        if skipped:
            warnings.warn(f"Skipped {skipped} BED rows that lie outside the genome.")
    finally:
        fa.close()
    return Path(out_fasta)


def _open(path):
    path = str(path)
    return gzip.open(path, "rt") if path.endswith(".gz") else open(path, "rt")


def read_fasta(path) -> dict[str, str]:
    """{record id (first word of the header): sequence}"""
    seqs: dict[str, list[str]] = {}
    name = None
    with _open(path) as fh:
        for line in fh:
            line = line.strip()
            if line.startswith(">"):
                name = line[1:].split()[0]
                if name in seqs:
                    raise ValueError(f"Duplicate FASTA id {name!r}")
                seqs[name] = []
            elif line and name is not None:
                seqs[name].append(line)
    return {k: "".join(v) for k, v in seqs.items()}


def gff_to_fasta(
    genome: str | Path,
    gff: str | Path,
    out_fasta: str | Path,
    mode: Literal["TSS", "GtG"] = "TSS",
    *,
    upstream: int | None = None,
    downstream: int | None = None,
    flank: int = 500,
    max_span: int = 3000,
    feature: str = "gene",
    id_attr: str = "ID",
    use_strand: bool = False,
    uppercase: bool = True,
) -> Path:
    """
    Pipeline wrapper: Generates a region BED file from a GFF annotation
    and extracts the corresponding sequences from a genome FASTA.

    Returns:
        Path to the generated FASTA file.
    """
    genome_path = Path(genome)
    gff_path = Path(gff)
    out_fasta_path = Path(out_fasta)

    # Use a temporary directory for the intermediate BED file
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_bed = Path(tmpdir) / "temp_regions.bed"

        # Step 1: Create the BED file from the GFF annotations
        make_regions_bed(
            gff=gff_path,
            out_bed=tmp_bed,
            mode=mode,
            upstream=upstream,
            downstream=downstream,
            flank=flank,
            max_span=max_span,
            genome=genome_path,
            feature=feature,
            id_attr=id_attr,
        )

        # Step 2: Extract sequences from the genome using the BED file
        extract_sequences(
            genome=genome_path,
            bed=tmp_bed,
            out_fasta=out_fasta_path,
            use_strand=use_strand,
            uppercase=uppercase,
        )

    return out_fasta_path


# --------------------------------------------------------------------------- #
# Command line
# --------------------------------------------------------------------------- #
def _nonneg_int(text: str) -> int:
    value = int(text)
    if value < 0:
        raise argparse.ArgumentTypeError("must be >= 0")
    return value


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="motifcompass-promoters",
        description=(
            "Extract promoter sequences from a genome FASTA and a GFF annotation. "
            "One FASTA record per gene, with headers `gene::chrom:start-end(strand)`, "
            "ready to use with motifcompass."
        ),
        epilog=(
            "Example: motifcompass-promoters genome.fa genes.gff3 -o promoters.fa "
            "--upstream 1000 --downstream 200"
        ),
    )
    p.add_argument("genome", help="genome FASTA (a .fai index is created next to it)")
    p.add_argument("gff", help="annotation in GFF/GFF3 format")
    p.add_argument("-o", "--out", required=True, help="output FASTA path")

    reg = p.add_argument_group("region definition")
    reg.add_argument(
        "--mode",
        type=str.upper,
        choices=["TSS", "GTG"],
        default="TSS",
        help="TSS: fixed window around the TSS (default). GtG: gene-to-gene region",
    )
    reg.add_argument(
        "--upstream",
        type=_nonneg_int,
        default=None,
        help="TSS mode: bases upstream of the TSS (default 1000)",
    )
    reg.add_argument(
        "--downstream",
        type=_nonneg_int,
        default=None,
        help="TSS mode: bases downstream of the TSS, TSS base excluded (default 0)",
    )
    reg.add_argument(
        "--flank",
        type=_nonneg_int,
        default=500,
        help="GtG mode: extension where a gene overlaps its neighbour (default 500)",
    )
    reg.add_argument(
        "--max-span",
        type=_nonneg_int,
        default=3000,
        help="GtG mode: maximum extension on either side of a gene (default 3000)",
    )
    reg.add_argument("--feature", default="gene", help="GFF feature type (default: gene)")
    reg.add_argument(
        "--id-attr",
        default="ID",
        help="GFF attribute used as gene name: ID, Name, gene_id, ... (default: ID)",
    )

    out = p.add_argument_group("output")
    out.add_argument(
        "--no-reverse-complement",
        action="store_true",
        help="keep minus-strand genes on the forward strand "
        "(default: reverse-complement them so every promoter reads 5'->3')",
    )
    out.add_argument(
        "--keep-softmask",
        action="store_true",
        help="keep lowercase (soft-masked) bases instead of converting to uppercase",
    )
    out.add_argument("--save-bed", help="also write the region BED file to this path")
    return p


def _count_records(fasta: Path) -> int:
    with open(fasta) as fh:
        return sum(1 for line in fh if line.startswith(">"))


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    upstream, downstream = args.upstream, args.downstream
    if args.mode == "TSS":
        upstream = 1000 if upstream is None else upstream
        downstream = 0 if downstream is None else downstream
    elif upstream is not None or downstream is not None:
        warnings.warn("--upstream/--downstream are ignored in GtG mode.")
        upstream = downstream = None

    common = {
        "mode": args.mode,
        "upstream": upstream,
        "downstream": downstream,
        "flank": args.flank,
        "max_span": args.max_span,
        "feature": args.feature,
        "id_attr": args.id_attr,
    }
    use_strand = not args.no_reverse_complement
    uppercase = not args.keep_softmask

    try:
        if args.save_bed:
            make_regions_bed(args.gff, args.save_bed, genome=args.genome, **common)
            extract_sequences(
                args.genome,
                args.save_bed,
                args.out,
                use_strand=use_strand,
                uppercase=uppercase,
            )
        else:
            gff_to_fasta(
                args.genome,
                args.gff,
                args.out,
                use_strand=use_strand,
                uppercase=uppercase,
                **common,
            )
    except (ValueError, OSError, KeyError) as err:
        print(f"error: {err}", file=sys.stderr)
        return 1

    n = _count_records(Path(args.out))
    print(f"Wrote {n} sequences to {args.out}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
