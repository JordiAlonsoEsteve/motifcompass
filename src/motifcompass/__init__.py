"""motifcompass: visualize gene regulation"""

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("motifcompass")  # single source of truth: pyproject.toml
except PackageNotFoundError:  # running from source without installing
    __version__ = "0.0.0+unknown"


from motifcompass.design import select_terms
from motifcompass.io import match_genes, read_fasta, read_meme, write_meme
from motifcompass.model import SparseRDA
from motifcompass.motif_discovery import generate_PWMs_from_A
from motifcompass.plotting.triplots import triplot
from motifcompass.representations import KmerRepresentation, PWMRepresentation
from motifcompass.tuning import SparseRDA_CV

__all__ = [
    "KmerRepresentation",
    "PWMRepresentation",
    "SparseRDA",
    "SparseRDA_CV",
    "generate_PWMs_from_A",
    "match_genes",
    "read_fasta",
    "read_meme",
    "select_terms",
    "triplot",
    "write_meme",
]
