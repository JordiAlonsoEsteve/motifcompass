"""motifcompass: visualize gene regulation"""

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("motifcompass")  # single source of truth: pyproject.toml
except PackageNotFoundError:  # running from source without installing
    __version__ = "0.0.0+unknown"


from motifcompass.model import SparseRDA
from motifcompass.io import read_fasta, read_meme, match_genes
from motifcompass.representations import KmerRepresentation, PWMRepresentation
from motifcompass.tuning import SparseRDA_CV
from motifcompass.plotting.triplots import triplot

__all__ = [
    "SparseRDA",
    "SparseRDA_CV",
    "match_genes",
    "read_fasta",
    "read_meme",
    "KmerRepresentation",
    "PWMRepresentation",
    "triplot",
]
