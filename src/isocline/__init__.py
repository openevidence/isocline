"""ISOCLINE: Donor-level differential expression across single-cell and bulk counts."""
from .api import bulk, de, IsoclineResult
from ._meta import meta_de, MetaResult

__version__ = "1.6.1"
__all__ = ["bulk", "de", "meta_de", "IsoclineResult", "MetaResult", "__version__"]
