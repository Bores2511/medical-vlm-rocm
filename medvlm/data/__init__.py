"""Dataset adapters."""
from .mimic_cxr import MIMICCXRDataset
from .iu_xray import IUXRayDataset

__all__ = ["MIMICCXRDataset", "IUXRayDataset"]
