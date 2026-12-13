"""Data layer: dataset representation, loaders and generators."""

from hybridrec.data.dataset import Dataset, DataValidationError
from hybridrec.data.io import load_dataset, save_dataset

__all__ = ["DataValidationError", "Dataset", "load_dataset", "save_dataset"]
