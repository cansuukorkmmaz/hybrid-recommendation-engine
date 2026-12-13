"""hybridrec: a reusable hybrid recommendation engine.

The package combines collaborative filtering (item-kNN and PureSVD matrix
factorisation), content-based filtering (TF-IDF item profiles) and a popularity
prior into a single, adaptive hybrid ranker that can be served over a REST API.
"""

__version__ = "1.0.0"

__all__ = ["__version__"]
