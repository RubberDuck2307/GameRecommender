"""(Brute-force) Nearest-Neighbour Search over game vectors.

This is the ground truth for the HNSW index: it compares a query with every
stored vector, so its answers are always correct, but each query costs O(n * d)
(n vectors, d dimensions). HNSW will be judged by how close it gets to these
answers (recall@k) and how much faster it is.

Usage:
    index = BruteForceIndex(metric="cosine").fit(vectors, ids=appids)
    ids, distances = index.search(query_vector, k=10)
    ids, distances = index.similar_to(620, k=10)      # games similar to Portal 2
"""

import numpy as np

METRICS = ("cosine", "euclidean")


class BruteForceIndex:
    """Exact k-nearest-neighbour search with cosine or Euclidean distance.

    cosine distance    = 1 - cos(angle)   in [0, 2]; 0 means same direction
    euclidean distance = ||a - b||        in [0, inf)

    Cosine compares the shape of two profiles (which aspects dominate),
    ignoring overall magnitude. 
    
    Euclidean also counts magnitude differences.
    """

    def __init__(self, metric: str = "cosine"):
        if metric not in METRICS:
            raise ValueError(f"metric must be one of {METRICS}, got {metric!r}")
        self.metric = metric
        self.vectors = None   # (n, d) array as stored for searching
        self.ids = None       # (n,) array of item ids, e.g. Steam app ids
        self._row_of = {}     # item id -> row number

    def fit(self, vectors, ids=None) -> "BruteForceIndex":
        """Store the vectors. ids defaults to 0..n-1. Returns self."""
        vectors = np.asarray(vectors, dtype=np.float64)
        if vectors.ndim != 2 or len(vectors) == 0:
            raise ValueError("vectors must be a non-empty 2-D array (n, d)")
        ids = np.arange(len(vectors)) if ids is None else np.asarray(ids)
        if len(ids) != len(vectors):
            raise ValueError("ids and vectors must have the same length")
        if len(set(ids.tolist())) != len(ids):
            raise ValueError("ids must be unique")

        if self.metric == "cosine":
            # Normalise once, so cosine similarity is just a dot product.
            vectors = self._normalise(vectors)
        self.vectors, self.ids = vectors, ids
        self._row_of = {item: row for row, item in enumerate(ids.tolist())}
        return self

    def distances(self, query) -> np.ndarray:
        """Distance from one query vector to every stored vector, shape (n,)."""
        self._check_fitted()
        query = np.asarray(query, dtype=np.float64)
        if query.shape != (self.vectors.shape[1],):
            raise ValueError(f"query must have shape ({self.vectors.shape[1]},)")
        if self.metric == "cosine":
            return 1.0 - self.vectors @ self._normalise(query[None, :])[0]
        return np.linalg.norm(self.vectors - query, axis=1)

    def search(self, query, k: int = 10, exclude=None):
        """Return (ids, distances) of the k nearest stored items, closest first.

        exclude: optional collection of ids to skip (e.g. the query game
        itself, or games the user already owns).
        """
        dist = self.distances(query)
        if exclude:
            rows = [self._row_of[item] for item in exclude if item in self._row_of]
            dist = dist.copy()
            dist[rows] = np.inf
        k = min(k, int(np.isfinite(dist).sum()))
        if k <= 0:
            return self.ids[:0], dist[:0]
        # argpartition finds the k smallest in O(n); then only those k get sorted.
        top = np.argpartition(dist, k - 1)[:k]
        top = top[np.argsort(dist[top], kind="stable")]
        return self.ids[top], dist[top]

    def similar_to(self, item_id, k: int = 10):
        """The k items most similar to a stored item, excluding the item itself."""
        self._check_fitted()
        if item_id not in self._row_of:
            raise KeyError(f"unknown id {item_id!r}")
        return self.search(self.vectors[self._row_of[item_id]], k, exclude=[item_id])

    def vector_of(self, item_id) -> np.ndarray:
        """The stored vector of an item (normalised if the metric is cosine)."""
        self._check_fitted()
        return self.vectors[self._row_of[item_id]]

    @staticmethod
    def _normalise(vectors: np.ndarray) -> np.ndarray:
        # Zero vectors (e.g. a game whose reviews mention no aspect) have no
        # direction; leaving them at zero gives them distance 1 to everything.
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return vectors / norms

    def _check_fitted(self):
        if self.vectors is None:
            raise RuntimeError("call fit() before searching")


def recall_at_k(true_ids, found_ids) -> float:
    """Share of the true k nearest neighbours that an approximate search found.

    Used to score HNSW against BruteForceIndex: 1.0 means identical result sets.
    """
    true_ids = list(true_ids)
    if not true_ids:
        return 1.0
    return len(set(true_ids) & set(found_ids)) / len(true_ids)