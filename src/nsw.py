"""Navigable Small World (NSW) graph: approximate nearest-neighbour search.

This is the single-layer core of HNSW (Malkov & Yashunin, arXiv:1603.09320).
HNSW stacks several of these graphs; its bottom layer works exactly like this.

Idea: every item is a node, linked to some of its most similar items. To answer
a query, start at an entry node and keep moving to neighbours that are closer
to the query. Only the nodes we pass through get their distance computed, so a
query touches a small part of the data instead of all of it (brute force).

Parameters controlling the accuracy/speed trade-off:
    M               links created per new node (graph density)
    ef_construction search width while building (graph quality)
    ef (at query)   search width while querying (accuracy vs. work)

Usage:
    index = NSWIndex(M=8, ef_construction=64).fit(vectors, ids=appids)
    ids, distances = index.search(query_vector, k=10, ef=50)
    ids, distances = index.similar_to(620, k=10)
"""

import heapq

import numpy as np


class NSWIndex:
    """Single-layer navigable small-world graph with cosine distance.

    Vectors are normalised to length 1 in fit(), so
    cosine distance = 1 - dot product (same convention as BruteForceIndex).
    """

    def __init__(self, M: int = 8, ef_construction: int = 64, seed: int = 42):
        if M < 1 or ef_construction < 1:
            raise ValueError("M and ef_construction must be at least 1")
        self.M = M
        self.M_max = 2 * M          # cap on links per node (the paper's Mmax0 = 2M)
        self.ef_construction = ef_construction
        self.seed = seed
        self.vectors = None         # (n, d) normalised vectors
        self.ids = None             # (n,) item ids, e.g. Steam app ids
        self.neighbors = []         # neighbors[row] = list of linked rows
        self.entry_point = None     # row where every search starts
        self.distance_count = 0     # distance computations so far (cost measure)
        self._row_of = {}

    # ------------------------------------------------------------------ build
    def fit(self, vectors, ids=None) -> "NSWIndex":
        """Insert all vectors one by one, in random order. Returns self."""
        vectors = np.asarray(vectors, dtype=np.float64)
        if vectors.ndim != 2 or len(vectors) == 0:
            raise ValueError("vectors must be a non-empty 2-D array (n, d)")
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        self.vectors = vectors / norms
        self.ids = np.arange(len(vectors)) if ids is None else np.asarray(ids)
        self._row_of = {item: row for row, item in enumerate(self.ids.tolist())}
        self.neighbors = [[] for _ in range(len(vectors))]
        self.entry_point = None

        # Random order: inserting in file order (e.g. sorted app ids) could
        # build a lopsided graph if similar items happen to be stored together.
        order = np.random.default_rng(self.seed).permutation(len(vectors))
        for row in order:
            self._insert(int(row))
        self.distance_count = 0     # count only query work from here on
        return self

    def _insert(self, row: int) -> None:
        """Link a new node to the M closest nodes the graph can find for it."""
        if self.entry_point is None:            # first node: nothing to link to
            self.entry_point = row
            return
        found = self._search_layer(self.vectors[row], [self.entry_point],
                                   self.ef_construction)
        new_links = [node for _, node in found[:self.M]]   # closest first
        self.neighbors[row] = new_links
        for node in new_links:                  # links go both ways
            self.neighbors[node].append(row)
            if len(self.neighbors[node]) > self.M_max:
                self._shrink(node)

    def _shrink(self, node: int) -> None:
        """Keep only a node's M_max closest links (simple selection)."""
        links = self.neighbors[node]
        dist = self._distances(self.vectors[node], links)
        keep = np.argsort(dist, kind="stable")[:self.M_max]
        self.neighbors[node] = [links[i] for i in keep]

    # ----------------------------------------------------------------- search
    def _distances(self, query: np.ndarray, rows) -> np.ndarray:
        """Cosine distance from query to the given rows (counted)."""
        self.distance_count += len(rows)
        return 1.0 - self.vectors[rows] @ query

    def _search_layer(self, query: np.ndarray, entry_points, ef: int):
        """Best-first search of the graph (Algorithm 2 in the paper).

        Keeps two sets:
          candidates  nodes still to expand, closest first (min-heap)
          results     best ef nodes found so far (max-heap, worst on top)
        Stops when the closest unexpanded candidate is further away than the
        worst of the current results: no unexplored path can improve them.
        With ef = 1 this is plain greedy search, which can get stuck at a
        node whose neighbours are all further away (a local minimum); a larger
        ef keeps backup paths open. Returns [(distance, row)], closest first.
        """
        entry_points = list(entry_points)
        visited = set(entry_points)
        dist = self._distances(query, entry_points)
        candidates = [(d, node) for d, node in zip(dist, entry_points)]
        results = [(-d, node) for d, node in candidates]
        heapq.heapify(candidates)
        heapq.heapify(results)
        while len(results) > ef:
            heapq.heappop(results)

        while candidates:
            d_closest, node = heapq.heappop(candidates)
            if d_closest > -results[0][0]:      # worst result is closer: done
                break
            unseen = [n for n in self.neighbors[node] if n not in visited]
            if not unseen:
                continue
            visited.update(unseen)
            for d, n in zip(self._distances(query, unseen), unseen):
                if len(results) < ef or d < -results[0][0]:
                    heapq.heappush(candidates, (d, n))
                    heapq.heappush(results, (-d, n))
                    if len(results) > ef:
                        heapq.heappop(results)    # drop the current worst
        return sorted((-neg_d, node) for neg_d, node in results)

    def search(self, query, k: int = 10, ef: int = 50, exclude=None):
        """Approximate k nearest items: returns (ids, distances), closest first.

        ef is the search width; it is raised to at least k (+ excluded items).
        """
        if self.vectors is None:
            raise RuntimeError("call fit() before searching")
        query = np.asarray(query, dtype=np.float64)
        norm = np.linalg.norm(query)
        query = query / norm if norm else query
        excluded = {self._row_of[i] for i in (exclude or ()) if i in self._row_of}
        found = self._search_layer(query, [self.entry_point],
                                   max(ef, k + len(excluded)))
        found = [(d, row) for d, row in found if row not in excluded][:k]
        rows = [row for _, row in found]
        return self.ids[rows], np.array([d for d, _ in found])

    def similar_to(self, item_id, k: int = 10, ef: int = 50):
        """The k items most similar to a stored item, excluding the item itself."""
        row = self._row_of[item_id]
        return self.search(self.vectors[row], k, ef, exclude=[item_id])

    def average_degree(self) -> float:
        """Mean number of links per node (a quick look at graph density)."""
        return float(np.mean([len(links) for links in self.neighbors]))