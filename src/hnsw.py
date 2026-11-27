"""Hierarchical Navigable Small World (HNSW) graph for approximate nearest-neighbour search.

Implementation of Malkov & Yashunin, "Efficient and robust approximate nearest
neighbor search using Hierarchical Navigable Small World graphs"
(arXiv:1603.09320). Algorithm numbers below refer to that paper.

Idea in one paragraph: the bottom layer (layer 0) is a navigable small-world
graph containing every item, exactly like src/nsw.py. On top of it sit layers
with fewer and fewer items: each item is copied to layer 1 with probability
about 1/M, to layer 2 with probability about 1/M^2, and so on. Upper layers are
sparse, so their links span long distances ("highways"). A search enters at the
top, moves greedily towards the query on each layer, and uses the best node
found as the starting point one layer down, finishing with a wide search on
layer 0. Starting near the answer means few steps are needed on the dense
bottom layer, so the work per query grows roughly with log(n) instead of n.

Parameters:
    M               links per node on layers >= 1 (layer 0 allows 2M)
    ef_construction search width while inserting (graph quality vs. build time)
    ef (at query)   search width on layer 0 (accuracy vs. query work)
    heuristic       neighbour selection: True = paper's Algorithm 4 (spread-out
                    links), False = simply the M closest (Algorithm 3)

Usage:
    index = HNSWIndex(M=8, ef_construction=64).fit(vectors, ids=appids)
    ids, distances = index.search(query_vector, k=10, ef=50)
    ids, distances = index.similar_to(620, k=10)
"""

import heapq
import math

import numpy as np


class HNSWIndex:
    """Multi-layer navigable small-world graph with cosine distance.

    Vectors are normalised to length 1 in fit(), so
    cosine distance = 1 - dot product (same convention as BruteForceIndex).
    """

    def __init__(self, M: int = 8, ef_construction: int = 64,
                 heuristic: bool = True, seed: int = 42):
        if M < 2 or ef_construction < 1:
            raise ValueError("M must be at least 2 and ef_construction at least 1")
        self.M = M
        self.M_max = M                   # link cap on layers >= 1
        self.M_max0 = 2 * M              # link cap on layer 0 (paper's advice)
        self.m_L = 1.0 / math.log(M)     # level normalisation (paper's advice)
        self.ef_construction = ef_construction
        self.heuristic = heuristic
        self.seed = seed
        self.vectors = None              # (n, d) normalised vectors
        self.ids = None                  # (n,) item ids, e.g. Steam app ids
        self.layers = []                 # layers[l] = {row: [linked rows]}
        self.entry_point = None          # a node on the top layer
        self.distance_count = 0          # distance computations (cost measure)
        self._row_of = {}

    # ------------------------------------------------------------------ build
    def fit(self, vectors, ids=None) -> "HNSWIndex":
        """Insert all vectors one by one, in random order. Returns self."""
        vectors = np.asarray(vectors, dtype=np.float64)
        if vectors.ndim != 2 or len(vectors) == 0:
            raise ValueError("vectors must be a non-empty 2-D array (n, d)")
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        self.vectors = vectors / norms
        self.ids = np.arange(len(vectors)) if ids is None else np.asarray(ids)
        self._row_of = {item: row for row, item in enumerate(self.ids.tolist())}
        self.layers, self.entry_point = [], None

        rng = np.random.default_rng(self.seed)
        order = rng.permutation(len(vectors))
        # Level of each node: floor(-ln(U) * m_L) with U uniform in (0, 1].
        # This gives P(level >= l) = M^(-l): each layer keeps ~1/M of the one below.
        levels = np.floor(-np.log(1.0 - rng.random(len(vectors))) * self.m_L)
        for row, level in zip(order, levels.astype(int)):
            self._insert(int(row), int(level))
        self.distance_count = 0          # count only query work from here on
        return self

    def _insert(self, row: int, level: int) -> None:
        """Algorithm 1: add one node to every layer from `level` down to 0."""
        query = self.vectors[row]
        while len(self.layers) <= level:            # new top layer(s)
            self.layers.append({})
        for l in range(level + 1):
            self.layers[l][row] = []

        if self.entry_point is None:                # very first node
            self.entry_point = row
            return

        top = self._level_of_entry()
        entry = [self.entry_point]
        # Phase 1: above the new node's level, just find a good starting point
        # (greedy search, width 1), moving down one layer at a time.
        for l in range(top, level, -1):
            entry = [self._search_layer(query, entry, 1, l)[0][1]]

        # Phase 2: on each layer the node lives on, find candidates (width
        # ef_construction), pick links, connect both ways, prune if over the cap.
        for l in range(min(top, level), -1, -1):
            found = self._search_layer(query, entry, self.ef_construction, l)
            links = self._select_neighbors(query, found, self.M)
            self.layers[l][row] = links
            cap = self.M_max0 if l == 0 else self.M_max
            for node in links:
                node_links = self.layers[l][node]
                node_links.append(row)
                if len(node_links) > cap:
                    cand = sorted(zip(self._distances(self.vectors[node], node_links),
                                      node_links))
                    self.layers[l][node] = self._select_neighbors(
                        self.vectors[node], cand, cap)
            entry = [node for _, node in found]     # all found nodes seed next layer

        if level > top:                             # new node is now the highest
            self.entry_point = row

    def _select_neighbors(self, query, candidates, m: int):
        """Choose up to m links from candidates [(distance, row)] sorted closest first.

        Simple (Algorithm 3): the m closest.
        Heuristic (Algorithm 4): take a candidate only if it is closer to the
        query than to every link already chosen. This skips candidates that are
        "behind" an already chosen neighbour, so links point in different
        directions and the graph stays connected across clusters.
        """
        if not self.heuristic:
            return [node for _, node in candidates[:m]]
        chosen, chosen_vectors = [], []
        for d, node in candidates:
            if len(chosen) == m:
                break
            if chosen_vectors:
                to_chosen = 1.0 - np.array(chosen_vectors) @ self.vectors[node]
                self.distance_count += len(chosen_vectors)
                if np.any(to_chosen < d):
                    continue
            chosen.append(node)
            chosen_vectors.append(self.vectors[node])
        return chosen

    # ----------------------------------------------------------------- search
    def _distances(self, query: np.ndarray, rows) -> np.ndarray:
        """Cosine distance from query to the given rows (counted)."""
        self.distance_count += len(rows)
        return 1.0 - self.vectors[rows] @ query

    def _search_layer(self, query: np.ndarray, entry_points, ef: int, layer: int):
        """Algorithm 2: best-first search on one layer (same as src/nsw.py).

        candidates: nodes still to expand, closest first (min-heap)
        results:    best ef nodes so far (max-heap, worst on top)
        Stops when the closest unexpanded candidate is further than the worst
        result. Returns [(distance, row)], closest first.
        """
        links = self.layers[layer]
        entry_points = list(entry_points)
        visited = set(entry_points)
        dist = self._distances(query, entry_points)
        candidates = list(zip(dist, entry_points))
        results = [(-d, node) for d, node in candidates]
        heapq.heapify(candidates)
        heapq.heapify(results)
        while len(results) > ef:
            heapq.heappop(results)

        while candidates:
            d_closest, node = heapq.heappop(candidates)
            if d_closest > -results[0][0]:
                break
            unseen = [n for n in links[node] if n not in visited]
            if not unseen:
                continue
            visited.update(unseen)
            for d, n in zip(self._distances(query, unseen), unseen):
                if len(results) < ef or d < -results[0][0]:
                    heapq.heappush(candidates, (d, n))
                    heapq.heappush(results, (-d, n))
                    if len(results) > ef:
                        heapq.heappop(results)
        return sorted((-neg_d, node) for neg_d, node in results)

    def search(self, query, k: int = 10, ef: int = 50, exclude=None):
        """Algorithm 5: approximate k nearest items, returns (ids, distances).

        Greedy (width 1) from the top layer down to layer 1, then a search of
        width ef on layer 0. ef is raised to at least k (+ excluded items).
        """
        if self.vectors is None:
            raise RuntimeError("call fit() before searching")
        query = np.asarray(query, dtype=np.float64)
        norm = np.linalg.norm(query)
        query = query / norm if norm else query
        excluded = {self._row_of[i] for i in (exclude or ()) if i in self._row_of}

        entry = [self.entry_point]
        for l in range(self._level_of_entry(), 0, -1):
            entry = [self._search_layer(query, entry, 1, l)[0][1]]
        found = self._search_layer(query, entry, max(ef, k + len(excluded)), 0)
        found = [(d, row) for d, row in found if row not in excluded][:k]
        rows = [row for _, row in found]
        return self.ids[rows], np.array([d for d, _ in found])

    def similar_to(self, item_id, k: int = 10, ef: int = 50):
        """The k items most similar to a stored item, excluding the item itself."""
        row = self._row_of[item_id]
        return self.search(self.vectors[row], k, ef, exclude=[item_id])

    # ---------------------------------------------------------------- inspect
    def _level_of_entry(self) -> int:
        return max(l for l, layer in enumerate(self.layers) if self.entry_point in layer)

    def layer_sizes(self):
        """Number of nodes on each layer, bottom (layer 0) first."""
        return [len(layer) for layer in self.layers]