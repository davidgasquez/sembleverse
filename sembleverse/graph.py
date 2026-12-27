"""One cosine graph for related links, manifold projection and nested communities."""

import random

import numpy as np

from .models import normalize

SEED = 42


def neighbors(vectors: np.ndarray, k: int = 24) -> tuple[np.ndarray, np.ndarray]:
    """Exact inner product on unit vectors. Faiss tiles the search instead of storing N²."""
    import faiss

    n, dims = vectors.shape
    k = min(k, n - 1)
    index = faiss.IndexFlatIP(dims)
    index.add(vectors)
    values, ids = index.search(vectors, k + 1)
    # A query may not be among its own k+1 hits when there are identical inputs.
    valid = ids != np.arange(n)[:, None]
    valid[:, -1] = valid[:, :-1].sum(axis=1) < k
    indices = ids[valid].reshape(n, k).astype(np.int32)
    scores = values[valid].reshape(n, k).clip(-1, 1)
    return indices, scores


def centers(vectors, ids):
    """Sum members via a sparse membership matrix instead of scanning the rows per group."""
    from scipy.sparse import csr_matrix

    membership = csr_matrix((np.ones(len(ids), np.float32), (ids, np.arange(len(ids)))))
    return normalize(membership @ vectors)


def _tidy(ids, vectors, minimum):
    """Attach tiny communities to their closest substantial community by cosine."""
    sizes = np.bincount(ids)
    keep = np.flatnonzero(sizes >= minimum)
    if not len(keep):
        return np.zeros_like(ids)
    small = np.flatnonzero(sizes < minimum)
    if len(small):
        c = centers(vectors, ids)
        remap = np.arange(len(sizes))
        remap[small] = keep[(c[small] @ c[keep].T).argmax(axis=1)]
        ids = remap[ids]
    return np.unique(ids, return_inverse=True)[1].astype(np.int32)


def _cut(graph, resolution):
    return np.array(
        graph.community_leiden(
            objective_function="modularity",
            weights="weight",
            resolution=resolution,
            n_iterations=3,
        ).membership,
        np.int32,
    )


def _contract(graph, membership):
    # Retain self-loops so the next cut sees the original weighted degrees.
    combined = graph.copy()
    combined.contract_vertices(membership)
    combined.simplify(loops=False, combine_edges="sum")
    return combined


def hierarchy(vectors, indices, scores) -> np.ndarray:
    """Return a path of nested local IDs per document, broadest first."""
    import igraph as ig

    n = len(vectors)
    if n < 8 or np.allclose(vectors, vectors[0]):
        return np.zeros((n, 1), np.int32)
    k = min(indices.shape[1], max(2, min(12, n // 8)))
    # Weight a directed vote locally, then treat it as undirected. Reciprocal
    # votes count twice. Cap the influence of near-duplicate documents.
    strength = np.exp(np.minimum(scores[:, :k] - scores[:, k - 1 : k], 0.18) / 0.075)
    strength /= strength.sum(axis=1, keepdims=True)
    edges = np.column_stack(
        (np.repeat(np.arange(n, dtype=np.int32), k), indices[:, :k].ravel())
    )
    graph = ig.Graph(n=n, edges=edges, directed=False)
    graph.es["weight"] = strength.ravel()
    ig.set_random_number_generator(random.Random(SEED))
    try:
        # Coarsen the same graph rather than independently assigning every level.
        fine = _cut(graph, round(1 + 11 * (n / 100_000) ** 0.6))
        fine = _tidy(fine, vectors, min(36, max(2, int(n**0.34))))
        levels = [fine]
        if fine.max() >= 16:
            graph = _contract(graph, fine)
            parent = _cut(graph, round(1.5 + 4.5 * (n / 100_000) ** 0.45))
            middle = _tidy(parent[fine], vectors, max(10, n // 800))
            if middle.max() < fine.max():
                levels.append(middle)
                _, first = np.unique(fine, return_index=True)
                graph = _contract(graph, middle[first])
        if levels[-1].max() >= 16:
            parent = _cut(graph, 1.85)
            broad = _tidy(parent[levels[-1]], vectors, max(8, n // 150))
            if 0 < broad.max() < levels[-1].max():
                levels.append(broad)
        return np.column_stack(levels[::-1])
    finally:
        ig.set_random_number_generator(None)
