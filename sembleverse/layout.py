"""Standard PaCMAP with a shared neighbor graph, plus a nested atlas view."""

import numpy as np
from threadpoolctl import threadpool_limits

from .graph import SEED


def groups(ids):
    """IDs at each level are dense and zero-based."""
    return np.split(np.argsort(ids, kind="stable"), np.cumsum(np.bincount(ids))[:-1])


def _pairs(indices):
    sources = np.repeat(np.arange(len(indices), dtype=np.int32), indices.shape[1])
    return np.column_stack((sources, indices.ravel())).astype(np.int32, copy=False)


def project(vectors, indices, scores, method="pacmap"):
    """Use PaCMAP's local distance rescaling on the existing cosine candidates."""
    n = len(vectors)
    if n < 24 or np.allclose(vectors, vectors[0]):
        # PaCMAP cannot sample enough distinct mid-near and far pairs here.
        centered = vectors - vectors.mean(0)
        u, s, _ = np.linalg.svd(centered, full_matrices=False)
        if s[0] < 1e-5:
            theta = np.arange(n) * 2.4
            return (
                np.column_stack([np.sin(theta), np.cos(theta)])
                * np.sqrt(np.arange(1, n + 1))[:, None]
            )
        return u[:, :2] * s[:2]

    import pacmap

    k = min(7, (n - 1) // 4, indices.shape[1])
    distance = np.sqrt(np.maximum(0, 2 * (1 - scores)))
    sigma = np.maximum(distance[:, 3:6].mean(1), 0.05)
    scaled = distance**2 / (sigma[:, None] * sigma[indices])
    chosen = np.take_along_axis(indices, scaled.argsort(1)[:, :k], axis=1)
    reducer = pacmap.LocalMAP if method == "localmap" else pacmap.PaCMAP
    result = reducer(
        n_neighbors=k,
        pair_neighbors=_pairs(chosen),
        apply_pca=False,
        num_iters=(55, 55, 120),
        random_state=SEED,
    ).fit_transform(vectors, init="pca")
    if not np.isfinite(result).all():
        raise ValueError(f"{method} returned invalid coordinates")
    return result


def _refine(vectors, coords, leaves):
    """Optimize all leaf maps together, without any attractive or repulsive edges between leaves."""
    n = len(vectors)
    k = 4
    if len(leaves) < 2 or min(map(len, leaves)) < 4 * k:
        return coords

    import pacmap

    rng = np.random.default_rng(SEED)
    near = np.empty((n, k), np.int32)
    far = np.empty((n, k * 2), np.int32)
    # Tile the products even for a very uneven partition. Sorting all neighbors
    # or building a square matrix for the whole corpus would be unnecessary.
    with threadpool_limits(limits=1, user_api="blas"):
        for members in leaves:
            x = vectors[members]
            for start in range(0, len(x), 256):
                rows = members[start : start + 256]
                distance = -(x[start : start + 256] @ x.T)
                diagonal = np.arange(len(rows))
                distance[diagonal, start + diagonal] = np.inf
                nbr = np.argpartition(distance, k, axis=1)[:, :k]
                near[rows] = members[nbr]
                sample = rng.random(distance.shape, dtype=np.float32)
                sample[diagonal, start + diagonal] = np.inf
                np.put_along_axis(sample, nbr, np.inf, axis=1)
                far[rows] = members[np.argpartition(sample, 2 * k, axis=1)[:, : 2 * k]]
    # The global map already supplies the initialization. Only the final
    # near/far phase is needed to reveal structure inside each neighborhood.
    reducer = pacmap.PaCMAP(
        n_neighbors=k,
        pair_neighbors=_pairs(near),
        pair_FP=_pairs(far),
        pair_MN=np.empty((0, 2), dtype=np.int32),
        MN_ratio=0,
        random_state=SEED,
        num_iters=(0, 0, 110),
        apply_pca=False,
    )
    init = coords + rng.normal(size=coords.shape).astype("f") * 0.002
    return reducer.fit_transform(vectors, init=init)


def _relax(points, radii, aspect):
    """Resolve collisions while anchoring siblings to their projected relative positions."""
    if len(radii) == 1:
        return np.zeros((1, 2))
    r = radii[:, None]
    size = np.linalg.norm(r)
    anchor = points - np.average(points, axis=0, weights=radii**2)
    anchor = anchor / np.maximum(np.std(anchor, 0), 1e-5) * size * 0.45
    anchor /= np.maximum(1, np.linalg.norm(anchor, axis=1, keepdims=True) / size)
    anchor += np.random.default_rng(SEED).normal(size=anchor.shape) * 0.003 * size
    anchor[:, 0] *= aspect
    x = anchor.copy()
    # Nearby light groups get displaced more than heavy ones.
    weights = r.T / (r + r.T)
    for _ in range(50):
        delta = x[:, None] - x[None, :]
        distances = np.maximum(1e-6, np.linalg.norm(delta, axis=2))
        overlap = np.maximum(0, (r + r.T) / distances - 1) * weights
        push = np.sum(delta * overlap[:, :, None], axis=1)
        x += (
            0.68 * push
            - (x - anchor) * 0.036
            - x * np.array([1 / aspect, aspect]) * 0.023
        )
    return x - np.average(x, axis=0, weights=radii**2)


def atlas(vectors, coords, paths):
    """Pack nested communities, then distribute links by their local projections."""
    if len(coords) < 24 or paths[:, 0].max() == 0:
        return coords.copy()
    origins = np.zeros((1, 2))
    outer = np.array([len(coords) ** 0.5])
    for depth, ids in enumerate(paths.T):
        clusters = groups(ids)
        anchors = np.array([np.median(coords[rows], 0) for rows in clusters])
        sizes = np.bincount(ids) ** 0.46
        parent = (
            np.array([paths[g[0], depth - 1] for g in clusters])
            if depth
            else np.zeros(len(clusters))
        )
        locations = np.empty_like(anchors)
        for pid, origin in enumerate(origins):
            children = np.flatnonzero(parent == pid)
            offsets = _relax(anchors[children], sizes[children], 1 if depth else 1.4)
            if depth:
                extent = np.linalg.norm(offsets, axis=1) + sizes[children]
                offsets *= outer[pid] / np.percentile(extent, 90)
            locations[children] = origin + offsets
        origins, outer = locations, sizes

    refined = _refine(vectors, coords, clusters)
    result = np.empty_like(coords)
    rng = np.random.default_rng(SEED)
    for i, rows in enumerate(clusters):
        local = refined[rows] - np.median(refined[rows], 0)
        d = np.linalg.norm(local, axis=1, keepdims=True)
        radius = max(np.percentile(d, 65), 1e-6)
        local /= radius * 0.65 + d * 0.57
        # A tiny offset leaves individually selectable points for identical texts.
        local += rng.normal(size=local.shape) * 0.016
        result[rows] = origins[i] + outer[i] * 0.73 * local
    if not np.isfinite(result).all():
        raise ValueError("Invalid local map coordinates")
    return result
