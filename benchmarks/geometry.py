"""Measure geometry on fixed vectors. Do not invoke the legacy external labeler."""

import argparse
import hashlib
from pathlib import Path
from time import perf_counter

import numpy as np
import orjson
from scipy.spatial import cKDTree

from benchmarks.measure import legacy_module
from sembleverse.storage import save_arrays, write_json


def overlap(truth, proposed, k):
    """Fraction of top-k IDs recovered. Equal cosine scores can swap IDs."""
    if len(truth) != len(proposed) or min(truth.shape[1], proposed.shape[1]) < k:
        raise ValueError("Incompatible neighbor lists")
    return float((truth[:, None, :k] == proposed[:, :k, None]).any(axis=2).mean())


def hnsw(vectors):
    import faiss

    index = faiss.IndexHNSWFlat(vectors.shape[1], 24, faiss.METRIC_INNER_PRODUCT)
    index.hnsw.efConstruction = 80
    index.hnsw.efSearch = 96
    index.add(vectors)
    indices = index.search(vectors, 25)[1]
    keep = indices != np.arange(len(indices))[:, None]
    keep[:, -1] = keep[:, :-1].sum(axis=1) < 24
    return indices[keep].reshape(len(indices), 24)


def metrics(vectors, truth, coords):
    k = min(truth.shape[1], 10)
    hits = cKDTree(coords).query(coords, k=k + 1)[1]
    # Drop self, including in the case of tied two-dimensional coordinates.
    keep = hits != np.arange(len(truth))[:, None]
    keep[:, -1] = keep[:, :-1].sum(1) < k
    hits = hits[keep].reshape(-1, k)
    recall = overlap(truth, hits, k)

    # Random ordered triplets. Use chunking so no full pairwise matrix is needed.
    rng = np.random.default_rng(42)
    agree, total = 0, 0
    for _ in range(32):
        a, b, c = rng.integers(len(truth), size=(3, 2048))
        high = np.einsum("ij,ij->i", vectors[a], vectors[b] - vectors[c])
        low = np.linalg.norm(coords[a] - coords[c], axis=1) - np.linalg.norm(
            coords[a] - coords[b], axis=1
        )
        valid = (a != b) & (b != c) & (a != c) & (np.abs(high) > 1e-6)
        agree += (high[valid] * low[valid] > 0).sum()
        total += valid.sum()
    return {
        "recall_at_10": float(recall),
        "triplet_agreement": float(agree / max(1, total)),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--vectors", type=Path, help="Numpy array of normalized vectors"
    )
    parser.add_argument("--input", type=Path, default=Path("data/semble-links.jsonl"))
    parser.add_argument("--cache", type=Path, default=Path("data/cache"))
    parser.add_argument("--model", default="hybrid")
    parser.add_argument("--out", type=Path, default=Path("data/bench/geometry"))
    parser.add_argument("--legacy-script", type=Path)
    parser.add_argument(
        "--ann",
        action="store_true",
        help="Also test approximate HNSW against the exact graph",
    )
    parser.add_argument(
        "--built",
        type=Path,
        help="Report metrics on a completed build, including any catalog grouping",
    )
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    if args.vectors:
        vectors = np.load(args.vectors, allow_pickle=False)
    else:
        from sembleverse import records
        from sembleverse.vectors import embed

        links = records.load(args.input)
        texts = records.texts(links)
        vectors, _ = embed(
            texts,
            args.model,
            args.cache,
            Path("data/models"),
            links=links,
            threads=8,
            offline=True,
        )
    timings = {
        "n": len(vectors),
        "dims": vectors.shape[1],
        "vector_sha256": hashlib.sha256(vectors.tobytes()).hexdigest(),
    }

    def timed(name, fn, *inputs):
        print(f"Starting {name}", flush=True)
        start = perf_counter()
        out = fn(*inputs)
        timings[name] = perf_counter() - start
        print(name, timings[name], flush=True)
        return out

    if args.legacy_script:
        base = legacy_module(args.legacy_script)
        pca = timed("pca", base.reduce_with_pca, vectors)
        raw = timed("umap2d", base.project, pca)
        np.save(args.out / "umap.npy", raw)
        try:
            labels = timed("umap10d_hdbscan", base.cluster, pca)
            timings["clusters"] = int(labels.max() + 1)
            np.save(args.out / "legacy-clusters.npy", labels)
        except RuntimeError as err:
            timings["clustering_error"] = str(err)
        old_knn = timed("nndescent", base.semantic_neighbors, vectors, 8)
        np.save(args.out / "nndescent.npy", old_knn)
        write_json(args.out / "legacy.json", timings)
        print(timings, flush=True)
        return

    from sembleverse import graph, layout

    knn, scores = timed("exact", graph.neighbors, vectors)
    paths = timed("leiden", graph.hierarchy, vectors, knn, scores)
    timings["clusters"] = (paths.max(0) + 1).tolist()
    if args.built:
        with np.load(args.built) as data:
            if not np.array_equal(data["neighbors"], knn):
                raise ValueError("This artifact was built with a different graph")
            paths = data["hierarchy"]
            timings["built_clusters"] = (paths.max(0) + 1).tolist()
            timings["built_metrics"] = metrics(vectors, knn, data["coordinates"])
            timings["built_projection_metrics"] = metrics(
                vectors, knn, data["projection"]
            )
    for method in ["pacmap", "localmap"]:
        raw = timed(method, layout.project, vectors, knn, scores, method)
        timings[f"{method}_metrics"] = metrics(vectors, knn, raw)
        if method == "pacmap":
            atlas = timed("atlas", layout.atlas, vectors, raw, paths)
            timings["atlas_metrics"] = metrics(vectors, knn, atlas)
            save_arrays(
                args.out / "atlas.npz",
                atlas=atlas,
                projection=raw,
                hierarchy=paths,
                neighbors=knn,
            )
    if (args.out / "umap.npy").is_file() and (args.out / "legacy.json").is_file():
        baseline = orjson.loads((args.out / "legacy.json").read_bytes())
        if baseline.get("vector_sha256") != timings["vector_sha256"]:
            raise ValueError(
                "Run the baseline on the same vectors first or use a clean --out location"
            )
        timings["umap_metrics"] = metrics(vectors, knn, np.load(args.out / "umap.npy"))
        timings["nndescent_recall_8"] = overlap(
            knn, np.load(args.out / "nndescent.npy"), 8
        )
    if args.ann:
        if len(vectors) < 25:
            parser.error("--ann needs at least 25 records")
        approximate = timed("hnsw", hnsw, vectors)
        timings["hnsw_recall_8"] = overlap(knn, approximate, 8)
        timings["hnsw_recall_24"] = overlap(knn, approximate, 24)
    write_json(args.out / "current.json", timings)
    print(timings, flush=True)


if __name__ == "__main__":
    main()
