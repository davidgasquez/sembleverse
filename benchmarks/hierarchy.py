"""Compare partition structure with disjoint collections and the same cosine graph."""

import argparse
from pathlib import Path

import numpy as np
import orjson
from sklearn.metrics import adjusted_mutual_info_score

from sembleverse import storage


def measure(labels, neighbors, sample):
    groups = sample["groups"]
    subset = np.concatenate(groups)
    target = np.repeat(np.arange(len(groups)), list(map(len, groups)))
    match = labels[neighbors[:, :8]] == labels[:, None]
    counts = np.bincount(labels)
    return {
        "topics": int(np.count_nonzero(counts)),
        "smallest": int(counts[counts > 0].min()),
        "largest": int(counts.max()),
        "edge_fraction": float(match.mean()),
        "collection_ami": adjusted_mutual_info_score(target, labels[subset]),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build", type=Path, default=Path("data"))
    parser.add_argument("--geometry", type=Path, default=Path("data/bench/geometry"))
    parser.add_argument(
        "--sample", type=Path, default=Path("data/validation/sample.json")
    )
    parser.add_argument("--out", type=Path, default=Path("data/bench/hierarchy.json"))
    args = parser.parse_args()
    sample = orjson.loads(args.sample.read_bytes())
    with np.load(args.build / "semble-embedding.npz") as arrays:
        if arrays["source"] != sample["source"]:
            parser.error("Choose a sample and a build based on the same JSONL")
        paths, neighbors = arrays["hierarchy"], arrays["neighbors"]
    with np.load(args.build / "cache/graph.npz") as arrays:
        if not np.array_equal(neighbors, arrays["indices"]):
            parser.error("Build and graph cache differ")
        learned = arrays["paths"]
    report = {
        "sample": storage.checksum(args.sample),
        "sha256": sample["source"],
        "graph": [measure(ids, neighbors, sample) for ids in learned.T],
        "published": [measure(ids, neighbors, sample) for ids in paths.T],
    }
    legacy = args.geometry / "legacy-clusters.npy"
    if legacy.exists():
        reference = orjson.loads((args.geometry / "legacy.json").read_bytes())
        current = orjson.loads((args.geometry / "current.json").read_bytes())
        if reference.get("vector_sha256") != current["vector_sha256"]:
            parser.error("Use matching legacy and current geometry measurements")
        with np.load(args.geometry / "atlas.npz") as run:
            if not np.array_equal(run["neighbors"], neighbors):
                parser.error("Build and measured neighbors differ")
        report["legacy"] = measure(np.load(legacy), neighbors, sample)
    storage.write_json(args.out, report)
    print(report)


if __name__ == "__main__":
    main()
