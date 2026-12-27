"""Look for other collection members in the full index, including the displayed eight."""

import argparse
import gzip
from pathlib import Path

import numpy as np
import orjson

from benchmarks.collections import intervals, metrics
from sembleverse import publish, records, storage, vectors

NAMES = ("hit1", "hit10", "p10", "ndcg10")


def displayed(labels, neighbors, sample):
    ids = neighbors[sample, :8]
    if (ids == sample[:, None]).any():
        raise ValueError("A document cannot recommend itself")
    same = labels[ids] == labels[sample, None]
    return {
        "queries": len(sample),
        "hit8": float(same.any(1).mean()),
        "p8": float(same.mean()),
    }


def check_cards(rows, links, neighbors):
    """Audit the default and alternate recommendations for every packed record."""
    hosts = [link.host for link in links]
    alternatives = new_site = none = 0
    for i, (row, link, ids) in enumerate(zip(rows, links, neighbors, strict=True)):
        if row[1] != link.url or row[2] != link.host:
            raise ValueError(f"Different URL or site on card {i}")
        if i in row[7] or row[7][:8] != ids[:8].tolist():
            raise ValueError(f"Wrong closest links on card {i}")

        def outside(items, source=link.host):
            # Take the earliest match per hostname, preserving similarity order.
            first = {}
            for idx in items:
                if hosts[idx] and hosts[idx] != source:
                    first.setdefault(hosts[idx], idx)
            return list(first.values())

        other = outside(row[7])
        if other != outside(ids.tolist())[:8]:
            raise ValueError(f"Wrong outside sites on card {i}")
        if other and other != row[7][:8]:
            alternatives += 1
        if not outside(row[7][:8]):
            none += 1
            new_site += bool(other)
    return {
        "cards": len(links),
        "alternative_available": alternatives,
        "no_outside_site_in_eight": none,
        "outside_site_recovered": new_site,
    }


def packed_rows(path):
    with path.open("rb") as f:
        for line in f:
            yield from orjson.loads(gzip.decompress(publish.unarmor(line)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--out", type=Path, default=Path("data/bench/corpus.json"))
    args = parser.parse_args()
    root = args.data
    source = root / "semble-links.jsonl"
    digest = storage.checksum(source)
    file = root / "validation/sample.json"
    original = root / "bench/upstream"
    sample = orjson.loads(file.read_bytes())
    if (
        sample["source"] != digest
        or storage.cached_object(original / "semble-vectors.json")["input_sha256"]
        != digest
    ):
        parser.error("Use the same link snapshot for both builds and validation")
    groups = sample["groups"]
    selected = np.concatenate(groups)
    links = records.load(source)
    labels = np.full(len(links), -1, dtype=np.int32)
    labels[selected] = np.repeat(np.arange(len(groups)), list(map(len, groups)))
    texts = records.texts(links)
    fingerprints = vectors.text_keys([s.casefold() for s in texts])
    hosts = np.unique([r.host for r in links], return_inverse=True)[1]
    result = {
        "sha256": digest,
        "sample": storage.checksum(file),
        "candidates": len(links),
    }
    group_scores = {}
    counts = None
    for name, folder in (
        ("legacy", original),
        ("fast", root / "fast"),
        ("hybrid", root),
    ):
        with np.load(folder / "semble-embedding.npz") as arrays:
            neighbors = arrays["neighbors"]
            if name == "legacy":
                matrix = np.load(original / "semble-vectors.npy", mmap_mode="r")
            else:
                matrix, key = vectors.embed(
                    texts,
                    name,
                    folder / "cache",
                    root / "models",
                    links=links,
                    threads=8,
                    offline=True,
                )
                if arrays["source"] != digest or arrays["fingerprint"] != key:
                    parser.error(f"Rebuild {name} with this link snapshot first")
        size, grouped = metrics(
            matrix, labels, hosts, fingerprints, True, per_group=True, queries=selected
        )
        if counts is not None and not np.array_equal(counts, size):
            raise ValueError("Inconsistent query eligibility")
        counts = size
        group_scores[name] = grouped
        result[name] = {
            "cross_host": {
                "queries": int(size.sum()),
                **dict(zip(NAMES, grouped.sum(0) / size.sum(), strict=True)),
            },
            "displayed": displayed(labels, neighbors, selected),
        }
        if name != "legacy":
            result[name]["recommendations"] = check_cards(
                packed_rows(folder / "cache" / publish.ROWS), links, neighbors
            )
        print(name, result[name], flush=True)
        del matrix
    result["hybrid_vs_legacy"] = intervals(
        counts, group_scores["hybrid"], group_scores["legacy"]
    )
    storage.write_json(args.out, result)
    print(result["hybrid_vs_legacy"])


if __name__ == "__main__":
    main()
