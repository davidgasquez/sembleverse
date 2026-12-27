"""Measure label specificity on a separate local encoder and unsampled examples."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import orjson

from sembleverse import graph, layout, models, naming, records, storage, topics, vectors

SMALL = models.Model(
    "unsloth/Qwen3.5-0.8B-GGUF",
    "6ab461498e2023f6e3c1baea90a8f0fe38ab64d0",
    0,
    {
        "Qwen3.5-0.8B-Q4_K_M.gguf": "bd258782e35f7f458f8aced1adc053e6e92e89bc735ba3be89d38a06121dc517"
    },
)


def evaluate(documents, classes, labels):
    def rank(docs, targets):
        similarities = docs @ labels.T
        score = similarities[np.arange(len(docs)), targets]
        # Count ties against the label. Repeated headings should not inflate accuracy.
        ranks = (similarities >= score[:, None]).sum(axis=1)
        return {
            "r1": float(np.mean(ranks == 1)),
            "r10": float(np.mean(ranks <= 10)),
            "mrr": float(np.mean(1 / ranks)),
        }

    centers = graph.centers(documents, classes)
    return {
        "document": rank(documents, classes),
        "centroid": rank(centers, np.arange(len(centers))),
    }


def small_model(args, links, texts, published, fingerprint):
    """Run exactly the same naming procedure with a different local language model."""
    cache = args.build / "cache"
    features, signature = vectors.embed(
        texts, "hybrid", cache, args.models_dir, links=links, threads=8, offline=True
    )
    if signature != fingerprint:
        raise ValueError("Build the quality preset before this comparison")
    with np.load(cache / "graph.npz") as data:
        paths, neighbors = data["paths"], data["indices"]
    nodes = topics.tree(links, texts, features, paths)
    start = perf_counter()
    nodes, paths = naming.name_topics(
        nodes,
        paths,
        links,
        features,
        args.out / "small/qwen.json",
        args.models_dir,
        threads=8,
        offline=True,
        preset="hybrid",
        neighbors=neighbors,
        guide=orjson.loads(args.guide.read_bytes()),
        fresh=True,
        labeler=SMALL,
    )
    elapsed = perf_counter() - start
    leaves = [node for node in nodes if node["level"] == paths.shape[1] - 1]
    if [n["examples"] for n in leaves] != [n["examples"] for n in published]:
        raise ValueError("The two language models received different examples")
    storage.write_json(args.out / "small/cluster-labels.json", nodes)
    return leaves, elapsed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("data/semble-links.jsonl"))
    parser.add_argument("--build", type=Path, default=Path("data"))
    parser.add_argument("--out", type=Path, default=Path("data/bench/labels"))
    parser.add_argument("--models-dir", type=Path, default=Path("data/models"))
    parser.add_argument("--per-topic", type=int, default=12)
    parser.add_argument("--guide", type=Path, default=Path("subjects.json"))
    parser.add_argument(
        "--small",
        action="store_true",
        help="Compare the 0.8B variant on identical evidence",
    )
    parser.add_argument(
        "--prepare-small",
        action="store_true",
        help="Download the optional comparison weights and stop",
    )
    args = parser.parse_args()
    if args.prepare_small:
        print(SMALL.prepare(args.models_dir, offline=False))
        return
    digest = storage.checksum(args.input)
    with np.load(args.build / "semble-embedding.npz") as data:
        if data["source"] != digest:
            parser.error("Choose the input used for this build")
        paths = data["hierarchy"]
        fingerprint = str(data["fingerprint"])

    label_file = args.build / "cluster-labels.json"
    rows = orjson.loads(label_file.read_bytes())
    leaves = [node for node in rows if node["level"] == paths.shape[1] - 1]
    classes = paths[:, -1]
    ids = []
    rng = np.random.default_rng(42)
    for node, members in zip(leaves, layout.groups(classes), strict=True):
        candidates = np.setdiff1d(members, node["examples"])
        if not len(candidates):
            parser.error("Need at least one unused record from every leaf")
        ids.extend(
            rng.choice(candidates, min(args.per_topic, len(candidates)), replace=False)
        )
    links = records.load(args.input)
    texts = records.texts(links)
    candidates = {"published": leaves}
    small_seconds = None
    if args.small:
        candidates["small"], small_seconds = small_model(
            args, links, texts, leaves, fingerprint
        )
    report = {
        "sha256": digest,
        "labels_sha256": storage.checksum(label_file),
        "fingerprint": fingerprint,
        "sample": storage.key(np.array(ids).tolist()),
        "encoder": "granite",
        "topics": len(leaves),
        "links": len(ids),
        "address_labels": sum(bool(n.get("address_label")) for n in leaves),
    }
    alternatives = {
        "terms": [
            n["label"]
            if n.get("address_label")
            else topics.short_heading(n["terms"])
            or links[n["examples"][0]].host
            or links[n["examples"][0]].display[:36]
            for n in leaves
        ]
    }
    alternatives.update(
        {k: [n["label"] for n in layer] for k, layer in candidates.items()}
    )
    # Keep one fixed batch order for the shared document matrix. Evaluate
    # headings singly so dynamic int8 scaling cannot depend on nearby names.
    with models.encoder("granite", args.models_dir, offline=True, threads=4) as model:
        docs = models.encode(model, [texts[i][:200] for i in ids])
        headings = {}

        def measure(names, targets):
            for name in names:
                if name not in headings:
                    headings[name] = models.encode(model, [name])[0]
            result = evaluate(docs, targets, np.stack([headings[s] for s in names]))
            result["unique"] = len(set(n.casefold() for n in names))
            return result

        for key, names in alternatives.items():
            report[key] = measure(names, classes[ids])
            if key in candidates:
                report[key]["generated"] = sum(
                    bool(n.get("generated")) for n in candidates[key]
                )
        if paths.shape[1] >= 3:
            branches = [n for n in rows if n["level"] == paths.shape[1] - 2]
            targets = paths[ids, -2]
            report["branches"] = {
                "count": len(branches),
                "revised": sum("initial_label" in n for n in branches),
                "first": measure(
                    [n.get("initial_label", n["label"]) for n in branches], targets
                ),
                "final": measure([n["label"] for n in branches], targets),
            }
    if args.small:
        report["small"]["seconds"] = small_seconds
    storage.write_json(args.out / "labels.json", report)
    print(report)


if __name__ == "__main__":
    main()
