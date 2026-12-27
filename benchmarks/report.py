"""Keep measured, shareable summaries. Do not copy bookmarks or collection members."""

import argparse
from pathlib import Path

import orjson

from sembleverse import storage


def read(path):
    return orjson.loads(path.read_bytes())


def title_pairs(root, source):
    candidates = sorted((root / "holdout").glob("*.json"))
    rows = {path.stem: read(path) for path in candidates}
    rows["embeddinggemma-vulkan"] = read(root / "holdout-vulkan/embeddinggemma.json")
    reference = rows["hybrid"]
    keys = ("pairs", "seed", "skip", "rounds")
    settings = {key: reference[key] for key in keys}
    measures = ("r1", "r10", "mrr")
    results = {}
    for model, row in rows.items():
        if row["sha256"] != source or {key: row[key] for key in keys} != settings:
            raise ValueError(f"{model} has a different title sample")
        results[model] = {key: row[key] for key in measures}
    return {
        **settings,
        "results": results,
        "original_cpu_s": rows["embeddinggemma"]["encode_s"],
    }


def collections(directory, source, models):
    path = directory / "sample.json"
    sample = read(path)
    if sample["source"] != source:
        raise ValueError("Collection snapshot mismatch")
    digest = storage.checksum(path)
    groups = sample["groups"]
    indices = [i for group in groups for i in group]
    results = {}
    for model in models:
        report = read(directory / f"{model}.json")
        if report["sample"] != digest:
            raise ValueError(f"{model} has a different collection sample")
        results[model] = report["cross_host"]
    return {
        "sample": digest,
        "groups": len(groups),
        "links": len(indices),
        "cross_host": results,
    }, set(indices)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--out", type=Path, default=Path("benchmarks/results.json"))
    args = parser.parse_args()
    data = args.data
    bench = data / "bench"
    source = storage.checksum(data / "semble-links.jsonl")
    report = {
        "sha256": source,
        "speed": read(bench / "speed.json"),
        "titles": title_pairs(data, source),
    }
    pilot, train = collections(
        bench / "collections", source, ["legacy", "fast", "compact", "hybrid"]
    )
    validation, test = collections(
        data / "validation", source, ["legacy", "fast", "gemma", "compact", "hybrid"]
    )
    if train & test:
        raise ValueError("Overlapping samples")
    report["pilot"] = pilot
    report["validation"] = validation
    report["intervals"] = read(data / "validation/intervals.json")
    report["corpus"] = read(bench / "corpus.json")
    report["upstream"] = read(bench / "upstream/timing.json")
    if any(
        report[name]["sample"] != validation["sample"]
        for name in ("intervals", "corpus")
    ):
        raise ValueError(
            "Full-corpus and pooled retrieval used different query samples"
        )
    builds = {}
    for mode in ("fast", "quality"):
        cold = read(bench / f"cold-{mode}.json")
        wall = read(bench / f"wall-{mode}.json")
        if (
            wall["build_key"] != cold["key"]
            or wall["sha256"] != source
            or cold["sha256"] != source
        ):
            raise ValueError(f"Different {mode} build inputs")
        builds[mode] = {
            key: cold[key]
            for key in (
                "model",
                "labels",
                "projection",
                "guided",
                "count",
                "levels",
                "seconds",
                "total",
            )
        }
        builds[mode].update(
            {
                k: wall[k]
                for k in (
                    "bytes",
                    "html_sha256",
                    "cold_wall_s",
                    "warm_wall_s",
                    "warm_median_s",
                )
            }
        )
        if "cold_html_sha256" in wall:
            builds[mode]["cold_html_sha256"] = wall["cold_html_sha256"]
        if "published" in wall:
            published = wall["published"]
            if (
                published["key"] != cold["key"]
                or published["files"][3] != cold["files"][3]
                or published["levels"][-1] != cold["levels"][-1]
            ):
                raise ValueError("Viewer and cold run used different inputs")
            builds[mode]["cold_labels_sha256"] = cold["files"][1]
            builds[mode]["published_labels_sha256"] = published["files"][1]
            builds[mode]["published_levels"] = published["levels"]
    report["builds"] = builds
    for name in ("legacy", "current"):
        report[name] = read(bench / "geometry" / f"{name}.json")
    if report["legacy"]["vector_sha256"] != report["current"]["vector_sha256"]:
        raise ValueError("Geometry benchmarks used different embeddings")
    report["labels"] = read(bench / "labels/labels.json")
    report["hierarchy"] = read(bench / "hierarchy.json")
    report["browser"] = read(bench / "browser/browser.json")
    if validation["sample"] != report["hierarchy"]["sample"]:
        raise ValueError("Mismatched validation collections")
    if report["labels"]["topics"] != builds["quality"]["levels"][-1]:
        raise ValueError("Benchmark the labels of the finished map")
    label_hash = builds["quality"].get(
        "published_labels_sha256", read(bench / "cold-quality.json")["files"][1]
    )
    if report["labels"]["labels_sha256"] != label_hash:
        raise ValueError("The names changed after the label benchmark")
    if any(
        report[name]["sha256"] != source
        for name in ("labels", "hierarchy", "speed", "corpus", "upstream")
    ):
        raise ValueError("Different input snapshots")
    if report["browser"]["atlas"]["html_sha256"] != builds["quality"]["html_sha256"]:
        raise ValueError("Measure the browser on the final quality artifact")
    if report["browser"]["legacy"]["html_sha256"] != storage.checksum(
        bench / "upstream/explore.html"
    ):
        raise ValueError("Measure the browser on the original baseline")
    shown_levels = builds["quality"].get(
        "published_levels", builds["quality"]["levels"]
    )
    if report["current"]["built_clusters"] != shown_levels:
        raise ValueError("Different hierarchy in the geometry report")
    storage.write_json(args.out, report)
    print(args.out)


if __name__ == "__main__":
    main()
