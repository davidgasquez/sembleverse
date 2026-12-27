"""Measure full offline builds separately from HTML-only rebuilds."""

import argparse
import subprocess
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter

from sembleverse import storage


def upstream(script, out):
    """Run the original pipeline with numbered placeholders for the external pi call."""
    from benchmarks.measure import legacy_module

    original = legacy_module(script)
    source = Path("data/semble-links.jsonl")
    timings = {}

    def timed(stage, fn, *args):
        begin = perf_counter()
        result = fn(*args)
        timings[stage] = perf_counter() - begin
        print(stage, timings[stage], flush=True)
        return result

    out.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=out) as folder:
        dest = Path(folder)
        start = perf_counter()
        links = timed("prepare", original.load_records, source)
        vectors = timed("embed", original.load_or_embed, links, source, dest)
        reduced = timed("pca", original.reduce_with_pca, vectors)
        xy = timed("umap2d", original.project, reduced)
        labels = timed("umap10d_hdbscan", original.cluster, reduced)
        neighbors = timed(
            "nndescent", original.semantic_neighbors, vectors, original.NEIGHBOR_COUNT
        )
        samples = timed(
            "samples", original.representative_samples, links, vectors, labels
        )
        names = {s["cluster"]: f"Subject {s['cluster'] + 1}" for s in samples}
        timed(
            "pack",
            original.write_outputs,
            dest,
            script.with_name("explore.template.html"),
            dest / "explore.html",
            links,
            xy,
            labels,
            neighbors,
            names,
        )
        total = perf_counter() - start
        report = {
            "count": len(links),
            "dims": vectors.shape[1],
            "clusters": len(names),
            "labels": "numbered placeholders",
            "sha256": storage.checksum(source),
            "seconds": timings,
            "total": total,
            "bytes": (dest / "explore.html").stat().st_size,
        }
        storage.write_json(dest / "timing.json", report)
        for path in dest.iterdir():
            path.replace(out / path.name)
        print(report, flush=True)


def previous_build(dest, output, preset, *, reference=None):
    """Keep the cold measurement separate from a reproducible viewer repack."""
    manifest = storage.cached_object(dest / "manifest.json")
    cold = storage.cached_object(output / f"cold-{preset}.json")
    timing = storage.cached_object(output / f"wall-{preset}.json")
    published = timing.get("published", cold)
    if reference is not None and cold and manifest:
        # A fresh local model run can change names and the guided hierarchy.
        # To compare viewer versions, allow a frozen reference map only when
        # its exact positions, graph and labels match the current build, and
        # its link data matches the independently timed fresh build.
        source = storage.cached_object(reference / "manifest.json")
        if (
            source.get("sha256") == cold["sha256"] == manifest["sha256"]
            and cold["key"] == manifest["key"]
            and source["levels"] == manifest["levels"]
            and cold["levels"][-1] == manifest["levels"][-1]
            and cold["files"][3] == manifest["files"][3]
            and source["files"][:2] == manifest["files"][:2]
        ):
            published = manifest
        else:
            raise ValueError(f"Different {preset} reference data")
    if (
        not cold
        or published != manifest
        or timing.get("build_key") != cold["key"]
        or timing.get("sha256") != cold["sha256"]
    ):
        raise ValueError(f"No matching {preset} timings. Run a fresh benchmark.")
    return cold, timing


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--legacy-script", type=Path, help="Run only the full upstream comparison"
    )
    mode.add_argument(
        "--repack",
        action="store_true",
        help="Remeasure cached builds after viewer edits, keeping the cold run and its original page hash",
    )
    parser.add_argument("--out", type=Path, default=Path("data/bench"))
    parser.add_argument(
        "--reference",
        type=Path,
        help="For --repack, verify the displayed coordinates and names against a saved data directory",
    )
    parser.add_argument("--runs", type=int, default=5)
    parser.add_argument(
        "--presets", nargs="+", choices=("fast", "quality"), default=["fast", "quality"]
    )
    args = parser.parse_args()
    if args.reference and not args.repack:
        parser.error("--reference requires --repack")
    if args.legacy_script:
        return upstream(args.legacy_script, args.out / "upstream")
    if args.runs < 1:
        parser.error("--runs needs a positive number")
    for preset in args.presets:
        fast = preset == "fast"
        dest = Path("data/fast") if fast else Path("data")
        html = Path("data/fast/explore.html") if fast else Path("explore.html")
        command = ["./run", "build", "--offline", "-o", str(dest), "--html", str(html)]
        if not fast:
            command.append("--quality")
        if args.repack:
            reference = args.reference
            if reference and fast:
                reference = reference / "fast"
            report, previous = previous_build(
                dest, args.out, preset, reference=reference
            )
            elapsed = previous["cold_wall_s"]
            result = subprocess.run(command, capture_output=True, check=True, text=True)
            if "Reusing all stages" not in result.stdout:
                raise RuntimeError("The pipeline changed. Run a fresh benchmark.")
        else:
            start = perf_counter()
            subprocess.run([*command, "--fresh"], check=True)
            elapsed = perf_counter() - start
            report = storage.cached_object(dest / "manifest.json")
            if not report:
                raise RuntimeError(f"No completed build at {dest}")
            storage.write_json(args.out / f"cold-{preset}.json", report)
        digest = storage.checksum(html)
        samples = []
        for _ in range(args.runs):
            start = perf_counter()
            result = subprocess.run(command, capture_output=True, check=True, text=True)
            samples.append(perf_counter() - start)
            if (
                "Reusing all stages" not in result.stdout
                or storage.checksum(html) != digest
            ):
                raise RuntimeError(
                    "Cached rebuild did not reproduce the same standalone file"
                )
        times = {
            "preset": preset,
            "sha256": report["sha256"],
            "bytes": html.stat().st_size,
            "html_sha256": digest,
            "build_key": report["key"],
            "cold_wall_s": elapsed,
            "warm_wall_s": samples,
            "warm_median_s": median(samples),
        }
        if args.repack:
            times["cold_html_sha256"] = previous.get(
                "cold_html_sha256", previous["html_sha256"]
            )
            published = storage.cached_object(dest / "manifest.json")
            if published != report:
                times["published"] = published
        storage.write_json(args.out / f"wall-{preset}.json", times)
        print(times, flush=True)


if __name__ == "__main__":
    main()
