"""Build and query the Sembleverse atlas, using local inference only."""

import argparse
import os
import sys
from pathlib import Path
from time import perf_counter

import httpx
import numpy as np
import orjson

from sembleverse import (
    catalog,
    graph,
    layout,
    models,
    naming,
    publish,
    records,
    runtime,
    storage,
    topics,
    vectors,
)

ROOT = Path(__file__).resolve().parent


def arguments(argv):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "command", nargs="?", choices=("build", "models", "search"), default="build"
    )
    p.add_argument("query", nargs="?", help="Description or phrase for semantic search")
    p.add_argument("-i", "--input", type=Path, default=Path("data/semble-links.jsonl"))
    p.add_argument("-o", "--output-dir", type=Path, default=Path("data"))
    p.add_argument("--models-dir", type=Path, default=Path("data/models"))
    p.add_argument("--html", type=Path, default=Path("explore.html"))
    p.add_argument("--template", type=Path, default=ROOT / "explore.template.html")
    p.add_argument(
        "--quality",
        action="store_true",
        help="Hybrid vectors, Qwen names and subjects.json",
    )
    p.add_argument(
        "--model",
        choices=vectors.PRESETS,
        help="Local encoder or ensemble (default fast)",
    )
    p.add_argument("--labels", choices=("terms", "qwen"))
    p.add_argument(
        "--guide",
        type=Path,
        help="JSON subject catalog. Use '-' to keep the graph's upper level.",
    )
    p.add_argument("--projection", choices=("pacmap", "localmap"), default="pacmap")
    p.add_argument(
        "--offline", action="store_true", help="Require locally cached weights"
    )
    p.add_argument(
        "--fresh",
        action="store_true",
        help="Recompute all stages, including model inference",
    )
    p.add_argument("-k", type=int, default=10, help="Number of search hits")
    args = p.parse_intermixed_args(argv)
    if args.command == "search" and (
        not args.query or not args.query.strip() or args.k < 1
    ):
        p.error("Use ./run search 'your query' [-k 10]")
    if args.command != "search" and args.query:
        p.error("Only search takes a query")
    args.model = args.model or ("hybrid" if args.quality else "fast")
    args.labels = args.labels or ("qwen" if args.quality else "terms")
    if args.guide == Path("-"):
        args.guide = None
    elif (
        not args.guide
        and args.command == "build"
        and (args.quality or args.input == Path("data/semble-links.jsonl"))
    ):
        args.guide = ROOT / "subjects.json"
    args.threads = int(os.environ.get("SEMBLE_THREADS", "8"))
    return args


def prepare(args):
    for name in vectors.PRESETS[args.model]:
        print(models.ENCODERS[name].prepare(args.models_dir, offline=args.offline))
    if args.labels == "qwen":
        print(models.QWEN.prepare(args.models_dir, offline=args.offline))


def search(args, links, texts):
    documents, _ = vectors.components(
        texts,
        args.model,
        args.output_dir / "cache",
        args.models_dir,
        threads=args.threads,
        offline=args.offline,
        fresh=args.fresh,
        links=links,
    )
    mean = vectors.origin(args.model, documents)
    features = vectors.combine(args.model, documents, mean)
    del documents
    parts = []
    for name in vectors.PRESETS[args.model]:
        with models.encoder(
            name, args.models_dir, threads=args.threads, offline=args.offline
        ) as model:
            parts.append(models.encode(model, [args.query]))
    query = vectors.combine(args.model, parts, mean)[0]
    scores = features @ query
    for i in np.argsort(-scores, kind="stable")[: args.k]:
        link = links[i]
        print(f"{scores[i]:.4f}  {link.display}\n        {link.url!s}")


def build(args):
    start = perf_counter()
    last, elapsed = start, {}

    def record(step, message=""):
        nonlocal last
        now = perf_counter()
        elapsed[step] = round(now - last, 4)
        print(f"{step:>14}  {now - last:6.2f}s  {message}", flush=True)
        last = now

    out = args.output_dir
    cache = out / "cache"
    source = storage.checksum(args.input)
    guide = (
        orjson.loads(args.guide.read_bytes())
        if args.guide and args.command == "build"
        else None
    )
    if args.guide and args.command == "build":
        catalog.validate(guide)
    info = {
        "model": args.model,
        "labels": args.labels,
        "projection": args.projection,
        "guided": bool(guide),
        "sha256": source,
    }
    # Repack HTML on every build so that editing CSS/JS never requires re-embedding.
    version = [
        storage.checksum(Path(m.__file__))
        for m in (
            records,
            graph,
            layout,
            naming,
            catalog,
            topics,
            models,
            vectors,
            runtime,
            storage,
            publish,
        )
    ]
    key = storage.key(
        info,
        storage.checksum(Path(__file__)),
        version,
        list(guide.items()) if guide else None,
    )
    manifest = out / "manifest.json"
    files = [
        out / "semble-embedding.npz",
        out / "cluster-labels.json",
        cache / publish.SCENE,
        cache / publish.ROWS,
    ]
    if args.command == "build" and not args.fresh and manifest.exists():
        saved = storage.cached_object(manifest)
        if (
            saved.get("key") == key
            and all(f.is_file() for f in files)
            and (saved.get("files") == [storage.checksum(f) for f in files])
        ):
            record("cache", "Reusing all stages")
            publish.render(cache, args.html, args.template)
            record("HTML", f"{args.html} · {args.html.stat().st_size / 1e6:.1f} MB")
            print(f"Total {perf_counter() - start:.2f}s")
            return

    links = records.load(args.input)
    texts = records.texts(links)
    record("prepare", f"{len(links):,} links")
    if args.command == "search":
        return search(args, links, texts)
    features, fingerprint = vectors.embed(
        texts,
        args.model,
        cache,
        args.models_dir,
        threads=args.threads,
        offline=args.offline,
        fresh=args.fresh,
        links=links,
    )
    record("embed", f"{features.shape[1]} dimensions")

    graph_file = cache / "graph.npz"
    graph_key = storage.key(fingerprint, storage.checksum(Path(graph.__file__)))
    cached = (
        None
        if args.fresh
        else storage.cached_arrays(graph_file, graph_key, "indices", "scores", "paths")
    )
    if cached:
        indices, scores, paths = cached
    else:
        indices, scores = graph.neighbors(features)
        record("neighbors", f"{indices.shape[1]} exact neighbors per row")
        paths = graph.hierarchy(features, indices, scores)
        storage.save_arrays(
            graph_file, key=graph_key, indices=indices, scores=scores, paths=paths
        )
    record("hierarchy", "reused graph" if cached else str((paths.max(0) + 1).tolist()))

    projection_file = cache / (args.projection + ".npz")
    projection_key = storage.key(
        graph_key, args.projection, storage.checksum(Path(layout.__file__))
    )
    projection = (
        None
        if args.fresh
        else storage.cached_arrays(projection_file, projection_key, "coords")
    )
    if projection:
        (raw,) = projection
    else:
        raw = layout.project(features, indices, scores, args.projection)
        storage.save_arrays(projection_file, key=projection_key, coords=raw)
    record(args.projection)
    nodes = topics.tree(links, texts, features, paths)
    record("terms")
    if args.labels == "qwen" or guide:
        nodes, paths = naming.name_topics(
            nodes,
            paths,
            links,
            features,
            cache / "qwen.json",
            args.models_dir,
            threads=args.threads,
            offline=args.offline,
            guide=guide,
            fresh=args.fresh,
            preset=args.model,
            neighbors=indices,
            generate=args.labels == "qwen",
        )
        record(
            "qwen" if args.labels == "qwen" else "catalog",
            f"{sum(bool(n.get('generated')) for n in nodes):,} generated names",
        )
    info["guided"] = bool(guide and paths.shape[1] > 1)
    topics.describe_profiles(nodes, paths, links, guided=info["guided"])
    atlas = layout.atlas(features, raw, paths)
    record("atlas", f"{(paths.max(0) + 1).tolist()} topics by level")
    storage.save_arrays(
        files[0],
        coordinates=atlas,
        projection=raw,
        hierarchy=paths,
        neighbors=indices,
        similarities=scores,
        fingerprint=fingerprint,
        source=source,
    )
    storage.write_json(files[1], nodes)
    publish.pack(cache, links, nodes, paths, atlas, raw, indices, info)
    record("pack")
    publish.render(cache, args.html, args.template)
    record("HTML", f"{args.html} · {args.html.stat().st_size / 1e6:.1f} MB")
    total = round(perf_counter() - start, 4)
    storage.write_json(
        manifest,
        {
            **info,
            "key": key,
            "files": [storage.checksum(f) for f in files],
            "count": len(links),
            "levels": paths.max(0) + 1,
            "seconds": elapsed,
            "total": total,
        },
    )
    print(f"Total {total:.2f}s", flush=True)


def main(argv=None):
    args = arguments(argv)
    try:
        if args.command == "models":
            prepare(args)
        else:
            build(args)
    except (OSError, RuntimeError, ValueError, httpx.HTTPError) as exc:
        sys.exit(f"Sembleverse · {exc}")


if __name__ == "__main__":
    main()
