"""Time the candidate encoders and score title-to-description retrieval."""

import argparse
import importlib.util
import platform
from collections import Counter
from pathlib import Path
from time import perf_counter

import numpy as np

from sembleverse import models, records
from sembleverse import vectors as features
from sembleverse.storage import checksum, write_json


def sample(links, n, pairs):
    rng = np.random.default_rng(42)
    order = rng.permutation(len(links))
    selected = order[:n]
    titles = Counter(link.title.casefold() for link in links)
    descriptions = Counter(link.description.casefold() for link in links)
    queries, documents = [], []
    for i in order:
        title, desc = links[i].title, links[i].description
        if not (20 <= len(title) <= 120 and 80 <= len(desc) <= 400):
            continue
        if titles[title.casefold()] != 1 or descriptions[desc.casefold()] != 1:
            continue
        if title.casefold() in desc.casefold() or desc.casefold() in title.casefold():
            continue
        queries.append(title)
        documents.append(desc)
        if len(queries) >= pairs:
            break
    if len(queries) < 2:
        raise ValueError("Too few unique titles and descriptions for retrieval test")
    return selected, queries, documents


def rank_metrics(v):
    q, d = np.split(v, 2)
    scores = q @ d.T
    ranks = 1 + np.sum(scores > np.diag(scores)[:, None], axis=1)
    # Equal scores should not give credit to every tied item (e.g. unknown tokens).
    ranks += np.sum(scores == np.diag(scores)[:, None], axis=1) - 1
    return {
        "r1": float(np.mean(ranks == 1)),
        "r10": float(np.mean(ranks <= 10)),
        "mrr": float(np.mean(1 / ranks)),
    }


def legacy_module(path):
    spec = importlib.util.spec_from_file_location("baseline", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("data/semble-links.jsonl"))
    parser.add_argument("--out", type=Path, default=Path("data/bench"))
    parser.add_argument("--models-dir", type=Path, default=Path("data/models"))
    parser.add_argument(
        "--legacy-script",
        type=Path,
        help="Local copy of 2063950's embed_semble.py using a local GGUF",
    )
    parser.add_argument("--legacy-only", action="store_true")
    parser.add_argument(
        "--extended",
        action="store_true",
        help="Run just the optional Q8 GGUF candidates",
    )
    parser.add_argument(
        "--with-llama", action="store_true", help="Include local Gemma and the hybrid"
    )
    parser.add_argument(
        "--skip", type=int, default=0, help="Omit the first N eligible retrieval pairs"
    )
    parser.add_argument(
        "--rounds", type=int, default=1, help="Average over disjoint candidate pools"
    )
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("-n", type=int, default=4096)
    parser.add_argument("--pairs", type=int, default=1024)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    links = records.load(args.input)
    total_pairs = args.rounds * args.pairs
    indices, queries, candidates = sample(links, args.n, args.skip + total_pairs)
    queries, candidates = queries[args.skip :], candidates[args.skip :]
    if (
        args.rounds < 1
        or args.pairs < 2
        or args.skip < 0
        or len(queries) != total_pairs
    ):
        parser.error("Choose positive rounds and a feasible number of disjoint pairs")

    n = len(indices)
    full_texts = records.texts(links)
    texts = [full_texts[i] for i in indices]
    info = {
        "sha256": checksum(args.input),
        "count": n,
        "pairs": len(queries),
        "python": platform.python_version(),
        "seed": 42,
        "skip": args.skip,
        "rounds": args.rounds,
    }
    print(info, flush=True)

    def report(name, vectors, seconds, paired, setup=None):
        rows = []
        for i in range(0, total_pairs, args.pairs):
            ix = np.arange(i, i + args.pairs)
            rows.append(rank_metrics(paired[np.r_[ix, ix + total_pairs]]))
        metrics = {k: np.mean([r[k] for r in rows]) for k in rows[0]}
        stats = {
            **info,
            "model": name,
            "setup_s": setup,
            "encode_s": seconds,
            "rows_s": n / seconds,
            **metrics,
            "per_pool": rows,
        }
        print(stats, flush=True)
        write_json(args.out / f"{name}.json", stats)
        np.save(args.out / f"{name}.npy", vectors)

    if not args.legacy_only:
        parts = {}
        for name, spec in models.ENCODERS.items():
            if args.extended != (name in {"jina-nano", "jina-small", "qwen3"}):
                continue
            if name == "gemma" and not args.with_llama:
                continue
            spec.prepare(args.models_dir, offline=args.offline)
            start = perf_counter()
            with models.encoder(
                name, args.models_dir, offline=True, threads=8
            ) as model:
                setup = perf_counter() - start
                start = perf_counter()
                v = models.encode(model, texts)
                seconds = perf_counter() - start
                paired = models.encode(model, queries + candidates)
                report(name, v, seconds, paired, setup)
                parts[name] = (v, paired, seconds, setup)
                if name in features.PRESETS["fast"]:
                    enriched = records.fast_texts([links[i] for i in indices], texts)
                    start = perf_counter()
                    vectors = models.encode(model, enriched)
                    parts[f"fast-{name}"] = (
                        vectors,
                        paired,
                        perf_counter() - start,
                        setup,
                    )
                if name == "gemma":
                    rich = [records.contextual(links[i]) for i in indices]
                    start = perf_counter()
                    context = models.encode(model, rich)
                    parts["context"] = (context, paired, perf_counter() - start, setup)
        for preset in [] if args.extended else ["fast", "compact", "hybrid"]:
            if preset != "fast" and not args.with_llama:
                continue
            components = features.PRESETS[preset]
            if preset == "fast":
                components = [f"fast-{name}" for name in components]
            vecs, paired_parts, times, setups = zip(
                *(
                    parts["context" if s == "gemma" and preset == "hybrid" else s]
                    for s in components
                ),
                strict=True,
            )
            start = perf_counter()
            full = features.combine(preset, list(vecs))
            duration = perf_counter() - start + sum(times)
            # Fit the centering vector to the candidate corpus, never to the queries.
            mean = features.origin(preset, [v[total_pairs:] for v in paired_parts])
            paired = features.combine(preset, list(paired_parts), mean=mean)
            report(preset, full, duration, paired, sum(setups))

    if args.legacy_script:
        base = legacy_module(args.legacy_script)
        raw = base.load_records(args.input)
        v, seconds = base.embed([raw[i] for i in indices])
        # Feed the exact same strings to the paired test. Keep Gemma's clustering prefix.
        base.embedding_text = lambda s: s
        paired, _ = base.embed(queries + candidates)
        report("embeddinggemma", v, seconds, paired)

    if args.legacy_only and not args.legacy_script:
        parser.error("--legacy-only needs --legacy-script")


if __name__ == "__main__":
    main()
