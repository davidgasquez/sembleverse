"""Interleave full encoder calls on the same links, including model startup and shutdown."""

import argparse
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np

from benchmarks.measure import legacy_module
from sembleverse import models, records, storage, vectors


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("data/semble-links.jsonl"))
    parser.add_argument("--legacy-script", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path("data/bench/speed.json"))
    parser.add_argument("--models-dir", type=Path, default=Path("data/models"))
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("-n", type=int, default=4096)
    args = parser.parse_args()
    base = legacy_module(args.legacy_script)
    original = base.load_records(args.input)
    links = records.load(args.input)
    ids = np.random.default_rng(42).permutation(len(links))[: args.n]
    if not np.array_equal([r["url"] for r in original], [link.url for link in links]):
        raise ValueError("Encoder inputs do not have matching row order")
    raw = [original[i] for i in ids]
    batch = [links[i] for i in ids]
    clean = records.texts(links)
    texts = [clean[i] for i in ids]

    def encode(preset):
        if preset == "legacy":
            return base.embed(raw)[0]
        base_text = records.fast_texts(batch, texts) if preset == "fast" else texts
        parts = []
        for name in vectors.PRESETS[preset]:
            inputs = (
                [records.contextual(link) for link in batch]
                if name == "gemma"
                else base_text
            )
            with models.encoder(
                name, args.models_dir, offline=True, threads=8
            ) as model:
                parts.append(models.encode(model, inputs))
        return vectors.combine(preset, parts)

    if args.runs < 1:
        parser.error("--runs needs a positive integer")
    timings = {"legacy": [], "hybrid": [], "fast": []}
    for t in range(args.runs):
        order = list(timings)
        for option in order[t % 3 :] + order[: t % 3]:
            start = perf_counter()
            result = encode(option)
            elapsed = perf_counter() - start
            if len(result) != len(batch) or not np.isfinite(result).all():
                raise ValueError(f"{option} emitted an invalid result")
            timings[option].append(elapsed)
            print(option, round(elapsed, 4), flush=True)
    report = {
        "sha256": storage.checksum(args.input),
        "count": len(batch),
        "seed": 42,
        "runs": args.runs,
        "seconds": timings,
        "median_s": {name: median(times) for name, times in timings.items()},
    }
    storage.write_json(args.out, report)
    print(report)


if __name__ == "__main__":
    main()
