"""Measure whether a link retrieves another link in the same human-curated collection."""

import argparse
import random
from pathlib import Path
from time import perf_counter

import httpx
import numpy as np
import orjson

from export_semble import ENDPOINT
from sembleverse import records, storage, vectors

API = ENDPOINT.rsplit("card.", 1)[0] + "collection."


def collect(links, count, exclude=()):
    """Sample across authors. Save only source row numbers, no user profiles or collection text."""
    index = {r.url: i for i, r in enumerate(links)}
    candidates = {}
    groups, used, authors = [], set(exclude), set()
    rng = random.Random(137 if exclude else 42)
    with httpx.Client(
        timeout=30,
        transport=httpx.HTTPTransport(retries=3),
        headers={"User-Agent": "Sembleverse/2 (public collection benchmark)"},
    ) as client:
        for page in range(1, 101):
            response = client.get(
                API + "search",
                params={
                    "page": page,
                    "limit": 100,
                    "sortBy": "cardCount",
                    "sortOrder": "desc",
                },
            )
            response.raise_for_status()
            rows = response.json()
            for item in rows["collections"]:
                if 12 <= item["cardCount"] <= 80:
                    candidates[item["id"]] = item["author"]["id"]
            if (
                not rows["pagination"]["hasMore"]
                or rows["collections"][-1]["cardCount"] < 12
            ):
                break
        pool = sorted(candidates)
        rng.shuffle(pool)
        print(f"{len(pool):,} candidate collections", flush=True)
        for collection in pool:
            author = candidates[collection]
            if author in authors:
                continue
            response = client.get(
                API + "get",
                params={
                    "collectionId": collection,
                    "cardTypes": "URL",
                    "limit": 100,
                },
            )
            if response.status_code in {404, 403}:
                continue
            response.raise_for_status()
            items = response.json()["urlCards"]
            ids = sorted(
                {index[item["url"]] for item in items if item.get("url") in index}
                - used
            )
            if len(ids) < 10:
                continue
            rng.shuffle(ids)
            members = ids[:30]
            groups.append(members)
            authors.add(author)
            used.update(members)
            if len(groups) % 20 == 0:
                print(
                    f"{len(groups):,} collections · {len(used) - len(exclude):,} unique links",
                    flush=True,
                )
            if len(groups) == count:
                break
    if len(groups) < 2:
        raise ValueError("Too few eligible public collections")
    return groups


def metrics(
    values, targets, hosts, texts, split_by_host, *, per_group=False, queries=None
):
    """Hits at 1 and 10, and normalized discounted cumulative gain. No self or text clones."""
    weight = 1 / np.log2(2 + np.arange(10))
    results, groups = [], []
    if queries is None:
        queries = np.arange(len(values))
    for start in range(0, len(queries), 128):
        block = queries[start : start + 128]
        scores = values[block] @ values.T
        valid = texts[block, None] != texts[None, :]
        if split_by_host:
            valid &= hosts[block, None] != hosts[None, :]
        scores[~valid] = -np.inf
        good = (targets[block, None] == targets[None, :]) & valid
        top = np.argpartition(-scores, 9, axis=1)[:, :10]
        order = np.argsort(-np.take_along_axis(scores, top, axis=1), axis=1)
        hits = np.take_along_axis(np.take_along_axis(good, top, axis=1), order, axis=1)
        ideal = np.minimum(10, good.sum(1))
        eligible = ideal > 0
        groups.extend(targets[block][eligible])
        dcg = (hits * weight).sum(1)
        denom = np.r_[0, weight.cumsum()][ideal]
        results.extend(
            np.column_stack(
                [
                    hits[:, 0],
                    hits.any(1),
                    hits.sum(1) / 10,
                    dcg / np.where(eligible, denom, 1),
                ]
            )[eligible]
        )
    if not results:
        raise ValueError("No eligible collection mates")
    if per_group:
        count = np.bincount(groups, minlength=targets.max() + 1)
        totals = np.array(
            [
                np.bincount(groups, weights=col, minlength=len(count))
                for col in np.array(results).T
            ]
        )
        return count, totals.T
    return {
        "queries": len(results),
        **dict(
            zip(
                ("hit1", "hit10", "p10", "ndcg10"),
                np.mean(results, axis=0),
                strict=True,
            )
        ),
    }


def intervals(counts, left, right, samples=5000):
    """Paired, cluster bootstrap. Keep all links by one curator together."""
    rng = np.random.default_rng(42)
    valid = counts > 0
    counts, diff = counts[valid], (left - right)[valid]
    choices = rng.integers(len(counts), size=(samples, len(counts)))
    sample = diff[choices].sum(1) / counts[choices].sum(1)[:, None]
    bounds = np.quantile(sample, [0.025, 0.975], axis=0)
    return {
        key: {"delta": value, "ci95": ci.tolist()}
        for key, value, ci in zip(
            ("hit1", "hit10", "p10", "ndcg10"),
            diff.sum(0) / counts.sum(),
            bounds.T,
            strict=True,
        )
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--collect", action="store_true", help="Fetch a new sample and stop"
    )
    parser.add_argument("--input", type=Path, default=Path("data/semble-links.jsonl"))
    parser.add_argument("--out", type=Path, default=Path("data/bench/collections"))
    parser.add_argument("--models-dir", type=Path, default=Path("data/models"))
    parser.add_argument(
        "--legacy-script",
        type=Path,
        help="Compare the original local CPU encoder and input formatting",
    )
    parser.add_argument(
        "--compare",
        action="store_true",
        help="Compare the first encoder to the remaining ones with paired 95% intervals",
    )
    parser.add_argument(
        "--exclude",
        type=Path,
        help="Exclude every URL in another collection sample when collecting",
    )
    parser.add_argument("--count", type=int, default=160)
    parser.add_argument(
        "--models",
        nargs="+",
        choices=[*vectors.PRESETS, "legacy"],
        default=["fast", "hybrid", "gemma", "blink", "blink-en", "granite"],
    )
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    links = records.load(args.input)
    digest = storage.checksum(args.input)
    path = args.out / "sample.json"
    if args.collect:
        exclude = set()
        if args.exclude:
            old = orjson.loads(args.exclude.read_bytes())
            if old["source"] != digest:
                parser.error("--exclude must refer to the same snapshot")
            exclude.update(np.concatenate(old["groups"]).tolist())
        sample = {"source": digest, "groups": collect(links, args.count, exclude)}
        storage.write_json(path, sample)
        return
    sample = orjson.loads(path.read_bytes())
    if sample["source"] != digest:
        parser.error(
            "The sample is for a different source. Use --collect for a new snapshot."
        )
    groups = sample["groups"]
    selected = np.concatenate(groups)
    labels = np.repeat(np.arange(len(groups)), list(map(len, groups)))
    hosts = np.asarray([links[i].host for i in selected])
    full = records.texts(links)
    texts = [full[i] for i in selected]
    fingerprints = vectors.text_keys([s.casefold() for s in texts])
    print(
        f"{len(groups)} collections · {len(texts):,} links · {storage.checksum(path)}",
        flush=True,
    )
    if args.compare and len(args.models) < 2:
        parser.error("--compare needs at least two models")
    estimates = {}
    for name in ["legacy"] if args.legacy_script else args.models:
        start = perf_counter()
        if name == "legacy":
            if args.legacy_script:
                from benchmarks.measure import legacy_module

                base = legacy_module(args.legacy_script)
                raw = base.load_records(args.input)
                values, _ = base.embed([raw[i] for i in selected])
                storage.save_arrays(
                    args.out / "legacy.npz",
                    vectors=values,
                    sample=storage.checksum(path),
                )
            else:
                with np.load(args.out / "legacy.npz") as old:
                    if old["sample"] != storage.checksum(path):
                        raise ValueError("Legacy cache is from another sample.")
                    values = old["vectors"]
        else:
            values, _ = vectors.embed(
                texts,
                name,
                args.out / "cache",
                args.models_dir,
                links=[links[i] for i in selected],
                threads=8,
                offline=True,
            )
        if args.compare:
            counts, estimates[name] = metrics(
                values, labels, hosts, fingerprints, True, per_group=True
            )
            continue
        report = {
            "model": name,
            "sample": storage.checksum(path),
            "seconds": perf_counter() - start,
        }
        for mode in ("any", "cross_host"):
            report[mode] = metrics(
                values, labels, hosts, fingerprints, mode == "cross_host"
            )
        storage.write_json(args.out / f"{name}.json", report)
        print(
            name,
            orjson.dumps(
                report["cross_host"], option=orjson.OPT_SERIALIZE_NUMPY
            ).decode(),
            flush=True,
        )
    if args.compare:
        first, *others = args.models
        comparison = {
            name: intervals(counts, estimates[first], estimates[name])
            for name in others
        }
        storage.write_json(
            args.out / "intervals.json",
            {
                "model": first,
                "comparison": comparison,
                "sample": storage.checksum(path),
            },
        )
        for name, stats in comparison.items():
            print(first, name, stats["hit10"], flush=True)


if __name__ == "__main__":
    main()
