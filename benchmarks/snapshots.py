"""Replay a fixed Semble export locally, then round-trip a verified backup."""

import argparse
from contextlib import redirect_stdout
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter

import httpx
import orjson

import export_semble
from benchmarks.measure import legacy_module
from sembleverse import backup, storage


def fixtures(source: Path):
    """Recreate immutable 100-row API pages. Both exporters accept the original urls key."""
    with (source / backup.LINKS_FILENAME).open("rb") as f:
        rows = [
            {
                "cardType": "URL",
                "url": row["url"],
                "metadata": {
                    "title": row["title"],
                    "description": row["description"],
                    "siteName": row["site_name"],
                    "type": row["type"],
                },
                "urlLibraryCount": row["library_count"],
                "urlConnectionCount": row["connection_count"],
            }
            for row in map(orjson.loads, f)
        ]
    size = export_semble.PAGE_SIZE
    return [
        orjson.dumps(
            {
                "urls": rows[i : i + size],
                "pagination": {
                    "currentPage": i // size + 1,
                    "totalCount": len(rows),
                    "hasMore": i + size < len(rows),
                },
            }
        )
        for i in range(0, len(rows), size)
    ]


def measure(source: Path, runs: int, baseline=None):
    if runs < 1:
        raise ValueError("Provide at least one run")
    pages = fixtures(source)
    expected = {
        name: storage.checksum(source / name)
        for name in (backup.LINKS_FILENAME, backup.URLS_FILENAME)
    }

    def respond(request):
        i = int(request.url.params["page"])
        return httpx.Response(200, content=pages[i - 1])

    def check(folder, *, jsonl_only=False):
        for name, digest in expected.items():
            if jsonl_only and name == backup.URLS_FILENAME:
                # The upstream text listing permits literal line breaks in URLs.
                continue
            if storage.checksum(folder / name) != digest:
                raise ValueError(f"{name} differs from the original in {folder}")

    samples = []
    methods = [("current", export_semble)]
    if baseline:
        methods.append(("upstream", baseline))
    with (
        httpx.Client(transport=httpx.MockTransport(respond)) as client,
        redirect_stdout(None),
    ):
        for run in range(runs):
            with TemporaryDirectory() as work:
                root = Path(work)
                times = {}
                for label, api in methods if run % 2 == 0 else reversed(methods):
                    folder = root / label
                    start = perf_counter()
                    if label == "current":
                        items = api.export(client, folder / "pages", strict=True)
                    else:
                        items = api.export(client)
                    split = perf_counter()
                    api.write_outputs(items, folder)
                    end = perf_counter()
                    del items
                    times[label] = end - start
                    times[label + "_write"] = end - split
                    check(folder, jsonl_only=label == "upstream")

                folder = root / "current"
                start = perf_counter()
                items = export_semble.export_from_cache(folder / "pages", strict=True)
                export_semble.write_outputs(items, root / "replay")
                times["cache_replay"] = perf_counter() - start
                del items
                check(root / "replay")
                start = perf_counter()
                saved = backup.create_backup(folder)
                split = perf_counter()
                backup.verify_backup(saved.archive)
                verified = perf_counter()
                backup.restore_backup(saved.archive, root / "restored")
                end = perf_counter()
                check(root / "restored")
                times.update(
                    create=split - start,
                    verify=verified - split,
                    restore=end - verified,
                )
                samples.append({k: round(v, 5) for k, v in times.items()})

    return {
        "sha256": expected,
        "records": saved.record_count,
        "pages": len(pages),
        "samples_s": samples,
        "median_s": {name: median(row[name] for row in samples) for name in samples[0]},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("data"))
    parser.add_argument(
        "--upstream", type=Path, help="Path to the original export_semble.py at 2063950"
    )
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--out", type=Path, default=Path("data/bench/snapshots.json"))
    args = parser.parse_args()
    result = measure(
        args.source, args.runs, legacy_module(args.upstream) if args.upstream else None
    )
    storage.write_json(args.out, result)
    print(orjson.dumps(result["median_s"], option=orjson.OPT_INDENT_2).decode())


if __name__ == "__main__":
    main()
