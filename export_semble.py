#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.13"
# dependencies = [
#   "httpx>=0.28,<1",
# ]
# ///

"""Export every distinct URL and its public metadata from Semble."""

import argparse
import json
import os
import tempfile
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import httpx

ENDPOINT = "https://api.semble.so/xrpc/network.cosmik.card.search"
PAGE_SIZE = 100
TRANSIENT_STATUS_CODES = {429, 500, 502, 503, 504}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data"),
        help="Destination directory (default: data)",
    )
    return parser.parse_args()


def request_page(client: httpx.Client, page: int) -> dict[str, Any]:
    params = {
        "searchQuery": " ",
        "limit": PAGE_SIZE,
        "page": page,
        "sortBy": "updatedAt",
        "sortOrder": "asc",
    }
    for attempt in range(5):
        response = client.get(ENDPOINT, params=params)
        if response.status_code not in TRANSIENT_STATUS_CODES:
            response.raise_for_status()
            payload = response.json()
            if not isinstance(payload, dict):
                raise ValueError(f"page {page}: expected a JSON object")
            return payload

        if attempt == 4:
            response.raise_for_status()
        delay = float(response.headers.get("Retry-After", 2**attempt))
        print(f"page {page}: HTTP {response.status_code}; retrying in {delay:g}s")
        time.sleep(delay)

    raise AssertionError("unreachable")


def clean_text(value: object) -> str:
    return value.strip() if isinstance(value, str) else ""


def clean_count(value: object, field: str, page: int) -> int:
    if not isinstance(value, int) or value < 0:
        raise ValueError(f"page {page}: invalid {field}: {value!r}")
    return value


def clean_item(item: object, page: int) -> dict[str, str | int]:
    if not isinstance(item, dict):
        raise TypeError(f"page {page}: expected each URL entry to be an object")

    url = clean_text(item.get("url"))
    if not url:
        raise ValueError(f"page {page}: URL entry has no URL")

    metadata = item.get("metadata") or {}
    if not isinstance(metadata, dict):
        raise TypeError(f"page {page}: metadata for {url!r} is not an object")

    return {
        "url": url,
        "title": clean_text(metadata.get("title")),
        "description": clean_text(metadata.get("description")),
        "site_name": clean_text(metadata.get("siteName")),
        "type": clean_text(metadata.get("type")),
        "library_count": clean_count(
            item.get("urlLibraryCount"), "urlLibraryCount", page
        ),
        "connection_count": clean_count(
            item.get("urlConnectionCount"), "urlConnectionCount", page
        ),
    }


def export(client: httpx.Client) -> list[dict[str, str | int]]:
    by_url: dict[str, dict[str, str | int]] = {}
    page = 1
    final_total = -1

    while True:
        payload = request_page(client, page)
        raw_items = payload.get("urls")
        pagination = payload.get("pagination")
        if not isinstance(raw_items, list) or not isinstance(pagination, dict):
            raise TypeError(f"page {page}: response has an unexpected shape")
        if pagination.get("currentPage") != page:
            raise ValueError(
                f"page {page}: API reported currentPage={pagination.get('currentPage')!r}"
            )

        for raw_item in raw_items:
            item = clean_item(raw_item, page)
            by_url[str(item["url"])] = item

        final_total = pagination.get("totalCount")
        has_more = pagination.get("hasMore")
        if not isinstance(final_total, int) or final_total < 0:
            raise ValueError(f"page {page}: invalid totalCount={final_total!r}")
        if not isinstance(has_more, bool):
            raise TypeError(f"page {page}: invalid hasMore={has_more!r}")
        if has_more and not raw_items:
            raise ValueError(
                f"page {page}: API returned an empty page with hasMore=true"
            )

        print(
            f"\rpage {page:,} · {len(by_url):,}/{final_total:,} distinct URLs",
            end="",
            flush=True,
        )
        if not has_more:
            print()
            break
        page += 1

    if len(by_url) != final_total:
        raise RuntimeError(
            f"incomplete export: collected {len(by_url):,} distinct URLs, "
            f"but the API reports {final_total:,}; rerun the export"
        )
    return [by_url[url] for url in sorted(by_url)]


@contextmanager
def temporary_path(destination: Path) -> Iterator[Path]:
    descriptor, name = tempfile.mkstemp(
        dir=destination.parent, prefix=f".{destination.name}.", suffix=".tmp"
    )
    os.close(descriptor)
    path = Path(name)
    try:
        yield path
    finally:
        path.unlink(missing_ok=True)


def write_outputs(items: list[dict[str, str | int]], output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    urls_path = output_dir / "semble-urls.txt"
    metadata_path = output_dir / "semble-links.jsonl"

    url_temp = temporary_path(urls_path)
    metadata_temp = temporary_path(metadata_path)
    with url_temp as pending_urls, metadata_temp as pending_metadata:
        with pending_urls.open("w", encoding="utf-8", newline="\n") as urls_file:
            urls_file.writelines(f"{item['url']}\n" for item in items)
        with pending_metadata.open(
            "w", encoding="utf-8", newline="\n"
        ) as metadata_file:
            for item in items:
                json.dump(
                    item, metadata_file, ensure_ascii=False, separators=(",", ":")
                )
                metadata_file.write("\n")
        os.replace(pending_urls, urls_path)
        os.replace(pending_metadata, metadata_path)

    print(f"wrote {len(items):,} URLs to {urls_path}")
    print(f"wrote metadata to {metadata_path}")


def main() -> None:
    args = parse_args()
    transport = httpx.HTTPTransport(retries=3)
    with httpx.Client(
        transport=transport,
        timeout=httpx.Timeout(30),
        headers={"User-Agent": "semble-one-off-export/1"},
    ) as client:
        items = export(client)
    write_outputs(items, args.output_dir)


if __name__ == "__main__":
    main()
