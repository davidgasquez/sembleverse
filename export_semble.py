#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.12"
# dependencies = [
#   "httpx>=0.28,<1",
#   "orjson>=3.10,<4",
#   "zstandard>=0.23,<1",
# ]
# ///

"""Export every distinct URL and its public metadata from Semble."""

from __future__ import annotations

import argparse
import hashlib
import re
import sys
import threading
import time
from collections import deque
from collections.abc import Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from email.utils import parsedate_to_datetime
from itertools import count
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import httpx
import orjson

from sembleverse.storage import publish_files, temporary_path, write

ENDPOINT = "https://api.semble.so/xrpc/network.cosmik.card.search"
PAGE_SIZE = 100
TRANSIENT_STATUS_CODES = {408, 429, 500, 502, 503, 504}
MAX_RETRY_DELAY = 300.0
USER_AGENT = "Sembleverse/2 (https://github.com/davidgasquez/sembleverse)"
OVERLAPS_FILENAME = "overlaps.json"

_PAGE_FILE_RE = re.compile(r"^page-(\d{5,})\.json$")


class RateLimitGate:
    """Coordinate Retry-After cooldowns across worker threads without double-sleeping."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._epoch = 0
        self._until = 0.0
        self._seen: dict[int, int] = {}

    def notify(self, delay: float) -> None:
        if delay <= 0:
            return
        tid = threading.get_ident()
        deadline = time.monotonic() + delay
        with self._lock:
            self._epoch += 1
            if deadline > self._until:
                self._until = deadline
            self._seen[tid] = self._epoch

    def wait(self) -> None:
        tid = threading.get_ident()
        with self._lock:
            epoch = self._epoch
            if self._seen.get(tid, 0) >= epoch:
                return
            remaining = self._until - time.monotonic()
            self._seen[tid] = epoch
        if remaining > 0:
            time.sleep(remaining)


def retry_delay(value: str | None, fallback: int) -> float:
    """Retry-After can be an interval in seconds or an HTTP date."""
    if not value:
        return min(fallback, MAX_RETRY_DELAY)
    try:
        delay = int(value)
    except ValueError:
        try:
            delay = parsedate_to_datetime(value).timestamp() - time.time()
        except (ValueError, TypeError, OverflowError):
            return min(fallback, MAX_RETRY_DELAY)
    return min(max(0, delay), MAX_RETRY_DELAY)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data"),
        help="Destination directory (default: data)",
    )
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=None,
        help="Page checkpoint directory (default: <output-dir>/pages)",
    )
    source = parser.add_mutually_exclusive_group()
    source.add_argument(
        "--resume",
        action="store_true",
        help="Reuse saved pages and boundary recoveries from an interrupted run",
    )
    source.add_argument(
        "--from-cache",
        action="store_true",
        help="Rebuild outputs completely offline from saved page checkpoints",
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Require exact agreement with the live total",
    )
    parser.add_argument(
        "--workers",
        type=int,
        choices=range(1, 9),
        default=2,
        help="Concurrent HTTP page workers (1..8, default: 2)",
    )
    parser.add_argument(
        "--backup",
        type=Path,
        default=None,
        help="Also write a verified compressed backup archive (.tar.zst or .tar.gz) after export",
    )
    return parser.parse_args(argv)


def request_page(
    client: httpx.Client,
    page: int,
    limit: int = PAGE_SIZE,
    *,
    rate_limiter: RateLimitGate | None = None,
) -> dict[str, Any]:
    params = {
        "searchQuery": " ",
        "cardType": "URL",
        "limit": limit,
        "page": page,
        "sortBy": "updatedAt",
        "sortOrder": "asc",
    }
    for attempt in range(5):
        if rate_limiter is not None:
            rate_limiter.wait()
        try:
            response = client.get(ENDPOINT, params=params)
        except (httpx.TransportError, httpx.DecodingError):
            if attempt == 4:
                raise
            time.sleep(2**attempt)
            continue

        if response.status_code not in TRANSIENT_STATUS_CODES:
            response.raise_for_status()
            try:
                payload = orjson.loads(response.content)
            except orjson.JSONDecodeError as exc:
                if attempt == 4:
                    raise ValueError(f"page {page}: invalid JSON response") from exc
                delay = 2**attempt
                print(
                    f"Page {page} returned invalid JSON ({exc}). Retrying in {delay:g}s"
                )
                time.sleep(delay)
                continue
            if not isinstance(payload, dict):
                raise ValueError(f"page {page}: expected a JSON object")
            return payload

        if attempt == 4:
            response.raise_for_status()
        retry_after = response.headers.get("Retry-After")
        delay = retry_delay(retry_after, 2**attempt)
        if rate_limiter is not None and (
            response.status_code == 429 or retry_after is not None
        ):
            rate_limiter.notify(delay)
        print(
            f"Page {page} returned HTTP {response.status_code}. Retrying in {delay:g}s"
        )
        time.sleep(delay)

    raise AssertionError("unreachable")


def clean_text(value: object) -> str:
    return value.strip() if isinstance(value, str) else ""


def clean_count(value: object, field: str, page: int) -> int:
    if type(value) is not int or value < 0:
        raise ValueError(f"page {page}: invalid {field}: {value!r}")
    return value


def clean_item(item: object, page: int) -> dict[str, str | int]:
    if not isinstance(item, dict):
        raise TypeError(f"page {page}: expected each URL entry to be an object")

    url = clean_text(item.get("url"))
    if not url or "\0" in url or item.get("cardType", "URL") != "URL":
        raise ValueError(f"page {page}: invalid URL entry")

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


def read_page(
    payload: dict[str, Any], page: int, limit: int = PAGE_SIZE
) -> tuple[list[dict[str, str | int]], int, bool]:
    raw_items = payload.get("results", payload.get("urls"))
    pagination = payload.get("pagination")
    if not isinstance(raw_items, list) or not isinstance(pagination, dict):
        raise TypeError(f"page {page}: response has an unexpected shape")
    if pagination.get("currentPage") != page:
        raise ValueError(
            f"page {page}: API reported currentPage={pagination.get('currentPage')!r}"
        )
    total = clean_count(pagination.get("totalCount"), "totalCount", page)
    more = pagination.get("hasMore")
    if not isinstance(more, bool):
        raise TypeError(f"page {page}: invalid hasMore={more!r}")
    if len(raw_items) > limit or (more and len(raw_items) != limit):
        raise ValueError(
            f"page {page}: unexpected number of results ({len(raw_items)})"
        )
    return [clean_item(item, page) for item in raw_items], total, more


def _boundary_fingerprint(prev_urls: set[str], curr_urls: set[str]) -> str:
    h = hashlib.sha256()
    for url in sorted(prev_urls):
        h.update(url.encode("utf-8"))
        h.update(b"\0")
    h.update(b"\x1f")
    for url in sorted(curr_urls):
        h.update(url.encode("utf-8"))
        h.update(b"\0")
    return h.hexdigest()


def _load_overlap_cache(cache: Path) -> dict[str, dict[str, Any]]:
    path = cache / OVERLAPS_FILENAME
    if not path.is_file():
        return {}
    try:
        data = orjson.loads(path.read_bytes())
        if isinstance(data, dict):
            return data
    except (OSError, TypeError, ValueError):
        pass
    return {}


def _save_overlap_cache(cache: Path, data: dict[str, dict[str, Any]]) -> None:
    path = cache / OVERLAPS_FILENAME
    if not data:
        path.unlink(missing_ok=True)
        return
    write(path, orjson.dumps(data))


def _validate_cached_cleaned_item(item: object) -> dict[str, str | int] | None:
    if not isinstance(item, dict):
        return None
    url = item.get("url")
    if not isinstance(url, str) or not url.strip() or "\0" in url:
        return None
    for field in ("title", "description", "site_name", "type"):
        if not isinstance(item.get(field), str):
            return None
    for field in ("library_count", "connection_count"):
        val = item.get(field)
        if type(val) is not int or val < 0:
            return None
    return {
        "url": url,
        "title": item["title"],
        "description": item["description"],
        "site_name": item["site_name"],
        "type": item["type"],
        "library_count": item["library_count"],
        "connection_count": item["connection_count"],
    }


def _cached_page(cache: Path, page: int):
    path = cache / f"page-{page:05d}.json"
    body = orjson.loads(path.read_bytes())
    if not isinstance(body, dict):
        raise ValueError(f"page {page}: checkpoint is not a JSON object")
    return read_page(body, page)


def _paged_results(pool, client, cache, workers, resume, gate):
    """Bound the work queue while consuming pages in ascending order."""

    def download(page: int):
        payload = request_page(client, page, rate_limiter=gate)
        result = read_page(payload, page)
        write(cache / f"page-{page:05d}.json", orjson.dumps(payload))
        return result

    def schedule(page: int):
        # Even on resume, the first and previously final pages must be live.
        if resume and page > 1:
            try:
                saved = _cached_page(cache, page)
                if saved[2]:
                    return saved
            except FileNotFoundError:
                pass
            except (TypeError, ValueError, OSError):
                print(f"Fetching page {page} again after an invalid checkpoint")
        return pool.submit(download, page)

    queue = deque()
    next_page = last = 1
    try:
        for page in count(1):
            while next_page <= last and len(queue) < max(workers * 3, 6):
                queue.append(schedule(next_page))
                next_page += 1
            reply = queue.popleft()
            result = reply.result() if isinstance(reply, Future) else reply
            yield result
            _, total, more = result
            if not more:
                return
            last = max(page + 1, (total + PAGE_SIZE - 1) // PAGE_SIZE)
    finally:
        for reply in queue:
            if isinstance(reply, Future):
                reply.cancel()


def _collect(pages, cached=False):
    by_url, previous, overlaps = {}, set(), []
    for page, (items, total, more) in enumerate(pages, 1):
        current = {item["url"] for item in items}
        if repeated := len(current & previous):
            fp = _boundary_fingerprint(previous, current)
            overlaps.append(((page - 1) * PAGE_SIZE, repeated, fp))
        previous = current
        for item in items:
            by_url[item["url"]] = item
        if page == 1 or page % 20 == 0 or not more:
            print(
                f"page {page:,} · {len(by_url):,}/{total:,} distinct URLs"
                + (" (cached)" if cached else ""),
                flush=True,
            )
        if not more:
            return by_url, total, page, overlaps
    raise ValueError("Missing final page")


def _apply_recoveries(cache, by_url, overlaps):
    """Reuse a repair only when both sides of the offset tie still match."""
    saved = _load_overlap_cache(cache) if overlaps else {}
    used, missing = {}, []
    for boundary, needed, fp in overlaps:
        entry = saved.get(str(boundary))
        if (
            isinstance(entry, dict)
            and entry.get("fingerprint") == fp
            and isinstance(entry.get("items"), list)
        ):
            items = {
                row["url"]: row
                for raw in entry["items"]
                if (row := _validate_cached_cleaned_item(raw))
                and row["url"] not in by_url
            }
            if len(items) >= needed:
                by_url.update(items)
                used[str(boundary)] = {"fingerprint": fp, "items": list(items.values())}
                continue
        missing.append((boundary, needed, fp))
    if used:
        print(f"Reused {len(used):,} cached boundary recoveries", flush=True)
    return used, missing


def _finalize_count_check(
    by_url: dict[str, dict[str, str | int]], total: int, *, strict: bool
) -> list[dict[str, str | int]]:
    if len(by_url) != total:
        message = (
            f"Collected {len(by_url):,} distinct URLs, final live total {total:,}. "
            "Semble can change during pagination."
        )
        if strict or abs(len(by_url) - total) > max(1, total // 100):
            raise RuntimeError(message)
        print(f"Warning: {message}", file=sys.stderr)
    return [by_url[url] for url in sorted(by_url)]


def export_from_cache(
    cache: Path, *, strict: bool = False
) -> list[dict[str, str | int]]:
    """Rebuild the sorted URL index offline from saved checkpoints."""
    pages = (_cached_page(cache, i) for i in count(1))
    by_url, total, _, overlaps = _collect(pages, cached=True)
    _apply_recoveries(cache, by_url, overlaps)
    return _finalize_count_check(by_url, total, strict=strict)


def export(
    client: httpx.Client,
    cache: Path,
    *,
    workers: int = 2,
    resume: bool = False,
    strict: bool = False,
) -> list[dict[str, str | int]]:
    """Download a changing, offset-paged index sorted by updatedAt."""
    cache.mkdir(parents=True, exist_ok=True)
    if resume:
        print(
            "Resuming saved pages. Omit --resume for a fresh scan of older metadata.",
            file=sys.stderr,
        )
    if not resume:
        for old in cache.glob("page-*.json"):
            if _PAGE_FILE_RE.fullmatch(old.name):
                old.unlink()
        (cache / OVERLAPS_FILENAME).unlink(missing_ok=True)
    gate = RateLimitGate()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        by_url, total, final_page, overlaps = _collect(
            _paged_results(pool, client, cache, workers, resume, gate)
        )
        repairs, pending = _apply_recoveries(cache, by_url, overlaps)

        def recover(entry):
            # Move the boundary inside a page so tied items are returned together.
            boundary, missing, fp = entry
            found = {}
            for position in (0.5, 0.2, 0.8):
                limit = min(
                    range(80, 100), key=lambda k: abs(boundary % k - position * k)
                )
                page = boundary // limit + 1
                body = request_page(client, page, limit, rate_limiter=gate)
                items, _, _ = read_page(body, page, limit)
                found.update(
                    (item["url"], item) for item in items if item["url"] not in by_url
                )
                if len(found) >= missing:
                    break
            return boundary, fp, found

        if pending:
            print(f"Checking {len(pending):,} overlapping page boundaries", flush=True)
            # Finish reads before mutating the shared index.
            for boundary, fp, extra in list(pool.map(recover, pending)):
                if extra:
                    by_url.update(extra)
                    repairs[str(boundary)] = {
                        "fingerprint": fp,
                        "items": [extra[k] for k in sorted(extra)],
                    }
        _save_overlap_cache(cache, repairs)

    for path in cache.glob("page-*.json"):
        match = _PAGE_FILE_RE.fullmatch(path.name)
        if match and int(match.group(1)) > final_page:
            path.unlink(missing_ok=True)
    return _finalize_count_check(by_url, total, strict=strict)


def write_outputs(
    items: list[dict[str, str | int]], output_dir: Path, *, verbose: bool = True
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    urls_path = output_dir / "semble-urls.txt"
    metadata_path = output_dir / "semble-links.jsonl"

    url_temp = temporary_path(urls_path)
    metadata_temp = temporary_path(metadata_path)
    with url_temp as pending_urls, metadata_temp as pending_metadata:
        with pending_urls.open("wb") as urls_file:
            # Preserve malformed multi-line source values in JSONL, but never
            # let them create extra records in the line-oriented URL list.
            for item in items:
                url = str(item["url"]).replace("\r", "%0D").replace("\n", "%0A")
                urls_file.write((url + "\n").encode("utf-8"))
        with pending_metadata.open("wb") as metadata_file:
            for item in items:
                metadata_file.write(
                    orjson.dumps(item, option=orjson.OPT_APPEND_NEWLINE)
                )
        publish_files((pending_urls, urls_path), (pending_metadata, metadata_path))

    if verbose:
        print(f"wrote {len(items):,} URLs to {urls_path}")
        print(f"wrote metadata to {metadata_path}")


def _write_bundle(items, out: Path, archive: Path):
    """Keep the previous finished export if compression or verification fails."""
    from sembleverse.backup import create_backup, verify_backup

    out.mkdir(parents=True, exist_ok=True)
    archive.parent.mkdir(parents=True, exist_ok=True)
    with (
        TemporaryDirectory(dir=out) as staging,
        TemporaryDirectory(dir=archive.parent) as saved,
    ):
        stage = Path(staging)
        write_outputs(items, stage, verbose=False)
        pending = Path(saved) / archive.name
        create_backup(stage, pending)
        summary = verify_backup(pending)
        publish_files(
            (stage / "semble-urls.txt", out / "semble-urls.txt"),
            (stage / "semble-links.jsonl", out / "semble-links.jsonl"),
            (pending, archive),
        )
    print(f"wrote {len(items):,} URLs and metadata to {out}")
    print(
        f"wrote verified backup ({summary.archive_bytes:,} B, {summary.compression}) to {archive}"
    )


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    cache_dir = (
        args.cache_dir if args.cache_dir is not None else args.output_dir / "pages"
    )
    if args.backup:
        target = args.backup.resolve()
        if (
            target.is_dir()
            or target
            in {
                (args.output_dir / name).resolve()
                for name in ("semble-urls.txt", "semble-links.jsonl")
            }
            or (
                target.parent == cache_dir.resolve()
                and (
                    target.name == OVERLAPS_FILENAME
                    or _PAGE_FILE_RE.fullmatch(target.name)
                )
            )
        ):
            raise ValueError(
                "Choose a backup file separate from the export and page checkpoints"
            )
    if args.from_cache:
        items = export_from_cache(cache_dir, strict=args.strict)
    else:
        pool_limit = max(8, args.workers * 2)
        transport = httpx.HTTPTransport(
            retries=3,
            limits=httpx.Limits(
                max_connections=pool_limit,
                max_keepalive_connections=pool_limit,
            ),
        )
        with httpx.Client(
            transport=transport,
            timeout=httpx.Timeout(30),
            headers={"User-Agent": USER_AGENT},
        ) as client:
            items = export(
                client,
                cache_dir,
                workers=args.workers,
                resume=args.resume,
                strict=args.strict,
            )
    if args.backup is not None:
        _write_bundle(items, args.output_dir, args.backup)
    else:
        write_outputs(items, args.output_dir)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, TypeError, RuntimeError, httpx.HTTPError) as exc:
        sys.exit(f"Export failed: {exc}")
