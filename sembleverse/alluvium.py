"""Streamed bulk export and offline verification of Semble AT Protocol records via Alluvium."""

from __future__ import annotations

import argparse
import hashlib
import math
import os
import re
import sys
import time
from collections import Counter
from collections.abc import Iterator, Sequence
from contextlib import nullcontext
from dataclasses import asdict, dataclass, field, replace
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from pathlib import Path
from typing import Any

import httpx
import orjson

from sembleverse._zstd import CHUNK_SIZE, HAS_ZSTD, StrictZstdReader, open_zstd_reader
from sembleverse.storage import DigestReader, publish_files, temporary_path

ENDPOINT = "https://backfill.atmo.tools/export"
DEFAULT_OUTPUT = Path("data/semble-records.jsonl.zst")
METADATA_FORMAT = "sembleverse-alluvium-export"
METADATA_VERSION = 1
USER_AGENT = "Sembleverse/2 (https://github.com/davidgasquez/sembleverse)"
TRANSIENT_STATUS_CODES = frozenset({408, 429, 500, 502, 503, 504})
MAX_RETRY_DELAY = 300.0

DEFAULT_COLLECTIONS: tuple[str, ...] = (
    "network.cosmik.annotation",
    "network.cosmik.card",
    "network.cosmik.collection",
    "network.cosmik.collectionLink",
    "network.cosmik.collectionLinkRemoval",
    "network.cosmik.connection",
    "network.cosmik.follow",
)

# https://atproto.com/specs/nsid and https://atproto.com/specs/record-key
_LABEL = re.compile(r"[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?", re.I | re.ASCII)
_NAME = re.compile(r"[a-zA-Z][a-zA-Z0-9]{0,62}")
_RECORD = re.compile(
    r"at://(did:[a-z0-9]+:[a-zA-Z0-9._:%-]+)/([a-zA-Z0-9.-]{1,317})/([a-zA-Z0-9._~:-]{1,512})"
)
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")


@dataclass(frozen=True, slots=True)
class ExportSummary:
    """Verified summary of an Alluvium record export."""

    path: Path
    compressed_bytes: int
    compressed_sha256: str
    uncompressed_bytes: int
    uncompressed_sha256: str
    records: int
    counts: dict[str, int]
    cursor: int
    time_us: int
    collections: tuple[str, ...]
    frames: int | None = None
    snapshot: str | None = None
    endpoint: str | None = None
    downloaded_at: str | None = None
    headers: dict[str, str] | None = None
    meta_path: Path | None = None

    def to_metadata(self) -> dict[str, Any]:
        payload = asdict(self)
        payload.pop("path")
        payload.pop("meta_path")
        payload.update(
            format=METADATA_FORMAT,
            version=METADATA_VERSION,
            file=self.path.name,
            collections=list(self.collections),
        )
        return {k: v for k, v in payload.items() if v is not None}

    def to_dict(self) -> dict[str, Any]:
        data = self.to_metadata()
        data["path"] = str(self.path)
        if self.meta_path is not None:
            data["meta_path"] = str(self.meta_path)
        return data


def metadata_path_for(path: Path) -> Path:
    """Return the default provenance sidecar path for a ``.jsonl.zst`` export."""
    return path.with_name(f"{path.name}.meta.json")


def validate_collection(nsid: str) -> str:
    if isinstance(nsid, str):
        domain, _, name = nsid.rpartition(".")
        if (
            0 < len(domain) <= 253
            and "." in domain
            and not domain[0].isdigit()
            and _NAME.fullmatch(name)
            and all(_LABEL.fullmatch(s) for s in domain.split("."))
        ):
            return nsid
    raise ValueError(f"invalid collection NSID: {nsid!r}")


def normalize_collections(collections: Sequence[str] | None) -> tuple[str, ...]:
    result = tuple(
        dict.fromkeys(map(validate_collection, collections or DEFAULT_COLLECTIONS))
    )
    if len(result) > 100:
        raise ValueError("Alluvium accepts at most 100 collections per request")
    return result


def default_output(collections):
    """Keep single-lexicon fetches separate from the seven-type snapshot."""
    if not collections:
        return DEFAULT_OUTPUT
    names = sorted(normalize_collections(collections))
    name = names[0]
    if len(names) != 1 or len(name) > 180:
        name = "selected-" + hashlib.sha256(orjson.dumps(names)).hexdigest()[:16]
    return Path("data/records") / f"{name}.jsonl.zst"


def parse_at_uri(uri: str, *, _valid_nsids=None) -> tuple[str, str, str]:
    """Record exports identify the repository by its DID."""
    match = _RECORD.fullmatch(uri) if isinstance(uri, str) else None
    if not match or match[3] in (".", ".."):
        raise ValueError(f"invalid AT record URI: {uri!r}")
    did, collection, rkey = match.groups()
    if _valid_nsids is None or collection not in _valid_nsids:
        validate_collection(collection)
        if isinstance(_valid_nsids, set):
            _valid_nsids.add(collection)
    return did, collection, rkey


def _require_nonneg_int(value: Any, label: str) -> int:
    if type(value) is not int or value < 0:
        raise ValueError(f"invalid {label}: {value!r}")
    return value


def _parse_header_int(value: str | None, name: str) -> int | None:
    if value is None:
        return None
    text = value.strip()
    if not text:
        return None
    if not text.isdigit():
        raise ValueError(f"invalid {name} header: {value!r}")
    return int(text)


def _retry_delay(value: str | None, fallback: float) -> float:
    if not value:
        return min(fallback, MAX_RETRY_DELAY)
    try:
        delay = float(value.strip())
    except ValueError:
        try:
            delay = parsedate_to_datetime(value).timestamp() - time.time()
        except (ValueError, TypeError, OverflowError):
            return min(fallback, MAX_RETRY_DELAY)
    if delay != delay:  # NaN
        return min(fallback, MAX_RETRY_DELAY)
    return min(max(0.0, delay), MAX_RETRY_DELAY)


def _record_collection(obj, line_no, allowed, valid, previous):
    if not isinstance(obj, dict) or not isinstance(obj.get("record"), dict):
        raise ValueError(f"line {line_no}: expected a record object")
    try:
        did, nsid, rkey = parse_at_uri(obj.get("uri"), _valid_nsids=valid)
    except ValueError as exc:
        raise ValueError(f"line {line_no}: {exc}") from exc
    if allowed is not None and nsid not in allowed:
        raise ValueError(f"line {line_no}: unexpected collection {nsid!r}")
    # Alluvium orders each collection by DID and record key. One previous
    # pair per collection is enough to detect duplicates and broken order.
    if nsid in previous and (did, rkey) <= previous[nsid]:
        raise ValueError(f"line {line_no}: duplicate or out-of-order record in {nsid}")
    previous[nsid] = (did, rkey)
    for name in ("cid", "rev"):
        if not isinstance(obj.get(name), str) or not obj[name]:
            raise ValueError(f"line {line_no}: missing or invalid {name}")
    _require_nonneg_int(obj.get("time_us"), f"line {line_no} time_us")
    return nsid


def _validate_footer(
    obj: dict[str, Any], *, line_no: int, actual_records: int
) -> tuple[int, int, int]:
    if obj.get("end") is not True:
        raise ValueError(f"line {line_no}: footer must have end=true")
    records = _require_nonneg_int(obj.get("records"), f"line {line_no} footer records")
    cursor = _require_nonneg_int(obj.get("cursor"), f"line {line_no} footer cursor")
    time_us = _require_nonneg_int(obj.get("time_us"), f"line {line_no} footer time_us")
    if records != actual_records:
        raise ValueError(
            f"line {line_no}: footer records={records:,} does not match "
            f"actual record count {actual_records:,}"
        )
    return records, cursor, time_us


def inspect_metadata(path: Path, *, meta_path: Path | None = None) -> dict[str, Any]:
    """Load and structurally validate an Alluvium export ``.meta.json`` sidecar."""
    target = meta_path if meta_path is not None else metadata_path_for(path)
    if not target.is_file():
        raise FileNotFoundError(f"metadata file not found: {target}")
    try:
        data = orjson.loads(target.read_bytes())
    except (OSError, orjson.JSONDecodeError) as exc:
        raise ValueError(f"{target}: invalid metadata JSON: {exc}") from exc
    if not isinstance(data, dict):
        raise ValueError(f"{target}: metadata must be a JSON object")
    if data.get("format") != METADATA_FORMAT or data.get("version") != METADATA_VERSION:
        raise ValueError(
            f"{target}: unsupported metadata format/version: "
            f"{data.get('format')!r} v{data.get('version')!r}"
        )
    for key in (
        "compressed_bytes",
        "uncompressed_bytes",
        "records",
        "cursor",
        "time_us",
    ):
        _require_nonneg_int(data.get(key), f"metadata {key}")
    for key in ("compressed_sha256", "uncompressed_sha256"):
        val = data.get(key)
        if not isinstance(val, str) or not _SHA256_RE.fullmatch(val):
            raise ValueError(f"{target}: invalid {key}")
    cols = data.get("collections")
    if not isinstance(cols, list) or not cols:
        raise ValueError(f"{target}: metadata collections must be a non-empty list")
    if len(normalize_collections(cols)) != len(cols):
        raise ValueError(f"{target}: repeated collection in metadata")
    if not isinstance(data.get("file"), str):
        raise ValueError(f"{target}: missing filename")
    if "frames" in data:
        _require_nonneg_int(data["frames"], "metadata frames")
    headers = data.get("headers", {})
    if not isinstance(headers, dict) or not all(
        isinstance(v, str) for v in headers.values()
    ):
        raise ValueError(f"{target}: invalid headers in metadata")
    counts = data.get("counts")
    if not isinstance(counts, dict):
        raise ValueError(f"{target}: metadata counts must be an object")
    for k, v in counts.items():
        validate_collection(k)
        _require_nonneg_int(v, f"metadata counts[{k!r}]")
    if counts.keys() - set(cols) or sum(counts.values()) != data["records"]:
        raise ValueError(f"{target}: inconsistent metadata counts")
    return data


def _cross_check(summary: ExportSummary, meta: dict[str, Any]):
    actual = summary.to_metadata()
    for key in (
        "compressed_sha256",
        "uncompressed_sha256",
        "compressed_bytes",
        "uncompressed_bytes",
        "counts",
        "records",
        "cursor",
        "time_us",
    ):
        if actual[key] != meta[key]:
            raise ValueError(
                f"{summary.path}: {key.replace('_sha256', ' SHA-256')} mismatch against metadata"
            )
    if (
        summary.frames is not None
        and meta.get("frames", summary.frames) != summary.frames
    ):
        raise ValueError(f"{summary.path}: frame count mismatch against metadata")
    for key in ("cursor", "time_us", "snapshot"):
        header = (summary.headers or {}).get("alluvium_" + key)
        if header is not None and str(getattr(summary, key)) != header:
            raise ValueError(
                f"{summary.path}: saved {key} header disagrees with snapshot"
            )


@dataclass
class RecordStream:
    """One parser for verification, offline indexing and raw iteration.

    Consume to EOF before using results. Only a verified, complete stream
    receives a summary. Hash the bytes including the footer and line endings.
    """

    path: Path
    collections: Sequence[str] | None = None
    meta_path: Path | None = None
    use_meta: bool = True
    prefer_cli: bool = False
    verify_footer: bool = True
    summary: ExportSummary | None = field(default=None, init=False)

    def __iter__(self) -> Iterator[dict[str, Any]]:
        self.summary = None
        sidecar = self.meta_path or metadata_path_for(self.path)
        meta = {}
        if self.use_meta and (self.meta_path or sidecar.is_file()):
            meta = inspect_metadata(self.path, meta_path=sidecar)
        selected = self.collections or meta.get("collections")
        requested = normalize_collections(selected) if selected else ()
        allowed = frozenset(requested) or None
        valid = set(requested)
        counts, previous = Counter(), {}
        plain = hashlib.sha256()
        size, footer = 0, None

        prefer_cli = self.prefer_cli or not HAS_ZSTD
        with self.path.open("rb") as f:
            if prefer_cli:
                # The CLI consumes a file descriptor, so hash it separately.
                compressed_digest = hashlib.file_digest(f, "sha256").hexdigest()
                compressed_size = f.seek(0, os.SEEK_END)
                f.seek(0)
                source = f
            else:
                source = DigestReader(f)
            with open_zstd_reader(source, prefer_cli=prefer_cli) as stream:
                # Cap an individual malformed line without collecting the entire archive.
                limit = 16 * 1024 * 1024
                for n, line in enumerate(
                    iter(lambda: stream.readline(limit + 1), b""), 1
                ):
                    if footer is not None:
                        raise ValueError(
                            f"{self.path}:{n}: unexpected trailing data after completion footer"
                        )
                    if len(line) > limit:
                        raise ValueError(f"{self.path}:{n}: record exceeds 16 MiB")
                    plain.update(line)
                    size += len(line)
                    try:
                        obj = orjson.loads(line)
                    except orjson.JSONDecodeError as exc:
                        raise ValueError(
                            f"{self.path}:{n}: invalid JSON: {exc}"
                        ) from exc
                    if isinstance(obj, dict) and obj.get("end") is True:
                        footer = _validate_footer(obj, line_no=n, actual_records=n - 1)
                        continue
                    nsid = _record_collection(obj, n, allowed, valid, previous)
                    counts[nsid] += 1
                    yield obj
                frames = (
                    stream.raw.frames
                    if isinstance(stream.raw, StrictZstdReader)
                    else None
                )
            if not prefer_cli:
                compressed_digest = source.hexdigest
                compressed_size = source.bytes_read

        if footer is None:
            if self.verify_footer:
                raise ValueError(f"{self.path}: missing required completion footer")
            return
        records, cursor, micros = footer
        result = ExportSummary(
            path=self.path,
            compressed_bytes=compressed_size,
            compressed_sha256=compressed_digest,
            uncompressed_bytes=size,
            uncompressed_sha256=plain.hexdigest(),
            counts=dict(sorted(counts.items())),
            records=records,
            cursor=cursor,
            time_us=micros,
            collections=requested or tuple(sorted(counts)),
            frames=frames,
            snapshot=meta.get("snapshot"),
            endpoint=meta.get("endpoint"),
            downloaded_at=meta.get("downloaded_at"),
            headers=meta.get("headers"),
            meta_path=sidecar if meta else None,
        )
        if meta:
            _cross_check(result, meta)
        self.summary = result


def iter_records(path: Path, *, collections=None, verify_footer=True, prefer_cli=False):
    """Yield the original envelopes, checking the sidecar and footer on exhaustion."""
    return iter(
        RecordStream(
            path, collections, prefer_cli=prefer_cli, verify_footer=verify_footer
        )
    )


def verify_export(
    path: Path,
    *,
    collections: Sequence[str] | None = None,
    expected_cursor: int | None = None,
    expected_time_us: int | None = None,
    meta_path: Path | None = None,
    use_meta: bool = True,
    prefer_cli: bool = False,
) -> ExportSummary:
    stream = RecordStream(path, collections, meta_path, use_meta, prefer_cli)
    for _ in stream:
        pass
    summary = stream.summary
    assert summary is not None
    for name, expected in (("cursor", expected_cursor), ("time_us", expected_time_us)):
        if expected is not None and getattr(summary, name) != expected:
            raise ValueError(
                f"{path}: footer {name} does not match expected {expected}"
            )
    return summary


def _validate_response_headers(
    headers: httpx.Headers,
) -> tuple[int | None, int | None, int | None, str | None, dict[str, str]]:
    content_encoding = headers.get("content-encoding", "").strip().lower()
    if content_encoding and content_encoding != "identity":
        raise ValueError(
            f"unexpected Content-Encoding={content_encoding!r}; expected raw application/zstd"
        )
    content_type = headers.get("content-type", "")
    media_type = content_type.split(";", 1)[0].strip().lower()
    if media_type != "application/zstd":
        raise ValueError(
            f"unexpected Content-Type={content_type!r}; expected 'application/zstd'"
        )

    content_length = _parse_header_int(headers.get("content-length"), "Content-Length")
    hdr_cursor = _parse_header_int(headers.get("alluvium-cursor"), "Alluvium-Cursor")
    hdr_time_us = _parse_header_int(headers.get("alluvium-time-us"), "Alluvium-Time-Us")
    hdr_snapshot = headers.get("alluvium-snapshot")
    if hdr_snapshot is not None:
        hdr_snapshot = hdr_snapshot.strip() or None

    saved_headers: dict[str, str] = {"content_type": content_type.strip()}
    if hdr_cursor is not None:
        saved_headers["alluvium_cursor"] = str(hdr_cursor)
    if hdr_time_us is not None:
        saved_headers["alluvium_time_us"] = str(hdr_time_us)
    if hdr_snapshot is not None:
        saved_headers["alluvium_snapshot"] = hdr_snapshot
    if date_hdr := headers.get("date"):
        saved_headers["date"] = date_hdr.strip()

    return content_length, hdr_cursor, hdr_time_us, hdr_snapshot, saved_headers


def fetch_export(
    output: Path = DEFAULT_OUTPUT,
    *,
    collections: Sequence[str] | None = None,
    meta_path: Path | None = None,
    endpoint: str = ENDPOINT,
    client: httpx.Client | None = None,
    timeout: float = 120.0,
    max_attempts: int = 3,
) -> ExportSummary:
    """Stream a fresh raw zstd export from Alluvium, verify it, and save atomically.

    Existing files at ``output`` and ``meta_path`` are preserved on any error.
    """
    cols = normalize_collections(collections)
    if not math.isfinite(timeout) or timeout <= 0 or max_attempts < 1:
        raise ValueError("Provide a positive timeout and at least one attempt")
    target_meta = meta_path if meta_path is not None else metadata_path_for(output)
    if output.is_dir():
        raise ValueError(f"output path must be a file, not a directory: {output}")
    if target_meta.is_dir():
        raise ValueError(
            f"metadata path must be a file, not a directory: {target_meta}"
        )
    if target_meta.resolve() == output.resolve():
        raise ValueError(f"metadata path must differ from output path: {target_meta}")
    params = [("collection", nsid) for nsid in cols]
    request_headers = {
        "Accept": "application/zstd",
        "Accept-Encoding": "identity",
        "User-Agent": USER_AGENT,
    }

    session = (
        nullcontext(client)
        if client is not None
        else httpx.Client(
            timeout=httpx.Timeout(connect=30.0, read=timeout, write=30.0, pool=30.0),
        )
    )
    with session as active_client:
        with (
            temporary_path(output) as pending_data,
            temporary_path(target_meta) as pending_meta,
        ):
            hdr_cursor: int | None = None
            hdr_time_us: int | None = None
            hdr_snapshot: str | None = None
            saved_headers: dict[str, str] = {}

            for attempt in range(max_attempts):
                try:
                    with active_client.stream(
                        "GET", endpoint, params=params, headers=request_headers
                    ) as response:
                        if response.status_code in TRANSIENT_STATUS_CODES:
                            if attempt == max_attempts - 1:
                                response.raise_for_status()
                            delay = _retry_delay(
                                response.headers.get("Retry-After"), float(2**attempt)
                            )
                            print(
                                f"Alluvium returned HTTP {response.status_code}; "
                                f"retrying in {delay:g}s",
                                file=sys.stderr,
                            )
                            time.sleep(delay)
                            continue

                        response.raise_for_status()
                        (
                            content_length,
                            hdr_cursor,
                            hdr_time_us,
                            hdr_snapshot,
                            saved_headers,
                        ) = _validate_response_headers(response.headers)

                        received = 0
                        with pending_data.open("wb") as handle:
                            chunks = (
                                [response.content]
                                if response.is_stream_consumed
                                else response.iter_raw(chunk_size=CHUNK_SIZE)
                            )
                            for chunk in chunks:
                                if chunk:
                                    handle.write(chunk)
                                    received += len(chunk)
                            handle.flush()

                        if content_length is not None and received != content_length:
                            raise ValueError(
                                f"truncated download: received {received:,} bytes, "
                                f"expected Content-Length {content_length:,}"
                            )
                        break
                except httpx.TransportError:
                    if attempt == max_attempts - 1:
                        raise
                    delay = _retry_delay(None, float(2**attempt))
                    time.sleep(delay)

            verified = verify_export(
                pending_data,
                collections=cols,
                expected_cursor=hdr_cursor,
                expected_time_us=hdr_time_us,
                use_meta=False,
            )

            summary = replace(
                verified,
                path=output,
                snapshot=hdr_snapshot,
                endpoint=endpoint,
                downloaded_at=datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
                headers=saved_headers,
                meta_path=target_meta,
            )

            pending_meta.write_bytes(
                orjson.dumps(summary.to_metadata(), option=orjson.OPT_INDENT_2) + b"\n"
            )
            publish_files((pending_data, output), (pending_meta, target_meta))
            return summary


def _print_summary(summary: ExportSummary, *, action: str) -> None:
    print(f"{action}: {summary.path}")
    print(
        f"  records:    {summary.records:,} across {len(summary.counts)} collection(s)"
    )
    print(
        f"  size:       {summary.compressed_bytes:,} B compressed "
        f"({summary.uncompressed_bytes:,} B uncompressed)"
    )
    print(f"  cursor:     {summary.cursor} (time_us={summary.time_us})")
    print(f"  sha256:     {summary.compressed_sha256}")
    if summary.meta_path is not None:
        print(f"  metadata:   {summary.meta_path}")
    for nsid, count in sorted(summary.counts.items()):
        print(f"    {nsid}: {count:,}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="records",
        description="Fetch and verify raw Semble AT Protocol records via Alluvium.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_fetch = sub.add_parser(
        "fetch",
        help="Stream a fresh raw zstd export from Alluvium and verify it atomically.",
    )
    p_fetch.add_argument(
        "-o",
        "--output",
        type=Path,
        help=f"Defaults to {DEFAULT_OUTPUT} or a per-selection file under data/records",
    )
    p_fetch.add_argument(
        "--collection",
        action="append",
        dest="collections",
        metavar="NSID",
        help="Collection NSID to request (repeatable; defaults to the 7 public network.cosmik.* collections)",
    )
    p_fetch.add_argument(
        "--meta",
        type=Path,
        default=None,
        help="Metadata sidecar path (default: <output>.meta.json)",
    )
    p_fetch.add_argument(
        "--endpoint",
        default=ENDPOINT,
        help=f"Alluvium export endpoint (default: {ENDPOINT})",
    )
    p_fetch.add_argument(
        "--timeout",
        type=float,
        default=120.0,
        help="Read timeout in seconds (default: 120)",
    )
    p_fetch.add_argument(
        "--json",
        action="store_true",
        help="Print verified summary as JSON",
    )

    p_verify = sub.add_parser(
        "verify",
        help="Verify a downloaded .jsonl.zst export offline (including footer and metadata).",
    )
    p_verify.add_argument(
        "path",
        nargs="?",
        type=Path,
        help="Path to .jsonl.zst export, defaults to the matching fetch output",
    )
    p_verify.add_argument(
        "--collection",
        action="append",
        dest="collections",
        metavar="NSID",
        help="Require record URIs to belong to these collection NSIDs (repeatable)",
    )
    meta = p_verify.add_mutually_exclusive_group()
    meta.add_argument(
        "--meta",
        type=Path,
        default=None,
        help="Metadata sidecar path to verify against (default: <path>.meta.json if present)",
    )
    meta.add_argument(
        "--no-meta",
        action="store_true",
        help="Ignore any sidecar metadata file and verify the .jsonl.zst stream standalone",
    )
    p_verify.add_argument(
        "--cursor",
        type=int,
        default=None,
        help="Expected Alluvium-Cursor integer",
    )
    p_verify.add_argument(
        "--time-us",
        type=int,
        default=None,
        help="Expected Alluvium-Time-Us integer",
    )
    p_verify.add_argument(
        "--json",
        action="store_true",
        help="Print verified summary as JSON",
    )

    p_inspect = sub.add_parser(
        "inspect",
        help="Show saved provenance metadata without decompressing the export.",
    )
    p_inspect.add_argument(
        "path",
        nargs="?",
        type=Path,
        default=DEFAULT_OUTPUT,
        help=f"Path to .jsonl.zst export (default: {DEFAULT_OUTPUT})",
    )
    p_inspect.add_argument(
        "--meta",
        type=Path,
        default=None,
        help="Explicit metadata sidecar path",
    )
    p_inspect.add_argument(
        "--json",
        action="store_true",
        help="Print metadata as JSON",
    )

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if args.command == "fetch":
            summary = fetch_export(
                args.output or default_output(args.collections),
                collections=args.collections,
                meta_path=args.meta,
                endpoint=args.endpoint,
                timeout=args.timeout,
            )
            if args.json:
                print(
                    orjson.dumps(summary.to_dict(), option=orjson.OPT_INDENT_2).decode(
                        "utf-8"
                    )
                )
            else:
                _print_summary(summary, action="Fetched and verified")
            return 0

        if args.command == "verify":
            summary = verify_export(
                args.path or default_output(args.collections),
                collections=args.collections,
                expected_cursor=args.cursor,
                expected_time_us=args.time_us,
                meta_path=args.meta,
                use_meta=not args.no_meta,
            )
            if args.json:
                print(
                    orjson.dumps(summary.to_dict(), option=orjson.OPT_INDENT_2).decode(
                        "utf-8"
                    )
                )
            else:
                _print_summary(summary, action="Verified")
            return 0

        if args.command == "inspect":
            meta = inspect_metadata(args.path, meta_path=args.meta)
            if args.json:
                print(orjson.dumps(meta, option=orjson.OPT_INDENT_2).decode("utf-8"))
            else:
                print(f"Metadata for {meta['file']}:")
                print(f"  records:    {meta['records']:,}")
                print(
                    f"  size:       {meta['compressed_bytes']:,} B compressed "
                    f"({meta['uncompressed_bytes']:,} B uncompressed)"
                )
                print(f"  cursor:     {meta['cursor']} (time_us={meta['time_us']})")
                print(f"  sha256:     {meta['compressed_sha256']}")
                if meta.get("downloaded_at"):
                    print(f"  downloaded: {meta['downloaded_at']}")
                for nsid, count in sorted(meta["counts"].items()):
                    print(f"    {nsid}: {count:,}")
            return 0
    except (ValueError, FileNotFoundError, OSError, httpx.HTTPError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
