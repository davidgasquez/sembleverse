"""Portable, verified, streaming compressed backups for Semble URL-index exports."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import io
import os
import re
import shutil
import sys
import tarfile
import tempfile
import zlib
from collections.abc import Iterator, Sequence
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, BinaryIO

import orjson

from sembleverse._zstd import CHUNK_SIZE, open_zstd_reader, open_zstd_writer
from sembleverse.storage import DigestReader, publish_files, temporary_path

MANIFEST_NAME = "backup-manifest.json"
BACKUP_FORMAT = "sembleverse-backup"
BACKUP_VERSION = 1
LINKS_FILENAME = "semble-links.jsonl"
URLS_FILENAME = "semble-urls.txt"
OVERLAPS_RELPATH = "pages/overlaps.json"

MAX_MANIFEST_BYTES = 16 * 1024 * 1024
MAX_PAGE_BYTES = 128 * 1024 * 1024
MAX_LINK_BYTES = 16 * 1024 * 1024
DEFAULT_MAX_UNCOMPRESSED_BYTES = 8 * 1024 * 1024 * 1024
MAX_TRAILING_PADDING_BYTES = 1024 * 1024

_ZSTD_MAGIC = b"\x28\xb5\x2f\xfd"
_GZIP_MAGIC = b"\x1f\x8b"
_PAGE_RELPATH_RE = re.compile(r"^pages/page-\d{5,}\.json$")
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_TEXT_FIELDS = ("title", "description", "site_name", "type")


@dataclass(frozen=True, slots=True)
class BackupFile:
    path: str
    size: int
    sha256: str

    def to_dict(self) -> dict[str, Any]:
        return {"path": self.path, "size": self.size, "sha256": self.sha256}


@dataclass(frozen=True, slots=True)
class BackupSummary:
    archive: Path
    compression: str
    created_at: str
    record_count: int
    includes_pages: bool
    page_count: int
    total_bytes: int
    archive_bytes: int
    dataset_sha256: str
    files: tuple[BackupFile, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "format": BACKUP_FORMAT,
            "version": BACKUP_VERSION,
            "archive": str(self.archive),
            "archive_bytes": self.archive_bytes,
            "compression": self.compression,
            "created_at": self.created_at,
            "record_count": self.record_count,
            "includes_pages": self.includes_pages,
            "page_count": self.page_count,
            "total_bytes": self.total_bytes,
            "dataset_sha256": self.dataset_sha256,
            "files": [f.to_dict() for f in self.files],
        }


def _require_nonneg_int(value: Any, label: str) -> int:
    if type(value) is not int or value < 0:
        raise ValueError(f"invalid {label}: {value!r}")
    return value


def _escape_url_line(url: str) -> bytes:
    return (url.replace("\r", "%0D").replace("\n", "%0A") + "\n").encode("utf-8")


def _validate_link_record(row: Any, *, line_no: int, prev_url: str | None) -> str:
    if not isinstance(row, dict):
        raise ValueError(f"{LINKS_FILENAME}:{line_no}: expected a JSON object")
    url = row.get("url")
    if not isinstance(url, str) or not url.strip() or "\0" in url:
        raise ValueError(f"{LINKS_FILENAME}:{line_no}: missing or invalid url")
    if prev_url is not None and url <= prev_url:
        raise ValueError(
            f"{LINKS_FILENAME}:{line_no}: URLs must be unique and strictly sorted"
        )
    for field in _TEXT_FIELDS:
        if not isinstance(row.get(field), str):
            raise ValueError(f"{LINKS_FILENAME}:{line_no}: {field} must be a string")
    for field in ("library_count", "connection_count"):
        _require_nonneg_int(row.get(field), f"{LINKS_FILENAME}:{line_no} {field}")
    return url


def _validate_member_path(relpath: str, *, allow_pages: bool) -> str:
    if not isinstance(relpath, str) or not relpath:
        raise ValueError(f"invalid member path: {relpath!r}")
    if (
        relpath.startswith("/")
        or "\\" in relpath
        or "\0" in relpath
        or any(ord(ch) < 32 for ch in relpath)
    ):
        raise ValueError(f"unsafe member path: {relpath!r}")
    parts = relpath.split("/")
    if any(p in ("", ".", "..") for p in parts):
        raise ValueError(f"unsafe member path: {relpath!r}")
    if relpath in (LINKS_FILENAME, URLS_FILENAME):
        return relpath
    if allow_pages and (
        _PAGE_RELPATH_RE.fullmatch(relpath) or relpath == OVERLAPS_RELPATH
    ):
        return relpath
    raise ValueError(f"disallowed archive member path: {relpath!r}")


def _validate_page_payload(relpath: str, raw: bytes) -> None:
    try:
        obj = orjson.loads(raw)
    except orjson.JSONDecodeError as exc:
        raise ValueError(f"{relpath}: invalid JSON: {exc}") from exc
    if not isinstance(obj, dict):
        raise ValueError(f"{relpath}: expected a JSON object")
    if relpath == OVERLAPS_RELPATH:
        return
    pagination = obj.get("pagination")
    raw_items = obj.get("results", obj.get("urls"))
    if not isinstance(raw_items, list) or not isinstance(pagination, dict):
        raise ValueError(f"{relpath}: unexpected Semble page payload shape")
    page = _require_nonneg_int(pagination.get("currentPage"), f"{relpath} currentPage")
    if page < 1 or f"pages/page-{page:05d}.json" != relpath:
        raise ValueError(f"{relpath}: page number mismatch")
    _require_nonneg_int(pagination.get("totalCount"), f"{relpath} totalCount")
    if not isinstance(pagination.get("hasMore"), bool):
        raise ValueError(f"{relpath}: invalid hasMore")


def _infer_format_from_path(path: Path) -> str | None:
    name = path.name.lower()
    if name.endswith((".tar.zst", ".tzst")):
        return "zst"
    if name.endswith((".tar.gz", ".tgz")):
        return "gz"
    return None


def _detect_compression_magic(path: Path) -> str:
    with path.open("rb") as fh:
        head = fh.read(4)
    if head.startswith(_ZSTD_MAGIC):
        return "zst"
    if head.startswith(_GZIP_MAGIC):
        return "gz"
    raise ValueError(
        f"{path}: unrecognized backup archive format (expected .tar.zst or .tar.gz)"
    )


def _compression_label(fmt: str) -> str:
    return "zstd" if fmt == "zst" else "gzip"


def _resolve_create_format(output: Path | None, fmt: str | None) -> str:
    inferred = _infer_format_from_path(output) if output is not None else None
    if fmt is not None and inferred is not None and fmt != inferred:
        raise ValueError(
            f"format {fmt!r} conflicts with output filename suffix of {output}"
        )
    resolved = fmt or inferred or "zst"
    if resolved not in ("zst", "gz"):
        raise ValueError(
            f"unsupported backup format {resolved!r} (choose 'zst' or 'gz')"
        )
    return resolved


@contextmanager
def _open_decompressed_tar_stream(
    archive: Path, *, prefer_cli_zstd: bool = False
) -> Iterator[tuple[str, BinaryIO]]:
    fmt = _detect_compression_magic(archive)
    with archive.open("rb") as raw:
        if fmt == "gz":
            with gzip.GzipFile(fileobj=raw, mode="rb") as gz:
                yield fmt, gz
        else:
            with open_zstd_reader(raw, prefer_cli=prefer_cli_zstd) as zr:
                yield fmt, zr


@contextmanager
def _open_compressed_tar_writer(
    raw: BinaryIO,
    *,
    fmt: str,
    level: int,
    prefer_cli_zstd: bool = False,
) -> Iterator[BinaryIO]:
    if fmt == "gz":
        if not (1 <= level <= 9):
            raise ValueError(f"gzip compression level must be 1..9, got {level}")
        with gzip.GzipFile(fileobj=raw, mode="wb", compresslevel=level, mtime=0) as gz:
            yield gz
    else:
        with open_zstd_writer(raw, level=level, prefer_cli=prefer_cli_zstd) as zw:
            yield zw


def _make_tar_info(name: str, size: int) -> tarfile.TarInfo:
    info = tarfile.TarInfo(name=name)
    info.size = size
    info.mode = 0o600
    info.mtime = 0
    info.uid = 0
    info.gid = 0
    info.uname = ""
    info.gname = ""
    return info


def _validate_manifest(raw: bytes, *, max_uncompressed_bytes: int) -> dict[str, Any]:
    if len(raw) > MAX_MANIFEST_BYTES:
        raise ValueError(
            f"manifest exceeds maximum allowed size ({MAX_MANIFEST_BYTES} bytes)"
        )
    try:
        data = orjson.loads(raw)
    except orjson.JSONDecodeError as exc:
        raise ValueError(f"invalid {MANIFEST_NAME} JSON: {exc}") from exc
    if not isinstance(data, dict):
        raise ValueError(f"{MANIFEST_NAME} must be a JSON object")
    if data.get("format") != BACKUP_FORMAT or data.get("version") != BACKUP_VERSION:
        raise ValueError(
            f"unsupported backup format/version: {data.get('format')!r} v{data.get('version')!r}"
        )
    if data.get("compression") not in ("zstd", "gzip"):
        raise ValueError(f"invalid manifest compression: {data.get('compression')!r}")
    if not isinstance(data.get("created_at"), str) or not data["created_at"]:
        raise ValueError("invalid manifest created_at")
    _require_nonneg_int(data.get("record_count"), "manifest record_count")
    includes_pages = data.get("includes_pages")
    if not isinstance(includes_pages, bool):
        raise ValueError("invalid manifest includes_pages")
    page_count = _require_nonneg_int(data.get("page_count"), "manifest page_count")
    total_bytes = _require_nonneg_int(data.get("total_bytes"), "manifest total_bytes")
    dataset_sha = data.get("dataset_sha256")
    if not isinstance(dataset_sha, str) or not _SHA256_RE.fullmatch(dataset_sha):
        raise ValueError("invalid manifest dataset_sha256")

    files_raw = data.get("files")
    if not isinstance(files_raw, list) or not files_raw:
        raise ValueError("manifest files must be a non-empty list")

    seen: set[str] = set()
    computed_total = 0
    counted_pages = 0
    links_sha: str | None = None
    for entry in files_raw:
        if not isinstance(entry, dict):
            raise ValueError("manifest file entry must be an object")
        relpath = _validate_member_path(
            entry.get("path", ""), allow_pages=includes_pages
        )
        if relpath in seen:
            raise ValueError(f"duplicate manifest entry: {relpath}")
        seen.add(relpath)
        size = _require_nonneg_int(entry.get("size"), f"manifest size for {relpath}")
        sha = entry.get("sha256")
        if not isinstance(sha, str) or not _SHA256_RE.fullmatch(sha):
            raise ValueError(f"invalid manifest sha256 for {relpath}")
        if relpath.startswith("pages/") and size > MAX_PAGE_BYTES:
            raise ValueError(f"{relpath}: page exceeds size limit")
        computed_total += size
        if relpath == LINKS_FILENAME:
            links_sha = sha
        if _PAGE_RELPATH_RE.fullmatch(relpath):
            counted_pages += 1

    if LINKS_FILENAME not in seen or URLS_FILENAME not in seen:
        raise ValueError(
            f"manifest must declare both {LINKS_FILENAME} and {URLS_FILENAME}"
        )
    if links_sha != dataset_sha:
        raise ValueError(
            "manifest dataset_sha256 does not match semble-links.jsonl sha256"
        )
    if computed_total != total_bytes:
        raise ValueError(
            f"manifest total_bytes={total_bytes:,} does not match sum of files {computed_total:,}"
        )
    if total_bytes > max_uncompressed_bytes:
        raise ValueError(
            f"manifest total_bytes ({total_bytes:,}) exceeds limit ({max_uncompressed_bytes:,})"
        )
    if not includes_pages and page_count != 0:
        raise ValueError("manifest page_count must be 0 when includes_pages is false")
    if includes_pages and not counted_pages:
        raise ValueError("manifest declares checkpoints without any pages")
    if counted_pages != page_count:
        raise ValueError(
            f"manifest page_count={page_count} does not match declared page files ({counted_pages})"
        )
    return data


def _preflight_source(
    source_dir: Path, *, include_pages: bool
) -> tuple[int, int, list[tuple[BackupFile, Path]]]:
    links_path = source_dir / LINKS_FILENAME
    urls_path = source_dir / URLS_FILENAME
    for req in (links_path, urls_path):
        if req.is_symlink() or not req.is_file():
            raise FileNotFoundError(
                f"required export file missing or not a regular file: {req}"
            )

    links_hasher = hashlib.sha256()
    urls_hasher = hashlib.sha256()
    links_bytes = 0
    urls_bytes = 0
    record_count = 0
    prev_url: str | None = None

    with links_path.open("rb") as lf, urls_path.open("rb") as uf:
        for line_no, raw_line in enumerate(
            iter(lambda: lf.readline(MAX_LINK_BYTES + 1), b""), 1
        ):
            if len(raw_line) > MAX_LINK_BYTES:
                raise ValueError(f"{links_path}:{line_no}: link exceeds size limit")
            if not raw_line.endswith(b"\n"):
                raise ValueError(
                    f"{links_path}:{line_no}: line missing trailing newline"
                )
            links_hasher.update(raw_line)
            links_bytes += len(raw_line)
            try:
                row = orjson.loads(raw_line)
            except orjson.JSONDecodeError as exc:
                raise ValueError(
                    f"{links_path}:{line_no}: invalid JSON: {exc}"
                ) from exc
            url = _validate_link_record(row, line_no=line_no, prev_url=prev_url)
            prev_url = url

            expected_url_line = _escape_url_line(url)
            actual_url_line = uf.readline(len(expected_url_line) + 1)
            if actual_url_line != expected_url_line:
                raise ValueError(
                    f"{urls_path}:{line_no}: URL list does not match {LINKS_FILENAME}"
                )
            urls_hasher.update(actual_url_line)
            urls_bytes += len(actual_url_line)
            record_count += 1

        if uf.read(1):
            raise ValueError(
                f"{urls_path}: has extra trailing lines beyond {LINKS_FILENAME}"
            )

    entries: list[tuple[BackupFile, Path]] = [
        (BackupFile(LINKS_FILENAME, links_bytes, links_hasher.hexdigest()), links_path),
        (BackupFile(URLS_FILENAME, urls_bytes, urls_hasher.hexdigest()), urls_path),
    ]

    page_count = 0
    if include_pages:
        pages_dir = source_dir / "pages"
        if not pages_dir.is_dir() or pages_dir.is_symlink():
            raise FileNotFoundError(f"pages directory not found: {pages_dir}")
        page_files = sorted(pages_dir.glob("page-*.json"))
        if not page_files:
            raise FileNotFoundError(f"no page-*.json checkpoints found in {pages_dir}")
        for page_path in page_files:
            relpath = f"pages/{page_path.name}"
            _validate_member_path(relpath, allow_pages=True)
            if page_path.is_symlink() or not page_path.is_file():
                raise ValueError(f"checkpoint must be a regular file: {page_path}")
            if page_path.stat().st_size > MAX_PAGE_BYTES:
                raise ValueError(f"{relpath}: page exceeds size limit")
            raw = page_path.read_bytes()
            _validate_page_payload(relpath, raw)
            sha = hashlib.sha256(raw).hexdigest()
            entries.append((BackupFile(relpath, len(raw), sha), page_path))
            page_count += 1

        overlaps_path = pages_dir / "overlaps.json"
        if overlaps_path.exists():
            if overlaps_path.is_symlink() or not overlaps_path.is_file():
                raise ValueError(
                    f"overlaps checkpoint must be a regular file: {overlaps_path}"
                )
            if overlaps_path.stat().st_size > MAX_PAGE_BYTES:
                raise ValueError(f"{overlaps_path}: file exceeds size limit")
            raw = overlaps_path.read_bytes()
            _validate_page_payload(OVERLAPS_RELPATH, raw)
            sha = hashlib.sha256(raw).hexdigest()
            entries.append((BackupFile(OVERLAPS_RELPATH, len(raw), sha), overlaps_path))

    return record_count, page_count, entries


def create_backup(
    source_dir: Path = Path("data"),
    output: Path | None = None,
    *,
    fmt: str | None = None,
    level: int = 3,
    include_pages: bool = False,
    prefer_cli_zstd: bool = False,
) -> BackupSummary:
    """Create an atomically written, SHA-256 verified compressed snapshot backup."""
    resolved_fmt = _resolve_create_format(output, fmt)
    record_count, page_count, entries = _preflight_source(
        source_dir, include_pages=include_pages
    )
    created_at = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    if output is None:
        stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S.%fZ")
        ext = "tar.zst" if resolved_fmt == "zst" else "tar.gz"
        output = source_dir / "backups" / f"semble-backup-{stamp}-{record_count}.{ext}"

    if output.is_dir():
        raise ValueError(f"output path must be a file, not a directory: {output}")
    resolved_output = output.resolve()
    source_paths = {src_path.resolve() for _, src_path in entries}
    source_paths.add((source_dir / LINKS_FILENAME).resolve())
    source_paths.add((source_dir / URLS_FILENAME).resolve())
    checkpoint = resolved_output.parent == (source_dir / "pages").resolve() and (
        _PAGE_RELPATH_RE.fullmatch(f"pages/{resolved_output.name}")
        or resolved_output.name == "overlaps.json"
    )
    if (
        resolved_output in source_paths
        or resolved_output == source_dir.resolve()
        or checkpoint
    ):
        raise ValueError(f"output path must not overwrite source data: {output}")

    total_bytes = sum(bf.size for bf, _ in entries)
    dataset_sha256 = entries[0][0].sha256
    manifest = {
        "format": BACKUP_FORMAT,
        "version": BACKUP_VERSION,
        "created_at": created_at,
        "compression": _compression_label(resolved_fmt),
        "record_count": record_count,
        "includes_pages": include_pages,
        "page_count": page_count,
        "total_bytes": total_bytes,
        "dataset_sha256": dataset_sha256,
        "files": [bf.to_dict() for bf, _ in entries],
    }
    manifest_bytes = orjson.dumps(manifest, option=orjson.OPT_INDENT_2) + b"\n"

    _validate_manifest(
        manifest_bytes, max_uncompressed_bytes=DEFAULT_MAX_UNCOMPRESSED_BYTES
    )
    with temporary_path(output) as pending:
        with pending.open("wb") as raw_out:
            with _open_compressed_tar_writer(
                raw_out,
                fmt=resolved_fmt,
                level=level,
                prefer_cli_zstd=prefer_cli_zstd,
            ) as comp_out:
                with tarfile.open(
                    fileobj=comp_out,
                    mode="w|",
                    format=tarfile.USTAR_FORMAT,
                    bufsize=CHUNK_SIZE,
                ) as tar:
                    tar.addfile(
                        _make_tar_info(MANIFEST_NAME, len(manifest_bytes)),
                        io.BytesIO(manifest_bytes),
                    )
                    for bf, src_path in entries:
                        with src_path.open("rb") as src:
                            reader = DigestReader(src)
                            tar.addfile(_make_tar_info(bf.path, bf.size), reader)
                            # Guard against TOCTOU mutation while archiving.
                            extra = src.read(1)
                            if (
                                extra
                                or reader.bytes_read != bf.size
                                or reader.hexdigest != bf.sha256
                            ):
                                raise RuntimeError(
                                    f"source file changed during backup: {src_path}"
                                )
            raw_out.flush()
            os.fsync(raw_out.fileno())
        archive_bytes = pending.stat().st_size
        os.replace(pending, output)

    return BackupSummary(
        archive=output,
        compression=_compression_label(resolved_fmt),
        created_at=created_at,
        record_count=record_count,
        includes_pages=include_pages,
        page_count=page_count,
        total_bytes=total_bytes,
        archive_bytes=archive_bytes,
        dataset_sha256=dataset_sha256,
        files=tuple(bf for bf, _ in entries),
    )


def _tar_header(stream: BinaryIO):
    """Read one standard header. Extended headers and links have no role in this format."""
    raw = stream.read(tarfile.BLOCKSIZE)
    if len(raw) != tarfile.BLOCKSIZE:
        raise ValueError("truncated tar header or missing end marker")
    if not any(raw):
        return None
    member = tarfile.TarInfo.frombuf(raw, "utf-8", "strict")
    if member.type not in (tarfile.REGTYPE, tarfile.AREGTYPE) or member.size < 0:
        raise ValueError(f"non-regular archive member: {member.name!r}")
    return member


def _blocks(stream, size):
    """Read only one member's declared bytes, then consume its alignment padding."""
    pad = -size % tarfile.BLOCKSIZE
    while size:
        block = stream.read(min(size, CHUNK_SIZE))
        if not block:
            raise ValueError("truncated archive member")
        size -= len(block)
        yield block
    if stream.read(pad) != bytes(pad):
        raise ValueError("corrupt tar alignment padding")


def _read_manifest(stream, archive, fmt, limit):
    first = _tar_header(stream)
    if first is None or first.name != MANIFEST_NAME:
        raise ValueError(f"{archive}: first archive member must be {MANIFEST_NAME}")
    if first.size > MAX_MANIFEST_BYTES:
        raise ValueError(f"{archive}: {MANIFEST_NAME} exceeds size limit")
    manifest = _validate_manifest(
        b"".join(_blocks(stream, first.size)), max_uncompressed_bytes=limit
    )
    if manifest["compression"] != _compression_label(fmt):
        raise ValueError(f"{archive}: manifest compression does not match archive")
    return BackupSummary(
        archive=archive,
        archive_bytes=archive.stat().st_size,
        compression=manifest["compression"],
        created_at=manifest["created_at"],
        record_count=manifest["record_count"],
        includes_pages=manifest["includes_pages"],
        page_count=manifest["page_count"],
        total_bytes=manifest["total_bytes"],
        dataset_sha256=manifest["dataset_sha256"],
        files=tuple(
            BackupFile(e["path"], e["size"], e["sha256"]) for e in manifest["files"]
        ),
    )


@contextmanager
def _open_backup(archive, limit, prefer_cli):
    try:
        with _open_decompressed_tar_stream(archive, prefer_cli_zstd=prefer_cli) as (
            fmt,
            stream,
        ):
            yield stream, _read_manifest(stream, archive, fmt, limit)
    except (tarfile.TarError, gzip.BadGzipFile, zlib.error, EOFError) as exc:
        raise ValueError(f"{archive}: corrupt or truncated archive: {exc}") from exc


def inspect_backup(
    archive: Path,
    *,
    max_uncompressed_bytes: int = DEFAULT_MAX_UNCOMPRESSED_BYTES,
    prefer_cli_zstd: bool = False,
) -> BackupSummary:
    """Read the leading manifest only. Use verify_backup to check payloads."""
    with _open_backup(archive, max_uncompressed_bytes, prefer_cli_zstd) as (_, info):
        return info


def _consume_member(stream, spec, record_count, target):
    """Validate one member in bounded memory, optionally copying it into staging."""
    hasher = hashlib.sha256()

    def chunks(writer):
        for chunk in _blocks(stream, spec.size):
            hasher.update(chunk)
            if writer:
                writer.write(chunk)
            yield chunk

    url_hash = None
    with target.open("wb") if target else nullcontext() as writer:
        if spec.path == LINKS_FILENAME:
            url_hash = hashlib.sha256()
            partial = b""
            previous = None
            n = 0
            for chunk in chunks(writer):
                lines = (partial + chunk).split(b"\n")
                partial = lines.pop()
                if len(partial) >= MAX_LINK_BYTES:
                    raise ValueError(f"{spec.path}: link exceeds size limit")
                for line in lines:
                    n += 1
                    if len(line) >= MAX_LINK_BYTES:
                        raise ValueError(f"{spec.path}:{n}: link exceeds size limit")
                    try:
                        row = orjson.loads(line)
                    except orjson.JSONDecodeError as exc:
                        raise ValueError(
                            f"{spec.path}:{n}: invalid JSON: {exc}"
                        ) from exc
                    previous = _validate_link_record(row, line_no=n, prev_url=previous)
                    url_hash.update(_escape_url_line(previous))
            if partial or n != record_count:
                raise ValueError(
                    f"{spec.path}: incomplete line or incorrect record count"
                )
        elif spec.path.startswith("pages/"):
            _validate_page_payload(spec.path, b"".join(chunks(writer)))
        else:
            for _ in chunks(writer):
                pass
    if hasher.hexdigest() != spec.sha256:
        raise ValueError(f"SHA-256 mismatch for {spec.path}")
    if url_hash is not None:
        return url_hash.hexdigest()


def _stream_verify_or_extract(
    archive: Path,
    *,
    stage_dir: Path | None,
    skip_pages: bool = False,
    max_uncompressed_bytes: int = DEFAULT_MAX_UNCOMPRESSED_BYTES,
    prefer_cli_zstd: bool = False,
) -> BackupSummary:
    with _open_backup(archive, max_uncompressed_bytes, prefer_cli_zstd) as (
        stream,
        info,
    ):
        expected = {f.path: f for f in info.files}
        seen = {MANIFEST_NAME}
        urls_hash = None
        while (member := _tar_header(stream)) is not None:
            if member.name in seen:
                raise ValueError(f"duplicate archive member {member.name!r}")
            name = _validate_member_path(member.name, allow_pages=info.includes_pages)
            spec = expected.get(name)
            if not spec or spec.size != member.size:
                raise ValueError(f"{archive}: unexpected member or size for {name}")
            seen.add(name)
            target = None
            if stage_dir and not (skip_pages and name.startswith("pages/")):
                target = stage_dir / name
                target.parent.mkdir(parents=True, exist_ok=True)
            derived = _consume_member(stream, spec, info.record_count, target)
            if name == LINKS_FILENAME:
                urls_hash = derived
        if missing := expected.keys() - seen:
            raise ValueError(
                f"{archive}: missing archive members {sorted(missing)[:5]}"
            )
        if urls_hash != expected[URLS_FILENAME].sha256:
            raise ValueError(
                f"{URLS_FILENAME} does not match records in {LINKS_FILENAME}"
            )

        # TAR ends with two zero blocks. The first is consumed by _tar_header.
        # Always drain to EOF so both gzip and Zstandard check their trailers.
        tail = stream.read(MAX_TRAILING_PADDING_BYTES + 1)
        if (
            not tarfile.BLOCKSIZE <= len(tail) <= MAX_TRAILING_PADDING_BYTES
            or len(tail) % tarfile.BLOCKSIZE
            or any(tail)
        ):
            raise ValueError(f"{archive}: invalid tar end marker or trailing data")
        return info


def verify_backup(
    archive: Path,
    *,
    max_uncompressed_bytes: int = DEFAULT_MAX_UNCOMPRESSED_BYTES,
    prefer_cli_zstd: bool = False,
) -> BackupSummary:
    """Verify archive structure, hashes, record schema, URL parity, and stream trailer offline."""
    return _stream_verify_or_extract(
        archive,
        stage_dir=None,
        max_uncompressed_bytes=max_uncompressed_bytes,
        prefer_cli_zstd=prefer_cli_zstd,
    )


def restore_backup(
    archive: Path,
    dest_dir: Path,
    *,
    force: bool = False,
    skip_pages: bool = False,
    max_uncompressed_bytes: int = DEFAULT_MAX_UNCOMPRESSED_BYTES,
    prefer_cli_zstd: bool = False,
) -> BackupSummary:
    """Verify and stage a backup before replacing files in ``dest_dir``.

    Refuses to overwrite existing export files unless ``force=True``. If
    verification fails at any point, ``dest_dir`` is left untouched.
    """
    info = inspect_backup(
        archive,
        max_uncompressed_bytes=max_uncompressed_bytes,
        prefer_cli_zstd=prefer_cli_zstd,
    )
    will_restore_pages = info.includes_pages and not skip_pages

    if will_restore_pages and (dest_dir / "pages").is_dir():
        # --force covers our checkpoints. Never remove unrelated files in pages/.
        for child in (dest_dir / "pages").iterdir():
            if (
                child.is_symlink()
                or not child.is_file()
                or not (
                    _PAGE_RELPATH_RE.fullmatch(f"pages/{child.name}")
                    or child.name == "overlaps.json"
                )
            ):
                raise ValueError(f"unrelated item in checkpoint directory: {child}")
    if not force:
        existing = [
            p
            for p in (dest_dir / LINKS_FILENAME, dest_dir / URLS_FILENAME)
            if p.exists() or p.is_symlink()
        ]
        if will_restore_pages:
            pages_dest = dest_dir / "pages"
            if pages_dest.is_symlink() or (
                pages_dest.exists() and any(pages_dest.iterdir())
            ):
                existing.append(pages_dest)
        if existing:
            joined = ", ".join(str(p) for p in existing)
            raise FileExistsError(
                f"destination already contains {joined}; pass --force to overwrite"
            )

    dest_dir.mkdir(parents=True, exist_ok=True)
    stage_dir = Path(
        tempfile.mkdtemp(dir=dest_dir, prefix=".semble-restore-", suffix=".tmp")
    )
    try:
        summary = _stream_verify_or_extract(
            archive,
            stage_dir=stage_dir,
            skip_pages=skip_pages,
            max_uncompressed_bytes=max_uncompressed_bytes,
            prefer_cli_zstd=prefer_cli_zstd,
        )

        names = [URLS_FILENAME, LINKS_FILENAME]
        if will_restore_pages:
            names.append("pages")
        publish_files(*((stage_dir / name, dest_dir / name) for name in names))
        return summary
    finally:
        shutil.rmtree(stage_dir, ignore_errors=True)


def _print_summary(summary: BackupSummary, *, action: str) -> None:
    ratio = (
        (summary.archive_bytes / summary.total_bytes * 100.0)
        if summary.total_bytes
        else 0.0
    )
    print(f"{action}: {summary.archive}")
    print(f"  records:     {summary.record_count:,}")
    print(f"  compression: {summary.compression}")
    print(
        f"  size:        {summary.archive_bytes:,} B "
        f"({ratio:.1f}% of {summary.total_bytes:,} B across {len(summary.files)} file(s))"
    )
    print(
        f"  pages:       {summary.page_count:,}"
        if summary.includes_pages
        else "  pages:       not included"
    )
    print(f"  created_at:  {summary.created_at}")
    print(f"  dataset_sha: {summary.dataset_sha256}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="backup",
        description="Create, inspect, verify, and restore portable Semble export backups offline.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_create = sub.add_parser(
        "create",
        help="Create a verified compressed backup archive from an export directory.",
    )
    p_create.add_argument(
        "--source",
        type=Path,
        default=Path("data"),
        help="Export directory containing semble-links.jsonl and semble-urls.txt (default: data)",
    )
    p_create.add_argument(
        "-o",
        "--output",
        type=Path,
        default=None,
        help="Destination archive (.tar.zst or .tar.gz). Defaults to <source>/backups/semble-backup-<ts>-<count>.tar.<ext>",
    )
    p_create.add_argument(
        "--format",
        choices=("zst", "gz"),
        default=None,
        help="Compression format (default: inferred from -o suffix, else zst)",
    )
    p_create.add_argument(
        "--level",
        type=int,
        default=3,
        help="Compression level (zst: 1..19, gz: 1..9; default: 3)",
    )
    p_create.add_argument(
        "--include-pages",
        action="store_true",
        help="Also archive raw checkpoint files from <source>/pages/",
    )
    p_create.add_argument(
        "--json",
        action="store_true",
        help="Print backup summary as JSON",
    )

    for name, description in (
        ("inspect", "Read only the leading metadata."),
        ("verify", "Check archive integrity, hashes, URL schema and counts."),
        ("restore", "Verify and restore to a directory."),
    ):
        command = sub.add_parser(name, help=description)
        command.add_argument("archive", type=Path, help="Backup archive path")
        command.add_argument("--json", action="store_true", help="Print result as JSON")
        if name == "restore":
            command.add_argument(
                "-o",
                "--output-dir",
                type=Path,
                required=True,
                help="Directory to restore into",
            )
            command.add_argument(
                "--force", action="store_true", help="Replace existing export files"
            )
            command.add_argument(
                "--skip-pages",
                action="store_true",
                help="Restore only the JSONL and URL list",
            )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if args.command == "create":
            action = "Created backup"
            summary = create_backup(
                args.source,
                args.output,
                fmt=args.format,
                level=args.level,
                include_pages=args.include_pages,
            )
        elif args.command == "inspect":
            action = "Backup metadata"
            summary = inspect_backup(args.archive)
        elif args.command == "verify":
            action = "Verified backup"
            summary = verify_backup(args.archive)
        else:
            action = f"Restored backup to {args.output_dir}"
            summary = restore_backup(
                args.archive,
                args.output_dir,
                force=args.force,
                skip_pages=args.skip_pages,
            )
        if args.json:
            print(orjson.dumps(summary.to_dict(), option=orjson.OPT_INDENT_2).decode())
        else:
            _print_summary(summary, action=action)
        return 0
    except (ValueError, OSError, RuntimeError, tarfile.TarError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
