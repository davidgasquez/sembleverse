import gzip
import hashlib
import io
import json
import shutil
import tarfile
from pathlib import Path

import pytest

from sembleverse import backup


def _sample_records():
    return [
        {
            "url": "https://a.example/one",
            "title": "First",
            "description": "Alpha",
            "site_name": "A",
            "type": "article",
            "library_count": 2,
            "connection_count": 1,
        },
        {
            "url": "https://b.example/two\nline",
            "title": "Second 🗺️",
            "description": "",
            "site_name": "",
            "type": "link",
            "library_count": 0,
            "connection_count": 0,
        },
    ]


def _write_export_dir(directory: Path, *, with_pages: bool = False) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    records = _sample_records()
    (directory / "semble-links.jsonl").write_text(
        "".join(
            json.dumps(r, ensure_ascii=False, separators=(",", ":")) + "\n"
            for r in records
        ),
        encoding="utf-8",
    )
    (directory / "semble-urls.txt").write_text(
        "".join(
            r["url"].replace("\r", "%0D").replace("\n", "%0A") + "\n" for r in records
        ),
        encoding="utf-8",
    )
    if with_pages:
        pages = directory / "pages"
        pages.mkdir(exist_ok=True)
        page_payload = {
            "results": [
                {
                    "cardType": "URL",
                    "url": r["url"],
                    "metadata": {"title": r["title"], "description": r["description"]},
                    "urlLibraryCount": r["library_count"],
                    "urlConnectionCount": r["connection_count"],
                }
                for r in records
            ],
            "pagination": {"currentPage": 1, "totalCount": 2, "hasMore": False},
        }
        (pages / "page-00001.json").write_text(
            json.dumps(page_payload), encoding="utf-8"
        )
        (pages / "overlaps.json").write_text("{}", encoding="utf-8")
    return directory


def _make_raw_tar_gz(path: Path, members: list[tuple[tarfile.TarInfo, bytes | None]]):
    with path.open("wb") as raw:
        with gzip.GzipFile(fileobj=raw, mode="wb", mtime=0) as gz:
            with tarfile.open(fileobj=gz, mode="w|") as tar:
                for info, data in members:
                    if data is None:
                        tar.addfile(info)
                    else:
                        info.size = len(data)
                        tar.addfile(info, io.BytesIO(data))


@pytest.mark.parametrize(
    "suffix,expected_comp", [(".tar.zst", "zstd"), (".tar.gz", "gzip")]
)
def test_create_inspect_verify_restore_roundtrip(tmp_path, suffix, expected_comp):
    src = _write_export_dir(tmp_path / "src", with_pages=True)
    archive = tmp_path / f"snapshot{suffix}"

    created = backup.create_backup(src, archive, include_pages=True)
    assert created.compression == expected_comp
    assert created.record_count == 2
    assert created.includes_pages is True
    assert created.page_count == 1
    assert archive.is_file()

    inspected = backup.inspect_backup(archive)
    assert inspected.dataset_sha256 == created.dataset_sha256
    assert inspected.record_count == 2

    verified = backup.verify_backup(archive)
    assert verified.dataset_sha256 == created.dataset_sha256

    dest = tmp_path / "restored"
    backup.restore_backup(archive, dest)
    assert (dest / "semble-links.jsonl").read_bytes() == (
        src / "semble-links.jsonl"
    ).read_bytes()
    assert (dest / "semble-urls.txt").read_bytes() == (
        src / "semble-urls.txt"
    ).read_bytes()
    assert (dest / "pages" / "page-00001.json").read_bytes() == (
        src / "pages" / "page-00001.json"
    ).read_bytes()

    # Refuses to overwrite existing destination unless --force is passed.
    with pytest.raises(FileExistsError):
        backup.restore_backup(archive, dest)

    # --force succeeds and replaces cleanly.
    backup.restore_backup(archive, dest, force=True)

    # --skip-pages restores only core export files.
    dest_no_pages = tmp_path / "restored_core"
    backup.restore_backup(archive, dest_no_pages, skip_pages=True)
    assert (dest_no_pages / "semble-links.jsonl").is_file()
    assert not (dest_no_pages / "pages").exists()


def test_default_output_path_and_cli(tmp_path):
    src = _write_export_dir(tmp_path / "data")
    assert backup.main(["create", "--source", str(src), "--json"]) == 0
    archives = list((src / "backups").glob("semble-backup-*.tar.zst"))
    assert len(archives) == 1
    assert backup.main(["inspect", str(archives[0])]) == 0
    assert backup.main(["verify", str(archives[0])]) == 0
    dest = tmp_path / "restored"
    assert backup.main(["restore", str(archives[0]), "-o", str(dest)]) == 0
    assert (dest / "semble-links.jsonl").is_file()


@pytest.mark.skipif(not shutil.which("zstd"), reason="optional system zstd unavailable")
def test_cli_zstd_fallback_roundtrip(tmp_path):
    src = _write_export_dir(tmp_path / "src")
    archive = tmp_path / "cli.tar.zst"
    created = backup.create_backup(src, archive, prefer_cli_zstd=True)
    verified = backup.verify_backup(archive, prefer_cli_zstd=True)
    assert verified.dataset_sha256 == created.dataset_sha256


def test_create_rejects_mismatched_urls_and_unsorted_links(tmp_path):
    src = _write_export_dir(tmp_path / "src")
    (src / "semble-urls.txt").write_text("https://wrong.example/\n", encoding="utf-8")
    with pytest.raises(ValueError, match="does not match"):
        backup.create_backup(src, tmp_path / "bad.tar.gz")

    src2 = _write_export_dir(tmp_path / "src2")
    lines = (src2 / "semble-links.jsonl").read_text(encoding="utf-8").splitlines(True)
    url_lines = (src2 / "semble-urls.txt").read_text(encoding="utf-8").splitlines(True)
    (src2 / "semble-links.jsonl").write_text("".join(reversed(lines)), encoding="utf-8")
    (src2 / "semble-urls.txt").write_text(
        "".join(reversed(url_lines)), encoding="utf-8"
    )
    with pytest.raises(ValueError, match="strictly sorted"):
        backup.create_backup(src2, tmp_path / "bad2.tar.gz")


def test_create_refuses_to_overwrite_source_files(tmp_path):
    src = _write_export_dir(tmp_path / "src", with_pages=True)
    orig_links = (src / "semble-links.jsonl").read_bytes()
    orig_urls = (src / "semble-urls.txt").read_bytes()
    orig_page = (src / "pages" / "page-00001.json").read_bytes()

    with pytest.raises(ValueError, match="overwrite source"):
        backup.create_backup(src, src / "semble-links.jsonl", fmt="zst")
    with pytest.raises(ValueError, match="overwrite source"):
        backup.create_backup(src, src / "semble-urls.txt", fmt="gz")
    with pytest.raises(ValueError, match="overwrite source"):
        backup.create_backup(
            src, src / "pages" / "page-00001.json", fmt="zst", include_pages=True
        )
    assert (src / "semble-links.jsonl").read_bytes() == orig_links
    assert (src / "semble-urls.txt").read_bytes() == orig_urls
    assert (src / "pages" / "page-00001.json").read_bytes() == orig_page


def test_rejects_path_traversal_symlink_duplicate_and_extra_members(tmp_path):
    src = _write_export_dir(tmp_path / "src")
    links_bytes = (src / "semble-links.jsonl").read_bytes()
    urls_bytes = (src / "semble-urls.txt").read_bytes()
    links_sha = hashlib.sha256(links_bytes).hexdigest()
    urls_sha = hashlib.sha256(urls_bytes).hexdigest()

    def manifest_bytes(files_list=None, total=None):
        files = files_list or [
            {
                "path": "semble-links.jsonl",
                "size": len(links_bytes),
                "sha256": links_sha,
            },
            {"path": "semble-urls.txt", "size": len(urls_bytes), "sha256": urls_sha},
        ]
        obj = {
            "format": backup.BACKUP_FORMAT,
            "version": backup.BACKUP_VERSION,
            "created_at": "2026-12-27T00:00:00Z",
            "compression": "gzip",
            "record_count": 2,
            "includes_pages": False,
            "page_count": 0,
            "total_bytes": sum(f["size"] for f in files) if total is None else total,
            "dataset_sha256": links_sha,
            "files": files,
        }
        return json.dumps(obj).encode("utf-8")

    # 1. Path traversal member
    bad_trav = tmp_path / "trav.tar.gz"
    _make_raw_tar_gz(
        bad_trav,
        [
            (tarfile.TarInfo(backup.MANIFEST_NAME), manifest_bytes()),
            (tarfile.TarInfo("semble-links.jsonl"), links_bytes),
            (tarfile.TarInfo("semble-urls.txt"), urls_bytes),
            (tarfile.TarInfo("../evil.txt"), b"pwned"),
        ],
    )
    with pytest.raises(ValueError, match="unsafe member path"):
        backup.verify_backup(bad_trav)

    # 2. Symlink member
    bad_sym = tmp_path / "sym.tar.gz"
    sym = tarfile.TarInfo("pages/page-00001.json")
    sym.type = tarfile.SYMTYPE
    sym.linkname = "/etc/passwd"
    _make_raw_tar_gz(
        bad_sym,
        [
            (tarfile.TarInfo(backup.MANIFEST_NAME), manifest_bytes()),
            (tarfile.TarInfo("semble-links.jsonl"), links_bytes),
            (tarfile.TarInfo("semble-urls.txt"), urls_bytes),
            (sym, None),
        ],
    )
    with pytest.raises(ValueError, match="non-regular archive member"):
        backup.verify_backup(bad_sym)

    # 3. Duplicate member spoofing
    bad_dup = tmp_path / "dup.tar.gz"
    _make_raw_tar_gz(
        bad_dup,
        [
            (tarfile.TarInfo(backup.MANIFEST_NAME), manifest_bytes()),
            (tarfile.TarInfo("semble-links.jsonl"), links_bytes),
            (tarfile.TarInfo("semble-urls.txt"), urls_bytes),
            (tarfile.TarInfo("semble-urls.txt"), b"spoofed\n"),
        ],
    )
    with pytest.raises(ValueError, match="duplicate archive member"):
        backup.verify_backup(bad_dup)

    # 4. Size-limit / decompression-bomb safeguard
    good = tmp_path / "good.tar.gz"
    backup.create_backup(src, good)
    with pytest.raises(ValueError, match="exceeds limit"):
        backup.verify_backup(good, max_uncompressed_bytes=10)


def test_corrupt_archive_preserves_existing_destination_on_restore(tmp_path):
    src = _write_export_dir(tmp_path / "src")
    archive = tmp_path / "good.tar.zst"
    backup.create_backup(src, archive)

    # Truncate archive so verification fails midway/at EOF.
    raw = archive.read_bytes()
    truncated = tmp_path / "truncated.tar.zst"
    truncated.write_bytes(raw[:-20])

    dest = tmp_path / "dest"
    dest.mkdir()
    sentinel_links = dest / "semble-links.jsonl"
    sentinel_urls = dest / "semble-urls.txt"
    sentinel_links.write_text("KEEP-ME\n", encoding="utf-8")
    sentinel_urls.write_text("KEEP-URLS\n", encoding="utf-8")

    with pytest.raises(ValueError):
        backup.restore_backup(truncated, dest, force=True)

    # Existing destination must remain completely untouched and no staging dirs left behind.
    assert sentinel_links.read_text(encoding="utf-8") == "KEEP-ME\n"
    assert sentinel_urls.read_text(encoding="utf-8") == "KEEP-URLS\n"
    assert not list(dest.glob(".semble-restore-*"))


@pytest.mark.parametrize("fail_at", ["semble-links.jsonl", "pages"])
def test_restore_rolls_back_after_promotion_failure(tmp_path, monkeypatch, fail_at):
    from sembleverse import storage

    src = _write_export_dir(tmp_path / "source", with_pages=True)
    dest = _write_export_dir(tmp_path / "dest", with_pages=True)
    archive = tmp_path / "whole.tar.zst"
    backup.create_backup(src, archive, include_pages=True)
    old = {
        "semble-urls.txt": b"old urls",
        "semble-links.jsonl": b"old links",
        "pages/page-00001.json": b"old page",
    }
    for name, value in old.items():
        (dest / name).write_bytes(value)

    replace = storage.os.replace

    def replace_one(source, target):
        if target == dest / fail_at and source.parent.name.startswith(
            ".semble-restore-"
        ):
            raise OSError("promotion failed")
        replace(source, target)

    monkeypatch.setattr(storage.os, "replace", replace_one)
    with pytest.raises(OSError, match="promotion failed"):
        backup.restore_backup(archive, dest, force=True)
    for name, value in old.items():
        assert (dest / name).read_bytes() == value
    assert not list(dest.glob(".*"))


def test_force_keeps_unrelated_files_inside_pages(tmp_path):
    src = _write_export_dir(tmp_path / "source", with_pages=True)
    dest = _write_export_dir(tmp_path / "dest", with_pages=True)
    archive = tmp_path / "whole.tar.zst"
    backup.create_backup(src, archive, include_pages=True)
    unrelated = dest / "pages" / "notes.md"
    unrelated.write_text("unrelated")
    with pytest.raises(ValueError, match="unrelated"):
        backup.restore_backup(archive, dest, force=True)
    assert unrelated.read_text() == "unrelated"
    backup.restore_backup(archive, dest, force=True, skip_pages=True)
    assert unrelated.read_text() == "unrelated"


def test_rejects_trailing_data_or_missing_tar_end_marker(tmp_path):
    src = _write_export_dir(tmp_path / "input")
    archive = tmp_path / "snap.tar.gz"
    backup.create_backup(src, archive)
    raw = gzip.decompress(archive.read_bytes())
    # Preserve the compression checksum and corrupt only the TAR padding.
    for bad in (raw[:-1] + b"x", raw.rstrip(b"\x00"), raw + b"second payload"):
        archive.write_bytes(gzip.compress(bad))
        with pytest.raises(ValueError):
            backup.verify_backup(archive)
