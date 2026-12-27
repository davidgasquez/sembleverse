"""Deployment must stop before an incomplete or unfiltered directory is uploaded."""

import runpy
from pathlib import Path
from zipfile import ZipFile

import pytest

from sembleverse import storage

ROOT = Path(__file__).resolve().parents[1]
check = runpy.run_path(ROOT / ".github/scripts/check_pages.py")["check"]


@pytest.fixture
def release(tmp_path):
    pages = tmp_path / "pages"
    pages.mkdir()
    viewer = pages / "index.html"
    viewer.write_text("<title>Sembleverse</title>")
    archive = pages / "sembleverse.zip"
    with ZipFile(archive, "w") as z:
        z.write(viewer, viewer.name)
        z.write(ROOT / "LICENSE", "LICENSE")
    storage.write_json(
        pages / "snapshot.json",
        {
            "records": 96_000,
            "withheld": 100,
            "html_sha256": storage.checksum(viewer),
            "zip_sha256": storage.checksum(archive),
        },
    )
    tests = tmp_path / "tests.xml"
    tests.write_text(
        "<testsuite>"
        + "".join(
            f'<testcase name="test_real_snapshot[{name}]"/>'
            for name in ("chromium", "firefox", "webkit")
        )
        + "</testsuite>"
    )
    return pages, tests


def test_pages_checks_the_exact_files_and_rejects_private_extras(release):
    pages, tests = release
    report, hashes, passed = check(pages, tests)
    assert passed == 3 and hashes["html"] == report["html_sha256"]
    assert hashes["snapshot"] == storage.checksum(pages / "snapshot.json")
    (pages / "backup.tar.zst").touch()
    with pytest.raises(ValueError, match="Unexpected files"):
        check(pages, tests)


@pytest.mark.parametrize(
    "change", ["truncated", "tampered", "different", "skipped", "missing"]
)
def test_failed_checks_block_upload(release, change):
    pages, tests = release
    manifest = pages / "snapshot.json"
    report = storage.cached_object(manifest)
    if change == "truncated":
        report["records"] = 90_000
    elif change == "tampered":
        (pages / "index.html").write_text("corrupt")
    elif change == "different":
        (pages / "index.html").write_text("other build")
        report["html_sha256"] = storage.checksum(pages / "index.html")
    elif change == "skipped":
        tests.write_text(tests.read_text().replace("/>", "><skipped/></testcase>", 1))
    else:
        tests.write_text(tests.read_text().replace("firefox", "other"))
    storage.write_json(manifest, report)
    with pytest.raises(ValueError):
        check(pages, tests)
