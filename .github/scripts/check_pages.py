"""Only admit a complete, browser-tested public bundle to Pages."""

import hashlib
import json
import os
from pathlib import Path
from xml.etree import ElementTree
from zipfile import ZipFile

PUBLIC_FILES = {
    "html": "index.html",
    "zip": "sembleverse.zip",
    "snapshot": "snapshot.json",
}
ENGINES = ("chromium", "firefox", "webkit")


def check(directory, results):
    files = set(directory.iterdir())
    if files != {directory / name for name in PUBLIC_FILES.values()} or any(
        item.is_symlink() or not item.is_file() for item in files
    ):
        raise ValueError("Unexpected files in the Pages directory")
    report = json.loads((directory / "snapshot.json").read_bytes())
    # A truncated index can still match an erroneous total reported by the API.
    if report["records"] - report["withheld"] < 90_000:
        raise ValueError(
            "Fewer than 90,000 public addresses. Check the export and filter."
        )

    digests = {}
    for key, name in PUBLIC_FILES.items():
        with (directory / name).open("rb") as stream:
            digests[key] = hashlib.file_digest(stream, "sha256").hexdigest()
        if key != "snapshot" and digests[key] != report[f"{key}_sha256"]:
            raise ValueError(f"Incorrect checksum for {name}")

    with ZipFile(directory / "sembleverse.zip") as archive:
        if sorted(archive.namelist()) != ["LICENSE", "index.html"]:
            raise ValueError("Unexpected ZIP contents")
        if archive.read("index.html") != (directory / "index.html").read_bytes():
            raise ValueError("Offline viewer differs from the website")
        if archive.read("LICENSE") != Path("LICENSE").read_bytes():
            raise ValueError("Incorrect license in ZIP")

    cases = ElementTree.parse(results).findall(".//testcase")
    names = {case.get("name") for case in cases}
    if not all(f"test_real_snapshot[{engine}]" in names for engine in ENGINES) or any(
        node.tag in {"skipped", "failure", "error"} for case in cases for node in case
    ):
        raise ValueError("Expected the complete snapshot to pass in all three engines")
    return report, digests, len(cases)


if __name__ == "__main__":
    report, digests, passed = check(Path(".local/pages"), Path(".local/check.xml"))
    with open(os.environ["GITHUB_OUTPUT"], "a") as out:
        for key, digest in digests.items():
            print(f"{key}={digest}", file=out)
    summary = (
        f"**{report['records']:,} records** · {report['withheld']:,} addresses withheld · "
        f"{report['edited_urls']:,} cleaned · {passed} browser checks passed"
    )
    print(summary)
    with open(os.environ["GITHUB_STEP_SUMMARY"], "a") as out:
        print(summary, file=out)
        print(f"\nBuilt at {report['built_at']}", file=out)
        for key, digest in digests.items():
            print(f"\n{PUBLIC_FILES[key]} SHA-256 `{digest}`", file=out)
