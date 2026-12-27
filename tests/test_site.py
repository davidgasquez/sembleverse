"""A Pages build is a separate, filtered copy of a public source."""

import base64
import gzip
import re
from zipfile import ZipFile

import orjson
import pytest

from sembleverse import publish, site, storage


@pytest.mark.parametrize(
    "address",
    [
        "https://user:password@example.org/",
        "http://127.1:8000/",
        "http://0x7f.1:3000/",
        "http://[::1]:8000/",
        "http://192.168.3.8/map",
        "http://app.localhost/",
        "https://inside.local/",
        "https://example.net:bad/",
        "file:///local.html",
        "javascript:alert(1)",
        "https://link.mail.example.com/" + "x" * 100,
    ],
)
def test_withhold_private_invalid_and_mail_redirect_addresses(address):
    assert site.public_url(address) == ""


@pytest.mark.parametrize(
    "query",
    [
        "?foo=normal&accessToken=example",
        "?X-Amz-Signature=example&X-Amz-Credential=person",
        "?a=b#access_token=example",
        "?%74oken=example",
        "?target=https%3A%2F%2Fexample.org%2F%3Fkey%3Dexample",
        "?user=user%40example.org",
        "?view_token=abc",
    ],
)
def test_grant_query_removed_as_one_unit(query):
    assert site.public_url("https://example.org/a" + query) == "https://example.org/a"


def test_preserve_link_targets_and_remove_marketing_parameters():
    url = "https://example.org/a space?v=id&list=ch%2F1&utm_source=feed&t=4#sec-2"
    clean = "https://example.org/a%20space?v=id&list=ch%2F1&t=4#sec-2"
    assert site.public_url(url) == clean
    assert site.public_url(clean) == clean


def test_prepare_maintains_neighbors_and_local_copy(tmp_path):
    cache = tmp_path / "cache"
    url = "https://example.org/post?token=omit-this"
    pair = [
        ["Title", url, "example.org", "See " + url, "post", 2, 0, [1], url],
        ["Local", "http://localhost:9000", "localhost", "", "post", 1, 0, [0]],
    ]
    cards = publish._block(pair)
    storage.write(cache / publish.ROWS, cards)
    storage.write(cache / publish.SCENE, gzip.compress(b"{}"))
    digests = [storage.checksum(cache / k) for k in (publish.SCENE, publish.ROWS)]
    storage.write_json(
        tmp_path / "manifest.json", {"count": 2, "files": ["", "", *digests]}
    )
    dest = tmp_path / "site/index.html"
    assert site.prepare(tmp_path, dest) == {
        "records": 2,
        "edited_urls": 1,
        "withheld": 1,
    }
    encoded = re.search(rb'class="records" value="([^"]+)"', dest.read_bytes())[1]
    decoded = gzip.decompress(publish.unarmor(encoded.decode("ascii")))
    assert b"omit-this" not in decoded and b"localhost" not in decoded
    rows = orjson.loads(decoded)
    assert rows[0][1] == "https://example.org/post" and rows[1][1] == ""
    assert [row[4:8] for row in rows] == [row[4:8] for row in pair]
    assert all(site.public_row(row) == row for row in rows)
    assert (cache / publish.ROWS).read_bytes() == cards
    original = dest.read_bytes()
    storage.write(cache / publish.ROWS, b"partial")
    with pytest.raises(ValueError, match="checksums"):
        site.prepare(tmp_path, dest)
    assert dest.read_bytes() == original


def test_bundle_preserves_public_numbers_and_only_packages_filtered_files(tmp_path):
    a = "https://a.example/"
    b = "https://b.example/"
    c = "https://c.example/"
    cache = tmp_path / "cache"
    cache.mkdir()
    storage.write(cache / publish.SCENE, gzip.compress(b"{}"))

    def build(name, urls, original=None):
        rows = [["Title", url, "host", "", "post", 1, 0, []] for url in urls]
        storage.write(cache / publish.ROWS, publish._block(rows))
        hashes = [storage.checksum(cache / k) for k in (publish.SCENE, publish.ROWS)]
        storage.write_json(
            tmp_path / "manifest.json",
            {
                "count": len(urls),
                "files": ["", "", *hashes],
                "sha256": storage.key(urls),
            },
        )
        dest = tmp_path / name
        report = site.bundle(tmp_path, dest, original=original)
        assert {file.name for file in dest.iterdir()} == {
            "index.html",
            "snapshot.json",
            "sembleverse.zip",
        }
        assert report == storage.cached_object(dest / "snapshot.json")
        assert report["records"] == len(urls)
        assert report["html_sha256"] == storage.checksum(dest / "index.html")
        assert report["zip_sha256"] == storage.checksum(dest / "sembleverse.zip")
        with ZipFile(dest / "sembleverse.zip") as archive:
            assert sorted(archive.namelist()) == ["LICENSE", "index.html"]
            html = archive.read("index.html")
            assert html == (dest / "index.html").read_bytes()
        cards = re.search(rb'class="records" value="([^"]+)"', html)[1]
        assert b"omit-this" not in gzip.decompress(publish.unarmor(cards.decode()))
        encoded = re.search(rb'id="scene"[^>]*>([^<]+)<', html)[1]
        scene = orjson.loads(gzip.decompress(base64.b64decode(encoded)))
        return scene.get("linkIds")

    assert build("first", [b, a, b + "?utm_source=feed"]) is None
    original = tmp_path / "first/index.html"
    second = build("second", [c, b, b + "?token=omit-this", "file:///test"], original)
    third = build("third", [b, c, a], original)
    assert second[0].startswith("u") and second[0] == third[1]
    assert second[1:3] == [-1, 0]  # Positions 1 and 2 have old IDs 0 and 2.
    assert second[3].startswith("w")
    assert third[0] == 0 and third[2] == -1
    with pytest.raises(ValueError, match="new directory"):
        site.bundle(tmp_path, tmp_path / "first")
    broken = tmp_path / "broken.html"
    broken.write_text("truncated")
    with pytest.raises(ValueError, match="original public viewer"):
        site.bundle(tmp_path, tmp_path / "unpublished", original=broken)
    assert not (tmp_path / "unpublished").exists()
