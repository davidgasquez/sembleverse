import json

import httpx
import pytest

import export_semble as api


def card(number):
    return {
        "cardType": "URL",
        "url": f"https://links.example/{number:03d}",
        "metadata": {"title": "  Iñigo 🗺️  ", "description": None, "type": "article"},
        "urlLibraryCount": number,
        "urlConnectionCount": 0,
    }


def payload(items, page=1, total=None, more=False, legacy=False):
    return {
        "urls" if legacy else "results": items,
        "pagination": {
            "currentPage": page,
            "hasMore": more,
            "totalCount": len(items) if total is None else total,
        },
    }


@pytest.mark.parametrize("legacy", [True, False])
def test_shapes(legacy):
    (item,), total, more = api.read_page(payload([card(7)], legacy=legacy), 1)
    assert total == 1 and not more
    assert item == {
        "url": "https://links.example/007",
        "title": "Iñigo 🗺️",
        "description": "",
        "type": "article",
        "site_name": "",
        "library_count": 7,
        "connection_count": 0,
    }


def test_mixed_cards_bad_counts_and_pagination():
    for changes in (
        {"cardType": "NOTE"},
        {"urlLibraryCount": False},
        {"urlConnectionCount": -1},
        {"url": " "},
    ):
        with pytest.raises(ValueError):
            api.read_page(payload([{**card(1), **changes}]), 1)
    with pytest.raises(ValueError, match="number"):
        api.read_page(payload([card(1)], more=True), 1)
    with pytest.raises(ValueError, match="currentPage"):
        api.read_page(payload([card(1)]), 2)


def test_invalid_metadata_does_not_log_unfiltered_addresses():
    raw = {**card(1), "url": "https://example.org/?token=do-not-log", "metadata": 42}
    with pytest.raises(TypeError, match="metadata") as caught:
        api.read_page(payload([raw]), 1)
    assert raw["url"] not in str(caught.value)


def test_offset_boundaries_and_resume(tmp_path):
    seen = []

    def respond(request):
        p = request.url.params
        assert p["cardType"] == "URL" and p["sortBy"] == "updatedAt"
        page, limit = int(p["page"]), int(p["limit"])
        seen.append((page, limit))
        indices = list(range((page - 1) * limit, min(page * limit, 216)))
        if (page, limit) == (2, 100):
            indices[0] = 99  # the tie at the page boundary hides row 100
        return httpx.Response(
            200, json=payload([card(i) for i in indices], page, 216, page * limit < 216)
        )

    with httpx.Client(transport=httpx.MockTransport(respond)) as client:
        records = api.export(client, tmp_path, strict=True)
        assert [x["library_count"] for x in records] == list(range(216))
        assert any(k != 100 for _, k in seen)
        seen.clear()
        assert api.export(client, tmp_path, strict=True, resume=True) == records
        assert (2, 100) not in seen and (3, 100) in seen
        seen.clear()
        (tmp_path / "page-00002.json").write_bytes(b"partial")
        assert api.export(client, tmp_path, strict=True, resume=True) == records
        assert (2, 100) in seen


def test_retry_delay_supports_http_date_and_invalid_header(monkeypatch):
    monkeypatch.setattr(api.time, "time", lambda: 60)
    assert api.retry_delay("Thu, 01 Jan 1970 00:01:14 GMT", 1) == 14
    assert api.retry_delay("Thu, 01 Jan 1970 00:00:00 GMT", 1) == 0
    assert api.retry_delay("bad header", 4) == 4
    assert api.retry_delay("5", 1) == 5


def test_retries_and_strict(tmp_path, monkeypatch):
    sleeps = []
    monkeypatch.setattr(api.time, "sleep", sleeps.append)
    replies = iter(
        [
            httpx.Response(429, headers={"Retry-After": "2"}),
            httpx.Response(503),
            httpx.Response(200, json=payload([card(1)], total=2)),
        ]
    )
    with httpx.Client(
        transport=httpx.MockTransport(lambda req: next(replies))
    ) as client:
        with pytest.raises(RuntimeError, match="final live total"):
            api.export(client, tmp_path, strict=True)
    assert sleeps == [2, 2]


def test_atomic_output_multiline(tmp_path):
    item = api.clean_item({**card(1), "url": "multi\nline"}, 1)
    api.write_outputs([item], tmp_path)
    assert json.loads((tmp_path / "semble-links.jsonl").read_text()) == item
    assert (tmp_path / "semble-urls.txt").read_text() == "multi%0Aline\n"
    with pytest.raises(TypeError):
        api.write_outputs([{**item, "not-serializable": object()}], tmp_path)
    assert json.loads((tmp_path / "semble-links.jsonl").read_text()) == item
    assert not list(tmp_path.glob("*.tmp"))


def test_null_byte_url_rejected():
    with pytest.raises(ValueError, match="invalid URL"):
        api.clean_item({**card(1), "url": "https://links.example/bad\x00url"}, 1)


def test_retry_truncated_json_and_408(tmp_path, monkeypatch):
    sleeps = []
    monkeypatch.setattr(api.time, "sleep", sleeps.append)
    replies = iter(
        [
            httpx.Response(408),
            httpx.Response(200, content=b'{"results": [{"url": "trun'),
            httpx.Response(200, json=payload([card(1)], total=1)),
        ]
    )
    with httpx.Client(
        transport=httpx.MockTransport(lambda req: next(replies))
    ) as client:
        records = api.export(client, tmp_path, strict=True)
    assert len(records) == 1
    assert sleeps == [1, 2]


def test_overlap_cache_reused_on_resume_and_invalidated_on_change(tmp_path):
    seen = []

    def respond(request):
        p = request.url.params
        page, limit = int(p["page"]), int(p["limit"])
        seen.append((page, limit))
        indices = list(range((page - 1) * limit, min(page * limit, 216)))
        if (page, limit) == (2, 100):
            indices[0] = 99
        return httpx.Response(
            200, json=payload([card(i) for i in indices], page, 216, page * limit < 216)
        )

    with httpx.Client(transport=httpx.MockTransport(respond)) as client:
        records = api.export(client, tmp_path, strict=True, workers=4)
        assert len(records) == 216
        assert any(limit != 100 for _, limit in seen)
        assert (tmp_path / api.OVERLAPS_FILENAME).is_file()

        # Resume should skip both cached page 2 and cached overlap recovery.
        seen.clear()
        resumed = api.export(client, tmp_path, strict=True, resume=True, workers=4)
        assert resumed == records
        assert all(limit == 100 for _, limit in seen)
        assert (2, 100) not in seen

        # Corrupt overlap cache -> falls back to live shifted-limit recovery.
        (tmp_path / api.OVERLAPS_FILENAME).write_bytes(b"{corrupt")
        seen.clear()
        resumed2 = api.export(client, tmp_path, strict=True, resume=True, workers=2)
        assert resumed2 == records
        assert any(limit != 100 for _, limit in seen)


def test_stale_pages_pruned_and_from_cache_offline(tmp_path):
    def respond(request):
        p = request.url.params
        page, limit = int(p["page"]), int(p["limit"])
        indices = list(range((page - 1) * limit, min(page * limit, 216)))
        if (page, limit) == (2, 100):
            indices[0] = 99
        return httpx.Response(
            200, json=payload([card(i) for i in indices], page, 216, page * limit < 216)
        )

    cache_dir = tmp_path / "pages"
    cache_dir.mkdir()
    stale = cache_dir / "page-00009.json"
    stale.write_text("{}", encoding="utf-8")

    with httpx.Client(transport=httpx.MockTransport(respond)) as client:
        records = api.export(client, cache_dir, strict=True, resume=True)
    assert not stale.exists()

    rebuilt = api.export_from_cache(cache_dir, strict=True)
    assert rebuilt == records

    out_dir = tmp_path / "out"
    backup_path = tmp_path / "snap.tar.zst"
    api.main(
        [
            "--from-cache",
            "--cache-dir",
            str(cache_dir),
            "--output-dir",
            str(out_dir),
            "--strict",
            "--backup",
            str(backup_path),
        ]
    )
    assert (out_dir / "semble-links.jsonl").is_file()
    assert backup_path.is_file()


def test_rate_limit_gate_coordinates_without_double_sleep(monkeypatch):
    sleeps = []
    now = [100.0]
    monkeypatch.setattr(api.time, "monotonic", lambda: now[0])
    monkeypatch.setattr(api.time, "sleep", sleeps.append)

    gate = api.RateLimitGate()
    gate.notify(5.0)
    # Same thread already slept for its own Retry-After; wait() must be a no-op.
    gate.wait()
    assert sleeps == []

    # Another thread should sleep once for the remaining cooldown.
    import threading

    def other():
        gate.wait()
        gate.wait()

    t = threading.Thread(target=other)
    t.start()
    t.join()
    assert sleeps == [5.0]


def test_combined_backup_failure_preserves_previous_files(tmp_path, monkeypatch):
    from sembleverse import backup

    archive = tmp_path / "together.tar.gz"
    prior = api.clean_item(card(0), 1)
    api.write_outputs([prior], tmp_path)
    archive.write_bytes(b"old")
    cache = tmp_path / "pages"
    cache.mkdir()
    (cache / "page-00001.json").write_text(json.dumps(payload([card(1)])))

    def fail_verification(_):
        raise ValueError("archive failed")

    with monkeypatch.context() as m:
        m.setattr(backup, "verify_backup", fail_verification)
        with pytest.raises(ValueError, match="archive failed"):
            api.main(
                [
                    "--output-dir",
                    str(tmp_path),
                    "--from-cache",
                    "--strict",
                    "--backup",
                    str(archive),
                ]
            )
    assert archive.read_bytes() == b"old"
    assert json.loads((tmp_path / "semble-links.jsonl").read_bytes()) == prior
    assert (tmp_path / "semble-urls.txt").read_text() == prior["url"] + "\n"
    api.main(
        [
            "--output-dir",
            str(tmp_path),
            "--from-cache",
            "--strict",
            "--backup",
            str(archive),
        ]
    )
    info = backup.verify_backup(archive)
    assert info.record_count == 1 and info.compression == "gzip"
    assert json.loads((tmp_path / "semble-links.jsonl").read_bytes()) == api.clean_item(
        card(1), 1
    )


@pytest.mark.parametrize(
    "filename",
    [
        "semble-links.jsonl",
        "semble-urls.txt",
        "pages/page-00001.json",
        "pages/overlaps.json",
    ],
)
def test_backup_target_cannot_replace_the_export_or_a_checkpoint(tmp_path, filename):
    with pytest.raises(ValueError, match="separate"):
        api.main(
            [
                "--output-dir",
                str(tmp_path),
                "--backup",
                str(tmp_path / filename),
                "--from-cache",
            ]
        )


def test_partial_or_mixed_cache_cannot_replace_output_in_strict_mode(tmp_path):
    api.write_outputs([api.clean_item(card(2), 1)], tmp_path)
    before = (tmp_path / "semble-links.jsonl").read_bytes()
    cache = tmp_path / "pages"
    cache.mkdir()
    (cache / "page-00001.json").write_text(json.dumps(payload([card(1)], total=12)))
    with pytest.raises(RuntimeError, match="final live total"):
        api.main(["--from-cache", "--strict", "--output-dir", str(tmp_path)])
    assert (tmp_path / "semble-links.jsonl").read_bytes() == before
    with pytest.raises(SystemExit):
        api.parse_args(["--from-cache", "--resume"])
