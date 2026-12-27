import json
import shutil

import httpx
import pytest
import zstandard

from sembleverse import alluvium


def _envelope(nsid: str, rkey: str, *, time_us: int = 1794716396843585):
    return {
        "uri": f"at://did:plc:abc123/{nsid}/{rkey}",
        "cid": f"bafyrei{rkey}",
        "rev": "3n26oz7e74a2y",
        "time_us": time_us,
        "record": {"$type": nsid, "createdAt": "2026-07-29T17:06:55.100Z"},
    }


def _compress_frames(chunks: list[bytes]) -> bytes:
    cctx = zstandard.ZstdCompressor(level=3, write_checksum=True)
    return b"".join(cctx.compress(chunk) for chunk in chunks)


def _ndjson(objs: list[dict]) -> bytes:
    return b"".join(
        (json.dumps(o, separators=(",", ":")) + "\n").encode("utf-8") for o in objs
    )


def _sample_multiframe_zst(
    cursor: int = 4200, time_us: int = 1798330030821071
) -> bytes:
    frame1 = _ndjson(
        [
            _envelope("network.cosmik.card", "r1"),
            _envelope("network.cosmik.collection", "r2"),
        ]
    )
    frame2 = _ndjson(
        [
            _envelope("network.cosmik.follow", "r3"),
            {"end": True, "cursor": cursor, "time_us": time_us, "records": 3},
        ]
    )
    return _compress_frames([frame1, frame2])


def test_fetch_export_headers_multiframe_and_metadata(tmp_path):
    body = _sample_multiframe_zst(cursor=231605300, time_us=1798330030821071)
    seen_request = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen_request["url"] = str(request.url)
        seen_request["collections"] = request.url.params.get_list("collection")
        seen_request["accept"] = request.headers.get("accept")
        seen_request["accept_encoding"] = request.headers.get("accept-encoding")
        return httpx.Response(
            200,
            stream=httpx.ByteStream(body),
            headers={
                "Content-Type": "application/zstd",
                "Content-Length": str(len(body)),
                "Alluvium-Cursor": "231605300",
                "Alluvium-Time-Us": "1798330030821071",
                "Alluvium-Snapshot": "231605300",
            },
        )

    out = tmp_path / "semble-records.jsonl.zst"
    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        summary = alluvium.fetch_export(out, client=client)

    assert seen_request["collections"] == list(alluvium.DEFAULT_COLLECTIONS)
    assert seen_request["accept"] == "application/zstd"
    assert seen_request["accept_encoding"] == "identity"
    assert summary.records == 3
    assert summary.frames == 2
    assert summary.cursor == 231605300
    assert summary.time_us == 1798330030821071
    assert summary.snapshot == "231605300"
    assert summary.counts == {
        "network.cosmik.card": 1,
        "network.cosmik.collection": 1,
        "network.cosmik.follow": 1,
    }
    assert out.read_bytes() == body
    meta_path = alluvium.metadata_path_for(out)
    assert meta_path.is_file()

    # Offline verification via both python-zstandard and CLI fallback.
    verified = alluvium.verify_export(out)
    assert verified.compressed_sha256 == summary.compressed_sha256
    assert verified.uncompressed_sha256 == summary.uncompressed_sha256
    if shutil.which("zstd"):
        verified_cli = alluvium.verify_export(out, prefer_cli=True)
        assert verified_cli.compressed_sha256 == summary.compressed_sha256
        assert verified_cli.uncompressed_sha256 == summary.uncompressed_sha256

    # Reusable iterator yields envelopes only (no completion footer).
    rows = list(alluvium.iter_records(out))
    assert len(rows) == 3
    assert all("end" not in row and "record" in row for row in rows)

    # Early exit from iterator closes cleanly.
    first = next(alluvium.iter_records(out))
    assert first["uri"].endswith("/network.cosmik.card/r1")


def test_fetch_custom_collections_and_preserves_existing_on_failure(tmp_path):
    out = tmp_path / "custom.jsonl.zst"
    meta = alluvium.metadata_path_for(out)
    out.write_bytes(b"GOOD-EXISTING-BACKUP")
    meta.write_text('{"keep":true}\n', encoding="utf-8")

    # 1. Unexpected Content-Encoding must be rejected without touching existing backup.
    body = _compress_frames(
        [
            _ndjson(
                [
                    _envelope("network.cosmik.card", "r1"),
                    {"end": True, "cursor": 10, "time_us": 20, "records": 1},
                ]
            )
        ]
    )
    with httpx.Client(
        transport=httpx.MockTransport(
            lambda req: httpx.Response(
                200,
                content=body,
                headers={
                    "Content-Type": "application/zstd",
                    "Content-Encoding": "zstd",
                },
            )
        )
    ) as client:
        with pytest.raises(ValueError, match="Content-Encoding"):
            alluvium.fetch_export(
                out, collections=["network.cosmik.card"], client=client
            )
    assert out.read_bytes() == b"GOOD-EXISTING-BACKUP"
    assert meta.read_text(encoding="utf-8") == '{"keep":true}\n'

    # 2. Header cursor mismatch must fail and preserve existing backup.
    with httpx.Client(
        transport=httpx.MockTransport(
            lambda req: httpx.Response(
                200,
                content=body,
                headers={
                    "Content-Type": "application/zstd",
                    "Alluvium-Cursor": "999",
                    "Alluvium-Time-Us": "20",
                },
            )
        )
    ) as client:
        with pytest.raises(ValueError, match="cursor"):
            alluvium.fetch_export(
                out, collections=["network.cosmik.card"], client=client
            )
    assert out.read_bytes() == b"GOOD-EXISTING-BACKUP"

    # 3. Record from unrequested collection must fail and preserve existing backup.
    with httpx.Client(
        transport=httpx.MockTransport(
            lambda req: httpx.Response(
                200,
                content=body,
                headers={"Content-Type": "application/zstd"},
            )
        )
    ) as client:
        with pytest.raises(ValueError, match="unexpected collection"):
            alluvium.fetch_export(
                out, collections=["network.cosmik.follow"], client=client
            )
    assert out.read_bytes() == b"GOOD-EXISTING-BACKUP"
    assert not list(tmp_path.glob("*.tmp"))

    # 4. --meta pointing to the same path as --output must be rejected immediately.
    with pytest.raises(ValueError, match="must differ from output"):
        alluvium.fetch_export(out, meta_path=out)
    assert out.read_bytes() == b"GOOD-EXISTING-BACKUP"


def test_verify_detects_missing_footer_wrong_count_truncated_and_tampered_meta(
    tmp_path,
):
    # Missing footer
    no_footer = tmp_path / "no-footer.jsonl.zst"
    no_footer.write_bytes(
        _compress_frames([_ndjson([_envelope("network.cosmik.card", "r1")])])
    )
    with pytest.raises(ValueError, match="missing required completion footer"):
        alluvium.verify_export(no_footer)
    with pytest.raises(ValueError, match="missing required completion footer"):
        list(alluvium.iter_records(no_footer))

    # Wrong footer count
    bad_count = tmp_path / "bad-count.jsonl.zst"
    bad_count.write_bytes(
        _compress_frames(
            [
                _ndjson(
                    [
                        _envelope("network.cosmik.card", "r1"),
                        {"end": True, "cursor": 1, "time_us": 2, "records": 99},
                    ]
                )
            ]
        )
    )
    with pytest.raises(ValueError, match="does not match actual record count"):
        alluvium.verify_export(bad_count)

    # Trailing line after footer
    trailing = tmp_path / "trailing.jsonl.zst"
    trailing.write_bytes(
        _compress_frames(
            [
                _ndjson(
                    [
                        _envelope("network.cosmik.card", "r1"),
                        {"end": True, "cursor": 1, "time_us": 2, "records": 1},
                        _envelope("network.cosmik.card", "r2"),
                    ]
                )
            ]
        )
    )
    with pytest.raises(ValueError, match="trailing data"):
        alluvium.verify_export(trailing)

    # Truncated second zstd frame
    raw = _sample_multiframe_zst()
    trunc = tmp_path / "trunc.jsonl.zst"
    trunc.write_bytes(raw[:-4])
    with pytest.raises(ValueError, match="truncated|invalid zstd"):
        alluvium.verify_export(trunc)

    # Tampered metadata sidecar caught on verify
    good = tmp_path / "good.jsonl.zst"
    good.write_bytes(raw)
    summary = alluvium.verify_export(good, collections=alluvium.DEFAULT_COLLECTIONS)
    meta = alluvium.metadata_path_for(good)
    meta_obj = summary.to_metadata()
    meta_obj["compressed_sha256"] = "0" * 64
    meta.write_text(json.dumps(meta_obj), encoding="utf-8")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        alluvium.verify_export(good)
    # --no-meta / use_meta=False ignores sidecar and verifies stream standalone.
    assert alluvium.verify_export(good, use_meta=False).records == 3


def test_cli_verify_and_inspect(tmp_path):
    body = _sample_multiframe_zst(cursor=555, time_us=666)
    out = tmp_path / "records.jsonl.zst"
    with httpx.Client(
        transport=httpx.MockTransport(
            lambda req: httpx.Response(
                200,
                content=body,
                headers={
                    "Content-Type": "application/zstd",
                    "Alluvium-Cursor": "555",
                    "Alluvium-Time-Us": "666",
                },
            )
        )
    ) as client:
        alluvium.fetch_export(out, client=client)

    assert alluvium.main(["inspect", str(out), "--json"]) == 0
    assert (
        alluvium.main(["verify", str(out), "--cursor", "555", "--time-us", "666"]) == 0
    )
    assert alluvium.main(["verify", str(out), "--cursor", "999"]) == 1


@pytest.mark.parametrize(
    "nsid",
    [
        "just.one",
        "3net.cosmik.card",
        "network.-bad.n",
        "network.cosmik.card-1",
        "network.cosmik.*",
        "a." + "x" * 64 + ".name",
    ],
)
def test_nsid_constraints(nsid):
    with pytest.raises(ValueError, match="NSID"):
        alluvium.normalize_collections([nsid])


def test_collection_limit_and_deduplication():
    assert alluvium.normalize_collections(["network.cosmik.card"] * 200) == (
        "network.cosmik.card",
    )
    with pytest.raises(ValueError, match="at most 100"):
        alluvium.normalize_collections([f"org.example.c{i}" for i in range(101)])


def test_one_reader_checks_order_and_all_frames_even_when_split_within_a_line(tmp_path):
    dest = tmp_path / "multi.zst"
    footer = {"end": True, "cursor": 10, "records": 2, "time_us": 30}
    first = _envelope("network.cosmik.card", "one", time_us=5)
    second = _envelope("network.cosmik.card", "two", time_us=5)

    def write(a, b):
        body = _ndjson([a, b, footer])
        dest.write_bytes(
            _compress_frames([body[:41], body[41:128], body[128:-1], body[-1:]])
        )

    write(first, second)
    stream = alluvium.RecordStream(dest)
    assert list(stream) == [first, second]
    assert stream.summary.frames == 4
    for a, b in [(first, first), (second, first)]:
        write(a, b)
        with pytest.raises(ValueError, match="duplicate or out-of-order"):
            alluvium.verify_export(dest)
        with pytest.raises(ValueError, match="duplicate or out-of-order"):
            list(alluvium.iter_records(dest))


def test_filtered_fetch_defaults_cannot_overwrite_all_records():
    single = ["network.cosmik.card"]
    both = [*single, "network.cosmik.connection"]
    assert alluvium.default_output(single).name == "network.cosmik.card.jsonl.zst"
    assert alluvium.default_output(both) == alluvium.default_output(both[::-1])
    assert len({alluvium.default_output(c) for c in [single, both, None]}) == 3


def test_transient_bulk_failure_retries_a_clean_request(tmp_path, monkeypatch):
    sleeps = []
    monkeypatch.setattr(alluvium.time, "sleep", sleeps.append)
    replies = iter(
        [
            httpx.Response(429, headers={"Retry-After": "3"}),
            httpx.Response(
                200,
                headers={"Content-Type": "application/zstd"},
                stream=httpx.ByteStream(_sample_multiframe_zst()),
            ),
        ]
    )
    with httpx.Client(
        transport=httpx.MockTransport(lambda req: next(replies))
    ) as client:
        summary = alluvium.fetch_export(tmp_path / "snapshot.zst", client=client)
    assert summary.records == 3
    assert sleeps == [3]
