"""Reconstruct the Sembleverse index without treating a record as a unique URL."""

import orjson
import pytest
import zstandard

from sembleverse import record_index as index
from sembleverse.alluvium import metadata_path_for, verify_export


def event(nsid, rkey, *, user="one", time=1, **fields):
    return {
        "uri": f"at://did:plc:{user}/{nsid}/{rkey}",
        "cid": f"cid{rkey}",
        "rev": "revision",
        "time_us": time,
        "record": {"$type": nsid, **fields},
    }


def card(key, url, *, user="one", time=1, **metadata):
    return event(
        index.CARD,
        key,
        user=user,
        time=time,
        type="URL",
        content={"url": url, "metadata": metadata},
    )


def test_distinct_owners_latest_fields_connection_resolution_and_order():
    a = card("a", "https://a.org/", title="Original", description="About a")
    b = card("b", " https://a.org/ ", time=5, title="Newest", description="")
    c = card("c", "https://a.org/", user="two", time=3, siteName="Here")
    d = card("d", "https://b.org/", type="article")
    records = [
        event(index.CONNECTION, "1", source=b["uri"], target="https://b.org/"),
        event(index.CONNECTION, "2", source="https://a.org/", target=a["uri"]),
        event(index.CARD, "note", type="NOTE", url="https://notes.org/"),
        event("network.cosmik.dev.card", "dev", type="URL", content={"url": "dev"}),
        event(index.CARD, "bad", type="URL", content="bad data"),
        card("bad2", "x\0y"),
        d,
        c,
        b,
        a,
    ]
    rows, report = index.index_records(iter(records))
    assert (rows, report) == index.index_records(reversed(records))
    assert rows[0] == {
        "url": "https://a.org/",
        "title": "Newest",
        "description": "About a",
        "site_name": "Here",
        "type": "",
        "library_count": 2,
        "connection_count": 2,
    }
    assert rows[1]["connection_count"] == 1
    assert rows[1]["type"] == "article"
    assert report["invalid_url_cards"] == 2
    assert report["url_cards"] == 4 and report["urls"] == 2


def test_aggregate_is_independent_of_order_for_equal_times():
    a, b = [card(key, "https://a.org/", title=key) for key in ("a", "b")]
    assert index.index_records([a, b]) == index.index_records([b, a])


def test_find_named_collections_and_isolate_filtered_outputs():
    a = event(index.COLLECTION, "a", name="Café ATproto")
    b = event(index.COLLECTION, "b", name="Computing")
    decoy = event(index.CARD, "c", name="also ATProto")
    assert list(index.matching_collections([a, b, decoy], "ATPROTO")) == [
        {"name": "Café ATproto", "uri": a["uri"]}
    ]
    assert len({index.default_dir(x) for x in (None, a["uri"], b["uri"])}) == 3


def test_single_collection_follows_stable_references_and_owner_removals():
    group = event(index.COLLECTION, "library", name="Library")
    g = {"uri": group["uri"], "cid": "old"}
    a, b = [card(key, f"https://{key}.org") for key in ("a", "b")]
    m = event(index.LINK, "1", collection=g, card={"uri": a["uri"], "cid": "old"})
    n = event(index.LINK, "2", collection=g, card={"uri": b["uri"]})
    rows, report = index.index_records(
        [
            event(index.REMOVAL, "r", collection=g, removedLink={"uri": n["uri"]}),
            event(
                index.REMOVAL,
                "x",
                collection=g,
                removedLink={"uri": m["uri"]},
                user="other",
            ),
            event(index.LINK, "missing", collection=g, card={"uri": "absent"}),
            event(index.LINK, "unrelated", collection={}, card={"uri": b["uri"]}),
            m,
            n,
            a,
            b,
            group,
        ],
        group["uri"],
    )
    assert [row["url"] for row in rows] == ["https://a.org"]
    assert report["excluded_links"] == 1
    assert report["active_links"] == 2
    assert report["unresolved_or_non_url"] == 1


def test_missing_collection_or_missing_card_is_explicit():
    group = event(index.COLLECTION, "group", name="A")
    a = card("a", "https://a.org")
    with pytest.raises(ValueError, match="collection record"):
        index.index_records([a], group["uri"])
    with pytest.raises(ValueError, match="active links"):
        index.index_records([a, group], group["uri"])
    with pytest.raises(ValueError, match="Expected at://"):
        index.index_records([a], a["uri"])
    with pytest.raises(ValueError, match="No usable"):
        index.index_records([group])


def test_coverage_never_unions_or_replaces_the_two_sources(tmp_path):
    src = tmp_path / "reference.jsonl"
    src.write_bytes(b'{"url":"shared"}\n{"url":"only in API"}\n')
    before = src.read_bytes()
    rows = [{"url": "only in snapshot"}, {"url": "shared"}]
    comparison = index.compare(rows, src)
    assert comparison == {
        "sha256": index.checksum(src),
        "shared": 1,
        "only_in_records": 1,
        "reference_urls": 2,
        "only_in_reference": 1,
    }
    assert src.read_bytes() == before
    assert len(rows) == 2
    assert orjson.loads(before.splitlines()[1]) not in rows


@pytest.mark.parametrize("access,size", [("OPEN", 3), ("CLOSED", 2)])
def test_collection_checks_issuing_repo_and_collaborators(access, size):
    group = event(
        index.COLLECTION, "c", accessType=access, collaborators=["did:plc:two"]
    )
    records = []
    for user in ["one", "two", "three"]:
        item = card(user, "https://example.org/" + user, user=user)
        records.extend(
            [
                item,
                event(
                    index.LINK,
                    user,
                    user=user,
                    collection={"uri": group["uri"]},
                    card={"uri": item["uri"]},
                    addedBy="did:plc:one",
                ),
            ]
        )
    rows, report = index.index_records([*records, group], group["uri"])
    assert len(rows) == size
    assert report["excluded_links"] == 3 - size


def test_cli_checks_whole_archive_before_replacing_outputs(tmp_path, capsys):
    out = tmp_path / "derived"
    archive = tmp_path / "test.jsonl.zst"
    group = event(index.COLLECTION, "c", name="Find me")
    rows = [card("a", "https://a.org/"), card("b", "https://b.org/"), group]
    footer = {"end": True, "records": len(rows), "cursor": 98, "time_us": 25}
    compressor = zstandard.ZstdCompressor(write_checksum=True)
    data = b"".join(
        compressor.compress(orjson.dumps(row) + b"\n") for row in [*rows, footer]
    )
    archive.write_bytes(data)
    sidecar = metadata_path_for(archive)
    sidecar.write_bytes(orjson.dumps(verify_export(archive).to_metadata()))
    args = [str(archive), "-o", str(out)]
    index.main(args)
    dest = out / "semble-links.jsonl"
    before = dest.read_bytes()
    assert len(before.splitlines()) == 2
    assert orjson.loads((out / "source.json").read_bytes())["cursor"] == 98
    with pytest.raises(SystemExit, match="separate"):
        index.main([*args, "--compare", str(dest)])
    capsys.readouterr()
    index.main([str(archive), "--find-collection", "find"])
    assert orjson.loads(capsys.readouterr().out)["uri"] == group["uri"]
    meta = orjson.loads(sidecar.read_bytes())
    meta["compressed_sha256"] = "0" * 64
    sidecar.write_bytes(orjson.dumps(meta))
    with pytest.raises(SystemExit, match="SHA-256"):
        index.main(args)
    archive.write_bytes(data[:-2])
    sidecar.unlink()
    with pytest.raises(SystemExit, match="truncated"):
        index.main(args)
    assert dest.read_bytes() == before
