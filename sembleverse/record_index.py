"""Derive a map input from a public Semble record export, entirely offline."""

import argparse
import hashlib
import sys
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from tempfile import TemporaryDirectory

import orjson

from export_semble import clean_text, write_outputs
from sembleverse.alluvium import RecordStream, parse_at_uri
from sembleverse.storage import checksum, publish_files, write_json

CARD = "network.cosmik.card"
CONNECTION = "network.cosmik.connection"
COLLECTION = "network.cosmik.collection"
LINK = "network.cosmik.collectionLink"
REMOVAL = "network.cosmik.collectionLinkRemoval"
FIELDS = {
    "title": "title",
    "description": "description",
    "siteName": "site_name",
    "type": "type",
}


@dataclass(slots=True)
class _Page:
    owners: set[str] = field(default_factory=set)
    metadata: dict = field(default_factory=dict)

    def add(self, event, content):
        uri = event["uri"]
        self.owners.add(uri.split("/", 3)[2])
        values = content.get("metadata")
        if not isinstance(values, dict):
            return
        # A newer save often omits fields. Keep the latest nonempty value
        # of each field, with a stable tie break across authors.
        for key, name in FIELDS.items():
            if text := clean_text(values.get(key)):
                rank = (event["time_us"], uri, text)
                if rank > self.metadata.get(name, ()):
                    self.metadata[name] = rank

    def row(self, url, connections):
        return {
            "url": url,
            **{name: self.metadata.get(name, ("",))[-1] for name in FIELDS.values()},
            "library_count": len(self.owners),
            "connection_count": connections,
        }


def _ref(record, name):
    ref = record.get(name)
    return clean_text(ref.get("uri")) if isinstance(ref, dict) else ""


def matching_collections(events, query):
    """Keep names in JSON so control characters in public titles stay escaped."""
    query = query.casefold()
    for event in events:
        if event["uri"].split("/", 4)[3] != COLLECTION:
            continue
        name = clean_text(event["record"].get("name"))
        if query in name.casefold():
            yield {"name": name, "uri": event["uri"]}


def default_dir(collection_uri):
    index = Path("data/atproto")
    if collection_uri:
        # A filtered export must never overwrite the unfiltered index.
        index /= "collections"
        index /= hashlib.sha256(collection_uri.encode()).hexdigest()[:16]
    return index


def index_records(events, collection_uri=None):
    """Consume the verified stream once. Resolve AT references after all cards arrive."""
    if collection_uri is not None:
        try:
            owner, kind, _ = parse_at_uri(collection_uri)
        except ValueError as exc:
            raise ValueError(
                "Expected at://did:…/network.cosmik.collection/<key>"
            ) from exc
        if kind != COLLECTION:
            raise ValueError("Expected at://did:…/network.cosmik.collection/<key>")
    pages, cards, members = {}, {}, {}
    edges, types, removed = [], Counter(), set()
    collection = None
    skipped = 0
    for event in events:
        uri, record = event["uri"], event["record"]
        kind = uri.split("/", 4)[3]
        types[kind] += 1
        if kind == CARD and record.get("type") == "URL":
            content = record.get("content")
            url = clean_text(content.get("url")) if isinstance(content, dict) else ""
            if not url or "\0" in url:
                skipped += 1
                continue
            cards[uri] = url
            if url not in pages:
                pages[url] = _Page()
            pages[url].add(event, content)
        elif kind == CONNECTION:
            a, b = clean_text(record.get("source")), clean_text(record.get("target"))
            if a and b:
                edges.append((a, b))
        elif collection_uri:
            if uri == collection_uri:
                collection = record
            elif (
                kind in (LINK, REMOVAL) and _ref(record, "collection") == collection_uri
            ):
                if kind == LINK:
                    members[uri] = _ref(record, "card")
                elif uri.split("/", 3)[2] == owner:
                    removed.add(_ref(record, "removedLink"))

    if not cards:
        raise ValueError("No usable network.cosmik.card URL records in this snapshot")
    # Joining by URI allows a card or collection to have been edited since a save.
    report = {
        "records": dict(sorted(types.items())),
        "url_cards": len(cards),
        "invalid_url_cards": skipped,
    }
    if collection_uri:
        if collection is None:
            raise ValueError("The collection record is missing from this snapshot")
        active = members.keys() - removed
        # Only the issuing repository proves who wrote a link. A record's
        # self-reported addedBy is not evidence of permission to post.
        if collection.get("accessType") != "OPEN":
            allowed = {owner}
            collaborators = collection.get("collaborators")
            if isinstance(collaborators, list):
                allowed.update(did for did in collaborators if isinstance(did, str))
            active = {ref for ref in active if ref.split("/", 3)[2] in allowed}
        selected = {cards[members[ref]] for ref in active if members[ref] in cards}
        report.update(
            collection_uri=collection_uri,
            collection_name=clean_text(collection.get("name")),
            active_links=len(active),
            excluded_links=len(members) - len(active),
            unresolved_or_non_url=sum(members[ref] not in cards for ref in active),
        )
        if not selected:
            raise ValueError("No active links to URL cards in this collection")
    else:
        selected = pages.keys()

    counts = Counter()
    for source, target in edges:
        for url in {cards.get(source, source), cards.get(target, target)}:
            if url in selected:
                counts[url] += 1
    report["urls"] = len(selected)
    return [pages[url].row(url, counts[url]) for url in sorted(selected)], report


def compare(rows, reference: Path):
    with reference.open("rb") as f:
        source = {orjson.loads(line)["url"] for line in f}
    derived = {row["url"] for row in rows}
    return {
        "sha256": checksum(reference),
        "reference_urls": len(source),
        "shared": len(derived & source),
        "only_in_reference": len(source - derived),
        "only_in_records": len(derived - source),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(prog="./run index-records", description=__doc__)
    parser.add_argument(
        "archive", type=Path, help="Alluvium JSONL saved by ./run records"
    )
    parser.add_argument(
        "-o",
        "--output-dir",
        type=Path,
        help="Defaults to data/atproto, with a separate subdirectory per selected collection",
    )
    parser.add_argument(
        "--meta", type=Path, help="Specify a non-default archive manifest"
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--find-collection",
        metavar="TEXT",
        help="List matching Semble collection names and AT URIs as JSONL",
    )
    mode.add_argument(
        "--collection-uri", help="Limit to one Semble collection's at:// URI"
    )
    parser.add_argument(
        "--compare", type=Path, help="Compare URL coverage against another JSONL index"
    )
    args = parser.parse_args(argv)
    out = args.output_dir or default_dir(args.collection_uri)
    if args.find_collection is not None and (args.compare or args.output_dir):
        parser.error("--find-collection only prints names and URIs")
    try:
        records = RecordStream(args.archive, meta_path=args.meta)
        if args.find_collection is not None:
            # Finish validation of the stream before printing anything.
            matches = list(matching_collections(records, args.find_collection))
            for entry in matches:
                print(orjson.dumps(entry).decode())
            return
        names = ("semble-links.jsonl", "semble-urls.txt", "source.json")
        outputs = {(out / name).resolve() for name in names}
        if any(
            f and f.resolve() in outputs
            for f in (args.archive, args.compare, args.meta)
        ):
            raise ValueError("Choose an output directory separate from the inputs")
        rows, report = index_records(records, args.collection_uri)
        summary = records.summary
        assert summary is not None
        report.update(
            archive_sha256=summary.compressed_sha256,
            time_us=summary.time_us,
            cursor=summary.cursor,
        )
        if args.compare:
            report["comparison"] = compare(rows, args.compare)
        out.mkdir(exist_ok=True, parents=True)
        with TemporaryDirectory(dir=out) as staging:
            stage = Path(staging)
            write_outputs(rows, stage, verbose=False)
            report["index_sha256"] = checksum(stage / "semble-links.jsonl")
            write_json(stage / "source.json", report)
            publish_files(*((stage / name, out / name) for name in names))
    except (OSError, ValueError, KeyError, TypeError, RuntimeError) as exc:
        sys.exit(f"Could not index records: {exc}")
    print(f"{len(rows):,} distinct URLs from {report['url_cards']:,} URL cards → {out}")
    if not report["records"].get(CONNECTION):
        print("No connection records in this archive. Connection counts are zero.")
    if args.compare:
        c = report["comparison"]
        print(
            f"{c['shared']:,} shared · {c['only_in_reference']:,} only in reference · "
            f"{c['only_in_records']:,} only in records"
        )


if __name__ == "__main__":
    main()
