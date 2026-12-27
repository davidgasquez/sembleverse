# Backing up Sembleverse

Choose a source based on what you want to recover.

| Goal | Source | What you get |
| --- | --- | --- |
| Rebuild the same map input | Local Sembleverse backup | The exact URL metadata and URL list saved on this machine |
| Refresh the public search index | `./run export --strict` | Semble's URL metadata and counts, paginated from its live search API |
| Save public AT Protocol records | `./run records fetch` | A compressed snapshot of one or more record types with original identifiers and a separate integrity manifest |
| Extract one named Semble collection | `./run index-records` | A local URL index derived from links in the record snapshot |

These are local files in this checkout. Copy any backups you want to keep **before deleting the folder**. No command here uploads records, crawls the saved websites or writes to an AT Protocol account. An account recovery backup would also need the signed repository and its blobs.

## Save and restore the map input

The four snapshot commands use a small [uv](https://docs.astral.sh/uv/) dependency group. The first run may download Python and packages. After installation, backup creation, verification, restoration, cached page replay and record indexing work offline. To require a local package cache, set `UV_OFFLINE=1`.

```sh
backup=data/backups/links.tar.zst
./run backup create --source data -o "$backup"
./run backup inspect "$backup" --json
./run backup verify "$backup"
./run backup restore "$backup" -o data/restored
cmp data/semble-links.jsonl data/restored/semble-links.jsonl
cmp data/semble-urls.txt data/restored/semble-urls.txt
```

With no `-o`, creation uses a timestamped file in the source directory's `backups/` subdirectory. A `.tar.gz` suffix selects gzip. Each archive contains a manifest with SHA-256 hashes, the JSONL file and the matching one-URL-per-line list. The map, model weights and embedding caches are separate. Inspection reads the manifest. Verification also checks every member, the record schema, URL ordering and agreement between the two files. Restore stages a verified copy first. Use a new destination or supply `--force` to replace existing export files.

### Make a fresh backup

```sh
./run export --strict --output-dir data/current --backup data/backups/current.tar.zst
./run backup verify data/backups/current.tar.zst
```

The exporter uses two concurrent requests by default, shares rate limit cooldowns between workers and caches repairs for tied rows at page boundaries. With `--backup`, it verifies the staged archive before replacing the finished files. Use `--resume` after an interrupted export. For a fresh backup, omit it. Strict mode checks the number of unique URLs against the final page's total. It cannot detect all metadata changes or guarantee a single moment in time from a moving search API.

### Include or replay the page checkpoints

```sh
./run backup create --source data/current --include-pages -o data/backups/with-pages.tar.zst
./run backup restore data/backups/with-pages.tar.zst -o data/recovered
./run export --from-cache --strict --cache-dir data/recovered/pages --output-dir data/replayed
cmp data/recovered/semble-links.jsonl data/replayed/semble-links.jsonl
```

Page backups also include `pages/overlaps.json` when needed. Use `--skip-pages` on restore to extract only the finished index. Replay requires a complete page set, including any needed boundary repairs. The compact backup can restore the finished index directly even if all checkpoints are gone.

## Download public records

[@flo-bit.dev's December 7 post](https://bsky.app/profile/flo-bit.dev/post/3n43gcucsn22i) describes [Alluvium](https://github.com/flo-bit/alluvium), a public bulk export service. The [author's follow-up](https://bsky.app/profile/flo-bit.dev/post/3n43gcugevc2i) describes the prototype's availability and snapshot lag. Its [API documentation](https://github.com/flo-bit/alluvium/blob/master/docs/api.md) covers supported collections, compression, the completion marker and replay timestamps.

```sh
raw=data/backups/semble-records-20261227.jsonl.zst
./run records fetch -o "$raw"
./run records verify "$raw"
./run records inspect "$raw" --json
```

Use a new filename for each snapshot. Keep the adjacent `.meta.json` with the compressed archive. Verification reads the entire stream and checks it against the saved hashes when present. Inspection only reads the metadata. The final JSON line contains `end`, `records`, `cursor` and `time_us`. The latter is the last event observed by the snapshot. The service's internal cursor identifies the snapshot. It cannot be used as a Jetstream timestamp.

Alluvium groups public records by AT Protocol collection across repositories. To fetch a specific type, pass its exact [lexicon identifier (NSID)](https://atproto.com/specs/nsid). The service accepts up to 100 types per request. With no explicit output path, a custom selection goes under `data/records/` so it cannot replace the default seven-type snapshot. These examples download collection definitions alone, then URL and note cards together with connections.

```sh
./run records fetch --collection network.cosmik.collection -o data/backups/definitions.jsonl.zst
./run records fetch --collection network.cosmik.card --collection network.cosmik.connection \
  -o data/backups/cards-and-connections.jsonl.zst
```

The default request includes the seven production types below. [The service catalog](https://backfill.atmo.tools/collections) lists each available NSID and its count. The service excludes some namespaces including `app.bsky.*`. Public records can contain personal notes, follow relationships, unmoderated content and items deleted since the snapshot. Keep the raw archive private. It contains references to media, without the media bytes.

## Rebuild a URL index offline

```sh
./run index-records "$raw" --compare data/semble-links.jsonl
./run build --input data/atproto/semble-links.jsonl -o data/atproto \
  --html data/atproto/explore.html --guide subjects.json --offline
```

Omit `--compare` if you have no Semble API export. The map build assumes the CPU models have already been downloaded with `./run models`. The default output directory keeps the original map and data intact. Look in `data/atproto/source.json` for hashes, record counts and exact URL overlap. The derived index contains only [URL cards](https://github.com/cosmik-network/semble/blob/8c3c9504c69b73c05f31a5f6be9a313efcfb99da/src/modules/atproto/infrastructure/lexicons/card.json). A URL attached to a note does not count as a save.

URLs are trimmed and compared exactly, preserving case, parameters and fragments. Each saving repository counts once per URL. Metadata uses the most recently observed nonempty value of each field. Each [connection](https://github.com/cosmik-network/semble/blob/8c3c9504c69b73c05f31a5f6be9a313efcfb99da/src/modules/atproto/infrastructure/lexicons/connection.json) counts once for each distinct endpoint URL, including endpoints resolved from card URIs. Missing connection records produce zero counts. These derived counts can differ from Semble's application view.

### Find and export a named Semble collection

A Semble collection is a curated list identified by a record URI. Use the full record export above so membership, removals and referenced cards are available. Look up the name and copy the matching URI, since names can repeat.

```sh
./run index-records "$raw" --find-collection 'building atproto apps'
./run index-records "$raw" \
  --collection-uri 'at://did:plc:6z5botgrc5vekq7j26xnvawq/network.cosmik.collection/3mcj36cvggn2l' \
  -o data/atproto/collections/building-atproto-apps
```

By default each filtered result has its own directory under `data/atproto/collections/`. The converter joins [links](https://github.com/cosmik-network/semble/blob/8c3c9504c69b73c05f31a5f6be9a313efcfb99da/src/modules/atproto/infrastructure/lexicons/collectionLink.json) by URI so an edit to a card or collection does not break the reference. It applies [owner removals](https://github.com/cosmik-network/semble/blob/8c3c9504c69b73c05f31a5f6be9a313efcfb99da/src/modules/atproto/infrastructure/lexicons/collectionLinkRemoval.json). For closed collections it accepts links from the owner and currently listed collaborators. Membership is reconstructed from the current snapshot, so past permissions may have differed. The report counts unresolved and non-URL references. Save and connection counts still use the full archive.

## Results on December 27, 2026

### Semble API

A fresh request for every page with two workers took 339.6 seconds over the network. The API reported 96,465 distinct URLs in 965 pages. Five boundaries had repeated entries. Shifted requests recovered 14 missing items. The compact backup was 15,530,028 bytes. Including the pages and repairs brought it to 34,471,530 bytes. Both restored the same finished files byte for byte. All 965 restored pages and the recovery file matched the originals. In a separate environment with only the nine snapshot packages installed, offline replay plus creating and verifying a new compact backup took 1.77 seconds.

An earlier test resumed a copy of the previous snapshot and produced a backup in 6.59 seconds. **All URL strings matched the fresh run, but 22 records still had older metadata or counts.** The fresh run is the one to use for updated content.

| API snapshot | Distinct URLs | JSONL SHA-256 |
| --- | ---: | --- |
| Original map | 96,397 | `b0a61157b27ff4e7ce1174d47db6ec9638618183eee289b3509ef7e90abaa85b` |
| Fresh scan | 96,465 | `db80214654c0f8adbcfef34d50d59125d3594896bccab1e3c2bbc4445a86ef18` |

### Alluvium

Alluvium snapshot `231605300` had a last observed event at 00:07:10 UTC. One request downloaded 39,214,778 bytes. The local downloader finished transfer and verification in 2.25 seconds on this machine. A separate download matched the compressed bytes exactly. All 188 Zstandard frames decoded successfully, and all seven counts matched the catalog for that snapshot.

| Record type | Records |
| --- | ---: |
| `network.cosmik.card` | 122,241 |
| `network.cosmik.collectionLink` | 101,841 |
| `network.cosmik.follow` | 16,123 |
| `network.cosmik.connection` | 16,110 |
| `network.cosmik.collection` | 5,913 |
| `network.cosmik.collectionLinkRemoval` | 8 |
| `network.cosmik.annotation` | 1 |
| **Total** | **262,237** |

Of the cards, 98,042 were URL saves, 24,190 were notes and nine used other or legacy forms. The URL saves produced **73,966 distinct URLs**. Reconstructing that index, verifying the archive and comparing it to the fresh scan took 2.46 seconds offline.

| Reference | Shared URLs | Only in the API index | Only in Alluvium |
| --- | ---: | ---: | ---: |
| Original map | 72,678 | 23,719 | 1,288 |
| Fresh scan | 72,740 | 23,725 | 1,226 |

The captures represent different times and indexing rules. The intersection covers 75.4% of the fresh API index. This measures exact URL overlap between the snapshots. It does not establish how many URLs should be live on Semble today.

The example named collection produced 82 distinct URLs from 82 links. A separate CPU map built from the full derived index in 33.7 seconds with cached local models. The map contains 14 subjects, 82 branches and 456 detailed topics.

Six detailed topics once shared the extracted heading “Profile Did · Bsky App”. Most of those links lack titles or descriptions. Their new headings give the number of distinct Bluesky profile paths found in post URLs. For example, “Bluesky posts · 84 profiles” has 232 post links among its 273 URLs. A handle and a DID may refer to the same person, so the count describes the addresses in this snapshot. No identity lookup is performed. All 456 detailed headings in this map are distinct.

### Local speed measurements

The [replay benchmark](benchmarks/snapshots.py) served the same 96,397 rows to the original and updated exporters through an in-process HTTP mock. Both received the older `urls` response shape that the original supports. The live API now returns `results`. Each exporter produced the same JSONL hash. Only the updated implementation writes resumable checkpoints and escapes literal line breaks in the one-URL-per-line file.

These are median seconds across five alternating runs on a Ryzen 9 3900X. They exclude interpreter startup, fixture preparation and the network. The write step is part of total export time. The [individual measurements](benchmarks/snapshots.json) include input hashes.

| Local operation | Median time |
| --- | ---: |
| Original export | 1.57 s |
| Updated export including checkpoints | 0.79 s |
| Write both output files, original → updated | 1.08 s → 0.16 s |
| Replay local checkpoints | 0.40 s |
| Create a compact Zstandard backup | 0.59 s |
| Verify the backup | 0.31 s |
| Restore and verify | 0.33 s |

To repeat with a saved URL index, run the following from the checkout.

```sh
mkdir -p .local
git show 2063950:export_semble.py > .local/upstream-export.py
./run dev python -m benchmarks.snapshots --upstream .local/upstream-export.py --runs 5
```
