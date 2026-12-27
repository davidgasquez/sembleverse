# Sembleverse

[**Open the live map**](https://davidgasquez.github.io/sembleverse/) · [Download the latest ZIP](https://davidgasquez.github.io/sembleverse/sembleverse.zip) · [Try DuckDB](https://davidgasquez.github.io/sembleverse/#link=30196)

Explore public [Semble](https://semble.so) links as an offline, zoomable map. Each dot is a link. Click a subject to open its subtopics, zoom to reveal individual titles, then follow a link's eight closest neighbors.

[![Sembleverse showing a nested atlas of the public Semble link index](docs/atlas.png)](https://davidgasquez.github.io/sembleverse/)

The [nightly build](https://github.com/davidgasquez/sembleverse/actions/workflows/pages.yml) refreshes the map and ZIP together. [Snapshot details](https://davidgasquez.github.io/sembleverse/snapshot.json) include the last successful build time, record counts and SHA-256 checksums.

**To browse offline**, extract the ZIP and open `index.html` in a browser with JavaScript enabled. A local build produces `explore.html`. Each file includes both layouts, the topic tree, searchable text and all recommendations. It needs no server, account, model or internet connection. Visiting a destination opens its website.

The map is interactive while search starts up. On a phone, drag or pinch anywhere on the map, including a label. Tap **List** to browse the numbered topics and **Map** to return. On small screens the map can show just the numbers. If your file manager only shows a preview, open the file in a full browser.

Try searching for `duckdb.org` and selecting the homepage in the results. Follow a recommendation or select **Show on map** to see how they are arranged. Then switch to **PaCMAP** to compare the same links in the continuous layout.

[Phone map](docs/phone.png) · [Search results](docs/phone-search.png) · [Reading a link](docs/reading.png) · [PaCMAP](docs/pacmap.png) · [Research and measurements](RESEARCH.md)

## Choosing a build

On a snapshot of **96,397 public links**, both modes produced one portable HTML file. The CPU preset is the quickest way to explore a fresh export. The quality preset found more same-collection links on other sites and produced more descriptive headings.

| Preset | Fresh build | Cached rebuild | Subjects → branches → topics | HTML |
| --- | ---: | ---: | ---: | ---: |
| CPU | 37.9 s | 0.23 s | 14 → 103 → 559 | 20.0 MB |
| Quality | 384.1 s | 0.24 s | 14 → 81 → 442 | 20.1 MB |

The hierarchy and HTML size describe the published files. Regenerating the local names can change the intermediate branches. See [the fresh build and the saved map](RESEARCH.md#full-offline-runs) for the comparison.

The original code took 466.1 s on this input with numbered placeholders for its external naming step. Fresh measurements exclude downloads, the export and dependency installation. They use a Ryzen 9 3900X and, for the quality and original builds, an RX 7900 XTX. Cached times are median wall times across five verified repeats. See the [experiment report](RESEARCH.md#full-offline-runs) for the comparison conditions and [retrieval results](RESEARCH.md#same-collection-recommendations).

## Build a map

Use the [uv](https://docs.astral.sh/uv/) command and a POSIX shell. Run these commands from the checkout. The launcher installs a locked Python environment here and keeps its downloads, models, temporary files and caches in this directory.

The following commands replace the standard export and map. If you already have a quality build, see [how to keep separate versions](#variants-and-incremental-builds).

```sh
./run export --strict
./run build
```

The first command downloads public URL metadata from Semble. It never crawls the linked sites. The second fetches two small Blink models ([multilingual](https://huggingface.co/minishlab/blink-multilingual-64M) and [English](https://huggingface.co/minishlab/blink-8M)), combines their centered CPU embeddings, extracts topic names from recurring phrases and writes `explore.html`. No GPU or llama.cpp installation is required for this mode.

Both presets organize the standard Semble export under [14 editable subjects](subjects.json). The graph determines the detailed communities. Use `--guide -` to learn the entire hierarchy from the data, or `--guide my-subjects.json` to supply a different set of headings and descriptions.

If the export stops midway, run `./run export --resume --strict`. For a new snapshot, omit `--resume`. Semble's live count can change during pagination. Strict mode preserves the previous finished export if the count differs. Without `--strict` small differences produce a warning.

### Back up the URL index or fetch raw records

Pack the current map input, verify it offline and restore it into a new directory. These commands need no ML dependencies or model weights.

```sh
./run backup create -o data/backups/semble-export.tar.zst
./run backup verify data/backups/semble-export.tar.zst
./run backup restore data/backups/semble-export.tar.zst -o data/restored
```

To refresh and back up the API index in one step, run `./run export --strict --backup data/backups/fresh.tar.zst`. Use a new filename for each backup. To replay saved pages without HTTP requests, use `./run export --from-cache --strict`.

[Alluvium](https://backfill.atmo.tools) can fetch seven public Semble record types in a single request. The raw snapshot includes notes and follows. Its URL coverage differs from Semble's search API, so the derived index defaults to a separate directory.

```sh
./run records fetch -o data/semble-records.jsonl.zst
./run records verify data/semble-records.jsonl.zst
./run index-records data/semble-records.jsonl.zst --compare data/semble-links.jsonl
```

The [backup guide](BACKUPS.md) includes export times, coverage checks, single-lexicon downloads and examples of extracting a named Semble collection.

### GitHub Pages

The [Pages workflow](.github/workflows/pages.yml) runs daily at **03:17 Europe/Madrid** on `main`. To refresh it manually, open [Nightly map](https://github.com/davidgasquez/sembleverse/actions/workflows/pages.yml) and choose **Run workflow** on `main`. GitHub can [delay scheduled runs and disable them after 60 days of repository inactivity](https://docs.github.com/en/actions/reference/workflows-and-actions/events-that-trigger-workflows#schedule).

Each run exports fresh public Semble metadata, verifies a temporary backup and runs both Blink models on the GitHub runner's CPU. It builds Atlas and PaCMAP, then checks the new map in Chromium, Firefox and WebKit. An incomplete export, fewer than 90,000 usable addresses or a failed check stops publication. The last successful site stays available. A separate job deploys through the `github-pages` environment and verifies all three live files against the build.

Only the filtered HTML, offline ZIP and snapshot details go to Pages. The raw export, backup, model weights and caches stay on the temporary runner. Keep a [local backup](BACKUPS.md) if you need to restore the full input. The public filter removes common access parameters, signed queries and tracking tags. It withholds local hosts, malformed URLs and opaque email redirects. Their positions and recommendations remain available. Some destinations may require a new access link.

The [original quality map](https://github.com/davidgasquez/sembleverse/archive/2acf727296c9dc69d3579cbb29dfc18d3b281f02.zip) remains available on `gh-pages`. The nightly build reads that fixed revision to preserve existing public link numbers. New addresses receive stable IDs. The [push and pull request checks](.github/workflows/test.yml) use the original map as a regression fixture.

To prepare a public copy locally, run `./run site` after building the map. This verifies the cached scene and records and writes `data/site/index.html`. For the complete bundle, run `./run site --bundle data/public` with a new directory. Add `--original path/to/original/index.html` to preserve the first edition's link numbers. Use only material already intended for public access. The filter cannot make private bookmarks safe to share.

### Higher quality

The quality preset adds [EmbeddingGemma](https://huggingface.co/ggml-org/embeddinggemma-300M-qat-q4_0-GGUF) for contextual similarity and [Qwen3.5 4B](https://huggingface.co/unsloth/Qwen3.5-4B-GGUF) for short topic names.

```sh
./run runtime vulkan
./run models --quality
./run build --quality --offline
```

The optional runtime helper installs a checksum-pinned [llama.cpp release](https://github.com/ggml-org/llama.cpp/releases/tag/b13723) inside `.local/llama/` on Linux x86-64. Choose `./run runtime cpu` for a CPU build. A working Vulkan driver is required for Vulkan acceleration. If you have a recent `llama-server` with Unix socket support on your PATH, skip the runtime helper. The local process runs only during inference and uses a private socket inside the checkout.

The CPU models take about 299 MB. The quality models take 3.3 GB including the CPU models. All inference runs on this computer. Only the export, package installation and initial weight or runtime downloads require internet. Supplying `--offline` to build, models or search keeps uv and the model loader offline. Each model file is checked against its pinned SHA-256 before use. Review the [model definitions](sembleverse/models.py) and their licenses before redistributing weights.

### Variants and incremental builds

```sh
# Keep a separate CPU atlas alongside the quality build.
./run build --offline -o data/fast --html data/fast/explore.html

# Keep a second quality map with graph communities at every level.
./run build --quality --guide - --offline -o data/discovered --html data/discovered/explore.html

# Keep the hybrid encoder and use only extracted phrases as labels.
./run build --model hybrid --labels terms --offline

# Try LocalMAP for the continuous projection and the atlas initialization.
./run build --quality --projection localmap --offline

# Embed a free-text query locally and score it against the entire snapshot.
./run search --quality --offline "community owned social networks" -k 5
```

A build replaces the HTML and analysis files at the selected destinations. Specify **both** `-o` and `--html` to keep multiple builds. Model weights are shared. Input text, model revision and stage settings determine cache reuse. A repeat build of the same snapshot only verifies outputs and repacks the page. A changed snapshot reuses unchanged input vectors and rebuilds the graph as needed. Use `--fresh` to recompute all stages or `./run build --help` for all options. Set `SEMBLE_THREADS` to control CPU parallelism.

## Read the map

- **Atlas** separates communities and packs subtopics into their parent. Nearby links within a subtopic tend to be similar. Space between groups serves readability.
- **Topics** opens the hierarchy. The numbers match the keys on the map. Hover over a row or focus it with the keyboard to preview its largest subtopics. On a phone, select a subject and tap the bar above the zoom controls to reopen its list.
- **PaCMAP** shows one continuous projection. The guide lines point to actual links in dense parts of each subject. Compare it with Atlas to spot bridges and overlapping subjects. All related links come from the original high-dimensional cosine scores.
- **Topic names** are suggestions. If at least half the links in a detailed topic lack a title and description, the panel shows the count. For a mix of sites with little text, the heading may describe a common URL pattern such as PDF files.
- **Search** matches words across titles, domains, URLs, description excerpts and topic names. **Related** expands the best text matches through the precomputed neighbor graph and removes direct matches. The command-line search embeds the query itself.
- Select a dot to read its metadata or open the original page. Follow the topic path above its title to browse any level. **Other sites** picks the closest result from each outside domain in the first 24 neighbors, up to eight links. This option appears when it gives a different, nonempty list.
- **Show on map** frames all search matches, filtered bookmarks or a link and its current recommendations. The percentage button resets the view to the entire map.
- Bookmark a result or use **Save** on a link card. In **Saved**, use **Copy links** or **Download .txt** before reloading or closing the tab. Both export the entire filtered list of valid web addresses, including results beyond the first page.
- Back restores recent list positions, expanded pages and map views. The URL fragment keeps the current topic, selection, layout, query and filter. Public link IDs follow the destination across nightly updates. Topic IDs, withheld cards and row numbers in independent local builds can change.

| Control | Action |
| --- | --- |
| Drag, scroll, pinch | Pan and zoom |
| Arrow keys on the map | Pan, with Shift for larger steps |
| Click a label | Enter a topic or open a link card |
| `/`, arrows, Enter | Search and choose a result |
| Esc | Step back or clear search |
| `+`, `-`, `0` | Zoom in, zoom out, fit the current view |
| `L`, `B`, `R`, `?` | Toggle labels, toggle sidebar, choose a random link, open help |

## Inputs and outputs

You can skip the export and supply `--input my-links.jsonl`. For custom inputs the CPU preset learns all levels automatically. The quality preset still uses the Semble catalog unless you change or disable it. Use one JSON object per line, at least two distinct URLs, and non-negative integer counts. Only `url`, `library_count` and `connection_count` are required.

```json
{"url":"https://example.org/article","title":"A title","description":"An excerpt","site_name":"Example","type":"article","library_count":1,"connection_count":0}
```

| Path | Contents |
| --- | --- |
| `explore.html` | Portable viewer, including the public link metadata |
| `data/semble-links.jsonl`, `data/semble-urls.txt` | Sorted URL snapshot and matching one-URL-per-line list |
| `data/semble-embedding.npz` | Atlas and continuous coordinates, hierarchy, nearest neighbors, cosine scores and input fingerprints |
| `data/cluster-labels.json` | Breadth-first topics, parent IDs, counts, terms, example row numbers and evidence for sparse or revised headings |
| `data/manifest.json` | Build options, checksums and stage timings |
| `data/cache/`, `data/pages/`, `data/models/` | Reusable vectors and predictions, export checkpoints and pinned weights |
| `web/`, `explore.template.html` | Browser sources, inlined by the publisher |

Row numbers are zero-based and refer to the JSONL order. Hierarchy columns use IDs local to each level. Add the sizes of the preceding levels to get the corresponding global topic ID in the labels file. Load arrays with `numpy.load(..., allow_pickle=False)`.

## Development and cleanup

```sh
./run dev ruff check
./run dev ruff format --check
./run test -q
```

The tests use small fixtures and, if present, the complete local viewer. By default they use Chromium on PATH or the copy installed with `./run dev python -m playwright install chromium`. To test across engines, install their local binaries and run the offline suite on a system with their shared libraries available.

```sh
./run dev python -m playwright install chromium firefox webkit
SEMBLE_BROWSERS=chromium,firefox,webkit ./run test -q tests/test_browser.py
SEMBLE_VIEWPORT_SWEEP=1 SEMBLE_BROWSERS=chromium,firefox,webkit ./run test -q tests/test_browser.py -k overviews_keep
```

The last command checks both overview layouts at 43 window sizes. It verifies that topic targets stay separate, show their text or an index key, and can be clicked at their center. The [accessibility audit](RESEARCH.md#repeat-the-accessibility-checks) exercises the topic list, search, reading and saved views with a local copy of axe-core.

Set `SEMBLE_VIEWER` to test a different generated file. The tests cover touch gestures, keyboard navigation, list restoration, bookmark export, complex text input, graphics loss, blocked workers, search and safe rendering of untrusted metadata. The viewer can use Canvas, decompress data in JavaScript and index on the page when browser features are unavailable. To skip WebGL, open the file with `#canvas=1` at the end of its address. See the [viewer notes](web/README.md) and [browser benchmarks](RESEARCH.md#offline-viewer).

To keep the map, copy just `explore.html`. To remove generated state, discard `data/`, `.local/`, `.venv/`, `.pytest_cache/`, `.ruff_cache/` and Python bytecode caches. These are all inside this checkout. Removing the entire scratch directory also removes the clone.

## License

The code is available under the [MIT License](LICENSE). The linked material and model weights have their own terms.
