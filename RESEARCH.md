# Building a faster Sembleverse

Experiments on 26–27 December 2026 using [the original commit](https://github.com/davidgasquez/sembleverse/tree/20639508f7e8683c5a1c49b45d75f62aa8e5b7af) and a single local snapshot. [Run the project](README.md) or inspect the [benchmark programs](benchmarks/).

## What I would run

- Use the **CPU preset** for quick updates, machines without a GPU and iteration on the interface. It uses two static encoders and extracted topic names.
- Use **`--quality`** for the map you plan to explore in depth. Contextual embeddings made same-collection links easier to find on a different website. Short, separately checked names help with navigation.
- Use **Atlas** to browse the hierarchy and **PaCMAP** to look across it. Treat the lines from a selected link as stronger evidence than the distance between two dots. The lines come from cosine neighbors in the full embedding space.

The **96,397-link** snapshot took **37.9 seconds** on CPU and **384.1 seconds** in quality mode. The upstream implementation took **466.1 seconds** on the same machine with its external `pi` call replaced by numbered headings. This is a conservative comparison for build time. The baseline does less labeling work. No bookmark text went to a remote model. See [the full timings](#full-offline-runs) and [measured values](benchmarks/results.json).

## Inputs and comparison conditions

The [Semble API](https://blog.cosmik.network/lab-notes-009-semble-api) had changed since the original exporter was written. Card search returned mixed `results` and needed a URL filter. Ascending update times still permit ties. The first pass through 964 pages produced 96,383 distinct URL strings. Refetching five overlapping boundaries at shifted page sizes recovered 14 more. The finished export matched the last reported count of **96,397**. This count check cannot guarantee a transactionally consistent view of a live feed.

The sorted JSONL file has SHA-256 `b0a61157b27ff4e7ce1174d47db6ec9638618183eee289b3509ef7e90abaa85b`. There are 8,702 records without a title, including 8,586 with neither title nor description. Some communities therefore describe a website, a language or an address pattern. The source metadata is unverified. An entry on the map says nothing about whether the page still exists or its claims are correct.

I tested on an AMD Ryzen 9 3900X, 32 GiB of RAM and a Radeon RX 7900 XTX with 24 GiB VRAM. Both pipelines ran on Linux with Python 3.12.16, [locked dependencies](uv.lock) and local weights. Upstream declares Python 3.13. Its benchmark adapter changes only the Hugging Face model argument to point to the identical local GGUF. Upstream `llama-embedding` was built from [b10242](https://github.com/ggml-org/llama.cpp/tree/b10242) in both CPU and Vulkan configurations. The new GGUF path uses [llama-server b13723](https://github.com/ggml-org/llama.cpp/releases/tag/b13723) over a local Unix socket. Differences in runtimes, text preparation and batching are part of the measured implementations.

## Embeddings

[MTEB](https://arxiv.org/abs/2210.07316) and [MMTEB](https://arxiv.org/abs/2502.13595) cover different retrieval, clustering and language settings. A single overall ranking would hide the tradeoffs here. The candidate set spans CPU lookup tables, an int8 transformer, three Q8 GGUF models and the same quantized Gemma weights used by upstream. The selection criteria were inference on one desktop, time to embed the whole snapshot and the ability to find related bookmarks on a different website.

[Model2Vec](https://github.com/MinishLab/model2vec) makes short-text embedding inexpensive through static token vectors. The two Blink models have different strengths. For the fast preset, append the host and decoded path to the cleaned text and center each model's vectors on the corpus. Normalize each component and concatenate with equal weights. On the 160-collection development sample, adding this URL context and centering improved cross-site precision at ten from 17.84% to 19.10%. [EmbeddingGemma](https://arxiv.org/abs/2509.20354) adds context to disambiguate short titles and supports smaller representations. The original model remained useful even against newer alternatives.

The hybrid uses the whole 768-dimensional Gemma vector with the clustering prefix, title, description, site and host/path data truncated to 440 UTF-8 bytes. The two 256-dimensional Blink encoders use the uncentered, cleaned text vectors in this preset. Cleaning removes repeated descriptions and social bylines. The resulting 1,280-dimensional hybrid vector is the normalized concatenation of the two unit Blink vectors and twice the unit, corpus-centered Gemma vector. For ordinary nonzero inputs, a dot product weights Gemma by two thirds and each Blink model by one sixth. The compact variant uses the first 256 Gemma dimensions on the cleaned text and assigns them half the cosine weight.

### How long does embedding take?

Three runs rotated the order of the encoders on exactly the same 4,096 randomly selected records. Measurements include local model setup and shutdown, inference and combination. The input file was parsed and boilerplate counts computed beforehand. Downloads, graph construction, projection and labeling are excluded.

| Encoder | Hardware | Median wall time | Links/s |
| --- | --- | ---: | ---: |
| Original EmbeddingGemma CLI | Vulkan | 14.36 s | 285 |
| Hybrid | CPU + Vulkan | 10.48 s | 391 |
| Fast | CPU | 0.77 s | 5,342 |

A separate CPU-only run of the original encoder took 140.6 seconds for 4,096 records. The matched Vulkan comparison gives **1.37×** for the quality encoder on the small sample. The complete snapshot took **238.8 seconds** for the original embedding stage and **199.6 seconds** for the hybrid. Setup and output costs scale differently. Use the complete measurements for planning. See [the timing harness](benchmarks/speed.py).

### Does the embedding capture meaning?

I used two retrieval tasks. The first retrieves a description given just the title. Titles had to be 20–120 characters and descriptions 80–400, each unique ignoring case. Literal containment in either direction was excluded. After setting aside an initial 1,024-pair pilot, four disjoint pools of 1,024 pairs were scored separately and averaged. All encoders saw the same plain titles and descriptions with their configured task prefixes. Centering used only the candidate descriptions. Ties receive the worst tied rank.

| Local encoder | Top 1 | Top 10 | Mean reciprocal rank |
| --- | ---: | ---: | ---: |
| Original Gemma, CPU | 65.65% | 83.37% | .719 |
| Original Gemma, Vulkan | 65.75% | 83.37% | .720 |
| [Blink multilingual 64M](https://huggingface.co/minishlab/blink-multilingual-64M) | 58.11% | 75.81% | .643 |
| [Blink English 8M](https://huggingface.co/minishlab/blink-8M) | 59.42% | 76.12% | .655 |
| Fast, both Blink models | 62.96% | 79.91% | .691 |
| [Granite multilingual 97M r2](https://huggingface.co/ibm-granite/granite-embedding-97m-multilingual-r2), AVX2 int8 | 60.89% | 77.51% | .667 |
| [Qwen3 Embedding 0.6B](https://arxiv.org/abs/2506.05176), Q8 | 58.35% | 79.00% | .655 |
| [Jina v5 nano](https://huggingface.co/jinaai/jina-embeddings-v5-text-nano-clustering-GGUF), clustering Q8 | 39.53% | 55.20% | .451 |
| [Jina v5 small](https://huggingface.co/jinaai/jina-embeddings-v5-text-small-clustering-GGUF), clustering Q8 | 57.23% | 76.68% | .642 |
| Gemma through the new server | 65.67% | 83.33% | .719 |
| Compact | 72.95% | 87.50% | .783 |
| **Hybrid** | 72.92% | 87.84% | .784 |

This is a test of short paired metadata with clustering-oriented settings. It rewards lexical overlap and excludes sparse records. The rankings are specific to these prompts, data, pooling settings and quantizations. In particular, Jina's clustering variants were measured as shipped, with last-token pooling. Those weights have noncommercial terms and are optional.

### Same-collection recommendations

For the second test, the target was another link in the same human-curated public collection. A development sample of 3,420 links from 160 collections put the compact variant at 62.00% for top-ten hits, versus 62.09% for upstream. Restoring site and path clues for Gemma and keeping all dimensions gave 63.99%.

I then collected a **separate set of 3,121 links across 156 collections**, excluding every URL in the development sample. The collection sampler accepts one collection per author within each sample, 12–80 cards reported by Semble and 10–30 distinct usable URLs. Authors can recur between samples. No collection title or membership goes into the encoder.

Each link ranks the other links within this second set. Exclude the same cleaned text, the same hostname after removing `www.`, and queries with no remaining positive. This leaves 2,849 queries. Related articles can occur in different collections, so the task understates some useful recommendations. The result also depends on the sampled pool and should not be read as a whole-map hit rate.

| Encoder | Hit at 1 | Hit at 10 | Precision at 10 | nDCG at 10 |
| --- | ---: | ---: | ---: | ---: |
| Original, CPU | 40.68% | 67.95% | 27.21% | .3012 |
| Fast | 33.66% | 61.14% | 21.96% | .2446 |
| New Gemma alone | 41.38% | 67.32% | 27.08% | .3022 |
| Compact | 42.23% | 68.66% | 28.43% | .3143 |
| Hybrid | 41.52% | 69.22% | 29.21% | .3200 |

Hit at ten asks whether at least one match appeared. Precision counts how many slots it earned. Normalized discounted cumulative gain (nDCG) also rewards high ranks. The paired bootstrap resampled whole collections 5,000 times. Against the original, the difference for hybrid precision was **+2.00 percentage points** (95% interval +1.27 to +2.74) and for nDCG it was **+0.0188** (+0.0117 to +0.0258). The hit-at-ten difference of +1.26 points has an interval of −0.22 to +2.86. The interval includes zero, so the change in hit rate is inconclusive.

### What happens when searching all 96,397 links?

The same 2,849 eligible queries were also scored against the entire snapshot, using the actual full-build vectors from all three runs. This uses exact cosine ranking and removes identical cleaned text and same-host candidates as before. The test only credits the sampled collection memberships. With many more unjudged candidates, even a useful link can be counted as a miss.

| Encoder | Hit at 1 | Hit at 10 | Precision at 10 | nDCG at 10 |
| --- | ---: | ---: | ---: | ---: |
| Original, Vulkan | 16.18% | 34.85% | 9.63% | .1104 |
| Fast | 11.37% | 27.17% | 7.31% | .0824 |
| Hybrid | 16.43% | 36.82% | 10.47% | .1179 |

Across the whole corpus the difference in hit rate at ten was **+1.97 percentage points** (95% interval +0.77 to +3.21). The difference in precision at ten was +0.84 points (+0.45 to +1.24).

A separate check reads the default eight recommendations directly from each finished build. It uses all 3,121 sampled links and allows same-site matches, just as the viewer does. The original viewer uses approximate neighbors and the two new viewers use exact ones. These figures describe what people encounter on a card.

| Viewer | Hit at 8 | Precision at 8 |
| --- | ---: | ---: |
| Original, Vulkan | 44.28% | 16.77% |
| Fast | 37.94% | 13.74% |
| Hybrid | 45.72% | 17.66% |

The **Other sites** control appears on 74,607 quality cards. Of the 11,087 cards whose eight nearest links have no outside host, 5,038 gain one when looking out to 24 neighbors. This option takes at most one result per outside hostname. The [full-index audit](benchmarks/corpus.py) compares both recommendation lists for every card with the stored neighbor matrix.

### Three cards worth trying

These are observations about the [original quality map](https://github.com/davidgasquez/sembleverse/archive/2acf727296c9dc69d3579cbb29dfc18d3b281f02.zip), chosen after inspecting it. Add the fragment to that viewer URL, or search for the domain. The nightly CPU build preserves these public link IDs while recommendations and topic assignments can change.

- **DuckDB** (`#link=30196`) has an informative description. DBeaver, SQL Workbench and a DuckLake architecture article are its three nearest links. Upstream also found those three, in a different order. The fast preset kept DBeaver but missed the other two in the first eight.
- **Observable Plot** (`#link=50174`) illustrates the source filter. Four of the eight closest links are also on Observable. *Other sites* keeps the GitHub project and D3, then reaches tools including Sigma.js.
- **OpenAlex** (`#link=50927`) has a one-word title and no description. Its API documentation ranks third, behind two unrelated projects whose names also start with “Open”. The detailed topic for this card was assigned from address patterns because the group had very little text.

## Graph and hierarchy

The original ran PCA, UMAP for the display, another UMAP for HDBSCAN, then a separate approximate neighbor search. The replacement shares one 24-neighbor cosine graph across projection, clustering and recommendations. [Faiss IndexFlatIP](https://github.com/facebookresearch/faiss/wiki/Faiss-indexes) performs an exhaustive search over unit vectors in tiles. Memory stays bounded without a 96,397-square distance matrix. Computation time still grows quadratically. When doubling the corpus, budget for about four times as many pair comparisons.

The first twelve neighbors contribute edges whose weights depend on similarity to the query. A cap limits the influence of near duplicates. Reciprocal votes contribute twice. [Leiden](https://arxiv.org/abs/1810.08473) finds fine communities on that graph. Small groups attach by centroid similarity. Repeated contractions retain self-loops and allow coarser cuts without splitting an existing leaf. Attaching tiny groups by centroid can create disconnected pieces. The unguided quality run gave **13 → 73 → 442** groups. With the same vectors, upstream found 27 flat groups and assigned 51,265 density outliers to centroids. Its separate end-to-end run on the original Gemma embeddings produced 24 groups and assigned 44,590 density outliers to their nearest cluster centroid. The [Toponymy clusterer guide](https://toponymy.readthedocs.io/en/latest/clusterers.html) describes other ways to obtain several levels of detail.

The full graph also supports a controlled comparison of neighbor search. The upstream NN-Descent step recovered 98.29% of exact top-eight IDs in 11.3 seconds. [HNSW](https://arxiv.org/abs/1603.09320) with 24 graph connections, construction breadth 80 and search breadth 96 took 28.6 seconds including insertion. It recovered 98.64% at eight and 98.40% at 24. Exact search took 32.8 seconds for 24 neighbors per link. Tied scores can return different IDs. At this scale HNSW saved little wall time, and the original approximate step returned a third as many neighbors per query. This project pays for the exact graph once and reuses it across stages.

The optional [catalog](subjects.json) changes the upper levels. Each subject is represented by its heading, description and comma-separated examples. The closest matches to a leaf's label, document centroid and keyphrases contribute 55%, 30% and 15%. Votes from graph edges between communities smooth ambiguous assignments. Ward clustering inside each section combines centered document centroids, heading vectors and a weaker prior for the original Leiden branch. Every leaf remains intact. These broad subjects are an editorial choice. Use `--guide -` to see the graph's own organization.

### How the partitions compare

For the same hybrid vectors, I measured the fraction of eight-neighbor edges that remain in the same group, then compared each partition of the 3,121 validation links against their public collection IDs using [adjusted mutual information](https://scikit-learn.org/stable/modules/clustering.html#mutual-information-based-scores). This discounts agreement expected from random assignments with the same cluster sizes. A collection can span subjects and one subject can span many collections. Neither measurement directly measures the usefulness of a heading.

| Partition | Groups | Links per group | Neighbors in group | Collection agreement |
| --- | ---: | ---: | ---: | ---: |
| Upstream, flat | 27 | 1,385–7,317 | 69.88% | .333 |
| Leiden, broad | 13 | 645–13,747 | 86.38% | .285 |
| Published, subjects | 14 | 3,310–14,209 | 84.41% | .303 |
| Leiden, middle | 73 | 141–3,345 | 80.77% | .385 |
| Published, branches | 81 | 126–3,089 | 79.27% | .386 |
| Shared leaves | 442 | 36–836 | 75.27% | .410 |

Large groups have an inherent advantage on edge retention. The catalog trades some graph cohesion for consistent headings across snapshots. Compare cuts of similar size and inspect the underlying links before interpreting a category as a coherent topic.

I also built the [fully learned map](docs/learned.png) by passing `--guide -`. Its 13 subjects include “Decentralized social networks” and “Latin American Current Events”. Some headings combine very different themes, such as “Current Events and Science”. The [guided map](docs/atlas.png) uses shorter, more predictable headings for browsing.

The published guided and unguided quality maps have identical leaf memberships, PaCMAP coordinates, neighbor IDs and cosine scores. The chosen leaf names matched in 439 of 442 cases. The three differences come from how the candidate headings are scored. The vectors used to select names are centered over the set of phrases, which changes slightly when catalog descriptions are included.

## Labels

[BERTopic](https://arxiv.org/abs/2203.05794) uses class-level word statistics to characterize a cluster. [TopicGPT](https://aclanthology.org/2024.naacl-long.164/) explores language models for topic construction. [Toponymy](https://toponymy.readthedocs.io/en/stable/how_toponymy_works.html) combines hierarchical clustering, examples, distinctive phrases and language models. I used those ideas to separate decisions about **membership**, **wording** and **navigation**. Neither an LLM nor the 14 subject names determines which links belong to a leaf.

1. Count words and contiguous two-word phrases once per document. Rank by document support, inverse corpus frequency and lift inside the group. Suppress overlapping terms, common boilerplate and variants such as plurals. Use the short extracted names for the CPU map, subject to the sparse-data rule below.
2. For the quality preset, give the local [Qwen3.5 4B](https://huggingface.co/Qwen/Qwen3.5-4B) model one topic per prompt when there is enough evidence. Include up to four diverse central titles, other seeded examples up to eight, nine keyphrases and major source shares. Request two English headings under a JSON schema. Four local slots process independent requests. Evidence and model revision key the prediction cache.
3. Filter malformed proposals. Discount names that also fit the five most similar competing groups. Give an alternative a chance when two adjacent capitalized words in a proposal are both rare in the full group. Resolve duplicate headings where the second option permits it. Retain the extracted name if necessary.
4. Name branches from the chosen child names and link shares. Only sections that share a heading with another section or a direct child receive a second request. Ask for two alternatives and exclude names already used on this level or by the children. If a collision remains between branches, fall back to terms and a numeric suffix as needed. The guide supplies root names. In unguided mode the same bottom-up procedure names the roots.

### When a topic has little text

In 39 leaf groups, at least half the links lack both a title and a description. Their topic panels show how many links have neither. A recurring website can still be a useful clue. For groups with at least twelve links where no single host accounts for 20%, the labels come directly from repeated address patterns. This applied to **17 groups** covering 4,457 links in the quality map. All three methods in the following comparison use the same address headings for those groups.

Count homepage paths, file extensions, domain endings other than `.com` and individual address words. Ignore credentials, query strings and fragments. Homepages need 30% support. Endings and extensions need 25%. A word must occur in at least 20 links, at least a fifth of the group and on three or more hosts. Use the two most common qualifying patterns, with a generic fallback if none qualify. These thresholds are heuristics.

An earlier trial called a 698-link group “joplin notes” after a single address. There were 455 links without either piece of descriptive text, spread across many different sites. The new name, “Homepages”, reflects 338 addresses without a path. Page type can be more reliable than an inferred subject for such groups.

For extracted headings containing a raw Bluesky identifier or a repeated profile path, I check the URLs after fixing the grouping. If at least 12 links and at least 60% of the group point to Bluesky posts, the label gives the number of distinct profile paths. Otherwise, when there are post URLs and descriptive terms, I use the terms left after removing identifiers. The rule leaves user-specified headings and generated names alone. It changed two headings in the CPU map and 17 in the [raw-record map](BACKUPS.md). It left both quality maps unchanged.

### A check independent of the naming models

I used a different local encoder, Granite, to identify the heading of each topic among 442 possible names. I excluded the representative records and all titles given to Qwen, then sampled 12 links per topic. Granite embedded the first 200 characters of each of these 5,304 cleaned records. The centroid query uses the normalized mean of the sampled document vectors in a group. To keep dynamic int8 rounding consistent, the evaluator encoded the document set once in a fixed order and each heading individually. A tied result gets the worst tied rank.

| Heading method | Unique names | Document top 1 | Document top 10 | Centroid top 1 | Centroid top 10 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Extracted terms | 441 | 25.02% | 48.91% | 49.77% | 74.89% |
| Qwen3.5 0.8B | 441 | 25.13% | 51.07% | 54.30% | 82.58% |
| Qwen3.5 4B | 442 | 27.19% | 54.66% | 62.22% | 88.01% |

The small [0.8B variant](https://huggingface.co/Qwen/Qwen3.5-0.8B) took 73.4 seconds to name the hierarchy and changed 361 of the 442 leaf headings. The 4B run used for the published headings took 131.4 seconds and changed 425. Both times include selecting proposals, matching the catalog and writing branch names. Both variants received identical leaf examples, and both can retain the original extracted wording. The independent heading scores, including the terms baseline, are calculated on the same leaves from the hybrid embedding. The 4B model justifies its extra time for the quality map on this test.

The second pass changed 13 of 81 branch headings. This left 81 distinct branch names. On the same sample, the evaluator picked the right branch for 15.71% of individual documents both before and after revision. Revising these headings removed duplicates without changing this score. These figures are for a smaller set of choices and cannot be compared directly with leaf scores.

These are automatic checks of distinguishability. The groups, terms and centroids were fitted to the whole dataset, including these records. There was no human rating study. Site templates, missing text, multilingual content and minority subtopics can still mislead the model. In an earlier trial, a proposed heading emphasized a developer whose name occurred in only 16 of 703 links. This motivated the check on rare names. Inspect the representative links and terms alongside a label.

### What the names get right and wrong

The final map separates two branches initially called “Software updates”. **Application maintenance** contains mostly Claude Code updates plus Node.js and PHP patches. **Platform updates** covers Windows, Google Cloud and Dropbox.

Unique names can still be hard to tell apart. I compared the case-folded names of all 251 pairs of branches that share a subject using Python’s `difflib.SequenceMatcher`. One pair scored at least 0.85, **Development Tools** and **Developer Tools**. The first includes SQL tools and API documentation. The second includes personal sites, Cloudflare and WordPress. A blanket rule against similar strings would also flag meaningful distinctions among the detailed topics, including Rust versus Go programming and Japanese versus Czech domain endings.

## Mapping the embeddings

[PaCMAP](https://jmlr.org/papers/v22/20-1061.html) balances nearby, mid-near and far example pairs over several optimization phases. [LocalMAP](https://arxiv.org/abs/2412.15426) adjusts neighborhood structure during optimization. I tested both with the same initial locally rescaled neighbor candidates, seven near pairs per point, a PCA initialization and 55, 55 and 120 iterations. The comparison uses the upstream UMAP settings. The results describe these configurations on these embeddings.

The default **Atlas** view takes inspiration from [hierarchical neighbor maps](https://arxiv.org/abs/2203.12997) and [multiscale embedding exploration](https://arxiv.org/abs/2306.09328). It is a custom layout. Starting from the PaCMAP medians, pack sibling groups inside their parents and relax collisions. Then refine the neighborhoods of all leaf groups simultaneously with four near and eight far pairs per link, no between-leaf edges, and 110 final-phase PaCMAP iterations. Scale the local point clouds into their groups and apply a small seeded offset so near duplicates remain individually selectable.

The table compares the ten nearest displayed points with ten exact embedding neighbors, excluding the query. The second measure asks whether a random anchor sees the same ordering of two other points in the original and the displayed spaces. It uses 65,536 seeded draws before dropping repeated indices and near ties in the original space. Chance is around 50%. Both measurements use the generated floating-point coordinates before browser quantization.

| Layout | Recall of 10 neighbors | Triplet agreement |
| --- | ---: | ---: |
| Upstream UMAP | 7.56% | 62.64% |
| PaCMAP | 10.94% | 62.78% |
| LocalMAP | 15.02% | 61.12% |
| Atlas | 33.49% | 60.17% |

**Atlas retained the most neighbors. PaCMAP had the highest triplet agreement.** The margin over UMAP on random triplets is small. A single run gives little evidence of a general advantage on this measure. Packing creates visible gaps and some arbitrary long distances. Switch views before interpreting an apparent separation. The eight explicit recommendations always come from the full-dimensional cosine search. The selectable lines are independent of layout.

[View the Atlas screenshot](docs/atlas.png) · [See the same links in PaCMAP](docs/pacmap.png) · [Inspect a branch](docs/topic.png)

### Cost on fixed vectors

Both implementations consumed the same 96,397 × 1,280 matrix, verified by a hash of the raw float32 bytes. I timed the corresponding stages in separate processes. The table excludes computing embeddings, naming, matching the catalog, writing the HTML and calculating the evaluation metrics. The Atlas step uses the final build's hierarchy. LocalMAP was evaluated separately and its time is excluded from the total.

| Upstream stage | Seconds | Replacement stage | Seconds |
| --- | ---: | --- | ---: |
| PCA | 1.28 | Exact graph | 32.84 |
| UMAP, 2D | 72.62 | Leiden hierarchy | 2.03 |
| UMAP, 10D and HDBSCAN | 124.00 | PaCMAP | 10.57 |
| NN-Descent | 11.30 | Atlas refinement | 3.78 |
| **Total** | **209.20** | **Total** | **49.22** |

With fixed input vectors, the new stages ran **4.25× as fast** as the original stages. This figure isolates the work of building the map. Applying this ratio to the full quality build would overstate the improvement because running two neural models still takes most of its time.

## Full offline runs

Each preset started with the same JSONL and verified, already downloaded model weights. I bypassed every project computation cache with `--fresh`. Python packages, native code and JIT caches were already installed. No export or network transfer is included. Per-stage values come from the build's monotonic clock. The wall measurements include the launcher, Python startup and process shutdown.

| Stage | Upstream | CPU preset | Quality preset |
| --- | ---: | ---: | ---: |
| Read and prepare | 1.50 s | 2.01 s | 1.88 s |
| Embed | 238.79 s | 2.54 s | 199.16 s |
| PCA | 0.27 s | — | — |
| Find neighbors | 9.53 s | 15.50 s | 31.67 s |
| Find communities | 133.17 s | 2.08 s | 2.16 s |
| Project to 2D | 79.27 s | 8.85 s | 10.67 s |
| Samples or extracted headings | 0.50 s | 1.85 s | 2.01 s |
| Catalog and local naming | — | 0.78 s | 131.16 s |
| Pack and refine subtopics | — | 2.70 s | 3.76 s |
| Write viewer and outputs | 3.10 s | 1.62 s | 1.60 s |
| **Pipeline** | **466.13 s** | **37.92 s** | **384.08 s** |
| Cold wall time | — | 38.36 s | 384.51 s |
| Warm median wall time | — | 0.23 s | 0.24 s |
| Fresh hierarchy | 24 | 14 → 103 → 559 | 14 → 80 → 442 |
| Published hierarchy | 24 | 14 → 103 → 559 | 14 → 81 → 442 |
| Published HTML | 19.72 MB | 20.04 MB | 20.11 MB |

The CPU preset built the complete map **12.3× as fast** as the original with numbered headings. The quality build, including local generation, took **17.6% less time** than that baseline. This comparison uses each pipeline's internal clock. Upstream used Vulkan for embeddings. The CPU preset did all inference on CPU. The quality build used Vulkan for both Gemma and Qwen. The stage numbers reflect one complete run per variant and can vary with hardware and load.

Regenerating local Qwen predictions changed 53 of the 442 detailed headings. The timed quality run produced 80 branches. I kept the original 81 branches, labels and positions for the published file so the browser comparison uses the same content and the independent heading evaluation still applies. The two builds have identical link records, detailed topic memberships, recommendations and PaCMAP coordinates. The [aggregate report](benchmarks/results.json) records the separate page and label hashes.

Each warm time is the median of five more invocations that verified the cached files and reproduced the published HTML byte for byte. I compared every decoded URL, preview, description, recommendation and coordinate with the earlier viewer for all four maps. I also checked each of the 19 revised headings above against its original group. All other headings matched. Added or edited links require a new graph, even if almost all embeddings are reusable.

## Offline viewer

The measurements below use [the offline build](https://github.com/davidgasquez/sembleverse/commit/37748cd44382506f524ce445a8ef8d66e40e7ce6) and local files. The [first public release](https://github.com/davidgasquez/sembleverse/tree/2acf727296c9dc69d3579cbb29dfc18d3b281f02) separately filters addresses for publication. It retains all 96,397 positions and recommendations. Its 19.96 MB HTML file has 96,240 web addresses, with unavailable actions hidden on the remaining cards. The [live map](https://davidgasquez.github.io/sembleverse/) now refreshes nightly using the CPU preset. Network transfer time is outside the offline benchmark.

The explorer decodes both layouts and the hierarchy first. Each link needs a 12-byte geometry record. The GPU receives an eight-byte vertex and a separate visibility mask. Canvas uses precomputed dot shapes at high density and native circles for sparse views. A spatial grid limits picking and high-zoom drawing to nearby points. Labels use screen-space collision tests, following the general principle of progressive disclosure used in [DataMapPlot](https://github.com/TutteInstitute/datamapplot) and [WizMap](https://arxiv.org/abs/2306.09328).

The remaining text arrives in 95 independently compressed blocks of up to 1,024 records. The browser can hand each block to one of up to six workers as it parses the HTML. The main thread keeps UTF-8 bytes and offsets, then decodes individual cards on demand. A JavaScript gzip decoder, an incremental search index on the main thread and a Canvas renderer let restricted browsers use the same file. See [the viewer implementation notes](web/README.md).

### Original upstream viewer and published Atlas

These are medians of five offline page loads per viewer in headless Chromium 159.0.8154.107.

| Viewer | First map | Search ready | Time per pick |
| --- | ---: | ---: | ---: |
| Upstream | 984 ms | 942 ms | 1,752.00 µs |
| Atlas | 144 ms | 400 ms | 1.20 µs |

The original viewer used the original layout, neighbor list and 24 numbered placeholder headings. The new viewer used the actual published map with both layouts, a topic tree and excerpt search. A mutation observer recorded the first animation frame after the loading indicator was dismissed and the time when the text index was available. These page-side milestones exclude monitor latency. The hit test measures 1,000 geometric queries after warmup and excludes event delivery and tooltip rendering. The measurements do not predict frame rates on other GPUs or mobile devices.

The HTML contains public link metadata. When one branch leads to a single detailed topic, the viewer opens that topic directly. Repeated title/domain pairs get a distinguishing excerpt or path where possible. Text is inserted into the DOM as text. Only HTTP(S) destinations without embedded credentials can be opened. No scripts, fonts, trackers or model assets load from the network. The on-page Related search expands the best literal hits by a weighted neighbor vote, while the CLI embeds the query directly.

### Previous and optimized Atlas files

The two Atlas builds contain the same 96,397 cards, both layouts, the same labels and the same searchable text. Each runs from a local HTML file. The file shrank from 21.35 MB to 20.11 MB. The GitHub original is measured separately above.

The [browser report](benchmarks/viewer.json) contains file hashes and medians from three runs per file, alternating the order in fresh offline contexts on Linux. I used Chromium 159.0.8154.107, Firefox 162.0.1 and WebKit 27.2. Each cell shows **previous → optimized**. A dash means the previous viewer failed to load its index. The renderer column describes the optimized file at the end of the run.

| Browser and profile | Renderer | Index ready (ms) | Search (ms) | Overview (fps) | 4× zoom (fps) | 29× zoom (fps) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Chromium, desktop | WebGL 2 | 679 → 398 | 90 → 41 | 60.0 → 60.0 | 60.0 → 60.0 | 60.0 → 60.0 |
| Chromium, phone viewport | WebGL 2 | 696 → 404 | 83 → 34 | 60.0 → 60.0 | 60.0 → 60.0 | 60.0 → 60.0 |
| Chromium, forced Canvas | Canvas | 834 → 396 | 129 → 42 | 19.9 → 60.0 | 58.1 → 60.0 | 59.0 → 60.0 |
| Chromium, restricted | Canvas | — → 1,300 | — → 64 | — → 60.0 | — → 60.0 | — → 60.0 |
| Chromium, throttled phone | Canvas | 3,023 → 1,941 | 495 → 111 | 4.3 → 59.0 | 21.3 → 55.4 | 25.4 → 60.0 |
| Firefox, desktop | Canvas | 1,068 → 446 | 92 → 40 | 20.8 → 60.0 | 55.4 → 60.0 | 47.4 → 60.0 |
| Firefox, phone viewport | Canvas | 1,014 → 428 | 95 → 34 | 17.6 → 60.0 | 60.0 → 60.0 | 60.0 → 60.0 |
| Firefox, forced Canvas | Canvas | 1,043 → 451 | 92 → 41 | 21.8 → 60.0 | 56.3 → 60.0 | 47.4 → 60.0 |
| Firefox, restricted | Canvas | — → 1,324 | — → 68 | — → 60.0 | — → 60.0 | — → 60.0 |
| WebKit, desktop | Canvas | — → 755 | — → 55 | — → 60.0 | — → 60.2 | — → 60.3 |
| WebKit, phone viewport | Canvas | — → 731 | — → 44 | — → 60.0 | — → 55.4 | — → 54.6 |
| WebKit, forced Canvas | Canvas | — → 686 | — → 54 | — → 60.0 | — → 60.1 | — → 60.2 |
| WebKit, restricted | Canvas | — → 1,327 | — → 81 | — → 60.0 | — → 60.2 | — → 60.1 |

Each movement sample pans and zooms for 60 animation frames. These are animation callbacks in the browser. Display hardware can introduce additional latency. The first two samples use Atlas at about 1.25× and 4×. The third uses PaCMAP at 29×. Frame rate is the reciprocal of the mean interval within each run. The report also includes the 95th percentile frame interval and the longest gap between callbacks from the first map frame until the index is ready. Search times include the input delay and run until the first animation callback after the results are available. Each run uses five queries of different frequencies.

The desktop viewport is 1440 × 900. The touch profile is 390 × 844 at three device pixels per CSS pixel. Forced Canvas blocks WebGL. Restricted mode also blocks workers, native gzip streams, ResizeObserver and the typed-array Base64 helper. The throttled Chromium profile uses the touch viewport, Canvas, a fourfold CPU slowdown and browser hints for four cores and 2 GB of RAM. These hints exercise the low-memory code path without imposing a physical RAM limit.

In desktop Chromium, the main JavaScript heap and backing storage after collection fell from 60.7 to 47.8 MiB. This excludes worker heaps, GPU allocation and other browser memory.

The previous Atlas drew the map in offline WebKit, then failed while reading compressed data in a worker. Feeding the decompressor a byte stream directly fixed that failure. Desktop WebKit still had a 250 ms gap between animation callbacks during startup. The revised file reached search readiness in 755 ms and averaged 60.0 fps during overview movement. When the test blocked WebGL from the start, the overview averaged 60.0 fps. Opening the file with `#canvas=1` also starts the viewer in Canvas mode.

I also opened the full file in Chromium 110, Firefox 108 and WebKit 16.4 on Linux and exercised search, recommendations, saved links, projection changes, resizing and the help dialog. Older WebKit needed the automatic Canvas path on the WPE backend. The browser suite uses Chromium's touch protocol for a two-finger pinch and synthetic pointer events in Firefox and WebKit. All phone measurements use desktop engines. Physical iOS and Android devices were not tested.

### Navigation and legibility

The [map and index](docs/atlas.png) use the same numbered keys so readers can identify a group without distinguishing its color. On a short screen the map can show keys alone. The list always has full names. In the [reading view](docs/reading.png), the topic path opens a broader group while Back restores the list and camera. This matters when an interesting link is several pages down a search.

I checked both overviews at 43 window sizes from 320 × 480 to 3440 × 1440, including landscape windows as short as 315 pixels. All 14 subjects were reachable in each of the 258 layout, size and engine combinations. The checks look for overlapping rectangles, clipped text and controls covering the center of a label. They apply to the published English subject names and fonts available on this machine. Longer labels in a custom catalog can still be abbreviated on the map.

I ran axe-core 4.14.1 on the overview, search results, a link, saved links and help at desktop and phone sizes, plus the phone topic list. The [audit report](benchmarks/accessibility.json) shows no violations or incomplete checks across those 11 states in each of Chromium, Firefox and WebKit. These checks cover what the automated rules can detect. I have yet to test with a screen reader or on a physical phone. The [browser tests](tests/test_browser.py) cover keyboard focus, history, interrupted indexing, bookmark downloads and a clipboard fallback.

## Reproduce the comparisons

The [aggregate results](benchmarks/results.json) contain the measured values, input hashes and timings without bookmark text or user profiles. The live API can change after this snapshot. Keep the original JSONL and collection sample files to repeat these comparisons on identical inputs. A new export starts a different experiment on the current index.

### Set up local weights and the reference code

Start with the export in the [README](README.md). If this scratch copy already has the data, keep it and skip the export. Install a supported local runtime and download the measurement models once. Model pins are in [models.py](sembleverse/models.py) and the [smaller-labeler comparison](benchmarks/labels.py).

```sh
./run runtime vulkan
./run models --quality
./run models --model granite
./run dev python -m benchmarks.labels --prepare-small
./run dev python -m benchmarks.baseline
```

The last command verifies the two reference files against their SHA-256 digests and writes the local adapter to `.local/legacy/`. It requires the original Git object. Use [llama.cpp b10242](https://github.com/ggml-org/llama.cpp/tree/b10242) for the old `llama-embedding` executable. With the source under `.local/llama-src`, CMake, a C++ toolchain and the Vulkan development tools available, I used two builds. The prepared scratch directory includes both executables.

```sh
for variant in cpu vulkan; do
  dir=.local/llama-build
  vk=OFF
  if [ "$variant" = vulkan ]; then dir=.local/llama-vkbuild; vk=ON; fi
  cmake -S .local/llama-src -B "$dir" -DCMAKE_BUILD_TYPE=Release \
    -DLLAMA_BUILD_EXAMPLES=ON -DLLAMA_BUILD_SERVER=OFF -DLLAMA_BUILD_TESTS=OFF \
    -DLLAMA_OPENSSL=OFF -DLLAMA_BUILD_MTMD=OFF -DGGML_VULKAN="$vk"
  cmake --build "$dir" --parallel 10 --target llama-embedding
done
```

### Run the build and layout benchmarks

These commands replace the corresponding generated outputs. Run each timing experiment separately. The original CLI uses whichever `llama-embedding` is on PATH. The quality build uses the newer local `llama-server`.

```sh
ref=.local/legacy/embed_semble.py
cpu="$PWD/.local/llama-build/bin"
gpu="$PWD/.local/llama-vkbuild/bin"
PATH="$gpu:$PATH" ./run dev python -m benchmarks.build --legacy-script "$ref"
./run dev python -m benchmarks.build
PATH="$gpu:$PATH" ./run dev python -m benchmarks.speed --legacy-script "$ref"
./run dev python -m benchmarks.geometry --legacy-script "$ref"
./run dev python -m benchmarks.geometry --built data/semble-embedding.npz --ann
./run dev python -m benchmarks.labels --small
./run dev python -m benchmarks.browser --baseline data/bench/upstream/explore.html --runs 5 --screenshots docs
```

When only the viewer changes, run `./run dev python -m benchmarks.build --repack` and repeat the browser benchmark. The default check requires the recorded build manifest to match. To compare against a frozen release after regenerating names, restore its prediction cache, rebuild the maps offline and pass `--repack --reference PATH_TO_SAVED_DATA`. This checks the published labels and arrays against the saved manifests and the compressed cards against the fresh build. The report keeps the fresh timings separate.

For the comparison between viewer revisions, save the previous single-file Atlas before making edits. The upstream viewer uses a different data model and has its own benchmark above. This checkout keeps a local copy of the previous Atlas under `.local/viewer/baseline/`. On a host with Playwright's browser libraries installed, run the following from the project root.

```sh
./run dev python -m playwright install chromium firefox webkit
SEMBLE_BROWSERS=chromium,firefox,webkit ./run test -q tests/test_browser.py
./run dev python -m benchmarks.viewer --html explore.html \
  --before .local/viewer/baseline/explore.html --runs 3 --frames 60 \
  --modes desktop phone canvas restricted slow-phone --out benchmarks/viewer.json
```

Omit `--before` to measure the current file by itself. The test runner opens a local file in an offline context and treats external requests or script errors as failures.

On the NixOS machine used for these tests, the browser binaries are already installed in this checkout. Run `. .local/viewer/env` from the project root in a fresh shell before running the browser tests or benchmarks. That local file makes the extra Firefox and WebKit libraries visible for this shell session. It is specific to this machine. Opening the finished map requires none of these developer tools.

### Repeat the accessibility checks

The [audit script](benchmarks/accessibility.py) loads a local axe-core script into offline test pages. The viewer itself contains no audit library. Install the tool once under this directory and run the checks with the browser binaries above.

```sh
mkdir -p .local/design/a11y .local/tmp .local/home
HOME="$PWD/.local/home" TMPDIR="$PWD/.local/tmp" npm_config_cache="$PWD/.local/npm" \
  npm install --prefix .local/design/a11y --ignore-scripts --no-audit --no-fund --save-exact axe-core@4.14.1
./run dev python -m benchmarks.accessibility \
  --axe .local/design/a11y/node_modules/axe-core/axe.min.js \
  --engines chromium firefox webkit
```

The command fails on violations and lists incomplete checks for manual review in `data/bench/accessibility.json`. To test a different file, specify `--html` and a `--query` with at least one result. The default query is `duckdb`.

### Evaluate the encoders

The optional Jina clustering models have [noncommercial conditions](https://huggingface.co/jinaai/jina-embeddings-v5-text-small-clustering-GGUF). Only the extended comparison needs those weights. To recreate every row, fetch them and Qwen3 Embedding with `./run models --model jina-nano`, `./run models --model jina-small` and `./run models --model qwen3`. None is needed for either viewer.

```sh
./run bench --offline --with-llama --skip 1024 --rounds 4 --out data/holdout
./run bench --offline --extended --skip 1024 --rounds 4 --out data/holdout
PATH="$cpu:$PATH" ./run bench --offline --legacy-only --legacy-script "$ref" \
  --skip 1024 --rounds 4 --out data/holdout
PATH="$gpu:$PATH" ./run bench --offline --legacy-only --legacy-script "$ref" \
  --skip 1024 --rounds 4 --out data/holdout-vulkan
```

For a new snapshot, run the two collection commands below once with internet access. They sample public collections and retain only lists of JSONL row numbers and the input checksum. Skip them to reuse the existing samples.

```sh
./run dev python -m benchmarks.collections --collect
./run dev python -m benchmarks.collections --collect --out data/validation \
  --exclude data/bench/collections/sample.json
```

The rest runs locally. The two full builds and both samples must use the same snapshot. The final command verifies the input and embedding hashes before writing the shareable summary.

```sh
for folder in data/bench/collections data/validation; do
  PATH="$cpu:$PATH" ./run dev python -m benchmarks.collections --out "$folder" --legacy-script "$ref"
  ./run dev python -m benchmarks.collections --out "$folder" --models hybrid fast gemma compact
done
./run dev python -m benchmarks.collections --out data/validation \
  --models hybrid legacy fast gemma compact --compare
./run dev python -m benchmarks.corpus
./run dev python -m benchmarks.hierarchy
./run dev python -m benchmarks.report
```

Random seeds, dependency versions, model revisions and prompt settings are fixed. Hardware, numerical kernels, parallel graph building and batched model decoding can still affect newly computed outputs. In particular, fresh generations can change a few headings and the branches that depend on them. Keep the generated label file or the entire standalone page to preserve an exact edition.
