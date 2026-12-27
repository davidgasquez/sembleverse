# Standalone browser code

Run `./run build --offline` or `./run build --quality --offline` with the matching cached data. The publisher reads these files on every build, including a cache hit. The result is one HTML file. The viewer does not import anything from a CDN, request a model or require a local server.

## Reading the map

The light index holds long text and exact counts. The dark map gives each link a colored position. The numbered keys are stable across views and filters within a snapshot. The largest subject starts at 01. The same number and name appear in the topic list, and either surface highlights the other on hover or keyboard focus. The map can use numbers alone on short or very narrow screens. All names remain in the list and in the buttons' accessible labels.

On the Atlas overview, labels sit near each group's center. Small screens use a bounded sequence of shifts to separate overlapping names. In PaCMAP, a topic often has several islands and an average position can land between them. The viewer counts links by subject on a 64 × 64 grid and picks a real member with the most same-subject points in its surrounding 3 × 3 cells. Distance to the mean breaks ties. The two columns of labels preserve vertical order within each side. Guide lines lead to the chosen links. They indicate where to browse, without defining boundaries or implying that other members are nearby.

Point labels reserve space around the selected link and its neighbors. The white label marks the selection. The lines between dots represent similarity in the original embedding space. On the link card, the topic path opens any level in the hierarchy. Back follows the reader's own route. Only a small position key goes into browser history. The tab remembers the recent camera positions, list lengths, scroll offsets and keyboard targets. A reloaded fragment still opens the topic or link.

Bookmarks live in a set in memory. The copy and download actions use all matching valid web addresses in the current filtered list. When clipboard access is unavailable, the viewer selects the text for manual copying. No browser database is created.

Design references included [David Gasquez's web design handbook](https://davidgasquez.com/handbook/web-design.md), [Emil Kowalski's design engineering guidance](https://github.com/emilkowalski/skills/blob/main/skills/emil-design-eng/SKILL.md), [Baseline UI](https://github.com/ibelick/skills/blob/main/skills/baseline-ui/SKILL.md), [Fixing Accessibility](https://github.com/ibelick/skills/blob/main/skills/fixing-accessibility/SKILL.md) and [Tufte's visualization principles](https://github.com/aref-vc/tufte-claude-skill). The main applications here are direct labels, tabular counts, native controls, focus restoration and immediate keyboard navigation. Pointer navigation uses a short camera transition when reduced motion is off.

## Loading and search

The first data block contains the hierarchy and two layouts. Each point uses twelve bytes. The publisher groups the byte positions before gzip compression, then uses Base64 for the scene. The reader explicitly reconstructs little-endian coordinates. The map can start while the browser is still parsing the rest of the file.

Each following data block contains up to 1,024 records in the original order. The independent gzip streams are stored in the quoted values of hidden `data` elements. The Ascii85 alphabet ends at `u`, so the writer uses `v`, `w` and `x` for the less-than sign, ampersand and double quote. A group of four zero bytes is written as five exclamation marks. The browser pads the final short group and discards any extra bytes. Inside each block, a comma and line feed separate JSON rows. Only the delimiters have literal line feeds. This lets the reader store byte offsets and decode individual records on demand.

The viewer feeds blocks to workers as the parser reaches them. It uses up to six workers on machines reporting at least twelve logical cores, up to four on smaller machines or those reporting 4 GB of memory or less, and one when the memory hint is 2 GB or less. The pool also shrinks for small datasets. Each worker handles one request at a time, keeps normalized searchable text and transfers the original bytes, row offsets and numeric fields back to the page. A bounded cache holds 1,024 decoded cards. Only the latest query can change the view. If the reader starts typing before startup finishes, a progress bar tracks the number of indexed rows.

The native gzip path uses byte streams directly. When compression streams are missing, the bundled JavaScript decoder opens the same data. If a browser disallows workers, the same search code runs in small batches on the page and yields to animation frames. A failed worker can rebuild just its partition from the bytes already on the page.

## Rendering

A grid indexed by screen-independent coordinates serves picking, point culling and label placement. At high zoom, the viewer picks representative visible links before looking up titles. WebGL 2 uses an eight-byte vertex buffer and a separate visibility mask. Canvas draws dense views with precomputed dot shapes and sparse views with native circles. The page limits canvas pixel counts on high-resolution displays.

The viewer starts in Canvas mode on older graphics stacks without `OffscreenCanvas`. A failed shader, a lost context or two consecutive WebGL overview draws blocking the main thread for more than 6 ms each switch the point layer to Canvas. This leaves part of a 16.7 ms frame for labels and input on a 60 Hz display. The camera, saved links, labels and search state stay intact. To bypass WebGL from the start, append `#canvas=1` to the file URL and open or reload it. If the fragment already contains a selection, use `#canvas=1&link=123`. If both canvas APIs are blocked, topic labels, the sidebar, search and cards remain available.

When rasterizing the overview takes over 12 ms on the CPU, the viewer caches a single full-map image for nearby camera positions. Only the point layer uses this image during motion. Picking, labels and selection rings use the live camera. The renderer redraws the exact coordinates after 95 ms of rest. Changing the projection, filter or canvas size discards the cached image.

## Optional decoder rebuild

[inflate.js](inflate.js) contains the `gunzipSync` subset of [fflate 0.8.2](https://github.com/101arrowz/fflate/tree/v0.8.2). Its MIT license is embedded in the code and in the generated file. Node is only needed to regenerate this vendored subset. From the repository root, the following commands recreate it with downloads and intermediate files under `.local`.

```sh
root="$PWD"
mkdir -p .local/decoder .local/tmp .local/home
(
  export HOME="$root/.local/home" TMPDIR="$root/.local/tmp" npm_config_cache="$root/.local/npm"
  cd .local/decoder
  npm install --ignore-scripts --no-audit --no-fund --save-exact fflate@0.8.2 esbuild@0.25.12
  echo "export { gunzipSync } from 'fflate';" > inflate.mjs
  node_modules/.bin/esbuild inflate.mjs --platform=browser --target=es2018 --bundle \
    --format=iife --global-name=inflate --minify --outfile=inflate.js
  {
    echo '/*! fflate 0.8.2, gunzipSync. Source and build instructions in web/README.md.'
    cat node_modules/fflate/LICENSE
    echo '*/'
    cat inflate.js
  } > "$root/web/inflate.js"
)
```
