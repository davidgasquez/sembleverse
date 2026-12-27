"""Pack the scene first. Split link metadata so browser workers can index it in parallel."""

import gzip
from base64 import a85decode, b64encode
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import unquote, urlsplit

import numpy as np
import orjson

from . import storage

ROOT = Path(__file__).resolve().parents[1]
SCENE = "scene.json.gz"
ROWS = "records.a85"
# Bounded work per dispatch, including on browsers without worker support.
BLOCK_SIZE = 1024
# Ascii85 ends at "u". Reserve the next three characters for the delimiters
# that can start markup, a character reference, or end a quoted attribute.
_ENCODE = bytes.maketrans(b'<&"', b"vwx")
_DECODE = bytes.maketrans(b"vwx", b'<&"')


def _quantize(points):
    center = (points.max(0) + points.min(0)) / 2
    # Use one scale for both axes so distances and aspect ratio survive.
    return np.rint(
        (points - center) * (60_000 / max(float(np.ptp(points, axis=0).max()), 1e-8))
    )


def _compressed(data):
    return gzip.compress(
        orjson.dumps(data, option=orjson.OPT_SERIALIZE_NUMPY), compresslevel=9, mtime=0
    )


def armor(raw):
    # Ascii85 stores four bytes in five characters. Expand the optional
    # zero shorthand for fixed-size decoding.
    # Vectorize the conversion to avoid a Python loop over millions of words.
    pad = -len(raw) % 4
    words = np.frombuffer(raw + bytes(pad), dtype=">u4")
    out = np.empty((len(words), 5), dtype=np.uint8)
    for col in range(4, -1, -1):
        words, digit = np.divmod(words, 85)
        out[:, col] = digit + 33
    return out.tobytes()[: out.size - pad].translate(_ENCODE)


def unarmor(text):
    return a85decode(text.translate(_DECODE))


def _block(rows):
    # This is still one JSON array. The only literal line feeds occur between
    # rows, so a client can index byte offsets without parsing any JSON strings.
    payload = b"[" + b",\n".join(map(orjson.dumps, rows)) + b"]"
    return armor(gzip.compress(payload, compresslevel=9, mtime=0))


def _hint(link):
    """Distinguish repeated site titles without exposing URL parameters or credentials."""
    try:
        path = urlsplit(link.url).path.strip("/")
    except ValueError:
        return ""
    if not path:
        return ""
    parts = [" ".join(unquote(p).split()) for p in path.split("/") if p]
    if link.host == "bsky.app" and parts[0] == "profile" and len(parts) > 1:
        handle = parts[1]
        who = (
            "@" + handle if not handle.startswith("did:") else "Profile …" + handle[-7:]
        )
        if len(parts) > 2:
            who += f" · {parts[2]}"
        if len(parts) > 3:
            who += f" …{parts[-1][-6:]}"
        return who[:100]
    return "/".join(parts[-2:])[:100]


def _previews(links):
    """For identical title/domain pairs, show an excerpt or a recognizable path."""
    titles = Counter((r.host, r.display) for r in links)
    descriptions = Counter(r.description for r in links)
    for r in links:
        if titles[r.host, r.display] == 1:
            yield []
        elif (
            r.description
            and descriptions[r.description] == 1
            and r.description != r.display
        ):
            yield [
                r.description[:116].rstrip() + ("…" if len(r.description) > 116 else "")
            ]
        elif hint := _hint(r):
            yield [hint, True]
        else:
            yield []


def _recommendations(links, neighbors):
    """Keep the closest eight, then just enough extra rows for eight other sites."""
    hosts = [link.host for link in links]
    for i, row in enumerate(neighbors):
        chosen = []
        seen = {"", hosts[i]}
        other = 0
        for rank, j in enumerate(row.tolist()):
            distinct = hosts[j] not in seen
            if rank < 8 or distinct:
                chosen.append(j)
            if distinct:
                seen.add(hosts[j])
                other += 1
                if other == 8:
                    break
        yield chosen


def pack(folder, links, nodes, paths, atlas, projection, neighbors, info):
    leaf = paths[:, -1] + len(nodes) - 1 - int(paths[:, -1].max())
    if leaf.max() > 65535:
        raise ValueError("This viewer supports up to 65,536 topic IDs")
    # Six 16-bit integers per point. The browser can render with just this
    # buffer plus the hierarchy, before it reads any titles or descriptions.
    geo = np.zeros((len(links), 6), dtype="<i2")
    geo[:, :2], geo[:, 2:4] = _quantize(atlas), _quantize(projection)
    geo.view("<u2")[:, 4] = leaf
    importance = np.array([r.saves + r.connections for r in links])
    geo[:, 5] = np.minimum(255, np.log2(1 + importance) * 32)
    scene = {
        **info,
        "nodes": nodes,
        "count": len(links),
        "blockSize": BLOCK_SIZE,
        "kinds": [
            k for k, _ in Counter(r.kind or "other" for r in links).most_common()
        ],
        # Group each byte position across the whole array for compression.
        "points": b64encode(geo.view("u1").T.tobytes()).decode(),
    }
    storage.write(folder / SCENE, _compressed(scene))
    rows = [
        [
            r.display[:240],
            r.url,
            r.host,
            r.description[:600],
            r.kind,
            r.saves,
            r.connections,
            related,
            *preview,
        ]
        for r, preview, related in zip(
            links, _previews(links), _recommendations(links, neighbors), strict=True
        )
    ]
    # Independent blocks preserve JSONL order regardless of worker count.
    blocks = (
        rows[start : start + BLOCK_SIZE] for start in range(0, len(rows), BLOCK_SIZE)
    )
    with ThreadPoolExecutor(4) as pool, storage.writing(folder / ROWS) as f:
        for i, compressed in enumerate(pool.map(_block, blocks)):
            if i:
                f.write(b"\n")
            f.write(compressed)


def render(folder: Path, dest: Path, template: Path):
    """Only trusted source files become code. Data blocks cannot contain markup."""
    page = template.read_bytes()
    for part, file in [
        (b"STYLE", "style.css"),
        (b"INFLATE", "inflate.js"),
        (b"WORKER", "index.js"),
        (b"COMMON", "common.js"),
        (b"CATALOG", "catalog.js"),
        (b"MAP", "map.js"),
        (b"APP", "app.js"),
    ]:
        page = page.replace(b"{{" + part + b"}}", (ROOT / "web" / file).read_bytes())
    if page.count(b"{{SCENE}}") != 1 or page.count(b"{{RECORDS}}") != 1:
        raise ValueError("Missing or repeated data slots in the HTML template")
    head, tail = page.split(b"{{RECORDS}}")
    with storage.writing(dest) as f, (folder / ROWS).open("rb") as blocks:
        f.write(head.replace(b"{{SCENE}}", b64encode((folder / SCENE).read_bytes())))
        # A quoted value is complete when its element appears. The browser
        # can transfer and release it before the end of the document.
        for block in blocks:
            f.write(b'<data hidden class="records" value="')
            f.write(block.rstrip(b"\n"))
            f.write(b'"></data>\n')
        f.write(tail)
