"""Prepare a separate public viewer from a verified local build. Never upload data."""

import argparse
import gzip
import ipaddress
import re
import shutil
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.parse import unquote, urlsplit

import orjson

from . import publish, storage

# Use only with metadata that is already public.
# Treat an entire signed query as a unit. Retaining individual fields of a
# signed request can expose identity or grant information by itself.
_GRANT = re.compile(
    r"(?:^|[?&#;/\s])(?:[\w.-]*(?:token|signature|secret|credential|password|sessionid)"
    r"|x-(?:amz|goog)-[\w-]+|auth(?:orization|key)?|api[_-]?key|key-pair-id|key"
    r"|sig|pwd|passphrase|access|unlocked_article_code|gift|email|[\w-]+_email(?:_id)?|mc_eid|__cf_chl_tk)=",
    re.I,
)
_JWT = re.compile(r"\beyJ[\w-]{10,}\.eyJ[\w-]{8,}\.[\w-]{8,}")
_EMAIL = re.compile(r"[\w.+-]+@[\w.-]+\.[a-z]{2,}", re.I)
_MAIL = re.compile(r"^(?:links?|click|elink\d+)\.|\.(?:hubspotlinks|sendgrid)\.\w+$")
_OPAQUE = re.compile(r"[A-Za-z0-9_-]{72,}")
_TRACKING = re.compile(
    r"(?:utm_[\w-]*|fbclid|gclid|msclkid|mc_cid|igshid|_hsenc|_hsmi|guce_referrer_sig|inf_contact_key)=",
    re.I,
)


def _decoded(text):
    # Redirect parameters can contain a percent-encoded inner address.
    for _ in range(3):
        if "%" not in text:
            break
        text = unquote(text)
    return text


def _sensitive(text):
    plain = _decoded(text)
    return _GRANT.search(plain) or _JWT.search(plain)


def _local_host(host):
    host = host.rstrip(".")
    if not host or host.endswith((".local", ".internal", ".localhost")):
        return True
    try:
        address = ipaddress.ip_address(host)
    except ValueError:
        # Also exclude single-label hosts and nonstandard numeric loopback URLs.
        return "." not in host or all(
            re.fullmatch(r"(?:[0-9]+|0x[0-9a-f]+)", label) for label in host.split(".")
        )
    return not address.is_global


def public_url(raw):
    """Keep useful deep links, including ordinary video and article IDs."""
    try:
        p = urlsplit(raw)
        host = p.hostname
        if (
            p.scheme not in ("http", "https")
            or not host
            or _local_host(host)
            or "@" in p.netloc
            or "%" in p.netloc
            or "\\" in raw
            or " " in p.netloc
            or any(ord(char) < 32 or ord(char) == 127 for char in raw)
        ):
            return ""
        _ = p.port  # raises on a malformed port
    except ValueError:
        return ""
    if _sensitive(p.path) or (_MAIL.search(host) and _OPAQUE.search(p.path)):
        return ""
    if any(_sensitive(s) or _EMAIL.search(_decoded(s)) for s in (p.query, p.fragment)):
        raw = p._replace(query="", fragment="").geturl()
    else:
        query = "&".join(q for q in p.query.split("&") if not _TRACKING.match(q))
        if query != p.query:
            raw = p._replace(query=query).geturl()
    return raw.replace(" ", "%20")


def public_row(row):
    """Preserve row numbers, counts and neighbors even when the URL is withheld."""
    result = row.copy()
    result[1] = public_url(row[1])
    if not result[1]:
        # The title or distinguishing preview may have been derived from a URL.
        result[:4] = [
            "Address withheld",
            "",
            "",
            "The original address is omitted from the public map.",
        ]
        if _MAIL.search(row[2]) and not (
            _sensitive(row[0])
            or _EMAIL.search(row[0])
            or _OPAQUE.search(row[0])
            or row[2] in row[0]
            or "://" in row[0]
        ):
            result[0], result[2] = row[0], row[2]
        del result[8:]
        return result
    for i in (0, 3, 8):
        if i >= len(row):
            continue
        value = row[i].replace(row[1], result[1]) if row[1] != result[1] else row[i]
        if _sensitive(value) or ("?" in value and _EMAIL.search(_decoded(value))):
            if i == 8:
                del result[8:]
                break
            value = row[2] if i == 0 else ""
        result[i] = value
    return result


def prepare(source, output):
    """Read the frozen geometry and packed cards. Leave the local copy intact."""
    cache = source / "cache"
    manifest = storage.cached_object(source / "manifest.json")
    packed = [cache / publish.SCENE, cache / publish.ROWS]
    if not manifest or manifest.get("files", [])[2:] != [
        storage.checksum(f) for f in packed
    ]:
        raise ValueError(
            "Build the map first. Cached scene or record checksums differ."
        )
    if output.resolve().is_relative_to(cache.resolve()) or output.suffix != ".html":
        raise ValueError("Choose a separate HTML output outside the build cache")
    counts = Counter()
    output.parent.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=output.parent) as tmp:
        stage = Path(tmp)
        shutil.copyfile(packed[0], stage / publish.SCENE)
        with packed[1].open("rb") as src, (stage / publish.ROWS).open("wb") as out:
            for block in src:
                rows = orjson.loads(
                    gzip.decompress(publish.unarmor(block.strip().decode("ascii")))
                )
                cleaned = [public_row(row) for row in rows]
                for before, after in zip(rows, cleaned, strict=True):
                    counts["records"] += 1
                    if not after[1]:
                        counts["withheld"] += 1
                    elif before[1] != after[1]:
                        counts["edited_urls"] += 1
                if rows == cleaned:
                    out.write(block)
                else:
                    out.write(publish._block(cleaned))
                    if block.endswith(b"\n"):
                        out.write(b"\n")
        if counts["records"] != manifest["count"]:
            raise ValueError("Incomplete record count")
        publish.render(stage, output, publish.ROOT / "explore.template.html")
    return dict(counts)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("data"))
    parser.add_argument(
        "-o", "--output", type=Path, default=Path("data/site/index.html")
    )
    args = parser.parse_args()
    try:
        counts = prepare(args.source, args.output)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    print(args.output, counts)
    print(storage.checksum(args.output))


if __name__ == "__main__":
    main()
