"""Validate the public JSONL export and prepare text for local encoders."""

import re
from collections import Counter
from dataclasses import dataclass
from html import unescape
from pathlib import Path
from urllib.parse import unquote, urlsplit

import orjson

_TRIVIAL = {
    "home",
    "index",
    "404",
    "not found",
    "error",
    "untitled",
    "just a moment...",
    "access denied",
}
_AUTHOR = re.compile(r"^.{0,90}\(@[^ )]+\)$")
_SEPARATORS = re.compile(r"[-_/.:+]+")
_SPACE = re.compile(r"\s+")


@dataclass(frozen=True, slots=True)
class Link:
    url: str
    title: str
    description: str
    host: str
    kind: str
    saves: int
    connections: int
    site: str = ""

    @property
    def display(self) -> str:
        return self.title or url_words(self.url)[:160] or self.url[:160]


def url_words(url: str) -> str:
    try:
        parts = urlsplit(url)
        path = unquote(f"{parts.hostname or ''} {parts.path}")
    except ValueError:
        path = url
    return " ".join(_SEPARATORS.sub(" ", path).split())


def parse(row: dict) -> Link:
    if not isinstance(row, dict):
        raise ValueError("expected an object")

    def field(name):
        value = row.get(name, "")
        if not isinstance(value, str):
            raise ValueError(f"{name} must be a string")
        return _SPACE.sub(" ", unescape(value)).strip()

    def count(name):
        value = row.get(name)
        if type(value) is not int or value < 0:
            raise ValueError(f"{name} must be a non-negative integer")
        return value

    url = row.get("url")
    if not isinstance(url, str) or not url.strip() or "\0" in url:
        raise ValueError("missing or invalid URL")
    url = url.strip()
    try:
        host = (urlsplit(url).hostname or "").removeprefix("www.")
    except ValueError:
        host = ""
    return Link(
        url,
        field("title"),
        field("description"),
        host,
        field("type"),
        count("library_count"),
        count("connection_count"),
        field("site_name"),
    )


def load(path: Path) -> list[Link]:
    records, seen = [], set()
    with path.open("rb") as source:
        for i, line in enumerate(source, 1):
            try:
                link = parse(orjson.loads(line))
                if link.url in seen:
                    raise ValueError(f"duplicate URL {link.url!r}")
            except ValueError as exc:
                raise ValueError(f"{path}:{i}: {exc}") from exc
            seen.add(link.url)
            records.append(link)
    if len(records) < 2:
        raise ValueError(f"{path}: expected at least two records")
    return records


def texts(links: list[Link]) -> list[str]:
    """Emphasize the content. Repeated site blurbs and social bylines swamp short titles."""
    blurbs = Counter(r.description for r in links)
    result = []
    for r in links:
        title = r.title[:240]
        desc = r.description[:640] if blurbs[r.description] < 5 else ""
        if title.lower() in _TRIVIAL or (desc and _AUTHOR.fullmatch(title)):
            title = ""
        if title and desc.casefold().startswith(title.casefold()):
            desc = desc[len(title) :].lstrip(" –—-.:|")
        if not title and not desc:
            title = url_words(r.url)[:220]
        elif not desc and len(title) < 22 and r.host:
            desc = r.host
        result.append((title + " " + desc).strip() or r.host or r.url)
    return result


def fast_texts(links, texts):
    """Include host and path hints in the CPU preset, especially for sparse titles."""
    result = []
    for r, text in zip(links, texts, strict=True):
        hint = url_words(r.url)[:280]
        result.append(text if not hint or text == hint else f"{text} {hint}")
    return result


def contextual(link: Link) -> str:
    """Supply site and path clues to Gemma. Keep queries, fragments and credentials out."""
    fields = [
        f"title: {link.display[:240]}",
        f"description: {link.description[:700]}",
        f"site: {link.site[:120]}",
        f"url: {url_words(link.url)[:280]}",
    ]
    text = " ".join(" ".join(fields).split())
    return text.encode("utf-8")[:440].decode("utf-8", errors="ignore")
