"""Extract distinctive terms and representative examples at every level."""

import re
from collections import Counter, defaultdict
from urllib.parse import unquote, urlsplit

import numpy as np

from .graph import centers
from .layout import groups
from .records import Link

WORD = re.compile(r"(?u)\b[^\W\d_][\w-]{1,25}\b")
NOISE = frozenset(
    """
    com net http https www html org pdf github youtube blog home post posts read new
    just like best learn make know time use way using help people page web online
    today work world day good year years guide free video watch look news book
    site author published open view collection semble follow posts find things
    does don ve ll la le les un une des el los las en del pour par il et du que
    dans der die das und zum von mit den ist für um een het non con por para como
    url index en us amp source
    zu eine auf ein sie aus sich im wir es als auch sind wie wird zu oder bei
    y lo una este esta sus se las más al los su es da do na os uma dos das que
    avec au est sur ce cette pas dans vous nous par se qui plus ne son
""".split()
)
SPELLING = {
    s.lower(): s
    for s in (
        "AI ATProto Bluesky CSS EU GitHub HTML JavaScript LLM LLMs ML NASA NFT NFTs "
        "OpenAI OS RSS SDK SQL UK US USA UX UI VR Web3 Wikipedia YouTube iOS macOS ChatGPT "
        "API APIs DNS HTTP GPU GPUs IP COVID PDF ATProto IFTTT PDS MCP AI ML Kagi Nix RSS SVG OAuth WiFi"
    ).split()
}
ADDRESS_NOISE = frozenset(
    "www and for the html http https com org net index with from content".split()
)
ADDRESS_WORDS = {"blog": "Blog posts", "article": "Articles", "cdn": "CDN"}
_PROFILE_LABEL = re.compile(r"\b(?:profile did|did plc|plc [a-z2-7]{24})\b", re.I)
_IDENTIFIER = re.compile(r"\b(?:[a-z2-7]{24}|did|plc|bsky app)\b", re.I)
_POST = re.compile(r"/profile/([^/]+)/post/[^/]+/?")


def _terms(text, stop):
    prev = ""
    for term in WORD.findall(text.lower()):
        if term in stop:
            prev = ""
            continue
        yield term
        if prev and prev != term:
            yield prev + " " + term
        prev = term


def _term_matrix(texts):
    from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, CountVectorizer

    stop = ENGLISH_STOP_WORDS | NOISE
    # Keep phrases contiguous. Only count a term once in each document.
    extractor = CountVectorizer(
        analyzer=lambda s: _terms(s, stop),
        binary=True,
        dtype=np.float32,
        min_df=min(4, 1 + len(texts) // 5000),
    )
    try:
        matrix = extractor.fit_transform(text[:210] for text in texts)
    except ValueError as error:
        if "empty vocabulary" in str(error) or "After pruning" in str(error):
            return None, None
        raise
    return matrix, extractor.get_feature_names_out()


def _keyphrases(ids, counts, matrix, vocab):
    """Class frequency with a corpus contrast term. Discount repeated boilerplate."""
    from scipy.sparse import csr_matrix

    if matrix is None:
        return [[] for _ in counts]
    n = len(ids)
    classes = csr_matrix((np.ones(n, "f"), (ids, np.arange(n))))
    grouped = (classes @ matrix).tocsr()
    total = np.asarray(matrix.sum(0)).ravel()
    result = []
    for group, size in enumerate(counts):
        start, end = grouped.indptr[group : group + 2]
        cols, support = grouped.indices[start:end], grouped.data[start:end]
        freq = total[cols]
        lift = (support + 1) / (size + 1) * (n + 1) / (freq + 1)
        score = support**0.8 * np.log1p(n / (freq + 1)) * np.log1p(lift)
        candidates = np.argsort(-score)[:100]
        boost = np.array([1.55 if " " in vocab[cols[i]] else 1 for i in candidates])
        top, used = [], set()
        for i in candidates[np.argsort(-score[candidates] * boost)]:
            phrase = vocab[cols[i]]
            words = set(phrase.split())
            if words & used or len(phrase) > 32:
                continue
            top.append(phrase)
            used |= words
            if len(top) == 10:
                break
        result.append(top)
    return result


def _examples(links, vectors, rows, center, limit=6):
    """Diverse central examples. Avoid spending every slot on copies of one story."""
    centrality = np.einsum("ij,j->i", vectors[rows], center)
    candidates = rows[np.argsort(-centrality, kind="stable")[:80]]
    picked = []
    hosts = Counter()
    seen = set()
    for i in candidates:
        record = links[i]
        title = record.display.casefold()[:70]
        if title in seen or hosts[record.host] >= 2:
            continue
        if picked and np.max(vectors[picked] @ vectors[i]) > 0.92:
            continue
        picked.append(int(i))
        hosts[record.host] += 1
        seen.add(title)
        if len(picked) == limit:
            break
    return picked


def pretty(text: str):
    return " ".join(SPELLING.get(s, s.capitalize()) for s in text.split())


def short_heading(terms):
    """Suppress spelling variants, plurals and initialisms of the first phrase."""
    parts, used = [], set()
    for term in terms:
        stems = set()
        for w in term.casefold().split():
            if len(w) > 4 and w.endswith("ies"):
                w = w[:-3] + "y"
            elif len(w) > 3 and w.endswith("s") and not w.endswith(("us", "ss", "is")):
                w = w[:-1]
            stems.add(w)
        if " " in term:
            stems.add("".join(w[0] for w in term.split()))
        if stems & used:
            continue
        label = pretty(term)
        if parts and len(parts[0]) + len(label) > 27:
            continue
        parts.append(label)
        used.update(stems)
        if len(parts) == 2:
            break
    return " · ".join(parts)


def describe_profiles(nodes, paths, links, *, guided):
    """Replace opaque profile IDs in extracted headings after clustering is final."""
    for level, ids in enumerate(paths.T):
        if guided and level == 0:
            continue
        layer = [n for n in nodes if n["level"] == level]
        members = None
        for i, node in enumerate(layer):
            if node.get("generated") or not _PROFILE_LABEL.search(node["label"]):
                continue
            if members is None:
                members = groups(ids)
            profiles = Counter()
            for j in members[i]:
                link = links[j]
                if link.host != "bsky.app":
                    continue
                url = urlsplit(link.url)
                post = _POST.fullmatch(url.path)
                if url.scheme in ("https", "http") and post:
                    # A handle and a DID may point to the same person. Count
                    # distinct profile paths without trying to resolve identities.
                    profiles[post[1]] += 1
            if not profiles:
                continue
            terms = [t for t in node["terms"] if not _IDENTIFIER.search(t)]
            if profiles.total() >= max(12, 0.6 * len(members[i])):
                count = len(profiles)
                suffix = "profile" if count == 1 else "profiles"
                node.update(
                    label=f"Bluesky posts · {count:,} {suffix}",
                    address_label=True,
                    terms=[f"{profiles.total():,} post links", "bsky.app", *terms],
                )
            elif terms:
                node.update(label=short_heading(terms), terms=terms)


def address_heading(items):
    """Describe repeated address patterns when texts and a common site are both absent."""
    n = len(items)
    if n < 12 or max(Counter(r.host for r in items).values()) >= 0.2 * n:
        return None
    endings, extensions, words = Counter(), Counter(), Counter()
    sources = defaultdict(set)
    home = 0
    for r in items:
        try:
            path = urlsplit(r.url).path.strip("/")
        except ValueError:
            continue
        if not path:
            home += 1
        stem, _, ending = r.host.rpartition(".")
        if ending.isalpha() and ending != "com":
            endings[ending] += 1
        if match := re.search(r"\.([a-zA-Z]{2,5})$", path):
            extensions[match[1].lower()] += 1
            path = path[: match.start()]
        tokens = re.findall(r"[^\W\d_]{3,24}", (stem + " " + unquote(path)).casefold())
        for word in set(tokens) - ADDRESS_NOISE:
            sources[word].add(r.host)
            words[word] += 1

    traits = []
    if home >= 0.3 * n:
        traits.append((home, "Homepages"))
    for ending, count in endings.items():
        if count >= 0.25 * n:
            traits.append((count, f".{ending} sites"))
    for ext, count in extensions.items():
        if count >= 0.25 * n:
            kind = "pages" if ext in ("php", "htm", "html") else "files"
            traits.append((count, f"{ext.upper()} {kind}"))
    for word, count in words.items():
        if (
            count >= max(20, 0.2 * n)
            and len(sources[word]) >= 3
            and word not in extensions
        ):
            traits.append((count, ADDRESS_WORDS.get(word, pretty(word))))
    traits.sort(key=lambda t: (-t[0], t[1]))
    return " · ".join(t for _, t in traits[:2]) or "Mixed websites"


def tree(links: list[Link], texts: list[str], vectors, paths):
    matrix, vocabulary = _term_matrix(texts)
    nodes = []
    offset = 0
    for level, ids in enumerate(paths.T):
        counts = np.bincount(ids)
        means = centers(vectors, ids)
        keywords = _keyphrases(ids, counts, matrix, vocabulary)
        previous, offset = offset, len(nodes)
        for i, rows in enumerate(groups(ids)):
            examples = _examples(links, vectors, rows, means[i])
            terms = keywords[i]
            name = short_heading(terms)
            first = links[examples[0]]
            evidence = {}
            if level == paths.shape[1] - 1:
                items = [links[j] for j in rows]
                missing = sum(not r.title and not r.description for r in items)
                if 2 * missing >= len(items):
                    evidence["missing_text"] = missing
                    if address := address_heading(items):
                        name = address
                        evidence["address_label"] = True
            nodes.append(
                {
                    **evidence,
                    "id": len(nodes),
                    "parent": int(previous + paths[rows[0], level - 1])
                    if level
                    else -1,
                    "level": level,
                    "count": len(rows),
                    "label": name or first.host or first.display[:36],
                    "terms": terms,
                    "examples": examples,
                }
            )
    return nodes
