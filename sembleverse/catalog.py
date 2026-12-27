"""Select evidence-backed names and optionally match communities to a subject guide."""

from pathlib import Path

import numpy as np

from . import graph, models, vectors


def validate(guide):
    if (
        not isinstance(guide, dict)
        or not 2 <= len(guide) <= 48
        or not all(
            isinstance(s, str) and s.strip() and isinstance(text, str) and text.strip()
            for s, text in guide.items()
        )
    ):
        raise ValueError(
            "Provide a JSON object mapping 2–48 section headings to descriptions"
        )


def centered(x):
    return models.normalize(x - x.mean(0))


def _encode(texts, preset, cache, models_dir, **options):
    # Keep the component weights and center these short headings separately.
    parts = []
    for name in vectors.PRESETS[preset]:
        part, _, _ = vectors.cached_vectors(texts, name, cache, models_dir, **options)
        parts.append(part)
    return centered(vectors.combine(preset, parts))


def _choose(proposals, representations, centers):
    """Reward names close to this community and less applicable to competing ones."""
    n = len(centers)
    scores = (representations @ centers.T).reshape((2, n, n))
    value = np.diagonal(scores, axis1=1, axis2=2).copy()
    if n > 1:
        scores[:, np.arange(n), np.arange(n)] = -np.inf
        k = min(5, n - 1)
        value -= 0.5 * np.partition(scores, -k, axis=2)[:, :, -k:].mean(axis=2)
    value[0] += 0.025  # prefer the primary heading when nearly tied
    # Allocate contested headings to the group with the strongest preference.
    used = set()
    choice = value.argmax(axis=0)
    for i in np.argsort(-np.abs(value[0] - value[1]), kind="stable"):
        best, other = proposals[i][choice[i]], proposals[i][1 - choice[i]]
        if best.casefold() in used and other.casefold() not in used:
            choice[i] = 1 - choice[i]
            best = other
        used.add(best.casefold())
    return choice


def _match(embeddings, categories):
    """Combine the strongest example with the top three for each subject."""
    scores = []
    for anchors in categories:
        match = embeddings @ anchors.T
        k = min(3, match.shape[1])
        strongest = np.partition(match, -k, axis=1)[:, -k:]
        scores.append(0.55 * strongest.max(1) + 0.45 * strongest.mean(1))
    return np.column_stack(scores)


def _smooth(scores, ids, neighbors):
    """Let neighboring communities vote on ambiguous assignments via cross-group edges."""
    from scipy.sparse import csr_matrix

    k = min(12, neighbors.shape[1])
    source = np.repeat(ids, k)
    target = ids[neighbors[:, :k]].ravel()
    weight = (source != target).astype(np.float32)
    edges = csr_matrix((weight, (source, target)), shape=(len(scores), len(scores)))
    return scores + 0.8 * (edges @ scores) / np.maximum(edges.sum(1).A, 1)


def select(
    leaves,
    proposals,
    features,
    ids,
    neighbors,
    guide,
    preset,
    cache: Path,
    models_dir: Path,
    **options,
):
    """Select among two candidate names per leaf. A guide is entirely optional."""
    n = len(leaves)
    phrases = []
    for label, description in (guide or {}).items():
        phrases.append(
            [
                label,
                description,
                *[s.strip() for s in description.split(",") if s.strip()],
            ]
        )
    titles = [pair[i] for i in range(2) for pair in proposals]
    words = [", ".join(node["terms"][:8]) or node["label"] for node in leaves]
    values = _encode(
        titles + words + [text for section in phrases for text in section],
        preset,
        cache,
        models_dir,
        **options,
    )
    centers = centered(graph.centers(features, ids))
    choice = _choose(proposals, values[: 2 * n], centers)
    for node, pair, j in zip(leaves, proposals, choice, strict=True):
        if pair[j] != node["label"]:
            node.update(label=pair[j], generated=True)

    selected = values[choice * n + np.arange(n)]
    if not guide:
        return None, selected
    anchors = np.split(
        values[3 * n :], np.cumsum([len(group) for group in phrases])[:-1]
    )
    relevance = _match(np.vstack([selected, centers, values[2 * n : 3 * n]]), anchors)
    headings, documents, terms = np.split(relevance, 3)
    scores = 0.55 * headings + 0.30 * documents + 0.15 * terms
    if neighbors is not None:
        scores = _smooth(scores, ids, neighbors)
    return np.array(list(guide))[scores.argmax(axis=1)].tolist(), selected
