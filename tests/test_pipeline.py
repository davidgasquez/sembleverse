from contextlib import contextmanager
from pathlib import Path

import numpy as np
import orjson
import pytest

from embed_semble import arguments
from sembleverse import (
    catalog,
    graph,
    layout,
    models,
    naming,
    records,
    storage,
    topics,
    vectors,
)


def sample_link(i=1, title="Café &amp; Coding", desc="Some description"):
    return records.parse(
        {
            "url": f"https://www.example.org/well-known/{i}?x=bad",
            "title": title,
            "description": desc,
            "library_count": i,
            "connection_count": 0,
        }
    )


def test_validates_and_prepares():
    r = sample_link()
    assert r.title == "Café & Coding" and r.host == "example.org"
    assert records.texts([sample_link(1, "Title", "Title — and more")]) == [
        "Title and more"
    ]
    assert records.texts([sample_link(1, "Author (@name)", "Actual text")]) == [
        "Actual text"
    ]
    assert records.texts([sample_link(1, "", "")]) == ["www example org well known 1"]
    assert all(
        "Some description" not in t
        for t in records.texts([sample_link(i) for i in range(5)])
    )
    with pytest.raises(ValueError, match="non-negative"):
        records.parse({"url": "x", "library_count": True, "connection_count": 0})


def test_duplicate_is_not_silently_removed(tmp_path):
    dest = tmp_path / "dups.jsonl"
    dest.write_bytes(
        (
            orjson.dumps(
                {"url": "https://x", "library_count": 1, "connection_count": 0}
            )
            + b"\n"
        )
        * 2
    )
    with pytest.raises(ValueError, match=":2: duplicate"):
        records.load(dest)


def test_preset():
    cpu = arguments(["build"])
    assert cpu.model == "fast" and cpu.labels == "terms" and cpu.guide.is_file()
    assert arguments(["build", "--input", "notes.jsonl"]).guide is None
    assert arguments(["build", "--guide", "-"]).guide is None
    q = arguments(["build", "--quality", "--offline"])
    assert (
        q.model == "hybrid" and q.guide.is_file() and q.labels == "qwen" and q.offline
    )
    assert arguments(["search", "--quality", "mypaper"]).query == "mypaper"
    assert arguments(["build", "--quality", "--guide", "-"]).guide is None
    with pytest.raises(SystemExit):
        arguments(["search"])


def test_content_cache_reuse(tmp_path, monkeypatch):
    called = []

    class Mock:
        def encode(self, texts):
            called.extend(texts)
            matrix = np.zeros((len(texts), 256), np.float32)
            for i, t in enumerate(texts):
                matrix[i, ord(t[0])] = 1
            return matrix

    @contextmanager
    def load(*a, **kw):
        yield Mock()

    monkeypatch.setattr(models, "encoder", load)

    def run(texts):
        return vectors.cached_vectors(
            texts, "blink", tmp_path, tmp_path, offline=True, threads=1
        )

    a, version, count = run(["a", "a", "b"])
    assert count == 2 and called == ["a", "b"] and np.array_equal(a[0], a[1])
    b, sig, count = run(["b", "a", "a"])
    assert count == 0 and sig != version and np.array_equal(b[0], a[2])
    c, _, count = run(["b", "c", "a"])
    assert count == 1 and called == ["a", "b", "c"] and c[1, ord("c")] == 1
    (tmp_path / "blink-vectors.npz").write_bytes(b"interrupted")
    assert run(["a", "b"])[2] == 2


def test_atomic_writes_preserve_previous(tmp_path):
    path = tmp_path / "output"
    storage.write(path, b"old")
    with pytest.raises(RuntimeError):
        with storage.writing(path) as f:
            f.write(b"new")
            raise RuntimeError
    assert path.read_bytes() == b"old" and list(tmp_path.iterdir()) == [path]


def test_hybrid_is_weighted_cosine():
    rng = np.random.default_rng(42)
    a, b, c = [
        models.normalize(rng.normal(size=(10, d)).astype("f")) for d in (256, 256, 768)
    ]
    fast = vectors.combine("fast", [a, b])
    ca, cb = (models.normalize(v - v.mean(0)) for v in (a, b))
    assert np.allclose(fast @ fast.T, (ca @ ca.T + cb @ cb.T) / 2, atol=1e-5)
    assert np.allclose(
        fast[:1],
        vectors.combine("fast", [a[:1], b[:1]], vectors.origin("fast", [a, b])),
    )
    assert np.isclose(np.linalg.norm(vectors.combine("fast", [a[:1], b[:1]])), 1.0)
    assert records.fast_texts([sample_link()], ["article"]) == [
        "article www example org well known 1"
    ]
    result = vectors.combine("compact", [a, b, c])
    short = models.normalize(c[:, :256] - c[:, :256].mean(0))
    assert np.allclose(
        result @ result.T, 0.25 * (a @ a.T + b @ b.T) + 0.5 * short @ short.T, atol=1e-5
    )
    assert np.allclose(
        result[0],
        vectors.combine("compact", [a[:1], b[:1], c[:1]], c[:, :256].mean(0))[0],
    )

    full = vectors.combine("hybrid", [a, b, c])
    centered = models.normalize(c - c.mean(0))
    assert np.allclose(
        full @ full.T, (a @ a.T + b @ b.T + 4 * centered @ centered.T) / 6, atol=1e-5
    )
    assert np.allclose(
        full[0], vectors.combine("hybrid", [a[:1], b[:1], c[:1]], c.mean(0))[0]
    )
    assert "?x=bad" not in records.contextual(sample_link())
    assert len(records.contextual(sample_link(desc="人生" * 400)).encode()) <= 440


@pytest.mark.parametrize("n,k", [(2, 24), (80, 12), (30, 29)])
def test_exact_neighbors_including_tied_self(n, k):
    rng = np.random.default_rng(22)
    a = models.normalize(rng.normal(size=(n, 24)).astype("f"))
    a[: min(n, 20)] = a[0]
    neighbors, scores = graph.neighbors(a, k)
    assert neighbors.shape == (n, min(n - 1, k))
    assert not np.any(neighbors == np.arange(n)[:, None])
    dot = a @ a.T
    np.fill_diagonal(dot, -np.inf)
    assert np.allclose(
        np.sort(dot, axis=1)[:, ::-1][:, : scores.shape[1]], scores, atol=1e-5
    )
    assert np.allclose(np.take_along_axis(dot, neighbors, axis=1), scores, atol=1e-5)


def verify_tree(nodes, paths):
    n = len(paths)
    offset = 0
    for level, ids in enumerate(paths.T):
        current = [node for node in nodes if node["level"] == level]
        assert [node["count"] for node in current] == list(np.bincount(ids))
        assert sum(node["count"] for node in current) == n
        for i, node in enumerate(current):
            assert node["id"] == offset + i and node["label"]
            assert node["examples"]
            assert all(ids[e] == i for e in node["examples"])
            if not level:
                assert node["parent"] == -1
            else:
                parent = nodes[node["parent"]]
                assert parent["level"] == level - 1
                assert len(np.unique(paths[ids == i, level - 1])) == 1
                assert (
                    sum(
                        child["count"]
                        for child in current
                        if child["parent"] == parent["id"]
                    )
                    == parent["count"]
                )
        offset += len(current)


@pytest.mark.parametrize("n", [2, 7, 16, 80, 480])
def test_graph_and_topics(n):
    rng = np.random.default_rng(7)
    a = models.normalize(rng.normal(size=(n, 16)).astype("f"))
    i, d = graph.neighbors(a)
    paths = graph.hierarchy(a, i, d)
    assert np.array_equal(paths, graph.hierarchy(a, i, d))
    links = [sample_link(i, title=f"topic {i % 9} belonging") for i in range(n)]
    nodes = topics.tree(links, records.texts(links), a, paths)
    verify_tree(nodes, paths)
    if n < 24:
        xy = layout.project(a, i, d)
        assert xy.shape == (n, 2) and np.isfinite(layout.atlas(a, xy, paths)).all()


def test_degenerate_no_words():
    x = np.ones((32, 8), dtype="f")
    a = models.normalize(x)
    i, d = graph.neighbors(a)
    paths = graph.hierarchy(a, i, d)
    xy = layout.project(a, i, d)
    assert np.isfinite(xy).all() and len(np.unique(xy, axis=0)) == 32
    assert paths.max() == 0
    links = [sample_link(j, title="3", desc="") for j in range(len(x))]
    nodes = topics.tree(links, ["123"] * len(x), a, paths)
    verify_tree(nodes, paths)
    assert nodes[0]["label"] == "example.org"


def test_profile_headings_respect_the_guide_and_count_only_local_post_paths():
    def link(url):
        return records.parse({"url": url, "library_count": 1, "connection_count": 0})

    links = [
        link(f"https://bsky.app/profile/did:plc:{i % 3}/post/{i}?via=elsewhere")
        for i in range(12)
    ] + [
        link("https://bsky.app/profile/handle.example/feed/abcd"),
        link("https://bsky.app/profile/handle.example"),
        link("https://example.net/?url=https://bsky.app/profile/test/post/1"),
        link("https://bsky.app.example.net/profile/test/post/2"),
    ]
    paths = np.zeros((len(links), 2), np.int32)
    title = "Profile Did · Bsky App"
    nodes = [
        {"level": level, "label": title, "terms": ["profile did", "bsky app"]}
        for level in range(2)
    ]
    topics.describe_profiles(nodes, paths, links, guided=True)
    assert nodes[0]["label"] == title
    assert nodes[1]["label"] == "Bluesky posts · 3 profiles"
    assert nodes[1]["terms"] == ["12 post links", "bsky.app"]
    assert nodes[1]["address_label"]
    assert not paths.any()


def test_mixed_groups_fall_back_to_words_and_preserve_generated_names():
    opaque = "plc " + "x" * 24
    nodes = [
        {
            "level": 0,
            "label": opaque,
            "terms": [opaque, "profile did", "bird migration"],
            "generated": generated,
        }
        for generated in (True, False)
    ]
    first = records.parse(
        {
            "url": "https://bsky.app/profile/birds.example/post/1",
            "library_count": 1,
            "connection_count": 0,
        }
    )
    links = [first, sample_link()] * 16
    paths = np.repeat([0, 1], 16).reshape(-1, 1)
    topics.describe_profiles(nodes, paths, links, guided=False)
    assert nodes[0]["label"] == opaque
    assert nodes[1]["label"] == "Bird Migration"
    assert nodes[1]["terms"] == ["bird migration"]
    assert not nodes[1].get("address_label")


def test_sparse_topics_use_observed_patterns_without_a_generation(
    tmp_path, monkeypatch
):
    links = [
        records.parse(
            {
                "url": f"https://{i}.org/{i}.pdf?tracking=unrelated",
                "library_count": 1,
                "connection_count": 0,
            }
        )
        for i in range(24)
    ]
    assert topics.address_heading(links) == ".org sites · PDF files"
    assert topics.address_heading(links[:3]) is None
    assert topics.address_heading([sample_link(i) for i in range(24)]) is None
    paths = np.zeros((len(links), 1), np.int32)
    vectors = models.normalize(np.ones((len(links), 2), "f"))
    nodes = topics.tree(links, records.texts(links), vectors, paths)
    assert nodes[0]["missing_text"] == len(links)
    assert nodes[0]["address_label"]
    monkeypatch.setattr(
        naming, "local_server", lambda *_a, **_kw: pytest.fail("No inference needed")
    )
    monkeypatch.setattr(
        catalog, "_encode", lambda texts, *_a, **_k: np.ones((len(texts), 2), "f")
    )
    named, _ = naming.name_topics(
        nodes,
        paths,
        links,
        vectors,
        tmp_path / "qwen.json",
        tmp_path,
        threads=1,
        offline=True,
    )
    assert named[0]["label"] == ".org sites · PDF files"
    assert not named[0].get("generated")


def test_graph_catalog_preserves_leaves(tmp_path, monkeypatch):
    paths = np.array([[i // 90, i // 20, i // 5] for i in range(160)], np.int32)
    a = models.normalize(
        np.random.default_rng(1).normal(size=(len(paths), 16)).astype("f")
    )
    links = [sample_link(i, title="planet " + str(i)) for i in range(len(a))]
    nodes = topics.tree(links, records.texts(links), a, paths)
    guide = {"red": "Mars", "blue": "Neptune", "unused": "not selected"}
    codes = [["red", "blue"][i % 2] for i in range(32)]
    sections, refined = naming.guided_paths(a, paths, guide, codes)
    assert sections == ["red", "blue"] and np.array_equal(paths[:, -1], refined[:, -1])
    assert np.all(refined[:, 0] == refined[:, -1] % 2)
    with pytest.raises(ValueError, match="one catalog"):
        naming.guided_paths(a, paths, guide, codes[:-1])
    with pytest.raises(ValueError):
        catalog.validate([])
    assert naming._clean("not a heading: <script>") is None
    assert naming._clean(" AT Protocol. ") == "AT Protocol"

    @contextmanager
    def fake(*args, **kw):
        yield object()

    monkeypatch.setattr(models.Model, "prepare", lambda *a, **k: Path("."))
    monkeypatch.setattr(naming, "local_server", fake)
    monkeypatch.setattr(
        naming, "_title", lambda _, prompt, *args: ["topic " + storage.key(prompt)[:5]]
    )

    def encode(texts, *args, **kwargs):
        return catalog.centered(
            np.random.default_rng(42).normal(size=(len(texts), 16)).astype("f")
        )

    monkeypatch.setattr(catalog, "_encode", encode)
    tree, refined = naming.name_topics(
        nodes,
        paths,
        links,
        a,
        tmp_path / "labels.json",
        tmp_path,
        threads=1,
        offline=True,
        guide=guide,
    )
    verify_tree(tree, refined)
    monkeypatch.setattr(
        naming,
        "local_server",
        lambda *args, **kw: pytest.fail("Unexpected uncached inference"),
    )
    again, xy = naming.name_topics(
        nodes,
        paths,
        links,
        a,
        tmp_path / "labels.json",
        tmp_path,
        threads=1,
        offline=True,
        guide=guide,
    )
    assert again == tree and np.array_equal(xy, refined)


def test_extractive_heading_ignores_repetition():
    assert topics.short_heading(["job", "jobs", "workplace"]) == "Job · Workplace"
    assert (
        topics.short_heading(["ai agents", "agent", "claude code"])
        == "AI Agents · Claude Code"
    )
    assert (
        topics.short_heading(["artificial intelligence", "ai", "tech"])
        == "Artificial Intelligence · Tech"
    )


def test_rank_names_competes_against_other_topics():
    x = np.eye(3, dtype="f")
    names = [("wind", "farm"), ("wind", "turbines"), ("wind", "rain")]
    # First topic owns "wind", second and third have better alternatives.
    candidates = np.stack([x[0], x[0], x[0], x[1], x[1], x[2]])
    assert catalog._choose(names, candidates, x).tolist() == [0, 1, 1]
    # Even identical embeddings should prefer a unique label if one exists.
    options = catalog._choose(names, np.vstack([x, x]), x)
    assert len({pair[i] for pair, i in zip(names, options, strict=True)}) == 3


def test_catalog_smoothing_does_not_cross_self_or_disconnected():
    ids = np.array([0, 0, 1, 1, 2, 2])
    neighbors = np.array([[1, 2], [0, 2], [3, 0], [2, 0], [5, 5], [4, 4]])
    scores = np.array([[0.9, 0.1], [0.3, 0.5], [0.4, 0.4]])
    combined = catalog._smooth(scores, ids, neighbors)
    assert np.allclose(combined[:2], scores[:2] + 0.8 * scores[[1, 0]])
    assert np.array_equal(combined[2], scores[2])


def test_exemplar_prompt_contains_evidence_across_group():
    links = [sample_link(i, f"Topic number {i}") for i in range(120)]
    node = {"examples": [0, 1], "terms": ["topic", "number"]}
    evidence = naming._evidence(node, np.arange(120), links)
    assert len(node["examples"]) == 8 and len(evidence["titles"]) == 8
    assert evidence["top sources (%)"] == {"example.org": 100}
    assert evidence["titles"][0][1].startswith("Topic number 0")
    assert max(node["examples"]) > 50
    assert all(
        links[i].display in title
        for i, (_, title) in zip(node["examples"], evidence["titles"], strict=True)
    )


def test_catalog_cpu_only(monkeypatch, tmp_path):
    links = [sample_link(i, title=f"Topic in geography {i}") for i in range(40)]
    rng = np.random.default_rng(1)
    a = models.normalize(rng.normal(size=(40, 16)).astype("f"))
    ids = np.arange(40)
    paths = np.column_stack([ids // 20, ids // 10])
    nodes = topics.tree(links, records.texts(links), a, paths)

    def encode(texts, *args, **kw):
        return models.normalize(rng.normal(size=(len(texts), 16)).astype("f"))

    monkeypatch.setattr(catalog, "_encode", encode)
    monkeypatch.setattr(
        naming, "local_server", lambda *a, **kw: pytest.fail("Unexpected LLM")
    )
    guide = {"red": "Mars", "blue": "Neptune"}
    tree, refined = naming.name_topics(
        nodes,
        paths,
        links,
        a,
        tmp_path / "qwen.json",
        tmp_path,
        threads=1,
        offline=True,
        guide=guide,
        generate=False,
    )
    verify_tree(tree, refined)
    assert all(n["label"] in guide for n in tree if n["parent"] < 0)
    assert not (tmp_path / "qwen.json").exists()


@pytest.mark.parametrize(
    "reply",
    [
        "oops",
        "{}",
        '{"heading":7}',
        '{"heading":"<a>"}',
        '{"heading":"Mars","alternate":null}',
    ],
)
def test_heading_fallback_when_model_outputs_bad_json(monkeypatch, reply):
    monkeypatch.setattr(naming, "_complete", lambda *args, **kw: reply)
    assert naming._title(None, "prompt", naming.HEADING) == (
        ["Mars"] if "Mars" in reply else []
    )


def test_naming_avoids_minority_person():
    links = [sample_link(i, title="Mountain trails") for i in range(100)]
    links[2] = sample_link(2, title="Kelly Smith on mountain trails")
    labels = ["Hiking trails", "Kelly Smith hikes"]
    assert naming._supported(labels, range(len(links)), links) == ["Hiking trails"]
    for i in range(20):
        links[i] = links[2]
    assert naming._supported(labels, range(len(links)), links) == labels
    assert naming._supported([], range(len(links)), links) == []


def test_parent_heading_repair_uses_only_ambiguous_sections():
    def item(name):
        return {"label": name, "count": 10, "terms": [name.casefold()]}

    layer = [item(name) for name in ("Research", "research", "Plants", "Books")]
    groups = [[item(s)] for s in ("Universities", "Journals", "Plants", "Poetry")]

    def predict(_, prompts, _call):
        assert len(prompts) == 3
        assert "Poetry" not in "".join(prompts)
        return [
            ["Research", "Academic institutions"],
            ["Academic institutions", "Scholarly publishing"],
            ["Plants", "Botany"],
        ]

    naming._distinguish(layer, groups, predict)
    assert [n["label"] for n in layer] == [
        "Academic institutions",
        "Scholarly publishing",
        "Botany",
        "Books",
    ]
    assert layer[0]["initial_label"] == "Research"
    assert "initial_label" not in layer[-1]
    naming._distinguish(layer, groups, lambda *_: pytest.fail("No collisions left"))


def test_parent_heading_repair_has_unique_fallbacks():
    layer = [
        {"label": "Science", "count": 1, "terms": terms, "generated": True}
        for terms in (["physics"], [], [])
    ]
    groups = [[{"label": name, "count": 1}] for name in ("Light", "Trees", "Fungi")]
    naming._distinguish(layer, groups, lambda *_: [[], [], []])
    assert [n["label"] for n in layer] == ["Physics", "Science (2)", "Science"]
    assert [bool(n.get("generated")) for n in layer] == [False, False, True]


def test_repeated_titles_distinguish_links_without_query_strings():
    from sembleverse.publish import _previews

    links = [
        records.Link(
            "https://bsky.app/profile/team.test/post/abcdefg?share=hidden",
            "Bluesky",
            "",
            "bsky.app",
            "link",
            1,
            2,
        ),
        records.Link(
            "https://bsky.app/profile/news.test",
            "Bluesky",
            "",
            "bsky.app",
            "link",
            2,
            3,
        ),
        records.Link(
            "https://bsky.app/profile/name.test/post/1234567",
            "Bluesky",
            "Local public transit",
            "bsky.app",
            "link",
            2,
            3,
        ),
        records.Link(
            "https://bsky.app/settings", "Preferences", "", "bsky.app", "link", 1, 0
        ),
    ]
    assert list(_previews(links)) == [
        ["@team.test · post …bcdefg", True],
        ["@news.test", True],
        ["Local public transit"],
        [],
    ]
