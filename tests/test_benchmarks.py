"""Small known-answer tests for the comparisons in RESEARCH.md."""

import numpy as np
import pytest

from benchmarks import build, collections, corpus, geometry, labels, measure
from sembleverse import records, storage


def test_repack_keeps_cold_measurements_only_for_identical_data(tmp_path):
    dest, out = tmp_path / "fast", tmp_path / "bench"
    manifest = {"key": "version", "sha256": "input", "files": ["page records"]}
    times = {"build_key": "version", "sha256": "input", "cold_wall_s": 12}
    storage.write_json(out / "cold-fast.json", manifest)
    storage.write_json(out / "wall-fast.json", times)
    storage.write_json(dest / "manifest.json", manifest)
    assert build.previous_build(dest, out, "fast") == (manifest, times)
    storage.write_json(dest / "manifest.json", {**manifest, "files": ["new records"]})
    with pytest.raises(ValueError, match="No matching"):
        build.previous_build(dest, out, "fast")


def test_frozen_map_repack_checks_the_reference_and_the_cold_run(tmp_path):
    dest, out, saved = (tmp_path / d for d in ("map", "bench", "reference"))
    cold = {
        "sha256": "input",
        "key": "version",
        "levels": [2, 4],
        "files": ["graph", "labels", "scene", "cards"],
    }
    displayed = {
        **cold,
        "files": ["original", "names", "second scene", "cards"],
        "levels": [3, 4],
    }
    timing = {"build_key": "version", "sha256": "input"}
    storage.write_json(out / "cold-quality.json", cold)
    storage.write_json(out / "wall-quality.json", timing)
    storage.write_json(dest / "manifest.json", displayed)
    storage.write_json(saved / "manifest.json", displayed)
    with pytest.raises(ValueError, match="No matching"):
        build.previous_build(dest, out, "quality")
    assert build.previous_build(dest, out, "quality", reference=saved) == (cold, timing)
    for field in ("files", "levels", "key", "sha256"):
        changed = {**displayed, field: "different"}
        storage.write_json(dest / "manifest.json", changed)
        with pytest.raises(ValueError, match="Different"):
            build.previous_build(dest, out, "quality", reference=saved)
    storage.write_json(dest / "manifest.json", displayed)
    storage.write_json(saved / "manifest.json", cold)
    with pytest.raises(ValueError, match="Different"):
        build.previous_build(dest, out, "quality", reference=saved)
    receipt = {**timing, "published": displayed}
    storage.write_json(out / "wall-quality.json", receipt)
    assert build.previous_build(dest, out, "quality") == (cold, receipt)


def test_tied_ranks_are_conservative():
    same = np.ones((3, 1), dtype="f")
    results = measure.rank_metrics(np.vstack([same, same]))
    assert results == {"r1": 0, "r10": 1, "mrr": pytest.approx(1 / 3)}
    docs = labels.evaluate(same, np.arange(3), same)
    assert docs["centroid"] == docs["document"] == results


def test_graph_recall_uses_membership_not_order():
    truth = np.array([[1, 2, 3], [2, 3, 4]])
    candidates = np.array([[2, 1], [4, 2]])
    assert geometry.overlap(truth, candidates, 2) == 0.75
    with pytest.raises(ValueError):
        geometry.overlap(truth, candidates, 3)


def test_same_collection_search_excludes_text_clones_and_query_host():
    # 0 has three spurious perfect matches. Only the unrelated external item
    # can beat link 1 once identical text and the source domain are removed.
    values = np.array(
        [[1, 0], [0.8, 0.6], [1, 0], [1, 0], [1, 0]] + [[0, 1]] * 10, dtype="f"
    )
    classes = np.array([0, 0, 1, 1, -1] + [-1] * 10)
    hosts = np.arange(len(values))
    hosts[2] = hosts[0]
    texts = np.arange(len(values))
    texts[3] = texts[0]
    results = collections.metrics(
        values, classes, hosts, texts, True, queries=np.array([0])
    )
    assert results == {
        "queries": 1,
        "hit1": 0,
        "hit10": 1,
        "p10": 0.1,
        "ndcg10": pytest.approx(1 / np.log2(3)),
    }
    counts, totals = collections.metrics(
        values, classes, hosts, texts, True, per_group=True, queries=np.array([0])
    )
    assert counts.tolist() == [1, 0]
    for metric in collections.intervals(counts, totals, totals).values():
        assert metric == {"delta": 0.0, "ci95": [0.0, 0.0]}


def test_published_recommendations_have_eight_slots():
    labels = np.array([0] + [1] * 8 + [0])
    neighbors = np.array([list(range(1, 10))])
    assert corpus.displayed(labels, neighbors, np.array([0])) == {
        "queries": 1,
        "p8": 0,
        "hit8": 0,
    }
    neighbors[0, 0] = 0
    with pytest.raises(ValueError, match="recommend itself"):
        corpus.displayed(labels, neighbors, np.array([0]))


def test_other_sites_audit_requires_the_next_outside_match():
    links = [
        records.parse(
            {
                "url": f"https://{i // 9}.example/{i}",
                "library_count": 1,
                "connection_count": 0,
            }
        )
        for i in range(10)
    ]
    neighbors = (np.arange(10)[:, None] + np.arange(1, 10)) % 10
    rows = [
        [None, link.url, link.host, None, None, 1, 0, ids[:8].tolist()]
        for link, ids in zip(links, neighbors, strict=True)
    ]
    with pytest.raises(ValueError, match="outside sites"):
        corpus.check_cards(rows, links, neighbors)
    rows[0][7].append(9)
    audit = corpus.check_cards(rows, links, neighbors)
    assert audit["no_outside_site_in_eight"] == audit["outside_site_recovered"] == 1
