"""Small end-to-end builds using a predictable local stand-in for the encoders."""

from contextlib import contextmanager

import numpy as np
import orjson
import pytest

from embed_semble import arguments, build
from sembleverse import layout, models, storage


@pytest.fixture()
def independent(tmp_path, monkeypatch):
    calls = []

    class Encoder:
        def encode(self, texts):
            calls.extend(texts)
            return models.normalize(
                np.array(
                    [
                        np.random.default_rng(int(storage.key(s)[:8], 16)).normal(
                            size=256
                        )
                        for s in texts
                    ],
                    dtype="f",
                )
            )

    @contextmanager
    def load(name, root, *, offline, threads):
        assert offline
        yield Encoder()

    monkeypatch.setattr(models, "encoder", load)
    source = tmp_path / "example.jsonl"
    out = tmp_path / "snapshot"
    page = tmp_path / "page.html"
    raw = [
        {
            "url": f"https://example.org/{i}",
            "title": f"Marine biology of species number {i}",
            "library_count": i,
            "connection_count": 0,
        }
        for i in range(12)
    ]
    source.write_bytes(b"".join(orjson.dumps(row) + b"\n" for row in raw))

    def run(*options):
        build(
            arguments(
                [
                    "build",
                    "--offline",
                    "--input",
                    str(source),
                    "-o",
                    str(out),
                    "--html",
                    str(page),
                    *options,
                ]
            )
        )

    return run, raw, calls, source, out, page


def test_rebuild_records_repack_and_reorder(independent, capsys):
    run, raw, calls, source, out, page = independent
    run()
    assert len(calls) == 24
    template = page.read_bytes()
    assert b"{{" not in template
    first = orjson.loads((out / "manifest.json").read_bytes())
    assert first["count"] == len(raw)
    page.unlink()
    run()
    assert "Reusing all stages" in capsys.readouterr().out
    assert len(calls) == 24 and page.read_bytes() == template
    # A missing publisher file invalidates the final build while preserving vectors.
    (out / "cache/scene.json.gz").unlink()
    run()
    assert len(calls) == 24 and page.read_bytes() == template
    raw[0]["title"] = "Marine biology of an edited species"
    source.write_bytes(b"".join(orjson.dumps(row) + b"\n" for row in reversed(raw)))
    run()
    assert len(calls) == 26 and page.read_bytes() != template
    with np.load(out / "semble-embedding.npz") as result:
        assert result["source"] == storage.checksum(source)
        assert np.isfinite(result["coordinates"]).all()
        assert result["hierarchy"].shape[0] == len(raw)
    run("--fresh")
    assert len(calls) == 50


@pytest.mark.parametrize("method", ["pacmap", "localmap"])
def test_real_projection_and_atlas(method):
    from sembleverse import graph

    rng = np.random.default_rng(42)
    a = models.normalize(rng.normal(size=(120, 16)).astype("f"))
    original = a.copy()
    i, s = graph.neighbors(a)
    raw = layout.project(a, i, s, method)
    ids = np.arange(len(a))
    paths = np.column_stack([ids // 60, ids // 20])
    packed = layout.atlas(a, raw, paths)
    for result in (raw, packed):
        assert result.shape == (len(a), 2)
        assert np.isfinite(result).all() and np.ptp(result) > 0
    assert np.array_equal(a, original)
    assert not np.array_equal(raw, packed)


def test_recover_invalid_intermediates(independent):
    run, raw, calls, source, out, page = independent
    run()
    actual = page.read_bytes()
    for path in [
        out / "manifest.json",
        out / "cache/graph.npz",
        out / "cache/pacmap.npz",
    ]:
        path.write_bytes(b"unfinished")
    run()
    assert len(calls) == 24
    assert (out / "cache/graph.npz").stat().st_size > 100
    assert (out / "cache/pacmap.npz").stat().st_size > 100
    assert page.read_bytes() == actual
    assert storage.cached_object(out / "manifest.json")["sha256"] == storage.checksum(
        source
    )


def test_html_safe_ascii85_matches_standard_codec():
    from base64 import a85encode

    from sembleverse import publish

    random = np.random.default_rng(42)
    for length in [*range(19), 1023, 5000, 65541]:
        for raw in (bytes(length), b"\xff" * length, random.bytes(length)):
            encoded = publish.armor(raw)
            reference = (
                a85encode(raw)
                .replace(b"z", b"!!!!!")
                .translate(bytes.maketrans(b'<&"', b"vwx"))
            )
            assert encoded == reference
            assert not set(b'<&"\n').intersection(encoded)
            assert publish.unarmor(encoded) == raw
