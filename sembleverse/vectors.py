"""Reuse vectors even when individual rows are edited, removed or reordered."""

import hashlib
from pathlib import Path
from zipfile import BadZipFile

import numpy as np

from . import models, records
from .storage import key, save_arrays

CACHE_VERSION = 1
PRESETS = {
    "fast": ("blink", "blink-en"),
    "compact": ("blink", "blink-en", "gemma"),
    "hybrid": ("blink", "blink-en", "gemma"),
    **{name: (name,) for name in models.ENCODERS},
}


def text_keys(texts):
    return np.fromiter(
        (hashlib.blake2b(text.encode(), digest_size=16).digest() for text in texts),
        dtype="S16",
        count=len(texts),
    )


def cached_vectors(
    texts: list[str],
    name: str,
    folder: Path,
    models_dir: Path,
    *,
    threads: int,
    offline: bool,
    fresh: bool = False,
) -> tuple[np.ndarray, str, int]:
    spec = models.ENCODERS[name]
    version = f"{CACHE_VERSION}:{spec.revision}"
    if name in models.PREFIXES:
        version = key(version, models.PREFIXES[name], "gguf-batches-v2")
    ids = text_keys(texts)
    fingerprint = hashlib.sha256(version.encode() + ids.tobytes()).hexdigest()
    dest = folder / f"{name}-vectors.npz"
    previous = {}
    if dest.exists() and not fresh:
        try:
            with np.load(dest, allow_pickle=False) as archive:
                if str(archive["version"]) == version:
                    old_ids, old = archive["ids"], archive["vectors"]
                    if (
                        old.shape == (len(old_ids), spec.dims)
                        and old.dtype == np.float32
                        and np.allclose(np.linalg.norm(old, axis=1), 1.0, atol=1e-4)
                    ):
                        if np.array_equal(old_ids, ids):
                            return old, fingerprint, 0
                        previous = dict(zip(old_ids, old, strict=True))
        except (ValueError, KeyError, OSError, EOFError, BadZipFile):
            print(f"Discarding invalid cache {dest}")

    missing = {h: t for h, t in zip(ids, texts, strict=True) if h not in previous}
    if missing:
        with models.encoder(
            name, models_dir, threads=threads, offline=offline
        ) as model:
            # Keep completed chunks for slow contextual encoders across interruptions.
            keys = list(missing)
            step = 8192 if name not in ("blink", "blink-en") else len(keys)
            for start in range(0, len(keys), step):
                batch = keys[start : start + step]
                vec = models.encode(model, [missing[h] for h in batch])
                previous.update(zip(batch, vec, strict=True))
                if start + step < len(keys):
                    print(
                        f"{name} · {start + step:,}/{len(missing):,} new inputs",
                        flush=True,
                    )
                    save_arrays(
                        dest,
                        ids=np.array(list(previous), dtype="S16"),
                        vectors=np.array(list(previous.values())),
                        version=version,
                    )
    result = np.stack([previous[h] for h in ids])
    save_arrays(dest, ids=ids, vectors=result, version=version)
    return result, fingerprint, len(missing)


def origin(preset, parts):
    """Fit centering only on documents, so a query uses the same coordinate system."""
    if preset == "fast":
        return [v.mean(0) for v in parts]
    if preset in ("compact", "hybrid"):
        return parts[-1][:, : 256 if preset == "compact" else 768].mean(0)
    return None


def combine(preset: str, parts: list[np.ndarray], mean=None) -> np.ndarray:
    if len(parts) == 1:
        return parts[0]
    if mean is None:
        mean = origin(preset, parts)
    # Concatenation makes the dot product a weighted sum of cosine scores.
    if preset == "fast":
        centered = []
        for component, center in zip(parts, mean, strict=True):
            delta = component - center
            zero = np.linalg.norm(delta, axis=1) < 1e-5
            delta[zero] = component[zero]
            centered.append(models.normalize(delta))
        parts = centered
    elif preset in ("compact", "hybrid"):
        context = parts[2][:, :256] if preset == "compact" else parts[2]
        gain = np.float32(2**0.5 if preset == "compact" else 2)
        parts = [*parts[:2], gain * models.normalize(context - mean)]
    return models.normalize(np.column_stack(parts))


def components(
    texts: list[str],
    preset: str,
    folder: Path,
    models_dir: Path,
    *,
    links=None,
    **options,
):
    if preset in ("fast", "hybrid") and (links is None or len(links) != len(texts)):
        raise ValueError(f"{preset} requires metadata for every input")
    if preset == "fast":
        texts = records.fast_texts(links, texts)
        folder = folder / "fast"
    parts, signatures = [], []
    for name in PRESETS[preset]:
        inputs, cache = texts, folder
        if name == "gemma" and preset == "hybrid":
            inputs = [records.contextual(row) for row in links]
            cache = folder / "context"
        v, signature, missing = cached_vectors(
            inputs, name, cache, models_dir, **options
        )
        print(f"{name} · {missing:,} new inputs · {len(texts):,} links", flush=True)
        parts.append(v)
        signatures.append(signature)
    return parts, signatures


def embed(texts, preset, folder, models_dir, **options):
    parts, signatures = components(texts, preset, folder, models_dir, **options)
    features = np.ascontiguousarray(combine(preset, parts))
    # Identical texts can yield slightly different floats across inference
    # backends. Only reuse a graph for the exact matrix it was computed from.
    digest = hashlib.sha256(features).hexdigest()
    return features, key("combine-2", preset, signatures, digest)
