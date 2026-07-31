#!/usr/bin/env -S uv run --script
# /// script
# requires-python = "==3.13.*"
# dependencies = [
#   "numba>=0.61.2",
#   "numpy>=2.3,<3",
#   "scikit-learn>=1.8,<2",
#   "umap-learn==0.5.9.post2",
# ]
# ///

"""Embed Semble links, discover and label clusters, and build the map."""

import argparse
import base64
import gzip
import hashlib
import json
import os
import re
import shutil
import subprocess
import tempfile
import time
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from urllib.parse import unquote, urlsplit

import numpy as np
import umap
from numpy.typing import NDArray
from pynndescent import NNDescent
from sklearn.cluster import HDBSCAN
from sklearn.decomposition import PCA

MODEL_ID = "ggml-org/embeddinggemma-300M-qat-q4_0-GGUF"
MODEL_PROMPT = "task: clustering | query: "
EMBEDDING_DIMENSIONS = 768
THREAD_COUNT = min(12, os.cpu_count() or 1)
NEIGHBOR_COUNT = 8
RANDOM_SEED = 42
PAYLOAD_MARKER = "__SEMBLE_MAP_GZIP_BASE64__"

Record = dict[str, str | int]
FloatArray = NDArray[np.float32]
IntArray = NDArray[np.int32]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("data/semble-links.jsonl"),
        help="Metadata JSONL from export_semble.py",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data"),
        help="Analysis output directory (default: data)",
    )
    parser.add_argument(
        "--template",
        type=Path,
        default=Path("explore.template.html"),
        help="HTML template containing the payload marker",
    )
    parser.add_argument(
        "--html",
        type=Path,
        default=Path("explore.html"),
        help="Self-contained HTML output (default: explore.html)",
    )
    parser.add_argument(
        "--benchmark",
        type=int,
        metavar="N",
        help="Embed a spread of N records, report throughput, and exit",
    )
    return parser.parse_args()


def clean_space(value: str) -> str:
    return re.sub(r"\s+", " ", value).strip()


def load_records(path: Path) -> list[Record]:
    records: list[Record] = []
    urls: set[str] = set()
    with path.open(encoding="utf-8") as source:
        for line_number, line in enumerate(source, 1):
            try:
                raw = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(
                    f"{path}:{line_number}: invalid JSON: {error}"
                ) from error
            if not isinstance(raw, dict):
                raise TypeError(f"{path}:{line_number}: expected a JSON object")

            url = raw.get("url")
            if not isinstance(url, str) or not url.strip():
                raise ValueError(f"{path}:{line_number}: missing URL")
            if url in urls:
                raise ValueError(f"{path}:{line_number}: duplicate URL {url!r}")
            urls.add(url)

            record: Record = {"url": url}
            for field in ("title", "description", "site_name", "type"):
                value = raw.get(field, "")
                if not isinstance(value, str):
                    raise TypeError(f"{path}:{line_number}: {field} must be a string")
                record[field] = clean_space(value)
            for field in ("library_count", "connection_count"):
                value = raw.get(field)
                if not isinstance(value, int) or value < 0:
                    raise ValueError(
                        f"{path}:{line_number}: {field} must be a non-negative integer"
                    )
                record[field] = value
            records.append(record)

    if len(records) < 2:
        raise ValueError(f"{path}: expected at least two records")
    print(f"loaded {len(records):,} distinct links from {path}")
    return records


def domain(url: str) -> str:
    host = urlsplit(url).hostname or ""
    return host.removeprefix("www.").lower()


def url_words(url: str) -> str:
    parts = urlsplit(url)
    text = unquote(f"{parts.hostname or ''} {parts.path}")
    return clean_space(re.sub(r"[-_/.:]+", " ", text))


def title(record: Record) -> str:
    value = str(record["title"])
    return value if value else url_words(str(record["url"]))[:160]


def embedding_text(record: Record) -> str:
    parts = [
        f"title: {title(record)[:240]}",
        f"description: {str(record['description'])[:700]}",
        f"site: {str(record['site_name'])[:120]}",
        f"url: {url_words(str(record['url']))[:280]}",
    ]
    text = clean_space(" ".join(parts))
    return text.encode("utf-8")[:440].decode("utf-8", errors="ignore")


def embed(records: list[Record]) -> tuple[FloatArray, float]:
    executable = shutil.which("llama-embedding")
    if executable is None:
        raise RuntimeError(
            "llama-embedding is required; install llama.cpp with embedding support"
        )

    print(
        f"embedding with {MODEL_ID} at {EMBEDDING_DIMENSIONS} dimensions "
        f"on {THREAD_COUNT} CPU threads"
    )
    descriptor, name = tempfile.mkstemp(prefix="semble-embeddinggemma.", suffix=".txt")
    input_path = Path(name)
    with os.fdopen(descriptor, "w", encoding="utf-8") as input_file:
        for index, record in enumerate(records):
            if index:
                input_file.write("\n")
            text = clean_space(embedding_text(record))
            input_file.write(f"{MODEL_PROMPT}{text}")

    command = [
        executable,
        "--hf-repo",
        MODEL_ID,
        "--threads",
        str(THREAD_COUNT),
        "--threads-batch",
        str(THREAD_COUNT),
        "--ctx-size",
        "512",
        "--batch-size",
        "2048",
        "--ubatch-size",
        "512",
        "--embd-output-format",
        "raw",
        "--file",
        str(input_path),
        "--no-escape",
        "--log-verbosity",
        "2",
        "--no-perf",
    ]

    encode_started = time.perf_counter()
    vectors = np.empty((len(records), EMBEDDING_DIMENSIONS), dtype=np.float32)
    with tempfile.TemporaryFile(mode="w+", encoding="utf-8") as errors:
        process = subprocess.Popen(
            command,
            stdout=subprocess.PIPE,
            stderr=errors,
            text=True,
            encoding="utf-8",
        )
        if process.stdout is None:
            process.terminate()
            raise RuntimeError("llama-embedding did not expose its output stream")
        try:
            row_count = 0
            trailing_vector_count = 0
            for line in process.stdout:
                if not line.strip():
                    continue
                vector = np.fromstring(line, dtype=np.float32, sep=" ")
                if row_count == len(records):
                    if vector.shape != (EMBEDDING_DIMENSIONS,):
                        raise RuntimeError(
                            f"llama-embedding returned trailing output: {line[:120]!r}"
                        )
                    trailing_vector_count += 1
                    continue
                if vector.shape != (EMBEDDING_DIMENSIONS,):
                    raise RuntimeError(
                        f"llama-embedding row {row_count + 1} has shape {vector.shape}"
                    )
                vectors[row_count] = vector
                row_count += 1
                if row_count % 1_000 == 0 or row_count == len(records):
                    print(f"embedded {row_count:,}/{len(records):,} links", flush=True)
        except BaseException:
            process.terminate()
            process.wait()
            raise
        finally:
            process.stdout.close()
            input_path.unlink(missing_ok=True)

        return_code = process.wait()
        errors.seek(0)
        error_output = errors.read().strip()
        if return_code:
            raise RuntimeError(
                f"llama-embedding failed with exit code {return_code}: {error_output}"
            )

    if row_count != len(records):
        raise RuntimeError(
            f"llama-embedding returned {row_count:,} vectors for {len(records):,} records"
        )
    if trailing_vector_count:
        raise RuntimeError(
            f"llama-embedding returned {trailing_vector_count:,} extra vectors; "
            "an input may exceed the model context"
        )
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    if not np.isfinite(vectors).all() or (norms <= 0).any():
        raise RuntimeError("llama-embedding returned invalid vectors")
    vectors /= norms
    encode_seconds = time.perf_counter() - encode_started
    print(
        f"encoded {len(records):,} records in {encode_seconds:.1f}s "
        f"({len(records) / encode_seconds:.2f}/s)"
    )
    return vectors, encode_seconds


def cache_metadata(input_path: Path, count: int) -> dict[str, str | int]:
    with input_path.open("rb") as source:
        digest = hashlib.file_digest(source, "sha256").hexdigest()
    return {
        "input_sha256": digest,
        "count": count,
        "model": MODEL_ID,
        "prompt": MODEL_PROMPT,
        "dimensions": EMBEDDING_DIMENSIONS,
    }


def load_or_embed(
    records: list[Record], input_path: Path, output_dir: Path
) -> FloatArray:
    vectors_path = output_dir / "semble-vectors.npy"
    metadata_path = output_dir / "semble-vectors.json"
    expected = cache_metadata(input_path, len(records))
    if vectors_path.exists() and metadata_path.exists():
        actual = json.loads(metadata_path.read_text(encoding="utf-8"))
        if actual == expected:
            vectors = np.load(vectors_path)
            if vectors.shape != (len(records), EMBEDDING_DIMENSIONS):
                raise RuntimeError(
                    f"{vectors_path} has shape {vectors.shape}; remove the invalid cache"
                )
            print(f"reusing validated embedding cache from {vectors_path}")
            return np.asarray(vectors, dtype=np.float32)

    output_dir.mkdir(parents=True, exist_ok=True)
    vectors, _ = embed(records)
    descriptor, name = tempfile.mkstemp(
        dir=output_dir, prefix=".semble-vectors.", suffix=".npy"
    )
    os.close(descriptor)
    pending = Path(name)
    try:
        np.save(pending, vectors)
        os.replace(pending, vectors_path)
    finally:
        pending.unlink(missing_ok=True)
    atomic_write(
        metadata_path,
        (
            json.dumps(expected, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
        ).encode(),
    )
    print(f"cached full embeddings in {vectors_path}")
    return vectors


def reduce_with_pca(vectors: FloatArray) -> FloatArray:
    print("reducing embeddings to 50 dimensions with PCA")
    return np.asarray(
        PCA(n_components=50, random_state=RANDOM_SEED).fit_transform(vectors),
        dtype=np.float32,
    )


def project(vectors: FloatArray) -> FloatArray:
    print("projecting PCA vectors to 2D with UMAP")
    coordinates = umap.UMAP(
        n_components=2,
        n_neighbors=30,
        min_dist=0.06,
        metric="cosine",
        random_state=RANDOM_SEED,
        low_memory=True,
        verbose=True,
    ).fit_transform(vectors)
    return np.asarray(coordinates, dtype=np.float32)


def cluster(vectors: FloatArray) -> IntArray:
    print("building a 10D UMAP space for HDBSCAN")
    cluster_space = umap.UMAP(
        n_components=10,
        n_neighbors=30,
        min_dist=0,
        metric="cosine",
        random_state=RANDOM_SEED,
        low_memory=True,
        verbose=True,
    ).fit_transform(vectors)
    minimum_size = max(100, len(vectors) // 100)
    raw = HDBSCAN(
        min_cluster_size=minimum_size,
        min_samples=15,
        cluster_selection_method="leaf",
        n_jobs=-1,
        copy=False,
    ).fit_predict(cluster_space)

    stable_ids = np.unique(raw[raw >= 0])
    if len(stable_ids) < 2:
        raise RuntimeError(
            f"HDBSCAN found {len(stable_ids)} stable clusters; adjust its parameters"
        )

    labels = raw.astype(np.int32)
    noise = labels < 0
    if noise.any():
        centroids = np.stack(
            [vectors[labels == cluster_id].mean(axis=0) for cluster_id in stable_ids]
        )
        centroids /= np.linalg.norm(centroids, axis=1, keepdims=True)
        labels[noise] = stable_ids[np.argmax(vectors[noise] @ centroids.T, axis=1)]

    remap = {old: new for new, old in enumerate(np.unique(labels))}
    labels = np.asarray([remap[int(value)] for value in labels], dtype=np.int32)
    print(
        f"found {len(remap)} clusters; assigned {noise.sum():,} density outliers "
        "to their nearest cluster centroid"
    )
    return labels


def semantic_neighbors(vectors: FloatArray, count: int) -> IntArray:
    print(f"finding {count} approximate cosine neighbors per link")
    graph_neighbor_count = max(32, count + 1)
    index = NNDescent(
        vectors,
        n_neighbors=graph_neighbor_count,
        metric="cosine",
        random_state=RANDOM_SEED,
        low_memory=True,
        n_jobs=-1,
        verbose=True,
    )
    graph_indices, _ = index.neighbor_graph
    neighbors = np.empty((len(vectors), count), dtype=np.int32)
    for row, indices in enumerate(graph_indices):
        chosen = [int(value) for value in indices if value != row][:count]
        if len(chosen) != count:
            raise RuntimeError(f"point {row} has only {len(chosen)} graph neighbors")
        neighbors[row] = chosen
    return neighbors


def representative_samples(
    records: list[Record], vectors: FloatArray, labels: IntArray
) -> list[dict[str, object]]:
    samples: list[dict[str, object]] = []
    for cluster_id in np.unique(labels):
        indices = np.flatnonzero(labels == cluster_id)
        centroid = vectors[indices].mean(axis=0)
        centroid /= np.linalg.norm(centroid)
        central = indices[np.argsort(vectors[indices] @ centroid)[-10:][::-1]]
        domains = Counter(domain(str(records[index]["url"])) for index in indices)
        samples.append(
            {
                "cluster": int(cluster_id),
                "size": len(indices),
                "common_domains": [name for name, _ in domains.most_common(8)],
                "examples": [
                    {
                        "title": title(records[index])[:180],
                        "description": str(records[index]["description"])[:240],
                    }
                    for index in central
                ],
            }
        )
    return samples


def label_clusters(samples: list[dict[str, object]]) -> dict[int, str]:
    prompt = (
        "Name each semantic cluster in the supplied Semble link samples. "
        "Use a specific, neutral noun phrase of 2 to 5 words. Distinguish neighboring "
        "topics. Do not use the words cluster, links, websites, miscellaneous, or other. "
        "Return only a compact JSON object in this exact shape, with one item for every "
        'numeric ID: {"labels":[{"cluster":0,"label":"Example Topic"}]}\n\n'
        + json.dumps(samples, ensure_ascii=False)
    )
    print(f"asking pi -p to label {len(samples)} clusters")
    result = subprocess.run(
        ["pi", "--no-tools", "--no-session", "--thinking", "low", "-p", prompt],
        check=False,
        capture_output=True,
        text=True,
    )

    if result.returncode:
        raise RuntimeError(
            f"pi failed with exit code {result.returncode}: {result.stderr}"
        )
    try:
        response = result.stdout.strip()
        if response.startswith("```"):
            response = response.split("\n", 1)[1].rsplit("```", 1)[0]
        payload = json.loads(response)
    except json.JSONDecodeError as error:
        raise ValueError(f"pi returned invalid JSON: {result.stdout}") from error

    expected: set[int] = set()
    for sample in samples:
        cluster_id = sample["cluster"]
        if not isinstance(cluster_id, int):
            raise TypeError(f"sample has a non-integer cluster ID: {sample!r}")
        expected.add(cluster_id)
    labels: dict[int, str] = {}
    for item in payload.get("labels", []):
        if not isinstance(item, dict):
            raise TypeError(f"pi returned an invalid label item: {item!r}")
        cluster_id = item.get("cluster")
        raw_label = item.get("label")
        if not isinstance(raw_label, str):
            raise TypeError(f"pi returned a non-string label: {item!r}")
        label = clean_space(raw_label)
        if cluster_id not in expected or not 2 <= len(label.split()) <= 5:
            raise ValueError(f"pi returned an invalid cluster label: {item!r}")
        labels[cluster_id] = label
    if labels.keys() != expected:
        raise ValueError(
            f"pi labeled cluster IDs {sorted(labels)}, expected {sorted(expected)}"
        )
    return labels


def cluster_metadata(
    coordinates: FloatArray, labels: IntArray, names: dict[int, str]
) -> list[dict[str, str | int | float]]:
    clusters: list[dict[str, str | int | float]] = []
    for cluster_id in np.unique(labels):
        points = coordinates[labels == cluster_id]
        clusters.append(
            {
                "id": int(cluster_id),
                "label": names[int(cluster_id)],
                "count": len(points),
                "x": round(float(np.median(points[:, 0])), 4),
                "y": round(float(np.median(points[:, 1])), 4),
            }
        )
    return clusters


def point_rows(
    records: list[Record],
    coordinates: FloatArray,
    labels: IntArray,
    neighbors: IntArray,
) -> list[list[object]]:
    rows: list[list[object]] = []
    for index, record in enumerate(records):
        rows.append(
            [
                round(float(coordinates[index, 0]), 4),
                round(float(coordinates[index, 1]), 4),
                int(labels[index]),
                title(record)[:220],
                str(record["url"]),
                domain(str(record["url"])),
                str(record["description"])[:500],
                int(record["library_count"]),
                int(record["connection_count"]),
                neighbors[index].tolist(),
            ]
        )
    return rows


def atomic_write(path: Path, content: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.")
    pending = Path(name)
    try:
        with os.fdopen(descriptor, "wb") as output:
            output.write(content)
        os.replace(pending, path)
    finally:
        pending.unlink(missing_ok=True)


def write_outputs(
    output_dir: Path,
    template_path: Path,
    html_path: Path,
    records: list[Record],
    coordinates: FloatArray,
    labels: IntArray,
    neighbors: IntArray,
    names: dict[int, str],
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    labels_path = output_dir / "cluster-labels.json"
    embedding_path = output_dir / "semble-embedding.npz"
    payload_path = output_dir / "semble-map.json.gz"

    labels_json = json.dumps(
        {"model": "pi", "labels": names},
        ensure_ascii=False,
        indent=2,
        sort_keys=True,
    ).encode()
    atomic_write(labels_path, labels_json + b"\n")

    np.savez_compressed(
        embedding_path,
        coordinates=coordinates,
        clusters=labels,
        neighbors=neighbors,
    )

    payload = {
        "version": 1,
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "model": MODEL_ID,
        "count": len(records),
        "clusters": cluster_metadata(coordinates, labels, names),
        "points": point_rows(records, coordinates, labels, neighbors),
    }
    raw = json.dumps(
        payload, ensure_ascii=False, separators=(",", ":"), check_circular=False
    ).encode()
    compressed = gzip.compress(raw, compresslevel=9, mtime=0)
    atomic_write(payload_path, compressed)

    template = template_path.read_text(encoding="utf-8")
    if template.count(PAYLOAD_MARKER) != 1:
        raise ValueError(
            f"{template_path} must contain exactly one {PAYLOAD_MARKER!r} marker"
        )
    encoded = base64.b64encode(compressed).decode()
    html = template.replace(PAYLOAD_MARKER, encoded)
    atomic_write(html_path, html.encode())

    print(f"wrote embeddings and projection to {embedding_path}")
    print(f"wrote {len(compressed) / 1_000_000:.1f} MB payload to {payload_path}")
    print(f"wrote self-contained explorer to {html_path}")


def main() -> None:
    args = parse_args()
    records = load_records(args.input)
    if args.benchmark is not None:
        if not 2 <= args.benchmark <= len(records):
            raise ValueError(f"--benchmark must be between 2 and {len(records)}")
        step = max(1, len(records) // args.benchmark)
        sample = records[::step][: args.benchmark]
        _, encode_seconds = embed(sample)
        estimated_hours = encode_seconds * len(records) / len(sample) / 3600
        print(
            f"full encoding estimate on {THREAD_COUNT} threads: {estimated_hours:.2f}h"
        )
        return

    vectors = load_or_embed(records, args.input, args.output_dir)
    reduced = reduce_with_pca(vectors)
    coordinates = project(reduced)
    labels = cluster(reduced)
    neighbors = semantic_neighbors(vectors, NEIGHBOR_COUNT)
    samples = representative_samples(records, vectors, labels)
    names = label_clusters(samples)
    write_outputs(
        args.output_dir,
        args.template,
        args.html,
        records,
        coordinates,
        labels,
        neighbors,
        names,
    )


if __name__ == "__main__":
    main()
