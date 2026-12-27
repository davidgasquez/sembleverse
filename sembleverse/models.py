"""Pinned weights only. No user text goes to a model host."""

import base64
import hashlib
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

import httpx
import numpy as np
import orjson

from .storage import checksum, writing


@dataclass(frozen=True)
class Model:
    repo: str
    revision: str
    dims: int
    files: dict[str, str]

    def directory(self, root: Path) -> Path:
        return root / self.repo.split("/")[1]

    def prepare(self, root: Path, *, offline: bool) -> Path:
        folder = self.directory(root)
        for name, digest in self.files.items():
            dest = folder / name
            if dest.is_file() and checksum(dest) == digest:
                continue
            if offline:
                raise FileNotFoundError(
                    f"Missing or damaged {dest}. Run ./run models first."
                )
            print(f"Downloading {self.repo}/{name}", flush=True)
            url = f"https://huggingface.co/{self.repo}/resolve/{self.revision}/{name}"
            with httpx.stream(
                "GET", url, timeout=120, follow_redirects=True
            ) as response:
                response.raise_for_status()
                sha = hashlib.sha256()
                with writing(dest) as f:
                    for part in response.iter_bytes(1024 * 1024):
                        sha.update(part)
                        f.write(part)
                    if sha.hexdigest() != digest:
                        raise ValueError(f"{name} did not match the pinned SHA-256")
        return folder


GEMMA_FILE = "embeddinggemma-300M-qat-Q4_0.gguf"
ENCODERS = {
    "gemma": Model(
        "ggml-org/embeddinggemma-300M-qat-q4_0-GGUF",
        "8dd0ca2a66a8f14470acb0e2a71f801afbc5fb73",
        768,
        {
            GEMMA_FILE: "50d28e22432a148f6f8a86eab3700f92add5d1f54baf7790675a2a4dadbccf26"
        },
    ),
    "blink": Model(
        "minishlab/blink-multilingual-64M",
        "6107aafa513a61d25f7604a2f392f1c0caeca0c9",
        256,
        {
            "config.json": "38526cfc629dd36c9eec41977ff6dcbf54f6f6da65bae8921c0acdaa4f7af6de",
            "model.safetensors": "e5709f744dde2ccdff6799e608308765cb55f7ca9287f33f38bfe2d4a965b3d0",
            "tokenizer.json": "ef35c27d219591f17dede1e0c14f4c5b9ccf5240faad4b1bb24bcbf51470b97d",
        },
    ),
    "blink-en": Model(
        "minishlab/blink-8M",
        "ba7762055430a762ddaa820f27ce1595a8832783",
        256,
        {
            "config.json": "daa72b103b89a3fe0a5620710f518b5723347301a0142eef7b0413600382fa9a",
            "model.safetensors": "9fb42e7cbc2991e70d8b0e617d5cd51a6f8acbef733a1c7ef86b458917ea870c",
            "tokenizer.json": "37cd76732f3877bd1863b9dbc209984ebd70f8361e4e322f8d06426848e0ced1",
        },
    ),
    "granite": Model(
        "ibm-granite/granite-embedding-97m-multilingual-r2",
        "d0638e6c9b1f30388df3fd3187951b547c422883",
        384,
        {
            "onnx/model_quint8_avx2.onnx": "a6022dd8220ea6f6595562a1328ee216f4a94faa55362f2f4747c80f1e78772e",
            "tokenizer.json": "4f2842d568e2724370aec203652a42ac783c7937f8347a1a2cc7506d71f1582f",
        },
    ),
    "jina-nano": Model(
        "jinaai/jina-embeddings-v5-text-nano-clustering-GGUF",
        "bc43da70719b9e941bc2094d8157e3b0ac762c17",
        768,
        {
            "v5-nano-clustering-Q8_0.gguf": "a493561322842a994eb5826e7a6167f9ea715f8e4c21757ce35abfc2b330b8d9"
        },
    ),
    "jina-small": Model(
        "jinaai/jina-embeddings-v5-text-small-clustering-GGUF",
        "5c2369220f49a5533ea59e5f2051496534b32ab2",
        1024,
        {
            "v5-small-clustering-Q8_0.gguf": "c314b003b0f056ed3686031d84bfbaad702b428b9c2b89fc19b924d159e79a2d"
        },
    ),
    "qwen3": Model(
        "Qwen/Qwen3-Embedding-0.6B-GGUF",
        "370f27d7550e0def9b39c1f16d3fbaa13aa67728",
        1024,
        {
            "Qwen3-Embedding-0.6B-Q8_0.gguf": "06507c7b42688469c4e7298b0a1e16deff06caf291cf0a5b278c308249c3e439"
        },
    ),
}

QWEN_FILE = "Qwen3.5-4B-Q4_K_M.gguf"
QWEN = Model(
    "unsloth/Qwen3.5-4B-GGUF",
    "e87f176479d0855a907a41277aca2f8ee7a09523",
    0,
    {QWEN_FILE: "00fe7986ff5f6b463e62455821146049db6f9313603938a70800d1fb69ef11a4"},
)


def normalize(x: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    return x / np.maximum(norms, 1e-12)


class Granite:
    """IBM's AVX2 graph, length-bucketed to avoid paying for unnecessary padding."""

    def __init__(self, path: Path, threads: int):
        import onnxruntime as ort
        from tokenizers import Tokenizer

        self.tokenizer = Tokenizer.from_file(str(path / "tokenizer.json"))
        self.tokenizer.no_padding()
        self.tokenizer.enable_truncation(max_length=192)
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = threads
        opts.inter_op_num_threads = 1
        self.session = ort.InferenceSession(
            str(path / "onnx/model_quint8_avx2.onnx"),
            opts,
            providers=["CPUExecutionProvider"],
        )

    def encode(self, texts: list[str]) -> np.ndarray:
        ids = [row.ids for row in self.tokenizer.encode_batch(texts)]
        order = np.argsort([len(row) for row in ids], kind="stable")
        vectors = np.empty((len(texts), 384), dtype=np.float32)
        for start in range(0, len(order), 32):
            rows = order[start : start + 32]
            tokens = np.zeros((len(rows), len(ids[rows[-1]])), dtype=np.int64)
            mask = np.zeros_like(tokens)
            for i, index in enumerate(rows):
                tokens[i, : len(ids[index])] = ids[index]
                mask[i, : len(ids[index])] = 1
            hidden = self.session.run(
                None, {"input_ids": tokens, "attention_mask": mask}
            )[0]
            vectors[rows] = hidden[:, 0]
        return normalize(vectors)


PREFIXES = {
    "gemma": "task: clustering | query: ",
    "qwen3": "Instruct: Identify the topic or theme of the following web link.\nQuery: ",
    "jina-nano": "",
    "jina-small": "",
}


class GGUFEncoder:
    def __init__(self, client: httpx.Client, name: str):
        self.client = client
        self.prefix = PREFIXES[name]
        self.dims = ENCODERS[name].dims
        self.batch = 256 if name == "gemma" else 128

    def encode(self, texts: list[str]) -> np.ndarray:
        out = np.empty((len(texts), self.dims), dtype=np.float32)
        for start in range(0, len(texts), self.batch):
            batch = [
                self.prefix + s.encode()[:900].decode(errors="ignore")
                for s in texts[start : start + self.batch]
            ]
            response = self.client.post(
                "/v1/embeddings", json={"input": batch, "encoding_format": "base64"}
            )
            response.raise_for_status()
            rows = orjson.loads(response.content)["data"]
            if sorted(row["index"] for row in rows) != list(range(len(batch))):
                raise ValueError("Invalid embedding indices from llama-server")
            for row in rows:
                out[start + row["index"]] = np.frombuffer(
                    base64.b64decode(row["embedding"]), "<f4"
                )
        return normalize(out)


@contextmanager
def encoder(name: str, root: Path, *, offline: bool, threads: int):
    path = ENCODERS[name].prepare(root, offline=offline)
    if name in PREFIXES:
        from .runtime import local_server

        file = next(iter(ENCODERS[name].files))
        with local_server(
            path / file, embedding=True, threads=threads, pool_last=name != "gemma"
        ) as client:
            yield GGUFEncoder(client, name)
    elif name == "granite":
        yield Granite(path, threads)
    else:
        from model2vec_rs import StaticModel

        yield StaticModel.from_pretrained(path, normalize=True)


def encode(model, texts: list[str]) -> np.ndarray:
    result = np.asarray(model.encode(texts), dtype=np.float32)
    # Punctuation and unsupported scripts can yield no tokens for a static model.
    empty = np.linalg.norm(result, axis=1) < 1e-8
    if empty.any():
        result[empty] = model.encode(["unknown document"])[0]
    if not np.isfinite(result).all() or not np.allclose(
        np.linalg.norm(result, axis=1), 1, atol=1e-4
    ):
        raise ValueError("Invalid local embeddings")
    return result
