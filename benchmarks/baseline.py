"""Extract the pinned upstream baseline without checking out another tree."""

import hashlib
import subprocess
from pathlib import Path

from sembleverse import models, storage

REVISION = "20639508f7e8683c5a1c49b45d75f62aa8e5b7af"
DIGESTS = {
    "embed_semble.py": "e542fd5ecd4c1323dfa660024de3b8028c017b8b671def8af52980bac19f4667",
    "explore.template.html": "e756a764891c03fee551063b2677bce936fa684363e8656a0b5ea5efaffc9ba3",
}


def main():
    directory = Path(".local/legacy")
    file = models.ENCODERS["gemma"].directory(Path("data/models")) / models.GEMMA_FILE
    for name, digest in DIGESTS.items():
        raw = subprocess.check_output(["git", "show", f"{REVISION}:{name}"])
        if hashlib.sha256(raw).hexdigest() != digest:
            raise ValueError(f"Unknown upstream revision of {name}")
        if name == "embed_semble.py":
            # Use the same weights, bypass the upstream CLI's global HF cache.
            raw = raw.replace(
                b'"--hf-repo",\n        MODEL_ID,',
                f'"--model",\n        "{file}",'.encode(),
            )
        storage.write(directory / name, raw)
        print(directory / name)


if __name__ == "__main__":
    main()
