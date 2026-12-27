"""Install a checksum-pinned Linux x86-64 llama.cpp release under this checkout."""

import argparse
import platform
import tarfile
import tempfile
from pathlib import Path

import httpx

from .storage import checksum

VERSION = "b13723"
BUILDS = {
    "cpu": (
        "ubuntu-x64",
        "4a2064cac615891310966cfe621f3c6a81b22a37536c92b88ea513dd6e9bf54b",
    ),
    "vulkan": (
        "ubuntu-vulkan-x64",
        "3aacac48c85a45077219cf5ec8b9b43535c8b0e9257c6d3fb2aa1c512cae65e8",
    ),
}


def install(base: Path, variant: str):
    target = base / "llama"
    if (target / "llama-server").exists():
        print(
            f"Using existing {target}/llama-server. Move the directory aside to change builds."
        )
        return
    if platform.system() != "Linux" or platform.machine() != "x86_64":
        raise SystemExit(
            "Supply llama-server on PATH or in .local/llama/ on this platform."
        )
    if target.exists():
        raise SystemExit(
            f"{target} already exists. Move it aside to install this build."
        )
    build, digest = BUILDS[variant]
    filename = f"llama-{VERSION}-bin-{build}.tar.gz"
    url = (
        f"https://github.com/ggml-org/llama.cpp/releases/download/{VERSION}/{filename}"
    )
    print(f"Downloading {url}", flush=True)
    base.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=base) as tmp:
        folder = Path(tmp)
        dest = folder / filename
        with httpx.stream("GET", url, timeout=120, follow_redirects=True) as resp:
            resp.raise_for_status()
            with dest.open("wb") as file:
                for block in resp.iter_bytes(1024 * 1024):
                    file.write(block)
        if checksum(dest) != digest:
            raise ValueError("Unexpected llama.cpp archive digest")
        with tarfile.open(dest, mode="r:gz") as archive:
            archive.extractall(folder, filter="data")
        binary = next(folder.glob("*/llama-server"))
        binary.parent.rename(target)
    print(f"Installed {target}/llama-server")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("variant", choices=list(BUILDS), nargs="?", default="cpu")
    install(Path(".local"), parser.parse_args().variant)
