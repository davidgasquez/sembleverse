"""Small, atomic, non-pickle artifacts under the requested data directory."""

import hashlib
import os
import shutil
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from tempfile import NamedTemporaryFile, mkdtemp, mkstemp
from zipfile import BadZipFile

import orjson


@contextmanager
def temporary_path(destination: Path) -> Iterator[Path]:
    """Allocate a private file on the same filesystem for atomic replacement."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    fd, name = mkstemp(dir=destination.parent, prefix=".semble-", suffix=".tmp")
    os.close(fd)
    path = Path(name)
    try:
        yield path
    finally:
        path.unlink(missing_ok=True)


class DigestReader:
    """Track the exact bytes consumed by a compressor or decompressor."""

    def __init__(self, source):
        self._source = source
        self._hasher = hashlib.sha256()
        self.bytes_read = 0

    def read(self, size=-1):
        block = self._source.read(size)
        self._hasher.update(block)
        self.bytes_read += len(block)
        return block

    @property
    def hexdigest(self):
        return self._hasher.hexdigest()


def publish_files(*pairs: tuple[Path, Path]) -> None:
    """Replace staged siblings. Roll back earlier replacements on a later I/O error."""
    for staged, dest in pairs:
        if dest.is_symlink() or (dest.exists() and dest.is_dir() != staged.is_dir()):
            raise ValueError(f"Cannot replace incompatible destination {dest}")

    undo = []
    private = {}
    try:
        for staged, dest in pairs:
            previous = None
            if dest.exists():
                if dest.parent not in private:
                    private[dest.parent] = Path(
                        mkdtemp(dir=dest.parent, prefix=".rollback-")
                    )
                previous = private[dest.parent] / dest.name
                if dest.is_dir():
                    os.replace(dest, previous)
                else:
                    # Preserve the old file without copying a large archive.
                    try:
                        os.link(dest, previous)
                    except (NotImplementedError, OSError):
                        # Some removable drives do not implement hard links.
                        os.replace(dest, previous)
            undo.append((staged, dest, previous))
            os.replace(staged, dest)
    except BaseException:
        # If rollback itself fails, keep the old files for manual recovery.
        for staged, dest, previous in reversed(undo):
            if not staged.exists():
                os.replace(dest, staged)
            if previous and not dest.exists():
                os.replace(previous, dest)
        for folder in private.values():
            shutil.rmtree(folder, ignore_errors=True)
        raise
    for folder in private.values():
        shutil.rmtree(folder, ignore_errors=True)


@contextmanager
def writing(path: Path) -> Iterator:
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as handle:
        temp = Path(handle.name)
        try:
            yield handle
            handle.close()
            os.replace(temp, path)
        finally:
            temp.unlink(missing_ok=True)


def write(path: Path, data: bytes):
    with writing(path) as f:
        f.write(data)


def write_json(path: Path, value):
    write(
        path,
        orjson.dumps(value, option=orjson.OPT_INDENT_2 | orjson.OPT_SERIALIZE_NUMPY)
        + b"\n",
    )


def save_arrays(path: Path, **arrays):
    import numpy as np

    with writing(path) as f:
        np.savez(f, **arrays)


def cached_arrays(path: Path, signature: str, *names: str):
    """A missing or interrupted stage should only cost a recomputation."""
    import numpy as np

    if path.is_file():
        try:
            with np.load(path, allow_pickle=False) as data:
                if str(data["key"]) == signature:
                    return tuple(data[name] for name in names)
        except (ValueError, KeyError, OSError, EOFError, BadZipFile):
            print(f"Discarding invalid cache {path}")
    return None


def cached_object(path: Path):
    if path.is_file():
        try:
            data = orjson.loads(path.read_bytes())
            if isinstance(data, dict):
                return data
        except (ValueError, OSError):
            pass
        print(f"Discarding invalid cache {path}")
    return {}


def checksum(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def key(*parts) -> str:
    return hashlib.sha256(orjson.dumps(parts, option=orjson.OPT_SORT_KEYS)).hexdigest()
