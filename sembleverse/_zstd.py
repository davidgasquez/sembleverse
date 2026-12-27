"""Strict streaming zstd reader and writer with CLI fallback.

Uses the pinned ``zstandard`` package when available and falls back to the
``zstd`` executable on ``PATH``. Multi-frame (concatenated) zstd streams are
supported cleanly, and truncated frames, empty streams, and trailing garbage
raise ``ValueError``.
"""

from __future__ import annotations

import io
import shutil
import subprocess
from collections.abc import Iterator
from contextlib import contextmanager
from typing import BinaryIO

try:
    import zstandard as _zstd_mod
except ImportError:  # pragma: no cover - fallback path tested explicitly
    _zstd_mod = None

CHUNK_SIZE = 256 * 1024
HAS_ZSTD = _zstd_mod is not None


class StrictZstdReader(io.RawIOBase):
    """Streaming reader over one or more concatenated zstd frames.

    Unlike ``zstandard.ZstdDecompressor.stream_reader``, this raises
    ``ValueError`` on truncated frames, empty streams, and trailing non-zstd
    bytes.
    """

    def __init__(self, source: BinaryIO, *, chunk_size: int = CHUNK_SIZE) -> None:
        if _zstd_mod is None:  # pragma: no cover
            raise RuntimeError("zstandard module is not available")
        self._source = source
        # A tiny run-length encoded block may expand to 128 KiB. Bound
        # allocations per decompress() call even for highly repetitive data.
        self._chunk_size = min(2048, chunk_size)
        self._dctx = _zstd_mod.ZstdDecompressor(max_window_size=128 * 1024 * 1024)
        self._dobj = None
        self._unused = b""
        self._pending = b""
        self._offset = 0
        self._eof = False
        self._saw_bytes = False
        self.frames = 0

    def readable(self) -> bool:
        return True

    def readinto(self, b: bytearray | memoryview) -> int:
        data = self.read(len(b))
        n = len(data)
        b[:n] = data
        return n

    def read(self, size: int = -1) -> bytes:
        if self._eof:
            return b""
        if size is None or size < 0:
            chunks: list[bytes] = []
            while True:
                part = self.read(self._chunk_size)
                if not part:
                    break
                chunks.append(part)
            return b"".join(chunks)

        while self._offset >= len(self._pending):
            if self._unused:
                raw = self._unused
                self._unused = b""
            else:
                raw = self._source.read(self._chunk_size)
                if not raw:
                    if self._dobj is not None:
                        raise ValueError("truncated zstd frame")
                    if not self._saw_bytes:
                        raise ValueError("empty zstd stream")
                    self._eof = True
                    return b""
                self._saw_bytes = True

            if self._dobj is None:
                self._dobj = self._dctx.decompressobj()
            try:
                out = self._dobj.decompress(raw)
            except _zstd_mod.ZstdError as exc:
                raise ValueError(f"invalid zstd stream: {exc}") from exc

            if self._dobj.eof:
                self.frames += 1
                self._unused = self._dobj.unused_data
                self._dobj = None
            if out:
                self._pending = out
                self._offset = 0

        end = self._offset + size
        chunk = self._pending[self._offset : end]
        self._offset = end
        if self._offset >= len(self._pending):
            self._pending = b""
            self._offset = 0
        return chunk


class _CliZstdReader(io.RawIOBase):
    """Streaming reader backed by ``zstd -dc`` when python-zstandard is absent."""

    def __init__(self, source: BinaryIO, zstd_bin: str) -> None:
        self._proc = subprocess.Popen(
            [zstd_bin, "-d", "-c", "-q"],
            stdin=source,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        assert self._proc.stdout is not None
        assert self._proc.stderr is not None
        self._stdout = self._proc.stdout
        self._stderr = self._proc.stderr
        self._eof = False
        self._finished = False
        self.frames = 0

    def readable(self) -> bool:
        return True

    def readinto(self, b: bytearray | memoryview) -> int:
        data = self.read(len(b))
        n = len(data)
        b[:n] = data
        return n

    def read(self, size: int = -1) -> bytes:
        if self._eof:
            return b""
        data = self._stdout.read(size)
        if data:
            return data
        self._eof = True
        self._finish(check=True)
        return b""

    def _finish(self, *, check: bool) -> None:
        if self._finished:
            return
        self._finished = True
        try:
            self._stdout.close()
        except OSError:
            pass
        if not check and self._proc.poll() is None:
            self._proc.terminate()
        stderr_bytes = self._stderr.read()
        self._stderr.close()
        code = self._proc.wait()
        if check and code != 0:
            detail = stderr_bytes.decode("utf-8", errors="replace").strip()
            raise ValueError(
                f"zstd decompression failed (exit {code})"
                + (f": {detail}" if detail else "")
            )

    def close(self) -> None:
        try:
            self._finish(check=False)
        finally:
            super().close()


@contextmanager
def open_zstd_reader(
    source: BinaryIO,
    *,
    chunk_size: int = CHUNK_SIZE,
    prefer_cli: bool = False,
) -> Iterator[io.BufferedReader]:
    """Yield a buffered binary stream decompressing one or more zstd frames.

    Raises ``ValueError`` on corrupt, empty, or truncated zstd data.
    """
    if not prefer_cli and _zstd_mod is not None:
        raw_reader = StrictZstdReader(source, chunk_size=chunk_size)
        buffered = io.BufferedReader(raw_reader, buffer_size=chunk_size)
        try:
            yield buffered
        finally:
            buffered.close()
        return

    zstd_bin = shutil.which("zstd")
    if not zstd_bin:
        raise RuntimeError(
            "zstd decompression requires the 'zstandard' package or 'zstd' on PATH"
        )
    cli_reader = _CliZstdReader(source, zstd_bin)
    buffered = io.BufferedReader(cli_reader, buffer_size=chunk_size)
    try:
        yield buffered
    finally:
        buffered.close()


@contextmanager
def open_zstd_writer(
    destination: BinaryIO,
    *,
    level: int = 3,
    prefer_cli: bool = False,
) -> Iterator[BinaryIO]:
    """Yield a writable binary stream compressing into zstd with content checksum."""
    if not (1 <= level <= 19):
        raise ValueError(
            f"zstd compression level must be between 1 and 19, got {level}"
        )

    if not prefer_cli and _zstd_mod is not None:
        cctx = _zstd_mod.ZstdCompressor(level=level, write_checksum=True)
        with cctx.stream_writer(destination, closefd=False) as writer:
            yield writer
        return

    zstd_bin = shutil.which("zstd")
    if not zstd_bin:
        raise RuntimeError(
            "zstd compression requires the 'zstandard' package or 'zstd' on PATH"
        )
    proc = subprocess.Popen(
        [zstd_bin, f"-{level}", "--check", "-q", "-c"],
        stdin=subprocess.PIPE,
        stdout=destination,
        stderr=subprocess.PIPE,
    )
    assert proc.stdin is not None
    assert proc.stderr is not None
    failed = False
    try:
        yield proc.stdin
    except BaseException:
        failed = True
        raise
    finally:
        try:
            proc.stdin.close()
        except OSError:
            pass
        if failed and proc.poll() is None:
            proc.terminate()
        stderr_bytes = proc.stderr.read()
        proc.stderr.close()
        code = proc.wait()
        if not failed and code != 0:
            detail = stderr_bytes.decode("utf-8", errors="replace").strip()
            raise RuntimeError(
                f"zstd compression failed (exit {code})"
                + (f": {detail}" if detail else "")
            )
