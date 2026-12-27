"""Run llama.cpp against local GGUFs for the duration of a build. No TCP listener."""

import os
import shutil
import subprocess
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path

import httpx


@contextmanager
def local_server(path: Path, *, embedding: bool, threads: int, pool_last: bool = False):
    exe = shutil.which("llama-server")
    if not exe:
        raise FileNotFoundError(
            "This option needs llama-server. Put a recent llama.cpp build in .local/llama/ "
            "or choose ./run build --model fast --labels terms"
        )
    folder = Path(".local/tmp")
    folder.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=folder) as temp:
        # Keep the UNIX socket name short even in deeply nested checkouts.
        socket = os.path.relpath(Path(temp) / "model.sock")
        cmd = [
            str(Path(exe).resolve()),
            "--model",
            str(path.resolve()),
            "--offline",
            "--host",
            "model.sock",
            "--no-webui",
            "--no-slots",
            "--no-warmup",
            "--cache-ram",
            "0",
            "--threads",
            str(threads),
            "--log-verbosity",
            "2",
        ]
        if pool_last:
            cmd += ["--pooling", "last"]
        if embedding:
            # Keep the optional causal models on the smaller batch. For the
            # Gemma encoder, more concurrent short inputs keep Vulkan occupied.
            slots, batch = (32, 2048) if pool_last else (64, 4096)
            cmd += [
                "--embedding",
                "--parallel",
                str(slots),
                "--ctx-size",
                str(1024 * slots),
                "--batch-size",
                str(batch),
                "--ubatch-size",
                str(batch),
            ]
        else:
            cmd += ["--parallel", "4", "--ctx-size", "16384", "--reasoning", "off"]
        with (Path(temp) / "server.log").open("w+") as log:
            proc = subprocess.Popen(cmd, stdout=log, stderr=log, cwd=temp)
            try:
                with httpx.Client(
                    transport=httpx.HTTPTransport(uds=socket),
                    base_url="http://localhost",
                    timeout=180,
                    trust_env=False,
                ) as client:
                    deadline = time.monotonic() + 180
                    while time.monotonic() < deadline and proc.poll() is None:
                        try:
                            if client.get("/health", timeout=2).status_code == 200:
                                break
                        except httpx.TransportError:
                            pass
                        time.sleep(0.1)
                    else:
                        log.seek(0)
                        raise RuntimeError(
                            f"Local llama-server failed to start. {log.read()[-1500:]}"
                        )
                    yield client
            finally:
                proc.terminate()
                try:
                    proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
