"""Run a disposable worker. A missing OS isolation facility is a hard error."""

from __future__ import annotations

import json
import os
import shutil
import signal
import subprocess
import sys
from pathlib import Path

SOURCE = Path(__file__).resolve().parent


def backend() -> str | None:
    if sys.platform == "darwin":
        return shutil.which("sandbox-exec", path="/usr/bin")
    if sys.platform == "linux":
        return shutil.which("bwrap", path="/usr/bin:/bin")
    return None


def command(job: Path, args: list[str]) -> list[str]:
    tool = backend()
    if not tool or sys.prefix == sys.base_prefix:
        raise RuntimeError(
            "ISOLATION_UNAVAILABLE: use a dedicated venv with sandbox-exec or bubblewrap"
        )
    runtime = [Path(sys.base_prefix).resolve(), Path(sys.prefix).resolve(), SOURCE, job]
    out = job / "output"
    if any(job.is_relative_to(p) for p in runtime[:-1]):
        raise ValueError("job must be outside the runtime")
    child = [sys.executable, "-I", "-B", str(SOURCE / "_worker.py"), *args]
    if Path(tool).name == "sandbox-exec":
        reads = " ".join(f"(subpath {json.dumps(str(p))})" for p in runtime)
        profile = f"""(version 1)
        (deny default) (import "system.sb") (allow file-map-executable {reads})
        (allow process-exec (literal {json.dumps(str(Path(sys.executable).resolve()))}))
        (allow sysctl-read file-read-metadata)
        (allow file-read* {reads} (literal {json.dumps(str(SOURCE.parent))}) (subpath "/System") (subpath "/usr/lib")
          (subpath "/usr/share") (subpath "/private/var/db/timezone")
          (subpath "/private/etc") (literal "/dev/urandom") (literal "/dev/random"))
        (allow file-read* file-write* (literal "/dev/null"))
        (allow file-write* (subpath {json.dumps(str(out))}))
        """
        return [tool, "-p", profile, *child]
    cmd = [
        tool,
        "--unshare-all",
        "--die-with-parent",
        "--new-session",
        "--cap-drop",
        "ALL",
        "--proc",
        "/proc",
        "--dev",
        "/dev",
        "--tmpfs",
        "/tmp",
    ]
    for folder in [Path("/usr"), Path("/lib"), Path("/lib64"), *runtime]:
        if folder.exists():
            cmd.extend(["--ro-bind", str(folder), str(folder)])
    return [*cmd, "--bind", str(out), str(out), "--chdir", str(job), "--", *child]


def invoke(job: Path, args: list[str], timeout: int = 120, prior: bytes = b"") -> None:
    job = job.resolve()
    out = job / "output"
    out.mkdir()
    if prior:
        (out / "ledger.jsonl").write_bytes(prior)
    env = {
        "HOME": str(out),
        "TMPDIR": str(out),
        "LANG": "C.UTF-8",
        "TZ": "UTC",
        "OPENBLAS_NUM_THREADS": "1",
        "OMP_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
    }
    with (job / "worker.log").open("xb") as log:
        with subprocess.Popen(
            command(job, args),
            cwd=job,
            env=env,
            start_new_session=True,
            stdin=subprocess.DEVNULL,
            stdout=log,
            stderr=log,
        ) as proc:
            try:
                code = proc.wait(timeout)
            except subprocess.TimeoutExpired as exc:
                os.killpg(proc.pid, signal.SIGKILL)
                raise RuntimeError("WORKER_TIMEOUT") from exc
    if code:
        with (job / "worker.log").open("rb") as stream:
            stream.seek(max(0, os.fstat(stream.fileno()).st_size - 1500))
            raise RuntimeError("WORKER_FAILED: " + stream.read().decode(errors="replace"))
    if any(
        p.is_symlink() or not (p.is_dir() or (p.is_file() and p.stat().st_nlink == 1))
        for p in out.rglob("*")
    ):
        raise ValueError("invalid worker artifact")
