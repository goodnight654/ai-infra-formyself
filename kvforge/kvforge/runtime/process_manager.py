"""Bounded subprocess lifecycle management for vLLM engines."""

from __future__ import annotations

import os
import signal
import subprocess
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Mapping, Sequence, TextIO


@dataclass
class ManagedProcess:
    name: str
    command: Sequence[str]
    environment: Mapping[str, str]
    log_path: Path
    process: subprocess.Popen[str] | None = field(default=None, init=False)
    _log_handle: TextIO | None = field(default=None, init=False)

    def start(self) -> "ManagedProcess":
        if self.process is not None:
            raise RuntimeError(f"process already started: {self.name}")
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self._log_handle = self.log_path.open("w", encoding="utf-8")
        self.process = subprocess.Popen(
            [str(item) for item in self.command],
            env=dict(self.environment),
            stdout=self._log_handle,
            stderr=subprocess.STDOUT,
            text=True,
            start_new_session=True,
        )
        return self

    @property
    def pid(self) -> int | None:
        return self.process.pid if self.process else None

    def poll(self) -> int | None:
        return self.process.poll() if self.process else None

    def terminate(self, grace_sec: float = 12.0) -> None:
        if self.process is None:
            return
        if self.process.poll() is None:
            os.killpg(self.process.pid, signal.SIGTERM)
            try:
                self.process.wait(timeout=grace_sec)
            except subprocess.TimeoutExpired:
                os.killpg(self.process.pid, signal.SIGKILL)
                self.process.wait(timeout=5)
        if self._log_handle is not None:
            self._log_handle.close()
        self.process = None
        self._log_handle = None


def wait_for_http(
    url: str,
    processes: Sequence[ManagedProcess],
    timeout_sec: float = 120.0,
    interval_sec: float = 0.5,
) -> None:
    deadline = time.monotonic() + timeout_sec
    last_error = "not attempted"
    # Local vLLM health checks must never be sent through desktop HTTP proxy
    # variables. ProxyHandler({}) disables environment-derived proxies.
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    while time.monotonic() < deadline:
        for process in processes:
            returncode = process.poll()
            if returncode is not None:
                raise RuntimeError(
                    f"{process.name} exited with {returncode}; log={process.log_path}"
                )
        try:
            with opener.open(url, timeout=2) as response:
                if 200 <= response.status < 500:
                    return
        except (urllib.error.URLError, TimeoutError, ConnectionError) as exc:
            last_error = str(exc)
        time.sleep(interval_sec)
    raise TimeoutError(f"server not ready after {timeout_sec}s: {url}; last={last_error}")
