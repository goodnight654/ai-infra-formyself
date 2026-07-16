from __future__ import annotations

import os
import subprocess
import sys
import time

import psutil

from scripts.run_g11_lmcache_matrix import _sample_process_tree_rss


def test_rss_sampler_follows_child_that_starts_a_new_session() -> None:
    child = subprocess.Popen(
        [sys.executable, "-c", "import time; data=bytearray(8*1024*1024); time.sleep(10)"],
        start_new_session=True,
    )
    try:
        deadline = time.monotonic() + 3
        sample = {"pids": []}
        while time.monotonic() < deadline:
            sample = _sample_process_tree_rss(psutil.Process(os.getpid()))
            if child.pid in sample["pids"]:
                break
            time.sleep(0.02)
        assert child.pid in sample["pids"]
        assert int(sample["process_count"]) >= 2
        assert int(sample["summed_process_rss_bytes"]) > 8 * 1024**2
    finally:
        child.terminate()
        child.wait(timeout=3)
