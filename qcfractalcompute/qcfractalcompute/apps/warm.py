from __future__ import annotations

import json
import subprocess
import tempfile
import threading
import time
import weakref
from typing import Any, Dict, List, Optional

from qcfractalcompute.run_scripts import get_script_path

# A process waits this much longer (in seconds) than we do, so that it doesn't end just when it is needed
IDLE_MARGIN = 10

# The process of the current parsl worker, which is either a thread or a process of its own
_worker = threading.local()


class WarmProcess:
    """
    A process that runs batches of tasks one after another, so that whatever the harness caches stays loaded
    """

    def __init__(self, conda_env_name: Optional[str], program: str, cwd: Optional[str], max_idle_time: float):
        from .helpers import conda_popen_args  # Avoids a circular import

        self.key = (conda_env_name, program)
        self.last_used = time.monotonic()
        self.n_tasks = 0

        # Without anything to do, the process ends by itself. This gives back its memory (and GPU)
        cmd = ["python3", get_script_path("qcengine_compute.py"), "--serve", str(max_idle_time + IDLE_MARGIN)]
        self.stderr = tempfile.TemporaryFile("w+", errors="replace")
        self.proc = subprocess.Popen(
            **conda_popen_args(conda_env_name, cmd, cwd, {}, live=True),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=self.stderr,
            text=True,
        )

        # Without its stdin, the process ends. This happens when the thread of the worker ends. If the worker is
        # a process and it is killed, the operating system does the same
        weakref.finalize(self, self.proc.stdin.close)

    def run(self, function_kwargs: Dict[str, Any]) -> List[Any]:
        """
        Run a single batch. If this raises an exception, the process can't be used anymore
        """

        # Only keep the output of this batch
        self.stderr.seek(0)
        self.stderr.truncate()

        n_tasks = len(function_kwargs["inputs"])
        self.n_tasks += n_tasks

        try:
            self.proc.stdin.write(json.dumps(function_kwargs) + "\n")
            self.proc.stdin.flush()
            line = self.proc.stdout.readline()
        except BrokenPipeError:
            line = ""

        if not line:
            returncode = self.proc.wait()
            self.stderr.seek(0)
            raise RuntimeError(f"Process failed with error code {returncode}\nstderr: {self.stderr.read()}")

        try:
            results = json.loads(line)
        except json.JSONDecodeError:
            raise RuntimeError(f"Failed to parse JSON from process stdout: {line}")

        if not isinstance(results, list) or len(results) != n_tasks:
            raise RuntimeError(f"Process did not return a list of {n_tasks} results")

        self.last_used = time.monotonic()
        return results

    def stop(self):
        try:
            self.proc.stdin.close()
        except BrokenPipeError:
            pass

        try:
            self.proc.wait(timeout=30)
        except subprocess.TimeoutExpired:
            self.proc.kill()
            self.proc.wait()

        self.proc.stdout.close()
        self.stderr.close()


def stop_warm_process():
    """
    Stop the process of this worker (if there is one), so that something else can use its resources
    """

    process = _worker.__dict__.pop("process", None)
    if process is not None:
        process.stop()


def run_warm(
    conda_env_name: Optional[str],
    program: str,
    cwd: Optional[str],
    max_idle_time: float,
    function_kwargs: Dict[str, Any],
    max_tasks: Optional[int] = None,
) -> List[Any]:
    """
    Run a batch in the process of this worker, starting a process if needed

    A process that would exceed max_tasks with this batch is replaced first.
    """

    process = getattr(_worker, "process", None)

    if process is not None:
        is_idle = time.monotonic() - process.last_used > max_idle_time
        is_used_up = max_tasks is not None and process.n_tasks + len(function_kwargs["inputs"]) > max_tasks
        if is_idle or is_used_up or process.key != (conda_env_name, program):
            stop_warm_process()
            process = None

    if process is None:
        process = _worker.process = WarmProcess(conda_env_name, program, cwd, max_idle_time)

    try:
        return process.run(function_kwargs)
    except Exception:
        stop_warm_process()
        raise
