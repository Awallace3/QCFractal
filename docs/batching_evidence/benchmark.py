"""
Measures process launches and throughput of a compute manager for different values of max_batch_size

Runs a real server, compute manager, and worker subprocesses on this machine. Usage:

    python benchmark.py <worker env bin directory> <replicate number> <output json> [batch sizes]

The worker environment needs rdkit and a QCEngine with compute_batch. QCEngine's RDKit harness does not support
batches itself, so a subclass that runs its inputs in sequence is registered in the worker processes.
"""

import json
import os
import random
import sys
import tempfile
import threading
import time

from qcelemental.models import Molecule

import qcfractalcompute.apps.helpers as helpers
from qcfractal.snowflake import FractalSnowflake
from qcfractalcompute.compute_manager import ComputeManager
from qcfractalcompute.config import FractalComputeConfig
from qcportal.record_models import RecordStatusEnum

N_TASKS = 32
BATCH_SIZES = [1, 2, 4, 8, 16]

WORKER_HARNESS = """
import qcengine
from qcengine.programs.rdkit import RDKitHarness

class WarmRDKitHarness(RDKitHarness):
    _defaults = {**RDKitHarness._defaults, "name": "rdkit_warm", "max_batch_size": 64}

    def compute_batch(self, inputs, config):
        return [self._compute_item(x, config) for x in inputs]

    def _compute_item(self, input_data, config):
        # Errors are returned, so that they only affect a single input
        try:
            return self.compute(input_data, config)
        except Exception as e:
            return e

qcengine.register_program(WarmRDKitHarness())
"""

n_launches = 0
_run_conda_command = helpers.run_conda_command


def _counting_run(conda_env_name, cmd, *args):
    global n_launches
    n_launches += cmd[1].endswith("qcengine_compute.py")
    return _run_conda_command(conda_env_name, cmd, *args)


helpers.run_conda_command = _counting_run


def measure(max_batch_size):
    global n_launches

    with FractalSnowflake(compute_workers=0) as server, tempfile.TemporaryDirectory() as tmpdir:
        client = server.client()
        molecules = [
            Molecule(
                symbols=["H", "H", "O"],
                geometry=[[1.4, 1.1 + 0.01 * i, 0.0], [-1.4, 1.1, 0.0], [0.0, 0.0, 0.0]],
                connectivity=[[0, 2, 1], [1, 2, 1]],
            )
            for i in range(N_TASKS)
        ]
        _, record_ids = client.add_singlepoints(molecules, "rdkit_warm", "energy", "uff", None)

        executor = {
            "type": "local",
            "max_workers": 1,
            "cores_per_worker": 1,
            "memory_per_worker": 2,
            "compute_tags": ["*"],
            "max_batch_size": max_batch_size,
        }
        config = FractalComputeConfig(
            base_folder=tmpdir,
            cluster="benchmark",
            server={"fractal_uri": server.get_uri(), "verify": False},
            executors={"local": executor},
        )
        manager = ComputeManager(config)
        thread = threading.Thread(target=manager.start, kwargs={"manual_updates": True}, daemon=True)
        thread.start()
        while manager.dflow_kernel is None or "local" not in manager.dflow_kernel.executors:
            time.sleep(0.05)

        # Update often, so that the (configurable) update frequency isn't what is being measured
        n_launches = 0
        start = time.perf_counter()
        while manager.statistics.total_finished_tasks < N_TASKS:
            manager.update(new_tasks=True)
            time.sleep(0.05)
        elapsed = time.perf_counter() - start

        manager.stop()
        thread.join()

        records = client.get_records(record_ids)
        assert all(r.status == RecordStatusEnum.complete for r in records)
        assert manager.statistics.total_successful_tasks == N_TASKS
        return {
            "max_batch_size": max_batch_size,
            "n_tasks": N_TASKS,
            "launches": n_launches,
            "elapsed_s": elapsed,
            "worker_s": manager.statistics.total_cpu_hours * 3600,
            "energies": [r.return_result for r in records],
        }


if __name__ == "__main__":
    worker_bin, replicate, output_path = sys.argv[1], int(sys.argv[2]), sys.argv[3]

    with tempfile.TemporaryDirectory() as harness_dir:
        with open(os.path.join(harness_dir, "sitecustomize.py"), "w") as f:
            f.write(WORKER_HARNESS)

        # Only affects the worker processes
        os.environ["PATH"] = worker_bin + os.pathsep + os.environ["PATH"]
        os.environ["PYTHONPATH"] = harness_dir
        os.environ["OMP_NUM_THREADS"] = "1"

        # Different order for each replicate
        sizes = [int(x) for x in sys.argv[4:]] or BATCH_SIZES
        sizes = random.Random(replicate).sample(sizes, len(sizes))
        results = [{"replicate": replicate, **measure(size)} for size in sizes]

    with open(output_path, "w") as f:
        json.dump(results, f)
