"""
Measures process launches and throughput of a compute manager for different values of max_batch_size

Runs a real server, compute manager, and worker subprocesses on this machine. Usage:

    python benchmark.py <worker env bin directory> <replicate number> <output json> [batch sizes]

The worker environment needs orb-models and a QCEngine whose ORB harness supports batches. The weights should have been
downloaded already, and OMP_NUM_THREADS should be set to 4.
"""

import json
import os
import random
import sys
import tempfile
import threading
import time

import numpy as np
import qcengine
from qcelemental.models import Molecule

import qcfractalcompute.apps.helpers as helpers
from qcfractal.snowflake import FractalSnowflake
from qcfractalcompute.compute_manager import ComputeManager
from qcfractalcompute.config import FractalComputeConfig
from qcportal.record_models import RecordStatusEnum

N_TASKS = 16
N_CORES = 4
BATCH_SIZES = [1, 4, 8, 16]

n_launches = 0
_run_conda_command = helpers.run_conda_command


def _counting_run(conda_env_name, cmd, *args):
    global n_launches
    n_launches += cmd[1].endswith("qcengine_compute.py")
    return _run_conda_command(conda_env_name, cmd, *args)


helpers.run_conda_command = _counting_run


def make_molecules():
    """Randomly displaced water, ethane, propane, and an enyne (3 to 11 atoms)"""

    rng = np.random.default_rng(0)
    molecules = []
    for i in range(N_TASKS):
        molecule = qcengine.get_molecule(["water", "ethane", "propane", "eneyne"][i % 4])
        geometry = np.ravel(molecule.geometry) + rng.normal(0, 0.05, 3 * len(molecule.symbols))
        molecules.append(Molecule(symbols=molecule.symbols, geometry=geometry))
    return molecules


def measure(max_batch_size):
    global n_launches

    with FractalSnowflake(compute_workers=0) as server, tempfile.TemporaryDirectory() as tmpdir:
        client = server.client()
        _, record_ids = client.add_singlepoints(
            make_molecules(), "orb", "gradient", "orb-v3-direct-omol", None, keywords={"device": "cpu"}
        )

        executor = {
            "type": "local",
            "max_workers": 1,
            "cores_per_worker": N_CORES,
            "memory_per_worker": 8,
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
            "worker_s": manager.statistics.total_cpu_hours * 3600 / N_CORES,
            "energies": [r.properties["return_energy"] for r in records],
            "gradients": [np.ravel(r.return_result).tolist() for r in records],
        }


if __name__ == "__main__":
    worker_bin, replicate, output_path = sys.argv[1], int(sys.argv[2]), sys.argv[3]

    # Only affects the worker processes
    os.environ["PATH"] = worker_bin + os.pathsep + os.environ["PATH"]

    # The first process is slower, since its files are not in the page cache yet
    measure(N_TASKS)

    # Different order for each replicate
    sizes = [int(x) for x in sys.argv[4:]] or BATCH_SIZES
    sizes = random.Random(replicate).sample(sizes, len(sizes))
    results = [{"replicate": replicate, **measure(size)} for size in sizes]

    with open(output_path, "w") as f:
        json.dump(results, f)
