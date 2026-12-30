"""
Measures the throughput of a compute manager for ORB energies, with and without batches

Runs a real server, compute manager with one worker, and worker processes. Usage:

    python benchmark.py <worker env bin directory> <molecules.json> <output.json> <device> <seed> <rounds>

molecules.json is a list of QCSchema molecules with unique names. Results are written after every measurement.

A mode is how tasks are run and max_batch_size:
    separate      one process per task (batching is off)
    sequential    one process per batch, evaluating one molecule at a time (what is gained by sharing the process)
    native        one process per batch, evaluating the whole batch at once (what the manager and QCEngine really do)
"""

import json
import os
import random
import sys
import tempfile
import threading
import time

from qcfractal.snowflake import FractalSnowflake
from qcfractalcompute.compute_manager import ComputeManager
from qcfractalcompute.config import FractalComputeConfig
from qcportal.molecules import Molecule
from qcportal.record_models import RecordStatusEnum

MODES = [("separate", 1)] + [(kind, size) for kind in ("sequential", "native") for size in (4, 8, 16)]


def measure(kind, max_batch_size, molecules, device):
    os.environ["BENCH_SEQUENTIAL"] = str(int(kind == "sequential"))

    with FractalSnowflake(compute_workers=0) as server, tempfile.TemporaryDirectory() as tmpdir:
        os.environ["BENCH_LOG"] = os.path.join(tmpdir, "worker.jsonl")
        client = server.client()

        # Added one at a time, so that they are claimed in this order
        record_ids = []
        for molecule in molecules:
            _, ids = client.add_singlepoints(
                Molecule(**molecule), "orb", "energy", "orb-v3-direct-omol", None, keywords={"device": device}
            )
            record_ids.extend(ids)
        assert len(set(record_ids)) == len(molecules)

        executor = {
            "type": "local",
            "max_workers": 1,
            "cores_per_worker": int(os.environ["OMP_NUM_THREADS"]),
            "memory_per_worker": 16,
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

        # From before the first claim until the server has accepted the last result. Updates are frequent, so that the
        # (configurable) update frequency isn't what is being measured
        start = time.time()
        while manager.statistics.total_finished_tasks < len(molecules):
            manager.update(new_tasks=True)
            time.sleep(0.05)
        elapsed = time.time() - start

        manager.stop()
        thread.join()

        with open(os.environ["BENCH_LOG"]) as f:
            processes = [json.loads(x) for x in f]

        records = client.get_records(record_ids)
        failed = [r.error["error_message"] for r in records if r.status != RecordStatusEnum.complete]
        assert not failed, failed[0]

        # Everything ran once, in the given order, with the expected number of model evaluations, and on the device
        assert [x for p in processes for x in p.pop("molecules")] == [x["name"] for x in molecules]
        sizes = [e[0] for p in processes for e in p["evaluations"]]
        assert (max(sizes) == min(max_batch_size, len(molecules))) if kind == "native" else (set(sizes) == {1})
        assert all(r.extras["orb"]["device"] == device for r in records)
        assert all(p["device"].startswith(device) for p in processes)

        return {
            "kind": kind,
            "max_batch_size": max_batch_size,
            "n_tasks": len(molecules),
            "elapsed_s": elapsed,
            "worker_s": manager.statistics.total_cpu_hours * 3600 / executor["cores_per_worker"],
            "processes": processes,
            "energies": [r.return_result for r in records],
        }


if __name__ == "__main__":
    worker_bin, molecule_path, output_path, device = sys.argv[1:5]
    rng, n_rounds = random.Random(int(sys.argv[5])), int(sys.argv[6])
    with open(molecule_path) as f:
        molecules = json.load(f)

    # Only affects the worker processes
    os.environ["PATH"] = worker_bin + os.pathsep + os.environ["PATH"]
    hook = os.path.join(os.path.dirname(os.path.abspath(__file__)), "hook")
    os.environ["PYTHONPATH"] = os.pathsep.join([hook, *filter(None, [os.environ.get("BENCH_PYTHONPATH")])])

    results = []

    def run(label, kind, size, molecules):
        results.append({"round": label, **measure(kind, size, molecules, device)})
        with open(output_path, "w") as f:
            json.dump(results, f)
        print(f"{label} {kind} {size}: {results[-1]['elapsed_s']:.1f} s, {len(results[-1]['processes'])} processes")
        sys.stdout.flush()

    # Discarded. Fills the page cache and the caches of compiled kernels, with one and with several evaluations per process
    run("warmup", "native", 16, molecules[:16])
    run("warmup", "sequential", 16, molecules[:16])
    run("warmup", "separate", 1, molecules[:2])

    for i in range(n_rounds):
        for kind, size in rng.sample(MODES, len(MODES)):
            run(i, kind, size, molecules)
