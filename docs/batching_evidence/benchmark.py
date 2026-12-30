"""
Measures the throughput of a compute manager for ORB energies, with and without processes that stay alive

Runs a real server, compute manager with one worker, and worker processes. Usage:

    python benchmark.py <worker env bin directory> <molecules.json> <output.json> <device> <seed>

molecules.json is a list of QCSchema molecules with unique names. Results are written after every measurement.

A mode is how tasks are run and max_batch_size:
    task      a new process for every task (max_batch_size = 1, the default)
    batch     a new process for every batch
    single    one process for all batches, evaluating one molecule at a time (what is gained by staying warm)
    warm      one process for all batches, evaluating a whole batch at once (what the manager really does)
"""

import json
import os
import random
import sys
import tempfile
import threading
import time

from qcfractal.snowflake import FractalSnowflake
from qcfractalcompute.apps import warm
from qcfractalcompute.compute_manager import ComputeManager
from qcfractalcompute.config import FractalComputeConfig
from qcportal.molecules import Molecule
from qcportal.record_models import RecordStatusEnum

# Mode, max_batch_size, and maximum number of tasks. The slow ones are proportional to the number of processes
MODES = [("task", 1, 16), ("batch", 16, 64), ("single", 16, None), ("warm", 16, None), ("warm", 32, None)]
MODES += [("warm", 64, None)]

IDLE_TIMEOUT = warm.IDLE_TIMEOUT


def measure(kind, max_batch_size, molecules, device):
    os.environ["BENCH_SEQUENTIAL"] = str(int(kind == "single"))
    warm.IDLE_TIMEOUT = -1 if kind == "batch" else IDLE_TIMEOUT  # Always considered to be idle for too long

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
            # Otherwise, up to 30 seconds (the default) of waiting for the last result would be counted. When batching,
            # updates are triggered by finished batches, so that uses the default
            update_frequency=1 if kind == "task" else 30,
        )
        manager = ComputeManager(config)

        # Every time that the server has accepted some results
        returns = []
        max_claimed = [0]
        return_finished, submit_tasks = manager._return_finished, manager._submit_tasks

        def timed_return_finished(results):
            ret = return_finished(results)
            assert ret.success and ret.n_accepted == len(results)
            returns.append([time.time(), ret.n_accepted])
            return ret

        def counted_submit_tasks(label, tasks):
            submit_tasks(label, tasks)
            max_claimed[0] = max(max_claimed[0], manager.n_total_active_tasks)

        manager._return_finished, manager._submit_tasks = timed_return_finished, counted_submit_tasks

        # From starting the manager until the server has accepted the last result
        start = time.time()
        thread = threading.Thread(target=manager.start, daemon=True)
        thread.start()
        while sum(n for _, n in returns) < len(molecules):
            assert thread.is_alive()
            time.sleep(0.02)

        manager.stop()
        thread.join()

        # A process that was kept alive ends after its worker does
        for _ in range(600):
            processes = []
            if os.path.exists(os.environ["BENCH_LOG"]):
                with open(os.environ["BENCH_LOG"]) as f:
                    processes = [json.loads(x) for x in f if x.endswith("\n")]
            if sum(len(p["molecules"]) for p in processes) == len(molecules):
                break
            time.sleep(0.1)

        records = []
        for i in range(0, len(record_ids), 200):
            records.extend(client.get_records(record_ids[i : i + 200]))
        failed = [r.error["error_message"] for r in records if r.status != RecordStatusEnum.complete]
        assert not failed, failed[0]

        # Everything ran once, in the given order, on the device, and with the requested batch size
        assert [x for p in processes for x in p.pop("molecules")] == [x["name"] for x in molecules]
        assert all(r.extras["orb"]["device"] == device for r in records)
        assert all(p["device"].startswith(device) and len(p["loads"]) == 1 for p in processes)
        sizes = [e[0] for p in processes for e in p["evaluations"]]
        if kind in ("task", "single"):
            assert set(sizes) == {1}
        elif len(molecules) >= 3 * max_batch_size:  # Otherwise, what is left is divided evenly
            assert max(sizes) == max_batch_size
        if kind in ("single", "warm"):
            assert len(processes) == 1

        return {
            "kind": kind,
            "max_batch_size": max_batch_size,
            "n_tasks": len(molecules),
            "returns": [[t - start, n] for t, n in returns],
            "max_claimed": max_claimed[0],
            "processes": [
                {**p, **{k: [[*x[:-2], x[-2] - start, x[-1] - start] for x in p[k]] for k in ("loads", "evaluations")}}
                for p in processes
            ],
            "energies": [r.return_result for r in records],
        }


if __name__ == "__main__":
    worker_bin, molecule_path, output_path, device = sys.argv[1:5]
    rng = random.Random(int(sys.argv[5]))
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
        r = results[-1]
        print(f"{label} {kind} {size}: {r['returns'][-1][0]:.1f} s, {len(r['processes'])} processes", flush=True)

    # Discarded. Fills the page cache and the caches of compiled kernels, with one and with several molecules at a time
    run("warmup", "warm", 64, molecules[:128])
    run("warmup", "single", 16, molecules[:32])
    run("warmup", "task", 1, molecules[:2])

    for kind, size, n_tasks in rng.sample(MODES, len(MODES)):
        run(0, kind, size, molecules[:n_tasks])
