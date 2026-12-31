"""
Loaded by the worker processes of benchmark.py to record what happens inside of them

Adds timestamps around loading and evaluating the model, waiting for the GPU at both ends. With BENCH_SEQUENTIAL=1, the
ORB harness receives its batches as usual, but evaluates one molecule at a time.
"""

import json
import os
import sys
import time

if "BENCH_LOG" in os.environ and any(x.endswith("qcengine_compute.py") for x in sys.orig_argv):
    import atexit

    # loads: start and end of every time the model really was loaded (rather than reused)
    # evaluations: number of molecules, start, and end of every evaluation of the model
    log = {"start": time.time(), "loads": [], "evaluations": [], "molecules": []}

    from qcengine.programs.orb import ORBHarness

    load_model, compute_batch = ORBHarness.load_model, ORBHarness.compute_batch

    def now():
        import torch

        if torch.cuda.is_available():
            torch.cuda.synchronize()
        return time.time()

    def timed_load_model(self, name, device):
        n_loaded, start = len(self._CACHE), now()
        ret = load_model(self, name=name, device=device)
        if len(self._CACHE) > n_loaded:
            log["loads"].append([start, now()])
        log["device"] = str(next(ret[0].parameters()).device)
        return ret

    def timed_compute_batch(self, inputs, config):
        if len(inputs) > 1 and os.environ.get("BENCH_SEQUENTIAL") == "1":
            return [timed_compute_batch(self, [x], config)[0] for x in inputs]

        start = now()
        ret = compute_batch(self, inputs, config)
        log["evaluations"].append([len(inputs), start, now()])
        log["molecules"].extend(x.molecule.name for x in inputs)
        return ret

    def write_log():
        import torch

        if torch.cuda.is_available():
            log["gpu"] = torch.cuda.get_device_name()
            log["gpu_memory_bytes"] = torch.cuda.max_memory_allocated()
        log["end"] = time.time()
        with open(os.environ["BENCH_LOG"], "a") as f:
            f.write(json.dumps(log) + "\n")

    ORBHarness.load_model, ORBHarness.compute_batch = timed_load_model, timed_compute_batch
    atexit.register(write_log)
