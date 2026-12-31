"""
Loaded by every Python process of the workers to record what happens inside of those that run calculations

Appends one line per event to a file named after the Slurm job, so nothing is lost if the job is killed.
"""

import json
import os
import sys
import time

if "TRIAL_EVENTS" in os.environ and any(x.endswith("qcengine_compute.py") for x in sys.orig_argv):
    import atexit

    path = os.path.join(os.environ["TRIAL_EVENTS"], os.environ["SLURM_JOB_ID"] + ".jsonl")

    def event(kind, start, **info):
        line = json.dumps({"kind": kind, "pid": os.getpid(), "start": start, "end": time.time(), **info}) + "\n"
        with open(path, "a") as f:
            f.write(line)

    event("process", time.time(), node=os.uname().nodename, args=sys.orig_argv[1:])
    atexit.register(lambda: event("exit", time.time()))

    from qcengine.programs.orb import ORBHarness

    load_model, compute_batch = ORBHarness.load_model, ORBHarness.compute_batch

    def timed_load_model(self, name, device):
        n_loaded, start = len(self._CACHE), time.time()
        ret = load_model(self, name=name, device=device)
        if len(self._CACHE) > n_loaded:
            import torch

            event("load", start, device=str(next(ret[0].parameters()).device), gpu=torch.cuda.get_device_name())
        return ret

    def timed_compute_batch(self, inputs, config):
        start = time.time()
        ret = compute_batch(self, inputs, config)
        event("batch", start, molecules=[x.molecule.name for x in inputs])
        return ret

    ORBHarness.load_model, ORBHarness.compute_batch = timed_load_model, timed_compute_batch
