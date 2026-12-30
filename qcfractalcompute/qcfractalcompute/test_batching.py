from __future__ import annotations

import json
import logging
import threading
import time
from collections import Counter
from concurrent.futures import Future
from types import SimpleNamespace
from typing import TYPE_CHECKING

import pytest
from parsl.executors.high_throughput.interchange import ManagerLost

from qcfractalcompute.apps import app_manager
from qcfractalcompute.apps.app_manager import AppManager, BatchGroup
from qcfractalcompute.apps.qcengine import qcengine_batch_conda_app
from qcfractalcompute.compute_manager import ComputeManager
from qcfractalcompute.config import FractalComputeConfig
from qcportal.compression import CompressionEnum, compress
from qcportal.molecules import Molecule
from qcportal.record_models import PriorityEnum, RecordStatusEnum, RecordTask

if TYPE_CHECKING:
    from qcarchivetesting.testing_classes import QCATestingSnowflake

# Stands in for qcengine in the subprocesses launched by the manager, so these tests depend on neither
# real programs nor a version of qcengine with compute_batch. The energy is the number of the input's
# method (e<n>), and every call is recorded in a file.
_fake_qcengine = """
import json, os, signal
from types import SimpleNamespace
from qcelemental.models.v1 import AtomicInput
from qcelemental.models.v2 import AtomicResult, FailedOperation, Provenance

__version__ = "0.1"
here = os.path.dirname(__file__)
limits = {"native": 4, "plain": 1}

def list_available_programs():
    return list(limits)

def list_available_procedures():
    return []

def get_program(name):
    return SimpleNamespace(get_version=lambda: "1.0", max_batch_size=limits[name])

def record(kind, inputs, task_config):
    with open(os.path.join(here, "calls.jsonl"), "a") as f:
        methods = [x["model"]["method"] for x in inputs]
        f.write(json.dumps({"kind": kind, "methods": methods, "task_config": task_config}) + "\\n")

def run(inp):
    method = inp["model"]["method"]
    if method == "crash":
        os.kill(os.getpid(), signal.SIGKILL)
    if method == "fail":
        return FailedOperation(input_data=inp, error={"error_type": "input_error", "error_message": "bad input"})
    input_data = AtomicInput(**inp).convert_v(2)
    return AtomicResult(
        input_data=input_data,
        molecule=input_data.molecule,
        success=True,
        properties={},
        extras={"qcvars": {"SCSN-MP2 TOTAL ENERGY": 1.0}},
        return_result=float(method[1:]),
        provenance={"creator": "fake", "version": "1.0"},
    )

def compute(input_data, program, task_config, return_dict, return_version):
    assert return_version == 2 and not return_dict
    record("compute", [input_data], task_config)
    print("this should not end up in the json")
    return run(input_data)

def compute_batch(inputs, program, *, task_config, return_version):
    assert return_version == 2
    record("batch", inputs, task_config)
    print("this should not end up in the json")
    ret = [run(x) for x in inputs]
    if any(x["model"]["method"] == "e99" for x in inputs):
        ret.pop()
    return ret
"""


@pytest.fixture
def fake_qcengine(tmp_path, monkeypatch):
    package = tmp_path / "fake" / "qcengine"
    package.mkdir(parents=True)
    (package / "__init__.py").write_text(_fake_qcengine)
    monkeypatch.setenv("PYTHONPATH", str(package.parent))

    def clear_cache():
        app_manager.discover_programs_conda.cache_clear()
        app_manager.discover_batch_limits_conda.cache_clear()

    clear_cache()
    yield package
    clear_cache()


def _calls(package):
    return [json.loads(x) for x in (package / "calls.jsonl").read_text().splitlines()]


def _config(tmp_path, uri="http://localhost", max_batch_size=16, **executor):
    base = {"type": "local", "cores_per_worker": 3, "memory_per_worker": 5, "max_workers": 1, "compute_tags": ["*"]}
    return FractalComputeConfig(
        base_folder=str(tmp_path),
        cluster="testing_compute",
        server={"fractal_uri": uri, "verify": False},
        executors={"local": {**base, "max_batch_size": max_batch_size, **executor}},
    )


def _task(task_id, method, program="native", function="qcengine.compute"):
    molecule = {"symbols": ["He"], "geometry": [0.0, 0.0, 0.0]}
    inp = {"molecule": molecule, "driver": "energy", "model": {"method": method, "basis": None}}
    return RecordTask(
        id=task_id,
        record_id=task_id + 1000,
        function=function,
        function_kwargs_compressed=compress({"input_data": inp, "program": program}, CompressionEnum.zstd)[0],
        compute_tag="*",
        compute_priority=PriorityEnum.normal,
        required_programs=[program, "qcengine"],
    )


def _run_batch(tmp_path, methods):
    tasks = [_task(i, m) for i, m in enumerate(methods)]
    return qcengine_batch_conda_app(
        [t.id for t in tasks],
        [t.record_id for t in tasks],
        [t.function_kwargs_compressed for t in tasks],
        executor_config=_config(tmp_path).executors["local"],
        conda_env_name=None,
    )


def test_batch_app_mixed(fake_qcengine, tmp_path):
    results = _run_batch(tmp_path, ["e0", "fail", "e2"])

    # One process with the resources of one worker, and nothing is run twice
    (call,) = _calls(fake_qcengine)
    assert call["kind"] == "batch"
    assert call["task_config"] == {"ncores": 3, "memory": 5.0, "scratch_directory": None}

    assert [results[i].success for i in range(3)] == [True, False, True]
    assert [results[i].result["return_result"] for i in (0, 2)] == [0.0, 2.0]
    assert results[1].result["error"]["error_type"] == "input_error"
    assert all(r.batch_error is None for r in results.values())

    # Same cleanup as non-batched
    assert results[0].result["extras"]["qcvars"] == {"scs(n)-mp2 total energy": 1.0}

    # The walltime is shared, rather than counted for every task
    assert len({r.walltime for r in results.values()}) == 1


@pytest.mark.parametrize("bad_method, bad_success", [("crash", False), ("e99", True)])
def test_batch_app_fallback(fake_qcengine, tmp_path, bad_method, bad_success):
    # The process dies, or returns the wrong number of results
    results = _run_batch(tmp_path, ["e0", bad_method, "e2"])

    calls = _calls(fake_qcengine)
    assert [c["kind"] for c in calls] == ["batch", "compute", "compute", "compute"]
    assert [results[i].success for i in range(3)] == [True, bad_success, True]
    assert [results[i].result["return_result"] for i in (0, 2)] == [0.0, 2.0]
    assert all(r.batch_error is not None for r in results.values())


@pytest.mark.parametrize("bad_output", [None, {}, {"success": False}, {"success": True, "stdout": "x"}])
def test_batch_app_malformed_item(fake_qcengine, tmp_path, monkeypatch, bad_output):
    # Only the item that is malformed is re-run
    output = [{"success": True}, bad_output, {"success": True}]
    if bad_output and "stdout" in bad_output:
        bad_output["schema_name"] = "qcschema_output"  # extras is missing

    import qcfractalcompute.apps.helpers as helpers

    real_command = helpers.run_conda_command
    fake_output = [(SimpleNamespace(returncode=0, stdout=json.dumps(output)), 6.0)]
    monkeypatch.setattr(
        helpers, "run_conda_command", lambda *args: fake_output.pop() if fake_output else real_command(*args)
    )

    results = _run_batch(tmp_path, ["e0", "e1", "e2"])
    assert [c["methods"] for c in _calls(fake_qcengine)] == [["e1"]]
    assert results[1].result["return_result"] == 1.0
    assert [results[i].batch_error is None for i in range(3)] == [True, False, True]
    assert results[0].walltime == 2.0 and results[1].walltime > 2.0


def test_batch_groups(fake_qcengine, tmp_path):
    apps = AppManager(_config(tmp_path, max_batch_size=3))
    group = apps.get_batch_group("local", _task(1, "e1"))
    assert group == apps.get_batch_group("local", _task(2, "e2"))
    assert (group.program, group.max_size) == ("native", 3)

    # The limit of the harness also applies
    assert AppManager(_config(tmp_path, max_batch_size=9)).get_batch_group("local", _task(1, "e1")).max_size == 4

    # Program doesn't support it, not a singlepoint, or not enabled
    assert apps.get_batch_group("local", _task(1, "e1", "plain")) is None
    assert apps.get_batch_group("local", _task(1, "e1", function="qcengine.compute_procedure")) is None
    assert AppManager(_config(tmp_path, max_batch_size=1)).get_batch_group("local", _task(1, "e1")) is None


def test_batch_groups_old_qcengine(fake_qcengine, tmp_path):
    with open(fake_qcengine / "__init__.py", "a") as f:
        f.write("\ndel compute_batch\n")

    apps = AppManager(_config(tmp_path))
    assert "native" in apps.all_program_info("local")
    assert apps.get_batch_group("local", _task(1, "e1")) is None


def test_batch_groups_separate_environments(tmp_path, monkeypatch):
    # Tasks only go to the environment they would have without batching, and only if it supports batches
    def programs(env):
        func = object()
        return {"qcengine.compute": {"programs": {"qcengine": "1", env: "1"}, "app_function": func}}

    cache = {env: programs(env) for env in ("env_a", "env_b")}
    monkeypatch.setattr(app_manager, "discover_programs_conda", cache.__getitem__)
    monkeypatch.setattr(app_manager, "discover_batch_limits_conda", {"env_a": {"env_a": 4}, "env_b": {}}.__getitem__)

    apps = AppManager(_config(tmp_path, environments={"use_manager_environment": False, "conda": ["env_a", "env_b"]}))
    assert apps.get_batch_group("local", _task(1, "e1", "env_a")).app_function.keywords == {"conda_env_name": "env_a"}
    assert apps.get_batch_group("local", _task(1, "e1", "env_b")) is None


@pytest.mark.parametrize(
    "n_tasks, n_workers, n_busy, sizes",
    [
        (10, 1, 0, [3, 3, 4]),  # as few batches as possible, never more than max_size
        (3, 1, 0, [3]),  # doesn't wait for more tasks
        (4, 2, 0, [2, 2]),  # doesn't leave a worker idle
        (4, 2, 1, [4]),
        (3, 8, 0, [1, 1, 1]),  # enough workers for everything
    ],
)
def test_batch_sizes(tmp_path, monkeypatch, n_tasks, n_workers, n_busy, sizes):
    group = BatchGroup(None, "native", 4)
    manager = object.__new__(ComputeManager)
    manager.manager_config = _config(tmp_path)
    manager.dflow_kernel = SimpleNamespace(executors={"local": None})
    manager.app_manager = SimpleNamespace(
        get_batch_group=lambda _, t: group if "native" in t.required_programs else None
    )
    monkeypatch.setattr(manager, "_get_max_workers", lambda executor: n_workers)

    # The worker that is busy has a batch of two
    busy = Future()
    manager._task_futures = {"local": {-1: busy, -2: busy} if n_busy else {}}
    assert manager.n_active_workers["local"] == n_busy

    tasks = [_task(i, "e1") for i in range(n_tasks)]
    batches = manager._plan_batches("local", tasks)
    assert [len(batch) for _, batch in batches] == sizes
    assert [t for _, batch in batches for t in batch] == tasks
    assert all(g == (group if len(batch) > 1 else None) for g, batch in batches)

    # Order of submission follows the order of the claim (that is, priority)
    batches = manager._plan_batches("local", [_task(100, "e1", "plain"), *tasks, _task(101, "e1", "plain")])
    assert batches[0][1][0].id == 100 and batches[-1][1][0].id == 101


def test_batch_worker_lost(tmp_path):
    # Every task of the batch gets its own failure
    manager = object.__new__(ComputeManager)
    manager.logger = logging.getLogger("test")
    manager._record_id_map = {1: 1001, 2: 1002}
    future = Future()
    future.set_exception(ManagerLost(b"manager", "host"))
    manager._task_futures = {"local": {1: future, 2: future}}

    results = manager._acquire_complete_tasks()["local"]
    assert set(results) == {1, 2}
    assert all(r.result["error"]["error_type"] == "ManagerLost" for r in results.values())
    assert manager._task_futures == {"local": {}}


def test_manager_batch_full(snowflake: QCATestingSnowflake, fake_qcengine, tmp_path):
    client = snowflake.client()

    # Different molecules, so that each has its own record
    def add(program, method, i=0):
        molecule = Molecule(symbols=["He"], geometry=[0.0, 0.0, float(i)])
        return client.add_singlepoints(molecule, program, "energy", method, None)[1][0]

    methods = ["e1", "fail", "e3", "e4", "crash", "e6", "e7", "e8", "e9", "e10"]
    record_ids = [add("native", m, i) for i, m in enumerate(methods)]
    plain_ids = [add("plain", "e1", i) for i in range(3)]

    compute = ComputeManager(_config(tmp_path, uri=snowflake.get_uri()))
    compute_thread = threading.Thread(target=compute.start, kwargs={"manual_updates": True}, daemon=True)
    compute_thread.start()
    max_claimed = 0

    try:
        time_limit = time.time() + 60
        while compute.statistics.total_finished_tasks < len(record_ids + plain_ids) and time.time() < time_limit:
            if compute.dflow_kernel is not None and "local" in compute.dflow_kernel.executors:
                compute.update(new_tasks=True)
                max_claimed = max(max_claimed, compute.n_total_active_tasks)
                assert compute.n_active_workers["local"] <= 3
            time.sleep(0.1)
    finally:
        compute.stop()
        compute_thread.join()

    # Every record has its own result
    for method, record in zip(methods, client.get_records(record_ids)):
        assert record.manager_name == compute.name
        if method in ("fail", "crash"):
            assert record.status == RecordStatusEnum.error
        else:
            assert record.status == RecordStatusEnum.complete
            assert record.return_result == float(method[1:])

    assert all(r.status == RecordStatusEnum.complete for r in client.get_records(plain_ids))
    assert compute.statistics.total_successful_tasks == 11
    assert compute.statistics.total_failed_tasks == 2
    assert compute.statistics.total_rejected_tasks == 0

    # At most 3 full batches claimed for the only worker
    calls = _calls(fake_qcengine)
    batches = [c["methods"] for c in calls if c["kind"] == "batch"]
    assert 3 < max_claimed <= 12
    assert all(1 < len(b) <= 4 for b in batches)

    # Only tasks in the same batch as the crash were run a second time
    (crashed,) = [b for b in batches if "crash" in b]
    counts = Counter(m for c in calls for m in c["methods"])
    assert all(counts[m] == (2 if m in crashed else 1) for m in methods if m != "e1")
