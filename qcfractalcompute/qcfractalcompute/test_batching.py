from __future__ import annotations

import json
import logging
import threading
import time
from collections import Counter, defaultdict
from concurrent.futures import Future
from types import SimpleNamespace
from typing import TYPE_CHECKING

import pytest
from parsl.executors.high_throughput.interchange import ManagerLost
from requests.exceptions import ConnectionError

from qcfractalcompute.apps import app_manager, warm
from qcfractalcompute.apps.app_manager import AppManager, BatchGroup
from qcfractalcompute.apps.models import AppTaskResult
from qcfractalcompute.apps.qcengine import qcengine_batch_conda_app, qcengine_conda_app
from qcfractalcompute.compute_manager import ComputeManager, ManagerStatistics
from qcfractalcompute.config import FractalComputeConfig, read_configuration
from qcportal.compression import CompressionEnum, compress
from qcportal.metadata_models import TaskReturnMetadata
from qcportal.molecules import Molecule
from qcportal.record_models import PriorityEnum, RecordStatusEnum, RecordTask

if TYPE_CHECKING:
    from qcarchivetesting.testing_classes import QCATestingSnowflake

# Stands in for qcengine in the subprocesses launched by the manager, so these tests depend on neither
# real programs nor a version of qcengine with compute_batch. The energy is the number of the input's
# method (e<n>), and every call is recorded in a file.
_fake_qcengine = """
import json, os, signal, time
from types import SimpleNamespace
from qcelemental.models._v1v2 import AtomicInput  # Also works with Python 3.14, unlike v1
from qcelemental.models.v2 import AtomicResult, FailedOperation, Provenance

__version__ = "0.1"
here = os.path.dirname(__file__)
broken = False
default_sizes = {"native": 2, "plain": 1, "slow_start": 1}

def list_available_programs():
    return list(default_sizes)

def list_available_procedures():
    return []

def get_program(name):
    return SimpleNamespace(get_version=lambda: "1.0", default_batch_size=default_sizes[name],
                           supports_in_process=name == "slow_start")

def record(kind, inputs, **kwargs):
    with open(os.path.join(here, "calls.jsonl"), "a") as f:
        methods = [x["model"]["method"] for x in inputs]
        info = {"kind": kind, "methods": methods, "pid": os.getpid(), "time": time.time(), **kwargs}
        f.write(json.dumps(info) + "\\n")

def run(inp):
    global broken
    method = inp["model"]["method"]
    if method == "crash":
        os.kill(os.getpid(), signal.SIGKILL)
    if method == "fail":
        return FailedOperation(input_data=inp, error={"error_type": "input_error", "error_message": "bad input"})
    if method == "diverge":
        error = {"error_type": "convergence_error", "error_message": "no convergence"}
        return FailedOperation(input_data=inp, error=error)
    if method == "break" or broken:
        # Like an error on a GPU, which causes everything afterwards to fail
        broken = True
        return FailedOperation(input_data=inp, error={"error_type": "unknown_error", "error_message": "broken"})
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
    record("compute", [input_data], task_config=task_config)
    print("this should not end up in the json")
    return run(input_data)

def compute_batch(inputs, program, *, task_config, return_version, max_batch_size=None):
    assert return_version == 2
    record("batch", inputs, task_config=task_config, max_batch_size=max_batch_size)
    print("this should not end up in the json")
    methods = [x["model"]["method"] for x in inputs]
    if "blamed" in methods:
        # Newer versions find the cause of a failed batch by themselves
        info = {"index": 0, "size": len(inputs), "error": "failed together", "responsible": True}
        error = {"error_type": "unknown_error", "error_message": "blamed is responsible", "extras": {"batch": info}}
        prov = Provenance(creator="fake", version="1.0", batch_error="failed together")
        return [
            FailedOperation(input_data=x, error=error) if m == "blamed" else run(x).model_copy(update={"provenance": prov})
            for x, m in zip(inputs, methods)
        ]
    ret = [run(x) for x in inputs]
    if len(inputs) > 1 and "e99" in methods:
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
        app_manager.discover_batch_programs_conda.cache_clear()

    clear_cache()
    yield package
    clear_cache()
    warm.stop_warm_process()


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


def _run_batch(tmp_path, methods, program="native", **executor):
    tasks = [_task(i, m, program) for i, m in enumerate(methods)]
    return qcengine_batch_conda_app(
        [t.id for t in tasks],
        [t.record_id for t in tasks],
        [t.function_kwargs_compressed for t in tasks],
        executor_config=_config(tmp_path, **executor).executors["local"],
        conda_env_name=None,
    )


def test_batch_config(tmp_path):
    config_path = tmp_path / "config.yaml"

    def read(options):
        config_path.write_text(f"""
            cluster: testing
            server: {{fractal_uri: "http://localhost"}}
            executors:
              gpu:
                type: slurm
                walltime: "01:00:00"
                workers_per_node: 1
                max_nodes: 1
                cores_per_worker: 1
                memory_per_worker: 1
                compute_tags: ["*"]
                {options}
        """)
        ex = read_configuration([str(config_path)]).executors["gpu"]
        assert (ex.in_process_programs, ex.max_process_tasks) == ([], None)
        assert ex.keeps_processes == (ex.max_batch_size > 1)
        return ex.max_batch_size, ex.max_batches_per_worker, ex.max_process_idle_time

    assert read("") == (1, 3, 300)
    assert read("max_batch_size: 16\n" + " " * 16 + "max_batches_per_worker: 2") == (16, 2, 300)
    assert read("max_process_idle_time: 10m") == (1, 3, 600)
    assert read("max_process_idle_time: 0") == (1, 3, 0)

    for bad in ("max_batches_per_worker: 0", "max_process_idle_time: -1"):
        with pytest.raises(ValueError, match="greater than or equal"):
            read(bad)


def test_in_process_config(tmp_path):
    def read(**executor):
        return _config(tmp_path, **executor).executors["local"]

    ex = read(max_batch_size=1, in_process_programs=["Psi4"], max_process_tasks=1)
    assert ex.in_process_programs == ["psi4"] and ex.keeps_processes

    with pytest.raises(ValueError, match="greater than or equal"):
        read(max_batch_size=1, max_process_tasks=0)
    with pytest.raises(ValueError, match="smaller than max_batch_size"):
        read(max_batch_size=4, max_process_tasks=3)


def test_batch_app_mixed(fake_qcengine, tmp_path):
    results = _run_batch(tmp_path, ["e0", "fail", "e2"])

    # One process with the resources of one worker, and nothing is run twice
    (call,) = _calls(fake_qcengine)
    assert call["kind"] == "batch"
    assert call["max_batch_size"] == 16
    assert call["task_config"] == {"ncores": 3, "memory": 5.0, "scratch_directory": None}

    assert [results[i].success for i in range(3)] == [True, False, True]
    assert [results[i].result["return_result"] for i in (0, 2)] == [0.0, 2.0]
    assert results[1].result["error"]["error_type"] == "input_error"
    assert all(r.batch_error is None for r in results.values())

    # Same cleanup as non-batched
    assert results[0].result["extras"]["qcvars"] == {"scs(n)-mp2 total energy": 1.0}

    # The walltime is shared, rather than counted for every task
    assert len({r.walltime for r in results.values()}) == 1


@pytest.mark.parametrize(
    "bad_method, bad_success, n_processes",
    [
        ("crash", False, 3),  # the process dies, both in the batch and by itself
        ("break", False, 3),  # the process can't be used afterwards
        ("e99", True, 2),  # wrong number of results from the batch
    ],
)
def test_batch_app_fallback(fake_qcengine, tmp_path, bad_method, bad_success, n_processes):
    results = _run_batch(tmp_path, ["e0", bad_method, "e2"])

    # A result from before the process was broken can still be used
    rerun = ["e0", bad_method, "e2"] if bad_method != "break" else [bad_method, "e2"]
    calls = _calls(fake_qcengine)
    assert [c["methods"] for c in calls] == [["e0", bad_method, "e2"], *([m] for m in rerun)]
    assert len({c["pid"] for c in calls}) == n_processes

    assert [results[i].success for i in range(3)] == [True, bad_success, True]
    assert [results[i].result["return_result"] for i in (0, 2)] == [0.0, 2.0]
    assert [r.batch_error is not None for r in results.values()] == [m in rerun for m in ("e0", bad_method, "e2")]
    reason = {"crash": "error code -9", "break": "broken", "e99": "list of 3 results"}[bad_method]
    assert reason in results[1].batch_error

    # A failure has its own error, and the reason why it was run a second time
    if not bad_success:
        assert results[1].result["error"]["error_message"].count(reason) == 2
        assert "its batch of 3 failed with" in results[1].result["error"]["error_message"]


def test_batch_app_diverged(fake_qcengine, tmp_path):
    # Running this again can't help, and the process is still good
    results = _run_batch(tmp_path, ["e0", "diverge", "e2"])
    _run_batch(tmp_path, ["diverge"])
    _run_batch(tmp_path, ["e3"])
    calls = _calls(fake_qcengine)
    assert [c["methods"] for c in calls] == [["e0", "diverge", "e2"], ["diverge"], ["e3"]]
    assert len({c["pid"] for c in calls}) == 1
    assert [results[i].success for i in range(3)] == [True, False, True]
    assert results[1].result["error"]["error_type"] == "convergence_error"
    assert results[1].result["error"]["error_message"] == "no convergence"


def test_in_process_app(fake_qcengine, tmp_path):
    # Only the programs that are named are told to stay in the process
    limits = {"in_process_programs": ["slow_start"], "max_batch_size": 1}
    for program in ("slow_start", "native"):
        assert _run_batch(tmp_path, ["e0"], program, **limits)[0].success
    first, second = [c["task_config"] for c in _calls(fake_qcengine)]
    assert first == {"ncores": 3, "memory": 5.0, "scratch_directory": None, "in_process": True}
    assert "in_process" not in second


def test_max_process_tasks(fake_qcengine, tmp_path):
    for methods in (["e0", "e1"], ["e2", "e3"], ["e4"], ["e5", "e6", "e7", "e8"], ["e9"]):
        results = _run_batch(tmp_path, methods, max_batch_size=4, max_process_tasks=4)
        assert [r.result["return_result"] for r in results.values()] == [float(m[1:]) for m in methods]
    pids = [c["pid"] for c in _calls(fake_qcengine)]
    assert [pids.index(pid) for pid in pids] == [0, 0, 2, 3, 4]


def test_batch_app_isolated(fake_qcengine, tmp_path):
    # Nothing is left to do if qcengine has already found out which task made the batch fail
    results = _run_batch(tmp_path, ["e0", "blamed", "e2"])
    _run_batch(tmp_path, ["e3", "e4"])
    calls = _calls(fake_qcengine)
    assert [c["methods"] for c in calls] == [["e0", "blamed", "e2"], ["e3", "e4"]]
    assert len({c["pid"] for c in calls}) == 1

    assert [results[i].success for i in range(3)] == [True, False, True]
    assert results[1].result["error"]["error_message"] == "blamed is responsible"
    assert all(r.batch_error == "failed together" for r in results.values())  # For the log of the manager


@pytest.mark.parametrize("bad_output", [None, {}, {"success": False}, {"success": True, "stdout": "x"}])
def test_batch_app_malformed_item(fake_qcengine, tmp_path, monkeypatch, bad_output):
    # Only the item that is malformed is re-run
    output = [{"success": True}, bad_output, {"success": True}]
    if bad_output and "stdout" in bad_output:
        bad_output["schema_name"] = "qcschema_output"  # extras is missing

    real_run, fake_output = warm.run_warm, [output]
    monkeypatch.setattr(warm, "run_warm", lambda *args: fake_output.pop() if fake_output else real_run(*args))

    results = _run_batch(tmp_path, ["e0", "e1", "e2"])
    assert [c["methods"] for c in _calls(fake_qcengine)] == [["e1"]]
    assert results[1].result["return_result"] == 1.0
    assert [results[i].batch_error is None for i in range(3)] == [True, False, True]


def test_warm_process(fake_qcengine, tmp_path, monkeypatch):
    # Changes what the process of this thread is used for. Every line is for a new process
    _run_batch(tmp_path, ["e0", "e1"])
    _run_batch(tmp_path, ["fail", "e3"])
    _run_batch(tmp_path, ["e4"])

    _run_batch(tmp_path, ["e5"], program="plain")

    task = _task(6, "e6")
    first = warm._worker.process
    qcengine_conda_app(6, task.function_kwargs_compressed, _config(tmp_path).executors["local"], None)
    assert first.proc.returncode == 0  # Its memory is available to other tasks

    _run_batch(tmp_path, ["e7"])

    warm._worker.process.last_used -= 301
    _run_batch(tmp_path, ["e8"])

    warm._worker.process.last_used -= 301
    _run_batch(tmp_path, ["e9"], max_process_idle_time="10m")

    pids = [c["pid"] for c in _calls(fake_qcengine)]
    assert [pids.index(pid) for pid in pids] == [0, 0, 0, 3, 4, 5, 6, 6]


def test_warm_process_ends(fake_qcengine, tmp_path, monkeypatch):
    processes = []

    def run(**executor):
        _run_batch(tmp_path, ["e0"], **executor)
        processes.append(warm._worker.process.proc)

    # With the worker (in this case, a thread)
    thread = threading.Thread(target=run)
    thread.start()
    thread.join()
    assert processes[0].wait(timeout=10) == 0

    # After having nothing to do
    monkeypatch.setattr(warm, "IDLE_MARGIN", 0.5)
    run(max_process_idle_time=0)
    assert processes[1].wait(timeout=10) == 0


def test_batch_groups(fake_qcengine, tmp_path):
    apps = AppManager(_config(tmp_path, max_batch_size=3))
    group = apps.get_batch_group("local", _task(1, "e1"))
    assert group == apps.get_batch_group("local", _task(2, "e2"))
    assert group.program == "native"

    # Program doesn't support it, not a singlepoint, or not enabled
    assert apps.get_batch_group("local", _task(1, "e1", "plain")) is None
    assert apps.get_batch_group("local", _task(1, "e1", function="qcengine.compute_procedure")) is None
    assert AppManager(_config(tmp_path, max_batch_size=1)).get_batch_group("local", _task(1, "e1")) is None


def test_batch_groups_in_process(fake_qcengine, tmp_path):
    # Doesn't depend on the batch size, and doesn't change what happens to other programs
    for size, has_native in ((1, False), (3, True)):
        apps = AppManager(_config(tmp_path, max_batch_size=size, in_process_programs=["slow_start"]))
        assert apps.get_batch_group("local", _task(1, "e1", "slow_start")).program == "slow_start"
        assert apps.get_batch_group("local", _task(1, "e1", "slow_start", "qcengine.compute_procedure")) is None
        assert apps.get_batch_group("local", _task(1, "e1", "plain")) is None
        assert (apps.get_batch_group("local", _task(1, "e1", "native")) is not None) == has_native

    # Having support for it is not enough
    assert AppManager(_config(tmp_path)).get_batch_group("local", _task(1, "e1", "slow_start")) is None

    with pytest.raises(RuntimeError, match="'native'.*none of its conda environments"):
        AppManager(_config(tmp_path, in_process_programs=["slow_start", "native"]))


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
    supported = {"env_a": {"batch": ["env_a"], "in_process": []}, "env_b": {"batch": [], "in_process": []}}
    monkeypatch.setattr(app_manager, "discover_batch_programs_conda", supported.__getitem__)

    apps = AppManager(_config(tmp_path, environments={"use_manager_environment": False, "conda": ["env_a", "env_b"]}))
    assert apps.get_batch_group("local", _task(1, "e1", "env_a")).app_function.keywords == {"conda_env_name": "env_a"}
    assert apps.get_batch_group("local", _task(1, "e1", "env_b")) is None


@pytest.mark.parametrize(
    "n_tasks, n_workers, n_busy, sizes",
    [
        (10, 1, 0, [3, 3, 4]),  # as few batches as possible, never more than max_batch_size
        (3, 1, 0, [3]),  # doesn't wait for more tasks
        (4, 2, 0, [2, 2]),  # doesn't leave a worker idle
        (4, 2, 1, [4]),
        (3, 8, 0, [1, 1, 1]),  # enough workers for everything
    ],
)
def test_batch_sizes(tmp_path, monkeypatch, n_tasks, n_workers, n_busy, sizes):
    group = BatchGroup(None, "native")
    manager = object.__new__(ComputeManager)
    manager.manager_config = _config(tmp_path, max_batch_size=4)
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
    assert all(g == group for g, _ in batches)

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


def test_manager_claims_first(tmp_path, monkeypatch):
    # Workers get new tasks before the manager spends time on returning results
    manager = object.__new__(ComputeManager)
    manager.logger = logging.getLogger("test")
    manager.manager_config = _config(tmp_path)
    manager.statistics = ManagerStatistics()
    manager._record_id_map = {1: 1001}
    manager._task_futures = {"local": {}}
    manager._deferred_tasks = defaultdict(dict)
    manager._is_stopping = False

    calls = []
    server_up = True

    def return_finished(results):
        calls.append("return")
        if not server_up:
            raise ConnectionError()
        return TaskReturnMetadata(accepted_ids=list(results))

    result = AppTaskResult(success=True, walltime=1.0, result_compressed=b"")
    monkeypatch.setattr(manager, "_acquire_complete_tasks", lambda: {"local": {1: result}})
    monkeypatch.setattr(manager, "_claim_new_tasks", lambda: calls.append("claim"))
    monkeypatch.setattr(manager, "_return_finished", return_finished)

    manager._update(new_tasks=True)
    assert calls == ["claim", "return"]
    assert manager.n_deferred_tasks == 0

    calls.clear()
    manager._update(new_tasks=False)
    assert calls == ["return"]

    # Doesn't collect more and more tasks if the results can't be returned
    server_up = False
    manager._update(new_tasks=True)
    assert manager.n_deferred_tasks == 1
    calls.clear()
    manager._update(new_tasks=True)
    assert "claim" not in calls

    server_up = True
    calls.clear()
    manager._update(new_tasks=True)
    assert calls == ["return", "return", "claim", "return"]  # Those from the previous two updates first
    assert manager.n_deferred_tasks == 0


@pytest.mark.parametrize("max_batches, idle_time, parsl_idle_time", [(3, 300, 300), (1, 20, 120)])
def test_manager_batch_full(
    snowflake: QCATestingSnowflake, fake_qcengine, tmp_path, max_batches, idle_time, parsl_idle_time
):
    client = snowflake.client()

    # Different molecules, so that each has its own record
    def add(program, method, i=0):
        molecule = Molecule(symbols=["He"], geometry=[0.0, 0.0, float(i)])
        return client.add_singlepoints(molecule, program, "energy", method, None)[1][0]

    methods = ["e1", "fail", "e3", "e4", "crash", "e6", "e7", "e8", "e9", "e10"]
    record_ids = [add("native", m, i) for i, m in enumerate(methods)]
    plain_ids = [add("plain", "e1", i) for i in range(3)]

    limits = {"max_batch_size": 4, "max_batches_per_worker": max_batches, "max_process_idle_time": idle_time}
    compute = ComputeManager(_config(tmp_path, uri=snowflake.get_uri(), **limits))
    compute_thread = threading.Thread(target=compute.start, kwargs={"manual_updates": True}, daemon=True)
    compute_thread.start()
    max_claimed = 0

    try:
        time_limit = time.time() + 60
        while compute.statistics.total_finished_tasks < len(record_ids + plain_ids) and time.time() < time_limit:
            if compute.dflow_kernel is not None and "local" in compute.dflow_kernel.executors:
                compute.update(new_tasks=True)
                max_claimed = max(max_claimed, compute.n_total_active_tasks)
                assert compute.n_active_workers["local"] <= max_batches
            time.sleep(0.1)

        # Jobs on a cluster are not ended before the processes in them
        assert compute.parsl_config.max_idletime == parsl_idle_time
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

    # Limited number of full batches claimed for the only worker
    calls = _calls(fake_qcengine)
    batches = [c["methods"] for c in calls if c["kind"] == "batch" and len(c["methods"]) > 1]
    assert 3 < max_claimed <= 4 * max_batches
    assert all(len(b) <= 4 for b in batches)

    # Only tasks in the same batch as the crash were run a second time
    (crashed,) = [b for b in batches if "crash" in b]
    counts = Counter(m for c in calls for m in c["methods"])
    assert all(counts[m] == (2 if m in crashed else 1) for m in methods if m != "e1")


def test_manager_warm(snowflake: QCATestingSnowflake, fake_qcengine, tmp_path):
    # Batches are much faster than the time between updates (30 seconds by default)
    client = snowflake.client()
    methods = [f"e{i}" for i in range(58)]
    methods[49] = "crash"
    molecule = Molecule(symbols=["He"], geometry=[0.0, 0.0, 0.0])
    record_ids = [client.add_singlepoints(molecule, "native", "energy", m, None)[1][0] for m in methods]

    compute = ComputeManager(_config(tmp_path, uri=snowflake.get_uri(), max_batch_size=4))
    returned = []
    return_finished = compute._return_finished

    def record_return(results):
        ret = return_finished(results)
        returned.append((time.time(), ret.n_accepted))
        return ret

    compute._return_finished = record_return
    compute_thread = threading.Thread(target=compute.start, daemon=True)
    start_time = time.time()
    compute_thread.start()

    try:
        while compute.statistics.total_finished_tasks < 58 and time.time() < start_time + 60:
            time.sleep(0.1)
        elapsed = time.time() - start_time
    finally:
        compute.stop()
        compute_thread.join()

    assert elapsed < 25
    for method, record in zip(methods, client.get_records(record_ids)):
        if method == "crash":
            assert record.status == RecordStatusEnum.error
        else:
            assert record.status == RecordStatusEnum.complete
            assert record.return_result == float(method[1:])

    calls = _calls(fake_qcengine)
    (crashed,) = [c for c in calls if len(c["methods"]) > 1 and "crash" in c["methods"]]
    before = calls[: calls.index(crashed) + 1]

    # Everything until the crash ran in a single process, as did everything after it was dealt with
    assert len(before) >= 12
    assert len({c["pid"] for c in before}) == 1
    assert len({c["pid"] for c in calls}) == 3
    assert calls[-1]["methods"][-1] == "e57"

    # Results are returned along the way, so what is lost can never be more than what was claimed (three batches)
    assert sum(n for _, n in returned) == 58
    assert max(n for _, n in returned) <= 12
    assert sum(n for t, n in returned if t < crashed["time"]) >= 36


def test_manager_in_process(snowflake: QCATestingSnowflake, fake_qcengine, tmp_path):
    # One process for everything, with each task still returned by itself
    client = snowflake.client()
    methods = [f"e{i}" for i in range(12)]
    methods[5] = "diverge"
    molecule = Molecule(symbols=["He"], geometry=[0.0, 0.0, 0.0])

    def add(program, method):
        return client.add_singlepoints(molecule, program, "energy", method, None)[1][0]

    record_ids = [add("slow_start", m) for m in methods]
    plain_id = add("plain", "e1")

    limits = {"max_batch_size": 1, "in_process_programs": ["slow_start"], "max_process_tasks": 8}
    compute = ComputeManager(_config(tmp_path, uri=snowflake.get_uri(), **limits))
    compute_thread = threading.Thread(target=compute.start, daemon=True)
    compute_thread.start()
    try:
        time_limit = time.time() + 25  # Less than the time between updates
        while compute.statistics.total_finished_tasks < 13 and time.time() < time_limit:
            time.sleep(0.1)
    finally:
        compute.stop()
        compute_thread.join()

    for method, record in zip(methods, client.get_records(record_ids)):
        if method == "diverge":
            assert record.status == RecordStatusEnum.error
            assert record.error["error_type"] == "convergence_error"
        else:
            assert record.return_result == float(method[1:])
    assert client.get_records(plain_id).status == RecordStatusEnum.complete

    calls = [c for c in _calls(fake_qcengine) if c["task_config"].get("in_process")]
    assert [c["methods"] for c in calls] == [[m] for m in methods]
    assert len({c["pid"] for c in calls}) == 2
