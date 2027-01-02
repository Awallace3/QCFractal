from __future__ import annotations

import os
import tempfile
from typing import Any, Dict, List, Optional

from qcfractalcompute.config import ExecutorConfig
from .models import AppTaskResult


def _task_config(executor_config: ExecutorConfig) -> Dict[str, Any]:
    if executor_config.scratch_directory:
        scratch_directory = os.path.expandvars(executor_config.scratch_directory)
        scratch_directory = os.path.expanduser(scratch_directory)
    else:
        scratch_directory = None

    return {
        "memory": (
            executor_config.qcengine_memory_per_worker
            if executor_config.qcengine_memory_per_worker is not None
            else executor_config.memory_per_worker
        ),
        "ncores": executor_config.cores_per_worker,
        "scratch_directory": scratch_directory,
    }


def qcengine_conda_app(
    record_id: int,
    function_kwargs_compressed: bytes,
    executor_config: ExecutorConfig,
    conda_env_name: Optional[str],
) -> AppTaskResult:
    import json
    from qcportal.compression import decompress, CompressionEnum
    from qcfractalcompute.apps.helpers import run_conda_subprocess
    from qcfractalcompute.run_scripts import get_script_path

    script_path = get_script_path("qcengine_compute.py")

    # This function handles both compute and compute_procedure
    # Record id can be ignored, but is here for consistency with other apps

    function_kwargs = decompress(function_kwargs_compressed, CompressionEnum.zstd)
    function_kwargs = {**function_kwargs, "task_config": _task_config(executor_config)}

    with tempfile.NamedTemporaryFile("w") as f:
        json.dump(function_kwargs, f)
        f.flush()

        cmd = ["python3", script_path, f.name]
        return run_conda_subprocess(conda_env_name, cmd, executor_config.scratch_directory, {})


def _batch_info(output: Dict[str, Any]) -> Dict[str, Any]:
    """
    What qcengine found out about a batch that failed

    Newer versions of qcengine then run every task by itself, to find out which of them are responsible.
    """

    if output["success"]:
        return {"error": (output.get("provenance") or {}).get("batch_error")}
    return (output["error"].get("extras") or {}).get("batch") or {}


def _is_conclusive(output: Any) -> bool:
    """
    Whether an output from qcengine can't be due to other tasks, or to the state of the process

    Any other unexpected error in a batch may be due to another task, or due to running them together
    (for example, not enough memory). A harness that reports a convergence error knows that it is neither.
    """

    if output["success"] is True:
        return True

    error_type, _ = output["error"]["error_type"], output["error"]["error_message"]  # Must exist for a failure
    return error_type in ("input_error", "convergence_error") or _batch_info(output).get("responsible") is True


def qcengine_batch_conda_app(
    task_ids: List[int],
    record_ids: List[int],
    function_kwargs_compressed: List[bytes],
    executor_config: ExecutorConfig,
    conda_env_name: Optional[str],
) -> Dict[int, AppTaskResult]:
    """
    Runs one or several qcengine.compute tasks together via qcengine.compute_batch

    This uses a process that stays alive between batches (see warm.py), and which has the resources of one worker.
    Every task gets exactly one entry in the returned dictionary. If the process dies, its output is malformed, or
    a task fails unexpectedly, the affected tasks are run once more, one at a time and in a new process. So a single
    bad task can't cause the others to fail.
    """

    import time
    from qcportal.compression import decompress, CompressionEnum
    from qcfractalcompute.apps.warm import run_warm, stop_warm_process
    from qcfractalcompute.compress import compress_result

    all_kwargs = [decompress(x, CompressionEnum.zstd) for x in function_kwargs_compressed]
    program = all_kwargs[0]["program"]
    task_config = _task_config(executor_config)
    if program.lower() in executor_config.in_process_programs:
        task_config["in_process"] = True  # Not for others, since older versions of qcengine don't accept it
    results: Dict[int, AppTaskResult] = {}
    walltimes = [0.0] * len(task_ids)

    # For tasks without a usable result, the reason why
    errors: Dict[int, str] = {}

    def run(indices: List[int], batch_error: Optional[str] = None):
        """Runs some of the tasks, and stores their results or errors"""

        function_kwargs = {
            "inputs": [all_kwargs[i]["input_data"] for i in indices],
            "program": program,
            "task_config": task_config,
            "max_batch_size": executor_config.max_batch_size,  # The default of the harness may be smaller
        }

        time_0 = time.time()
        try:
            outputs = run_warm(
                conda_env_name,
                program,
                executor_config.scratch_directory,
                executor_config.max_process_idle_time,
                function_kwargs,
                executor_config.max_process_tasks,
            )
            error = "No usable result for this task in the output of the batch"
        except Exception as e:
            outputs = [None] * len(indices)
            error = str(e)

        # Split the cost of the batch evenly, so that the sum over tasks is the actual walltime
        walltime = (time.time() - time_0) / len(indices)

        for i, output in zip(indices, outputs):
            walltimes[i] += walltime
            try:
                conclusive = _is_conclusive(output)
                if conclusive or len(indices) == 1:
                    if batch_error is not None and not output["success"]:
                        output["error"]["error_message"] += _rerun_note(batch_error)

                    results[task_ids[i]] = AppTaskResult(
                        success=output["success"],
                        walltime=walltimes[i],
                        result_compressed=compress_result(output),
                        batch_error=batch_error or _batch_info(output).get("error"),
                    )
                else:
                    errors[i] = output["error"]["error_message"]
            except Exception:
                conclusive = False
                errors[i] = error

            # Some errors affect everything that is run afterwards (like those from a GPU)
            if not conclusive:
                stop_warm_process()

    def _rerun_note(batch_error: str) -> str:
        return f"\n\nThis task was run by itself because its batch of {len(task_ids)} failed with: {batch_error}"

    run(list(range(len(task_ids))))

    for i, task_id in enumerate(task_ids):
        if task_id in results:
            continue

        # A batch of one has already been run by itself
        batch_error = errors[i] if len(task_ids) > 1 else None
        if batch_error is not None:
            run([i], batch_error)

        if task_id not in results:
            message = errors[i] + (_rerun_note(batch_error) if batch_error is not None else "")
            failed_op = {"success": False, "error": {"error_type": "RuntimeError", "error_message": message}}
            results[task_id] = AppTaskResult(
                success=False,
                walltime=walltimes[i],
                result_compressed=compress_result(failed_op),
                batch_error=batch_error,
            )

    return results


def qcengine_apptainer_app(
    record_id: int,
    function_kwargs_compressed: bytes,
    executor_config: ExecutorConfig,
    sif_path: str,
) -> AppTaskResult:
    import json
    from qcportal.compression import decompress, CompressionEnum
    from qcfractalcompute.apps.helpers import run_apptainer
    from qcfractalcompute.run_scripts import get_script_path

    script_path = get_script_path("qcengine_compute.py")

    # This function handles both compute and compute_procedure
    # Record id can be ignored, but is here for consistency with other apps

    function_kwargs = decompress(function_kwargs_compressed, CompressionEnum.zstd)
    function_kwargs = {**function_kwargs, "task_config": _task_config(executor_config)}

    with tempfile.NamedTemporaryFile("w") as f:
        json.dump(function_kwargs, f)
        f.flush()

        volumes = [(script_path, "/qcengine_compute.py"), (f.name, "/input.json")]
        cmd = ["python3", "/qcengine_compute.py", "/input.json"]

        return run_apptainer(sif_path, command=cmd, volumes=volumes)
