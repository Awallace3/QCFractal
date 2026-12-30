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


def qcengine_batch_conda_app(
    task_ids: List[int],
    record_ids: List[int],
    function_kwargs_compressed: List[bytes],
    executor_config: ExecutorConfig,
    conda_env_name: Optional[str],
) -> Dict[int, AppTaskResult]:
    """
    Runs several qcengine.compute tasks in a single process via qcengine.compute_batch

    The batch gets the resources of one worker. Every task gets exactly one entry in the returned dictionary.
    A task without a usable result from the batch (the process died, or its output is missing or malformed)
    is run once more by itself, so a single bad task can't cause the others to fail.
    """

    import json
    from qcportal.compression import decompress, CompressionEnum
    from qcfractalcompute.apps.helpers import run_conda_command
    from qcfractalcompute.compress import compress_result
    from qcfractalcompute.run_scripts import get_script_path

    n_tasks = len(task_ids)
    all_kwargs = [decompress(x, CompressionEnum.zstd) for x in function_kwargs_compressed]
    batch_kwargs = {
        "inputs": [x["input_data"] for x in all_kwargs],
        "program": all_kwargs[0]["program"],
        "task_config": _task_config(executor_config),
    }

    with tempfile.NamedTemporaryFile("w") as f:
        json.dump(batch_kwargs, f)
        f.flush()

        cmd = ["python3", get_script_path("qcengine_compute.py"), f.name]
        proc, walltime = run_conda_command(conda_env_name, cmd, executor_config.scratch_directory, {})

    # Split the cost of the batch evenly, so that the sum over tasks is the actual walltime
    walltime /= n_tasks

    outputs = [None] * n_tasks
    batch_error = "No usable result for this task in the output of the batch"

    if proc.returncode != 0:
        batch_error = f"Batch process failed with error code {proc.returncode}\nstderr: {proc.stderr}"
    else:
        try:
            parsed = json.loads(proc.stdout)
            if isinstance(parsed, list) and len(parsed) == n_tasks:
                outputs = parsed
            else:
                batch_error = f"Batch process did not return a list of {n_tasks} results"
        except json.JSONDecodeError:
            batch_error = f"Failed to parse JSON from batch process stdout: {proc.stdout}"

    results = {}
    for task_id, record_id, kwargs_compressed, output in zip(task_ids, record_ids, function_kwargs_compressed, outputs):
        try:
            if output["success"] is not True:
                output["error"]["error_type"], output["error"]["error_message"]  # Must exist for a failure

            results[task_id] = AppTaskResult(
                success=output["success"], walltime=walltime, result_compressed=compress_result(output)
            )
            continue
        except Exception:
            pass

        try:
            result = qcengine_conda_app(record_id, kwargs_compressed, executor_config, conda_env_name)
        except Exception as e:
            failed_op = {"success": False, "error": {"error_type": type(e).__name__, "error_message": str(e)}}
            result = AppTaskResult(success=False, walltime=0.0, result_compressed=compress_result(failed_op))

        result.walltime += walltime
        result.batch_error = batch_error
        results[task_id] = result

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
