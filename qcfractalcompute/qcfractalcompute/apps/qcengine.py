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


def _is_final(output: Any, is_batch: bool) -> bool:
    """
    Whether an output from qcengine can be returned as the result of a task

    An unexpected error in a batch may be due to another task, or due to running them together
    (for example, not enough memory).
    """

    if output["success"] is True:
        return True

    error_type, _ = output["error"]["error_type"], output["error"]["error_message"]  # Must exist for a failure
    return error_type == "input_error" or not is_batch


def qcengine_batch_conda_app(
    task_ids: List[int],
    record_ids: List[int],
    function_kwargs_compressed: List[bytes],
    executor_config: ExecutorConfig,
    conda_env_name: Optional[str],
) -> Dict[int, AppTaskResult]:
    """
    Runs several qcengine.compute tasks together via qcengine.compute_batch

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
    results: Dict[int, AppTaskResult] = {}

    def run(indices: List[int]) -> str:
        """Runs some of the tasks, and stores all results that are final. Returns the reason for any that aren't"""

        function_kwargs = {
            "inputs": [all_kwargs[i]["input_data"] for i in indices],
            "program": program,
            "task_config": _task_config(executor_config),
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
            )
            reason = "No usable result for this task in the output of the batch"
        except Exception as e:
            outputs = [None] * len(indices)
            reason = str(e)

        # Split the cost of the batch evenly, so that the sum over tasks is the actual walltime
        walltime = (time.time() - time_0) / len(indices)

        for i, output in zip(indices, outputs):
            walltimes[i] += walltime
            try:
                if _is_final(output, is_batch=len(indices) > 1):
                    results[task_ids[i]] = AppTaskResult(
                        success=output["success"], walltime=walltimes[i], result_compressed=compress_result(output)
                    )
                else:
                    reason = f"Unexpected error in the batch: {output['error']['error_message']}"
                expected = output["success"] or output["error"]["error_type"] == "input_error"
            except Exception:
                expected = False

            # Some errors affect everything that is run afterwards (like those from a GPU)
            if not expected:
                stop_warm_process()

        return reason

    walltimes = [0.0] * len(task_ids)
    batch_error = run(list(range(len(task_ids))))

    for i, task_id in enumerate(task_ids):
        if task_id in results:
            continue

        # A batch of one has already been run by itself
        error = run([i]) if len(task_ids) > 1 else batch_error
        if task_id not in results:
            failed_op = {"success": False, "error": {"error_type": "RuntimeError", "error_message": error}}
            results[task_id] = AppTaskResult(
                success=False, walltime=walltimes[i], result_compressed=compress_result(failed_op)
            )

        if len(task_ids) > 1:
            results[task_id].batch_error = batch_error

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
