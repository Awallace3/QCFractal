QCFractalCompute - Compute Managers and Workers
===============================================

QCFractal executes quantum chemical calculations via **compute managers** deployed to resources suitable for these types of calculations.
This document illustrates how to set up and run a compute manager on HPC resources.

Compute manager setup for an HPC cluster
----------------------------------------

.. note:: 
   The instructions in this section are performed on the head/login node of your HPC cluster.
   By the end, you will start up a compute manager on the head node, and it will launch jobs on your behalf.
   If your cluster admin forbits long-running processes on the head node, then refer to :ref:`compute-manager-local`.

Install the base environment for the compute manager, using `mamba`_, and activate it::

    $ mamba create -n qcfractalcompute -c conda-forge qcfractalcompute
    $ mamba activate qcfractalcompute

This will create the conda environment ``qcfractalcompute``, which the compute manager will run under.

Next, create the manager config as ``qcfractal-manager-config.yml``, using the content below as your starting point.
Fill in the components given in ``<brackets>``.
For this example, we are assuming a cluster using LSF as the scheduler; for other scheduler types, see :ref:`compute-manager-hpc-config-reference`::

    # qcfractal-manager-config.yml
    ---
    cluster: <cluster_name>           # descriptive name to present to QCFractal server
    loglevel: INFO
    logfile: qcfractal-manager.log
    update_frequency: 60.0
    
    server:
      fractal_uri: <fractal_url>      # e.g. https://qcarchive.molssi.org
      username: <compute_identity>
      password: <compute_key>
      verify: True
    
    executors:
      cpuqueue:
        type: lsf
        workers_per_node: 4           # max number of workers to spawn per node
        cores_per_worker: 16          # cores per worker
        memory_per_worker: 96         # memory per worker, in GiB
        max_nodes: 2                  # max number of jobs to have queued/running at a time
        walltime: "4:00:00"           # walltime, given in `hours:min:seconds`, alternatively in integer minutes
        project: null
        queue: <queue_name>           # name of queue to launch to
        request_by_nodes: false
        scheduler_options:            # add additional options for submission command
          - "-R fscratch"
        compute_tags:                 # only claim tasks with these tags; '*' means all tags accepted
          - '*'
        environments:
          use_manager_environment: False   # don't use the manager environment for task execution
          conda:
            - <worker_conda_env_name>      # name of conda env used for task execution; see below for example
        worker_init:
          - source <absolute_path>/worker-init.sh   # initialization script for worker; see below for example


Create the file ``worker-init.sh``; this is run before worker startup::

    # worker-init.sh
    #!/bin/bash
    
    # Make sure to run bashrc
    source $HOME/.bashrc
    
    # Don't limit stack size
    ulimit -s unlimited
    
    # make scratch space
    # CUSTOMIZE FOR YOUR CLUSTER
    mkdir -p /fscratch/${USER}/${LSB_JOBID}
    cd /fscratch/${USER}/${LSB_JOBID}
    
    # Activate qcfractalcompute conda env
    conda activate qcfractalcompute

Set the absolute path to this file in the line ``- source <absolute_path>/worker-init.sh`` in ``qcfractal-manager-config.yml`` above.

We will also create a conda environment used by each worker to execute tasks, e.g. an environment suitable for using `psi4`_, with a conda environment file such as ``worker-env.yml``::

    # worker-env.yml
    ---
    name: qcfractal-worker-psi4-18.1
    channels:
      - conda-forge/label/libint_dev
      - conda-forge
      - defaults
    dependencies:
      - python =3.10
      - pip
      - qcengine
      - psi4 =1.8.1
      - dftd3-python
      - gcp-correction
      - geometric
      - scipy

      - pip:
        - basis_set_exchange

And creating a conda environment from it with `mamba`_::

    $ mamba env create -f worker-env.yml

Set the name of this conda env (``qcfractal-worker-psi4-18.1``) in the line ``- <worker_conda_env_name>`` in ``qcfractal-manager-config.yml`` above.

Finally, start up the compute manager::

    $ qcfractal-compute-manager --config qcfractal-manager-config.yml

The compute manager will read its config file, communicate with the QCFractal server to claim tasks, and launch jobs to the HPC scheduler as needed to execute those tasks using the worker conda environment.
To keep it running beyond your current session if connected via SSH, consider running the compute manager under `tmux`_ or `screen`_.

.. _mamba: https://mamba.readthedocs.io/en/latest/mamba-installation.html#mamba-installation
.. _psi4: https://psicode.org/
.. _tmux: https://github.com/tmux/tmux/wiki
.. _screen: https://en.wikipedia.org/wiki/GNU_Screen


.. _compute-manager-hpc-config-reference:

Configuration for different HPC schedulers 
------------------------------------------
HPC cluster schedulers vary in behavior, so you will need to adapt your ``qcfractal-manager-config.yml`` to the scheduler of the HPC cluster you intend to use.
The configuration keys available for each ``type`` of record in the ``executors`` list are referenced here.

Every executor, whatever its ``type``, accepts the keys on ``ExecutorConfig`` below - including
``compute_tags``, ``cores_per_worker``, ``memory_per_worker``, ``worker_init``, and the nested
``environments`` block. The scheduler-specific classes that follow add their own keys on top.

.. autoclass:: qcfractalcompute.config.ExecutorConfig


.. autoclass:: qcfractalcompute.config.PackageEnvironmentSettings


.. autoclass:: qcfractalcompute.config.SlurmExecutorConfig


.. autoclass:: qcfractalcompute.config.TorqueExecutorConfig


.. autoclass:: qcfractalcompute.config.LSFExecutorConfig


.. _compute-manager-local:

Execution without interfacing with an HPC scheduler
---------------------------------------------------
When running with a configuration like that above, the compute manager must remain alive on the head/login node of the cluster in order to execute tasks.
If leaving a long-running process running on the head node is undesirable, then consider using a ``local`` executor configuration instead, replacing the ``executors`` section in ``qcfractal-manager-config.yml`` with e.g.::

    executors:
      local_executor:
        type: local
        max_workers: 4                # max number of workers to spawn
        cores_per_worker: 16          # cores per worker
        memory_per_worker: 96         # memory per worker, in GiB
        compute_tags:
          - '*'
        environments:
          use_manager_environment: False
          conda:
            - <worker_conda_env_name>      # name of conda env used by worker; see below for example
        worker_init:
          - source <absolute_path>/worker_init.sh


You will then need to create a submission script suitable for your HPC scheduler that requests the appropriate resources, activates the ``qcfractalcompute`` conda environment, and runs ``qcfractal-compute-manager --config qcfractal-manager-config.yml`` itself.
You can then manually submit jobs using this script as needed to complete tasks available on the QCFractal server.

Using the ``local`` executor type is also recommended for running a compute manager on a standalone host, or within a container on e.g. a Kubernetes cluster.

----

.. autoclass:: qcfractalcompute.config.LocalExecutorConfig


.. _compute-manager-batching:

Running fast calculations in batches
------------------------------------
By default, every task is run in its own process. For fast calculations (force fields, machine-learned potentials),
starting that process and loading the program can take much longer than the calculation itself.

With ``max_batch_size``, each worker of an executor instead keeps one process running, and gives it one batch of singlepoint
calculations after another. A model that the QCEngine harness has loaded stays loaded, and the harness may evaluate all molecules
of a batch together. For example, for machine-learned potentials on a GPU::

    executors:
      gpu_executor:
        type: slurm
        workers_per_node: 1           # each worker loads its own model, so use one per GPU
        max_batch_size: 16            # default is 1, which disables all of this
        max_batches_per_worker: 3     # default
        max_process_idle_time: 5m     # default
        ...

These are options of a single executor. There is no separate kind of manager, and it is started like any other. The executor can be
added to the configuration of an existing manager, next to executors that do not use batches, or be in the configuration of a second
manager for the same server. The latter allows for restarting or updating it separately. Existing managers and the server do not
have to be changed.

Give this executor its own tag (``compute_tags``), and submit the calculations with that tag. Otherwise, any executor or manager that
has the program and accepts all tags (``*``) may also claim them, and run them without batches or on a node without a GPU.

- **Which tasks:** Singlepoints with a program whose QCEngine harness supports batches (``default_batch_size`` greater than one),
  or that is listed in ``in_process_programs`` (see :ref:`below <compute-manager-in-process>`).
  This requires a version of QCEngine with ``qcengine.compute_batch`` in the environment used for computation. All other tasks are
  run individually, as are all tasks in apptainer images.
- **Batch size:** This may be larger than the default of the harness. Start with 16. Larger batches can be faster on a GPU, but
  need more memory, put more tasks at risk if something goes wrong, and may affect the precision of the results (see the
  documentation of the harness). A worker never waits for a batch to fill up.
- **Workers per GPU:** Start with one. For small molecules, most of the time is spent on preparing inputs and results rather than on
  the GPU. Two workers can then share a GPU, if it has enough memory for two copies of the model and the server can keep up.
- **Returning results:** Each batch is returned on the first update after it has finished. The manager does not wait for the next
  regular update (``update_frequency``) if a worker is about to run out of batches. A manager claims at most
  ``max_batches_per_worker`` batches per worker, including the one that is running. New batches are claimed just before the finished
  ones are returned, so that workers do not have to wait. At most twice this number can therefore be lost or have to be repeated.
- **Short calculations without batches:** Early updates only happen for batches. If tasks are run individually, the tasks that are
  claimed for each worker should take longer than ``update_frequency``, or the worker runs out of tasks between updates. For
  example, with calculations of 4 seconds and updates every 30 seconds, the default of three tasks keeps a worker busy for less
  than half of the time. Increase ``max_batches_per_worker`` (in this case, to 10) rather than updating more often, which adds load
  to the server. The manager then holds more tasks, which have to be repeated if it is lost.
- **Server:** With small molecules or several GPUs, the server can become the bottleneck. See :ref:`server_many_fast_calculations`.
- **Failures:** Each record has its own result or error. If a batch fails as a whole, newer versions of QCEngine find out which of
  its tasks are responsible, and the others still succeed. If the process dies, or a calculation fails for an unknown reason,
  the process is replaced, and the affected tasks of that batch are run once more, one at a time. The log of the manager has a
  warning about every batch that failed. If this is often due to memory, reduce ``max_batch_size``. If the worker itself is
  lost (for example, because its job has reached the walltime), the batch it was running is returned as errors of type
  ``ManagerLost``. The server runs these tasks again if ``auto_reset`` is enabled in its configuration.
- **Resources:** The process has the cores and memory of one worker. It is stopped if the worker is given a different program or
  environment, after ``max_process_idle_time`` without tasks, and when the worker ends. Mixing programs in the same executor may
  therefore cause models to be loaded repeatedly. Jobs that a manager has submitted to a cluster are also ended after being
  idle, but never before ``max_process_idle_time`` (or ``parsl_max_idletime``, if that is longer) has passed. While waiting, they hold their
  nodes and GPUs, which may be charged for.


.. _compute-manager-in-process:

Keeping Psi4 loaded
-------------------
Psi4 does not evaluate several molecules together, but starting it takes several seconds for every calculation. With
``in_process_programs``, each worker keeps one process in which Psi4 stays loaded, and runs one singlepoint after another in it::

    executors:
      gpu_executor:
        type: slurm
        workers_per_node: 1
        in_process_programs: [psi4]
        max_batches_per_worker: 10    # hold enough work to last until the next update
        max_process_tasks: 100        # optional, if Psi4 leaks memory
        ...

This requires a version of QCEngine whose Psi4 harness supports it (``supports_in_process``) in a conda environment or the
environment of the manager. The manager does not start otherwise. Without this option, Psi4 runs as before, also on executors with a
``max_batch_size`` for other programs. Most of the previous section applies here as well. What differs:

- **When it helps:** It only saves the time to start Psi4, so calculations of a few seconds gain the most.
- **Batch size:** Leave ``max_batch_size`` at 1, its default. Each result is then returned by itself. Larger batches are not faster, and
  are returned and lost as a whole. They are only useful to hold more work than ``max_batches_per_worker`` alone.
- **Updates:** The manager contacts the server once all but one of the tasks held for each worker have finished, if that is
  before the next regular update. Regular updates continue at their own times, so the two can follow each other closely. To avoid these
  extra requests, choose ``max_batches_per_worker`` so that ``(max_batches_per_worker - 1) * max_batch_size`` calculations take about
  1.5 times ``update_frequency``. For example, with calculations of 5 seconds and updates every 30 seconds, use 10. This matters if
  there are many managers.
- **Memory:** Some versions of Psi4 do not release all memory after a calculation, particularly on a GPU. ``max_process_tasks``
  replaces the process after that many tasks. This costs one start of Psi4 each time.
- **Failures:** A calculation that does not converge, or that has invalid input, does not affect the process or other tasks. After any
  other error, the task is run once more in a new process, unless it was the only one in its batch. If Psi4 crashes, only the batch
  that was running is affected.
