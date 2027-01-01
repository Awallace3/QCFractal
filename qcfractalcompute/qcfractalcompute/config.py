import logging
import os
from typing import Literal, Annotated, Any

import yaml
from pydantic import BaseModel, ConfigDict
from pydantic import Field, field_validator, model_validator, BeforeValidator
from pydantic_settings import BaseSettings, SettingsConfigDict
from pydantic_settings import PydanticBaseSettingsSource

from qcportal.utils import seconds_to_hms, duration_to_seconds, update_nested_dict


def _make_abs_path(path: str | None, base_folder: str, default_filename: str | None) -> str | None:
    # No path specified, no default
    if path is None and default_filename is None:
        return None

    # Path isn't specified, but default is given
    if path is None:
        path = default_filename

    path = os.path.expanduser(path)
    path = os.path.expandvars(path)
    if os.path.isabs(path):
        return path
    else:
        path = os.path.join(base_folder, path)
        return os.path.abspath(path)


def _walltime_must_be_str(w) -> str:
    """
    Converts walltime to a string if it is a number

    If walltime is an int, float, or a string that is a integer, convert it to a
    string in the format HH:MM:SS. Otherwise, return the original value.
    """

    """"""
    if isinstance(w, (float, int)):
        return seconds_to_hms(w)
    elif isinstance(w, str) and w.isdigit():
        return seconds_to_hms(int(w))
    else:
        return w


class QCFComputeConfigBase(BaseModel):
    model_config = ConfigDict(extra="forbid", use_attribute_docstrings=True)


class PackageEnvironmentSettings(QCFComputeConfigBase):
    """
    Environments with installed packages that can be used to run calculations

    The compute manager will query these environments to see what packages are installed, and
    direct appropriate calculations to them.
    """

    use_manager_environment: bool = True
    """Use the environment that the manager is running in for computation. May be in addition to other environments"""

    conda: list[str] = []
    """List of conda environments to query for installed packages"""

    apptainer: list[str] = []
    """List of paths to apptainer/singularity files to query for installed packages"""


class ExecutorConfig(QCFComputeConfigBase):
    type: str
    compute_tags: list[str]
    worker_init: list[str] = []

    scratch_directory: str | None = None
    bind_address: str | None = None

    cores_per_worker: int
    memory_per_worker: float
    qcengine_memory_per_worker: float | None = None
    """Memory in GiB made available to QCEngine tasks. Defaults to memory_per_worker."""

    max_batch_size: int = Field(1, ge=1)
    """Maximum number of singlepoint tasks to run together, in a process that stays alive between batches. The default
    of 1 disables this, and starts a process for every task. Larger values only affect programs whose QCEngine harness
    supports batches, and may exceed the default size of the harness.
    """

    max_batches_per_worker: int = Field(3, ge=1)
    """Maximum number of batches to claim for each worker, including the one that is running. A task that is run
    individually counts as a batch. Larger values keep workers busy if the server is slow to respond, but more tasks
    are held by the manager.
    """

    max_process_idle_time: int = Field(300, ge=0)
    """Time that a process which runs batches is kept (with whatever it has loaded) without having anything to do. Jobs
    submitted to a cluster are also kept for at least this long. Either in seconds, or a string like 10m or 1h30m. Only
    used if max_batch_size is larger than 1, or with in_process_programs.
    """

    in_process_programs: list[str] = []
    """Programs that stay loaded in a process which runs one singlepoint after another, instead of being started for
    every calculation. Works with any max_batch_size, including 1. The program must support this in QCEngine (for
    example, psi4). All other programs are not affected.
    """

    max_process_tasks: int | None = Field(None, ge=1)
    """Maximum number of tasks to run in a process that stays alive between batches. It is then replaced, which gives
    back any memory that the program has leaked. The default is no limit. Must not be smaller than max_batch_size.
    """

    extra_executor_options: dict[str, Any] = {}

    environments: PackageEnvironmentSettings = Field(default_factory=PackageEnvironmentSettings)

    @field_validator("max_process_idle_time", mode="before")
    @classmethod
    def _convert_durations(cls, v):
        return duration_to_seconds(v)

    @field_validator("in_process_programs")
    @classmethod
    def _lowercase_programs(cls, v):
        return [x.lower() for x in v]

    @model_validator(mode="after")
    def _check_process_tasks(self):
        if self.max_process_tasks is not None and self.max_process_tasks < self.max_batch_size:
            raise ValueError("max_process_tasks must not be smaller than max_batch_size")
        return self

    @property
    def keeps_processes(self) -> bool:
        """Whether some tasks are run in processes that stay alive between batches"""
        return self.max_batch_size > 1 or len(self.in_process_programs) > 0


class CustomExecutorConfig(ExecutorConfig):
    type: Literal["custom"] = "custom"
    path: str


class LocalExecutorConfig(ExecutorConfig):
    type: Literal["local"] = "local"
    max_workers: int


class SlurmExecutorConfig(ExecutorConfig):
    type: Literal["slurm"] = "slurm"

    walltime: Annotated[str, BeforeValidator(_walltime_must_be_str)]
    exclusive: bool = True
    partition: str | None = None
    account: str | None = None

    workers_per_node: int
    max_nodes: int

    scheduler_options: list[str] = []


class TorqueExecutorConfig(ExecutorConfig):
    type: Literal["torque"] = "torque"

    walltime: Annotated[str, BeforeValidator(_walltime_must_be_str)]
    account: str | None = None
    queue: str | None = None

    workers_per_node: int
    max_nodes: int

    scheduler_options: list[str] = []


class LSFExecutorConfig(ExecutorConfig):
    type: Literal["lsf"] = "lsf"

    walltime: Annotated[str, BeforeValidator(_walltime_must_be_str)]
    project: str | None = None
    queue: str | None = None

    workers_per_node: int
    max_nodes: int

    request_by_nodes: bool = True
    bsub_redirection: bool = True

    scheduler_options: list[str] = []


AllExecutorTypes = Annotated[
    CustomExecutorConfig | LocalExecutorConfig | SlurmExecutorConfig | TorqueExecutorConfig | LSFExecutorConfig,
    Field(discriminator="type"),
]


class FractalServerSettings(QCFComputeConfigBase):
    """
    Settings pertaining to the Fractal Server you wish to pull tasks from and push completed tasks to. Each manager
    supports exactly 1 Fractal Server to be in communication with, and exactly 1 user on that Fractal Server. These
    can be changed, but only once the Manager is shutdown and the settings changed. Multiple Managers however can be
    started in parallel with each other, but must be done as separate calls to the CLI.

    Caution: The password or API token here is written in plain text, so it is up to the owner/writer of the
    configuration file to ensure its security.
    """

    fractal_uri: str
    """Full URI to the Fractal Server you want to connect to"""

    username: str | None = None
    """Username to connect to the Fractal Server with. When not provided, a connection is attempted as a guest user,
    which in most default Servers will be unable to return results.
    """

    password: str | None = None
    """Password to authenticate to the Fractal Server with (alongside the `username`)"""

    api_token: str | None = None
    """A long-lived API token to authenticate with, instead of a username and password. Mutually exclusive with
    them. A revocable, individually-attributable token is preferable to a shared account password for a manager.
    """

    verify: bool = True
    """If True, verify SSL certificate of the server"""

    @model_validator(mode="after")
    def _check_credentials(self):
        if self.api_token is not None and (self.username is not None or self.password is not None):
            raise ValueError("Provide either an api_token or a username/password, not both")
        return self


class FractalComputeConfig(BaseSettings):
    base_folder: str
    """The base folder to use as the default for some options (logs, etc). Default is the location of the config
    file.
    """

    cluster: str
    """Name of this scheduler to present to the Fractal Server. Descriptive names help the server identify the
    manager resource and assists with debugging.
    """

    loglevel: str = "INFO"
    logfile: str | None = None
    """Full path to save a log file to, including the filename. If not provided, information will still be reported
    to terminal, but not saved. When set, logger information is sent to this file.
    """

    update_frequency: float = Field(30, gt=0)
    """Time between heartbeats/update checks between this Manager and the Fractal Server. The lower this value, the
    shorter the intervals. If you have an unreliable network connection, consider increasing this time as
    repeated, consecutive network failures will cause the Manager to shut itself down to maintain integrity
    between it and the Fractal Server. Units of seconds
    """

    update_frequency_jitter: float = Field(0.1, ge=0)
    """The update frequency will be modified by up to a certain amount for each request. The update_frequency_jitter
    represents a fraction of the update_frequency to allow as a max. Ie, update_frequency=60, and jitter=0.1,
    updates will happen between 54 and 66 seconds. This helps with spreading out server load.
    """

    max_idle_time: int | None = None
    """Maximum consecutive time in seconds that the manager should be allowed to run. If this is reached, the manager
    will shutdown.
    """

    parsl_run_dir: str = "parsl_run_dir"
    """Directory for parsl to use for temporary files, submission scripts, etc
    """

    parsl_usage_tracking: int = 0
    """Set to 1-3 to send usage information to Parsl developers. This helps Parsl to collect
    aggregate statistics on usage to better report to funding agencies. Recommended to help enable them
    to keep working, but disabled by default for privacy reasons.
    
    See https://parsl.readthedocs.io/en/stable/userguide/advanced/usage_tracking.html
    """

    parsl_strategy: Literal["simple", "htex_auto_scale"] = "simple"
    """Strategy parsl uses to scale the number of blocks (batch jobs) up and down.

    Both scale out the same way. They differ in scaling in:

    * ``simple`` only scales in once the executor has had no tasks at all for ``parsl_max_idletime``,
      and then cancels every block (above the minimum).
    * ``htex_auto_scale`` also cancels individual blocks that have been idle for ``parsl_max_idletime``
      while other blocks are still busy. This is useful when there are fewer tasks than workers.

    See https://parsl.readthedocs.io/en/stable/userguide/configuration/elasticity.html
    """

    parsl_max_idletime: float = Field(120.0, ge=0)
    """How long blocks must be idle before parsl may scale them in (units of seconds, or a duration string)"""

    server: FractalServerSettings
    environments: PackageEnvironmentSettings = Field(default_factory=PackageEnvironmentSettings)
    executors: dict[str, AllExecutorTypes]

    model_config = SettingsConfigDict(
        extra="forbid",
        case_sensitive=False,
        env_prefix="QCF_COMPUTE_",
        env_nested_delimiter="__",
        use_attribute_docstrings=True,
    )

    # Since we manually read the yaml files, the values passed into the init
    # come from files and should be lower priority that env settings
    @classmethod
    def settings_customise_sources(
        cls,
        settings_cls: type[BaseSettings],
        init_settings: PydanticBaseSettingsSource,
        env_settings: PydanticBaseSettingsSource,
        dotenv_settings: PydanticBaseSettingsSource,
        file_secret_settings: PydanticBaseSettingsSource,
    ) -> tuple[PydanticBaseSettingsSource, ...]:
        return env_settings, dotenv_settings, init_settings, file_secret_settings

    @model_validator(mode="after")
    def _check_paths(self):
        self.logfile = _make_abs_path(self.logfile, self.base_folder, None)
        self.parsl_run_dir = _make_abs_path(self.parsl_run_dir, self.base_folder, "parsl_run_dir")
        return self

    @field_validator("update_frequency", "max_idle_time", "parsl_max_idletime", mode="before")
    @classmethod
    def _convert_durations(cls, v):
        if v is None:
            return None
        else:
            return duration_to_seconds(v)


def read_configuration(file_paths: list[str], extra_config: dict[str, Any] | None = None) -> FractalComputeConfig:
    logger = logging.getLogger(__name__)
    config_data: dict[str, Any] = {}

    # Read all the files, in order
    for path in file_paths:
        with open(path, "r") as yf:
            logger.info(f"Reading configuration data from {path}")
            file_data = yaml.safe_load(yf)
            update_nested_dict(config_data, file_data)

    if extra_config:
        update_nested_dict(config_data, extra_config)

    # Find the base folder
    # 1. If specified in the environment, use that
    # 2. Use any specified in a config file
    # 3. Use the path of the last (highest-priority) file given
    if "QCF_COMPUTE_BASE_FOLDER" in os.environ:
        base_dir = os.getenv("QCF_COMPUTE_BASE_FOLDER")
    elif config_data.get("base_folder") is not None:
        base_dir = config_data["base_folder"]
    elif len(file_paths) > 0:
        # use the location of the last file as the base directory
        base_dir = os.path.dirname(file_paths[-1])
    else:
        raise RuntimeError(
            "Base folder must be specified somehow. Maybe set QCF_COMPUTE_BASE_FOLDER in the environment?"
        )

    config_data["base_folder"] = os.path.abspath(base_dir)

    try:
        return FractalComputeConfig(**config_data)
    except Exception as e:
        if len(file_paths) == 0:
            raise RuntimeError(f"Could not assemble a working configuration from environment variables:\n{str(e)}")
        raise
