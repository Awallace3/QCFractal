from __future__ import annotations

try:
    import pydantic.v1 as pydantic
except ImportError:
    import pydantic

from typing import Optional

from qcportal.compression import decompress, CompressionEnum


class AppTaskResult(pydantic.BaseModel):
    """
    A result that is returned from a parsl future
    """

    success: bool
    walltime: float
    result_compressed: bytes

    # If this task was part of a batch but had to be re-run individually, the reason why
    batch_error: Optional[str] = None

    @property
    def result(self):
        return decompress(self.result_compressed, CompressionEnum.zstd)
