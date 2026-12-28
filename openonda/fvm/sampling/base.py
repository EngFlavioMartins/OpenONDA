"""Base class of the FVM samplers."""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import TYPE_CHECKING

from openonda.core.sampling import Sampler

if TYPE_CHECKING:
    from ..core.solver import FVMSolver


class FVMSampler(Sampler, ABC):
    """Sampler that records accepted states of an :class:`~openonda.fvm.FVMSolver`."""

    @abstractmethod
    def write(self, solver: FVMSolver, directory: Path) -> None:
        """Sample the accepted state of ``solver`` and write it below ``directory``.

        Every rank of a partitioned run makes this call; rank 0 writes the files.
        """
