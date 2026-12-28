"""Background writer of the FVM visualization frames."""

from __future__ import annotations

from collections.abc import Mapping
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from threading import Lock
from typing import Any

import numpy as np

from openonda.core.vtk_output import add_frame

from ..config.output import Output
from .vtk_exporter import VTKExporter


class BufferedVTKWriter:
    """Write VTU frames on one background thread.

    At most one frame waits: :meth:`submit` blocks until the frame before it
    is on disk, so the output holds one copy of the fields. An error of the
    thread is raised by the next :meth:`submit`, :meth:`flush` or :meth:`close`.

    Parameters
    ----------
    mesh_data : dict
        Mesh of the solver.
    collection : pathlib.Path
        ParaView collection ``.pvd`` that lists the frames.
    output : Output
        Precision and compression of the files.
    """

    def __init__(self, mesh_data: dict[str, Any], collection: Path, output: Output) -> None:
        self._mesh_data = mesh_data
        self._collection = Path(collection)
        self._output = output
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="fvm-vtk")
        self._pending: Future[None] | None = None
        self._closed = False
        self._lock = Lock()
        # Used by the background thread only.
        self._exporter: VTKExporter | None = None

    def submit(self, filename: Path, time: float, fields: Mapping[str, np.ndarray]) -> None:
        """Queue a frame at ``time`` in s with a copy of its fields and vertex positions."""
        fields = {name: np.array(values, order="C") for name, values in fields.items()}
        vertex_position = np.array(self._mesh_data["vertex_position"], dtype=np.float64)
        with self._lock:
            if self._closed:
                raise RuntimeError("Cannot submit output after the buffered writer is closed")
            if self._pending is not None:
                self._pending.result()
            self._pending = self._executor.submit(
                self._write_frame, filename, float(time), fields, vertex_position
            )

    def _write_frame(
        self,
        filename: Path,
        time: float,
        fields: Mapping[str, np.ndarray],
        vertex_position: np.ndarray,
    ) -> None:
        """Write one frame and list it in the collection; runs on the background thread."""
        if self._exporter is None:
            self._exporter = VTKExporter(self._mesh_data, self._output)
        self._exporter.export(filename, fields, vertex_position=vertex_position)
        add_frame(self._collection, time, filename)

    def flush(self) -> None:
        """Wait for the queued frame and raise its error, if any."""
        with self._lock:
            if self._pending is not None:
                self._pending.result()
                self._pending = None

    def close(self) -> None:
        """Flush and stop the thread; a second call does nothing."""
        with self._lock:
            if self._closed:
                return
        try:
            self.flush()
        finally:
            with self._lock:
                self._closed = True
            self._executor.shutdown(wait=True)
