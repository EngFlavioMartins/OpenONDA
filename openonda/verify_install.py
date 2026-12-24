"""Check that an installed OpenONDA works: the ``openonda-verify-install`` command."""

from __future__ import annotations

import argparse
import contextlib
from dataclasses import replace
from importlib import resources
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from unittest import mock

import numba
import numpy as np
import taichi as ti

import openonda
from openonda import fvm
from openonda.core.solution_layout import vpm_backup_files
import openonda.coupler
import openonda.fvm.mesher as msh
import openonda.vpm

_PARAVIEW_SCRIPT = """\
from paraview.simple import (
    AssignViewToLayout, CreateLayout, CreateView, SaveScreenshot, Show, Sphere
)
view = CreateView("RenderView")
layout = CreateLayout(name="Verification")
AssignViewToLayout(view=view, layout=layout, hint=0)
Show(Sphere(), view)
view.ResetCamera()
assert SaveScreenshot("scene.png", layout, ImageResolution=[256, 256])
"""
"""Rendering of a sphere, for ``pvpython``."""

_MPI_SCRIPT = """\
from mpi4py import MPI
from petsc4py import PETSc
assert MPI.COMM_WORLD.size == 2
assert MPI.COMM_WORLD.allreduce(MPI.COMM_WORLD.rank + 1) == 3
matrix = PETSc.Mat().createAIJ([2, 2], comm=PETSc.COMM_SELF)
matrix.setUp()
matrix.setValue(0, 0, 2)
matrix.setValue(1, 1, 2)
matrix.assemble()
right_side = matrix.createVecRight()
right_side.set(2)
solution = right_side.duplicate()
solver = PETSc.KSP().create(comm=PETSc.COMM_SELF)
solver.setOperators(matrix)
solver.solve(right_side, solution)
assert solver.getConvergedReason() > 0
assert max(abs(solution.getArray() - 1)) < 1e-10
"""
"""Two communicating ranks that each solve a linear system with PETSc."""


def _verify_package_location(require_site_packages: bool) -> Path:
    """Return the file of the imported package, which must be an installed one on request."""
    package_path = Path(openonda.__file__).resolve()
    if require_site_packages and "site-packages" not in package_path.parts:
        raise RuntimeError(f"OpenONDA was not imported from site-packages: {package_path}")
    return package_path


def _verify_taichi() -> tuple[str, str]:
    """Start Taichi on the CPU and return its version and architecture."""
    ti.reset()
    try:
        with tempfile.TemporaryDirectory(prefix="openonda-taichi-cache-") as cache:
            ti.init(arch=ti.cpu, offline_cache=False, offline_cache_file_path=cache)
            architecture = str(ti.lang.impl.current_cfg().arch)
            return ".".join(str(value) for value in ti.__version__), architecture
    finally:
        ti.reset()


def _verify_gaussian_mesh() -> dict[str, object]:
    """Compile a CUDA kernel and transform a small array forth and back on the GPU."""
    from openonda.vpm.physics.induction.gaussian_mesh.availability import (
        require_gaussian_mesh_runtime,
    )
    from openonda.vpm.physics.induction.gaussian_mesh.runtime import CUDAMemoryPool, FFTPlanPair

    report = require_gaussian_mesh_runtime()
    memory_pool = CUDAMemoryPool(8 * 1024**2)
    plans = None
    try:
        cp = memory_pool.cp
        with memory_pool.allocation_scope():
            data = cp.empty((4, 4, 4), dtype=cp.float64)
            output = cp.empty_like(data)
            kernel = cp.RawKernel(
                'extern "C" __global__ void verify(double *x) {'
                "int i=blockIdx.x*blockDim.x+threadIdx.x; if(i<64) x[i]=(double)i+0.25;}",
                "verify",
                options=("--std=c++11",),
                backend="nvrtc",
            )
            kernel((1,), (64,), (data,))
            plans = FFTPlanPair(memory_pool, (4, 4, 4), "float64", 4 * 1024**2)
            transformed = plans.rfft(data)
            plans.irfft(transformed, output)
            actual = cp.asnumpy(output).ravel()
        np.testing.assert_allclose(
            actual, np.arange(64, dtype=np.float64) + 0.25, rtol=0, atol=1e-11
        )
        report.update(
            {
                "nvrtc_kernel": "passed",
                "fft_roundtrip": "passed",
                "pool_reserved_bytes": int(memory_pool.pool.total_bytes()),
                "plan_work_bytes": int(plans.work_bytes),
                "purpose": "installation check",
            }
        )
        return report
    finally:
        try:
            if plans is not None:
                plans.close()
        finally:
            memory_pool.close()


def _write_cube_stl(path: Path, half_width: float) -> None:
    """Write the STL file of a cube about the origin, with outward normals."""
    corners = half_width * np.array(
        [[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], dtype=float
    )
    faces = ((0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3))
    lines = ["solid cube"]
    for a, b, c, d in faces:
        for triangle in ((a, b, c), (a, c, d)):
            vertices = corners[list(triangle)]
            normal = np.cross(vertices[1] - vertices[0], vertices[2] - vertices[0])
            lines.append("facet normal " + " ".join(f"{value:g}" for value in normal))
            lines.append("outer loop")
            lines.extend(
                "vertex " + " ".join(f"{value:g}" for value in vertex) for vertex in vertices
            )
            lines.extend(("endloop", "endfacet"))
    lines.append("endsolid cube")
    path.write_text("\n".join(lines) + "\n", encoding="ascii")


def _verify_cartesian_mesher() -> dict[str, int]:
    """Cut the first mesh around a cube, which compiles the main functions of the mesher."""
    if numba.config.DISABLE_JIT:
        raise RuntimeError("Numba does not compile; unset NUMBA_DISABLE_JIT")
    with tempfile.TemporaryDirectory(prefix="openonda-mesher-") as directory:
        _write_cube_stl(Path(directory) / "cube.stl", 0.5)
        surface = msh.STLSurface(Path(directory) / "cube.stl", patch="body")
        mesh = msh.CartesianMesher(
            domain=msh.BoxDomain(
                bounds=(-2.0, 2.0, -2.0, 2.0, -1.0, 1.0),
                patches=msh.BoxPatches("xmin", "xmax", "ymin", "ymax", "zmin", "zmax"),
            ),
            surfaces=(surface,),
            max_cell_size=0.5,
            patch_refinements=(msh.PatchRefinement("body", 0.125),),
        ).build(stop_after="templateGeneration")
    if mesh["n_cells"] <= 0 or not np.all(np.isfinite(mesh["vertex_position"])):
        raise RuntimeError("Cartesian mesher installation check produced an invalid template")
    return {"n_cells": int(mesh["n_cells"]), "n_faces": int(mesh["n_faces"])}


def _verify_fvm() -> dict[str, float | int]:
    """Advance the flow around a cube by one step with iterative linear solvers."""
    mesh = msh.coupling_box_mesh(
        (-1.0, 1.0, -1.0, 1.0, -1.0, 1.0),
        0.5,
        hole_box=(-0.5, 0.5, -0.5, 0.5, -0.5, 0.5),
        wall_patch_name="body",
    )
    with (
        tempfile.TemporaryDirectory(prefix="openonda-installed-fvm-") as case_dir,
        contextlib.redirect_stdout(io.StringIO()),
    ):
        case = fvm.FVMCase(
            name="installed_wheel_smoke",
            directory=case_dir,
            numerics=fvm.Numerics(
                time_step_size=0.01,
                schemes=fvm.DiscretizationConfig(convection_scheme="upwind"),
                linear=fvm.LinearSolverConfig(linear_solver="bicgstab", pressure_solver="amg"),
                pimple=fvm.PimpleConfig(n_correctors=1, n_outer_correctors=1),
                transport=fvm.TransportConfig(density=1.0, kinematic_viscosity=0.01),
            ),
            initial_conditions=fvm.InitialFields(velocity=(1.0, 0.0, 0.0)),
            run=fvm.RunPlan(end_time=0.01),
            logging=fvm.LoggingConfig(console=False),
            mesh=mesh,
            boundaries=(
                fvm.BoundaryConfig.inlet("numericalBoundary", (1.0, 0.0, 0.0)),
                fvm.BoundaryConfig.wall("body"),
            ),
        )
        with fvm.FVMSolver(case) as solver:
            solver.auto_write = False
            solver.advance()
            velocity = np.asarray(solver.velocity[: mesh["n_cells"]], dtype=float)
            pressure = np.asarray(solver.kinematic_pressure[: mesh["n_cells"]], dtype=float)
            diagnostics = solver.last_diagnostics

    if not np.all(np.isfinite(velocity)) or not np.all(np.isfinite(pressure)):
        raise RuntimeError("FVM installation check produced non-finite fields")
    if diagnostics is None or diagnostics.n_nonfinite_values:
        raise RuntimeError("FVM installation check did not produce finite diagnostics")
    if not diagnostics.linear_solves or not all(
        result.converged for result in diagnostics.linear_solves
    ):
        raise RuntimeError("FVM installation check had an unconverged linear solve")
    return {
        "n_cells": int(mesh["n_cells"]),
        "max_courant_number": float(diagnostics.max_courant_number),
        "max_continuity_error": float(diagnostics.max_continuity_error),
        "n_linear_solves": len(diagnostics.linear_solves),
        "max_velocity_magnitude": float(np.max(np.linalg.norm(velocity, axis=1))),
        "max_absolute_kinematic_pressure": float(np.max(np.abs(pressure))),
    }


def _verify_vpm() -> dict[str, object]:
    """Advance two particles by one step, write a frame and a backup, and continue from it."""
    import h5py
    import pyvista as pv

    from openonda import vpm

    with (
        tempfile.TemporaryDirectory(prefix="openonda-installed-vpm-") as directory,
        contextlib.redirect_stdout(io.StringIO()),
    ):
        case = vpm.VPMCase(
            name="installed_wheel_smoke",
            directory=Path(directory) / "original",
            numerics=vpm.Numerics(
                compute_device="cpu",
                max_n_particles=8,
                time_step_size=0.01,
                viscous=vpm.ViscousConfig.cs(kinematic_viscosity=0.01, particle_spacing=0.2),
            ),
            run=vpm.RunPlan(end_time=0.01, initial_output=False),
            output=vpm.Output(schedule=vpm.EverySteps(1)),
            backup=vpm.Backup(schedule=vpm.EverySteps(1)),
            logging=vpm.LoggingConfig(console=False),
        )
        solver = vpm.VPMSolver(case)
        try:
            solver.add_vortex_particles(
                position=np.array([[-0.25, 0.0, 0.0], [0.25, 0.0, 0.0]]),
                velocity=np.zeros((2, 3)),
                vortex_strength=np.array([[0.0, 0.1, 0.0], [0.0, -0.1, 0.0]]),
                core_radius=np.full(2, 0.2),
                particle_volume=np.full(2, 0.2**3),
                kinematic_viscosity=np.full(2, 0.01),
            )
            solver.run(start_from=None)
            if solver.run_status != "completed":
                raise RuntimeError(f"VPM installation check stopped: {solver.run_status}")
        finally:
            solver.close()

        solution = Path(case.directory) / "solution"
        backups = vpm_backup_files(solution)
        if len(backups) != 1:
            raise RuntimeError(f"VPM installation check expected one backup: {backups}")
        backup = backups[0]
        with h5py.File(backup, "r") as archive:
            positions = archive["particles/position"][:]
            step = int(archive["solver"].attrs["step"])
            time = float(archive["solver"].attrs["time"])
        if step != 1 or not np.isclose(time, 0.01) or not np.isfinite(positions).all():
            raise RuntimeError("VPM installation check saved an invalid state")
        reader = pv.get_reader(solution / "vpm.pvd")
        if reader.read()[0].n_points != 2:
            raise RuntimeError("VPM installation check has invalid ParaView output")

        resumed = vpm.VPMSolver(replace(case, directory=Path(directory) / "resumed"))
        try:
            resumed.load_backup(backup)
            if resumed.step != step or resumed.time != time:
                raise RuntimeError("The continued VPM run starts at another time")
            np.testing.assert_array_equal(resumed.particle_position, positions)
            resumed.advance()
            if resumed.step != 2 or not np.isfinite(resumed.particle_position).all():
                raise RuntimeError("The continued VPM run produced an invalid state")
        finally:
            resumed.close()
    return {"n_particles": 2, "steps": 1, "restart_step": 2, "backend": "cpu"}


def _verify_coupled() -> dict[str, object]:
    """Advance a coupled uniform stream by one step, save it and continue from the backup."""
    from openonda import coupler, vpm

    velocity = (1.0, 0.0, 0.0)
    mesh = msh.coupling_box_mesh((-0.5, 0.5, -0.5, 0.5, -0.5, 0.5), 0.25)
    with (
        tempfile.TemporaryDirectory(prefix="openonda-installed-coupled-") as directory,
        contextlib.redirect_stdout(io.StringIO()),
    ):
        flow = fvm.FVMCase(
            name="installed_coupled",
            directory=directory,
            numerics=fvm.Numerics(
                time_step_size=0.01,
                transport=fvm.TransportConfig(kinematic_viscosity=0.01),
            ),
            initial_conditions=fvm.InitialFields(velocity=velocity),
            run=fvm.RunPlan(end_time=0.04),
            logging=fvm.LoggingConfig(console=False),
            mesh=mesh,
            boundaries=(fvm.BoundaryConfig.inlet("numericalBoundary", velocity),),
        )
        particles = vpm.VPMCase(
            name="installed_coupled",
            directory=directory,
            numerics=vpm.Numerics(
                compute_device="cpu",
                time_step_size=0.02,
                max_n_particles=4000,
                domain_bounds=(-1.0, 1.0, -1.0, 1.0, -1.0, 1.0),
                freestream_velocity=velocity,
                induction=vpm.DirectInduction(),
                # The vorticity transfer puts particles on the nodes of the diffusion grid.
                viscous=vpm.ViscousConfig.gbd(
                    kinematic_viscosity=0.01,
                    particle_spacing=0.25,
                    threshold=1e-5,
                    threshold_mode="absolute",
                ),
            ),
            run=vpm.RunPlan(end_time=0.04),
            logging=vpm.LoggingConfig(console=False),
        )
        # The box has four cells per side, too few for the default inset of the transfer region.
        coupling = coupler.CouplerConfig(
            freestream_velocity=velocity, transfer_inset_spacings=0.0, blend_end_depth=0.0
        )
        with coupler.CoupledSolver(flow, particles, coupling) as first:
            first.start_from("latest")
            first.advance()
            first.save_backup()
        with coupler.CoupledSolver(flow, particles, coupling) as resumed:
            if not resumed.start_from("latest") or resumed.step != 1:
                raise RuntimeError("The coupled solver did not continue from its backup")
            resumed.run(start_from=None)
            fvm_step = resumed.fvm_solver.step
            vpm_step = resumed.vpm_solver.step
            field = resumed.fvm_solver.gather_velocity_field()
            if fvm_step != 4 or vpm_step != 2 or not np.isfinite(field).all():
                raise RuntimeError("The continued coupled run has invalid fields or times")
    return {"n_cells": int(mesh["n_cells"]), "fvm_step": fvm_step, "vpm_step": vpm_step}


def _draw_figure(path: Path, *, use_tex: bool) -> None:
    """Draw a line in the style of the package and save it to a file."""
    from matplotlib import pyplot as plt

    from openonda import plotting

    plotting.set_publication_style(use_tex=use_tex)
    figure, axes = plt.subplots(figsize=plotting.figure_size("single_short"))
    axes.plot([0.0, 1.0], [0.0, 1.0])
    axes.set_xlabel(r"$x/R$")
    axes.set_ylabel(r"$u/U_\infty$")
    plotting.centered_subplots_adjust(figure, outer=0.18, bottom=0.28, top=0.94)
    plotting.fit_y_label_margins(figure, (axes,))
    plotting.save_fig(figure, path, dpi=72)


def _verify_distribution_resources() -> dict[str, object]:
    """Check the data files of the package and draw a figure with its style."""
    if not (resources.files("openonda") / "py.typed").is_file():
        raise RuntimeError("The installed distribution is missing openonda/py.typed")
    if not (resources.files("openonda") / "_resources/DejaVuSerif.ttf").is_file():
        raise RuntimeError("The installed distribution is missing the plotting font")

    with tempfile.TemporaryDirectory(prefix="openonda-installed-resources-") as directory:
        workspace = Path(directory) / "workspace"
        cache = Path(directory) / "cache"
        cache.mkdir()
        workspace.mkdir()
        # Matplotlib reads its cache location when it is first imported.
        with mock.patch.dict(
            os.environ, {"MPLCONFIGDIR": str(cache / "matplotlib"), "XDG_CACHE_HOME": str(cache)}
        ):
            import matplotlib

            figure_path = workspace / "plot-check.png"
            _draw_figure(figure_path, use_tex=False)
            if not figure_path.is_file() or figure_path.stat().st_size == 0:
                raise RuntimeError("Matplotlib installation check did not create a figure")

    return {
        "typed_package": True,
        "matplotlib_backend": str(matplotlib.get_backend()),
        "latex_rendering": bool(matplotlib.rcParams["text.usetex"]),
    }


def _verify_environment() -> dict[str, object]:
    """Run TeX, ParaView, MPI and PETSc, which the installer puts into the environment."""
    _verify_commands()
    with tempfile.TemporaryDirectory(prefix="openonda-environment-") as directory:
        workspace = Path(directory)
        _draw_figure(workspace / "figure", use_tex=True)
        _render_overlay(workspace)
        (workspace / "scene.py").write_text(_PARAVIEW_SCRIPT)
        subprocess.run(
            ["pvpython", "--force-offscreen-rendering", "scene.py"], cwd=workspace, check=True
        )
        subprocess.run(
            ["mpiexec", "--oversubscribe", "-n", "2", sys.executable, "-I", "-c", _MPI_SCRIPT],
            cwd=workspace,
            check=True,
            stdin=subprocess.DEVNULL,
            env={**os.environ, "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1"},
        )
        for name in ("figure.png", "figure.pdf", "overlay.pdf", "overlay.png", "scene.png"):
            if not (workspace / name).is_file() or (workspace / name).stat().st_size == 0:
                raise RuntimeError(f"Environment verification did not create {name}")
    return {"figure_png_pdf": True, "paraview_render": True, "mpi_ranks": 2, "petsc_solve": True}


def _verify_commands() -> None:
    """Raise unless the commands of the environment are found inside it."""
    commands = ("latex", "pdflatex", "dvipng", "pdftoppm", "pvpython", "mpiexec")
    executables = {command: shutil.which(command) for command in commands}
    missing = [command for command, path in executables.items() if path is None]
    if missing:
        raise RuntimeError(
            f"The OpenONDA environment is missing commands: {', '.join(missing)}. Only "
            "--with-environment needs them; re-run 'source install.sh' to install them."
        )
    outside = [
        command
        for command, path in executables.items()
        if path is not None and not Path(path).resolve().is_relative_to(Path(sys.prefix).resolve())
    ]
    if outside:
        raise RuntimeError(
            f"Commands resolve outside the OpenONDA environment: {', '.join(outside)}. "
            "Run 'conda activate OpenONDA', or put its bin directory first on PATH."
        )


def _render_overlay(workspace: Path) -> None:
    """Compile a small TikZ picture with pdflatex and turn it into a PNG file."""
    (workspace / "overlay.tex").write_text(
        r"\documentclass{standalone}\usepackage{tikz}\usepackage{newpxtext}"
        r"\usepackage{newpxmath}\begin{document}\begin{tikzpicture}"
        r"\node {OpenONDA $u/U_\infty$};\end{tikzpicture}\end{document}"
    )
    latex = subprocess.run(
        ["pdflatex", "-interaction=nonstopmode", "-halt-on-error", "overlay.tex"],
        cwd=workspace,
        check=False,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    if latex.returncode:
        raise RuntimeError(f"TeX overlay verification failed:\n{latex.stdout}")
    subprocess.run(
        ["pdftoppm", "-png", "-singlefile", "-scale-to", "256", "overlay.pdf", "overlay"],
        cwd=workspace,
        check=True,
    )


def main() -> int:
    """Run the checks, print their results as JSON and return the exit status."""
    parser = argparse.ArgumentParser(description="Check that the installed OpenONDA works.")
    parser.add_argument(
        "--require-site-packages",
        action="store_true",
        help="fail if OpenONDA is imported from a source folder",
    )
    parser.add_argument(
        "--with-gaussian-mesh",
        action="store_true",
        help="also run a kernel and a Fourier transform on the GPU with CuPy",
    )
    parser.add_argument(
        "--with-environment",
        action="store_true",
        help="also run TeX, ParaView, MPI and PETSc",
    )
    args = parser.parse_args()

    # Start the threads of Numba before the FVM limits them, as in a coupled run.
    numba.get_num_threads()
    report: dict[str, object] = {
        "openonda_version": openonda.__version__,
        "package_path": str(_verify_package_location(args.require_site_packages)),
        "distribution": _verify_distribution_resources(),
        "cartesian_mesher": _verify_cartesian_mesher(),
    }
    if args.with_gaussian_mesh:
        report["gaussian_mesh"] = _verify_gaussian_mesh()
    if args.with_environment:
        report["environment"] = _verify_environment()
    taichi_version, taichi_arch = _verify_taichi()
    report.update(
        {
            "taichi_version": taichi_version,
            "taichi_arch": taichi_arch,
            "fvm": _verify_fvm(),
            "vpm": _verify_vpm(),
            "coupled": _verify_coupled(),
        }
    )
    numba.config.reload_config()
    report["numba"] = {"version": numba.__version__, "active_threads": numba.get_num_threads()}
    print(json.dumps(report, indent=2, sort_keys=True))
    print(f"OpenONDA {openonda.__version__}: every installation check passed", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
