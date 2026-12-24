# Setting up an FVM case

How to define, mesh, bound, observe and run a finite-volume case. The model and the schemes are in [finite-volume flow](../theory/fvm.md).

## Setting up a case

One immutable `FVMCase` holds the mesh, the `Numerics`, the boundaries, the initial fields, the `RunPlan` and the output settings; `FVMSolver(case)` constructs and runs it:

```python
import numpy as np

from openonda import fvm

x = np.linspace(0.0, 2.0, 17)  # m, 16 cells along x and y
mesh = fvm.mesher.box_mesh_3d(x, x, np.array([0.0, 0.125]), empty_spanwise=True)

case = fvm.FVMCase(
    name="uniform-flow",
    directory="first-fvm-case",
    numerics=fvm.Numerics(
        time_step_size=1.0e-3,
        transport=fvm.TransportConfig(density=1.0, kinematic_viscosity=0.01),
        pimple=fvm.PimpleConfig(n_correctors=2),
    ),
    initial_conditions=fvm.InitialFields(velocity=(1.0, 0.0, 0.0)),
    run=fvm.RunPlan(end_time=0.1),
    output=fvm.Output(schedule=fvm.EverySteps(20)),
    mesh=mesh,
    boundaries=(
        fvm.BoundaryConfig.inlet("inlet", (1.0, 0.0, 0.0)),
        fvm.BoundaryConfig.outlet("outlet"),
        fvm.BoundaryConfig.slip("ymin"),
        fvm.BoundaryConfig.slip("ymax"),
        fvm.BoundaryConfig.empty("zmin"),
        fvm.BoundaryConfig.empty("zmax"),
    ),
)
with fvm.FVMSolver(case) as solver:
    solver.run()
```

`run()` writes the initial state, advances to `RunPlan.end_time` and writes the final state and a backup. A custom time loop calls `start_from("latest")`, then `advance()` per step; a driver that owns the clock, such as the coupler, passes the accepted time, `advance(time=...)`. Output, backups, samplers and log records take a schedule: `EverySteps(n)`, `EveryTime(interval)` or `FinalOnly()`.

## Mesh setup

`openonda.fvm.mesher` builds meshes in metres:

| Tool | Use |
| --- | --- |
| `box_mesh_3d(xs, ys, zs, hole_box=...)` | Rectilinear mesh from node coordinates, optionally with a box-shaped wall hole. `empty_spanwise=True` with one spanwise cell gives a 2-D model. |
| `coupling_box_mesh(...)` | Uniform box whose six sides form one coupling patch (FVM–VPM). |
| `plane_mesh(xs, ys, depth, patches, patch_of_face, hole=...)` | Rectilinear mesh of one cell across the span whose patches you name, as in the [flat plate](../../tutorials/fvm/02_boundary_layer/README.md) and the [step](../../tutorials/fvm/03_backward_facing_step/README.md). |
| `graded_nodes(start, end, first_size, growth)` | Node coordinates whose spacing grows by a constant factor, for the two builders above. |
| `write_stl(path, triangles)` | STL file of a body that a script builds, for `STLSurface`. |
| `CartesianMesher` | Octree mesh of a `BoxDomain` around closed `STLSurface` bodies, fitted to the surfaces. |
| `ExtrudedCartesianMesher` | Planar section of a `CartesianMesher` mesh, extruded through given span `levels`: body-fitted 2-D meshes. |

`CartesianMesher` refines with `BoxRefinement` regions and `PatchRefinement` on a named surface, and adds one automatic wrapper layer at walls. A `PatchRefinement` refines the cells that touch the surface, and the 2:1 grading of the octree then leaves a shell of about three cells of that size, so a laminar boundary layer holds only a few of them. `PatchRefinement(..., thickness=t)` keeps the cells of that size over the distance `t` (m) from the surface, which adds roughly the volume of that layer divided by the cell volume; `0` keeps the shell. Cell sizes are $H/2^\ell$ with $H$ the background `max_cell_size`: a patch target selects the first size at or below the request, a box target a size strictly below it unless `cell_size_anchor` is given. `CartesianMesher.size_reports()` lists the sizes of all requests before a mesh is built. The [STL body](../../tutorials/fvm/05_stl_body/README.md) shows a complete mesher; the [cylinder](../../tutorials/coupled_fvm_vpm/01_cylinder_shedding_flow/README.md) shows an extruded body-fitted 2-D mesh.

`CartesianMesher` puts wall vertices on the edges between surfaces and on the sharp edges that divide one surface into regions: edges across which the surface turns by more than 45°, such as the rim of a flat cap or the two edges of a blunt trailing edge. The wall faces follow these edges, also on a part thinner than one wall cell. Each side of the box may have its own patch, or share one with other sides.

Known limitation: a rounded edge is not sharp, and a sharp edge that does not divide the surface is not captured, such as the closed trailing edge of a wing whose two sides also meet at its leading edge. Where the body is thinner than about one wall cell at such an edge, wall faces cut across it and can leave centres of fluid cells inside the surface; the mesher then stops with "fluid-cell centres are inside the input surface by more than ...". Give such a part a blunt base with sharp edges.

The wall faces are flat. Where the surface curves within one wall cell (a leading edge whose radius is below the cell size, the corners of a blunt base) they lie slightly inside it, and the centre of a thin wall cell can lie between its wall face and the surface. `CartesianMesher(inside_centre_tolerance=0.15)` accepts centres up to 0.15 of the finest cell size at that surface (its `PatchRefinement`, else `boundary_cell_size`, or a finer `BoxRefinement` that overlaps it) and stops on deeper ones; `0` accepts none. `mesh_generation["cartesian_report"]["diagnostics"]["quality"]["surface_conformance"]` gives for each surface the number of accepted centres (`accepted_inside_count`) and the depth of the deepest (`max_accepted_inside_depth`, m).

A flat base narrower than the wall cells needs finer cells along it: the wall layer over it is thinner than the distance over which the wall vertices move onto the surface. Use a cell size below the width of the base for the whole surface, and keep a change of cell size off a thin body that is not aligned with the grid: where the side of a refinement box crosses such a body obliquely, the wall edges become irregular.

For an FVM–VPM coupling, declare the outer faces as coupling patches: `BoxPatches.coupled("numericalBoundary")` for the whole box, or `BoxPatches(..., coupling=("numericalBoundary",))` when other faces carry other patches. Every coupling face, and every other box face that no surface crosses, is then meshed as an exact Cartesian plane, with undistorted axis-aligned cells at its faces, edges and corners. The mesher keeps the octree lattice it would place for the box, so the cells around the bodies are unchanged; an axis with an odd number of background cells grows outward by half a cell on each side to put its faces on that lattice. Surfaces must stay 8 background cells from a coupling face and must not cross it. `mesh_generation["coupling_box"]` records the checked geometry. The coupler logs the outer-cell geometry at start-up and warns if the outer patch is not coupling-grade.

A generated mesh is saved in the case as `mesh/<name>_mesh.npz` (with a `.vtu` copy for ParaView) and is never rebuilt unless asked for: a run reuses it while the mesher inputs (sizes, domain, refinements, surface files) are unchanged, also when a newer solver or other library versions would build it, and stops with a message when the inputs have changed. `OPENONDA_REMESH=1` in the environment rebuilds it. To use a stored mesh on another computer, copy `geometry/` with `mesh/`: the surface file belongs to the inputs, and a script that computes it on another processor may print other last digits. `write_stl` keeps a file that holds the same surface to round-off. The solver checks cell volumes and closure on construction.

Refine wall-normal spacing where viscous shear matters; the [flat plate](../../tutorials/fvm/02_boundary_layer/README.md) uses a stretched wall-normal grid.

## Boundary conditions

Every mesh patch needs a `BoundaryConfig` with the same name.

| Constructor | Physical condition | Tutorial |
| --- | --- | --- |
| `inlet(name, [U, V, W])` | Prescribed velocity, zero normal pressure gradient | [Backward-facing step](../../tutorials/fvm/03_backward_facing_step/README.md) |
| `outlet(name, kinematic_pressure=0)` | Pressure datum, zero-gradient outflow velocity | [Square cylinder](../../tutorials/fvm/04_square_cylinder/README.md) |
| `wall(name)` | Stationary no-slip wall | [Flat plate](../../tutorials/fvm/02_boundary_layer/README.md) |
| `slip(name)` | Impermeable, shear-free boundary | [STL body](../../tutorials/fvm/05_stl_body/README.md) |
| `freestream(name, [U, V, W])` | Far field split by the stream direction: upstream faces ($\mathbf{U}_\infty\cdot\mathbf{n}<0$) take the freestream velocity, downstream faces the pressure datum with zero-gradient outflow and the freestream on reverse flow | [Airfoil](../../tutorials/fvm/06_naca0012_airfoil/README.md) |
| `cyclic(name, neighbour)` | Periodic pair; declare both directions | [Taylor–Green](../../tutorials/fvm/01_taylor_green/README.md) |
| `empty(name)` | Span faces of a one-cell 2-D mesh | [Backward-facing step](../../tutorials/fvm/03_backward_facing_step/README.md) |

A time-dependent inflow uses `VelocityRamp(initial=..., final=..., start_time=..., end_time=...)`, attached to patches through `FVMCase(velocity_boundaries=(VelocityBoundary(...),))`. With `normal_only=True` the ramp prescribes only the normal velocity, so a slip patch can carry a transient transverse inflow; the [cylinder reference](../../tutorials/coupled_fvm_vpm/01_cylinder_shedding_flow/reference_flow/README.md) uses one to trigger shedding.

## Observations

Samplers in `FVMCase(samplers=Samplers((...)))` write to `samples/` on their `schedule` (default every step) and, with `initial=True` (default), at the initial state:

| Sampler | Output |
| --- | --- |
| `ForceSampler(patch_names, reference_velocity, reference_area, reference_length)` | Pressure and viscous forces, moments and coefficients $C_D=F_x/(\tfrac12\rho U^2A)$ |
| `LineSampler(start, end, n_points=...)` or `spacing=...` | Velocity, vorticity and pressure along a line, `samples/<name>.csv` |
| `SurfaceSampler(point, normal, bounds, spacing)` | The same fields on a planar grid with both bounds included, `samples/<name>_{step}.vts` |
| `YPlusSampler(patch_names)` | Wall $y^+$ statistics |

`fvm.compute_continuity_error` evaluates a global diagnostic from saved fields. Volume fields are written on `Output.schedule` to `solution/fvm/fvm_{step:06d}.vtu`, listed in `solution/fvm.pvd` for ParaView. On a moving mesh each frame also writes the wall patches where they are, as a small surface `solution/walls/walls_{step:06d}.vtp` (with a `patch_id` per face, the patch names in its field data) listed in `solution/walls.pvd`, so a body can be shown without loading the volume frames; restart backups go to `solution/fvm/fvm_{step:06d}.npz` on `Backup.schedule`; see [results](solution_layout.md).

## Parallel runs

Set `FVMCase(cores=N)`. The solver launches its own MPI workers, switches to PETSc linear algebra and partitions the mesh (cyclic cases keep a replicated mesh). Partitioning pays off on meshes of a few hundred thousand cells or more; small meshes run faster serially. A partitioned backup restarts only with the same core count.
