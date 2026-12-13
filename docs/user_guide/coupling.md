# Setting up a coupled case

The placement rules for the FVM domain, the transfer region and the particle domain, then the configuration of one or several FVM domains. The coupling model is in [FVM–VPM coupling](../theory/coupling.md).

## Placement rules

Each rule gives what to do and its physical reason. Tutorials cite them by number. Rules 2 to 5 place the replacement region, where the FVM vorticity replaces the particle vorticity without blending; it starts the transfer inset plus the blend end depth $\delta_1$ inside $\Sigma_\mathrm{FVM}$. They come from an interface-placement study on the cylinder at $Re=150$, with 18 boxes compared against an FVM-only reference. They use two wake quantities measured on an FVM-only or a coarse coupled solution: the mean recirculation length $L_r$, from the body centre to the largest distance on the wake centreline where the time-mean streamwise velocity changes sign from negative to positive, and the rms velocity fluctuation $u'=\sqrt{u_\mathrm{rms}^2+v_\mathrm{rms}^2}$.

### Rule 1. Mesh the FVM box with a coupling patch

Mesh a box around the body with a no-slip wall and an outer patch named `numericalBoundary`, declared as a coupling patch (`fvm.mesher.BoxPatches.coupled("numericalBoundary")`, see [mesh setup](fvm_cases.md#mesh-setup)). The mesher then gives the outer faces, edges and corners exact, axis-aligned cells, on which the particle boundary data are sampled.

### Rule 2. Keep the outer FVM boundary out of the near field of the body

The body's potential flow and its boundary layer must be inside the FVM. With $\Sigma_\mathrm{FVM}$ half a body length from the wall, the drag and shedding frequency rise by 8–10 % for both the cylinder and the cube.

### Rule 3. Hold the formation region in the replacement region

End the replacement region downstream at $x_r\ge1.14L_r$, so that it holds the vortex-formation region, where the shed vorticity rolls up. Ending it at $L_r$ costs 0.6 % of the lift amplitude, inside the recirculation 0.7 % of the drag. State the reach in $L_r$, not in the formation length $L_f$ of the $u_\mathrm{rms}$ peak: $L_r$ agrees across references to 0.007 D, while the peak is flat and $L_f$ moves by up to 0.2 D.

### Rule 4. Put the side faces where the fluctuations are weak

Put the side faces of $\Sigma_\mathrm{FVM}$ where the largest $u'$ on them is at most $0.2U_\infty$: strong fluctuations on a side face put large, rapidly changing boundary data into the FVM. At $u'=0.26U_\infty$ the drag error grows by 0.5 points and the lift error by 1; at $0.31U_\infty$ the boundary mismatch check (`BoundaryMismatchError`) stops the run. Use the rms, not the mean defect $|\bar{u}-U_\infty|$, which depends on the blockage of the reference.

### Rule 5. Do not oversize the box

A larger replacement region holds more weak wake vorticity for the transfer removal, which lowers the drag by up to 0.85 points and the lift amplitude by up to 2.4 points. On the cylinder the errors are lowest for $x_r=2.2$–$2.4L_r$ and $u'=0.08$–$0.2U_\infty$ on the sides; every box meeting rules 3 and 4 has a drag error of +0.6 to +1.2 % and a lift-amplitude error within 0.3 %.

### Rule 6. Size a moving box by its boundary mismatch

A box that moves with its body sweeps its own wake across its sides, and $u'$ at points fixed in the box counts the sweep as fluctuation, so rule 4 over-sizes a moving box. A heaving and pitching NACA 0012 airfoil needs sides at $\pm3.4c$ to meet it, while on sides at $\pm1.4c$, with $u'=1.2U_\infty$, the particle velocity matches the FVM to $0.014U_\infty$ over eight periods and the lift comes within 0.8 % of the reference. Size a moving box by the boundary mismatch of a short planar coupled run over a whole cycle of the motion, well below the limit of the mismatch check.

### Rule 7. Size the FVM domain before the coupling interval

The domain error and the coupling-interval error do not add, so fix the domain first and then the interval.

### Rule 8. Keep the transfer surface inside the FVM boundary

By default the transfer surface $\Sigma_\mathrm{transfer}$ lies `transfer_inset_spacings` (8.75) particle spacings inside every face of $\Sigma_\mathrm{FVM}$, except slip planes; `transfer_region_bounds` sets the transfer region explicitly, in metres. The particles of the inset band supply the boundary data, so they never take FVM vorticity. Keep the wall-generated vorticity resolved inside the transfer region.

### Rule 9. Use equal cell and particle spacing

Use equal FVM cell size and particle spacing, and refine them together, so that both solvers resolve the same scales at the interface. Each coupling interval adds a small coupling error: on the cylinder the error grows with the number of VPM intervals per convective time, $D/(U_\infty\Delta t_\mathrm{VPM})$, as its power 1.7. Keep the Lagrangian CFL number $\Lambda=\Delta t_\mathrm{VPM}\max|S|$ below one; the coupler limits the interval using the strain rate of the accepted particle field, and the solver still rejects a state that exceeds its configured limit. Both leave out the particles of the remeshing region, which the FVM vorticity replaces after every interval: there the FVM follows its own Courant number. In the cube the strain at the front edges of the body (13 s⁻¹) would otherwise hold the interval at 0.068 s, against at most 9.5 s⁻¹ in the particle wake. The strain rate grows as the cells are refined, so verify the time-step range at the finest planned resolution, and refine the FVM mesh and CFL target together. The FVM damps an under-resolved stretched vortex through its convection scheme; the particles rely on the spectral-cusp LES.

### Rule 10. Fade the wake out through an outflow fringe

Give the particles room for the wake you want to observe, and fade the wake out through an [outflow fringe](../theory/vpm.md#stabilization) at least two wake wavelengths deep. Removing particles abruptly at a face changes the total vortex strength left in the domain once per shedding half-cycle, which shakes the flow at the body.

### Rule 11. Compare against a flow with the same boundary conditions

Free-space particles describe an unbounded flow; walls or an inlet a few diameters from the body add blockage. At the cylinder, walls at $\pm10D$ raise the drag by about 3 %.

### Rule 12. Give every domain the same span between slip planes

For a spanwise-periodic or planar flow, bound the particles with `vpm.SlipSlabInduction` and give the FVM domain, the particle domain and the transfer region the same span. A single particle layer between planes one spacing apart, with periodic FVM span faces, models planar flow; see [planar flow](../theory/vpm.md#planar-flow). The coupler stops before the first step if the spans disagree.

## Configuration

An `fvm.FVMCase` (mesh, boundaries, inner-flow output) and a `vpm.VPMCase` (particle wake and its output) in the same directory define the flow; `coupler.CouplerConfig` defines the vorticity transfer, the coupling iterations and the coupled backups. `CouplerConfig.freestream` may ramp the free-stream velocity with a `coupler.VelocityRamp`. The FVM case selects its CFL target and maximum step; the VPM case sets the maximum coupling interval. With the recommended interface defaults, the cube case uses:

```python
from openonda import coupler

config = coupler.CouplerConfig(
    freestream_velocity=(1.0, 0.0, 0.0),
    backup=coupler.Backup(schedule=coupler.EveryTime(1.0)),
)
with coupler.CoupledSolver(FVM_CASE, VPM_CASE, config) as solver:
    solver.run()
```

`CoupledSolver` builds the FVM solver on every MPI rank and the VPM solver on the root rank. `run()` advances both solvers to their common end time; each `advance()` accepts one VPM interval containing an integer number of FVM substeps. In adaptive coupled runs, `EveryTime` schedules for samples, frames and coupled backups are exact physical-time deadlines, while `EverySteps` counts accepted steps of the solver that owns that schedule. Coupled backups `solution/coupled/coupled_{step:06d}/` hold both solver states, the boundary data, and the boundary-data corrections of the last two intervals with their lengths, so a restarted run takes the same first estimate as a continuous one. A restart loads the FVM domains first and places the walls of the moving meshes at their restored poses before it loads the particles, so a run with moving meshes also continues exactly from a backup: the particles bit for bit, the FVM velocities to roundoff. Coupled backups replace the backups of the two solvers, so neither case takes a separate backup schedule. Only backups of the current format are read. Each coupled backup also writes the FVM and particle frames of its time (`solution/fvm.pvd`, `solution/vpm.pvd`), and a moving FVM mesh its wall surfaces at their place (`solution/walls.pvd`); whenever the particles write a frame on `VPMCase.output`, the FVM writes one at the same time. The run status and the coupling settings are recorded in `solution/coupler_metadata.json` and the log in `solution/coupler.log`.

Read forces and profiles together with `solution/coupler_diagnostics.jsonl`, which records per VPM interval the boundary-data residuals of coupling iterations, vorticity-transfer conservation, particle counts and timings. Before trusting a result, refine the cell and particle spacing, CFL target and maximum step, and the size of the FVM domain; the cylinder's [sensitivity study](../../tutorials/coupled_fvm_vpm/01_cylinder_shedding_flow/README.md) shows how.

## Several FVM domains

Several bodies, each in its own FVM domain, share one particle set and one coupling clock: pass a sequence of FVM cases and a sequence of `CouplerConfig`, one per domain, as the [tandem cylinders](../../tutorials/coupled_fvm_vpm/05_tandem_cylinders/README.md) do:

```python
with coupler.CoupledSolver((UPSTREAM, DOWNSTREAM), VPM_CASE, (config_a, config_b)) as solver:
    solver.run()
```

The settings named in `DOMAIN_SETTINGS` (`openonda.coupler.config.types`), which are the transfer region, the blending, the removal threshold, the circulation-budget checks, the outer boundary patch and the boundary-mismatch checks, belong to their domain. All other settings belong to the particle set and the clock and must be equal in every domain; otherwise the coupler stops before it builds a solver. Each FVM case takes the directory of the VPM case, its own case name, which names the domain, and the variant `"<VPM variant>/<domain>"`, so that it writes to `solution/<VPM variant>/<domain>/` below the coupled solution. In each interval the boundary data of every domain are evaluated from the whole particle field, every domain advances its own FVM substeps and transfers its vorticity, and the boundary data of all domains are evaluated again after all transfers.

The particles run in the inertial frame, so `mesh_translation` is zero and `mesh_offset` records the displacement of each rotation centre; a translating mesh moves in the particle frame and transfers in body coordinates, as a rotating one does. The transfer lattices of all domains start on the phase of the particle diffusion grid. Before the first step the coupler checks that the remeshing regions of every two domains, each widened by its M4′ support of two particle spacings, stay apart at four poses per FVM step of the prescribed motions; a flow-driven motion is checked again at the end of every interval. The transfers then change distinct particles, and their order does not change the result. The records of each domain in `coupler_diagnostics.jsonl` and `coupler_metadata.json` lie below `domains.<name>`, where a one-domain run keeps them at the top level. A coupled backup holds every domain under its name, and a restart needs the same domains.
