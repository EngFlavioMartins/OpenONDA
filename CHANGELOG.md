# Changelog

User-visible changes to OpenONDA. Dates are release dates; unreleased changes are
listed at the top.

## Unreleased

### Added

- Deforming walls in the FVM solver: `fvm.MeshMotion(..., deformation=fvm.MeshDeformation(...))`
  with travelling-wave, pulsating and user-function deformations, on serial, partitioned and
  cyclic meshes, with restarts.
- Deforming walls in the FVM-VPM coupler: the particles see the deformed body, and the outer
  boundary data carry the flow of the moving wall.
- A deforming mesh recomputes the geometry of its deforming zone only, which makes each
  FVM step faster when the zone is a small part of the mesh.
- On a deforming mesh the `power` column of `ForceSampler` is the power the fluid does on the
  wall, deformation included.
- Coupled tutorial `07_swimming_fish`: a tethered fish-like body with carangiform kinematics at
  Re 300.

### Removed

- The particle eddy-viscosity LES models (Smagorinsky and sigma) of the vortex
  particle method. The VPM runs without a subgrid model or with the spectral cusp LES.
  A backup written with a particle LES cannot be resumed; its unused LES settings
  are ignored when a backup of another model is resumed.

### Changed

- A resumed VPM run may raise the Gaussian-mesh size caps (`max_sources`,
  `max_query_points`) and memory budgets, and may move the Gaussian-mesh evaluation
  between CUDA and host FFTs.
- A resumed coupled run may change the coupling iteration tolerances.
- A resumed VPM run may raise `max_n_particles`.
