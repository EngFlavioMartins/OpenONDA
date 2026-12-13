# Changelog

User-visible changes to OpenONDA. Dates are release dates; unreleased changes are
listed at the top.

## Unreleased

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
