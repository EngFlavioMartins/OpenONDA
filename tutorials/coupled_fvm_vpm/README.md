# Coupled FVM-VPM cases

In every case the finite-volume solver (FVM) resolves the walls and the near wake in a box around
each body, and vortex particles (VPM) carry the outer wake. How the box is placed and how vorticity
crosses its boundary is described in [docs/coupling.md](../../docs/theory/coupling.md).

| Case | Flow | Re | Body motion | Compared with |
|---|---|---|---|---|
| [01 cylinder shedding](01_cylinder_shedding_flow/README.md) | planar vortex street behind a cylinder | 150 | fixed | FVM-only reference flow |
| [02 cube](02_cube_flow/README.md) | separated wake of a cube, LES | 1000 | fixed | body-fitted FVM grid study |
| [03 NACA 4412 wing](03_naca4412_flow/README.md) | finite wing at 10 degrees, tip vortices | 1000 | fixed | FVM-only reference flow |
| [04 oscillating cylinder](04_oscillating_cylinder/README.md) | elastically mounted cylinder, two degrees of freedom, 3D wake | 1000 | flow-induced vibration | Verma and De (2022) |
| [05 tandem cylinders](05_tandem_cylinders/README.md) | two cylinders 5 D apart, 3D wakes | 500 | fixed, two FVM domains | Papaioannou et al. (2006) |
| [06 rotor](06_rotor_flow/README.md) | NTNU Blind Test model wind turbine at tip-speed ratio 6 | about 10^5 (chord) | rotating mesh | Bartl et al. (2018) |
| [07 swimming fish](07_swimming_fish/README.md) | tethered fish-like body with a carangiform travelling wave, 3D wake | 300 | deforming mesh | Borazjani and Sotiropoulos (2008) |

Each case folder holds `setup.py` (the case definition), `allrun.sh`, `allclean.sh`, a README with
the parameters, the run commands and the results, `geometry/`, `reference_data/`,
`postprocessing/` (validation, ParaView state, video render) and `media/`. Run output goes to `solution/` and `samples/` inside the case folder.
