# Coupled FVM-VPM cases

In every case the finite-volume solver (FVM) resolves the walls and the near wake in a box around
each body, and vortex particles (VPM) carry the outer wake. How the box is placed and how vorticity
crosses its boundary is described in [docs/coupling.md](../../docs/theory/coupling.md).

| Case | Flow | Re | Body motion | Compared with |
|---|---|---|---|---|
| [01 cylinder shedding](01_cylinder_shedding_flow/README.md) | planar vortex street behind a cylinder | 150 | fixed | FVM-only reference flow |
| [02 cube](02_cube_flow/README.md) | separated wake of a cube, LES | 1000 | fixed | body-fitted FVM grid study |
| [03 NACA 4412 wing](03_naca4412_flow/README.md) | finite wing at 10 degrees, tip vortices | 1000 | fixed | FVM-only reference flow |
| [04 oscillating cylinder](04_oscillating_cylinder/README.md) | cylinder on a spring across the stream, 3D wake | 1000 | flow-induced vibration | Zhao et al. (2014) |
| [05 vibrating tandem cylinders](05_vibrating_tandem_cylinders/README.md) | two cylinders 5 D apart, 3D wakes | 300 | flow-induced vibration of the downstream one, two FVM domains | Carmo et al. (2011) |
| [06 revolving wing](06_revolving_wing/README.md) | flat plate at 45 degrees starting to revolve in still fluid | 1500 | rotating mesh | Chen et al. (2020) |
| [07 swimming fish](07_swimming_fish/README.md) | tethered crevalle jack with dorsal, anal and tail fins and a carangiform travelling wave, 3D wake | 3000 | deforming mesh | Khalid et al. (2021) |
| [08 flapping bat](08_flapping_bat/README.md) | tethered bat with membrane wings that follow a measured wing beat | 1000 | deforming mesh | Kumar, Seo and Mittal (2025) |
| [09 mesosaur swimmer](09_mesosaur_swimmer/README.md) | tethered slender reptile with webbed limbs and an anguilliform travelling wave | 1000 | deforming mesh | trends of Tytell et al. (2010) and Borazjani and Sotiropoulos (2009) |

Each case folder holds `setup.py` (the case definition), `allrun.sh`, `allclean.sh`, a README with
the parameters, the run commands and the results, `geometry/`, `reference_data/`,
`postprocessing/` (validation, ParaView state, video render) and `media/`. Run output goes to `solution/` and `samples/` inside the case folder.
