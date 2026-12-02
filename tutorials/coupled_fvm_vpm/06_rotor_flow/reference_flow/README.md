# FVM reference for the rotor flow

The three blades of the [coupled case](../README.md) on one body-fitted FVM mesh that turns with the rotor. The blades are written from the coupled case's own blade file and geometry module, and they take its cells: 0.0125 m at the walls and 0.00625 m along the flat trailing-edge bases from 1.5 m radius.

| Quantity | Value |
| --- | --- |
| Domain | $[-48,121.6]\times[-48,48]\times[-48,48]$ m in the frame of the rotor: four diameters upstream and to each side, the rotor area 1.2 % of the cross-section, ten diameters downstream |
| Cells | 0.2 m, the coupling cell size, in $[-4,25.6]\times[-9.6,9.6]^2$ m, past the last wake plane at two diameters; 0.4 m in $[25.6,51.2]\times[-12,12]^2$ m; 0.8 m in $[-9.6,121.6]\times[-16,16]^2$ m; 3.2 m elsewhere |
| Boundaries | Inlet upstream and on the four sides, fixed-pressure outlet downstream, no-slip blades |
| Rotation, step, end time | As the coupled case: $\Omega=8.167$ rad/s about $-x$ with a sin² spin-up over one revolution; 0.0005 s; 15 s |

The domain bounds lie on background-cell planes of the lattice anchored at the origin, so the blade and near-wake cells lie where those of the coupled disk lie. Numerics and closure are those of the coupled FVM: second-order backward time stepping, three outer PIMPLE passes and the equilibrium Smagorinsky model.

The whole mesh turns with `fvm.RotatingMotion`, the rigid ALE form of [moving meshes](../../../../docs/fvm.md#moving-meshes). The inlet and the four sides hold the undisturbed stream in the inertial frame, which the turning sides cross; slip sides would push the fluid round. This is the arrangement of the [pitching-airfoil reference](../../05_pitching_airfoil/reference_flow/README.md). The wake is carried on the turning mesh, so it crosses the cells at the speed of the rotation, about 50 m/s at the tips. In the coupled case the particles carry it in the inertial frame outside the disk.

## Run

```bash
./allrun.sh
```

`./allcontinue.sh` resumes the latest FVM backup. `python setup.py --end-time 0.012` runs a short check of 24 steps; the mesh is built on the first run and kept in `assets/reference_rotor_mesh.npz`. The samplers are those of the coupled case, at the same inertial positions and times: blade forces and rotor speed every 0.006 s; from 7.5 s, wake planes at 0, 1 and 2 diameters and streamwise lines at $r=0.25R$ and $0.65R$ every 0.018 s. Volume fields are written every 1.5 s from 7.5 s, and backups every 0.12 s.
