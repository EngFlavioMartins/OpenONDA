# Flow around an STL body

The Cartesian mesher builds a three-dimensional mesh around a body read from an STL file, and the FVM solver runs a short laminar flow around it. Start from this case to mesh your own geometry. See [mesh setup](../../../docs/fvm.md#mesh-setup) and [boundary conditions](../../../docs/fvm.md#boundary-conditions).

| Quantity | Value |
| --- | --- |
| Body | `assets/object.stl`, a $0.5\times1.0\times0.5$ m block centred at the origin |
| Domain | $-2\le x\le3$, $-1.5\le y\le1.5$, $-1\le z\le1$ m |
| Density; viscosity | 1 kg/m³; 0.01 m²/s |
| Inlet velocity | $(1,0,0)$ m/s |
| Cells | 8176; background 0.5 m, 0.25 m requested at the body and in the wake box |
| Time step; end time | 0.01 s; 0.2 s, twenty steps |

## Physics and numerical model

`create_mesher()` in [setup.py](setup.py) declares the mesh: the box domain and its patch names, the background cell size, a refinement box around the body and its wake ($-1.5\le x\le2$, $|y|\le0.75$, $|z|\le0.5$ m) and a refinement of the body surface. The mesher refines the octree until the requested sizes are met, so cells come out at the octree level just below each request; the slice below shows 0.125 m cells next to the body.

The inlet fixes the velocity, the outlet holds $p/\rho=0$, the four side faces are slip walls and the body is no-slip. The flow starts from the inlet velocity everywhere. Twenty steps show that the mesh and the boundaries work; they are far too short for a developed wake.

To mesh another body, replace `assets/object.stl` with a closed STL in metres, keep the patch name `body`, and size the domain and refinement box around it.

## Run

Run commands from this directory. The case runs on one CPU core in under a minute.

```bash
./allrun.sh
./allplot.sh
```

`./allrun.sh` stops if `solution/` already holds a run; delete it with `./allclean.sh --all`. `./allcontinue.sh` resumes from the latest backup.

## Results

![Cells and velocity magnitude on z = 0](figures/stl_body_slice.png)

Open `solution/fvm.pvd` in ParaView for the velocity and pressure fields. `./allplot.sh` draws the cells and the velocity magnitude of the last step on the plane $z=0$ in `figures/stl_body_slice.png`.
