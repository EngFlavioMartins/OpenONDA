# Cylinder vibrating in the wake of a fixed one

## Problem

Two circular cylinders of diameter $D$ have their centres $5D$ apart along a uniform stream at $Re=300$, where both wakes are three-dimensional. The upstream cylinder is fixed; the downstream one is free to vibrate across the stream on a spring, and the arriving vortices drive it to larger amplitudes than an isolated cylinder. The arrangement, structure and Reynolds number are those of the three-dimensional simulations of Carmo, Sherwin, Bearman and Willden (2011), whose figure 18(a) gives the amplitude. Each cylinder has its own FVM domain. The two domains do not touch, so the upstream wake crosses the gap as particles only. Both solvers are large-eddy simulations.

## Parameters

| Quantity | Value | Option |
| --- | --- | --- |
| Diameter $D$; centre spacing | 1 m; 5 m along $x$, upstream centre at the origin | |
| Freestream; Reynolds number $U_\infty D/\nu$ | 1 m/s in $+x$; 300 | |
| Mass ratio $m^*=4m/(\rho\pi D^2L)$; damping ratio $\zeta$ | 2; 0.007 | |
| Reduced velocity $U_r=U_\infty/(f_nD)$, $f_n$ in vacuum | 6, the largest amplitude of the three-dimensional results | `--reduced-velocity` |
| Span between free-slip planes | 12 m, the span of Carmo et al.; 2.04 m for short tests | `--span` |
| Wall layer, the distance over which the wall cells are kept | none: the default shell of three cells | `--wall-layer` in $D$ |
| End time; statistics | 20 natural periods (120 s); the whole cycles after period 8 (48 s) | `--end-time` |

## Geometry and mesh

Each mesh is a two-dimensional octree section through `geometry/cylinder_long.stl`, with cells of 0.06 m refined in two levels to 0.015 m at the wall, extruded across the span in layers of 0.06 m: 34 layers, or 200 on the 12 m span with 1,238,400 cells upstream and 1,869,600 downstream. The wall shell is three cells of 0.015 m, then three of 0.03 m, then the interface cells, so the laminar boundary layer, 0.07 $D$ thick at the stagnation point and 0.18 $D$ on the sides, holds 4 cells there and 6 to 7 along the sides. `--wall-layer 0.2` keeps the 0.015 m cells over 0.2 $D$ from the wall: the layer then holds 5, 11, 13 and 17 cells at 0, 45, 90 and 135 degrees from the stagnation point, and the section of the upstream cylinder grows from 6.2 k to 10.2 k cells (+64 %). A run with a wall layer writes to `layer_0.2D/` below the span folder and builds its own mesh.

The upstream box spans $[-1.62,2.58]\times[-2.4,2.4]$ D about its cylinder and the downstream one $[-1.64,3.04]\times[-3.36,3.36]$ D; the downstream box is wider because it sweeps both wakes across its sides. The gap between them is 0.78 D. The particle spacing is 0.06 m and the particle domain $[-4,22]\times[-6,6]$ m.

## Boundary and initial conditions

The cylinders are no-slip walls. The span faces are free-slip planes in the FVM and slip planes of the particle induction. On the outer FVM faces the particles supply the normal velocity and the normal gradient of tangential velocity ([mixed boundary condition](../../../docs/theory/coupling.md#boundary-conditions)). An outflow fringe fades the vorticity over the last 10 m of the particle domain. The stream starts at $0.3U_\infty$ and reaches $U_\infty$ over 6 s, so the light cylinder is not kicked; a start-up vortex behind each cylinder, modulated along the span, breaks the symmetry and seeds the three-dimensional instability.

## Models and numerics

The FVM uses PIMPLE with three outer correctors, the WALE model and a step of 0.006 s. The particles use the spectral eddy viscosity of the Kraichnan cusp ([LES](../../../docs/theory/vpm.md)) and a divergence-free projection before each regeneration.

The downstream box and mesh ride with the cylinder (`fvm.ElasticMount`), which obeys $m\ddot y+b\dot y+ky=F$ with the fluid force $F$ on its wall; `added_mass` moves the ideal added mass to the implicit side, without which the explicit force diverges at $m^*=2$. With [several FVM domains](../../../docs/user_guide/coupling.md#several-fvm-domains) the particles are solved in the inertial frame, so the wall moves past them. The coupling interval of 0.018 s, three FVM steps, keeps that travel below a quarter of the particle spacing at the largest speed of the cylinder, about $0.9U_\infty$. The coupler iterates each interval until the residual of the boundary data falls below $10^{-5}$, at most 6 times.

## Run

From this directory:

```bash
./allrun.sh                       # 12 m span, 16 FVM ranks per domain
python setup.py --span 2.04       # short test span, 4 FVM ranks per domain
python -m postprocessing.validate
```

A run writes to `solution/span_12D/ur_6/` and `samples/span_12D/ur_6/`, on the 2.04 m span without `span_12D/`. `./allcontinue.sh` resumes the latest coupled backup. `--cores` sets the FVM ranks per domain; the domains are solved one after the other. The 12 m span holds about 2.6 M particles and needs a GPU of 32 GB or more.

## Results

`python -m postprocessing.validate` compares the mean amplitude of the downstream cylinder with `reference_data/published_values.csv`: $A_y/D=0.87$ at $U_r=6$, read from figure 18(a) to about 0.02, with 0.82 at $U_r=5$ and 0.73 at $U_r=8.5$. It also prints the largest amplitude, $f_y/f_n$, the rms lift and the mean drag, which the paper does not report in three dimensions. It also prints the phase of the lift and the energy balance of each cycle: the work of the lift minus the damper loss and the change of stored energy, which stays near zero when the structure receives the load that the flow reports.

Each cylinder writes `forces_history.csv` every 0.036 s and mid-span slices every 0.468 s; the downstream one adds `motion_history.csv`. The particles write transverse lines 2 and 4 D behind each cylinder, and lines along the span on the 12 m span. The fields of the 12 m span are written every 0.108 s over the last two periods.

## Limits

- Carmo et al. use a periodic span of 12 D; this case has free-slip planes 12 D apart.
- The paper gives only the amplitude in three dimensions, read from a figure, and does not state how it averages cycles whose amplitude varies.
- [Rule 3](../../../docs/user_guide/coupling.md#rule-3-hold-the-formation-region-in-the-replacement-region) asks for a downstream face 1.5 recirculation lengths behind the body, $1.8D$ for a planar cylinder at this Reynolds number. The faces lie $2.56D$ and $3.04D$ behind the cylinders, but a three-dimensional wake recirculates farther, and a longer upstream box would touch the other one.

## References

- Carmo, Sherwin, Bearman and Willden (2011). J. Fluids Struct. 27, 503-522. [doi:10.1016/j.jfluidstructs.2011.04.003](https://doi.org/10.1016/j.jfluidstructs.2011.04.003).
