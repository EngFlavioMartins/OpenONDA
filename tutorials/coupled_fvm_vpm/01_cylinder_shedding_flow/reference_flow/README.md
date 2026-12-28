# Cylinder FVM references

This FVM-only case provides the reference for the [coupled cylinder](../README.md). Geometry, freestream, viscosity, startup field, LES model (WALE) and force normalization match the coupled case.

| Quantity | Value |
| --- | --- |
| Domain | $[-16,30]\times[-16,16]$ m; `--domain-scale` moves all outer boundaries away |
| Mesh | $h$ over the coupled FVM domain $[-2.4,4.4]\times[-2.4,2.4]$ m, $2h$ over $|y|\le3$ m from there to the outlet, $16h$ elsewhere; $h=0.04$ m for the coupled baseline |
| Boundaries | Velocity inlet, zero-pressure outlet, slip sides and no-slip cylinder |
| Time step; end time | fixed, $U_\infty\Delta t/h=0.2$ (0.008 s at $h=0.04$ m); 60 s, and 120 s for the baseline reference |

The domain follows the literature rather than a study of its own: slip walls 16 D from the axis, where Behr et al. (1995, Comput. Methods Appl. Mech. Engrg. 123) find the lift amplitude and mean drag at $Re=100$ within 0.2% of their widest domain, and an outlet 30 D downstream, twice the 14.5 D at which Tezduyar and Shih (1991, J. Eng. Mech. 117) find no change of the solution. `allrun.sh` runs the references of the coupled study at $Re=100$, 150 and 300 with $h=0.04$ m, and at $Re=150$ with $h=0.08$, 0.06 and 0.03 m, the time step refined with the cells. They are named `les_Re<Re>_h<h>`; the runs `dns_Re<Re>_h0.04` use no closure. They give the errors of the coupled runs at their Reynolds number and the mean recirculation length $L_r$ ([definition](../README.md#results)).

Three more groups test the reference itself. `_H64` ($Re=100$, 150 and 300) and `_H128` ($Re=150$) place the outer boundaries two and four times as far away (`--domain-scale`), which checks the [blockage correction](../README.md#results). Building their meshes takes much memory, more than 13 GB for `_H64`. `_margin4.8` extends the cells of $h$ to a box of twice the margin (`--fine-box-margin`), which checks the coarser cells away from the body.

Forces are written every 0.04 s; wake profiles and fields every 0.2 s; backups every 1 s.

## Run

Run commands from this directory.

```bash
./allrun.sh
```

`./allcontinue.sh` resumes the latest accepted backup. `--closure dns` runs the same flow without an LES model, as in the coupled case. Each case writes force coefficients, wake profiles and centreline samples to `samples/<name>/`.
