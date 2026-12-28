# Interacting vortex rings, without and with the spectral-cusp closure

## Problem

Two Gaussian vortex rings at $Re_\Gamma=2\times10^4$, each seeded with a large Widnall disturbance, either collide head-on or leapfrog. Each flow runs twice, without a closure and with the spectral-cusp LES closure of the coupled cases:

| Run | Closure |
| --- | --- |
| `dns` | None: molecular viscosity only. |
| `les_cusp` | Spectral eddy viscosity with the Kraichnan cusp, applied to the GBD lattice in Fourier space, as in the coupled cases ([LES](../../../docs/theory/vpm.md#diffusion-and-les)). |

The particle spacing resolves the initial cores but not the secondary vortices that the instability creates, so the run without a closure is under-resolved once the rings break down and is no DNS from then on. The case measures what the closure then does: where in wavenumber it removes energy, how much, and how far each run gets before the lattice fills.

## Parameters

Lengths are in units of $R_0=1$ m and $\Gamma_0=1$ m²/s, so $t\Gamma_0/R_0^2$ is the time in seconds. The inputs are at the top of [setup.py](setup.py).

| Quantity | Collision | Leapfrogging |
| --- | --- | --- |
| Rings | $+\Gamma_0$ at $x=-1.25R_0$, $-\Gamma_0$ at $x=+1.25R_0$ | $+\Gamma_0$ at $x=\mp0.5R_0$ |
| Gaussian core $a_0$ ($\omega\propto e^{-r^2/a_0^2}$) | $0.1R_0$ | $0.1R_0$ |
| $Re_\Gamma=\Gamma_0/\nu$ | $2\times10^4$ | $2\times10^4$ |
| Disturbance of each centreline | 48 modes, radial and axial, random phases: $0.005R_0$ up to $m=8$, $0.005R_0(8/m)^2$ above | same |
| Spacing $h$; core $\sigma/h$ | $R_0/40$; 1.05 | same |
| Step $\Delta t$; end | 0.0125 s; 15 s | 0.02 s; 20 s |
| Domain | $5\times15\times15\,R_0^3$ | $10\times7\times7\,R_0^3$, moving with the pair at $0.26\,\Gamma_0/R_0$ |

## Geometry and mesh

There is no body. `initial_conditions.py` places each ring's particles on a toroidal lattice of spacing $h$ ([particle distributions](../../../docs/user_guide/vpm_cases.md#particle-distributions)). Grid-based diffusion (GBD) regenerates the particles on its lattice every step, so the lattice also bounds the run: the case declares at most 1.8 million particles.

## Boundary and initial conditions

The rings are in unbounded space. Above $m=8$ every mode bends the centreline as much as $m=8$ does. The radius of curvature stays above $1.7a_0$, and the largest displacement is $0.034R_0$, a third of the core. An equal amplitude up to $m=48$ would bend the centreline more tightly than the core and fold it, and without a closure the folded cores create kinetic energy.

The rings are listed as groups 0 and 1. GBD regenerates the particles on its lattice every step and gives each new particle the group that holds most of the strength at its node. The border between two touching groups does not move with the flow, so the rows per group in `ring_diagnostics.csv` describe the two rings only until these touch.

## Models and numerics

Both flows use the particle numerics of the coupled cases, GBD with the M4′ kernel ([diffusion and LES](../../../docs/theory/vpm.md#diffusion-and-les)). A run stops when the step no longer resolves the velocity gradient ($|\nabla u|\Delta t>1$), when the particles have lost their vortex lines (vorticity-divergence error above 0.5; with the solenoidal projection it stays below 0.1), or when the regenerated lattice needs more than the 1.8 million particles that `setup.py` declares.

`postprocessing/energy_transfer.py` splits the change of the energy spectrum of the particle field,

$$
\frac{\mathrm{d}E(k)}{\mathrm{d}t}=T(k)-D_\mathrm{mol}(k)-D_\mathrm{sgs}(k)-D_\mathrm{num}(k).
$$

- $T(k)$ is the resolved non-linear transfer, which integrates to zero.
- $D_\mathrm{mol}$ and $D_\mathrm{sgs}$ are the energy removed by the molecular viscosity and by the closure, through the solver's own operators.
- $D_\mathrm{num}$ is the remainder: what the regeneration on the lattice and the thresholding remove, or create where it is negative.

Each term is a shell density in $k$; its integral over $k$ is the total rate. The transforms repeat the rings in a periodic box 1.5 times their size, which changes the energy at the largest scales, below $kR_0\approx4$. The totals below therefore take $\mathrm{d}E/\mathrm{d}t$ from `flow_integrals.csv`, whose energy is that of unbounded space.

`postprocessing/summary.py` collects the numbers below in [summary.json](media/summary.json).

## Run

From this directory:

```bash
./allrun.sh
paraview --state=postprocessing/paraview_state.py
```

The particles run on a GPU (CUDA, Vulkan or Metal) with `compute_device="auto"`, which never falls back to the CPU; without a GPU the run stops with a message.

`./allrun.sh` stops if `solution/` or `samples/` already holds a run; delete it with `./allclean.sh --all`. It runs the four cases `<flow>_<closure>`, with flows `collision` and `leapfrog`. For one run, use `python setup.py collision_les_cusp`. The results below also use a higher particle limit in the collision, which continues a run that has stopped at the default limit, and the four runs at twice the spacing:

```bash
python setup.py collision_les_cusp --max-particles 5000000
python setup.py collision_les_cusp --spacing 0.05 --tag _r20
```

`./allcontinue.sh` resumes the saved backups. Both scripts end with `postprocessing/analyse.sh`, which computes, for every run in `solution/`, the spectra (`samples/<case>/spectra.csv`), the energy budget per wavenumber (`energy_transfer.csv`) and the velocity-gradient invariants (`gradient_invariants.npz`) from the backups, collects the numbers below, and renders the particles. The ParaView state shows the particles of one run, coloured by vorticity, beside its energy and enstrophy histories.

## Results

No run reaches a state limit. As the vorticity spreads, the lattice needs more nodes. At $h=R_0/40$ the collision passes the default limit of 1.8 million particles at $t\Gamma_0/R_0^2=9.5$ without the closure and 9.8 with it, where a default run ends. At 15 it needs 4.9 million particles without the closure and 3.6 million with it. The leapfrogging pair needs at most 0.85 million.

The solver writes `nan` for the energy and the enstrophy when their grid needs more than a quarter of the free memory of the host, as in the last part of the collisions without the closure. The energies of that part come from the backups.

Kinetic energy $E/E_0$:

| | No closure, $R_0/40$ | Closure, $R_0/40$ | No closure, $R_0/20$ | Closure, $R_0/20$ |
| --- | --- | --- | --- | --- |
| Collision, $t\Gamma_0/R_0^2=8$ | 0.74 | 0.73 | 0.66 | 0.63 |
| Collision, 10 | 0.42 | 0.42 | 0.48 | 0.43 |
| Collision, 12 | 0.23 | 0.23 | 0.57 | 0.29 |
| Collision, 15 | 0.17 | 0.13 | 2.9 | 0.18 |
| Leapfrogging, $t\Gamma_0/R_0^2=10$ | 0.94 | 0.94 | 0.89 | 0.88 |
| Leapfrogging, 15 | 0.91 | 0.91 | 0.80 | 0.81 |
| Leapfrogging, 20 | 0.86 | 0.86 | 0.62 | 0.69 |

The coarse collision needs the closure. Without it, the energy rises from 0.45$E_0$ at $t\Gamma_0/R_0^2=11$ to 2.9$E_0$ at 15, although the flow has no source of energy; with it, the energy falls until the end of the run at 15. The domain does not cause the rise. Vorticity above $2\Gamma_0/R_0^2$ reaches its faces at 10.5, and particles that leave are removed. Continued from 10 in a domain of $16\times32\times32\,R_0^3$, the run without the closure gains energy even faster: from 0.46$E_0$ at 10.7 to 0.82$E_0$ at 12.5, where the domain of the case gives 0.71$E_0$.

The closure delays this gain but does not remove it. Continued from 12 in larger domains, the run with the closure loses energy until 23, to 0.094$E_0$, and then gains it slowly, to 0.10$E_0$ at 28.7. The gain sits in thin spikes along the $y$ and $z$ axes of the lattice, which hold 59 % of the energy at the end, while the rings keep losing theirs. At $h=R_0/40$, continued in a larger domain from 14, the energy falls until the run ends at 20, to 0.077$E_0$, and no long spikes form.

At $h=R_0/40$ the energy falls in both runs, and until 12.5 they differ by at most 0.015$E_0$. After that the closure matters at this spacing too. From 13.5 the run without it loses less energy than the molecular viscosity removes ($\nu$ times the enstrophy), so the numerical treatment adds energy, and its enstrophy grows again. At 15 it holds 0.17$E_0$, and the run with the closure 0.13$E_0$.

Up to 20 the leapfrogging pair does not need the closure at $h=R_0/40$: at the times of the table the energies of the two runs differ by at most 0.002$E_0$. In the coarse pair both energies fall until 20, and the run with the closure keeps more of its energy: the closure damps the smallest scales, and the lattice then removes less. Both coarse runs were also continued from 15 in a larger domain. Without the closure the energy is lowest at 23.6, with 0.53$E_0$, and then rises, as in the collision; with it, the energy falls until 40, to 0.24$E_0$.

### Where the closure removes energy

From `energy_transfer.csv`, each sink is written as an effective viscosity, $\nu_x(k)=D_x(k)/(2k^2E(k))$. The values are at $t\Gamma_0/R_0^2=8$ in the collision and 19.5 in the leapfrogging pair.

The closure removes energy where it was built to. Its effective viscosity is flat below a quarter of the cut-off $k_c=\pi/h$ and 2.4 times larger at $0.95k_c$, as in the shape of Chollet & Lesieur (1981). In the collision at $h=R_0/40$, the run with the closure holds 4 % less energy than the run without it at $kR_0=10$, where the rings hold their energy, and 2.4 times less at $0.95k_c$.

The closure follows the energy that reaches the cut-off. At $h=R_0/40$ it removes 0.10 times the molecular dissipation in the collision at $t\Gamma_0/R_0^2=6$, while the rings are smooth, and 1.3 times at 8, after they break down. In the leapfrogging pair the ratio grows from 0.02 at 10 to 0.29 at 19.5. The closure also weakens as the spacing falls: from $h=R_0/20$ to $R_0/40$ the flat part of its viscosity drops from $3.6\nu$ to $1.2\nu$ in the collision and from $2.2\nu$ to $0.28\nu$ in the leapfrogging pair.

### Where the energy goes

Shares of the energy loss at $h=R_0/40$, each rounded. The molecular share is the integral of $D_\mathrm{mol}(k)$, the loss that the 7-point stencil of the solver causes; near the cut-off this is less than the exact Laplacian would remove, so the total is below $\nu$ times the enstrophy. The lattice share is the remainder.

| | Molecular viscosity | Closure | Lattice |
| --- | --- | --- | --- |
| Collision, no closure, $t\Gamma_0/R_0^2=8$ | 11 % | – | 89 % |
| Collision, closure, 8 | 11 % | 13 % | 76 % |
| Collision, closure, 12 | 19 % | 22 % | 60 % |
| Leapfrogging, no closure, 10 | 43 % | – | 57 % |
| Leapfrogging, closure, 10 | 43 % | 0.9 % | 56 % |
| Leapfrogging, no closure, 19.5 | 25 % | – | 75 % |
| Leapfrogging, closure, 19.5 | 24 % | 6.9 % | 69 % |

The regeneration on the lattice removes most of the energy once the rings break down, with the closure as well as without it. The decay of the broken rings is therefore not converged at this spacing. In the leapfrogging pair at 19.5 the closure mostly takes over a part of the lattice's share: the two runs lose energy at the same rate within 2 %.

### Structure of the flow

The joint PDFs of the velocity-gradient invariants show the breakdown. In the collision at $t\Gamma_0/R_0^2=6$ both runs gather along $R=0$, as in a flow that is locally two-dimensional: the cores are still smooth. At 8 both spread into the teardrop of developed turbulence, with a tail along the right branch of the zero-discriminant line. With the closure, the leapfrogging pair at $h=R_0/40$ still gathers along $R=0$ at 10 and forms the teardrop at 20.

The renders show the strongest vorticity along each line of sight. The colliding rings meet and stretch into one thin ring, which has broken into small vortices by $t\Gamma_0/R_0^2=8$ at $h=R_0/40$ and by 10 at $R_0/20$. At 12, straight spikes stand out of the ring in both runs without the closure. They follow the $y$ and $z$ axes of the lattice, so they are numerical. With the closure, one short spike is left at $h=R_0/40$ and one group at $R_0/20$, both at the top of the ring.

After 12.5, bright spots of strong vorticity grow along the ring without the closure, and the spikes lengthen. The ring with the closure fades.

![Collision](media/collision_scenes.png)

![Collision, animation from 0 to 15](media/collision.gif)

At $h=R_0/40$ the leapfrogging rings stay smooth until $t\Gamma_0/R_0^2=10$, touch at 15 and by 20 break down where they touched. The two runs look the same until 15; at 20 the strongest vorticity fills a larger area without the closure. At $h=R_0/20$ they shed a wake of weak vorticity by 10, and at 20 no ring is left without the closure.

![Leapfrogging](media/leapfrog_scenes.png)

![Leapfrogging, animation from 0 to 20](media/leapfrog.gif)

## Limits

- No resolved reference exists for these rings at this Reynolds number: the runs show stability, dissipation and the effect of the spacing, not the accuracy of the closure.
- At $h=R_0/40$ the lattice removes most of the energy after the breakdown, so the late decay depends on the spacing.
- The broken rings outgrow the domain. Vorticity above $2\Gamma_0/R_0^2$ reaches a face of the collision at $t\Gamma_0/R_0^2=10.5$ without the closure and at 13 with it at $h=R_0/20$, and at about 11 and 15 at $R_0/40$. In the coarse leapfrogging pair without the closure this happens between 16 and 18. Particles that leave are removed, so later energies also depend on the domain.
- Keep the spectral cusp for these rings: it does not change the energy where the spacing resolves the flow, and after the breakdown it keeps the coarse rings from gaining energy until the end of these runs. In the longer coarse collision it only delays the gain, until 23.

## References

- Chollet and Lesieur (1981), the shape of the spectral eddy viscosity with the Kraichnan cusp used by `les_cusp`.
