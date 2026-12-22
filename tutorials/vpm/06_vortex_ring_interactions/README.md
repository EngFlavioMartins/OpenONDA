# Interacting vortex rings: DNS against the spectral-cusp LES

## Problem

Two Gaussian vortex rings at $Re_\Gamma=2\times10^4$, each seeded with a large Widnall disturbance, either collide head-on or leapfrog. Each flow runs twice, as a DNS and with the spectral-cusp LES of the coupled cases:

| Run | Closure |
| --- | --- |
| `dns` | Molecular viscosity only. |
| `les_cusp` | Spectral eddy viscosity with the Kraichnan cusp, applied to the GBD lattice in Fourier space, as in the coupled cases ([LES](../../../docs/theory/vpm.md#diffusion-and-les)). |

The particle spacing resolves the initial cores but not the secondary vortices that the instability creates, so the DNS is under-resolved once the rings break down. The case measures what the closure then does: where in wavenumber it removes energy, how much, and how far each run gets before the lattice fills.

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

The rings are in unbounded space. Above $m=8$ every mode bends the centreline as much as $m=8$ does. The radius of curvature stays above $1.7a_0$, and the largest displacement is $0.034R_0$, a third of the core. An equal amplitude up to $m=48$ would bend the centreline more tightly than the core and fold it, and in the DNS the folded cores create kinetic energy.

The rings are listed as groups 0 and 1. GBD regenerates the particles on its lattice every step and gives each new particle the group that holds most of the strength at its node, so the colours of the renders follow how the rings exchange vorticity.

## Models and numerics

Both flows use the particle numerics of the coupled cases, GBD with the M4′ kernel ([diffusion and LES](../../../docs/theory/vpm.md#diffusion-and-les)). A run stops when the step no longer resolves the velocity gradient ($|\nabla u|\Delta t>1$), when the particles have lost their vortex lines (vorticity-divergence error above 0.5; with the solenoidal projection it stays below 0.01), or when the regenerated lattice needs more than the 1.8 million particles that `setup.py` declares.

`postprocessing/energy_transfer.py` splits the change of the energy spectrum of the particle field,

$$
\frac{\mathrm{d}E(k)}{\mathrm{d}t}=T(k)-D_\mathrm{mol}(k)-D_\mathrm{sgs}(k)-D_\mathrm{num}(k).
$$

- $T(k)$ is the resolved non-linear transfer, which integrates to zero.
- $D_\mathrm{mol}$ and $D_\mathrm{sgs}$ are the energy removed by the molecular viscosity and by the closure, through the solver's own operators.
- $D_\mathrm{num}$ is the remainder: what the regeneration on the lattice and the thresholding remove, or create where it is negative.

Each term is a shell density in $k$; its integral over $k$ is the total rate.

`postprocessing/summary.py` collects the numbers below in [summary.json](media/summary.json).

## Run

From this directory:

```bash
./allrun.sh
paraview --state=postprocessing/paraview_state.py
```

The particles run on a GPU (CUDA, Vulkan or Metal) with `compute_device="auto"`, which never falls back to the CPU; without a GPU the run stops with a message.

`./allrun.sh` stops if `solution/` or `samples/` already holds a run; delete it with `./allclean.sh --all`. It runs the four cases `<flow>_<closure>`, with flows `collision` and `leapfrog`. For one run, use `python setup.py collision_les_cusp`. `./allcontinue.sh` resumes the saved backups. Both end with `postprocessing/analyse.sh`, which computes the spectra (`samples/<case>/spectra.csv`), the energy budget per wavenumber (`energy_transfer.csv`) and the velocity-gradient invariants (`gradient_invariants.npz`) from the backups, collects the numbers below, and renders the particles. The ParaView state shows the four runs side by side, coloured by vorticity, beside their energy histories.

## Results

No run reaches a state limit. As the vorticity spreads, the lattice needs more nodes; every run ends when it needs more than 1.8 million particles.

| | DNS | LES, spectral cusp |
| --- | --- | --- |
| Collision, end $t\Gamma_0/R_0^2$ | 7.05 | 7.23 |
| Collision, $E/E_0$ at $t=7$ | 0.848 | 0.833 |
| Leapfrogging, end $t\Gamma_0/R_0^2$ | 16.64 | 16.86 |
| Leapfrogging, $E/E_0$ at $t=12$ | 0.927 | 0.925 |
| Leapfrogging, $E/E_0$ at $t=16.5$ | 0.792 | 0.788 |

The comparisons below are at $t=7$ and $t=16.5$, the last backups that both runs of a flow reach.

The spectral cusp follows the DNS: its energy stays within 1.5 percentage points of the DNS at $t=7$, 0.2 at $t=12$ and 0.4 at $t=16.5$.

The leapfrogging rings of the DNS and the cusp run break down after $t=13$: the loss rate jumps, and from $t=12$ to $t=16.5$ they lose 15 % of their energy.

### Where the closure removes energy

From `energy_transfer.csv`, each sink is written as an effective viscosity, $\nu_x(k)=D_x(k)/(2k^2E(k))$, and given here over $\nu$ at $t=6.5$ and $t=16$, the last budget times that both runs reach. The molecular operator gives 1 at small $k$ and less towards $\pi/h$, where its 7-point stencil underestimates $k^2$.

The spectral cusp removes energy where it was built to. Its effective viscosity is flat at $0.50\nu$ in the collision and $0.53\nu$ in the leapfrogging pair between $kR_0\approx3$ and 60, and at $kR_0=120$ it is 2.43 and 2.42 times this plateau; the shape of Chollet & Lesieur (1981) gives 2.46 there. At $t=7$ the cusp run holds 1.0 % less energy than the DNS at $kR_0=10$, where the rings hold their energy, and 2.2 times less at $kR_0=120$. At $t=16.5$ in the leapfrogging pair the figures are 0.3 % more and 1.8 times less. The closure follows the energy that reaches the cut-off: its sink grows from 0.05 to 0.51 times the molecular dissipation between $t=4$ and 6.5 in the collision, and from 0.04 to 0.54 times between $t=4$ and 16 in the leapfrogging pair.

### Where the energy goes

At the budget times the regeneration on the lattice removes most of the energy of the DNS: 75 % of the loss in the collision at $t=6.5$ and 94 % in the leapfrogging pair at $t=16$, the molecular viscosity the rest. Once the rings break down, the DNS at $h=R_0/40$ is under-resolved, and the lattice acts as its sub-grid sink. The cusp run is the same, with 69 % and 91 % on the lattice and 11 % and 3 % in its own sink. The energy of every run falls at every sample, so no run creates energy.

The joint PDFs of the velocity-gradient invariants show the same split. In the collision at $t=7$ the DNS and the cusp run gather along $R=0$ with $Q>0$, the signature of rotating cores, with a tail along the right branch of the zero-discriminant line. In the leapfrogging pair at $t=16.5$ both runs spread into the teardrop of developed turbulence.

In the renders the colliding rings stay smooth up to $t=6$. By $t=7$ the stretched ring of the DNS and the cusp run has broken into bulges. In the leapfrogging pair the DNS and the cusp run shed strands into the wake by $t=12$ and break down by $t=16.5$.

![Collision](media/collision_scenes.png)

![Leapfrogging](media/leapfrog_scenes.png)

`media/collision.gif` and `media/leapfrog.gif` show the two runs side by side.

## Limits

- At $h=R_0/40$ the DNS is under-resolved once the rings break down; the lattice then acts as its sub-grid sink.
- Every run ends when the regenerated lattice needs more than 1.8 million particles; following the breakdown further needs more.
- At $h=R_0/40$ keep the spectral cusp for these rings: it matches the DNS where the DNS is resolved and removes energy only near the cut-off.

## References

- Chollet and Lesieur (1981), the shape of the spectral eddy viscosity with the Kraichnan cusp used by `les_cusp`.
