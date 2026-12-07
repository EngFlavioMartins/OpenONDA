# Interacting vortex rings: DNS against two LES closures

Two Gaussian vortex rings at $Re_\Gamma=2\times10^4$, each seeded with a large Widnall disturbance, either collide head-on or leapfrog. Both flows use the particle numerics of the coupled cases, grid-based diffusion (GBD) with the M4′ kernel. Each flow runs three times:

| Run | Closure |
| --- | --- |
| `dns` | Molecular viscosity only. |
| `les` | Equilibrium Smagorinsky in the GBD Laplacian, with the selective eddy viscosity it switches on, as in the coupled cases. |
| `les_cusp` | Spectral eddy viscosity with the Kraichnan cusp, applied to the GBD lattice in Fourier space ([LES](../../../docs/vpm.md#diffusion-and-les)). |

The particle spacing resolves the initial cores but not the secondary vortices that the instability creates, so the DNS is under-resolved once the rings break down. The case measures what each closure then does: where in wavenumber it removes energy, how much, and how far each run gets before the lattice fills.

## Physics and numerical model

The inputs are at the top of [setup.py](setup.py). Lengths are in units of $R_0=1$ m and $\Gamma_0=1$ m²/s, so $t\Gamma_0/R_0^2$ is the time in seconds.

| Quantity | Collision | Leapfrogging |
| --- | --- | --- |
| Rings | $+\Gamma_0$ at $x=-1.25R_0$, $-\Gamma_0$ at $x=+1.25R_0$ | $+\Gamma_0$ at $x=\mp0.5R_0$ |
| Gaussian core $a_0$ ($\omega\propto e^{-r^2/a_0^2}$) | $0.1R_0$ | $0.1R_0$ |
| $Re_\Gamma=\Gamma_0/\nu$ | $2\times10^4$ | $2\times10^4$ |
| Disturbance of each centreline | 48 modes, radial and axial, random phases: $0.005R_0$ up to $m=8$, $0.005R_0(8/m)^2$ above | same |
| Spacing $h$; core $\sigma/h$ | $R_0/40$; 1.05 | same |
| Step $\Delta t$; end | 0.0125 s; 15 s | 0.02 s; 20 s |
| Domain | $3\times6.5\times6.5\,R_0^3$ | $7\times4.5\times4.5\,R_0^3$, moving with the pair at $0.26\,\Gamma_0/R_0$ |

Above $m=8$ every mode bends the centreline as much as $m=8$ does. The radius of curvature stays above $1.7a_0$, and the largest displacement is $0.034R_0$, a third of the core. An equal amplitude up to $m=48$ would bend the centreline more tightly than the core and fold it, and in the DNS the folded cores create kinetic energy.

The rings are listed as groups 0 and 1. GBD regenerates the particles on its lattice every step and gives each new particle the group that holds most of the strength at its node, so the colours of the renders follow how the rings exchange vorticity.

A run stops when the step no longer resolves the velocity gradient ($|\nabla u|\Delta t>1$), when the particles have lost their vortex lines (vorticity-divergence error above 0.5; with the solenoidal projection it stays below 0.01), or when the regenerated lattice needs more than the 1.8 million particles that `setup.py` declares.

## Energy budget

`assets/energy_transfer.py` splits the change of the energy spectrum of the particle field,

$$
\frac{\mathrm{d}E(k)}{\mathrm{d}t}=T(k)-D_\mathrm{mol}(k)-D_\mathrm{sgs}(k)-D_\mathrm{sel}(k)-D_\mathrm{num}(k).
$$

- $T(k)$ is the resolved non-linear transfer, which integrates to zero.
- $D_\mathrm{mol}$ and $D_\mathrm{sgs}$ are the energy removed by the molecular viscosity and by the closure, through the solver's own operators.
- $D_\mathrm{sel}$ is the selective eddy viscosity of `les`. The backups do not store it, so it is reconstructed from the resolved field.
- $D_\mathrm{num}$ is the remainder: what the regeneration on the lattice and the thresholding remove, or create where it is negative.

Each term is a shell density in $k$; its integral over $k$ is the total rate.

`assets/summary.py` collects the numbers below in [summary.json](figures/auxiliary/summary.json).

## Run

Run commands from this directory.

```bash
./allrun.sh
./allplot.sh
```

The particles run on a GPU (CUDA, Vulkan or Metal) with `compute_device="auto"`, which never falls back to the CPU; without a GPU the run stops with a message.

`./allrun.sh` stops if `solution/` or `samples/` already holds a run; delete it with `./allclean.sh --all`. It runs the six cases `<flow>_<closure>`, with flows `collision` and `leapfrog`. For one run, use `python setup.py collision_les_cusp`. `./allcontinue.sh` resumes the saved backups. `./allplot.sh` computes the spectra, the energy budget per wavenumber and the velocity-gradient statistics from the backups, then draws the figures and renders the particles.

## Results

No run reaches a state limit. As the vorticity spreads, the lattice needs more nodes; five runs end when it needs more than 1.8 million particles. The leapfrogging pair with Smagorinsky reaches its end time with 1.42 million.

| | DNS | LES, Smagorinsky | LES, spectral cusp |
| --- | --- | --- | --- |
| Collision, end $t\Gamma_0/R_0^2$ | 7.05 | 8.19 | 7.23 |
| Collision, $E/E_0$ at $t=7$ | 0.848 | 0.707 | 0.833 |
| Leapfrogging, end $t\Gamma_0/R_0^2$ | 16.64 | 20 | 16.86 |
| Leapfrogging, $E/E_0$ at $t=12$ | 0.927 | 0.856 | 0.925 |
| Leapfrogging, $E/E_0$ at $t=16.5$ | 0.792 | 0.811 | 0.788 |

The figures compare the runs at $t=7$ and $t=16.5$, the last backups that all three runs of a flow reach.

![Histories](figures/histories.png)

Smagorinsky damps the rings from the start. By $t=7$ the collision has lost 29 % of its energy against 15 % in the DNS, and its enstrophy peaks at 2.5 times its initial value against 4.2 (panel c). By $t=12$ the leapfrogging pair has lost 14 % against 7 %. The spectral cusp follows the DNS: its energy stays within 1.5 percentage points of the DNS at $t=7$, 0.2 at $t=12$ and 0.4 at $t=16.5$.

The leapfrogging rings of the DNS and the cusp run break down after $t=13$: the loss rate jumps (panel f), and from $t=12$ to $t=16.5$ they lose 15 % of their energy. The Smagorinsky pair breaks down later, with its loss rate peaking near $t=18.5$, and at $t=16.5$ it holds more energy than the DNS. The damped runs need fewer particles, so they run longer.

### Where each closure removes energy

![Spectra](figures/spectra.png)

Panels (c, d) give each sink as an effective viscosity, $\nu_x(k)=D_x(k)/(2k^2E(k))$, over $\nu$, at $t=6.5$ and $t=16$, the last budget times that all runs reach. The molecular operator gives 1 at small $k$ and less towards $\pi/h$, where its 7-point stencil underestimates $k^2$.

The spectral cusp removes energy where it was built to. Its effective viscosity is flat at $0.50\nu$ in the collision and $0.53\nu$ in the leapfrogging pair between $kR_0\approx3$ and 60, and at $kR_0=120$ it is 2.43 and 2.42 times this plateau; the shape of Chollet & Lesieur (1981) gives 2.46 there. At $t=7$ the cusp run holds 1.0 % less energy than the DNS at $kR_0=10$, where the rings hold their energy, and 2.2 times less at $kR_0=120$. At $t=16.5$ in the leapfrogging pair the figures are 0.3 % more and 1.8 times less. The closure follows the energy that reaches the cut-off: at $t=7$ in the collision its sink is 3.5 times the molecular dissipation, and at $t=16.5$ in the leapfrogging pair 0.64 times.

Smagorinsky, with its selective viscosity, removes energy at every scale. Below $kR_0=30$ its effective viscosity is 5.3 to 236 times $\nu$ in the collision at $t=6.5$ and 2.3 to 5.6 times $\nu$ in the leapfrogging pair at $t=16$; at the cut-off it is 1.8 and 2.4 times $\nu$. At $t=7$ the collision holds 1.7 % less energy than the DNS at $kR_0=10$, 5.7 times less at $kR_0=30$ and 300 times less at $kR_0=120$. At $t=16.5$ the leapfrogging pair holds 29 % less at $kR_0=10$ and 35 times less at $kR_0=120$.

### Where the energy goes

At the budget times the regeneration on the lattice removes most of the energy of the DNS: 75 % of the loss in the collision at $t=6.5$ and 94 % in the leapfrogging pair at $t=16$, the molecular viscosity the rest. Once the rings break down, the DNS at $h=R_0/40$ is under-resolved, and the lattice acts as its sub-grid sink. The cusp run is the same, with 69 % and 91 % on the lattice and 11 % and 3 % in its own sink. In the Smagorinsky runs the closure and the selective viscosity remove 70 % of the loss in the collision and 44 % in the leapfrogging pair, and the lattice 20 % and 44 %. The energy of every run falls at every sample, so no run creates energy.

The joint PDFs of the velocity-gradient invariants show the same split. In the collision at $t=7$ the DNS and the cusp run gather along $R=0$ with $Q>0$, the signature of rotating cores, with a tail along the right branch of the zero-discriminant line; the Smagorinsky run stays in a narrow band at $R\approx0$. In the leapfrogging pair at $t=16.5$ all three runs spread into the teardrop of developed turbulence.

![Velocity-gradient invariants](figures/gradient_invariants.png)

In the renders the colliding rings stay smooth up to $t=6$. By $t=7$ the stretched ring of the DNS and the cusp run has broken into bulges, while the Smagorinsky ring is still smooth. In the leapfrogging pair the DNS and the cusp run shed strands into the wake by $t=12$ and break down by $t=16.5$; the Smagorinsky pair is still two coherent rings then.

![Collision](figures/collision_scenes.png)

![Leapfrogging](figures/leapfrog_scenes.png)

`assets/collision.gif` and `assets/leapfrog.gif` show the three runs side by side.

### Recommendation

At $h=R_0/40$ keep the spectral cusp for these rings: it matches the DNS where the DNS is resolved and removes energy only near the cut-off. Do not read the longer Smagorinsky runs as a better LES; they come from damping the rings at every scale. Once the rings break down, the lattice removes most of the energy in every run. Following the breakdown further needs more particles than the 1.8 million declared here.
