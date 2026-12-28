# OpenONDA documentation

- `user_guide/`: how to install OpenONDA, set up, run, continue and inspect a case.
  - [Installation](user_guide/installation.md)
  - [Learning with the tutorials](user_guide/tutorials.md)
  - [Setting up an FVM case](user_guide/fvm_cases.md)
  - [Setting up a VPM case](user_guide/vpm_cases.md)
  - [Setting up a coupled case](user_guide/coupling.md), with the numbered placement rules
  - [Continue or extend a simulation](user_guide/continuation.md)
  - [Solution layout](user_guide/solution_layout.md)
  - [Visualization](user_guide/visualization.md)
- `theory/`: the equations, schemes and models.
  - [Finite-volume flow](theory/fvm.md)
  - [Vortex particles and lifting surfaces](theory/vpm.md)
  - [FVM–VPM coupling](theory/coupling.md)
  - [Terminology of the coupling](theory/terminology.md)
  - [references.bib](theory/references.bib): the literature of the models; code and docs cite it as Author (year).
- `manual/`: `python docs/manual/build_manual.py` builds `OpenONDA_manual.pdf` from these pages (needs pandoc and XeLaTeX).
