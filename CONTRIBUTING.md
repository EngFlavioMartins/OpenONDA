# Contributing to OpenONDA

This guide says where each kind of text belongs and how code, comments and
docstrings are written. `scripts/check_style.py` counts the patterns this guide
forbids and runs on every push and pull request.

## Where text belongs

| The text says ... | It belongs in |
|---|---|
| What a quantity is, its unit, its physical reason | a short comment or docstring next to it |
| An equation, a model, a scheme, a reference | `docs/theory/`, cited as Author (year) from `docs/theory/references.bib` |
| Why the code changed, what broke before | the commit message; `CHANGELOG.md` if a user would notice |
| A failed run, a test result, a timing | an issue, a run log outside the repository, or a test that asserts it |
| A research decision, run status, machine, path | a separate research repository, not this one |
| A limit a user must respect (for example box size against wake length) | the case README under "Limits"; a rule shared by cases is numbered in `docs/user_guide/coupling.md` with its physical reason |
| A workaround for a library bug | one comment line with the issue link |

## Comments

- Say what the code does not say: the physical meaning, the unit, the reason for a value.
- Present tense. No dates, machines, people, run names, case numbers or commit hashes.
- No narration of past behaviour ("previously", "no longer", "before the fix").
- A comment longer than three lines is documentation: move it to the README or `docs/`.
- Units in one form, after the value, with the meaning first:
  `FREESTREAM_VELOCITY = 1.0  # m/s`.
- ASCII only in code and comments. Mathematical symbols are fine in Markdown and in
  docstrings rendered as LaTeX.
- No banner lines (`# ------`).

## Docstrings

- Public API only, NumPy style. The summary line starts with a verb and says what the
  function does; the body adds what the signature does not: units, shapes, assumptions,
  the reference.
- Private helpers get a one-line docstring, or none when the name says it.
- Never `name : object`. Give the type or leave the parameter out of the list.

## Code

- Validate input once, where it enters (configuration, file reading). Trust it inside the
  solver.
- No `getattr` with a default on the object's own attributes; set them in `__init__`.
- Catch specific exceptions. `except Exception` belongs only at process boundaries
  (MPI abort, command line).
  `except BaseException:` that releases a resource (a GPU field, a file, an MPI
  request) and then re-raises is fine.
- `getattr(obj, name, default)` is for optional parts of a protocol (a sampler
  without `schedule`); an object's own attributes are set in `__init__` and read
  directly.
- Tuning parameters are documented arguments with defaults, not private module constants.
- Functions over about 80 lines are split at their natural steps.

## Tutorials

Each case has `README.md`, `setup.py`, `allrun.sh` and `allclean.sh`. `setup.py`
lists its parameters in named sections (physical parameters, geometry, mesh,
boundary and initial conditions, models, numerics, output), one short comment per
value. Machine-specific settings (CPU binding, memory limits, core counts) do not
belong in a case.

## History

Commit messages say why. `CHANGELOG.md` says what a user will notice. Comments say
neither.

## Checks

```bash
python scripts/check_style.py          # fails when a count rises above its limit
python scripts/check_style.py --show dates
python scripts/check_style.py --update # after a clean-up, lower the stored limits
```

A line that matches a pattern but is correct (the installer's default path, a GPU
model in a benchmark table) goes in `scripts/style_allow.txt`.

## Tests

```bash
pip install -e ".[dev]"
pytest tests/unit tests/verification   # CPU, about two minutes
```

`tests/unit/` checks single functions. `tests/verification/` checks the solvers against
exact solutions: the second-order spatial accuracy of the FVM on the Taylor-Green
vortex, the swirl of a Lamb-Oseen vortex induced by particles, the FMM against direct
summation, and one step and a restart of each solver. A new model or scheme comes with a
test that fails without it.
