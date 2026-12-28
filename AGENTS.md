# Instructions for coding agents

Read `CONTRIBUTING.md` before changing code, tutorials or docs.

## Writing comments

Do not write history, dates, machines, people, run names, case numbers, paper or
thesis references, or commit hashes into code, comments, docstrings, tutorials or
docs. A comment says what a value is, its unit and its physical reason, in the
present tense, in at most three lines. Why the code changed and what failed before
goes in the commit message; what a user will notice goes in `CHANGELOG.md`. Run
studies, run reports, plans and paper figures do not belong in this repository.

Run `python scripts/check_style.py` before committing; it must pass.
