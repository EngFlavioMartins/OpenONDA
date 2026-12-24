"""Run independent random walks of one initial vortex pair; they differ in their seed only."""

import argparse

from setup import PHYSICS_CIRCULATIONS, SAMPLE_INTERVAL_STEPS, case_label, run_case

REALIZATIONS = {"dipole": 28, "merging": 14}
FIRST_RANDOM_SEED = 42000


def run_ensemble(case: str, realizations: int, first_random_seed: int) -> None:
    """Run the realizations one after the other, with a backup at every field output."""
    for index in range(realizations):
        seed = first_random_seed + index
        print(f"[RWM] {case}: realization {index + 1} of {realizations}, seed {seed}", flush=True)
        run_case(
            case,
            "rwm",
            name=f"{case}_{case_label('rwm')}_{index:03d}",
            random_seed=seed,
            surfaces=False,
            backup_steps=SAMPLE_INTERVAL_STEPS[case],
        )


def main() -> None:
    """Read the command line and run the ensemble."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=tuple(PHYSICS_CIRCULATIONS))
    parser.add_argument(
        "--number-of-realizations", type=int, help="default: 28 for the dipole, 14 for the merger"
    )
    parser.add_argument("--first-random-seed", type=int, default=FIRST_RANDOM_SEED)
    args = parser.parse_args()
    run_ensemble(
        args.case, args.number_of_realizations or REALIZATIONS[args.case], args.first_random_seed
    )


if __name__ == "__main__":
    main()
