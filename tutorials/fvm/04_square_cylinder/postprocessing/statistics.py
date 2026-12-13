#!/usr/bin/env python3
"""Mean drag, rms lift and Strouhal number of the square cylinder over the last third of the run,
against the published ranges of Okajima (1982), Sohankar et al. (1998) and Sen et al. (2011).

Run from the case directory: python -m postprocessing.statistics [--Re 100]
"""

import numpy as np

from postprocessing._common import REFERENCES, SOLUTION_DIR, build_arg_parser, load_forces_csv, strouhal_from_lift


def band(name, value, reference, digits):
    if name not in reference:
        return ""
    low, high = reference[name]
    verdict = "inside" if low <= value <= high else "outside"
    return f"  (published {low:.{digits}f}-{high:.{digits}f}: {verdict})"


def main():
    args = build_arg_parser().parse_args()
    reference = REFERENCES.get(args.Re, {})
    forces = load_forces_csv(SOLUTION_DIR)["cube"]
    time, drag, lift = forces["time"], forces["drag_coefficient"], forces["lift_coefficient"]
    late = slice(2 * len(time) // 3, None)
    drag_mean = float(np.mean(drag[late]))
    lift_rms = float(np.std(lift[late]))
    strouhal = strouhal_from_lift(time, lift)  # f D / U with D = U = 1
    print(f"mean drag coefficient  {drag_mean:.4f}{band('drag_coefficient', drag_mean, reference, 2)}")
    print(f"rms lift coefficient   {lift_rms:.4f}")
    if strouhal is None:
        print("Strouhal number        waits for more shedding cycles")
    else:
        print(f"Strouhal number        {strouhal:.4f}{band('strouhal_number', strouhal, reference, 3)}")


if __name__ == "__main__":
    main()
