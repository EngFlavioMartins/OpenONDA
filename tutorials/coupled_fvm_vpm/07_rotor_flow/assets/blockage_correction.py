"""Closed-tunnel blockage corrections of the measured rotor coefficients to free stream.

The measurements of Bartl et al. (2018) were taken in the closed NTNU tunnel, 2.71 m x 1.81 m, where
the rotor fills B = 12.8 % of the section; they are not corrected. The coupled run is in free stream.
Two corrections give the equivalent free-stream speed U_F of the tunnel speed U_T and bound the
reference:

- Glauert (1935): U_F / U_T = 1 + B C_T / (4 sqrt(1 - C_T)), from the propeller result with the
  thrust reversed. It over-corrects as C_T approaches 1.
- Barnsley and Wellicome (1990) in the form of Bahaj, Molland, Chaplin and Batten (2007, Renew.
  Energy 32, 407-426): an actuator disc in a closed channel. Continuity, the thrust on the disc and
  the axial momentum of the channel fix the disc, wake and bypass speeds u1, u3, u4 (over U_T); the
  free-stream disc with the same thrust and disc speed has U_F / U_T = u1 + C_T / (4 u1).

Both give C_P,F = C_P,T (U_T/U_F)^3 and C_T,F = C_T,T (U_T/U_F)^2.

``python -m assets.blockage_correction`` prints both for the published operating point.
"""
import math

from scipy.optimize import fsolve

TUNNEL_AREA = 2.71 * 1.81  # m^2, as Bartl et al. (2018) give it
ROTOR_AREA = math.pi * 0.447**2  # m^2


def glauert(thrust_coefficient, blockage):
    """U_F / U_T of Glauert's correction."""
    return 1.0 + blockage * thrust_coefficient / (4.0 * math.sqrt(1.0 - thrust_coefficient))


def barnsley_wellicome(thrust_coefficient, blockage):
    """U_F / U_T of the closed-channel actuator disc, and the speeds (u1, u3, u4) over U_T."""
    def residual(speeds):
        u1, u3, u4 = speeds
        core = blockage * u1 / u3  # wake area over the tunnel section
        return [
            blockage * u1 + (1.0 - core) * u4 - 1.0,  # continuity
            u4**2 - u3**2 - thrust_coefficient,  # thrust on the disc
            (u4**2 - 1.0) / 2.0 - blockage * thrust_coefficient / 2.0
            - (blockage * u1 * u3 + (1.0 - core) * u4**2 - 1.0),  # axial momentum of the channel
        ]
    speeds, _, converged, message = fsolve(residual, [0.6, 0.3, 1.1], full_output=True)
    if converged != 1:
        raise RuntimeError(f"Barnsley-Wellicome correction did not converge: {message}")
    u1 = speeds[0]
    return u1 + thrust_coefficient / (4.0 * u1), tuple(float(s) for s in speeds)


def corrected(power_coefficient, thrust_coefficient, blockage=ROTOR_AREA / TUNNEL_AREA):
    """Free-stream C_P and C_T for each correction: {name: (C_P, C_T, U_F/U_T)}."""
    ratios = {
        "Glauert": glauert(thrust_coefficient, blockage),
        "Barnsley-Wellicome": barnsley_wellicome(thrust_coefficient, blockage)[0],
    }
    return {
        name: (power_coefficient / ratio**3, thrust_coefficient / ratio**2, ratio)
        for name, ratio in ratios.items()
    }


if __name__ == "__main__":
    blockage = ROTOR_AREA / TUNNEL_AREA
    print(f"blockage {blockage:.4f}")
    for name, (cp, ct, ratio) in corrected(0.468, 0.893).items():
        print(f"{name}: U_F/U_T {ratio:.4f}, C_P {cp:.3f}, C_T {ct:.3f}")
    print("bypass speed of the channel disc u4/U_T: "
          f"{barnsley_wellicome(0.893, blockage)[1][2]:.3f}")
