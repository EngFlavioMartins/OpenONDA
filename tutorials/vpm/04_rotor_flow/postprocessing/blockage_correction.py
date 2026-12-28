#!/usr/bin/env python3
"""Free-stream power and thrust coefficients that belong to the wind-tunnel measurement.

    python -m postprocessing.blockage_correction    prints the three estimates

Bartl et al. (2018) measured in a closed tunnel of which the rotor fills 12.8 %, and give the
coefficients without a correction. The simulated rotor is in free stream. A correction gives the
free-stream speed U_F at which the rotor of the tunnel speed U_T would have the same thrust; then
C_P falls by (U_T / U_F)^3 and C_T by (U_T / U_F)^2. The estimates bound the reference:

- Glauert (1935): the propeller result with the thrust reversed. It corrects too much as C_T
  approaches 1.
- Barnsley and Wellicome (1990), as given by Bahaj et al. (2007): an actuator disc in a closed
  channel.
- Sarlak et al. (2016): actuator-line LES of this rotor between symmetry walls. Their C_T at the
  larger blockage is 0.05 below the measurement and their C_P 0.07 above it, so only the ratio
  between the two blockages is used.
"""

from __future__ import annotations

import math

from scipy.optimize import fsolve

ROTOR_AREA = math.pi * 0.447**2  # m^2
TUNNEL_AREA = 2.71 * 1.81  # m^2
BLOCKAGE = ROTOR_AREA / TUNNEL_AREA  # 0.128
MEASURED_POWER, MEASURED_THRUST = 0.468, 0.893  # C_P and C_T at a tip-speed ratio of 6
# Blockage, C_P and C_T of Sarlak et al. (2016) at that ratio, digitised to +-0.01
SARLAK_2016 = ((0.02, 0.50, 0.80), (0.2, 0.54, 0.83))


def glauert(thrust_coefficient: float, blockage: float) -> float:
    """Return U_F / U_T of Glauert's correction."""
    return 1.0 + blockage * thrust_coefficient / (4.0 * math.sqrt(1.0 - thrust_coefficient))


def channel_disc(thrust_coefficient: float, blockage: float) -> tuple[float, float, float]:
    """Return the speeds at the disc, in its wake and beside it over U_T, in a closed channel."""

    def residual(speeds: tuple[float, float, float]) -> list[float]:
        disc, wake, bypass = speeds
        wake_area = blockage * disc / wake  # over that of the channel
        continuity = blockage * disc + (1.0 - wake_area) * bypass - 1.0
        thrust = bypass**2 - wake**2 - thrust_coefficient
        pressure_force = 0.5 * (bypass**2 - 1.0) - 0.5 * blockage * thrust_coefficient
        momentum = blockage * disc * wake + (1.0 - wake_area) * bypass**2 - 1.0
        return [continuity, thrust, pressure_force - momentum]

    speeds, _, status, message = fsolve(residual, [0.6, 0.3, 1.1], full_output=True)
    if status != 1:
        raise RuntimeError(f"the actuator disc in the channel did not converge: {message}")
    disc, wake, bypass = (float(speed) for speed in speeds)
    return disc, wake, bypass


def barnsley_wellicome(thrust_coefficient: float, blockage: float) -> float:
    """Return U_F / U_T: the free-stream disc has the thrust and disc speed of the channel."""
    disc = channel_disc(thrust_coefficient, blockage)[0]
    return disc + thrust_coefficient / (4.0 * disc)


def sarlak_ratios(blockage: float) -> tuple[float, float]:
    """Return C_P and C_T in free stream over those at a blockage.

    The values are linear in the blockage between the two of the reference; the smaller one stands
    for the free stream.
    """
    (low, power_low, thrust_low), (high, power_high, thrust_high) = SARLAK_2016
    weight = (blockage - low) / (high - low)
    power = power_low + weight * (power_high - power_low)
    thrust = thrust_low + weight * (thrust_high - thrust_low)
    return power_low / power, thrust_low / thrust


def free_stream_estimates(
    power_coefficient: float = MEASURED_POWER,
    thrust_coefficient: float = MEASURED_THRUST,
    blockage: float = BLOCKAGE,
) -> dict[str, tuple[float, float]]:
    """Return C_P and C_T in free stream by the name of the estimate."""
    estimates = {}
    for name, correction in (("Glauert", glauert), ("Barnsley-Wellicome", barnsley_wellicome)):
        speed_ratio = correction(thrust_coefficient, blockage)
        estimates[name] = (
            power_coefficient / speed_ratio**3,
            thrust_coefficient / speed_ratio**2,
        )
    power_ratio, thrust_ratio = sarlak_ratios(blockage)
    estimates["Sarlak et al. (2016)"] = (
        power_coefficient * power_ratio,
        thrust_coefficient * thrust_ratio,
    )
    return estimates


if __name__ == "__main__":
    print(f"blockage {BLOCKAGE:.4f}")
    for name, (power, thrust) in free_stream_estimates().items():
        print(f"{name}: C_P {power:.3f}, C_T {thrust:.3f}")
