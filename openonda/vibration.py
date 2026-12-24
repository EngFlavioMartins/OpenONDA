"""Response of a body on a spring across the stream: amplitude, lift phase and energy balance.

The length is the diameter D of the body, the speed that of the stream U and the density that of
the fluid. Multiplying the equation of motion by the velocity gives, over a cycle, the work of the
lift as the change of the stored energy plus the loss in the damper.
"""

from __future__ import annotations

import numpy as np


def cycle_amplitudes(time: np.ndarray, displacement: np.ndarray, edges: np.ndarray) -> np.ndarray:
    """Return half the peak-to-peak displacement of every cycle.

    Parameters
    ----------
    time, displacement : numpy.ndarray
        Record of the motion.
    edges : numpy.ndarray
        Times at which the cycles start and the last one ends, such as those of
        :func:`openonda.signals.upward_crossings`.
    """
    return np.array(
        [
            0.5 * np.ptp(displacement[(time >= start) & (time <= end)])
            for start, end in zip(edges[:-1], edges[1:], strict=True)
        ]
    )


def lift_phase(
    time: np.ndarray, displacement: np.ndarray, lift: np.ndarray, frequency: float
) -> float:
    """Return the angle in degrees by which the lift leads the displacement.

    A sine and a cosine of the given frequency are fitted to both signals. Without damping, a
    periodic motion needs a lift in phase or in antiphase with the displacement.

    Parameters
    ----------
    time, displacement, lift : numpy.ndarray
        The two signals at the same times.
    frequency : float
        Frequency of the motion, the inverse of the unit of ``time``.
    """
    angle = 2.0 * np.pi * frequency * time
    basis = np.column_stack((np.cos(angle), np.sin(angle), np.ones_like(time)))
    fits = [np.linalg.lstsq(basis, signal, rcond=None)[0] for signal in (displacement, lift)]
    first, second = (np.arctan2(-sine, cosine) for cosine, sine, _ in fits)
    return float(np.degrees((second - first + np.pi) % (2.0 * np.pi) - np.pi))


def cycle_energy(
    motion: np.ndarray,
    forces: np.ndarray,
    edges: np.ndarray,
    *,
    natural_period: float,
    mass_ratio: float,
    damping_ratio: float = 0.0,
) -> np.ndarray:
    """Return the work of the lift and the energy residual of every cycle.

    The residual is the work less the loss in the damper and the change of the stored energy.
    A structure that was integrated with the sampled force keeps it near zero.

    Parameters
    ----------
    motion : numpy.ndarray
        History with the columns ``time``, ``displacement_y`` and ``velocity_y``.
    forces : numpy.ndarray
        History with the columns ``time`` and ``lift_coefficient``.
    edges : numpy.ndarray
        Times at which the cycles start and the last one ends.
    natural_period : float
        Period of the body on its spring in vacuum, ``D / U`` times the reduced velocity.
    mass_ratio : float
        Mass of the body over that of the fluid it displaces.
    damping_ratio : float, default=0.0
        Damping over the critical damping.

    Returns
    -------
    numpy.ndarray, shape (n_cycles, 2)
        Work and residual over the largest stored energy of the cycle.
    """
    time = motion["time"]
    displacement, velocity = motion["displacement_y"], motion["velocity_y"]
    lift = np.interp(time, forces["time"], forces["lift_coefficient"])
    mass = mass_ratio * np.pi / 2.0  # 2 m / (rho D^2) per unit span
    omega = 2.0 * np.pi / natural_period
    stored = 0.5 * mass * (velocity**2 + (omega * displacement) ** 2)
    power = lift * velocity
    loss = 2.0 * damping_ratio * mass * omega * velocity**2

    result = []
    for start, end in zip(edges[:-1], edges[1:], strict=True):
        nodes = np.concatenate(([start], time[(time > start) & (time < end)], [end]))
        energy = np.interp(nodes, time, stored)
        work = np.trapezoid(np.interp(nodes, time, power), nodes)
        lost = np.trapezoid(np.interp(nodes, time, loss), nodes)
        residual = work - lost - (energy[-1] - energy[0])
        result.append((work / energy.max(), residual / energy.max()))
    return np.array(result)


__all__ = ["cycle_amplitudes", "cycle_energy", "lift_phase"]
