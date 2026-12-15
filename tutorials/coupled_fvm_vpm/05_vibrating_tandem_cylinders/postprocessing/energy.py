"""Phase of the lift and energy balance of a cylinder on a spring, with D = U = rho = 1.

Multiplying the equation of motion by the velocity gives, over a cycle, the work of the lift as the
change of the stored energy plus the loss in the damper. Both sides are in units of rho U^2 D^2 L / 2
per metre of span, so the work is the integral of C_L over the displacement in diameters.
"""

import numpy as np


def lift_phase(time, displacement, lift, frequency):
    """Return the angle in degrees by which the lift leads the displacement at ``frequency`` [Hz]."""
    basis = np.column_stack(
        (
            np.cos(2.0 * np.pi * frequency * time),
            np.sin(2.0 * np.pi * frequency * time),
            np.ones_like(time),
        )
    )
    fits = [np.linalg.lstsq(basis, signal, rcond=None)[0] for signal in (displacement, lift)]
    angles = [np.arctan2(-fit[1], fit[0]) for fit in fits]
    return float(np.degrees((angles[1] - angles[0] + np.pi) % (2.0 * np.pi) - np.pi))


def cycle_energy(motion, forces, edges, natural_period, mass_ratio, damping_ratio):
    """Return the work of the lift and the energy residual of every cycle between ``edges``.

    The residual is the work minus the damper loss minus the change of stored energy, all relative
    to the largest stored energy of the cycle. A structure integrated with the sampled force keeps
    it near zero.
    """
    time = motion["time"]
    displacement, velocity = motion["displacement_y"], motion["velocity_y"]
    lift = np.interp(time, forces["time"], forces["lift_coefficient"])
    mass = mass_ratio * np.pi / 2.0  # 2 m / (rho D^2 L)
    omega = 2.0 * np.pi / natural_period
    stored = 0.5 * mass * (velocity**2 + (omega * displacement) ** 2)
    power = lift * velocity
    loss = 2.0 * damping_ratio * mass * omega * velocity**2

    result = []
    for start, end in zip(edges[:-1], edges[1:], strict=True):
        inside = (time > start) & (time < end)
        nodes = np.concatenate(([start], time[inside], [end]))

        def at_nodes(signal, nodes=nodes):
            return np.interp(nodes, time, signal)

        scale = at_nodes(stored).max()
        work = np.trapezoid(at_nodes(power), nodes)
        change = np.diff(at_nodes(stored)[[0, -1]])[0]
        residual = work - np.trapezoid(at_nodes(loss), nodes) - change
        result.append((work / scale, residual / scale))
    return np.array(result)
