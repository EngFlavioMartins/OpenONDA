"""
Physical and numerical constants shared by the VPM solver.
"""

# Default hard particle capacity
MAX_N_PARTICLES = 500000

# DVH truncation-error parameter beta ~ 0.077 (Durante et al. 2024, Eq. 14-15).
# Controls the Gaussian width of the heat-kernel scatter: 4nu*dt_d = beta*R_d^2.
DVH_BETA = 0.077

# Default cutoff radius factor for particle interactions
DEFAULT_CUTOFF_RADIUS_FACTOR = 100
