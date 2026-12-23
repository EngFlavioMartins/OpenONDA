"""Constants shared by the modules of the VPM solver."""

# Default particle capacity.
MAX_N_PARTICLES = 500000

# Ratio beta = 4 nu dt / R^2 of a diffusion step of DVH with the support radius R; it sets the
# width of the heat kernel (Durante et al. 2024).
DVH_BETA = 0.077

# Distance in core radii beyond which the vorticity of a particle is taken as zero.
DEFAULT_CUTOFF_RADIUS_FACTOR = 100
