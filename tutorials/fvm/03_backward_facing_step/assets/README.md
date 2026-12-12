# Step-flow diagnostics

The [case guide](../README.md) defines the expansion geometry, inlet profile, mesh controls and run commands. See [FVM boundary conditions](../../../../docs/fvm.md#boundary-conditions) for the parabolic inlet and no-slip walls.

`mesh_step.py` builds the body-fitted grid. `reattachment.py` estimates the downstream sign change in near-wall velocity and writes its history.
