# Inspect and compare the flow

Each tutorial opens its results in ParaView with a ready-made state:

```bash
paraview --state=assets/paraview_state.py
```

The state loads the fields of `solution/` and, where the loads matter, plots the force history of `samples/` in charts beside them: each curve is drawn whole in grey and in colour up to the time shown. A case with several runs opens the most recent one; set `RUN` at the top of the state, or the environment variable `OPENONDA_RUN`, to pick another. `pvpython assets/paraview_state.py --last --screenshot view.png` writes the last state as an image. Without a display, run it with EGL (`VTK_DEFAULT_OPENGL_WINDOW=vtkEGLRenderWindow`); ParaView's software renderer (OSMesa) can crash while saving a layout that holds charts. The layout is shared by all tutorials in `tutorials/paraview_case.py`. It reads the files relative to the case, so it works from any directory and on any machine. The thesis and papers draw their own figures from the sampled data. Perceptually uniform colour maps for ParaView are in `docs/assets/scientific_colour_maps/`.

## Reading the fields

| Quantity | Interpretation |
| --- | --- |
| Velocity $\mathbf{u}$, m/s | Flow direction, wake deficit, near-wall profiles |
| Kinematic pressure $q=p/\rho$, m²/s² | Multiply by $\rho$ for pressure in Pa |
| Vorticity $\boldsymbol{\omega}$, 1/s | Local rotation; signed components show its sense |
| Particle strength $\boldsymbol{\Gamma}$, m³/s | Vorticity integrated over a particle volume, not a pointwise value |
| $C_D$, $C_L$ | Force divided by $\tfrac12\rho U^2A$ with the case's reference area $A$ |

When comparing runs, keep the colour limits, physical times, normalization and averaging windows the same. Use a sequential colour map for magnitudes and a diverging map centred on zero for signed fields. A smooth-looking wake does not prove accuracy: compare forces, profiles or vortex trajectories while refining the resolution and time step.

Your own plots can share the tutorial style: call `openonda.plotting.set_thesis_style()` before the figure and `export_figure()` to save it, as the tutorial scripts do.

## Presentation videos

`docs/assets/presentation/` holds full-HD (1920 × 1080) H.264 versions of the tutorial animations for slides. They show the scenes of the README GIFs, framed for 16:9, with text sized for a 1080p slide. The vorticity is drawn as unlit discs with a soft edge, blended from the farthest to the nearest: transparent below a cut, opaque from a second value and linear in between, so that weak vorticity does not veil the vortex tubes (`openonda.plotting.vorticity_discs`).

Each case's animation script writes its video with the `presentation` argument, from the case folder:

```bash
python -m assets.render_cube_flow_animation presentation
```

The script keeps one PNG per saved state in `solution/presentation_frames/` and shows one saved state per video frame, without interpolation. A run with at least 600 saved states plays at 60 frames per second; one with fewer plays at 10 per second. The last state is held for one second. [RIFE](https://github.com/nihui/rife-ncnn-vulkan) (`rife-ncnn-vulkan`, MIT licence) can interpolate between sparse states on request (`write_presentation_video(..., interpolate=True)` in `openonda/plotting.py`); it was tried on these wakes in November 2026 and dropped.

| Video | Case | Script |
| --- | --- | --- |
| `cylinder_shedding.mp4` | [Coupled cylinder](../tutorials/coupled_fvm_vpm/01_cylinder_shedding_flow/README.md) | `assets/render_cylinder_animation.py` |
| `cube_flow.mp4` | [Coupled cube](../tutorials/coupled_fvm_vpm/02_cube_flow/README.md) | `assets/render_cube_flow_animation.py` |
| `cube_flow_panorama.mp4` | [Coupled cube](../tutorials/coupled_fvm_vpm/02_cube_flow/README.md), the camera moving out from a section of the mid-plane | `assets/render_cube_flow_panorama.py` |
| `wing_flow.mp4` | [Coupled NACA 4412 wing](../tutorials/coupled_fvm_vpm/03_naca4412_flow/README.md) | `assets/render_wing_flow_animation.py` |
| `wing_flow_story.mp4` | [Coupled NACA 4412 wing](../tutorials/coupled_fvm_vpm/03_naca4412_flow/README.md): the starting vortex close up, the FVM velocity near the body, then the vortices shed from the trailing edge and the force fluctuations they cause (developed flow to $t=96$ s) | `assets/render_wing_flow_story.py` |
| `flat_plate_wake.mp4` | [Flat plate](../tutorials/vpm/02_flat_plate/README.md) | `assets/render_flat_plate_animation.py` |
| `heaving_wings.mp4` | [Two heaving wings](../tutorials/vpm/03_heaving_wings/README.md) | `assets/render_heaving_wings_animation.py` |
| `rotor_flow.mp4` | [Wind turbine](../tutorials/vpm/04_rotor_flow/README.md) | `assets/render_rotor_wake_animation.py` |
| `quadcopter_flow.mp4` | [Quadcopter in climb](../tutorials/vpm/05_quadcopter/README.md) | `assets/render_quadcopter_animation.py` |

The coupled cases write their FVM and particle fields once per coupling interval ceiling (`FIELD_INTERVAL` in `setup.py`): the cube 980 states, 16 s at 60 frames per second, and the wing 601 states, 10 s. The two cube videos come from a rerun of the cube from its $t=98$ s backup to $t=207.7$ s with the fields saved every 0.1 s (1,097 states, 19 s at 60 frames per second).

Such a render run has its own folder in the case's `solution/`: `render_t98_208/` for the cube, `render_t0_6/` and `render_t48_96/` for the wing (its start-up and its developed flow). The folder holds the run's `setup.py`, `solution/` and `samples/`. The fields take 50 to 150 GB per run, so `samples/vorticity_points.pvd` keeps what the videos draw: the FVM cell centres and the particles outside the FVM box whose $|\omega|$ lies above the disc cut, one lzma-compressed `.vtp` file per state, about 5 % of the fields (`openonda.plotting.write_vorticity_points`). The scripts read it when it is there and give the same frames as from the fields, and ParaView opens it. Only `setup.py`, `samples/` and the videos in `docs/assets/presentation/` are needed to remake a video; the fields and the frames stay off the synced data. A render run's `solution/` is a link to the drive that holds its fields, and the frames go there too (`solution/presentation_frames/`, `solution/panorama_frames/`, `solution/story_frames/`). On a machine without that drive the link leads nowhere: give the scripts `--frames` and a folder outside the synced data. From the case folder:

```bash
python -m assets.render_cube_flow_animation presentation --run solution/render_t98_208
python -m assets.render_cube_flow_panorama --run solution/render_t98_208
python -m assets.render_wing_flow_story
```

A frame takes 1 to 2 s on a GPU. Without one, Mesa's software renderer works (`LIBGL_ALWAYS_SOFTWARE=1`, and `__GLX_VENDOR_LIBRARY_NAME=mesa` beside an NVIDIA driver) at about 25 s per 960 × 540 frame.
