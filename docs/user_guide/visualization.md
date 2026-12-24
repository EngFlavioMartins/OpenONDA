# Inspect and compare the flow

Each tutorial opens its results in ParaView with a ready-made state:

```bash
paraview --state=postprocessing/paraview_state.py
```

The state loads the fields of `solution/` and, where the loads matter, plots the force history of `samples/` in charts beside them: each curve is drawn whole in grey and in colour up to the time shown. A case with several runs opens the most recent one; set `RUN` at the top of the state, or the environment variable `OPENONDA_RUN`, to pick another. `pvpython postprocessing/paraview_state.py --last --screenshot view.png` writes the last state as an image. Without a display, run it with EGL (`VTK_DEFAULT_OPENGL_WINDOW=vtkEGLRenderWindow`); ParaView's software renderer (OSMesa) can crash while saving a layout that holds charts. The layout is shared by all tutorials in `tutorials/paraview_case.py`. It reads the files relative to the case, so it works from any directory and on any machine. Perceptually uniform colour maps for ParaView are in `docs/assets/scientific_colour_maps/`.

## Reading the fields

| Quantity | Interpretation |
| --- | --- |
| Velocity $\mathbf{u}$, m/s | Flow direction, wake deficit, near-wall profiles |
| Kinematic pressure $q=p/\rho$, m²/s² | Multiply by $\rho$ for pressure in Pa |
| Vorticity $\boldsymbol{\omega}$, 1/s | Local rotation; signed components show its sense |
| Particle strength $\boldsymbol{\Gamma}$, m³/s | Vorticity integrated over a particle volume, not a pointwise value |
| $C_D$, $C_L$ | Force divided by $\tfrac12\rho U^2A$ with the case's reference area $A$ |

When comparing runs, keep the colour limits, physical times, normalization and averaging windows the same. Use a sequential colour map for magnitudes and a diverging map centred on zero for signed fields. A smooth-looking wake does not prove accuracy: compare forces, profiles or vortex trajectories while refining the resolution and time step.

Your own plots can share the tutorial style: call `openonda.plotting.set_publication_style()` before the figure and `export_figure()` to save it, as the tutorial scripts do.

## Presentation videos

`docs/assets/presentation/` holds full-HD (1920 × 1080) H.264 versions of the tutorial animations for slides. They show the scenes of the README GIFs, framed for 16:9, with text sized for a 1080p slide. The vorticity is drawn as unlit discs with a soft edge, blended from the farthest to the nearest: transparent below a cut, opaque from a second value and linear in between, so that weak vorticity does not veil the vortex tubes (`openonda.video.vorticity_discs`).

Each case's animation script writes its GIF without an argument and its video with the argument `presentation`, from the case folder; `--output` names another file. The scripts of the particle cases share `openonda/gallery.py`, which draws the particles, the vorticity scale and the curves; the script of a case adds its camera and bodies.

```bash
python -m postprocessing.render_cube_flow_animation presentation
```

The script keeps one PNG per saved state in `solution/presentation_frames/` and shows one saved state per video frame, without interpolation. A run with at least 600 saved states plays at 60 frames per second; one with fewer plays at 10 per second. The last state is held for one second. [RIFE](https://github.com/nihui/rife-ncnn-vulkan) (`rife-ncnn-vulkan`, MIT licence) can interpolate between sparse states on request (`write_presentation_video(..., interpolate=True)` in `openonda/video.py`).

| Video | Case | Script |
| --- | --- | --- |
| `cylinder_shedding.mp4` | [Coupled cylinder](../../tutorials/coupled_fvm_vpm/01_cylinder_shedding_flow/README.md) | `postprocessing/render_cylinder_animation.py` |
| `cube_flow.mp4` | [Coupled cube](../../tutorials/coupled_fvm_vpm/02_cube_flow/README.md) | `postprocessing/render_cube_flow_animation.py` |
| `wing_flow.mp4` | [Coupled NACA 4412 wing](../../tutorials/coupled_fvm_vpm/03_naca4412_flow/README.md) | `postprocessing/render_wing_flow_animation.py` |
| `flat_plate_wake.mp4` | [Flat plate](../../tutorials/vpm/02_flat_plate/README.md) | `postprocessing/render_flat_plate_animation.py` |
| `heaving_wings.mp4` | [Two heaving wings](../../tutorials/vpm/03_heaving_wings/README.md) | `postprocessing/render_heaving_wings_animation.py` |
| `rotor_flow.mp4` | [Wind turbine](../../tutorials/vpm/04_rotor_flow/README.md) | `postprocessing/render_rotor_wake_animation.py` |
| `quadcopter_flow.mp4` | [Quadcopter in climb](../../tutorials/vpm/05_quadcopter/README.md) | `postprocessing/render_quadcopter_animation.py` |
| `revolving_wing.mp4` | [Revolving wing](../../tutorials/coupled_fvm_vpm/06_revolving_wing/README.md) | `postprocessing/render_wing_animation.py` |
| `swimming_fish.mp4` | [Swimming fish](../../tutorials/coupled_fvm_vpm/07_swimming_fish/README.md) | `postprocessing/render_fish_animation.py` |
| `flapping_bat.mp4` | [Flapping bat](../../tutorials/coupled_fvm_vpm/08_flapping_bat/README.md) | `postprocessing/render_bat_animation.py` |
| `mesosaur_swimmer.mp4` | [Mesosaur swimmer](../../tutorials/coupled_fvm_vpm/09_mesosaur_swimmer/README.md) | `postprocessing/render_mesosaur_animation.py` |

The coupled cases write their FVM and particle fields once per coupling interval ceiling (`FIELD_INTERVAL` in `setup.py`): the cube 980 states, 16 s at 60 frames per second, and the wing 601 states, 10 s.

A run that is made for a video, for example the continuation of a developed flow with more frequent fields, goes to a folder of its own that holds its `setup.py`, `solution/` and `samples/`; `--run` names it. The fields take 50 to 150 GB per run, so `samples/vorticity_points.pvd` keeps what the videos draw: the FVM cell centres and the particles outside the FVM box whose $|\omega|$ lies above the disc cut, one lzma-compressed `.vtp` file per state, about 5 % of the fields (`openonda.video.write_vorticity_points`). The scripts read it when it is there and give the same frames as from the fields, and ParaView opens it. Only `setup.py`, `samples/` and the videos in `docs/assets/presentation/` are needed to remake a video. The frames go to `solution/presentation_frames/`; `--frames` sends them to another folder. From the case folder:

```bash
python -m postprocessing.render_cube_flow_animation presentation --run solution/render
```

A frame takes 1 to 2 s on a GPU. Without one, Mesa's software renderer works (`LIBGL_ALWAYS_SOFTWARE=1`, and `__GLX_VENDOR_LIBRARY_NAME=mesa` beside an NVIDIA driver) at about 25 s per 960 × 540 frame.

### Cases with a deforming body

The scripts of the swimming fish, the flapping bat and the mesosaur share `openonda/flow_render.py`. A frame shows the body as a shaded solid from the deformed wall files (`solution/walls.pvd`), the vorticity of the FVM cells and of the particles outside the FVM box as discs, a vorticity scale and the force coefficients up to the current time. The camera turns slowly about the vertical axis through its focal point over the whole video. The scene of a case (FVM box, particle spacing, beat period, camera, colour range, force curves) is one `Scene` in its script. Each script has three steps, run from the case folder:

```bash
python -m postprocessing.render_fish_animation pack
python -m postprocessing.render_fish_animation frames
python -m postprocessing.render_fish_animation video
```

`pack` keeps the drawn discs of every saved state in `samples/flow_points/`, about 40 bytes per disc, which is a small part of the fields once the wake is developed, and takes one pass over them (`--worker K N` splits it between processes). `frames` reads that folder when it exists and the fields otherwise, and writes `solution/presentation_frames/frame_<state>.png`; with `pack` done, a frame renders from the packed discs and the wall file alone, so a folder that holds only `samples/` (packed discs and force history) and `solution/walls*` is enough (`--run <folder>`), and the view or the colour range can be tuned in a few seconds per frame. `--index 120 140` renders those states only, `--every 2` every second state, `--size 960 540` another size, and `--maximum`, `--cut`, `--opaque`, `--orbit` and `--wall-clearance` change the scene values. The vorticity of the wall-adjacent cells is far above that of the wake, so `wall_clearance` hides the discs closer than that distance to the body and leaves the body visible, and `wall_fade` lets the discs beyond it fade in over that length. `video` encodes the frames at the scene's rate (`--fps`, 30 by default) and interpolates between states with RIFE on `--interpolate`.
