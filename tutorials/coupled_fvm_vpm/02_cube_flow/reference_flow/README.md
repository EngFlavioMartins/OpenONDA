# Cube FVM reference at $Re=1000$

This body-fitted grid study supplies the reference for the [coupled cube](../README.md). The no-slip cube, freestream and WALE LES closure match the coupled case.

The domain is $[-6.48,12.96]\times[-6.48,6.48]^2$ m. The mesh uses the requested spacing $h$ over the region around the cube and its near wake, then coarsens downstream and outward. On all faces of the cube the cells are $h/8$, as in the coupled case: 0.0056 m at $h=0.045$ m, because the layer at the front edges is only about 0.03 m thick. The grid at $h=0.045$ m has 1,729,544 cells. Time stepping limits the Courant number to 0.5.

## Run

Run commands from this directory.

```bash
./allrun.sh
```

The launcher runs three grid levels:

| Case | Cell size $h$ | Wall cells $h/8$ |
| --- | ---: | ---: |
| `grid_h010125` | 0.10125 m | 0.0127 m |
| `grid_h00675` | 0.0675 m | 0.0084 m |
| `grid_h0045` | 0.045 m | 0.0056 m |

Use `python setup.py --name grid_h0045 -h 0.045` for one grid. The run that `validate.py` compares with the coupled case has the fixed step and the end time of that case:

```bash
python setup.py --name grid_h0045_dt0.0025 -h 0.045 --time-step 0.0025 --end-time 140
```

`--time-step` fixes the step instead of the Courant number and leaves the run out of the grid study. `--end-time` sets the end of the run; the default is 98 s.

Force histories, profiles and mid-plane slices are written below `samples/<case>/`. `python -m postprocessing.validate` in the case folder compares the completed reference with the coupled solution. After the third grid, `solution/grid_study.md` holds the force statistics over the second half of the runs and the grid-convergence estimates, with the numbers in `grid_study.json` and `grid_study.csv` and a plot in `grid_study.png`.
