# NTNU model turbine: reference data

| File | Content | Source |
| --- | --- | --- |
| `ntnu_bt_blade_geometry.csv` | Radius, chord and twist of the 30 blade elements | Sætran et al. (2017), Table C.1 |
| `s826_coordinates.csv` | Coordinates of the NREL S826 airfoil over the chord | Sætran et al. (2017), Table B.1, after Somers (2005) |
| `published_values.csv` | Power and thrust coefficient at the design point, with their conditions | Bartl et al. (2018), Table 2 |
| `bartl2018_table2_operating_point.csv` | The same at the measured yaw angles | Bartl et al. (2018), Table 2 |
| `bartl2018_wake_x6D_*.csv` | Mean velocity deficit and turbulent kinetic energy on two traverses 6 D behind the rotor | Bartl et al. (2018) |

- The twist is the angle between the chord and the rotor plane. Elements 1 to 3 are a cylinder of 13.5 mm diameter that holds the blade; the table marks them with a twist of 120°, which is not an angle. The element at $r=0.055$ m, the first with a chord, is called `transition`, because the source describes a linear transition there.
- The last element is at $r=0.4425$ m and the blade is cut straight at the tip radius of 0.447 m. The pitch is 0°.
- The measured rotor has a nacelle of 90 mm diameter and a tower, which the lifting surfaces leave out. Whether their drag is part of the published thrust is not stated.
- The tunnel is 2.71 m wide and 1.81 m high at the rotor, so the rotor fills 12.8 % of it. The air density is 1.2 kg/m³, and the chord Reynolds number at the tip about $10^5$.

Sources: Sætran et al. (2017), invitation to the Blind Test 5 workshop, [doi:10.5281/zenodo.1218555](https://doi.org/10.5281/zenodo.1218555), CC BY 4.0; Bartl et al. (2018), *Wind Energ. Sci.* 3, 329–343, [doi:10.5194/wes-3-329-2018](https://doi.org/10.5194/wes-3-329-2018).
