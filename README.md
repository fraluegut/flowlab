# FlowLab CFD

**Wind, ventilation and thermal airflow analysis inside Blender.**

[![CI](https://github.com/fraluegut/flowlab/actions/workflows/ci.yml/badge.svg)](https://github.com/fraluegut/flowlab/actions/workflows/ci.yml)
![Coverage 100%](https://img.shields.io/badge/coverage-100%25-brightgreen)
![Blender 4.2+](https://img.shields.io/badge/Blender-4.2%2B-orange)
![Python 3.11](https://img.shields.io/badge/python-3.11-blue)
[![License: GPL v3+](https://img.shields.io/badge/license-GPL--3.0--or--later-blue)](LICENSE)

FlowLab is a Blender extension that turns a scene into an airflow study. Pick a model, give
objects a role (obstacle, heat source, fan, probe), set the wind or the climate, press
**Simulate**, and read the results as colour slices, arrows, animated streamlines and surface
maps. Everything stays in Blender, so it can be rendered with Cycles or EEVEE.

![FlowLab in Blender: a kitchen with a 2.5 kW burner, temperature slice and velocity arrows](docs/images/blender_results.jpg)

Two solvers share the same workflow and the same result format:

| Solver | Use it for | Needs |
|---|---|---|
| **Built-in** | Design ideas in seconds or minutes, live preview while it runs | Nothing: numpy ships with Blender. Optional CUDA GPU via CuPy |
| **OpenFOAM** | Proper RANS studies with `snappyHexMesh` | OpenFOAM Foundation 11+ (syntax of v13) on Linux or WSL |

## Contents

- [Features](#features)
- [Installation](#installation)
- [Workflow](#workflow)
- [Gallery](#gallery)
- [How reliable is it?](#how-reliable-is-it)
- [Example studies](#example-studies)
- [Using the solver from Python](#using-the-solver-from-python)
- [OpenFOAM backend](#openfoam-backend)
- [Development](#development)
- [Credits and license](#credits-and-license)

## Features

- **Scene to simulation in one click.** Obstacles, heat sources (fixed temperature or power in W),
  fans (a closed volume that pushes air along a local axis) and probes are plain Blender objects
  with a role.
- **Domains for outdoor and indoor work.** Outdoor box following COST 732 (5H upwind, 15H
  downwind), a compact preview box, or an indoor box fitted to a room. Outdoor domains rotate
  to face the wind. Per-face boundaries: inlet, outlet, wall or slip.
- **Wind and climate.** Log-law, power-law or uniform profiles. Load an **EPW** or **CSV**
  weather file, filter months and hours, draw the wind rose, and apply the prevailing wind,
  the 90th percentile or a hot-day scenario.
- **Built-in solver.** Incompressible flow on a voxel grid with Boussinesq buoyancy, passive
  scalars (CO₂, CO, smoke), optional BFECC advection, Smagorinsky turbulence, transient
  conduction into rock or walls, scheduled heat sources and radiation to the walls. Runs in the
  background with live slices; a CUDA GPU is used when available.
- **Results.** Speed, U/Uref, components, pressure and temperature as slices (drag the position
  live), arrows, streamline tubes with animated pulses, surface maps (for example façade
  pressure) and a legend. Turbo, Viridis and other colormaps.
- **OpenFOAM export.** `blockMesh` + `snappyHexMesh` case with one STL per object, run in the
  background, residuals in the panel, results imported onto the same grid.
- **Extra models used by the examples** (pure numpy, in `flowlab.core`): wood fire heat
  release and emissions, cave flooding with trapped air, roof-to-cistern rainwater, point-cloud
  (Potree 2.0 / PLY) cave reconstruction.
- **English UI with a Spanish translation**, following Blender's interface language.

## Installation

Download `flowlab-<version>.zip` from the [releases](https://github.com/fraluegut/flowlab/releases),
or build it yourself:

```bash
blender --command extension build --source-dir flowlab --output-dir dist
```

In Blender: *Edit › Preferences › Get Extensions › ⌄ › Install from Disk…* and choose the zip.
The panel lives in *3D Viewport › Sidebar (N) › FlowLab*.

For the GPU, install CuPy into Blender's Python (`pip install cupy-cuda12x`); FlowLab falls back
to the CPU when no CUDA device is found.

## Workflow

The sidebar is numbered in the order you use it.

![The FlowLab sidebar: domain, objects, wind and climate, simulation](docs/images/blender_setup.jpg)

1. **Domain.** Choose *Outdoor (COST 732)*, *Compact* or *Indoor (fitted)* and press
   *Create / fit domain*. The panel shows the size and the number of cells. *Boundaries*
   sets each face.
2. **Objects.** Select objects and give them a role:
   - *Obstacle*: buildings, furniture, terrain.
   - *Heat source*: fixed surface temperature (°C) or power (W).
   - *Fan*: a closed volume that drives air at a given speed along a local axis.
   - *Probe*: a point where speed, pressure and temperature are read.
3. **Wind & climate.** Direction (where it blows from, degrees from north = +Y), speed at a
   reference height and profile. Tick *Thermal* to solve temperature and buoyancy.
   Optionally load a weather file and *Analyse weather*.
4. **Simulation.** Pick the resolution (cells along the longest side) and press *Simulate*.
   Blender stays usable; slices update live. With OpenFOAM: *Write case* and *Run*.
5. **Results.** Field, colormap and range; slices, arrows, streamlines, surface maps and a
   legend. *Refresh* rebuilds everything after a new run.

The interface follows Blender's language setting. In Spanish:

<img src="docs/images/blender_spanish.jpg" alt="FlowLab with Blender in Spanish" width="600">

## Gallery

Closed 4 × 3 × 2.6 m kitchen with a 2.5 kW burner under a hood
([`examples/kitchen_fire.py`](examples/kitchen_fire.py)). Top: temperature on a vertical slice
through the burner at 10, 30, 60 and 120 s. Bottom: speed with arrows. The hot layer fills the
room from the ceiling down.

![Kitchen: temperature and speed over two minutes](docs/images/kitchen_sheet.jpg)

| Temperature at 120 s | Streamlines at 120 s |
|---|---|
| ![Kitchen temperature](docs/images/kitchen_temperature.jpg) | ![Kitchen streamlines](docs/images/kitchen_streamlines.jpg) |

Semi-sunken pit house with a 3 kW hearth, a roof hatch and a ventilator tunnel
([`examples/pit_house.py`](examples/pit_house.py) and
[`pit_house_blender.py`](examples/pit_house_blender.py)) during a night at 0 °C. Five variants
(with and without the upright deflector slab between the tunnel mouth and the hearth, blocked
ventilator, smaller hatch, smaller fire) show what the slab did to the draught over the fire
and to the CO₂ on the bench. Case A, 5 minutes in:

<img src="docs/images/pit_house_sheet.jpg" alt="Pit house: temperature, speed and 3D streamlines" width="560">

## How reliable is it?

The built-in solver is a **design tool**, not a replacement for a validated CFD code. It is fast
and stable, but it has numerical diffusion, a simple turbulence model and no wall functions.
Use it to compare options and find out *where* air goes; use OpenFOAM, measurements or a
specialist for figures that a decision depends on.

[`examples/validation.py`](examples/validation.py) checks it against three cases with a known
answer:

| Check | FlowLab | Reference |
|---|---|---|
| Energy balance, closed room / Linden box / underfloor heating | 0.0 % / −0.5 % / −0.7 % | 0 % |
| Closed room with walls at 0 °C: steady mean air temperature | 3.15 °C | 3.09 °C (well-mixed air, P / hA) |
| Filling box, 1 kW source: warm/cool interface height | 1.14 m | 1.40–1.66 m (Linden et al. 1990, c_d 0.6–1.0) |
| Filling box: flow through the openings | 0.100 m³/s | 0.074–0.124 m³/s (stack pressure, c_d 0.6–1.0) |
| Underfloor heating: flow through the openings | 0.096 m³/s | 0.088–0.147 m³/s |

Energy is conserved, mean temperatures and flow rates fall inside the analytical range. The
stratified layer is smeared: the solver puts the interface somewhat low and the warm layer
cooler than the sharp-interface theory, which is the expected effect of numerical mixing.

![Linden filling box: simulated profile against theory](docs/images/validation_linden.png)

The unit tests add more physical checks: velocity fields are divergence-free to solver
tolerance, heat and scalar budgets close (air, walls and rock), transient conduction into rock
matches the semi-infinite analytical solution, and the rainwater chain conserves mass.

## Example studies

Scripts in [`examples/`](examples). Each run writes to its own timestamped folder in
`examples/output/<name>/<YYYYmmdd-HHMMSS>/`, so earlier results are never overwritten.
Scripts that start with `blender -b` need Blender; the others run with plain Python
(`pip install -e ".[dev]"` gives numpy, matplotlib and scipy). Long runs use the GPU when
`FLOWLAB_DEVICE=gpu` or `auto`.

| Script | Question | Run time |
|---|---|---|
| [`kitchen_fire.py`](examples/kitchen_fire.py) | How does a closed kitchen warm up around a burner? (Blender, renders) | minutes |
| [`validation.py`](examples/validation.py) | Does the solver agree with known answers? | ~1 h GPU |
| [`roof_cistern.py`](examples/roof_cistern.py) | Roof → gutter → downpipe → cistern during a storm (animated section) | minutes |
| [`pit_house.py`](examples/pit_house.py) | Semi-sunken house with a hearth, roof hatch and ventilator: what was the deflector slab for? 5 cases | ~1 h GPU |
| [`pit_house_night.py`](examples/pit_house_night.py) | The same house over a whole night, with fire, embers and CO | hours |
| [`closed_house.py`](examples/closed_house.py) | A fully sealed house: warming up and oxygen use | hours |
| [`pit_house_blender.py`](examples/pit_house_blender.py), [`closed_house_blender.py`](examples/closed_house_blender.py) | Load those results into Blender as slices and streamlines | minutes |
| [`pit_house_grid.py`](examples/pit_house_grid.py) | Grid sensitivity of the pit-house result | ~1 h GPU |
| [`small_cave.py`](examples/small_cave.py) | Idealised cave: hearth position, winter breathing, a chimney | ~1 h |
| [`markov_cave.py`](examples/markov_cave.py), [`cave_plots.py`](examples/cave_plots.py) | Real cave from LiDAR: fire, seasonal breathing, flooding | hours |
| [`jerez_baths.py`](examples/jerez_baths.py) | Firewood needed by the medieval baths of the Alcázar of Jerez | hours |
| [`jerez_firewood.py`](examples/jerez_firewood.py) | Could the woodland around Jerez supply the town, 1270–1600? (stock-and-flow, no CFD) | ~2 min |

`markov_cave.py` downloads the Markov Spodmol LiDAR point cloud (Racine et al. 2025, ESSD,
CC BY-SA 4.0) into `examples/data/` on first use. The data are not part of this repository.

![Firewood for Jerez: woodland map and supply sources over three centuries](docs/images/firewood_history.jpg)

The historical studies are order-of-magnitude models with schematic geometry; their
docstrings list every assumption and what would need checking against sources.

## Using the solver from Python

`flowlab.core` has no dependency on `bpy`:

```python
import numpy as np
from flowlab.core.solver import GridSolver

shape, h = (40, 30, 26), 0.1                      # 4 × 3 × 2.6 m, 10 cm cells
solid = np.zeros(shape, bool)
heater = np.zeros(shape, bool)
heater[18:22, 13:17, 0:2] = True                  # a 40 × 40 cm hot plate on the floor

solver = GridSolver(shape, h, solid, faces={}, thermal=True, t_amb=20.0,
                    heaters=[{"mask": heater, "mode": "POWER", "value": 1000.0}],
                    device="auto")
result = solver.run(60.0)                         # simulate one minute
print(result["T"].max(), solver.steps)
```

## OpenFOAM backend

- The generated case contains `blockMesh` (rotated domain), `snappyHexMesh` (one STL per object,
  fans as a `cellZone` with `fvConstraints/fixedValueConstraint`), `foamRun` with the
  `incompressibleFluid` or `fluid` (thermal, buoyant) solver, `atmBoundaryLayerInlet*` inflow,
  `nutkAtmRoughWallFunction` ground roughness, and heaters as `externalWallHeatFluxTemperature`
  (power) or `fixedValue`.
- Results are read in ASCII (`writeCellCentres`) and resampled onto the built-in grid, so all
  visualisation tools work the same.
- Set the `bashrc` path (default `/opt/openfoam13/etc/bashrc`) in the add-on preferences. On
  Windows, tick *Run in WSL*.
- The tests check the case files and the result reader, with a stub in place of OpenFOAM. Report
  any problem with a real OpenFOAM version in the issues.

## Development

```bash
make venv          # .venv with pytest, pytest-cov, ruff, matplotlib, scipy
make lint          # ruff
make test-core     # numpy-only tests
make test-blender  # add-on tests inside Blender (blender on PATH)
make coverage      # both, combined report, fails under 100 %
make build         # dist/flowlab-<version>.zip
```

Tests live in `tests/core` (plain pytest) and `tests/blender` (run inside Blender by
`tests/run_blender.py`). Coverage of `flowlab/` is 100 % (lines and branches) with the two runs
combined; GPU-only lines are marked `# pragma: gpu` and excluded on machines without CUDA. See
[CONTRIBUTING.md](CONTRIBUTING.md).

### Project layout

```
flowlab/            the extension (blender_manifest.toml, operators, panels, translations)
flowlab/core/       solver, grid, OpenFOAM I/O, weather, fire, flood, rainwater, point clouds
tests/core/         unit tests without Blender
tests/blender/      add-on tests run inside Blender
examples/           studies; output goes to examples/output/ (not tracked)
docs/images/        README images
```

## Credits and license

Ideas, not code, were taken from VI-Suite / FloVi (EPW weather, wind-aligned domains),
SnappyHexMesh GUI (per-object STL refinement), SwiftBlock (domain as `blockMesh` block),
Venturial (per-face boundaries) and NIMPHS (results as renderable Blender geometry).

FlowLab is released under the [GNU General Public License v3.0 or later](LICENSE).
