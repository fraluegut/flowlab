# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project uses
[Semantic Versioning](https://semver.org/).

## [0.1.0] - 2026-12-08

First public release.

### Added

- Blender 4.2+ extension with a numbered sidebar: domain, objects, wind and climate,
  simulation and results.
- Built-in solver: incompressible flow on a voxel grid with Boussinesq buoyancy, passive
  scalars, BFECC advection, Smagorinsky turbulence, rock/wall conduction, scheduled heat
  sources, radiation to walls and optional CUDA GPU (CuPy).
- OpenFOAM Foundation (v11+, v13 syntax) case writer, background runner and result reader.
- EPW / CSV weather analysis, wind rose and atmospheric profiles.
- Result visualisation: slices, arrows, animated streamlines, surface maps and legends.
- Core models for wood fires, cave flooding, rainwater harvesting and point-cloud caves.
- English interface with Spanish translation.
- Validation script and example studies.
- Test suite with 100 % line and branch coverage, CI on GitHub Actions.
