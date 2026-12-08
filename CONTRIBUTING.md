# Contributing to FlowLab

Thanks for your interest. Bug reports, validation cases and pull requests are welcome.

## Set-up

You need Python 3.11 (the version Blender bundles) and Blender 4.2 or newer on `PATH`.

```bash
git clone https://github.com/fraluegut/flowlab.git
cd flowlab
make venv            # .venv with pytest, pytest-cov, ruff, matplotlib, scipy
```

To try the add-on while you work, link the `flowlab/` folder into Blender's user extensions
folder (for example `~/.config/blender/4.5/extensions/user_default/flowlab`) or build the zip
with `make build` and install it from disk.

## Checks before a pull request

```bash
make lint        # ruff, must pass
make coverage    # core + Blender tests, combined coverage must stay at 100 %
```

- `tests/core/` holds plain pytest tests for `flowlab/core` (numpy only, no `bpy`).
- `tests/blender/` holds add-on tests. `tests/run_blender.py` runs them inside Blender;
  `FLOWLAB_TEST_SITE` (set by the Makefile) points Blender at the venv's pytest.
- Coverage counts lines and branches. Code that only runs on a CUDA GPU is marked
  `# pragma: gpu`; CI excludes it with `COV_EXCLUDE_GPU="pragma: gpu"`. Run the GPU tests
  on a machine with CuPy before changing that code.
- New physics should come with a test that checks it against something known: an analytical
  solution, a conservation budget or a published experiment.

## Style

- Code, comments, UI strings and documentation are in English. UI strings that the user sees
  get a Spanish entry in `flowlab/translations.py`.
- Line length 120; `ruff check --fix` sorts imports.
- Example scripts write to `examples/output/<name>/<timestamp>/` and never overwrite or delete
  earlier runs. Outputs and downloaded data are not committed.

## Commits and releases

- Small, focused commits with a clear message in the imperative ("Add slip boundary to OpenFOAM writer").
- Versions follow [Semantic Versioning](https://semver.org/). Bump `version` in both
  `flowlab/blender_manifest.toml` and `pyproject.toml`, and add an entry to `CHANGELOG.md`.

## License

By contributing you agree that your contribution is released under the GPL-3.0-or-later license
of the project.
