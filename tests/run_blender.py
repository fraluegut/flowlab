"""Run the Blender test-suite inside Blender's own Python.

    blender -b --factory-startup --python-exit-code 1 --python tests/run_blender.py -- [pytest args]

pytest and pytest-cov must be importable from Blender's Python (3.11). Point
FLOWLAB_TEST_SITE at a site-packages folder that has them, e.g. the one of a
Python 3.11 virtual environment: see the Makefile and CONTRIBUTING.md.
"""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for path in filter(None, os.environ.get("FLOWLAB_TEST_SITE", "").split(os.pathsep)):
    if path not in sys.path:
        sys.path.append(path)  # after Blender's own packages: Blender's numpy wins
sys.path.insert(0, ROOT)
os.chdir(ROOT)

import pytest  # noqa: E402

args = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
paths = [] if any(not a.startswith("-") for a in args) else ["tests/blender"]
code = pytest.main([*paths, *args])
sys.exit(int(code))
