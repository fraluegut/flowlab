"""Shared pytest configuration.

`tests/core` runs on any Python with numpy. `tests/blender` needs Blender's
Python (`bpy`) and is collected only there: see tests/run_blender.py.
"""
import importlib.util
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

collect_ignore = [] if importlib.util.find_spec("bpy") else ["blender"]
