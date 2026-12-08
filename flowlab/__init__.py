# SPDX-License-Identifier: GPL-3.0-or-later
"""FlowLab: wind, airflow and thermal analysis inside Blender.

Two backends share one workflow and one result format:
  * a fast built-in voxel solver (numpy) for interactive design feedback
  * OpenFOAM Foundation 11+ (blockMesh + snappyHexMesh + foamRun) for RANS CFD
"""

bl_info = {
    "name": "FlowLab CFD",
    "author": "FlowLab contributors",
    "version": (0, 1, 0),
    "blender": (4, 2, 0),
    "location": "View3D > Sidebar > FlowLab",
    "description": "Wind, ventilation and thermal airflow analysis (built-in solver + OpenFOAM)",
    "category": "Physics",
}

try:
    import bpy
except ImportError:  # core modules are usable without Blender
    bpy = None

if bpy is not None:
    from . import ops_setup, ops_solve, ops_viz, ops_weather, prefs, props, translations, ui

    _CLASSES = (prefs.FL_Preferences,) + ops_setup.CLASSES + ops_weather.CLASSES + \
        ops_solve.CLASSES + ops_viz.CLASSES + ui.CLASSES


def register():
    props.register()
    for c in _CLASSES:
        bpy.utils.register_class(c)
    translations.register()


def unregister():
    translations.unregister()
    for c in reversed(_CLASSES):
        bpy.utils.unregister_class(c)
    props.unregister()
