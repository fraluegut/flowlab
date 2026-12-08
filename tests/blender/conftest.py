"""Fixtures for the tests that run inside Blender (see tests/run_blender.py)."""
import addon_utils
import bpy
import pytest


@pytest.fixture(scope="session", autouse=True)
def addon():
    """Enable FlowLab as a real add-on (registers classes and preferences)."""
    mod = addon_utils.enable("flowlab", default_set=True, handle_error=None)
    assert mod is not None, "could not enable the flowlab add-on"
    yield mod
    addon_utils.disable("flowlab", default_set=True, handle_error=None)


@pytest.fixture
def scene(tmp_path, monkeypatch):
    """An empty scene; result caches go to a per-test temporary folder."""
    from flowlab import ops_solve, ops_weather, results, viz
    monkeypatch.setattr("tempfile.tempdir", str(tmp_path))
    for coll in (bpy.data.objects, bpy.data.meshes, bpy.data.curves, bpy.data.materials,
                 bpy.data.node_groups, bpy.data.collections):
        for block in list(coll):
            coll.remove(block)
    sc = bpy.context.scene
    for prop in list(sc.flowlab.bl_rna.properties.keys()):
        if prop != "rna_type":
            sc.flowlab.property_unset(prop)
    results._cache.clear()
    results._live.clear()
    viz._range_cache.clear()
    ops_solve._jobs.clear()
    ops_weather._data.clear()
    ops_weather._summary.clear()
    yield sc
    results.clear(bpy.context.scene)  # a test may have loaded another file
