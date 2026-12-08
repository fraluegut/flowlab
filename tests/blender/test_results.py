"""Result storage next to the .blend (or in the temp folder)."""
import os

import bpy
from helpers import make_result

from flowlab import results


def test_save_get_and_cache(scene, tmp_path):
    assert results.get(scene) is None
    grid = make_result(scene)
    path = bpy.path.abspath(scene.flowlab.results_path)
    assert os.path.isfile(path) and path.startswith(str(tmp_path))
    assert results.get(scene) is grid  # cached
    results._cache.clear()
    loaded = results.get(scene)
    assert loaded is not grid and loaded.shape == grid.shape and results.get(scene) is loaded
    os.utime(path, (1, 1))  # changed on disk -> reloaded
    assert results.get(scene) is not loaded


def test_live_results_take_precedence(scene):
    saved = make_result(scene)
    live = make_result(scene, save=False)
    results.set_live(scene, live)
    assert results.get(scene) is live
    results.set_live(scene, None)
    assert results.get(scene) is saved


def test_missing_file_and_clear(scene):
    make_result(scene)
    os.remove(bpy.path.abspath(scene.flowlab.results_path))
    assert results.get(scene) is None
    results.set_live(scene, make_result(scene, save=False))
    results.clear(scene)
    assert results.get(scene) is None and scene.flowlab.results_path == ""


def test_cache_next_to_a_saved_blend(scene, tmp_path):
    blend = tmp_path / "project.blend"
    bpy.ops.wm.save_as_mainfile(filepath=str(blend), check_existing=False)
    try:
        make_result(scene)
        assert scene.flowlab.results_path.startswith("//flowlab_cache")
        assert os.path.isdir(tmp_path / "flowlab_cache") and results.get(scene) is not None
    finally:
        bpy.ops.wm.read_homefile(use_empty=True)
