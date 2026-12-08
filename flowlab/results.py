"""Result storage: one FieldGrid per scene, saved as .npz next to the .blend."""
import os
import tempfile

import bpy

from .core.grid import FieldGrid

_cache = {}      # abs path -> (mtime, grid)
_live = {}       # scene name -> grid (while a solver is running)


def cache_dir():
    if bpy.data.filepath:
        d = bpy.path.abspath("//flowlab_cache")
    else:
        d = os.path.join(tempfile.gettempdir(), "flowlab_cache")
    os.makedirs(d, exist_ok=True)
    return d


def save(scene, grid):
    from .core.foam import sanitize
    path = os.path.join(cache_dir(), f"{sanitize(scene.name)}_result.npz")
    grid.save(path)
    _cache[path] = (os.path.getmtime(path), grid)
    scene.flowlab.results_path = bpy.path.relpath(path) if bpy.data.filepath else path
    return path


def set_live(scene, grid):
    if grid is None:
        _live.pop(scene.name, None)
    else:
        _live[scene.name] = grid


def get(scene):
    g = _live.get(scene.name)
    if g is not None:
        return g
    rp = scene.flowlab.results_path
    if not rp:
        return None
    path = bpy.path.abspath(rp)
    if not os.path.exists(path):
        return None
    mtime = os.path.getmtime(path)
    hit = _cache.get(path)
    if hit and hit[0] == mtime:
        return hit[1]
    grid = FieldGrid.load(path)
    _cache[path] = (mtime, grid)
    return grid


def clear(scene):
    _live.pop(scene.name, None)
    scene.flowlab.results_path = ""
