"""Domain, roles, probes and the scene-to-solver bridge (scene_io)."""
import math
import os

import bpy
import numpy as np
import pytest
from helpers import box, select_only

from flowlab import ops_setup, scene_io


# ------------------------------------------------------------------ domain
def test_outdoor_domain_is_aligned_to_the_wind(scene):
    b = box("Building", (0, 0, 5), (6, 6, 10))
    select_only(b)
    st = scene.flowlab
    st.wind_dir, st.domain_preset = 225.0, "COMPACT"
    assert bpy.ops.flowlab.create_domain() == {"FINISHED"}
    assert b.flowlab.role == "OBSTACLE" and st.domain.name == "FlowLab_Domain"
    _, axes, L = scene_io.domain_frame(st.domain)
    assert np.allclose(axes[0], [math.sqrt(0.5), math.sqrt(0.5), 0], atol=1e-6)
    assert L[2] == pytest.approx(40.0)  # H + 3H
    assert (st.bc_xmin, st.bc_xmax, st.bc_zmin) == ("INLET", "OUTLET", "WALL")
    st.domain_preset = "URBAN"
    assert bpy.ops.flowlab.create_domain() == {"FINISHED"}  # reuses the same box
    assert scene_io.domain_frame(st.domain)[2][2] == pytest.approx(60.0)
    assert len([o for o in scene.objects if o.name.startswith("FlowLab_Domain")]) == 1


def test_indoor_domain_fits_the_room_with_walls_everywhere(scene):
    room = box("Room", (1, 2, 1.5), (6, 4, 3))
    select_only(room)
    st = scene.flowlab
    st.domain_preset, st.wind_dir = "FIT", 90.0
    bpy.ops.flowlab.create_domain()
    origin, axes, L = scene_io.domain_frame(st.domain)
    assert np.allclose(axes, np.eye(3), atol=1e-6) and np.allclose(L, [6, 4, 3])
    assert np.allclose(origin, [-2, 0, 0])
    assert all(getattr(st, "bc_" + f) == "WALL" for f in scene_io.FACES) and st.profile == "UNIFORM"


def test_domain_without_objects_uses_the_cursor(scene):
    scene.cursor.location = (100, 0, 0)
    scene.flowlab.align_to_wind = False
    scene.flowlab.domain_preset = "FIT"
    dom = ops_setup.fit_domain(scene, [])
    assert tuple(dom.location) == pytest.approx((100.0, 0.0, 2.5)) and dom.rotation_euler.z == 0.0
    assert tuple(dom.scale) == pytest.approx((10.0, 10.0, 5.0))


def test_domain_from_role_objects_when_nothing_is_selected(scene):
    a = box("A", (0, 0, 1), (2, 2, 2))
    a.flowlab.role = "OBSTACLE"
    hidden = box("Hidden", (50, 0, 1), (2, 2, 2))
    hidden.flowlab.role = "OBSTACLE"
    hidden.hide_set(True)
    select_only()
    scene.flowlab.domain_preset = "FIT"
    bpy.ops.flowlab.create_domain()
    assert scene_io.domain_frame(scene.flowlab.domain)[2][0] == pytest.approx(2.0)


# ------------------------------------------------------------- roles/probes
def test_set_role_skips_the_domain_and_visualisations(scene):
    a, b = box("A", (0, 0, 0), (1, 1, 1)), box("B", (3, 0, 0), (1, 1, 1))
    select_only(a)
    bpy.ops.flowlab.create_domain()
    b.flowlab_viz.kind = "SLICE"
    select_only(a, b, scene.flowlab.domain)
    assert bpy.ops.flowlab.set_role(role="FAN") == {"FINISHED"}
    assert a.flowlab.role == "FAN" and a.show_axis and b.flowlab.role == "NONE"
    assert scene.flowlab.domain.flowlab.role == "NONE"
    assert bpy.ops.flowlab.set_role(role="HEATER") == {"FINISHED"} and a.flowlab.role == "HEATER"


def test_add_probe_at_the_cursor(scene):
    scene.cursor.location = (1, 2, 3)
    box("Other", (0, 0, 0), (1, 1, 1), select=True)
    assert bpy.ops.flowlab.add_probe() == {"FINISHED"}
    p = bpy.context.view_layer.objects.active
    assert p.name.startswith("FL_Probe") and p.flowlab.role == "PROBE" and tuple(p.location) == (1, 2, 3)
    assert bpy.context.selected_objects == [p]


# ---------------------------------------------------------------- scene_io
def test_domain_frame_errors(scene):
    with pytest.raises(scene_io.FlowLabError, match="No domain"):
        scene_io.domain_frame(None)
    empty = bpy.data.objects.new("Empty", None)
    with pytest.raises(scene_io.FlowLabError):
        scene_io.domain_frame(empty)
    me = bpy.data.meshes.new("nothing")
    with pytest.raises(scene_io.FlowLabError):
        scene_io.domain_frame(bpy.data.objects.new("NoVerts", me))


def test_grid_dims():
    h, shape = scene_io.grid_dims([10.0, 5.0, 0.1], 20)
    assert h == 0.5 and shape == (20, 10, 4)  # at least 4 cells per axis


def test_role_objects_filters(scene):
    obs = box("Obs", (0, 0, 0), (1, 1, 1))
    obs.flowlab.role = "OBSTACLE"
    probe = bpy.data.objects.new("P", None)
    scene.collection.objects.link(probe)
    probe.flowlab.role = "PROBE"
    cam = bpy.data.objects.new("Cam", bpy.data.cameras.new("Cam"))
    scene.collection.objects.link(cam)
    cam.flowlab.role = "OBSTACLE"
    viz = box("Viz", (0, 0, 0), (1, 1, 1))
    viz.flowlab.role, viz.flowlab_viz.kind = "OBSTACLE", "SLICE"
    assert scene_io.role_objects(scene) == [obs]
    assert scene_io.role_objects(scene, roles=("PROBE",)) == [probe]


def test_voxelize_closed_open_and_out_of_range():
    # a 2x2x2 m cube from (1,1,1) to (3,3,3) on a 1 m grid of 4^3 cells
    v = np.array([(x, y, z) for z in (1, 3) for y in (1, 3) for x in (1, 3)], float)
    quads = [(0, 2, 3, 1), (4, 5, 7, 6), (0, 1, 5, 4), (2, 6, 7, 3), (0, 4, 6, 2), (1, 3, 7, 5)]
    tris = np.array([t for a, b, c, d in quads for t in ((a, b, c), (a, c, d))])
    closed = scene_io.voxelize(v, tris, (4, 4, 4), 1.0)
    assert closed.sum() == 8 and closed[1:3, 1:3, 1:3].all()
    plane = np.array([[0.2, 0.2, 2.0], [3.8, 0.2, 2.0], [3.8, 3.8, 2.0], [0.2, 3.8, 2.0]])
    open_ = scene_io.voxelize(plane, np.array([[0, 1, 2], [0, 2, 3]]), (4, 4, 4), 1.0, closed=False)
    assert open_[:, :, 2].all() and open_.sum() == 16
    assert not scene_io.voxelize(v + 100, tris, (4, 4, 4), 1.0).any()
    assert not scene_io.voxelize(v, np.zeros((0, 3), int), (4, 4, 4), 1.0).any()
    # a thin closed box (thinner than a cell) is still caught by the surface pass
    thin = v.copy()
    thin[:, 2] = np.where(thin[:, 2] > 2, 2.2, 2.1)
    assert scene_io.voxelize(thin, tris, (4, 4, 4), 1.0).any()
    thin_x = v.copy()  # thinner than a cell along the parity axis
    thin_x[:, 0] = np.where(thin_x[:, 0] > 2, 1.3, 1.1)
    assert scene_io.voxelize(thin_x, tris, (4, 4, 4), 1.0)[1].any()
    # open walls: the one in front of the grid is skipped, the one inside is marked
    walls = np.array([[0.2, y, 0.2] for y in (-0.5, 0.2)] + [[3.8, y, 0.2] for y in (-0.5, 0.2)]
                     + [[3.8, y, 3.8] for y in (-0.5, 0.2)] + [[0.2, y, 3.8] for y in (-0.5, 0.2)])
    faces = np.array([[0, 2, 4], [0, 4, 6], [1, 3, 5], [1, 5, 7]])
    marked = scene_io.voxelize(walls, faces, (4, 4, 4), 1.0, closed=False)
    assert marked[:, 0].all() and marked.sum() == 16


def test_hits_stop_at_the_ray_length():
    from mathutils import Vector
    from mathutils.bvhtree import BVHTree
    bvh = BVHTree.FromPolygons([(0, -1, -1), (0, 1, -1), (0, 1, 1), (0, -1, 1)], [(0, 1, 2), (0, 2, 3)])
    assert scene_io._hits(bvh, (-1, 0, 0), Vector((1, 0, 0)), 5.0, 0, 1e-4) == [0.0]
    assert scene_io._hits(bvh, (-1, 0, 0), Vector((1, 0, 0)), 0.5, 0, 1e-4) == []
    assert scene_io._hits(bvh, (-1, 0, 0), Vector((1, 0, 0)), 1.00005, 0, 1e-4) == [0.0]
    # a ray through hundreds of walls gives up after 256 hits
    verts, faces = [], []
    for k in range(300):
        verts += [(k, -1, -1), (k, 1, -1), (k, 1, 1), (k, -1, 1)]
        faces += [(4 * k, 4 * k + 1, 4 * k + 2), (4 * k, 4 * k + 2, 4 * k + 3)]
    many = BVHTree.FromPolygons(verts, faces)
    assert len(scene_io._hits(many, (-0.5, 0, 0), Vector((1, 0, 0)), 1000.0, 0, 1e-4)) == 256


def test_collect_heaters_fans_and_case_spec(scene):
    room = box("Room", (0, 0, 1.5), (6, 4, 3), select=True)
    select_only(room)
    st = scene.flowlab
    st.domain_preset, st.resolution, st.of_cell_size = "FIT", 24, 0.5
    bpy.ops.flowlab.create_domain()
    room.flowlab.role = "NONE"
    wall = box("Wall", (0, 0, 1.5), (0.2, 4, 3))
    wall.flowlab.role, wall.flowlab.closed = "OBSTACLE", False
    hot = box("Hot", (-2, 0, 0.5), (0.5, 0.5, 0.5))
    hot.flowlab.role, hot.flowlab.heat_mode, hot.flowlab.power = "HEATER", "POWER", 750
    warm = box("Warm", (-2, 1, 0.5), (0.5, 0.5, 0.5))
    warm.flowlab.role, warm.flowlab.temperature = "HEATER", 35.0
    fan = box("Fan", (2, 0, 1), (0.5, 0.5, 0.5))
    fan.flowlab.role, fan.flowlab.fan_axis, fan.flowlab.fan_speed = "FAN", "NEG_X", 2.0
    flat = bpy.data.objects.new("Flat", bpy.data.meshes.new("Flat"))
    scene.collection.objects.link(flat)
    flat.flowlab.role = "OBSTACLE"  # no triangles: skipped
    inputs = scene_io.collect(scene, bpy.context.evaluated_depsgraph_get())
    assert inputs["solid"].any() and len(inputs["heaters"]) == 2 and len(inputs["fans"]) == 1
    assert {h["mode"] for h in inputs["heaters"]} == {"POWER", "TEMP"}
    assert np.allclose(inputs["fans"][0]["velocity"], [-2, 0, 0], atol=1e-6)
    assert [s["name"].split("_")[0] for s in inputs["surfaces"]] == ["obs", "heat", "heat", "fan"]
    solid = scene_io.all_solid(inputs)
    assert solid.sum() > inputs["solid"].sum()
    spec = scene_io.case_spec(scene, inputs)
    assert spec.cells == (12, 8, 6) and spec.thermal is False
    ip = np.asarray(spec.inside_point)
    assert not solid[tuple(((ip - inputs["origin"]) @ inputs["axes"].T / inputs["h"]).astype(int))]


def test_inside_point_fallbacks():
    h, shape = 1.0, (10, 10, 10)
    inputs = {"h": h, "shape": shape, "axes": np.eye(3), "origin": np.zeros(3), "heaters": [], "fans": [],
              "solid": np.zeros(shape, bool)}
    assert np.allclose(scene_io.inside_point(inputs), [5.5, 5.5, 8.5], atol=0.05)
    inputs["solid"][...] = True
    inputs["solid"][2, 2, 2] = False  # only one fluid cell, not a candidate
    assert np.allclose(scene_io.inside_point(inputs), [2.5, 2.5, 2.5], atol=0.05)
    inputs["solid"][2, 2, 2] = True
    with pytest.raises(scene_io.FlowLabError, match="filled with solid"):
        scene_io.inside_point(inputs)


def test_default_case_dir(scene, tmp_path):
    scene.flowlab.of_case_dir = str(tmp_path / "mycase")
    assert scene_io.default_case_dir(scene) == str(tmp_path / "mycase")
    scene.flowlab.of_case_dir = ""
    assert scene_io.default_case_dir(scene).endswith(os.path.join("flowlab_openfoam", "Scene"))
