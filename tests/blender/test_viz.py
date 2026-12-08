"""Result visualisation objects (viz.py) and their operators (ops_viz.py)."""
import bpy
import numpy as np
import pytest
from helpers import box, make_result, select_only

from flowlab import results, viz


def evaluated_verts(obj):
    dg = bpy.context.evaluated_depsgraph_get()
    return len(obj.evaluated_get(dg).data.vertices)


def values(obj):
    out = np.empty(len(obj.data.vertices))
    obj.data.attributes[viz.A_VALUE].data.foreach_get("value", out)
    return out


# ------------------------------------------------------------------ helpers
def test_collection_is_created_once_and_relinked(scene):
    c = viz.collection(scene)
    assert c.name == "FlowLab Results" and viz.collection(scene) is c
    scene.collection.children.unlink(c)
    assert viz.collection(scene) is c and scene.collection.children.get(c.name)


def test_value_range_auto_manual_and_cache_limit(scene):
    grid = make_result(scene)
    st = scene.flowlab
    st.field = "T"
    assert viz.value_range(scene, grid) == pytest.approx(grid.value_range("T"))
    for i in range(40):
        viz._range_cache[("x", i)] = (0, 1)
    viz.value_range(scene, make_result(scene, save=False))
    assert len(viz._range_cache) == 1  # cleared when it grew too large
    st.auto_range, st.vmin, st.vmax = False, 3.0, 3.0
    assert viz.value_range(scene, grid) == (3.0, pytest.approx(3.0 + 1e-9))


def test_mesh_and_attribute_helpers(scene):
    me = bpy.data.meshes.new("m")
    viz.set_mesh(me, [(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0)], faces=[(0, 1, 2, 3)])
    assert len(me.polygons) == 1 and len(me.edges) == 4
    viz.set_mesh(me, [(0, 0, 0), (1, 0, 0), (2, 0, 0)], edges=[(0, 1), (1, 2)])
    assert len(me.polygons) == 0 and len(me.edges) == 2
    viz.set_mesh(me, [(0, 0, 0)], faces=[], edges=[])
    assert len(me.vertices) == 1 and len(me.edges) == 0
    me.attributes.new(viz.A_VALUE, "INT", "POINT")
    me.color_attributes.new(viz.A_COLOR, "BYTE_COLOR", "CORNER")
    viz.write_colors(me, [0.5], 0.0, 1.0, "TURBO")  # wrong types are replaced
    assert me.attributes[viz.A_VALUE].data_type == "FLOAT"
    assert me.color_attributes[viz.A_COLOR].domain == "POINT"
    assert me.attributes.default_color_name == viz.A_COLOR


def test_materials_and_node_groups_are_reused(scene):
    assert viz.result_material() is viz.result_material()
    a = viz.stream_material(2.0)
    b = viz.stream_material(5.0)
    assert a is b and a.node_tree.nodes["Spacing"].outputs[0].default_value == 5.0
    assert viz.stream_material(0.0).node_tree.nodes["Spacing"].outputs[0].default_value == pytest.approx(1e-3)
    assert viz._gn_group("FlowLab_Tubes", viz._build_tubes) is viz._gn_group("FlowLab_Tubes", None)


# ------------------------------------------------------------ slices/arrows
def test_slice_follows_position_axis_and_field_updates(scene):
    make_result(scene)
    obj = viz.add_slice(scene, "Z", 0.5)
    assert obj.name == "FL_Slice_Z" and obj.flowlab_viz.kind == "SLICE"
    zs = {round(v.co.z, 4) for v in obj.data.vertices}
    assert zs == {3.0}
    obj.flowlab_viz.position = 0.25  # update callback rebuilds the mesh
    assert {round(v.co.z, 4) for v in obj.data.vertices} == {1.5}
    obj.flowlab_viz.axis = "X"
    assert {round(v.co.x, 4) for v in obj.data.vertices} == {2.5}
    scene.flowlab.field = "T"  # refresh callback recolours every visualisation
    assert values(obj) == pytest.approx(22.0, abs=0.6)
    scene.flowlab.cmap = "VIRIDIS"
    scene.flowlab.vmin = 0.0
    scene.flowlab.auto_range = False
    scene.flowlab.vmax = 50.0


def test_arrows_skip_solids_and_keep_a_custom_material(scene):
    make_result(scene)
    obj = viz.add_arrows(scene, "Z", 0.1)
    n = len(obj.data.vertices)
    assert obj.name == "FL_Arrows_Z" and 0 < n < 10 * 8 and evaluated_verts(obj) > 3 * n
    vec = np.empty(n * 3)
    obj.data.attributes[viz.A_VEC].data.foreach_get("vector", vec)
    assert np.allclose(vec.reshape(n, 3), [2, 0, 0])
    custom = bpy.data.materials.new("Mine")
    obj.modifiers["FlowLab"][next(i.identifier for i in obj.modifiers["FlowLab"].node_group.interface.items_tree
                                  if getattr(i, "in_out", "") == "INPUT" and i.name == "Material")] = custom
    viz.rebuild_object(scene, obj)
    mod = obj.modifiers["FlowLab"]
    assert any(mod[i.identifier] == custom for i in mod.node_group.interface.items_tree
               if getattr(i, "in_out", "") == "INPUT" and i.name == "Material")


def test_arrows_on_still_air_are_empty(scene):
    grid = make_result(scene, save=False)
    grid.fields["U"][...] = 0.0
    results.save(scene, grid)
    obj = viz.add_arrows(scene, "Y", 0.5)
    assert len(obj.data.vertices) == 0
    viz.recolor(scene, obj, grid)  # nothing to colour


def test_legend_is_unique_and_labelled(scene):
    make_result(scene)
    scene.flowlab.field = "T"
    leg = viz.add_legend(scene)
    assert viz.add_legend(scene) is leg and leg.name == "FL_Legend"
    texts = {o.name: o.data.body for o in scene.objects if o.parent == leg}
    assert texts["FL_Legend_title"] == "Temperature" and texts["FL_Legend_max"].endswith("°C")


# ------------------------------------------------------------- streamlines
def test_streamlines_from_the_inlet_and_random_seeds(scene):
    make_result(scene)
    st = scene.flowlab
    st.stream_count, st.stream_radius = 12, 0.2
    ln = viz.add_streamlines(scene)
    assert ln.name == "FL_Streamlines" and evaluated_verts(ln) > len(ln.data.vertices)
    assert viz.A_ARC in ln.data.attributes
    st.stream_source, st.stream_radius = "RANDOM", 0.0
    ln2 = viz.add_streamlines(scene)
    assert ln2 is not None and "FlowLab" not in ln2.modifiers


@pytest.mark.parametrize("face", ["xmax", "ymin", "ymax"])
def test_inlet_seeds_on_every_side(scene, face):
    grid = make_result(scene, block=False, save=False)
    st = scene.flowlab
    st.bc_xmin, st.bc_xmax, st.bc_ymin, st.bc_ymax = "WALL", "WALL", "WALL", "WALL"
    setattr(st, "bc_" + face, "INLET")
    pts, both = viz.stream_seeds(scene, grid, "INLET", 20, 0.5)
    ax = 0 if face[0] == "x" else 1
    edge = 0.6 if face.endswith("min") else grid.extent[ax] - 0.6
    assert not both and np.allclose(pts[:, ax], edge)


def test_selected_object_seeds_and_no_inlet(scene):
    grid = make_result(scene, save=False)
    seeds = box("Seeds", (1, 1, 1), (0.5, 0.5, 0.5))
    pts, both = viz.stream_seeds(scene, grid, "SELECTED", 3, 0.5, seeds)
    assert both and len(pts) == 3
    pts, _ = viz.stream_seeds(scene, grid, "SELECTED", 100, 0.5, seeds)
    assert len(pts) == 8
    for f in ("xmin", "xmax", "ymin", "ymax"):
        setattr(scene.flowlab, "bc_" + f, "WALL")
    pts, both = viz.stream_seeds(scene, grid, "INLET", 10, 0.5)  # no inlet: random seeds
    assert both and len(pts) == 10


def test_streamline_operator_reports_when_nothing_is_traced(scene):
    grid = make_result(scene, save=False)
    grid.fields["U"][...] = 0.0
    results.save(scene, grid)
    assert viz.add_streamlines(scene) is None
    assert bpy.ops.flowlab.add_streamlines() == {"CANCELLED"}


# ------------------------------------------------------------- surface maps
def test_surface_map_samples_next_to_the_surface_and_clear_restores(scene):
    make_result(scene, block=False)
    src = box("Facade", (5, 4, 1.5), (2, 2, 3))
    scene.flowlab.field = "P"
    m = viz.add_surface_map(scene, src, bpy.context.evaluated_depsgraph_get())
    assert m.name == "Facade_FL_map" and src.hide_get() and m.flowlab_viz.source == "Facade"
    assert values(m).max() > values(m).min()
    viz.add_legend(scene)
    viz.add_slice(scene, "Z", 0.5)
    rose = bpy.data.objects.new("Rose", bpy.data.meshes.new("Rose"))
    scene.collection.objects.link(rose)
    rose.flowlab_viz.kind = "ROSE"
    viz.clear(scene)
    left = {o.name for o in scene.objects}
    assert left == {"Facade", "Rose"} and not src.hide_get()


def test_surface_samples_are_pushed_out_of_solids(scene):
    grid = make_result(scene, block=False, save=False)
    grid.solid[3:7, 2:6, 0:4] = True
    results.save(scene, grid)
    src = box("Inside", (5, 4, 1.0), (2, 2, 2))
    m = viz.add_surface_map(scene, src, bpy.context.evaluated_depsgraph_get())
    samples = viz.sample_points(m)
    assert (~grid.solid_at(samples)).mean() > 0.5


def test_surface_samples_give_up_deep_inside_a_solid(scene):
    grid = make_result(scene, block=False, save=False)
    grid.solid[...] = True
    results.save(scene, grid)
    src = box("Buried", (5, 4, 1.0), (1, 1, 1))
    m = viz.add_surface_map(scene, src, bpy.context.evaluated_depsgraph_get())
    assert grid.solid_at(viz.sample_points(m)).all()


def test_clear_copes_with_a_deleted_source_and_foreign_data(scene):
    make_result(scene, block=False)
    src = box("Gone", (5, 4, 1.5), (2, 2, 3))
    viz.add_surface_map(scene, src, bpy.context.evaluated_depsgraph_get())
    bpy.data.objects.remove(src)
    cam = bpy.data.objects.new("Cam", bpy.data.cameras.new("Cam"))
    scene.collection.objects.link(cam)
    cam.flowlab_viz.kind = "SLICE"
    viz.clear(scene)
    assert len(scene.objects) == 0 and "Cam" in bpy.data.cameras


def test_rebuild_ignores_objects_that_are_not_visualisations(scene):
    make_result(scene)
    plain = box("Plain", (0, 0, 0), (1, 1, 1))
    viz.rebuild_object(scene, plain)
    assert len(plain.data.vertices) == 8


def test_clear_removes_orphan_curves_and_keeps_shared_data(scene):
    make_result(scene)
    viz.add_slice(scene, "Z", 0.5)
    shared = bpy.data.objects.new("Twin", bpy.data.objects["FL_Slice_Z"].data)
    scene.collection.objects.link(shared)
    viz.add_legend(scene)
    viz.clear(scene)
    assert "FL_Legend_title" not in bpy.data.curves and shared.data is not None


# ------------------------------------------------------------------ refresh
def test_refresh_rebuild_and_missing_results(scene):
    viz.refresh(scene)  # no result: nothing happens
    obj = bpy.data.objects.new("Lonely", bpy.data.meshes.new("Lonely"))
    scene.collection.objects.link(obj)
    obj.flowlab_viz.kind = "SLICE"
    viz.rebuild_object(scene, obj)
    assert len(obj.data.vertices) == 0
    make_result(scene)
    sl = viz.add_slice(scene, "Z", 0.5)
    ln = viz.add_streamlines(scene)
    viz.add_legend(scene)
    other = bpy.data.objects.new("Other", bpy.data.meshes.new("Other"))
    scene.collection.objects.link(other)
    other.flowlab_viz.kind = "ROSE"
    scene.flowlab.field = "UX"
    viz.refresh(scene)
    assert values(sl).max() == pytest.approx(2.0, abs=1e-3) and len(values(ln))


# ---------------------------------------------------------------- probes
def test_probe_values(scene):
    p = bpy.data.objects.new("P", None)
    scene.collection.objects.link(p)
    assert viz.probe_values(scene, p) is None
    make_result(scene)
    p.location = (1, 1, 1)
    bpy.context.view_layer.update()
    text = viz.probe_values(scene, p)
    assert "|U| 2.00 m/s" in text and "Pa" in text and "°C" in text
    p.location = (50, 1, 1)
    bpy.context.view_layer.update()
    assert viz.probe_values(scene, p) == "outside the domain"
    p.location = (4.5, 3.5, 0.5)
    bpy.context.view_layer.update()
    assert viz.probe_values(scene, p) == "inside a solid"
    grid = make_result(scene, thermal=False, save=False)
    del grid.fields["p"]
    results.save(scene, grid)
    p.location = (1, 1, 1)
    bpy.context.view_layer.update()
    assert viz.probe_values(scene, p).count("  ") == 1  # speed and vector only


# ---------------------------------------------------------------- operators
def test_operators_need_results(scene):
    assert not bpy.ops.flowlab.add_slice.poll()
    make_result(scene)
    assert bpy.ops.flowlab.add_slice.poll()


def test_viz_operators(scene):
    make_result(scene, block=False)
    st = scene.flowlab
    st.slice_axis, st.slice_pos = "Y", 0.5
    assert bpy.ops.flowlab.add_slice() == {"FINISHED"}
    assert bpy.context.view_layer.objects.active.name == "FL_Slice_Y"
    assert bpy.ops.flowlab.add_arrows() == {"FINISHED"}
    st.stream_count = 5
    assert bpy.ops.flowlab.add_streamlines() == {"FINISHED"}
    assert bpy.ops.flowlab.legend() == {"FINISHED"}
    assert bpy.ops.flowlab.refresh() == {"FINISHED"}
    select_only()
    with pytest.raises(RuntimeError, match="Select one or more mesh objects"):
        bpy.ops.flowlab.surface_map()
    wall = box("Wall", (5, 4, 1), (1, 1, 1))
    select_only(wall)
    assert bpy.ops.flowlab.surface_map() == {"FINISHED"}
    assert bpy.ops.flowlab.clear() == {"FINISHED"}
    assert not [o for o in scene.objects if o.flowlab_viz.kind != "NONE"]


def test_z0_preset_updates_z0(scene):
    scene.flowlab.z0_preset = "0.03"
    assert scene.flowlab.z0 == pytest.approx(0.03)
