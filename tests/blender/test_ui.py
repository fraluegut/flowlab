"""Sidebar panels in every state, add-on registration and the Spanish translation."""
import types

import bpy
import pytest
from helpers import box, draw, make_result, select_only

import flowlab
from flowlab import results, translations, ui


def ctx(scene, active=None):
    return types.SimpleNamespace(scene=scene, active_object=active)


def test_domain_panel(scene):
    st = scene.flowlab
    lay = draw(ui.FLOWLAB_PT_domain, ctx(scene))
    assert "flowlab.create_domain" in lay.operators() and not lay.texts()
    select_only(box("B", (0, 0, 1), (2, 2, 2)))
    bpy.ops.flowlab.create_domain()
    st.show_bc = True
    lay = draw(ui.FLOWLAB_PT_domain, ctx(scene))
    assert any(t.endswith("m") and "×" in t for t in lay.texts()) and "bc_zmax" in lay.props()
    st.domain = bpy.data.objects.new("NotAMesh", None)
    assert draw(ui.FLOWLAB_PT_domain, ctx(scene)).texts() == []


def test_objects_panel_for_every_role(scene):
    assert "flowlab.add_probe" in draw(ui.FLOWLAB_PT_objects, ctx(scene)).operators()
    obj = box("Thing", (0, 0, 0), (1, 1, 1))
    p = obj.flowlab
    p.role = "OBSTACLE"
    assert "closed" in draw(ui.FLOWLAB_PT_objects, ctx(scene, obj)).props()
    p.role = "HEATER"
    lay = draw(ui.FLOWLAB_PT_objects, ctx(scene, obj))
    assert "temperature" in lay.props() and "Enable 'Thermal' in Wind & climate" in lay.texts()
    p.heat_mode, scene.flowlab.thermal = "POWER", True
    lay = draw(ui.FLOWLAB_PT_objects, ctx(scene, obj))
    assert "power" in lay.props() and "refine_level" in lay.props() and len(lay.texts()) == 1
    p.role = "FAN"
    assert {"fan_speed", "fan_axis"} <= set(draw(ui.FLOWLAB_PT_objects, ctx(scene, obj)).props())
    p.role = "PROBE"
    assert "No results" in draw(ui.FLOWLAB_PT_objects, ctx(scene, obj)).texts()
    p.role = "NONE"
    assert draw(ui.FLOWLAB_PT_objects, ctx(scene, obj)).props() == ["role"]
    obj.flowlab_viz.kind = "SLICE"
    assert draw(ui.FLOWLAB_PT_objects, ctx(scene, obj)).props() == []


def test_wind_panel(scene):
    st = scene.flowlab
    for profile, extra in (("LOG", "z0"), ("POWER", "alpha"), ("UNIFORM", None)):
        st.profile = profile
        props = draw(ui.FLOWLAB_PT_wind, ctx(scene)).props()
        assert extra is None or extra in props
    st.w_records, st.weather_info = 10, "x · 10 records"
    lay = draw(ui.FLOWLAB_PT_wind, ctx(scene))
    assert "flowlab.wind_rose" in lay.operators() and any(t.startswith("Prevailing:") for t in lay.texts())


def test_solve_panel(scene):
    st = scene.flowlab
    lay = draw(ui.FLOWLAB_PT_solve, ctx(scene))
    assert "flowlab.run_builtin" in lay.operators() and "mixing" in lay.props()
    st.backend, st.status, st.of_residuals = "OPENFOAM", "Case written", "Ux 1e-3"
    lay = draw(ui.FLOWLAB_PT_solve, ctx(scene))
    assert {"flowlab.of_write", "flowlab.of_run", "flowlab.of_import", "flowlab.open_case"} <= set(lay.operators())
    assert lay.texts() == ["Case written", "Ux 1e-3"]
    st.running = True
    lay = draw(ui.FLOWLAB_PT_solve, ctx(scene))
    assert "flowlab.stop" in lay.operators() and any(c[0] == "progress" for c in lay.calls)
    lay = draw(ui.FLOWLAB_PT_solve, ctx(scene), with_progress=False)  # Blender without layout.progress
    assert not any(c[0] == "progress" for c in lay.calls)


def test_results_panel(scene):
    st = scene.flowlab
    assert draw(ui.FLOWLAB_PT_results, ctx(scene)).texts() == ["No results yet"]
    make_result(scene, thermal=False)
    lay = draw(ui.FLOWLAB_PT_results, ctx(scene))
    texts = lay.texts()
    assert texts[0].endswith("m/s") and texts[-1] == "Backend: BUILTIN · t = 9.5 s"
    assert "stream_height" in lay.props()
    st.field, st.auto_range, st.stream_source = "T", False, "SELECTED"
    lay = draw(ui.FLOWLAB_PT_results, ctx(scene))
    assert "Result has no temperature" in lay.texts() and "vmax" in lay.props()
    assert "stream_height" not in lay.props()
    sl = bpy.data.objects.new("S", bpy.data.meshes.new("S"))
    scene.collection.objects.link(sl)
    sl.flowlab_viz.kind = "SLICE"
    probe = bpy.data.objects.new("Probe", None)
    scene.collection.objects.link(probe)
    probe.flowlab.role = "PROBE"
    grid = results.get(scene)
    grid.meta["time"] = "latest"
    lay = draw(ui.FLOWLAB_PT_results, ctx(scene, sl))
    assert "Probes" in lay.texts() and any(t.startswith("Probe: ") for t in lay.texts())
    assert lay.texts()[-1] == "Backend: BUILTIN · t = ?" and "position" in lay.props()


def test_translation_table():
    d = translations.translation_dict()
    assert d["es"] == d["es_ES"] and d["es"][("*", "1 · Domain")] == "1 · Dominio"
    assert d["es"][("Operator", "Simulate")] == "Simular"
    for (_, en), es in d["es"].items():
        assert en.count("{") == es.count("{"), en  # format fields survive translation


def test_interface_in_spanish():
    view = bpy.context.preferences.view
    old = (view.language, view.use_translate_interface)
    try:
        view.language = "es"
        view.use_translate_interface = True
        if bpy.app.translations.locale not in ("es", "es_ES"):
            pytest.skip("this Blender build has no Spanish locale")
        assert bpy.app.translations.pgettext_iface("3 · Wind & climate") == "3 · Viento y clima"
    finally:
        view.language, view.use_translate_interface = old


def test_unregister_and_register_again(scene):
    flowlab.unregister()
    assert not hasattr(bpy.types.Scene, "flowlab")
    flowlab.register()
    assert hasattr(bpy.types.Scene, "flowlab") and bpy.ops.flowlab.create_domain.poll()
