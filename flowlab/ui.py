"""Sidebar panels: View3D › Sidebar › FlowLab."""
from bpy.app.translations import pgettext_iface as iface_
from bpy.types import Panel

from . import results, scene_io, viz
from .core.grid import FIELD_UNITS


class _Base:
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "FlowLab"


class FLOWLAB_PT_domain(_Base, Panel):
    bl_label = "1 · Domain"

    def draw(self, context):
        st = context.scene.flowlab
        col = self.layout.column(align=True)
        col.prop(st, "domain_preset", text="")
        col.prop(st, "align_to_wind")
        col.operator("flowlab.create_domain", icon="CUBE")
        col.separator()
        col.prop(st, "domain")
        if st.domain is not None:
            try:
                _, _, L = scene_io.domain_frame(st.domain)
                h, sh = scene_io.grid_dims(L, st.resolution)
                col.label(text=f"{L[0]:.1f} × {L[1]:.1f} × {L[2]:.1f} m", icon="INFO")
                col.label(text=iface_("{nx}×{ny}×{nz} = {k}k cells · {h} m").format(
                    nx=sh[0], ny=sh[1], nz=sh[2], k=f"{sh[0] * sh[1] * sh[2] / 1e3:.0f}", h=f"{h:.2f}"))
            except scene_io.FlowLabError:
                pass
        box = self.layout.box()
        box.prop(st, "show_bc", icon="TRIA_DOWN" if st.show_bc else "TRIA_RIGHT", emboss=False)
        if st.show_bc:
            g = box.grid_flow(columns=2, align=True)
            for f in ("xmin", "xmax", "ymin", "ymax", "zmin", "zmax"):
                g.prop(st, "bc_" + f)


class FLOWLAB_PT_objects(_Base, Panel):
    bl_label = "2 · Objects"

    def draw(self, context):
        layout = self.layout
        row = layout.row(align=True)
        for role, icon in (("OBSTACLE", "MESH_CUBE"), ("HEATER", "LIGHT_SUN"), ("FAN", "FORCE_WIND"),
                           ("NONE", "X")):
            row.operator("flowlab.set_role", text="", icon=icon).role = role
        layout.operator("flowlab.add_probe", icon="EMPTY_SINGLE_ARROW")
        obj = context.active_object
        if obj is None or obj == context.scene.flowlab.domain or obj.flowlab_viz.kind != "NONE":
            return
        p = obj.flowlab
        box = layout.box()
        box.label(text=obj.name, icon="OBJECT_DATA")
        box.prop(p, "role")
        if p.role == "OBSTACLE":
            box.prop(p, "closed")
        elif p.role == "HEATER":
            box.prop(p, "heat_mode", expand=True)
            box.prop(p, "temperature" if p.heat_mode == "TEMP" else "power")
            if not context.scene.flowlab.thermal:
                box.label(text="Enable 'Thermal' in Wind & climate", icon="ERROR")
        elif p.role == "FAN":
            box.prop(p, "fan_speed")
            box.prop(p, "fan_axis")
            box.label(text="Closed mesh: air flows through it", icon="INFO")
        if p.role in ("OBSTACLE", "HEATER", "FAN"):
            box.prop(p, "refine_level")
        if p.role == "PROBE":
            val = viz.probe_values(context.scene, obj)
            box.label(text=val or iface_("No results"))


class FLOWLAB_PT_wind(_Base, Panel):
    bl_label = "3 · Wind & climate"

    def draw(self, context):
        st = context.scene.flowlab
        col = self.layout.column(align=True)
        col.prop(st, "wind_dir")
        col.prop(st, "wind_speed")
        col.prop(st, "ref_height")
        col.separator()
        col.prop(st, "profile")
        if st.profile == "LOG":
            col.prop(st, "z0_preset")
            col.prop(st, "z0")
        elif st.profile == "POWER":
            col.prop(st, "alpha")
        col.separator()
        row = col.row(align=True)
        row.prop(st, "thermal", toggle=True, icon="LIGHT_SUN")
        row.prop(st, "ambient_temp")

        box = self.layout.box()
        box.label(text="Weather data (EPW / CSV)", icon="WORLD")
        box.prop(st, "weather_path", text="")
        r = box.row(align=True)
        r.prop(st, "month_from")
        r.prop(st, "month_to")
        r = box.row(align=True)
        r.prop(st, "hour_from")
        r.prop(st, "hour_to")
        box.operator("flowlab.weather_analyse", icon="VIEWZOOM")
        if st.w_records:
            c = box.column(align=True)
            c.label(text=st.weather_info)
            c.label(text=iface_("Prevailing: {d}° ({f}%), {v} m/s").format(
                d=f"{st.w_prev_dir:.0f}", f=f"{100 * st.w_prev_freq:.0f}", v=f"{st.w_prev_speed:.1f}"))
            c.label(text=iface_("Mean {m} m/s · P90 {p} m/s").format(m=f"{st.w_mean_speed:.1f}", p=f"{st.w_p90:.1f}"))
            c.label(text=iface_("Mean T {m} °C · max {x} °C").format(
                m=f"{st.w_mean_temp:.1f}", x=f"{st.w_max_temp:.1f}"))
            r = box.row(align=True)
            r.operator("flowlab.weather_apply", text="Prevailing").mode = "PREVAILING"
            r.operator("flowlab.weather_apply", text="P90").mode = "P90"
            r.operator("flowlab.weather_apply", text="Hot").mode = "HOT"
            box.operator("flowlab.wind_rose", icon="LIGHT_SUN")


class FLOWLAB_PT_solve(_Base, Panel):
    bl_label = "4 · Simulation"

    def draw(self, context):
        st = context.scene.flowlab
        layout = self.layout
        layout.prop(st, "backend", expand=True)
        col = layout.column(align=True)
        col.prop(st, "resolution")
        if st.backend == "BUILTIN":
            col.prop(st, "flow_throughs")
            col.prop(st, "duration")
            col.prop(st, "mixing")
            col.prop(st, "cfl")
            col.prop(st, "average_last")
            col.prop(st, "live_preview")
        else:
            col.prop(st, "of_cell_size")
            col.prop(st, "of_iterations")
            col.prop(st, "of_turbulence")
            col.prop(st, "of_nprocs")
            col.prop(st, "of_case_dir")
        layout.separator()
        if st.running:
            if hasattr(layout, "progress"):
                layout.progress(factor=st.progress, type="BAR", text=f"{100 * st.progress:.0f}%")
            layout.operator("flowlab.stop", icon="CANCEL")
        elif st.backend == "BUILTIN":
            layout.operator("flowlab.run_builtin", icon="PLAY")
        else:
            r = layout.row(align=True)
            r.operator("flowlab.of_write", icon="FILE_NEW")
            r.operator("flowlab.of_run", icon="PLAY")
            r = layout.row(align=True)
            r.operator("flowlab.of_import", icon="IMPORT")
            r.operator("flowlab.open_case", icon="FILE_FOLDER")
        if st.status:
            layout.label(text=st.status)
        if st.backend == "OPENFOAM" and st.of_residuals:
            layout.label(text=st.of_residuals)


class FLOWLAB_PT_results(_Base, Panel):
    bl_label = "5 · Results"

    def draw(self, context):
        scene = context.scene
        st = scene.flowlab
        layout = self.layout
        grid = results.get(scene)
        if grid is None:
            layout.label(text="No results yet", icon="INFO")
            return
        col = layout.column(align=True)
        col.prop(st, "field")
        col.prop(st, "cmap")
        col.prop(st, "auto_range")
        if st.auto_range:
            lo, hi = viz.value_range(scene, grid)
            col.label(text=f"{lo:.3g} … {hi:.3g} {FIELD_UNITS.get(st.field, '')}")
        else:
            r = col.row(align=True)
            r.prop(st, "vmin")
            r.prop(st, "vmax")
        if st.field == "T" and "T" not in grid.fields:
            col.label(text="Result has no temperature", icon="ERROR")

        box = layout.box()
        r = box.row(align=True)
        r.prop(st, "slice_axis", expand=True)
        box.prop(st, "slice_pos")
        r = box.row(align=True)
        r.operator("flowlab.add_slice", icon="MESH_PLANE")
        r.operator("flowlab.add_arrows", icon="FORWARD")
        r = box.row(align=True)
        r.prop(st, "arrow_spacing")
        r.prop(st, "arrow_size")

        box = layout.box()
        box.prop(st, "stream_source")
        r = box.row(align=True)
        r.prop(st, "stream_count")
        r.prop(st, "stream_radius")
        if st.stream_source != "SELECTED":
            box.prop(st, "stream_height")
        box.operator("flowlab.add_streamlines", icon="CURVE_PATH")

        r = layout.row(align=True)
        r.operator("flowlab.surface_map", icon="MOD_UVPROJECT")
        r.operator("flowlab.legend", icon="COLOR")
        r = layout.row(align=True)
        r.operator("flowlab.refresh", icon="FILE_REFRESH")
        r.operator("flowlab.clear", icon="TRASH")

        obj = context.active_object
        if obj is not None and obj.flowlab_viz.kind in ("SLICE", "ARROWS"):
            b = layout.box()
            b.label(text=obj.name, icon="RESTRICT_VIEW_OFF")
            b.prop(obj.flowlab_viz, "axis", expand=True)
            b.prop(obj.flowlab_viz, "position")

        probes = [o for o in scene.objects if o.flowlab.role == "PROBE"]
        if probes:
            b = layout.box()
            b.label(text="Probes", icon="EMPTY_SINGLE_ARROW")
            for p in probes:
                b.label(text=f"{p.name}: {viz.probe_values(scene, p)}")
        m = grid.meta
        t = m.get("time")
        t = f"{t:.1f} s" if isinstance(t, float) else "?"
        layout.label(text=iface_("Backend: {b} · t = {t}").format(b=m.get("backend", "?"), t=t), icon="TIME")


CLASSES = (FLOWLAB_PT_domain, FLOWLAB_PT_objects, FLOWLAB_PT_wind, FLOWLAB_PT_solve, FLOWLAB_PT_results)
