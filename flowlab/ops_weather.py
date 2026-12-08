"""Weather operators: analyse EPW/CSV files, apply a scenario, draw a wind rose."""
import math
import os

import bpy
import numpy as np
from bpy.props import EnumProperty
from bpy.types import Operator

from . import viz
from .core import colormap, weather

_data = {}
_summary = {}


def load_data(scene):
    path = bpy.path.abspath(scene.flowlab.weather_path)
    if not path or not os.path.isfile(path):
        raise FileNotFoundError("Choose a valid EPW or CSV file")
    key = (path, os.path.getmtime(path))
    if key not in _data:
        _data.clear()
        _data[key] = weather.load(path)
    return _data[key]


def analyse(scene):
    st = scene.flowlab
    data = load_data(scene)
    mask = weather.select(data, st.month_from, st.month_to, st.hour_from, st.hour_to)
    s = weather.summary(data, mask)
    if s is None:
        raise ValueError("No records in the chosen period")
    _summary[scene.name] = s
    meta = data.get("meta", {})
    st.weather_info = f"{os.path.basename(meta.get('city', '') or '')} · {s['records']} records"
    st.w_records = s["records"]
    st.w_prev_dir = s["prevailing_dir"]
    st.w_prev_freq = s["prevailing_freq"]
    st.w_prev_speed = s["prevailing_speed"]
    st.w_mean_speed = s["mean_speed"]
    st.w_p90 = s["p90"]
    st.w_mean_temp = 0.0 if math.isnan(s["mean_temp"]) else s["mean_temp"]
    st.w_max_temp = 0.0 if math.isnan(s["max_temp"]) else s["max_temp"]
    return s


class FLOWLAB_OT_weather_analyse(Operator):
    bl_idname = "flowlab.weather_analyse"
    bl_label = "Analyse weather"
    bl_description = "Read the weather file and compute the wind rose of the period"

    def execute(self, context):
        try:
            s = analyse(context.scene)
        except (OSError, ValueError, IndexError) as e:
            self.report({"ERROR"}, str(e))
            return {"CANCELLED"}
        self.report({"INFO"}, f"Prevailing {s['prevailing_dir']:.0f}° ({100 * s['prevailing_freq']:.0f}%)")
        return {"FINISHED"}


class FLOWLAB_OT_weather_apply(Operator):
    bl_idname = "flowlab.weather_apply"
    bl_label = "Use in simulation"
    bl_description = "Copy wind direction, speed and temperature to the simulation"
    bl_options = {"REGISTER", "UNDO"}
    mode: EnumProperty(items=[
        ("PREVAILING", "Prevailing wind", "Prevailing direction with its mean speed"),
        ("P90", "Strong wind (P90)", "Prevailing direction with the 90th percentile speed"),
        ("HOT", "Hot", "Prevailing direction, mean speed and maximum temperature"),
    ], default="PREVAILING")

    def execute(self, context):
        st = context.scene.flowlab
        if st.w_records == 0:
            self.report({"ERROR"}, "Analyse a weather file first")
            return {"CANCELLED"}
        st.wind_dir = st.w_prev_dir
        st.wind_speed = st.w_p90 if self.mode == "P90" else st.w_prev_speed
        st.ref_height = 10.0  # meteorological stations measure at 10 m
        st.ambient_temp = st.w_max_temp if self.mode == "HOT" else st.w_mean_temp
        if st.domain is not None and st.align_to_wind:
            bpy.ops.flowlab.create_domain()
        return {"FINISHED"}


def build_rose(scene, table, radius, center):
    nsec, nb = table.shape
    width = 360.0 / nsec
    total = table.sum(axis=1).max() or 1.0
    cols = colormap.apply(np.arange(nb), 0, nb - 1, "TURBO")
    verts, faces, colors = [], [], []
    for s in range(nsec):
        a0 = math.radians(s * width - width * 0.45)
        a1 = math.radians(s * width + width * 0.45)
        cum = 0.0
        for b in range(nb):
            f = table[s, b]
            if f <= 0:
                continue
            r0, r1 = cum / total * radius, (cum + f) / total * radius
            cum += f
            arc = np.linspace(a0, a1, 5)
            ring = [(r1 * math.sin(a), r1 * math.cos(a), 0.0) for a in arc]
            ring += [(r0 * math.sin(a), r0 * math.cos(a), 0.0) for a in arc[::-1]]
            base = len(verts)
            verts += ring
            faces.append(list(range(base, base + len(ring))))
            colors += [cols[b]] * len(ring)
    me = bpy.data.meshes.new("FL_WindRose")
    me.from_pydata(verts, [], faces)
    a = me.color_attributes.new(viz.A_COLOR, "FLOAT_COLOR", "POINT")
    a.data.foreach_set("color", np.asarray(colors, dtype=np.float32).ravel())
    me.materials.append(viz.result_material())
    obj = bpy.data.objects.new("FL_WindRose", me)
    viz.collection(scene).objects.link(obj)
    obj.location = center
    obj.flowlab_viz.kind = "ROSE"
    cu = bpy.data.curves.new("FL_WindRose_N", "FONT")
    cu.body = "N"
    cu.size = radius * 0.15
    cu.align_x = "CENTER"
    t = bpy.data.objects.new("FL_WindRose_N", cu)
    viz.collection(scene).objects.link(t)
    t.parent = obj
    t.location = (0, radius * 1.08, 0)
    return obj


class FLOWLAB_OT_wind_rose(Operator):
    bl_idname = "flowlab.wind_rose"
    bl_label = "Draw wind rose"
    bl_description = "Create a 3D wind rose (petal = where the wind comes from, colour = speed)"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        scene = context.scene
        s = _summary.get(scene.name)
        if s is None:
            try:
                s = analyse(scene)
            except (OSError, ValueError) as e:
                self.report({"ERROR"}, str(e))
                return {"CANCELLED"}
        dom = scene.flowlab.domain
        if dom is not None:
            radius = 0.25 * max(dom.dimensions)
            center = dom.matrix_world.translation.copy()
            center.z -= dom.dimensions.z / 2
        else:
            radius, center = 10.0, scene.cursor.location.copy()
        build_rose(scene, s["table"], radius, center)
        return {"FINISHED"}


CLASSES = (FLOWLAB_OT_weather_analyse, FLOWLAB_OT_weather_apply, FLOWLAB_OT_wind_rose)
