"""Scene set-up operators: simulation domain, object roles and probes."""
import math

import bpy
import numpy as np
from bpy.props import EnumProperty
from bpy.types import Operator

from . import scene_io
from .core import weather
from .props import ROLE_ITEMS

MESHLIKE = {"MESH", "CURVE", "SURFACE", "META", "FONT"}
PRESETS = {  # upstream, downstream, lateral, top  (multiples of obstacle height H)
    "URBAN": (5.0, 15.0, 5.0, 5.0),
    "COMPACT": (3.0, 8.0, 3.0, 3.0),
    "FIT": (0.0, 0.0, 0.0, 0.0),
}
WIND_BC = {"xmin": "INLET", "xmax": "OUTLET", "ymin": "SLIP", "ymax": "SLIP", "zmin": "WALL", "zmax": "SLIP"}


def _world_bbox_points(objs):
    pts = []
    for o in objs:
        mw = np.array(o.matrix_world)
        bb = np.array([tuple(c) for c in o.bound_box])
        pts.append(bb @ mw[:3, :3].T + mw[:3, 3])
    return np.concatenate(pts) if pts else np.zeros((0, 3))


def _domain_object(scene):
    st = scene.flowlab
    dom = st.domain
    if dom is not None and dom.name in scene.objects:
        return dom
    me = bpy.data.meshes.new("FlowLab_Domain")
    v = [(x, y, z) for z in (-0.5, 0.5) for y in (-0.5, 0.5) for x in (-0.5, 0.5)]
    f = [(0, 2, 3, 1), (4, 5, 7, 6), (0, 1, 5, 4), (2, 6, 7, 3), (0, 4, 6, 2), (1, 3, 7, 5)]
    me.from_pydata(v, [], f)
    dom = bpy.data.objects.new("FlowLab_Domain", me)
    scene.collection.objects.link(dom)
    dom.display_type = "WIRE"
    dom.hide_render = True
    dom.show_axis = True
    dom.show_name = True
    st.domain = dom
    return dom


def fit_domain(scene, objs):
    st = scene.flowlab
    if st.align_to_wind and st.domain_preset != "FIT":
        fx, fy = weather.flow_vector(st.wind_dir)
    else:
        fx, fy = 1.0, 0.0
    axes = np.array([[fx, fy, 0.0], [-fy, fx, 0.0], [0.0, 0.0, 1.0]])
    pts = _world_bbox_points(objs)
    if len(pts) == 0:
        c = np.array(scene.cursor.location)
        pts = np.array([c - (5, 5, 0), c + (5, 5, 5)])
    loc = pts @ axes.T
    lo, hi = loc.min(axis=0), loc.max(axis=0)
    H = max(hi[2] - lo[2], 0.5)
    up, down, side, top = PRESETS[st.domain_preset]
    lo = lo - np.array([up * H, side * H, 0.0])
    hi = hi + np.array([down * H, side * H, top * H])
    size = np.maximum(hi - lo, 0.1)
    center = ((lo + hi) / 2.0) @ axes
    dom = _domain_object(scene)
    dom.location = center
    dom.rotation_mode = "XYZ"
    dom.rotation_euler = (0.0, 0.0, math.atan2(fy, fx))
    dom.scale = size
    bcs = {f: "WALL" for f in WIND_BC} if st.domain_preset == "FIT" else WIND_BC
    for f, v in bcs.items():
        setattr(st, "bc_" + f, v)
    if st.domain_preset == "FIT":
        st.profile = "UNIFORM"
    bpy.context.view_layer.update()
    return dom


class FLOWLAB_OT_create_domain(Operator):
    bl_idname = "flowlab.create_domain"
    bl_label = "Create / fit domain"
    bl_description = ("Create the simulation box around the selected objects "
                      "(or every obstacle) and align it to the wind")
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        scene = context.scene
        st = scene.flowlab
        objs = [o for o in context.selected_objects
                if o.type in MESHLIKE and o != st.domain and o.flowlab_viz.kind == "NONE"]
        for o in objs:
            if o.flowlab.role == "NONE":
                o.flowlab.role = "OBSTACLE"
        if not objs:
            objs = scene_io.role_objects(scene)
        dom = fit_domain(scene, objs)
        _, _, L = scene_io.domain_frame(dom)
        h, shape = scene_io.grid_dims(L, st.resolution)
        self.report({"INFO"}, f"Domain {L[0]:.1f} × {L[1]:.1f} × {L[2]:.1f} m, "
                              f"{shape[0]}×{shape[1]}×{shape[2]} cells of {h:.2f} m")
        return {"FINISHED"}


class FLOWLAB_OT_set_role(Operator):
    bl_idname = "flowlab.set_role"
    bl_label = "Set role"
    bl_description = "Assign the role to the selected objects"
    bl_options = {"REGISTER", "UNDO"}
    role: EnumProperty(items=ROLE_ITEMS)

    def execute(self, context):
        n = 0
        for o in context.selected_objects:
            if o == context.scene.flowlab.domain or o.flowlab_viz.kind != "NONE":
                continue
            o.flowlab.role = self.role
            if self.role == "FAN":
                o.show_axis = True
            n += 1
        self.report({"INFO"}, f"{n} object(s) → {self.role}")
        return {"FINISHED"}


class FLOWLAB_OT_add_probe(Operator):
    bl_idname = "flowlab.add_probe"
    bl_label = "Add probe"
    bl_description = "Create a measurement point at the 3D cursor"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        e = bpy.data.objects.new("FL_Probe", None)
        e.empty_display_type = "SPHERE"
        e.empty_display_size = 0.3
        e.location = context.scene.cursor.location
        e.flowlab.role = "PROBE"
        context.collection.objects.link(e)
        for o in context.selected_objects:
            o.select_set(False)
        e.select_set(True)
        context.view_layer.objects.active = e
        return {"FINISHED"}


CLASSES = (FLOWLAB_OT_create_domain, FLOWLAB_OT_set_role, FLOWLAB_OT_add_probe)
