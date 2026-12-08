"""Pit house in Blender: one .blend per case with the 3D fields from pit_house.py.

Reads the fields saved by examples/pit_house.py (fields/case_X_NNmin.npz) and,
for each case, builds a scene with the house cut in half, a vertical slice along
the ventilator–hearth–hatch axis, flow arrows and 3D streamlines coloured by
temperature. Renders every saved time and saves the .blend (with the FlowLab
add-on you can move the slice, change the field or load another time from
*Results*).

    blender -b --factory-startup --python examples/pit_house_blender.py -- [run_folder]

Without a folder it uses the latest run in examples/output/pit_house/ that has
fields. Output inside that folder:
  blend/pit_house_X.blend (+ blend/flowlab_cache/), render/*.png, render/sheet_X.png
"""
import glob
import math
import os
import re
import subprocess
import sys
import time

import bpy
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import flowlab
from flowlab import results, viz
from flowlab.core.grid import FieldGrid

CY, Z_SIT = 3.0, 0.9          # axis of the house and face height (as in pit_house.py)
T_MIN, T_MAX = 0.0, 30.0      # temperature scale 0–30 °C
ISOTHERMS = None              # list of °C to draw isotherms on the slice (None = no isotherms)
ISO_HIGHLIGHT = (16, 18)      # highlighted isotherms (comfort)
ISO_LABEL_X = (5.9, 5.3, 4.7)  # x (m) where isotherms are labelled, in turn
BLEND_NAME = "pit_house"      # .blend name: <BLEND_NAME>_<case>.blend
V_MAX = 0.6                   # speed scale 0–0.6 m/s
RES = (1280, 720)
SAMPLES = 32
PARALLEL = 3                  # Blender processes at a time


def args():
    a = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    case = None
    if "--case" in a:
        i = a.index("--case")
        case = a[i + 1]
        a = a[:i] + a[i + 2:]
    if a:
        run = os.path.abspath(a[0])
    else:
        runs = sorted(d for d in glob.glob(os.path.join(ROOT, "examples", "output", "pit_house", "*"))
                      if glob.glob(os.path.join(d, "fields", "case_*.npz")))
        if not runs:
            sys.exit("No fields: run python3 examples/pit_house.py first")
        run = runs[-1]
    return run, case


def field_files(run):
    out = {}
    for p in sorted(glob.glob(os.path.join(run, "fields", "case_*_*min.npz"))):
        m = re.search(r"case_(\w)_(\d+)min\.npz$", p)
        out.setdefault(m.group(1), []).append((int(m.group(2)), p))
    return out


# ------------------------------------------------------------------ geometry
def house_mesh(name, solid, h, keep, material, cap_j=None, top=True):
    """Earth surface seen from the air, only in the cells where keep(i, j, k)."""
    air = ~solid
    _nx, ny, nz = solid.shape
    quads = []
    corner = {0: [(0, 0, 0), (0, 1, 0), (0, 1, 1), (0, 0, 1)],
              1: [(0, 0, 0), (0, 0, 1), (1, 0, 1), (1, 0, 0)],
              2: [(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0)]}
    for ax in range(3):
        sl_a = [slice(None)] * 3
        sl_b = [slice(None)] * 3
        sl_a[ax], sl_b[ax] = slice(0, -1), slice(1, None)
        a, b = air[tuple(sl_a)], air[tuple(sl_b)]
        cells = np.argwhere(a != b)              # face between cell c and c+1 along ax
        cells = cells[keep(cells)]
        base = cells.copy()
        base[:, ax] += 1                          # the face lies on the plane of cell c+1
        quads.append((base, ax, a[tuple(cells.T)]))
        for end in (0, -1):                       # air against the domain edge (floor)
            if ax == 2 and end == -1:
                continue                          # the open mouths are at the top
            idx = [slice(None)] * 3
            idx[ax] = end
            c = np.argwhere(air[tuple(idx)])
            c = np.insert(c, ax, solid.shape[ax] - 1 if end else 0, axis=1)
            c = c[keep(c)]
            b = c.copy()
            if end:
                b[:, ax] += 1
            quads.append((b, ax, np.full(len(b), bool(end))))
    if top:
        c = np.argwhere(solid[:, :, -1])
        c = np.column_stack([c, np.full(len(c), nz - 1)])
        c = c[keep(c)]
        b = c.copy()
        b[:, 2] += 1
        quads.append((b, 2, np.zeros(len(b), bool)))
    if cap_j is not None:
        c = np.argwhere(solid[:, cap_j, :])
        c = np.column_stack([c[:, 0], np.full(len(c), cap_j), c[:, 1]])
        quads.append((c, 1, np.ones(len(c), bool)))
    verts = []
    for base, ax, flip in quads:
        cs = np.array(corner[ax])
        pts = base[:, None, :] + cs[None]          # (n, 4, 3) integer corners
        pts[flip] = pts[flip][:, ::-1]
        verts.append(pts.reshape(-1, 3))
    allp = np.concatenate(verts)
    key = (allp[:, 0] * (ny + 2) + allp[:, 1]) * (nz + 2) + allp[:, 2]
    uniq, inv = np.unique(key, return_inverse=True)
    co = np.zeros((len(uniq), 3))
    co[inv] = allp
    faces = inv.reshape(-1, 4)
    me = bpy.data.meshes.new(name)
    me.from_pydata((co * h).tolist(), [], faces.tolist())
    me.update()
    obj = bpy.data.objects.new(name, me)
    bpy.context.scene.collection.objects.link(obj)
    obj.data.materials.append(material)
    return obj


def mat(name, color, rough=0.9, emission=0.0):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    b = m.node_tree.nodes["Principled BSDF"]
    b.inputs["Base Color"].default_value = (*color, 1)
    b.inputs["Roughness"].default_value = rough
    if emission:
        b.inputs["Emission Color"].default_value = (*color, 1)
        b.inputs["Emission Strength"].default_value = emission
    return m


def srgb(hexs):
    c = np.array([int(hexs[i:i + 2], 16) / 255 for i in (1, 3, 5)])
    return tuple(np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4))


def text(name, body, loc, size, rot=(math.pi / 2, 0, 0), parent=None):
    cu = bpy.data.curves.new(name, "FONT")
    o = bpy.data.objects.new(name, cu)
    bpy.context.scene.collection.objects.link(o)
    cu.body, cu.size = body, size
    o.parent = parent
    o.location, o.rotation_euler = loc, rot
    o.data.materials.append(bpy.data.materials.get("Text") or mat("Text", (0.02, 0.02, 0.02)))
    return o


def emission_mat(name, color, strength=1.0):
    m = bpy.data.materials.get(name)
    if m:
        return m
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    nt.nodes.clear()
    e = nt.nodes.new("ShaderNodeEmission")
    e.inputs["Color"].default_value = (*color, 1)
    e.inputs["Strength"].default_value = strength
    o = nt.nodes.new("ShaderNodeOutputMaterial")
    nt.links.new(e.outputs["Emission"], o.inputs["Surface"])
    return m


def callout(body, text_xz, anchor_xz=None, y=CY - 0.05, size=0.12):
    """Label on the slice plane: text on a white background with a leader line to the element."""
    scene = bpy.context.scene
    coll = bpy.data.collections.get("Labels") or bpy.data.collections.new("Labels")
    if scene.collection.children.get(coll.name) is None:
        scene.collection.children.link(coll)
    name = "Label_" + body.split("\n")[0].split(" (")[0]
    cu = bpy.data.curves.new(name, "FONT")
    cu.body, cu.size = body, size
    cu.align_x, cu.align_y = "CENTER", "CENTER"
    t = bpy.data.objects.new(name, cu)
    coll.objects.link(t)
    t.location = (text_xz[0], y - 0.02, text_xz[1])
    t.rotation_euler = (math.radians(90), 0, 0)
    t.data.materials.append(emission_mat("Label_text", (0.0, 0.0, 0.0)))
    bpy.context.view_layer.update()
    w, hgt = t.dimensions.x + 0.08, t.dimensions.y + 0.06
    bg = bpy.data.objects.new(name + "_bg", bpy.data.meshes.new(name + "_bg"))
    bg.data.from_pydata([(-w / 2, 0, -hgt / 2), (w / 2, 0, -hgt / 2), (w / 2, 0, hgt / 2), (-w / 2, 0, hgt / 2)],
                        [], [(0, 1, 2, 3)])
    bg.location = (text_xz[0], y - 0.01, text_xz[1] - 0.012 * (body.count("\n") == 0))
    bg.data.materials.append(emission_mat("Label_bg", (1.0, 1.0, 1.0), 0.9))
    coll.objects.link(bg)
    if anchor_xz is not None:
        lc = bpy.data.curves.new(name + "_leader", "CURVE")
        lc.dimensions = "3D"
        lc.bevel_depth = 0.008
        sp = lc.splines.new("POLY")
        sp.points.add(1)
        sp.points[0].co = (text_xz[0], y, text_xz[1], 1)
        sp.points[1].co = (anchor_xz[0], y, anchor_xz[1], 1)
        ln = bpy.data.objects.new(name + "_leader", lc)
        ln.data.materials.append(emission_mat("Label_text", (0.0, 0.0, 0.0)))
        coll.objects.link(ln)
        bpy.ops.mesh.primitive_uv_sphere_add(radius=0.035, location=(anchor_xz[0], y, anchor_xz[1]))
        dot = bpy.context.active_object
        dot.name = name + "_dot"
        dot.data.materials.append(emission_mat("Label_text", (0.0, 0.0, 0.0)))
        for c in dot.users_collection:
            c.objects.unlink(dot)
        coll.objects.link(dot)


def label_house(g, label):
    """Points out each part of the house on the section (x, z) through the axis."""
    h = g.h
    jc = int(CY / h)

    def is_air(x, z):
        return not g.solid[int(x / h), jc, int(z / h)]

    vent = is_air(0.55, 2.0)
    callout("ventilator\n(cold air in)" if vent else "ventilator\nblocked", (1.15, 2.62), (0.55, 2.3))
    if vent:
        callout("tunnel", (1.05, 1.35), (0.95, 0.25))
    callout("hatch (smoke out)", (5.05, 2.62), (3.8, 2.75))
    fire = re.search(r"([\d.]+) kW", label)
    callout(g.meta.get("hearth_label") or f"hearth ({fire.group(1) if fire else 3} kW)", (4.75, 0.38), (3.8, 0.1))
    if not is_air(2.12, 0.3):
        callout("deflector\n(slab)", (2.6, 1.35), (2.12, 0.6))
    else:
        callout("no deflector", (2.6, 1.35), (2.12, 0.3))
    callout("bench\n(measured, 0.9 m)", (5.75, 1.55), (5.75, Z_SIT))
    callout("earth", (6.65, 2.2), None)
    callout("earth roof", (2.4, 2.62), None)
    for o in bpy.data.collections["Labels"].objects:
        o.visible_shadow = False


def clip_front(obj, y_cut):
    """Removes the parts of the streamlines that pass in front of the slice."""
    import bmesh
    bm = bmesh.new()
    bm.from_mesh(obj.data)
    bmesh.ops.delete(bm, geom=[v for v in bm.verts if v.co.y < y_cut], context="VERTS")
    bm.to_mesh(obj.data)
    bm.free()
    obj.data.update()


def camera(name, loc, target=None, ortho=None, lens=30):
    cd = bpy.data.cameras.new(name)
    cam = bpy.data.objects.new(name, cd)
    bpy.context.scene.collection.objects.link(cam)
    cam.location = loc
    if ortho:
        cd.type = "ORTHO"
        cd.ortho_scale = ortho
        cam.rotation_euler = (math.radians(90), 0, 0)
    else:
        cd.lens = lens
        tr = cam.constraints.new("TRACK_TO")
        tr.target = target
        tr.track_axis, tr.up_axis = "TRACK_NEGATIVE_Z", "UP_Y"
    return cam


def _march(F, levels):
    """Marching squares: segments [(level, (x0, z0), (x1, z1))] in cell indices (NaN = solid)."""
    a, b, c, d = F[:-1, :-1], F[1:, :-1], F[1:, 1:], F[:-1, 1:]     # corners (i,k) (i+1,k) (i+1,k+1) (i,k+1)
    out = []
    corners = ((0, 0), (1, 0), (1, 1), (0, 1))
    for lv in levels:
        vals = (a, b, c, d)
        ok = np.isfinite(a) & np.isfinite(b) & np.isfinite(c) & np.isfinite(d)
        for i, k in np.argwhere(ok):
            pts = []
            for e in range(4):
                v0, v1 = vals[e][i, k], vals[(e + 1) % 4][i, k]
                if (v0 >= lv) != (v1 >= lv):
                    f = (lv - v0) / (v1 - v0)
                    (x0, z0), (x1, z1) = corners[e], corners[(e + 1) % 4]
                    pts.append((i + x0 + f * (x1 - x0), k + z0 + f * (z1 - z0)))
            if len(pts) == 2:
                out.append((lv, pts[0], pts[1]))
            elif len(pts) == 4:                   # saddle: joined in pairs
                out += [(lv, pts[0], pts[1]), (lv, pts[2], pts[3])]
    return out


def isotherm_objects(g, jc, y):
    """Isotherms of slice j = jc as curves (black; the comfort ones green and thicker) with their value."""
    h = g.h
    T = np.array(g.fields["T"][:, jc, :], dtype=np.float64)
    T[g.solid[:, jc, :]] = np.nan
    objs = []
    lv = [v for v in ISOTHERMS if np.nanmin(T) < v < np.nanmax(T)]
    segs = _march(T, lv)
    for v in lv:
        sv = [(p, q) for l, p, q in segs if l == v]
        if not sv:
            continue
        hi = v in ISO_HIGHLIGHT
        cu = bpy.data.curves.new(f"Isotherm_{v}", "CURVE")
        cu.dimensions = "3D"
        cu.bevel_depth = 0.014 if hi else 0.007
        for p, q in sv:                      # cell (i, k) centred at (i + 0.5) h
            sp = cu.splines.new("POLY")
            sp.points.add(1)
            sp.points[0].co = ((p[0] + 0.5) * h, y, (p[1] + 0.5) * h, 1)
            sp.points[1].co = ((q[0] + 0.5) * h, y, (q[1] + 0.5) * h, 1)
        o = bpy.data.objects.new(f"Isotherm_{v}", cu)
        bpy.context.scene.collection.objects.link(o)
        col = (0.05, 0.6, 0.2) if hi else (0.02, 0.02, 0.02)
        o.data.materials.append(emission_mat("Iso_comfort" if hi else "Iso", col))
        o.visible_shadow = False
        objs.append(o)
        # label on the line, at staggered x so they do not overlap
        x_t = (ISO_LABEL_X[lv.index(v) % len(ISO_LABEL_X)]) / h - 0.5
        p = min((pt for s_ in sv for pt in s_), key=lambda pt: abs(pt[0] - x_t))
        t = text(f"Iso_txt_{v}", f"{v} °C", ((p[0] + 0.5) * h - 0.15, y - 0.01, (p[1] + 0.5) * h + 0.03), 0.1)
        t.data.materials.clear()
        t.data.materials.append(emission_mat("Iso_comfort_txt", (0.0, 0.22, 0.05)) if hi else emission_mat("Iso", col))
        objs.append(t)
    return objs


# ------------------------------------------------------------------ one case
def build_case(run, key, files):
    t0 = time.time()
    scene = bpy.context.scene
    scene.name = f"Case_{key}"
    for o in list(bpy.data.objects):
        bpy.data.objects.remove(o)
    flowlab.register()
    st = scene.flowlab
    grids = [(m, FieldGrid.load(p), p) for m, p in files]
    g0 = grids[-1][1]
    _nx, ny, _nz = g0.shape
    h = g0.h
    LX, LY, LZ = g0.extent
    jc = int(CY / h)
    label = g0.meta.get("description", "")

    earth = mat("Earth", srgb("#c8b99c"))
    cut = mat("Earth_cut", srgb("#8a7556"))
    house_mesh("House_back_half", g0.solid, h, lambda c: c[:, 1] >= jc, earth)
    house_mesh("House_cut", g0.solid, h, lambda c: np.zeros(len(c), bool), cut, cap_j=jc, top=False)
    front = house_mesh("House_front_half", g0.solid, h, lambda c: c[:, 1] < jc, earth)
    front.hide_render = True
    front.hide_viewport = True
    bpy.ops.mesh.primitive_cylinder_add(radius=0.2, depth=0.12, location=(3.8, CY, 0.06))
    fire = bpy.context.active_object
    fire.name = "Hearth"
    fire.data.materials.append(mat("Flame", (1.0, 0.3, 0.04), emission=6.0))
    label_house(g0, label)

    # scene, light and cameras
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.samples = SAMPLES
    scene.cycles.use_denoising = True
    scene.render.resolution_x, scene.render.resolution_y = RES
    scene.view_settings.view_transform = "Standard"
    world = bpy.data.worlds.new("World")
    world.use_nodes = True
    world.node_tree.nodes["Background"].inputs["Color"].default_value = (0.92, 0.92, 0.94, 1)
    world.node_tree.nodes["Background"].inputs["Strength"].default_value = 0.8
    scene.world = world
    sun = bpy.data.objects.new("Sun", bpy.data.lights.new("Sun", "SUN"))
    scene.collection.objects.link(sun)
    sun.data.energy = 2.5
    sun.rotation_euler = (math.radians(50), math.radians(-20), math.radians(-30))
    center = bpy.data.objects.new("Centre", None)
    scene.collection.objects.link(center)
    center.location = (3.6, CY + 0.4, 0.7)
    cam_sec = camera("Cam_section", (LX / 2 - 0.75, -10.0, LZ / 2 + 0.3), ortho=LX * 1.3)
    cam_3d = camera("Cam_3D", (0.2, -3.9, 4.3), target=center, lens=20)
    bpy.context.view_layer.update()
    # captions attached to each camera (camera-local coordinates)
    titles = {cam_sec: text("Caption_section", "", (-LX * 0.56, 1.95, -1.0), 0.2, (0, 0, 0), cam_sec),
              cam_3d: text("Caption_3D", "", (-0.86, 0.43, -1.0), 0.04, (0, 0, 0), cam_3d)}

    # results: the last time as the result saved with the .blend
    results.set_live(scene, g0)
    st.auto_range = False
    st.field, st.cmap = "T", "COOLWARM"
    st.vmin, st.vmax = T_MIN, T_MAX
    pos = (jc + 0.5) / ny
    sl = viz.add_slice(scene, "Y", pos)
    st.arrow_spacing, st.arrow_size = 2, 1.4
    ar = viz.add_arrows(scene, "Y", pos - 0.6 * h / LY)
    viz._set_gn(ar, "FlowLab_Arrows", viz._build_arrows, {"Material": mat("Arrow", (0.02, 0.02, 0.02))})
    leg = viz.add_legend(scene)
    leg_parts = [leg] + [o for o in scene.objects if o.parent == leg]

    def refresh():
        viz.refresh(scene)
        leg.location.x -= 0.75      # legend outside the house, on the left
    # streamline seeds: air in the back half (the front half is cut away)
    air = np.argwhere(~g0.solid)
    air = air[air[:, 1] > jc + 1]
    pick = air[np.random.default_rng(1).choice(len(air), min(170, len(air)), replace=False)]
    seeds = bpy.data.objects.new("Streamline_seeds", bpy.data.meshes.new("Streamline_seeds"))
    seeds.data.from_pydata(((pick + 0.5) * h).tolist(), [], [])
    scene.collection.objects.link(seeds)
    seeds.hide_render = True
    st.stream_source, st.stream_count, st.stream_radius = "SELECTED", 170, 0.09

    out_r = os.path.join(run, "render")
    out_b = os.path.join(run, "blend")
    os.makedirs(out_r, exist_ok=True)
    os.makedirs(out_b, exist_ok=True)
    tiles = []
    stream = None
    iso = []

    def shoot(tag, minute, cam, body):
        scene.camera = cam
        for c, t in titles.items():
            t.data.body = body
            t.hide_render = c is not cam
        for o in leg_parts:
            o.hide_render = cam is not cam_sec
        path = os.path.join(out_r, f"case_{key}_{tag}_{minute:03d}min.png")
        scene.render.filepath = path
        bpy.ops.render.render(write_still=True)
        tiles.append((tag, minute, path))

    for minute, g, _ in grids:
        results.set_live(scene, g)
        clock = g.meta.get("clock")
        when = f"{clock} ({minute // 60}h{minute % 60:02d} since lighting)" if clock else f"{minute} min"
        head = f"Case {key} · {label} · {when}"
        # 1) section: temperature
        sl.hide_render, ar.hide_render = False, True
        if stream:
            stream.hide_render = True
        st.field, st.cmap, st.vmin, st.vmax = "T", "COOLWARM", T_MIN, T_MAX
        refresh()
        for o in iso:
            bpy.data.objects.remove(o)
        iso = isotherm_objects(g, jc, (jc + 0.5) * h - 0.03) if ISOTHERMS else []
        shoot("temperature", minute, cam_sec, head + " · temperature (°C)\nVertical section through the house axis")
        # 2) section: speed with arrows
        ar.hide_render = False
        for o in iso:
            o.hide_render = True
        st.field, st.cmap, st.vmin, st.vmax = "SPEED", "TURBO", 0.0, V_MAX
        refresh()
        shoot("speed", minute, cam_sec, head + " · speed (m/s), arrows = flow\n"
              "Vertical section through the house axis")
        # 3) 3D: streamlines coloured by speed
        if stream:
            bpy.data.objects.remove(stream)
        stream = viz.add_streamlines(scene, seeds)
        clip_front(stream, CY)
        refresh()
        sl.hide_render = ar.hide_render = True
        for o in iso:
            o.hide_render = False
        shoot("streamlines", minute, cam_3d, head + f" · streamlines (colour = speed, 0–{V_MAX} m/s)"
              "\nHouse cut along its axis: the front half of the earth has been removed")
        print(f"  {key} {minute} min rendered ({time.time() - t0:.0f} s)", flush=True)

    # saved state: 3D with streamlines + temperature slice visible
    st.field, st.cmap, st.vmin, st.vmax = "T", "COOLWARM", T_MIN, T_MAX
    refresh()
    sl.hide_render = False
    scene.camera = cam_3d
    for t in titles.values():
        t.data.body = f"Case {key} · {label} · {grids[-1][0]} min"
        t.hide_render = False
    scene["flowlab_fields"] = ";".join(os.path.relpath(p, out_b) for _, _, p in grids)
    contact_sheet(tiles, os.path.join(out_r, f"sheet_{key}.png"))
    results.set_live(scene, None)
    blend = os.path.join(out_b, f"{BLEND_NAME}_{key}.blend")
    bpy.ops.wm.save_as_mainfile(filepath=blend)
    results.save(scene, g0)
    bpy.ops.wm.save_mainfile()
    print(f"{key}: {os.path.relpath(blend, ROOT)} ({time.time() - t0:.0f} s)", flush=True)


def contact_sheet(tiles, path):
    """Rows: temperature, speed, streamlines · columns: times."""
    rows = ["streamlines", "speed", "temperature"]      # pixels go bottom-up
    mins = sorted({m for _, m, _ in tiles})
    th, tw = RES[1] // 2, RES[0] // 2
    sheet = np.ones((th * len(rows), tw * len(mins), 4), np.float32)
    for tag, m, p in tiles:
        img = bpy.data.images.load(p)
        w, hh = img.size
        px = np.array(img.pixels[:], dtype=np.float32).reshape(hh, w, 4)[::2, ::2][:th, :tw]
        bpy.data.images.remove(img)
        r, c = rows.index(tag), mins.index(m)
        sheet[r * th:(r + 1) * th, c * tw:(c + 1) * tw] = px
    img = bpy.data.images.new("sheet", sheet.shape[1], sheet.shape[0], alpha=True)
    img.pixels[:] = sheet.ravel()
    img.filepath_raw = path
    img.file_format = "PNG"
    img.save()


# ------------------------------------------------------------------ main
if __name__ == "__main__":
    run, case = args()
    files = field_files(run)
    if case:
        build_case(run, case, files[case])
    else:
        print("run:", os.path.relpath(run, ROOT), "· cases:", " ".join(files))
        procs, logs = [], os.path.join(run, "blend")
        os.makedirs(logs, exist_ok=True)
        pending = list(files)
        while pending or procs:
            while pending and len(procs) < PARALLEL:
                k = pending.pop(0)
                log = open(os.path.join(logs, f"log_{k}.txt"), "w")  # noqa: SIM115  (closed when the process ends)
                cmd = [bpy.app.binary_path, "-b", "--factory-startup", "--python", os.path.abspath(__file__),
                       "--", run, "--case", k]
                procs.append((k, subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT), log))
            time.sleep(2)
            for item in list(procs):
                k, pr, log = item
                if pr.poll() is not None:
                    log.close()
                    procs.remove(item)
                    print(f"case {k}: {'ok' if pr.returncode == 0 else 'ERROR, see blend/log_' + k + '.txt'}",
                          flush=True)
