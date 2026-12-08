"""Markov Spodmol cave (Slovenia): fire, seasonal breathing and flooding.

Real geometry: LiDAR scan of the main gallery (1.56 M points, 7 cm),
KarstConduitCatalogue, Racine et al. (2025) Earth Syst. Sci. Data 17, 4671,
doi:10.5194/essd-17-4671-2025. Data CC BY-SA 4.0. Downloaded on the first run
into examples/data/ (not part of this repository).

Run (each scenario on its own or all of them):
    blender -b --factory-startup --python examples/markov_cave.py -- fire
    blender -b --factory-startup --python examples/markov_cave.py -- breathing
    blender -b --factory-startup --python examples/markov_cave.py -- flood
Charts (outside Blender, with matplotlib):
    python3 examples/cave_plots.py

Physical parameters (sources):
  * Cave rock and air at 9 °C: mean annual temperature of the Postojna Karst
    (~9 °C); in caves deep rock ≈ mean annual outside temperature.
  * Air-rock exchange h_c = 3 W/m²K (natural convection, small ΔT).
  * 10 kW hearth (moderate wood fire; Kedar et al. use 6–30 kW at Lazaret).
  * Thornton's rule: 13.1 MJ per kg of O2 consumed (Huggett 1980).
    Cellulose C6H10O5 + 6 O2 -> 6 CO2 + 5 H2O: 1.375 kg CO2 per kg O2.
  * Effective heat of combustion of wood 17.5 MJ/kg; soot yield
    0.015 kg/kg (Tewarson, SFPE Handbook).
  * Visibility S = C / K, K = 8700 m²/kg · ρ_soot, C = 3 (light-reflecting
    sign; Mulholland, as in FDS).
  * Breathing: outside -2 °C (January) and 20 °C (July), Postojna.
  * Flooding: water enters through the mouth at 1 m³/s (stream in spate).
"""
import csv
import json
import math
import os
import sys
import time
import urllib.request

import bpy
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from flowlab import viz
from flowlab.core import colormap
from flowlab.core import pointcloud as pc
from flowlab.core.flood import Flood, bfs_distance, neighbours, reachable
from flowlab.core.grid import FieldGrid
from flowlab.core.solver import RHO, GridSolver

ARGS = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else ["fire", "breathing", "flood"]
DATA = os.path.join(ROOT, "examples", "data", "markov_spodmol")
# every run gets its own folder: earlier results are never overwritten
OUT = os.path.join(ROOT, "examples", "output", "markov_cave", time.strftime("%Y%m%d-%H%M%S"))
os.makedirs(OUT, exist_ok=True)
URL = ("https://raw.githubusercontent.com/tr1813/karstconduitcatalogue-potree/HEAD/"
       "potree/MarkovSpodmol/MainGallery/")
H = 0.5            # m, cell size
T_CAVE = 9.0       # °C
HTC = 3.0          # W/m²K
FIRE_W = 10000.0
O2_RATE = FIRE_W / 13.1e6                  # kg/s consumed
CO2_RATE = 1.375 * O2_RATE                 # kg/s
SOOT_RATE = FIRE_W / 17.5e6 * 0.015        # kg/s
CO2_BG_PPM = 420.0
RES = (1100, 1200)


# ================================================================== data
def download():
    os.makedirs(DATA, exist_ok=True)
    for f in ("metadata.json", "hierarchy.bin", "octree.bin"):
        p = os.path.join(DATA, f)
        if not os.path.exists(p):
            print("downloading", f, "…")
            urllib.request.urlretrieve(URL + f, p)


download()
cloud = pc.read_potree(DATA)
P, NRM, CLS = cloud["points"], cloud["normals"], cloud["classification"]
# in this survey class 1 is the ceiling and class 2 the floor, and the normals
# point into the rock: flip them towards the void (the floor must face up)
CL_CEIL, CL_FLOOR = 1, 2
if NRM[CLS == CL_FLOOR][:, 2].mean() < 0:
    NRM = -NRM
lo = P.min(0) - 2 * H
hi = P.max(0) + 2 * H
SHIFT = np.array([(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, P[:, 2].min()])
shape = tuple(int(s) for s in np.ceil((hi - lo) / H))
t0 = time.time()
air, wall = pc.air_from_points(P - lo, NRM, shape, H, reach=8.0, min_hits=20, orient="void")
# keep the main connected gallery (drops loose bubbles)
flat, NB, IJK = neighbours(air)
_left = np.ones(flat.size, bool)
_best = None
while _left.sum() > (0 if _best is None else _best.sum()):
    _comp = reachable(NB, np.ones(flat.size, bool), [int(np.flatnonzero(_left)[0])])
    _left &= ~_comp
    if _best is None or _comp.sum() > _best.sum():
        _best = _comp
air = np.zeros(shape, bool)
air.ravel()[flat[_best]] = True
flat, NB, IJK = neighbours(air)
print(f"Cave: {air.sum()} air cells = {air.sum() * H**3:.0f} m³ "
      f"(grid {shape}, {time.time() - t0:.1f} s)")


def grid_of(fields):
    return FieldGrid(lo - SHIFT, np.eye(3), H, shape, fields, ~air, {})


def cell_of(ijk):
    return int(np.ravel_multi_index(tuple(ijk), shape))


# mouth: northern end (the highest: the cave slopes down)
north = IJK[np.argmax(IJK[:, 1])]
d_n = np.linalg.norm((IJK - north) * H, axis=1)
opening = np.zeros(shape, bool)
opening.ravel()[flat[d_n < 3.0]] = True

# hearth: "widest" point of the southern half (largest erosion depth)
depth = np.zeros(shape, np.int16)
cur, k = air.copy(), 0
while cur.any():
    k += 1
    depth[cur] = k
    nxt = cur.copy()
    for ax in range(3):
        for s in (1, -1):
            nxt &= np.roll(cur, s, ax)
    cur = nxt
south = IJK[IJK[:, 1] < shape[1] * 0.45]
best = south[np.argmax(depth[tuple(south.T)])]
fi, fj, fk = best
while fk > 0 and air[fi, fj, fk - 1]:
    fk -= 1
FIRE_FLOOR = (fi, fj, fk)
fire = np.zeros(shape, bool)
fire[fi - 1:fi + 2, fj - 1:fj + 2, fk:fk + 1] = True
fire &= air

# cells at breathing height (1.5 m above the floor)
below = np.zeros(shape, bool)
below[:, :, 3:] = ~air[:, :, :-3]
breath = air & below & np.roll(air, 1, 2) & np.roll(air, 2, 2)
dist_fire = bfs_distance(NB, [np.searchsorted(flat, cell_of((fi, fj, fk + 1)))], H)
bc = np.flatnonzero(breath.ravel()[flat])


def probe_at(dist_m):
    i = bc[np.argmin(np.abs(dist_fire[bc] - dist_m))]
    return IJK[i], float(dist_fire[i])


PROBES = {f"{int(d)} m": probe_at(d) for d in (4, 40, 120, 250)}
print("Hearth (cell)", FIRE_FLOOR, " probes:", {k: (v[0].tolist(), round(v[1])) for k, v in PROBES.items()})
with open(os.path.join(OUT, "cave_info.json"), "w") as _fh:
    json.dump({"air_m3": float(air.sum() * H**3), "cells": int(air.sum()), "h": H,
               "fire_cell": [int(x) for x in FIRE_FLOOR],
               "probes": {k: {"ijk": v[0].tolist(), "path_m": v[1]} for k, v in PROBES.items()},
               "entrance_z_m": float((north[2] + 0.5) * H + lo[2] - SHIFT[2])}, _fh, indent=1)


# ================================================================ scene
for o in list(bpy.data.objects):
    bpy.data.objects.remove(o)
scene = bpy.context.scene
scene.render.engine = "CYCLES"
scene.cycles.device = "CPU"
scene.cycles.samples = 8
scene.cycles.use_denoising = False
scene.render.resolution_x, scene.render.resolution_y = RES
scene.view_settings.view_transform = "Standard"
world = bpy.data.worlds.new("World")
world.use_nodes = True
world.node_tree.nodes["Background"].inputs["Color"].default_value = (1, 1, 1, 1)
world.node_tree.nodes["Background"].inputs["Strength"].default_value = 1.0
scene.world = world

rng = np.random.default_rng(0)
keep = rng.random(len(P)) < 0.6
FLOOR = keep & (CLS == CL_FLOOR)
CEIL = keep & (CLS == CL_CEIL)
Pw = P - SHIFT


def point_object(name, sel, radius=0.09):
    me = bpy.data.meshes.new(name)
    me.vertices.add(int(sel.sum()))
    me.vertices.foreach_set("co", Pw[sel].astype(np.float32).ravel())
    obj = bpy.data.objects.new(name, me)
    scene.collection.objects.link(obj)
    me.materials.append(viz.result_material())
    mod = obj.modifiers.new("pts", "NODES")
    ng = bpy.data.node_groups.get("FL_Points")
    if ng is None:
        ng = bpy.data.node_groups.new("FL_Points", "GeometryNodeTree")
        ng.interface.new_socket("Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
        ng.interface.new_socket("Radius", in_out="INPUT", socket_type="NodeSocketFloat")
        ng.interface.new_socket("Material", in_out="INPUT", socket_type="NodeSocketMaterial")
        ng.interface.new_socket("Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
        gi, go = ng.nodes.new("NodeGroupInput"), ng.nodes.new("NodeGroupOutput")
        m2p = ng.nodes.new("GeometryNodeMeshToPoints")
        sm = ng.nodes.new("GeometryNodeSetMaterial")
        ng.links.new(gi.outputs["Geometry"], m2p.inputs["Mesh"])
        ng.links.new(gi.outputs["Radius"], m2p.inputs["Radius"])
        ng.links.new(m2p.outputs["Points"], sm.inputs["Geometry"])
        ng.links.new(gi.outputs["Material"], sm.inputs["Material"])
        ng.links.new(sm.outputs["Geometry"], go.inputs["Geometry"])
    mod.node_group = ng
    for it in ng.interface.items_tree:
        if it.in_out == "INPUT" and it.name == "Radius":
            mod[it.identifier] = radius
        if it.in_out == "INPUT" and it.name == "Material":
            mod[it.identifier] = viz.result_material()
    return obj


floor_obj = point_object("Floor_LiDAR", FLOOR)
ceil_obj = point_object("Ceiling_LiDAR", CEIL)


def color_points(obj, values, vmin, vmax, cmap, gray=None):
    cols = colormap.apply(values, vmin, vmax, cmap)
    if gray is not None:
        cols[gray] = (0.55, 0.55, 0.55, 1.0)
    a = obj.data.color_attributes.get(viz.A_COLOR) or \
        obj.data.color_attributes.new(viz.A_COLOR, "FLOAT_COLOR", "POINT")
    a.data.foreach_set("color", cols.ravel())


def floor_samples():
    """Breathing height (1.5 m above floor points), falling back along the normal."""
    p, n = Pw[FLOOR], NRM[FLOOR]
    g = grid_of({})
    q1 = g.world_to_local(p + np.array([0, 0, 1.5]))
    q2 = g.world_to_local(p + 0.75 * n)
    bad = g.solid_at(q1) | ~g.inside(q1)
    q1[bad] = q2[bad]
    return q1


def ceil_samples():
    g = grid_of({})
    return g.world_to_local(Pw[CEIL] + 0.6 * NRM[CEIL])


Q_FLOOR, Q_CEIL = floor_samples(), ceil_samples()

# orthographic top camera
cam = bpy.data.objects.new("Cam", bpy.data.cameras.new("Cam"))
scene.collection.objects.link(cam)
cam.data.type = "ORTHO"
ext = hi - lo
cam.data.ortho_scale = float(max(ext[0], ext[1])) * 1.22
CX = 28.0  # cave on the left, legend on the right
CY = 14.0  # top margin for the title
cam.location = (CX, CY, 120)
cam.rotation_euler = (0, 0, 0)
cam.data.clip_end = 1000
scene.camera = cam
half_w = cam.data.ortho_scale / 2 * RES[0] / RES[1]
half_h = cam.data.ortho_scale / 2


def text(name, body, loc, size):
    t = bpy.data.objects.get(name)
    if t is None:
        cu = bpy.data.curves.new(name, "FONT")
        t = bpy.data.objects.new(name, cu)
        scene.collection.objects.link(t)
        m = bpy.data.materials.get("Black") or bpy.data.materials.new("Black")
        m.diffuse_color = (0, 0, 0, 1)
        m.use_nodes = True
        m.node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = (0, 0, 0, 1)
        cu.materials.append(m)
    t.data.body = body
    t.data.size = size
    t.location = loc
    return t


def legend(label, vmin, vmax, cmap, fmt="{:.0f}"):
    name = "Legend"
    me = bpy.data.meshes.get(name)
    if me is None:
        me = bpy.data.meshes.new(name)
        obj = bpy.data.objects.new(name, me)
        scene.collection.objects.link(obj)
        me.materials.append(viz.result_material())
    n = 40
    x0, y0 = CX + half_w - 0.10 * 2 * half_w, CY - half_h * 0.80
    w, hgt = 0.035 * 2 * half_w, half_h * 0.6
    ys = np.linspace(y0, y0 + hgt, n + 1)
    verts = np.array([(x, y, 60.0) for y in ys for x in (x0, x0 + w)])
    faces = np.array([[2 * k, 2 * k + 1, 2 * k + 3, 2 * k + 2] for k in range(n)])
    viz.set_mesh(me, verts, faces=faces)
    viz.write_colors(me, np.repeat(np.linspace(vmin, vmax, n + 1), 2), vmin, vmax, cmap)
    s = half_h * 0.035
    text("Leg_max", fmt.format(vmax), (x0 - 2.6 * w, y0 + hgt - s * 0.3, 60), s)
    text("Leg_min", fmt.format(vmin), (x0 - 2.6 * w, y0, 60), s)
    text("Leg_title", label, (x0 - 6.5 * w, y0 - s * 2.4, 60), s)


def title(lines):
    s = half_h * 0.04
    for i, ln in enumerate(lines):
        text(f"Title{i}", ln, (CX - half_w * 0.95, CY + half_h * 0.9 - i * s * 1.5, 60), s * (1.0 if i == 0 else 0.75))
    for i in range(len(lines), 4):
        t = bpy.data.objects.get(f"Title{i}")
        if t:
            t.data.body = ""


# oblique camera: perspective from the south-east, 30° above the horizon
cam_ob = bpy.data.objects.new("CamOblique", bpy.data.cameras.new("CamOblique"))
scene.collection.objects.link(cam_ob)
cam_ob.data.lens = 35
cam_ob.data.shift_x, cam_ob.data.shift_y = 0.10, -0.08  # leaves room for the legend and title
cam_ob.data.clip_end = 3000
_aim = bpy.data.objects.new("Target", None)
scene.collection.objects.link(_aim)
_aim.location = (0.0, 0.0, float(ext[2]) * 0.3)
_fov = 2 * math.atan(cam_ob.data.sensor_width / 2 / cam_ob.data.lens)
_dist = 0.40 * float(np.hypot(ext[0], ext[1])) / math.tan(_fov / 2)
_az, _el = math.radians(25), math.radians(30)  # from the south-south-east
cam_ob.location = (_dist * math.cos(_el) * math.sin(_az), -_dist * math.cos(_el) * math.cos(_az),
                   _dist * math.sin(_el))
_tt = cam_ob.constraints.new("TRACK_TO")
_tt.target = _aim
_tt.track_axis, _tt.up_axis = "TRACK_NEGATIVE_Z", "UP_Y"
OVERLAY = ("Title", "Leg", "Marker_")
# areas of the top render that carry captions (x0, y0, x1, y1 in pixels from top-left)
OVERLAY_BOXES = [(0, 0, RES[0], 150), (870, 680, RES[0], RES[1]), (700, 1090, RES[0], RES[1])]


def _paste_overlays(src_path, dst_path):
    """Copy title and legend from the top-view render onto the oblique one."""
    a = bpy.data.images.load(src_path)
    b = bpy.data.images.load(dst_path)
    w, hgt = a.size
    pa = np.empty(w * hgt * 4, np.float32)
    pb = np.empty(w * hgt * 4, np.float32)
    a.pixels.foreach_get(pa)
    b.pixels.foreach_get(pb)
    pa, pb = pa.reshape(hgt, w, 4), pb.reshape(hgt, w, 4)  # rows bottom-up
    for x0, y0, x1, y1 in OVERLAY_BOXES:
        r0, r1 = hgt - y1, hgt - y0
        pb[r0:r1, x0:x1] = pa[r0:r1, x0:x1]
    b.pixels.foreach_set(pb.ravel())
    b.filepath_raw = dst_path
    b.file_format = "PNG"
    b.save()
    bpy.data.images.remove(a)
    bpy.data.images.remove(b)


def render(path, oblique=True):
    """Top view (current camera); for the top camera also a tilted perspective."""
    scene.render.filepath = path
    bpy.ops.render.render(write_still=True)
    print("  render:", os.path.relpath(path, ROOT))
    if not oblique or scene.camera != cam:
        return
    hidden = [o for o in scene.objects if o.name.startswith(OVERLAY) and not o.hide_render]
    for o in hidden:
        o.hide_render = True
    scene.camera = cam_ob
    p2 = path[:-4] + "_oblique.png"
    scene.render.filepath = p2
    bpy.ops.render.render(write_still=True)
    for o in hidden:
        o.hide_render = False
    scene.camera = cam
    _paste_overlays(path, p2)
    print("  render:", os.path.relpath(p2, ROOT))


def markers(fire_on=False, entrance=True):
    for name in ("Marker_fire", "Marker_mouth"):
        o = bpy.data.objects.get(name)
        if o:
            bpy.data.objects.remove(o)

    def ring(name, ijk, color):
        bpy.ops.mesh.primitive_torus_add(major_radius=4.0, minor_radius=0.6)
        o = bpy.context.active_object
        o.name = name
        c = (np.asarray(ijk) + 0.5) * H + lo - SHIFT
        o.location = (c[0], c[1], 40.0)
        m = bpy.data.materials.new(name)
        m.use_nodes = True
        m.node_tree.nodes["Principled BSDF"].inputs["Emission Color"].default_value = (*color, 1)
        m.node_tree.nodes["Principled BSDF"].inputs["Emission Strength"].default_value = 1.0
        o.data.materials.append(m)
    if fire_on:
        ring("Marker_fire", FIRE_FLOOR, (1.0, 0.2, 0.0))
    if entrance:
        ring("Marker_mouth", north, (0.0, 0.6, 0.1))


ATTRIB = "Geometry: Markov Spodmol, LiDAR, Racine et al. 2025 (ESSD), CC BY-SA 4.0"


# ======================================================= derived physics
def co2_ppm(c):
    return c / RHO * (28.97 / 44.01) * 1e6 + CO2_BG_PPM


def o2_pct(c):
    return 20.95 - c / RHO * (28.97 / 32.0) * 100


def visibility(c):
    return np.minimum(3.0 / np.maximum(8700.0 * c, 1e-9), 30.0)


def exchange_rate(s):
    """Volumetric flow entering the cave through the opening interface (m³/s)."""
    tot = 0.0
    for ax, F in enumerate(s.ax_faces):
        inner = F["kind"] == 0
        l, r, u = F["l"][inner], F["r"][inner], s.fv[ax][inner]
        a = s.uk[l] & s.opening_c[r]   # flow r->l (u<0) enters
        b = s.uk[r] & s.opening_c[l]   # flow l->r (u>0) enters
        tot += float(np.maximum(-u[a], 0).sum() + np.maximum(u[b], 0).sum())
    return tot * H * H


# ================================================================ fire
def scenario_fire():
    print("\n=== Scenario A: 10 kW hearth in the southern chamber ===")
    s = GridSolver(shape, H, ~air, {f: "WALL" for f in ("xmin", "xmax", "ymin", "ymax", "zmin", "zmax")},
                   thermal=True, t_amb=T_CAVE, mixing=0.005, cfl=2.0,
                   heaters=[{"mask": fire, "mode": "POWER", "value": FIRE_W,
                             "emissions": {"co2": CO2_RATE, "o2def": O2_RATE, "soot": SOOT_RATE}}],
                   openings=[{"mask": opening}], wall_temp=T_CAVE, wall_htc=HTC,
                   scalars={"co2": {"background": 0.0}, "o2def": {"background": 0.0},
                            "soot": {"background": 0.0}})
    captures = [120, 300, 600, 1200, 1800]
    rows, next_log, t0 = [], 0.0, time.time()
    markers(fire_on=True)
    for t_cap in captures:
        while s.time < t_cap:
            s.step()
            if s.time >= next_log:
                next_log += 10.0
                row = {"t_s": round(s.time, 1)}
                for name, (ijk, _) in PROBES.items():
                    ci = np.searchsorted(flat, cell_of(ijk))
                    c = s.fc[ci]
                    row[f"T_{name}"] = float(s.T.ravel()[c])
                    row[f"CO2ppm_{name}"] = float(co2_ppm(s.scalars["co2"]["c"].ravel()[c]))
                    row[f"O2pct_{name}"] = float(o2_pct(s.scalars["o2def"]["c"].ravel()[c]))
                    row[f"vis_m_{name}"] = float(visibility(s.scalars["soot"]["c"].ravel()[c]))
                row["co2_in_cave_kg"] = s.total("co2")
                row["co2_emitted_kg"] = CO2_RATE * s.time
                row["heat_to_rock_MJ"] = -s.budget.get("wall_heat_J", 0.0) / 1e6
                row["heat_released_MJ"] = FIRE_W * s.time / 1e6
                rows.append(row)
        snap = s.snapshot()
        g = grid_of(snap)
        tm = int(round(t_cap / 60))
        r = rows[-1]
        print(f"t = {tm:2d} min  max air T {snap['T'][air].max():.0f} °C  "
              f"CO2 at 4 m {r['CO2ppm_4 m']:.0f} ppm  visibility at 4 m {r['vis_m_4 m']:.1f} m  "
              f"({time.time() - t0:.0f} s, {s.steps} steps)")
        # ceiling: visibility in the smoke layer
        ceil_obj.hide_render, floor_obj.hide_render = False, False
        vis_c = visibility(g.scalar("soot", Q_CEIL))
        color_points(ceil_obj, vis_c, 0.0, 30.0, "INFERNO", gray=~np.isfinite(vis_c))
        color_points(floor_obj, np.full(FLOOR.sum(), np.nan), 0, 1, "TURBO", gray=np.ones(FLOOR.sum(), bool))
        legend("Visibility under the ceiling (m)", 0, 30, "INFERNO")
        title([f"10 kW hearth · t = {tm} min", "Smoke: visibility next to the ceiling (S = 3/K)", ATTRIB])
        render(os.path.join(OUT, f"fire_ceiling_smoke_{tm:02d}min.png"))
        # floor: CO2 at breathing height
        ceil_obj.hide_render = True
        ppm = co2_ppm(g.scalar("co2", Q_FLOOR))
        color_points(floor_obj, ppm, CO2_BG_PPM, 2000, "TURBO", gray=~np.isfinite(ppm))
        legend("CO₂ at 1.5 m (ppm)", CO2_BG_PPM, 2000, "TURBO")
        title([f"10 kW hearth · t = {tm} min", "CO₂ 1.5 m above the floor", ATTRIB])
        render(os.path.join(OUT, f"fire_breathing_co2_{tm:02d}min.png"))
    # temperature under the ceiling at the end
    ceil_obj.hide_render = False
    Tc = g.scalar("T", Q_CEIL)
    color_points(ceil_obj, Tc, T_CAVE, T_CAVE + 30, "TURBO", gray=~np.isfinite(Tc))
    color_points(floor_obj, np.full(FLOOR.sum(), np.nan), 0, 1, "TURBO", gray=np.ones(FLOOR.sum(), bool))
    legend("T next to the ceiling (°C)", T_CAVE, T_CAVE + 30, "TURBO")
    title(["10 kW hearth · t = 30 min", "Air temperature next to the ceiling", ATTRIB])
    render(os.path.join(OUT, "fire_ceiling_temperature_30min.png"))
    write_csv("fire_series.csv", rows)
    np.savez_compressed(os.path.join(OUT, "fire_30min.npz"), **{k: v for k, v in snap.items() if k != "p"})
    closeup(g, s)


def closeup(g, s):
    """Oblique view of the hearth chamber with streamlines coloured by T."""
    from flowlab.core import streamlines
    cen = (np.asarray(FIRE_FLOOR) + 0.5) * H
    cand = IJK[np.linalg.norm((IJK - np.asarray(FIRE_FLOOR)) * H, axis=1) < 18]
    seeds = (cand[rng.choice(len(cand), 500, replace=False)] + rng.random((500, 3))) * H
    lines = streamlines.trace(g, seeds, both=True, max_length=60)
    verts = np.concatenate([ln["points"] for ln in lines])
    arc = np.concatenate([ln["arc"] for ln in lines]).astype(np.float32)
    edges, base = [], 0
    for ln in lines:
        n = len(ln["points"])
        idx = np.arange(base, base + n - 1)
        edges.append(np.stack([idx, idx + 1], 1))
        base += n
    me = bpy.data.meshes.new("Streamlines")
    obj = bpy.data.objects.new("Streamlines", me)
    scene.collection.objects.link(obj)
    obj.location = tuple(lo - SHIFT)
    viz.set_mesh(me, verts, edges=np.concatenate(edges))
    viz._attr(me, viz.A_ARC, "FLOAT").data.foreach_set("value", arc)
    viz.write_colors(me, g.scalar("T", verts), T_CAVE, T_CAVE + 30, "TURBO")
    me.materials.append(viz.result_material())
    viz._set_gn(obj, "FlowLab_Tubes", viz._build_tubes, {"Radius": 0.06, "Material": viz.result_material()})
    # grey floor, hidden ceiling, oblique camera
    ceil_obj.hide_render = True
    color_points(floor_obj, np.full(FLOOR.sum(), np.nan), 0, 1, "TURBO", gray=np.ones(FLOOR.sum(), bool))
    for nm in list(bpy.data.objects.keys()):
        if nm.startswith(("Legend", "Leg_", "Title", "Marker")):
            bpy.data.objects[nm].hide_render = True
    c_w = cen + lo - SHIFT
    tgt = bpy.data.objects.new("Target", None)
    scene.collection.objects.link(tgt)
    tgt.location = tuple(c_w + np.array([0, 0, 2.0]))
    cam2 = bpy.data.objects.new("CamChamber", bpy.data.cameras.new("CamChamber"))
    scene.collection.objects.link(cam2)
    cam2.data.lens = 24
    cam2.location = tuple(c_w + np.array([-14.0, -22.0, 20.0]))
    tr = cam2.constraints.new("TRACK_TO")
    tr.target, tr.track_axis, tr.up_axis = tgt, "TRACK_NEGATIVE_Z", "UP_Y"
    scene.camera = cam2
    old = scene.render.resolution_x, scene.render.resolution_y
    scene.render.resolution_x, scene.render.resolution_y = 1400, 900
    scene.cycles.samples = 24
    render(os.path.join(OUT, "fire_chamber_streamlines_30min.png"), oblique=False)
    scene.render.resolution_x, scene.render.resolution_y = old
    scene.cycles.samples = 8
    scene.camera = cam
    for o in (obj, tgt, cam2):
        bpy.data.objects.remove(o)
    for nm in list(bpy.data.objects.keys()):
        if nm.startswith(("Legend", "Leg_", "Title", "Marker")):
            bpy.data.objects[nm].hide_render = False


# ========================================================== breathing
def scenario_breathing():
    print("\n=== Scenario B: seasonal breathing through the mouth ===")
    rows = []
    for season, t_out in (("winter", -2.0), ("summer", 20.0)):
        s = GridSolver(shape, H, ~air, {f: "WALL" for f in ("xmin", "xmax", "ymin", "ymax", "zmin", "zmax")},
                       thermal=True, t_amb=t_out, t_init=T_CAVE, mixing=0.005, cfl=2.0,
                       openings=[{"mask": opening, "T": t_out}], wall_temp=T_CAVE, wall_htc=HTC)
        t0 = time.time()
        next_log = 0.0
        while s.time < 2400:
            s.step()
            if s.time >= next_log:
                next_log += 30.0
                T_air = s._cells(s.T)[s.uk]
                rows.append({"season": season, "t_s": round(s.time, 1), "Q_in_m3s": exchange_rate(s),
                             "T_cave_mean": float(T_air.mean()),
                             "frac_air_changed": float((np.abs(T_air - T_CAVE) > 1.0).mean())})
        r = rows[-1]
        print(f"{season}: outside {t_out} °C · exchange flow {r['Q_in_m3s']:.2f} m³/s · "
              f"{100 * r['frac_air_changed']:.0f}% of the volume with |ΔT| > 1 °C · "
              f"({time.time() - t0:.0f} s, {s.steps} steps)")
        g = grid_of(s.snapshot())
        markers()
        ceil_obj.hide_render = True
        Tf = g.scalar("T", Q_FLOOR)
        color_points(floor_obj, Tf, -2, 20, "COOLWARM", gray=~np.isfinite(Tf))
        legend("T at 1.5 m (°C)", -2, 20, "COOLWARM")
        title([f"Breathing in {season}: outside {t_out:+.0f} °C, rock {T_CAVE:.0f} °C",
               f"t = 40 min · {r['Q_in_m3s']:.2f} m³/s in through the mouth (green ring)", ATTRIB])
        render(os.path.join(OUT, f"breathing_{season}_40min.png"))
    write_csv("breathing_series.csv", rows)


# =========================================================== flooding
def scenario_flood(trap_air=True):
    tag = "sealed" if trap_air else "fissured"
    desc = "sealed rock: the air cannot escape" if trap_air else "fissured rock: the air escapes"
    print(f"\n=== Scenario C: flooding from the mouth (1 m³/s), {desc} ===")
    Qw = 1.0
    # outside spate: the water rises until the mouth is fully submerged
    f = Flood(air, H, opening, max_level=float(IJK[opening.ravel()[flat], 2].max() + 1) * H,
              trap_air=trap_air)
    rows = []
    t0 = time.time()
    for hours in (0.5, 1.0, 2.0, 3.0, 99.0):
        st = f.fill_to(Qw * hours * 3600)
        t_h = st["volume"] / Qw / 3600
        rows.append({"t_h": t_h, "water_m3": st["volume"], "trapped_air_m3": st["trapped_volume"],
                     "level_m": st["level"] + lo[2] - SHIFT[2], "full": st["full"]})
        print(f"t = {t_h:4.2f} h  water {st['volume']:6.0f} m³  trapped air {st['trapped_volume']:5.0f} m³  "
              f"{'(spilling out of the mouth)' if st['full'] else ''}  ({time.time() - t0:.0f} s)")
        wet, trapped = st["wet"], st["trapped"]
        # water depth over each floor point (contiguous wet cells)
        g = grid_of({})
        base = g.world_to_local(Pw[FLOOR])
        idx = np.clip(np.floor(base / H).astype(int), 0, np.asarray(shape) - 1)
        # first wet cell above the point (up to 1.5 m) and contiguous water column
        start = np.full(len(idx), -1)
        for k in range(4):
            kk = np.minimum(idx[:, 2] + k, shape[2] - 1)
            hit = (start < 0) & wet[idx[:, 0], idx[:, 1], kk]
            start[hit] = kk[hit]
        top = start.copy()
        alive = start >= 0
        for _ in range(shape[2]):
            kk = np.minimum(top + 1, shape[2] - 1)
            up = alive & (kk > top) & wet[idx[:, 0], idx[:, 1], kk]
            top[up] = kk[up]
            alive = up
            if not alive.any():
                break
        depth = np.where(start >= 0, (top + 1) * H - base[:, 2], np.nan)
        color_points(floor_obj, depth, 0, 12, "VIRIDIS", gray=~np.isfinite(depth))
        # ceiling: only trapped air pockets (orange)
        qc = np.clip(np.floor(Q_CEIL / H).astype(int), 0, np.asarray(shape) - 1)
        tr = trapped[qc[:, 0], qc[:, 1], qc[:, 2]]
        cols = np.where(tr, 1.0, np.nan)
        color_points(ceil_obj, cols, 0, 1, "INFERNO", gray=None)
        ceil_obj.hide_render = False
        a = ceil_obj.data.color_attributes[viz.A_COLOR]
        c = np.empty(len(cols) * 4, np.float32)
        a.data.foreach_get("color", c)
        c = c.reshape(-1, 4)
        c[tr] = (1.0, 0.45, 0.0, 1.0)
        c[~tr] = (1, 1, 1, 0)
        a.data.foreach_set("color", c.ravel())
        set_alpha_material(ceil_obj)
        markers()
        legend("Water depth (m)", 0, 12, "VIRIDIS", "{:.0f}")
        label = "spilling out of the mouth" if st["full"] else f"{t_h:.1f} h"
        title([f"Flooding from the mouth, 1 m³/s · {label} · {desc}",
               f"Water {st['volume']:.0f} m³ · trapped air (orange) {st['trapped_volume']:.0f} m³", ATTRIB])
        render(os.path.join(OUT, f"flood_{tag}_{'final' if st['full'] else f'{t_h:.1f}h'}.png"))
        if st["full"]:
            break
    write_csv(f"flood_{tag}_series.csv", rows)
    ceil_obj.data.materials[0] = viz.result_material()


def set_alpha_material(obj):
    m = bpy.data.materials.get("FL_Alpha")
    if m is None:
        m = bpy.data.materials.new("FL_Alpha")
        m.use_nodes = True
        nt = m.node_tree
        nt.nodes.clear()
        at = nt.nodes.new("ShaderNodeAttribute")
        at.attribute_name = viz.A_COLOR
        em = nt.nodes.new("ShaderNodeEmission")
        tp = nt.nodes.new("ShaderNodeBsdfTransparent")
        mx = nt.nodes.new("ShaderNodeMixShader")
        out = nt.nodes.new("ShaderNodeOutputMaterial")
        nt.links.new(at.outputs["Color"], em.inputs["Color"])
        nt.links.new(at.outputs["Alpha"], mx.inputs["Fac"])
        nt.links.new(tp.outputs[0], mx.inputs[1])
        nt.links.new(em.outputs[0], mx.inputs[2])
        nt.links.new(mx.outputs[0], out.inputs["Surface"])
    obj.data.materials[0] = m
    for it in obj.modifiers["pts"].node_group.interface.items_tree:
        if it.in_out == "INPUT" and it.name == "Material":
            obj.modifiers["pts"][it.identifier] = m


def write_csv(name, rows):
    if not rows:
        return
    keys = list(rows[0].keys())
    with open(os.path.join(OUT, name), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    print("  data:", os.path.relpath(os.path.join(OUT, name), ROOT))


if "fire" in ARGS:
    scenario_fire()
if "breathing" in ARGS:
    scenario_breathing()
if "flood" in ARGS:
    scenario_flood(trap_air=True)
    scenario_flood(trap_air=False)
print("Done.")
