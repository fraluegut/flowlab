"""Closed kitchen with a gas burner: how the air warms up and moves.

Run:
    blender -b --factory-startup --python examples/kitchen_fire.py
Output: examples/output/kitchen_fire/<timestamp>/ with one render per time and field,
a summary sheet, a streamline render and kitchen.blend.

Open the saved kitchen.blend with the add-on enabled to explore the result interactively.
"""
import math
import os
import sys
import time

import bpy
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import flowlab
from flowlab import ops_solve, results, scene_io, viz

# every run gets its own folder: earlier results are never overwritten
OUT = os.path.join(ROOT, "examples", "output", "kitchen_fire", time.strftime("%Y%m%d-%H%M%S"))
os.makedirs(OUT, exist_ok=True)
CAPTURE_TIMES = [10, 30, 60, 120]      # s
FIRE_POWER = 2500.0                    # W, a large gas burner
T_AMB = 20.0
RES = (960, 540)

flowlab.register()
scene = bpy.context.scene
st = scene.flowlab
for o in list(bpy.data.objects):
    bpy.data.objects.remove(o)


# ------------------------------------------------------------------ scene
def mat(name, color, emission=0.0):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    bsdf = m.node_tree.nodes["Principled BSDF"]
    bsdf.inputs["Base Color"].default_value = (*color, 1)
    bsdf.inputs["Roughness"].default_value = 0.7
    if emission:
        bsdf.inputs["Emission Color"].default_value = (*color, 1)
        bsdf.inputs["Emission Strength"].default_value = emission
    return m


def box(name, lo, hi, role="NONE", material=None):
    lo, hi = np.array(lo, float), np.array(hi, float)
    bpy.ops.mesh.primitive_cube_add(location=(lo + hi) / 2)
    o = bpy.context.active_object
    o.name = name
    o.scale = (hi - lo) / 2
    bpy.ops.object.transform_apply(scale=True)
    o.flowlab.role = role
    if material:
        o.data.materials.append(material)
    return o


wood = mat("Wood", (0.45, 0.30, 0.18))
white = mat("White", (0.8, 0.8, 0.78))
steel = mat("Steel", (0.35, 0.36, 0.38))
wall = mat("Wall", (0.55, 0.55, 0.52))
flame = mat("Flame", (1.0, 0.35, 0.05), emission=8.0)

# 4 x 3 x 2.6 m kitchen (inside). The walls are the domain boundary.
room = box("Kitchen", (0, 0, 0), (4, 3, 2.6))
box("Worktop", (0.2, 2.4, 0), (3.8, 3.0, 0.9), "OBSTACLE", wood)
box("Hob", (1.6, 2.45, 0.9), (2.4, 2.95, 0.93), "OBSTACLE", steel)
fire = box("Fire", (1.85, 2.55, 0.93), (2.15, 2.85, 1.08), "HEATER", flame)
fire.flowlab.heat_mode = "POWER"
fire.flowlab.power = FIRE_POWER
box("Hood", (1.55, 2.4, 1.85), (2.45, 3.0, 2.05), "OBSTACLE", steel)
box("Table", (1.4, 0.7, 0.70), (2.6, 1.5, 0.76), "OBSTACLE", white)
box("Wall_cabinet", (0.2, 2.65, 1.5), (1.3, 3.0, 2.3), "OBSTACLE", wood)
box("Fridge", (3.2, 2.35, 0), (3.85, 3.0, 1.9), "OBSTACLE", white)

# visible walls (render only: back, left, right, floor)
for name, lo, hi in (("Wall_back", (-0.05, 3.0, 0), (4.05, 3.05, 2.6)),
                     ("Wall_left", (-0.05, 0, 0), (0.0, 3.0, 2.6)),
                     ("Wall_right", (4.0, 0, 0), (4.05, 3.0, 2.6)),
                     ("Floor", (-0.05, -0.05, -0.05), (4.05, 3.05, 0.0))):
    box(name, lo, hi, "NONE", wall)

# domain fitted to the kitchen: walls on every face, no outside wind
for o in scene.objects:
    o.select_set(o == room)
st.domain_preset = "FIT"
bpy.ops.flowlab.create_domain()
room.flowlab.role = "NONE"
room.hide_render = True
room.display_type = "WIRE"
st.thermal = True
st.ambient_temp = T_AMB
st.wind_speed = 0.0
st.resolution = 64
st.mixing = 0.003
st.cfl = 1.5

# ------------------------------------------------------------------ render
scene.render.engine = "CYCLES"
scene.cycles.device = "CPU"
scene.cycles.samples = 24
scene.cycles.use_denoising = True
scene.render.resolution_x, scene.render.resolution_y = RES
scene.render.film_transparent = False
scene.view_settings.view_transform = "Standard"
world = bpy.data.worlds.new("World")
world.use_nodes = True
world.node_tree.nodes["Background"].inputs["Color"].default_value = (0.9, 0.9, 0.92, 1)
world.node_tree.nodes["Background"].inputs["Strength"].default_value = 0.6
scene.world = world

cam_data = bpy.data.cameras.new("Cam")
cam_data.lens = 26
cam = bpy.data.objects.new("Cam", cam_data)
scene.collection.objects.link(cam)
cam.location = (2.0, -4.4, 1.40)
cam.rotation_euler = (math.radians(88), 0, 0)
scene.camera = cam

cu = bpy.data.curves.new("Caption", "FONT")
label = bpy.data.objects.new("Caption", cu)
scene.collection.objects.link(label)
cu.size = 0.16
label.location = (0.0, -0.1, 2.70)
label.rotation_euler = (math.radians(90), 0, 0)
label.data.materials.append(mat("Text", (0.02, 0.02, 0.02)))

# ------------------------------------------------------------------ solver
dg = bpy.context.evaluated_depsgraph_get()
solver, inputs, _ = ops_solve.build_builtin(scene, dg)
sh = inputs["shape"]
print(f"Grid {sh[0]}x{sh[1]}x{sh[2]} = {np.prod(sh)} cells, h = {inputs['h']:.3f} m")

slice_y = 2.70 / 3.0                    # vertical plane through the fire (Y axis)
views = None
frames = []
t0 = time.time()


def show(field, vmin, vmax, arrows):
    st.auto_range = False
    st.field = field
    st.vmin, st.vmax = vmin, vmax
    for o in scene.objects:
        if o.flowlab_viz.kind == "ARROWS":
            o.hide_render = not arrows
            o.hide_viewport = not arrows


for t_cap in CAPTURE_TIMES:
    while solver.time < t_cap:
        solver.step()
    snap = solver.snapshot()
    grid = ops_solve.make_grid(scene, inputs, snap, "BUILTIN", {"time": solver.time})
    results.set_live(scene, grid)
    if views is None:
        s = viz.add_slice(scene, "Y", slice_y)
        st.arrow_spacing = 3
        st.arrow_size = 2.2
        a = viz.add_arrows(scene, "Y", slice_y - 0.04)
        viz._set_gn(a, "FlowLab_Arrows", viz._build_arrows,
                    {"Material": mat("Arrow", (0.03, 0.03, 0.03))})
        viz.add_legend(scene)
    T = snap["T"][~scene_io.all_solid(inputs)]
    speed = np.linalg.norm(snap["U"], axis=-1)
    print(f"t = {solver.time:6.1f} s  mean T {T.mean():5.2f}  max air T {T.max():6.1f}  "
          f"max |U| {speed.max():4.2f} m/s  ({time.time() - t0:.0f} s of compute)")
    for field, rng, arrows, tag in (("T", (T_AMB, T_AMB + 20), False, "temperature"),
                                    ("SPEED", (0.0, 1.0), True, "speed")):
        show(field, *rng, arrows)
        viz.refresh(scene)
        views = True
        name = "Temperature (°C)" if field == "T" else "Air speed (m/s)"
        cu.body = f"t = {t_cap:>3d} s   ·   {name}"
        path = os.path.join(OUT, f"kitchen_{tag}_{t_cap:03d}s.png")
        scene.render.filepath = path
        bpy.ops.render.render(write_still=True)
        frames.append((tag, t_cap, path))
        print("  render:", path)

# last: 3D streamlines coloured by temperature
show("T", T_AMB, T_AMB + 20, False)
for o in scene.objects:
    if o.flowlab_viz.kind == "SLICE":
        o.flowlab_viz.position = 0.98  # slice against the back wall
st.stream_source = "RANDOM"
st.stream_count = 220
st.stream_height = 1.0
st.stream_radius = 0.12
viz.add_streamlines(scene)
viz.refresh(scene)
bpy.data.objects["Wall_right"].hide_render = True
target = bpy.data.objects.new("Centre", None)
scene.collection.objects.link(target)
target.location = (2.0, 1.5, 1.0)
cam.location = (6.6, -3.4, 4.0)
tr = cam.constraints.new("TRACK_TO")
tr.target = target
tr.track_axis, tr.up_axis = "TRACK_NEGATIVE_Z", "UP_Y"
label.location = (0.0, -0.1, 2.75)
cu.body = f"t = {CAPTURE_TIMES[-1]} s · Streamlines (colour = T)"
scene.render.filepath = os.path.join(OUT, "kitchen_streamlines_120s.png")
bpy.ops.render.render(write_still=True)


# ------------------------------------------------------------------ summary sheet
def load_px(path):
    img = bpy.data.images.load(path)
    w, h = img.size
    px = np.array(img.pixels[:], dtype=np.float32).reshape(h, w, 4)
    bpy.data.images.remove(img)
    return px


tiles = {(tag, t): load_px(p) for tag, t, p in frames}
th, tw = RES[1] // 2, RES[0] // 2
rows = ["speed", "temperature"]  # pixels go bottom-up
sheet = np.ones((th * len(rows), tw * len(CAPTURE_TIMES), 4), np.float32)
for r, tag in enumerate(rows):
    for c, t in enumerate(CAPTURE_TIMES):
        px = tiles[(tag, t)][::2, ::2][:th, :tw]
        sheet[r * th:(r + 1) * th, c * tw:(c + 1) * tw] = px
img = bpy.data.images.new("sheet", sheet.shape[1], sheet.shape[0], alpha=True)
img.pixels[:] = sheet.ravel()
img.filepath_raw = os.path.join(OUT, "kitchen_sheet.png")
img.file_format = "PNG"
img.save()

results.set_live(scene, None)
bpy.ops.wm.save_as_mainfile(filepath=os.path.join(OUT, "kitchen.blend"))
results.save(scene, grid)  # cache next to the .blend (flowlab_cache/)
bpy.ops.wm.save_mainfile()
print("Done:", OUT, f"({time.time() - t0:.0f} s)")
