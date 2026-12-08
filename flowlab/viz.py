"""Result visualisation objects: slices, streamlines, arrows, surface maps, legend."""
import math

import bpy
import numpy as np
from bpy.app.translations import pgettext_iface as iface_
from mathutils import Matrix

from . import results
from .core import colormap, streamlines
from .core.grid import FIELD_ITEMS, FIELD_UNITS

COLL = "FlowLab Results"
A_COLOR = "flowlab_color"
A_VALUE = "flowlab_value"
A_SAMPLE = "flowlab_sample"
A_VEC = "flowlab_vec"
A_SCALE = "flowlab_scale"
A_ARC = "flowlab_arc"
AXES = "XYZ"
_range_cache = {}


# ------------------------------------------------------------------ helpers
def collection(scene):
    c = bpy.data.collections.get(COLL)
    if c is None:
        c = bpy.data.collections.new(COLL)
    if scene.collection.children.get(c.name) is None:
        scene.collection.children.link(c)
    return c


def frame_matrix(grid):
    return Matrix(grid.matrix().tolist())


def value_range(scene, grid):
    st = scene.flowlab
    if not st.auto_range:
        return st.vmin, max(st.vmax, st.vmin + 1e-9)
    key = (id(grid), st.field)
    if key not in _range_cache:
        if len(_range_cache) > 32:
            _range_cache.clear()
        _range_cache[key] = grid.value_range(st.field)
    return _range_cache[key]


def set_mesh(mesh, verts, faces=None, edges=None):
    mesh.clear_geometry()
    verts = np.asarray(verts, dtype=np.float32).reshape(-1, 3)
    mesh.vertices.add(len(verts))
    mesh.vertices.foreach_set("co", verts.ravel())
    if edges is not None and len(edges):
        edges = np.asarray(edges, dtype=np.int32).reshape(-1, 2)
        mesh.edges.add(len(edges))
        mesh.edges.foreach_set("vertices", edges.ravel())
    if faces is not None and len(faces):
        faces = np.asarray(faces, dtype=np.int32)
        nf, nc = faces.shape
        mesh.loops.add(nf * nc)
        mesh.loops.foreach_set("vertex_index", faces.ravel())
        mesh.polygons.add(nf)
        mesh.polygons.foreach_set("loop_start", np.arange(0, nf * nc, nc, dtype=np.int32))
    mesh.update(calc_edges=faces is not None)


def _attr(mesh, name, dtype, domain="POINT"):
    a = mesh.attributes.get(name)
    if a is not None and (a.data_type != dtype or a.domain != domain):
        mesh.attributes.remove(a)
        a = None
    if a is None:
        a = mesh.attributes.new(name, dtype, domain)
    return a


def write_colors(mesh, values, vmin, vmax, cmap):
    cols = colormap.apply(values, vmin, vmax, cmap)
    a = mesh.color_attributes.get(A_COLOR)
    if a is not None and (a.data_type != "FLOAT_COLOR" or a.domain != "POINT"):
        mesh.color_attributes.remove(a)
        a = None
    if a is None:
        a = mesh.color_attributes.new(A_COLOR, "FLOAT_COLOR", "POINT")
    a.data.foreach_set("color", cols.ravel())
    mesh.color_attributes.active_color = a
    mesh.attributes.default_color_name = A_COLOR
    _attr(mesh, A_VALUE, "FLOAT").data.foreach_set(
        "value", np.nan_to_num(np.asarray(values, dtype=np.float32), nan=0.0))


def sample_points(obj):
    """Local-frame sample positions of a viz mesh (explicit attribute or vertex coords)."""
    me = obj.data
    n = len(me.vertices)
    out = np.empty(n * 3, dtype=np.float32)
    a = me.attributes.get(A_SAMPLE)
    if a is not None:
        a.data.foreach_get("vector", out)
    else:
        me.vertices.foreach_get("co", out)
    return out.reshape(n, 3)


# ---------------------------------------------------------------- materials
def _emission_material(name):
    mat = bpy.data.materials.get(name)
    if mat is not None:
        return mat
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    attr = nt.nodes.new("ShaderNodeAttribute")
    attr.attribute_name = A_COLOR
    attr.location = (-400, 0)
    emi = nt.nodes.new("ShaderNodeEmission")
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    out.location = (250, 0)
    nt.links.new(attr.outputs["Color"], emi.inputs["Color"])
    nt.links.new(emi.outputs["Emission"], out.inputs["Surface"])
    return mat


def result_material():
    return _emission_material("FlowLab_Result")


def stream_material(spacing):
    """Emission material with pulses travelling downstream (animated by frame)."""
    name = "FlowLab_Stream"
    mat = bpy.data.materials.get(name)
    if mat is None:
        mat = _emission_material(name)
        nt = mat.node_tree
        emi = next(n for n in nt.nodes if n.type == "EMISSION")
        arc = nt.nodes.new("ShaderNodeAttribute")
        arc.attribute_name = A_ARC
        arc.location = (-900, -250)
        sp = nt.nodes.new("ShaderNodeValue")
        sp.name = sp.label = "Spacing"
        sp.location = (-900, -400)
        tm = nt.nodes.new("ShaderNodeValue")
        tm.name = tm.label = "Time"
        tm.location = (-900, -520)
        fc = tm.outputs[0].driver_add("default_value")
        fc.driver.expression = "frame/24"
        div = nt.nodes.new("ShaderNodeMath")
        div.operation = "DIVIDE"
        sub = nt.nodes.new("ShaderNodeMath")
        sub.operation = "SUBTRACT"
        fr = nt.nodes.new("ShaderNodeMath")
        fr.operation = "FRACT"
        pw = nt.nodes.new("ShaderNodeMath")
        pw.operation = "POWER"
        pw.inputs[1].default_value = 4.0
        mad = nt.nodes.new("ShaderNodeMath")
        mad.operation = "MULTIPLY_ADD"
        mad.inputs[1].default_value = 2.5
        mad.inputs[2].default_value = 0.35
        for i, n in enumerate((div, sub, fr, pw, mad)):
            n.location = (-700 + i * 150, -300)
        L = nt.links
        L.new(arc.outputs["Fac"], div.inputs[0])
        L.new(sp.outputs[0], div.inputs[1])
        L.new(div.outputs[0], sub.inputs[0])
        L.new(tm.outputs[0], sub.inputs[1])
        L.new(sub.outputs[0], fr.inputs[0])
        L.new(fr.outputs[0], pw.inputs[0])
        L.new(pw.outputs[0], mad.inputs[0])
        L.new(mad.outputs[0], emi.inputs["Strength"])
    mat.node_tree.nodes["Spacing"].outputs[0].default_value = max(spacing, 1e-3)
    return mat


# ---------------------------------------------------------- geometry nodes
def _gn_group(name, build):
    ng = bpy.data.node_groups.get(name)
    if ng is None:
        ng = bpy.data.node_groups.new(name, "GeometryNodeTree")
        build(ng)
    return ng


def _build_tubes(ng):
    it = ng.interface
    it.new_socket("Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
    s = it.new_socket("Radius", in_out="INPUT", socket_type="NodeSocketFloat")
    s.default_value = 0.1
    it.new_socket("Material", in_out="INPUT", socket_type="NodeSocketMaterial")
    it.new_socket("Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
    N, L = ng.nodes, ng.links
    gi, go = N.new("NodeGroupInput"), N.new("NodeGroupOutput")
    m2c = N.new("GeometryNodeMeshToCurve")
    circ = N.new("GeometryNodeCurvePrimitiveCircle")
    circ.inputs["Resolution"].default_value = 6
    c2m = N.new("GeometryNodeCurveToMesh")
    sm = N.new("GeometryNodeSetMaterial")
    L.new(gi.outputs["Geometry"], m2c.inputs["Mesh"])
    L.new(gi.outputs["Radius"], circ.inputs["Radius"])
    L.new(m2c.outputs["Curve"], c2m.inputs["Curve"])
    L.new(circ.outputs["Curve"], c2m.inputs["Profile Curve"])
    L.new(c2m.outputs["Mesh"], sm.inputs["Geometry"])
    L.new(gi.outputs["Material"], sm.inputs["Material"])
    L.new(sm.outputs["Geometry"], go.inputs["Geometry"])
    for i, n in enumerate((gi, m2c, circ, c2m, sm, go)):
        n.location = (i * 200, 0)


def _build_arrows(ng):
    it = ng.interface
    it.new_socket("Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
    s = it.new_socket("Size", in_out="INPUT", socket_type="NodeSocketFloat")
    s.default_value = 1.0
    it.new_socket("Material", in_out="INPUT", socket_type="NodeSocketMaterial")
    it.new_socket("Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
    N, L = ng.nodes, ng.links
    gi, go = N.new("NodeGroupInput"), N.new("NodeGroupOutput")
    vec = N.new("GeometryNodeInputNamedAttribute")
    vec.data_type = "FLOAT_VECTOR"
    vec.inputs["Name"].default_value = A_VEC
    align = N.new("FunctionNodeAlignRotationToVector")
    align.axis = "Z"
    scl = N.new("GeometryNodeInputNamedAttribute")
    scl.data_type = "FLOAT"
    scl.inputs["Name"].default_value = A_SCALE
    mul = N.new("ShaderNodeMath")
    mul.operation = "MULTIPLY"
    cone = N.new("GeometryNodeMeshCone")
    cone.inputs["Vertices"].default_value = 8
    cone.inputs["Radius Top"].default_value = 0.0
    cone.inputs["Radius Bottom"].default_value = 0.16
    cone.inputs["Depth"].default_value = 1.0
    iop = N.new("GeometryNodeInstanceOnPoints")
    real = N.new("GeometryNodeRealizeInstances")
    sm = N.new("GeometryNodeSetMaterial")
    L.new(gi.outputs["Geometry"], iop.inputs["Points"])
    L.new(cone.outputs["Mesh"], iop.inputs["Instance"])
    L.new(vec.outputs["Attribute"], align.inputs["Vector"])
    L.new(align.outputs["Rotation"], iop.inputs["Rotation"])
    L.new(scl.outputs["Attribute"], mul.inputs[0])
    L.new(gi.outputs["Size"], mul.inputs[1])
    L.new(mul.outputs["Value"], iop.inputs["Scale"])
    L.new(iop.outputs["Instances"], real.inputs["Geometry"])
    L.new(real.outputs["Geometry"], sm.inputs["Geometry"])
    L.new(gi.outputs["Material"], sm.inputs["Material"])
    L.new(sm.outputs["Geometry"], go.inputs["Geometry"])
    for i, n in enumerate((gi, vec, align, scl, mul, cone, iop, real, sm, go)):
        n.location = (i * 180, 0)


def _set_gn(obj, group_name, builder, values):
    ng = _gn_group(group_name, builder)
    mod = obj.modifiers.get("FlowLab")
    if mod is None:
        mod = obj.modifiers.new("FlowLab", "NODES")
    mod.node_group = ng
    for item in ng.interface.items_tree:
        if getattr(item, "in_out", None) == "INPUT" and item.name in values:
            mod[item.identifier] = values[item.name]
    obj.update_tag()


# ----------------------------------------------------------------- objects
def _new_viz(scene, name, kind, grid, mat):
    me = bpy.data.meshes.new(name)
    obj = bpy.data.objects.new(name, me)
    collection(scene).objects.link(obj)
    obj.matrix_world = frame_matrix(grid)
    obj.flowlab_viz.kind = kind
    me.materials.append(mat)
    return obj


def _plane_points(grid, axis, pos, step_cells):
    ai = AXES.index(axis)
    a1, a2 = [a for a in range(3) if a != ai]
    ext, h = grid.extent, grid.h
    n1 = max(int(round(grid.shape[a1] / step_cells)), 1)
    n2 = max(int(round(grid.shape[a2] / step_cells)), 1)
    return ai, a1, a2, ext, h, n1, n2


def build_slice(scene, obj, grid):
    v = obj.flowlab_viz
    ai, a1, a2, ext, h, n1, n2 = _plane_points(grid, v.axis, v.position, 0.5)
    n1, n2 = min(n1, 400), min(n2, 400)
    u = np.linspace(0, ext[a1], n1 + 1)
    w = np.linspace(0, ext[a2], n2 + 1)
    U, W = np.meshgrid(u, w, indexing="ij")
    pts = np.zeros((U.size, 3))
    pts[:, a1], pts[:, a2] = U.ravel(), W.ravel()
    pts[:, ai] = np.clip(v.position * ext[ai], 1e-3 * h, ext[ai] - 1e-3 * h)
    i, j = np.meshgrid(np.arange(n1), np.arange(n2), indexing="ij")
    i, j = i.ravel(), j.ravel()
    s = n2 + 1
    faces = np.stack([i * s + j, (i + 1) * s + j, (i + 1) * s + j + 1, i * s + j + 1], axis=1)
    set_mesh(obj.data, pts, faces=faces)
    obj.matrix_world = frame_matrix(grid)
    recolor(scene, obj, grid)


def build_arrows(scene, obj, grid, spacing, size):
    v = obj.flowlab_viz
    ai, a1, a2, ext, h, _, _ = _plane_points(grid, v.axis, v.position, 1)
    i1 = (np.arange(0, grid.shape[a1], spacing) + 0.5) * h
    i2 = (np.arange(0, grid.shape[a2], spacing) + 0.5) * h
    U, W = np.meshgrid(i1, i2, indexing="ij")
    pts = np.zeros((U.size, 3))
    pts[:, a1], pts[:, a2] = U.ravel(), W.ravel()
    pts[:, ai] = np.clip(v.position * ext[ai], 1e-3 * h, ext[ai] - 1e-3 * h)
    vel = grid.velocity(pts)
    sp = np.linalg.norm(vel, axis=1)
    keep = (~grid.solid_at(pts)) & (sp > 1e-4)
    pts, vel, sp = pts[keep], vel[keep], sp[keep]
    set_mesh(obj.data, pts)
    me = obj.data
    if len(pts):
        _attr(me, A_VEC, "FLOAT_VECTOR").data.foreach_set("vector", vel.astype(np.float32).ravel())
        ref = max(float(np.percentile(sp, 98)), 1e-6)
        _attr(me, A_SCALE, "FLOAT").data.foreach_set("value", np.clip(sp / ref, 0.15, 1.2).astype(np.float32))
    obj.matrix_world = frame_matrix(grid)
    recolor(scene, obj, grid)
    values = {"Size": float(size * h * spacing)}
    if obj.modifiers.get("FlowLab") is None:  # keep a material chosen by the user
        values["Material"] = result_material()
    _set_gn(obj, "FlowLab_Arrows", _build_arrows, values)


def recolor(scene, obj, grid):
    if len(obj.data.vertices) == 0:
        return
    st = scene.flowlab
    vmin, vmax = value_range(scene, grid)
    vals = grid.scalar(st.field, sample_points(obj))
    write_colors(obj.data, vals, vmin, vmax, st.cmap)
    obj.data.update()


def build_legend(scene, obj, grid):
    st = scene.flowlab
    vmin, vmax = value_range(scene, grid)
    L = float(max(grid.extent))
    w, hgt, n = 0.02 * L, 0.3 * L, 32
    x0 = -0.06 * L
    zs = np.linspace(0, hgt, n + 1)
    verts = np.array([(x, 0.0, z) for z in zs for x in (x0, x0 + w)])
    faces = np.array([[2 * k, 2 * k + 1, 2 * k + 3, 2 * k + 2] for k in range(n)])
    set_mesh(obj.data, verts, faces=faces)
    vals = np.repeat(np.linspace(vmin, vmax, n + 1), 2)
    write_colors(obj.data, vals, vmin, vmax, st.cmap)
    obj.matrix_world = frame_matrix(grid)
    label = {k: n_ for k, n_, _ in FIELD_ITEMS}[st.field]
    unit = FIELD_UNITS.get(st.field, "")
    texts = {"max": (f"{vmax:.3g} {unit}", hgt), "min": (f"{vmin:.3g} {unit}", 0.0),
             "title": (label, hgt + 0.05 * L)}
    for key, (body, z) in texts.items():
        name = f"{obj.name}_{key}"
        t = bpy.data.objects.get(name)
        if t is None:
            cu = bpy.data.curves.new(name, "FONT")
            t = bpy.data.objects.new(name, cu)
            collection(scene).objects.link(t)
            t.parent = obj
            t.data.materials.append(_emission_material("FlowLab_Text"))
        t.data.body = body
        t.data.size = 0.025 * L
        t.location = (x0 + 1.4 * w, -0.01 * L, z)
        t.rotation_euler = (math.pi / 2, 0, 0)


def rebuild_object(scene, obj, grid=None):
    grid = grid or results.get(scene)
    if grid is None:
        return
    kind = obj.flowlab_viz.kind
    st = scene.flowlab
    if kind == "SLICE":
        build_slice(scene, obj, grid)
    elif kind == "ARROWS":
        build_arrows(scene, obj, grid, st.arrow_spacing, st.arrow_size)
    elif kind == "LEGEND":
        build_legend(scene, obj, grid)
    elif kind in ("STREAM", "SURFACE"):
        recolor(scene, obj, grid)


def refresh(scene, kinds=("SLICE", "ARROWS", "STREAM", "SURFACE", "LEGEND")):
    grid = results.get(scene)
    if grid is None:
        return
    for obj in list(scene.objects):
        if obj.type == "MESH" and obj.flowlab_viz.kind in kinds:
            rebuild_object(scene, obj, grid)


# ------------------------------------------------------------- creators
def add_slice(scene, axis, position):
    grid = results.get(scene)
    obj = _new_viz(scene, f"FL_Slice_{axis}", "SLICE", grid, result_material())
    obj.flowlab_viz.axis = axis
    obj.flowlab_viz.position = position
    build_slice(scene, obj, grid)
    return obj


def add_arrows(scene, axis, position):
    grid = results.get(scene)
    obj = _new_viz(scene, f"FL_Arrows_{axis}", "ARROWS", grid, result_material())
    obj.flowlab_viz.axis = axis
    obj.flowlab_viz.position = position
    build_arrows(scene, obj, grid, scene.flowlab.arrow_spacing, scene.flowlab.arrow_size)
    return obj


def add_legend(scene):
    grid = results.get(scene)
    old = [o for o in scene.objects if o.flowlab_viz.kind == "LEGEND"]
    if old:
        build_legend(scene, old[0], grid)
        return old[0]
    obj = _new_viz(scene, "FL_Legend", "LEGEND", grid, result_material())
    build_legend(scene, obj, grid)
    return obj


def stream_seeds(scene, grid, source, count, height, active=None):
    st = scene.flowlab
    ext, h = grid.extent, grid.h
    rng = np.random.default_rng(0)
    if source == "SELECTED" and active is not None and active.type == "MESH":
        n = len(active.data.vertices)
        co = np.empty(n * 3)
        active.data.vertices.foreach_get("co", co)
        mw = np.array(active.matrix_world)
        wp = co.reshape(n, 3) @ mw[:3, :3].T + mw[:3, 3]
        pts = grid.world_to_local(wp)
        if len(pts) > count:
            pts = pts[rng.choice(len(pts), count, replace=False)]
        return pts, True
    inlet = next((f for f in ("xmin", "xmax", "ymin", "ymax") if getattr(st, "bc_" + f) == "INLET"), None)
    if source == "INLET" and inlet:
        ax = 0 if inlet[0] == "x" else 1
        lat = 1 - ax
        zmax = max(height * ext[2], 2 * h)
        nl = max(int(round(math.sqrt(count * ext[lat] / zmax))), 1)
        nz = max(int(math.ceil(count / nl)), 1)
        a = (np.arange(nl) + 0.5) / nl * ext[lat]
        z = (np.arange(nz) + 0.5) / nz * zmax
        A, Z = np.meshgrid(a, z, indexing="ij")
        pts = np.zeros((A.size, 3))
        pts[:, lat], pts[:, 2] = A.ravel(), Z.ravel()
        pts[:, ax] = 0.6 * h if inlet.endswith("min") else ext[ax] - 0.6 * h
        return pts, False
    pts = rng.random((count * 4, 3)) * ext
    pts[:, 2] *= height
    pts = pts[~grid.solid_at(pts)][:count]
    return pts, True


def add_streamlines(scene, active=None):
    st = scene.flowlab
    grid = results.get(scene)
    seeds, both = stream_seeds(scene, grid, st.stream_source, st.stream_count, st.stream_height, active)
    lines = streamlines.trace(grid, seeds, both=both)
    if not lines:
        return None
    verts = np.concatenate([ln["points"] for ln in lines])
    arc = np.concatenate([ln["arc"] for ln in lines]).astype(np.float32)
    edges, base = [], 0
    for ln in lines:
        n = len(ln["points"])
        idx = np.arange(base, base + n - 1)
        edges.append(np.stack([idx, idx + 1], axis=1))
        base += n
    obj = _new_viz(scene, "FL_Streamlines", "STREAM", grid, stream_material(8 * grid.h))
    set_mesh(obj.data, verts, edges=np.concatenate(edges))
    _attr(obj.data, A_ARC, "FLOAT").data.foreach_set("value", arc)
    recolor(scene, obj, grid)
    if st.stream_radius > 0:
        _set_gn(obj, "FlowLab_Tubes", _build_tubes,
                {"Radius": float(st.stream_radius * grid.h), "Material": obj.data.materials[0]})
    return obj


def add_surface_map(scene, src, depsgraph):
    grid = results.get(scene)
    me = bpy.data.meshes.new_from_object(src.evaluated_get(depsgraph))
    me.name = f"{src.name}_FL_map"
    obj = bpy.data.objects.new(me.name, me)
    collection(scene).objects.link(obj)
    obj.matrix_world = src.matrix_world.copy()
    obj.flowlab_viz.kind = "SURFACE"
    obj.flowlab_viz.source = src.name
    me.materials.clear()
    me.materials.append(result_material())
    n = len(me.vertices)
    co = np.empty(n * 3)
    nr = np.empty(n * 3)
    me.vertices.foreach_get("co", co)
    me.vertices.foreach_get("normal", nr)
    mw = np.array(src.matrix_world)
    wp = co.reshape(n, 3) @ mw[:3, :3].T + mw[:3, 3]
    nmat = np.linalg.inv(mw[:3, :3]).T
    wn = nr.reshape(n, 3) @ nmat.T
    wn /= np.maximum(np.linalg.norm(wn, axis=1), 1e-12)[:, None]
    samples = grid.world_to_local(wp + 0.75 * grid.h * wn)
    for k in (1.5, 2.5, 3.5):
        bad = grid.solid_at(samples)
        if not bad.any():
            break
        samples[bad] = grid.world_to_local(wp[bad] + k * grid.h * wn[bad])
    _attr(me, A_SAMPLE, "FLOAT_VECTOR").data.foreach_set("vector", samples.astype(np.float32).ravel())
    recolor(scene, obj, grid)
    src.hide_set(True)
    return obj


def clear(scene):
    # pick every target first: removing a legend unparents its labels
    targets = [obj for obj in scene.objects
               if obj.flowlab_viz.kind not in ("NONE", "ROSE")
               or (obj.parent and obj.parent.flowlab_viz.kind == "LEGEND")]
    for obj in targets:
        if obj.flowlab_viz.kind == "SURFACE":
            src = scene.objects.get(obj.flowlab_viz.source)
            if src:
                src.hide_set(False)
        data = obj.data
        bpy.data.objects.remove(obj)
        if data is not None and data.users == 0:
            if isinstance(data, bpy.types.Mesh):
                bpy.data.meshes.remove(data)
            elif isinstance(data, bpy.types.Curve):
                bpy.data.curves.remove(data)


def probe_values(scene, obj):
    grid = results.get(scene)
    if grid is None:
        return None
    q = grid.world_to_local(np.array(obj.matrix_world.translation))
    if not grid.inside(q)[0]:
        return iface_("outside the domain")
    if grid.solid_at(q)[0]:
        return iface_("inside a solid")
    u = grid.vec_local_to_world(grid.velocity(q))[0]
    parts = [f"|U| {np.linalg.norm(u):.2f} m/s", f"({u[0]:.2f}, {u[1]:.2f}, {u[2]:.2f})"]
    if "p" in grid.fields:
        parts.append(f"p {grid.scalar('P', q)[0]:.1f} Pa")
    if "T" in grid.fields:
        parts.append(f"T {grid.scalar('T', q)[0]:.1f} °C")
    return "  ".join(parts)
