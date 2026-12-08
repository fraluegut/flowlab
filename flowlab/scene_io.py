"""Bridge between the Blender scene and the core: frames, voxelisation, case specs."""
import math

import bpy
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree

from .core import foam
from .core.solver import FACES

ROLE_PREFIX = {"OBSTACLE": "obs", "HEATER": "heat", "FAN": "fan"}
AXIS_VEC = {"POS_X": (1, 0, 0), "NEG_X": (-1, 0, 0), "POS_Y": (0, 1, 0),
            "NEG_Y": (0, -1, 0), "POS_Z": (0, 0, 1), "NEG_Z": (0, 0, -1)}


class FlowLabError(Exception):
    pass


# ------------------------------------------------------------------ frames
def domain_frame(dom):
    """(origin world (3,), axes rows (3,3) unit, lengths (3,)) of a domain box object."""
    if dom is None or dom.type != "MESH" or len(dom.data.vertices) == 0:
        raise FlowLabError("No domain. Create one in the FlowLab › Domain panel.")
    n = len(dom.data.vertices)
    co = np.empty(n * 3)
    dom.data.vertices.foreach_get("co", co)
    co = co.reshape(n, 3)
    lo, hi = co.min(axis=0), co.max(axis=0)
    mw = np.array(dom.matrix_world)
    m3 = mw[:3, :3]
    origin = mw[:3, :3] @ lo + mw[:3, 3]
    axes, lengths = [], []
    for i in range(3):
        col = m3[:, i]
        s = float(np.linalg.norm(col))
        axes.append(col / s)
        lengths.append(float(hi[i] - lo[i]) * s)
    return origin, np.array(axes), np.array(lengths)


def grid_dims(lengths, resolution):
    h = float(max(lengths)) / int(resolution)
    shape = tuple(max(4, int(round(L / h))) for L in lengths)
    return h, shape


def role_objects(scene, roles=("OBSTACLE", "HEATER", "FAN")):
    dom = scene.flowlab.domain
    out = []
    for obj in scene.objects:
        if obj == dom or obj.flowlab_viz.kind != "NONE":
            continue
        if obj.flowlab.role in roles and obj.visible_get():
            if obj.flowlab.role != "PROBE" and obj.type not in {"MESH", "CURVE", "SURFACE", "META", "FONT"}:
                continue
            out.append(obj)
    return out


def object_tris_world(obj, depsgraph):
    ev = obj.evaluated_get(depsgraph)
    mesh = ev.to_mesh()
    try:
        mesh.calc_loop_triangles()
        nv, nt = len(mesh.vertices), len(mesh.loop_triangles)
        co = np.empty(nv * 3)
        mesh.vertices.foreach_get("co", co)
        tri = np.empty(nt * 3, dtype=np.int64)
        mesh.loop_triangles.foreach_get("vertices", tri)
    finally:
        ev.to_mesh_clear()
    mw = np.array(obj.matrix_world)
    co = co.reshape(nv, 3) @ mw[:3, :3].T + mw[:3, 3]
    return co, tri.reshape(nt, 3)


# ------------------------------------------------------------- voxelisation
def _hits(bvh, origin, direction, dist, axis, eps):
    out = []
    o = Vector(origin)
    remaining = dist
    for _ in range(256):
        loc, _n, _i, d = bvh.ray_cast(o, direction, remaining)
        if loc is None:
            break
        out.append(loc[axis])
        o = loc + direction * eps
        remaining -= d + eps
        if remaining <= 0:
            break
    return out


def voxelize(verts_local, tris, shape, h, closed=True):
    """Boolean mask of cells occupied by a triangle mesh given in grid-local coords."""
    mask = np.zeros(shape, dtype=bool)
    if len(tris) == 0:
        return mask
    n = np.asarray(shape)
    lo, hi = verts_local.min(axis=0), verts_local.max(axis=0)
    if np.any(hi < 0) or np.any(lo > n * h):
        return mask
    bvh = BVHTree.FromPolygons([tuple(v) for v in verts_local.tolist()],
                               [tuple(t) for t in tris.tolist()], all_triangles=True)
    ilo = np.clip(np.floor(lo / h - 0.5).astype(int), 0, n - 1)
    ihi = np.clip(np.ceil(hi / h - 0.5).astype(int), 0, n - 1)
    eps = 1e-5 * h

    def cast(axis, surface, parity):
        a1, a2 = [a for a in range(3) if a != axis]
        d = [0.0, 0.0, 0.0]
        d[axis] = 1.0
        direction = Vector(d)
        start = lo[axis] - h
        dist = (hi[axis] - lo[axis]) + 2 * h
        for i1 in range(ilo[a1], ihi[a1] + 1):
            for i2 in range(ilo[a2], ihi[a2] + 1):
                o = [0.0, 0.0, 0.0]
                o[a1] = (i1 + 0.5) * h
                o[a2] = (i2 + 0.5) * h
                o[axis] = start
                xs = _hits(bvh, o, direction, dist, axis, eps)
                if not xs:
                    continue
                idx = [slice(None)] * 3
                idx[a1], idx[a2] = i1, i2
                if surface:
                    for x in xs:
                        i = int(math.floor(x / h))
                        if 0 <= i < n[axis]:
                            idx[axis] = i
                            mask[tuple(idx)] = True
                if parity and len(xs) >= 2:
                    for a, b in zip(xs[0::2], xs[1::2]):
                        i0 = max(int(math.ceil(a / h - 0.5)), 0)
                        i1x = min(int(math.floor(b / h - 0.5)), n[axis] - 1)
                        if i1x >= i0:
                            idx[axis] = slice(i0, i1x + 1)
                            mask[tuple(idx)] = True

    if closed:
        # cell centres inside the volume (ray parity along x)
        cast(0, surface=False, parity=True)
    if not mask.any():
        # open surfaces, or parts thinner than a cell: mark every crossed cell
        for axis in range(3):
            cast(axis, surface=True, parity=False)
    return mask


# ---------------------------------------------------------------- collect
def collect(scene, depsgraph, resolution=None):
    """Everything the solvers need, in the domain frame."""
    st = scene.flowlab
    origin, axes, lengths = domain_frame(st.domain)
    h, shape = grid_dims(lengths, resolution or st.resolution)

    def to_local(P):
        return (P - origin) @ axes.T

    solid = np.zeros(shape, dtype=bool)
    heaters, fans, surfaces = [], [], []
    for idx, obj in enumerate(role_objects(scene)):
        verts, tris = object_tris_world(obj, depsgraph)
        if len(tris) == 0:
            continue
        p = obj.flowlab
        mask = voxelize(to_local(verts), tris, shape, h, p.closed or p.role != "OBSTACLE")
        surf = {"name": f"{ROLE_PREFIX[p.role]}_{idx}_{foam.sanitize(obj.name)}", "kind": p.role,
                "tris": verts[tris], "level": (p.refine_level, p.refine_level + 1), "object": obj.name}
        if p.role == "OBSTACLE":
            solid |= mask
        elif p.role == "HEATER":
            value = p.temperature if p.heat_mode == "TEMP" else p.power
            heaters.append({"mask": mask, "mode": p.heat_mode, "value": value})
            surf.update(heat_mode=p.heat_mode, value=value)
        else:  # FAN
            m3 = np.array(obj.matrix_world)[:3, :3]
            v = m3 @ np.array(AXIS_VEC[p.fan_axis], dtype=np.float64)
            v = v / max(np.linalg.norm(v), 1e-12) * p.fan_speed
            fans.append({"mask": mask, "velocity": axes @ v})
            surf.update(velocity=v)
        surfaces.append(surf)
    faces = {f: getattr(st, "bc_" + f) for f in FACES}
    return {"origin": origin, "axes": axes, "lengths": lengths, "h": h, "shape": shape,
            "solid": solid, "heaters": heaters, "fans": fans, "surfaces": surfaces, "faces": faces}


def all_solid(inputs):
    s = inputs["solid"].copy()
    for ht in inputs["heaters"]:
        s |= ht["mask"]
    return s


def inside_point(inputs):
    """A fluid point (world) for snappyHexMesh, away from obstacles."""
    solid = all_solid(inputs)
    for ht in inputs["fans"]:
        solid = solid | ht["mask"]
    h = inputs["h"]
    sh = np.asarray(inputs["shape"])
    candidates = [(0.5, 0.5, 0.85), (0.9, 0.9, 0.9), (0.1, 0.9, 0.9), (0.5, 0.1, 0.5), (0.95, 0.5, 0.2)]
    for c in candidates:
        ijk = np.minimum((np.asarray(c) * sh).astype(int), sh - 1)
        if not solid[tuple(ijk)]:
            q = (ijk + 0.5) * h
            break
    else:
        free = np.argwhere(~solid)
        if len(free) == 0:
            raise FlowLabError("The domain is completely filled with solid.")
        q = (free[len(free) // 2] + 0.5) * h
    p = q @ inputs["axes"] + inputs["origin"]
    return foam.nudge_inside_point(p, h)


def case_spec(scene, inputs):
    st = scene.flowlab
    origin, axes, lengths = inputs["origin"], inputs["axes"], inputs["lengths"]
    cs = st.of_cell_size if st.of_cell_size > 0 else inputs["h"]
    cells = tuple(max(2, int(math.ceil(L / cs))) for L in lengths)
    corners = foam.box_corners(origin, axes, lengths)
    surfs = [dict(s) for s in inputs["surfaces"]]
    return foam.CaseSpec(
        corners=corners, cells=cells, faces=inputs["faces"], inward=foam.inward_normals(corners),
        surfaces=surfs, inside_point=inside_point(inputs), uref=st.wind_speed, zref=st.ref_height,
        z0=st.z0, zground=float(origin[2]), profile=st.profile, thermal=st.thermal,
        t_amb=st.ambient_temp, turbulence=st.of_turbulence, iterations=st.of_iterations,
        nprocs=st.of_nprocs, height=float(lengths[2]))


def default_case_dir(scene):
    st = scene.flowlab
    if st.of_case_dir:
        return bpy.path.abspath(st.of_case_dir)
    import os
    import tempfile
    base = bpy.path.abspath("//") if bpy.data.filepath else tempfile.gettempdir()
    return os.path.join(base, "flowlab_openfoam", foam.sanitize(scene.name))
