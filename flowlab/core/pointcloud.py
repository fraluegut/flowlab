"""Point-cloud readers (Potree 2.0, PLY) and cave air-volume reconstruction.

Typical archaeological / speleological data are LiDAR or photogrammetry point
clouds of rock surfaces. The air space of the cave is reconstructed on the
solver grid from the wall points and their normals:

  1. wall voxels  = voxels that contain scan points
  2. seed voxels  = voxels reached by stepping from each point along its normal
                    towards the void (orientation detected automatically)
  3. enclosure    = voxels whose rays hit a wall within `reach` in most
                    directions (this stops leaks through scan holes)
  4. air          = connected components of (enclosed & not wall) touching seeds
"""
import json
import os
import struct

import numpy as np

_NP_TYPES = {"int8": "i1", "uint8": "u1", "int16": "<i2", "uint16": "<u2", "int32": "<i4",
             "uint32": "<u4", "int64": "<i8", "uint64": "<u8", "float": "<f4", "double": "<f8"}


# ------------------------------------------------------------------ readers
def read_potree(folder):
    """Potree 2.0 (DEFAULT encoding). Returns dict: points (N,3) float64, and
    when present normals (N,3), classification (N,), rgb (N,3) 0-1."""
    with open(os.path.join(folder, "metadata.json")) as fh:
        meta = json.load(fh)
    if meta.get("encoding", "DEFAULT") != "DEFAULT":
        raise ValueError("Only uncompressed Potree 2.0 is supported (encoding DEFAULT)")
    fields, names = [], {}
    for a in meta["attributes"]:
        t = _NP_TYPES[a["type"]]
        n = a["numElements"]
        key = f"a{len(fields)}"
        fields.append((key, t, (n,)) if n > 1 else (key, t))
        names[a["name"].lower()] = key
    dt = np.dtype(fields)
    raw = np.fromfile(os.path.join(folder, "octree.bin"), dtype=np.uint8)
    n = raw.size // dt.itemsize
    rec = raw[: n * dt.itemsize].view(dt)
    out = {"meta": meta}
    pos = rec[names["position"]].astype(np.float64)
    out["points"] = pos * np.asarray(meta["scale"]) + np.asarray(meta["offset"])
    nx = names.get("normalx") or names.get("nx")
    if nx:
        out["normals"] = np.stack([rec[names[k]] for k in ("normalx", "normaly", "normalz")], 1).astype(np.float32)
    elif "normal" in names:
        out["normals"] = rec[names["normal"]].astype(np.float32)
    if "classification" in names:
        out["classification"] = rec[names["classification"]].copy()
    if "rgb" in names:
        c = rec[names["rgb"]].astype(np.float32)
        out["rgb"] = c / (65535.0 if c.max() > 255 else 255.0)
    return out


def read_ply(path):
    """Minimal PLY reader (ascii / binary_little_endian), vertices only."""
    with open(path, "rb") as fh:
        header = []
        while True:
            line = fh.readline().decode("ascii", "replace").strip()
            header.append(line)
            if line == "end_header":
                break
        fmt = header[1].split()[1]
        props, count, in_vertex = [], 0, False
        for ln in header:
            p = ln.split()
            if p[:2] == ["element", "vertex"]:
                count, in_vertex = int(p[2]), True
            elif p and p[0] == "element":
                in_vertex = False
            elif in_vertex and p[0] == "property" and p[1] != "list":
                props.append((p[2], p[1]))
        ply_types = {"char": "i1", "uchar": "u1", "short": "i2", "ushort": "u2", "int": "i4",
                     "uint": "u4", "float": "f4", "double": "f8", "float32": "f4", "float64": "f8",
                     "uint8": "u1", "int32": "i4"}
        if fmt == "ascii":
            data = np.loadtxt(fh, max_rows=count)
            cols = {name: data[:, i] for i, (name, _) in enumerate(props)}
        else:
            end = "<" if fmt == "binary_little_endian" else ">"
            dt = np.dtype([(name, end + ply_types[t]) for name, t in props])
            arr = np.frombuffer(fh.read(count * dt.itemsize), dtype=dt, count=count)
            cols = {name: arr[name] for name, _ in props}
    out = {"points": np.stack([cols["x"], cols["y"], cols["z"]], 1).astype(np.float64)}
    if "nx" in cols:
        out["normals"] = np.stack([cols["nx"], cols["ny"], cols["nz"]], 1).astype(np.float32)
    if "red" in cols:
        out["rgb"] = np.stack([cols["red"], cols["green"], cols["blue"]], 1).astype(np.float32) / 255.0
    return out


def load(path):
    if os.path.isdir(path) or path.endswith("metadata.json"):
        return read_potree(path if os.path.isdir(path) else os.path.dirname(path))
    if path.lower().endswith(".ply"):
        return read_ply(path)
    raise ValueError("Unsupported format: use a Potree 2.0 folder or a .ply file")


# ------------------------------------------------------- air reconstruction
_DIRS = np.array([(1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1),
                  (1, 1, 0), (1, -1, 0), (-1, 1, 0), (-1, -1, 0), (1, 0, 1), (-1, 0, 1),
                  (0, 1, 1), (0, -1, 1), (1, 0, -1), (-1, 0, -1), (0, 1, -1), (0, -1, -1),
                  (1, 1, 1), (1, 1, -1), (1, -1, 1), (1, -1, -1), (-1, 1, 1), (-1, 1, -1),
                  (-1, -1, 1), (-1, -1, -1)])


def _shift(a, d, fill=0):
    """a shifted by integer offset d: out[i] = a[i + d], `fill` where i + d is outside."""
    out = np.full_like(a, fill)
    src, dst = [], []
    for k, n in zip(d, a.shape):
        if k >= 0:
            src.append(slice(k, n))
            dst.append(slice(0, n - k))
        else:
            src.append(slice(0, n + k))
            dst.append(slice(-k, n))
    out[tuple(dst)] = a[tuple(src)]
    return out


def _label(mask):
    """6-connected component labels (iterative min-propagation, numpy only)."""
    lab = np.where(mask, np.arange(mask.size, dtype=np.int64).reshape(mask.shape) + 1, 0)
    big = np.iinfo(np.int64).max
    while True:
        cur = np.where(mask, lab, big)
        new = cur.copy()
        for d in _DIRS[:6]:
            new = np.minimum(new, _shift(cur, d, fill=big))
            new = np.where(mask, new, big)
        new = np.where(mask, np.minimum(new, cur), 0)
        if np.array_equal(new, lab):
            return lab
        lab = new


def _enclosure_hits(wall, h, reach):
    steps = max(int(round(reach / h)), 2)
    hits = np.zeros(wall.shape, dtype=np.int16)
    for d in _DIRS:
        seen = np.zeros(wall.shape, dtype=bool)
        cur = wall
        for _ in range(steps):
            cur = _shift(cur, -d)  # wall located k cells ahead along d
            seen |= cur
        hits += seen
    return hits


def normals_point_to_void(points_local, normals_local, hits, h, step=1.5):
    """True when the normals point into the cave void.

    Scanner software orients normals either way. Cells a little way along the
    normals are compared with cells the same distance against them: the side
    surrounded by rock in more directions is the void."""
    n = np.asarray(hits.shape)
    nrm = normals_local / np.maximum(np.linalg.norm(normals_local, axis=1), 1e-9)[:, None]
    sub = slice(None, None, max(1, len(points_local) // 200000))
    score = []
    for sgn in (1.0, -1.0):
        q = np.floor((points_local[sub] + sgn * step * h * nrm[sub]) / h).astype(np.int64)
        good = np.all((q >= 0) & (q < n), axis=1)
        score.append(float(hits[tuple(q[good].T)].mean()) if good.any() else 0.0)
    return score[0] >= score[1]


def air_from_points(points_local, normals_local, shape, h, reach=8.0, min_hits=22,
                    seed_steps=(1.0, 2.0), orient="auto"):
    """Reconstruct the cave air volume on a grid (local coords, origin at corner).

    orient: "auto" (detect), "void" (normals point into the air) or "rock"."""
    shape = tuple(int(s) for s in shape)
    n = np.asarray(shape)
    idx = np.floor(points_local / h).astype(np.int64)
    ok = np.all((idx >= 0) & (idx < n), axis=1)
    wall = np.zeros(shape, dtype=bool)
    wall[tuple(idx[ok].T)] = True
    hits = _enclosure_hits(wall, h, reach)
    if normals_local is not None:
        flip = (orient == "rock") or (orient == "auto" and
                                      not normals_point_to_void(points_local, normals_local, hits, h))
        if flip:
            normals_local = -normals_local
        # signed distance of each wall-cell centre to the surface of its points:
        # cells whose centre lies on the air side (along the normals) are not rock
        nrm = normals_local / np.maximum(np.linalg.norm(normals_local, axis=1), 1e-9)[:, None]
        flat = np.ravel_multi_index(idx[ok].T, shape)
        centre = (idx[ok] + 0.5) * h
        sd = np.einsum("ij,ij->i", centre - points_local[ok], nrm[ok])
        s_sum = np.bincount(flat, weights=sd, minlength=wall.size)
        s_cnt = np.bincount(flat, minlength=wall.size)
        air_side = ((s_cnt > 0) & (s_sum > 0)).reshape(shape)
    else:
        air_side = np.zeros(shape, dtype=bool)

    # enclosure: count directions in which a wall is met within `reach`
    enclosed = (hits >= min_hits) & (~wall | air_side)

    seeds = np.zeros(shape, dtype=bool)
    if normals_local is not None:
        nrm = normals_local / np.maximum(np.linalg.norm(normals_local, axis=1), 1e-9)[:, None]
        for s in seed_steps:
            q = np.floor((points_local + s * h * nrm) / h).astype(np.int64)
            good = np.all((q >= 0) & (q < n), axis=1)
            seeds[tuple(q[good].T)] = True
        seeds &= enclosed
    else:
        seeds = enclosed

    # keep enclosed components that contain seeds (flood fill from seeds)
    air = seeds.copy()
    while True:
        grown = air.copy()
        for d in _DIRS[:6]:
            grown |= _shift(air, d)
        grown &= enclosed
        if np.array_equal(grown, air):
            break
        air = grown
    return air, wall & ~air


def largest_component(mask):
    """Keep the largest 6-connected component (bincount over labels)."""
    lab = _label(mask)
    if not mask.any():
        return mask
    counts = np.bincount(lab[mask])  # labels start at 1
    return lab == int(np.argmax(counts[1:]) + 1)


def write_png(path, rgb):
    """Tiny PNG writer (uint8 HxWx3), no dependencies."""
    import zlib
    img = np.ascontiguousarray(rgb, dtype=np.uint8)
    h, w, _ = img.shape
    raw = b"".join(b"\x00" + img[y].tobytes() for y in range(h))

    def chunk(tag, data):
        c = struct.pack(">I", len(data)) + tag + data
        return c + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    with open(path, "wb") as fh:
        fh.write(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)) +
                 chunk(b"IDAT", zlib.compress(raw, 6)) + chunk(b"IEND", b""))
