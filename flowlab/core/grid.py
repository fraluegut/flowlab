"""Regular cell-centred result grid shared by every backend.

The grid lives in the *domain frame*: origin at the domain's minimum corner,
local axes x (flow direction when the domain is aligned to the wind), y
(lateral) and z (up). Velocity is stored in local components.
"""
import numpy as np


def array_module(a):
    """numpy, or cupy when `a` is a CuPy (GPU) array."""
    if isinstance(a, np.ndarray) or not hasattr(a, "__cuda_array_interface__"):
        return np
    import cupy  # pragma: gpu
    return cupy  # pragma: gpu

FIELD_ITEMS = [
    ("SPEED", "Speed |U|", "Velocity magnitude (m/s)"),
    ("SPEED_RATIO", "U/Uref ratio", "Speed relative to the reference speed"),
    ("UX", "Ux", "World X component (m/s)"),
    ("UY", "Uy", "World Y component (m/s)"),
    ("UZ", "Uz", "Vertical component (m/s)"),
    ("P", "Pressure", "Relative pressure (Pa)"),
    ("T", "Temperature", "Air temperature (°C)"),
]
FIELD_UNITS = {"SPEED": "m/s", "SPEED_RATIO": "", "UX": "m/s", "UY": "m/s",
               "UZ": "m/s", "P": "Pa", "T": "°C"}


def _corner_weights(arr_shape, q, h, offset):
    """Indices and weights for trilinear interpolation on a regular grid.

    arr_shape: (nx, ny, nz) of the sampled array; node i sits at (i + offset) * h.
    """
    xp = array_module(q)
    n_host = np.asarray(arr_shape[:3])
    n = xp.asarray(n_host)
    f = q / h - xp.asarray(offset)
    f = xp.clip(f, 0.0, n - 1)
    i0 = xp.minimum(xp.floor(f).astype(xp.int64), xp.maximum(n - 2, 0))
    t = (f - i0).astype(xp.float32)
    i1 = xp.minimum(i0 + 1, n - 1)
    return n_host, i0, i1, t


_GPU_INTERP = None
_GPU_INTERP_SRC = r"""
template<typename T>
__device__ void interp_body(const T* arr, const float* q, T* out, int N, int nx, int ny, int nz, int nch,
                            float h, float ox, float oy, float oz) {
    int p = blockDim.x * blockIdx.x + threadIdx.x;
    if (p >= N) return;
    float f[3] = {q[3 * p] / h - ox, q[3 * p + 1] / h - oy, q[3 * p + 2] / h - oz};
    int n[3] = {nx, ny, nz};
    int i0[3], i1[3];
    float t[3];
    for (int d = 0; d < 3; d++) {
        float v = fminf(fmaxf(f[d], 0.0f), (float)(n[d] - 1));
        int lo = (int)floorf(v);
        int cap = n[d] - 2 > 0 ? n[d] - 2 : 0;
        if (lo > cap) lo = cap;
        i0[d] = lo;
        i1[d] = lo + 1 < n[d] - 1 ? lo + 1 : n[d] - 1;
        t[d] = v - lo;
    }
    for (int c = 0; c < nch; c++) {
        #define A(a, b, cc) ((double)arr[(((long long)(a) * ny + (b)) * nz + (cc)) * nch + c])
        double c00 = A(i0[0], i0[1], i0[2]) * (1 - t[0]) + A(i1[0], i0[1], i0[2]) * t[0];
        double c10 = A(i0[0], i1[1], i0[2]) * (1 - t[0]) + A(i1[0], i1[1], i0[2]) * t[0];
        double c01 = A(i0[0], i0[1], i1[2]) * (1 - t[0]) + A(i1[0], i0[1], i1[2]) * t[0];
        double c11 = A(i0[0], i1[1], i1[2]) * (1 - t[0]) + A(i1[0], i1[1], i1[2]) * t[0];
        #undef A
        double c0 = c00 * (1 - t[1]) + c10 * t[1];
        double c1 = c01 * (1 - t[1]) + c11 * t[1];
        out[(long long)p * nch + c] = (T)(c0 * (1 - t[2]) + c1 * t[2]);
    }
}
extern "C" __global__ void interp_f32(const float* arr, const float* q, float* out, int N, int nx, int ny,
                                      int nz, int nch, float h, float ox, float oy, float oz) {
    interp_body<float>(arr, q, out, N, nx, ny, nz, nch, h, ox, oy, oz);
}
extern "C" __global__ void interp_f64(const double* arr, const float* q, double* out, int N, int nx, int ny,
                                      int nz, int nch, float h, float ox, float oy, float oz) {
    interp_body<double>(arr, q, out, N, nx, ny, nz, nch, h, ox, oy, oz);
}
"""


def _interp_gpu(cupy, arr, q, h, offset):  # pragma: gpu
    """Same as interp() in one CUDA kernel (CuPy arrays)."""
    global _GPU_INTERP
    if _GPU_INTERP is None:
        mod = cupy.RawModule(code=_GPU_INTERP_SRC, options=("--std=c++14",))
        _GPU_INTERP = {cupy.float32: mod.get_function("interp_f32"), cupy.float64: mod.get_function("interp_f64")}
    dt = cupy.float64 if arr.dtype == cupy.float64 else cupy.float32
    a = cupy.ascontiguousarray(arr, dtype=dt)
    q = cupy.ascontiguousarray(q, dtype=cupy.float32).reshape(-1, 3)
    nx, ny, nz = arr.shape[:3]
    nch = 1 if arr.ndim == 3 else int(arr.shape[3])
    N = q.shape[0]
    out = cupy.empty((N, nch), dtype=dt)
    if N:
        threads = 256
        _GPU_INTERP[dt](((N + threads - 1) // threads,), (threads,),
                        (a, q, out, np.int32(N), np.int32(nx), np.int32(ny), np.int32(nz), np.int32(nch),
                         np.float32(h), np.float32(offset[0]), np.float32(offset[1]), np.float32(offset[2])))
    return out[:, 0] if arr.ndim == 3 else out


def interp(arr, q, h, offset=(0.5, 0.5, 0.5)):
    """Trilinear interpolation of arr (nx, ny, nz[, c]) at local points q (N, 3)."""
    xp = array_module(arr)
    if xp is not np:  # pragma: gpu
        return _interp_gpu(xp, arr, q, h, offset)
    q = xp.asarray(q, dtype=xp.float32).reshape(-1, 3)
    n, i0, i1, t = _corner_weights(arr.shape, q, h, offset)
    ny, nz = int(n[1]), int(n[2])
    flat = arr.reshape(int(n[0]) * ny * nz, -1)
    x0, y0, z0 = i0[:, 0], i0[:, 1], i0[:, 2]
    x1, y1, z1 = i1[:, 0], i1[:, 1], i1[:, 2]
    tx, ty, tz = t[:, 0:1], t[:, 1:2], t[:, 2:3]

    def g(a, b, c):
        return flat[(a * ny + b) * nz + c]

    c00 = g(x0, y0, z0) * (1 - tx) + g(x1, y0, z0) * tx
    c10 = g(x0, y1, z0) * (1 - tx) + g(x1, y1, z0) * tx
    c01 = g(x0, y0, z1) * (1 - tx) + g(x1, y0, z1) * tx
    c11 = g(x0, y1, z1) * (1 - tx) + g(x1, y1, z1) * tx
    c0 = c00 * (1 - ty) + c10 * ty
    c1 = c01 * (1 - ty) + c11 * ty
    out = c0 * (1 - tz) + c1 * tz
    if arr.ndim == 3:
        return out[:, 0]
    return out


class FieldGrid:
    def __init__(self, origin, axes, h, shape, fields=None, solid=None, meta=None):
        self.origin = np.asarray(origin, dtype=np.float64).reshape(3)
        self.axes = np.asarray(axes, dtype=np.float64).reshape(3, 3)  # rows = local axes in world
        self.h = float(h)
        self.shape = tuple(int(s) for s in shape)
        self.fields = fields or {}
        self.solid = solid if solid is not None else np.zeros(self.shape, dtype=bool)
        self.meta = dict(meta or {})

    # ---- frames -------------------------------------------------------
    @property
    def extent(self):
        return np.asarray(self.shape, dtype=np.float64) * self.h

    def world_to_local(self, p):
        return (np.asarray(p, dtype=np.float64).reshape(-1, 3) - self.origin) @ self.axes.T

    def local_to_world(self, q):
        return np.asarray(q, dtype=np.float64).reshape(-1, 3) @ self.axes + self.origin

    def vec_local_to_world(self, v):
        return np.asarray(v).reshape(-1, 3) @ self.axes

    def matrix(self):
        """4x4 local->world matrix (columns = axes)."""
        m = np.eye(4)
        m[:3, :3] = self.axes.T
        m[:3, 3] = self.origin
        return m

    # ---- sampling -----------------------------------------------------
    def inside(self, q):
        q = np.asarray(q).reshape(-1, 3)
        return np.all((q >= 0.0) & (q <= self.extent), axis=1)

    def solid_at(self, q):
        q = np.asarray(q).reshape(-1, 3)
        idx = np.clip(np.floor(q / self.h).astype(np.int64), 0, np.asarray(self.shape) - 1)
        return self.solid[idx[:, 0], idx[:, 1], idx[:, 2]]

    def velocity(self, q):
        """Local-frame velocity at local points."""
        return interp(self.fields["U"], q, self.h)

    def has(self, key):
        if key in ("P",):
            return "p" in self.fields
        if key == "T":
            return "T" in self.fields
        return "U" in self.fields

    def scalar(self, key, q):
        """Sample a derived scalar field at local points. Solid points -> NaN."""
        q = np.asarray(q, dtype=np.float32).reshape(-1, 3)
        if key not in ("P", "T", "SPEED", "SPEED_RATIO", "UX", "UY", "UZ") and key in self.fields:
            vals = interp(self.fields[key], q, self.h)
        elif key == "P":
            vals = interp(self.fields["p"], q, self.h) if "p" in self.fields else np.zeros(len(q))
        elif key == "T":
            vals = interp(self.fields["T"], q, self.h) if "T" in self.fields else np.zeros(len(q))
        else:
            u = self.velocity(q)
            if key in ("SPEED", "SPEED_RATIO"):
                vals = np.linalg.norm(u, axis=1)
                if key == "SPEED_RATIO":
                    vals = vals / max(float(self.meta.get("uref", 1.0)), 1e-6)
            else:
                uw = self.vec_local_to_world(u)
                vals = uw[:, {"UX": 0, "UY": 1, "UZ": 2}[key]]
        vals = np.asarray(vals, dtype=np.float64)
        vals[self.solid_at(q)] = np.nan
        return vals

    def cell_scalar(self, key):
        """Derived scalar on every cell (fluid cells only, solids NaN)."""
        if key not in ("P", "T", "SPEED", "SPEED_RATIO", "UX", "UY", "UZ") and key in self.fields:
            a = self.fields[key].astype(np.float64)
        elif key == "P":
            a = self.fields.get("p", np.zeros(self.shape)).astype(np.float64)
        elif key == "T":
            a = self.fields.get("T", np.zeros(self.shape)).astype(np.float64)
        else:
            u = self.fields["U"].astype(np.float64)
            if key in ("SPEED", "SPEED_RATIO"):
                a = np.linalg.norm(u, axis=-1)
                if key == "SPEED_RATIO":
                    a /= max(float(self.meta.get("uref", 1.0)), 1e-6)
            else:
                a = (u.reshape(-1, 3) @ self.axes)[:, {"UX": 0, "UY": 1, "UZ": 2}[key]].reshape(self.shape)
        a = a.copy()
        a[self.solid] = np.nan
        return a

    def value_range(self, key):
        a = self.cell_scalar(key)
        a = a[np.isfinite(a)]
        if a.size == 0:
            return 0.0, 1.0
        lo, hi = float(np.percentile(a, 0.5)), float(np.percentile(a, 99.5))
        if hi <= lo:
            hi = lo + 1e-6
        return lo, hi

    # ---- io -----------------------------------------------------------
    def save(self, path):
        data = {
            "origin": self.origin, "axes": self.axes, "h": np.array(self.h),
            "shape": np.array(self.shape), "solid": self.solid,
            "meta_keys": np.array(list(self.meta.keys()), dtype=object),
            "meta_vals": np.array([str(v) for v in self.meta.values()], dtype=object),
        }
        for k, v in self.fields.items():
            data["f_" + k] = v
        with open(path, "wb") as fh:
            np.savez_compressed(fh, **data)

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=True) as d:
            fields = {k[2:]: d[k] for k in d.files if k.startswith("f_")}
            meta = {}
            for k, v in zip(d["meta_keys"], d["meta_vals"]):
                try:
                    meta[str(k)] = float(v)
                except ValueError:
                    meta[str(k)] = str(v)
            return cls(d["origin"], d["axes"], float(d["h"]), tuple(d["shape"]),
                       fields, d["solid"], meta)
