"""Built-in solver: incompressible air flow, temperature and passive scalars on a voxel grid.

Numerics
  * staggered MAC grid, cubic cells of size h, z is up
  * all work is done on the *active* set only (fluid cells and open faces), so
    sparse geometries such as caves (1 % air inside a big bounding box) are cheap
  * semi-Lagrangian advection (unconditionally stable) followed by an exact
    conservation correction for heat and every scalar (mass/energy budgets
    close to round-off: E_new = E_old + sources - outflow)
  * Boussinesq buoyancy
  * constant eddy viscosity / diffusivity ("mixing"), conservative pairwise fluxes
  * pressure projection: Jacobi-preconditioned conjugate gradients on the
    compressed Laplacian
  * walls exchange heat with Newton's law q = h_c (T_wall - T) when a wall
    temperature is given, otherwise they are adiabatic
  * heaters: fixed power (W) or fixed surface temperature with a convective
    coefficient; optional species emissions (kg/s, negative = consumption)
  * openings: reservoir cells held at outside temperature / concentration and
    prescribed pressure (cave mouths, windows, doors)

It is a research-grade *preview* model: no turbulence model beyond constant
mixing and no wall functions. See tests/validation for benchmarks.
"""
import math
import time

import numpy as np

from .grid import array_module, interp

FACES = ("xmin", "xmax", "ymin", "ymax", "zmin", "zmax")
FACE_AXIS = {"xmin": (0, 0), "xmax": (0, -1), "ymin": (1, 0), "ymax": (1, -1),
             "zmin": (2, 0), "zmax": (2, -1)}
G = 9.81
RHO = 1.2
CP = 1005.0
OFFSETS = ((0.0, 0.5, 0.5), (0.5, 0.0, 0.5), (0.5, 0.5, 0.0))


def _dot(a, b):
    """Inner product without BLAS: multithreaded OpenBLAS ddot can be ~1000x
    slower than a plain loop for vectors of this size on some systems (WSL)."""
    return float(np.einsum("i,i->", a, b))


def _bc(idx, w, n):
    return array_module(idx).bincount(idx, weights=w, minlength=n)


_PCG_KERNELS = None


def _pcg_kernels():  # pragma: gpu
    global _PCG_KERNELS
    if _PCG_KERNELS is None:
        import cupy
        _PCG_KERNELS = (
            cupy.ElementwiseKernel("float64 a, float64 d, float64 Ad, float64 m", "float64 x, float64 r, float64 z",
                                   "x += a * d; r -= a * Ad; z = m * r;", "flowlab_pcg_update"),
            cupy.ElementwiseKernel("float64 z, float64 beta", "float64 d", "d = z + beta * d", "flowlab_pcg_dir"))
    return _PCG_KERNELS


def gpu_available():
    """True if CuPy and a CUDA GPU can be used."""
    try:
        import cupy
        return cupy.cuda.runtime.getDeviceCount() > 0  # pragma: gpu
    except Exception:
        return False


class GridSolver:
    """faces: dict face -> 'INLET' | 'OUTLET' | 'WALL' | 'SLIP' (domain box sides).

    inlet_profile(z_local) -> normal inflow speed (m/s) for inlet faces.
    heaters:  [{mask, mode: 'TEMP'|'POWER', value, htc=10, emissions={name: kg/s}}]
    fans:     [{mask, velocity: (3,) local m/s}]
    openings: [{mask, p=0 (Pa), T=t_amb, values={name: kg/m3}}]  (fluid cells)
    scalars:  {name: {"background": kg/m3, "initial": kg/m3 or array}}
    wall_temp / wall_htc: rock or wall surface temperature (degC) and W/m2K.
    t_init: initial air temperature (scalar or array), default t_amb.

    Optional physics (defaults keep the original preview model):
    advection: "SL" (semi-Lagrangian) or "BFECC" (back-and-forth error
        compensation, 2nd order, limited): far less numerical diffusion, so
        plumes and exchange flows keep their unsteadiness
    turbulence: None or "smagorinsky": eddy viscosity (cs*h)^2 |S| added to
        `mixing`, turbulent Prandtl/Schmidt number pr_t
    rock: {"k": W/mK, "rho_c": J/m3K, "depth": m, "nodes": n} turns wall_temp
        into the initial/deep rock temperature and solves 1D transient
        conduction behind every wall cell (thermal inertia of the rock)
    heaters may carry "schedule": [(t_s, W), ...] or callable t -> W (POWER
        mode; emissions scale with power) and "radiant_fraction": share of the
        power radiated to the rock (1/r^2 weighting, no occlusion)
    device: "cpu" (numpy), "gpu" (CuPy, CUDA) or "auto" (GPU if available).
        Set-up runs on the CPU; the time stepping runs on the device. The
        public results (snapshot, cell_velocity, divergence, rock_surface)
        are always numpy arrays.
    """

    def __init__(self, shape, h, solid, faces, inlet_profile=None, uref=1.0,
                 thermal=False, t_amb=20.0, heaters=(), fans=(), mixing=0.02,
                 cfl=1.5, cg_tol=1e-4, cg_maxit=400, openings=(), wall_temp=None,
                 wall_htc=0.0, t_init=None, scalars=None, advection="SL", turbulence=None,
                 cs=0.17, pr_t=0.7, rock=None, device="cpu"):
        self.xp = np  # array module of the time stepping (cupy after _to_gpu)
        self.shape = tuple(int(s) for s in shape)
        self.h = h = float(h)
        self.faces = {f: faces.get(f, "WALL") for f in FACES}
        self.uref = float(uref)
        self.thermal = bool(thermal)
        self.t_amb = float(t_amb)
        self.mixing = float(mixing)
        self.cfl = float(cfl)
        self.cg_tol, self.cg_maxit = cg_tol, cg_maxit
        self.wall_temp = wall_temp
        self.wall_htc = float(wall_htc)
        self.advection = advection.upper()
        self.turbulence = turbulence
        self.cs, self.pr_t = float(cs), float(pr_t)
        self.stop_requested = False
        nx, ny, nz = sh = self.shape
        N = nx * ny * nz

        # ---------------------------------------------------------- cells
        self.solid = np.asarray(solid, dtype=bool).copy()
        self.heater_cells = np.zeros(sh, dtype=bool)
        hts = []
        for ht in heaters:
            m = np.asarray(ht["mask"], dtype=bool)
            if m.any():
                self.solid |= m
                self.heater_cells |= m
                hts.append(dict(ht, mask=m))
        self.fluid = ~self.solid
        fc = np.flatnonzero(self.fluid)
        self.fc = fc
        self.nc = nc = fc.size
        cmap = np.full(N, -1, dtype=np.int64)
        cmap[fc] = np.arange(nc)
        self.cmap = cmap
        ijk = np.stack(np.unravel_index(fc, sh), axis=1)
        self.pos_c = ((ijk + 0.5) * h).astype(np.float32)
        self.cell_z = self.pos_c[:, 2]

        opening_c = np.zeros(nc, dtype=bool)
        self.openings = []
        for op in openings:
            m = np.asarray(op["mask"], dtype=bool).ravel()[fc]
            if m.any():
                opening_c |= m
                self.openings.append(dict(op, cells=np.flatnonzero(m)))
        self.opening_c = opening_c
        self.uk = ~opening_c  # pressure unknowns

        # ---------------------------------------------------------- faces
        # per axis: open faces (dense face index, left cell, right cell, boundary kind)
        # heaters may share cells (e.g. flames and embers on the same hearth)
        heater_masks = [np.asarray(ht["mask"], bool).ravel() for ht in hts]
        any_heater = np.logical_or.reduce(heater_masks) if hts else np.zeros(N, bool)
        wall_pairs_c, heat_pairs = [], [[] for _ in hts]
        self.ax_faces = []
        strides = (ny * nz, nz, 1)
        for ax in range(3):
            fshape = list(sh)
            fshape[ax] += 1
            n_ax = sh[ax]
            i_ax = ijk[:, ax]
            # +ax neighbour of each fluid cell
            has_hi = i_ax < n_ax - 1
            nb_flat = fc + strides[ax]
            nb_c = np.where(has_hi, cmap[np.where(has_hi, nb_flat, 0)], -1)
            # face coordinates: face index along ax = i + 1 for the high face
            hi_face_ijk = ijk.copy()
            hi_face_ijk[:, ax] += 1
            hi_flat = np.ravel_multi_index(hi_face_ijk.T, fshape)
            lo_flat = np.ravel_multi_index(ijk.T, fshape)
            interior = has_hi & (nb_c >= 0)
            fl = [np.flatnonzero(interior)]
            fr = [nb_c[interior]]
            ff = [hi_flat[interior]]
            kind = [np.zeros(int(interior.sum()), dtype=np.int8)]  # 0 interior
            # solid neighbours (+ax and -ax) -> wall or heater contacts
            for sgn in (1, -1):
                if sgn == 1:
                    valid = has_hi
                    nbf = nb_flat
                else:
                    valid = i_ax > 0
                    nbf = fc - strides[ax]
                solid_nb = valid & (cmap[np.where(valid, nbf, 0)] < 0)
                nbs = np.where(solid_nb, nbf, 0)
                wall_pairs_c.append(np.flatnonzero(solid_nb & ~any_heater[nbs]))
                for i in range(len(hts)):
                    heat_pairs[i].append(np.flatnonzero(solid_nb & heater_masks[i][nbs]))
                self._solid_pairs = getattr(self, "_solid_pairs", [])
                sel = np.flatnonzero(solid_nb)
                self._solid_pairs.append((nbf[sel], sel))
            # domain boundary faces
            for face, (fax, idx) in FACE_AXIS.items():
                if fax != ax:
                    continue
                typ = self.faces[face]
                on = (i_ax == n_ax - 1) if idx == -1 else (i_ax == 0)
                cells = np.flatnonzero(on)
                if typ in ("WALL", "SLIP"):
                    wall_pairs_c.append(cells)
                    continue
                code = 1 if typ == "INLET" else 2  # 2 = outlet
                if idx == -1:
                    fl.append(cells)
                    fr.append(np.full(cells.size, -1))
                    ff.append(hi_flat[cells])
                else:
                    fl.append(np.full(cells.size, -1))
                    fr.append(cells)
                    ff.append(lo_flat[cells])
                kind.append(np.full(cells.size, code, dtype=np.int8))
            F = {"flat": np.concatenate(ff), "l": np.concatenate(fl).astype(np.int64),
                 "r": np.concatenate(fr).astype(np.int64), "kind": np.concatenate(kind),
                 "shape": tuple(fshape)}
            off = np.array(OFFSETS[ax], dtype=np.float32)
            fijk = np.stack(np.unravel_index(F["flat"], F["shape"]), axis=1)
            F["pos"] = ((fijk + off) * h).astype(np.float32)
            F["z"] = F["pos"][:, 2]
            self.ax_faces.append(F)

        # wall contacts (count per cell) and heater contacts
        self.n_wall = _bc(np.concatenate(wall_pairs_c), None, nc) if wall_pairs_c else np.zeros(nc)
        self.heaters = []
        for i, ht in enumerate(hts):
            cells = np.concatenate(heat_pairs[i]) if heat_pairs[i] else np.zeros(0, np.int64)
            cnt = _bc(cells, None, nc)
            ht["contact"] = cnt  # number of heater faces touching each fluid cell
            ht["n_contact"] = max(float(cnt.sum()), 1.0)
            ht.setdefault("htc", 10.0)
            ht.setdefault("emissions", {})
            self.heaters.append(ht)
        sp = self._solid_pairs
        self.solid_pair_s = np.concatenate([s for s, _ in sp]) if sp else np.zeros(0, np.int64)
        self.solid_pair_c = np.concatenate([c for _, c in sp]) if sp else np.zeros(0, np.int64)
        del self._solid_pairs
        self._sp_u, self._sp_inv = np.unique(self.solid_pair_s, return_inverse=True)
        self._sp_cnt = np.bincount(self._sp_inv, minlength=self._sp_u.size).astype(np.float64)

        # cell neighbour table (-1 = none): +x, -x, +y, -y, +z, -z
        nbc = np.full((nc, 6), -1, dtype=np.int64)
        for ax, F in enumerate(self.ax_faces):
            inner = F["kind"] == 0
            l, r = F["l"][inner], F["r"][inner]
            nbc[l, 2 * ax] = r
            nbc[r, 2 * ax + 1] = l
        self.nbc = nbc

        # heater power schedules
        for ht in self.heaters:
            sch = ht.get("schedule")
            if sch is not None and not callable(sch):
                ts = np.array([a for a, _ in sch], float)
                ws = np.array([b for _, b in sch], float)
                ht["schedule"] = (lambda t, ts=ts, ws=ws: float(np.interp(t, ts, ws)))
            ht["nominal"] = float(ht["value"]) if ht["mode"] == "POWER" else 1.0
            ht.setdefault("radiant_fraction", 0.0)

        # rock: 1D conduction behind every wall cell
        self.rock = None
        if rock is not None and wall_temp is not None:
            wc = np.flatnonzero(self.n_wall > 0)
            M = int(rock.get("nodes", 12))
            depth = float(rock.get("depth", 2.0))
            first = float(rock.get("first", 0.002))
            # geometric spacing from `first` to `depth`
            ratio = 1.0
            for _ in range(60):
                ratio = (depth * (ratio - 1) / first + 1) ** (1.0 / M) if ratio > 1 else 1.5
            dz = first * ratio ** np.arange(M)
            dz *= depth / dz.sum()
            self.rock = {"cells": wc, "area": self.n_wall[wc] * h * h, "dz": dz,
                         "k": float(rock.get("k", 2.0)), "rho_c": float(rock.get("rho_c", 2.3e6)),
                         "T": np.full((wc.size, M), float(wall_temp)), "t_deep": float(wall_temp)}
            rad = np.zeros(wc.size)
            cpos = self.pos_c[wc].astype(np.float64)
            for ht in self.heaters:
                if ht["radiant_fraction"] > 0:
                    src = np.argwhere(ht["mask"]).mean(axis=0) * h + 0.5 * h
                    r2 = np.maximum(((cpos - src) ** 2).sum(1), h * h)
                    w = self.rock["area"] / r2
                    ht["rad_w"] = w / w.sum()
                else:
                    ht["rad_w"] = None
            self.rock["rad"] = rad

        # fans: faces adjacent to fan cells
        self.fans = []
        for fn in fans:
            m = (np.asarray(fn["mask"], dtype=bool) & self.fluid).ravel()
            if not m.any():
                continue
            mc = m[fc]
            sel = []
            for F in self.ax_faces:
                touch = np.zeros(F["l"].size, dtype=bool)
                ok = F["l"] >= 0
                touch[ok] |= mc[F["l"][ok]]
                ok = F["r"] >= 0
                touch[ok] |= mc[F["r"][ok]]
                touch &= F["kind"] == 0
                sel.append(np.flatnonzero(touch))
            self.fans.append({"faces": sel, "velocity": np.asarray(fn["velocity"], dtype=np.float32)})

        # ------------------------------------------------- pressure operator
        a_list, b_list = [], []
        diag = np.zeros(nc)
        rhs_open = []  # (cell, opening value index)
        self.open_val = np.zeros(nc)  # phi at opening cells (set per step)
        for F in self.ax_faces:
            l, r, k = F["l"], F["r"], F["kind"]
            inner = k == 0
            li, ri = l[inner], r[inner]
            both = self.uk[li] & self.uk[ri]
            a_list.append(li[both])
            b_list.append(ri[both])
            diag += _bc(li[both], None, nc) + _bc(ri[both], None, nc)
            one = self.uk[li] ^ self.uk[ri]
            u_cell = np.where(self.uk[li], li, ri)[one]
            o_cell = np.where(self.uk[li], ri, li)[one]
            diag += _bc(u_cell, None, nc)
            rhs_open.append((u_cell, o_cell))
            out = k == 2
            oc = np.where(l[out] >= 0, l[out], r[out])
            oc = oc[self.uk[oc]]
            diag += _bc(oc, None, nc)
        self.pa = np.concatenate(a_list)
        self.pb = np.concatenate(b_list)
        self.p_open_u = np.concatenate([u for u, _ in rhs_open])
        self.p_open_o = np.concatenate([o for _, o in rhs_open])
        self.diag = diag
        self.minv = np.where((diag > 0) & self.uk, 1.0 / np.maximum(diag, 1e-30), 0.0)
        self.has_dirichlet = bool(self.openings) or any(v == "OUTLET" for v in self.faces.values())

        # pairwise cell graph for conservative diffusion (incl. openings)
        self.da = np.concatenate([F["l"][F["kind"] == 0] for F in self.ax_faces])
        self.db = np.concatenate([F["r"][F["kind"] == 0] for F in self.ax_faces])

        # face neighbour table for velocity diffusion
        for F in self.ax_faces:
            fmap = np.full(int(np.prod(F["shape"])), -1, dtype=np.int64)
            fmap[F["flat"]] = np.arange(F["flat"].size)
            fijk = np.stack(np.unravel_index(F["flat"], F["shape"]), axis=1)
            nbs = []
            for d in range(3):
                for s in (1, -1):
                    q = fijk.copy()
                    q[:, d] += s
                    ok = (q[:, d] >= 0) & (q[:, d] < F["shape"][d])
                    idx = np.full(q.shape[0], -1, dtype=np.int64)
                    idx[ok] = fmap[np.ravel_multi_index(q[ok].T, F["shape"])]
                    nbs.append(idx)
            F["nb"] = np.stack(nbs, axis=1)

        # inlet profiles
        self.inlet_vals = []
        for F in self.ax_faces:
            v = np.zeros(F["l"].size, dtype=np.float32)
            sel = F["kind"] == 1
            if sel.any():
                sign = np.where(F["l"][sel] < 0, 1.0, -1.0)
                speed = inlet_profile(F["z"][sel]) if inlet_profile else np.full(sel.sum(), self.uref)
                v[sel] = sign * np.asarray(speed, dtype=np.float32)
            self.inlet_vals.append(v)
        self.has_inlet = any((F["kind"] == 1).any() for F in self.ax_faces)

        # ---------------------------------------------------------- state
        self.vel = [np.zeros(F["shape"], dtype=np.float32) for F in self.ax_faces]
        self.fv = [np.zeros(F["l"].size, dtype=np.float32) for F in self.ax_faces]
        if self.has_inlet:
            for ax, F in enumerate(self.ax_faces):
                if ax < 2 and (F["kind"] == 1).any():
                    sel = F["kind"] == 1
                    lo_side = F["l"][sel] < 0
                    prof = np.abs(self.inlet_vals[ax][sel])
                    sign = np.where(lo_side, 1.0, -1.0)[0]
                    # initial guess: inlet profile everywhere (by height)
                    zs = np.round(F["z"] / h - 0.5).astype(int)
                    table = np.zeros(nz, np.float32)
                    zi = np.round(F["z"][sel] / h - 0.5).astype(int)
                    table[zi] = prof
                    self.fv[ax] = (sign * table[np.clip(zs, 0, nz - 1)]).astype(np.float32)
            self._scatter_vel()
        self.T = np.full(sh, self.t_amb, dtype=np.float32)
        if t_init is not None:
            ti = np.asarray(t_init, dtype=np.float32)
            self.T[...] = ti if ti.ndim == 0 else ti.reshape(sh)
        self.scalars = {}
        for name, spec in (scalars or {}).items():
            bg = float(spec.get("background", 0.0))
            arr = np.full(sh, bg, dtype=np.float32)
            if "initial" in spec:
                ini = np.asarray(spec["initial"], dtype=np.float32)
                arr[...] = ini if ini.ndim == 0 else ini.reshape(sh)
            self.scalars[name] = {"c": arr, "bg": bg}
        self._apply_openings()
        self.phi = np.zeros(nc)
        self.p = np.zeros(sh, dtype=np.float32)

        scales = [self.uref if self.has_inlet else 0.0]
        scales += [float(np.linalg.norm(f["velocity"])) for f in self.fans]
        if self.thermal and (self.heaters or wall_temp is not None or self.openings or t_init is not None):
            dTs = [abs(ht["value"] - self.t_amb) if ht["mode"] == "TEMP" else 10.0 for ht in self.heaters]
            if wall_temp is not None:
                dTs.append(abs(wall_temp - self.t_amb))
            dTs.append(float(np.abs(self.T.ravel()[fc] - self.t_amb).max()) if nc else 0.0)
            beta = 1.0 / (self.t_amb + 273.15)
            height = max(float(self.cell_z.max() - self.cell_z.min()), h) if nc else nz * h
            scales.append(math.sqrt(G * beta * max(max(dTs), 0.5) * height) * 0.5)
        self.u_scale = max(max(scales), 0.2)
        self.time = 0.0
        self.steps = 0
        self.last_cg_iters = 0
        self.residual = 1.0
        self.budget = {}
        self._avg = None
        self.wall_time = 0.0
        self.xp = np
        self.device = "cpu"
        if device == "gpu" or (device == "auto" and gpu_available()):
            self._to_gpu()  # pragma: gpu

    def _to_gpu(self):  # pragma: gpu
        """Move every array used by the time stepping to the GPU (CuPy)."""
        import cupy

        def conv(x):
            if isinstance(x, np.ndarray):
                return cupy.asarray(x)
            if isinstance(x, list):
                return [conv(v) for v in x]
            if isinstance(x, dict):
                return {k: conv(v) for k, v in x.items()}
            return x

        keep = {"faces", "budget", "shape", "rock"}
        for name, val in list(vars(self).items()):
            if name not in keep:
                setattr(self, name, conv(val))
        if self.rock is not None:
            rk = self.rock
            for k in ("cells", "area", "T", "rad"):
                rk[k] = cupy.asarray(rk[k])
        self.xp = cupy
        self.device = "gpu"
        # pressure operator as one sparse matrix: A = diag - (P + P^T), rows of
        # non-unknown cells are empty because diag and pairs only involve unknowns
        from cupyx.scipy import sparse
        n = self.nc
        rows = cupy.concatenate([cupy.arange(n), self.pa, self.pb])
        cols = cupy.concatenate([cupy.arange(n), self.pb, self.pa])
        vals = cupy.concatenate([cupy.where(self.uk, self.diag, 0.0), -cupy.ones(2 * self.pa.size)])
        self._A_gpu = sparse.coo_matrix((vals, (rows, cols)), shape=(n, n)).tocsr()

    def _np(self, a):
        return a if isinstance(a, np.ndarray) else self.xp.asnumpy(a)

    # ------------------------------------------------------------- helpers
    def _scatter_vel(self):
        for ax, F in enumerate(self.ax_faces):
            self.vel[ax].ravel()[F["flat"]] = self.fv[ax]

    def _vel_at(self, q):
        xp = self.xp
        return xp.stack([interp(self.vel[ax], q, self.h, OFFSETS[ax]) for ax in range(3)], axis=1)

    def _cells(self, dense):
        return dense.ravel()[self.fc]

    def _set_cells(self, dense, vals):
        dense.ravel()[self.fc] = vals

    def _fill_solids(self, dense):
        """Solid cells touching air take the mean of their air neighbours (zero-flux walls)."""
        xp = self.xp
        if self.solid_pair_s.size == 0:
            return
        flat = dense.ravel()
        vals = flat[self.fc][self.solid_pair_c]
        s = xp.bincount(self._sp_inv, weights=vals, minlength=self._sp_u.size)
        flat[self._sp_u] = (s / self._sp_cnt).astype(flat.dtype)

    def _apply_openings(self):
        for op in self.openings:
            cells = self.fc[op["cells"]]
            self.T.ravel()[cells] = op.get("T", self.t_amb)
            for name, sc in self.scalars.items():
                sc["c"].ravel()[cells] = op.get("values", {}).get(name, sc["bg"])

    def _boundary_terms(self):
        """Static list per axis of boundary faces: (face, outward sign, inside cell,
        outside cell or -1). Outlets/inlets/openings; built once."""
        if getattr(self, "_bterms", None) is not None:
            return self._bterms
        xp = self.xp
        terms = []
        for F in self.ax_faces:
            l, r, k = F["l"], F["r"], F["kind"]
            fi, sg, ci, co = [], [], [], []
            for code in (2, 1):                     # outlets, inlets: only the outflow counts
                sel = xp.flatnonzero(k == code)
                lo = l[sel] < 0
                fi.append(sel)
                sg.append(xp.where(lo, -1.0, 1.0))
                ci.append(xp.where(lo, r[sel], l[sel]))
                co.append(xp.full(sel.size, -1, dtype=l.dtype))
            if self.openings:
                inner = xp.flatnonzero(k == 0)
                li, ri = l[inner], r[inner]
                for sel_m, sign, cin, cout in ((self.uk[li] & self.opening_c[ri], 1.0, li, ri),
                                               (self.uk[ri] & self.opening_c[li], -1.0, ri, li)):
                    sel = xp.flatnonzero(sel_m)
                    fi.append(inner[sel])
                    sg.append(xp.full(sel.size, sign))
                    ci.append(cin[sel])
                    co.append(cout[sel])
            terms.append((xp.concatenate(fi), xp.concatenate(sg), xp.concatenate(ci), xp.concatenate(co)))
        self._bterms = terms
        return terms

    def _boundary_flux(self, x_cells, bg, dt, open_values):
        """Excess quantity leaving through outlets/openings during dt (advection)."""
        xp = self.xp
        total = 0.0
        for ax, (fi, sg, ci, co) in enumerate(self._boundary_terms()):
            if fi.size == 0:
                continue
            un = sg * self.fv[ax][fi]
            back = xp.where(co >= 0, open_values[xp.maximum(co, 0)] - bg, 0.0)
            total = total + (xp.maximum(un, 0) * (x_cells[ci] - bg) - xp.maximum(-un, 0) * back).sum()
        return float(total) * self.h * self.h * dt

    def _conserve(self, x_new, target_excess, bg):
        """Additive correction so that sum(x - bg) * h^3 over interior cells equals
        the budget. The error is spread in proportion to |x - bg| (where the
        transported quantity actually is)."""
        xp = self.xp
        h3 = self.h ** 3
        inner = self.uk
        ex = x_new[inner] - bg
        err = target_excess - float(ex.sum()) * h3
        w = xp.abs(ex) + 1e-12
        x_new[inner] = bg + ex + err * w / (w.sum() * h3)
        return x_new

    # -------------------------------------------------------------- pressure
    def _A(self, x):
        out = self.diag * x
        out -= _bc(self.pa, x[self.pb], self.nc)
        out -= _bc(self.pb, x[self.pa], self.nc)
        out[~self.uk] = 0.0
        return out

    def _pcg(self, b, x):
        if self.device == "gpu":  # pragma: gpu
            return self._pcg_gpu(b, x)
        r = b - self._A(x)
        bnorm = math.sqrt(_dot(b, b)) or 1.0
        z = self.minv * r
        d = z.copy()
        rz = _dot(r, z)
        it = 0
        for it in range(1, self.cg_maxit + 1):  # noqa: B007 - `it` is reported after the loop
            Ad = self._A(d)
            dAd = _dot(d, Ad)
            if dAd <= 0:
                break
            alpha = rz / dAd
            x += alpha * d
            r -= alpha * Ad
            if math.sqrt(_dot(r, r)) < self.cg_tol * bnorm:
                break
            z = self.minv * r
            rz_new = _dot(r, z)
            d *= rz_new / rz
            d += z
            rz = rz_new
        self.last_cg_iters = it
        return x

    def _pcg_gpu(self, b, x, check_every=8):  # pragma: gpu
        """PCG on the GPU: sparse mat-vec, scalars stay on the device, the
        residual is only read back every `check_every` iterations."""
        A, minv = self._A_gpu, self.minv
        r = b - A @ x
        bnorm = math.sqrt(float(b @ b)) or 1.0
        tol2 = (self.cg_tol * bnorm) ** 2
        if float(r @ r) <= tol2:                      # nothing to solve (e.g. closed room at rest)
            self.last_cg_iters = 0
            return x
        k_upd, k_dir = _pcg_kernels()
        z = minv * r
        d = z.copy()
        rz = r @ z
        it = 0
        for it in range(1, self.cg_maxit + 1):
            Ad = A @ d
            dAd = d @ Ad
            alpha = rz / self.xp.where(dAd > 0, dAd, self.xp.inf)   # 0 instead of 0/0
            k_upd(alpha, d, Ad, minv, x, r, z)          # x += a d; r -= a Ad; z = M r
            if it % check_every == 0 and float(r @ r) < tol2:
                break
            rz_new = r @ z
            k_dir(z, rz_new / self.xp.where(rz != 0, rz, self.xp.inf), d)   # d = z + beta d
            rz = rz_new
        self.last_cg_iters = it
        return x

    def _div_cells(self):
        xp = self.xp
        D = xp.zeros(self.nc)
        for ax, F in enumerate(self.ax_faces):
            u = self.fv[ax].astype(xp.float64)
            l, r = F["l"], F["r"]
            ok = l >= 0
            D += _bc(l[ok], u[ok], self.nc)
            ok = r >= 0
            D -= _bc(r[ok], u[ok], self.nc)
        return D

    def divergence(self):
        xp = self.xp
        out = xp.zeros(self.shape)
        out.ravel()[self.fc] = self._div_cells() * self.uk
        return self._np(out)

    def project(self, dt):
        xp = self.xp
        D = self._div_cells()
        phi_open = xp.zeros(self.nc)
        for op in self.openings:
            phi_open[op["cells"]] = op.get("p", 0.0) * dt / (RHO * self.h)
        b = -D
        b += _bc(self.p_open_u, phi_open[self.p_open_o], self.nc)
        b[~self.uk] = 0.0
        b[self.diag == 0] = 0.0
        if not self.has_dirichlet:
            sel = (self.diag > 0) & self.uk
            if sel.any():
                b[sel] -= b[sel].mean()
        x = xp.where(self.uk, self.phi, 0.0)
        x = self._pcg(b, x)
        phi = xp.where(self.uk, x, phi_open)
        self.phi = phi
        for ax, F in enumerate(self.ax_faces):
            l, r, k = F["l"], F["r"], F["kind"]
            pl = xp.where(l >= 0, phi[xp.maximum(l, 0)], 0.0)
            pr = xp.where(r >= 0, phi[xp.maximum(r, 0)], 0.0)
            upd = k != 1
            self.fv[ax][upd] -= (pr - pl)[upd].astype(xp.float32)
        self._scatter_vel()
        p = phi * RHO * self.h / max(dt, 1e-9)
        self.p = xp.zeros(self.shape, xp.float32)
        self.p.ravel()[self.fc] = p

    # ------------------------------------------------------------------ step
    def _advect_cells(self, dense, qb, inlet_value):
        xp = self.xp
        out = interp(dense, qb, self.h)
        if inlet_value is not None and self.has_inlet:
            ext = xp.asarray(self.shape) * self.h
            for face, typ in self.faces.items():
                if typ != "INLET":
                    continue
                ax, idx = FACE_AXIS[face]
                outside = qb[:, ax] < 0 if idx == 0 else qb[:, ax] > ext[ax]
                out[outside] = inlet_value
        return out.astype(xp.float32)

    def _diffuse_cells(self, x, k):
        """k: scalar or per-pair (da, db) array of nu*dt/h^2."""
        flux = k * (x[self.db] - x[self.da])
        return x + _bc(self.da, flux, self.nc) - _bc(self.db, flux, self.nc)

    def _nb_range(self, x, nb):
        """min / max of x over each entry and its neighbours (limiter for BFECC)."""
        xp = self.xp
        v = xp.where(nb >= 0, x[xp.maximum(nb, 0)], x[:, None])
        return xp.minimum(v.min(axis=1), x), xp.maximum(v.max(axis=1), x)

    def _bfecc_cells(self, dense, qb, qf):
        xp = self.xp
        x0 = self._cells(dense).astype(xp.float64)
        x1 = interp(dense, qb, self.h).astype(xp.float64)
        tmp = dense.copy()
        self._set_cells(tmp, x1.astype(xp.float32))
        self._fill_solids(tmp)
        xb = interp(tmp, qf, self.h)
        xc = x0 + 0.5 * (x0 - xb)
        self._set_cells(tmp, xc.astype(xp.float32))
        self._fill_solids(tmp)
        x2 = interp(tmp, qb, self.h).astype(xp.float64)
        # limiter: range of the old values around the departure cell
        dep = self._departure_cell(qb)
        lo, hi = self._nb_range(x0, self.nbc)
        return xp.clip(x2, lo[dep], hi[dep])

    def _departure_cell(self, qb):
        xp = self.xp
        ijk = xp.clip(xp.floor(qb / self.h).astype(xp.int64), 0, xp.asarray(self.shape) - 1)
        c = self.cmap[xp.ravel_multi_index(ijk.T, self.shape)]
        own = xp.arange(qb.shape[0])
        return xp.where(c >= 0, c, own) if qb.shape[0] == self.nc else xp.maximum(c, 0)

    def _bfecc_faces(self, ax, F, pos, qf_back, dt):
        xp = self.xp
        vel = self.vel[ax]
        off = OFFSETS[ax]
        v0 = self.fv[ax].astype(xp.float64)
        v1 = interp(vel, qf_back, self.h, off).astype(xp.float64)
        tmp = xp.zeros_like(vel)
        tmp.ravel()[F["flat"]] = v1
        qfw = pos + dt * self._vel_at(pos)
        vb = interp(tmp, qfw, self.h, off)
        tmp.ravel()[F["flat"]] = v0 + 0.5 * (v0 - vb)
        v2 = interp(tmp, qf_back, self.h, off).astype(xp.float64)
        # limiter: range of the old face values around the departure face
        fi = xp.clip(xp.floor(qf_back / self.h - xp.asarray(off) + 0.5).astype(xp.int64), 0,
                     xp.asarray(F["shape"]) - 1)
        if "fmap" not in F:
            F["fmap"] = xp.full(int(np.prod(F["shape"])), -1, dtype=xp.int64)
            F["fmap"][F["flat"]] = xp.arange(F["flat"].size)
        dep = F["fmap"][xp.ravel_multi_index(fi.T, F["shape"])]
        dep = xp.where(dep >= 0, dep, xp.arange(dep.size))
        lo, hi = self._nb_range(v0, F["nb"])
        return xp.clip(v2, lo[dep], hi[dep]).astype(xp.float32)

    def cell_velocity_compressed(self):
        """Cell-centre velocity of the fluid cells (nc, 3) from face values."""
        xp = self.xp
        U = xp.zeros((self.nc, 3))
        for ax, F in enumerate(self.ax_faces):
            u = self.fv[ax].astype(xp.float64)
            ok = F["l"] >= 0
            U[:, ax] += 0.5 * _bc(F["l"][ok], u[ok], self.nc)
            ok = F["r"] >= 0
            U[:, ax] += 0.5 * _bc(F["r"][ok], u[ok], self.nc)
        return U

    def eddy_viscosity(self):
        """Smagorinsky nu_t = (cs h)^2 sqrt(2 S:S) on fluid cells (m2/s)."""
        xp = self.xp
        U = self.cell_velocity_compressed()
        nb = self.nbc
        grad = xp.zeros((self.nc, 3, 3))  # dU_i / dx_j
        for j in range(3):
            up = xp.where((nb[:, 2 * j] >= 0)[:, None], U[xp.maximum(nb[:, 2 * j], 0)], 0.0)
            dn = xp.where((nb[:, 2 * j + 1] >= 0)[:, None], U[xp.maximum(nb[:, 2 * j + 1], 0)], 0.0)
            grad[:, :, j] = (up - dn) / (2 * self.h)
        S = 0.5 * (grad + grad.transpose(0, 2, 1))
        mag = xp.sqrt(2.0 * (S * S).sum(axis=(1, 2)))
        return (self.cs * self.h) ** 2 * mag

    def heater_power(self, ht, t=None):
        t = self.time if t is None else t
        if ht["mode"] != "POWER":
            return 0.0
        sch = ht.get("schedule")
        return float(sch(t)) if sch is not None else float(ht["value"])

    def _rock_step(self, dt, q_surf):
        """Implicit 1D conduction in every rock column; q_surf (W/m2) into the rock."""
        xp = self.xp
        rk = self.rock
        T, dz, k, rc = rk["T"], rk["dz"], rk["k"], rk["rho_c"]     # dz: numpy (M nodes)
        n, M = T.shape
        cap = rc * dz / dt                       # per node, per m2
        dist = 0.5 * (dz[1:] + dz[:-1])
        g = k / dist                            # conductance between nodes
        g_deep = k / (0.5 * dz[-1])
        a = np.zeros(M)
        b = cap.copy()
        cc = np.zeros(M)
        b[:-1] += g
        b[1:] += g
        a[1:] = -g
        cc[:-1] = -g
        b[-1] += g_deep
        d = T * xp.asarray(cap)
        d[:, 0] += q_surf
        d[:, -1] += g_deep * rk["t_deep"]
        # Thomas algorithm, vectorised over columns (coefficients on the CPU)
        cp = np.zeros(M)
        dp = xp.zeros((n, M))
        cp[0] = cc[0] / b[0]
        dp[:, 0] = d[:, 0] / b[0]
        for i in range(1, M):
            den = b[i] - a[i] * cp[i - 1]
            cp[i] = cc[i] / den if i < M - 1 else 0.0
            dp[:, i] = (d[:, i] - a[i] * dp[:, i - 1]) / den
        T[:, -1] = dp[:, -1]
        for i in range(M - 2, -1, -1):
            T[:, i] = dp[:, i] - cp[i] * T[:, i + 1]

    @property
    def rock_surface(self):
        """Surface temperature of the rock at every wall cell (compressed index, degC)."""
        return None if self.rock is None else (self._np(self.rock["cells"]), self._np(self.rock["T"][:, 0]))

    def step(self):
        xp = self.xp
        h = self.h
        umax = max((float(xp.abs(v).max()) if v.size else 0.0) for v in self.fv)
        dt = self.cfl * h / max(umax, self.u_scale)
        nu = self.mixing
        if nu * dt / (h * h) > 0.15:
            nu = 0.15 * h * h / dt
        k = nu * dt / (h * h)
        h3 = h ** 3
        k_pair = k_face = None
        if self.turbulence:
            nu_c = xp.minimum(self.mixing + self.eddy_viscosity(), 0.15 * h * h / dt)
            self.nu_t = nu_c
            k_pair = 0.5 * (nu_c[self.da] + nu_c[self.db]) * dt / (h * h) / self.pr_t
            k_face = []
            for F in self.ax_faces:
                nl = xp.where(F["l"] >= 0, nu_c[xp.maximum(F["l"], 0)], xp.nan)
                nr = xp.where(F["r"] >= 0, nu_c[xp.maximum(F["r"], 0)], xp.nan)
                k_face.append((xp.nan_to_num(xp.nanmean(xp.stack([nl, nr]), axis=0)) * dt / (h * h))
                              .astype(xp.float32))
            nu = 1.0  # flag: diffusion on
        bfecc = self.advection == "BFECC" and not self.has_inlet

        # ---- scalars and temperature: advect + conserve
        q = self.pos_c
        vq = self._vel_at(q)
        qb = q - dt * vq
        qf = q + dt * vq
        fields = []
        if self.thermal:
            fields.append(("T", self.T, self.t_amb))
        for name, sc in self.scalars.items():
            fields.append((name, sc["c"], sc["bg"]))
        new_cells = {}
        for name, dense, bg in fields:
            self._fill_solids(dense)
            x_old = self._cells(dense).astype(xp.float64)
            open_vals = x_old  # opening cells hold outside values
            excess_old = float((x_old[self.uk] - bg).sum()) * h3
            outflow = self._boundary_flux(x_old, bg, dt, open_vals)
            if bfecc:
                x = self._bfecc_cells(dense, qb, qf)
            else:
                x = self._advect_cells(dense, qb, bg).astype(xp.float64)
            x = self._conserve(x, excess_old - outflow, bg)
            if nu > 0:
                x = self._diffuse_cells(x, k if k_pair is None else k_pair)
            new_cells[name] = x
            self.budget[name] = self.budget.get(name, 0.0) - outflow

        # ---- momentum: advect open faces
        newv = []
        for ax, F in enumerate(self.ax_faces):
            pos = F["pos"]
            qfb = pos - dt * self._vel_at(pos)
            if bfecc:
                v = self._bfecc_faces(ax, F, pos, qfb, dt)
            else:
                v = interp(self.vel[ax], qfb, h, OFFSETS[ax]).astype(xp.float32)
            inl = F["kind"] == 1
            v[inl] = self.inlet_vals[ax][inl]
            newv.append(v)
        old = self.fv
        self.fv = newv
        if nu > 0:
            for ax, F in enumerate(self.ax_faces):
                v = self.fv[ax]
                nbv = xp.where(F["nb"] >= 0, v[xp.maximum(F["nb"], 0)], 0.0)
                lap = nbv.sum(axis=1) - 6.0 * v
                v += ((k if k_face is None else k_face[ax]) * lap).astype(xp.float32)
                v[F["kind"] == 1] = self.inlet_vals[ax][F["kind"] == 1]

        # ---- sources, walls, buoyancy
        if self.thermal:
            T = new_cells["T"]
            if self.wall_temp is not None and self.wall_htc > 0:
                a = self.wall_htc * self.n_wall * dt / (RHO * CP * h)
                if self.rock is None:
                    Tn = (T + a * self.wall_temp) / (1.0 + a)
                else:
                    wc = self.rock["cells"]
                    Ts = xp.full(self.nc, 0.0)
                    Ts[wc] = self.rock["T"][:, 0]
                    Tn = (T + a * Ts) / (1.0 + a)
                    Tn[self.opening_c] = T[self.opening_c]
                self.budget["wall_heat_J"] = self.budget.get("wall_heat_J", 0.0) + \
                    float(((Tn - T)[self.uk]).sum()) * h3 * RHO * CP
                if self.rock is not None:
                    q_conv = (T - Tn)[wc] * RHO * CP * h3 / dt / self.rock["area"]  # W/m2 into rock
                    q_conv[self.opening_c[wc]] = 0.0
                    q_rad = xp.zeros(wc.size)
                    for ht in self.heaters:
                        if ht.get("rad_w") is not None:
                            p_rad = ht["radiant_fraction"] * self.heater_power(ht, self.time + 0.5 * dt)
                            q_rad += p_rad * ht["rad_w"] / self.rock["area"]
                    self.budget["radiant_J"] = self.budget.get("radiant_J", 0.0) + \
                        float((q_rad * self.rock["area"]).sum()) * dt
                    self._rock_step(dt, q_conv + q_rad)
                T = Tn
            for ht in self.heaters:
                if ht["mode"] == "TEMP":
                    a = ht["htc"] * ht["contact"] * dt / (RHO * CP * h)
                    T = (T + a * ht["value"]) / (1.0 + a)
                else:
                    pw = self.heater_power(ht, self.time + 0.5 * dt)
                    if ht.get("rad_w") is not None:
                        pw *= 1.0 - ht["radiant_fraction"]
                    T = T + pw * dt * ht["contact"] / (ht["n_contact"] * RHO * CP * h3)
            new_cells["T"] = T
        for ht in self.heaters:
            scale = self.heater_power(ht, self.time + 0.5 * dt) / ht["nominal"] if ht["mode"] == "POWER" else 1.0
            for name, rate in ht["emissions"].items():
                if name in new_cells:
                    new_cells[name] = new_cells[name] + scale * rate * dt * ht["contact"] / (ht["n_contact"] * h3)
                    self.budget[name] = self.budget.get(name, 0.0) + scale * rate * dt
        for name, x in new_cells.items():
            dense = self.T if name == "T" else self.scalars[name]["c"]
            if name != "T":
                x = xp.maximum(x, 0.0)
            self._set_cells(dense, x.astype(xp.float32))
        self._apply_openings()
        if self.thermal:
            beta = 1.0 / (self.t_amb + 273.15)
            F = self.ax_faces[2]
            inner = F["kind"] == 0
            Tc = self._cells(self.T)
            Tf = 0.5 * (Tc[F["l"][inner]] + Tc[F["r"][inner]])
            self.fv[2][inner] += (dt * G * beta * (Tf - self.t_amb)).astype(xp.float32)

        for fn in self.fans:
            for ax in range(3):
                self.fv[ax][fn["faces"][ax]] = fn["velocity"][ax]

        # outlets: no backflow, zero-gradient handled by projection
        for ax, F in enumerate(self.ax_faces):
            out = F["kind"] == 2
            if out.any():
                lo = F["l"][out] < 0
                v = self.fv[ax][out]
                self.fv[ax][out] = xp.where(lo, xp.minimum(v, 0), xp.maximum(v, 0))
        self._scatter_vel()
        self.project(dt)

        diff = max((float(xp.abs(self.fv[ax] - old[ax]).mean()) if old[ax].size else 0.0) for ax in range(3))
        self.residual = diff / max(self.u_scale, 1e-6)
        self.time += dt
        self.steps += 1
        self.last_dt = dt
        return dt

    # -------------------------------------------------------------- results
    def cell_velocity(self):
        xp = self.xp
        u, v, w = self.vel
        U = xp.stack([0.5 * (u[1:] + u[:-1]), 0.5 * (v[:, 1:] + v[:, :-1]),
                      0.5 * (w[:, :, 1:] + w[:, :, :-1])], axis=-1)
        U[self.solid] = 0.0
        return self._np(U)

    def snapshot(self):
        out = {"U": self.cell_velocity(), "p": self._np(self.p)}
        if self.thermal:
            T = self.T.copy()
            self._fill_solids(T)
            out["T"] = self._np(T)
        for name, sc in self.scalars.items():
            c = sc["c"].copy()
            self._fill_solids(c)
            out[name] = self._np(c)
        return out

    def total(self, name):
        """Excess amount above background in interior air (kg, or J for 'T')."""
        h3 = self.h ** 3
        if name == "T":
            return float((self._cells(self.T)[self.uk] - self.t_amb).sum()) * h3 * RHO * CP
        sc = self.scalars[name]
        return float((self._cells(sc["c"])[self.uk] - sc["bg"]).sum()) * h3

    def _accumulate(self, dt):
        xp = self.xp
        snap = self.snapshot()
        if self._avg is None:
            self._avg = {k: v.astype(xp.float64) * dt for k, v in snap.items()}
            self._avg_t = dt
        else:
            for k, v in snap.items():
                self._avg[k] += v * dt
            self._avg_t += dt

    def averaged(self):
        xp = self.xp
        if self._avg is None:
            return self.snapshot()
        return {k: (v / self._avg_t).astype(xp.float32) for k, v in self._avg.items()}

    def run(self, t_end, average_from=0.7, max_steps=100000, callback=None):
        """Advance until simulated time t_end (s). Fields after `average_from`
        fraction of t_end are time-averaged. callback(solver) -> True stops."""
        t0 = time.time()
        while self.time < t_end and self.steps < max_steps and not self.stop_requested:
            dt = self.step()
            if self.time >= average_from * t_end:
                self._accumulate(dt)
            if callback and callback(self):
                break
        self.wall_time = time.time() - t0
        return self.averaged()
