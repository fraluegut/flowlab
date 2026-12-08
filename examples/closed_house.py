"""A fully sealed pit house: how long does it take to warm up, and what happens to the air?

Same excavated room as examples/pit_house.py, but with no way in or out: the
hatch is covered, and there is no ventilator or tunnel. No cold air comes in and
the heat of the fire stays inside, shared between the air and the ground.

The fire is the same load of wood as examples/pit_house_night.py (pine kindling
and a holm oak log, flowlab/core/fire.py), but now it breathes the room's air:

* Oxygen. Every joule released uses oxygen: 13.1 MJ per kg of O₂ (Huggett's
  rule, valid for almost any organic fuel). The missing O₂ is carried with the
  flow as one more scalar ("o2_used").
* The fire chokes. The burning rate falls with the O₂ of the air reaching the
  hearth: m/m₀ = 0.1·X_O₂(%) − 1.09 (Peatross and Beyler, 1997), that is
  100 % at 20.9 % O₂, ~40 % at 15 %, and nothing below ~11 %. Wood that does not
  burn is kept for later (the fire lasts longer, at lower power).
* CO₂, CO and soot come out as on the open night, in proportion to the power.
  Model limit: with little oxygen real combustion gives much more CO per kg of
  wood; here the open-air yield is kept, so the CO is a lower bound.

It is an extreme case on purpose: a sealed room with a fire inside. Real houses
have gaps; this one has none.

    python3 examples/closed_house.py                      # 8 h on the GPU
    CLOSED_HOUSE_H=2 python3 examples/closed_house.py     # shorter
    python3 examples/closed_house.py --videos <folder>    # remake the videos without simulating
    blender -b --factory-startup --python examples/closed_house_blender.py -- <folder>

Output in examples/output/closed_house/<timestamp>/
"""
import csv
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)
import matplotlib
from pit_house import (
    CX,
    CY,
    LBL,
    LX,
    LY,
    LZ,
    R_PIT,
    ROCKC,
    ROOF_Z,
    SOIL,
    T_SOIL,
    TEXT,
    TEXT2,
    Z_SIT,
    H,
    co2_ppm,
    geometry,
    visibility,
)
from pit_house_night import WOOD, clock, co_ppm, elapsed

from flowlab.core import fire
from flowlab.core.grid import FieldGrid
from flowlab.core.solver import RHO, GridSolver

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import animation
from matplotlib.colors import LogNorm, TwoSlopeNorm

OUT = os.environ.get("CLOSED_HOUSE_OUT") or os.path.join(ROOT, "examples", "output", "closed_house",
                                                         time.strftime("%Y%m%d-%H%M%S"))
FIELDS_DIR = os.path.join(OUT, "fields")

# ------------------------------------------------------------- parameters
T_END = float(os.environ.get("CLOSED_HOUSE_H", 8)) * 3600.0
DEVICE = os.environ.get("FLOWLAB_DEVICE", "auto")
T_INIT = T_SOIL                      # room and ground at 10 °C when the fire is lit
FRAME_DT, FPS = 20.0, 8              # 8 h = 1441 frames = 3 min of video
SNAP_MIN = [5, 15, 30, 60, 90, 120, 180, 240, 300, 360, 420, 480]
FIELD_MIN = [15, 30, 60, 120, 180, 240, 360, 480]
O2_EVERY = 10                        # steps between readings of the O₂ the fire breathes
HUGGETT = 13.1e6                     # J per kg of O₂ consumed
X_O2_AIR = 0.2095
ISO = [12, 14, 16, 18, 20, 22, 25, 30, 40]        # isotherms (°C)
COMFORT = (16, 18)
O2_LIMITS = [(19.5, "19.5 %: oxygen-deficient air"), (16, "16 %: impaired coordination")]
CO_LIMITS = [(35, "35 ppm: 8 h limit"), (200, "200 ppm: headache"), (800, "800 ppm: dizziness, 45 min"),
             (1600, "1600 ppm: fatal within 2 h")]
BURN = fire.burn(WOOD, 24 * 3600.0, dt=1.0)      # open-air burn; the fire clock slows down without O₂


def o2_frac(deficit):
    """O₂ mole fraction from the O₂ used (kg/m³)."""
    return X_O2_AIR - deficit / RHO * (28.97 / 32.0)


def burn_factor(x_o2):
    """Peatross and Beyler (1997): relative burning rate against O₂ (mole fraction)."""
    return float(np.clip(0.1 * x_o2 * 100.0 - 1.09, 0.0, 1.0))


class Fire:
    """Fire clock: runs slower when oxygen is short."""

    def __init__(self):
        self.t_eff = 0.0
        self.f = 1.0

    def power(self, key):
        return self.f * float(np.interp(self.t_eff, BURN["t"], BURN[key]))

    def heaters(self, mask):
        hts = fire.heaters(BURN, mask)
        for ht in hts:
            key = "P_flame" if ht["name"] == "flames" else "P_char"
            ht["schedule"] = (lambda t, key=key: self.power(key))
            ht["emissions"]["o2_used"] = ht["value"] / HUGGETT
        return hts


def closed_geometry():
    air, _, hearth, bench, _above = geometry(deflector=True, ventilator=False)
    z = (np.arange(air.shape[2]) + 0.5) * H
    air &= z[None, None, :] < ROOF_Z               # hatch covered: the roof is continuous
    x = (np.arange(air.shape[0]) + 0.5) * H
    y = (np.arange(air.shape[1]) + 0.5) * H
    X, Y, Z = np.meshgrid(x, y, z, indexing="ij")
    breath = air & (np.hypot(X - CX, Y - CY) < 0.6) & (Z < 0.4)   # air reaching the hearth
    return air, hearth & air, bench & air, breath


# ------------------------------------------------------------- simulation
def run():
    air, hearth, bench, breath = closed_geometry()
    fr = Fire()
    s = GridSolver(air.shape, H, ~air, {}, thermal=True, t_amb=T_INIT, t_init=T_INIT, mixing=0.0005, cfl=2.0,
                   heaters=fr.heaters(hearth), openings=[], wall_temp=T_SOIL, wall_htc=3.0,
                   scalars={"co2": {"background": 0.0}, "soot": {"background": 0.0}, "co": {"background": 0.0},
                            "o2_used": {"background": 0.0}},
                   advection="BFECC", turbulence="smagorinsky", rock=SOIL, device=DEVICE)
    xp = s.xp
    breath_x = xp.asarray(breath)
    jc, ks = int(CY / H), int(Z_SIT / H)
    vol = float(air.sum()) * H ** 3
    print(f"room air {vol:.1f} m³ · O₂ {vol * RHO * 0.232:.1f} kg", flush=True)
    frames, rows = [], []
    t0, nxt = time.time(), 0.0
    field_t = [m * 60.0 for m in FIELD_MIN if m * 60 <= T_END]
    field_m = [m for m in FIELD_MIN if m * 60 <= T_END]
    x_fire = X_O2_AIR
    while True:
        if s.time >= nxt:
            sn = s.snapshot()
            U, T = sn["U"], sn["T"]
            co2, co, vis = co2_ppm(sn["co2"]), co_ppm(sn["co"]), visibility(sn["soot"])
            o2 = o2_frac(sn["o2_used"]) * 100.0
            f32 = np.float32
            frames.append({"t": s.time, "T": T[:, jc, :].astype(f32), "u": U[:, jc, :, 0].astype(f32),
                           "w": U[:, jc, :, 2].astype(f32), "o2": o2[:, jc, :].astype(f32),
                           "co": co[:, jc, :].astype(f32), "T_plan": T[:, :, ks].astype(f32),
                           "o2_plan": o2[:, :, ks].astype(f32)})
            rows.append({"t_s": round(s.time, 1), "clock": clock(s.time),
                         "P_flame_kW": round(fr.power("P_flame") / 1e3, 3),
                         "P_embers_kW": round(fr.power("P_char") / 1e3, 3),
                         "fire_relative": round(fr.f, 3),
                         "wood_burnt_h": round(fr.t_eff / 3600, 3),
                         "T_bench": round(float(T[bench].mean()), 2),
                         "T_air_mean": round(float(T[air].mean()), 2),
                         "T_ceiling": round(float(T[air & (np.arange(air.shape[2]) * H > ROOF_Z - 0.4)].mean()), 2),
                         "T_floor": round(float(T[:, :, 0][air[:, :, 0]].mean()), 2),
                         "T_wall": round(float(s.rock["T"][:, 0].mean()), 2),
                         "O2_bench_pct": round(float(o2[bench].mean()), 3),
                         "O2_hearth_pct": round(x_fire * 100, 3),
                         "O2_mean_pct": round(float(o2[air].mean()), 3),
                         "CO_bench_ppm": round(float(co[bench].mean()), 1),
                         "CO2_bench_ppm": round(float(co2[bench].mean()), 0),
                         "vis_bench_m": round(float(vis[bench].mean()), 2)})
            if field_t and s.time >= field_t[0] - 0.5 * FRAME_DT:
                m = field_m.pop(0)
                field_t.pop(0)
                g = FieldGrid((0, 0, 0), np.eye(3), H, air.shape,
                              {"U": U.astype(f32), "p": sn["p"].astype(f32), "T": T.astype(f32),
                               "O2_pct": o2.astype(f32), "co_ppm": co.astype(f32),
                               "co2_ppm": co2.astype(f32), "visibility": vis.astype(f32)},
                              ~air, {"uref": 1.0, "backend": "BUILTIN", "t_amb": T_INIT, "time": s.time, "case": "A",
                                     "description": "fully sealed", "clock": clock(s.time),
                                     "hearth_label": "hearth (holm oak log)"})
                g.save(os.path.join(FIELDS_DIR, f"case_A_{m:03d}min.npz"))
            nxt += FRAME_DT
            if len(rows) % 90 == 1:
                r = rows[-1]
                print(f"  {elapsed(s.time)} ({clock(s.time)}) · {time.time() - t0:.0f} s · T {r['T_bench']:.1f} °C"
                      f" · O₂ {r['O2_bench_pct']:.2f} % · CO {r['CO_bench_ppm']:.0f} ppm · fire "
                      f"{r['P_flame_kW'] + r['P_embers_kW']:.2f} kW ({fr.f * 100:.0f} %)", flush=True)
        if s.time >= T_END:
            break
        if s.steps % O2_EVERY == 0:
            x_fire = float(o2_frac(float(s.scalars["o2_used"]["c"][breath_x].mean())))
            fr.f = burn_factor(x_fire)
        t_before = s.time
        s.step()
        fr.t_eff += (s.time - t_before) * fr.f
    print(f"{s.steps} steps, {time.time() - t0:.0f} s", flush=True)
    with open(os.path.join(OUT, "case_A_series.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    return {"air": air, "frames": frames, "rows": rows}


FRAME_KEYS = ["t", "T", "u", "w", "o2", "co", "T_plan", "o2_plan"]


def save_video_data(res, path):
    data = {"air": res["air"]}
    for f in FRAME_KEYS:
        data[f] = np.array([fr[f] for fr in res["frames"]], dtype=np.float32)
    np.savez_compressed(path, **data)


def load_video_data(run_dir):
    with np.load(os.path.join(run_dir, "video_data.npz")) as d:
        arrs = {f: d[f] for f in FRAME_KEYS}
        air = d["air"]
    frames = [{f: arrs[f][i] for f in FRAME_KEYS} for i in range(len(arrs["t"]))]
    with open(os.path.join(run_dir, "case_A_series.csv")) as fh:
        rows = [{q: (v if q == "clock" else float(v)) for q, v in row.items()} for row in csv.DictReader(fh)]
    return {"air": air, "frames": frames, "rows": rows}


# ------------------------------------------------------------- drawing
plt.rcParams.update({"font.size": 9.5, "axes.edgecolor": TEXT2, "xtick.color": TEXT2, "ytick.color": TEXT2})
CM_T = plt.get_cmap("RdBu_r").copy()
CM_T.set_bad(ROCKC)
NORM_T = TwoSlopeNorm(vcenter=T_INIT, vmin=T_INIT - 2, vmax=45)
CM_O2 = plt.get_cmap("viridis").copy()
CM_O2.set_bad(ROCKC)
CM_CO = plt.get_cmap("magma_r").copy()
CM_CO.set_bad(ROCKC)
NORM_CO = LogNorm(vmin=10, vmax=5000, clip=True)


def series(res, key):
    return np.array([r[key] for r in res["rows"]])


def hours(res):
    return series(res, "t_s") / 3600


def first_time(res, key, value):
    """Hours until `key` first reaches `value` (None if it never does)."""
    v = series(res, key)
    i = np.argmax(v >= value) if (v >= value).any() else None
    return None if i is None else float(hours(res)[i])


def label_closed(a, full=True):
    """Labels on the vertical section of the sealed house."""
    if not full:
        return
    for txt, xy, xyt in (("hatch covered", (CX, ROOF_Z + 0.05), (CX + 0.9, 2.65)),
                         ("deflector (slab)", (CX - 1.68, 0.6), (CX - 1.5, 1.35)),
                         ("bench (0.9 m)", (CX + 2.0, Z_SIT), (CX + 1.65, 1.55)),
                         ("hearth", (CX, 0.08), (CX + 0.7, 0.35)),
                         ("earth", (0.5, 1.5), (0.45, 2.55))):
        a.annotate(txt, xy, xyt, **LBL)


def draw_isotherms(a, T, sol, ext):
    """Isotherms over the slice; the comfort ones (16 and 18 °C) green and thicker."""
    Tm = np.ma.masked_where(sol, T).T
    nx, nz = T.shape
    x = np.linspace(ext[0], ext[1], nx + 1)
    z = np.linspace(ext[2], ext[3], nz + 1)
    xc, zc = 0.5 * (x[1:] + x[:-1]), 0.5 * (z[1:] + z[:-1])
    lv = [v for v in ISO if Tm.min() < v < Tm.max()]
    if not lv:
        return None
    cols = ["#13a34a" if v in COMFORT else "#222222" for v in lv]
    lws = [1.6 if v in COMFORT else 0.7 for v in lv]
    cs = a.contour(xc, zc, Tm, levels=lv, colors=cols, linewidths=lws)
    a.clabel(cs, fmt="%d °C", fontsize=6.5, inline=True)
    return cs


def limit_lines(g, limits, vmax_seen, xmax, below=False):
    for y, txt in limits:
        if (below and y > vmax_seen) or (not below and y < vmax_seen * 1.5):
            g.axhline(y, color="#c0392b", lw=0.8, ls="--")
            g.text(0.01 * xmax, y, txt, fontsize=6.5, color="#c0392b", va="bottom")


def graphs(fig, gs_cell, res):
    """Column of charts: fire, temperature, O₂ and CO; returns (lines, cursors)."""
    tm = hours(res)
    sub = gs_cell.subgridspec(4, 1, hspace=0.55)
    lines, cursors = [], []
    defs = [("fire", "Fire (kW): flames + embers"), ("T", "Temperature (°C)"),
            ("O2", "Oxygen, % by volume"), ("CO", "CO (ppm)")]
    for r, (kind, title) in enumerate(defs):
        g = fig.add_subplot(sub[r])
        if kind == "fire":
            pf, pc = series(res, "P_flame_kW"), series(res, "P_embers_kW")
            g.stackplot(tm, pf, pc, colors=["#f47230", "#8b1e0e"], labels=["flames", "embers"], alpha=0.85)
            g.set_ylim(0, (pf + pc).max() * 1.15 + 1e-6)
            g.legend(fontsize=7, frameon=False, loc="upper right")
        elif kind == "T":
            g.axhspan(*COMFORT, color="#13a34a", alpha=0.12, lw=0)
            g.text(0.01 * tm[-1], COMFORT[1], "comfort 16–18 °C", fontsize=6.5, color="#13a34a", va="bottom")
            for key, col, lab in (("T_bench", "#257de0", "bench (0.9 m)"), ("T_ceiling", "#c0392b", "under the roof"),
                                  ("T_floor", "#00a3a3", "floor"), ("T_wall", "#8a7556", "earth surface")):
                v = series(res, key)
                ln, = g.plot(tm[:1], v[:1], color=col, lw=1.6, label=lab)
                lines.append((ln, v))
            allv = np.concatenate([v for _, v in lines[-4:]])
            g.set_ylim(min(allv.min(), COMFORT[0]) - 1, max(allv.max(), COMFORT[1]) + 1)
            g.legend(fontsize=6.5, frameon=False, loc="upper right", ncol=2)
        elif kind == "O2":
            v = series(res, "O2_bench_pct")
            ln, = g.plot(tm[:1], v[:1], color="#2a9d8f", lw=1.8, label="bench")
            lines.append((ln, v))
            v2 = series(res, "O2_hearth_pct")
            ln, = g.plot(tm[:1], v2[:1], color="#f47230", lw=1.2, ls="--", label="air reaching the fire")
            lines.append((ln, v2))
            lo = min(v.min(), v2.min())
            g.set_ylim(min(lo - 0.3, 15.5), 21.2)
            limit_lines(g, O2_LIMITS, lo, tm[-1], below=False)
            g.legend(fontsize=6.5, frameon=False, loc="upper right")
        else:
            v = series(res, "CO_bench_ppm")
            ln, = g.plot(tm[:1], v[:1], color="#c0392b", lw=1.8)
            lines.append((ln, v))
            g.set_ylim(0, max(v.max() * 1.15, 50))
            limit_lines(g, CO_LIMITS, v.max(), tm[-1])
        g.set_xlim(0, tm[-1])
        g.set_title(title, loc="left", fontsize=9.5)
        g.grid(color="#eeeeee")
        if r == 3:
            g.set_xlabel("hours since lighting")
        else:
            g.set_xticklabels([])
        cursors.append(g.axvline(0, color=TEXT, lw=1))
    return lines, cursors


def header(fig, title, subtitle):
    fig.text(0.04, 0.955, title, fontsize=14, color=TEXT)
    for n, line in enumerate(subtitle.split("\n")):
        fig.text(0.04, 0.927 - 0.02 * n, line, fontsize=9, color=TEXT2)
    big = fig.text(0.97, 0.955, "", fontsize=24, family="monospace", ha="right", va="center")
    sub = fig.text(0.97, 0.92, "", fontsize=9, ha="right", color=TEXT2)
    return big, sub


def status(res, i):
    r = res["rows"][min(i, len(res["rows"]) - 1)]
    p = r["P_flame_kW"] + r["P_embers_kW"]
    phase = "flames" if r["P_flame_kW"] > 0.15 else ("embers" if r["P_embers_kW"] > 0.05 else "out")
    return (f"{elapsed(r['t_s'])} since lighting · {phase} · {p:.1f} kW "
            f"(burning at {r['fire_relative'] * 100:.0f} % of its rate for lack of O₂) · "
            f"1 s of video = {FRAME_DT * FPS / 60:.1f} min")


def section_movie(res, name="closed_section"):
    nx, _ny, nz = res["air"].shape
    ext = (0, LX, 0, LZ)
    sol = ~res["air"][:, int(CY / H), :]
    fig = plt.figure(figsize=(16, 9), dpi=100)
    gs = fig.add_gridspec(1, 2, width_ratios=[1.35, 1], wspace=0.16, left=0.05, right=0.97, top=0.88, bottom=0.07)
    left = gs[0].subgridspec(3, 1, hspace=0.22)
    f0 = res["frames"][0]
    I, J = np.meshgrid(np.arange(0, nx, 2), np.arange(0, nz, 2), indexing="ij")
    ok = ~sol[I, J]
    panels = [("T", CM_T, {"norm": NORM_T}, "temperature, isotherms\nand flow", "T (°C)"),
              ("o2", CM_O2, {"vmin": 15, "vmax": 21}, "oxygen\n(% by volume)", "O₂ (%)"),
              ("co", CM_CO, {"norm": NORM_CO}, "carbon\nmonoxide (ppm)", "CO (ppm)")]
    ims, axes = {}, {}
    for r, (fld, cm, kw, ylab, cbl) in enumerate(panels):
        a = fig.add_subplot(left[r])
        ims[fld] = a.imshow(np.ma.masked_where(sol, f0[fld]).T, origin="lower", extent=ext, cmap=cm,
                            interpolation="nearest", **kw)
        a.set_aspect("equal")
        a.set_xlim(0, LX)
        a.set_ylim(0, LZ)
        a.set_ylabel(ylab, fontsize=9)
        a.plot(CX, 0.06, "^", ms=7, color="#f47230", mec=TEXT)
        a.axhline(Z_SIT, color=TEXT2, lw=0.6, ls=":")
        if r < 2:
            a.set_xticklabels([])
        b = a.get_position()
        fig.colorbar(ims[fld], cax=fig.add_axes([b.x1 + 0.004, b.y0, 0.006, b.height])).set_label(cbl, fontsize=8)
        axes[fld] = a
    label_closed(axes["T"])
    q = axes["T"].quiver((I[ok] + 0.5) * H, (J[ok] + 0.5) * H, f0["u"][I, J][ok], f0["w"][I, J][ok],
                         angles="xy", scale_units="xy", scale=0.8 / (2.5 * H), width=0.0025, color=TEXT, alpha=0.55)
    lines, cursors = graphs(fig, gs[1], res)
    big, sub = header(fig, "Fully sealed pit house: one holm oak log with no air in or out",
                      "Section through the axis · beige: earth (10 °C at the start)\n"
                      "Lines: isotherms, green = 16 and 18 °C · dotted: seated face (0.9 m)")
    tm = hours(res)
    state = {"cs": None}

    def update(i):
        f = res["frames"][i]
        for fld, *_ in panels:
            ims[fld].set_data(np.ma.masked_where(sol, f[fld]).T)
        if state["cs"] is not None:
            state["cs"].remove()
        state["cs"] = draw_isotherms(axes["T"], f["T"], sol, ext)
        u, w = f["u"][I, J][ok], f["w"][I, J][ok]
        m = np.hypot(u, w)
        sc = np.where(m > 1.0, 1.0 / np.maximum(m, 1e-9), 1.0)
        q.set_UVC(u * sc, w * sc)
        for ln, v in lines:
            ln.set_data(tm[:i + 1], v[:i + 1])
        t = float(f["t"])
        for c in cursors:
            c.set_xdata([t / 3600, t / 3600])
        big.set_text(clock(t))
        sub.set_text(status(res, i))
        return []

    save_anim(fig, update, len(res["frames"]), name)


def plan_movie(res, name="closed_plan"):
    _nx, _ny, _nz = res["air"].shape
    ks = int(Z_SIT / H)
    sol = ~res["air"][:, :, ks]
    ext = (0, LX, 0, LY)
    fig = plt.figure(figsize=(16, 9), dpi=100)
    gs = fig.add_gridspec(1, 3, width_ratios=[1, 1, 0.95], wspace=0.14, left=0.03, right=0.97, top=0.86,
                          bottom=0.08)
    f0 = res["frames"][0]
    ims, axes = {}, {}
    for c, (fld, cm, kw, title, cbl) in enumerate(
            (("T_plan", CM_T, {"norm": NORM_T}, "Temperature and isotherms at 0.9 m", "T (°C)"),
             ("o2_plan", CM_O2, {"vmin": 15, "vmax": 21}, "Oxygen at 0.9 m", "O₂ (%)"))):
        a = fig.add_subplot(gs[c])
        ims[fld] = a.imshow(np.ma.masked_where(sol, f0[fld]).T, origin="lower", extent=ext, cmap=cm,
                            interpolation="nearest", **kw)
        a.plot(CX, CY, "^", ms=8, color="#f47230", mec=TEXT)
        th = np.linspace(0, 2 * np.pi, 200)
        for rr in (1.6, 2.3):
            a.plot(CX + rr * np.cos(th), CY + rr * np.sin(th), color=TEXT2, lw=0.6, ls="--")
        a.set_title(title, loc="left", fontsize=11)
        a.set_aspect("equal")
        a.set_xlim(CX - R_PIT - 0.2, CX + R_PIT + 0.2)
        a.set_ylim(CY - R_PIT - 0.2, CY + R_PIT + 0.2)
        a.set_xticks([])
        a.set_yticks([])
        b = a.get_position()
        fig.colorbar(ims[fld], cax=fig.add_axes([b.x0, b.y0 - 0.035, b.width, 0.012]),
                     orientation="horizontal").set_label(cbl, fontsize=8)
        axes[fld] = a
    axes["T_plan"].annotate("bench (dashed ring)", (CX + 1.95, CY - 0.1), (CX + 1.0, CY - 2.1), **LBL)
    axes["T_plan"].annotate("hearth", (CX, CY), (CX + 0.6, CY + 0.6), **LBL)
    lines, cursors = graphs(fig, gs[2], res)
    big, sub = header(fig, "Sealed pit house in plan at 0.9 m (face of a seated person)",
                      "Left: temperature with isotherms (green = 16 and 18 °C)\n"
                      "Right: oxygen · triangle: hearth · beige: earth")
    tm = hours(res)
    state = {"cs": None}

    def update(i):
        f = res["frames"][i]
        for fld in ims:
            ims[fld].set_data(np.ma.masked_where(sol, f[fld]).T)
        if state["cs"] is not None:
            state["cs"].remove()
        state["cs"] = draw_isotherms(axes["T_plan"], f["T_plan"], sol, ext)
        for ln, v in lines:
            ln.set_data(tm[:i + 1], v[:i + 1])
        t = float(f["t"])
        for c in cursors:
            c.set_xdata([t / 3600, t / 3600])
        big.set_text(clock(t))
        sub.set_text(status(res, i))
        return []

    save_anim(fig, update, len(res["frames"]), name)


def snapshots(fig, update, n, name):
    for m in SNAP_MIN:
        if m * 60 <= T_END + 1:
            update(int(min(round(m * 60 / FRAME_DT), n - 1)))
            fig.savefig(os.path.join(OUT, f"{name}_{m // 60}h{m % 60:02d}.png"))


def save_anim(fig, update, n, name):
    anim = animation.FuncAnimation(fig, update, frames=n, blit=False)
    path = os.path.join(OUT, f"{name}.mp4")
    anim.save(path, writer=animation.FFMpegWriter(fps=FPS, bitrate=4500))
    snapshots(fig, update, n, name)
    plt.close(fig)
    print("video:", os.path.relpath(path, ROOT), f"({n / FPS:.0f} s)", flush=True)


def summary(res):
    tm = hours(res)
    o2 = series(res, "O2_bench_pct")
    co = series(res, "CO_bench_ppm")
    dt = np.diff(tm, prepend=0.0)
    P = series(res, "P_flame_kW") + series(res, "P_embers_kW")

    def fmt(h):
        return "never" if h is None else f"{int(h)}h{int(round((h % 1) * 60)):02d}"

    out = {"T_bench_initial": series(res, "T_bench")[0], "T_bench_max": series(res, "T_bench").max(),
           "clock_T_bench_max": res["rows"][int(series(res, "T_bench").argmax())]["clock"],
           "T_bench_final": series(res, "T_bench")[-1]}
    for v in (14, 16, 18, 20):
        out[f"time_to_bench_{v}C"] = fmt(first_time(res, "T_bench", v))
    low = o2 < 19.5
    out.update({"O2_bench_min_pct": o2.min(), "time_to_O2_below_19_5": fmt(float(tm[np.argmax(low)]) if low.any()
                                                                            else None),
                "fire_min_pct": series(res, "fire_relative").min() * 100,
                "wood_burnt_equivalent_h": series(res, "wood_burnt_h")[-1],
                "fire_energy_MJ": float((P * dt).sum() * 3.6),
                "CO_bench_max_ppm": co.max(), "CO_dose_ppm_h": float((co * dt).sum()),
                "CO2_bench_max_ppm": series(res, "CO2_bench_ppm").max()})
    out = {k: (round(v, 2) if isinstance(v, float) else v) for k, v in out.items()}
    with open(os.path.join(OUT, "summary.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        for k, v in out.items():
            w.writerow([k, v])
    for k, v in out.items():
        print(f"  {k}: {v}")
    # full series figure
    fig = plt.figure(figsize=(16, 9))
    lines, _ = graphs(fig, fig.add_gridspec(1, 1, left=0.06, right=0.97, top=0.9, bottom=0.07)[0], res)
    for ln, v in lines:
        ln.set_data(tm, v)
    fig.suptitle(f"Sealed pit house · bench at 16 °C after {out['time_to_bench_16C']}, at 18 °C after "
                 f"{out['time_to_bench_18C']} · max {out['T_bench_max']} °C at {out['clock_T_bench_max']} · "
                 f"min O₂ {out['O2_bench_min_pct']} % · max CO {out['CO_bench_max_ppm']:.0f} ppm",
                 x=0.01, ha="left", fontsize=11.5)
    fig.savefig(os.path.join(OUT, "closed_series.png"))
    plt.close(fig)
    return out


def _movie_job(kind):
    (section_movie if kind == "section" else plan_movie)(_RES)


_RES = None

if __name__ == "__main__":
    from multiprocessing import get_context
    if "--videos" in sys.argv:
        src = os.path.abspath(sys.argv[sys.argv.index("--videos") + 1])
        OUT = os.path.join(src, "videos_" + time.strftime("%Y%m%d-%H%M%S"))
        os.makedirs(OUT)
        res = load_video_data(src)
        T_END = float(res["frames"][-1]["t"])
    else:
        os.makedirs(FIELDS_DIR, exist_ok=True)
        print("output:", os.path.relpath(OUT, ROOT), "· cell", H, "m", flush=True)
        res = run()
        save_video_data(res, os.path.join(OUT, "video_data.npz"))
    summary(res)
    _RES = res
    with get_context("fork").Pool(2) as pool:
        pool.map(_movie_job, ["section", "plan"])
    print("done:", os.path.relpath(OUT, ROOT))
