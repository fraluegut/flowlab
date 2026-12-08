"""Pit house: a whole night, from lighting the fire until hours after it dies down.

The fire is no longer a fixed power: pine kindling and a holm oak log go in and
the combustion model (flowlab/core/fire.py) works out from the wood (species,
diameter, length and moisture) how much heat the flames give, how much char is
left, how long the embers last and what they emit: CO₂, soot (smoke) and CO.
Most CO comes from the embers, when the house is already closing up for the cold.

Cases (everything equal except):  A with deflector · B without deflector · C ventilator blocked
The fire is lit at 20:00 with the night at 0 °C and the ground at 10 °C, and followed for 8 h.

    python3 examples/pit_house_night.py                    # ~3-4 h of compute
    python3 examples/pit_house_night.py --videos <folder>  # remake the videos without simulating
    blender -b --factory-startup --python examples/pit_house_blender.py -- <folder>

Output in examples/output/pit_house_night/<timestamp>/
"""
import csv
import os
import sys
import time

os.environ.setdefault("OMP_NUM_THREADS", "5")  # 3 cases in parallel
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)
import matplotlib
import pit_house as ph
from pit_house import (
    CX,
    CY,
    LX,
    LY,
    LZ,
    ROCKC,
    SOIL,
    T_OUT,
    T_SOIL,
    TEXT,
    TEXT2,
    Z_SIT,
    H,
    co2_ppm,
    flow_in,
    geometry,
    label_plan,
    label_section,
    visibility,
)

from flowlab.core import fire
from flowlab.core.grid import FieldGrid
from flowlab.core.solver import RHO, GridSolver

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import animation
from matplotlib.colors import LogNorm, TwoSlopeNorm

OUT = os.environ.get("PIT_HOUSE_OUT") or os.path.join(ROOT, "examples", "output", "pit_house_night",
                                                      time.strftime("%Y%m%d-%H%M%S"))
FIELDS_DIR = os.path.join(OUT, "fields")

# ------------------------------------------------------------- parameters
T_END = float(os.environ.get("PIT_HOUSE_H", 8)) * 3600.0
START_H = 20.0                       # time the fire is lit
DEVICE = os.environ.get("FLOWLAB_DEVICE", "auto")   # "gpu" (CuPy) when there is a GPU, else "cpu"
FRAME_DT, FPS = 20.0, 8              # 8 h = 1441 frames = 3 min of video
SNAP_MIN = [5, 15, 30, 60, 90, 120, 180, 240, 300, 360, 420, 480]
FIELD_MIN = [15, 30, 60, 120, 180, 240, 300, 360, 480]
WOOD = [  # kindling and a holm oak log
    fire.piece("pine", diameter=0.02, length=0.30, count=5, moisture=0.10, t_in=0, ramp=60),
    fire.piece("holm_oak", diameter=0.09, length=0.45, count=1, moisture=0.15, t_in=60, ramp=600),
]
CASES = {
    "A": dict(label="with deflector"),
    "B": dict(label="without deflector", deflector=False),
    "C": dict(label="ventilator blocked", ventilator=False),
}
COL = {"A": "#257de0", "B": "#f47230", "C": "#00b894"}
CO_LIMITS = [(35, "35 ppm: 8 h limit"), (200, "200 ppm: headache within 2–3 h")]
BURN = fire.burn(WOOD, T_END, dt=1.0)


def case_params(key):
    p = {"deflector": True, "ventilator": True, "hatch": ph.HATCH, "fire": ph.FIRE_W, "hearth_txt": "hearth (wood)"}
    p.update(CASES[key])
    return p


def co_ppm(c):
    return c / RHO * (28.97 / 28.01) * 1e6


def clock(t):
    m = int(round(START_H * 60 + t / 60)) % (24 * 60)
    return f"{m // 60:02d}:{m % 60:02d}"


def elapsed(t):
    m = int(round(t / 60))
    return f"{m // 60}h{m % 60:02d}"


def burn_at(t, key):
    return float(np.interp(t, BURN["t"], BURN[key]))


def wood_name(p):
    return p["wood"].replace("_", " ")


# ------------------------------------------------------------- simulation
def run(key):
    p = case_params(key)
    air, ops, hearth, bench, above = geometry(p["deflector"], p["ventilator"], p["hatch"])
    s = GridSolver(air.shape, H, ~air, {}, thermal=True, t_amb=T_OUT, t_init=T_SOIL, mixing=0.0005, cfl=2.0,
                   heaters=fire.heaters(BURN, hearth),
                   openings=[{"mask": m, "T": T_OUT} for m in ops], wall_temp=T_SOIL, wall_htc=3.0,
                   scalars={"co2": {"background": 0.0}, "soot": {"background": 0.0}, "co": {"background": 0.0}},
                   advection="BFECC", turbulence="smagorinsky", rock=SOIL, device=DEVICE)
    jc, ks = int(CY / H), int(Z_SIT / H)
    frames, rows = [], []
    t0, nxt = time.time(), 0.0
    field_t = [m * 60.0 for m in FIELD_MIN if m * 60 <= T_END]
    field_m = [m for m in FIELD_MIN if m * 60 <= T_END]
    while True:
        if s.time >= nxt:
            sn = s.snapshot()
            U, T = sn["U"], sn["T"]
            co2, co, vis = co2_ppm(sn["co2"]), co_ppm(sn["co"]), visibility(sn["soot"])
            sp = np.linalg.norm(U[..., :2], axis=-1)
            f32 = np.float32
            frames.append({"t": s.time, "T": T[:, jc, :].astype(f32), "u": U[:, jc, :, 0].astype(f32),
                           "w": U[:, jc, :, 2].astype(f32), "vis": vis[:, jc, :].astype(f32),
                           "co": co[:, jc, :].astype(f32), "co_plan": co[:, :, ks].astype(f32),
                           "u_plan": U[:, :, ks, 0].astype(f32), "v_plan": U[:, :, ks, 1].astype(f32)})
            q_h = flow_in(s, ops[0])
            q_v = flow_in(s, ops[1]) if p["ventilator"] else 0.0
            rows.append({"t_s": round(s.time, 1), "clock": clock(s.time),
                         "P_flame_kW": round(burn_at(s.time, "P_flame") / 1e3, 3),
                         "P_embers_kW": round(burn_at(s.time, "P_char") / 1e3, 3),
                         "CO2_bench_ppm": round(float(co2[bench].mean()), 1),
                         "CO_bench_ppm": round(float(co[bench].mean()), 2),
                         "CO_bench_max_ppm": round(float(co[bench].max()), 2),
                         "vis_bench_m": round(float(vis[bench].mean()), 2),
                         "T_bench": round(float(T[bench].mean()), 2),
                         "T_air_mean": round(float(T[air].mean()), 2),
                         "T_wall": round(float(s.rock["T"][:, 0].mean()), 2),
                         "v_horiz_hearth_ms": round(float(sp[above].mean()), 3),
                         "Q_in_hatch": round(q_h, 4), "Q_in_ventilator": round(q_v, 4),
                         "Q_in_total": round(q_h + q_v, 4)})
            if field_t and s.time >= field_t[0] - 0.5 * FRAME_DT:
                m = field_m.pop(0)
                field_t.pop(0)
                g = FieldGrid((0, 0, 0), np.eye(3), H, air.shape,
                              {"U": U.astype(f32), "p": sn["p"].astype(f32), "T": T.astype(f32),
                               "co2_ppm": co2.astype(f32), "co_ppm": co.astype(f32), "visibility": vis.astype(f32)},
                              ~air, {"uref": 1.0, "backend": "BUILTIN", "t_amb": T_OUT, "time": s.time, "case": key,
                                     "description": p["label"], "clock": clock(s.time),
                                     "hearth_label": "hearth (holm oak log)"})
                g.save(os.path.join(FIELDS_DIR, f"case_{key}_{m:03d}min.npz"))
            nxt += FRAME_DT
            if len(rows) % 90 == 1:
                print(f"  {key} {elapsed(s.time)} ({clock(s.time)}) · {time.time() - t0:.0f} s · bench CO "
                      f"{rows[-1]['CO_bench_ppm']:.1f} ppm · bench T {rows[-1]['T_bench']:.1f} °C", flush=True)
        if s.time >= T_END:
            break
        s.step()
    print(f"{key} {p['label']}: {s.steps} steps, {time.time() - t0:.0f} s", flush=True)
    with open(os.path.join(OUT, f"case_{key}_series.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    return {"air": air, "frames": frames, "rows": rows, "label": p["label"]}


FRAME_KEYS = ["t", "T", "u", "w", "vis", "co", "co_plan", "u_plan", "v_plan"]


def save_video_data(res, path):
    data = {}
    for k, r in res.items():
        data[f"{k}_air"] = r["air"]
        for f in FRAME_KEYS:
            data[f"{k}_{f}"] = np.array([fr[f] for fr in r["frames"]], dtype=np.float32)
    np.savez_compressed(path, **data)


def load_video_data(run_dir):
    res = {}
    with np.load(os.path.join(run_dir, "video_data.npz")) as d:
        for k in CASES:
            arrs = {f: d[f"{k}_{f}"] for f in FRAME_KEYS}
            frames = [{f: arrs[f][i] for f in FRAME_KEYS} for i in range(len(arrs["t"]))]
            with open(os.path.join(run_dir, f"case_{k}_series.csv")) as fh:
                rows = [{q: (v if q == "clock" else float(v)) for q, v in row.items()} for row in csv.DictReader(fh)]
            res[k] = {"air": d[f"{k}_air"], "frames": frames, "rows": rows, "label": CASES[k]["label"]}
    return res


# ------------------------------------------------------------- drawing
plt.rcParams.update({"font.size": 9.5, "axes.edgecolor": TEXT2, "xtick.color": TEXT2, "ytick.color": TEXT2})


def hours(res):
    return np.array([r["t_s"] for r in res["A"]["rows"]]) / 3600


def fire_axis(g, tm, cursor=True):
    """Fire chart: flame and ember power (stacked area)."""
    t = BURN["t"] / 3600
    g.stackplot(t, BURN["P_flame"] / 1e3, BURN["P_char"] / 1e3, colors=["#f47230", "#8b1e0e"],
                labels=["flames", "embers"], alpha=0.85)
    g.set_xlim(0, tm[-1])
    g.set_ylim(0, (BURN["P_flame"] + BURN["P_char"]).max() / 1e3 * 1.15)
    g.set_title("Fire: power (kW)", loc="left", fontsize=10)
    g.legend(fontsize=7.5, frameon=False, loc="upper right")
    g.grid(color="#eeeeee")
    g.set_xlabel("hours since lighting")
    return g.axvline(0, color=TEXT, lw=1) if cursor else None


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


def section_movie(res, name="night_section"):
    keys = list(res)
    nx, _ny, nz = res["A"]["air"].shape
    ext = (0, LX, 0, LZ)
    tm = hours(res)
    cmT = plt.get_cmap("RdBu_r").copy()
    cmT.set_bad(ROCKC)
    normT = TwoSlopeNorm(vcenter=T_SOIL, vmin=T_OUT, vmax=50)
    cmC = plt.get_cmap("magma_r").copy()
    cmC.set_bad(ROCKC)
    normC = LogNorm(vmin=1, vmax=300, clip=True)
    cmV = plt.get_cmap("Greys_r").copy()
    cmV.set_bad(ROCKC)
    fig = plt.figure(figsize=(16, 9), dpi=100)
    gs = fig.add_gridspec(4, 3, height_ratios=[1, 1, 1, 0.8], hspace=0.3, wspace=0.06,
                          left=0.05, right=0.94, top=0.88, bottom=0.06)
    ims, qs, I, J = {}, {}, *np.meshgrid(np.arange(0, nx, 2), np.arange(0, nz, 2), indexing="ij")
    rows_def = [("T", cmT, normT, "temperature\nand flow"), ("co", cmC, normC, "CO (ppm)"),
                ("vis", cmV, None, "smoke:\nvisibility")]
    axes = {}
    for j, k in enumerate(keys):
        sol = ~res[k]["air"][:, int(CY / H), :]
        f0 = res[k]["frames"][0]
        for r, (fld, cm, norm, ylab) in enumerate(rows_def):
            a = fig.add_subplot(gs[r, j])
            kw = {"norm": norm} if norm else {"vmin": 0, "vmax": 30}
            ims[k, fld] = a.imshow(np.ma.masked_where(sol, f0[fld]).T, origin="lower", extent=ext, cmap=cm,
                                   interpolation="nearest", **kw)
            a.set_aspect("equal")
            a.set_xlim(0, LX)
            a.set_ylim(0, LZ)
            a.set_xticks([])
            a.plot(CX, 0.06, "^", ms=7, color="#f47230", mec=TEXT)
            a.axhline(Z_SIT, color=TEXT2, lw=0.6, ls=":")
            label_section(a, case_params(k), full=(j == 0 and r == 0))
            if j:
                a.set_yticks([])
            else:
                a.set_ylabel(ylab, fontsize=9)
            if r == 0:
                ok = ~sol[I, J]
                qs[k] = (a.quiver((I[ok] + 0.5) * H, (J[ok] + 0.5) * H, f0["u"][I, J][ok], f0["w"][I, J][ok],
                                  angles="xy", scale_units="xy", scale=0.8 / (2.5 * H), width=0.003, color=TEXT,
                                  alpha=0.8), ok)
                a.set_title(f"{k} · {res[k]['label']}", loc="left", fontsize=11, color=COL[k], fontweight="bold")
            axes[k, fld] = a
    for fld, lab in (("T", "T (°C)"), ("co", "CO (ppm)"), ("vis", "visibility (m)")):
        b = axes[keys[-1], fld].get_position()
        fig.colorbar(ims[keys[-1], fld], cax=fig.add_axes([b.x1 + 0.006, b.y0, 0.007, b.height])).set_label(lab)
    gl = gs[3, :].subgridspec(1, 3, wspace=0.22)
    gf = fig.add_subplot(gl[0])
    cursor = fire_axis(gf, tm)
    lines = []
    for c, (key, t, lim) in enumerate((("CO_bench_ppm", "CO on the bench, at 0.9 m (ppm)", True),
                                       ("T_bench", "Temperature on the bench (°C)", False))):
        g = fig.add_subplot(gl[c + 1])
        allv = []
        for k in keys:
            v = np.array([r[key] for r in res[k]["rows"]])
            allv.append(v)
            ln, = g.plot(tm[:1], v[:1], color=COL[k], lw=2, label=f"{k} {res[k]['label']}")
            lines.append((ln, v))
        allv = np.concatenate(allv)
        if lim:
            for y, txt in CO_LIMITS:
                if y < allv.max() * 1.5:
                    g.axhline(y, color="#c0392b", lw=0.8, ls="--")
                    g.text(0.02 * tm[-1], y, txt, fontsize=7, color="#c0392b", va="bottom")
        g.set_xlim(0, tm[-1])
        g.set_ylim(min(0, allv.min()), allv.max() * 1.1 + 1e-6)
        g.set_title(t, loc="left", fontsize=10)
        g.set_xlabel("hours since lighting")
        g.grid(color="#eeeeee")
        if c == 0:
            g.legend(fontsize=7.5, frameon=False, loc="upper right")
    fig.text(0.06, 0.955, "Pit house: a night with one holm oak log · lit at 20:00, 0 °C outside",
             fontsize=14, color=TEXT)
    fig.text(0.06, 0.925, "Section through the axis of the house · beige: earth · rows: temperature and flow / CO / "
             "smoke · dots: seated face", fontsize=9, color=TEXT2)
    big = fig.text(0.93, 0.95, "", fontsize=24, family="monospace", ha="right", va="center")
    sub = fig.text(0.93, 0.915, "", fontsize=9, ha="right", color=TEXT2)

    def update(i):
        for k in keys:
            f = res[k]["frames"][i]
            sol = ~res[k]["air"][:, int(CY / H), :]
            for fld, *_ in rows_def:
                ims[k, fld].set_data(np.ma.masked_where(sol, f[fld]).T)
            q, ok = qs[k]
            u, w = f["u"][I, J][ok], f["w"][I, J][ok]
            m = np.hypot(u, w)
            sc = np.where(m > 1.0, 1.0 / np.maximum(m, 1e-9), 1.0)
            q.set_UVC(u * sc, w * sc)
        for ln, v in lines:
            ln.set_data(tm[:i + 1], v[:i + 1])
        t = float(res["A"]["frames"][i]["t"])
        cursor.set_xdata([t / 3600, t / 3600])
        big.set_text(clock(t))
        pf, pc = burn_at(t, "P_flame") / 1e3, burn_at(t, "P_char") / 1e3
        phase = "flames" if pf > 0.15 else ("embers" if pc > 0.05 else "out")
        sub.set_text(f"{elapsed(t)} since lighting · {phase} · {pf + pc:.1f} kW · "
                     f"1 s of video = {FRAME_DT * FPS / 60:.1f} min")
        return []

    n = min(len(res[k]["frames"]) for k in keys)
    save_anim(fig, update, n, name)


def plan_movie(res, name="night_plan_co"):
    keys = list(res)
    nx, ny, _nz = res["A"]["air"].shape
    ks = int(Z_SIT / H)
    tm = hours(res)
    cmC = plt.get_cmap("magma_r").copy()
    cmC.set_bad(ROCKC)
    normC = LogNorm(vmin=1, vmax=300, clip=True)
    fig = plt.figure(figsize=(16, 9), dpi=100)
    gs = fig.add_gridspec(2, 3, height_ratios=[1.4, 1], hspace=0.28, wspace=0.08,
                          left=0.05, right=0.93, top=0.86, bottom=0.07)
    I, J = np.meshgrid(np.arange(1, nx, 3), np.arange(1, ny, 3), indexing="ij")
    ims, qs = {}, {}
    for j, k in enumerate(keys):
        sol = ~res[k]["air"][:, :, ks]
        f0 = res[k]["frames"][0]
        a = fig.add_subplot(gs[0, j])
        ims[k] = a.imshow(np.ma.masked_where(sol, f0["co_plan"]).T, origin="lower", extent=(0, LX, 0, LY),
                          cmap=cmC, norm=normC, interpolation="nearest")
        ok = ~sol[I, J]
        qs[k] = (a.quiver((I[ok] + 0.5) * H, (J[ok] + 0.5) * H, f0["u_plan"][I, J][ok], f0["v_plan"][I, J][ok],
                          angles="xy", scale_units="xy", scale=0.25 / (3 * H), width=0.004, color=TEXT,
                          alpha=0.75), ok)
        a.plot(CX, CY, "^", ms=7, color="#f47230", mec=TEXT)
        label_plan(a, case_params(k), full=(j == 0))
        a.set_title(f"{k} · {res[k]['label']}", loc="left", fontsize=11, color=COL[k], fontweight="bold")
        a.set_aspect("equal")
        a.set_xlim(0.2, LX)
        a.set_ylim(0.3, LY - 0.3)
        a.set_xticks([])
        a.set_yticks([])
    b = fig.axes[len(keys) - 1].get_position()
    fig.colorbar(ims[keys[-1]], cax=fig.add_axes([b.x1 + 0.008, b.y0, 0.008, b.height])).set_label("CO (ppm)")
    gl = gs[1, :].subgridspec(1, 3, wspace=0.22)
    cursor = fire_axis(fig.add_subplot(gl[0]), tm)
    lines = []
    for c, (key, t) in enumerate((("CO2_bench_ppm", "CO₂ on the bench (ppm)"),
                                  ("Q_in_total", "Fresh air coming in (m³/s)"))):
        g = fig.add_subplot(gl[c + 1])
        allv = []
        for k in keys:
            v = np.array([r[key] for r in res[k]["rows"]])
            allv.append(v)
            ln, = g.plot(tm[:1], v[:1], color=COL[k], lw=2, label=f"{k} {res[k]['label']}")
            lines.append((ln, v))
        allv = np.concatenate(allv)
        lo = 0 if key.startswith("Q") else allv.min() - 0.05 * np.ptp(allv)
        g.set_xlim(0, tm[-1])
        g.set_ylim(lo, allv.max() + 0.1 * max(np.ptp(allv), 1e-6))
        g.set_title(t, loc="left", fontsize=10)
        g.set_xlabel("hours since lighting")
        g.grid(color="#eeeeee")
        if c == 0:
            g.legend(fontsize=7.5, frameon=False, loc="upper right")
    fig.text(0.05, 0.955, "Pit house in plan at 0.9 m (face of a seated person): carbon monoxide",
             fontsize=14, color=TEXT)
    fig.text(0.05, 0.925, "Colour: CO (log scale) · arrows: horizontal flow · beige: earth · "
             "dashed: bench (ring), deflector and tunnel (below 0.9 m)", fontsize=9, color=TEXT2)
    big = fig.text(0.93, 0.95, "", fontsize=24, family="monospace", ha="right", va="center")
    sub = fig.text(0.93, 0.915, "", fontsize=9, ha="right", color=TEXT2)

    def update(i):
        for k in keys:
            f = res[k]["frames"][i]
            sol = ~res[k]["air"][:, :, ks]
            ims[k].set_data(np.ma.masked_where(sol, f["co_plan"]).T)
            q, ok = qs[k]
            u, v = f["u_plan"][I, J][ok], f["v_plan"][I, J][ok]
            m = np.hypot(u, v)
            sc = np.where(m > 0.3, 0.3 / np.maximum(m, 1e-9), 1.0)
            q.set_UVC(u * sc, v * sc)
        for ln, v in lines:
            ln.set_data(tm[:i + 1], v[:i + 1])
        t = float(res["A"]["frames"][i]["t"])
        cursor.set_xdata([t / 3600, t / 3600])
        big.set_text(clock(t))
        sub.set_text(f"{elapsed(t)} since lighting")
        return []

    n = min(len(res[k]["frames"]) for k in keys)
    save_anim(fig, update, n, name)


def fire_figure():
    """Fire curve: power, wood and char mass, and emissions."""
    t = BURN["t"] / 3600
    fig, (a1, a2, a3) = plt.subplots(1, 3, figsize=(16, 4.8))
    a1.stackplot(t, BURN["P_flame"] / 1e3, BURN["P_char"] / 1e3, colors=["#f47230", "#8b1e0e"],
                 labels=["flames (volatiles)", "embers (char)"], alpha=0.85)
    a1.set_title("Fire power (kW)", loc="left")
    a1.legend(frameon=False)
    a2.plot(t, BURN["m_wood"], color="#7a5230", lw=2, label="unburnt wood")
    a2.plot(t, BURN["m_char"], color="#222222", lw=2, label="char (embers)")
    a2.set_title("Mass in the hearth (kg)", loc="left")
    a2.legend(frameon=False)
    a3.plot(t, (BURN["co_flame"] + BURN["co_char"]) * 1e6, color="#c0392b", lw=2, label="CO")
    a3.plot(t, BURN["soot_flame"] * 1e6, color="#555555", lw=2, label="soot (smoke)")
    a3.set_title("Emissions (mg/s)", loc="left")
    a3.legend(frameon=False)
    for a in (a1, a2, a3):
        a.set_xlabel("hours since lighting")
        a.grid(color="#eeeeee")
        a.set_xlim(0, t[-1])
    desc = " + ".join(f"{p['count']} × {wood_name(p)} Ø{p['r0'] * 200:.0f} cm × {p['L'] * 100:.0f} cm "
                      f"({p['dry_kg']:.2f} kg dry, {p['moisture'] * 100:.0f} % moisture)" for p in WOOD)
    fl = t[BURN["P_flame"] > 150]
    ch = t[BURN["P_char"] > 50]
    fig.suptitle(f"Firewood: {desc}\nTotal energy {BURN['E_total_J'] / 1e6:.0f} MJ · flames until "
                 f"{fl.max():.1f} h · embers until {ch.max():.1f} h", x=0.01, ha="left", fontsize=10.5)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "night_fire.png"))
    plt.close(fig)


SERIES = [("P_flame_kW", "Flames (kW)"), ("P_embers_kW", "Embers (kW)"), ("CO_bench_ppm", "Mean CO on the bench (ppm)"),
          ("CO_bench_max_ppm", "Maximum CO on the bench (ppm)"), ("CO2_bench_ppm", "CO₂ on the bench (ppm)"),
          ("vis_bench_m", "Visibility on the bench (m)"), ("T_bench", "T on the bench (°C)"),
          ("T_wall", "T of the earth surface (°C)"), ("Q_in_total", "Fresh air (m³/s)")]


def series_figure(res):
    fig, axs = plt.subplots(3, 3, figsize=(16, 11), sharex=True)
    tm = hours(res)
    for a, (key, t) in zip(axs.ravel(), SERIES):
        for k, r in res.items():
            a.plot(tm[:len(r["rows"])], [q[key] for q in r["rows"]], color=COL[k], lw=1.5, label=f"{k} {r['label']}")
        if key.startswith("CO_"):
            for y, _txt in CO_LIMITS:
                a.axhline(y, color="#c0392b", lw=0.7, ls="--")
        a.set_title(t, loc="left", fontsize=10)
        a.grid(color="#eeeeee")
    for a in axs[-1]:
        a.set_xlabel("hours since 20:00")
    axs[0, 2].legend(fontsize=8, frameon=False)
    fig.suptitle("Pit house · a night with one holm oak log · series", x=0.01, ha="left", fontsize=13)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "night_series.png"))
    plt.close(fig)


def summary(res):
    out = []
    for k, r in res.items():
        t = np.array([q["t_s"] for q in r["rows"]])
        co = np.array([q["CO_bench_ppm"] for q in r["rows"]])
        dt = np.diff(t, prepend=t[0])
        out.append({"case": k, "description": r["label"],
                    "CO_bench_peak_ppm": round(float(co.max()), 1),
                    "clock_CO_peak": r["rows"][int(co.argmax())]["clock"],
                    "min_CO_above_35ppm": round(float(dt[co > 35].sum() / 60), 1),
                    "CO_dose_ppm_h": round(float((co * dt).sum() / 3600), 1),
                    "CO2_bench_peak_ppm": round(max(q["CO2_bench_ppm"] for q in r["rows"]), 0),
                    "vis_bench_min_m": round(min(q["vis_bench_m"] for q in r["rows"]), 2),
                    "T_bench_max": round(max(q["T_bench"] for q in r["rows"]), 1),
                    "T_bench_final": round(r["rows"][-1]["T_bench"], 1)})
    with open(os.path.join(OUT, "summary.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)
    fig, axs = plt.subplots(1, 5, figsize=(16, 4))
    for a, (key, t) in zip(axs, (("CO_bench_peak_ppm", "Peak CO on the bench (ppm)"),
                                 ("CO_dose_ppm_h", "CO dose (ppm·h)"),
                                 ("vis_bench_min_m", "Minimum visibility (m)"),
                                 ("T_bench_max", "Maximum T on the bench (°C)"),
                                 ("T_bench_final", "T on the bench at 04:00 (°C)"))):
        vals = [o[key] for o in out]
        bars = a.bar([o["case"] for o in out], vals, color=[COL[o["case"]] for o in out])
        a.bar_label(bars, fmt="%.3g", fontsize=8.5)
        a.set_title(t, loc="left", fontsize=10)
        a.spines[["top", "right"]].set_visible(False)
    fig.suptitle(" · ".join(f"{o['case']} {o['description']}" for o in out), x=0.01, ha="left", fontsize=10.5)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "night_summary.png"))
    plt.close(fig)
    for o in out:
        print(o)


def _movie_job(kind):
    (section_movie if kind == "section" else plan_movie)(_RES)


_RES = None

if __name__ == "__main__":
    from multiprocessing import get_context
    ctx = get_context("fork")
    if "--videos" in sys.argv:
        src = os.path.abspath(sys.argv[sys.argv.index("--videos") + 1])
        OUT = os.path.join(src, "videos_" + time.strftime("%Y%m%d-%H%M%S"))
        os.makedirs(OUT)
        res = load_video_data(src)
        T_END = res["A"]["frames"][-1]["t"]
        BURN = fire.burn(WOOD, T_END, dt=1.0)
    else:
        os.makedirs(FIELDS_DIR, exist_ok=True)
        print("output:", os.path.relpath(OUT, ROOT), flush=True)
        fire_figure()
        print(f"firewood {BURN['wood_kg']:.2f} kg dry · {BURN['E_total_J'] / 1e6:.0f} MJ", flush=True)
        with ctx.Pool(len(CASES)) as pool:
            res = dict(zip(CASES, pool.map(run, list(CASES))))
        save_video_data(res, os.path.join(OUT, "video_data.npz"))
    fire_figure()
    series_figure(res)
    summary(res)
    _RES = res
    with ctx.Pool(2) as pool:
        pool.map(_movie_job, ["section", "plan"])
    print("done:", os.path.relpath(OUT, ROOT))
