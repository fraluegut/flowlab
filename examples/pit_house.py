"""Pit house with a ventilator and a deflector: what was the deflector slab for?

Archaeological case: semi-subterranean houses (pit houses / kivas of the
North American Southwest and similar structures) with
  * a central hearth
  * a hatch in the roof: smoke hole and entrance
  * a ventilator: a tunnel at floor level that brings air in from outside
  * a deflector: an upright slab between the ventilator mouth and the hearth

Experiment with everything equal except:
  A  with deflector        B  without deflector      C  ventilator blocked
  D  small hatch (60 cm instead of 90 cm)            E  small fire (1.5 kW)

Measured: CO₂ and visibility at 0.9 m (seated person) on the perimeter bench,
air speed over the hearth (a "blown" fire), air change rate.

Physics: Boussinesq, BFECC + Smagorinsky, ground with 1D conduction (thermal
mass), 3 kW hearth with 30 % radiated to the walls, a night at 0 °C.

    python3 examples/pit_house.py
Output in examples/output/pit_house/<timestamp>/:
  * 3 videos of 60 simulated minutes (section A/B/C, section A/D/E, CO₂ plan)
  * PNG frames at 1, 2, 5, 10, 15, 20, 30, 45 and 60 min, series and summary
  * fields/case_X_NNmin.npz: 3D fields for examples/pit_house_blender.py (.blend)
"""
import csv
import os
import sys
import time

os.environ.setdefault("OMP_NUM_THREADS", "3")  # 5 cases in parallel
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import matplotlib

from flowlab.core.grid import FieldGrid
from flowlab.core.solver import RHO, GridSolver

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import animation
from matplotlib.colors import TwoSlopeNorm

OUT = os.environ.get("PIT_HOUSE_OUT") or os.path.join(ROOT, "examples", "output", "pit_house",
                                                      time.strftime("%Y%m%d-%H%M%S"))
FIELDS_DIR = os.path.join(OUT, "fields")

# ------------------------------------------------------------- parameters
H = float(os.environ.get("PIT_HOUSE_CELL", 0.125))   # cell size (m)
LX, LY, LZ = 7.0, 6.0, 3.0
CX, CY = 3.8, 3.0          # centre of the house
R_PIT = 2.5                # inner radius (m)
ROOF_Z = 2.2               # underside of the roof
HATCH = 0.45               # half side of the hatch
T_OUT, T_SOIL = 0.0, 10.0
DEVICE = os.environ.get("FLOWLAB_DEVICE", "auto")   # "gpu" (CuPy) when there is a GPU, else "cpu"
FIRE_W = 3000.0
T_END = float(os.environ.get("PIT_HOUSE_MIN", 60)) * 60.0
FRAME_DT, FPS = 5.0, 10    # 1 s of video = 50 simulated s · 60 min = 72 s of video
SNAP_MIN = [1, 2, 5, 10, 15, 20, 30, 45, 60]   # PNG frames
FIELD_MIN = [5, 10, 30, 60]                     # 3D fields saved for Blender
Z_SIT = 0.9                # face height of a seated person
SOIL = {"k": 1.2, "rho_c": 2.0e6, "depth": 1.5, "nodes": 10}

CASES = {
    "A": dict(label="with deflector"),
    "B": dict(label="without deflector", deflector=False),
    "C": dict(label="ventilator blocked", ventilator=False),
    "D": dict(label="small hatch", hatch=0.30),
    "E": dict(label="small fire 1.5 kW", fire=1500.0),
}


def case_params(key):
    p = {"deflector": True, "ventilator": True, "hatch": HATCH, "fire": FIRE_W}
    p.update(CASES[key])
    return p


def geometry(deflector=True, ventilator=True, hatch=HATCH):
    nx, ny, nz = int(LX / H), int(LY / H), int(LZ / H)
    x = (np.arange(nx) + 0.5) * H
    y = (np.arange(ny) + 0.5) * H
    z = (np.arange(nz) + 0.5) * H
    X, Y, Z = np.meshgrid(x, y, z, indexing="ij")
    r = np.hypot(X - CX, Y - CY)
    air = (r <= R_PIT) & (Z < ROOF_Z)
    hole = (np.abs(X - CX) <= hatch) & (np.abs(Y - CY) <= hatch) & (Z >= ROOF_Z)
    air |= hole
    openings = [hole & (Z >= LZ - 3 * H)]
    if ventilator:
        tunnel = (np.abs(Y - CY) <= 0.25) & (Z < 0.5) & (X > CX - R_PIT - 1.0) & (X < CX - R_PIT + 0.3)
        shaft = (np.abs(Y - CY) <= 0.25) & (X > CX - R_PIT - 1.0) & (X < CX - R_PIT - 0.5)
        air |= tunnel | shaft
        openings.append(shaft & (Z >= LZ - 3 * H))
    if deflector:
        slab = (X > CX - 1.75) & (X < CX - 1.6) & (np.abs(Y - CY) <= 0.45) & (Z < 0.75)
        air &= ~slab
    hearth = (np.abs(X - CX) < 0.13) & (np.abs(Y - CY) < 0.13) & (Z < H)   # 25 × 25 cm hearth
    bench = air & (r > 1.6) & (r < 2.3) & (np.abs(Z - Z_SIT) < 0.5 * H)
    above_fire = air & (np.abs(X - CX) < 0.3) & (np.abs(Y - CY) < 0.3) & (Z > H) & (Z < 0.6)
    return air, openings, hearth & air, bench, above_fire


def visibility(c):
    return np.minimum(3.0 / np.maximum(8700.0 * c, 1e-9), 30.0)


def co2_ppm(c):
    return c / RHO * (28.97 / 44.01) * 1e6 + 420.0


def flow_in(s, mask):
    """Flow rate (m³/s) entering the house from the opening cells `mask` (CPU or GPU)."""
    xp = s.xp
    op = xp.asarray(np.asarray(mask).ravel())[s.fc]
    tot = 0.0
    for ax, F in enumerate(s.ax_faces):
        inner = F["kind"] == 0
        l, r, u = F["l"][inner], F["r"][inner], s.fv[ax][inner]
        tot += float(xp.maximum(-u[s.uk[l] & op[r]], 0).sum() + xp.maximum(u[s.uk[r] & op[l]], 0).sum())
    return tot * s.h * s.h


def run(key):
    p = case_params(key)
    label, vent, fire = p["label"], p["ventilator"], p["fire"]
    air, ops, hearth, bench, above = geometry(p["deflector"], vent, p["hatch"])
    soot, co2_rate = fire / 17.5e6 * 0.015, 1.375 * fire / 13.1e6
    s = GridSolver(air.shape, H, ~air, {}, thermal=True, t_amb=T_OUT, t_init=T_SOIL, mixing=0.0005, cfl=2.0,
                   heaters=[{"mask": hearth, "mode": "POWER", "value": fire, "radiant_fraction": 0.3,
                             "emissions": {"co2": co2_rate, "soot": soot}}],
                   openings=[{"mask": m, "T": T_OUT} for m in ops], wall_temp=T_SOIL, wall_htc=3.0,
                   scalars={"co2": {"background": 0.0}, "soot": {"background": 0.0}},
                   advection="BFECC", turbulence="smagorinsky", rock=SOIL, device=DEVICE)
    jc, ks = int(CY / H), int(Z_SIT / H)
    frames, rows = [], []
    t0, nxt = time.time(), 0.0
    field_t = [m * 60.0 for m in FIELD_MIN]
    while True:
        if s.time >= nxt:
            sn = s.snapshot()
            U, T = sn["U"], sn["T"]
            co2 = co2_ppm(sn["co2"])
            vis = visibility(sn["soot"])
            sp = np.linalg.norm(U[..., :2], axis=-1)
            frames.append({"t": s.time, "T": T[:, jc, :].copy(), "u": U[:, jc, :, 0].copy(),
                           "w": U[:, jc, :, 2].copy(), "vis": vis[:, jc, :].copy(),
                           "co2_plan": co2[:, :, ks].astype(np.float32), "vis_plan": vis[:, :, ks].astype(np.float32),
                           "u_plan": U[:, :, ks, 0].astype(np.float32), "v_plan": U[:, :, ks, 1].astype(np.float32)})
            if field_t and s.time >= field_t[0] - 0.5 * FRAME_DT:
                m = FIELD_MIN[len(FIELD_MIN) - len(field_t)]
                g = FieldGrid((0, 0, 0), np.eye(3), H, air.shape,
                              {"U": U.astype(np.float32), "p": sn["p"].astype(np.float32),
                               "T": T.astype(np.float32), "co2_ppm": co2.astype(np.float32),
                               "visibility": vis.astype(np.float32)}, ~air,
                              {"uref": 1.0, "backend": "BUILTIN", "t_amb": T_OUT, "time": s.time,
                               "case": key, "description": label})
                g.save(os.path.join(FIELDS_DIR, f"case_{key}_{m:02d}min.npz"))
                field_t.pop(0)
            rows.append({"t_s": round(s.time, 1),
                         "T_air_mean": round(float(T[air].mean()), 2),
                         "CO2_bench_ppm": round(float(co2[bench].mean()), 1),
                         "CO2_bench_max_ppm": round(float(co2[bench].max()), 1),
                         "vis_bench_m": round(float(vis[bench].mean()), 2),
                         "T_bench": round(float(T[bench].mean()), 2),
                         "v_horiz_hearth_ms": round(float(sp[above].mean()), 3),
                         "Q_in_hatch": round(flow_in(s, ops[0]), 4),
                         "Q_in_ventilator": round(flow_in(s, ops[1]), 4) if vent else 0.0})
            nxt += FRAME_DT
            if len(rows) % 60 == 1:
                print(f"  {key} t = {s.time / 60:4.1f} min ({time.time() - t0:.0f} s)", flush=True)
        if s.time >= T_END:
            break
        s.step()
    last = rows[-len(rows) // 4:]  # mean of the last quarter
    summ = {k: float(np.mean([r[k] for r in last])) for k in rows[0] if k != "t_s"}
    print(f"{key} {label:22s} {s.steps} steps {time.time() - t0:.0f} s · bench CO₂ {summ['CO2_bench_ppm']:.0f} ppm"
          f" · visibility {summ['vis_bench_m']:.1f} m · bench T {summ['T_bench']:.1f} °C"
          f" · wind over the hearth {summ['v_horiz_hearth_ms']:.2f} m/s"
          f" · in through the ventilator {summ['Q_in_ventilator']:.3f} m³/s")
    with open(os.path.join(OUT, f"case_{key}_series.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    return {"air": air, "frames": frames, "rows": rows, "summary": summ, "label": label}


# ---------------------------------------------------------------- drawing
TEXT, TEXT2, ROCKC = "#191919", "#666666", "#c8b99c"
COL = {"A": "#257de0", "B": "#f47230", "C": "#00b894", "D": "#8e44ad", "E": "#c9a000"}
plt.rcParams.update({"font.size": 9.5, "axes.edgecolor": TEXT2, "xtick.color": TEXT2, "ytick.color": TEXT2})


LBL = dict(fontsize=7, color=TEXT, ha="center", va="center",
           bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="none", alpha=0.75),
           arrowprops=dict(arrowstyle="-|>", color=TEXT, lw=0.7, shrinkA=0, shrinkB=1, mutation_scale=7))


def label_section(a, p, full=True):
    """Labels for each part of the house on the section through the axis (x, z)."""
    # secondary panels only label what differs from case A
    if full or not p["ventilator"]:
        vent = "ventilator\n(cold air in)" if p["ventilator"] else "ventilator\nblocked"
        a.annotate(vent, (0.55, 2.3), (1.2, 2.62), **LBL)
    if full or p["hatch"] != HATCH:
        a.annotate("hatch\n(smoke out)" if full else "small\nhatch", (CX, 2.75), (CX + 1.2, 2.62),
                   **LBL)
    if full or p["fire"] != FIRE_W:
        a.annotate(p.get("hearth_txt") or f"hearth {p['fire'] / 1000:g} kW", (CX, 0.1), (CX + 0.95, 0.35), **LBL)
    if p["deflector"] and full:
        a.annotate("deflector\n(slab)", (CX - 1.68, 0.6), (CX - 1.0, 1.25), **LBL)
    if not p["deflector"]:
        a.annotate("no deflector", (CX - 1.68, 0.3), (CX - 1.0, 1.25), **LBL)
    if full:
        a.annotate("tunnel", (0.95, 0.25), (0.95, 1.25), **LBL)
        a.annotate("earth", (6.62, 1.2), (6.62, 1.2), **{**LBL, "arrowprops": None})
        a.annotate("bench\n(measured)", (CX + 2.0, Z_SIT), (CX + 2.0, 1.5), **LBL)


def label_plan(a, p, full=True):
    """Labels on the plan; what lies below 0.9 m is dashed."""
    from matplotlib.patches import Circle, Rectangle
    for r in (1.6, 2.3):
        a.add_patch(Circle((CX, CY), r, fill=False, ls="--", lw=0.7, ec=TEXT2))
    if p["deflector"]:
        a.add_patch(Rectangle((CX - 1.75, CY - 0.45), 0.15, 0.9, fill=False, ls="--", lw=0.9, ec=TEXT))
    if p["ventilator"]:
        a.add_patch(Rectangle((0.3, CY - 0.25), CX - R_PIT + 0.3 - 0.3, 0.5, fill=False, ls="--", lw=0.8, ec=TEXT))
    if not full:
        return
    a.annotate("ventilator" if p["ventilator"] else "ventilator\nblocked", (0.55, CY - 0.25), (1.1, 1.0), **LBL)
    if p["deflector"]:
        a.annotate("deflector\n(low, 0.75 m)", (CX - 1.68, CY + 0.45), (CX - 1.5, CY + 1.6), **LBL)
    a.annotate("hearth", (CX, CY - 0.1), (CX + 0.9, CY - 0.9), **LBL)
    a.annotate("bench\n(measured here)", (CX + 1.95, CY + 0.9), (CX + 2.6, LY - 0.6), **LBL)
    a.annotate("earth", (6.8, 0.6), (6.8, 0.6), **{**LBL, "arrowprops": None})


def frame_index(n, minutes):
    return int(min(round(minutes * 60 / FRAME_DT), n - 1))


def save_snapshots(fig, update, n, name):
    for m in [m for m in SNAP_MIN if m * 60 <= T_END + 1]:
        update(frame_index(n, m))
        fig.savefig(os.path.join(OUT, f"{name}_{m:02d}min.png"))


def movie(res, keys, name, title):
    nx, _ny, nz = res[keys[0]]["air"].shape
    jc = int(CY / H)
    ext = (0, nx * H, 0, nz * H)
    cmT = plt.get_cmap("RdBu_r").copy()
    cmT.set_bad(ROCKC)
    normT = TwoSlopeNorm(vcenter=T_SOIL, vmin=T_OUT, vmax=40)
    cmV = plt.get_cmap("Greys_r").copy()
    cmV.set_bad(ROCKC)
    fig = plt.figure(figsize=(16, 9), dpi=100)
    gs = fig.add_gridspec(3, 3, height_ratios=[1, 1, 0.9], hspace=0.35, wspace=0.12,
                          left=0.05, right=0.94, top=0.86, bottom=0.07)
    ims, qs, last_axes = {}, {}, None
    for j, k in enumerate(keys):
        sol = ~res[k]["air"][:, jc, :]
        f0 = res[k]["frames"][0]
        a1 = fig.add_subplot(gs[0, j])
        ims[k, "T"] = a1.imshow(np.ma.masked_where(sol, f0["T"]).T, origin="lower", extent=ext, cmap=cmT,
                                norm=normT, interpolation="nearest")
        I, J = np.meshgrid(np.arange(0, nx, 2), np.arange(0, nz, 2), indexing="ij")
        ok = ~sol[I, J]
        qs[k] = (a1.quiver((I[ok] + 0.5) * H, (J[ok] + 0.5) * H, f0["u"][I, J][ok], f0["w"][I, J][ok],
                           angles="xy", scale_units="xy", scale=0.8 / (2.5 * H), width=0.003,
                           color=TEXT, alpha=0.8), I, J, ok)
        a1.set_title(f"{k} · {res[k]['label']}", loc="left", fontsize=11, color=COL[k], fontweight="bold")
        a2 = fig.add_subplot(gs[1, j])
        ims[k, "vis"] = a2.imshow(np.ma.masked_where(sol, f0["vis"]).T, origin="lower", extent=ext,
                                  cmap=cmV, vmin=0, vmax=30, interpolation="nearest")
        for a in (a1, a2):
            a.set_aspect("equal")
            a.set_xlim(0, LX)
            a.set_ylim(0, LZ)
            a.plot(CX, 0.06, "^", ms=8, color="#f47230", mec=TEXT)
            a.axhline(Z_SIT, color=TEXT2, lw=0.6, ls=":")
            label_section(a, case_params(k), full=(j == 0 and a is a1))
            if j:
                a.set_yticklabels([])
        if j == 0:
            a1.set_ylabel("temperature and flow\nz (m)")
            a2.set_ylabel("smoke: visibility\nz (m)")
            a1.text(0.15, Z_SIT + 0.05, "seated face", fontsize=7, color=TEXT2)
        last_axes = (a1, a2)

    def cax(a):
        b = a.get_position()
        return fig.add_axes([b.x1 + 0.006, b.y0, 0.007, b.height])
    cbT = fig.colorbar(ims[keys[-1], "T"], cax=cax(last_axes[0]))
    cbT.set_label("T (°C)")
    cbV = fig.colorbar(ims[keys[-1], "vis"], cax=cax(last_axes[1]))
    cbV.set_label("visibility (m)")
    # compared series
    tm = np.array([r["t_s"] for r in res[keys[0]]["rows"]]) / 60
    g1 = fig.add_subplot(gs[2, 0])
    g2 = fig.add_subplot(gs[2, 1])
    g3 = fig.add_subplot(gs[2, 2])
    lines = []
    for k in keys:
        rr = res[k]["rows"]
        for g, key in ((g1, "CO2_bench_ppm"), (g2, "vis_bench_m"), (g3, "v_horiz_hearth_ms")):
            v = np.array([r[key] for r in rr])
            ln, = g.plot(tm[:1], v[:1], color=COL[k], lw=2, label=f"{k} {res[k]['label']}")
            lines.append((ln, v))
    for g, t, lim in ((g1, "CO₂ on the bench, at 0.9 m (ppm)", None), (g2, "Visibility on the bench (m)", (0, 31)),
                      (g3, "Horizontal wind over the hearth (m/s)", None)):
        g.set_title(t, loc="left", fontsize=10)
        g.set_xlim(0, tm[-1])
        g.grid(color="#eeeeee")
        g.set_xlabel("time (min)")
        allv = np.concatenate([v for ln, v in lines if ln.axes is g])
        g.set_ylim(*(lim or (0 if g is g3 else allv.min() * 0.95, allv.max() * 1.08)))
    g1.legend(fontsize=8, frameon=False, loc="upper left")
    fig.text(0.05, 0.955, title, fontsize=14, color=TEXT)
    fig.text(0.05, 0.92, "Vertical section along the ventilator–deflector–hearth–hatch axis · beige: earth · "
             "top row: temperature and flow · bottom row: smoke (visibility) · a night at 0 °C",
             fontsize=9, color=TEXT2)
    big = fig.text(0.97, 0.945, "", fontsize=24, family="monospace", ha="right", va="center")
    fig.text(0.97, 0.905, f"min:s · 1 s of video = {FRAME_DT * FPS:.0f} s", fontsize=8, ha="right",
             color=TEXT2)
    fig.text(0.05, 0.012, "Idealised house 5 m across · FlowLab: Boussinesq, 12.5 cm grid, BFECC + "
             "Smagorinsky, ground with 1D conduction (10 °C), 30 % radiated · mean flow: does not resolve the "
             "fine turbulence of the flame", fontsize=7.5, color=TEXT2)

    def update(i):
        for k in keys:
            f = res[k]["frames"][i]
            sol = ~res[k]["air"][:, jc, :]
            ims[k, "T"].set_data(np.ma.masked_where(sol, f["T"]).T)
            ims[k, "vis"].set_data(np.ma.masked_where(sol, f["vis"]).T)
            q, I, J, ok = qs[k]
            u, w = f["u"][I, J][ok], f["w"][I, J][ok]
            m = np.hypot(u, w)
            sc = np.where(m > 1.0, 1.0 / np.maximum(m, 1e-9), 1.0)
            q.set_UVC(u * sc, w * sc)
        for ln, v in lines:
            ln.set_data(tm[:i + 1], v[:i + 1])
        tt = int(round(res[keys[0]]["frames"][i]["t"]))
        big.set_text(f"{tt // 60:02d}:{tt % 60:02d}")
        return []

    n = min(len(res[k]["frames"]) for k in keys)
    anim = animation.FuncAnimation(fig, update, frames=n, blit=False)
    path = os.path.join(OUT, f"{name}.mp4")
    anim.save(path, writer=animation.FFMpegWriter(fps=FPS, bitrate=4000))
    save_snapshots(fig, update, n, name)
    plt.close(fig)
    print("video:", os.path.relpath(path, ROOT), f"({n / FPS:.0f} s)", flush=True)


def plan_movie(res, name):
    """Plan at face height (0.9 m): CO₂ and flow, all five cases."""
    keys = list(res)
    nx, ny, _nz = res[keys[0]]["air"].shape
    ks = int(Z_SIT / H)
    ext = (0, LX, 0, LY)
    allc = np.concatenate([np.ravel(f["co2_plan"][res[k]["air"][:, :, ks]]) for k in keys
                           for f in res[k]["frames"][-10:]])
    cmax = max(float(np.percentile(allc, 99.5)), 600.0)
    cmC = plt.get_cmap("YlOrBr").copy()
    cmC.set_bad(ROCKC)
    fig = plt.figure(figsize=(16, 9), dpi=100)
    gs = fig.add_gridspec(2, len(keys), height_ratios=[1.25, 1], hspace=0.3, wspace=0.08,
                          left=0.05, right=0.95, top=0.86, bottom=0.07)
    ims, qs = {}, {}
    I, J = np.meshgrid(np.arange(1, nx, 3), np.arange(1, ny, 3), indexing="ij")
    for j, k in enumerate(keys):
        sol = ~res[k]["air"][:, :, ks]
        f0 = res[k]["frames"][0]
        a = fig.add_subplot(gs[0, j])
        ims[k] = a.imshow(np.ma.masked_where(sol, f0["co2_plan"]).T, origin="lower", extent=ext, cmap=cmC,
                          vmin=420, vmax=cmax, interpolation="nearest")
        ok = ~sol[I, J]
        qs[k] = (a.quiver((I[ok] + 0.5) * H, (J[ok] + 0.5) * H, f0["u_plan"][I, J][ok], f0["v_plan"][I, J][ok],
                          angles="xy", scale_units="xy", scale=0.25 / (3 * H), width=0.004, color=TEXT,
                          alpha=0.75), ok)
        a.plot(CX, CY, "^", ms=7, color="#f47230", mec=TEXT)
        label_plan(a, case_params(k), full=(j == 0))
        a.set_title(f"{k} · {res[k]['label']}", loc="left", fontsize=10, color=COL[k], fontweight="bold")
        a.set_aspect("equal")
        a.set_xlim(0.2, LX)
        a.set_ylim(0.3, LY - 0.3)
        a.set_xticks([])
        a.set_yticks([])
    cb = fig.colorbar(ims[keys[-1]], cax=fig.add_axes([0.958, 0.5, 0.008, 0.3]))
    cb.set_label("CO₂ (ppm)")
    tm = np.array([r["t_s"] for r in res[keys[0]]["rows"]]) / 60
    gl = gs[1, :].subgridspec(1, 3, wspace=0.22)
    lines = []
    for c, (key, t) in enumerate((("CO2_bench_ppm", "CO₂ on the bench (ppm)"),
                                  ("T_bench", "Temperature on the bench (°C)"),
                                  ("Q_in_total", "Fresh air coming in (m³/s)"))):
        g = fig.add_subplot(gl[c])
        allv = []
        for k in keys:
            v = np.array([r[key] for r in res[k]["rows"]])
            allv.append(v)
            ln, = g.plot(tm[:1], v[:1], color=COL[k], lw=2, label=f"{k} {res[k]['label']}")
            lines.append((ln, v))
        allv = np.concatenate(allv)
        g.set_xlim(0, tm[-1])
        lo = 0.0 if key == "Q_in_total" else allv.min() - 0.05 * np.ptp(allv)
        g.set_ylim(lo, allv.max() + 0.08 * max(np.ptp(allv), 1e-6))
        g.grid(color="#eeeeee")
        g.set_xlabel("time (min)")
        g.set_title(t, loc="left", fontsize=10)
        if c == 0:
            g.legend(fontsize=7.5, frameon=False, loc="upper left")
    fig.text(0.05, 0.955, "Pit house in plan at 0.9 m (face of a seated person)", fontsize=14,
             color=TEXT)
    fig.text(0.05, 0.92, "Colour: CO₂ · arrows: horizontal flow · beige: earth · triangle: hearth · "
             "dashed: bench (ring), deflector and tunnel (below 0.9 m)", fontsize=9, color=TEXT2)
    big = fig.text(0.95, 0.945, "", fontsize=24, family="monospace", ha="right", va="center")

    def update(i):
        for k in keys:
            f = res[k]["frames"][i]
            sol = ~res[k]["air"][:, :, ks]
            ims[k].set_data(np.ma.masked_where(sol, f["co2_plan"]).T)
            q, ok = qs[k]
            u, v = f["u_plan"][I, J][ok], f["v_plan"][I, J][ok]
            m = np.hypot(u, v)
            sc = np.where(m > 0.3, 0.3 / np.maximum(m, 1e-9), 1.0)
            q.set_UVC(u * sc, v * sc)
        for ln, v in lines:
            ln.set_data(tm[:i + 1], v[:i + 1])
        tt = int(round(res[keys[0]]["frames"][i]["t"]))
        big.set_text(f"{tt // 60:02d}:{tt % 60:02d}")
        return []

    n = min(len(res[k]["frames"]) for k in keys)
    anim = animation.FuncAnimation(fig, update, frames=n, blit=False)
    path = os.path.join(OUT, f"{name}.mp4")
    anim.save(path, writer=animation.FFMpegWriter(fps=FPS, bitrate=4000))
    save_snapshots(fig, update, n, name)
    plt.close(fig)
    print("video:", os.path.relpath(path, ROOT), f"({n / FPS:.0f} s)", flush=True)


SERIES = [("CO2_bench_ppm", "Mean CO₂ on the bench (ppm)"), ("CO2_bench_max_ppm", "Maximum CO₂ on the bench (ppm)"),
          ("vis_bench_m", "Visibility on the bench (m)"), ("T_bench", "Temperature on the bench (°C)"),
          ("T_air_mean", "Mean air temperature (°C)"), ("v_horiz_hearth_ms", "Wind over the hearth (m/s)"),
          ("Q_in_hatch", "In through the hatch (m³/s)"), ("Q_in_ventilator", "In through the ventilator (m³/s)"),
          ("Q_in_total", "Total fresh air (m³/s)")]


def series_figure(res):
    fig, axs = plt.subplots(3, 3, figsize=(15, 11), sharex=True)
    for a, (key, t) in zip(axs.ravel(), SERIES):
        for k, r in res.items():
            tm = np.array([q["t_s"] for q in r["rows"]]) / 60
            a.plot(tm, [q[key] for q in r["rows"]], color=COL[k], lw=1.6, label=f"{k} {r['label']}")
        a.set_title(t, loc="left", fontsize=10)
        a.grid(color="#eeeeee")
    for a in axs[-1]:
        a.set_xlabel("time (min)")
    axs[0, 0].legend(fontsize=8, frameon=False)
    fig.suptitle("Pit house · series of the five cases (60 min, a night at 0 °C)", x=0.02, ha="left", fontsize=13)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "pit_house_series.png"))
    plt.close(fig)


def summary_figure(res):
    keys = list(res)
    items = [("CO2_bench_ppm", "CO₂ on the bench (ppm)"), ("vis_bench_m", "Visibility on the bench (m)"),
             ("T_bench", "T on the bench (°C)"), ("v_horiz_hearth_ms", "Wind over the hearth (m/s)"),
             ("Q_in_total", "Fresh air (m³/s)"), ("T_air_mean", "Mean air T (°C)")]
    fig, axs = plt.subplots(2, 3, figsize=(15, 8))
    for a, (key, t) in zip(axs.ravel(), items):
        vals = [res[k]["summary"][key] for k in keys]
        bars = a.bar(keys, vals, color=[COL[k] for k in keys])
        a.bar_label(bars, fmt="%.3g", fontsize=8.5, padding=2)
        a.set_title(t, loc="left", fontsize=10)
        a.spines[["top", "right"]].set_visible(False)
        a.set_ylim(0, max(vals) * 1.18 if max(vals) > 0 else 1)
    fig.suptitle("Pit house · mean of the last 15 min · " + " · ".join(f"{k} {res[k]['label']}" for k in keys),
                 x=0.02, ha="left", fontsize=11)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "pit_house_summary.png"))
    plt.close(fig)


def plan_figure():
    """Plan and section of the house (case A) as a reference drawing."""
    air, _ops, hearth, bench, _ = geometry()
    _nx, _ny, _nz = air.shape
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 5.2), gridspec_kw={"width_ratios": [LX / LY * 1.0, LX / LZ * 0.42]})
    plan = air[:, :, int(0.3 / H)].astype(float) + 0.0
    plan[hearth[:, :, 0]] = 2
    plan[bench[:, :, int(Z_SIT / H)] & (plan == 1)] = 3
    from matplotlib.colors import ListedColormap
    cm = ListedColormap([ROCKC, "white", "#f47230", "#cce3fd"])
    a1.imshow(plan.T, origin="lower", extent=(0, LX, 0, LY), cmap=cm, vmin=0, vmax=3, interpolation="nearest")
    a1.set_title("Plan at 0.3 m (blue: bench where it is measured, orange: hearth)", loc="left", fontsize=10)
    sec = air[:, int(CY / H), :].astype(float)
    a2.imshow(sec.T, origin="lower", extent=(0, LX, 0, LZ), cmap=cm, vmin=0, vmax=3, interpolation="nearest")
    a2.set_title("Section through the axis", loc="left", fontsize=10)
    for a in (a1, a2):
        a.set_aspect("equal")
    a1.annotate("ventilator", (0.55, CY), (0.2, CY + 1.3), arrowprops=dict(arrowstyle="->"), fontsize=9)
    a1.annotate("deflector", (CX - 1.68, CY), (CX - 1.2, CY + 1.7), arrowprops=dict(arrowstyle="->"), fontsize=9)
    a2.annotate("hatch", (CX, 2.8), (CX + 0.8, 2.85), arrowprops=dict(arrowstyle="->"), fontsize=9)
    a2.annotate("deflector", (CX - 1.68, 0.4), (CX - 1.3, 1.3), arrowprops=dict(arrowstyle="->"), fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "pit_house_plan.png"))
    plt.close(fig)


def _movie_job(job):
    kind, args = job
    if kind == "section":
        movie(_RES, *args)
    else:
        plan_movie(_RES, *args)


FRAME_KEYS = ["t", "T", "u", "w", "vis", "co2_plan", "vis_plan", "u_plan", "v_plan"]


def save_video_data(res, path):
    """Per-frame slices of every case: lets the videos be remade without simulating again."""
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
            if f"{k}_air" not in d.files:
                continue
            arrs = {f: d[f"{k}_{f}"] for f in FRAME_KEYS}
            frames = [{f: arrs[f][i] for f in FRAME_KEYS} for i in range(len(arrs["t"]))]
            with open(os.path.join(run_dir, f"case_{k}_series.csv")) as fh:
                rows = [{q: float(v) for q, v in row.items()} for row in csv.DictReader(fh)]
            res[k] = {"air": d[f"{k}_air"], "frames": frames, "rows": rows, "label": CASES[k]["label"]}
    return res


def finish_rows(res):
    for r in res.values():
        for row in r["rows"]:
            row["Q_in_total"] = round(row["Q_in_hatch"] + row["Q_in_ventilator"], 4)
        last = r["rows"][-len(r["rows"]) // 4:]   # mean of the last quarter
        r["summary"] = {q: float(np.mean([x[q] for x in last])) for q in r["rows"][0] if q != "t_s"}


_RES = None

if __name__ == "__main__":
    from multiprocessing import get_context
    ctx = get_context("fork")
    if "--videos" in sys.argv:
        # remake figures and videos of a run already simulated, in a new subfolder
        src = os.path.abspath(sys.argv[sys.argv.index("--videos") + 1])
        OUT = os.path.join(src, "videos_" + time.strftime("%Y%m%d-%H%M%S"))
        os.makedirs(OUT)
        res = load_video_data(src)
        T_END = res["A"]["frames"][-1]["t"]
    else:
        os.makedirs(FIELDS_DIR, exist_ok=True)
        print("output:", os.path.relpath(OUT, ROOT), flush=True)
        with ctx.Pool(len(CASES)) as pool:
            res = dict(zip(CASES, pool.map(run, list(CASES))))
        save_video_data(res, os.path.join(OUT, "video_data.npz"))
    plan_figure()
    finish_rows(res)
    with open(os.path.join(OUT, "summary.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        keys = list(res["A"]["summary"])
        w.writerow(["case", "description", *keys])
        for k, r in res.items():
            w.writerow([k, r["label"]] + [round(r["summary"][q], 3) for q in keys])
    series_figure(res)
    summary_figure(res)
    _RES = res  # inherited by the child processes (fork)
    jobs = [("section", (["A", "B", "C"], "pit_house_deflector",
                         "Pit house: what was the deflector for? · 3 kW hearth, a night at 0 °C")),
            ("section", (["A", "D", "E"], "pit_house_hatch_fire",
                         "Pit house: size of the hatch and of the fire · a night at 0 °C")),
            ("plan", ("pit_house_plan_co2",))]
    with ctx.Pool(len(jobs)) as pool:
        pool.map(_movie_job, jobs)
    print("done:", os.path.relpath(OUT, ROOT))
