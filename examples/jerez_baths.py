"""Arab baths (Almohad ḥammām) of the Alcázar of Jerez: how much firewood did they need?

Question: with the furnace lit at dawn on a winter day, how long did the three
wet rooms take to warm up, what temperature did each one reach and how much
wood was burnt? What difference did the skylights (star-shaped openings in the
vaults) make, open or covered, and an open door?

Plan (Atlas de Arquitectura Almohade, ataral.es, inventory 373): wet area of
18.45 × 9.25 m with, from south to north, a cold room of 7.94 × 2.70 m, a warm
room of 7.90 × 7.90 m (eight pillars, gallery around a central domed space)
and a hot room of 7.90 × 2.25 m, the only one with a hypocaust: the floor
rests on pillars and the furnace smoke runs underneath. The furnace is to the
north, next to the hot water tank, and the smoke leaves through four chimneys
in the corners. Brick vaults with eight- and six-pointed star skylights.

Assumptions (unpublished, pending measurements on site):
* 0.6 m walls between rooms; barrel vaults springing at 2.2 m (semicircular);
  galleries of the warm room vaulted at 2.4 m and a central dome of 1.9 m
  radius over arches at 3.5 m
* skylights: 6 in the cold room, 20 in the warm one, 4 in the hot one, 15 × 15 cm
* axial doors of 0.9 × 2.0 m between rooms; entrance from the changing room
  through the cold room (normally with a curtain, closed)
* the hypocaust is not resolved: it is a floor that gives a fixed power to the
  air (and partly by radiation to vaults and walls); firewood is worked out with
  a furnace-to-floor efficiency of EFFICIENCY (the rest goes up the chimneys and
  heats the water)
* hot water basin at 45 °C in the hot room, which gives off vapour; the vapour
  is carried but does not condense (relative humidity > 100 % = fog)
* outside: January in Jerez, 11 °C and 75 % humidity; walls and air at 11 °C
  when the fire is lit; the changing room at 14 °C

    python3 examples/jerez_baths.py                      # 3 cases, 8 h, on the GPU
    BATHS_H=2 python3 examples/jerez_baths.py            # shorter
    python3 examples/jerez_baths.py --videos <folder>    # remake the videos

Output in examples/output/jerez_baths/<timestamp>/
"""
import csv
import os
import sys
import time

os.environ.setdefault("OMP_NUM_THREADS", "4")
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
import matplotlib

from flowlab.core.grid import FieldGrid
from flowlab.core.solver import GridSolver

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import animation
from matplotlib.colors import TwoSlopeNorm

OUT = os.environ.get("BATHS_OUT") or os.path.join(ROOT, "examples", "output", "jerez_baths",
                                                  time.strftime("%Y%m%d-%H%M%S"))
FIELDS_DIR = os.path.join(OUT, "fields")

# ------------------------------------------------------------- parameters
H = float(os.environ.get("BATHS_CELL", 0.15))
T_END = float(os.environ.get("BATHS_H", 8)) * 3600.0
DEVICE = os.environ.get("FLOWLAB_DEVICE", "auto")
START_H = 7.0                       # lit at 7:00
T_OUT, RH_OUT = 11.0, 0.75          # January in Jerez
T_CHANGING = 14.0
WALL = {"k": 0.9, "rho_c": 1.7e6, "depth": 0.8, "nodes": 10}   # lime rammed earth and brick
EFFICIENCY = 0.5                    # share of the firewood heat that the hypocaust floor delivers
LHV_WOOD = 15.0e6                   # J/kg, firewood with ~20 % moisture
POOL_T, POOL_EVAP = 45.0, 1.5 / 3600   # basin: °C and kg/s of vapour
FRAME_DT, FPS = 20.0, 8
SNAP_MIN = [10, 30, 60, 90, 120, 180, 240, 300, 360, 420, 480]
FIELD_MIN = [30, 60, 120, 240, 480]
ISO = [14, 16, 18, 20, 22, 25, 28, 30, 35, 40, 45, 50]

# geometry (m): x east–west, y south–north, z up; room floors at z = H
WX = 9.25                            # outer width
T_W = 0.65                           # east/west outer wall
X0, X1 = T_W, WX - T_W               # inside: 7.95 m
ROOMS = {                            # inner y0, y1
    "cold": (0.65, 3.35),
    "warm": (3.95, 11.85),
    "hot": (12.45, 14.70),
}
LY = 15.30
LZ = 6.0
SPRING = 2.2                         # springing line of the barrel vaults
GAL_SPRING, DOME_SPRING, DOME_R = 2.4, 3.5, 1.9
DOOR_W, DOOR_H = 0.9, 2.0
X_CUT = 0.5 * WX + 0.35             # south–north slice: through the doors, missing the pillars
Z_HEAD = 1.2                         # head of a person sitting on the bath bench
ROOM_COL = {"cold": "#257de0", "warm": "#00a37a", "hot": "#d9480f"}
ROOM_TXT = {"cold": "cold room", "warm": "warm room", "hot": "hot room"}

CASES = {
    "A": dict(label="skylights covered", power=20e3, skylights=False, door=False),
    "B": dict(label="skylights open", power=20e3, skylights=True, door=False),
    "C": dict(label="skylights and door open", power=20e3, skylights=True, door=True),
}
COL = {"A": "#d9480f", "B": "#257de0", "C": "#7048e8"}


# ------------------------------------------------------------- geometry
def grid():
    nx, ny, nz = int(round(WX / H)), int(round(LY / H)), int(round(LZ / H))
    x = (np.arange(nx) + 0.5) * H
    y = (np.arange(ny) + 0.5) * H
    z = (np.arange(nz) + 0.5) * H
    return np.meshgrid(x, y, z, indexing="ij")


def barrel(Y, y0, y1, spring):
    """Height of a semicircular barrel vault between y0 and y1 (east–west axis)."""
    r = 0.5 * (y1 - y0)
    yc = 0.5 * (y0 + y1)
    return H + spring + np.sqrt(np.clip(r * r - (Y - yc) ** 2, 0, None))


def geometry(case):
    X, Y, Z = grid()
    inx = (X > X0) & (X < X1)
    air = np.zeros(X.shape, bool)
    room_of = {}
    floor = Z > H                                        # floor layer (solid) at k = 0
    for name in ("cold", "hot"):
        y0, y1 = ROOMS[name]
        m = inx & (Y > y0) & (Y < y1) & floor & (Z < barrel(Y, y0, y1, SPRING))
        air |= m
        room_of[name] = m
    # warm room: vaulted perimeter gallery and a domed central space
    y0, y1 = ROOMS["warm"]
    xc, yc = 0.5 * (X0 + X1), 0.5 * (y0 + y1)
    half = 0.5 * (y1 - y0)
    core = 1.9                                           # half side of the central space
    w = half - core                                      # gallery width
    d = np.minimum.reduce([X - X0, X1 - X, Y - y0, y1 - Y])   # distance to the wall
    gal_top = H + GAL_SPRING + np.sqrt(np.clip((w / 2) ** 2 - (d - w / 2) ** 2, 0, None))
    centre = (np.abs(X - xc) < core) & (np.abs(Y - yc) < core)
    rr = np.hypot(X - xc, Y - yc)
    dome_top = H + DOME_SPRING + np.sqrt(np.clip(DOME_R ** 2 - rr ** 2, 0, None))
    warm = inx & (Y > y0) & (Y < y1) & floor & (((d < w) & (Z < gal_top)) |
                                                (centre & (Z < np.maximum(dome_top, H + DOME_SPRING))))
    # eight pillars (0.5 × 0.5 m) on the edge of the central space, up to the springing of the dome
    pillars = np.zeros(X.shape, bool)
    for px in (-core, 0.0, core):
        for py in (-core, 0.0, core):
            if px == 0 and py == 0:
                continue
            pillars |= (np.abs(X - xc - px) < 0.25) & (np.abs(Y - yc - py) < 0.25)
    warm &= ~(pillars & (Z < H + DOME_SPRING))
    air |= warm
    room_of["warm"] = warm
    # axial doors
    door = (np.abs(X - xc) < DOOR_W / 2) & floor & (Z < H + DOOR_H)
    air |= door & (Y > ROOMS["cold"][1] - 0.1) & (Y < ROOMS["warm"][0] + 0.1)
    air |= door & (Y > ROOMS["warm"][1] - 0.1) & (Y < ROOMS["hot"][0] + 0.1)
    openings = []
    if case["door"]:                                     # entrance from the changing room (south wall)
        d_in = door & (Y < ROOMS["cold"][0] + 0.1)
        air |= d_in
        openings.append({"mask": d_in & (Y < 2 * H), "T": T_CHANGING, "name": "door"})
    # skylights: one-cell columns through the vault (0.3 m shell)
    sky = np.zeros(X.shape, bool)
    top_cells = np.zeros(X.shape, bool)
    spots = []
    for yy in (1.6, 2.4):
        for xx in (2.2, 4.6, 7.0):
            spots.append(("cold", xx, yy))
    for xx in (2.5, 4.6, 6.7):
        spots.append(("hot", xx, 13.575))
    spots.append(("hot", 4.6, 13.1))
    g_mid = ROOMS["warm"][0] + w / 2, ROOMS["warm"][1] - w / 2
    for t in (-1.9, 0.0, 1.9):                           # 3 per gallery × 4 galleries = 12
        spots += [("warm", xc + t, g_mid[0]), ("warm", xc + t, g_mid[1]),
                  ("warm", X0 + w / 2, yc + t), ("warm", X1 - w / 2, yc + t)]
    for a in np.arange(8) * np.pi / 4:                   # 8 in the dome
        spots.append(("warm", xc + 1.1 * np.cos(a), yc + 1.1 * np.sin(a)))
    i_s = []
    for _room, xx, yy in spots:
        i, j = int(xx / H), int(yy / H)
        col = np.flatnonzero(air[i, j, :])
        k_top = col.max()
        i_s.append((i, j, k_top))
    if case["skylights"]:
        for i, j, k in i_s:
            n = int(round(0.3 / H))
            sky[i, j, k + 1:k + 1 + n] = True
            top_cells[i, j, k + n] = True
        air |= sky
        openings.append({"mask": top_cells, "T": T_OUT, "name": "skylights"})
    # hypocaust (hot room floor) and hot water basin next to the furnace (north)
    y0, y1 = ROOMS["hot"]
    hypo = inx & (Y > y0) & (Y < y1) & (Z < H)
    pool = hypo & (Y > y1 - 0.9) & (np.abs(X - xc) < 1.2)
    hypo &= ~pool
    rooms = {k: v & air for k, v in room_of.items()}
    head = {k: v & (np.abs(Z - (H + Z_HEAD)) < 0.5 * H) for k, v in rooms.items()}
    return air, openings, hypo, pool, rooms, head, len(i_s)


# ------------------------------------------------------------- humidity
def rho_sat(T):
    """Saturated vapour density (kg/m³) at T (°C), Magnus."""
    es = 611.2 * np.exp(17.62 * T / (243.12 + T))
    return es / (461.5 * (T + 273.15))


RHO_V_OUT = RH_OUT * float(rho_sat(T_OUT))


def clock(t):
    m = int(round(START_H * 60 + t / 60)) % (24 * 60)
    return f"{m // 60:02d}:{m % 60:02d}"


def elapsed(t):
    m = int(round(t / 60))
    return f"{m // 60}h{m % 60:02d}"


def flow_out(s, mask):
    """Flow rate (m³/s) leaving through the opening cells `mask` (CPU or GPU)."""
    xp = s.xp
    op = xp.asarray(np.asarray(mask).ravel())[s.fc]
    tot = 0.0
    for ax, F in enumerate(s.ax_faces):
        inner = F["kind"] == 0
        l, r, u = F["l"][inner], F["r"][inner], s.fv[ax][inner]
        tot += float(xp.maximum(u[s.uk[l] & op[r]], 0).sum() + xp.maximum(-u[s.uk[r] & op[l]], 0).sum())
    return tot * s.h * s.h


# ------------------------------------------------------------- simulation
def run(key):
    case = CASES[key]
    air, ops, hypo, pool, rooms, head, n_sky = geometry(case)
    P = case["power"]
    s = GridSolver(air.shape, H, ~air, {}, thermal=True, t_amb=T_OUT, t_init=T_OUT, mixing=0.0005, cfl=2.0,
                   heaters=[{"name": "hypocaust", "mask": hypo, "mode": "POWER", "value": P,
                             "radiant_fraction": 0.3},
                            {"name": "basin", "mask": pool, "mode": "TEMP", "value": POOL_T, "htc": 10.0,
                             "emissions": {"vapor": POOL_EVAP}}],
                   openings=[{"mask": o["mask"], "T": o["T"], "values": {"vapor": RHO_V_OUT}} for o in ops],
                   wall_temp=T_OUT, wall_htc=3.0,
                   scalars={"vapor": {"background": RHO_V_OUT, "initial": RHO_V_OUT}},
                   advection="BFECC", turbulence="smagorinsky", rock=WALL, device=DEVICE)
    ic = int(X_CUT / H)
    kh = int((H + Z_HEAD) / H)
    frames, rows = [], []
    t0, nxt = time.time(), 0.0
    field_m = [m for m in FIELD_MIN if m * 60 <= T_END]
    print(f"{key} {case['label']}: {int(air.sum())} air cells, {n_sky} skylights", flush=True)
    while True:
        if s.time >= nxt:
            sn = s.snapshot()
            U, T = sn["U"], sn["T"]
            rh = np.clip(sn["vapor"] / rho_sat(T) * 100, 0, 150)
            f32 = np.float32
            frames.append({"t": s.time, "T": T[ic].astype(f32), "v": U[ic, :, :, 1].astype(f32),
                           "w": U[ic, :, :, 2].astype(f32), "rh": rh[ic].astype(f32),
                           "T_plan": T[:, :, kh].astype(f32), "rh_plan": rh[:, :, kh].astype(f32)})
            row = {"t_s": round(s.time, 1), "clock": clock(s.time)}
            for r in ROOMS:
                row[f"T_{r}"] = round(float(T[head[r]].mean()), 2)
                row[f"T_{r}_mean"] = round(float(T[rooms[r]].mean()), 2)
                row[f"RH_{r}"] = round(float(rh[head[r]].mean()), 1)
            row["T_wall"] = round(float(s.rock["T"][:, 0].mean()), 2)
            for o in ops:
                row[f"Q_{o['name']}"] = round(flow_out(s, o["mask"]), 4)
            rows.append(row)
            if field_m and s.time >= field_m[0] * 60 - 0.5 * FRAME_DT:
                m = field_m.pop(0)
                g = FieldGrid((0, 0, 0), np.eye(3), H, air.shape,
                              {"U": U.astype(f32), "p": sn["p"].astype(f32), "T": T.astype(f32),
                               "RH": rh.astype(f32)},
                              ~air, {"uref": 1.0, "backend": "BUILTIN", "t_amb": T_OUT, "time": s.time, "case": key,
                                     "description": case["label"], "clock": clock(s.time)})
                g.save(os.path.join(FIELDS_DIR, f"case_{key}_{m:03d}min.npz"))
            nxt += FRAME_DT
            if len(rows) % 90 == 1:
                print(f"  {key} {elapsed(s.time)} ({clock(s.time)}) · {time.time() - t0:.0f} s · "
                      + " · ".join(f"{ROOM_TXT[r]} {row[f'T_{r}']:.1f} °C {row[f'RH_{r}']:.0f} %" for r in ROOMS),
                      flush=True)
        if s.time >= T_END:
            break
        s.step()
    print(f"{key}: {s.steps} steps, {time.time() - t0:.0f} s", flush=True)
    with open(os.path.join(OUT, f"case_{key}_series.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    return {"air": air, "frames": frames, "rows": rows, "label": case["label"]}


FRAME_KEYS = ["t", "T", "v", "w", "rh", "T_plan", "rh_plan"]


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
            if f"{k}_air" not in d.files:
                continue
            arrs = {f: d[f"{k}_{f}"] for f in FRAME_KEYS}
            frames = [{f: arrs[f][i] for f in FRAME_KEYS} for i in range(len(arrs["t"]))]
            with open(os.path.join(run_dir, f"case_{k}_series.csv")) as fh:
                rows = [{q: (v if q == "clock" else float(v)) for q, v in row.items()} for row in csv.DictReader(fh)]
            res[k] = {"air": d[f"{k}_air"], "frames": frames, "rows": rows, "label": CASES[k]["label"]}
    return res


# ------------------------------------------------------------- drawing
TEXT, TEXT2, WALLC = "#222222", "#666666", "#c9b28f"
plt.rcParams.update({"font.size": 9.5, "axes.edgecolor": TEXT2, "xtick.color": TEXT2, "ytick.color": TEXT2})
CM_T = plt.get_cmap("RdBu_r").copy()
CM_T.set_bad(WALLC)
NORM_T = TwoSlopeNorm(vcenter=18, vmin=T_OUT, vmax=50)
CM_RH = plt.get_cmap("YlGnBu").copy()
CM_RH.set_bad(WALLC)
LBL = dict(fontsize=7, color=TEXT, ha="center", va="center",
           bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="none", alpha=0.8),
           arrowprops=dict(arrowstyle="-|>", color=TEXT, lw=0.7, shrinkA=0, shrinkB=1, mutation_scale=7))


def series(r, key):
    return np.array([q[key] for q in r["rows"]])


def hours(r):
    return series(r, "t_s") / 3600


def wood_kg_h(P):
    return P / (EFFICIENCY * LHV_WOOD) * 3600


def label_section(a):
    """Labels on the south–north slice along the axis (y horizontal, z vertical)."""
    for r, (y0, y1) in ROOMS.items():
        a.text(0.5 * (y0 + y1), 0.55, ROOM_TXT[r], **{k: v for k, v in LBL.items() if k != "arrowprops"})
    a.annotate("hypocaust: heated floor", (13.5, H * 0.5), (13.4, -0.35), annotation_clip=False, **LBL)
    a.annotate("hot water basin", (14.3, H), (13.6, 4.9), **LBL)
    a.annotate("dome", (7.9, 5.3), (10.6, 5.2), **LBL)
    a.annotate("doors", (3.65, 1.0), (3.65, 2.9), **LBL)


def isotherms(a, T, sol, ext, levels):
    Tm = np.ma.masked_where(sol, T).T
    n0, n1 = T.shape
    xs = np.linspace(ext[0], ext[1], n0 + 1)
    zs = np.linspace(ext[2], ext[3], n1 + 1)
    lv = [v for v in levels if Tm.min() < v < Tm.max()]
    if not lv:
        return None
    cs = a.contour(0.5 * (xs[1:] + xs[:-1]), 0.5 * (zs[1:] + zs[:-1]), Tm, levels=lv, colors=TEXT, linewidths=0.6)
    a.clabel(cs, fmt="%d °C", fontsize=6.5, inline=True)
    return cs


def save_anim(fig, update, n, name):
    anim = animation.FuncAnimation(fig, update, frames=n, blit=False)
    path = os.path.join(OUT, f"{name}.mp4")
    anim.save(path, writer=animation.FFMpegWriter(fps=FPS, bitrate=4500))
    for m in SNAP_MIN:
        if m * 60 <= T_END + 1:
            update(int(min(round(m * 60 / FRAME_DT), n - 1)))
            fig.savefig(os.path.join(OUT, f"{name}_{m // 60}h{m % 60:02d}.png"))
    plt.close(fig)
    print("video:", os.path.relpath(path, ROOT), f"({n / FPS:.0f} s)", flush=True)


def section_movie(res, name="baths_section"):
    keys = list(res)
    r0 = res[keys[0]]
    _nx, ny, nz = r0["air"].shape
    ext = (0, ny * H, 0, nz * H)
    fig = plt.figure(figsize=(16, 9), dpi=100)
    gs = fig.add_gridspec(len(keys) + 1, 2, width_ratios=[1.55, 1], height_ratios=[1] * len(keys) + [0.08],
                          hspace=0.28, wspace=0.14, left=0.05, right=0.97, top=0.87, bottom=0.07)
    ims, qs, cs = {}, {}, {}
    J, K = np.meshgrid(np.arange(0, ny, 3), np.arange(0, nz, 3), indexing="ij")
    for j, k in enumerate(keys):
        sol = ~res[k]["air"][int(X_CUT / H)]
        a = fig.add_subplot(gs[j, 0])
        f0 = res[k]["frames"][0]
        ims[k] = a.imshow(np.ma.masked_where(sol, f0["T"]).T, origin="lower", extent=ext, cmap=CM_T, norm=NORM_T,
                          interpolation="nearest")
        ok = ~sol[J, K]
        qs[k] = (a.quiver((J[ok] + 0.5) * H, (K[ok] + 0.5) * H, f0["v"][J, K][ok], f0["w"][J, K][ok], angles="xy",
                          scale_units="xy", scale=0.6 / (3 * H), width=0.0022, color=TEXT, alpha=0.55), ok, sol)
        a.set_aspect("equal")
        a.set_xlim(0, ext[1])
        a.set_ylim(-0.6 if j == 0 else 0, 6.0)
        a.set_title(f"{k} · {res[k]['label']}", loc="left", fontsize=10.5, color=COL[k], fontweight="bold")
        a.axhline(H + Z_HEAD, color=TEXT2, lw=0.5, ls=":")
        if j == 0:
            label_section(a)
        if j < len(keys) - 1:
            a.set_xticklabels([])
        else:
            a.set_xlabel("south  ←  y (m)  →  north")
        a.set_ylabel("z (m)")
        cs[k] = None
        qs[k] = (*qs[k], a)
    cb = fig.colorbar(ims[keys[0]], cax=fig.add_subplot(gs[-1, 0]), orientation="horizontal")
    cb.set_label("air temperature (°C) · lines: isotherms · arrows: flow")
    sub = gs[:, 1].subgridspec(3, 1, hspace=0.5)
    tm = hours(r0)
    lines, cursors = [], []
    for rr, room in enumerate(ROOMS):
        g = fig.add_subplot(sub[rr])
        allv = []
        for k in keys:
            v = series(res[k], f"T_{room}")
            allv.append(v)
            ln, = g.plot(tm[:1], v[:1], color=COL[k], lw=1.7, label=f"{k} {res[k]['label']}")
            lines.append((ln, v))
        allv = np.concatenate(allv)
        g.set_xlim(0, tm[-1])
        g.set_ylim(T_OUT - 1, allv.max() + 2)
        g.set_title(f"{ROOM_TXT[room]}: temperature at {Z_HEAD} m (°C)", loc="left", fontsize=9.5,
                    color=ROOM_COL[room])
        g.grid(color="#eeeeee")
        if rr == 0:
            g.legend(fontsize=7, frameon=False, loc="lower right")
        if rr == 2:
            g.set_xlabel("hours since the furnace is lit")
        cursors.append(g.axvline(0, color=TEXT, lw=1))
    fig.text(0.05, 0.955, f"Arab baths of the Alcázar of Jerez: {CASES['A']['power'] / 1e3:.0f} kW hypocaust "
             f"(≈ {wood_kg_h(CASES['A']['power']):.0f} kg of firewood per hour) · January, {T_OUT:.0f} °C outside",
             fontsize=13.5, color=TEXT)
    fig.text(0.05, 0.925, "Slice along the axis: south (changing room) on the left, north (furnace) on the right · "
             f"beige: walls and vaults · dotted: head ({Z_HEAD} m) · vault heights and skylights assumed",
             fontsize=9, color=TEXT2)
    big = fig.text(0.97, 0.955, "", fontsize=24, family="monospace", ha="right", va="center")
    sub_t = fig.text(0.97, 0.92, "", fontsize=9, ha="right", color=TEXT2)

    def update(i):
        for k in keys:
            f = res[k]["frames"][min(i, len(res[k]["frames"]) - 1)]
            q, ok, sol, a = qs[k]
            ims[k].set_data(np.ma.masked_where(sol, f["T"]).T)
            v, w = f["v"][J, K][ok], f["w"][J, K][ok]
            m = np.hypot(v, w)
            sc = np.where(m > 0.6, 0.6 / np.maximum(m, 1e-9), 1.0)
            q.set_UVC(v * sc, w * sc)
            if cs[k] is not None:
                cs[k].remove()
            cs[k] = isotherms(a, f["T"], sol, ext, ISO)
        for ln, v in lines:
            ln.set_data(tm[:i + 1], v[:i + 1])
        t = float(r0["frames"][i]["t"])
        for c in cursors:
            c.set_xdata([t / 3600, t / 3600])
        big.set_text(clock(t))
        sub_t.set_text(f"{elapsed(t)} since lighting · 1 s of video = {FRAME_DT * FPS / 60:.1f} min")
        return []

    save_anim(fig, update, min(len(r["frames"]) for r in res.values()), name)


def plan_movie(res, name="baths_plan"):
    keys = list(res)
    r0 = res[keys[0]]
    nx, ny, _nz = r0["air"].shape
    kh = int((H + Z_HEAD) / H)
    ext = (0, nx * H, 0, ny * H)
    fig = plt.figure(figsize=(16, 9), dpi=100)
    gs = fig.add_gridspec(2, 2 * len(keys), height_ratios=[1, 0.03], hspace=0.12, wspace=0.08,
                          left=0.03, right=0.98, top=0.86, bottom=0.07)
    ims, cs = {}, {}
    for j, k in enumerate(keys):
        sol = ~res[k]["air"][:, :, kh]
        f0 = res[k]["frames"][0]
        for c, (fld, cm, kw, tt) in enumerate((("T_plan", CM_T, {"norm": NORM_T}, "temperature"),
                                               ("rh_plan", CM_RH, {"vmin": 40, "vmax": 110}, "relative humidity"))):
            a = fig.add_subplot(gs[0, 2 * j + c])
            ims[k, fld] = (a.imshow(np.ma.masked_where(sol, f0[fld]).T, origin="lower", extent=ext, cmap=cm,
                                    interpolation="nearest", **kw), a, sol)
            a.set_title(f"{k} · {tt}", loc="left", fontsize=9.5, color=COL[k], fontweight="bold")
            a.set_aspect("equal")
            a.set_xticks([])
            a.set_yticks([])
            if j == 0 and c == 0:
                for r, (y0, y1) in ROOMS.items():
                    a.text(0.5 * WX, 0.5 * (y0 + y1), ROOM_TXT[r], fontsize=7, ha="center", va="center",
                           bbox=LBL["bbox"])
        cs[k] = None
    fig.colorbar(ims[keys[0], "T_plan"][0], cax=fig.add_subplot(gs[1, 0:3]), orientation="horizontal").set_label(
        "temperature (°C), lines: isotherms")
    fig.colorbar(ims[keys[0], "rh_plan"][0], cax=fig.add_subplot(gs[1, 3:6]), orientation="horizontal").set_label(
        "relative humidity (%), > 100 % = fog (the model does not condense)")
    fig.text(0.03, 0.955, f"Arab baths of the Alcázar of Jerez in plan, {Z_HEAD} m above the floor",
             fontsize=13.5, color=TEXT)
    fig.text(0.03, 0.925, " · ".join(f"{k}: {r['label']}" for k, r in res.items()) +
             " · north up: furnace and hypocaust in the hot room", fontsize=9, color=TEXT2)
    big = fig.text(0.97, 0.955, "", fontsize=24, family="monospace", ha="right", va="center")

    def update(i):
        for k in keys:
            f = res[k]["frames"][min(i, len(res[k]["frames"]) - 1)]
            for fld in ("T_plan", "rh_plan"):
                im, a, sol = ims[k, fld]
                im.set_data(np.ma.masked_where(sol, f[fld]).T)
            if cs[k] is not None:
                cs[k].remove()
            im, a, sol = ims[k, "T_plan"]
            cs[k] = isotherms(a, f["T_plan"], sol, ext, ISO)
        big.set_text(clock(float(r0["frames"][i]["t"])))
        return []

    save_anim(fig, update, min(len(r["frames"]) for r in res.values()), name)


def first_time(r, key, value):
    v = series(r, key)
    return float(hours(r)[np.argmax(v >= value)]) if (v >= value).any() else None


def summary(res):
    def fmt(h):
        return "never" if h is None else f"{int(h)}h{int(round((h % 1) * 60)):02d}"

    out = []
    for k, r in res.items():
        P = CASES[k]["power"]
        o = {"case": k, "description": r["label"], "hypocaust_kW": P / 1e3,
             "wood_kg_h": round(wood_kg_h(P), 1),
             "wood_kg_day_8h": round(wood_kg_h(P) * T_END / 3600, 0)}
        for room in ROOMS:
            v = series(r, f"T_{room}")
            o[f"T_{room}_final"] = round(float(v[-1]), 1)
            o[f"RH_{room}_final"] = round(float(series(r, f"RH_{room}")[-1]), 0)
        o["hot_at_35C"] = fmt(first_time(r, "T_hot", 35))
        o["hot_at_40C"] = fmt(first_time(r, "T_hot", 40))
        o["warm_at_25C"] = fmt(first_time(r, "T_warm", 25))
        o["T_wall_final"] = round(float(series(r, "T_wall")[-1]), 1)
        for q in r["rows"][0]:
            if q.startswith("Q_"):
                o[q + "_m3s"] = round(float(np.mean(series(r, q)[-len(r["rows"]) // 4:])), 3)
        out.append(o)
    keys = sorted({q for o in out for q in o}, key=lambda q: list(out[-1]).index(q) if q in out[-1] else 99)
    with open(os.path.join(OUT, "summary.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(out)
    for o in out:
        print(o)
    # series figure
    fig, axs = plt.subplots(2, 3, figsize=(16, 9), sharex=True)
    for c, room in enumerate(ROOMS):
        for k, r in res.items():
            axs[0, c].plot(hours(r), series(r, f"T_{room}"), color=COL[k], lw=1.6, label=f"{k} {r['label']}")
            axs[1, c].plot(hours(r), series(r, f"RH_{room}"), color=COL[k], lw=1.6)
        axs[0, c].set_title(f"{ROOM_TXT[room]}: T at {Z_HEAD} m (°C)", loc="left", color=ROOM_COL[room])
        axs[1, c].set_title(f"{ROOM_TXT[room]}: relative humidity (%)", loc="left", color=ROOM_COL[room])
        axs[1, c].axhline(100, color="#c0392b", lw=0.8, ls="--")
        axs[1, c].set_xlabel("hours since lighting")
        for a in axs[:, c]:
            a.grid(color="#eeeeee")
    axs[0, 0].legend(fontsize=8, frameon=False)
    fig.suptitle(f"Arab baths of the Alcázar of Jerez · {CASES['A']['power'] / 1e3:.0f} kW hypocaust ≈ "
                 f"{wood_kg_h(CASES['A']['power']):.0f} kg/h of firewood (efficiency {EFFICIENCY:.0%}) · January, "
                 f"{T_OUT:.0f} °C outside", x=0.01, ha="left", fontsize=12)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "baths_series.png"))
    plt.close(fig)


def plan_figure():
    """Plan and section of the assumed geometry, with labels."""
    air, ops, hypo, pool, _rooms, _head, n_sky = geometry(dict(skylights=True, door=True))
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(16, 7), gridspec_kw={"width_ratios": [0.6, 1.4]})
    kh = int((H + Z_HEAD) / H)
    ext = (0, air.shape[0] * H, 0, air.shape[1] * H)
    a1.imshow(np.where(air[:, :, kh], 1.0, np.nan).T, origin="lower", extent=ext, cmap="Greys", vmin=0, vmax=3)
    a1.set_facecolor(WALLC)
    hy = np.argwhere(hypo[:, :, 0])
    a1.scatter((hy[:, 0] + 0.5) * H, (hy[:, 1] + 0.5) * H, s=3, color="#d9480f", label="hypocaust (under the floor)")
    po = np.argwhere(pool[:, :, 0])
    a1.scatter((po[:, 0] + 0.5) * H, (po[:, 1] + 0.5) * H, s=3, color="#1c7ed6", label="hot water basin")
    sk = np.argwhere(ops[-1]["mask"].any(axis=2)) if ops else np.zeros((0, 2))
    a1.scatter((sk[:, 0] + 0.5) * H, (sk[:, 1] + 0.5) * H, marker="*", s=40, color="#f2c94c", ec=TEXT, lw=0.4,
               label=f"skylights ({n_sky})")
    for r, (y0, y1) in ROOMS.items():
        a1.text(0.5 * WX, 0.5 * (y0 + y1) + (1.2 if r == "warm" else 0), ROOM_TXT[r], ha="center",
                fontsize=8, bbox=LBL["bbox"])
    a1.set_title(f"Plan at {Z_HEAD} m (north up)", loc="left")
    a1.legend(fontsize=7, loc="lower center", bbox_to_anchor=(0.5, -0.16), ncol=2, frameon=False)
    a1.set_aspect("equal")
    ic = int(X_CUT / H)
    a2.imshow(np.where(air[ic], 1.0, np.nan).T, origin="lower", extent=(0, air.shape[1] * H, 0, air.shape[2] * H),
              cmap="Greys", vmin=0, vmax=3)
    a2.set_facecolor(WALLC)
    label_section(a2)
    a2.set_ylim(-0.6, 6)
    a2.set_title("South–north section along the axis (heights assumed)", loc="left")
    a2.set_aspect("equal")
    fig.suptitle("Model geometry: plan from ataral.es (18.45 × 9.25 m, three rooms); heights, walls and skylights "
                 "assumed", x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "baths_geometry.png"))
    plt.close(fig)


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
        T_END = float(min(r["frames"][-1]["t"] for r in res.values()))
    else:
        os.makedirs(FIELDS_DIR, exist_ok=True)
        print("output:", os.path.relpath(OUT, ROOT), "· cell", H, "m", flush=True)
        plan_figure()
        if "--geometry" in sys.argv:
            sys.exit()
        with ctx.Pool(len(CASES)) as pool:
            res = dict(zip(CASES, pool.map(run, list(CASES))))
        save_video_data(res, os.path.join(OUT, "video_data.npz"))
    summary(res)
    _RES = res
    with ctx.Pool(2) as pool:
        pool.map(_movie_job, ["section", "plan"])
    print("done:", os.path.relpath(OUT, ROOT))
