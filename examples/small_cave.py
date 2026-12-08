"""Small idealised cave: section, plan and animations of air and temperature.

Simple, readable geometry (about 23 m) to understand the mechanisms before
moving on to a scanned cave:

    mouth -> vestibule (6 m wide) -> narrow, low passage -> tall chamber
    (variant: a natural chimney in the chamber roof)

Scenarios (all with rock at 12 °C):
  hearth_vestibule   5 kW hearth in the vestibule, 5 °C outside
  hearth_chamber     the same hearth in the inner chamber
  winter             no fire, -5 °C outside: cold air flows in along the floor
  chimney            the same, but the chamber has a chimney open to the outside

Runs with plain Python (numpy + matplotlib + ffmpeg), no Blender:

    python3 examples/small_cave.py               # all
    python3 examples/small_cave.py winter        # one
"""
import csv
import os
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import matplotlib

from flowlab.core.solver import RHO, GridSolver

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import animation
from matplotlib.colors import TwoSlopeNorm

# every run gets its own folder: earlier results are never overwritten
OUT = os.path.join(ROOT, "examples", "output", "small_cave", time.strftime("%Y%m%d-%H%M%S"))
os.makedirs(OUT, exist_ok=True)

# ------------------------------------------------------------- parameters
H = 0.25                      # m, cell size
L, W, HZ = 24.0, 10.0, 7.0    # domain (m)
Y0 = W / 2                    # cave axis
T_ROCK = 12.0                 # °C, rock and initial air (annual mean)
HTC = 3.0                     # W/m²K, air-rock exchange
FIRE_W = 5000.0               # reference W for the emissions
O2_RATE = FIRE_W / 13.1e6     # kg/s (Thornton's rule)
CO2_RATE = 1.375 * O2_RATE
SOOT_RATE = FIRE_W / 17.5e6 * 0.015
FRAME_DT = 10.0               # simulated s between frames
FPS = 12                      # 1 s of video = 2 real minutes
T_END = 2 * 3600.0            # 2 hours
ROCK_PROPS = {"k": 2.0, "rho_c": 2.2e6, "depth": 2.0, "nodes": 12}   # limestone
RADIANT = 0.30                # fraction of the fire power radiated to the rock
LOG_EVERY = 20 * 60           # a log goes on every 20 min
Z_PLAN = 1.5                  # m above the vestibule floor (face height)


def fire_power(t):
    """Hearth power (W): each log grows as t² (3 min), burns 6 min at 6 kW
    and decays exponentially (τ 6 min); embers remain in between."""
    p = 0.0
    for t0 in np.arange(0.0, T_END, LOG_EVERY):
        tau = t - t0
        if tau < 0:
            continue
        if tau < 180:
            p += 6000.0 * (tau / 180) ** 2
        elif tau < 540:
            p += 6000.0
        else:
            p += 6000.0 * np.exp(-(tau - 540) / 360)
    embers = 700.0 * min(t / 600.0, 1.0)
    return p + embers


# profile along the axis: x, floor, ceiling, half width
_PX = [0.0, 0.5, 4.0, 7.0, 8.5, 9.5, 12.5, 13.5, 15.5, 19.0, 21.5, 23.0]
_FLOOR = [0.6, 0.6, 0.6, 0.6, 0.6, 0.65, 0.65, 0.5, 0.3, 0.3, 0.3, 0.3]
_CEIL = [3.2, 3.2, 3.7, 3.8, 3.2, 2.5, 2.5, 3.4, 5.4, 5.6, 5.2, 3.0]
_HALF = [2.6, 2.8, 3.2, 3.0, 2.0, 1.2, 1.2, 2.2, 3.8, 4.0, 3.2, 0.8]
CHIMNEY_X, CHIMNEY_R = 18.5, 0.45


def build_geometry(chimney=False):
    nx, ny, nz = int(L / H), int(W / H), int(HZ / H)
    x = (np.arange(nx) + 0.5) * H
    y = (np.arange(ny) + 0.5) * H
    z = (np.arange(nz) + 0.5) * H
    X, Y, Z = np.meshgrid(x, y, z, indexing="ij")
    zf = np.interp(X, _PX, _FLOOR)
    zc = np.interp(X, _PX, _CEIL)
    hw = np.interp(X, _PX, _HALF)
    # gentle irregularity of the rock (deterministic)
    rough = 0.10 * np.sin(1.7 * X) * np.cos(2.3 * Z) + 0.08 * np.sin(0.9 * X + 1.3)
    hw = hw * (1 + rough)
    # vault: half ellipse over a flat sediment floor
    air = (Z > zf) & (((Y - Y0) / hw) ** 2 + ((Z - zf) / (zc - zf)) ** 2 <= 1.0) & (X < _PX[-1])
    mouth = air & (X < 0.5)
    openings = [mouth]
    if chimney:
        shaft = ((X - CHIMNEY_X) ** 2 + (Y - Y0) ** 2 <= CHIMNEY_R ** 2) & (Z > 4.0)
        air |= shaft
        top = shaft & (Z > HZ - 0.5)
        openings.append(top)
    return air, openings


def cell(x, y, z):
    return int(x / H), int(y / H), int(z / H)


def hearth_mask(x_c, air):
    """2x2 cells on the floor at x_c (on the cave axis)."""
    i, j, _ = cell(x_c, Y0, 0)
    k = int(np.argmax(air[i, j]))  # first air cell = floor
    m = np.zeros(air.shape, bool)
    m[i:i + 2, j - 1:j + 1, k] = True
    return m & air


# ------------------------------------------------------- useful quantities
def co2_ppm(c):
    return c / RHO * (28.97 / 44.01) * 1e6 + 420.0


def visibility(c):
    return np.minimum(3.0 / np.maximum(8700.0 * c, 1e-9), 30.0)


def flow_in(s, mask):
    """Flow rate coming in (m³/s) through the opening `mask` (air/opening faces)."""
    op = np.asarray(mask).ravel()[s.fc]
    tot = 0.0
    for ax, F in enumerate(s.ax_faces):
        inner = F["kind"] == 0
        l, r, u = F["l"][inner], F["r"][inner], s.fv[ax][inner]
        a = s.uk[l] & op[r]
        b = s.uk[r] & op[l]
        tot += float(np.maximum(-u[a], 0).sum() + np.maximum(u[b], 0).sum())
    return tot * s.h * s.h


# ---------------------------------------------------------------- scenarios
SCENARIOS = {
    "hearth_vestibule": dict(title="Hearth in the vestibule (a log every 20 min) · 5 °C outside",
                             t_out=5.0, fire_x=4.0, chimney=False, t_end=T_END),
    "hearth_chamber": dict(title="Hearth in the inner chamber (a log every 20 min) · 5 °C outside",
                           t_out=5.0, fire_x=18.0, chimney=False, t_end=T_END),
    "winter": dict(title="Winter night · −5 °C outside, no fire",
                   t_out=-5.0, fire_x=None, chimney=False, t_end=T_END),
    "chimney": dict(title="Winter night with a chimney in the chamber · −5 °C outside",
                    t_out=-5.0, fire_x=None, chimney=True, t_end=T_END),
}


def run(name, cfg):
    air, openings = build_geometry(cfg["chimney"])
    fire = hearth_mask(cfg["fire_x"], air) if cfg["fire_x"] is not None else None
    heaters, scalars = [], None
    if fire is not None:
        heaters = [{"mask": fire, "mode": "POWER", "value": FIRE_W, "schedule": fire_power,
                    "radiant_fraction": RADIANT, "emissions": {"co2": CO2_RATE, "soot": SOOT_RATE}}]
        scalars = {"co2": {"background": 0.0}, "soot": {"background": 0.0}}
    t_out = cfg["t_out"]
    s = GridSolver(air.shape, H, ~air, {f: "WALL" for f in ("xmin", "xmax", "ymin", "ymax", "zmin", "zmax")},
                   thermal=True, t_amb=t_out, t_init=T_ROCK, mixing=0.0005, cfl=2.0,
                   heaters=heaters, openings=[{"mask": m, "T": t_out} for m in openings],
                   wall_temp=T_ROCK, wall_htc=HTC, scalars=scalars, advection="BFECC",
                   turbulence="smagorinsky", rock=ROCK_PROPS)
    rc, _ = s.rock_surface
    jc = int(Y0 / H)
    kp = int((_FLOOR[2] + Z_PLAN) / H)
    probes = {"vestibule": cell(4.0, Y0 + 1.0, _FLOOR[2] + 1.5),
              "passage": cell(11.0, Y0, _FLOOR[6] + 1.2),
              "chamber": cell(18.0, Y0 + 1.5, _FLOOR[9] + 1.5)}
    frames, rows = [], []
    t0, next_frame = time.time(), 0.0
    print(f"\n== {name}: {cfg['title']}  ({int(air.sum())} air cells, {air.sum() * H**3:.0f} m³)")
    while True:
        if s.time >= next_frame:
            snap = s.snapshot()
            U, T = snap["U"], snap["T"]
            Ts = np.full(air.shape, np.nan, np.float32)
            Ts.ravel()[s.fc[rc]] = s.rock["T"][:, 0]
            fr = {"t": s.time, "sec_Ts": Ts[:, jc, :].copy(), "pl_Ts": Ts[:, :, kp].copy(),
                  "sec_T": T[:, jc, :].copy(), "sec_u": U[:, jc, :, 0].copy(), "sec_w": U[:, jc, :, 2].copy(),
                  "pl_T": T[:, :, kp].copy(), "pl_u": U[:, :, kp, 0].copy(), "pl_v": U[:, :, kp, 1].copy()}
            if fire is not None:
                fr["sec_vis"] = visibility(snap["soot"][:, jc, :])
            frames.append(fr)
            row = {"t_s": round(s.time, 1), "Q_mouth_m3s": round(flow_in(s, openings[0]), 4)}
            if fire is not None:
                row["HRR_kW"] = round(fire_power(s.time) / 1000, 3)
            row["T_rock_mean"] = round(float(s.rock["T"][:, 0].mean()), 3)
            row["T_rock_max"] = round(float(s.rock["T"][:, 0].max()), 3)
            if len(openings) > 1:
                row["Q_chimney_m3s"] = round(flow_in(s, openings[1]), 4)
            Tin = T[air & ~openings[0]]
            row["T_mean"] = round(float(Tin.mean()), 3)
            for pn, ijk in probes.items():
                row[f"T_{pn}"] = round(float(T[ijk]), 3)
                if fire is not None:
                    row[f"CO2ppm_{pn}"] = round(float(co2_ppm(snap["co2"][ijk])), 1)
                    row[f"vis_m_{pn}"] = round(float(visibility(snap["soot"][ijk])), 2)
            rows.append(row)
            next_frame += FRAME_DT
        if s.time >= cfg["t_end"]:
            break
        s.step()
    print(f"   {s.steps} steps, {time.time() - t0:.0f} s of compute · final mouth flow "
          f"{rows[-1]['Q_mouth_m3s']:.3f} m³/s · mean T {rows[-1]['T_mean']:.1f} °C")
    if fire is not None:
        print(f"   CO₂ chamber {rows[-1]['CO2ppm_chamber']:.0f} ppm · vestibule {rows[-1]['CO2ppm_vestibule']:.0f} ppm"
              f" · chamber visibility {rows[-1]['vis_m_chamber']:.1f} m")
    with open(os.path.join(OUT, f"{name}_series.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    return air, fire, openings, frames, rows


# ------------------------------------------------------------------ drawing
ROCK = "#c8c3bb"
TEXT, TEXT2 = "#191919", "#666666"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": TEXT2, "xtick.color": TEXT2,
                     "ytick.color": TEXT2, "axes.labelcolor": TEXT})


def _extent2(nx, n2):
    return (0, nx * H, 0, n2 * H)


ARROW_CAP = 1.2  # m/s: faster arrows are drawn at this length


def _cap(a, b):
    m = np.hypot(a, b)
    f = np.where(m > ARROW_CAP, ARROW_CAP / np.maximum(m, 1e-9), 1.0)
    return a * f, b * f


def _arrows(ax, a, b, solid, step, scale):
    a, b = _cap(a, b)
    nx, n2 = a.shape
    I, J = np.meshgrid(np.arange(0, nx, step), np.arange(0, n2, step), indexing="ij")
    ok = ~solid[I, J]
    X, Y = (I[ok] + 0.5) * H, (J[ok] + 0.5) * H
    return ax.quiver(X, Y, a[I, J][ok], b[I, J][ok], angles="xy", scale_units="xy", scale=scale,
                     width=0.0022, headwidth=3.5, color="#191919", alpha=0.85)


def rock_band(Ts2d, solid2d, width=3):
    """Colour the rock pixels next to the air with the rock surface temperature."""
    val = np.where(solid2d, np.nan, Ts2d)
    band = np.full(val.shape, np.nan)
    known = val
    for _ in range(width):
        acc = np.zeros(val.shape)
        cnt = np.zeros(val.shape)
        for d in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            sh = np.roll(known, d, axis=(0, 1))
            ok = np.isfinite(sh)
            acc[ok] += sh[ok]
            cnt[ok] += 1
        new = solid2d & np.isnan(band) & (cnt > 0)
        band[new] = acc[new] / cnt[new]
        known = band.copy()
    return band


def make_movie(name, cfg, air, fire, openings, frames, rows):
    jc = int(Y0 / H)
    kp = int((_FLOOR[2] + Z_PLAN) / H)
    sec_solid = ~air[:, jc, :]
    pl_solid = ~air[:, :, kp]
    has_fire = fire is not None
    t_out = cfg["t_out"]
    if has_fire:
        cmap, norm = "RdBu_r", TwoSlopeNorm(vcenter=T_ROCK, vmin=t_out, vmax=T_ROCK + 28)
    else:
        cmap, norm = "RdBu_r", TwoSlopeNorm(vcenter=T_ROCK, vmin=t_out, vmax=T_ROCK + (T_ROCK - t_out) * 0.3)
    cm = plt.get_cmap(cmap).copy()
    cm.set_bad(ROCK)
    nx, ny, nz = air.shape
    panels = ["sec_T", "pl_T"] + (["sec_vis"] if has_fire else []) + ["series"]
    heights = {"sec_T": HZ, "pl_T": W, "sec_vis": HZ, "series": 3.2}
    cm_band = plt.get_cmap(cmap).copy()
    cm_band.set_bad((0, 0, 0, 0))
    bands = {}
    fig = plt.figure(figsize=(12, 3.2 + 0.42 * sum(heights[p] for p in panels)), dpi=100)
    gs = fig.add_gridspec(len(panels), 2, height_ratios=[heights[p] for p in panels],
                          width_ratios=[40, 1], hspace=0.35, wspace=0.03,
                          left=0.06, right=0.93, top=0.88, bottom=0.07)
    axes, ims, quivs = {}, {}, {}
    vmax_speed = 0.6  # m/s: reference arrow length
    arrow_scale = vmax_speed / (3 * H)  # 0.6 m/s = 3 cells
    for r, p in enumerate(panels):
        ax = fig.add_subplot(gs[r, 0])
        axes[p] = ax
        f0 = frames[0]
        if p == "series":
            tm = np.array([r["t_s"] for r in rows]) / 60
            if has_fire:
                hrr = np.array([r["HRR_kW"] for r in rows])
                ax.plot(tm, hrr, color="#e6e6e6", lw=1.5)
                series = [ax.plot(tm[:1], hrr[:1], color="#f47230", lw=2, label="hearth power")[0]]
                series_data = [hrr]
                ax.set_ylabel("kW")
                ax.set_title("Hearth power (grey: what is coming)", loc="left", fontsize=10, color=TEXT)
            else:
                ta = np.array([r["T_mean"] for r in rows])
                tr = np.array([r["T_rock_mean"] for r in rows])
                series = [ax.plot(tm[:1], ta[:1], color="#257de0", lw=2, label="air (mean)")[0],
                          ax.plot(tm[:1], tr[:1], color="#8a6d3b", lw=2, label="rock surface (mean)")[0]]
                series_data = [ta, tr]
                ax.set_ylim(min(ta.min(), tr.min()) - 0.5, T_ROCK + 0.5)
                ax.set_ylabel("°C")
                ax.set_title("Mean temperature of the air and the rock", loc="left", fontsize=10, color=TEXT)
                ax.legend(fontsize=8, frameon=False, loc="lower left")
            ax.set_xlim(0, tm[-1])
            ax.grid(color="#eeeeee")
            ax.set_xlabel("time (min)")
            cursor = ax.axvline(0, color=TEXT, lw=1)
            continue
        if p == "sec_vis":
            vm = np.ma.masked_where(sec_solid, f0["sec_vis"])
            vcm = plt.get_cmap("Greys_r").copy()
            vcm.set_bad(ROCK)
            ims[p] = ax.imshow(vm.T, origin="lower", extent=_extent2(nx, nz), cmap=vcm, vmin=0, vmax=30,
                               interpolation="bilinear")
            cb = fig.colorbar(ims[p], cax=fig.add_subplot(gs[r, 1]))
            cb.set_label("visibility (m)")
            ax.set_title("Smoke: visibility on the long section", loc="left", fontsize=10, color=TEXT)
        else:
            data = f0[p]
            solid = sec_solid if p == "sec_T" else pl_solid
            ext = _extent2(nx, nz if p == "sec_T" else ny)
            ims[p] = ax.imshow(np.ma.masked_where(solid, data).T, origin="lower", extent=ext, cmap=cm,
                               norm=norm, interpolation="nearest")
            key = "sec_Ts" if p == "sec_T" else "pl_Ts"
            bands[p] = (ax.imshow(rock_band(f0[key], solid).T, origin="lower", extent=ext, cmap=cm_band,
                                  norm=norm, interpolation="nearest", zorder=2), key, solid)
            if p == "sec_T":
                quivs[p] = _arrows(ax, f0["sec_u"], f0["sec_w"], solid, 2, arrow_scale)
                ax.set_title("Long section along the axis: temperature and flow", loc="left",
                             fontsize=10, color=TEXT)
                ax.axhline(_FLOOR[2] + Z_PLAN + 0.5 * H, color=TEXT2, lw=0.8, ls=":")
                ax.text(0.3, _FLOOR[2] + Z_PLAN + 0.25, "plan", fontsize=8, color=TEXT2)
            else:
                quivs[p] = _arrows(ax, f0["pl_u"], f0["pl_v"], solid, 2, arrow_scale)
                ax.set_title(f"Plan {Z_PLAN:.1f} m above the vestibule floor: temperature and flow",
                             loc="left", fontsize=10, color=TEXT)
            cb = fig.colorbar(ims[p], cax=fig.add_subplot(gs[r, 1]))
            cb.set_label("T (°C)")
        ax.set_aspect("equal")
        ax.set_xlim(0, L - 0.5)
        ax.set_ylabel("z (m)" if p != "pl_T" else "y (m)")
        if p == "pl_T":
            ax.set_ylim(Y0 - 4.6, Y0 + 4.6)
        else:
            ax.set_ylim(0, HZ)
        if fire is not None and p != "pl_T":
            ax.plot(cfg["fire_x"] + H, _FLOOR[2] if cfg["fire_x"] < 8 else _FLOOR[9], "^", ms=9,
                    color="#f47230", mec=TEXT, zorder=5)
        if fire is not None and p == "pl_T":
            ax.plot(cfg["fire_x"] + H, Y0, "^", ms=9, color="#f47230", mec=TEXT, zorder=5)
    axes[panels[-2]].set_xlabel("distance from the mouth (m)")
    # zone labels on the first section
    a0 = axes["sec_T"]
    for x, lab in ((0.3, "mouth"), (3.0, "vestibule"), (10.0, "passage"), (17.5, "chamber")):
        a0.text(x, HZ - 0.6, lab, fontsize=8.5, color=TEXT2)
    a0.quiverkey(quivs["sec_T"], 0.95, 0.9, vmax_speed, f"{vmax_speed} m/s", labelpos="W",
                 coordinates="axes", fontproperties={"size": 8})
    fig.text(0.06, 0.955, cfg["title"], fontsize=13, color=TEXT)
    clock = fig.text(0.06, 0.915, "", fontsize=10, color=TEXT2)
    # big clock + progress bar (top right)
    t_total = frames[-1]["t"]
    big = fig.text(0.93, 0.945, "", fontsize=26, family="monospace", ha="right", va="center", color=TEXT)
    fig.text(0.93, 0.912, f"simulated h:min:s · 1 s of video = {FRAME_DT * FPS / 60:.0f} real minutes",
             fontsize=8, ha="right", color=TEXT2)
    bar_ax = fig.add_axes([0.70, 0.895, 0.23, 0.008])
    bar_ax.set_xlim(0, t_total)
    bar_ax.set_ylim(0, 1)
    bar_ax.axis("off")
    bar_ax.add_patch(plt.Rectangle((0, 0), t_total, 1, color="#e6e6e6"))
    bar = plt.Rectangle((0, 0), 0, 1, color="#257de0")
    bar_ax.add_patch(bar)
    fig.text(0.06, 0.012, "Idealised cave · FlowLab: Boussinesq, 0.25 m grid, BFECC advection, "
             "Smagorinsky · limestone with 1D conduction (12 °C at 2 m), h = 3 W/m²K · "
             "rock edge coloured with its surface temperature", fontsize=7.5, color=TEXT2)

    def update(i):
        f = frames[i]
        r = rows[i]
        for p in panels:
            if p == "series":
                continue
            if p in bands:
                im_b, key, solid_b = bands[p]
                im_b.set_data(rock_band(f[key], solid_b).T)
            if p == "sec_vis":
                ims[p].set_data(np.ma.masked_where(sec_solid, f["sec_vis"]).T)
            elif p == "sec_T":
                ims[p].set_data(np.ma.masked_where(sec_solid, f["sec_T"]).T)
                _set_q(quivs[p], f["sec_u"], f["sec_w"], sec_solid)
            else:
                ims[p].set_data(np.ma.masked_where(pl_solid, f["pl_T"]).T)
                _set_q(quivs[p], f["pl_u"], f["pl_v"], pl_solid)
        txt = f"in through the mouth {r['Q_mouth_m3s']:.2f} m³/s"
        if "Q_chimney_m3s" in r:
            txt += f" · through the chimney {r['Q_chimney_m3s']:.2f} m³/s"
        if has_fire:
            txt += f" · CO₂ in the chamber {r['CO2ppm_chamber']:.0f} ppm · hearth {r['HRR_kW']:.1f} kW"
        clock.set_text(txt + f" · rock max {r['T_rock_max']:.1f} °C")
        tt = int(f["t"])
        big.set_text(f"{tt // 3600}:{tt % 3600 // 60:02d}:{tt % 60:02d}")
        bar.set_width(f["t"])
        cursor.set_xdata([f["t"] / 60] * 2)
        for ln, data in zip(series, series_data):
            ln.set_data(tm[:i + 1], data[:i + 1])
        return []

    def _set_q(q, a, b, solid):
        nx_, n2 = a.shape
        I, J = np.meshgrid(np.arange(0, nx_, 2), np.arange(0, n2, 2), indexing="ij")
        ok = ~solid[I, J]
        a, b = _cap(a, b)
        q.set_UVC(a[I, J][ok], b[I, J][ok])

    anim = animation.FuncAnimation(fig, update, frames=len(frames), blit=False)
    path = os.path.join(OUT, f"{name}.mp4")
    anim.save(path, writer=animation.FFMpegWriter(fps=FPS, bitrate=2400))
    # stills: 15 min, halfway and the end
    for i, tag in ((len(frames) // 8, "15min"), (len(frames) // 2, "1h"), (len(frames) - 1, "final")):
        update(i)
        fig.savefig(os.path.join(OUT, f"{name}_{tag}.png"))
    plt.close(fig)
    print("   animation:", os.path.relpath(path, ROOT))


def draw_geometry():
    """Drawing of the cave: plan and section with the zones labelled."""
    air, ops = build_geometry(chimney=True)
    nx, ny, nz = air.shape
    jc = int(Y0 / H)
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(12, 7.6), gridspec_kw={"height_ratios": [HZ, W]})
    sec = air[:, jc, :].astype(float)
    sec[ops[1][:, jc, :]] = 2
    plan = air.any(2).astype(float)
    from matplotlib.colors import ListedColormap
    cm = ListedColormap([ROCK, "#ffffff", "#cce3fd"])
    a1.imshow(sec.T, origin="lower", extent=_extent2(nx, nz), cmap=cm, vmin=0, vmax=2)
    a2.imshow(plan.T, origin="lower", extent=_extent2(nx, ny), cmap=cm, vmin=0, vmax=2)
    for a in (a1, a2):
        a.set_aspect("equal")
        a.set_xlim(0, L - 0.5)
    a2.set_ylim(Y0 - 4.6, Y0 + 4.6)
    a1.set_title("Long section along the axis", loc="left", fontsize=10)
    a2.set_title("Plan (projection of the cave)", loc="left", fontsize=10)
    for x, lab in ((0.3, "mouth"), (3.0, "vestibule"), (10.0, "passage"), (16.5, "chamber")):
        a1.text(x, 6.2, lab, fontsize=9, color=TEXT)
    a1.text(CHIMNEY_X + 0.6, 6.0, "chimney (variant)", fontsize=8.5, color="#1b64be")
    for xf, zf in ((4.0, _FLOOR[2]), (18.0, _FLOOR[9])):
        a1.plot(xf + H, zf, "^", ms=9, color="#f47230", mec=TEXT)
    a2.plot([4.0 + H, 18.0 + H], [Y0, Y0], "^", ms=9, color="#f47230", mec=TEXT, ls="none",
            label="hearth positions")
    a2.add_patch(plt.Circle((CHIMNEY_X, Y0), CHIMNEY_R, color="#1b64be", fill=False, lw=1.5))
    a2.legend(loc="lower right", fontsize=8, frameon=False)
    a2.set_xlabel("distance from the mouth (m)")
    a1.set_ylabel("z (m)")
    a2.set_ylabel("y (m)")
    fig.suptitle(f"Idealised cave: {air.sum() * H**3:.0f} m³ of air, 23 m long", x=0.06,
                 ha="left", fontsize=13)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "geometry.png"))
    plt.close(fig)
    print("geometry:", os.path.relpath(os.path.join(OUT, "geometry.png"), ROOT))


if __name__ == "__main__":
    wanted = sys.argv[1:] or list(SCENARIOS)
    draw_geometry()
    for nm in wanted:
        cfg = SCENARIOS[nm]
        res = run(nm, cfg)
        make_movie(nm, cfg, *res)
