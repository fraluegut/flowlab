"""Roof -> gutter -> downpipe -> cistern: animated technical section of a storm.

Model (flowlab.core.rainwater):
  * single-pitch tiled roof: kinematic wave with Manning (n = 0.015),
    0.5 mm initial loss (wetting the tiles)
  * 150 mm half-round gutter with a 63 mm outlet (orifice, Cd 0.6);
    whatever does not fit spills over the edge
  * buried 2 x 3 m cistern, overflow 2.40 m above the floor
Mediterranean storm of 54 mm in 75 min with a 150 mm/h peak.

The drawing is a section to scale; water is drawn on top in translucent blue.
The sheet of water on the roof (under 1 mm) is exaggerated x150.

    python3 examples/roof_cistern.py
Output in examples/output/roof_cistern/<timestamp>/ (video, key frames, CSV).
"""
import csv
import math
import os
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import matplotlib

from flowlab.core.rainwater import Cistern, Gutter, RoofPlane, hyetograph, simulate

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import animation
from matplotlib.collections import LineCollection
from matplotlib.patches import Arc, Polygon, Rectangle

OUT = os.path.join(ROOT, "examples", "output", "roof_cistern", time.strftime("%Y%m%d-%H%M%S"))
os.makedirs(OUT, exist_ok=True)

# ------------------------------------------------------------- parameters
SLOPE = 25.0                 # ° roof pitch
ROOF_L, ROOF_B = 6.0, 12.0   # m: length along the slope, width (along the gutter)
EAVE_X, EAVE_Z = 0.30, 3.40  # eave
GUT_R = 0.075                # m gutter radius
DP_D = 0.063                 # m downpipe diameter
CIS_X0, CIS_X1 = 1.60, 3.60  # cistern (inner wall faces), 2 m span
CIS_LEN = 3.0                # m, length across the section
CIS_FLOOR = -3.40
CIS_HMAX = 2.40              # overflow above the floor
LEVEL0 = 0.50                # m of water at the start
WALL = 0.40
SPRING = -0.60               # springing line of the vault
EXAG = 150.0                 # exaggeration of the roof water sheet
FRAME_DT, FPS = 10.0, 12     # 1 s of video = 2 real minutes
T_END = 90 * 60

STORM = [(0, 5), (15, 25), (25, 60), (30, 150), (35, 150), (40, 60), (55, 20), (70, 5), (75, 0)]

WATER = "#257de0"
LINE, TEXT, TEXT2 = "#191919", "#191919", "#666666"
SERIES = {"roof": "#257de0", "downpipe": "#00b894", "overflow": "#f47230"}
plt.rcParams.update({"font.size": 9.5, "axes.edgecolor": TEXT2, "xtick.color": TEXT2,
                     "ytick.color": TEXT2, "hatch.linewidth": 0.6, "hatch.color": "#8a8a8a"})

# derived geometry
c, s = math.cos(math.radians(SLOPE)), math.sin(math.radians(SLOPE))
RIDGE_X, RIDGE_Z = EAVE_X - ROOF_L * c, EAVE_Z + ROOF_L * s
GUT_X, GUT_Z = EAVE_X + 0.04, EAVE_Z - 0.03   # gutter centre (top edge)
DP_X = GUT_X                                  # downpipe axis
PIPE_Z0, PIPE_Z1 = -0.45, -0.75              # buried pipe: start and entry into the cistern
VAULT_R = (CIS_X1 - CIS_X0) / 2
VAULT_CX = (CIS_X0 + CIS_X1) / 2
OVERFLOW_Z = CIS_FLOOR + CIS_HMAX


def run_model():
    rain = hyetograph(STORM)
    roof = RoofPlane(ROOF_L, ROOF_B, SLOPE, n=0.015, loss_mm=0.5, cells=60)
    gut = Gutter(ROOF_B, radius=GUT_R, outlet_d=DP_D, cd=0.6)
    cis = Cistern(area=(CIS_X1 - CIS_X0) * CIS_LEN, h_max=CIS_HMAX, level0=LEVEL0)
    recs = simulate(rain, roof, gut, cis, dt=1.0, t_end=T_END, every=FRAME_DT)
    cap = gut.outflow(GUT_R)
    print(f"Storm {rain.depth_mm:.0f} mm · roof {roof.plan_area:.0f} m² in plan · "
          f"outlet capacity {cap * 1000:.2f} L/s")
    r = recs[-1]
    print(f"Rain on the roof {r['rain']:.2f} m³ · into the cistern {r['into_cistern']:.2f} m³ · "
          f"gutter overflow {r['overflow_gutter']:.2f} m³ · balance error {r['balance_error']:.1e} m³")
    print(f"Cistern level {LEVEL0:.2f} -> {r['level']:.2f} m")
    keys = ["t", "rain_mmh", "q_roof", "q_downpipe", "q_overflow", "gutter_depth", "level", "rain",
            "into_cistern", "overflow_gutter", "balance_error"]
    with open(os.path.join(OUT, "cistern_series.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(keys)
        for q in recs:
            w.writerow([round(float(q[k]), 6) for k in keys])
    return recs, cap, rain


# ------------------------------------------------------------- static drawing
def roof_point(u):
    """Point on the roof surface at distance u from the ridge (along the slope)."""
    return RIDGE_X + u * c, RIDGE_Z - u * s


def draw_static(ax, labels=True):
    kw = dict(fc="white", ec=LINE, lw=1.1)
    hatch_wall = dict(fc="#efefef", ec=LINE, lw=1.1, hatch="////")
    # ground with earth hatching
    ax.add_patch(Rectangle((-6.4, -4.2), 12.0, 4.2, fc="#f6f1e8", ec="none", hatch="..", zorder=0))
    ax.plot([-6.4, 5.6], [0, 0], color=LINE, lw=1.6, zorder=3)
    # house: walls, floor slab, roof
    back_x = RIDGE_X - 0.45
    ax.add_patch(Rectangle((back_x, 0), 0.45, RIDGE_Z + 0.25, zorder=2, **hatch_wall))
    ax.add_patch(Rectangle((-0.45, 0), 0.45, EAVE_Z + 0.08, zorder=2, **hatch_wall))
    ax.add_patch(Rectangle((back_x + 0.45, 0), -0.45 - back_x - 0.45, 0.001, fc="none", ec=LINE))
    ax.add_patch(Rectangle((back_x + 0.45, -0.25), -0.45 - back_x - 0.45, 0.25, zorder=2, **hatch_wall))
    # roof: decking + tiles (polygon under the water line)
    top = np.array([roof_point(0), roof_point(ROOF_L)])
    nrm = np.array([s, c])  # upward normal
    under = top - 0.22 * nrm
    ax.add_patch(Polygon(np.vstack([top, under[::-1]]), closed=True, fc="#d9cbb8", ec=LINE, lw=1.1,
                         hatch="\\\\\\", zorder=4))
    # tiles (section lines)
    for u in np.arange(0.15, ROOF_L, 0.30):
        p = np.array(roof_point(u))
        ax.plot([p[0], p[0] - 0.08 * nrm[0]], [p[1], p[1] - 0.08 * nrm[1]], color=LINE, lw=0.5, zorder=5)
    # gutter (half circle)
    ax.add_patch(Arc((GUT_X, GUT_Z), 2 * GUT_R, 2 * GUT_R, theta1=180, theta2=360, color=LINE, lw=1.3,
                     zorder=6))
    # downpipe (two lines) along the wall down to the bend
    for dx in (-DP_D / 2, DP_D / 2):
        ax.plot([DP_X + dx, DP_X + dx], [GUT_Z - GUT_R, PIPE_Z0], color=LINE, lw=0.9, zorder=6)
    # buried pipe to the cistern (trench)
    ax.plot([DP_X - DP_D / 2, CIS_X0 - WALL], [PIPE_Z0 - DP_D / 2, PIPE_Z1 - DP_D / 2], color=LINE, lw=0.9)
    ax.plot([DP_X + DP_D / 2, CIS_X0 - WALL], [PIPE_Z0 + DP_D / 2, PIPE_Z1 + DP_D / 2], color=LINE, lw=0.9)
    ax.plot([CIS_X0 - WALL, CIS_X0], [PIPE_Z1 - DP_D / 2] * 2, color=LINE, lw=0.9, zorder=6)
    ax.plot([CIS_X0 - WALL, CIS_X0], [PIPE_Z1 + DP_D / 2] * 2, color=LINE, lw=0.9, zorder=6)
    # cistern: walls, floor and barrel vault with a well head
    outer = [(CIS_X0 - WALL, CIS_FLOOR - 0.3), (CIS_X1 + WALL, CIS_FLOOR - 0.3), (CIS_X1 + WALL, SPRING)]
    th = np.linspace(0, math.pi, 60)
    outer += list(zip(VAULT_CX + (VAULT_R + WALL) * np.cos(th), SPRING + (VAULT_R + WALL) * np.sin(th)))
    outer += [(CIS_X0 - WALL, SPRING)]
    ax.add_patch(Polygon(outer, closed=True, zorder=2, **hatch_wall))
    inner = [(CIS_X0, CIS_FLOOR), (CIS_X1, CIS_FLOOR), (CIS_X1, SPRING)]
    inner += list(zip(VAULT_CX + VAULT_R * np.cos(th), SPRING + VAULT_R * np.sin(th)))
    inner += [(CIS_X0, SPRING)]
    ax.add_patch(Polygon(inner, closed=True, zorder=2, **kw))
    # well head (draw shaft) over the crown
    neck_w = 0.5
    crown = SPRING + VAULT_R
    ax.add_patch(Rectangle((VAULT_CX - neck_w / 2 - 0.2, crown), 0.2, 1.0, zorder=3, **hatch_wall))
    ax.add_patch(Rectangle((VAULT_CX + neck_w / 2, crown), 0.2, 1.0, zorder=3, **hatch_wall))
    ax.add_patch(Rectangle((VAULT_CX - neck_w / 2, crown - 0.01), neck_w, WALL + 1.0, fc="white", ec="none",
                           zorder=3))
    ax.plot([VAULT_CX - neck_w / 2] * 2, [crown, crown + 1.0], color=LINE, lw=1.1, zorder=3)
    ax.plot([VAULT_CX + neck_w / 2] * 2, [crown, crown + 1.0], color=LINE, lw=1.1, zorder=3)
    # overflow pipe
    ax.plot([CIS_X1, CIS_X1 + WALL + 1.3], [OVERFLOW_Z + DP_D / 2] * 2, color=LINE, lw=0.9, zorder=6)
    ax.plot([CIS_X1, CIS_X1 + WALL + 1.3], [OVERFLOW_Z - DP_D / 2] * 2, color=LINE, lw=0.9, zorder=6)
    ax.add_patch(Rectangle((CIS_X1, OVERFLOW_Z - DP_D / 2), WALL + 1.3, DP_D, fc="white", ec="none", zorder=5))
    if not labels:
        return
    # dimensions
    dim(ax, (CIS_X0, CIS_FLOOR - 0.65), (CIS_X1, CIS_FLOOR - 0.65), f"{CIS_X1 - CIS_X0:.2f}")
    dim(ax, (CIS_X1 + WALL + 0.35, CIS_FLOOR), (CIS_X1 + WALL + 0.35, OVERFLOW_Z), f"{CIS_HMAX:.2f}",
        vertical=True)
    dim(ax, (-1.05, 0), (-1.05, EAVE_Z), f"{EAVE_Z:.2f}", vertical=True)
    ax.add_patch(Arc(roof_point(ROOF_L), 1.6, 1.6, theta1=180 - SLOPE, theta2=180, color=TEXT2, lw=0.8))
    ax.plot([EAVE_X - 0.9, EAVE_X], [EAVE_Z] * 2, color=TEXT2, lw=0.6, ls="--")
    ax.text(EAVE_X - 1.05, EAVE_Z + 0.12, f"{SLOPE:.0f}°", fontsize=8.5, color=TEXT2, ha="right")
    # labels
    lab = dict(fontsize=8.5, color=TEXT)
    ax.text(RIDGE_X + 1.2, RIDGE_Z - 0.1, "SINGLE-PITCH TILED ROOF\n6.0 m along the slope", **lab)
    ax.text(DP_X + 0.12, 1.6, "DOWNPIPE Ø63", rotation=90, **lab)
    ax.text(CIS_X1 + WALL + 0.1, OVERFLOW_Z + 0.12, "OVERFLOW", **lab)
    ax.text(VAULT_CX, CIS_FLOOR - 1.05, "CISTERN · barrel vault\n2.00 × 3.00 m in plan",
            ha="center", va="top", **lab)
    ax.text(VAULT_CX + 0.45, crown + 0.75, "WELL HEAD", **lab)
    ax.text(-3.0, 0.9, "HOUSE", ha="center", fontsize=10, color=TEXT2)
    ax.text(4.2, 0.12, "YARD", ha="center", fontsize=10, color=TEXT2)
    ax.text(-6.3, -0.25, "±0.00", fontsize=8, color=TEXT2, va="top")


def dim(ax, p0, p1, text, vertical=False):
    ax.annotate("", p0, p1, arrowprops=dict(arrowstyle="<|-|>", color=TEXT2, lw=0.7, shrinkA=0, shrinkB=0,
                                            mutation_scale=7), zorder=7)
    mx, my = (p0[0] + p1[0]) / 2, (p0[1] + p1[1]) / 2
    if vertical:
        ax.text(mx + 0.08, my, text, rotation=90, va="center", fontsize=8, color=TEXT2,
                bbox=dict(fc="white", ec="none", pad=0.5), zorder=8)
    else:
        ax.text(mx, my + 0.06, text, ha="center", fontsize=8, color=TEXT2,
                bbox=dict(fc="white", ec="none", pad=0.5), zorder=8)


# --------------------------------------------------------- water layers
class WaterLayers:
    def __init__(self, ax, inset, cap):
        self.ax, self.inset, self.cap = ax, inset, cap
        a = dict(fc=WATER, ec="none", alpha=0.55)
        self.sheet = ax.add_patch(Polygon(np.zeros((3, 2)), closed=True, zorder=5.5, **a))
        self.gut = ax.add_patch(Polygon(np.zeros((3, 2)), closed=True, zorder=5.8, **a))
        self.gut_i = inset.add_patch(Polygon(np.zeros((3, 2)), closed=True, zorder=5.8, **a))
        self.dp = ax.add_patch(Rectangle((DP_X - DP_D / 2, PIPE_Z0), DP_D, GUT_Z - GUT_R - PIPE_Z0,
                                         zorder=5.5, **a))
        self.pipe = ax.add_patch(Polygon([(DP_X, PIPE_Z0 - DP_D / 2), (CIS_X0, PIPE_Z1 - DP_D / 2),
                                          (CIS_X0, PIPE_Z1 + DP_D / 2), (DP_X, PIPE_Z0 + DP_D / 2)],
                                         closed=True, zorder=5.5, **a))
        self.cis = ax.add_patch(Rectangle((CIS_X0, CIS_FLOOR), CIS_X1 - CIS_X0, LEVEL0, zorder=2.5, **a))
        self.surf, = ax.plot([CIS_X0, CIS_X1], [CIS_FLOOR + LEVEL0] * 2, color="#1757ac", lw=1.4, zorder=6)
        self.jet = ax.add_patch(Polygon(np.zeros((3, 2)), closed=True, zorder=5.6, **a))
        self.level_txt = ax.text(CIS_X0 + 0.1, CIS_FLOOR + 0.12, "", fontsize=9, color="#0e3d7e", zorder=8,
                                 fontweight="bold")
        self.rain = LineCollection([], colors="#6aabf1", linewidths=0.8, alpha=0.8, zorder=1.5)
        ax.add_collection(self.rain)
        self.spill = ax.scatter([], [], s=6, c=WATER, alpha=0.8, zorder=6.5)
        self.spill_i = inset.scatter([], [], s=12, c=WATER, alpha=0.8, zorder=6.5)
        self.sheet_i = inset.add_patch(Polygon(np.zeros((3, 2)), closed=True, zorder=5.5, **a))
        self.dp_i = inset.add_patch(Rectangle((DP_X - DP_D / 2, GUT_Z - 0.5), DP_D, 0.5 - GUT_R, zorder=5.5, **a))
        self.rng = np.random.default_rng(1)

    def update(self, r):
        # roof water sheet (exaggerated thickness)
        h = r["roof_h"]
        u = (np.arange(h.size) + 0.5) * (ROOF_L / h.size)
        top = np.array([roof_point(x) for x in u])
        nrm = np.array([s, c])
        up = top + (h * EXAG)[:, None] * nrm
        self.sheet.set_xy(np.vstack([top, up[::-1]]))
        up_i = top + (h * 30.0)[:, None] * nrm  # x30 in the detail
        self.sheet_i.set_xy(np.vstack([top, up_i[::-1]]))
        # gutter: circular segment up to the water depth
        d = min(r["gutter_depth"], GUT_R)
        if d > 1e-4:
            a0 = math.acos((GUT_R - d) / GUT_R)
            th = np.linspace(-math.pi / 2 - a0, -math.pi / 2 + a0, 30)
            pts = np.c_[GUT_X + GUT_R * np.cos(th), GUT_Z + GUT_R * np.sin(th)]
        else:
            pts = np.zeros((3, 2))
        self.gut.set_xy(pts)
        self.gut_i.set_xy(pts)
        # downpipe and pipe: opacity follows the flow
        f = min(r["q_downpipe"] / self.cap, 1.0)
        for p in (self.dp, self.pipe, self.dp_i):
            p.set_alpha(0.12 + 0.6 * f if f > 0.005 else 0.0)
        # cistern
        lvl = r["level"]
        self.cis.set_height(lvl)
        zl = CIS_FLOOR + lvl
        self.surf.set_ydata([zl, zl])
        vol = lvl * (CIS_X1 - CIS_X0) * CIS_LEN
        self.level_txt.set_position((CIS_X0 + 0.1, zl - 0.3))
        self.level_txt.set_text(f"{lvl:.2f} m · {vol:.1f} m³")
        # inflow jet (parabola), width follows the flow
        q = r["q_downpipe"]
        if q > 1e-5:
            v0 = max(q / (math.pi * DP_D ** 2 / 8), 0.3)  # half-full pipe
            tfall = math.sqrt(2 * max(PIPE_Z1 - zl, 0.01) / 9.81)
            tt = np.linspace(0, tfall, 20)
            xs = CIS_X0 + v0 * tt
            zs = PIPE_Z1 - 0.5 * 9.81 * tt ** 2
            w = 0.015 + 0.05 * f
            self.jet.set_xy(np.vstack([np.c_[xs, zs + w], np.c_[xs, zs - w][::-1]]))
        else:
            self.jet.set_xy(np.zeros((3, 2)))
        # rain: streaks, density follows the intensity
        n = int(r["rain_mmh"] * 4)
        x = self.rng.uniform(-6.3, 5.5, n)
        z = self.rng.uniform(0.0, 7.6, n)
        zr = np.interp(x, [RIDGE_X, EAVE_X], [RIDGE_Z, EAVE_Z], left=-9, right=-9)
        ok = (z > zr + 0.05) & ~((x > CIS_X0 - WALL) & (x < CIS_X1 + WALL) & (z < SPRING + VAULT_R + WALL + 1.0)
                                 & (np.abs(x - VAULT_CX) < 0.6))
        x, z = x[ok], z[ok]
        self.rain.set_segments([[(a, b), (a - 0.03, b + 0.22)] for a, b in zip(x, z)])
        # gutter overflow: drops falling over the outer edge
        qo = r["q_overflow"]
        if qo > 0:
            m = int(40 + 4000 * qo)
            tt = self.rng.uniform(0, 1.0, m)
            xs = GUT_X + GUT_R + 0.15 * tt + self.rng.normal(0, 0.01, m)
            zs = GUT_Z - 0.5 * 9.81 * tt ** 2
            keep = zs > 0
            self.spill.set_offsets(np.c_[xs[keep], zs[keep]])
            self.spill_i.set_offsets(np.c_[xs[keep], zs[keep]])
        else:
            self.spill.set_offsets(np.empty((0, 2)))
            self.spill_i.set_offsets(np.empty((0, 2)))


# --------------------------------------------------------------- figure
def make_movie(recs, cap, rain):
    fig = plt.figure(figsize=(16, 9), dpi=100)
    ax = fig.add_axes([0.02, 0.04, 0.60, 0.80])
    ax.set_xlim(-6.4, 5.6)
    ax.set_ylim(-5.0, 6.6)
    ax.set_aspect("equal")
    ax.axis("off")
    draw_static(ax)
    # gutter detail
    ins = fig.add_axes([0.40, 0.57, 0.20, 0.25])
    ins.set_xlim(GUT_X - 0.30, GUT_X + 0.30)
    ins.set_ylim(GUT_Z - 0.34, GUT_Z + 0.20)
    ins.set_aspect("equal")
    ins.set_xticks([])
    ins.set_yticks([])
    for sp in ins.spines.values():
        sp.set_color(TEXT2)
    draw_static(ins, labels=False)
    ins.set_title("Gutter detail (sheet x30)", fontsize=8.5, color=TEXT2)
    ax.add_patch(Rectangle((GUT_X - 0.30, GUT_Z - 0.34), 0.60, 0.54, fill=False, ec=TEXT2, lw=0.8, ls="--",
                           zorder=9))
    water = WaterLayers(ax, ins, cap)
    fig.text(0.02, 0.955, "Section: roof, gutter, downpipe and cistern · 54 mm storm",
             fontsize=14, color=TEXT, va="center")
    fig.text(0.02, 0.915, f"water in translucent blue · roof sheet exaggerated x{EXAG:.0f} · "
             "dimensions in m", fontsize=9, color=TEXT2, va="center")
    # scale bar
    for k in range(4):
        ax.add_patch(Rectangle((-6.2 + k, -4.75), 1, 0.12, fc=LINE if k % 2 == 0 else "white", ec=LINE,
                               lw=0.7))
    ax.text(-6.2, -4.55, "0", fontsize=7.5)
    ax.text(-2.2, -4.55, "4 m", fontsize=7.5)

    # charts on the right
    t = np.array([r["t"] for r in recs]) / 60
    g1 = fig.add_axes([0.68, 0.66, 0.30, 0.18])
    g2 = fig.add_axes([0.68, 0.38, 0.30, 0.22])
    g3 = fig.add_axes([0.68, 0.08, 0.30, 0.22])
    rain_v = np.array([r["rain_mmh"] for r in recs])
    g1.set_ylim(0, rain_v.max() * 1.1)
    fills = [g1.fill_between(t[:1], rain_v[:1], color="#84b9f3", lw=0)]
    g1.set_title("Rain (mm/h)", loc="left", fontsize=10)
    qs = {"roof": [r["q_roof"] * 1e3 for r in recs], "downpipe": [r["q_downpipe"] * 1e3 for r in recs],
          "overflow": [r["q_overflow"] * 1e3 for r in recs]}
    labels = {"roof": "roof into gutter", "downpipe": "down the downpipe", "overflow": "gutter overflow"}
    lines = {}
    for k, v in qs.items():
        lines[k], = g2.plot(t[:1], v[:1], color=SERIES[k], lw=2, label=labels[k])
    g2.set_ylim(0, max(max(v) for v in qs.values()) * 1.15)
    g2.axhline(cap * 1e3, color=TEXT2, lw=0.8, ls="--")
    g2.text(t[-1] * 0.98, cap * 1e3 + 0.05, "outlet capacity", fontsize=7.5, color=TEXT2,
            ha="right", va="bottom")
    g2.set_title("Flow rates (L/s)", loc="left", fontsize=10)
    g2.legend(fontsize=8, frameon=False, loc="upper left")
    lev = np.array([r["level"] for r in recs])
    lvl_line, = g3.plot(t[:1], lev[:1], color=WATER, lw=2)
    g3.axhline(CIS_HMAX, color=TEXT2, lw=0.8, ls="--")
    g3.text(t[0], CIS_HMAX - 0.05, "overflow", fontsize=7.5, color=TEXT2, va="top")
    g3.set_ylim(0, CIS_HMAX + 0.2)
    g3.set_title("Cistern level (m)", loc="left", fontsize=10)
    g3.set_xlabel("time (min)")
    cursors = []
    for g in (g1, g2, g3):
        g.set_xlim(0, t[-1])
        g.grid(color="#e6e6e6", lw=0.8)
        for sp in ("top", "right"):
            g.spines[sp].set_visible(False)
        cursors.append(g.axvline(0, color=LINE, lw=1))
    # clock
    big = fig.text(0.98, 0.955, "", fontsize=26, family="monospace", ha="right", va="center", color=TEXT)
    fig.text(0.98, 0.915, f"h:min:s · 1 s of video = {FRAME_DT * FPS / 60:.0f} real minutes", fontsize=8,
             ha="right", color=TEXT2)
    status = fig.text(0.68, 0.89, "", fontsize=9.5, color=TEXT, va="center")
    fig.text(0.02, 0.012, "Model: kinematic wave (Manning n=0.015) on the roof · gutter as a reservoir "
             "with an orifice outlet (Cd 0.6) · volume balance in the cistern · FlowLab",
             fontsize=7.5, color=TEXT2)

    def update(i):
        r = recs[i]
        water.update(r)
        for cu in cursors:
            cu.set_xdata([r["t"] / 60] * 2)
        fills[0].remove()
        fills[0] = g1.fill_between(t[:i + 1], rain_v[:i + 1], color="#84b9f3", lw=0)
        for k, ln in lines.items():
            ln.set_data(t[:i + 1], qs[k][:i + 1])
        lvl_line.set_data(t[:i + 1], lev[:i + 1])
        tt = int(r["t"])
        big.set_text(f"{tt // 3600}:{tt % 3600 // 60:02d}:{tt % 60:02d}")
        status.set_text(f"rain {r['rain_mmh']:5.0f} mm/h · gutter {r['gutter_depth'] * 1000:4.0f} mm of water"
                        f"{' · OVERFLOWING' if r['q_overflow'] > 0 else ''}\n"
                        f"collected {r['into_cistern']:.2f} m³ · lost to overflow {r['overflow_gutter']:.2f} m³")
        return []

    anim = animation.FuncAnimation(fig, update, frames=len(recs), blit=False)
    path = os.path.join(OUT, "cistern_storm.mp4")
    anim.save(path, writer=animation.FFMpegWriter(fps=FPS, bitrate=3000))
    print("video:", os.path.relpath(path, ROOT), f"({len(recs) / FPS:.0f} s)")
    for minute in (10, 32, 45, 90):
        i = min(int(minute * 60 / FRAME_DT) - 1, len(recs) - 1)
        update(i)
        p = os.path.join(OUT, f"cistern_{minute:02d}min.png")
        fig.savefig(p)
        print("frame:", os.path.relpath(p, ROOT))
    plt.close(fig)


if __name__ == "__main__":
    recs, cap, rain = run_model()
    make_movie(recs, cap, rain)
