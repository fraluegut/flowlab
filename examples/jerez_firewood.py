"""Firewood for Jerez: could the woodland keep up? Yearly supply and demand balance on a map.

Not CFD: a stock-and-flow model on a 1 km grid around Jerez. Each cell has
fractions of vineyard, olive grove, cereal, woodland (holm oak / cork oak /
wild olive) and scrub (mastic, broom...). Every year:

  1. Each town asks for firewood: people × use per person (homes, bread ovens,
     potteries/lime kilns/tile works, other trades) + baths (the jerez_baths.py
     simulation gives ~30 t/year per bath).
  2. It first uses vine and olive prunings from its own area (renewable, back every year).
  3. Then it cuts woodland and scrub starting from the nearest, up to R_MULE km (firewood
     carried by mule). It only cuts mature stands (≥ 50 % of their maximum), leaving
     stools that resprout.
  4. If that is not enough, it "overcuts": young stands, almost clear-felled.
  5. If still short, charcoal from distant woods (R_MULE..R_CHARCOAL km): lighter and
     worth the trip, but each tonne of firewood replaced costs ~2.75 t of woodland.
  6. What is still missing is a deficit (straw, dung, imports by sea, or going cold).
  7. Woodland grows logistically (resprouting from the stool): fastest at half load.

The map is SCHEMATIC (coast, marshes, hills to the east), not historical cartography.
Populations and consumption are orders of magnitude to be checked against sources
(Libro del Repartimiento de Jerez, censuses, woodland ordinances). That is why
everything is worked out for three consumption bands (low / central / high).

Output in examples/output/jerez_firewood/<timestamp>/:
  land_use.png, history.mp4, history.csv, sustainable.png, sustainable.csv,
  regeneration.png, summary.csv

Usage:  python examples/jerez_firewood.py            (everything)
        python examples/jerez_firewood.py --no-video
"""
import csv
import os
import sys
import time

import matplotlib
import numpy as np
from scipy.ndimage import gaussian_filter

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import animation
from matplotlib.colors import ListedColormap
from matplotlib.path import Path

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.environ.get("FIREWOOD_OUT") or os.path.join(ROOT, "examples", "output", "jerez_firewood",
                                                     time.strftime("%Y%m%d-%H%M%S"))

# ------------------------------------------------------------------ map
CELL = 1.0                         # km
X0, X1, Y0, Y1 = -35.0, 55.0, -45.0, 35.0
HA = CELL * CELL * 100.0           # ha per cell

# km from Jerez (x east, y north); 1° lat = 111 km, 1° lon = 89 km at 36.7° N
TOWNS = {                           # name: (x, y, population relative to Jerez)
    "Jerez":          (0.0, 0.0, 1.00),
    "Sanlúcar":       (-19.1, 10.2, 0.30),
    "El Puerto":      (-8.5, -10.2, 0.25),
    "Arcos":          (29.5, 7.1, 0.25),
    "Lebrija":        (5.4, 26.0, 0.15),
    "Medina Sidonia": (18.7, -25.4, 0.20),
}
EL_CUERVO = (8.8, 18.5)
OTHER_LABELS = {"Rota": (-19.8, -7.3), "Cádiz": (-13.6, -17.3), "Chipiona": (-26.7, 5.7)}

SEA = [(-35, 26), (-30, 22), (-19, 13), (-21, 9), (-28, 5), (-24, -3), (-20, -8), (-14, -9),
       (-10, -11), (-7, -13), (-4, -16), (-7, -20), (-12, -18), (-15, -19), (-10, -26),
       (-6, -31), (-4, -45), (-35, -45)]
MARSH = [(-19, 13), (-30, 22), (-35, 26), (-35, 35), (8, 35), (4, 27), (3, 20), (-2, 16),
         (-8, 14), (-14, 12)]
GUADALETE = [(55, 12), (40, 9), (29, 6), (18, 2), (9, -5), (2, -7), (-4, -8), (-9, -10.5)]

# --------------------------------------------------------------- woody land
# K: maximum usable firewood (t/ha); r: logistic growth (1/year)
WOODLAND = dict(K=60.0, r=0.08)    # peak growth rK/4 = 1.2 t/ha/year
SCRUB = dict(K=15.0, r=0.35)       # 1.3 t/ha/year; resprouts in ~6 years
CUT_THR, CUT_RES = 0.50, 0.10      # normal cut: stand ≥ 50 % of K, leaves 10 % (stools)
OVER_THR, OVER_RES = 0.15, 0.03    # overcut: stand ≥ 15 %, leaves 3 %
FLOOR = 0.02                       # never disappears completely: root resprouting
PRUNING = dict(vine=1.5, olive=1.2)   # t/ha/year of vine shoots and olive prunings
FRAC_PRUNING = 0.7                 # share of the prunings that reaches the town (the rest stays in the field)
R_MULE = 25.0                      # km: firewood by mule, there and back in a long day
R_CHARCOAL = 60.0                  # km: charcoal from distant woods
AGRI_PC = 1.2                      # ha of cereal per person (wheat with alternate fallow)
CHARCOAL_WOOD = 2.75               # t of woodland per t of firewood replaced with charcoal

# --------------------------------------------------------------- demand
# t per person and year (central band); "low" and "high" scale everything
PER_CAPITA = {"home (cooking and brazier)": 0.60, "bread ovens": 0.06,
              "potteries, tile works and lime kilns": 0.15, "other trades": 0.05}
BANDS = {"low": 0.65, "central": 1.0, "high": 1.6}
BATH_T = 30.0                      # t/year per bath (jerez_baths.py: ~10 kg/h, 8-12 h, 300 days)
N_BATHS = 2

# population of Jerez (approx., to be checked): repartimiento 1266-69 ... late 16th century
POP_HIST = [(1270, 7000), (1300, 8000), (1400, 12000), (1490, 20000), (1530, 28000),
            (1600, 35000)]
VINE_GROWTH = [(1270, 1.0), (1450, 1.2), (1600, 1.8)]   # Jerez wine is exported
YEAR0, YEAR1 = 1270, 1600


def smoothstep(a, b, x):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


class Land:
    """Grid of land uses and woody stocks."""

    def __init__(self, seed=7):
        xs = np.arange(X0 + CELL / 2, X1, CELL)
        ys = np.arange(Y0 + CELL / 2, Y1, CELL)
        self.X, self.Y = np.meshgrid(xs, ys)
        pts = np.c_[self.X.ravel(), self.Y.ravel()]
        self.sea = Path(SEA).contains_points(pts).reshape(self.X.shape)
        self.marsh = Path(MARSH).contains_points(pts).reshape(self.X.shape) & ~self.sea
        land = ~(self.sea | self.marsh)
        rng = np.random.default_rng(seed)
        n1 = gaussian_filter(rng.standard_normal(self.X.shape), 3.0)
        n2 = gaussian_filter(rng.standard_normal(self.X.shape), 2.0)
        n1 /= n1.std()
        n2 /= n2.std()
        d = np.hypot(self.X, self.Y)
        hills = smoothstep(15, 35, self.X - 0.4 * self.Y)
        f_wood = np.clip(0.04 + 0.22 * smoothstep(8, 25, d) + 0.62 * hills + 0.09 * n1, 0, 0.9)
        f_scrub = np.clip(0.07 + 0.12 * smoothstep(4, 15, d) + 0.06 * n2, 0, 0.3)
        f_scrub = np.minimum(f_scrub, 1 - f_wood)
        agri = 1 - f_wood - f_scrub
        v = 0.04 + 0.33 * np.exp(-d / 6)
        o = 0.04 + 0.22 * np.exp(-d / 10)
        town = np.zeros_like(d, bool)
        for (tx, ty, _) in TOWNS.values():
            town |= np.hypot(self.X - tx, self.Y - ty) < 1.0
        self.f = {"woodland": f_wood, "scrub": f_scrub, "vine0": agri * v, "olive": agri * o}
        self.f["cereal"] = agri * (1 - v - o)
        for k in self.f:
            self.f[k] = np.where(land & ~town, self.f[k], 0.0)
        self.town = town
        self.B = {"woodland": 0.8 * WOODLAND["K"] * np.ones_like(d),
                  "scrub": 0.7 * SCRUB["K"] * np.ones_like(d)}
        self.par = {"woodland": WOODLAND, "scrub": SCRUB}
        self.vine_k = 1.0
        # for each town: cells sorted by distance, and its area (Voronoi) for the prunings
        names = list(TOWNS)
        dist = np.stack([np.hypot(self.X - TOWNS[n][0], self.Y - TOWNS[n][1]) for n in names])
        self.dist = {n: dist[i].ravel() for i, n in enumerate(names)}
        near = dist.argmin(0)
        self.zone = {n: (near == i) & (dist[i] <= R_MULE) for i, n in enumerate(names)}
        self.order = {n: np.argsort(self.dist[n], kind="stable") for n in names}
        self.harvest = np.zeros(d.size)     # t cut this year (for the map)

    # ---- state
    def f_vine(self):
        """Vineyards grow over cereal near the town (up to 15 km)."""
        d = np.hypot(self.X, self.Y)
        extra = (self.vine_k - 1) * self.f["vine0"] * (d < 15)
        return self.f["vine0"] + np.minimum(extra, self.f["cereal"])

    def woody(self):
        """Standing firewood per cell (t per ha of cell)."""
        return self.f["woodland"] * self.B["woodland"] + self.f["scrub"] * self.B["scrub"]

    def stock(self, mask=None):
        w = self.woody() * HA
        return float(w.sum() if mask is None else w[mask].sum())

    def woodland_density(self, mask):
        """Mean firewood of the remaining woodland stands (% of K): how degraded they are."""
        f = self.f["woodland"][mask]
        return float(100 * (f * self.B["woodland"][mask]).sum() / max(f.sum(), 1e-9) / WOODLAND["K"])

    def maturity(self, mask):
        """Standing firewood / what the same woodland and scrub would hold when mature (as in 1270), %."""
        full = (self.f["woodland"][mask] * 0.8 * WOODLAND["K"] +
                self.f["scrub"][mask] * 0.7 * SCRUB["K"]).sum()
        return float(100 * self.stock(mask) / HA / max(full, 1e-9))

    def woody_ha(self, mask):
        return float((self.f["woodland"][mask] + self.f["scrub"][mask]).sum() * HA)

    def copy_state(self):
        return ({k: v.copy() for k, v in self.B.items()}, self.vine_k,
                {k: v.copy() for k, v in self.f.items()})

    def set_state(self, st):
        self.B = {k: v.copy() for k, v in st[0].items()}
        self.vine_k = st[1]
        self.f = {k: v.copy() for k, v in st[2].items()}

    # ---- one year
    def prunings(self, name):
        z = self.zone[name]
        t = (self.f_vine() * PRUNING["vine"] + self.f["olive"] * PRUNING["olive"]) * HA * FRAC_PRUNING
        return float(t[z].sum())

    def cut(self, name, need, thr, res, rmin, rmax):
        """Cuts `need` t starting nearest to `name`. Returns (t, t·km)."""
        if need <= 0:
            return 0.0, 0.0
        o = self.order[name]
        d = self.dist[name][o]
        sel = (d > rmin) & (d <= rmax)
        o, d = o[sel], d[sel]
        av = {}
        tot = np.zeros(o.size)
        for k, p in self.par.items():
            B = self.B[k].ravel()[o]
            a = np.where(B >= thr * p["K"], self.f[k].ravel()[o] * HA * (B - res * p["K"]), 0)
            av[k] = a
            tot += a
        cum = np.cumsum(tot)
        if cum.size == 0 or cum[-1] <= 0:
            return 0.0, 0.0
        if cum[-1] <= need:
            n, frac = o.size, 1.0
        else:
            n = int(np.searchsorted(cum, need))
            prev = cum[n - 1] if n else 0.0
            frac = (need - prev) / tot[n]
        take = np.zeros(o.size)
        take[:n] = 1.0
        if n < o.size:
            take[n] = frac
        got = 0.0
        for k, p in self.par.items():
            Bf = self.B[k].ravel()                        # view
            cells = o[take > 0]
            w = take[take > 0]
            mature = Bf[cells] >= thr * p["K"]
            newB = Bf[cells] - w * (Bf[cells] - res * p["K"])
            Bf[cells] = np.where(mature, newB, Bf[cells])
            got_k = av[k] * take
            self.harvest[o] += got_k
            got += got_k.sum()
        tkm = float(((tot * take) * d).sum())
        return float(got), tkm

    def clear(self, name, pop):
        """Clears woodland and scrub for cereal if the town's area cannot feed everyone.

        Starts with the nearest. Returns (ha cleared, t of firewood from the clearing)."""
        zr = self.zone[name].ravel()
        need = pop * AGRI_PC - float(self.f["cereal"].ravel()[zr].sum()) * HA
        if need <= 0:
            return 0.0, 0.0
        o = self.order[name]
        o = o[zr[o]]
        woody = (self.f["woodland"].ravel()[o] + self.f["scrub"].ravel()[o]) * HA
        cum = np.cumsum(woody)
        n = int(np.searchsorted(cum, need))
        take = np.zeros(o.size)
        take[:n] = 1.0
        if n < o.size:
            take[n] = (need - (cum[n - 1] if n else 0.0)) / max(woody[n], 1e-9)
        sel = take > 0
        cells, w = o[sel], take[sel]
        ha = 0.0
        wood = 0.0
        for k in ("woodland", "scrub"):
            fk = self.f[k].ravel()
            moved = fk[cells] * w
            wood += float((moved * HA * self.B[k].ravel()[cells]).sum())
            self.harvest[cells] += moved * HA * self.B[k].ravel()[cells]
            fk[cells] -= moved
            self.f["cereal"].ravel()[cells] += moved
            ha += float(moved.sum()) * HA
        return ha, wood

    def grow(self):
        for k, p in self.par.items():
            B = self.B[k]
            B += p["r"] * B * (1 - B / p["K"])
            np.maximum(B, FLOOR * p["K"], out=B)


def interp(table, year):
    xs, ys = zip(*table)
    return float(np.interp(year, xs, ys))


def demand_pc(band):
    return sum(PER_CAPITA.values()) * BANDS[band]


def step(land, pops, band, baths=N_BATHS):
    """One year. pops: {town: inhabitants}. Returns the balance of each town."""
    land.harvest[:] = 0
    rows = {}
    for name in sorted(pops, key=lambda n: -pops[n]):       # the big ones choose first
        need = pops[name] * demand_pc(band) + (baths * BATH_T if name == "Jerez" else 0)
        r = {"demand": need}
        r["cleared_ha"], clearing = land.clear(name, pops[name])
        r["clearing"] = min(clearing, need)
        r["prunings"] = min(land.prunings(name), need - r["clearing"])
        rest = need - r["clearing"] - r["prunings"]
        r["woodland"], tkm1 = land.cut(name, rest, CUT_THR, CUT_RES, -1, R_MULE)
        rest -= r["woodland"]
        r["overcut"], tkm2 = land.cut(name, rest, OVER_THR, OVER_RES, -1, R_MULE)
        rest -= r["overcut"]
        w1, _ = land.cut(name, rest * CHARCOAL_WOOD, CUT_THR, CUT_RES, R_MULE, R_CHARCOAL)
        w2, _ = land.cut(name, rest * CHARCOAL_WOOD - w1, OVER_THR, OVER_RES, R_MULE, R_CHARCOAL)
        r["charcoal"] = (w1 + w2) / CHARCOAL_WOOD
        r["charcoal_woodland"] = w1 + w2
        rest -= r["charcoal"]
        r["deficit"] = max(rest, 0.0)
        wood = r["woodland"] + r["overcut"]
        r["dist_km"] = (tkm1 + tkm2) / wood if wood > 0 else 0.0
        rows[name] = r
    land.grow()
    return rows


def pops_at(year, jerez=None):
    pj = interp(POP_HIST, year)
    out = {n: pj * rel for n, (_, _, rel) in TOWNS.items()}
    if jerez is not None:
        out["Jerez"] = jerez
    return out


# ============================================================== scenarios
def run_history(land, band="central", keep_maps=False):
    near = (land.dist["Jerez"] <= R_MULE).reshape(land.X.shape)
    s0 = land.stock(near)
    rows, maps = [], []
    for year in range(YEAR0, YEAR1 + 1):
        land.vine_k = interp(VINE_GROWTH, year)
        r = step(land, pops_at(year), band)
        j = r["Jerez"]
        row = {"year": year, "jerez_population": round(pops_at(year)["Jerez"]),
               **{k: round(v, 1) for k, v in j.items()},
               "woodland_25km_pct": round(100 * land.stock(near) / s0, 1),
               "woody_ha_25km": round(land.woody_ha(near)),
               "woodland_density_pct": round(land.woodland_density(near), 1),
               "demand_region_t": round(sum(x["demand"] for x in r.values()))}
        rows.append(row)
        if keep_maps and (year - YEAR0) % 2 == 0:
            maps.append((year, land.woody().copy(), land.harvest.reshape(land.X.shape).copy(),
                         len(rows)))
    return rows, maps


def run_regeneration(land, state, years=200, band=None):
    """From `state` (1600). band=None: nobody cuts; otherwise the 1600 demand goes on."""
    land.set_state(state)
    land.vine_k = interp(VINE_GROWTH, YEAR1)
    near = (land.dist["Jerez"] <= R_MULE).reshape(land.X.shape)
    out = [land.maturity(near)]
    for _ in range(years):
        if band:
            step(land, pops_at(YEAR1), band)
        else:
            land.grow()
        out.append(land.maturity(near))
    return np.array(out)


def run_sweep(band, pops_j, years=300):
    res = []
    others = pops_at(1450)
    for pj in pops_j:
        land = Land()
        land.vine_k = 1.2
        near = (land.dist["Jerez"] <= R_MULE).reshape(land.X.shape)
        s0 = land.stock(near)
        acc = []
        for y in range(years):
            r = step(land, {**others, "Jerez": pj}, band)["Jerez"]
            if y >= years - 50:
                acc.append(r)
        m = {k: np.mean([a[k] for a in acc]) for k in acc[0]}
        dem = m["demand"]
        res.append({"band": band, "jerez_population": int(pj),
                    "prunings_pct": 100 * m["prunings"] / dem,
                    "woodland_pct": 100 * m["woodland"] / dem,
                    "overcut_pct": 100 * m["overcut"] / dem,
                    "charcoal_pct": 100 * m["charcoal"] / dem,
                    "deficit_pct": 100 * m["deficit"] / dem,
                    "dist_km": m["dist_km"],
                    "woodland_25km_pct": 100 * land.stock(near) / s0})
    return res


def sustainable_pop(res):
    """Largest population for which everything comes from prunings and normal cutting."""
    ok = [r["jerez_population"] for r in res
          if r["overcut_pct"] + r["charcoal_pct"] + r["deficit_pct"] < 1.0]
    return max(ok) if ok else 0


# ================================================================= figures
TXT = "#222"
BAND_C = {"low": "#3b7dd8", "central": "#222222", "high": "#d0452f"}
SRC_C = {"clearing": "#8d6e63", "prunings": "#9c6ade", "woodland": "#2e8b57", "overcut": "#e0a526",
         "charcoal": "#555555", "deficit": "#d0452f"}
SRC_L = {"clearing": "clearing (woodland turned to cereal)", "prunings": "vine and olive prunings",
         "woodland": "normal woodland cut", "overcut": "overcut (young stands)",
         "charcoal": "charcoal from distant woods", "deficit": "deficit"}


def base_map(ax, land):
    ext = (X0, X1, Y0, Y1)
    bg = np.zeros(land.X.shape)
    bg[land.marsh] = 1
    bg[land.sea] = 2
    ax.imshow(bg, origin="lower", extent=ext, cmap=ListedColormap(["#f4efe2", "#cfe3dc", "#a9cbe8"]),
              vmin=0, vmax=2, interpolation="nearest")
    gx, gy = zip(*GUADALETE)
    ax.plot(gx, gy, color="#5a8fc4", lw=1.2, zorder=3)
    ax.text(20, 1.2, "Guadalete", fontsize=7, color="#3a6f9f", rotation=-12)
    ax.text(-26, 28, "Guadalquivir\nmarshes", fontsize=7, color="#2f6b5a", ha="center")
    ax.text(-30, -30, "Atlantic", fontsize=8, color="#3a6f9f", style="italic")
    ax.text(42, -38, "hills\n(cork oak woods)", fontsize=7, color="#1d5c34", ha="center")


def towns_overlay(ax):
    for n, (x, y, _) in TOWNS.items():
        ax.plot(x, y, "o", ms=6 if n == "Jerez" else 4, color="k", zorder=6)
        ax.text(x + 1, y + 1, n, fontsize=8 if n == "Jerez" else 7, color=TXT, zorder=6,
                fontweight="bold" if n == "Jerez" else None)
    ax.plot(*EL_CUERVO, "*", ms=9, color="#c2185b", zorder=6)
    ax.text(EL_CUERVO[0] + 1, EL_CUERVO[1] - 2.5, "El Cuervo", fontsize=7, color="#c2185b", zorder=6)
    for n, (x, y) in OTHER_LABELS.items():
        ax.plot(x, y, ".", color="#666", zorder=6)
        ax.text(x + 0.8, y - 1.8, n, fontsize=6, color="#666", zorder=6)
    t = np.linspace(0, 2 * np.pi, 200)
    for r, ls in ((10, ":"), (R_MULE, "--")):
        ax.plot(r * np.cos(t), r * np.sin(t), ls, color="#444", lw=0.8, zorder=5)
    ax.text(R_MULE * 0.72, R_MULE * 0.72, f"{R_MULE:.0f} km\n(by mule)", fontsize=6.5, color="#444",
            zorder=6)
    ax.set_xlim(X0, X1)
    ax.set_ylim(Y0, Y1)
    ax.set_aspect("equal")
    ax.set_xlabel("km east of Jerez")
    ax.set_ylabel("km north of Jerez")


def plot_land(land, path):
    fig, axs = plt.subplots(2, 2, figsize=(13, 10.5), constrained_layout=True)
    items = [("woodland", "Woodland (holm oak, cork oak, wild olive)", "Greens"),
             ("scrub", "Scrub (mastic, broom, dwarf palm)", "YlGn"),
             ("vine0", "Vineyard (1270; grows ×1.8 by 1600)", "Purples"),
             ("olive", "Olive groves", "Oranges")]
    for ax, (k, title, cm) in zip(axs.ravel(), items):
        base_map(ax, land)
        a = np.ma.masked_where(land.f[k] <= 0.005, land.f[k] * 100)
        im = ax.imshow(a, origin="lower", extent=(X0, X1, Y0, Y1), cmap=cm, vmin=0,
                       vmax=90 if k == "woodland" else 40, interpolation="nearest", alpha=0.9)
        towns_overlay(ax)
        ax.set_title(title, fontsize=10)
        fig.colorbar(im, ax=ax, shrink=0.8, label="% of the cell")
    fig.suptitle("Starting land use (1270) — SCHEMATIC map, not historical cartography",
                 fontsize=12)
    fig.savefig(path, dpi=110)
    plt.close(fig)


def movie_history(land, rows, maps, path):
    yrs = [r["year"] for r in rows]
    fig = plt.figure(figsize=(16, 9))
    gs = fig.add_gridspec(3, 2, width_ratios=[1.35, 1], left=0.05, right=0.97, top=0.9, bottom=0.07,
                          hspace=0.42, wspace=0.18)
    axm = fig.add_subplot(gs[:, 0])
    axp, axs, axk = (fig.add_subplot(gs[i, 1]) for i in range(3))
    base_map(axm, land)
    w0 = maps[0][1]
    cmap = plt.get_cmap("YlGn").copy()
    im = axm.imshow(np.ma.masked_where(w0 <= 0.3, w0), origin="lower", extent=(X0, X1, Y0, Y1),
                    cmap=cmap, vmin=0, vmax=40, interpolation="nearest", zorder=2)
    cut_cmap = ListedColormap([(0.85, 0.1, 0.1, 0.0), (0.85, 0.1, 0.1, 0.8)])
    imc = axm.imshow(np.zeros_like(w0), origin="lower", extent=(X0, X1, Y0, Y1), cmap=cut_cmap,
                     vmin=0, vmax=1, interpolation="nearest", zorder=4)
    towns_overlay(axm)
    fig.colorbar(im, ax=axm, shrink=0.7, pad=0.01, label="standing firewood (t per ha of cell)")
    axm.text(X0 + 1, Y1 - 3, "red: cut that year", color="#b71c1c", fontsize=8, zorder=7,
             bbox=dict(fc="white", ec="none", alpha=0.8))
    title = axm.set_title("", fontsize=13)

    # population
    axp.plot(yrs, [r["jerez_population"] / 1000 for r in rows], color=TXT)
    axp.set_ylabel("thousand people")
    axp.set_title("Population of Jerez (approx.)", fontsize=10)
    # firewood sources
    keys = ["clearing", "prunings", "woodland", "overcut", "charcoal", "deficit"]
    axs.stackplot(yrs, *[[r[k] / 1000 for r in rows] for k in keys],
                  colors=[SRC_C[k] for k in keys], labels=[SRC_L[k] for k in keys], alpha=0.85)
    axs.set_ylabel("thousand t / year")
    axs.set_title("Where the firewood of Jerez comes from", fontsize=10)
    axs.legend(fontsize=7, loc="upper left", ncol=2)
    # stock and distance
    axk.plot(yrs, [r["woodland_25km_pct"] for r in rows], color="#2e8b57", label="standing firewood < 25 km")
    axk.set_ylabel("% of 1270", color="#2e8b57")
    axk.set_ylim(0, max(110, max(r["woodland_25km_pct"] for r in rows) + 10))
    axk2 = axk.twinx()
    axk2.plot(yrs, [r["dist_km"] for r in rows], color="#8d4b1f", label="mean cutting distance")
    axk2.set_ylabel("km", color="#8d4b1f")
    axk2.set_ylim(0, R_MULE)
    axk.set_title("Nearby woodland and cutting distance", fontsize=10)
    axk.set_xlabel("year")
    cursors = [a.axvline(yrs[0], color="#c2185b", lw=1) for a in (axp, axs, axk)]
    fig.suptitle("Firewood for Jerez 1270–1600 · central consumption band "
                 f"({demand_pc('central'):.2f} t/person/year + {N_BATHS} baths)", fontsize=13)
    fig.text(0.5, 0.012, "Order-of-magnitude model: schematic map, approximate populations and "
             "consumption. Other towns compete for the woodland (the big ones cut first).",
             ha="center", fontsize=8, color="#555")

    def draw(i):
        year, w, h, n = maps[i]
        im.set_data(np.ma.masked_where(w <= 0.3, w))
        imc.set_data((h > 0).astype(float))
        r = rows[n - 1]
        title.set_text(f"{year} · Jerez {r['jerez_population']:,} people · needs "
                       f"{r['demand'] / 1000:.1f} thousand t/year")
        for c in cursors:
            c.set_xdata([year, year])
        return [im, imc, title, *cursors]

    anim = animation.FuncAnimation(fig, draw, frames=len(maps), blit=False)
    anim.save(path, writer=animation.FFMpegWriter(fps=8, bitrate=4000))
    fig.savefig(path.replace(".mp4", "_final.png"), dpi=100)
    draw(0)
    fig.savefig(path.replace(".mp4", "_start.png"), dpi=100)
    plt.close(fig)


def plot_sweep(res, path):
    fig, axs = plt.subplots(1, 3, figsize=(16, 5.2), constrained_layout=True)
    for band in BANDS:
        rr = [r for r in res if r["band"] == band]
        p = [r["jerez_population"] / 1000 for r in rr]
        lab = f"{band} ({demand_pc(band):.2f} t/person)"
        axs[0].plot(p, [r["woodland_25km_pct"] for r in rr], color=BAND_C[band], label=lab)
        axs[1].plot(p, [r["dist_km"] for r in rr], color=BAND_C[band], label=lab)
        axs[2].plot(p, [r["overcut_pct"] + r["charcoal_pct"] + r["deficit_pct"] for r in rr],
                    color=BAND_C[band], label=lab)
        ps = sustainable_pop(rr) / 1000
        for ax in axs:
            ax.axvline(ps, color=BAND_C[band], ls=":", lw=1)
    for ax in axs:
        for y, p in [*POP_HIST[::2], POP_HIST[-1]]:
            ax.axvline(p / 1000, color="#bbb", lw=0.6)
            ax.text(p / 1000, ax.get_ylim()[1] * 0.98, str(y), fontsize=6.5, color="#888",
                    rotation=90, va="top", ha="right")
        ax.set_xlabel("population of Jerez (thousands), constant for 300 years")
        ax.grid(alpha=0.3)
    axs[0].set_title("Standing firewood < 25 km after 300 years", fontsize=10)
    axs[0].set_ylabel("% of the starting woodland")
    axs[1].set_title("Mean cutting distance", fontsize=10)
    axs[1].set_ylabel("km")
    axs[2].set_title("Share of demand that does NOT come sustainably\n"
                     "(overcut + distant charcoal + deficit)", fontsize=10)
    axs[2].set_ylabel("% of demand")
    axs[0].legend(fontsize=8)
    fig.suptitle("How many people can the Jerez woodland support? (dotted lines: sustainable limit "
                 "of each band; neighbours at their 1450 level)", fontsize=12)
    fig.savefig(path, dpi=110)
    plt.close(fig)


def plot_regen(curves, path):
    fig, ax = plt.subplots(figsize=(10, 5.5), constrained_layout=True)
    for lab, c, col, ls in curves:
        ax.plot(np.arange(c.size), c, label=lab, color=col, ls=ls)
    ax.axhline(REGEN_OK, color="#888", ls=":", lw=1)
    ax.text(2, REGEN_OK + 1, f"{REGEN_OK:.0f} %: almost mature", fontsize=8, color="#666")
    ax.set_xlabel(f"years after {YEAR1}")
    ax.set_ylabel("standing firewood < 25 km / same woodland when mature (%)")
    ax.set_ylim(0, max(110, max(c.max() for _, c, _, _ in curves) + 5))
    ax.grid(alpha=0.3)
    ax.legend(fontsize=9, loc="center right")
    ax.set_title(f"If cutting stopped (or slowed) in {YEAR1}, how long would the woodland take to come back?")
    fig.savefig(path, dpi=110)
    plt.close(fig)


REGEN_OK = 90.0                    # % of the mature 1270 woodland


def years_to(curve, level=REGEN_OK):
    i = np.flatnonzero(curve >= level)
    return int(i[0]) if i.size else f"> {curve.size - 1}"


# ==================================================================== main
def main():
    os.makedirs(OUT, exist_ok=True)
    t0 = time.time()
    land = Land()
    plot_land(land, os.path.join(OUT, "land_use.png"))
    near = (land.dist["Jerez"] <= R_MULE).reshape(land.X.shape)
    s0 = land.stock(near)
    prunings0 = land.prunings("Jerez")

    # history, three bands
    hist, states = {}, {}
    for band in BANDS:
        lb = Land()
        rows, maps = run_history(lb, band, keep_maps=(band == "central"))
        hist[band] = rows
        if band == "central":
            maps_c = maps
            land_c = lb
        states[band] = lb.copy_state()
    with open(os.path.join(OUT, "history.csv"), "w", newline="") as fh:
        keys = list(hist["central"][0])
        w = csv.DictWriter(fh, fieldnames=["band", *keys])
        w.writeheader()
        for band, rows in hist.items():
            for r in rows:
                w.writerow({"band": band, **r})
    print(f"history: {time.time() - t0:.0f} s")

    # regeneration
    curves = []
    for band in BANDS:
        curves.append((f"{band} band: nobody cuts after {YEAR1}",
                       run_regeneration(land_c, states[band]), BAND_C[band], "-"))
        curves.append((f"{band} band: the {YEAR1} demand goes on",
                       run_regeneration(land_c, states[band], band=band), BAND_C[band], "--"))
    plot_regen(curves, os.path.join(OUT, "regeneration.png"))
    print(f"regeneration: {time.time() - t0:.0f} s")

    # population sweep
    pops = np.arange(2000, 60001, 2000)
    res = []
    for band in BANDS:
        res += run_sweep(band, pops)
    with open(os.path.join(OUT, "sustainable.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(res[0]))
        w.writeheader()
        for r in res:
            w.writerow({k: (round(v, 2) if isinstance(v, float) else v) for k, v in r.items()})
    plot_sweep(res, os.path.join(OUT, "sustainable.png"))
    print(f"sweep: {time.time() - t0:.0f} s")

    # summary
    c = hist["central"]

    def first(rows, f):
        return next((r["year"] for r in rows if f(r) > 0.01 * r["demand"]), "never")
    bath_t = N_BATHS * BATH_T
    yield_wood = 0.4 * WOODLAND["K"] / (np.log(((1 - CUT_RES) / CUT_RES) * (CUT_THR / (1 - CUT_THR)))
                                        / WOODLAND["r"])
    summ = [
        ("central use per person (t/year)", f"{demand_pc('central'):.2f}"),
        *[(f"  {k}", f"{v:.2f}") for k, v in PER_CAPITA.items()],
        ("low/central/high bands (t/person/year)", "/".join(f"{demand_pc(b):.2f}" for b in BANDS)),
        ("prunings available to Jerez in 1270 (t/year)", f"{prunings0:.0f}"),
        ("standing firewood < 25 km in 1270 (t)", f"{s0:.0f}"),
        ("sustainable woodland yield with normal cutting (t/ha/year)", f"{yield_wood:.2f}"),
        ("one bath per year (t)", f"{BATH_T:.0f}"),
        ("  = ha of holm oak on a sustainable rotation", f"{BATH_T / yield_wood:.0f}"),
        ("  = pruned olive trees (12-25 kg/tree)", f"{BATH_T / 0.025:.0f}-{BATH_T / 0.012:.0f}"),
        ("  = ha of vineyard (shoots 1-2 t/ha)", f"{BATH_T / 2:.0f}-{BATH_T / 1:.0f}"),
        (f"{N_BATHS} baths, % of the Jerez demand in 1300", f"{100 * bath_t / c[30]['demand']:.1f}"),
        *[(f"{b} band: first year with overcut/charcoal/deficit > 1 %",
           str(first(hist[b], lambda r: r["overcut"] + r["charcoal"] + r["deficit"]))) for b in BANDS],
        *[(f"{b} band: first year with distant charcoal > 1 %",
           str(first(hist[b], lambda r: r["charcoal"]))) for b in BANDS],
    ]
    for band in BANDS:
        rr = [r for r in res if r["band"] == band]
        summ.append((f"sustainable population of Jerez, {band} band", str(sustainable_pop(rr))))
        last = hist[band][-1]
        summ.append((f"1600 {band} band: woodland < 25 km (% of 1270)", f"{last['woodland_25km_pct']}"))
        summ.append((f"1600 {band} band: clearing/prunings/woodland/overcut/charcoal/deficit (%)",
                     "/".join(f"{100 * last[k] / last['demand']:.0f}" for k in
                              ["clearing", "prunings", "woodland", "overcut", "charcoal", "deficit"])))
        summ.append((f"1600 {band} band: mean cutting distance (km)", f"{last['dist_km']:.1f}"))
    for lab, cv, _, _ in curves:
        if "nobody" in lab:
            summ.append((f"{lab.split(':')[0]}: woodland maturity < 25 km in {YEAR1} (%)", f"{cv[0]:.0f}"))
        summ.append((f"years to {REGEN_OK:.0f} % maturity, {lab}", str(years_to(cv))))
    summ = [x for x in summ if x[0]]
    for band in BANDS:
        last, first_row = hist[band][-1], hist[band][0]
        summ.append((f"1270-1600 {band} band: woodland + scrub < 25 km (ha)",
                     f"{first_row['woody_ha_25km']} -> {last['woody_ha_25km']}"))
    with open(os.path.join(OUT, "summary.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["quantity", "value"])
        w.writerows(summ)
    for k, v in summ:
        print(f"{k}: {v}")

    if "--no-video" not in sys.argv:
        movie_history(land_c, hist["central"], maps_c, os.path.join(OUT, "history.mp4"))
        print(f"video: {os.path.join(OUT, 'history.mp4')}")
    print(f"done in {time.time() - t0:.0f} s: {OUT}")


if __name__ == "__main__":
    main()
