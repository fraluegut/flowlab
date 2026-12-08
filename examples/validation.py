"""Validation of the built-in solver against three laboratory cases with a known answer.

1. Energy balance. Closed room with a 500 W heater and walls held at 0 °C
   (h = 3 W/m²K). Energy must add up: what the heater gives = what the air
   gains + what the walls take away. At steady state the mean temperature
   should also approach P / (h · A_walls).
2. Filling box (Linden, Lane-Serff and Smeed 1990, J. Fluid Mech. 212).
   A point heat source on the floor with one opening low and one high: a warm
   layer forms on top of outside air. The interface height ξ = h/H depends on
   the openings only:
       A*/H² = C^(3/2) · (ξ⁵ / (1 − ξ))^(1/2),   C = (6α/5)(9α/10)^(1/3) π^(2/3)
   with A* = c_d a_t a_b / √(½(a_t² + a_b²)), α ≈ 0.1 (plume), c_d ≈ 0.6.
   This is the mechanism of the pit house: fire plume, vent low, smoke hole high.
3. Stack ventilation (CIBSE AM10). With the simulated stratification the
   stack pressure is Δp = ρ g β ∫ (T − T_out) dz between the two openings and
   the flow rate is
       Q = c_d A* √(2 Δp / ρ).
   It is compared with the flow leaving the simulation (c_d 0.6 to 1).

    python3 examples/validation.py          (FLOWLAB_DEVICE=gpu for the GPU)
Output in examples/output/validation/<timestamp>/
"""
import csv
import os
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import matplotlib

from flowlab.core.solver import CP, RHO, G, GridSolver

matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = os.path.join(ROOT, "examples", "output", "validation", time.strftime("%Y%m%d-%H%M%S"))
DEVICE = os.environ.get("FLOWLAB_DEVICE", "cpu")
H = float(os.environ.get("VALID_H", 0.1))   # cell size (m)
SRC = float(os.environ.get("VALID_SRC", 0.2))   # side of the point source (m)
L = 3.0                       # 3 × 3 × 3 m room (inside)
T_EXT = 20.0
BETA = 1.0 / (T_EXT + 273.15)
ALPHA = 0.1                   # plume entrainment (Morton, Taylor and Turner)
TEXT, TEXT2 = "#191919", "#666666"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": TEXT2, "xtick.color": TEXT2, "ytick.color": TEXT2})


# ------------------------------------------------------------------ geometry
def room(openings=True, source="point"):
    """Room with one-cell walls. Returns the solid, the openings and the heater."""
    n = int(round(L / H)) + 2
    solid = np.ones((n, n, n), bool)
    solid[1:-1, 1:-1, 1:-1] = False

    def c(x):                                     # metres (inside) -> cell index
        return int(round(x / H)) + 1

    ops = {}
    if openings:
        low = np.zeros_like(solid)
        low[0, c(1.3):c(1.7), c(0.0):c(0.3)] = True        # wall x = 0, at floor level: 0.4 × 0.3 m
        high = np.zeros_like(solid)
        high[c(2.3):c(2.7), c(1.3):c(1.6), -1] = True      # ceiling, away from the source: 0.4 × 0.3 m
        solid &= ~(low | high)
        ops = {"low": low, "high": high}
    heater = np.zeros_like(solid)
    if source == "point":
        heater[c(1.5 - SRC / 2):c(1.5 + SRC / 2), c(1.5 - SRC / 2):c(1.5 + SRC / 2), 1] = True
    else:
        heater[2:-2, 2:-2, 1] = True              # the whole floor (underfloor heating)
    return solid, ops, heater


def flow(s, mask):
    """(in, out) in m³/s through the opening cells `mask`."""
    xp = s.xp
    op = xp.asarray(mask.ravel())[s.fc]
    q_in = q_out = 0.0
    for ax, F in enumerate(s.ax_faces):
        inner = F["kind"] == 0
        l, r, u = F["l"][inner], F["r"][inner], s.fv[ax][inner]
        a = s.uk[l] & op[r]       # face between air (l) and opening (r): u < 0 flows in
        b = s.uk[r] & op[l]       # opening (l) and air (r): u > 0 flows in
        q_in += float(xp.maximum(-u[a], 0).sum() + xp.maximum(u[b], 0).sum())
        q_out += float(xp.maximum(u[a], 0).sum() + xp.maximum(-u[b], 0).sum())
    return q_in * s.h ** 2, q_out * s.h ** 2


def run(name, power, t_end, openings=True, source="point", wall_temp=None, wall_htc=0.0):
    solid, ops, heater = room(openings, source)
    s = GridSolver(solid.shape, H, solid, {}, thermal=True, t_amb=T_EXT, t_init=T_EXT, mixing=0.0005, cfl=2.0,
                   heaters=[{"mask": heater, "mode": "POWER", "value": power}],
                   openings=[{"mask": m, "T": T_EXT} for m in ops.values()],
                   wall_temp=wall_temp, wall_htc=wall_htc, advection="BFECC", turbulence="smagorinsky",
                   device=DEVICE)
    air = ~solid & ~heater
    for m in ops.values():
        air &= ~m
    e0 = s.total("T")
    rows, prof, t0, nxt = [], [], time.time(), 0.0
    while True:
        if s.time >= nxt:
            T = s.snapshot()["T"]
            r = {"t_s": s.time, "T_mean": float(T[air].mean()),
                 "E_air_J": s.total("T") - e0, "E_heater_J": power * s.time,
                 "E_out_openings_J": -s.budget.get("T", 0.0) * RHO * CP,
                 "E_walls_J": -s.budget.get("wall_heat_J", 0.0)}
            for k, m in ops.items():
                r[f"Q_in_{k}"], r[f"Q_out_{k}"] = flow(s, m)
            rows.append(r)
            if s.time >= 0.6 * t_end:
                prof.append(np.nanmean(np.where(air, T, np.nan)[1:-1, 1:-1, 1:-1], axis=(0, 1)))
            nxt += 10.0
        if s.time >= t_end:
            break
        s.step()
    print(f"{name}: {s.steps} steps, {time.time() - t0:.0f} s of compute ({s.device})", flush=True)
    T = s.snapshot()["T"]
    U = s.snapshot()["U"]
    return {"rows": rows, "profile": np.mean(prof, axis=0), "T": T, "U": U, "solid": solid, "ops": ops,
            "power": power, "name": name}


# ------------------------------------------------------------------ theory
C_PLUME = 1.2 * ALPHA * (0.9 * ALPHA) ** (1 / 3) * np.pi ** (2 / 3)


def a_star(cd, at, ab):
    return cd * at * ab / np.sqrt(0.5 * (at ** 2 + ab ** 2))


def linden(cd, at, ab, height, power):
    """ξ, ΔT of the warm layer and flow rate after Linden et al. (1990)."""
    target = a_star(cd, at, ab) / height ** 2
    xi = np.linspace(1e-3, 0.999, 20000)
    xi = float(xi[np.argmin(np.abs(C_PLUME ** 1.5 * np.sqrt(xi ** 5 / (1 - xi)) - target))])
    B = G * BETA * power / (RHO * CP)
    q = C_PLUME * B ** (1 / 3) * (xi * height) ** (5 / 3)
    g_red = B / q
    return xi, g_red / (G * BETA), q


def stack_flow(cd, at, ab, z, T, z_lo, z_hi):
    """Stack-driven flow rate for the given temperature profile (CIBSE AM10, integral form)."""
    sel = (z >= z_lo) & (z <= z_hi)
    dp = RHO * G * BETA * np.trapezoid(np.maximum(T[sel] - T_EXT, 0), z[sel])
    return a_star(cd, at, ab) * np.sqrt(2 * dp / RHO), dp


def interface(z, T):
    """Height where the profile crosses halfway between bottom and top."""
    lo, hi = np.nanmean(T[z < 0.4]), np.nanmean(T[z > L - 0.4])
    mid = 0.5 * (lo + hi)
    k = np.argmax(T > mid)
    return float(np.interp(mid, [T[k - 1], T[k]], [z[k - 1], z[k]])), lo, hi


# ------------------------------------------------------------------ figures
def energy_figure(runs):
    fig, axs = plt.subplots(1, len(runs), figsize=(5.2 * len(runs), 4.2))
    out = []
    for a, r in zip(np.atleast_1d(axs), runs):
        t = np.array([q["t_s"] for q in r["rows"]]) / 60
        e_in = np.array([q["E_heater_J"] for q in r["rows"]]) / 1e6
        parts = [("air", "E_air_J", "#257de0"), ("openings", "E_out_openings_J", "#f47230"),
                 ("walls", "E_walls_J", "#00b894")]
        stack = [np.array([q[k] for q in r["rows"]]) / 1e6 for _, k, _ in parts]
        a.stackplot(t, *stack, colors=[c for *_, c in parts], labels=[f"taken by: {n}" for n, *_ in parts],
                    alpha=0.8)
        a.plot(t, e_in, color=TEXT, lw=2, ls="--", label="given by the heater")
        err = (sum(x[-1] for x in stack) - e_in[-1]) / e_in[-1] * 100
        out.append((r["name"], err))
        a.set_title(f"{r['name']}\nbalance error at the end: {err:+.2f} %", loc="left", fontsize=10)
        a.set_xlabel("minutes")
        a.set_ylabel("cumulative energy (MJ)")
        a.legend(fontsize=8, frameon=False, loc="upper left")
        a.grid(color="#eeeeee")
    fig.suptitle("1 · Energy balance: what the heater gives against where it ends up", x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "1_energy_balance.png"))
    plt.close(fig)
    return out


def linden_figure(r, theory, sim):
    z = (np.arange(len(r["profile"])) + 0.5) * H
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 5.2), gridspec_kw={"width_ratios": [1, 1.25]})
    a1.plot(r["profile"], z, color=TEXT, lw=2.2, label="simulation (horizontal mean)")
    for cd, (xi, dT, _), ls in zip((0.6, 1.0), theory, ("-", "--")):
        a1.plot([T_EXT, T_EXT, T_EXT + dT, T_EXT + dT], [0, xi * L, xi * L, L], color="#f47230", ls=ls, lw=1.6,
                label=f"Linden 1990, c_d = {cd}: interface at {xi * L:.2f} m, +{dT:.1f} °C")
    a1.axhline(sim["z_int"], color="#257de0", lw=1, ls=":")
    a1.text(T_EXT + 0.2, sim["z_int"] + 0.05, f"simulated interface {sim['z_int']:.2f} m", color="#257de0",
            fontsize=9)
    a1.set_xlabel("temperature (°C)")
    a1.set_ylabel("height (m)")
    a1.set_ylim(0, L)
    a1.legend(fontsize=8.5, frameon=False, loc="lower right")
    a1.grid(color="#eeeeee")
    a1.set_title("Vertical temperature profile", loc="left")
    jc = int(round(1.5 / H)) + 1
    T = np.ma.masked_where(r["solid"][:, jc, :], r["T"][:, jc, :])
    im = a2.imshow(T.T, origin="lower", extent=(-H, L + H, -H, L + H), cmap="RdBu_r",
                   vmin=T_EXT - 2, vmax=T_EXT + 2 * max(t[1] for t in theory))
    st = max(int(round(0.2 / H)), 1)
    I, K = np.meshgrid(np.arange(1, r["solid"].shape[0] - 1, st), np.arange(1, r["solid"].shape[2] - 1, st),
                       indexing="ij")
    a2.quiver((I - 0.5) * H, (K - 0.5) * H, r["U"][I, jc, K, 0], r["U"][I, jc, K, 2], color=TEXT, alpha=0.7,
              scale=4, width=0.003)
    a2.annotate("low opening\n(air in)", (0, 0.15), (0.5, 0.9), fontsize=8.5, ha="center",
                arrowprops=dict(arrowstyle="->"), bbox=dict(fc="white", ec="none", alpha=0.8))
    a2.annotate("high opening\n(air out)", (2.5, 3.0), (1.6, 2.45), fontsize=8.5, ha="center",
                arrowprops=dict(arrowstyle="->"), bbox=dict(fc="white", ec="none", alpha=0.8))
    a2.annotate(f"1 kW source\n({SRC * 100:.0f} cm)", (1.6, 0.1), (2.3, 0.6), fontsize=8.5, ha="center",
                arrowprops=dict(arrowstyle="->"), bbox=dict(fc="white", ec="none", alpha=0.8))
    a2.axhline(sim["z_int"], color="#257de0", lw=1, ls=":")
    fig.colorbar(im, ax=a2, label="T (°C)")
    a2.set_title("Section through the centre: temperature and flow", loc="left")
    a2.set_aspect("equal")
    fig.suptitle("2 · Filling box (Linden, Lane-Serff and Smeed 1990): heat source with a low and a high opening",
                 x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "2_linden.png"))
    plt.close(fig)


def flow_figure(items):
    fig, a = plt.subplots(figsize=(11, 4.8))
    x = np.arange(len(items))
    w = 0.26
    sim = [i["Q_sim"] for i in items]
    b1 = a.bar(x - w, sim, w, color=TEXT, label="simulation")
    b2 = a.bar(x, [i["Q_06"] for i in items], w, color="#f47230", label="formula, c_d = 0.6 (sharp-edged opening)")
    b3 = a.bar(x + w, [i["Q_10"] for i in items], w, color="#f9b48a", label="formula, c_d = 1.0 (no losses)")
    for b in (b1, b2, b3):
        a.bar_label(b, fmt="%.3f", fontsize=8.5)
    a.set_xticks(x, [i["label"] for i in items])
    a.set_ylabel("flow rate (m³/s)")
    a.legend(frameon=False, fontsize=9)
    a.spines[["top", "right"]].set_visible(False)
    a.set_title("3 · Ventilation rate: simulation against the stack formula (CIBSE AM10) and Linden", loc="left")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "3_flow_rate.png"))
    plt.close(fig)


# ------------------------------------------------------------------ main
if __name__ == "__main__":
    os.makedirs(OUT)
    print("output:", os.path.relpath(OUT, ROOT), "· device:", DEVICE, flush=True)
    from multiprocessing import get_context
    only = os.environ.get("VALID_ONLY")   # "linden": only the Linden box (grid studies)
    jobs = [("Closed room, walls at 0 °C", dict(power=500.0, t_end=1800, openings=False, wall_temp=0.0,
                                                 wall_htc=3.0)),
            ("Linden box, 1 kW point source", dict(power=1000.0, t_end=1800, source="point")),
            ("Underfloor heating 1 kW, same openings", dict(power=1000.0, t_end=1800, source="floor"))]
    if only == "linden":
        jobs = [jobs[1]]
    defaults = {"openings": True, "source": "point", "wall_temp": None, "wall_htc": 0.0}
    args = [(n, kw["power"], kw["t_end"], *[(defaults | kw)[k] for k in ("openings", "source", "wall_temp",
                                                                          "wall_htc")]) for n, kw in jobs]
    with get_context("fork").Pool(len(jobs)) as pool:
        res = pool.starmap(run, args)
    if only == "linden":
        box = res[0]
        at = ab = 0.4 * 0.3
        z = (np.arange(len(box["profile"])) + 0.5) * H
        theory = [linden(cd, at, ab, L, box["power"]) for cd in (0.6, 1.0)]
        z_int, t_lo, t_hi = interface(z, box["profile"])
        linden_figure(box, theory, {"z_int": z_int})
        q = np.mean([q["Q_out_high"] for q in box["rows"][-60:]])
        print(f"h = {H} m, source {SRC} m: interface {z_int:.2f} m (theory {theory[0][0] * L:.2f}–"
              f"{theory[1][0] * L:.2f}), layer +{t_hi - T_EXT:.1f} °C, flow {q:.4f} m³/s "
              f"(theory {theory[0][2]:.4f}–{theory[1][2]:.4f})")
        np.savez(os.path.join(OUT, "profile.npz"), z=z, T=box["profile"])
        sys.exit()
    closed, box, floor = res
    rows_out = []

    # 1. balance
    errs = energy_figure(res)
    sa = 6 * L * L
    T_mix = 0.0 + closed["power"] / (3.0 * sa)
    T_sim = np.mean([q["T_mean"] for q in closed["rows"][-30:]])
    rows_out.append(["1", "Closed room: steady mean T (°C)", round(T_sim, 2),
                     f"{T_mix:.2f} (well-mixed air, P/(h·A))"])
    for n, e in errs:
        rows_out.append(["1", f"Energy balance error · {n} (%)", round(e, 3), "0"])

    # 2. Linden
    at = ab = 0.4 * 0.3
    z = (np.arange(len(box["profile"])) + 0.5) * H
    theory = [linden(cd, at, ab, L, box["power"]) for cd in (0.6, 1.0)]
    z_int, t_lo, t_hi = interface(z, box["profile"])
    linden_figure(box, theory, {"z_int": z_int})
    rows_out.append(["2", "Warm/cool interface height (m)", round(z_int, 2),
                     f"{theory[0][0] * L:.2f} (c_d 0.6) – {theory[1][0] * L:.2f} (c_d 1.0)"])
    rows_out.append(["2", "Warm layer above outside (°C)", round(t_hi - T_EXT, 2),
                     f"{theory[0][1]:.2f} (c_d 0.6) – {theory[1][1]:.2f} (c_d 1.0)"])

    # 3. flow rate
    items = []
    for r, lab, lin in ((box, "Linden box\n(point source)", theory), (floor, "Underfloor heating\n(mixed room)",
                                                                       None)):
        last = r["rows"][-60:]
        q_sim = np.mean([q["Q_out_high"] for q in last])
        zz = (np.arange(len(r["profile"])) + 0.5) * H
        q06, dp = stack_flow(0.6, at, ab, zz, r["profile"], 0.15, L)
        q10, _ = stack_flow(1.0, at, ab, zz, r["profile"], 0.15, L)
        items.append({"label": lab + "\nstack with simulated T", "Q_sim": q_sim, "Q_06": q06, "Q_10": q10})
        rows_out.append(["3", f"Flow rate · {lab.split(chr(10))[0]} (m³/s)", round(q_sim, 4),
                         f"{q06:.4f} (c_d 0.6) – {q10:.4f} (c_d 1.0), stack {dp:.3f} Pa"])
        if lin:
            items.append({"label": "Linden box\nfull theory", "Q_sim": q_sim, "Q_06": lin[0][2],
                          "Q_10": lin[1][2]})
            rows_out.append(["2", "Linden flow rate (m³/s)", round(q_sim, 4),
                             f"{lin[0][2]:.4f} (c_d 0.6) – {lin[1][2]:.4f} (c_d 1.0)"])
    flow_figure(items)
    for r in res:
        with open(os.path.join(OUT, f"series_{r['name'].split(',')[0].replace(' ', '_')}.csv"), "w",
                  newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(r["rows"][0]))
            w.writeheader()
            w.writerows(r["rows"])
    with open(os.path.join(OUT, "summary.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["test", "quantity", "simulation", "reference"])
        w.writerows(rows_out)
    for row in rows_out:
        print(" | ".join(str(x) for x in row))
