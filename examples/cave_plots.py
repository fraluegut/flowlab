"""Charts of the cave series (Markov Spodmol).

Reads the CSVs written by markov_cave.py (one folder per run inside
examples/output/markov_cave/) and saves the PNGs next to them. Without an
argument it uses the latest run that has CSVs. Runs with plain Python (needs
matplotlib), not with Blender:

    python3 examples/cave_plots.py [folder]
"""
import csv
import glob
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "output", "markov_cave")


def _latest_run():
    runs = sorted({os.path.dirname(p) for p in glob.glob(os.path.join(BASE, "**", "*_series.csv"),
                                                          recursive=True)})
    return runs[-1] if runs else BASE


OUT = sys.argv[1] if len(sys.argv) > 1 else _latest_run()
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600"]  # fixed category order
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
ATTRIB = "Geometry: Markov Spodmol, LiDAR, Racine et al. 2025 (ESSD), CC BY-SA 4.0"

plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": TEXT2, "axes.labelcolor": TEXT, "xtick.color": TEXT2,
    "ytick.color": TEXT2, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.spines.top": False, "axes.spines.right": False, "lines.linewidth": 2.0,
    "legend.frameon": False, "figure.dpi": 110,
})


def read(name):
    path = os.path.join(OUT, name)
    if not os.path.exists(path):
        return None
    with open(path) as fh:
        rows = list(csv.DictReader(fh))
    out = {}
    for r in rows:
        for k, v in r.items():
            try:
                out.setdefault(k, []).append(float(v))
            except ValueError:
                out.setdefault(k, []).append(v == "True" if v in ("True", "False") else v)
    return out


def end_label(ax, x, y, text, color):
    ax.annotate(text, (x[-1], y[-1]), xytext=(4, 0), textcoords="offset points",
                va="center", fontsize=8.5, color=TEXT)
    ax.plot(x[-1], y[-1], "o", ms=4, color=color)


def finish(fig, name, title):
    fig.suptitle(title, x=0.01, ha="left", fontsize=12, color=TEXT)
    fig.text(0.01, 0.005, ATTRIB, fontsize=7.5, color=TEXT2)
    fig.tight_layout(rect=(0, 0.02, 1, 0.97))
    path = os.path.join(OUT, name)
    fig.savefig(path)
    plt.close(fig)
    print("saved", os.path.relpath(path))


def plot_fire():
    d = read("fire_series.csv")
    if d is None:
        return
    t = [v / 60 for v in d["t_s"]]
    probes = [k[2:] for k in d if k.startswith("T_")]
    panels = [("T", "Temperature (°C)"), ("CO2ppm", "CO₂ (ppm)"),
              ("O2pct", "O₂ (%)"), ("vis_m", "Visibility (m)")]
    fig, axes = plt.subplots(2, 3, figsize=(14, 7.5))
    for ax, (key, lab) in zip(axes.ravel(), panels):
        for i, p in enumerate(probes):
            y = d[f"{key}_{p}"]
            ax.plot(t, y, color=SERIES[i], label=f"{p} from the hearth")
            end_label(ax, t, y, p, SERIES[i])
        ax.set_title(lab, loc="left", fontsize=10, color=TEXT)
        ax.set_xlabel("time (min)")
    axes[0, 0].legend(fontsize=8, loc="upper left")
    axes[1, 0].axhline(19.5, color=TEXT2, lw=1, ls="--")
    axes[1, 0].annotate("19.5 %: exposure limit", (t[0], 19.5), xytext=(2, 3),
                        textcoords="offset points", fontsize=8, color=TEXT2)
    # energy and CO2 balance (conservation check)
    ax = axes[0, 2]
    ax.plot(t, d["heat_released_MJ"], color=SERIES[0], label="released by the fire")
    ax.plot(t, d["heat_to_rock_MJ"], color=SERIES[1], label="given to the rock")
    end_label(ax, t, d["heat_released_MJ"], "fire", SERIES[0])
    end_label(ax, t, d["heat_to_rock_MJ"], "rock", SERIES[1])
    ax.set_title("Cumulative energy (MJ)", loc="left", fontsize=10, color=TEXT)
    ax.set_xlabel("time (min)")
    ax.legend(fontsize=8, loc="upper left")
    ax = axes[1, 2]
    ax.plot(t, d["co2_emitted_kg"], color=SERIES[0], label="emitted")
    ax.plot(t, d["co2_in_cave_kg"], color=SERIES[1], label="inside the cave")
    end_label(ax, t, d["co2_emitted_kg"], "emitted", SERIES[0])
    end_label(ax, t, d["co2_in_cave_kg"], "inside", SERIES[1])
    ax.set_title("CO₂ (kg): the difference leaves through the mouth", loc="left", fontsize=10, color=TEXT)
    ax.set_xlabel("time (min)")
    ax.legend(fontsize=8, loc="upper left")
    finish(fig, "plot_fire.png", "10 kW hearth in the gallery: probes 1.5 m above the floor")


def plot_breathing():
    d = read("breathing_series.csv")
    if d is None:
        return
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    seasons = list(dict.fromkeys(d["season"]))
    for i, s in enumerate(seasons):
        idx = [k for k, e in enumerate(d["season"]) if e == s]
        t = [d["t_s"][k] / 60 for k in idx]
        for ax, key in zip(axes, ("Q_in_m3s", "T_cave_mean")):
            y = [d[key][k] for k in idx]
            ax.plot(t, y, color=SERIES[i], label=s)
            end_label(ax, t, y, s, SERIES[i])
    axes[0].set_title("Air flow coming in through the mouth (m³/s)", loc="left", fontsize=10)
    axes[1].set_title("Mean air temperature in the cave (°C)", loc="left", fontsize=10)
    for ax in axes:
        ax.set_xlabel("time (min)")
        ax.legend(fontsize=8)
    finish(fig, "plot_breathing.png", "Seasonal breathing: cold against warm outside (cave at 9 °C)")


def plot_flood():
    variants = [("sealed", "sealed rock"), ("fissured", "fissured rock")]
    data = [(lab, read(f"flood_{tag}_series.csv")) for tag, lab in variants]
    data = [(lab, d) for lab, d in data if d]
    if not data:
        return
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for i, (lab, d) in enumerate(data):
        t = [0.0, *d["t_h"]]
        for ax, key in zip(axes, ("water_m3", "trapped_air_m3")):
            y = [0.0, *d[key]]
            ax.plot(t, y, "-o", ms=5, color=SERIES[i], label=lab)
            end_label(ax, t, y, lab, SERIES[i])
    axes[0].set_title("Water inside the cave (m³)", loc="left", fontsize=10)
    axes[1].set_title("Air trapped in pockets (m³)", loc="left", fontsize=10)
    for ax in axes:
        ax.set_xlabel("time (h), inflow 1 m³/s")
        ax.legend(fontsize=8, loc="center right")
        ax.set_xlim(0, max(max(d["t_h"]) for _, d in data) * 1.25)
    finish(fig, "plot_flood.png",
           "Flooding from the mouth: trapped air slows the water down")


if __name__ == "__main__":
    plot_fire()
    plot_breathing()
    plot_flood()
