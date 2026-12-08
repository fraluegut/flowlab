"""Pit house, case A (with deflector, 3 kW, 1 h): how much does the result change on a finer grid?

The Linden box validation showed that with 10 cm cells the plume entrains too
much air and ventilation comes out high. Here case A of examples/pit_house.py
is repeated with 6.25 cm cells (on the GPU) and compared with the given
12.5 cm run.

    PIT_HOUSE_CELL=0.0625 python3 examples/pit_house_grid.py [coarse_pit_house_run_folder]
"""
import csv
import glob
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
os.environ.setdefault("PIT_HOUSE_CELL", "0.0625")
OUT = os.path.join(ROOT, "examples", "output", "pit_house_grid", time.strftime("%Y%m%d-%H%M%S"))
os.environ["PIT_HOUSE_OUT"] = OUT
import matplotlib.pyplot as plt
import numpy as np
import pit_house as ph

KEYS = [("T_bench", "Temperature on the bench (°C)"), ("T_air_mean", "Mean air temperature (°C)"),
        ("Q_in_total", "Fresh air coming in (m³/s)"), ("CO2_bench_ppm", "CO₂ on the bench (ppm)"),
        ("v_horiz_hearth_ms", "Wind over the hearth (m/s)"), ("vis_bench_m", "Visibility on the bench (m)")]


def load(path):
    with open(path) as fh:
        rows = [{k: float(v) for k, v in r.items()} for r in csv.DictReader(fh)]
    for r in rows:
        r["Q_in_total"] = r["Q_in_hatch"] + r["Q_in_ventilator"]
    return rows


if __name__ == "__main__":
    os.makedirs(ph.FIELDS_DIR, exist_ok=True)
    coarse_dir = sys.argv[1] if len(sys.argv) > 1 else sorted(
        d for d in glob.glob(os.path.join(ROOT, "examples", "output", "pit_house", "2*"))
        if os.path.exists(os.path.join(d, "case_A_series.csv")) and os.path.exists(os.path.join(d, "summary.csv")))[-1]
    print("fine grid:", ph.H, "m ·", os.path.relpath(OUT, ROOT), "· coarse:", os.path.relpath(coarse_dir, ROOT),
          flush=True)
    res = ph.run("A")
    ph.save_video_data({"A": res}, os.path.join(OUT, "video_data.npz"))
    fine = load(os.path.join(OUT, "case_A_series.csv"))
    coarse = load(os.path.join(coarse_dir, "case_A_series.csv"))
    fig, axs = plt.subplots(2, 3, figsize=(15, 8), sharex=True)
    summary = []
    for a, (k, t) in zip(axs.ravel(), KEYS):
        for rows, lab, col in ((coarse, "12.5 cm cells", "#999999"), (fine, f"{ph.H * 100:.2f} cm cells",
                                                                     "#257de0")):
            a.plot([r["t_s"] / 60 for r in rows], [r[k] for r in rows], color=col, lw=1.6, label=lab)
        a.set_title(t, loc="left", fontsize=10)
        a.grid(color="#eeeeee")
        last = slice(-len(fine) // 4, None)
        summary.append((t, np.mean([r[k] for r in coarse[last]]), np.mean([r[k] for r in fine[last]])))
    for a in axs[-1]:
        a.set_xlabel("minutes")
    axs[0, 0].legend(frameon=False)
    fig.suptitle("Pit house, case A (with deflector, 3 kW, a night at 0 °C): coarse against fine grid", x=0.01,
                 ha="left")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "grid_comparison.png"))
    with open(os.path.join(OUT, "grid_comparison.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["quantity (mean of last quarter)", "12.5 cm", f"{ph.H * 100:.2f} cm"])
        for t, c, f in summary:
            w.writerow([t, round(c, 3), round(f, 3)])
            print(f"{t}: {c:.3f} -> {f:.3f}")
