"""Sealed pit house in Blender: temperature slice with isotherms, speed and 3D streamlines.

Uses the fields saved by examples/closed_house.py and the tools of
examples/pit_house_blender.py, with the sealed house labels (no ventilator,
no open hatch) and isotherms over the slice (green: 16 and 18 °C).

    blender -b --factory-startup --python examples/closed_house_blender.py -- [run_folder]

Without a folder it uses the latest run in examples/output/closed_house/.
Output inside that folder: blend/closed_house_A.blend, render/*.png, render/sheet_A.png
"""
import glob
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import bpy
import pit_house_blender as pb

pb.T_MIN, pb.T_MAX = 10.0, 40.0
pb.ISOTHERMS = [12, 14, 16, 18, 20, 22, 25, 30, 40]
pb.BLEND_NAME = "closed_house"


def label_closed(g, label):
    """Labels on the slice of the sealed house."""
    pb.callout("hatch covered", (5.05, 2.62), (3.8, 2.3))
    pb.callout("earth roof", (2.4, 2.62), None)
    pb.callout(g.meta.get("hearth_label") or "hearth", (4.75, 0.38), (3.8, 0.1))
    pb.callout("deflector\n(slab)", (2.6, 1.35), (2.12, 0.6))
    pb.callout("bench\n(measured, 0.9 m)", (5.75, 1.55), (5.75, pb.Z_SIT))
    pb.callout("earth", (6.65, 2.2), None)
    pb.callout("no ventilator\nor tunnel", (0.75, 1.3), None)
    for o in bpy.data.collections["Labels"].objects:
        o.visible_shadow = False


pb.label_house = label_closed

if __name__ == "__main__":
    a = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    if a:
        run = os.path.abspath(a[0])
    else:
        runs = sorted(d for d in glob.glob(os.path.join(pb.ROOT, "examples", "output", "closed_house", "*"))
                      if glob.glob(os.path.join(d, "fields", "case_*.npz")))
        if not runs:
            sys.exit("No fields: run python3 examples/closed_house.py first")
        run = runs[-1]
    files = pb.field_files(run)
    print("run:", os.path.relpath(run, pb.ROOT), flush=True)
    pb.build_case(run, "A", files["A"])
