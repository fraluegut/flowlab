"""Running simulations: built-in solver (sync and threaded/modal) and OpenFOAM (subprocess)."""
import os
import subprocess
import sys
import time
import types

import bpy
import numpy as np
import pytest
from helpers import box, event, fake_context, harness, select_only

from flowlab import ops_solve, prefs, results, scene_io
from flowlab.core import foam


def wind_scene(scene, resolution=24, wind=5.0):
    b = box("Tower", (0, 0, 5), (4, 4, 10))
    select_only(b)
    st = scene.flowlab
    st.domain_preset, st.wind_dir, st.wind_speed, st.resolution = "COMPACT", 270.0, wind, resolution
    st.flow_throughs = 0.5
    bpy.ops.flowlab.create_domain()
    return b


def room_scene(scene, duration=2.0):
    room = box("Room", (0, 0, 1.5), (4, 3, 3))
    select_only(room)
    st = scene.flowlab
    st.domain_preset, st.resolution, st.duration, st.thermal = "FIT", 16, duration, True
    bpy.ops.flowlab.create_domain()
    room.flowlab.role = "NONE"
    heater = box("Heater", (-1.5, 0, 0.3), (0.4, 1.0, 0.6))
    heater.flowlab.role, heater.flowlab.temperature = "HEATER", 60.0
    fan = box("Fan", (1.2, 0, 2.0), (0.4, 0.6, 0.6))
    fan.flowlab.role, fan.flowlab.fan_axis, fan.flowlab.fan_speed = "FAN", "NEG_X", 2.0
    return heater, fan


def poll(op, ctx, timeout=60.0, kind="TIMER"):
    end = time.time() + timeout
    while time.time() < end:
        r = op.modal(ctx, event(kind))
        if r == {"FINISHED"}:
            return r
        time.sleep(0.05)
    raise AssertionError("modal operator did not finish")


# ------------------------------------------------------------- built-in
def test_built_in_run_on_a_building(scene):
    wind_scene(scene, resolution=32)
    assert bpy.ops.flowlab.run_builtin() == {"FINISHED"}
    grid = results.get(scene)
    assert grid.meta["backend"] == "BUILTIN" and grid.meta["steps"] > 0
    kinds = sorted(o.flowlab_viz.kind for o in scene.objects if o.flowlab_viz.kind != "NONE")
    assert kinds == ["LEGEND", "SLICE"]  # default views on the first run
    up = grid.scalar("SPEED", grid.world_to_local([[-8, 0, 10]]))[0]
    lee = grid.scalar("SPEED", grid.world_to_local([[4, 0, 2]]))[0]
    assert 3.0 < up < 7.5 and lee < 0.6 * up
    bpy.ops.flowlab.run_builtin()  # second run: views are kept, none added
    assert len([o for o in scene.objects if o.flowlab_viz.kind == "SLICE"]) == 1


def test_room_heats_up_and_the_fan_blows(scene):
    room_scene(scene, duration=20.0)
    grid, solver = ops_solve.run_builtin_sync(scene, bpy.context.evaluated_depsgraph_get())
    assert solver.time == pytest.approx(20.0, abs=0.5)  # no inlet: duration
    assert solver.total("T") > 0  # the heater adds energy to the room
    T = grid.cell_scalar("T")
    assert np.nanmax(T) > 22.0
    jet = grid.vec_local_to_world(grid.velocity(grid.world_to_local([[0.6, 0, 2.0]])))[0]
    assert jet[0] < -0.2


def test_run_without_domain_reports_an_error(scene):
    with pytest.raises(RuntimeError, match="No domain"):
        bpy.ops.flowlab.run_builtin()


def test_threaded_run_with_live_preview_and_escape(scene, monkeypatch):
    monkeypatch.setattr(ops_solve, "interactive", lambda: True)
    room_scene(scene, duration=500.0)
    st = scene.flowlab
    ctx = fake_context(scene)
    op = harness(ops_solve.FLOWLAB_OT_run_builtin)
    assert op.execute(ctx) == {"RUNNING_MODAL"} and st.running and st.status.startswith("Solving")
    assert ctx.window_manager.handlers == [op]
    assert op.execute(ctx) == {"CANCELLED"} and "already running" in op.reports[-1][1]
    job = ops_solve._jobs[scene.name]
    while job["solver"].steps < 2:
        time.sleep(0.01)
    assert op.modal(ctx, event("MOUSEMOVE")) == {"PASS_THROUGH"}
    job["last_live"] = 0.0
    assert op.modal(ctx, event("TIMER")) == {"PASS_THROUGH"}
    assert results._live.get(scene.name) is not None and st.status.startswith("t = ")
    assert ctx.window_manager.area.redraws > 0
    op.modal(ctx, event("ESC"))
    assert job["solver"].stop_requested
    assert poll(op, ctx) == {"FINISHED"}
    assert not st.running and st.status.startswith("Finished in") and results.get(scene) is not None
    assert scene.name not in ops_solve._jobs and ctx.window_manager.removed


def test_threaded_run_failure_is_reported(scene, monkeypatch):
    monkeypatch.setattr(ops_solve, "interactive", lambda: True)
    room_scene(scene)

    def boom(self, *a, **k):
        raise ValueError("solver exploded")

    monkeypatch.setattr(ops_solve.GridSolver, "run", boom)
    ctx = fake_context(scene)
    op = harness(ops_solve.FLOWLAB_OT_run_builtin)
    op.execute(ctx)
    assert poll(op, ctx) == {"FINISHED"}
    assert scene.flowlab.status == "Error: see the console"
    assert op.reports[-1] == ({"ERROR"}, "ValueError: solver exploded")


def test_modal_without_a_job_ends(scene):
    ctx = fake_context(scene)
    for cls in (ops_solve.FLOWLAB_OT_run_builtin, ops_solve.FLOWLAB_OT_of_run):
        op = harness(cls)
        op._timer = object()
        scene.flowlab.running = True
        assert op.modal(ctx, event("TIMER")) == {"FINISHED"} and not scene.flowlab.running


def test_stop(scene):
    scene.flowlab.running = True
    assert bpy.ops.flowlab.stop() == {"CANCELLED"} and not scene.flowlab.running
    solver = types.SimpleNamespace(stop_requested=False)
    ops_solve._jobs[scene.name] = {"kind": "BUILTIN", "solver": solver}
    assert bpy.ops.flowlab.stop() == {"FINISHED"} and solver.stop_requested
    proc = subprocess.Popen(["sleep", "30"], start_new_session=True)
    ops_solve._jobs[scene.name] = {"kind": "OPENFOAM", "proc": proc, "stopped": False}
    assert bpy.ops.flowlab.stop() == {"FINISHED"} and ops_solve._jobs[scene.name]["stopped"]
    assert proc.wait(timeout=10) != 0


def test_kill_variants(monkeypatch):
    done = subprocess.Popen(["true"])
    done.wait()
    ops_solve._kill(done)  # already finished: nothing to do
    gone = types.SimpleNamespace(pid=2 ** 22 + 12345, poll=lambda: None)
    ops_solve._kill(gone)  # no such process group: ignored
    calls = []
    win = types.SimpleNamespace(poll=lambda: None, terminate=lambda: calls.append("terminate"))
    monkeypatch.setattr(sys, "platform", "win32")
    ops_solve._kill(win)
    assert calls == ["terminate"]


# -------------------------------------------------------------- OpenFOAM
def test_wsl_paths_and_commands(scene, monkeypatch):
    assert ops_solve._wsl_path(r"C:\Users\me\case") == "/mnt/c/Users/me/case"
    assert ops_solve._wsl_path(r"rel\case") == "rel/case"
    pr = prefs.get()
    pr.of_bashrc, pr.use_wsl = "/opt/of/bashrc", False
    cmd = ops_solve.of_command(bpy.context, "/tmp/case")
    assert cmd[:2] == ["bash", "-lc"] and cmd[2].startswith('source "/opt/of/bashrc"')
    pr.of_bashrc, pr.use_wsl = "", True
    assert ops_solve.of_command(bpy.context, r"D:\case") == ["wsl", "bash", "-lc", 'cd "/mnt/d/case" && ./Allrun']
    pr.use_wsl = False
    monkeypatch.setattr(prefs, "get", lambda context=None: None)
    assert ops_solve.of_command(bpy.context, "/x") == ["bash", "-lc", 'cd "/x" && ./Allrun']


def test_prefs_draw_and_lookup(scene):
    from helpers import FakeLayout
    pr = prefs.get(bpy.context)
    layout = FakeLayout()
    prefs.FL_Preferences.draw(types.SimpleNamespace(layout=layout, of_bashrc="", use_wsl=False), bpy.context)
    assert layout.props() == ["of_bashrc", "use_wsl"] and pr == prefs.get()


def fake_results(scene, case, time_dir="250"):
    """Uniform wind from the north written as OpenFOAM ASCII output in case/<time_dir>."""
    inputs = scene_io.collect(scene, bpy.context.evaluated_depsgraph_get())
    q = np.random.default_rng(1).random((3000, 3)) * inputs["lengths"]
    C = q @ inputs["axes"] + inputs["origin"]
    d = os.path.join(case, time_dir)
    os.makedirs(d, exist_ok=True)

    def wlist(name, arr, kind):
        rows = "\n".join("({:g} {:g} {:g})".format(*r) for r in arr) if kind == "vector" else "\n".join(map(str, arr))
        with open(os.path.join(d, name), "w") as fh:
            fh.write(f"internalField   nonuniform List<{kind}> \n{len(arr)}\n(\n{rows}\n)\n;\n")

    wlist("C", C, "vector")
    wlist("U", np.tile([0.0, -5.0, 0.0], (len(C), 1)), "vector")
    wlist("p", np.zeros(len(C)), "scalar")
    wlist("T", np.full(len(C), 293.15), "scalar")
    return d


def test_write_and_import_an_openfoam_case(scene, tmp_path):
    wind_scene(scene)
    st = scene.flowlab
    st.of_case_dir, st.of_nprocs = str(tmp_path / "of"), 2
    assert bpy.ops.flowlab.of_write() == {"FINISHED"}
    case = scene_io.default_case_dir(scene)
    assert st.status == f"Case written: {case}"
    with open(os.path.join(case, "constant", "geometry", "obs_0_Tower.stl")) as fh:
        assert fh.read().count("facet normal") == 12
    fake_results(scene, case)
    assert bpy.ops.flowlab.of_import() == {"FINISHED"}
    grid = results.get(scene)
    assert grid.meta["backend"] == "OPENFOAM" and "T" in grid.fields
    u = grid.vec_local_to_world(grid.velocity(grid.world_to_local([[-12, 0, 5]])))[0]
    assert np.allclose(u, [0, -5, 0], atol=1e-3)


def test_import_without_pressure_or_temperature(scene, tmp_path):
    wind_scene(scene)
    case = str(tmp_path / "of")
    scene.flowlab.of_case_dir = case
    d = fake_results(scene, case)
    os.remove(os.path.join(d, "p"))
    os.remove(os.path.join(d, "T"))
    assert bpy.ops.flowlab.of_import() == {"FINISHED"}
    assert set(results.get(scene).fields) == {"U"}


def test_openfoam_operator_errors(scene, tmp_path):
    for op in (bpy.ops.flowlab.of_write, bpy.ops.flowlab.of_run):
        with pytest.raises(RuntimeError, match="No domain"):
            op()
    wind_scene(scene)
    scene.flowlab.of_case_dir = str(tmp_path / "nothing")
    with pytest.raises(RuntimeError, match="No results"):
        bpy.ops.flowlab.of_import()
    with pytest.raises(RuntimeError, match="does not exist yet"):
        bpy.ops.flowlab.open_case()


def test_open_case_folder(scene, tmp_path, monkeypatch):
    opened = []
    fake_bpy = types.SimpleNamespace(ops=types.SimpleNamespace(wm=types.SimpleNamespace(
        path_open=lambda filepath: opened.append(filepath))))
    monkeypatch.setattr(ops_solve, "bpy", fake_bpy)
    scene.flowlab.of_case_dir = str(tmp_path)
    op = harness(ops_solve.FLOWLAB_OT_open_case)
    assert op.execute(fake_context(scene)) == {"FINISHED"} and opened == [str(tmp_path)]


FAKE_ALLRUN = r"""#!/bin/bash
cd "${0%/*}" || exit 1
echo "[FlowLab] blockMesh"
printf 'Time = 1\nsmoothSolver:  Solving for Ux, Initial residual = 0.5, Final\n' > log.foamRun
printf 'Time = 250\nGAMG:  Solving for p, Initial residual = 0.01\n' >> log.foamRun
__BODY__
"""


def run_openfoam(scene, tmp_path, monkeypatch, body, pre=None):
    monkeypatch.setattr(foam, "ALLRUN", FAKE_ALLRUN.replace("__BODY__", body))
    prefs.get().of_bashrc = ""
    prefs.get().use_wsl = False
    st = scene.flowlab
    st.of_case_dir = str(tmp_path / "of")
    ctx = fake_context(scene)
    op = harness(ops_solve.FLOWLAB_OT_of_run)
    assert op.execute(ctx) == {"RUNNING_MODAL"} and st.running and st.status == "Launching OpenFOAM…"
    if pre:
        pre(op, ctx)
    poll(op, ctx)
    return op, ctx


def test_run_openfoam_end_to_end(scene, tmp_path, monkeypatch):
    wind_scene(scene)
    template = fake_results(scene, str(tmp_path / "template"))
    seen = {}

    def during(op, ctx):
        assert op.execute(ctx) == {"CANCELLED"}  # already running
        assert op.modal(ctx, event("MOUSEMOVE")) == {"PASS_THROUGH"}
        time.sleep(0.3)
        op.modal(ctx, event("TIMER"))
        seen["status"] = scene.flowlab.status
        seen["res"] = scene.flowlab.of_residuals

    run_openfoam(scene, tmp_path, monkeypatch,
                 f'sleep 1\ncp -r "{template}" 250\necho "[FlowLab] DONE"\nexit 0', pre=during)
    st = scene.flowlab
    assert seen["status"] == "Stage: blockMesh" and seen["res"] == "Ux 5.0e-01  p 1.0e-02"
    assert st.status == "OpenFOAM finished and imported" and st.progress == 1.0 and not st.running
    assert results.get(scene).meta["backend"] == "OPENFOAM"


def test_run_openfoam_failure_import_error_and_stop(scene, tmp_path, monkeypatch):
    wind_scene(scene)
    run_openfoam(scene, tmp_path, monkeypatch, 'echo "[FlowLab] FAILED: blockMesh"\nexit 1')
    assert scene.flowlab.status.startswith("Failed: [FlowLab] blockMesh | [FlowLab] FAILED")
    run_openfoam(scene, tmp_path, monkeypatch, "exit 0")  # no time directories to import
    assert scene.flowlab.status.startswith("Import failed: No results")

    def stop(op, ctx):
        time.sleep(0.2)
        assert bpy.ops.flowlab.stop() == {"FINISHED"}

    run_openfoam(scene, tmp_path, monkeypatch, "sleep 30", pre=stop)
    assert scene.flowlab.status == "Stopped"


def test_run_openfoam_with_a_log_without_time_steps(scene, tmp_path, monkeypatch):
    wind_scene(scene)
    run_openfoam(scene, tmp_path, monkeypatch, "printf 'starting\\n' > log.foamRun\nsleep 0.6\nexit 2")
    st = scene.flowlab
    assert st.of_residuals == "" and st.status.startswith("Failed")


def test_run_openfoam_silent_failure_and_launch_error(scene, tmp_path, monkeypatch):
    wind_scene(scene)
    monkeypatch.setattr(foam, "ALLRUN", "#!/bin/bash\nexit 4\n")
    prefs.get().of_bashrc = ""
    scene.flowlab.of_case_dir = str(tmp_path / "of")
    ctx = fake_context(scene)
    op = harness(ops_solve.FLOWLAB_OT_of_run)
    op.execute(ctx)
    poll(op, ctx)
    assert scene.flowlab.status == "Failed: exit code 4"
    monkeypatch.setattr(ops_solve, "of_command", lambda context, case: ["/nonexistent/flowlab-bash"])
    assert op.execute(ctx) == {"CANCELLED"} and op.reports[-1][1].startswith("Could not launch bash/WSL")
