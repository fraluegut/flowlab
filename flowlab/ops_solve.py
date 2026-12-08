"""Run simulations: built-in solver (threaded) and OpenFOAM (subprocess)."""
import os
import re
import signal
import subprocess
import sys
import threading
import time
import traceback

import bpy
from bpy.types import Operator

from . import prefs, results, scene_io, viz
from .core import foam, weather
from .core.grid import FieldGrid
from .core.solver import FACE_AXIS, GridSolver

_jobs = {}  # scene name -> job dict


def interactive():
    """True with a UI: solve in a thread and poll it from a modal operator."""
    return not bpy.app.background


# ------------------------------------------------------------------ helpers
def make_grid(scene, inputs, fields, backend, extra=None):
    st = scene.flowlab
    meta = {"uref": st.wind_speed, "backend": backend, "t_amb": st.ambient_temp}
    meta.update(extra or {})
    return FieldGrid(inputs["origin"], inputs["axes"], inputs["h"], inputs["shape"],
                     fields, scene_io.all_solid(inputs), meta)


def build_builtin(scene, depsgraph):
    st = scene.flowlab
    inputs = scene_io.collect(scene, depsgraph)
    faces = inputs["faces"]

    def profile(z):
        return weather.wind_profile(z, st.profile, st.wind_speed, st.ref_height, st.z0, st.alpha)

    solver = GridSolver(inputs["shape"], inputs["h"], inputs["solid"], faces, inlet_profile=profile,
                        uref=st.wind_speed, thermal=st.thermal, t_amb=st.ambient_temp,
                        heaters=inputs["heaters"], fans=inputs["fans"], mixing=st.mixing, cfl=st.cfl)
    inlets = [f for f, t in faces.items() if t == "INLET"]
    if inlets and st.wind_speed > 0:
        L = inputs["lengths"][FACE_AXIS[inlets[0]][0]]
        t_end = st.flow_throughs * L / max(st.wind_speed, 0.1)
    else:
        t_end = st.duration
    return solver, inputs, t_end


def _default_views(scene, grid):
    """First run: a pedestrian-level slice and a legend so results are visible."""
    if any(o.flowlab_viz.kind in ("SLICE", "STREAM", "ARROWS", "SURFACE") for o in scene.objects):
        return
    z = min(max(1.5 / grid.extent[2], 0.02), 0.5)
    viz.add_slice(scene, "Z", z)
    viz.add_legend(scene)


def finish_result(scene, grid):
    results.set_live(scene, None)
    results.save(scene, grid)
    viz.refresh(scene)
    _default_views(scene, grid)


def run_builtin_sync(scene, depsgraph):
    solver, inputs, t_end = build_builtin(scene, depsgraph)
    res = solver.run(t_end, average_from=1.0 - scene.flowlab.average_last)
    grid = make_grid(scene, inputs, res, "BUILTIN", {"time": solver.time, "steps": solver.steps})
    finish_result(scene, grid)
    return grid, solver


def _redraw(context):
    for win in context.window_manager.windows:
        for area in win.screen.areas:
            if area.type in ("VIEW_3D", "PROPERTIES"):
                area.tag_redraw()


# --------------------------------------------------------------- built-in
class FLOWLAB_OT_run_builtin(Operator):
    bl_idname = "flowlab.run_builtin"
    bl_label = "Simulate"
    bl_description = "Run the built-in solver (ESC or Stop to stop it)"

    def execute(self, context):
        scene = context.scene
        st = scene.flowlab
        if scene.name in _jobs:
            self.report({"WARNING"}, "A simulation is already running")
            return {"CANCELLED"}
        try:
            if not interactive():
                _, solver = run_builtin_sync(scene, context.evaluated_depsgraph_get())
                self.report({"INFO"}, f"Finished: {solver.steps} steps")
                return {"FINISHED"}
            solver, inputs, t_end = build_builtin(scene, context.evaluated_depsgraph_get())
        except scene_io.FlowLabError as e:
            self.report({"ERROR"}, str(e))
            return {"CANCELLED"}
        avg_from = 1.0 - st.average_last
        job = {"kind": "BUILTIN", "solver": solver, "inputs": inputs, "t_end": t_end,
               "done": False, "error": None, "result": None, "last_live": time.time()}

        def work():
            try:
                job["result"] = solver.run(t_end, average_from=avg_from)
            except Exception:
                job["error"] = traceback.format_exc()
            finally:
                job["done"] = True

        _jobs[scene.name] = job
        threading.Thread(target=work, daemon=True).start()
        st.running, st.progress = True, 0.0
        st.status = f"Solving {inputs['shape'][0]}×{inputs['shape'][1]}×{inputs['shape'][2]} cells…"
        self._timer = context.window_manager.event_timer_add(0.3, window=context.window)
        context.window_manager.modal_handler_add(self)
        return {"RUNNING_MODAL"}

    def modal(self, context, event):
        scene = context.scene
        job = _jobs.get(scene.name)
        if job is None:
            return self._end(context)
        if event.type == "ESC":
            job["solver"].stop_requested = True
        if event.type != "TIMER":
            return {"PASS_THROUGH"}
        st, s = scene.flowlab, job["solver"]
        st.progress = min(s.time / max(job["t_end"], 1e-9), 1.0)
        st.status = (f"t = {s.time:.1f} / {job['t_end']:.1f} s · step {s.steps} · "
                     f"residual {s.residual:.1e} · CG {s.last_cg_iters}")
        if job["done"]:
            if job["error"]:
                st.status = "Error: see the console"
                print(job["error"])
                self.report({"ERROR"}, job["error"].strip().splitlines()[-1])
            else:
                grid = make_grid(scene, job["inputs"], job["result"], "BUILTIN",
                                 {"time": s.time, "steps": s.steps})
                finish_result(scene, grid)
                st.status = f"Finished in {s.wall_time:.0f} s ({s.steps} steps)"
            return self._end(context)
        if st.live_preview and time.time() - job["last_live"] > 1.5 and s.steps > 0:
            job["last_live"] = time.time()
            results.set_live(scene, make_grid(scene, job["inputs"], s.snapshot(), "BUILTIN"))
            viz.refresh(scene, kinds=("SLICE",))
        _redraw(context)
        return {"PASS_THROUGH"}

    def _end(self, context):
        context.window_manager.event_timer_remove(self._timer)
        scene = context.scene
        _jobs.pop(scene.name, None)
        results.set_live(scene, None)
        scene.flowlab.running = False
        _redraw(context)
        return {"FINISHED"}


class FLOWLAB_OT_stop(Operator):
    bl_idname = "flowlab.stop"
    bl_label = "Stop"
    bl_description = "Stop the running simulation (the built-in solver keeps what it computed)"

    def execute(self, context):
        job = _jobs.get(context.scene.name)
        if job is None:
            context.scene.flowlab.running = False
            return {"CANCELLED"}
        if job["kind"] == "BUILTIN":
            job["solver"].stop_requested = True
        else:
            job["stopped"] = True
            _kill(job["proc"])
        return {"FINISHED"}


# --------------------------------------------------------------- OpenFOAM
def _wsl_path(p):
    m = re.match(r"^([A-Za-z]):[\\/](.*)$", p)
    if not m:
        return p.replace("\\", "/")
    return f"/mnt/{m.group(1).lower()}/{m.group(2).replace(chr(92), '/')}"


def of_command(context, case):
    pr = prefs.get(context)
    bashrc = pr.of_bashrc if pr else ""
    wsl = bool(pr and pr.use_wsl)
    path = _wsl_path(case) if wsl else case
    script = f'cd "{path}" && ./Allrun'
    if bashrc:
        script = f'source "{bashrc}" > /dev/null 2>&1; ' + script
    return (["wsl", "bash", "-lc", script] if wsl else ["bash", "-lc", script])


def _kill(proc):
    if proc.poll() is not None:
        return
    try:
        if sys.platform != "win32":
            os.killpg(proc.pid, signal.SIGTERM)
        else:
            proc.terminate()
    except OSError:
        pass


def write_of_case(scene, depsgraph):
    inputs = scene_io.collect(scene, depsgraph)
    spec = scene_io.case_spec(scene, inputs)
    case = scene_io.default_case_dir(scene)
    files = foam.write_case(case, spec)
    return case, spec, files


def import_of(scene, depsgraph, case):
    inputs = scene_io.collect(scene, depsgraph)
    r = foam.read_results(case)
    axes, origin = inputs["axes"], inputs["origin"]
    pts = (r["C"] - origin) @ axes.T
    values = {"U": r["U"] @ axes.T}
    for k in ("p", "T"):
        if k in r:
            values[k] = r[k]
    solid = scene_io.all_solid(inputs)
    fields = foam.resample(pts, values, inputs["shape"], inputs["h"], solid)
    grid = make_grid(scene, inputs, fields, "OPENFOAM", {"time": r["time"], "case": case})
    finish_result(scene, grid)
    return grid


class FLOWLAB_OT_of_write(Operator):
    bl_idname = "flowlab.of_write"
    bl_label = "Write case"
    bl_description = "Write the OpenFOAM case (blockMesh + snappyHexMesh + foamRun) without running it"

    def execute(self, context):
        try:
            case, spec, files = write_of_case(context.scene, context.evaluated_depsgraph_get())
        except scene_io.FlowLabError as e:
            self.report({"ERROR"}, str(e))
            return {"CANCELLED"}
        nx, ny, nz = spec.cells
        context.scene.flowlab.status = f"Case written: {case}"
        self.report({"INFO"}, f"{len(files)} files, base mesh {nx}×{ny}×{nz} → {case}")
        return {"FINISHED"}


class FLOWLAB_OT_of_run(Operator):
    bl_idname = "flowlab.of_run"
    bl_label = "Run OpenFOAM"
    bl_description = "Write the case, run Allrun in the background and import the results when it ends"

    def execute(self, context):
        scene = context.scene
        st = scene.flowlab
        if scene.name in _jobs:
            self.report({"WARNING"}, "A simulation is already running")
            return {"CANCELLED"}
        try:
            case, spec, _ = write_of_case(scene, context.evaluated_depsgraph_get())
        except scene_io.FlowLabError as e:
            self.report({"ERROR"}, str(e))
            return {"CANCELLED"}
        cmd = of_command(context, case)
        try:
            proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                                    start_new_session=(sys.platform != "win32"))
        except OSError as e:
            self.report({"ERROR"}, f"Could not launch bash/WSL: {e}")
            return {"CANCELLED"}
        job = {"kind": "OPENFOAM", "proc": proc, "case": case, "lines": [], "iters": spec.iterations,
               "stopped": False, "last_log": 0.0}

        def reader():
            for line in proc.stdout:
                job["lines"].append(line.rstrip())

        threading.Thread(target=reader, daemon=True).start()
        _jobs[scene.name] = job
        st.running, st.progress, st.of_residuals = True, 0.0, ""
        st.status = "Launching OpenFOAM…"
        self._timer = context.window_manager.event_timer_add(1.0, window=context.window)
        context.window_manager.modal_handler_add(self)
        return {"RUNNING_MODAL"}

    def modal(self, context, event):
        scene = context.scene
        job = _jobs.get(scene.name)
        if job is None:
            return self._end(context)
        if event.type != "TIMER":
            return {"PASS_THROUGH"}
        st = scene.flowlab
        stage = next((ln for ln in reversed(job["lines"]) if ln.startswith("[FlowLab]")), "")
        log = os.path.join(job["case"], "log.foamRun")
        if os.path.exists(log) and time.time() - job["last_log"] > 2.0:
            job["last_log"] = time.time()
            with open(log, errors="replace") as fh:
                fh.seek(max(os.path.getsize(log) - 400_000, 0))
                t, res = foam.parse_log(fh.read())
            if t is not None:
                st.progress = min(t / max(job["iters"], 1), 1.0)
                st.of_residuals = "  ".join(f"{k} {v[-1]:.1e}" for k, v in sorted(res.items()))
        st.status = stage.replace("[FlowLab] ", "Stage: ") or "Running…"
        rc = job["proc"].poll()
        if rc is not None:
            if job["stopped"]:
                st.status = "Stopped"
            elif rc == 0:
                try:
                    import_of(scene, context.evaluated_depsgraph_get(), job["case"])
                    st.status = "OpenFOAM finished and imported"
                    st.progress = 1.0
                except Exception as e:
                    traceback.print_exc()
                    st.status = f"Import failed: {e}"
            else:
                tail = [ln for ln in job["lines"] if ln.strip()][-3:]
                st.status = "Failed: " + (" | ".join(tail) or f"exit code {rc}")
                self.report({"ERROR"}, st.status)
            return self._end(context)
        _redraw(context)
        return {"PASS_THROUGH"}

    def _end(self, context):
        context.window_manager.event_timer_remove(self._timer)
        _jobs.pop(context.scene.name, None)
        context.scene.flowlab.running = False
        _redraw(context)
        return {"FINISHED"}


class FLOWLAB_OT_of_import(Operator):
    bl_idname = "flowlab.of_import"
    bl_label = "Import results"
    bl_description = "Read the latest time of the OpenFOAM case (ASCII) into the result grid"

    def execute(self, context):
        case = scene_io.default_case_dir(context.scene)
        try:
            grid = import_of(context.scene, context.evaluated_depsgraph_get(), case)
        except (OSError, ValueError, scene_io.FlowLabError) as e:
            self.report({"ERROR"}, str(e))
            return {"CANCELLED"}
        self.report({"INFO"}, f"Imported time {grid.meta.get('time')}")
        return {"FINISHED"}


class FLOWLAB_OT_open_case(Operator):
    bl_idname = "flowlab.open_case"
    bl_label = "Open folder"
    bl_description = "Open the OpenFOAM case folder"

    def execute(self, context):
        case = scene_io.default_case_dir(context.scene)
        if not os.path.isdir(case):
            self.report({"ERROR"}, "The case does not exist yet")
            return {"CANCELLED"}
        bpy.ops.wm.path_open(filepath=case)
        return {"FINISHED"}


CLASSES = (FLOWLAB_OT_run_builtin, FLOWLAB_OT_stop, FLOWLAB_OT_of_write, FLOWLAB_OT_of_run,
           FLOWLAB_OT_of_import, FLOWLAB_OT_open_case)
