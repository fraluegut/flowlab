"""Helpers for the Blender tests: scene objects, a fake UI layout and operator harnesses."""
import types

import bpy


def box(name, loc, size, select=False):
    """A cube mesh with applied scale, linked to the scene."""
    bpy.ops.mesh.primitive_cube_add(location=loc)
    obj = bpy.context.active_object
    obj.name = name
    obj.scale = (size[0] / 2, size[1] / 2, size[2] / 2)
    bpy.ops.object.transform_apply(scale=True)
    obj.select_set(select)
    return obj


def select_only(*objs):
    for o in bpy.context.scene.objects:
        o.select_set(o in objs)
    if objs:
        bpy.context.view_layer.objects.active = objs[0]


class FakeLayout:
    """Records UILayout calls so panel draw() code can run without a window."""

    def __init__(self, with_progress=True):
        self.calls = []
        self.with_progress = with_progress

    def __getattr__(self, name):
        if name == "progress" and not self.with_progress:
            raise AttributeError(name)

        def call(*args, **kwargs):
            self.calls.append((name, args, kwargs))
            if name in ("column", "row", "box", "grid_flow"):
                return self
            if name == "operator":
                return types.SimpleNamespace()
            return None
        return call

    def texts(self):
        return [kw.get("text", "") for name, _, kw in self.calls if name == "label"]

    def props(self):
        return [args[1] for name, args, _ in self.calls if name == "prop"]

    def operators(self):
        return [args[0] for name, args, _ in self.calls if name == "operator"]


def draw(panel_cls, context=None, with_progress=True):
    layout = FakeLayout(with_progress)
    panel_cls.draw(types.SimpleNamespace(layout=layout), context or bpy.context)
    return layout


class FakeWindowManager:
    def __init__(self):
        self.timers, self.handlers, self.removed = [], [], []
        area = types.SimpleNamespace(type="VIEW_3D", redraws=0)
        area.tag_redraw = lambda: setattr(area, "redraws", area.redraws + 1)
        other = types.SimpleNamespace(type="OUTLINER", tag_redraw=lambda: None)
        self.area = area
        self.windows = [types.SimpleNamespace(screen=types.SimpleNamespace(areas=[area, other]))]

    def event_timer_add(self, step, window=None):
        token = object()
        self.timers.append(token)
        return token

    def event_timer_remove(self, token):
        self.removed.append(token)

    def modal_handler_add(self, op):
        self.handlers.append(op)


def fake_context(scene, **extra):
    ctx = types.SimpleNamespace(scene=scene, window_manager=FakeWindowManager(), window=None,
                                evaluated_depsgraph_get=bpy.context.evaluated_depsgraph_get,
                                preferences=bpy.context.preferences)
    ctx.__dict__.update(extra)
    return ctx


def harness(op_cls, **props):
    """An instance-like object with the operator's methods, a report log and properties."""
    ns = {k: v for k, v in vars(op_cls).items() if callable(v) and not k.startswith("__")}
    obj = type("Harness", (), ns)()
    obj.reports = []
    obj.report = lambda level, msg: obj.reports.append((set(level), msg))
    obj.__dict__.update(props)
    return obj


def event(kind):
    return types.SimpleNamespace(type=kind)


def make_result(scene, shape=(10, 8, 6), h=1.0, origin=(0.0, 0.0, 0.0), thermal=True, block=True, save=True):
    """A synthetic result: uniform wind along local +x, a solid block, T rising with x, p falling."""
    import numpy as np

    from flowlab import results
    from flowlab.core.grid import FieldGrid
    U = np.zeros(shape + (3,), np.float32)
    U[..., 0] = 2.0
    fields = {"U": U, "p": np.linspace(5, -5, shape[0], dtype=np.float32)[:, None, None] * np.ones(shape)}
    if thermal:
        fields["T"] = (20 + np.arange(shape[0], dtype=np.float32))[:, None, None] * np.ones(shape, np.float32)
    solid = np.zeros(shape, bool)
    if block:
        solid[4:6, 3:5, 0:3] = True
        U[solid] = 0.0
    grid = FieldGrid(origin, np.eye(3), h, shape, fields, solid, {"uref": 2.0, "backend": "BUILTIN", "time": 9.5})
    if save:
        results.save(scene, grid)
    return grid
