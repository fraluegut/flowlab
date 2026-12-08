"""Result visualisation operators."""
from bpy.types import Operator

from . import results, viz


class _NeedsResults:
    @classmethod
    def poll(cls, context):
        return results.get(context.scene) is not None


class FLOWLAB_OT_add_slice(_NeedsResults, Operator):
    bl_idname = "flowlab.add_slice"
    bl_label = "Slice"
    bl_description = "Plane coloured by the chosen field. Drag 'Position' in the panel to move it"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        st = context.scene.flowlab
        obj = viz.add_slice(context.scene, st.slice_axis, st.slice_pos)
        _select(context, obj)
        return {"FINISHED"}


class FLOWLAB_OT_add_arrows(_NeedsResults, Operator):
    bl_idname = "flowlab.add_arrows"
    bl_label = "Arrows"
    bl_description = "Velocity vectors on a plane"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        st = context.scene.flowlab
        obj = viz.add_arrows(context.scene, st.slice_axis, st.slice_pos)
        _select(context, obj)
        return {"FINISHED"}


class FLOWLAB_OT_add_streamlines(_NeedsResults, Operator):
    bl_idname = "flowlab.add_streamlines"
    bl_label = "Streamlines"
    bl_description = "Trace streamlines (tubes with pulses animated by frame)"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        obj = viz.add_streamlines(context.scene, context.active_object)
        if obj is None:
            self.report({"WARNING"}, "No valid streamline (seeds inside solids or no velocity?)")
            return {"CANCELLED"}
        _select(context, obj)
        return {"FINISHED"}


class FLOWLAB_OT_surface_map(_NeedsResults, Operator):
    bl_idname = "flowlab.surface_map"
    bl_label = "Surface map"
    bl_description = "Colour a copy of the selected objects with the field next to their surface"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        dg = context.evaluated_depsgraph_get()
        srcs = [o for o in context.selected_objects if o.type == "MESH" and o.flowlab_viz.kind == "NONE"
                and o != context.scene.flowlab.domain]
        if not srcs:
            self.report({"ERROR"}, "Select one or more mesh objects")
            return {"CANCELLED"}
        for o in srcs:
            viz.add_surface_map(context.scene, o, dg)
        return {"FINISHED"}


class FLOWLAB_OT_legend(_NeedsResults, Operator):
    bl_idname = "flowlab.legend"
    bl_label = "Legend"
    bl_description = "Colour bar with the current range"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        viz.add_legend(context.scene)
        return {"FINISHED"}


class FLOWLAB_OT_refresh(_NeedsResults, Operator):
    bl_idname = "flowlab.refresh"
    bl_label = "Refresh"
    bl_description = "Recompute colours and geometry of every visualisation"

    def execute(self, context):
        viz.refresh(context.scene)
        return {"FINISHED"}


class FLOWLAB_OT_clear(Operator):
    bl_idname = "flowlab.clear"
    bl_label = "Clear visualisations"
    bl_description = "Delete slices, streamlines, arrows, maps and legend (results are kept)"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        viz.clear(context.scene)
        return {"FINISHED"}


def _select(context, obj):
    for o in context.selected_objects:
        o.select_set(False)
    obj.select_set(True)
    context.view_layer.objects.active = obj


CLASSES = (FLOWLAB_OT_add_slice, FLOWLAB_OT_add_arrows, FLOWLAB_OT_add_streamlines,
           FLOWLAB_OT_surface_map, FLOWLAB_OT_legend, FLOWLAB_OT_refresh, FLOWLAB_OT_clear)
