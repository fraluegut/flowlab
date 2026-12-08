"""Add-on preferences (OpenFOAM environment)."""
import sys

import bpy
from bpy.props import BoolProperty, StringProperty

ADDON_ID = __package__


class FL_Preferences(bpy.types.AddonPreferences):
    bl_idname = ADDON_ID

    of_bashrc: StringProperty(
        name="OpenFOAM bashrc", default="/opt/openfoam13/etc/bashrc",
        description="Environment script sourced before running (empty if OpenFOAM is already on PATH)")
    use_wsl: BoolProperty(name="Run in WSL", default=sys.platform == "win32",
                          description="Windows: launch OpenFOAM inside WSL")

    def draw(self, context):
        col = self.layout.column()
        col.prop(self, "of_bashrc")
        col.prop(self, "use_wsl")
        col.label(text="Requires OpenFOAM Foundation 11+ (foamRun). Written for v13.", icon="INFO")


def get(context=None):
    context = context or bpy.context
    addon = context.preferences.addons.get(ADDON_ID)
    return addon.preferences if addon else None
