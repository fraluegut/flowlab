import bpy
from bpy.props import BoolProperty, EnumProperty, FloatProperty, IntProperty, PointerProperty, StringProperty
from bpy.types import PropertyGroup

from .core import colormap
from .core.grid import FIELD_ITEMS
from .core.weather import Z0_PRESETS

ROLE_ITEMS = [
    ("NONE", "None", "Not part of the simulation", "BLANK1", 0),
    ("OBSTACLE", "Obstacle", "Solid: building, furniture, terrain…", "MESH_CUBE", 1),
    ("HEATER", "Heat source", "Solid with a fixed temperature or power", "LIGHT_SUN", 2),
    ("FAN", "Fan", "Volume that drives air (fan, supply vent)", "FORCE_WIND", 3),
    ("PROBE", "Probe", "Measurement point", "EMPTY_SINGLE_ARROW", 4),
]
BC_ITEMS = [
    ("INLET", "Inlet", "Wind inflow with a velocity profile"),
    ("OUTLET", "Outlet", "Outflow at ambient pressure"),
    ("WALL", "Wall", "No-slip wall (ground, walls)"),
    ("SLIP", "Slip", "Frictionless boundary (sky, far sides)"),
]
AXIS_ITEMS = [("X", "X", "Normal to the local X axis of the domain"),
              ("Y", "Y", "Normal to the local Y axis of the domain"),
              ("Z", "Z", "Horizontal (normal to Z)")]
FAN_AXIS_ITEMS = [("POS_X", "+X", ""), ("NEG_X", "-X", ""), ("POS_Y", "+Y", ""),
                  ("NEG_Y", "-Y", ""), ("POS_Z", "+Z", ""), ("NEG_Z", "-Z", "")]
FACES = ("xmin", "xmax", "ymin", "ymax", "zmin", "zmax")


def _refresh(self, context):
    from . import viz
    viz.refresh(context.scene)


def _rebuild_viz(self, context):
    from . import viz
    obj = self.id_data
    viz.rebuild_object(context.scene, obj)


def _z0_preset(self, context):
    self.z0 = float(self.z0_preset)


class FL_ObjectProps(PropertyGroup):
    role: EnumProperty(name="Role", items=ROLE_ITEMS, default="NONE")
    closed: BoolProperty(
        name="Closed volume", default=True,
        description="Fill the interior (closed mesh). Disable for thin surfaces")
    heat_mode: EnumProperty(name="Mode", items=[
        ("TEMP", "Temperature", "Surface at a fixed temperature"),
        ("POWER", "Power", "Total heat output")], default="TEMP")
    temperature: FloatProperty(name="Temperature", default=45.0, min=-50, max=1500, unit="NONE",
                               description="Surface temperature (°C)")
    power: FloatProperty(name="Power (W)", default=1000.0, min=0.0, soft_max=1e5)
    fan_speed: FloatProperty(name="Speed (m/s)", default=3.0, min=0.0, soft_max=30.0)
    fan_axis: EnumProperty(name="Direction", items=FAN_AXIS_ITEMS, default="POS_Z",
                           description="Local object axis the fan blows towards")
    refine_level: IntProperty(name="Refinement", default=2, min=0, max=6,
                              description="Surface refinement level (snappyHexMesh)")


class FL_VizProps(PropertyGroup):
    kind: EnumProperty(items=[("NONE", "", ""), ("SLICE", "Slice", ""), ("STREAM", "Streamlines", ""),
                              ("ARROWS", "Arrows", ""), ("SURFACE", "Surface map", ""),
                              ("LEGEND", "Legend", ""), ("ROSE", "Wind rose", "")], default="NONE")
    axis: EnumProperty(name="Axis", items=AXIS_ITEMS, default="Z", update=_rebuild_viz)
    position: FloatProperty(name="Position", default=0.1, min=0.0, max=1.0, subtype="FACTOR",
                            update=_rebuild_viz, description="Relative position inside the domain")
    source: StringProperty()


class FL_SceneProps(PropertyGroup):
    domain: PointerProperty(name="Domain", type=bpy.types.Object)
    domain_preset: EnumProperty(name="Size", items=[
        ("URBAN", "Outdoor (COST 732)", "5H upstream, 15H downstream, 5H sides and top"),
        ("COMPACT", "Outdoor (compact)", "3H / 8H / 3H: quick preview"),
        ("FIT", "Indoor (fitted)", "Box fitted to the selection: closed room"),
    ], default="COMPACT")
    align_to_wind: BoolProperty(name="Align to wind", default=True,
                                description="Point the domain X axis in the wind direction")
    show_bc: BoolProperty(name="Boundaries", default=False)
    bc_xmin: EnumProperty(name="X-", items=BC_ITEMS, default="INLET")
    bc_xmax: EnumProperty(name="X+", items=BC_ITEMS, default="OUTLET")
    bc_ymin: EnumProperty(name="Y-", items=BC_ITEMS, default="SLIP")
    bc_ymax: EnumProperty(name="Y+", items=BC_ITEMS, default="SLIP")
    bc_zmin: EnumProperty(name="Ground", items=BC_ITEMS, default="WALL")
    bc_zmax: EnumProperty(name="Top", items=BC_ITEMS, default="SLIP")

    # wind / climate
    wind_dir: FloatProperty(name="Direction (from)", default=270.0, min=0.0, max=360.0,
                            description="Where the wind comes from, degrees clockwise from north (+Y)")
    wind_speed: FloatProperty(name="Reference speed", default=5.0, min=0.0, soft_max=40.0,
                              description="Speed at the reference height (m/s)")
    ref_height: FloatProperty(name="Reference height", default=10.0, min=0.1, unit="LENGTH")
    profile: EnumProperty(name="Profile", items=[
        ("LOG", "Logarithmic", "Neutral atmospheric boundary layer"),
        ("POWER", "Power law", "Power law U·(z/zref)^α"),
        ("UNIFORM", "Uniform", "Constant speed with height")], default="LOG")
    z0_preset: EnumProperty(name="Terrain", items=Z0_PRESETS, default="0.5", update=_z0_preset)
    z0: FloatProperty(name="z0", default=0.5, min=1e-5, max=5.0, precision=4,
                      description="Aerodynamic roughness length (m)")
    alpha: FloatProperty(name="α", default=0.22, min=0.05, max=0.6)
    thermal: BoolProperty(name="Thermal", default=False,
                          description="Solve temperature and buoyancy (warm air rises)")
    ambient_temp: FloatProperty(name="Ambient T (°C)", default=20.0, min=-50, max=60)

    weather_path: StringProperty(name="File", subtype="FILE_PATH",
                                 options={"PATH_SUPPORTS_BLEND_RELATIVE"},
                                 description="EPW weather file or CSV with wind data")
    month_from: IntProperty(name="Month from", default=1, min=1, max=12)
    month_to: IntProperty(name="to", default=12, min=1, max=12)
    hour_from: IntProperty(name="Hour from", default=0, min=0, max=24)
    hour_to: IntProperty(name="to", default=24, min=0, max=24)
    weather_info: StringProperty()
    w_records: IntProperty()
    w_prev_dir: FloatProperty()
    w_prev_freq: FloatProperty()
    w_prev_speed: FloatProperty()
    w_mean_speed: FloatProperty()
    w_p90: FloatProperty()
    w_mean_temp: FloatProperty()
    w_max_temp: FloatProperty()

    # solver
    backend: EnumProperty(name="Backend", items=[
        ("BUILTIN", "Fast (built-in)", "Built-in numpy solver: seconds to minutes, indicative"),
        ("OPENFOAM", "OpenFOAM", "Full RANS case for OpenFOAM Foundation 11+")], default="BUILTIN")
    resolution: IntProperty(name="Resolution", default=64, min=16, max=256,
                            description="Cells along the longest side of the domain")
    flow_throughs: FloatProperty(name="Flow-throughs", default=3.0, min=0.5, max=20,
                                 description="Simulated time = flow-throughs × length / speed")
    duration: FloatProperty(name="Duration (s)", default=120.0, min=1.0,
                            description="Simulated time when there is no wind inlet")
    cfl: FloatProperty(name="CFL", default=1.5, min=0.2, max=4.0)
    mixing: FloatProperty(name="Turbulent mixing", default=0.02, min=0.0, max=5.0, precision=3,
                          description="Turbulent viscosity / diffusivity (m²/s)")
    average_last: FloatProperty(name="Average last", default=0.3, min=0.0, max=0.9, subtype="FACTOR")
    live_preview: BoolProperty(name="Live preview", default=True,
                               description="Update slices while the solver runs")
    running: BoolProperty(default=False)
    progress: FloatProperty(default=0.0, subtype="FACTOR")
    status: StringProperty(default="")
    results_path: StringProperty(name="Results", subtype="FILE_PATH",
                                options={"PATH_SUPPORTS_BLEND_RELATIVE"})

    of_case_dir: StringProperty(name="Case folder", subtype="DIR_PATH",
                                options={"PATH_SUPPORTS_BLEND_RELATIVE"},
                                description="Empty = next to the .blend (flowlab_openfoam)")
    of_cell_size: FloatProperty(name="Base cell", default=0.0, min=0.0, unit="LENGTH",
                                description="blockMesh cell size (0 = from resolution)")
    of_iterations: IntProperty(name="Iterations", default=500, min=10, max=100000)
    of_turbulence: EnumProperty(name="Turbulence", items=[
        ("kEpsilon", "k-ε", ""), ("realizableKE", "Realizable k-ε", ""),
        ("kOmegaSST", "k-ω SST", "")], default="realizableKE")
    of_nprocs: IntProperty(name="Processors", default=1, min=1, max=256)
    of_residuals: StringProperty(default="")

    # visualisation
    field: EnumProperty(name="Field", items=FIELD_ITEMS, default="SPEED", update=_refresh)
    cmap: EnumProperty(name="Colormap", items=colormap.ITEMS, default="TURBO", update=_refresh)
    auto_range: BoolProperty(name="Auto range", default=True, update=_refresh)
    vmin: FloatProperty(name="Min", default=0.0, update=_refresh)
    vmax: FloatProperty(name="Max", default=5.0, update=_refresh)
    slice_axis: EnumProperty(name="Axis", items=AXIS_ITEMS, default="Z")
    slice_pos: FloatProperty(name="Position", default=0.1, min=0, max=1, subtype="FACTOR")
    stream_count: IntProperty(name="Lines", default=60, min=1, max=2000)
    stream_source: EnumProperty(name="Seeds", items=[
        ("INLET", "Inlet", "Grid of seeds on the inlet face"),
        ("SELECTED", "Selected object", "Vertices of the active object as seeds"),
        ("RANDOM", "Random", "Seeds scattered through the air of the domain")], default="INLET")
    stream_height: FloatProperty(name="Max height", default=0.5, min=0.01, max=1.0, subtype="FACTOR",
                                 description="Fraction of the domain height that gets seeds")
    stream_radius: FloatProperty(name="Thickness", default=0.15, min=0.0, max=2.0,
                                 description="Tube radius in cells")
    arrow_spacing: IntProperty(name="Spacing", default=2, min=1, max=20, description="Every N cells")
    arrow_size: FloatProperty(name="Size", default=1.5, min=0.1, max=10, description="Length in cells")


CLASSES = (FL_ObjectProps, FL_VizProps, FL_SceneProps)


def register():
    for c in CLASSES:
        bpy.utils.register_class(c)
    bpy.types.Object.flowlab = PointerProperty(type=FL_ObjectProps)
    bpy.types.Object.flowlab_viz = PointerProperty(type=FL_VizProps)
    bpy.types.Scene.flowlab = PointerProperty(type=FL_SceneProps)


def unregister():
    del bpy.types.Scene.flowlab
    del bpy.types.Object.flowlab_viz
    del bpy.types.Object.flowlab
    for c in reversed(CLASSES):
        bpy.utils.unregister_class(c)
