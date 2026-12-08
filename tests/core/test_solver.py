"""Built-in solver: flow, buoyancy, fans, energy and scalar budgets, rock conduction."""
import numpy as np
import pytest

from flowlab.core import weather
from flowlab.core.solver import CP, RHO, GridSolver

WIND = {"xmin": "INLET", "xmax": "OUTLET", "ymin": "SLIP", "ymax": "SLIP",
        "zmin": "WALL", "zmax": "SLIP"}
WALLS = dict.fromkeys(WIND, "WALL")


def test_channel_divergence_free():
    sh, h = (40, 16, 12), 1.0
    solid = np.zeros(sh, bool)
    solid[12:16, 6:10, 0:5] = True  # block on the ground
    s = GridSolver(sh, h, solid, WIND,
                   inlet_profile=lambda z: weather.wind_profile(z, "LOG", 5.0, 10.0, 0.1),
                   uref=5.0)
    res = s.run(t_end=3 * sh[0] * h / 5.0)
    div = np.abs(s.divergence()).max()
    assert div < 1e-2, div
    U = res["U"]
    # wake behind the block is slower than free stream at same height
    wake = np.linalg.norm(U[18:22, 7:9, 2], axis=-1).mean()
    free = np.linalg.norm(U[18:22, 1:3, 2], axis=-1).mean()
    assert wake < 0.7 * free
    # mass conservation inlet vs outlet
    qin, qout = s.vel[0][0].sum(), s.vel[0][-1].sum()
    assert abs(qin - qout) / qin < 0.02, (qin, qout)


def test_heater_plume():
    sh, h = (16, 16, 16), 0.25
    solid = np.zeros(sh, bool)
    heater = np.zeros(sh, bool)
    heater[6:10, 6:10, 0:2] = True
    walls = WALLS
    s = GridSolver(sh, h, solid, walls, thermal=True, t_amb=20.0,
                   heaters=[{"mask": heater, "mode": "TEMP", "value": 60.0}], mixing=0.005)
    res = s.run(t_end=20.0)
    w_above = res["U"][7:9, 7:9, 4:10, 2].mean()
    t_above = res["T"][7:9, 7:9, 4:10].mean()
    assert w_above > 0.05 and t_above > 20.5


def test_fan():
    sh, h = (24, 12, 12), 0.25
    fan = np.zeros(sh, bool)
    fan[4:6, 4:8, 4:8] = True
    walls = WALLS
    s = GridSolver(sh, h, np.zeros(sh, bool), walls, fans=[{"mask": fan, "velocity": (3.0, 0, 0)}])
    res = s.run(t_end=6.0)
    jet = res["U"][10, 5:7, 5:7, 0].mean()
    assert jet > 0.5


def test_energy_conservation():
    sh, h = (16, 12, 10), 0.25
    heat = np.zeros(sh, bool)
    heat[7:9, 5:7, 2:3] = True
    walls = WALLS
    s = GridSolver(sh, h, np.zeros(sh, bool), walls, thermal=True, t_amb=20.0,
                   heaters=[{"mask": heat, "mode": "POWER", "value": 1000.0}], mixing=0.003)
    while s.time < 20:
        s.step()
    E = float(((s.T - 20) * s.fluid).sum()) * h ** 3 * RHO * CP
    assert abs(E / (1000.0 * s.time) - 1) < 0.01, E / (1000.0 * s.time)


def test_heaters_sharing_cells_both_heat():
    """Two heaters on the same cells (flames + embers) must both release their power."""
    sh, h = (16, 12, 10), 0.25
    heat = np.zeros(sh, bool)
    heat[7:9, 5:7, 2:3] = True
    walls = WALLS
    s = GridSolver(sh, h, np.zeros(sh, bool), walls, thermal=True, t_amb=20.0,
                   heaters=[{"mask": heat, "mode": "POWER", "value": 600.0},
                            {"mask": heat, "mode": "POWER", "value": 400.0}], mixing=0.003)
    while s.time < 20:
        s.step()
    E = float(((s.T - 20) * s.fluid).sum()) * h ** 3 * RHO * CP
    assert abs(E / (1000.0 * s.time) - 1) < 0.01, E / (1000.0 * s.time)


def test_scalar_budget_with_opening():
    """Emitted mass = mass in the air + mass that left through the opening."""
    sh, h = (24, 8, 10), 0.5
    solid = np.zeros(sh, bool)
    fire = np.zeros(sh, bool)
    fire[3:5, 3:5, 0:1] = True
    opening = np.zeros(sh, bool)
    opening[-2:, :, 6:] = True  # window high on the far wall
    walls = WALLS
    s = GridSolver(sh, h, solid, walls, thermal=True, t_amb=10.0, mixing=0.01,
                   heaters=[{"mask": fire, "mode": "POWER", "value": 5000.0,
                             "emissions": {"co2": 3e-4}}],
                   openings=[{"mask": opening}], scalars={"co2": {"background": 0.0}})
    while s.time < 60:
        s.step()
    inside = s.total("co2")
    emitted = 3e-4 * s.time
    left = emitted - inside
    assert abs(s.budget["co2"] - inside) / emitted < 0.02
    assert left > 0  # smoke escapes through the window


def test_wall_heat_exchange():
    """Warm air in a cold-walled box loses exactly the heat the walls take (Newton)."""
    sh, h = (10, 10, 10), 0.3
    walls = WALLS
    s = GridSolver(sh, h, np.zeros(sh, bool), walls, thermal=True, t_amb=10.0, t_init=20.0,
                   wall_temp=10.0, wall_htc=4.0, mixing=0.01)
    E0 = s.total("T")
    while s.time < 30:
        s.step()
    E1 = s.total("T")
    assert E1 < E0
    assert abs((E1 - E0) - s.budget["wall_heat_J"]) / abs(E1 - E0) < 0.02


def test_rock_conduction_semi_infinite():
    """Constant flux into a semi-infinite solid: dTs = 2 q sqrt(t / pi) / e, e = sqrt(k rho c)."""
    sh, h = (6, 6, 6), 0.5
    solid = np.ones(sh, bool)
    solid[2:4, 2:4, 2:4] = False
    s = GridSolver(sh, h, solid, {}, thermal=True, t_amb=10.0, wall_temp=10.0, wall_htc=0.0,
                   rock={"k": 2.0, "rho_c": 2.3e6, "depth": 3.0, "nodes": 30, "first": 0.001})
    q, t = 100.0, 6 * 3600.0
    n = 720
    for _ in range(n):
        s._rock_step(t / n, np.full(s.rock["cells"].size, q))
    dTs = s.rock["T"][0, 0] - 10.0
    exact = 2 * q * np.sqrt(t / np.pi) / np.sqrt(2.0 * 2.3e6)
    assert abs(dTs / exact - 1) < 0.03, (dTs, exact)
    # energy stored = q * t
    E = float((s.rock["T"][0] - 10.0) @ s.rock["dz"]) * 2.3e6
    assert abs(E / (q * t) - 1) < 0.01, E / (q * t)


def test_energy_air_plus_rock_with_les_and_radiation():
    """Heater power (incl. a radiant share and a schedule) = air + rock energy."""
    sh, h = (16, 12, 10), 0.25
    heat = np.zeros(sh, bool)
    heat[7:9, 5:7, 0:1] = True
    sched = [(0, 0.0), (10, 2000.0), (30, 500.0)]
    s = GridSolver(sh, h, np.zeros(sh, bool), WALLS, thermal=True, t_amb=20.0,
                   heaters=[{"mask": heat, "mode": "POWER", "value": 1000.0, "schedule": sched,
                             "radiant_fraction": 0.3}],
                   mixing=0.001, wall_temp=20.0, wall_htc=5.0, advection="BFECC", turbulence="smagorinsky",
                   rock={"k": 2.0, "rho_c": 2.3e6, "depth": 1.0, "nodes": 10})
    E_in = 0.0
    while s.time < 30:
        t0 = s.time
        dt = s.step()
        E_in += s.heater_power(s.heaters[0], t0 + 0.5 * dt) * dt
    E_air = float(((s.T - 20) * s.fluid).sum()) * h ** 3 * RHO * CP
    E_rock = float(((s.rock["T"] - 20.0) @ s.rock["dz"] * s.rock["area"]).sum()) * 2.3e6
    assert abs((E_air + E_rock) / E_in - 1) < 0.01, (E_air, E_rock, E_in)
    assert E_rock > 0.25 * E_in  # radiant share + convection went into the rock
    assert np.isfinite(s.T).all() and float(np.abs(s.vel[2]).max()) < 5


# ------------------------------------------------------------ edge cases
def closed_box(sh=(8, 8, 8)):
    return np.zeros(sh, bool), WALLS


def test_empty_masks_are_ignored():
    solid, walls = closed_box()
    empty = np.zeros(solid.shape, bool)
    s = GridSolver(solid.shape, 0.5, solid, walls, thermal=True,
                   heaters=[{"mask": empty, "mode": "TEMP", "value": 50.0}],
                   fans=[{"mask": empty, "velocity": (1, 0, 0)}], openings=[{"mask": empty}])
    assert s.heaters == [] and s.fans == [] and s.openings == []
    s.step()
    assert np.allclose(s.snapshot()["T"], 20.0)


def test_closed_room_at_rest_and_the_cg_iteration_cap():
    solid, walls = closed_box()
    s = GridSolver(solid.shape, 0.5, solid, walls)
    s.step()  # nothing drives the flow: the pressure solve stops at once
    assert s.last_cg_iters == 1 and np.abs(s.snapshot()["U"]).max() == 0.0
    fan = np.zeros(solid.shape, bool)
    fan[3:5, 3:5, 3:5] = True
    s = GridSolver(solid.shape, 0.5, solid, walls, fans=[{"mask": fan, "velocity": (2, 0, 0)}], cg_maxit=2,
                   cg_tol=1e-12)
    s.step()
    assert s.last_cg_iters == 2


def test_single_enclosed_cell_has_no_pressure_equation():
    solid = np.ones((3, 3, 3), bool)
    solid[1, 1, 1] = False
    s = GridSolver(solid.shape, 1.0, solid, WALLS)
    s.step()
    assert s.nc == 1 and np.abs(s.divergence()).max() == 0.0


def test_scalars_enter_with_the_wind_and_start_from_initial_values():
    sh = (16, 6, 6)
    ini = np.full(sh, 2.0, np.float32)
    s = GridSolver(sh, 1.0, np.zeros(sh, bool), WIND, inlet_profile=lambda z: np.full_like(z, 3.0), uref=3.0,
                   scalars={"dust": {"background": 1.0, "initial": ini}, "tracer": {"initial": 5.0}},
                   mixing=0.0)
    for _ in range(40):
        s.step()
    snap = s.snapshot()
    assert snap["dust"][1, 3, 3] == pytest.approx(1.0, abs=1e-3)  # fresh inlet air carries the background
    assert snap["tracer"].max() < 5.0 and set(snap) == {"U", "p", "dust", "tracer"}


def test_schedules_emissions_without_a_scalar_and_strong_mixing():
    solid, walls = closed_box()
    heat = np.zeros(solid.shape, bool)
    heat[3:5, 3:5, 0] = True
    s = GridSolver(solid.shape, 0.5, solid, walls, thermal=True, mixing=5.0,
                   heaters=[{"mask": heat, "mode": "POWER", "value": 100.0, "schedule": lambda t: 50.0 + t,
                             "emissions": {"co": 1e-5}}])
    assert s.heater_power(s.heaters[0], 10.0) == 60.0
    s.step()
    assert "co" not in s.budget and s.total("T") > 0  # emissions of an unknown scalar are dropped
    assert s.rock_surface is None


def test_rock_without_radiation_and_rock_surface():
    solid, walls = closed_box()
    solid[:, :, 0] = True
    heat = np.zeros(solid.shape, bool)
    heat[3:5, 3:5, 1] = True
    s = GridSolver(solid.shape, 0.5, solid, walls, thermal=True, t_amb=10.0, wall_temp=10.0, wall_htc=5.0,
                   heaters=[{"mask": heat, "mode": "POWER", "value": 500.0}],
                   rock={"k": 2.0, "rho_c": 2e6, "depth": 1.0, "nodes": 5})
    assert s.heaters[0]["rad_w"] is None
    for _ in range(5):
        s.step()
    cells, temps = s.rock_surface
    assert len(cells) == len(temps) and temps.max() > 10.0


def test_run_callback_averaging_and_stop():
    solid, walls = closed_box()
    fan = np.zeros(solid.shape, bool)
    fan[3:5, 3:5, 3:5] = True
    s = GridSolver(solid.shape, 0.5, solid, walls, fans=[{"mask": fan, "velocity": (1, 0, 0)}])
    assert set(s.averaged()) == {"U", "p"}  # before any step: the instantaneous fields
    calls = []
    res = s.run(100.0, average_from=0.0, callback=lambda solver: calls.append(solver.steps) or len(calls) == 3)
    assert calls == [1, 2, 3] and res["U"].shape == solid.shape + (3,)
    s.stop_requested = True
    steps = s.steps
    s.run(200.0)
    assert s.steps == steps and s.wall_time >= 0.0


def test_gpu_detection_without_cupy(monkeypatch):
    import sys

    from flowlab.core import solver
    monkeypatch.setitem(sys.modules, "cupy", None)  # import fails
    assert solver.gpu_available() is False
    s = GridSolver((4, 4, 4), 1.0, np.zeros((4, 4, 4), bool), WALLS, device="auto")
    assert s.device == "cpu"


def test_temperature_heaters_have_no_power():
    solid, walls = closed_box()
    heat = np.zeros(solid.shape, bool)
    heat[0, 0, 0] = True
    s = GridSolver(solid.shape, 0.5, solid, walls, thermal=True,
                   heaters=[{"mask": heat, "mode": "TEMP", "value": 50.0}])
    assert s.heater_power(s.heaters[0]) == 0.0
