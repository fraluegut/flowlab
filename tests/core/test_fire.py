"""Wood-burning model: energy, burn-out, emissions and solver heaters."""
import numpy as np
import pytest

from flowlab.core import fire


def test_piece_mass_and_water():
    p = fire.piece("pine", diameter=0.1, length=1.0, count=2, moisture=0.2)
    dry = 500.0 * np.pi * 0.05 ** 2 * 2
    assert p["dry_kg"] == pytest.approx(dry) and p["water_kg"] == pytest.approx(dry * 0.25)
    assert set(fire.WOODS) == {"holm_oak", "oak", "olive", "pine"}


def test_dry_wood_releases_its_heating_value_and_burns_out():
    p = fire.piece("oak", diameter=0.04, length=0.3, count=3, moisture=0.0, ramp=0.0)
    complete = fire.burn([p], t_end=6 * 3600, dt=2.0, co_frac_char=0.0)
    assert complete["E_total_J"] == pytest.approx(18.5e6 * p["dry_kg"], rel=0.005)
    res = fire.burn([p], t_end=6 * 3600, dt=2.0)  # 12 % of the ember carbon only reaches CO
    char_c = p["dry_kg"] * p["y_char"] * fire.C_IN_CHAR
    co_loss = 0.12 * char_c * (fire.H_CHAR / fire.C_IN_CHAR - fire.H_CO)
    assert res["E_total_J"] == pytest.approx(complete["E_total_J"] - co_loss, rel=0.005)
    assert res["m_wood"][-1] == 0.0 and res["m_char"][-1] == 0.0  # everything burnt, embers out
    assert res["P_flame"].max() > 0 and res["P_char"].max() > 0
    t_flame = res["t"][np.flatnonzero(res["P_flame"] > 0)[-1]]
    t_char = res["t"][np.flatnonzero(res["P_char"] > 0)[-1]]
    assert t_char > t_flame  # embers outlive the flames
    assert res["co_char"].sum() > res["co_flame"].sum()  # CO mostly comes from the embers


def test_moisture_costs_energy_and_loads_enter_later():
    dry = fire.burn([fire.piece("holm_oak", 0.05, 0.3, moisture=0.0)], t_end=5000, dt=5.0)
    wet = fire.burn([fire.piece("holm_oak", 0.05, 0.3, moisture=0.3)], t_end=5000, dt=5.0)
    assert wet["E_total_J"] < dry["E_total_J"]
    late = fire.burn([fire.piece("olive", 0.05, 0.3, t_in=600.0)], t_end=900, dt=10.0)
    assert late["P_flame"][late["t"] < 600].max() == 0.0 and late["m_wood"][0] == pytest.approx(
        late["wood_kg"])


def test_heaters_for_the_solver():
    res = fire.burn([fire.piece("pine", 0.03, 0.3, count=4, moisture=0.1, ramp=30)], t_end=4000, dt=2.0)
    mask = np.ones((2, 2, 2), bool)
    flames, embers = fire.heaters(res, mask, every=60.0)
    assert (flames["name"], embers["name"]) == ("flames", "embers")
    assert flames["mode"] == "POWER" and flames["value"] == pytest.approx(res["P_flame"].max())
    assert flames["schedule"][1][0] == 60.0 and "soot" in flames["emissions"]
    assert set(embers["emissions"]) == {"co2", "co"} and embers["radiant_fraction"] == 0.5
    nothing = dict(res, P_char=np.zeros_like(res["P_char"]))
    assert [h["name"] for h in fire.heaters(nothing, mask)] == ["flames"]
