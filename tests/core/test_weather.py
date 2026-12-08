"""Weather files, wind statistics and wind profiles."""
import math

import numpy as np
import pytest

from flowlab.core import weather


def write_epw(path, rows=48, location=True):
    hdr = ["LOCATION,Madrid,-,ESP,IWEC,082210,40.45,-3.55,1.0,582.0" if location else "X"] + ["X"] * 7
    lines = []
    for i in range(rows):
        r = ["2005", "1", str(1 + i // 24), str(1 + i % 24), "60", "x", "10.5", "2", "60", "95000"]
        r += ["0"] * 10 + ["225", "4.2"] + ["0"] * 13
        lines.append(",".join(r))
    lines.append(lines[-1].replace(",225,4.2,", ",999,999,").replace(",10.5,", ",99.9,"))  # missing values
    path.write_text("\n".join(hdr + lines) + "\n\n")
    return str(path)


def test_profiles():
    z = np.array([0.0, 10.0, 50.0])
    assert np.allclose(weather.wind_profile(z, "UNIFORM", 5.0), 5.0)
    p = weather.wind_profile(z, "POWER", 5.0, 10.0, alpha=0.2)
    assert p[1] == pytest.approx(5.0) and p[2] == pytest.approx(5.0 * 5 ** 0.2) and p[0] > 0
    log = weather.wind_profile(z, "LOG", 5.0, 10.0, 0.5)
    assert log[0] == 0.0 and log[1] == pytest.approx(5.0) and log[2] > 5.0
    assert np.isfinite(weather.wind_profile(z, "LOG", 5.0, 10.0, 0.0)).all()  # z0 is clamped


def test_flow_vector_uses_the_meteorological_convention():
    assert np.allclose(weather.flow_vector(270), (1.0, 0.0))  # from the west, towards +X (east)
    assert np.allclose(weather.flow_vector(0), (0.0, -1.0))   # from the north, towards -Y


def test_epw(tmp_path):
    data = weather.load(write_epw(tmp_path / "x.epw"))
    assert data["meta"]["city"] == "Madrid" and data["meta"]["elevation"] == 582.0
    assert len(data["wspd"]) == 49 and np.isnan(data["wspd"][-1]) and np.isnan(data["wdir"][-1])
    assert np.isnan(data["temp"][-1])
    s = weather.summary(data, weather.select(data, 1, 1, 8, 20))
    assert s["records"] == 24 and s["prevailing_dir"] == pytest.approx(225)
    assert weather.load(write_epw(tmp_path / "y.EPW", location=False))["meta"] == {}


def test_csv_with_semicolons_and_decimal_commas(tmp_path):
    p = tmp_path / "w.csv"
    rows = ["month;hour;wind_direction;wind_speed;temperature"]
    rows += [f"{1 + i % 12};{i % 24};{270 if i % 4 else 90};{3 + i % 5},5;12,5" for i in range(200)]
    rows.append("1;1;bad;;")
    p.write_text("\n".join(rows) + "\n")
    data = weather.load(str(p))
    s = weather.summary(data, weather.select(data))
    assert s["records"] == 200 and s["prevailing_dir"] == pytest.approx(270)
    assert s["mean_temp"] == pytest.approx(12.5) and s["max_temp"] == pytest.approx(12.5)


def test_csv_aliases_without_month_hour_or_temperature(tmp_path):
    p = tmp_path / "w.csv"
    p.write_text("Dirección,Velocidad\n" + "\n".join(f"{i * 10 % 360},{i % 6}" for i in range(100)))
    data = weather.load(str(p))
    assert np.isnan(data["month"]).all() and np.isnan(data["temp"]).all()
    s = weather.summary(data, weather.select(data, 11, 2, 22, 4))  # wrapping windows keep NaN times
    assert s["records"] == 100 and math.isnan(s["mean_temp"]) and math.isnan(s["max_temp"])


def test_csv_dialect_fallback_and_missing_columns(tmp_path):
    p = tmp_path / "one.csv"
    p.write_text("wind_speed\n3\n")
    with pytest.raises(ValueError, match="wind direction"):
        weather.load(str(p))


def test_select_wrapping_windows():
    data = {"month": np.array([1.0, 6.0, 12.0]), "hour": np.array([1.0, 12.0, 23.0]),
            "wdir": np.array([0.0, 90.0, 180.0]), "wspd": np.array([1.0, 2.0, np.nan])}
    assert list(weather.select(data, 11, 2)) == [True, False, False]  # December has NaN speed
    assert list(weather.select(data, 1, 12, 22, 2)) == [True, False, False]


def test_rose_and_summary_edge_cases():
    table, calm = weather.wind_rose([0, 90, 0, 45], [5, 0.1, 12, 3])
    assert table.shape == (16, len(weather.SPEED_BINS) - 1)
    assert calm == pytest.approx(0.25) and table.sum() == pytest.approx(0.75)
    data = {"wdir": np.array([90.0]), "wspd": np.array([0.2]), "temp": np.array([np.nan])}
    s = weather.summary(data, np.array([True]))  # only a calm record, outside the (empty) top sector
    assert s["prevailing_speed"] == 0.0 and s["calm"] == 1.0
    assert weather.summary(data, np.array([False])) is None
