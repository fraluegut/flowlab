"""Weather operators: analyse a file, apply a scenario, draw the wind rose."""
import os

import bpy
import numpy as np
import pytest
from helpers import box, select_only

from flowlab import ops_weather


def write_csv(path, n=500):
    with open(path, "w") as fh:
        fh.write("month,hour,wind_direction,wind_speed,temperature\n")
        for i in range(n):
            fh.write(f"{1 + i % 12},{i % 24},{(200 + 30 * np.sin(i)) % 360:.0f},{2 + i % 7},{10 + i % 15}\n")
    return str(path)


def test_analyse_apply_and_rose(scene, tmp_path):
    st = scene.flowlab
    st.weather_path = write_csv(tmp_path / "w.csv")
    assert bpy.ops.flowlab.weather_analyse() == {"FINISHED"}
    assert st.w_records == 500 and 150 < st.w_prev_dir < 250 and st.weather_info.endswith("500 records")
    assert st.w_max_temp == 24.0 and st.w_mean_temp == pytest.approx(np.mean([10 + i % 15 for i in range(500)]))
    assert bpy.ops.flowlab.weather_apply(mode="P90") == {"FINISHED"}
    assert st.wind_dir == st.w_prev_dir and st.wind_speed == pytest.approx(st.w_p90)
    assert st.ambient_temp == pytest.approx(st.w_mean_temp) and st.ref_height == 10.0
    assert bpy.ops.flowlab.weather_apply(mode="HOT") == {"FINISHED"}
    assert st.ambient_temp == pytest.approx(24.0) and st.wind_speed == pytest.approx(st.w_prev_speed)
    assert bpy.ops.flowlab.wind_rose() == {"FINISHED"}
    rose = bpy.data.objects["FL_WindRose"]
    assert rose.flowlab_viz.kind == "ROSE" and len(rose.data.polygons) > 0
    assert rose.location == scene.cursor.location
    assert bpy.data.objects["FL_WindRose_N"].parent == rose


def test_apply_with_a_domain_realigns_it(scene, tmp_path):
    st = scene.flowlab
    b = box("B", (0, 0, 1), (2, 2, 2))
    select_only(b)
    bpy.ops.flowlab.create_domain()
    st.weather_path = write_csv(tmp_path / "w.csv")
    bpy.ops.flowlab.weather_analyse()
    bpy.ops.flowlab.weather_apply(mode="PREVAILING")
    assert st.domain.rotation_euler.z != 0.0
    bpy.ops.flowlab.wind_rose()  # placed at the bottom of the domain, sized to it
    rose = bpy.data.objects["FL_WindRose"]
    assert rose.location.z == pytest.approx(st.domain.location.z - st.domain.dimensions.z / 2)


def test_rose_analyses_on_demand(scene, tmp_path):
    scene.flowlab.weather_path = write_csv(tmp_path / "w.csv")
    assert bpy.ops.flowlab.wind_rose() == {"FINISHED"}
    assert scene.name in ops_weather._summary


def test_errors(scene, tmp_path):
    st = scene.flowlab
    with pytest.raises(RuntimeError, match="valid EPW or CSV"):
        bpy.ops.flowlab.weather_analyse()
    with pytest.raises(RuntimeError, match="Analyse a weather file first"):
        bpy.ops.flowlab.weather_apply()
    with pytest.raises(RuntimeError, match="valid EPW or CSV"):
        bpy.ops.flowlab.wind_rose()
    st.weather_path = write_csv(tmp_path / "w.csv")
    st.month_from = st.month_to = 2
    st.hour_from, st.hour_to = 3, 3  # empty window
    with pytest.raises(RuntimeError, match="No records"):
        bpy.ops.flowlab.weather_analyse()


def test_loaded_files_are_cached_until_they_change(scene, tmp_path):
    path = write_csv(tmp_path / "w.csv", n=50)
    scene.flowlab.weather_path = path
    first = ops_weather.load_data(scene)
    assert ops_weather.load_data(scene) is first
    os.utime(path, (1, 1))
    assert ops_weather.load_data(scene) is not first and len(ops_weather._data) == 1


def test_epw_without_temperature_shows_zero(scene, tmp_path):
    p = tmp_path / "w.csv"
    p.write_text("wind_direction,wind_speed\n" + "\n".join(f"{i * 7 % 360},{1 + i % 4}" for i in range(80)))
    scene.flowlab.weather_path = str(p)
    ops_weather.analyse(scene)
    assert scene.flowlab.w_mean_temp == 0.0 and scene.flowlab.w_max_temp == 0.0


def test_build_rose_skips_empty_bins(scene):
    table = np.zeros((4, 2))
    table[0, 1] = 0.5
    rose = ops_weather.build_rose(scene, table, 10.0, (0, 0, 0))
    assert len(rose.data.polygons) == 1
