"""Streamline tracing."""
import numpy as np

from flowlab.core import streamlines
from flowlab.core.grid import FieldGrid


def uniform_grid(speed=2.0, solid=None, sh=(20, 8, 8)):
    U = np.zeros(sh + (3,), np.float32)
    U[..., 0] = speed
    return FieldGrid([0, 0, 0], np.eye(3), 1.0, sh, {"U": U}, solid)


def test_lines_follow_a_uniform_flow():
    lines = streamlines.trace(uniform_grid(), [[0.5, 4, 4], [0.5, 2, 3]])
    assert len(lines) == 2
    pts = lines[0]["points"]
    assert pts[-1, 0] > 18 and np.allclose(pts[:, 1:], [4, 4])
    assert np.all(np.diff(lines[0]["arc"]) > 0) and np.allclose(lines[0]["speed"], 2.0)


def test_both_directions_from_a_mid_seed():
    (fwd, back) = streamlines.trace(uniform_grid(), [[10.0, 4, 4]], both=True)
    assert fwd["points"][0, 0] == 10.0 and fwd["points"][-1, 0] > 18
    assert back["points"][-1, 0] == 10.0 and back["points"][0, 0] < 2  # reversed: ends at the seed


def test_seeds_in_solids_or_still_air_give_no_line():
    solid = np.zeros((20, 8, 8), bool)
    solid[:2] = True
    assert streamlines.trace(uniform_grid(solid=solid), [[0.5, 4, 4]]) == []
    assert streamlines.trace(uniform_grid(speed=0.0), [[5.0, 4, 4]]) == []


def test_max_length_stops_the_integration():
    (line,) = streamlines.trace(uniform_grid(), [[0.5, 4, 4]], max_length=3.0, step=0.5)
    assert len(line["points"]) == 8 and line["arc"][-1] == 3.5
