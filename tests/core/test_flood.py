"""Cave flooding with trapped air."""
import numpy as np

from flowlab.core.flood import Flood


def test_flood_traps_air_in_dome():
    sh, h = (20, 3, 10), 1.0
    air = np.zeros(sh, bool)
    air[:, :, 0:3] = True          # floor channel, ceiling at z = 3 m
    air[10:14, :, 3:8] = True      # blind dome above the channel
    air[0:2, :, 3:10] = True       # entrance shaft up to the surface
    opening = np.zeros(sh, bool)
    opening[0:2, :, 8:10] = True
    f = Flood(air, h, opening)
    st = f.fill_to(1e9)
    dome = 4 * 3 * 5
    assert st["full"] and st["trapped_volume"] == dome
    assert not st["wet"][10:14, :, 3:8].any() and st["wet"][5, 1, 1]


def test_bfs_distance_and_reachability():
    from flowlab.core.flood import bfs_distance, neighbours, reachable
    air = np.zeros((5, 1, 1), bool)
    air[[0, 1, 2, 4]] = True  # cell 3 is rock: cell 4 is cut off
    _, nb, _ = neighbours(air)
    d = bfs_distance(nb, [0], 0.5)
    assert list(d[:3]) == [0.0, 0.5, 1.0] and np.isinf(d[3])
    allowed = np.ones(4, bool)
    allowed[1] = False
    assert list(reachable(nb, allowed, [0, 1])) == [True, False, False, False]


def test_vented_rock_lets_water_fill_the_dome_and_volume_targets_stop_mid_layer():
    sh, h = (20, 3, 10), 1.0
    air = np.zeros(sh, bool)
    air[:, :, 0:3] = True
    air[10:14, :, 3:8] = True
    air[0:2, :, 3:10] = True
    opening = np.zeros(sh, bool)
    opening[0:2, :, 8:10] = True
    source = np.zeros(sh, bool)
    source[19, :, 0] = True
    f = Flood(air, h, opening, source_mask=source, max_level=10.0, trap_air=False)
    partial = f.fill_to(10.5)
    assert partial["volume"] == 10.0 and not partial["full"] and partial["level"] == 1.0
    assert f.fill_to(5.0)["volume"] == 10.0  # already above the target: nothing changes
    st = f.fill_to(1e9)
    assert st["full"] and st["trapped_volume"] == 0 and st["wet"][10:14, :, 3:8].all()
    assert np.isnan(Flood(air, h, opening).state()["level"])  # nothing poured yet
