"""Colour maps."""
import numpy as np

from flowlab.core import colormap


def test_every_map_runs_from_its_first_to_its_last_colour():
    for key, label, _ in colormap.ITEMS:
        c = colormap.apply([0.0, 1.0], 0.0, 1.0, key)
        assert c.shape == (2, 4) and np.all(c[:, 3] == 1.0) and label
        assert np.allclose(c[0, :3], colormap._srgb_to_linear(colormap._CMAPS[key][0]), atol=1e-6)
        assert np.allclose(c[1, :3], colormap._srgb_to_linear(colormap._CMAPS[key][-1]), atol=1e-6)


def test_nan_values_and_degenerate_ranges():
    c = colormap.apply([0, 0.5, 1, np.nan], 0, 1, "VIRIDIS")
    assert np.allclose(c[3], colormap.SOLID_COLOR)
    flat = colormap.apply([5.0, 5.0], 5.0, 5.0)  # vmax == vmin
    assert np.isfinite(flat).all()
    assert np.allclose(colormap.apply([0.3], 0, 1, "UNKNOWN"), colormap.apply([0.3], 0, 1, "TURBO"))
