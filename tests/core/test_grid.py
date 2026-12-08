"""Result grid: interpolation, derived scalars, frames and .npz round trip."""
import numpy as np
import pytest

from flowlab.core import grid as grid_mod
from flowlab.core.grid import FIELD_ITEMS, FIELD_UNITS, FieldGrid, array_module, interp


def rotated_grid(fields=None, solid=None, meta=None, shape=(8, 6, 4), h=0.5):
    """Grid rotated 90° about Z: local x = world +Y, local y = world -X."""
    axes = np.array([[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    return FieldGrid([10.0, 20.0, 1.0], axes, h, shape, fields, solid, meta)


def test_field_items_have_units():
    assert {k for k, _, _ in FIELD_ITEMS} == set(FIELD_UNITS)


def test_array_module_is_numpy_for_host_data():
    assert array_module(np.zeros(3)) is np
    assert array_module([1, 2]) is np


def test_interp_linear():
    sh, h = (6, 5, 4), 0.5
    idx = np.indices(sh).astype(np.float32)
    f = (idx[0] + 0.5) * h * 2 + (idx[2] + 0.5) * h  # linear field 2x + z
    q = np.array([[1.1, 0.7, 0.9], [2.0, 1.0, 1.25]])
    assert np.allclose(interp(f, q, h), 2 * q[:, 0] + q[:, 2], atol=1e-5)


def test_interp_vector_field_and_clamping():
    sh, h = (4, 4, 4), 1.0
    U = np.zeros(sh + (3,), np.float32)
    U[..., 1] = np.arange(4)[:, None, None]  # Uy = i
    v = interp(U, [[0.5, 1.0, 1.0], [-5.0, 1.0, 1.0], [99.0, 1.0, 1.0]], h)
    assert v.shape == (3, 3)
    assert np.allclose(v[:, 1], [0.0, 0.0, 3.0])  # outside points clamp to the border cells


def test_frames_round_trip():
    g = rotated_grid()
    p = np.array([[10.0, 21.0, 2.0]])
    q = g.world_to_local(p)
    assert np.allclose(q, [[1.0, 0.0, 1.0]])
    assert np.allclose(g.local_to_world(q), p)
    assert np.allclose(g.vec_local_to_world([1.0, 0.0, 0.0]), [[0.0, 1.0, 0.0]])
    m = g.matrix()
    assert np.allclose(m[:3, 3], g.origin) and np.allclose(m[:3, :3] @ [1, 0, 0], [0, 1, 0])
    assert np.allclose(g.extent, [4.0, 3.0, 2.0])


def test_inside_and_solid_lookup():
    solid = np.zeros((8, 6, 4), bool)
    solid[0, 0, 0] = True
    g = rotated_grid(solid=solid)
    assert list(g.inside([[0.1, 0.1, 0.1], [5.0, 0.1, 0.1]])) == [True, False]
    assert list(g.solid_at([[0.1, 0.1, 0.1], [1.0, 1.0, 1.0], [-3, -3, -3]])) == [True, False, True]


def test_scalars_and_cell_scalars_for_every_field():
    sh = (8, 6, 4)
    U = np.zeros(sh + (3,), np.float32)
    U[..., 0] = 2.0  # local +x = world +Y
    p = np.full(sh, 3.0, np.float32)
    T = np.full(sh, 25.0, np.float32)
    co2 = np.full(sh, 0.5, np.float32)
    solid = np.zeros(sh, bool)
    solid[-1, -1, -1] = True
    g = rotated_grid({"U": U, "p": p, "T": T, "co2": co2}, solid, {"uref": 4.0})
    q = [[1.0, 1.0, 1.0]]
    expected = {"SPEED": 2.0, "SPEED_RATIO": 0.5, "UX": 0.0, "UY": 2.0, "UZ": 0.0, "P": 3.0, "T": 25.0,
                "co2": 0.5}
    for key, val in expected.items():
        assert np.allclose(g.scalar(key, q), val), key
        cells = g.cell_scalar(key)
        assert np.isnan(cells[-1, -1, -1]) and np.allclose(cells[0, 0, 0], val), key
    assert np.isnan(g.scalar("SPEED", g.extent - 0.01)[0])  # solid -> NaN
    assert g.has("U") and g.has("P") and g.has("T") and g.has("SPEED")


def test_missing_pressure_and_temperature_read_as_zero():
    sh = (8, 6, 4)
    g = rotated_grid({"U": np.zeros(sh + (3,), np.float32)})
    assert not g.has("P") and not g.has("T")
    assert g.scalar("P", [[1, 1, 1]])[0] == 0.0 and g.scalar("T", [[1, 1, 1]])[0] == 0.0
    assert np.all(g.cell_scalar("P") == 0.0) and np.all(g.cell_scalar("T") == 0.0)


def test_value_range():
    sh = (8, 6, 4)
    T = np.linspace(0, 100, np.prod(sh), dtype=np.float32).reshape(sh)
    g = rotated_grid({"U": np.zeros(sh + (3,), np.float32), "T": T})
    lo, hi = g.value_range("T")
    assert 0.0 < lo < 1.0 and 99.0 < hi < 100.0
    lo, hi = g.value_range("SPEED")  # uniform field: range is widened
    assert lo == 0.0 and hi == pytest.approx(1e-6)
    g.solid[...] = True  # no fluid cell at all
    assert g.value_range("T") == (0.0, 1.0)


def test_save_and_load_keeps_fields_and_meta(tmp_path):
    sh = (8, 6, 4)
    U = np.random.default_rng(0).random(sh + (3,)).astype(np.float32)
    solid = np.zeros(sh, bool)
    solid[2, 2, 2] = True
    g = rotated_grid({"U": U}, solid, {"uref": 2.5, "backend": "BUILTIN"})
    path = tmp_path / "r.npz"
    g.save(str(path))
    g2 = FieldGrid.load(str(path))
    assert g2.shape == sh and g2.h == g.h and np.allclose(g2.axes, g.axes)
    assert np.array_equal(g2.fields["U"], U) and np.array_equal(g2.solid, solid)
    assert g2.meta == {"uref": 2.5, "backend": "BUILTIN"}


def test_interp_on_gpu_matches_cpu():
    cupy = pytest.importorskip("cupy")
    from flowlab.core.solver import gpu_available
    if not gpu_available():
        pytest.skip("no CUDA GPU")
    rng = np.random.default_rng(1)
    q = rng.random((50, 3)) * 3.5
    for arr in (rng.random((4, 4, 4)), rng.random((4, 4, 4, 3)).astype(np.float32)):
        gpu = interp(cupy.asarray(arr), cupy.asarray(q), 1.0)
        assert array_module(gpu) is cupy
        assert np.allclose(cupy.asnumpy(gpu), interp(arr, q, 1.0), atol=1e-5)
    empty = interp(cupy.asarray(rng.random((4, 4, 4))), cupy.zeros((0, 3)), 1.0)
    assert empty.shape == (0,)
    assert grid_mod._GPU_INTERP is not None
