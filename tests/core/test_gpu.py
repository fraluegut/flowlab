"""CuPy (CUDA) time stepping. Skipped without a GPU."""
import numpy as np
import pytest

from flowlab.core.solver import GridSolver, gpu_available

pytestmark = pytest.mark.skipif(not gpu_available(), reason="no CUDA GPU / CuPy")


def test_gpu_matches_cpu():
    """The CuPy (GPU) time stepping gives the same fields as numpy (CPU)."""
    sh = (16, 12, 14)
    solid = np.zeros(sh, bool)
    solid[:, :, 0] = solid[:, :, -1] = True
    heater = np.zeros(sh, bool)
    heater[7:9, 5:7, 1] = True
    opening = np.zeros(sh, bool)
    opening[0, 4:8, 1:4] = True
    top = np.zeros(sh, bool)
    top[12:14, 4:7, -2] = True
    out = {}
    for dev in ("cpu", "gpu"):
        s = GridSolver(sh, 0.1, solid, {}, thermal=True, t_amb=10.0, t_init=12.0, mixing=0.001, cfl=1.5,
                       heaters=[{"mask": heater, "mode": "POWER", "value": 300.0, "emissions": {"co": 1e-5}}],
                       openings=[{"mask": opening}, {"mask": top}], wall_temp=12.0, wall_htc=3.0,
                       scalars={"co": {"background": 0.0}}, advection="BFECC", turbulence="smagorinsky",
                       rock={"k": 1.5, "rho_c": 2e6, "depth": 1.0, "nodes": 6}, device=dev)
        for _ in range(30):
            s.step()
        out[dev] = s.snapshot()
        assert s.device == dev
    for k in ("T", "co", "U"):
        a, b = out["cpu"][k], out["gpu"][k]
        assert np.allclose(a, b, rtol=1e-3, atol=1e-4 * (np.abs(a).max() + 1e-12)), k


def test_gpu_closed_room_at_rest_and_iteration_cap():
    sh = (8, 8, 8)
    walls = dict.fromkeys(("xmin", "xmax", "ymin", "ymax", "zmin", "zmax"), "WALL")
    s = GridSolver(sh, 0.5, np.zeros(sh, bool), walls, device="gpu")
    s.step()
    assert s.device == "gpu" and s.last_cg_iters == 0  # nothing to solve
    fan = np.zeros(sh, bool)
    fan[3:5, 3:5, 3:5] = True
    s = GridSolver(sh, 0.5, np.zeros(sh, bool), walls, fans=[{"mask": fan, "velocity": (2, 0, 0)}],
                   cg_maxit=3, cg_tol=1e-14, device="gpu")
    s.step()
    assert s.last_cg_iters == 3
    assert isinstance(s.snapshot()["U"], np.ndarray) and s.rock_surface is None
