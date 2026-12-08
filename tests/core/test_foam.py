"""OpenFOAM case writer and result reader."""
import gzip
import os

import numpy as np
import pytest

from flowlab.core import foam

WIND = {"xmin": "INLET", "xmax": "OUTLET", "ymin": "SLIP", "ymax": "SLIP", "zmin": "WALL", "zmax": "SLIP"}
TRI = np.array([[[10, 8, 0], [12, 8, 0], [10, 10, 3]]], float)


def spec(**kw):
    corners = foam.box_corners([0, 0, 0], np.eye(3), [40, 20, 10])
    args = {"corners": corners, "cells": (40, 20, 10), "faces": WIND, "inward": foam.inward_normals(corners),
            "inside_point": (39, 19, 9)}
    args.update(kw)
    return foam.CaseSpec(**args)


def read(case, rel):
    with open(os.path.join(case, rel)) as fh:
        return fh.read()


def balanced(text):
    return text.count("{") == text.count("}") and text.count("(") == text.count(")")


def test_geometry_helpers():
    c = foam.box_corners([1, 2, 3], np.eye(3), [4, 5, 6])
    assert np.allclose(c[0], [1, 2, 3]) and np.allclose(c[6], [5, 7, 9])
    n = foam.inward_normals(c)
    assert np.allclose(n["xmin"], [1, 0, 0]) and np.allclose(n["zmax"], [0, 0, -1])
    assert foam.sanitize("Torre 1-A") == "Torre_1_A" and foam.sanitize("3d") == "s_3d"
    assert foam.sanitize("") == "s_"
    assert np.allclose(foam.nudge_inside_point([0, 0, 0], 1.0), [0.0123, 0.0217, 0.0311])


def test_thermal_case_with_heaters_and_fans(tmp_path):
    case = str(tmp_path / "case")
    surfaces = [{"name": "obs_0_house", "kind": "OBSTACLE", "tris": TRI, "level": (2, 3)},
                {"name": "heat_1_stove", "kind": "HEATER", "tris": TRI, "heat_mode": "POWER", "value": 800},
                {"name": "heat_2_wall", "kind": "HEATER", "tris": TRI, "heat_mode": "TEMP", "value": 40},
                {"name": "fan_3_f", "kind": "FAN", "tris": TRI, "velocity": (2, 0, 0)}]
    files = foam.write_case(case, spec(surfaces=surfaces, thermal=True, iterations=300, nprocs=4,
                                       turbulence="realizableKE"))
    for f in ("Allrun", "Allclean", "case.foam", "0/U", "0/T", "0/p_rgh", "0/alphat", "0/epsilon",
              "system/snappyHexMeshDict", "system/fvConstraints", "constant/geometry/obs_0_house.stl",
              "constant/g", "constant/physicalProperties", "constant/momentumTransport"):
        assert f in files, f
    for f in files:
        if f.startswith(("0/", "system/", "constant/")) and not f.endswith(".stl"):
            assert balanced(read(case, f)), f
    u = read(case, "0/U")
    assert "atmBoundaryLayerInletVelocity" in u and '"fan_3_f.*"' not in u
    t = read(case, "0/T")
    assert "externalWallHeatFluxTemperature" in t and "uniform 313.15" in t
    assert "nutkAtmRoughWallFunction" in read(case, "0/nut")
    assert "atmBoundaryLayerInletK" in read(case, "0/k")
    assert "solver          fluid" in read(case, "system/controlDict")
    assert "numberOfSubdomains 4" in read(case, "system/decomposeParDict")
    assert "mpirun -np \"$NPROCS\"" in read(case, "Allrun") and "NPROCS=4" in read(case, "Allrun")
    assert "cellZone fan_3_f" in read(case, "system/snappyHexMeshDict")
    assert os.access(os.path.join(case, "Allrun"), os.X_OK)
    assert read(case, "constant/geometry/obs_0_house.stl").count("facet normal") == 1

    # rewriting without fans removes the stale fvConstraints
    files = foam.write_case(case, spec(surfaces=surfaces[:1]))
    assert "system/fvConstraints" not in files


def test_uniform_inlet_komega_and_a_closed_room(tmp_path):
    case = str(tmp_path / "a")
    foam.write_case(case, spec(profile="UNIFORM", turbulence="kOmegaSST", uref=3.0))
    u = read(case, "0/U")
    assert "type fixedValue; value uniform (3 0 0);" in u and "inletOutlet" in u and "slip" in u
    assert "0/omega" not in u and os.path.exists(os.path.join(case, "0", "omega"))
    assert "libatmosphericModels" not in read(case, "system/controlDict")
    om = read(case, "0/omega")
    assert "omegaWallFunction" in om and "internalField   uniform" in om
    assert "type fixedValue;" in read(case, "0/k")  # no ABL k inlet with k-omega SST

    closed = str(tmp_path / "b")
    foam.write_case(closed, spec(faces=dict.fromkeys(WIND, "WALL"), thermal=True))
    u = read(closed, "0/U")
    assert "internalField   uniform (0 0 0)" in u and "atmBoundaryLayer" not in u
    assert "uniform 1e-05" in read(closed, "0/epsilon") and "uniform 0.0001" in read(closed, "0/k")
    fvs = read(closed, "system/fvSolution")
    assert "pRefCell" in fvs and "p_rgh 0.7" in fvs


def test_every_boundary_entry_kind():
    s = spec(thermal=True, profile="POWER")
    for field in ("U", "p", "p_rgh", "T", "k", "epsilon", "omega", "nut", "alphat"):
        for typ in ("INLET", "OUTLET", "WALL", "SLIP"):
            for face in ("xmin", "zmin", "zmax"):
                assert foam._face_bc(s, field, face, typ)
        assert foam._surface_bc(s, field, {"kind": "OBSTACLE"})
    assert "atmBoundaryLayerInletVelocity" not in foam._face_bc(s, "U", "zmin", "INLET")  # never on floor/top
    assert foam._face_bc(spec(), "p", "xmax", "OUTLET") == "type fixedValue; value uniform 0;"
    assert foam._face_bc(spec(), "p", "xmin", "INLET") == "type zeroGradient;"
    assert foam._face_bc(s, "p", "xmin", "INLET").startswith("type calculated")
    assert foam._surface_bc(spec(), "p", {"kind": "OBSTACLE"}) == "type zeroGradient;"
    assert foam._internal(s, "alphat") == "uniform 0" and foam._internal(s, "p_rgh") == "uniform 1e5"
    for bad in (foam._face_bc, foam._surface_bc):
        with pytest.raises(KeyError):
            bad(s, "nonsense", "xmin", "WALL") if bad is foam._face_bc else bad(s, "nonsense", {"kind": "X"})


# ---------------------------------------------------------------- reader
def write_vectors(path, arr):
    body = "\n".join("({:g} {:g} {:g})".format(*a) for a in arr)
    path.write_text(f"FoamFile{{}}\ninternalField   nonuniform List<vector> \n{len(arr)}\n(\n{body}\n)\n;\n"
                    "boundaryField{}\n")


def test_read_thermal_results_and_resample(tmp_path):
    case = tmp_path / "case"
    t = case / "300"
    t.mkdir(parents=True)
    (case / "0").mkdir()
    (case / "constant").mkdir()
    C = np.array([[1, 1, 1], [3, 1, 1], [1, 3, 1], [5, 5, 5], [7, 7, 7]], float)
    write_vectors(t / "C", C)
    write_vectors(t / "U", np.tile([1.0, 2.0, 0.0], (5, 1)))
    (t / "T").write_text("internalField uniform 300;\n")
    (t / "p_rgh").write_text("internalField nonuniform List<scalar> 5(1 2 3 4 5);\n")
    assert foam.time_dirs(str(case)) == ["0", "300"] and foam.latest_time(str(case)) == "300"
    r = foam.read_results(str(case))
    assert r["time"] == "300" and r["U"].shape == (5, 3) and np.allclose(r["T"], 300 - 273.15)
    assert np.allclose(r["p"], [-2, -1, 0, 1, 2])
    solid = np.zeros((4, 4, 4), bool)
    solid[3, 3, 3] = True
    g = foam.resample(r["C"], {"U": r["U"], "T": r["T"]}, (4, 4, 4), 2.0, solid)
    assert np.allclose(g["U"][..., 1][~solid], 2.0) and np.isfinite(g["T"]).all() and g["T"].ndim == 3
    assert np.all(g["U"][3, 3, 3] == 0)
    # a fully known grid needs no gap filling
    full = foam.resample(np.array([[0.5, 0.5, 0.5]]), {"T": [7.0]}, (1, 1, 1), 1.0)
    assert full["T"][0, 0, 0] == 7.0
    # no point inside the grid: nothing to spread; one iteration only fills next to known cells
    empty = foam.resample(np.array([[9.0, 9.0, 9.0]]), {"T": [7.0]}, (2, 2, 2), 1.0)
    assert np.all(empty["T"] == 0.0)
    one = foam.resample(np.array([[0.5, 0.5, 0.5]]), {"T": [7.0]}, (4, 1, 1), 1.0, fill_iters=1)
    assert list(one["T"][:, 0, 0]) == [7.0, 7.0, 0.0, 0.0]


def test_read_incompressible_gzipped_and_thermal_without_p_rgh(tmp_path):
    case = tmp_path / "case"
    t = case / "50"
    t.mkdir(parents=True)
    write_vectors(t / "C", np.zeros((2, 3)))
    with gzip.open(t / "U.gz", "wt") as fh:
        fh.write("internalField uniform (1 0 0);\n")
    (t / "p").write_text("internalField nonuniform List<scalar> \n2\n(\n10\n20\n)\n;\n")
    r = foam.read_results(str(case), rho=1.2)
    assert np.allclose(r["U"], [[1, 0, 0], [1, 0, 0]]) and np.allclose(r["p"], [12, 24]) and "T" not in r
    (t / "T").write_text("internalField uniform 293.15;\n")
    r = foam.read_results(str(case))
    assert np.allclose(r["p"], [-5, 5])  # p used when p_rgh is missing, relative to the median
    (t / "p").unlink()
    assert "p" not in foam.read_results(str(case))
    (t / "T").unlink()
    assert "p" not in foam.read_results(str(case))


def test_vector_lists_closed_on_the_same_line(tmp_path):
    p = tmp_path / "U"
    p.write_text("internalField nonuniform List<vector> 2((1 2 3) (4 5 6));\n")
    assert np.allclose(foam.parse_field(str(p)), [[1, 2, 3], [4, 5, 6]])


def test_reader_errors(tmp_path):
    assert foam.parse_field(str(tmp_path / "missing")) is None
    bad = tmp_path / "bad"
    bad.write_text("nothing here\n")
    with pytest.raises(ValueError, match="No internalField"):
        foam.parse_field(str(bad))
    binary = tmp_path / "bin"
    binary.write_text("internalField nonuniform List<scalar> 3 \x00\x01;\n")
    with pytest.raises(ValueError, match="binary"):
        foam.parse_field(str(binary))
    with pytest.raises(FileNotFoundError, match="No results"):
        foam.read_results(str(tmp_path / "nocase"))
    case = tmp_path / "case"
    (case / "10").mkdir(parents=True)
    (case / "10" / "U").write_text("internalField uniform (0 0 0);\n")
    (case / "notes").write_text("")
    (case / "1e3").write_text("")  # a number but not a directory
    with pytest.raises(FileNotFoundError, match="writeCellCentres"):
        foam.read_results(str(case))


def test_parse_log():
    log = ("Time = 1s\nsmoothSolver:  Solving for Ux, Initial residual = 0.5, Final\n"
           "smoothSolver:  Solving for Ux, Initial residual = 0.1, Final\n"
           "GAMG:  Solving for p, Initial residual = 1\nTime = 2s\n"
           "smoothSolver:  Solving for Ux, Initial residual = 0.25, Final\nTime = 3\n")
    t, res = foam.parse_log(log)
    assert t == 3 and res["Ux"] == [0.5, 0.25] and res["p"] == [1.0]  # first residual per time only
    assert foam.parse_log("no times here") == (None, {})
    assert foam.parse_log("Time = 1e\nx\nTime = 2\ny\n")[0] == 2  # unparsable times are skipped
