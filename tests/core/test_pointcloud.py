"""Point-cloud readers and cave air-volume reconstruction."""
import json
import struct
import zlib

import numpy as np
import pytest

from flowlab.core import pointcloud as pc


# ------------------------------------------------------------------ fixtures
def box_cave(n_side=24, lo=2.0, hi=8.0, inward=True):
    """Points and normals on the inner walls of a closed box room [lo, hi]^3."""
    g = np.linspace(lo, hi, n_side)
    A, B = np.meshgrid(g, g, indexing="ij")
    a, b = A.ravel(), B.ravel()
    pts, nrm = [], []
    for axis in range(3):
        for side, sign in ((lo, 1.0), (hi, -1.0)):
            p = np.zeros((a.size, 3))
            p[:, axis] = side
            others = [k for k in range(3) if k != axis]
            p[:, others[0]], p[:, others[1]] = a, b
            n = np.zeros_like(p)
            n[:, axis] = sign if inward else -sign
            pts.append(p)
            nrm.append(n)
    return np.concatenate(pts), np.concatenate(nrm)


def write_potree(folder, attrs, records, encoding="DEFAULT"):
    folder.mkdir()
    meta = {"version": "2.0", "encoding": encoding, "scale": [0.001] * 3, "offset": [100.0, 200.0, 0.0],
            "attributes": [{"name": n, "type": t, "numElements": k} for n, t, k in attrs]}
    (folder / "metadata.json").write_text(json.dumps(meta))
    (folder / "octree.bin").write_bytes(records.tobytes() + b"\x00\x01")  # trailing partial record is ignored
    return folder


# ------------------------------------------------------------------ readers
def test_potree_with_split_normals_classification_and_16bit_colour(tmp_path):
    dt = np.dtype([("p", "<i4", (3,)), ("nx", "<f4"), ("ny", "<f4"), ("nz", "<f4"), ("c", "u1"),
                   ("rgb", "<u2", (3,))])
    rec = np.zeros(3, dt)
    rec["p"] = [[1000, 2000, 3000], [0, 0, 0], [5, 5, 5]]
    rec["nz"] = 1.0
    rec["c"] = [2, 2, 7]
    rec["rgb"] = [[65535, 0, 0], [0, 0, 0], [300, 300, 300]]
    folder = write_potree(tmp_path / "cloud", [("position", "int32", 3), ("NormalX", "float", 1),
                                               ("NormalY", "float", 1), ("NormalZ", "float", 1),
                                               ("classification", "uint8", 1), ("rgb", "uint16", 3)], rec)
    out = pc.load(str(folder))
    assert np.allclose(out["points"][0], [101.0, 202.0, 3.0])
    assert np.allclose(out["normals"][:, 2], 1.0) and list(out["classification"]) == [2, 2, 7]
    assert out["rgb"].max() == pytest.approx(1.0)


def test_potree_with_packed_normals_and_8bit_colour(tmp_path):
    dt = np.dtype([("p", "<i4", (3,)), ("n", "<f4", (3,)), ("rgb", "u1", (3,))])
    rec = np.zeros(2, dt)
    rec["n"] = [[1, 0, 0], [0, 1, 0]]
    rec["rgb"] = [[255, 0, 0], [0, 0, 0]]
    folder = write_potree(tmp_path / "cloud", [("position", "int32", 3), ("normal", "float", 3),
                                               ("rgb", "uint8", 3)], rec)
    out = pc.load(str(folder / "metadata.json"))
    assert np.allclose(out["normals"], [[1, 0, 0], [0, 1, 0]]) and out["rgb"][0, 0] == 1.0


def test_potree_points_only_and_compressed_files(tmp_path):
    rec = np.zeros(1, np.dtype([("p", "<i4", (3,))]))
    out = pc.read_potree(str(write_potree(tmp_path / "a", [("position", "int32", 3)], rec)))
    assert set(out) == {"meta", "points"}
    bad = write_potree(tmp_path / "b", [("position", "int32", 3)], rec, encoding="BROTLI")
    with pytest.raises(ValueError, match="uncompressed"):
        pc.read_potree(str(bad))


def test_ply_ascii(tmp_path):
    p = tmp_path / "c.ply"
    p.write_text("ply\nformat ascii 1.0\nelement vertex 2\nproperty float x\nproperty float y\n"
                 "property float z\nproperty float nx\nproperty float ny\nproperty float nz\n"
                 "property uchar red\nproperty uchar green\nproperty uchar blue\n"
                 "element face 0\nproperty list uchar int vertex_indices\nend_header\n"
                 "0 0 0 0 0 1 255 0 0\n1 2 3 0 1 0 0 255 0\n")
    out = pc.load(str(p))
    assert np.allclose(out["points"][1], [1, 2, 3]) and np.allclose(out["normals"][0], [0, 0, 1])
    assert np.allclose(out["rgb"][1], [0, 1, 0])


@pytest.mark.parametrize(("fmt", "end"), [("binary_little_endian", "<"), ("binary_big_endian", ">")])
def test_ply_binary(tmp_path, fmt, end):
    p = tmp_path / "c.PLY"
    header = (f"ply\nformat {fmt} 1.0\nelement vertex 2\nproperty double x\nproperty double y\n"
              "property double z\nend_header\n").encode()
    body = struct.pack(end + "6d", 0, 0, 0, 4, 5, 6)
    p.write_bytes(header + body)
    out = pc.load(str(p))
    assert np.allclose(out["points"], [[0, 0, 0], [4, 5, 6]]) and set(out) == {"points"}


def test_unsupported_format(tmp_path):
    with pytest.raises(ValueError, match="Unsupported"):
        pc.load(str(tmp_path / "scan.las"))


# ------------------------------------------------------------ reconstruction
@pytest.mark.parametrize("inward", [True, False])
def test_air_of_a_closed_room_with_auto_oriented_normals(inward):
    pts, nrm = box_cave(inward=inward)
    air, rock = pc.air_from_points(pts, nrm, (10, 10, 10), 1.0, reach=6.0, min_hits=26)
    assert air[3:7, 3:7, 3:7].all()          # the room interior is air
    assert not air[0].any() and not air[9].any()  # nothing outside the walls
    assert rock.any() and not (rock & air).any()


def test_forced_orientation_and_point_clouds_without_normals():
    pts, nrm = box_cave(inward=False)
    air, _ = pc.air_from_points(pts, nrm, (10, 10, 10), 1.0, reach=6.0, min_hits=26, orient="rock")
    assert air[4, 4, 4]
    air2, _ = pc.air_from_points(pts, None, (10, 10, 10), 1.0, reach=6.0, min_hits=26)
    assert air2[4, 4, 4] and not air2[0, 0, 0]


def test_orientation_check_without_usable_samples():
    pts = np.array([[0.5, 0.5, 0.5]])
    hits = np.zeros((1, 1, 1), np.int16)
    assert pc.normals_point_to_void(pts, np.array([[1.0, 0, 0]]), hits, 1.0)  # both sides fall outside


def test_largest_component_and_labels():
    m = np.zeros((6, 3, 3), bool)
    m[0:2, 0, 0] = True    # 2 cells
    m[3:6, 1, 1] = True    # 3 cells
    big = pc.largest_component(m)
    assert big.sum() == 3 and big[4, 1, 1]
    assert not pc.largest_component(np.zeros((2, 2, 2), bool)).any()
    single = np.zeros((2, 2, 2), bool)
    single[0, 0, 0] = True
    assert pc.largest_component(single).sum() == 1


def test_shift_fills_with_zeros():
    a = np.arange(4).reshape(4, 1, 1)
    assert list(pc._shift(a, (1, 0, 0)).ravel()) == [1, 2, 3, 0]
    assert list(pc._shift(a, (-1, 0, 0)).ravel()) == [0, 0, 1, 2]


def test_write_png(tmp_path):
    img = np.zeros((2, 3, 3), np.uint8)
    img[0, 0] = (255, 0, 0)
    path = tmp_path / "x.png"
    pc.write_png(str(path), img)
    data = path.read_bytes()
    assert data[:8] == b"\x89PNG\r\n\x1a\n"
    w, h = struct.unpack(">II", data[16:24])
    assert (w, h) == (3, 2)
    idat = data.index(b"IDAT")
    n = struct.unpack(">I", data[idat - 4:idat])[0]
    raw = zlib.decompress(data[idat + 4:idat + 4 + n])
    assert raw[:4] == b"\x00\xff\x00\x00"  # filter byte + first red pixel
