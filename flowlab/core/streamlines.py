"""Streamline tracing on a FieldGrid (vectorised RK2, fixed arc-length steps)."""
import numpy as np


def trace(grid, seeds, max_length=None, step=None, both=False, min_speed=1e-3):
    """Trace streamlines from local-frame seeds.

    Returns list of dicts {points: (n,3) local, speed: (n,), arc: (n,)}.
    """
    h = grid.h
    step = step or 0.5 * h
    max_length = max_length or 2.0 * float(np.linalg.norm(grid.extent))
    nsteps = int(max_length / step) + 1
    seeds = np.asarray(seeds, dtype=np.float64).reshape(-1, 3)
    lines = []
    for direction in ((1.0, -1.0) if both else (1.0,)):
        pts = np.full((nsteps + 1, len(seeds), 3), np.nan)
        pts[0] = seeds
        p = seeds.copy()
        alive = grid.inside(p) & ~grid.solid_at(p)
        for i in range(1, nsteps + 1):
            if not alive.any():
                break
            idx = np.nonzero(alive)[0]
            q = p[idx]
            v1 = grid.velocity(q).astype(np.float64)
            s1 = np.linalg.norm(v1, axis=1)
            ok = s1 > min_speed
            mid = q + direction * 0.5 * step * v1 / np.maximum(s1, 1e-12)[:, None]
            v2 = grid.velocity(mid).astype(np.float64)
            s2 = np.linalg.norm(v2, axis=1)
            ok &= s2 > min_speed
            qn = q + direction * step * v2 / np.maximum(s2, 1e-12)[:, None]
            ok &= grid.inside(qn) & ~grid.solid_at(qn)
            p[idx[ok]] = qn[ok]
            pts[i, idx[ok]] = qn[ok]
            alive[idx[~ok]] = False
        for j in range(len(seeds)):
            col = pts[:, j]
            n = int(np.isfinite(col[:, 0]).sum())
            if n < 3:
                continue
            line = col[:n]
            if direction < 0:
                line = line[::-1]
            lines.append(line)
    out = []
    for line in lines:
        seg = np.linalg.norm(np.diff(line, axis=0), axis=1)
        arc = np.concatenate([[0.0], np.cumsum(seg)])
        speed = np.linalg.norm(grid.velocity(line), axis=1)
        out.append({"points": line, "speed": speed, "arc": arc})
    return out
