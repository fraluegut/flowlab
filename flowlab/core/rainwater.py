"""Rainwater harvesting: roof -> gutter -> downpipe -> cistern.

Standard urban-hydrology building blocks, all mass-conserving:

  * RoofPlane   kinematic-wave overland flow on a sloping plane (Manning),
                dh/dt + dq/dx = r_eff,  q = (sqrt(S)/n) h^(5/3)  [m²/s per m width]
                with an initial abstraction (wetting of tiles) in mm
  * Gutter      half-round gutter treated as a storage with an outlet orifice to
                the downpipe, Q = Cd A sqrt(2 g h); water above the gutter rim
                overflows (lost)
  * Cistern     prismatic tank: level from volume, overflow pipe at h_max

Assumptions: uniform rain over the plane, no wind, gutter level uniform along
its length (outlet controlled), downpipe and buried pipe transit instantaneous.
"""
import math

import numpy as np

G = 9.81


def hyetograph(points_min_mmh):
    """Piecewise-linear rain intensity from (minute, mm/h) pairs -> function t[s] -> m/s."""
    tm = np.array([p[0] for p in points_min_mmh], float) * 60.0
    im = np.array([p[1] for p in points_min_mmh], float) / 1000.0 / 3600.0

    def rate(t):
        return float(np.interp(t, tm, im, left=0.0, right=0.0))
    rate.t_end = float(tm[-1])
    rate.depth_mm = float(np.sum(0.5 * (im[1:] + im[:-1]) * np.diff(tm)) * 1000.0)
    return rate


class RoofPlane:
    def __init__(self, length, width, slope_deg, n=0.015, loss_mm=0.5, cells=60):
        self.L, self.B = float(length), float(width)
        self.S = math.sin(math.radians(slope_deg))
        self.cos = math.cos(math.radians(slope_deg))
        self.alpha = math.sqrt(self.S) / n
        self.dx = self.L / cells
        self.h = np.zeros(cells)           # water depth (m), normal to the plane
        self.loss_left = loss_mm / 1000.0  # initial abstraction still to fill (m)
        self.q_out = 0.0                   # m²/s at the eave
        self.lost = 0.0                    # m³ retained by wetting

    @property
    def plan_area(self):
        return self.L * self.cos * self.B

    @property
    def storage(self):
        return float(self.h.sum()) * self.dx * self.B

    def step(self, dt, rain):
        """rain: intensity (m/s) on the horizontal plane."""
        r = rain * self.cos  # per unit of sloping surface
        if self.loss_left > 0:
            take = min(self.loss_left, r * dt)
            self.loss_left -= take
            self.lost += take * self.L * self.B
            r -= take / dt
        # explicit upwind with internal sub-steps (Courant <= 0.8)
        t = 0.0
        out = 0.0
        while t < dt:
            c = 5.0 / 3.0 * self.alpha * np.max(self.h) ** (2.0 / 3.0) if self.h.any() else 0.0
            sub = min(dt - t, 0.8 * self.dx / c) if c > 0 else dt - t
            q = self.alpha * self.h ** (5.0 / 3.0)
            qin = np.concatenate([[0.0], q[:-1]])
            self.h = np.maximum(self.h + sub * (r - (q - qin) / self.dx), 0.0)
            out += q[-1] * sub
            t += sub
        self.q_out = out / dt
        return self.q_out * self.B  # m³/s into the gutter


class Gutter:
    def __init__(self, length, radius=0.075, outlet_d=0.063, cd=0.6):
        self.Lg, self.R = float(length), float(radius)
        self.A_out = math.pi * outlet_d ** 2 / 4
        self.cd = cd
        self.V = 0.0
        self.V_max = self.area(self.R) * self.Lg

    def area(self, h):
        """Wetted cross-section of a half-round gutter at depth h (0..R)."""
        R = self.R
        h = min(max(h, 0.0), R)
        d = R - h  # distance from centre to the free surface
        return R * R * math.acos(d / R) - d * math.sqrt(max(R * R - d * d, 0.0))

    def depth(self, V=None):
        V = self.V if V is None else V
        a = V / self.Lg
        lo, hi = 0.0, self.R
        for _ in range(40):
            mid = 0.5 * (lo + hi)
            if self.area(mid) < a:
                lo = mid
            else:
                hi = mid
        return 0.5 * (lo + hi)

    def outflow(self, h):
        return self.cd * self.A_out * math.sqrt(2 * G * h) if h > 0 else 0.0

    def step(self, dt, q_in):
        """Returns (q_downpipe, q_overflow) in m³/s."""
        # semi-implicit: sub-steps so the orifice never drains more than stored
        q_dp = 0.0
        q_ov = 0.0
        n = 10
        for _ in range(n):
            h = self.depth()
            qo = min(self.outflow(h), self.V / (dt / n) + q_in)
            self.V += (q_in - qo) * dt / n
            spill = max(self.V - self.V_max, 0.0)
            self.V -= spill
            q_dp += qo / n
            q_ov += spill / dt
        return q_dp, q_ov


class Cistern:
    def __init__(self, area, h_max, level0=0.0):
        self.A, self.h_max = float(area), float(h_max)
        self.V = level0 * self.A
        self.V_max = h_max * self.A

    @property
    def level(self):
        return self.V / self.A

    def step(self, dt, q_in):
        self.V += q_in * dt
        spill = max(self.V - self.V_max, 0.0)
        self.V -= spill
        return spill / dt


def simulate(rain, roof, gutter, cistern, dt=2.0, t_end=None, every=10.0, callback=None):
    """Run the chain; returns list of dict records every `every` seconds.

    Each record carries the mass balance (m³): rain, wetting loss, roof storage,
    gutter storage, gutter overflow, cistern gain, cistern overflow."""
    t_end = rain.t_end if t_end is None else t_end
    t, next_rec = 0.0, 0.0
    tot = dict(rain=0.0, overflow_gutter=0.0, overflow_cistern=0.0, into_cistern=0.0)
    V0 = cistern.V
    recs = []
    while t <= t_end + 1e-9:
        i = rain(t + 0.5 * dt)
        q_roof = roof.step(dt, i)
        q_dp, q_ov = gutter.step(dt, q_roof)
        q_cov = cistern.step(dt, q_dp)
        tot["rain"] += i * roof.plan_area * dt
        tot["overflow_gutter"] += q_ov * dt
        tot["overflow_cistern"] += q_cov * dt
        tot["into_cistern"] += q_dp * dt
        t += dt
        if t >= next_rec - 1e-9:
            rec = dict(t=t, rain_mmh=i * 3.6e6, q_roof=q_roof, q_downpipe=q_dp, q_overflow=q_ov,
                       q_cistern_overflow=q_cov, gutter_depth=gutter.depth(), level=cistern.level,
                       roof_h=roof.h.copy(), **{k: v for k, v in tot.items()})
            rec["balance_error"] = (tot["rain"] - roof.lost - roof.storage - gutter.V - tot["overflow_gutter"]
                                    - (cistern.V - V0) - tot["overflow_cistern"])
            recs.append(rec)
            if callback:
                callback(rec)
            next_rec += every
    return recs
