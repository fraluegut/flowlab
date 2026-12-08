"""Wood burning in a hearth: heat release and emissions over time.

Two-stage model per wood load (cylinders: kindling, branches, logs):

1. Flaming pyrolysis. The pyrolysis front moves inwards from the surface at a
   speed beta (m/s) that drops with wood density and moisture. Consumed wood
   splits into volatiles, which burn in the flame (effective heating value
   HV), and char (fraction y_char), which stays behind. The wood moisture
   evaporates with the front and costs 2.6 MJ/kg.
2. Embers. Char oxidises at its surface with a mass flux j (kg/m2 s), so
   dm/dt = -j * A(m) with A proportional to m^(2/3): the ember bed dies out in
   finite time. While there is flame the char hardly oxidises (factor
   `char_during_flame`). Part of the ember carbon leaves as CO.

Reference figures (order of magnitude, dry wood):
  lower heating value ~18.5 MJ/kg = y_char * 32 + (1 - y_char) * HV
  charring rate in an open fire ~0.5-1 mm/min (Eurocode 5: 0.65 mm/min
  softwood, 0.5 mm/min hardwood under the standard fire)
  ember oxidation ~1-5 g/m2 s; CO from embers: 5-20 % of the carbon
"""
import numpy as np

H_CHAR = 32.0e6        # J/kg, charcoal
H_EVAP = 2.6e6         # J/kg of water (heating + evaporation)
H_CO = 10.1e6          # J/kg of carbon that only reaches CO (C + 1/2 O2)
C_IN_DRY = 0.50        # carbon fraction of dry wood
C_IN_CHAR = 0.85       # carbon fraction of char

# dry density (kg/m3), char fraction, soot per kg of burnt volatiles
WOODS = {
    "holm_oak": {"rho": 850.0, "y_char": 0.25, "soot": 0.012},
    "oak": {"rho": 700.0, "y_char": 0.24, "soot": 0.012},
    "olive": {"rho": 800.0, "y_char": 0.24, "soot": 0.014},
    "pine": {"rho": 500.0, "y_char": 0.20, "soot": 0.020},
}


def piece(wood="holm_oak", diameter=0.09, length=0.45, count=1, moisture=0.15, t_in=0.0, ramp=300.0):
    """One wood load: `count` identical cylinders that enter the fire at t_in (s).

    moisture: water fraction on a wet basis. ramp: seconds until the load
    burns at full rate (heating up after it is put on the fire).
    """
    w = WOODS[wood]
    r0 = diameter / 2
    vol = np.pi * r0 ** 2 * length * count
    dry = w["rho"] * vol
    return {"wood": wood, "r0": r0, "L": length, "count": count, "moisture": moisture, "t_in": t_in,
            "ramp": ramp, "rho": w["rho"], "y_char": w["y_char"], "soot": w["soot"], "dry_kg": dry,
            "water_kg": dry * moisture / (1 - moisture)}


def burn(pieces, t_end, dt=1.0, beta_ref=0.9e-3 / 60, rho_ref=500.0, j_char=1.0e-3, rho_bed=200.0,
         char_during_flame=0.15, co_frac_char=0.12, co_yield_flame=0.005, flame_off=150.0):
    """Integrate the combustion. Returns a dict of time series (s, W, kg, kg/s).

    beta = beta_ref * (rho_ref / rho) * (1 - 1.5 * moisture): pyrolysis front speed.
    """
    n = int(round(t_end / dt)) + 1
    t = np.arange(n) * dt
    r = np.array([p["r0"] for p in pieces], float)
    lv = {k: np.zeros(n) for k in ("P_flame", "P_char", "m_wood", "m_char", "co2_flame", "soot_flame",
                                   "co_flame", "co2_char", "co_char")}
    m_char = 0.0
    for i, ti in enumerate(t):
        P_fl = co2_fl = soot = co_fl = 0.0
        m_wood = 0.0
        for k, p in enumerate(pieces):
            if ti < p["t_in"] or r[k] <= 0:
                m_wood += p["rho"] * np.pi * r[k] ** 2 * p["L"] * p["count"] if ti < p["t_in"] else 0.0
                continue
            beta = beta_ref * (rho_ref / p["rho"]) * max(1.0 - 1.5 * p["moisture"], 0.2)
            beta *= min((ti - p["t_in"]) / p["ramp"], 1.0) if p["ramp"] > 0 else 1.0
            r_new = max(r[k] - beta * dt, 0.0)
            dm = p["rho"] * np.pi * (r[k] ** 2 - r_new ** 2) * p["L"] * p["count"]   # dry wood consumed
            r[k] = r_new
            m_wood += p["rho"] * np.pi * r_new ** 2 * p["L"] * p["count"]
            vol = dm * (1 - p["y_char"])
            water = dm * p["moisture"] / (1 - p["moisture"])
            hv = (18.5e6 - p["y_char"] * H_CHAR) / (1 - p["y_char"])
            P_fl += (vol * hv - water * H_EVAP) / dt
            m_char += dm * p["y_char"]
            c_vol = dm * C_IN_DRY - dm * p["y_char"] * C_IN_CHAR           # carbon in the volatiles
            co_fl += co_yield_flame * vol / dt
            co2_fl += max(c_vol - co_yield_flame * vol * 12 / 28, 0.0) * 44 / 12 / dt
            soot += p["soot"] * vol / dt
        flaming = P_fl > flame_off
        # embers: surface oxidation of the char
        area = 6.0 * (m_char / rho_bed) ** (2.0 / 3.0) if m_char > 0 else 0.0
        # the flame covers the embers and starves them of oxygen: smooth hand-over
        shield = char_during_flame + (1 - char_during_flame) / (1 + max(P_fl, 0.0) / 1000.0)
        dmc = min(j_char * area * dt * shield, m_char)
        m_char -= dmc
        if m_char < 1e-3 and not flaming:
            dmc += m_char
            m_char = 0.0
        c = dmc * C_IN_CHAR
        P_ch = (c * (1 - co_frac_char) * H_CHAR / C_IN_CHAR + c * co_frac_char * H_CO) / dt
        lv["P_flame"][i] = max(P_fl, 0.0)
        lv["P_char"][i] = P_ch
        lv["m_wood"][i] = m_wood
        lv["m_char"][i] = m_char
        lv["co2_flame"][i], lv["soot_flame"][i], lv["co_flame"][i] = co2_fl, soot, co_fl
        lv["co2_char"][i] = c * (1 - co_frac_char) * 44 / 12 / dt
        lv["co_char"][i] = c * co_frac_char * 28 / 12 / dt
    lv["t"] = t
    lv["E_total_J"] = float(np.sum(lv["P_flame"] + lv["P_char"]) * dt)
    lv["wood_kg"] = float(sum(p["dry_kg"] for p in pieces))
    return lv


def heaters(res, mask, radiant_flame=0.3, radiant_char=0.5, every=10.0):
    """Two solver heaters (flames and embers) with power and emissions from `res`.

    Solver emissions scale with power, so the mean emission/power ratio of each
    phase is used; in this model it is almost constant.
    """
    t = res["t"]
    step = max(int(round(every / (t[1] - t[0]))), 1)
    out = []
    for tag, P, em, rf in (("flames", res["P_flame"], {"co2": res["co2_flame"], "soot": res["soot_flame"],
                                                       "co": res["co_flame"]}, radiant_flame),
                           ("embers", res["P_char"], {"co2": res["co2_char"], "co": res["co_char"]},
                            radiant_char)):
        E = float(P.sum())
        if E <= 0:
            continue
        nominal = float(P.max())
        rates = {k: float(v.sum()) / E * nominal for k, v in em.items()}   # kg/s at nominal power
        out.append({"name": tag, "mask": mask, "mode": "POWER", "value": nominal,
                    "schedule": list(zip(t[::step].tolist(), P[::step].tolist())),
                    "radiant_fraction": rf, "emissions": rates})
    return out
