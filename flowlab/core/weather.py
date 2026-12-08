"""Weather data (EPW / CSV), wind statistics and atmospheric wind profiles."""
import csv
import math

import numpy as np

KAPPA = 0.41

# Typical aerodynamic roughness lengths (m), Davenport/WMO classes.
Z0_PRESETS = [
    ("0.0002", "Sea / water", "z0 = 0.0002 m"),
    ("0.03", "Open country", "z0 = 0.03 m"),
    ("0.1", "Crops, hedges", "z0 = 0.1 m"),
    ("0.5", "Suburban", "z0 = 0.5 m"),
    ("1.0", "Dense urban", "z0 = 1.0 m"),
]


# --------------------------------------------------------------------- profiles
def wind_profile(z, kind, uref, zref=10.0, z0=0.1, alpha=0.2):
    """Mean wind speed at height z (m above ground)."""
    z = np.maximum(np.asarray(z, dtype=np.float64), 0.0)
    if kind == "UNIFORM":
        return np.full_like(z, uref)
    if kind == "POWER":
        return uref * (np.maximum(z, 1e-3) / zref) ** alpha
    # LOG (neutral atmospheric boundary layer)
    z0 = max(z0, 1e-5)
    return uref * np.log((z + z0) / z0) / math.log((zref + z0) / z0)


def flow_vector(direction_from_deg):
    """Unit XY vector the wind blows *towards*.

    Meteorological convention: direction the wind comes FROM, clockwise from
    north. Blender +Y is north, +X is east.
    """
    a = math.radians(direction_from_deg)
    return (-math.sin(a), -math.cos(a))


# --------------------------------------------------------------------- readers
EPW_COLS = {"month": 1, "day": 2, "hour": 3, "temp": 6, "rh": 8, "pressure": 9,
            "wdir": 20, "wspd": 21}


def parse_epw(path):
    with open(path, encoding="utf-8", errors="replace") as fh:
        lines = fh.read().splitlines()
    loc = lines[0].split(",") if lines else []
    meta = {}
    if len(loc) >= 10 and loc[0].upper() == "LOCATION":
        meta = {"city": loc[1], "country": loc[3], "lat": float(loc[6]),
                "lon": float(loc[7]), "tz": float(loc[8]), "elevation": float(loc[9])}
    rows = [ln.split(",") for ln in lines[8:] if ln.strip()]
    data = {}
    for key, col in EPW_COLS.items():
        data[key] = np.array([float(r[col]) for r in rows if len(r) > 21])
    # EPW missing-value markers
    data["wdir"][data["wdir"] > 360] = np.nan
    data["wspd"][data["wspd"] >= 999] = np.nan
    data["temp"][data["temp"] >= 99.9] = np.nan
    data["meta"] = meta
    return data


# accepted column names (English and Spanish), lower case with "_" for spaces
_CSV_ALIASES = {
    "wdir": ("wind_direction", "winddirection", "direction", "dir", "wd", "wdir",
             "direccion", "dirección", "dir_viento"),
    "wspd": ("wind_speed", "windspeed", "speed", "ws", "wspd", "velocidad", "vel_viento",
             "velocidad_viento"),
    "temp": ("temperature", "temp", "t", "dry_bulb", "drybulb", "temperatura", "t_air"),
    "month": ("month", "mes"),
    "hour": ("hour", "hora"),
}


def parse_csv(path):
    """CSV with a header row. Column names are matched case-insensitively."""
    with open(path, encoding="utf-8-sig", errors="replace") as fh:
        sample = fh.read(4096)
        fh.seek(0)
        try:
            dialect = csv.Sniffer().sniff(sample, delimiters=",;\t")
        except csv.Error:
            dialect = csv.excel
        reader = csv.reader(fh, dialect)
        header = [h.strip().lower().replace(" ", "_") for h in next(reader)]
        rows = [r for r in reader if r]
    data = {"meta": {"city": path}}
    for key, names in _CSV_ALIASES.items():
        col = next((header.index(n) for n in names if n in header), None)
        if col is None:
            continue
        vals = []
        for r in rows:
            try:
                vals.append(float(r[col].replace(",", ".")) if dialect.delimiter != "," else float(r[col]))
            except (ValueError, IndexError):
                vals.append(np.nan)
        data[key] = np.array(vals)
    if "wdir" not in data or "wspd" not in data:
        raise ValueError("The CSV needs wind direction and wind speed columns "
                         "(e.g. 'wind_direction', 'wind_speed').")
    n = len(data["wspd"])
    data.setdefault("temp", np.full(n, np.nan))
    data.setdefault("month", np.full(n, np.nan))
    data.setdefault("hour", np.full(n, np.nan))
    return data


def load(path):
    if path.lower().endswith(".epw"):
        return parse_epw(path)
    return parse_csv(path)


# --------------------------------------------------------------------- stats
def select(data, month_from=1, month_to=12, hour_from=0, hour_to=24):
    """Boolean mask of records inside the month and hour windows (wraps around)."""
    m, h = data["month"], data["hour"]
    h = np.where(h == 0, 24.0, h)  # CSV hours 0-23: hour 0 is the last hour of the day, as EPW hour 24
    if month_from <= month_to:
        mm = (m >= month_from) & (m <= month_to)
    else:
        mm = (m >= month_from) | (m <= month_to)
    # EPW hour 1 = 00:00-01:00
    if hour_from <= hour_to:
        hm = (h > hour_from) & (h <= hour_to)
    else:
        hm = (h > hour_from) | (h <= hour_to)
    mm = np.where(np.isnan(m), True, mm)
    hm = np.where(np.isnan(h), True, hm)
    ok = np.isfinite(data["wdir"]) & np.isfinite(data["wspd"])
    return mm & hm & ok


SPEED_BINS = (0.5, 2.0, 4.0, 6.0, 8.0, 10.0, np.inf)


def wind_rose(wdir, wspd, nsec=16, bins=SPEED_BINS, calm=0.5):
    """Frequency table (nsec, len(bins)-1) as fractions of all records, plus calm fraction."""
    wdir = np.asarray(wdir, dtype=np.float64)
    wspd = np.asarray(wspd, dtype=np.float64)
    total = max(len(wspd), 1)
    moving = wspd >= calm
    width = 360.0 / nsec
    sec = (np.floor(((wdir[moving] + width / 2.0) % 360.0) / width)).astype(int) % nsec
    b = np.clip(np.searchsorted(bins, wspd[moving], side="right") - 1, 0, len(bins) - 2)
    table = np.zeros((nsec, len(bins) - 1))
    np.add.at(table, (sec, b), 1.0)
    return table / total, float((~moving).sum()) / total


def summary(data, mask):
    wd, ws = data["wdir"][mask], data["wspd"][mask]
    if ws.size == 0:
        return None
    table, calm = wind_rose(wd, ws)
    sec = int(np.argmax(table.sum(axis=1)))
    width = 360.0 / table.shape[0]
    sector_dir = sec * width
    in_sec = (np.floor(((wd + width / 2.0) % 360.0) / width).astype(int) % table.shape[0]) == sec
    t = data["temp"][mask]
    return {
        "records": int(ws.size),
        "prevailing_dir": float(sector_dir),
        "prevailing_freq": float(table[sec].sum()),
        "prevailing_speed": float(np.nanmean(ws[in_sec])) if in_sec.any() else 0.0,
        "mean_speed": float(np.nanmean(ws)),
        "p50": float(np.nanpercentile(ws, 50)),
        "p90": float(np.nanpercentile(ws, 90)),
        "p99": float(np.nanpercentile(ws, 99)),
        "mean_temp": float(np.nanmean(t)) if np.isfinite(t).any() else float("nan"),
        "max_temp": float(np.nanmax(t)) if np.isfinite(t).any() else float("nan"),
        "calm": calm,
        "table": table,
    }
