"""Colormaps for result visualisation (sRGB control points, linear output)."""
import numpy as np

_CMAPS = {
    "TURBO": [
        (0.190, 0.072, 0.232), (0.255, 0.369, 0.842), (0.157, 0.635, 0.973),
        (0.106, 0.861, 0.773), (0.389, 0.989, 0.408), (0.722, 0.958, 0.214),
        (0.976, 0.729, 0.224), (0.918, 0.384, 0.059), (0.480, 0.016, 0.011),
    ],
    "VIRIDIS": [
        (0.267, 0.005, 0.329), (0.283, 0.141, 0.458), (0.254, 0.265, 0.530),
        (0.207, 0.372, 0.553), (0.164, 0.471, 0.558), (0.128, 0.567, 0.551),
        (0.135, 0.659, 0.518), (0.267, 0.749, 0.441), (0.478, 0.821, 0.318),
        (0.741, 0.873, 0.150), (0.993, 0.906, 0.144),
    ],
    "INFERNO": [
        (0.001, 0.000, 0.014), (0.120, 0.047, 0.282), (0.333, 0.059, 0.429),
        (0.533, 0.133, 0.416), (0.729, 0.212, 0.333), (0.890, 0.337, 0.212),
        (0.976, 0.554, 0.039), (0.988, 0.809, 0.145), (0.988, 1.000, 0.645),
    ],
    "COOLWARM": [
        (0.230, 0.299, 0.754), (0.552, 0.690, 0.996), (0.866, 0.866, 0.866),
        (0.957, 0.604, 0.483), (0.706, 0.016, 0.150),
    ],
    "RAINBOW": [
        (0.0, 0.0, 0.6), (0.0, 0.3, 1.0), (0.0, 0.85, 1.0), (0.3, 1.0, 0.5),
        (1.0, 1.0, 0.0), (1.0, 0.55, 0.0), (0.85, 0.0, 0.0),
    ],
}

ITEMS = [(k, k.title(), "") for k in _CMAPS]
SOLID_COLOR = (0.35, 0.35, 0.35, 1.0)


def _srgb_to_linear(c):
    c = np.asarray(c, dtype=np.float64)
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def apply(values, vmin, vmax, name="TURBO"):
    """Map values to linear RGBA (N, 4). NaN values get SOLID_COLOR."""
    values = np.asarray(values, dtype=np.float64).ravel()
    pts = np.asarray(_CMAPS.get(name, _CMAPS["TURBO"]), dtype=np.float64)
    span = vmax - vmin if vmax > vmin else 1.0
    t = np.clip((values - vmin) / span, 0.0, 1.0)
    nan = ~np.isfinite(values)
    t[nan] = 0.0
    xp = np.linspace(0.0, 1.0, len(pts))
    rgb = np.stack([np.interp(t, xp, pts[:, c]) for c in range(3)], axis=1)
    rgba = np.empty((values.size, 4), dtype=np.float32)
    rgba[:, :3] = _srgb_to_linear(rgb)
    rgba[:, 3] = 1.0
    rgba[nan] = SOLID_COLOR
    return rgba
