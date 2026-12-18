#!/usr/bin/env python3
"""
Composites astrophotography-grade 6144x6144 azimuthal upper-hemisphere winter night skies
onto the Cycles float32 HDR backdrops produced by build_winter_sky.py:
  - Seamless horizon ring padding (zero radial corner streaking)
  - Subtle native-6K unresolved Milky Way star-cloud granulation
  - Physically inspired 3D geomagnetic-shell vertical-ray aurora borealis (Nordic & Christmas)
  - Asymmetric 22-deg hexagonal ice-crystal winter lunar halo with subtle prismatic dispersion
  - Razor-sharp multi-magnitude 3D-projected starfield (~23k-30k stars at 6K) with Planck
    blackbody spectral colors, ~115-135 luminous Airy-disc hero stars, and 12-16 brightest
    jewel stars with delicate fine 4-point diffraction spikes
  - 4x supersampled telescopic waxing crescent moon with realistic dark maria basins,
    procedural spherical impact craters along the terminator, properly exposed Lommel-Seeliger
    relief (zero white clipping), delicate earthshine, and clean atmospheric limb glow
  - Hybrid luminance-preserving filmic tone-mapping + exact sRGB + triangular-PDF dithering
  - High-quality lossy WebP (quality 92-95, method 5/6)

Outputs:
  - app/src/main/assets/sky/sky_nordic_6k.webp
  - app/src/main/assets/sky/sky_christmas_6k.webp
  - app/src/main/assets/sky/sky_midnight_6k.webp
  - Composite inspection previews in --preview-dir
"""

import argparse
import math
from pathlib import Path
import time
import numpy as np
from PIL import Image, ImageDraw

REPO_ROOT = Path(__file__).resolve().parents[2]
SKY_OUT_DIR = REPO_ROOT / "app" / "src" / "main" / "assets" / "sky"

# Must match build_winter_sky.py exactly!
GAL_AZ_RAD = math.radians(30.0)
GAL_EL_RAD = math.radians(16.0)
GAL_POLE = np.array([
    math.cos(GAL_EL_RAD) * math.sin(GAL_AZ_RAD),
    math.cos(GAL_EL_RAD) * math.cos(GAL_AZ_RAD),
    math.sin(GAL_EL_RAD),
], dtype=np.float64)

MOON_AZ_RAD = math.radians(35.0)
MOON_EL_RAD = math.radians(42.0)
MOON_DIR = np.array([
    math.cos(MOON_EL_RAD) * math.sin(MOON_AZ_RAD),
    math.cos(MOON_EL_RAD) * math.cos(MOON_AZ_RAD),
    math.sin(MOON_EL_RAD),
], dtype=np.float64)

EARTH_RADIUS_KM = 6371.0

# 3D geomagnetic aurora ribbon definitions (in ground-projected km at altitude 104..294 km).
# Positive gx = right (az=90), positive gy = forward (az=0). Moon sits near (+69, +99) km at h=110 km.
NORDIC_AURORA_RIBBONS = [
    {
        # Hero sweeping forward-left S-arc: az ~ -95..+14 deg, frames left of Moon cleanly
        "angle_deg": -22.0,
        "y0": 112.0,
        "lx_min": -280.0,
        "lx_max": 22.0,
        "waves": [(22.0, 0.019, 0.4), (9.5, 0.048, 1.8), (3.8, 0.105, 0.9)],
        "warp": (10.0, 0.038, 0.6),
        "half_w_km": 5.4,
        "h_scale": 1.00,
        "intensity": 0.34,
        "seed": 101,
    },
    {
        # High soaring near-zenith parallel crown arc sweeping gracefully overhead
        "angle_deg": -28.0,
        "y0": -42.0,
        "lx_min": -250.0,
        "lx_max": 210.0,
        "waves": [(18.0, 0.021, 1.9), (8.2, 0.052, 0.7), (3.2, 0.115, 2.5)],
        "warp": (9.0, 0.040, 2.1),
        "half_w_km": 5.8,
        "h_scale": 0.92,
        "intensity": 0.24,
        "seed": 202,
    },
    {
        # Flanking graceful eastern/right-rear arc framing right of Moon (az ~ +60..+160 deg)
        "angle_deg": 72.0,
        "y0": -162.0,
        "lx_min": -215.0,
        "lx_max": 145.0,
        "waves": [(24.0, 0.018, 2.7), (10.0, 0.046, 1.2), (3.6, 0.102, 0.3)],
        "warp": (10.5, 0.036, 1.4),
        "half_w_km": 5.8,
        "h_scale": 1.04,
        "intensity": 0.28,
        "seed": 303,
    },
]

CHRISTMAS_AURORA_RIBBONS = [
    {
        # Graceful sweeping forward Alpine Christmas veil
        "angle_deg": -18.0,
        "y0": 116.0,
        "lx_min": -270.0,
        "lx_max": 18.0,
        "waves": [(24.0, 0.018, 1.5), (9.5, 0.045, 0.4), (3.4, 0.098, 2.1)],
        "warp": (9.5, 0.036, 1.9),
        "half_w_km": 6.2,
        "h_scale": 0.98,
        "intensity": 0.29,
        "seed": 404,
    },
    {
        # Dreamy high parallel crown ribbon overhead
        "angle_deg": -34.0,
        "y0": -52.0,
        "lx_min": -240.0,
        "lx_max": 195.0,
        "waves": [(19.0, 0.020, 0.6), (7.8, 0.050, 2.4), (3.0, 0.110, 1.1)],
        "warp": (8.0, 0.038, 0.5),
        "half_w_km": 6.6,
        "h_scale": 0.90,
        "intensity": 0.22,
        "seed": 505,
    },
    {
        # Flanking eastern-rear veil
        "angle_deg": 76.0,
        "y0": -170.0,
        "lx_min": -205.0,
        "lx_max": 140.0,
        "waves": [(22.0, 0.017, 1.1), (9.5, 0.044, 2.8), (3.4, 0.096, 1.7)],
        "warp": (9.5, 0.034, 2.6),
        "half_w_km": 6.4,
        "h_scale": 1.02,
        "intensity": 0.24,
        "seed": 606,
    },
]

THEME_CONFIGS = {
    "nordic": {
        "out_name": "sky_nordic_6k.webp",
        "seed": 20261201,
        "field_stars": 13200,
        "mw_stars_raw": 48000,   # ~10k kept after upper-hemi + dust occlusion -> ~23.3k total
        "hero_stars": 118,
        "jewel_stars": 14,
        "star_gain": 1.18,
        "warm_bias": 0.0,
        "mw_gran_gain": 0.48,
        "velvet_floor": np.array([0.00014, 0.00038, 0.00140], dtype=np.float32),
        "ambient_zenith": np.array([0.00048, 0.00125, 0.00440], dtype=np.float32),
        "ambient_horizon": np.array([0.00620, 0.02050, 0.03900], dtype=np.float32),
        "aurora_ribbons": NORDIC_AURORA_RIBBONS,
        "aurora_palette": {
            "fringe": np.array([0.82, 0.14, 0.48], dtype=np.float32),  # 427.8/670 nm N2 edge pinch
            "low": np.array([0.07, 1.00, 0.52], dtype=np.float32),     # 557.7 nm vivid emerald-mint
            "mid": np.array([0.05, 0.74, 0.72], dtype=np.float32),     # luminous arctic teal
            "high": np.array([0.38, 0.11, 0.68], dtype=np.float32),    # 630 nm soft violet crown
        },
        "moon_tint": np.array([0.95, 0.98, 1.00], dtype=np.float32),
        "earthshine_tint": np.array([0.0072, 0.0112, 0.0195], dtype=np.float32),
        "halo22_strength": 0.014,
        "halo22_tint": np.array([0.74, 0.88, 1.00], dtype=np.float32),
        "exposure": 1.12,
        "contrast": 1.04,
    },
    "christmas": {
        "out_name": "sky_christmas_6k.webp",
        "seed": 20261225,
        "field_stars": 14000,
        "mw_stars_raw": 46000,   # ~11.5k kept -> ~25.6k total
        "hero_stars": 124,
        "jewel_stars": 14,
        "star_gain": 1.24,
        "warm_bias": 0.30,
        "mw_gran_gain": 0.56,
        "velvet_floor": np.array([0.00024, 0.00022, 0.00145], dtype=np.float32),
        "ambient_zenith": np.array([0.00095, 0.00080, 0.00520], dtype=np.float32),
        "ambient_horizon": np.array([0.01950, 0.01080, 0.02850], dtype=np.float32),
        "aurora_ribbons": CHRISTMAS_AURORA_RIBBONS,
        "aurora_palette": {
            "fringe": np.array([0.98, 0.28, 0.52], dtype=np.float32),
            "low": np.array([0.14, 0.98, 0.58], dtype=np.float32),     # luminous emerald-mint rim
            "mid": np.array([0.96, 0.42, 0.56], dtype=np.float32),     # warm rose-magenta veil
            "high": np.array([0.58, 0.18, 0.66], dtype=np.float32),    # amber-violet / amethyst crown
        },
        "moon_tint": np.array([1.00, 0.93, 0.80], dtype=np.float32),
        "earthshine_tint": np.array([0.0092, 0.0080, 0.0140], dtype=np.float32),
        "halo22_strength": 0.012,
        "halo22_tint": np.array([1.00, 0.92, 0.82], dtype=np.float32),
        "exposure": 1.10,
        "contrast": 1.04,
    },
    "midnight": {
        "out_name": "sky_midnight_6k.webp",
        "seed": 20261231,
        "field_stars": 16200,
        "mw_stars_raw": 44000,   # ~13.0k kept -> ~29.3k total (richest stargazer density!)
        "hero_stars": 135,
        "jewel_stars": 16,
        "star_gain": 1.30,
        "warm_bias": -0.02,
        "mw_gran_gain": 0.66,
        "velvet_floor": np.array([0.00012, 0.00032, 0.00125], dtype=np.float32),
        "ambient_zenith": np.array([0.00030, 0.00072, 0.00310], dtype=np.float32),
        "ambient_horizon": np.array([0.00580, 0.01550, 0.03900], dtype=np.float32),
        "aurora_ribbons": [],    # Pure crystal-clear high-altitude stargazer mode!
        "aurora_palette": None,
        "moon_tint": np.array([0.96, 0.98, 1.00], dtype=np.float32),
        "earthshine_tint": np.array([0.0066, 0.0102, 0.0182], dtype=np.float32),
        "halo22_strength": 0.010,
        "halo22_tint": np.array([0.78, 0.88, 1.00], dtype=np.float32),
        "exposure": 1.13,
        "contrast": 1.05,
    },
}


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--hdr-dir", type=str, default="/tmp/sky_hdr_6k")
    parser.add_argument("--preview-dir", type=str, default="")
    parser.add_argument("--before-dir", type=str, default="")
    parser.add_argument("--themes", type=str, default="nordic,christmas,midnight")
    parser.add_argument("--quality", type=int, default=94)
    parser.add_argument("--method", type=int, default=5)
    return parser.parse_args()


def smoothstep(edge0, edge1, x):
    denom = edge1 - edge0
    if abs(denom) < 1e-8:
        return np.zeros_like(x, dtype=np.float32) if isinstance(x, np.ndarray) else 0.0
    t = np.clip((x - edge0) / denom, 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def srgb_hex_to_linear(hex_str):
    h = hex_str.lstrip("#")
    vals = np.array([int(h[i:i+2], 16) / 255.0 for i in (0, 2, 4)], dtype=np.float32)
    return np.where(vals <= 0.04045, vals / 12.92, np.power((vals + 0.055) / 1.055, 2.4)).astype(np.float32)


def dir_to_pixel(dirs, size):
    """Exact inverse of SkyCam FISHEYE_EQUIDISTANT 180 deg with rotation=(pi, 0, 0)."""
    half_pi = math.pi * 0.5
    xb = dirs[:, 0]
    yb = dirs[:, 1]
    zb = np.clip(dirs[:, 2], 0.0, 1.0)
    theta = np.arccos(zb)
    r = (theta / half_pi) * 0.5
    horiz = np.hypot(xb, yb)
    safe_h = np.where(horiz > 1e-8, horiz, 1.0)
    ux = np.where(horiz > 1e-8, xb / safe_h, 0.0)
    uy = np.where(horiz > 1e-8, yb / safe_h, 0.0)
    u = 0.5 + r * ux
    v = 0.5 + r * uy
    return u * size, v * size


def build_striation_luts(seed, length=4096):
    """
    Creates 3 vertically-correlated 1D periodic magnetic-field-line striation LUTs
    (sharp for crisp 104 km lower rim, medium for mid curtain, soft for diffuse 290 km crown)
    plus a smooth relative-height modulation LUT so aurora rays reach organic varying altitudes.
    """
    rng = np.random.default_rng(seed)
    x = np.linspace(0.0, 1.0, length, endpoint=False, dtype=np.float32)
    spec_sharp = np.zeros(length // 2 + 1, dtype=np.complex64)
    freqs = np.arange(length // 2 + 1, dtype=np.float32)
    phases = rng.uniform(0.0, 2.0 * math.pi, len(freqs))
    amps = rng.normal(0.0, 1.0, len(freqs))

    # Broad curtain clusters (f=3..18) + medium rippling pillars (f=22..75) + crisp fine rays (f=80..260)
    env_sharp = (
        1.10 * np.exp(-((freqs - 9.0) / 6.5) ** 2)
        + 0.85 * np.exp(-((freqs - 46.0) / 24.0) ** 2)
        + 0.58 * np.exp(-((freqs - 145.0) / 72.0) ** 2)
    )
    env_sharp[0] = 0.0
    spec_sharp = amps * env_sharp * np.exp(1j * phases)

    def to_lut(spec, blur_sigma_f, floor, ceiling, gamma=1.15):
        att = np.exp(-0.5 * (freqs / blur_sigma_f) ** 2)
        sig = np.fft.irfft(spec * att, n=length).astype(np.float32)
        sig -= sig.min()
        sig /= max(float(sig.max()), 1e-6)
        sig = np.power(sig, gamma)
        return (floor + (ceiling - floor) * sig).astype(np.float32)

    lut_sharp = to_lut(spec_sharp, blur_sigma_f=240.0, floor=0.14, ceiling=1.35, gamma=1.28)
    lut_mid = to_lut(spec_sharp, blur_sigma_f=95.0, floor=0.20, ceiling=1.18, gamma=1.10)
    lut_soft = to_lut(spec_sharp, blur_sigma_f=34.0, floor=0.28, ceiling=1.05, gamma=0.95)
    lut_height = to_lut(spec_sharp, blur_sigma_f=22.0, floor=0.66, ceiling=1.22, gamma=1.0)
    # Periodic subtle ripple in lower rim altitude
    lut_alt_jit = (0.045 * np.sin(2.0 * math.pi * x * 11.0 + 0.7) + 0.025 * np.sin(2.0 * math.pi * x * 23.0 + 1.9)).astype(np.float32)
    return lut_sharp, lut_mid, lut_soft, lut_height, lut_alt_jit


def add_aurora_and_lunar_halo(img, cfg):
    """
    Renders native-6K 3D geomagnetic-shell vertical-ray aurora borealis arcs (when configured)
    and the asymmetric 22-deg winter ice-crystal lunar halo in low-memory 512-row float32 strips.
    Because each aurora ribbon is integrated across 28 true curved-Earth altitude shells
    (104..294 km), all fine striations converge naturally toward the zenith and fold with
    authentic perspective edge-on brightening!
    """
    t0 = time.time()
    h, w, _ = img.shape
    ribbons = cfg["aurora_ribbons"]
    pal = cfg["aurora_palette"]
    halo_str = cfg["halo22_strength"]
    halo_tint = cfg["halo22_tint"]

    # Prepare 44 dense altitude slices (denser near 104 km rim -> zero horizontal slice stepping!)
    n_slices = 44
    t_vals = np.linspace(0.0, 1.0, n_slices, dtype=np.float32)
    h_vals = 104.0 + 190.0 * np.power(t_vals, 1.55)
    dt_weights = np.gradient(t_vals).astype(np.float32)
    # Normalize sum of weights so total integrated radiance stays calibrated
    dt_weights /= np.sum(dt_weights)

    ribbon_data = []
    if ribbons and pal is not None:
        for rb in ribbons:
            ang = math.radians(rb["angle_deg"])
            luts = build_striation_luts(rb["seed"])
            max_amp = sum(a for a, _, _ in rb["waves"]) + 38.0
            ribbon_data.append((rb, math.cos(ang), math.sin(ang), luts, max_amp))

    # Build orthonormal basis around MOON_DIR for wispy azimuth modulation of the 22-deg halo
    m_dir = MOON_DIR.astype(np.float32)
    ref = np.array([0.0, 0.0, 1.0], dtype=np.float32)
    m_u = np.cross(ref, m_dir)
    m_u /= np.linalg.norm(m_u)
    m_v = np.cross(m_dir, m_u)

    cos_22_min = math.cos(math.radians(34.0))
    cos_22_max = math.cos(math.radians(13.0))

    x_norm = ((np.arange(w, dtype=np.float32) + 0.5) / w) - 0.5
    strip_h = 512

    for y0 in range(0, h, strip_h):
        y1 = min(h, y0 + strip_h)
        y_norm = ((np.arange(y0, y1, dtype=np.float32) + 0.5) / h) - 0.5
        du = x_norm[None, :]
        dv = y_norm[:, None]
        r = np.hypot(du, dv)
        inside = r <= 0.498
        if not np.any(inside):
            continue

        iy_in, ix_in = np.nonzero(inside)
        r_in = r[iy_in, ix_in]
        safe_r = np.maximum(r_in, 1e-6)
        theta = r_in * math.pi
        sin_t = np.sin(theta)
        dz = np.cos(theta)
        dx = sin_t * (du[0, ix_in] / safe_r)
        dy = sin_t * (dv[iy_in, 0] / safe_r)

        acc = np.zeros((len(r_in), 3), dtype=np.float32)

        # Smooth lunar clearance factor so aurora frames the moon without washing out its halo
        mdot = np.clip(dx * m_dir[0] + dy * m_dir[1] + dz * m_dir[2], -1.0, 1.0)
        moon_ang_deg = np.degrees(np.arccos(mdot))

        # --- A. 3D Volumetric-Shell Aurora Borealis ---
        if ribbon_data:
            hor_fade = smoothstep(0.03, 0.16, dz)
            moon_clear = smoothstep(5.5, 14.5, moon_ang_deg)
            # Only pixels with dz > 0.03 and non-zero moon clearance contribute
            base_mask = (hor_fade * moon_clear) > 0.002
            if np.any(base_mask):
                for rb, ca, sa, (lut_s, lut_m, lut_f, lut_h, lut_j), max_amp in ribbon_data:
                    lx_min = rb["lx_min"]
                    lx_span = rb["lx_max"] - lx_min
                    y0_c = rb["y0"]
                    w0 = rb["half_w_km"]
                    h_scale = rb["h_scale"]
                    gain = rb["intensity"] * 7.8  # scaled against normalized dt_weights
                    waves = rb["waves"]
                    wa, wk, wp = rb["warp"]
                    lut_len = len(lut_s)

                    for si in range(n_slices):
                        t = float(t_vals[si])
                        alt_km = 104.0 + (float(h_vals[si]) - 104.0) * h_scale
                        rdz = EARTH_RADIUS_KM * dz
                        s_dist = np.sqrt(rdz * rdz + 2.0 * EARTH_RADIUS_KM * alt_km + alt_km * alt_km) - rdz
                        gx = s_dist * dx
                        gy = s_dist * dy

                        lx = gx * ca + gy * sa
                        ly = -gx * sa + gy * ca

                        cand = base_mask & (lx > lx_min) & (lx < rb["lx_max"]) & (np.abs(ly - y0_c) < max_amp)
                        if not np.any(cand):
                            continue

                        lxc = lx[cand]
                        lyc = ly[cand]

                        # Subtle domain warp along arc for crisp serpentine aurora folds
                        lxw = lxc + wa * np.sin(wk * lxc + wp)
                        yc = np.full_like(lxw, y0_c)
                        dy_dlx = np.zeros_like(lxw)
                        for amp, freq, phase in waves:
                            ang_w = freq * lxw + phase
                            yc += amp * np.sin(ang_w)
                            dy_dlx += amp * freq * np.cos(ang_w)

                        dist = (lyc - yc) / np.sqrt(1.0 + dy_dlx * dy_dlx)
                        half_w = w0 * (0.72 + 1.85 * (t ** 1.18))
                        sheet = np.exp(-0.5 * (dist / half_w) ** 2)
                        keep = sheet > 0.015
                        if not np.any(keep):
                            continue

                        idx_c = np.nonzero(cand)[0][keep]
                        sheet = sheet[keep]
                        u = np.clip((lxc[keep] - lx_min) / lx_span, 0.0, 1.0)
                        end_env = np.power(np.maximum(np.sin(u * math.pi), 0.0), 1.95)

                        li = (u * lut_len).astype(np.int32) & (lut_len - 1)
                        # Blend sharp -> mid -> soft vertical striations as altitude climbs
                        if t < 0.42:
                            ft = t / 0.42
                            ray = lut_s[li] * (1.0 - ft) + lut_m[li] * ft
                        else:
                            ft = (t - 0.42) / 0.58
                            ray = lut_m[li] * (1.0 - ft) + lut_f[li] * ft

                        # Effective normalized altitude modulated by per-pillar height & tiny bottom ripple
                        t_eff = (t - lut_j[li]) / lut_h[li]
                        v_rise = smoothstep(0.0, 0.065, t_eff)
                        v_decay = np.exp(-np.maximum(t_eff, 0.0) * 2.55) * (1.0 - smoothstep(0.68, 1.08, t_eff))
                        # Crisp luminous lower ionization rim peak right above t_eff = 0.05
                        rim = 0.65 * np.exp(-((t_eff - 0.055) / 0.036) ** 2)
                        vert = v_rise * (v_decay + rim)

                        # Spectral emission color along altitude
                        c_low = pal["low"]
                        c_mid = pal["mid"]
                        c_high = pal["high"]
                        c_fr = pal["fringe"]
                        f_lm = smoothstep(0.08, 0.44, t_eff)[:, None]
                        f_mh = smoothstep(0.42, 0.88, t_eff)[:, None]
                        col = c_low * (1.0 - f_lm) + c_mid * f_lm
                        col = col * (1.0 - f_mh) + c_high * f_mh
                        # Whisper of nitrogen rose-magenta right along the very brightest folded lower rim
                        fr_w = (np.exp(-((t_eff - 0.025) / 0.018) ** 2) * smoothstep(0.55, 1.25, ray) * 0.48)[:, None]
                        col = col * (1.0 - fr_w) + c_fr * fr_w

                        weight = (sheet * end_env * ray * vert * hor_fade[idx_c] * moon_clear[idx_c] * gain * float(dt_weights[si]))[:, None]
                        acc[idx_c] += col * weight

        # --- B. Soft Misty 22-deg Winter Ice-Crystal Lunar Halo ---
        if halo_str > 0.0:
            hmask = (mdot >= cos_22_min) & (mdot <= cos_22_max)
            if np.any(hmask):
                ang = moon_ang_deg[hmask]
                px_m = dx[hmask] * m_u[0] + dy[hmask] * m_u[1] + dz[hmask] * m_u[2]
                py_m = dx[hmask] * m_v[0] + dy[hmask] * m_v[1] + dz[hmask] * m_v[2]
                phi_m = np.arctan2(py_m, px_m)
                # Ethereal wispy high-altitude ice-cirrus modulation (never a sterile compass ring)
                cirrus = (
                    0.56
                    + 0.28 * np.sin(phi_m * 2.0 + 0.9)
                    + 0.16 * np.cos(phi_m * 4.0 - 1.3)
                    + 0.10 * np.sin(phi_m * 7.0 + ang * 0.42)
                )
                cirrus = np.clip(cirrus, 0.16, 1.06)

                def halo_profile(a, peak):
                    inner = np.exp(-((peak - a) / 1.35) ** 2)
                    outer = np.exp(-((a - peak) / 3.60) ** 2)
                    return np.where(a < peak, inner, outer)

                # Whisper-delicate icy chromatic dispersion (cool frost sheen, no brown pencil line)
                hr = halo_profile(ang, 21.92)
                hg = halo_profile(ang, 22.02)
                hb = halo_profile(ang, 22.14)
                mist = 0.28 * np.exp(-((ang - 22.4) / 5.4) ** 2)
                h_ext = smoothstep(0.04, 0.22, dz[hmask])
                h_col = (np.stack([hr + mist, hg + mist, hb + mist], axis=-1) * halo_tint[None, :]) * (
                    cirrus * h_ext * halo_str
                )[:, None]
                acc[hmask] += h_col

        img[y0 + iy_in, ix_in] += acc

    label = f"{len(ribbon_data)} aurora ribbons + 22-deg halo" if ribbon_data else "22-deg halo (clear sky)"
    print(f"  [Aurora/Halo] Composited {label} in {time.time() - t0:.1f}s")


def add_mw_micro_granulation(img, cfg):
    """
    Adds ultra-fine native-6K unresolved star-cloud granulation strictly inside luminous
    Milky Way regions (above ambient sky, outside dust lanes & Moon halo) so 1:1 6K crops
    show crisp photographic stellar texture instead of smooth gradients.
    """
    gain = cfg["mw_gran_gain"]
    if gain <= 0.0:
        return
    h, w, _ = img.shape
    rng = np.random.default_rng(cfg["seed"] + 313)
    z_col = cfg["ambient_zenith"]
    h_col = cfg["ambient_horizon"]
    z_lum = float(0.2126 * z_col[0] + 0.7152 * z_col[1] + 0.0722 * z_col[2])
    h_lum = float(0.2126 * h_col[0] + 0.7152 * h_col[1] + 0.0722 * h_col[2])

    m_dir = MOON_DIR.astype(np.float32)
    x_norm = ((np.arange(w, dtype=np.float32) + 0.5) / w) - 0.5
    strip_h = 512
    for y0 in range(0, h, strip_h):
        y1 = min(h, y0 + strip_h)
        y_norm = ((np.arange(y0, y1, dtype=np.float32) + 0.5) / h) - 0.5
        r = np.hypot(x_norm[None, :], y_norm[:, None])
        theta = np.minimum(r, 0.5) * math.pi
        dz = np.cos(theta)
        amb = z_lum + (h_lum - z_lum) * np.power(1.0 - dz, 3.0)

        patch = img[y0:y1]
        lum = 0.2126 * patch[:, :, 0] + 0.7152 * patch[:, :, 1] + 0.0722 * patch[:, :, 2]
        excess = np.clip((lum - amb - 0.016) / 0.14, 0.0, 1.0)
        # Keep away from the lunar aureole so granulation stays purely in the Milky Way
        safe_r = np.maximum(r, 1e-6)
        sin_t = np.sin(theta)
        mdot = (
            sin_t * (x_norm[None, :] / safe_r) * m_dir[0]
            + sin_t * (y_norm[:, None] / safe_r) * m_dir[1]
            + dz * m_dir[2]
        )
        excess *= smoothstep(math.cos(math.radians(20.0)), math.cos(math.radians(26.0)), mdot)
        excess *= (r < 0.485).astype(np.float32)
        if np.max(excess) < 0.01:
            continue

        noise = rng.random((y1 - y0, w), dtype=np.float32)
        # Sparse fine sparkle distribution mimicking unresolved faint star dust
        spark = np.power(np.clip((noise - 0.62) / 0.38, 0.0, 1.0), 3.2) * excess * gain * 0.095
        tint = np.clip(patch / np.maximum(lum[:, :, None], 0.015), 0.72, 1.32)
        patch += spark[:, :, None] * tint


def pad_outside_fisheye_circle(img):
    """Smoothly extends the calm horizon ring outward so mipmapping never bleeds black."""
    h, w, _ = img.shape
    cy = (h - 1) * 0.5
    cx = (w - 1) * 0.5
    x_idx = np.arange(w, dtype=np.float32)
    y_idx = np.arange(h, dtype=np.float32)
    dx = (x_idx - cx) / w
    dy = (y_idx - cy) / h

    strip_h = 512
    for y0 in range(0, h, strip_h):
        y1 = min(h, y0 + strip_h)
        r = np.hypot(dx[None, :], dy[y0:y1, None])
        outside = r > 0.494
        if not np.any(outside):
            continue
        oy, ox = np.nonzero(outside)
        r_out = r[oy, ox]
        scale = 0.488 / np.maximum(r_out, 1e-6)
        sx = np.clip(np.round(cx + dx[ox] * w * scale).astype(np.int32), 0, w - 1)
        sy = np.clip(np.round(cy + dy[y0 + oy] * h * scale).astype(np.int32), 0, h - 1)
        fade = np.clip(1.0 - (r_out - 0.494) * 1.15, 0.68, 1.0)[:, None].astype(np.float32)
        img[y0 + oy, ox] = img[sy, sx] * fade
    return img


def spectral_star_colors(n, rng, warm_bias=0.0):
    """Authentic Planck blackbody spectral star colors in linear RGB."""
    c_ob = srgb_hex_to_linear("#9BB8FF")
    c_a = srgb_hex_to_linear("#F5F8FF")
    c_fg = srgb_hex_to_linear("#FFF2D8")
    c_k = srgb_hex_to_linear("#FFC98A")
    c_m = srgb_hex_to_linear("#FFA372")

    t = np.clip(rng.random(n).astype(np.float32) + warm_bias * 0.16, 0.0, 1.0)
    stops = [(0.00, c_ob), (0.24, c_a), (0.56, c_fg), (0.82, c_k), (1.00, c_m)]
    colors = np.empty((n, 3), dtype=np.float32)
    for (t0, c0), (t1, c1) in zip(stops[:-1], stops[1:]):
        mask = (t >= t0) & (t <= t1) if t1 == 1.0 else (t >= t0) & (t < t1)
        if np.any(mask):
            f = ((t[mask] - t0) / max(t1 - t0, 1e-6))[:, None]
            colors[mask] = c0 * (1.0 - f) + c1 * f
    return colors


def splat_stars_basic(img, px, py, colors, intensities, sigmas):
    """Vectorized sub-pixel Gaussian PSF splatting for faint & mid-magnitude pinpoint stars."""
    h, w, _ = img.shape
    buckets = [
        (0.0, 0.66, 3),   # razor-sharp 1.0-1.5 px FWHM faint stars
        (0.66, 1.15, 6),  # crisp 1.6-2.7 px mid-magnitude stars
    ]
    for s_lo, s_hi, rad in buckets:
        mask = (sigmas >= s_lo) & (sigmas < s_hi)
        if not np.any(mask):
            continue
        x_f = px[mask]
        y_f = py[mask]
        col = colors[mask] * intensities[mask, None]
        sig = sigmas[mask]

        ix = np.floor(x_f).astype(np.int32)
        iy = np.floor(y_f).astype(np.int32)
        fx = (x_f - ix).astype(np.float32)
        fy = (y_f - iy).astype(np.float32)

        valid = (ix >= rad) & (ix < w - rad - 1) & (iy >= rad) & (iy < h - rad - 1)
        if not np.any(valid):
            continue
        ix, iy, fx, fy, col, sig = ix[valid], iy[valid], fx[valid], fy[valid], col[valid], sig[valid]
        inv_2s2 = (0.5 / (sig * sig)).astype(np.float32)
        inv_rh = (1.0 / (sig * 2.1)).astype(np.float32)

        for oy in range(-rad, rad + 1):
            dy = oy - fy
            dy2 = dy * dy
            wy = np.exp(-dy2 * inv_2s2)
            yy = iy + oy
            for ox in range(-rad, rad + 1):
                if ox * ox + oy * oy > (rad + 0.5) * (rad + 0.5):
                    continue
                dx = ox - fx
                dx2 = dx * dx
                r2 = dx2 + dy2
                dist = np.sqrt(r2)
                win = np.clip((rad - dist) / max(1.2, rad * 0.30), 0.0, 1.0)
                win = win * win * (3.0 - 2.0 * win)
                weight = wy * np.exp(-dx2 * inv_2s2)
                if rad >= 6:
                    weight = weight + 0.055 * np.exp(-dist * inv_rh)
                np.add.at(img, (yy, ix + ox), col * (weight * win)[:, None])


def splat_hero_and_jewel_stars(img, px, py, colors, intensities, sigmas, with_spikes=False):
    """
    Per-star high-precision PSF for the ~115-135 luminous hero stars (with vivid colored
    exponential Airy-disc bloom halos) and 12-16 brightest jewel stars (adds delicate,
    razor-fine 4-point diffraction spikes tilted at 24 deg — never cartoonish thick crosses).
    """
    h, w, _ = img.shape
    spike_angle = math.radians(24.0)
    ca = math.cos(spike_angle)
    sa = math.sin(spike_angle)
    white = np.array([1.0, 0.995, 0.99], dtype=np.float32)

    for i in range(len(px)):
        xf = float(px[i])
        yf = float(py[i])
        sig = float(sigmas[i])
        inten = float(intensities[i])
        c = colors[i]
        rad = int(math.ceil(28 if with_spikes else 18))

        ix0 = max(0, int(math.floor(xf)) - rad)
        ix1 = min(w, int(math.ceil(xf)) + rad + 1)
        iy0 = max(0, int(math.floor(yf)) - rad)
        iy1 = min(h, int(math.ceil(yf)) + rad + 1)
        if ix1 <= ix0 or iy1 <= iy0:
            continue

        dx = (np.arange(ix0, ix1, dtype=np.float32) + 0.5) - xf
        dy = (np.arange(iy0, iy1, dtype=np.float32) + 0.5) - yf
        gx, gy = np.meshgrid(dx, dy)
        r2 = gx * gx + gy * gy
        dist = np.sqrt(r2)
        win = smoothstep(float(rad), float(rad) * 0.62, dist)

        # Razor-sharp luminous core (gently white-hot) + saturated colored Airy-disc halo
        core = np.exp(-0.5 * r2 / (sig * sig)) * inten
        halo_inner = np.exp(-dist / (sig * 2.9)) * inten * 0.145
        halo_outer = np.exp(-dist / (sig * 7.8)) * inten * 0.024

        core_col = (0.58 * white + 0.42 * c)[None, None, :]
        # Keep halo richly spectral so O/B sapphire & K/M amber jewel colors pop against black sky
        halo_col = np.power(np.clip(c, 0.02, 1.0), 1.18)[None, None, :]
        patch = (core[:, :, None] * core_col + (halo_inner + halo_outer)[:, :, None] * halo_col) * win[:, :, None]

        if with_spikes:
            # Rotated slender 4-point optical diffraction spikes (transverse sigma = 0.40 px)
            rx = gx * ca + gy * sa
            ry = -gx * sa + gy * ca
            s1 = np.exp(-0.5 * (ry / 0.40) ** 2) * np.exp(-np.abs(rx) / (7.6 + sig * 1.4))
            s2 = np.exp(-0.5 * (rx / 0.40) ** 2) * np.exp(-np.abs(ry) / (7.6 + sig * 1.4))
            spike_col = (0.68 * c + 0.32 * white)[None, None, :]
            patch += ((s1 + s2) * inten * 0.095 * win)[:, :, None] * spike_col

        img[iy0:iy1, ix0:ix1] += patch


def add_astronomical_starfield(img, mw_lum, cfg):
    """
    Composites ~23k-30k 3D-ray-projected stars:
      1. Dust-occluded Milky Way micro-stars (weighted by pre-aurora Cycles MW luminance)
      2. Isotropic all-sky faint & mid-magnitude field stars (power-law luminosity curve)
      3. ~115-135 luminous hero stars with vivid spectral Airy-disc halos
      4. 14-16 brightest jewel stars well-spaced overhead with delicate fine 4-point spikes
    """
    h, w, _ = img.shape
    rng = np.random.default_rng(cfg["seed"])

    ref = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    g_u = np.cross(ref, GAL_POLE)
    g_u /= np.linalg.norm(g_u)
    g_v = np.cross(GAL_POLE, g_u)

    # --- A. Dust-occluded Milky Way micro-stars ---
    n_mw = cfg["mw_stars_raw"]
    lon = rng.uniform(0.0, 2.0 * math.pi, n_mw)
    lat = np.clip(rng.normal(0.0, 0.140, n_mw), -0.52, 0.52)
    cos_lat = np.cos(lat)
    dirs_mw = (
        (cos_lat * np.cos(lon))[:, None] * g_u[None, :]
        + (cos_lat * np.sin(lon))[:, None] * g_v[None, :]
        + np.sin(lat)[:, None] * GAL_POLE[None, :]
    )
    keep_mw = (dirs_mw[:, 2] > 0.032) & ((dirs_mw @ MOON_DIR) < math.cos(math.radians(2.0)))
    dirs_mw = dirs_mw[keep_mw]
    px_mw, py_mw = dir_to_pixel(dirs_mw, w)
    ix_mw = np.clip(px_mw.astype(np.int32), 0, w - 1)
    iy_mw = np.clip(py_mw.astype(np.int32), 0, h - 1)

    local_lum = mw_lum[iy_mw, ix_mw]
    dust_w = np.clip((local_lum - 0.006) / 0.052, 0.04, 1.0)
    keep_dust = rng.random(len(dirs_mw)) < (0.14 + 0.86 * dust_w)
    dirs_mw, px_mw, py_mw, dust_w = dirs_mw[keep_dust], px_mw[keep_dust], py_mw[keep_dust], dust_w[keep_dust]

    m_mw = len(dirs_mw)
    u_mw = rng.random(m_mw).astype(np.float32)
    intens_mw = (0.12 + 1.05 * np.power(u_mw, 3.8)) * dust_w.astype(np.float32) * cfg["star_gain"]
    intens_mw *= np.clip((dirs_mw[:, 2] - 0.025) / 0.18, 0.18, 1.0).astype(np.float32)
    sig_mw = (0.43 + 0.24 * np.power(u_mw, 2.8)).astype(np.float32)
    col_mw = spectral_star_colors(m_mw, rng, warm_bias=cfg["warm_bias"] + 0.08)
    splat_stars_basic(img, px_mw, py_mw, col_mw, intens_mw, sig_mw)

    # --- B. Isotropic faint & mid-magnitude field stars ---
    n_f = cfg["field_stars"]
    z = rng.uniform(0.032, 1.0, n_f)
    phi = rng.uniform(0.0, 2.0 * math.pi, n_f)
    r_xy = np.sqrt(1.0 - z * z)
    dirs_f = np.stack([r_xy * np.cos(phi), r_xy * np.sin(phi), z], axis=-1)
    dirs_f = dirs_f[(dirs_f @ MOON_DIR) < math.cos(math.radians(2.0))]
    m_f = len(dirs_f)
    px_f, py_f = dir_to_pixel(dirs_f, w)

    u = rng.random(m_f).astype(np.float32)
    intens_f = np.empty(m_f, dtype=np.float32)
    sig_f = np.empty(m_f, dtype=np.float32)

    t_faint = u < 0.80
    f0 = u[t_faint] / 0.80
    intens_f[t_faint] = 0.16 + 0.72 * np.power(f0, 2.5)
    sig_f[t_faint] = 0.44 + 0.18 * f0  # FWHM ~ 1.04-1.46 px

    t_mid = ~t_faint
    f1 = (u[t_mid] - 0.80) / 0.20
    intens_f[t_mid] = 0.92 + 1.95 * np.power(f1, 1.9)
    sig_f[t_mid] = 0.68 + 0.34 * f1    # FWHM ~ 1.60-2.40 px

    intens_f *= np.clip((dirs_f[:, 2] - 0.025) / 0.18, 0.20, 1.0).astype(np.float32) * cfg["star_gain"]
    col_f = spectral_star_colors(m_f, rng, warm_bias=cfg["warm_bias"])
    splat_stars_basic(img, px_f, py_f, col_f, intens_f, sig_f)

    # --- C. ~115-135 luminous hero stars with vivid Airy-disc halos ---
    n_hero = cfg["hero_stars"]
    zh = rng.uniform(0.18, 0.996, n_hero * 2)
    phih = rng.uniform(0.0, 2.0 * math.pi, n_hero * 2)
    rh = np.sqrt(1.0 - zh * zh)
    dirs_h = np.stack([rh * np.cos(phih), rh * np.sin(phih), zh], axis=-1)
    dirs_h = dirs_h[(dirs_h @ MOON_DIR) < math.cos(math.radians(4.2))][:n_hero]
    px_h, py_h = dir_to_pixel(dirs_h, w)
    uh = rng.random(len(dirs_h)).astype(np.float32)
    intens_h = (2.8 + 2.8 * np.power(uh, 1.5)) * cfg["star_gain"]
    sig_h = (0.86 + 0.26 * uh).astype(np.float32)
    col_h = spectral_star_colors(len(dirs_h), rng, warm_bias=cfg["warm_bias"])
    splat_hero_and_jewel_stars(img, px_h, py_h, col_h, intens_h, sig_h, with_spikes=False)

    # --- D. 14-16 brightest jewel stars (well-spaced, delicate 4-point diffraction spikes) ---
    n_jewel = cfg["jewel_stars"]
    jewel_dirs = []
    min_sep_cos = math.cos(math.radians(10.5))
    moon_sep_cos = math.cos(math.radians(7.0))
    # Deterministic first anchor right beside the Milky Way dust-lane crop region so 1:1 preview verifies spikes
    attempts = 0
    while len(jewel_dirs) < n_jewel and attempts < 8000:
        attempts += 1
        zj = rng.uniform(math.sin(math.radians(28.0)), math.sin(math.radians(82.0)))
        pj = rng.uniform(0.0, 2.0 * math.pi)
        rj = math.sqrt(1.0 - zj * zj)
        cand = np.array([rj * math.cos(pj), rj * math.sin(pj), zj], dtype=np.float64)
        if cand @ MOON_DIR > moon_sep_cos:
            continue
        if any(cand @ prev > min_sep_cos for prev in jewel_dirs):
            continue
        jewel_dirs.append(cand)
    dirs_j = np.stack(jewel_dirs, axis=0)
    px_j, py_j = dir_to_pixel(dirs_j, w)
    uj = rng.random(len(dirs_j)).astype(np.float32)
    intens_j = (5.4 + 3.2 * uj) * cfg["star_gain"]
    sig_j = (1.12 + 0.20 * uj).astype(np.float32)
    col_j = spectral_star_colors(len(dirs_j), rng, warm_bias=cfg["warm_bias"])
    splat_hero_and_jewel_stars(img, px_j, py_j, col_j, intens_j, sig_j, with_spikes=True)

    total = m_mw + m_f + len(dirs_h) + len(dirs_j)
    print(f"  [Stars] Composited {total:,} stars ({m_mw:,} MW + {m_f:,} field + {len(dirs_h)} hero + {len(dirs_j)} spiked jewels)")
    return px_j, py_j


def fbm_2d(u, v, octaves=6, seed=42):
    """Smooth periodic value-noise FBM in pure NumPy."""
    rng = np.random.default_rng(seed)
    total = np.zeros_like(u, dtype=np.float32)
    amp = 0.5
    freq = 1.0
    norm = 0.0
    for oct_idx in range(octaves):
        grid = rng.random((64, 64), dtype=np.float32)
        ux = (u * freq * 2.8 + oct_idx * 7.3) % 64.0
        vy = (v * freq * 2.8 + oct_idx * 13.7) % 64.0
        x0 = np.floor(ux).astype(np.int32) & 63
        y0 = np.floor(vy).astype(np.int32) & 63
        x1 = (x0 + 1) & 63
        y1 = (y0 + 1) & 63
        fx = (ux - np.floor(ux)).astype(np.float32)
        fy = (vy - np.floor(vy)).astype(np.float32)
        sx = fx * fx * fx * (fx * (fx * 6.0 - 15.0) + 10.0)
        sy = fy * fy * fy * (fy * (fy * 6.0 - 15.0) + 10.0)
        val = (grid[y0, x0] * (1.0 - sx) + grid[y0, x1] * sx) * (1.0 - sy) + (
            grid[y1, x0] * (1.0 - sx) + grid[y1, x1] * sx
        ) * sy
        total += val * amp
        norm += amp
        amp *= 0.52
        freq *= 2.06
    return total / norm


def composite_crescent_moon(img, pre_star_patch, cfg):
    """
    Renders a 4x supersampled telescopic waxing crescent moon at (az=35 deg, el=42 deg):
      - Authentic eastern-limb dark basaltic maria basins + domain-warped FBM highlands
      - 220 procedural spherical impact craters (depressed bowls, raised rims, central peaks)
        casting crisp telescopic relief along the terminator
      - Properly exposed Lommel-Seeliger lunar shading (zero solid-white clipping on maria!)
      - Physically grounded foreground sky integration: the dark lunar disc blocks background
        stars while retaining the smooth foreground atmospheric veil + delicate earthshine
      - Smooth outer atmospheric crescent glare with ZERO hard clip lines on the dark disc
    """
    h, w, _ = img.shape
    moon_px, moon_py = dir_to_pixel(MOON_DIR[None, :], w)
    mx, my = float(moon_px[0]), float(moon_py[0])

    r_px = 1.60 * (w / 180.0)  # ~54.6 px radius (~109 px diameter)
    pad = int(math.ceil(r_px * 5.2))

    x0 = max(0, int(math.floor(mx)) - pad)
    x1 = min(w, int(math.ceil(mx)) + pad + 1)
    y0 = max(0, int(math.floor(my)) - pad)
    y1 = min(h, int(math.ceil(my)) + pad + 1)

    pw = x1 - x0
    ph = y1 - y0
    ss = 4

    sx = ((np.arange(pw * ss, dtype=np.float32) + 0.5) / ss + x0 - mx) / r_px
    sy = ((np.arange(ph * ss, dtype=np.float32) + 0.5) / ss + y0 - my) / r_px
    gx, gy = np.meshgrid(sx, sy)
    rr2 = gx * gx + gy * gy
    rr = np.sqrt(rr2)
    nz = np.sqrt(np.maximum(0.0, 1.0 - rr2))
    nx = gx
    ny = -gy

    # Sun direction for an elegant ~31% waxing crescent lit from lower-right
    sun_dir = np.array([0.85, -0.32, -0.42], dtype=np.float32)
    sun_dir /= np.linalg.norm(sun_dir)

    # Spherical selenographic coordinates (realistic limb foreshortening!)
    lon_m = np.arctan2(nx, np.maximum(nz, 0.04))
    lat_m = np.arcsin(np.clip(ny, -1.0, 1.0))

    # Domain-warped FBM for organic lunar maria & mottled highlands
    warp_x = (fbm_2d(lon_m * 0.9 + 1.3, lat_m * 0.9 - 2.1, octaves=4, seed=71) - 0.5) * 0.34
    warp_y = (fbm_2d(lon_m * 0.9 - 3.7, lat_m * 0.9 + 0.8, octaves=4, seed=73) - 0.5) * 0.34
    maria_noise = fbm_2d(lon_m * 1.1 + warp_x + 2.1, lat_m * 1.1 + warp_y - 1.4, octaves=6, seed=777)
    fine_noise = fbm_2d(lon_m * 5.6 - 0.5, lat_m * 5.6 + 3.1, octaves=6, seed=1337)
    micro_noise = fbm_2d(lon_m * 16.0 + 4.2, lat_m * 16.0 - 1.9, octaves=4, seed=2029)

    # Iconic recognizable waxing-crescent lunar maria basins (Crisium, Fecunditatis, Tranquillitatis, Nectaris)
    # placed on the eastern/sunlit right side plus Mare Imbrium/Procellarum on the earthshine side
    basins = [
        (0.76, 0.24, 0.14, 0.11, 0.72),   # Mare Crisium (distinct dark oval near sunlit limb!)
        (0.66, -0.10, 0.22, 0.20, 0.64),  # Mare Fecunditatis
        (0.46, 0.18, 0.24, 0.22, 0.58),   # Mare Tranquillitatis
        (0.48, -0.32, 0.16, 0.15, 0.56),  # Mare Nectaris
        (0.28, 0.42, 0.22, 0.20, 0.52),   # Mare Serenitatis (straddling terminator)
        (0.72, -0.44, 0.12, 0.10, 0.46),  # Petavius / southern mare pocket
        (-0.32, 0.36, 0.30, 0.26, 0.54),  # Mare Imbrium (visible softly in earthshine)
        (-0.56, -0.05, 0.28, 0.36, 0.50), # Oceanus Procellarum
        (-0.20, -0.28, 0.22, 0.18, 0.46), # Mare Nubium
    ]
    basin_dark = np.zeros_like(rr)
    for bx, by, rx_b, ry_b, depth in basins:
        dx_b = (nx - bx + warp_x * 0.28) / rx_b
        dy_b = (ny - by + warp_y * 0.28) / ry_b
        d2 = dx_b * dx_b + dy_b * dy_b
        basin_dark = np.maximum(basin_dark, depth * np.exp(-d2 * 1.45) * (0.76 + 0.48 * maria_noise))

    maria_field = np.clip(basin_dark + np.clip((0.46 - maria_noise) / 0.26, 0.0, 1.0) * 0.36, 0.0, 0.92)

    # Procedural spherical impact craters (elevated rims, concave bowls, central peaks)
    # Only compute on pixels inside disc bounding box for speed
    height_map = (fine_noise * 0.60 + micro_noise * 0.40) * 0.018
    ejecta = np.zeros_like(rr)
    disc_sub = rr < 1.05
    if np.any(disc_sub):
        ys, xs = np.nonzero(disc_sub)
        iy_a, iy_b = int(ys.min()), int(ys.max()) + 1
        ix_a, ix_b = int(xs.min()), int(xs.max()) + 1
        nx_s = nx[iy_a:iy_b, ix_a:ix_b]
        ny_s = ny[iy_a:iy_b, ix_a:ix_b]
        nz_s = nz[iy_a:iy_b, ix_a:ix_b]
        h_sub = height_map[iy_a:iy_b, ix_a:ix_b]
        e_sub = ejecta[iy_a:iy_b, ix_a:ix_b]

        crng = np.random.default_rng(19690720)
        for _ in range(240):
            # Sample uniformly on visible lunar hemisphere
            cz = crng.uniform(0.08, 0.998)
            cphi = crng.uniform(0.0, 2.0 * math.pi)
            cr_xy = math.sqrt(1.0 - cz * cz)
            cx = cr_xy * math.cos(cphi)
            cy = cr_xy * math.sin(cphi)
            u_r = crng.random()
            rad_c = float(0.012 + 0.095 * (u_r ** 3.1))
            # 3D chord distance on unit sphere gives authentic foreshortened ellipses near the limb!
            d = np.sqrt((nx_s - cx) ** 2 + (ny_s - cy) ** 2 + (nz_s - cz) ** 2)
            local = d < rad_c * 1.65
            if not np.any(local):
                continue
            q = d[local] / rad_c
            # Depressed bowl (q < 0.85), crisp raised rim (q ~ 1.0), soft outer ejecta apron
            bowl = -np.clip(1.0 - (q / 0.86) ** 2, 0.0, 1.0) * 0.65
            rim = np.exp(-((q - 0.98) / 0.16) ** 2) * 0.55
            peak = np.exp(-(q / 0.18) ** 2) * 0.24 if rad_c > 0.045 else 0.0
            h_sub[local] += (bowl + rim + peak) * (0.018 + rad_c * 0.22)
            e_sub[local] += np.exp(-((q - 1.04) / 0.28) ** 2) * (0.08 + 0.18 * u_r)

    # Rich realistic albedo contrast: dark basalt maria (~0.24) vs bright highlands (~0.92)
    albedo = 0.88 - 0.62 * maria_field
    albedo *= 0.82 + 0.28 * fine_noise + 0.14 * (micro_noise - 0.5)
    albedo = np.clip(albedo + ejecta * (1.0 - maria_field * 0.55), 0.20, 1.00)

    # Subtle cool/warm mineral tint variation (mare slightly cooler slate-blue, highlands warm ivory-grey)
    mare_tint = np.array([0.84, 0.89, 0.98], dtype=np.float32)
    high_tint = np.array([1.00, 0.98, 0.94], dtype=np.float32)
    surf_tint = high_tint[None, None, :] * (1.0 - maria_field[:, :, None]) + mare_tint[None, None, :] * maria_field[:, :, None]

    # Perturbed normals from crater relief (strongest visual relief right along the terminator!)
    dh_x = np.gradient(height_map, axis=1) * 5.0
    dh_y = np.gradient(height_map, axis=0) * 5.0
    pnx = nx - dh_x
    pny = ny + dh_y
    pnz = nz
    plen = np.sqrt(pnx * pnx + pny * pny + pnz * pnz) + 1e-6
    pnx /= plen
    pny /= plen
    pnz /= plen

    ndotl = np.clip(pnx * sun_dir[0] + pny * sun_dir[1] + pnz * sun_dir[2], 0.0, 1.0)
    # Lommel-Seeliger lunar opposition shading: flat bright limb with crisp dramatic terminator relief
    ls_shade = np.power(ndotl, 0.68) / (np.power(ndotl, 0.68) + 0.44 * np.power(np.maximum(nz, 0.06), 0.52) + 1e-4)
    term_smooth = smoothstep(0.004, 0.068, ndotl)
    # Carefully exposed so dark Mare Crisium & cratered highlands stay textured (zero flat-white clipping!)
    sunlit = ls_shade * term_smooth * 1.28

    # Soft atmospheric limb softening (0.94..1.0) + clean AA edge
    disc_alpha = smoothstep(1.008, 0.986, rr)
    limb_soft = 0.86 + 0.14 * smoothstep(0.0, 0.32, nz)

    sun_rgb = (albedo * sunlit * limb_soft)[:, :, None] * surf_tint * cfg["moon_tint"][None, None, :]
    # Delicate bluish-silver earthshine illuminating the night hemisphere (maria softly readable!)
    earth_shade = (0.76 + 0.24 * nz) * (1.0 - term_smooth * 0.92)
    earth_rgb = (albedo * earth_shade)[:, :, None] * surf_tint * cfg["earthshine_tint"][None, None, :]
    moon_rgb_ss = (sun_rgb + earth_rgb) * disc_alpha[:, :, None]

    # Smooth sunlit-crescent-only tight limb glare (zero bright ring around the dark unlit limb!)
    s2x = float(sun_dir[0])
    s2y = float(-sun_dir[1])
    s2_len = math.hypot(s2x, s2y)
    s2x /= s2_len
    s2y /= s2_len
    d_lit = np.hypot(gx - s2x * 0.56, gy - s2y * 0.56)
    d_outer = np.maximum(rr - 0.98, 0.0)
    dir_cos = (gx * s2x + gy * s2y) / np.maximum(rr, 0.25)
    # Tight limb glare vanishes smoothly around the unlit dark hemisphere (no false eclipse rim!)
    lit_tight = smoothstep(-0.12, 0.58, dir_cos)
    glare_win = smoothstep(5.0, 2.8, rr)
    tight_glare = (0.145 * np.exp(-d_outer / 0.14) + 0.044 * np.exp(-d_outer / 0.60)) * lit_tight * (1.0 - disc_alpha)
    # Broad foreground Mie glare passes continuously across BOTH sky & dark lunar disc
    wide_glare = (0.020 * np.exp(-d_lit / 1.15) + 0.011 * np.exp(-d_lit / 2.65)) * (1.0 - term_smooth * 0.75 * disc_alpha)
    glare_rgb_ss = ((tight_glare + wide_glare) * glare_win)[:, :, None] * cfg["moon_tint"][None, None, :]

    moon_rgb = moon_rgb_ss.reshape(ph, ss, pw, ss, 3).mean(axis=(1, 3))
    alpha_ds = disc_alpha.reshape(ph, ss, pw, ss).mean(axis=(1, 3))
    glare_rgb = glare_rgb_ss.reshape(ph, ss, pw, ss, 3).mean(axis=(1, 3))

    # 100% of Earth's smooth foreground atmospheric scatter sits IN FRONT of the Moon, so the
    # unlit dark side occludes stars cleanly without ever looking darker than the adjacent sky!
    patch = img[y0:y1, x0:x1]
    atmo_bg = pre_star_patch
    img[y0:y1, x0:x1] = patch * (1.0 - alpha_ds[:, :, None]) + atmo_bg * alpha_ds[:, :, None] + moon_rgb + glare_rgb
    print(f"  [Moon] Composited 4x SS crescent moon at px=({mx:.1f}, {my:.1f}), diameter={r_px * 2:.1f} px")
    return int(round(mx)), int(round(my))


def filmic_tonemap_to_srgb_u8(hdr, exposure=1.10, contrast=1.04, seed=99, velvet_floor=None):
    """
    Hybrid luminance-preserving (65%) + per-channel (35%) ACES filmic tone-map:
    preserves vivid aurora emerald/violet, Milky Way ivory/rose, and spectral star halo hues
    while letting extreme star cores gently roll into luminous white.
    Follows exact linear -> sRGB transfer + fine triangular-PDF dithering (+/-1/255) for zero banding.
    """
    a, b, c, d, e = 2.51, 0.03, 2.43, 0.59, 0.14
    h, w, _ = hdr.shape
    u8 = np.empty((h, w, 3), dtype=np.uint8)
    rng = np.random.default_rng(seed)

    strip_h = 512
    for y0 in range(0, h, strip_h):
        y1 = min(h, y0 + strip_h)
        raw = np.nan_to_num(hdr[y0:y1], copy=False, nan=0.0, posinf=32.0, neginf=0.0)
        if velvet_floor is not None:
            raw = np.maximum(raw, velvet_floor[None, None, :])
        x = np.maximum(raw * exposure, 0.0)
        # Per-channel ACES
        aces_ch = np.clip((x * (a * x + b)) / (x * (c * x + d) + e), 0.0, 1.0)
        # Luminance-preserving ACES
        lum = 0.2126 * x[:, :, 0] + 0.7152 * x[:, :, 1] + 0.0722 * x[:, :, 2]
        lum_out = np.clip((lum * (a * lum + b)) / (lum * (c * lum + d) + e), 0.0, 1.0)
        scale = (lum_out / np.maximum(lum, 1e-6))[:, :, None]
        aces_lum = np.clip(x * scale, 0.0, 1.0)

        mapped = 0.65 * aces_lum + 0.35 * aces_ch
        if abs(contrast - 1.0) > 1e-4:
            mapped = np.power(mapped, contrast)

        srgb = np.where(
            mapped <= 0.0031308,
            mapped * 12.92,
            1.055 * np.power(np.maximum(mapped, 0.0031308), 1.0 / 2.4) - 0.055,
        )
        srgb = np.clip(srgb, 0.0, 1.0)

        # Triangular-PDF dithering (+/-1.0/255) eliminates all 8-bit dark-sky banding
        dither = (
            rng.random((y1 - y0, w, 1), dtype=np.float32)
            + rng.random((y1 - y0, w, 1), dtype=np.float32)
            - 1.0
        ) * (1.0 / 255.0)
        u8[y0:y1] = np.clip(np.round((srgb + dither) * 255.0), 0.0, 255.0).astype(np.uint8)
    return u8


def safe_crop(pil_img, cx, cy, size=512):
    half = size // 2
    w, h = pil_img.size
    x0 = max(0, min(w - size, int(cx) - half))
    y0 = max(0, min(h - size, int(cy) - half))
    return pil_img.crop((x0, y0, x0 + size, y0 + size))


def save_composite_preview(theme_key, pil_img, moon_xy, jewel_xy, preview_dir, before_dir):
    pdir = Path(preview_dir)
    pdir.mkdir(parents=True, exist_ok=True)
    w, h = pil_img.size
    mx, my = moon_xy
    overview = pil_img.resize((1024, 1024), Image.Resampling.LANCZOS)
    moon_crop = safe_crop(pil_img, mx, my, 512)

    # Pick a representative Milky Way dust-lane + hero jewel region (az=222 deg, el=64 deg)
    mw_dir = np.array([[
        math.cos(math.radians(64.0)) * math.sin(math.radians(222.0)),
        math.cos(math.radians(64.0)) * math.cos(math.radians(222.0)),
        math.sin(math.radians(64.0)),
    ]])
    mwx, mwy = dir_to_pixel(mw_dir, w)
    mw_crop = safe_crop(pil_img, mwx[0], mwy[0], 512)

    # Pick an aurora hero region (az=-32 deg, el=48 deg)
    au_dir = np.array([[
        math.cos(math.radians(48.0)) * math.sin(math.radians(-32.0)),
        math.cos(math.radians(48.0)) * math.cos(math.radians(-32.0)),
        math.sin(math.radians(48.0)),
    ]])
    aux, auy = dir_to_pixel(au_dir, w)
    aurora_crop = safe_crop(pil_img, aux[0], auy[0], 512)

    if theme_key == "nordic":
        # 1536x1408: top = full dome (1024) + moon 1:1 (512) + aurora 1:1 (512);
        # bottom strip = before-vs-after (overview & moon 1:1)
        canvas = Image.new("RGB", (1536, 1408), (12, 14, 18))
        canvas.paste(overview, (0, 0))
        canvas.paste(moon_crop, (1024, 0))
        canvas.paste(aurora_crop, (1024, 512))

        bdir = Path(before_dir) if before_dir else None
        if bdir and (bdir / "before_nordic_overview.png").exists():
            b_ov = Image.open(bdir / "before_nordic_overview.png").convert("RGB").resize((384, 384), Image.Resampling.LANCZOS)
            a_ov = overview.resize((384, 384), Image.Resampling.LANCZOS)
            b_mn = Image.open(bdir / "before_nordic_moon_crop.png").convert("RGB").resize((384, 384), Image.Resampling.LANCZOS)
            a_mn = moon_crop.resize((384, 384), Image.Resampling.LANCZOS)
            canvas.paste(b_ov, (0, 1024))
            canvas.paste(a_ov, (384, 1024))
            canvas.paste(b_mn, (768, 1024))
            canvas.paste(a_mn, (1152, 1024))

        draw = ImageDraw.Draw(canvas)
        for line in [((1024, 0), (1024, 1024)), ((1024, 512), (1536, 512)), ((0, 1024), (1536, 1024)),
                     ((384, 1024), (384, 1408)), ((768, 1024), (768, 1408)), ((1152, 1024), (1152, 1408))]:
            draw.line(line, fill=(90, 110, 130), width=2)
        draw.text((12, 10), "NORDIC 6K (FULL DOME)", fill=(230, 240, 255))
        draw.text((1036, 10), "1:1 MOON & STARS (512x512)", fill=(230, 240, 255))
        draw.text((1036, 522), "1:1 AURORA & STARS (512x512)", fill=(230, 240, 255))
        draw.text((12, 1034), "BEFORE (DOME)", fill=(255, 210, 170))
        draw.text((396, 1034), "AFTER (DOME)", fill=(170, 255, 210))
        draw.text((780, 1034), "BEFORE (MOON 1:1)", fill=(255, 210, 170))
        draw.text((1164, 1034), "AFTER (MOON 1:1)", fill=(170, 255, 210))
        out_path = pdir / "sky_nordic_preview.png"
    elif theme_key == "christmas":
        canvas = Image.new("RGB", (1536, 1024), (12, 14, 18))
        canvas.paste(overview, (0, 0))
        canvas.paste(moon_crop, (1024, 0))
        canvas.paste(aurora_crop, (1024, 512))
        draw = ImageDraw.Draw(canvas)
        for line in [((1024, 0), (1024, 1024)), ((1024, 512), (1536, 512))]:
            draw.line(line, fill=(110, 95, 115), width=2)
        draw.text((12, 10), "CHRISTMAS 6K (FULL DOME)", fill=(255, 238, 220))
        draw.text((1036, 10), "1:1 MOON & FROST CORONA", fill=(255, 238, 220))
        draw.text((1036, 522), "1:1 AURORA VEIL & STARS", fill=(255, 238, 220))
        out_path = pdir / "sky_christmas_preview.png"
    else:
        # Midnight: also pick the brightest jewel star near Milky Way for crisp spike inspection
        px_j, py_j = jewel_xy
        best_i = int(np.argmin(np.hypot(px_j - mwx[0], py_j - mwy[0])))
        mw_jewel_crop = safe_crop(pil_img, px_j[best_i], py_j[best_i], 512)
        canvas = Image.new("RGB", (1536, 1024), (12, 14, 18))
        canvas.paste(overview, (0, 0))
        canvas.paste(mw_jewel_crop, (1024, 0))
        canvas.paste(moon_crop, (1024, 512))
        draw = ImageDraw.Draw(canvas)
        for line in [((1024, 0), (1024, 1024)), ((1024, 512), (1536, 512))]:
            draw.line(line, fill=(90, 105, 130), width=2)
        draw.text((12, 10), "MIDNIGHT 6K (FULL DOME)", fill=(225, 238, 255))
        draw.text((1036, 10), "1:1 MILKY WAY & HERO STAR (512x512)", fill=(225, 238, 255))
        draw.text((1036, 522), "1:1 MOON & STARS (512x512)", fill=(225, 238, 255))
        out_path = pdir / "sky_midnight_preview.png"

    canvas.save(out_path)
    print(f"  [Preview] Saved {out_path}")


def process_theme(theme_key, args):
    cfg = THEME_CONFIGS[theme_key]
    hdr_path = Path(args.hdr_dir) / f"sky_{theme_key}_hdr.npy"
    t0 = time.time()
    print(f"[Composite] Loading {hdr_path} ...")
    img = np.load(hdr_path).astype(np.float32)
    h, w, _ = img.shape
    assert h == 6144 and w == 6144, f"Expected 6144x6144, got {w}x{h}"

    # 1. Pad calm horizon ring outward before stars/aurora
    pad_outside_fisheye_circle(img)

    # Snapshot pure Cycles Milky Way luminance (pre-aurora) for accurate dust-rift star occlusion
    mw_lum = (0.2126 * img[:, :, 0] + 0.7152 * img[:, :, 1] + 0.0722 * img[:, :, 2]).copy()

    # 2. Native-6K unresolved Milky Way star-cloud granulation
    add_mw_micro_granulation(img, cfg)

    # 3. 3D geomagnetic-shell vertical-ray aurora arcs + 22-deg winter lunar halo
    add_aurora_and_lunar_halo(img, cfg)

    # Snapshot smooth pre-star backdrop ONLY around the moon patch for physical sky-veil occlusion
    moon_px, moon_py = dir_to_pixel(MOON_DIR[None, :], w)
    mx, my = float(moon_px[0]), float(moon_py[0])
    r_px = 1.60 * (w / 180.0)
    pad = int(math.ceil(r_px * 5.2))
    x0, x1 = max(0, int(math.floor(mx)) - pad), min(w, int(math.ceil(mx)) + pad + 1)
    y0, y1 = max(0, int(math.floor(my)) - pad), min(h, int(math.ceil(my)) + pad + 1)
    pre_star_moon = img[y0:y1, x0:x1].copy()

    # 4. Crisp 3D-ray-projected astronomical starfield (~23k-30k stars + Airy heroes + spiked jewels)
    jewel_xy = add_astronomical_starfield(img, mw_lum, cfg)
    del mw_lum

    # 5. 4x supersampled telescopic crescent moon with maria, craters & physical earthshine
    moon_xy = composite_crescent_moon(img, pre_star_moon, cfg)
    del pre_star_moon

    # 6. Hybrid filmic tone-mapping + exact sRGB + triangular-PDF dithering
    u8 = filmic_tonemap_to_srgb_u8(
        img,
        exposure=cfg["exposure"],
        contrast=cfg["contrast"],
        seed=cfg["seed"] + 7,
        velvet_floor=cfg.get("velvet_floor"),
    )
    del img

    # Diagnostics
    lum_u8 = 0.2126 * u8[:, :, 0] + 0.7152 * u8[:, :, 1] + 0.0722 * u8[:, :, 2]
    # Dark bay near (az=0, el=60)
    db_dir = np.array([[0.0, math.cos(math.radians(60.0)), math.sin(math.radians(60.0))]])
    dbx, dby = dir_to_pixel(db_dir, w)
    bx, by = int(dbx[0]), int(dby[0])
    bay = u8[by - 64:by + 64, bx - 64:bx + 64]
    print(
        f"  [Stats] dark_bay_p10={np.percentile(bay, 10, axis=(0, 1)).round(1).tolist()} "
        f"lum_p1/p50/p95/p99.9={np.percentile(lum_u8, [1, 50, 95, 99.9]).round(1).tolist()}"
    )

    # 7. Save exact 6144x6144 high-quality lossy RGB WebP
    SKY_OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_webp = SKY_OUT_DIR / cfg["out_name"]
    pil_img = Image.fromarray(u8, mode="RGB")
    pil_img.save(out_webp, format="WEBP", quality=args.quality, method=args.method, exact=True)
    mb = out_webp.stat().st_size / (1024.0 * 1024.0)
    print(f"[Composite] Saved {out_webp} ({pil_img.size[0]}x{pil_img.size[1]}, {mb:.2f} MB) in {time.time() - t0:.1f}s")

    if args.preview_dir:
        save_composite_preview(theme_key, pil_img, moon_xy, jewel_xy, args.preview_dir, args.before_dir)


def main():
    args = parse_args()
    selected = [t.strip() for t in args.themes.split(",") if t.strip() in THEME_CONFIGS]
    for key in selected:
        process_theme(key, args)


if __name__ == "__main__":
    main()
