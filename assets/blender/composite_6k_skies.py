#!/usr/bin/env python3
"""
Composites razor-sharp 3D-ray-projected astronomical stars, dust-occluded Milky Way micro-stars,
4x supersampled telescopic crescent moon with lunar maria & earthshine, seamless radial horizon
padding, and filmic tone-mapping + dithering onto the 6144x6144 Cycles HDR sky renders.

Outputs:
  - app/src/main/assets/sky/sky_nordic_6k.webp
  - app/src/main/assets/sky/sky_christmas_6k.webp
  - app/src/main/assets/sky/sky_midnight_6k.webp
  - Downscaled + 1:1 native inspection previews in --preview-dir
"""

import argparse
import math
import os
import time
import numpy as np
from PIL import Image

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
SKY_OUT_DIR = os.path.join(REPO_ROOT, "app", "src", "main", "assets", "sky")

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

THEME_CONFIGS = {
    "nordic": {
        "out_name": "sky_nordic_6k.webp",
        "seed": 20261201,
        "field_stars": 11500,
        "mw_stars": 28000,
        "star_gain": 1.05,
        "warm_bias": 0.0,
        "moon_tint": np.array([0.96, 0.98, 1.00], dtype=np.float32),
        "earthshine_tint": np.array([0.0042, 0.0080, 0.0145], dtype=np.float32),
        "exposure": 1.12,
        "contrast": 1.04,
    },
    "christmas": {
        "out_name": "sky_christmas_6k.webp",
        "seed": 20261225,
        "field_stars": 12000,
        "mw_stars": 30000,
        "star_gain": 1.12,
        "warm_bias": 0.35,
        "moon_tint": np.array([1.00, 0.92, 0.78], dtype=np.float32),
        "earthshine_tint": np.array([0.0060, 0.0048, 0.0105], dtype=np.float32),
        "exposure": 1.10,
        "contrast": 1.03,
    },
    "midnight": {
        "out_name": "sky_midnight_6k.webp",
        "seed": 20261231,
        "field_stars": 15000,
        "mw_stars": 36000,
        "star_gain": 1.22,
        "warm_bias": -0.05,
        "moon_tint": np.array([0.95, 0.98, 1.00], dtype=np.float32),
        "earthshine_tint": np.array([0.0036, 0.0068, 0.0130], dtype=np.float32),
        "exposure": 1.15,
        "contrast": 1.06,
    },
}


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--hdr-dir", type=str, default="/tmp/sky_hdr_6k")
    parser.add_argument("--preview-dir", type=str, default="")
    parser.add_argument("--themes", type=str, default="nordic,christmas,midnight")
    parser.add_argument("--quality", type=int, default=95)
    return parser.parse_args()


def dir_to_pixel(dirs, size):
    """
    Exact inverse of SkyCam FISHEYE_EQUIDISTANT 180 deg with rotation=(pi, 0, 0):
    dirs: (N, 3) unit vectors in Blender Z-up (Xb, Yb, Zb), Zb >= 0
    Returns (px, py) in top-down image pixel coordinates [0, size).
      u_gltf = 0.5 + r * (Xb / horiz)
      v_gltf = 0.5 + r * (Yb / horiz)   (since Zg = -Yb, -Zg = +Yb)
    """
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


def pad_outside_fisheye_circle(img):
    """
    Smoothly extends the horizon ring (r ~ 0.494) radially outward into the corners (r > 0.496)
    so GPU mipmapping and dome skirt sampling near r = 0.5 never bleed black pixels.
    """
    h, w, _ = img.shape
    cy = (h - 1) * 0.5
    cx = (w - 1) * 0.5
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    dx = (xx - cx) / w
    dy = (yy - cy) / h
    r = np.hypot(dx, dy)

    outside = r > 0.495
    if not np.any(outside):
        return img

    # Sample the smooth horizon ring just inside the fisheye circle (r_sample = 0.490)
    r_out = r[outside]
    scale = 0.490 / np.maximum(r_out, 1e-6)
    sx = np.clip(np.round(cx + dx[outside] * w * scale).astype(np.int32), 0, w - 1)
    sy = np.clip(np.round(cy + dy[outside] * h * scale).astype(np.int32), 0, h - 1)

    # Gently darken slightly past the horizon so the skirt under y=0 feels natural
    fade = np.clip(1.0 - (r_out - 0.495) * 1.4, 0.55, 1.0)[:, None].astype(np.float32)
    img[outside] = img[sy, sx] * fade
    return img


def spectral_star_colors(n, rng, warm_bias=0.0):
    """
    Generates physically grounded blackbody spectral star RGB colors (linear):
    O/B icy blue, A pure white, F/G warm ivory, K/M warm amber-gold.
    """
    t = rng.random(n).astype(np.float32)
    # Shift distribution slightly toward gold/champagne for Christmas theme
    t = np.clip(t + warm_bias * 0.18, 0.0, 1.0)
    colors = np.empty((n, 3), dtype=np.float32)

    # Palette stops in linear RGB
    # 0.00-0.22: O/B icy sapphire blue-white
    # 0.22-0.55: A/F crisp diamond white
    # 0.55-0.82: G warm cream-ivory
    # 0.82-1.00: K/M warm amber-gold & subtle copper
    c_ob = np.array([0.62, 0.80, 1.00], dtype=np.float32)
    c_af = np.array([0.96, 0.98, 1.00], dtype=np.float32)
    c_g = np.array([1.00, 0.92, 0.78], dtype=np.float32)
    c_km = np.array([1.00, 0.70, 0.42], dtype=np.float32)

    m1 = t < 0.24
    m2 = (t >= 0.24) & (t < 0.58)
    m3 = (t >= 0.58) & (t < 0.84)
    m4 = t >= 0.84

    def lerp_group(mask, a, b, lo, hi):
        if np.any(mask):
            f = ((t[mask] - lo) / max(hi - lo, 1e-5))[:, None]
            colors[mask] = a * (1.0 - f) + b * f

    lerp_group(m1, c_ob, c_af, 0.0, 0.24)
    lerp_group(m2, c_af, c_g, 0.24, 0.58)
    lerp_group(m3, c_g, c_km, 0.58, 0.84)
    if np.any(m4):
        f = ((t[m4] - 0.84) / 0.16)[:, None]
        c_deep = np.array([1.00, 0.56, 0.28], dtype=np.float32)
        colors[m4] = c_km * (1.0 - f) + c_deep * f

    return colors


def splat_stars_fast(img, px, py, colors, intensities, sigmas):
    """
    Vectorized sub-pixel Gaussian PSF star splatting onto float32 (H, W, 3) image.
    Groups stars by small discrete kernel half-radii (2, 3, 5, 9 px) for ultra-fast
    NumPy accumulation with true sub-pixel positioning (zero aliasing, zero polar stretch).
    """
    h, w, _ = img.shape
    # Group by sigma bucket for fast vectorized splatting
    buckets = [
        (0.0, 0.72, 3),   # razor-sharp 1-2px pinpoint micro-stars
        (0.72, 1.05, 5),  # crisp medium stars
        (1.05, 1.60, 10), # bright stars with circular optical halo
        (1.60, 10.0, 22), # hero jewel stars with smooth wide circular halo + delicate glint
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
        ix = ix[valid]
        iy = iy[valid]
        fx = fx[valid]
        fy = fy[valid]
        col = col[valid]
        inv_2s2 = (0.5 / (sig[valid] ** 2)).astype(np.float32)
        inv_2h2 = (0.5 / ((sig[valid] * 2.5) ** 2)).astype(np.float32)

        # For each kernel offset (oy, ox) strictly inside circular disc, accumulate vectorized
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
                # Smooth circular radial window guarantees ZERO square box artifacts
                win = np.clip((rad - dist) / max(1.5, rad * 0.28), 0.0, 1.0)
                win = win * win * (3.0 - 2.0 * win)
                weight = wy * np.exp(-dx2 * inv_2s2)
                if rad >= 10:
                    weight = weight + 0.065 * np.exp(-r2 * inv_2h2)
                if rad >= 22:
                    # Ultra-delicate circular-windowed 4-point diffraction glint on brightest ~20 stars
                    glint = 0.032 * (
                        np.exp(-dy2 * 2.6 - dx2 * 0.018) + np.exp(-dx2 * 2.6 - dy2 * 0.018)
                    )
                    weight = weight + glint
                contrib = col * (weight * win)[:, None]
                np.add.at(img, (yy, ix + ox), contrib)


def add_astronomical_starfield(img, theme_cfg):
    """
    Adds:
      1. Dust-occluded Milky Way star-cloud micro-stars (weighted by Cycles Milky Way HDR luminance!)
      2. Isotropic 3D upper-hemisphere winter starfield with realistic exponential magnitude curve
    Every star is sampled on the 3D unit sphere and projected via exact azimuthal equidistant math.
    """
    h, w, _ = img.shape
    rng = np.random.default_rng(theme_cfg["seed"])

    # Compute local luminance of the Cycles Milky Way backdrop to guide dust-occluded MW micro-stars
    lum = 0.2126 * img[:, :, 0] + 0.7152 * img[:, :, 1] + 0.0722 * img[:, :, 2]

    # Build orthonormal galactic basis (G_u, G_v, GAL_POLE)
    ref = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    g_u = np.cross(ref, GAL_POLE)
    g_u /= np.linalg.norm(g_u)
    g_v = np.cross(GAL_POLE, g_u)

    # --- A. Milky Way Resolved Micro-Stars (dust-rift occluded!) ---
    n_mw = theme_cfg["mw_stars"]
    lon = rng.uniform(0.0, 2.0 * math.pi, n_mw)
    # Gaussian galactic latitude concentrated along the Milky Way spine
    lat = rng.normal(0.0, 0.145, n_mw)
    lat = np.clip(lat, -0.55, 0.55)
    cos_lat = np.cos(lat)
    dirs_mw = (
        (cos_lat * np.cos(lon))[:, None] * g_u[None, :]
        + (cos_lat * np.sin(lon))[:, None] * g_v[None, :]
        + np.sin(lat)[:, None] * GAL_POLE[None, :]
    )
    # Keep upper hemisphere only (el > 1.5 deg) and outside lunar disc (> 1.85 deg from Moon)
    moon_cos = dirs_mw @ MOON_DIR
    keep_mw = (dirs_mw[:, 2] > 0.025) & (moon_cos < math.cos(math.radians(1.85)))
    dirs_mw = dirs_mw[keep_mw]

    px_mw, py_mw = dir_to_pixel(dirs_mw, w)
    ix_mw = np.clip(px_mw.astype(np.int32), 0, w - 1)
    iy_mw = np.clip(py_mw.astype(np.int32), 0, h - 1)

    # Sample Cycles backdrop luminance: bright star clouds -> dense visible stars;
    # dark dust rifts -> stars occluded just like real interstellar dust!
    local_lum = lum[iy_mw, ix_mw]
    # Normalize dust occlusion weight smoothly
    dust_weight = np.clip((local_lum - 0.012) / 0.075, 0.06, 1.0)
    # Reject most micro-stars inside deep dark dust lanes
    keep_dust = rng.random(len(dirs_mw)) < (0.12 + 0.88 * dust_weight)
    dirs_mw = dirs_mw[keep_dust]
    px_mw = px_mw[keep_dust]
    py_mw = py_mw[keep_dust]
    dust_weight = dust_weight[keep_dust]

    m_mw = len(dirs_mw)
    # Power-law faint micro-star brightness (delicate pinpoint shimmer, never overpowering)
    u_mag = rng.random(m_mw).astype(np.float32)
    intens_mw = (0.08 + 0.95 * (u_mag ** 4.2)) * dust_weight.astype(np.float32) * theme_cfg["star_gain"]
    # Horizon atmospheric extinction
    ext_mw = np.clip((dirs_mw[:, 2] - 0.02) / 0.18, 0.25, 1.0).astype(np.float32)
    intens_mw *= ext_mw
    sig_mw = (0.50 + 0.36 * (u_mag ** 3.0)).astype(np.float32)
    col_mw = spectral_star_colors(m_mw, rng, warm_bias=theme_cfg["warm_bias"] + 0.08)

    splat_stars_fast(img, px_mw, py_mw, col_mw, intens_mw, sig_mw)

    # --- B. Isotropic 3D All-Sky Winter Starfield ---
    n_field = theme_cfg["field_stars"]
    # Uniform sampling on upper hemisphere: z ~ U[0.02, 1.0], phi ~ U[0, 2pi)
    z = rng.uniform(0.02, 1.0, n_field)
    phi = rng.uniform(0.0, 2.0 * math.pi, n_field)
    r_xy = np.sqrt(1.0 - z * z)
    dirs_f = np.stack([r_xy * np.cos(phi), r_xy * np.sin(phi), z], axis=-1)

    # Exclude stars behind the moon disc
    moon_cos_f = dirs_f @ MOON_DIR
    keep_f = moon_cos_f < math.cos(math.radians(1.75))
    dirs_f = dirs_f[keep_f]
    m_f = len(dirs_f)

    px_f, py_f = dir_to_pixel(dirs_f, w)
    u = rng.random(m_f).astype(np.float32)
    # Realistic astronomical magnitude curve:
    # ~82% delicate pinpoint stars, ~15% crisp medium stars, ~2.8% bright stars, ~0.2% jewel hero stars
    intens_f = np.empty(m_f, dtype=np.float32)
    sig_f = np.empty(m_f, dtype=np.float32)

    t_faint = u < 0.80
    t_med = (u >= 0.80) & (u < 0.965)
    t_bright = (u >= 0.965) & (u < 0.9975)
    t_hero = u >= 0.9975

    intens_f[t_faint] = 0.14 + 0.65 * ((u[t_faint] / 0.80) ** 2.6)
    sig_f[t_faint] = 0.52 + 0.18 * (u[t_faint] / 0.80)

    f_m = (u[t_med] - 0.80) / 0.165
    intens_f[t_med] = 0.85 + 1.65 * (f_m ** 1.8)
    sig_f[t_med] = 0.72 + 0.28 * f_m

    f_b = (u[t_bright] - 0.965) / 0.0325
    intens_f[t_bright] = 2.6 + 3.4 * (f_b ** 1.4)
    sig_f[t_bright] = 1.06 + 0.45 * f_b

    f_h = (u[t_hero] - 0.9975) / 0.0025
    intens_f[t_hero] = 6.2 + 4.5 * f_h
    sig_f[t_hero] = 1.65 + 0.45 * f_h

    ext_f = np.clip((dirs_f[:, 2] - 0.02) / 0.18, 0.22, 1.0).astype(np.float32)
    intens_f *= ext_f * theme_cfg["star_gain"]
    col_f = spectral_star_colors(m_f, rng, warm_bias=theme_cfg["warm_bias"])

    splat_stars_fast(img, px_f, py_f, col_f, intens_f, sig_f)
    print(f"  [Stars] Composited {m_mw:,} dust-occluded Milky Way stars + {m_f:,} field stars")


def fbm_2d(u, v, octaves=6, seed=42):
    """Smooth value-noise FBM in pure NumPy for realistic lunar maria and highland craters."""
    rng = np.random.default_rng(seed)
    total = np.zeros_like(u, dtype=np.float32)
    amp = 0.5
    freq = 1.0
    norm = 0.0
    # Periodic 64x64 hash grid per octave for smooth continuous noise
    for oct_idx in range(octaves):
        grid = rng.random((64, 64), dtype=np.float32)
        ux = (u * freq * 3.0 + oct_idx * 7.3) % 64.0
        vy = (v * freq * 3.0 + oct_idx * 13.7) % 64.0
        x0 = np.floor(ux).astype(np.int32) % 64
        y0 = np.floor(vy).astype(np.int32) % 64
        x1 = (x0 + 1) % 64
        y1 = (y0 + 1) % 64
        fx = (ux - np.floor(ux)).astype(np.float32)
        fy = (vy - np.floor(vy)).astype(np.float32)
        # Smoothstep quintic interpolation
        sx = fx * fx * fx * (fx * (fx * 6.0 - 15.0) + 10.0)
        sy = fy * fy * fy * (fy * (fy * 6.0 - 15.0) + 10.0)
        v00 = grid[y0, x0]
        v10 = grid[y0, x1]
        v01 = grid[y1, x0]
        v11 = grid[y1, x1]
        val = (v00 * (1 - sx) + v10 * sx) * (1 - sy) + (v01 * (1 - sx) + v11 * sx) * sy
        total += val * amp
        norm += amp
        amp *= 0.52
        freq *= 2.08
    return total / norm


def composite_crescent_moon(img, theme_cfg):
    """
    Renders a 4x supersampled telescopic winter waxing crescent moon at exact (el=42 deg, az=35 deg)
    with realistic lunar maria, highland crater detail, physical Lambert/Oren-Nayar lunar shading,
    delicate earthshine on the night hemisphere, and soft limb integration into the Cycles halo.
    """
    h, w, _ = img.shape
    moon_px, moon_py = dir_to_pixel(MOON_DIR[None, :], w)
    mx, my = float(moon_px[0]), float(moon_py[0])

    # Angular radius 1.55 deg -> radius in pixels at 6144x6144:
    # 90 deg = 0.5 * w => 1 deg = w / 180.0 px
    r_px = 1.55 * (w / 180.0)  # ~52.9 px radius (~106 px diameter)
    pad = int(math.ceil(r_px * 3.4))

    x0 = max(0, int(math.floor(mx)) - pad)
    x1 = min(w, int(math.ceil(mx)) + pad + 1)
    y0 = max(0, int(math.floor(my)) - pad)
    y1 = min(h, int(math.ceil(my)) + pad + 1)

    pw = x1 - x0
    ph = y1 - y0
    ss = 4  # 4x4 supersampling for razor-clean curved crescent limb

    # Sub-pixel coordinates relative to moon center in lunar-radii units [-pad/r, +pad/r]
    sx = ((np.arange(pw * ss, dtype=np.float32) + 0.5) / ss + x0 - mx) / r_px
    sy = ((np.arange(ph * ss, dtype=np.float32) + 0.5) / ss + y0 - my) / r_px
    gx, gy = np.meshgrid(sx, sy)
    rr2 = gx * gx + gy * gy
    rr = np.sqrt(rr2)

    inside = rr < 1.0
    nz = np.sqrt(np.maximum(0.0, 1.0 - rr2))

    # Lunar surface normal on the visible hemisphere (gx right, -gy up, nz toward viewer)
    nx = gx
    ny = -gy

    # Sun direction for an elegant ~29% waxing winter crescent lit from lower-right-front:
    # dot(N, S) > 0 illuminates the sleek right-lower crescent arc
    sun_dir = np.array([0.84, -0.34, -0.42], dtype=np.float32)
    sun_dir /= np.linalg.norm(sun_dir)

    # Procedural lunar maria (dark basaltic plains) + highland albedo + fine craters
    maria_base = fbm_2d(gx * 0.85 + 2.1, gy * 0.85 - 1.4, octaves=5, seed=777)
    fine_detail = fbm_2d(gx * 4.2 - 0.5, gy * 4.2 + 3.1, octaves=5, seed=1337)
    # Carve distinct realistic maria basins + crater speckles
    maria_mask = np.clip((maria_base - 0.40) / 0.24, 0.0, 1.0)
    albedo = 0.58 + 0.42 * maria_mask * (0.82 + 0.34 * fine_detail)

    # Subtle crater normal perturbation near the terminator for tactile telescopic realism
    d_fine_x = np.gradient(fine_detail, axis=1) * 1.4
    d_fine_y = np.gradient(fine_detail, axis=0) * 1.4
    pnx = nx + d_fine_x
    pny = ny - d_fine_y
    pnz = nz
    plen = np.sqrt(pnx * pnx + pny * pny + pnz * pnz) + 1e-6
    pnx /= plen
    pny /= plen
    pnz /= plen

    ndotl = np.clip(pnx * sun_dir[0] + pny * sun_dir[1] + pnz * sun_dir[2], 0.0, 1.0)
    # Realistic Lommel-Seeliger lunar opposition shading (bright limb, crisp terminator!)
    ls_shade = np.power(ndotl, 0.62) / (np.power(ndotl, 0.62) + 0.32 * np.power(np.maximum(nz, 0.05), 0.5) + 1e-4)
    # Smooth terminator transition
    term_smooth = np.clip((ndotl - 0.005) / 0.08, 0.0, 1.0)
    sunlit = ls_shade * term_smooth * 2.25

    # Soft limb anti-alias feather (outer 1% of radius)
    disc_alpha = np.clip((1.0 - rr) / 0.018, 0.0, 1.0)

    # Moon linear radiance: sunlit crescent (tinted) + delicate bluish-silver earthshine on dark disc
    sun_rgb = (albedo * sunlit)[:, :, None] * theme_cfg["moon_tint"][None, None, :]
    earth_rgb = (albedo * (1.0 - term_smooth * 0.85))[:, :, None] * theme_cfg["earthshine_tint"][None, None, :]
    moon_rgb_ss = (sun_rgb + earth_rgb) * disc_alpha[:, :, None]

    # Soft tight atmospheric limb corona directly around the sunlit crescent, smoothly
    # windowed to zero inside rr <= 3.15 so there is ZERO patch-box edge artifact
    corona_r = np.maximum(rr - 0.96, 0.0)
    lit_bias = np.clip(0.30 + 0.70 * (gx * sun_dir[0] - gy * sun_dir[1] + 0.35), 0.20, 1.0)
    corona_win = np.clip((3.15 - rr) / 0.90, 0.0, 1.0)
    corona_win = corona_win * corona_win * (3.0 - 2.0 * corona_win)
    corona = (0.24 * np.exp(-corona_r * 4.0) + 0.065 * np.exp(-corona_r * 1.45)) * lit_bias * corona_win
    corona_rgb_ss = corona[:, :, None] * theme_cfg["moon_tint"][None, None, :]

    # Downsample 4x4 -> 1x1 cleanly
    moon_rgb = moon_rgb_ss.reshape(ph, ss, pw, ss, 3).mean(axis=(1, 3))
    alpha_ds = disc_alpha.reshape(ph, ss, pw, ss).mean(axis=(1, 3))
    corona_rgb = corona_rgb_ss.reshape(ph, ss, pw, ss, 3).mean(axis=(1, 3))

    # Composite onto sky: dark lunar disc occludes background stars behind it while allowing
    # foreground atmospheric Mie scatter to veil the dark limb organically
    patch = img[y0:y1, x0:x1]
    img[y0:y1, x0:x1] = patch * (1.0 - alpha_ds[:, :, None] * 0.78) + moon_rgb + corona_rgb
    print(f"  [Moon] Composited 4x SS crescent moon at px=({mx:.1f}, {my:.1f}), diameter={r_px*2:.1f} px")


def filmic_tonemap_to_srgb_u8(hdr, exposure=1.12, contrast=1.04, seed=99):
    """
    Smooth photographic filmic/AgX-like curve preserving deep velvet night blacks and
    vivid jewel colors (stars, aurora airglow, champagne Milky Way, crescent moon)
    with ZERO harsh channel clipping, plus 1-LSB triangular dithering to eliminate
    any dark-sky 8-bit banding.
    """
    x = np.maximum(hdr * exposure, 0.0)
    # Subtle soft-shoulder Reinhard-ACES hybrid per-channel + luminance preservation
    # Keeps vivid colored stars/nebulas from desaturating harshly to flat white
    a, b, c, d, e = 2.51, 0.03, 2.43, 0.59, 0.14
    mapped = np.clip((x * (a * x + b)) / (x * (c * x + d) + e), 0.0, 1.0)

    # Gentle deep-night contrast S-curve in mid-lows while keeping deep blacks rich
    if abs(contrast - 1.0) > 1e-4:
        mapped = np.power(mapped, contrast)

    # Exact sRGB transfer function
    srgb = np.where(
        mapped <= 0.0031308,
        mapped * 12.92,
        1.055 * np.power(np.maximum(mapped, 0.0031308), 1.0 / 2.4) - 0.055,
    )
    srgb = np.clip(srgb, 0.0, 1.0)

    # Subtle triangular-PDF 1-LSB dithering to completely eliminate dark-gradient banding
    rng = np.random.default_rng(seed)
    h, w, ch = srgb.shape
    dither = (rng.random((h, w, 1), dtype=np.float32) + rng.random((h, w, 1), dtype=np.float32) - 1.0) * (0.65 / 255.0)
    u8 = np.clip(np.round((srgb + dither) * 255.0), 0.0, 255.0).astype(np.uint8)
    return u8


def process_theme(theme_key, args):
    cfg = THEME_CONFIGS[theme_key]
    hdr_path = os.path.join(args.hdr_dir, f"sky_{theme_key}_hdr.npy")
    t0 = time.time()
    print(f"[Composite] Loading {hdr_path} ...")
    img = np.load(hdr_path).astype(np.float32)
    h, w, _ = img.shape
    assert h == 6144 and w == 6144, f"Expected 6144x6144, got {w}x{h}"

    # 1. Pad outside r=0.5 fisheye circle smoothly before stars
    img = pad_outside_fisheye_circle(img)

    # 2. Composite crisp 3D-ray-projected astronomical stars + dust-occluded MW micro-stars
    add_astronomical_starfield(img, cfg)

    # 3. Composite 4x supersampled telescopic crescent moon with maria & earthshine
    composite_crescent_moon(img, cfg)

    # 4. Filmic tone-mapping + sRGB + anti-banding dithering
    u8 = filmic_tonemap_to_srgb_u8(
        img,
        exposure=cfg["exposure"],
        contrast=cfg["contrast"],
        seed=cfg["seed"] + 7,
    )

    # 5. Save exact 6144x6144 WebP quality=95
    os.makedirs(SKY_OUT_DIR, exist_ok=True)
    out_webp = os.path.join(SKY_OUT_DIR, cfg["out_name"])
    pil_img = Image.fromarray(u8, mode="RGB")
    pil_img.save(out_webp, format="WEBP", quality=args.quality, method=4)
    mb = os.path.getsize(out_webp) / (1024.0 * 1024.0)
    print(f"[Composite] Saved {out_webp} ({pil_img.size[0]}x{pil_img.size[1]}, {mb:.2f} MB) in {time.time()-t0:.1f}s")

    # 6. Save inspection preview PNGs
    if args.preview_dir:
        os.makedirs(args.preview_dir, exist_ok=True)
        prev = pil_img.resize((1024, 1024), Image.Resampling.LANCZOS)
        prev.save(os.path.join(args.preview_dir, f"preview_sky_{theme_key}.png"))

        if theme_key == "nordic":
            # Native 1:1 crop around crescent moon + stars
            moon_px, moon_py = dir_to_pixel(MOON_DIR[None, :], w)
            mx, my = int(moon_px[0]), int(moon_py[0])
            crop_moon = pil_img.crop((mx - 384, my - 384, mx + 384, my + 384))
            crop_moon.save(os.path.join(args.preview_dir, "preview_sky_moon_stars_1to1_crop.png"))

            # Native 1:1 crop at zenith + Milky Way dust rift (proves zero zenith stretching!)
            cz = w // 2
            crop_zenith = pil_img.crop((cz - 384, cz - 384, cz + 384, cz + 384))
            crop_zenith.save(os.path.join(args.preview_dir, "preview_sky_zenith_1to1_crop.png"))


def main():
    args = parse_args()
    selected = [t.strip() for t in args.themes.split(",") if t.strip() in THEME_CONFIGS]
    for key in selected:
        process_theme(key, args)


if __name__ == "__main__":
    main()
