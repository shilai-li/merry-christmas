"""Procedural industrial-design builder for the PICO Space Pro (model B3110) headset.

Authored faithfully from official PICO Space Pro product imagery on
https://www.picoxr.com/cn/products/pico-space-pro (plus vr-compare preview).

Coordinate convention:
- Blender (Z-up): front visor faces -Y, rear knit strap extends toward +Y,
  forehead dome rises toward +Z, wearer's left is +X (braided fiber cable),
  wearer's right is -X (fit dial + dual top-edge arm buttons).
- Exported glTF (Y-up, export_yup=True): front visor faces +Z, rear strap -Z,
  top +Y, wearer's left +X, wearer's right -X, bounding-box centered at (0, 0, 0).

Usage:
    blender --background --python assets/blender/build_pico_space_pro.py -- \
        --render-dir /path/to/renders --samples 48
"""

import argparse
import json
import math
import os
import struct
import sys
from pathlib import Path

import bmesh
import bpy
import numpy as np
from mathutils import Euler, Matrix, Vector

REPO_ROOT = Path(__file__).resolve().parents[2]
TEX_DIR = REPO_ROOT / "assets" / "blender" / "textures" / "headset"
BLEND_OUT = REPO_ROOT / "assets" / "blender" / "pico_space_pro.blend"
GLB_OUT = REPO_ROOT / "app" / "src" / "main" / "assets" / "models" / "pico_space_pro.glb"

# ---------------------------------------------------------------------------
# Shared parametric visor geometry (meters, metric scale_length = 1.0)
# ---------------------------------------------------------------------------
VISOR_HALF_W = 0.085  # 170 mm visor width; outer discs ~190 mm total
VISOR_Z_MID = 0.006   # vertical level of widest temple tangent
VISOR_TOP_H = 0.032   # top crown at z = +0.038
VISOR_BOT_D = 0.050   # lowest cheek envelope near z = -0.044 (height ~82 mm)
VISOR_NOSE_RISE = 0.0255  # smooth center nose bridge arch rise

# UV mapping box for front glass (matches 3D camera placement exactly)
VISOR_UV_W = 0.184
VISOR_UV_H = 0.104

# Camera / sensor positions behind front visor (x, z, outer_r_or_wh, kind)
FRONT_SENSORS = [
    (-0.0355, -0.0030, 0.0070, "cam_rgb"),     # right ETAF RGB passthrough
    (0.0355, -0.0030, 0.0070, "cam_rgb"),      # left ETAF RGB passthrough
    (-0.0355, -0.0205, 0.0102, "cam_track"),   # right lower tracking fisheye
    (0.0355, -0.0205, 0.0102, "cam_track"),    # left lower tracking fisheye
    (-0.0705, 0.0020, 0.0086, "cam_side"),     # right angled temple fisheye
    (0.0705, 0.0020, 0.0086, "cam_side"),      # left angled temple fisheye
    (-0.0545, -0.0185, 0.0035, "ir_dot"),      # right lower IR illuminator
    (0.0545, -0.0185, 0.0035, "ir_dot"),       # left lower IR illuminator
]
DTOF_POS = (0.0, -0.0085, 0.0135, 0.0046)  # x, z, width, height
DTOF_DOT = (0.0105, -0.0085, 0.0018)


def visor_outline_xz(angle: float) -> tuple[float, float]:
    """Return C2-smooth (x, z) on the outer visor contour for angle in [0, 2*pi).

    Uses a radial superellipse normalization so x and z have zero cusp at the
    top crown, outer temples, and nose-bridge arch (matching ref_split_crop).
    """
    ca = math.cos(angle)
    sa = math.sin(angle)
    p = 2.65
    denom = (abs(ca) ** p + abs(sa) ** p) ** (1.0 / p)
    ex = ca / denom
    ez = sa / denom

    x = VISOR_HALF_W * ex
    if ez >= 0.0:
        # Very gentle flat-arched crown rounding smoothly into temples
        z = VISOR_Z_MID + VISOR_TOP_H * (0.94 * ez + 0.06 * (ez ** 3))
    else:
        nz = -ez
        # Smooth generous cheek lobes with slight outer athletic tuck
        z_base = VISOR_Z_MID - VISOR_BOT_D * (0.92 * nz + 0.08 * (nz ** 3))
        # C-infinity Gaussian nose bridge arch (zero derivative at x=0 -> silky rounded U!)
        nose = VISOR_NOSE_RISE * math.exp(-((ex / 0.275) ** 2.0)) * (nz ** 1.15)
        tuck = 0.0040 * (abs(ex) ** 3.0) * nz
        z = z_base + nose + tuck
    return x, z


def visor_front_y(x: float, z: float, r_norm: float = 0.0) -> float:
    """Smooth C-infinity outer front surface y(x, z); -Y is forward."""
    nx = x / VISOR_HALF_W
    nz = z / 0.042
    wrap = 0.0305 * (0.58 * (nx * nx) + 0.42 * (nx ** 4))
    bow = 0.0072 * (nz * nz)
    tilt = -0.0042 * nz  # top slightly forward, cheek slightly tucked back
    y = -0.0285 + wrap + bow + tilt
    if r_norm > 0.90:
        t = (r_norm - 0.90) / 0.10
        y += 0.0036 * (t ** 1.85)  # crisp laminated glass rim rollover
    return y


def visor_front_normal(x: float, z: float) -> Vector:
    """Outward unit normal of the front visor glass (pointing generally -Y)."""
    eps = 0.001
    dydx = (visor_front_y(x + eps, z) - visor_front_y(x - eps, z)) / (2.0 * eps)
    dydz = (visor_front_y(x, z + eps) - visor_front_y(x, z - eps)) / (2.0 * eps)
    # Surface f(x, y, z) = (wrap+...) - y = 0; outward (-Y) normal is (dydx, -1, dydz)
    n = Vector((dydx, -1.0, dydz))
    n.normalize()
    return n


def visor_uv(x: float, z: float) -> tuple[float, float]:
    u = max(0.005, min(0.995, 0.5 + x / VISOR_UV_W))
    v = max(0.005, min(0.995, 0.5 + (z + 0.002) / VISOR_UV_H))
    return u, v


def smoothstep(edge0: float, edge1: float, x: float) -> float:
    t = max(0.0, min(1.0, (x - edge0) / (edge1 - edge0)))
    return t * t * (3.0 - 2.0 * t)


def np_smoothstep(edge0: float, edge1: float, x: np.ndarray) -> np.ndarray:
    t = np.clip((x - edge0) / (edge1 - edge0), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


# ---------------------------------------------------------------------------
# Procedural NumPy -> PNG PBR texture generation (glTF-safe!)
# ---------------------------------------------------------------------------
def save_rgba_image(name: str, rgba: np.ndarray, colorspace: str = "sRGB", pack: bool = True, alpha: bool = False) -> bpy.types.Image:
    """Write an (H, W, 4) float32 [0..1] array to TEX_DIR and load into bpy.data.images.

    Note: In Blender byte-buffer images (`float_buffer=False`), `pixels` stores encoded
    sRGB values directly when `colorspace='sRGB'`.
    """
    h, w, _ = rgba.shape
    TEX_DIR.mkdir(parents=True, exist_ok=True)
    path = TEX_DIR / f"{name}.png"
    img = bpy.data.images.new(name=name, width=w, height=h, alpha=alpha, float_buffer=False)
    img.colorspace_settings.name = colorspace
    flat = np.clip(rgba, 0.0, 1.0).astype(np.float32).ravel()
    img.pixels.foreach_set(flat)
    img.filepath_raw = str(path)
    img.file_format = "PNG"
    img.save()
    if pack:
        img.pack()
    return img


def height_to_normal(h: np.ndarray, strength: float = 2.0) -> np.ndarray:
    """Convert tileable (H, W) heightfield in [0..1] to tangent-space RGB normal (H, W, 4)."""
    dx = (np.roll(h, -1, axis=1) - np.roll(h, 1, axis=1)) * 0.5 * strength
    dy = (np.roll(h, -1, axis=0) - np.roll(h, 1, axis=0)) * 0.5 * strength
    nx = -dx
    ny = -dy
    nz = np.ones_like(h)
    inv = 1.0 / np.sqrt(nx * nx + ny * ny + nz * nz + 1e-8)
    out = np.empty((h.shape[0], h.shape[1], 4), dtype=np.float32)
    out[..., 0] = nx * inv * 0.5 + 0.5
    out[..., 1] = ny * inv * 0.5 + 0.5
    out[..., 2] = nz * inv * 0.5 + 0.5
    out[..., 3] = 1.0
    return out


def make_gray_rgba(g: np.ndarray) -> np.ndarray:
    out = np.empty((g.shape[0], g.shape[1], 4), dtype=np.float32)
    out[..., 0] = g
    out[..., 1] = g
    out[..., 2] = g
    out[..., 3] = 1.0
    return out


def generate_textures() -> dict[str, bpy.types.Image]:
    """Synthesize all crisp, compact PBR texture maps for PICO Space Pro (sRGB byte-space)."""
    tex: dict[str, bpy.types.Image] = {}
    rng = np.random.default_rng(42)

    # 1. 3D spacer-mesh knit for forehead dome pad & front arm sleeves (256x256 tileable)
    n = 256
    yy, xx = np.mgrid[0:n, 0:n].astype(np.float32) / n
    fx, fy = 36.0, 36.0
    gx = xx * fx
    gy = yy * fy
    row = np.floor(gy)
    gx_s = (gx + 0.5 * (row % 2)) % 1.0 - 0.5
    gy_s = (gy % 1.0) - 0.5
    dist = np.sqrt((gx_s / 0.42) ** 2 + (gy_s / 0.36) ** 2)
    pore = np_smoothstep(0.45, 0.96, dist)
    yarn = 0.5 + 0.25 * np.sin(2.0 * np.pi * (gx * 2.0 + gy * 2.0)) + 0.25 * np.sin(2.0 * np.pi * (gx * 2.0 - gy * 2.0))
    micro = rng.normal(0.0, 0.025, (n, n)).astype(np.float32)
    h_mesh = np.clip(0.16 + 0.64 * pore + 0.18 * yarn + micro, 0.0, 1.0)

    alb = np.empty((n, n, 4), dtype=np.float32)
    # Cool dark charcoal-slate yarn (sRGB #13161B pores -> #353B44 raised yarn, ref_hero_crop / ref_vrcompare)
    t = h_mesh
    alb[..., 0] = 0.075 + 0.140 * (t ** 1.18)
    alb[..., 1] = 0.082 + 0.150 * (t ** 1.18)
    alb[..., 2] = 0.094 + 0.165 * (t ** 1.18)
    alb[..., 3] = 1.0
    tex["brow_albedo"] = save_rgba_image("brow_mesh_albedo", alb, "sRGB")
    tex["brow_normal"] = save_rgba_image("brow_mesh_normal", height_to_normal(h_mesh, 4.0), "Non-Color")
    rough = np.clip(0.95 - 0.16 * h_mesh, 0.74, 0.98)
    tex["brow_rough"] = save_rgba_image("brow_mesh_rough", make_gray_rgba(rough), "Non-Color")

    # 2. Rear strap OUTER vertical ribbed knit (256x256, U along strap length, V vertical)
    ribs = 16.0  # tiled ~3.2x along strap => ~51 ribs
    u_rib = (xx * ribs) % 1.0
    groove = np_smoothstep(0.0, 0.16, u_rib) * np_smoothstep(0.0, 0.16, 1.0 - u_rib)
    dome = np.sin(np.pi * u_rib) ** 0.52
    knit_fine = 0.5 + 0.5 * np.sin(2.0 * np.pi * xx * 64.0) * np.sin(2.0 * np.pi * yy * 72.0)
    h_so = np.clip(0.10 + 0.60 * dome * (0.32 + 0.68 * groove) + 0.16 * knit_fine + micro, 0.0, 1.0)
    so = np.empty((n, n, 4), dtype=np.float32)
    # Dark charcoal-slate knit (sRGB #15181E -> #323740)
    so[..., 0] = 0.082 + 0.118 * h_so
    so[..., 1] = 0.088 + 0.126 * h_so
    so[..., 2] = 0.100 + 0.138 * h_so
    so[..., 3] = 1.0
    tex["strap_outer_albedo"] = save_rgba_image("strap_outer_albedo", so, "sRGB")
    tex["strap_outer_normal"] = save_rgba_image("strap_outer_normal", height_to_normal(h_so, 4.8), "Non-Color")
    tex["strap_outer_rough"] = save_rgba_image("strap_outer_rough", make_gray_rgba(np.clip(0.94 - 0.12 * h_so, 0.78, 0.97)), "Non-Color")

    # 3. Rear strap INNER plush ribs + crisp light-gray vertical pinstripe channels (ref_vrcompare!)
    d_seam = np.minimum(u_rib, 1.0 - u_rib)
    pinstripe = 1.0 - np_smoothstep(0.030, 0.070, d_seam)
    stitch = 0.78 + 0.22 * np.sin(2.0 * np.pi * yy * 72.0)
    h_si = np.clip(0.08 + 0.72 * (np.sin(np.pi * u_rib) ** 0.45) + 0.08 * knit_fine + micro, 0.0, 1.0)
    si = np.empty((n, n, 4), dtype=np.float32)
    base_r = 0.090 + 0.085 * h_si
    base_g = 0.096 + 0.090 * h_si
    base_b = 0.108 + 0.100 * h_si
    pin_mix = pinstripe * stitch * 0.85
    si[..., 0] = base_r * (1.0 - pin_mix) + 0.56 * pin_mix
    si[..., 1] = base_g * (1.0 - pin_mix) + 0.59 * pin_mix
    si[..., 2] = base_b * (1.0 - pin_mix) + 0.63 * pin_mix
    si[..., 3] = 1.0
    tex["strap_inner_albedo"] = save_rgba_image("strap_inner_albedo", si, "sRGB")
    tex["strap_inner_normal"] = save_rgba_image("strap_inner_normal", height_to_normal(h_si, 5.2), "Non-Color")

    # 4. Bead-blasted anodized slate-titanium micro-grain roughness & normal (256x256)
    grain = rng.normal(0.0, 1.0, (n, n)).astype(np.float32)
    grain_s = (
        grain
        + np.roll(grain, 1, 0) + np.roll(grain, -1, 0)
        + np.roll(grain, 1, 1) + np.roll(grain, -1, 1)
    ) / 5.0
    h_met = np.clip(0.5 + 0.14 * grain_s, 0.0, 1.0)
    tex["metal_normal"] = save_rgba_image("metal_anodized_normal", height_to_normal(h_met, 0.35), "Non-Color")
    tex["metal_rough"] = save_rgba_image("metal_anodized_rough", make_gray_rgba(np.clip(0.28 + 0.045 * grain_s, 0.21, 0.36)), "Non-Color")

    # 5. Front smoked obsidian visor glass RGBA (512x512 — sleek stealthy obsidian!)
    vn = 512
    vy, vx = np.mgrid[0:vn, 0:vn].astype(np.float32) / (vn - 1)
    wx = (vx - 0.5) * VISOR_UV_W
    wz = (vy - 0.5) * VISOR_UV_H - 0.002

    alpha = np.full((vn, vn), 0.985, dtype=np.float32)
    col_r = np.full((vn, vn), 0.018, dtype=np.float32)
    col_g = np.full((vn, vn), 0.020, dtype=np.float32)
    col_b = np.full((vn, vn), 0.024, dtype=np.float32)

    for sx, sz, sr, kind in FRONT_SENSORS:
        d = np.sqrt((wx - sx) ** 2 + (wz - sz) ** 2)
        if kind == "cam_rgb":
            win = 1.0 - np_smoothstep(sr * 0.65, sr * 1.05, d)
            alpha = np.minimum(alpha, 0.985 - 0.30 * win)
            ring = np_smoothstep(sr * 0.78, sr * 0.92, d) * (1.0 - np_smoothstep(sr * 0.96, sr * 1.12, d))
            col_r += 0.028 * ring
            col_g += 0.032 * ring
            col_b += 0.038 * ring
        elif kind == "cam_track":
            win = 1.0 - np_smoothstep(sr * 0.65, sr * 1.05, d)
            alpha = np.minimum(alpha, 0.985 - 0.28 * win)
            ring = np_smoothstep(sr * 0.80, sr * 0.94, d) * (1.0 - np_smoothstep(sr * 0.98, sr * 1.12, d))
            col_r += 0.026 * ring
            col_g += 0.030 * ring
            col_b += 0.036 * ring
        elif kind == "cam_side":
            ds = np.sqrt(((wx - sx) / 0.82) ** 2 + (wz - sz) ** 2)
            win = 1.0 - np_smoothstep(sr * 0.62, sr * 1.08, ds)
            alpha = np.minimum(alpha, 0.985 - 0.32 * win)
            ring = np_smoothstep(sr * 0.80, sr * 0.95, ds) * (1.0 - np_smoothstep(sr * 0.98, sr * 1.14, ds))
            col_r += 0.036 * ring
            col_g += 0.042 * ring
            col_b += 0.048 * ring
        else:
            win = 1.0 - np_smoothstep(sr * 0.65, sr * 1.05, d)
            alpha = np.minimum(alpha, 0.985 - 0.16 * win)

    # Center horizontal pill dToF window (subtle stealthy smoked recess)
    dx0, dz0, dw, dh = DTOF_POS
    hw, hh = dw * 0.5 - dh * 0.5, dh * 0.5
    px = np.maximum(np.abs(wx - dx0) - hw, 0.0)
    pz = np.abs(wz - dz0)
    dpill = np.sqrt(px * px + pz * pz)
    pwin = 1.0 - np_smoothstep(hh * 0.75, hh * 1.12, dpill)
    alpha = np.minimum(alpha, 0.985 - 0.24 * pwin)
    pring = np_smoothstep(hh * 0.85, hh * 1.02, dpill) * (1.0 - np_smoothstep(hh * 1.05, hh * 1.25, dpill))
    col_r += 0.028 * pring
    col_g += 0.032 * pring
    col_b += 0.038 * pring

    dtx, dtz, dtr = DTOF_DOT
    dd = np.sqrt((wx - dtx) ** 2 + (wz - dtz) ** 2)
    alpha = np.minimum(alpha, 0.985 - 0.18 * (1.0 - np_smoothstep(dtr * 0.7, dtr * 1.2, dd)))

    vis = np.stack([col_r, col_g, col_b, alpha], axis=-1).astype(np.float32)
    tex["visor_rgba"] = save_rgba_image("visor_glass_rgba", vis, "sRGB", alpha=True)

    # 6. Braided optical-fiber cable texture (128x128)
    bn = 128
    by, bx = np.mgrid[0:bn, 0:bn].astype(np.float32) / bn
    b1 = np.sin(2.0 * np.pi * (bx * 6.0 + by * 12.0))
    b2 = np.sin(2.0 * np.pi * (bx * 6.0 - by * 12.0))
    hb = np.clip(0.5 + 0.32 * np.maximum(b1, b2) - 0.14 * np.minimum(b1, b2), 0.0, 1.0)
    ba = np.empty((bn, bn, 4), dtype=np.float32)
    ba[..., 0] = 0.09 + 0.14 * hb
    ba[..., 1] = 0.10 + 0.15 * hb
    ba[..., 2] = 0.12 + 0.17 * hb
    ba[..., 3] = 1.0
    tex["braid_albedo"] = save_rgba_image("braid_cable_albedo", ba, "sRGB")
    tex["braid_normal"] = save_rgba_image("braid_cable_normal", height_to_normal(hb, 3.2), "Non-Color")

    # 7. Pancake internal lens radial anti-reflective blue-violet sheen (256x256, authentic dark optical AR!)
    ln = 256
    ly, lx = np.mgrid[0:ln, 0:ln].astype(np.float32) / (ln - 1) * 2.0 - 1.0
    lr = np.sqrt(lx * lx + ly * ly)
    la = np.empty((ln, ln, 4), dtype=np.float32)
    ring_ar = np.exp(-((lr - 0.64) / 0.26) ** 2)
    rim_ar = np.exp(-((lr - 0.90) / 0.09) ** 2)
    diag = np.clip(0.5 + 0.5 * (lx * 0.6 + ly * 0.8), 0.0, 1.0)
    la[..., 0] = 0.032 + 0.068 * ring_ar * (1.0 - 0.25 * diag) + 0.038 * rim_ar
    la[..., 1] = 0.040 + 0.072 * ring_ar + 0.062 * rim_ar * diag
    la[..., 2] = 0.068 + 0.145 * ring_ar + 0.125 * rim_ar
    la[..., 3] = 1.0
    tex["lens_ar"] = save_rgba_image("lens_ar_albedo", la, "sRGB")

    # 8. Top/bottom cooling vent micro-slat grille (128x32)
    vg_y, vg_x = np.mgrid[0:32, 0:128].astype(np.float32)
    vg_u = vg_x / 127.0
    vg_v = vg_y / 31.0
    slat = 0.5 + 0.5 * np.cos(2.0 * np.pi * vg_u * 22.0)
    slat_b = np_smoothstep(0.52, 0.78, slat)
    border = np_smoothstep(0.0, 0.14, vg_v) * np_smoothstep(0.0, 0.14, 1.0 - vg_v)
    hv = slat_b * border + (1.0 - border) * 0.8
    va = np.empty((32, 128, 4), dtype=np.float32)
    va[..., 0] = 0.03 + 0.10 * hv
    va[..., 1] = 0.035 + 0.11 * hv
    va[..., 2] = 0.042 + 0.125 * hv
    va[..., 3] = 1.0
    tex["vent_albedo"] = save_rgba_image("vent_grille_albedo", va, "sRGB")
    tex["vent_normal"] = save_rgba_image("vent_grille_normal", height_to_normal(hv, 3.6), "Non-Color")

    # 9. Crisp subtle geometric PICO wordmark (512x128)
    pw, ph = 512, 128
    py, px = np.mgrid[0:ph, 0:pw].astype(np.float32)
    ux = (px / (pw - 1) - 0.5) * 4.0
    uy = (py / (ph - 1) - 0.5) * 1.0
    stroke = 0.058
    rad = 0.175

    def sd_box(x, y, cx, cy, bx, by):
        dx = np.abs(x - cx) - bx
        dy = np.abs(y - cy) - by
        return np.sqrt(np.maximum(dx, 0.0) ** 2 + np.maximum(dy, 0.0) ** 2) + np.minimum(np.maximum(dx, dy), 0.0)

    def sd_ring(x, y, cx, cy, r, t):
        return np.abs(np.sqrt((x - cx) ** 2 + (y - cy) ** 2) - r) - t

    p_stem = sd_box(ux, uy, -0.96, 0.0, stroke, 0.235)
    p_top = sd_box(ux, uy, -0.86, 0.175, 0.10, stroke)
    p_mid = sd_box(ux, uy, -0.86, -0.005, 0.10, stroke)
    p_arc = np.where(ux >= -0.78, sd_ring(ux, uy, -0.78, 0.085, 0.090, stroke), 1.0)
    d_p = np.minimum(np.minimum(p_stem, p_arc), np.minimum(p_top, p_mid))
    d_i = sd_box(ux, uy, -0.34, 0.0, stroke, 0.235)
    c_ang = np.arctan2(uy, ux - 0.16)
    d_c = np.where(np.abs(c_ang) < 0.72, 1.0, sd_ring(ux, uy, 0.16, 0.0, rad, stroke))
    d_o = sd_ring(ux, uy, 0.76, 0.0, rad, stroke)

    d_all = np.minimum(np.minimum(d_p, d_i), np.minimum(d_c, d_o))
    mask = 1.0 - np_smoothstep(-0.012, 0.012, d_all)
    # Dark satin slate badge with crisp subtle tone-on-tone PICO lettering
    pa = np.empty((ph, pw, 4), dtype=np.float32)
    pa[..., 0] = 0.13 * (1.0 - mask) + 0.48 * mask
    pa[..., 1] = 0.145 * (1.0 - mask) + 0.52 * mask
    pa[..., 2] = 0.168 * (1.0 - mask) + 0.58 * mask
    pa[..., 3] = 1.0
    tex["pico_badge"] = save_rgba_image("pico_wordmark_badge", pa, "sRGB")

    return tex


# ---------------------------------------------------------------------------
# Materials (AgX-calibrated + clean Principled BSDF for glTF 2.0 export)
# ---------------------------------------------------------------------------
def make_pbr_mat(
    name: str,
    base_color=(0.5, 0.5, 0.5, 1.0),
    metallic: float = 0.0,
    roughness: float = 0.5,
    coat_weight: float = 0.0,
    coat_roughness: float = 0.03,
    ior: float = 1.45,
    albedo_img=None,
    rough_img=None,
    normal_img=None,
    normal_strength: float = 1.0,
    use_alpha_from_albedo: bool = False,
    uv_scale=(1.0, 1.0),
) -> bpy.types.Material:
    mat = bpy.data.materials.new(name=name)
    nt = mat.node_tree
    nt.nodes.clear()

    out = nt.nodes.new("ShaderNodeOutputMaterial")
    out.location = (500, 0)
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.location = (180, 0)
    bsdf.inputs["Base Color"].default_value = base_color
    bsdf.inputs["Metallic"].default_value = metallic
    bsdf.inputs["Roughness"].default_value = roughness
    bsdf.inputs["IOR"].default_value = ior
    if "Coat Weight" in bsdf.inputs:
        bsdf.inputs["Coat Weight"].default_value = coat_weight
        bsdf.inputs["Coat Roughness"].default_value = coat_roughness
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])

    mapping_out = None
    if uv_scale != (1.0, 1.0) and (albedo_img or rough_img or normal_img):
        tc = nt.nodes.new("ShaderNodeTexCoord")
        tc.location = (-760, 0)
        mp = nt.nodes.new("ShaderNodeMapping")
        mp.location = (-560, 0)
        mp.inputs["Scale"].default_value = (uv_scale[0], uv_scale[1], 1.0)
        nt.links.new(tc.outputs["UV"], mp.inputs["Vector"])
        mapping_out = mp.outputs["Vector"]

    def add_tex(img, y_pos):
        t = nt.nodes.new("ShaderNodeTexImage")
        t.image = img
        t.location = (-320, y_pos)
        if mapping_out is not None:
            nt.links.new(mapping_out, t.inputs["Vector"])
        return t

    if albedo_img is not None:
        ta = add_tex(albedo_img, 240)
        nt.links.new(ta.outputs["Color"], bsdf.inputs["Base Color"])
        if use_alpha_from_albedo:
            nt.links.new(ta.outputs["Alpha"], bsdf.inputs["Alpha"])
            if hasattr(mat, "surface_render_method"):
                mat.surface_render_method = "BLENDED"
            if hasattr(mat, "blend_method"):
                mat.blend_method = "BLEND"

    if rough_img is not None:
        tr = add_tex(rough_img, -20)
        nt.links.new(tr.outputs["Color"], bsdf.inputs["Roughness"])

    if normal_img is not None:
        tn = add_tex(normal_img, -280)
        nm = nt.nodes.new("ShaderNodeNormalMap")
        nm.location = (-40, -240)
        nm.inputs["Strength"].default_value = normal_strength
        nt.links.new(tn.outputs["Color"], nm.inputs["Color"])
        nt.links.new(nm.outputs["Normal"], bsdf.inputs["Normal"])

    return mat


def build_materials(tex: dict[str, bpy.types.Image]) -> dict[str, bpy.types.Material]:
    return {
        # Glossy smoked-obsidian front visor glass (smooth clearcoat sweep, stealthy alpha windows)
        "visor_glass": make_pbr_mat(
            "PSP_VisorGlass",
            base_color=(0.002, 0.0024, 0.0032, 1.0),
            metallic=0.05,
            roughness=0.025,
            coat_weight=1.0,
            coat_roughness=0.012,
            ior=1.54,
            albedo_img=tex["visor_rgba"],
            use_alpha_from_albedo=True,
        ),
        # Cool satin anodized slate-titanium brow band & side arms (ref_hero_crop / ref_table_crop)
        "frame_titanium": make_pbr_mat(
            "PSP_FrameTitanium",
            base_color=(0.14, 0.175, 0.225, 1.0),  # linear (~#687382 sRGB -> rich gunmetal blue-slate!)
            metallic=0.86,
            roughness=0.28,
            rough_img=tex["metal_rough"],
            normal_img=tex["metal_normal"],
            normal_strength=0.28,
            uv_scale=(3.0, 3.0),
        ),
        # Slightly darker anodized slate for round discs & buttons
        "frame_disc": make_pbr_mat(
            "PSP_FrameDisc",
            base_color=(0.10, 0.125, 0.165, 1.0),
            metallic=0.84,
            roughness=0.30,
            rough_img=tex["metal_rough"],
            uv_scale=(2.0, 2.0),
        ),
        # Dark satin magnesium-aluminum lower/side visor housing (ref_frame / ref_table_crop)
        "chassis_dark": make_pbr_mat(
            "PSP_ChassisDark",
            base_color=(0.022, 0.026, 0.033, 1.0),
            metallic=0.62,
            roughness=0.36,
            rough_img=tex["metal_rough"],
            uv_scale=(4.0, 4.0),
        ),
        # Subtle chamfered titanium lip framing bottom visor glass
        "visor_rim": make_pbr_mat(
            "PSP_VisorRim",
            base_color=(0.085, 0.105, 0.135, 1.0),
            metallic=0.82,
            roughness=0.26,
        ),
        # Matte obsidian inner sensor baffle
        "baffle_matte": make_pbr_mat(
            "PSP_BaffleMatte",
            base_color=(0.005, 0.006, 0.008, 1.0),
            metallic=0.08,
            roughness=0.72,
        ),
        # Dark stealthy metallic chamfered camera shroud ring
        "cam_ring": make_pbr_mat(
            "PSP_CameraRing",
            base_color=(0.018, 0.022, 0.028, 1.0),
            metallic=0.70,
            roughness=0.28,
        ),
        # Subtle deep emerald-obsidian AR camera lens dot (faint glint behind smoked visor!)
        "cam_lens": make_pbr_mat(
            "PSP_CameraLens",
            base_color=(0.003, 0.020, 0.018, 1.0),
            metallic=0.22,
            roughness=0.03,
            coat_weight=1.0,
            coat_roughness=0.01,
            ior=1.62,
        ),
        # dToF recessed dark ruby-obsidian sensor glass
        "dtof_glass": make_pbr_mat(
            "PSP_DToFGlass",
            base_color=(0.014, 0.008, 0.018, 1.0),
            metallic=0.14,
            roughness=0.04,
            coat_weight=1.0,
            coat_roughness=0.01,
        ),
        # Outer 3D-knitted spacer mesh (forehead dome pad & front arm sleeves)
        "brow_knit": make_pbr_mat(
            "PSP_BrowKnit",
            metallic=0.0,
            roughness=0.88,
            albedo_img=tex["brow_albedo"],
            rough_img=tex["brow_rough"],
            normal_img=tex["brow_normal"],
            normal_strength=0.90,
            uv_scale=(3.2, 2.0),
        ),
        # Smooth soft-touch dark matte-charcoal foam cushion facing forehead & rolled rim
        "brow_foam": make_pbr_mat(
            "PSP_BrowFoam",
            base_color=(0.015, 0.018, 0.022, 1.0),
            metallic=0.0,
            roughness=0.86,
        ),
        # Rear strap outer vertical ribbed knit
        "strap_outer": make_pbr_mat(
            "PSP_StrapOuter",
            metallic=0.0,
            roughness=0.88,
            albedo_img=tex["strap_outer_albedo"],
            rough_img=tex["strap_outer_rough"],
            normal_img=tex["strap_outer_normal"],
            normal_strength=1.15,
            uv_scale=(3.2, 1.0),
        ),
        # Rear strap inner plush ribs with crisp light-gray vertical pinstripes
        "strap_inner": make_pbr_mat(
            "PSP_StrapInner",
            metallic=0.0,
            roughness=0.86,
            albedo_img=tex["strap_inner_albedo"],
            normal_img=tex["strap_inner_normal"],
            normal_strength=1.25,
            uv_scale=(3.2, 1.0),
        ),
        # Strap top/bottom woven piping edge & dial mount patch
        "strap_piping": make_pbr_mat(
            "PSP_StrapPiping",
            base_color=(0.022, 0.026, 0.032, 1.0),
            metallic=0.0,
            roughness=0.82,
        ),
        # Large right-side circular fit dial (matte rubberized dark slate, ref_table_crop)
        "fit_dial": make_pbr_mat(
            "PSP_FitDial",
            base_color=(0.018, 0.021, 0.026, 1.0),
            metallic=0.08,
            roughness=0.58,
        ),
        # Braided optical-fiber tether cable
        "cable_braid": make_pbr_mat(
            "PSP_CableBraid",
            metallic=0.0,
            roughness=0.72,
            albedo_img=tex["braid_albedo"],
            normal_img=tex["braid_normal"],
            normal_strength=0.85,
            uv_scale=(1.5, 16.0),
        ),
        # Rear optical backplate matte micro-fabric (ref_devon_crop)
        "rear_fabric": make_pbr_mat(
            "PSP_RearFabric",
            base_color=(0.010, 0.012, 0.015, 1.0),
            metallic=0.0,
            roughness=0.92,
            normal_img=tex["brow_normal"],
            normal_strength=0.22,
            uv_scale=(6.0, 4.0),
        ),
        # Pancake optic bezel ring (glossy dark metallic)
        "lens_bezel": make_pbr_mat(
            "PSP_LensBezel",
            base_color=(0.095, 0.112, 0.140, 1.0),
            metallic=0.78,
            roughness=0.20,
            coat_weight=0.5,
            coat_roughness=0.06,
        ),
        # Internal pancake lens with subtle blue-violet AR sheen
        "pancake_lens": make_pbr_mat(
            "PSP_PancakeLens",
            metallic=0.16,
            roughness=0.04,
            coat_weight=1.0,
            coat_roughness=0.015,
            ior=1.58,
            albedo_img=tex["lens_ar"],
        ),
        # Cooling vent grille
        "vent_grille": make_pbr_mat(
            "PSP_VentGrille",
            metallic=0.25,
            roughness=0.52,
            albedo_img=tex["vent_albedo"],
            normal_img=tex["vent_normal"],
            normal_strength=1.0,
        ),
        # Subtle tone-on-tone PICO badge
        "pico_badge": make_pbr_mat(
            "PSP_PicoBadge",
            metallic=0.45,
            roughness=0.38,
            albedo_img=tex["pico_badge"],
        ),
    }


# ---------------------------------------------------------------------------
# BMesh helpers
# ---------------------------------------------------------------------------
def finish_bm_object(
    bm: bmesh.types.BMesh,
    name: str,
    col: bpy.types.Collection,
    mat: bpy.types.Material | list[bpy.types.Material],
    smooth: bool = True,
    recalc_normals: bool = True,
) -> bpy.types.Object:
    bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=1e-6)
    if recalc_normals:
        bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    if smooth:
        for f in bm.faces:
            f.smooth = True
    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()
    obj = bpy.data.objects.new(name, mesh)
    col.objects.link(obj)
    if isinstance(mat, list):
        for m in mat:
            obj.data.materials.append(m)
    else:
        obj.data.materials.append(mat)
    return obj


def add_cylinder_oriented(
    bm: bmesh.types.BMesh,
    center: Vector,
    axis: Vector,
    r_base: float,
    r_top: float,
    depth: float,
    segs: int = 24,
    cap_base: bool = True,
    cap_top: bool = True,
    mat_idx: int = 0,
) -> None:
    """Create a cylinder centered at `center` aligned with `axis`."""
    rot = axis.normalized().to_track_quat("Z", "Y").to_matrix().to_4x4()
    xform = Matrix.Translation(center) @ rot
    ret = bmesh.ops.create_cone(
        bm,
        cap_ends=False,
        segments=segs,
        radius1=r_base,
        radius2=r_top,
        depth=depth,
        matrix=xform,
    )
    verts = ret["verts"]
    # Tag faces created
    for f in bm.faces:
        if all(v in verts for v in f.verts):
            f.material_index = mat_idx
    if cap_base:
        bot = [v for v in verts if (xform.inverted() @ v.co).z < 0]
        if len(bot) >= 3:
            try:
                f = bm.faces.new(bot)
                f.material_index = mat_idx
            except ValueError:
                pass
    if cap_top:
        top = [v for v in verts if (xform.inverted() @ v.co).z > 0]
        if len(top) >= 3:
            try:
                f = bm.faces.new(list(reversed(top)))
                f.material_index = mat_idx
            except ValueError:
                pass


def add_beveled_disc(
    bm: bmesh.types.BMesh,
    base_center: Vector,
    normal: Vector,
    radius: float,
    height: float,
    bevel: float,
    segs: int = 28,
    mat_idx: int = 0,
    collar_r: float | None = None,
    collar_h: float = 0.0,
    collar_mat: int = 0,
) -> None:
    """Lathe a smooth precision chamfered cylindrical button/disc protruding along `normal`."""
    n = normal.normalized()
    ref = Vector((0, 0, 1)) if abs(n.z) < 0.9 else Vector((1, 0, 0))
    t1 = ref.cross(n).normalized()
    t2 = n.cross(t1).normalized()

    profile = []  # (r, h, m)
    if collar_r is not None and collar_h > 0:
        profile.extend([
            (collar_r, -0.0008, collar_mat),
            (collar_r, collar_h, collar_mat),
            (radius, collar_h, collar_mat),
        ])
    else:
        profile.append((radius, -0.0008, mat_idx))
    profile.extend([
        (radius, height - bevel, mat_idx),
        (radius - bevel * 0.28, height - bevel * 0.30, mat_idx),
        (radius - bevel, height, mat_idx),
        (radius - bevel * 1.6, height + bevel * 0.12, mat_idx),
    ])

    rings = []
    for r, hh, _ in profile:
        ring = []
        for i in range(segs):
            a = 2.0 * math.pi * i / segs
            p = base_center + n * hh + (t1 * math.cos(a) + t2 * math.sin(a)) * r
            ring.append(bm.verts.new(p))
        rings.append(ring)

    for ri in range(len(rings) - 1):
        r0, r1 = rings[ri], rings[ri + 1]
        mi = profile[ri + 1][2]
        for i in range(segs):
            j = (i + 1) % segs
            f = bm.faces.new((r0[i], r0[j], r1[j], r1[i]))
            f.material_index = mi

    # Cap top cleanly with fan to center vertex
    top_r = rings[-1]
    c_v = bm.verts.new(base_center + n * (height + bevel * 0.18))
    for i in range(segs):
        j = (i + 1) % segs
        f = bm.faces.new((top_r[i], top_r[j], c_v))
        f.material_index = mat_idx


def add_pill_patch(
    bm: bmesh.types.BMesh,
    center: Vector,
    normal: Vector,
    tangent_u: Vector,
    length: float,
    width: float,
    depth: float,
    segs_end: int = 8,
    mat_frame: int = 0,
    mat_face: int = 1,
    uv_layer=None,
) -> None:
    """Create a sleek rounded-pill recessed vent / button / sensor module."""
    n = normal.normalized()
    tu = (tangent_u - n * tangent_u.dot(n)).normalized()
    tv = n.cross(tu).normalized()
    r = width * 0.5
    straight = max(0.0, length * 0.5 - r)

    pts2 = []
    for i in range(segs_end + 1):
        a = -math.pi * 0.5 + math.pi * i / segs_end
        pts2.append((straight + r * math.cos(a), r * math.sin(a)))
    for i in range(segs_end + 1):
        a = math.pi * 0.5 + math.pi * i / segs_end
        pts2.append((-straight + r * math.cos(a), r * math.sin(a)))

    m = len(pts2)
    r_bot = [bm.verts.new(center + tu * u + tv * v - n * (depth * 0.5)) for u, v in pts2]
    r_mid = [bm.verts.new(center + tu * (u * 0.96) + tv * (v * 0.94) + n * (depth * 0.35)) for u, v in pts2]
    r_top = [bm.verts.new(center + tu * (u * 0.84) + tv * (v * 0.78) + n * (depth * 0.5)) for u, v in pts2]

    for i in range(m):
        j = (i + 1) % m
        f1 = bm.faces.new((r_bot[i], r_bot[j], r_mid[j], r_mid[i]))
        f1.material_index = mat_frame
        f2 = bm.faces.new((r_mid[i], r_mid[j], r_top[j], r_top[i]))
        f2.material_index = mat_frame

    fc = bm.faces.new(r_top)
    fc.material_index = mat_face
    if uv_layer is not None:
        for loop, (u, v) in zip(fc.loops, pts2):
            loop[uv_layer].uv = (0.5 + u / (length + 1e-6), 0.5 + v / (width + 1e-6))


# ---------------------------------------------------------------------------
# Sub-assembly 1: Front Visor Glass + Inner Sensor Baffle + Chassis + Lenses
# ---------------------------------------------------------------------------
def build_visor_assembly(col: bpy.types.Collection, mats: dict[str, bpy.types.Material]) -> None:
    n_ang = 64
    n_rad = 9
    angles = [2.0 * math.pi * i / n_ang for i in range(n_ang)]
    outline = [visor_outline_xz(a) for a in angles]

    # --- 1A. Outer smoked-obsidian glossy front glass shield ---
    bm_g = bmesh.new()
    uv_g = bm_g.loops.layers.uv.new("UVMap")
    # Non-uniform radial spacing (denser near outer rolled rim for crisp highlight)
    r_vals = [0.08, 0.22, 0.38, 0.54, 0.69, 0.82, 0.90, 0.96, 1.00]
    cx0, cz0 = 0.0, 0.008  # slightly above nose notch for ultra-clean radial flow

    rings = []
    for rv in r_vals:
        ring = []
        for ox, oz in outline:
            x = cx0 + (ox - cx0) * rv
            z = cz0 + (oz - cz0) * rv
            y = visor_front_y(x, z, rv)
            ring.append(bm_g.verts.new((x, y, z)))
        rings.append(ring)

    # Center vertex (tiny smooth inner cap, planar curved normal so zero artifact)
    vc = bm_g.verts.new((cx0, visor_front_y(cx0, cz0, 0.0), cz0))
    for i in range(n_ang):
        j = (i + 1) % n_ang
        f = bm_g.faces.new((vc, rings[0][i], rings[0][j]))
        for lp in f.loops:
            lp[uv_g].uv = visor_uv(lp.vert.co.x, lp.vert.co.z)

    for ri in range(len(rings) - 1):
        r0, r1 = rings[ri], rings[ri + 1]
        for i in range(n_ang):
            j = (i + 1) % n_ang
            f = bm_g.faces.new((r0[i], r1[i], r1[j], r0[j]))
            for lp in f.loops:
                lp[uv_g].uv = visor_uv(lp.vert.co.x, lp.vert.co.z)

    finish_bm_object(bm_g, "Visor_FrontGlass", col, mats["visor_glass"])

    # --- 1B. Inner opaque matte-black sensor baffle (3.5 mm behind glass) ---
    bm_b = bmesh.new()
    b_rings = []
    for rv in [0.15, 0.45, 0.72, 0.93]:
        ring = []
        for ox, oz in outline:
            x = cx0 + (ox - cx0) * rv * 0.985
            z = cz0 + (oz - cz0) * rv * 0.985
            y = visor_front_y(x, z, rv) + 0.0038
            ring.append(bm_b.verts.new((x, y, z)))
        b_rings.append(ring)
    vbc = bm_b.verts.new((cx0, visor_front_y(cx0, cz0, 0.0) + 0.0038, cz0))
    for i in range(n_ang):
        j = (i + 1) % n_ang
        bm_b.faces.new((vbc, b_rings[0][i], b_rings[0][j]))
    for ri in range(len(b_rings) - 1):
        r0, r1 = b_rings[ri], b_rings[ri + 1]
        for i in range(n_ang):
            j = (i + 1) % n_ang
            bm_b.faces.new((r0[i], r1[i], r1[j], r0[j]))
    finish_bm_object(bm_b, "Visor_SensorBaffle", col, mats["baffle_matte"])

    # --- 1C. 3D recessed camera & sensor modules behind the front glass ---
    bm_s = bmesh.new()
    for sx, sz, sr, kind in FRONT_SENSORS:
        n = visor_front_normal(sx, sz)
        # Seat cleanly between baffle (+0.0038) and glass (0.0)
        base = Vector((sx, visor_front_y(sx, sz, 0.5) + 0.0036, sz))
        if kind == "ir_dot":
            add_beveled_disc(bm_s, base, n, sr, 0.0014, 0.0004, segs=10, mat_idx=0)
            add_beveled_disc(bm_s, base + n * 0.0010, n, sr * 0.52, 0.0008, 0.0003, segs=10, mat_idx=2)
        else:
            # Outer dark metallic shroud ring
            add_beveled_disc(bm_s, base, n, sr, 0.0018, 0.0005, segs=14, mat_idx=0)
            # Inner glossy recessed barrel collar
            add_beveled_disc(bm_s, base + n * 0.0014, n, sr * 0.54, 0.0007, 0.00025, segs=12, mat_idx=0)
            # Tiny stealthy glossy emerald-obsidian AR camera optic element
            add_beveled_disc(bm_s, base + n * 0.0018, n, sr * 0.28, 0.0007, 0.00035, segs=10, mat_idx=1)

    # Center horizontal pill dToF depth sensor
    dx0, dz0, dw, dh = DTOF_POS
    dn = visor_front_normal(dx0, dz0)
    dbase = Vector((dx0, visor_front_y(dx0, dz0, 0.3) + 0.0030, dz0))
    add_pill_patch(bm_s, dbase, dn, Vector((1, 0, 0)), dw, dh, 0.0018, segs_end=5, mat_frame=0, mat_face=2)
    # Adjacent tiny IR/ambient dot
    dtx, dtz, dtr = DTOF_DOT
    dtn = visor_front_normal(dtx, dtz)
    add_beveled_disc(bm_s, Vector((dtx, visor_front_y(dtx, dtz, 0.3) + 0.0032, dtz)), dtn, dtr, 0.0012, 0.0003, segs=10, mat_idx=2)

    finish_bm_object(bm_s, "Visor_FrontSensors", col, [mats["cam_ring"], mats["cam_lens"], mats["dtof_glass"]])

    # --- 1D. Dark magnesium-aluminum visor chassis housing + bottom lip + rear fabric plate ---
    bm_c = bmesh.new()
    uv_c = bm_c.loops.layers.uv.new("UVMap")

    # Ring specs along +Y rearward: (scale_xz, dy_from_front_rim, mat_to_prev)
    # Mat 0 = visor_rim, Mat 1 = chassis_dark, Mat 2 = rear_fabric
    def housing_depth(ox: float, oz: float) -> float:
        nx = abs(ox) / VISOR_HALF_W
        # Slim ~25.5 mm at center optical stack, ~20 mm at outer temple & bottom cheek
        d = 0.0255 - 0.0045 * (nx * nx)
        if oz < -0.015:
            d -= 0.0035 * smoothstep(-0.015, -0.044, oz)
        return d

    steps = [
        (0.996, -0.0003, 0),  # tiny tuck just inside glass rollover
        (1.004, 0.0012, 0),   # crisp thin metallic outer rim lip
        (1.003, 0.0034, 0),
        (0.996, 0.0075, 1),   # dark magnesium chassis wall
        (0.985, 0.0155, 1),
        (0.968, 0.0220, 1),   # rounded rear corner
        (0.942, 0.0248, 1),   # rear perimeter bevel returning inward
    ]
    c_rings = []
    for sc, dy_base, _ in steps:
        ring = []
        for ox, oz in outline:
            d_scale = housing_depth(ox, oz) / 0.0255
            x = cx0 + (ox - cx0) * sc
            z = cz0 + (oz - cz0) * sc
            y = visor_front_y(ox, oz, 1.0) + dy_base * d_scale
            ring.append(bm_c.verts.new((x, y, z)))
        c_rings.append(ring)

    for ri in range(len(c_rings) - 1):
        r0, r1 = c_rings[ri], c_rings[ri + 1]
        mi = steps[ri + 1][2]
        for i in range(n_ang):
            j = (i + 1) % n_ang
            f = bm_c.faces.new((r0[i], r0[j], r1[j], r1[i]))
            f.material_index = mi
            for lp in f.loops:
                lp[uv_c].uv = (lp.vert.co.x * 12.0 + 0.5, lp.vert.co.y * 12.0 + 0.5)

    # Rear recessed matte-fabric optical plate (slightly concave toward front)
    back_rings = [c_rings[-1]]
    for rv, inset_y in [(0.90, -0.0012), (0.68, -0.0022), (0.40, -0.0026), (0.14, -0.0028)]:
        ring = []
        for ox, oz in outline:
            d_scale = housing_depth(ox, oz) / 0.0255
            x = cx0 + (ox - cx0) * rv
            z = cz0 + (oz - cz0) * rv
            y_rim = visor_front_y(ox, oz, 1.0) + 0.0248 * d_scale
            y_mid = 0.0015 + 0.020 * ((x / VISOR_HALF_W) ** 2)
            # Blend smoothly between outer rim y and sleek concave optical plane
            w = smoothstep(0.35, 0.92, rv)
            y = y_rim * w + y_mid * (1.0 - w) + inset_y
            ring.append(bm_c.verts.new((x, y, z)))
        back_rings.append(ring)

    for ri in range(len(back_rings) - 1):
        r0, r1 = back_rings[ri], back_rings[ri + 1]
        for i in range(n_ang):
            j = (i + 1) % n_ang
            f = bm_c.faces.new((r0[i], r0[j], r1[j], r1[i]))
            f.material_index = 2
            for lp in f.loops:
                lp[uv_c].uv = visor_uv(lp.vert.co.x, lp.vert.co.z)

    vrc = bm_c.verts.new((cx0, -0.0013, cz0))
    for i in range(n_ang):
        j = (i + 1) % n_ang
        f = bm_c.faces.new((back_rings[-1][i], back_rings[-1][j], vrc))
        f.material_index = 2
        for lp in f.loops:
            lp[uv_c].uv = visor_uv(lp.vert.co.x, lp.vert.co.z)

    finish_bm_object(bm_c, "Visor_Chassis", col, [mats["visor_rim"], mats["chassis_dark"], mats["rear_fabric"]])

    # --- 1E. Bottom chassis intake vent slots & downward tracking cameras (ref_frame / ref_devon_crop) ---
    bm_bot = bmesh.new()
    uv_bot = bm_bot.loops.layers.uv.new("UVMap")
    # Locate bottom contour points accurately by sampling angles in (pi, 2*pi)
    def bottom_pt_at_x(target_x: float) -> tuple[Vector, Vector, Vector]:
        best_a = 1.5 * math.pi
        best_d = 1e9
        for k in range(360):
            a = math.pi + math.pi * k / 359.0
            ox, oz = visor_outline_xz(a)
            if abs(ox - target_x) < best_d:
                best_d = abs(ox - target_x)
                best_a = a
        ox, oz = visor_outline_xz(best_a)
        ox2, oz2 = visor_outline_xz(best_a + 0.03)
        ox1, oz1 = visor_outline_xz(best_a - 0.03)
        tang = Vector((ox2 - ox1, visor_front_y(ox2, oz2, 1.0) - visor_front_y(ox1, oz1, 1.0), oz2 - oz1)).normalized()
        out_n = Vector((0, 1, 0)).cross(tang).normalized()
        if out_n.z > 0:
            out_n = -out_n
        d_scale = housing_depth(ox, oz) / 0.0255
        y_mid = visor_front_y(ox, oz, 1.0) + 0.011 * d_scale
        return Vector((ox, y_mid, oz)), out_n, tang

    for side in (-1.0, 1.0):
        # Outer pill intake vent slot
        pos, out_n, tang = bottom_pt_at_x(side * 0.052)
        add_pill_patch(bm_bot, pos + out_n * 0.0002, out_n, tang, 0.019, 0.0040, 0.0012, segs_end=6, mat_frame=0, mat_face=1, uv_layer=uv_bot)
        # Downward tracking camera flanking nose arch
        cpos, cn, _ = bottom_pt_at_x(side * 0.024)
        add_beveled_disc(bm_bot, cpos - cn * 0.0002, cn, 0.0040, 0.0009, 0.0003, segs=18, mat_idx=0)
        add_beveled_disc(bm_bot, cpos + cn * 0.0005, cn, 0.0021, 0.0006, 0.00025, segs=16, mat_idx=2)

    finish_bm_object(bm_bot, "Visor_BottomDetails", col, [mats["cam_ring"], mats["vent_grille"], mats["cam_lens"]])

    # --- 1F. Twin internal recessed pancake lenses + glossy bezels + prox sensor (ref_devon_crop) ---
    bm_l = bmesh.new()
    uv_l = bm_l.loops.layers.uv.new("UVMap")
    segs = 36
    rx, rz = 0.0225, 0.0195  # subtle sleek horizontal oval matching ref_devon_crop
    for side in (-1.0, 1.0):
        lx = side * 0.0325  # 65 mm IPD center-to-center
        lz = -0.0055
        # Follow visor wrap rearward (+side*0.24 tilts outer lens edge toward +Y!) so entire 360 deg
        # glossy metallic bezel sits cleanly proud of the concave rear fabric plate (ref_devon_crop!)
        ly = 0.0068 + 0.0195 * ((lx / VISOR_HALF_W) ** 2)
        rot = Euler((0.0, 0.0, side * 0.24), "XYZ").to_matrix()

        # Bezel profile: (scale, dy_toward_eye, mat_idx)
        prof = [
            (1.13, -0.0015, 0),
            (1.13, 0.0022, 0),
            (1.07, 0.0036, 0),
            (0.99, 0.0032, 0),
            (0.95, 0.0006, 1),
            (0.92, -0.0022, 1),
        ]
        l_rings = []
        for sc, dy, _ in prof:
            ring = []
            for i in range(segs):
                a = 2.0 * math.pi * i / segs
                p_loc = Vector((math.cos(a) * rx * sc, dy, math.sin(a) * rz * sc))
                ring.append(bm_l.verts.new(Vector((lx, ly, lz)) + rot @ p_loc))
            l_rings.append(ring)

        for ri in range(len(l_rings) - 1):
            r0, r1 = l_rings[ri], l_rings[ri + 1]
            mi = prof[ri + 1][2]
            for i in range(segs):
                j = (i + 1) % segs
                f = bm_l.faces.new((r0[i], r0[j], r1[j], r1[i]))
                f.material_index = mi

        # Gently convex curved pancake glass optic
        g_rings = []
        for rv in [0.93, 0.68, 0.40, 0.16]:
            dy_g = -0.0022 + 0.0036 * (1.0 - rv * rv)
            ring = []
            for i in range(segs):
                a = 2.0 * math.pi * i / segs
                p_loc = Vector((math.cos(a) * rx * rv, dy_g, math.sin(a) * rz * rv))
                ring.append(bm_l.verts.new(Vector((lx, ly, lz)) + rot @ p_loc))
            g_rings.append(ring)
        for ri in range(len(g_rings) - 1):
            r0, r1 = g_rings[ri], g_rings[ri + 1]
            rv0 = [0.93, 0.68, 0.40, 0.16][ri]
            rv1 = [0.93, 0.68, 0.40, 0.16][ri + 1]
            for i in range(segs):
                j = (i + 1) % segs
                f = bm_l.faces.new((r0[i], r0[j], r1[j], r1[i]))
                f.material_index = 2
                ai, aj = 2.0 * math.pi * i / segs, 2.0 * math.pi * j / segs
                uvs = [
                    (0.5 + 0.48 * rv0 * math.cos(ai), 0.5 + 0.48 * rv0 * math.sin(ai)),
                    (0.5 + 0.48 * rv0 * math.cos(aj), 0.5 + 0.48 * rv0 * math.sin(aj)),
                    (0.5 + 0.48 * rv1 * math.cos(aj), 0.5 + 0.48 * rv1 * math.sin(aj)),
                    (0.5 + 0.48 * rv1 * math.cos(ai), 0.5 + 0.48 * rv1 * math.sin(ai)),
                ]
                for lp, uv in zip(f.loops, uvs):
                    lp[uv_l].uv = uv
        vc = bm_l.verts.new(Vector((lx, ly, lz)) + rot @ Vector((0, 0.0015, 0)))
        for i in range(segs):
            j = (i + 1) % segs
            f = bm_l.faces.new((g_rings[-1][i], g_rings[-1][j], vc))
            f.material_index = 2
            ai, aj = 2.0 * math.pi * i / segs, 2.0 * math.pi * j / segs
            for lp, uv in zip(f.loops, [
                (0.5 + 0.08 * math.cos(ai), 0.5 + 0.08 * math.sin(ai)),
                (0.5 + 0.08 * math.cos(aj), 0.5 + 0.08 * math.sin(aj)),
                (0.5, 0.5),
            ]):
                lp[uv_l].uv = uv

    # Tiny center proximity sensor between lenses
    add_pill_patch(bm_l, Vector((0.0, 0.0012, 0.0145)), Vector((0, 1, 0)), Vector((1, 0, 0)), 0.0085, 0.0032, 0.0012, segs_end=5, mat_frame=1, mat_face=0)

    finish_bm_object(bm_l, "Visor_PancakeLenses", col, [mats["lens_bezel"], mats["baffle_matte"], mats["pancake_lens"]])


# ---------------------------------------------------------------------------
# Sub-assembly 2: Unibody Satin Slate-Titanium Brow Band & Flat Side Arms
# ---------------------------------------------------------------------------
def build_brow_and_arms(col: bpy.types.Collection, mats: dict[str, bpy.types.Material]) -> None:
    """Class-A seamless ruled-surface magnesium-aluminum unibody arch sweeping from
    the right flat side arm around the upper visor brow crown to the left flat side arm
    (matches ref_hero_crop, ref_table_crop, ref_split_crop, and ref_bag with zero kink!)."""
    bm = bmesh.new()
    uv = bm.loops.layers.uv.new("UVMap")

    # Define two smooth 3D outer boundary rails (right arm tip -> brow -> left arm tip):
    #   p_front: bottom edge of side arm -> upper front visor glass rim -> bottom edge of left arm
    #   p_rear:  top edge of side arm    -> rear edge of top brow deck  -> top edge of left arm
    n_arm = 18
    n_brow = 48
    p_front: list[Vector] = []
    p_rear: list[Vector] = []

    def arm_x(side: float, t: float) -> float:
        # t=0 at temple bend (y=0.004), t=1 at rear arm tip (y=0.070)
        return side * (0.0862 + 0.0042 * (t ** 0.85))

    def brow_front(u: float) -> Vector:
        # u in [-1, 1]: angle pi (right temple) -> pi/2 (top center) -> 0 (left temple)
        ang = math.pi * 0.5 * (1.0 - u)
        ox, oz = visor_outline_xz(ang)
        fy = visor_front_y(ox, oz, 0.99)
        return Vector((ox * 1.012, fy - 0.0004, oz + 0.0012))

    def brow_rear(u: float) -> Vector:
        # Smooth curved rear edge of the top brow deck meeting the forehead dome pad
        su = abs(u)
        ang = math.pi * 0.5 * (1.0 - u)
        ex = math.cos(ang)
        x = 0.0862 * math.copysign(abs(ex) ** 0.82, ex)
        y = -0.0105 + 0.0225 * (0.52 * (su ** 2) + 0.48 * (su ** 4))
        z = 0.0422 - 0.0122 * (0.45 * (su ** 2) + 0.55 * (su ** 3.6))
        return Vector((x, y, z))

    # Right arm (-X): t goes 1.0 -> 0.0 (excluding overlap at t=0)
    for i in range(n_arm):
        t = 1.0 - i / n_arm
        y = 0.0045 + 0.0655 * t
        x = arm_x(-1.0, t)
        p_front.append(Vector((x, y, 0.0065 - 0.0028 * t)))
        p_rear.append(Vector((x, y + 0.006 * (1.0 - t), 0.0300 - 0.0048 * t)))

    # Top brow arch: u goes -1.0 -> +1.0
    for i in range(n_brow + 1):
        u = -1.0 + 2.0 * i / n_brow
        p_front.append(brow_front(u))
        p_rear.append(brow_rear(u))

    # Left arm (+X): t goes 0.0 -> 1.0 (excluding overlap at t=0)
    for i in range(1, n_arm + 1):
        t = i / n_arm
        y = 0.0045 + 0.0655 * t
        x = arm_x(1.0, t)
        p_front.append(Vector((x, y, 0.0065 - 0.0028 * t)))
        p_rear.append(Vector((x, y + 0.006 * (1.0 - t), 0.0300 - 0.0048 * t)))

    # Smooth the temple junction zones only (preserves crisp flat straight arm tips & crown!)
    n_tot = len(p_front)
    for _ in range(4):
        nf = p_front[:]
        nr = p_rear[:]
        for i in range(1, n_tot - 1):
            d_junc = min(abs(i - n_arm), abs(i - (n_arm + n_brow)))
            if d_junc <= 10:
                w = 0.34 * (1.0 - d_junc / 11.0)
                nf[i] = p_front[i] * (1.0 - 2.0 * w) + (p_front[i - 1] + p_front[i + 1]) * w
                nr[i] = p_rear[i] * (1.0 - 2.0 * w) + (p_rear[i - 1] + p_rear[i + 1]) * w
        p_front, p_rear = nf, nr

    # Build closed chamfered-band cross-sections from (p_front, p_rear)
    thick = 0.0046
    ch = 0.00095
    # Profile coords: (s_frac in [0=rear, 1=front], dn_outward from mid-surface)
    prof = [
        (0.035, thick * 0.5),
        (0.25, thick * 0.5 + 0.0007),
        (0.50, thick * 0.5 + 0.0010),  # gentle Class-A convex crown roll
        (0.75, thick * 0.5 + 0.0007),
        (0.965, thick * 0.5),
        (1.00, thick * 0.5 - ch),
        (1.00, -thick * 0.5 + ch),
        (0.965, -thick * 0.5),
        (0.035, -thick * 0.5),
        (0.00, -thick * 0.5 + ch),
        (0.00, thick * 0.5 - ch),
    ]
    m = len(prof)
    rings = []
    arc = 0.0
    for i in range(n_tot):
        mid = 0.5 * (p_front[i] + p_rear[i])
        if i > 0:
            arc += (mid - 0.5 * (p_front[i - 1] + p_rear[i - 1])).length
        span_v = p_front[i] - p_rear[i]
        tang = (0.5 * (p_front[min(n_tot - 1, i + 1)] + p_rear[min(n_tot - 1, i + 1)])
                - 0.5 * (p_front[max(0, i - 1)] + p_rear[max(0, i - 1)])).normalized()
        # Check orientation: right arm tang=(0,-1,0), span=(0,0,-1) -> tang x span = (1,0,0), so - = (-1,0,0) outward!
        # Center brow tang=(1,0,0), span=(0,-1,0) -> tang x span = (0,0,-1), so - = (0,0,+1) outward!
        out_n = span_v.cross(tang).normalized()
        ring = []
        for sf, dn in prof:
            base_p = p_rear[i].lerp(p_front[i], sf)
            ring.append(bm.verts.new(base_p + out_n * (dn - thick * 0.42)))
        rings.append((ring, arc, mid, out_n))

    for ri in range(n_tot - 1):
        r0, u0, _, _ = rings[ri]
        r1, u1, _, _ = rings[ri + 1]
        for k in range(m):
            j = (k + 1) % m
            f = bm.faces.new((r0[k], r1[k], r1[j], r0[j]))
            for lp, (uu, vv) in zip(f.loops, [
                (u0 * 4.0, k / m), (u1 * 4.0, k / m), (u1 * 4.0, (k + 1) / m), (u0 * 4.0, (k + 1) / m)
            ]):
                lp[uv].uv = (uu, vv)

    bm.faces.new(list(reversed(rings[0][0])))
    bm.faces.new(rings[-1][0])
    finish_bm_object(bm, "Frame_BrowAndArms", col, mats["frame_titanium"])

    # --- 2B. Top-center recessed cooling exhaust vent on the metallic brow deck (ref_card_bag / ref_bag) ---
    c_idx = n_arm + n_brow // 2
    _, _, cmid, cn = rings[c_idx]
    bm_v = bmesh.new()
    uv_v = bm_v.loops.layers.uv.new("UVMap")
    add_pill_patch(bm_v, cmid + cn * 0.0014, cn, Vector((1, 0, 0)), 0.029, 0.0048, 0.0011, segs_end=7, mat_frame=0, mat_face=1, uv_layer=uv_v)
    finish_bm_object(bm_v, "Frame_TopVent", col, [mats["chassis_dark"], mats["vent_grille"]])

    # --- 2C. Symmetrical outer round metallic discs + top-edge slim buttons ---
    bm_d = bmesh.new()
    for side in (-1.0, 1.0):
        t = 0.72
        y = 0.0045 + 0.0655 * t
        x = arm_x(side, t) + side * 0.0012
        z = 0.0160 - 0.0020 * t
        out_n = Vector((side, -0.05 * (1.0 - t), 0.0)).normalized()
        add_beveled_disc(
            bm_d,
            Vector((x, y, z)),
            out_n,
            radius=0.0068,
            height=0.0052,
            bevel=0.0014,
            segs=20,
            mat_idx=0,
            collar_r=0.0074,
            collar_h=0.0010,
            collar_mat=1,
        )

    # Right arm (-X): two slim top-edge raised buttons (ref_hero_crop / ref_table_crop)
    for t_btn, blen in [(0.34, 0.0095), (0.55, 0.0095)]:
        y = 0.0045 + 0.0655 * t_btn
        x = arm_x(-1.0, t_btn) + 0.0019
        z_top = 0.0300 - 0.0048 * t_btn
        add_pill_patch(bm_d, Vector((x, y, z_top + 0.0005)), Vector((0, 0, 1)), Vector((0, 1, 0)), blen, 0.0024, 0.0014, segs_end=5, mat_frame=0, mat_face=0)

    # Left arm (+X): one slim top-edge button (ref_bag)
    t_btn = 0.40
    y = 0.0045 + 0.0655 * t_btn
    x = arm_x(1.0, t_btn) - 0.0019
    z_top = 0.0300 - 0.0048 * t_btn
    add_pill_patch(bm_d, Vector((x, y, z_top + 0.0005)), Vector((0, 0, 1)), Vector((0, 1, 0)), 0.0135, 0.0024, 0.0014, segs_end=5, mat_frame=0, mat_face=0)

    finish_bm_object(bm_d, "Frame_ButtonsAndDiscs", col, [mats["frame_disc"], mats["chassis_dark"]])


# ---------------------------------------------------------------------------
# Sub-assembly 3: Signature Elevated 3D-Knitted Dome Forehead Cushion
# ---------------------------------------------------------------------------
def build_forehead_pad(col: bpy.types.Collection, mats: dict[str, bpy.types.Material]) -> None:
    """Large dome-arched halo brow cushion sweeping up & back from the metallic brow
    (ref_hero_crop, ref_split_crop, ref_table_crop, ref_devon_crop, ref_bag)."""
    bm = bmesh.new()
    uv = bm.loops.layers.uv.new("UVMap")

    nu = 36  # across forehead left-to-right
    nv = 18  # closed loop around pillow cross-section (front knit -> top -> rear smooth foam -> underside)

    # Cross-section loop parameter phi in [0, 2*pi):
    #   phi=0: top apex of pad
    #   phi=pi/2: rear/inner forehead face (smooth foam!)
    #   phi=pi: bottom edge (tucked behind visor brow)
    #   phi=3pi/2: front/outer face (3D knitted mesh!)
    rings = []
    for iu in range(nu + 1):
        u = -1.0 + 2.0 * iu / nu
        su = abs(u)
        # Dome arch envelope (smooth rounded sides tapering softly down behind metallic brow)
        arch = math.sqrt(max(0.0, 1.0 - (su ** 2.35)))
        end_taper = 0.22 + 0.78 * (arch ** 0.72)

        x = 0.070 * u
        # Horizontal forehead wrap curve (concave toward rear/+Y)
        y_base = -0.007 + 0.032 * (0.58 * (su ** 2) + 0.42 * (su ** 4))
        z_base = 0.031 - 0.014 * (su ** 2.1)

        # Span along the upward-backward ~47° inclination (matches ref_hero_crop / ref_table_crop!)
        span = 0.050 * end_taper
        thick = 0.0195 * (0.45 + 0.55 * end_taper)

        # Spine center of pillow cross-section
        tilt_up = Vector((-0.18 * u, 0.72, 0.68)).normalized()
        out_fwd = Vector((0.36 * u, -0.68, 0.64)).normalized()
        out_fwd = (out_fwd - tilt_up * out_fwd.dot(tilt_up)).normalized()

        # Tuck start firmly behind metallic brow deck so zero gap from any angle
        p_mid = Vector((x, y_base - 0.002, z_base - 0.002)) + tilt_up * (span * 0.44) + out_fwd * (-0.001)

        ring = []
        for iv in range(nv):
            phi = 2.0 * math.pi * iv / nv
            cp = math.cos(phi)  # +1 top crown, -1 bottom tuck
            sp = math.sin(phi)  # +1 rear foam face, -1 front knit face
            # Rounded stadium/cushion profile (fuller front dome, plump smooth rear rim)
            d_span = (span * 0.52) * math.copysign(abs(cp) ** 0.80, cp)
            if sp < 0:
                # Convex outer knitted mesh shell
                d_fwd = (thick * 0.54) * ((-sp) ** 0.72)
            else:
                # Plump smooth rear cushion rim slightly flatter against forehead
                d_fwd = -(thick * 0.50) * (sp ** 0.62)
                # Subtle proud rolled rim bead around transition (sp ~ 0.45, |cp| ~ 0.85)
                rim = math.exp(-((sp - 0.50) / 0.25) ** 2) * (abs(cp) ** 1.4)
                d_fwd -= 0.0012 * rim

            p = p_mid + tilt_up * d_span + out_fwd * d_fwd
            ring.append(bm.verts.new(p))
        rings.append((ring, u))

    # Mat 0 = brow_knit (outer front convex shell), Mat 1 = brow_foam (rear inner cushion & rolled rim)
    for iu in range(nu):
        r0, u0 = rings[iu]
        r1, u1 = rings[iu + 1]
        for iv in range(nv):
            jv = (iv + 1) % nv
            phi_mid = 2.0 * math.pi * (iv + 0.5) / nv
            # phi in [0.18*pi, 0.88*pi] is rear/inner smooth foam cushion + rolled edge (matches ref_hero_crop!)
            mi = 1 if (0.16 * math.pi <= phi_mid <= 0.88 * math.pi) else 0
            f = bm.faces.new((r0[iv], r1[iv], r1[jv], r0[jv]))
            f.material_index = mi
            v0 = iv / nv
            v1 = (iv + 1) / nv
            for lp, (uu, vv) in zip(f.loops, [
                ((u0 + 1.0) * 0.5, v0),
                ((u1 + 1.0) * 0.5, v0),
                ((u1 + 1.0) * 0.5, v1),
                ((u0 + 1.0) * 0.5, v1),
            ]):
                lp[uv].uv = (uu, vv)

    # Cap left and right tucked ends smoothly with rounded end-domes
    for end_idx, sign in [(0, -1.0), (-1, 1.0)]:
        ring = rings[end_idx][0]
        c = sum((v.co for v in ring), Vector()) / len(ring) + Vector((sign * 0.0025, 0.001, -0.002))
        vc = bm.verts.new(c)
        for iv in range(nv):
            jv = (iv + 1) % nv
            f = bm.faces.new((ring[jv], ring[iv], vc) if sign > 0 else (ring[iv], ring[jv], vc))
            f.material_index = 1

    finish_bm_object(bm, "Forehead_DomePad", col, [mats["brow_knit"], mats["brow_foam"]])


# ---------------------------------------------------------------------------
# Sub-assembly 4: Soft 3D-Knitted Ribbed Rear Strap, Sleeves, Fit Dial & Cable
# ---------------------------------------------------------------------------
def strap_centerline(t: float) -> tuple[Vector, Vector, float, float]:
    """Parametric wearable U-curve for the rear knit strap, t in [-1, 1].
    t=-1: right arm sleeve (-X), t=0: rear center occiput (+Y), t=+1: left arm sleeve (+X).
    Returns (pos, out_normal_xy, z_top, z_bot)."""
    # Angle phi in [-pi/2, +pi/2]: -pi/2 right, 0 rear, +pi/2 left
    ang = t * math.pi * 0.5
    sa = math.sin(ang)
    ca = math.cos(ang)
    # Super-ellipse wrap around a realistic adult head (ref_vrcompare / ref_bag)
    sx = math.copysign(abs(sa) ** 0.78, sa)
    cy = ca ** 0.88
    x = 0.0895 * sx
    y = 0.088 + 0.081 * cy  # sleeves at y=0.088, rear apex at y=0.169 (total depth ~201 mm!)

    # Ergonomic vertical contour (ref_vrcompare.jpg):
    # Front sleeves: z in [-0.003, +0.029] (32 mm)
    # Rear center occiput: flares gently wider & lower z in [-0.025, +0.028] (53 mm)
    s_abs = abs(t)
    w_rear = 1.0 - smoothstep(0.0, 0.92, s_abs)
    z_top = 0.0285 - 0.0035 * math.sin(math.pi * s_abs) + 0.0005 * w_rear
    z_bot = -0.0035 - 0.0215 * (w_rear ** 0.85)
    z_mid = 0.5 * (z_top + z_bot)

    out_n = Vector((sx / 0.0895, cy / 0.081, 0.0)).normalized()
    return Vector((x, y, z_mid)), out_n, z_top, z_bot


def build_strap_and_cable(col: bpy.types.Collection, mats: dict[str, bpy.types.Material]) -> None:
    # --- 4A. Contoured 3D-knitted ribbed rear strap band + top/bottom woven piping ---
    bm = bmesh.new()
    uv = bm.loops.layers.uv.new("UVMap")

    nt = 64  # high resolution along arc for silky curvature & subtle geometric ribs
    # Mat 0 = strap_outer, Mat 1 = strap_inner, Mat 2 = strap_piping
    # Cross-section loop (14 points): (dn_outward, v_frac in [-0.5, 0.5])
    # Top piping bead around +0.5, bottom piping bead around -0.5
    sec = [
        (0.0000, 0.515, 2),   # top bead crest (sleek tight woven piping)
        (0.0020, 0.502, 2),
        (0.0030, 0.468, 2),
        (0.0031, 0.28, 0),    # outer face
        (0.0034, 0.00, 0),    # outer mid (slightly plump)
        (0.0031, -0.28, 0),
        (0.0030, -0.468, 2),  # bottom outer bead base
        (0.0020, -0.502, 2),
        (0.0000, -0.515, 2),  # bottom bead crest
        (-0.0020, -0.502, 2),
        (-0.0033, -0.465, 2),
        (-0.0039, -0.25, 1),  # inner plush ribbed face
        (-0.0044, 0.00, 1),
        (-0.0039, 0.25, 1),
        (-0.0033, 0.465, 2),
        (-0.0020, 0.502, 2),
    ]
    ns = len(sec)
    rings = []
    arc = 0.0
    prev_p = None
    for it in range(nt + 1):
        t = -1.0 + 2.0 * it / nt
        pos, out_n, z_top, z_bot = strap_centerline(t)
        h = z_top - z_bot
        if prev_p is not None:
            arc += (pos - prev_p).length
        prev_p = pos
        # Slight ergonomic inward cant at top of rear occipital wrap
        cant = 0.14 * (1.0 - abs(t))
        up_v = (Vector((0, 0, 1)) - out_n * cant).normalized()
        # Subtle geometric vertical pillow rib modulation on inner & outer faces
        rib_wave = 0.00045 * math.sin(2.0 * math.pi * (it / nt) * 48.0)

        ring = []
        for dn, vf, _ in sec:
            # Don't ripple the smooth woven piping edge
            is_piping = abs(vf) > 0.455
            rw = 0.0 if is_piping else (rib_wave if dn > 0 else -rib_wave * 1.35)
            p = pos + out_n * (dn + rw) + up_v * (vf * h)
            ring.append(bm.verts.new(p))
        rings.append((ring, arc))

    total_arc = rings[-1][1]
    for it in range(nt):
        r0, a0 = rings[it]
        r1, a1 = rings[it + 1]
        u0 = a0 / total_arc
        u1 = a1 / total_arc
        for i in range(ns):
            j = (i + 1) % ns
            mi = sec[i][2] if sec[i][2] == sec[j][2] else (2 if 2 in (sec[i][2], sec[j][2]) else sec[i][2])
            f = bm.faces.new((r0[i], r1[i], r1[j], r0[j]))
            f.material_index = mi
            v0 = sec[i][1] + 0.5
            v1 = sec[j][1] + 0.5
            for lp, (uu, vv) in zip(f.loops, [(u0, v0), (u1, v0), (u1, v1), (u0, v1)]):
                lp[uv].uv = (uu, vv)

    bm.faces.new(list(reversed(rings[0][0])))
    bm.faces.new(rings[-1][0])
    finish_bm_object(bm, "Strap_KnittedBand", col, [mats["strap_outer"], mats["strap_inner"], mats["strap_piping"]])

    # --- 4B. Front woven fabric attachment sleeves slipping onto metallic side arms (ref_vrcompare / ref_bag) ---
    bm_sl = bmesh.new()
    uv_sl = bm_sl.loops.layers.uv.new("UVMap")
    for side in (-1.0, 1.0):
        # Sleeve spans y in [0.065, 0.097] (32 mm long), wrapping cleanly around arm end & strap start
        ny = 10
        s_rings = []
        for iy in range(ny + 1):
            ty = iy / ny
            y = 0.065 + 0.032 * ty
            x = side * (0.0888 + 0.0012 * ty)
            z_mid = 0.0130
            # Soft rounded front/rear sleeve shoulder bevel
            bulge = 1.0 - 0.14 * ((ty * 2.0 - 1.0) ** 4)
            hh = 0.0168 * bulge  # 33.6 mm tall
            ht = 0.0048 * bulge  # 9.6 mm thick
            ring = []
            for k in range(16):
                a = 2.0 * math.pi * k / 16.0
                ca, sa = math.cos(a), math.sin(a)
                dx = math.copysign(abs(ca) ** 0.55, ca) * ht
                dz = math.copysign(abs(sa) ** 0.55, sa) * hh
                ring.append(bm_sl.verts.new((x + dx, y, z_mid + dz)))
            s_rings.append((ring, ty))

        for iy in range(ny):
            r0, ty0 = s_rings[iy]
            r1, ty1 = s_rings[iy + 1]
            for k in range(16):
                j = (k + 1) % 16
                f = bm_sl.faces.new((r0[k], r1[k], r1[j], r0[j]))
                f.material_index = 0
                for lp, (uu, vv) in zip(f.loops, [
                    (ty0 * 0.28, k / 16.0 * 0.85), (ty1 * 0.28, k / 16.0 * 0.85),
                    (ty1 * 0.28, (k + 1) / 16.0 * 0.85), (ty0 * 0.28, (k + 1) / 16.0 * 0.85),
                ]):
                    lp[uv_sl].uv = (uu, vv)
        bm_sl.faces.new(list(reversed(s_rings[0][0])))
        bm_sl.faces.new(s_rings[-1][0])

        # Top-edge recessed pill speaker/vent grille on each sleeve (seen in ref_bag.jpg!)
        add_pill_patch(
            bm_sl,
            Vector((side * 0.0894, 0.081, 0.0298)),
            Vector((0, 0, 1)),
            Vector((0, 1, 0)),
            0.0165,
            0.0036,
            0.0010,
            segs_end=6,
            mat_frame=1,
            mat_face=2,
            uv_layer=uv_sl,
        )

    finish_bm_object(bm_sl, "Strap_ArmSleeves", col, [mats["brow_knit"], mats["chassis_dark"], mats["vent_grille"]])

    # --- 4C. Right-side large circular matte fit dial (ref_table_crop.jpg!) ---
    bm_dl = bmesh.new()
    pos_d, out_d, zt_d, zb_d = strap_centerline(-0.68)
    dial_center = pos_d + out_d * 0.0030 + Vector((0, 0, -0.0015))
    # Subtle matte dark mounting base ring + smooth flat beveled circular dial cap (25 mm dia)
    add_beveled_disc(
        bm_dl,
        dial_center,
        out_d,
        radius=0.0124,
        height=0.0050,
        bevel=0.0014,
        segs=32,
        mat_idx=0,
        collar_r=0.0142,
        collar_h=0.0016,
        collar_mat=1,
    )
    finish_bm_object(bm_dl, "Strap_RightFitDial", col, [mats["fit_dial"], mats["strap_piping"]])

    # --- 4D. Subtle centered PICO brand badge on dead-center rear of strap ---
    bm_pg = bmesh.new()
    uv_pg = bm_pg.loops.layers.uv.new("UVMap")
    pos_r, out_r, _, _ = strap_centerline(0.0)
    add_pill_patch(
        bm_pg,
        pos_r + out_r * 0.0038 + Vector((0, 0, 0.002)),
        out_r,
        Vector((-1, 0, 0)),  # readable left-to-right when viewing from rear (+Y)!
        0.024,
        0.0068,
        0.0010,
        segs_end=6,
        mat_frame=0,
        mat_face=1,
        uv_layer=uv_pg,
    )
    finish_bm_object(bm_pg, "Strap_RearPicoBadge", col, [mats["chassis_dark"], mats["pico_badge"]])

    # --- 4E. Left-side braided optical-fiber tether cable (ref_vrcompare / ref_person_crop) ---
    # Exits rear edge of left (+X) outer round metallic disc, hugs left sleeve cleanly rearward,
    # curves smoothly down along left-rear strap and terminates in a tiny sleek titanium clip cap
    # tucked cleanly right behind the lower-left strap edge (no awkward dangling wire in mid-air!).
    ctrl = [
        Vector((0.0928, 0.056, 0.0146)),
        Vector((0.0942, 0.068, 0.0144)),
        Vector((0.0946, 0.088, 0.0130)),
        Vector((0.0925, 0.112, 0.0080)),
        Vector((0.0825, 0.138, -0.0030)),
        Vector((0.0660, 0.156, -0.0135)),
        Vector((0.0480, 0.167, -0.0185)),
    ]

    # Catmull-Rom spline interpolation for silky cable curve
    def eval_catmull(pts, n_sub=8):
        out = []
        m = len(pts)
        for i in range(m - 1):
            p0 = pts[max(0, i - 1)]
            p1 = pts[i]
            p2 = pts[i + 1]
            p3 = pts[min(m - 1, i + 2)]
            for k in range(n_sub):
                t = k / n_sub
                t2, t3 = t * t, t * t * t
                p = 0.5 * (
                    (2 * p1)
                    + (-p0 + p2) * t
                    + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t2
                    + (-p0 + 3 * p1 - 3 * p2 + p3) * t3
                )
                out.append(p)
        out.append(pts[-1])
        return out

    cpts = eval_catmull(ctrl, n_sub=7)
    bm_cb = bmesh.new()
    uv_cb = bm_cb.loops.layers.uv.new("UVMap")
    segs = 10
    r_cab = 0.00175
    c_rings = []
    arc = 0.0
    for i, p in enumerate(cpts):
        if i > 0:
            arc += (p - cpts[i - 1]).length
        tang = (cpts[min(len(cpts) - 1, i + 1)] - cpts[max(0, i - 1)]).normalized()
        ref = Vector((0, 0, 1)) if abs(tang.z) < 0.9 else Vector((1, 0, 0))
        b1 = ref.cross(tang).normalized()
        b2 = tang.cross(b1).normalized()
        # Slightly thicker strain relief at disc exit (first 3 points)
        rr = r_cab * (1.35 if i < 2 else (1.15 if i == 2 else 1.0))
        ring = []
        for k in range(segs):
            a = 2.0 * math.pi * k / segs
            ring.append(bm_cb.verts.new(p + (b1 * math.cos(a) + b2 * math.sin(a)) * rr))
        c_rings.append((ring, arc))

    tot = c_rings[-1][1]
    for i in range(len(c_rings) - 1):
        r0, a0 = c_rings[i]
        r1, a1 = c_rings[i + 1]
        mi = 1 if i < 2 else 0
        for k in range(segs):
            j = (k + 1) % segs
            f = bm_cb.faces.new((r0[k], r0[j], r1[j], r1[k]))
            f.material_index = mi
            for lp, (uu, vv) in zip(f.loops, [
                (k / segs, a0 / tot), ((k + 1) / segs, a0 / tot),
                ((k + 1) / segs, a1 / tot), (k / segs, a1 / tot),
            ]):
                lp[uv_cb].uv = (uu, vv)

    # Tiny sleek titanium end-clip / tether anchor sleeve at rear strap
    end_t = (cpts[-1] - cpts[-2]).normalized()
    add_beveled_disc(bm_cb, cpts[-1] - end_t * 0.002, end_t, 0.0028, 0.0085, 0.0009, segs=16, mat_idx=2)
    # Tiny cable guide clip hugging strap at mid-left
    mid_p = cpts[len(cpts) // 2]
    mid_t = (cpts[len(cpts) // 2 + 1] - cpts[len(cpts) // 2 - 1]).normalized()
    add_beveled_disc(bm_cb, mid_p - mid_t * 0.003, mid_t, 0.0027, 0.0060, 0.0007, segs=14, mat_idx=1)

    finish_bm_object(bm_cb, "Cable_LeftFiber", col, [mats["cable_braid"], mats["chassis_dark"], mats["frame_disc"]])


# ---------------------------------------------------------------------------
# Centering, Studio Setup, Rendering & glTF Export
# ---------------------------------------------------------------------------
def center_collection_and_apply(col: bpy.types.Collection) -> tuple[Vector, Vector]:
    objs = [o for o in col.objects if o.type == "MESH"]
    bpy.context.view_layer.update()
    mins = Vector((1e9, 1e9, 1e9))
    maxs = Vector((-1e9, -1e9, -1e9))
    for o in objs:
        for corner in o.bound_box:
            wc = o.matrix_world @ Vector(corner)
            mins.x = min(mins.x, wc.x)
            mins.y = min(mins.y, wc.y)
            mins.z = min(mins.z, wc.z)
            maxs.x = max(maxs.x, wc.x)
            maxs.y = max(maxs.y, wc.y)
            maxs.z = max(maxs.z, wc.z)
    center = (mins + maxs) * 0.5
    for o in objs:
        o.location -= center
    bpy.ops.object.select_all(action="DESELECT")
    for o in objs:
        o.select_set(True)
    bpy.context.view_layer.objects.active = objs[0]
    bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
    bpy.context.view_layer.update()
    return mins - center, maxs - center


def count_tris(col: bpy.types.Collection) -> int:
    total = 0
    for o in col.objects:
        if o.type == "MESH":
            for p in o.data.polygons:
                total += max(1, len(p.vertices) - 2)
    return total


def add_area_light(col, name, loc, target, energy, size_x, size_y=None, color=(1.0, 1.0, 1.0), spread_deg=75.0):
    ld = bpy.data.lights.new(name=name, type="AREA")
    ld.energy = energy
    ld.color = color
    ld.shape = "RECTANGLE" if size_y is not None else "SQUARE"
    ld.size = size_x
    if size_y is not None:
        ld.size_y = size_y
    if hasattr(ld, "spread"):
        ld.spread = math.radians(spread_deg)
    lo = bpy.data.objects.new(name, ld)
    col.objects.link(lo)
    lo.location = Vector(loc)
    direction = Vector(target) - lo.location
    lo.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()
    return lo


def add_camera(col, name, loc, target, lens=65.0):
    cd = bpy.data.cameras.new(name=name)
    cd.lens = lens
    cd.clip_start = 0.01
    cd.clip_end = 50.0
    co = bpy.data.objects.new(name, cd)
    col.objects.link(co)
    co.location = Vector(loc)
    co.rotation_euler = (Vector(target) - co.location).to_track_quat("-Z", "Y").to_euler()
    return co


def build_studio(studio_col: bpy.types.Collection, bmin_z: float) -> dict[str, bpy.types.Object]:
    # Seamless wide matte dark-graphite floor + soft dome so no harsh horizon corners appear
    bm = bmesh.new()
    bmesh.ops.create_grid(bm, x_segments=4, y_segments=4, size=6.0, matrix=Matrix.Translation((0, 0, bmin_z - 0.001)))
    mat_bg = make_pbr_mat("Studio_Floor", base_color=(0.007, 0.009, 0.013, 1.0), metallic=0.02, roughness=0.84)
    finish_bm_object(bm, "Studio_Backdrop", studio_col, mat_bg)

    # Rich dark studio environment (matches PICO's official dark charcoal product showcase!)
    world = bpy.data.worlds.new("Studio_World")
    bpy.context.scene.world = world
    nt = world.node_tree
    bg = nt.nodes.get("Background")
    if bg:
        bg.inputs["Color"].default_value = (0.018, 0.023, 0.032, 1.0)
        bg.inputs["Strength"].default_value = 0.35

    tgt = (0.0, 0.0, 0.0)
    # Physically calibrated studio softboxes for ~0.85-1.05 m distance (never overexposed!)
    # 1. Tall angled left-front stripbox -> sleek iconic vertical reflection sweep along curved visor cheek!
    add_area_light(studio_col, "Key_StripLeft", (0.58, -0.68, 0.52), tgt, energy=4.8, size_x=0.38, size_y=0.68, color=(0.98, 0.99, 1.0), spread_deg=68.0)
    # 2. Cool slate-blue soft right fill -> reveals satin gunmetal titanium & right cheek visor highlight
    add_area_light(studio_col, "Fill_Right", (-0.82, -0.42, 0.30), tgt, energy=2.8, size_x=0.58, size_y=0.45, color=(0.82, 0.91, 1.0), spread_deg=85.0)
    # 3. Crisp overhead-rear rim -> traces the knitted forehead dome & rear knit strap silhouette
    add_area_light(studio_col, "Rim_TopRear", (0.35, 0.78, 0.54), tgt, energy=5.2, size_x=0.72, size_y=0.22, color=(0.92, 0.96, 1.0), spread_deg=62.0)
    # 4. Gentle rear-right fill -> illuminates fit dial, ribbed strap & interior lenses cleanly
    add_area_light(studio_col, "Fill_RearRight", (-0.65, 0.72, 0.28), tgt, energy=2.6, size_x=0.55, size_y=0.42, color=(0.92, 0.95, 1.0), spread_deg=88.0)
    # 5. Subtle low front fill -> shows bottom nose arch & intake vents without boxy visor reflection
    lo_b = add_area_light(studio_col, "Bounce_Low", (0.0, -0.82, -0.08), tgt, energy=0.55, size_x=0.60, size_y=0.22, color=(0.96, 0.96, 1.0), spread_deg=95.0)
    lo_b.visible_glossy = False

    cams = {
        # Generously framed 3/4 hero matching ref_vrcompare (front-left of headset)
        "hero_3q": add_camera(studio_col, "Cam_Hero3Q", (0.36, -0.44, 0.125), (0.0, 0.008, 0.002), lens=58.0),
        # Front straight-on matching ref_split_crop
        "front": add_camera(studio_col, "Cam_Front", (0.0, -0.50, 0.025), (0.0, 0.0, 0.002), lens=62.0),
        # Right 3/4 matching ref_table_crop (right fit dial & dual top-edge buttons)
        "side_right": add_camera(studio_col, "Cam_SideRight", (-0.48, -0.14, 0.075), (0.0, 0.006, 0.002), lens=58.0),
        # Left side showing cable & knitted sleeve
        "side_left": add_camera(studio_col, "Cam_SideLeft", (0.48, -0.10, 0.075), (0.0, 0.006, 0.002), lens=58.0),
        # Rear 3/4 showing ribbed strap, PICO badge, right dial & interior pancake lenses
        "rear_3q": add_camera(studio_col, "Cam_Rear3Q", (-0.36, 0.42, 0.185), (0.0, -0.01, 0.0), lens=56.0),
        # Elevated rear-down angle peering cleanly over the strap into twin pancake lenses (ref_devon_crop!)
        "inside": add_camera(studio_col, "Cam_Inside", (0.0, 0.34, 0.195), (0.0, -0.045, -0.008), lens=56.0),
    }
    bpy.context.scene.camera = cams["hero_3q"]
    return cams


def configure_render_and_viewport(samples: int = 48) -> None:
    scene = bpy.context.scene
    scene.unit_settings.system = "METRIC"
    scene.unit_settings.scale_length = 1.0

    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.samples = samples
    scene.cycles.use_adaptive_sampling = True
    scene.cycles.adaptive_threshold = 0.025
    scene.cycles.use_denoising = True
    try:
        scene.cycles.denoiser = "OPENIMAGEDENOISE"
    except Exception:
        pass
    scene.cycles.max_bounces = 6
    scene.cycles.diffuse_bounces = 3
    scene.cycles.glossy_bounces = 3
    scene.cycles.transparent_max_bounces = 8

    vs = scene.view_settings
    vs.view_transform = "AgX"
    try:
        vs.look = "AgX - Medium High Contrast"
    except Exception:
        vs.look = "None"
    vs.exposure = -0.15
    vs.gamma = 1.0

    for screen in bpy.data.screens:
        for area in screen.areas:
            if area.type == "VIEW_3D":
                for space in area.spaces:
                    if space.type == "VIEW_3D":
                        space.shading.type = "MATERIAL"
                        space.shading.use_scene_lights = True
                        space.shading.use_scene_world = True
                        space.region_3d.view_perspective = "CAMERA"


def ensure_box_uvs_for_textured_meshes(col: bpy.types.Collection, scale: float = 12.0) -> None:
    """Guarantee every mesh referencing an image-textured material has a valid UVMap.

    Blender 5.x's glTF exporter duplicates materials and emits invalid `"texCoord": -1`
    when a mesh with a textured material lacks `TEXCOORD_0` (rejected by PICO OS 6's
    strict uint parser).
    """
    for o in col.objects:
        if o.type != "MESH" or o.data.uv_layers:
            continue
        needs_uv = False
        for mat in o.data.materials:
            if mat and mat.use_nodes and mat.node_tree:
                if any(n.type == "TEX_IMAGE" for n in mat.node_tree.nodes):
                    needs_uv = True
                    break
        if not needs_uv:
            continue
        bm = bmesh.new()
        bm.from_mesh(o.data)
        bm.normal_update()
        uv_layer = bm.loops.layers.uv.new("UVMap")
        for f in bm.faces:
            ax, ay, az = abs(f.normal.x), abs(f.normal.y), abs(f.normal.z)
            for loop in f.loops:
                co = loop.vert.co
                if az >= ax and az >= ay:
                    loop[uv_layer].uv = (co.x * scale, co.y * scale)
                elif ax >= ay:
                    loop[uv_layer].uv = (co.y * scale, co.z * scale)
                else:
                    loop[uv_layer].uv = (co.x * scale, co.z * scale)
        bm.to_mesh(o.data)
        bm.free()
        o.data.update()
        print(f"[PICO Space Pro] Added triplanar UVMap to {o.name}")


def bake_uv_scales_into_meshes(col: bpy.types.Collection) -> None:
    """Multiply UV coordinates by each material's Mapping scale and drop Mapping nodes
    so exported glTF has `extensionsRequired: []` (no KHR_texture_transform required)."""
    ensure_box_uvs_for_textured_meshes(col)
    mat_scales: dict[bpy.types.Material, tuple[float, float]] = {}
    for o in col.objects:
        if o.type != "MESH":
            continue
        for mat in o.data.materials:
            if mat is None or mat in mat_scales:
                continue
            nt = mat.node_tree
            mp = next((n for n in nt.nodes if n.type == "MAPPING"), None)
            if mp is not None:
                sc = mp.inputs["Scale"].default_value
                mat_scales[mat] = (float(sc[0]), float(sc[1]))
    # Apply scale per-polygon matching its material's Mapping scale (each polygon uses one material)
    for o in col.objects:
        if o.type != "MESH" or not o.data.uv_layers:
            continue
        uv_data = o.data.uv_layers.active.data
        for poly in o.data.polygons:
            if poly.material_index < len(o.data.materials):
                mat = o.data.materials[poly.material_index]
                if mat in mat_scales:
                    su, sv = mat_scales[mat]
                    for li in poly.loop_indices:
                        u, v = uv_data[li].uv
                        uv_data[li].uv = (u * su, v * sv)
    # Remove TexCoord + Mapping nodes so textures read UV directly
    for mat in mat_scales:
        nt = mat.node_tree
        for n in list(nt.nodes):
            if n.type in ("MAPPING", "TEX_COORD"):
                nt.nodes.remove(n)


def export_glb(col: bpy.types.Collection, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.object.select_all(action="DESELECT")
    for o in col.objects:
        if o.type == "MESH":
            o.select_set(True)
    bpy.ops.export_scene.gltf(
        filepath=str(out_path),
        export_format="GLB",
        use_selection=True,
        export_apply=True,
        export_yup=True,
        export_materials="EXPORT",
        export_lights=False,
        export_cameras=False,
    )
    # Verify strict glTF 2.0 uint texCoord & required TEXCOORD_N attributes
    raw = out_path.read_bytes()
    jlen, _ = struct.unpack_from("<I4s", raw, 12)
    j = json.loads(raw[20 : 20 + jlen].decode("utf-8"))
    for mi, mat in enumerate(j.get("materials", [])):
        pbr = mat.get("pbrMetallicRoughness", {})
        for key in ("baseColorTexture", "metallicRoughnessTexture", "normalTexture", "occlusionTexture", "emissiveTexture"):
            ti = pbr.get(key) if key in pbr else mat.get(key)
            if isinstance(ti, dict) and "texCoord" in ti:
                tc = ti["texCoord"]
                assert isinstance(tc, int) and not isinstance(tc, bool) and tc >= 0, (
                    f"Invalid texCoord={tc!r} in materials[{mi}] ({mat.get('name')}).{key}"
                )


def render_view(cam, out_path: Path, width: int, height: int) -> None:
    scene = bpy.context.scene
    scene.camera = cam
    scene.render.resolution_x = width
    scene.render.resolution_y = height
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.compression = 15
    scene.render.filepath = str(out_path)
    bpy.ops.render.render(write_still=True)


def clear_scene() -> None:
    bpy.ops.wm.read_factory_settings(use_empty=True)


def parse_args():
    argv = sys.argv
    if "--" in argv:
        argv = argv[argv.index("--") + 1 :]
    else:
        argv = []
    p = argparse.ArgumentParser()
    p.add_argument("--render-dir", type=str, default="")
    p.add_argument("--samples", type=int, default=48)
    p.add_argument("--skip-render", action="store_true")
    return p.parse_args(argv)


def main() -> None:
    args = parse_args()
    clear_scene()

    # Keep default viewport layout only when factory_settings not empty; add a clean scene
    scene = bpy.context.scene
    scene.unit_settings.system = "METRIC"
    scene.unit_settings.scale_length = 1.0

    # Reload default startup minus default objects so 3D viewport screen exists for MATERIAL shading preview
    bpy.ops.wm.read_factory_settings()
    for obj in list(bpy.data.objects):
        bpy.data.objects.remove(obj, do_unlink=True)
    for col in list(bpy.data.collections):
        bpy.data.collections.remove(col)

    root_col = bpy.data.collections.new("PicoSpacePro")
    studio_col = bpy.data.collections.new("Studio")
    bpy.context.scene.collection.children.link(root_col)
    bpy.context.scene.collection.children.link(studio_col)

    tex = generate_textures()
    mats = build_materials(tex)

    build_visor_assembly(root_col, mats)
    build_brow_and_arms(root_col, mats)
    build_forehead_pad(root_col, mats)
    build_strap_and_cable(root_col, mats)

    bmin, bmax = center_collection_and_apply(root_col)
    bake_uv_scales_into_meshes(root_col)
    tris = count_tris(root_col)
    size = bmax - bmin
    print(f"[PICO Space Pro] Blender bounds: min={tuple(round(v,4) for v in bmin)}, max={tuple(round(v,4) for v in bmax)}")
    print(f"[PICO Space Pro] Blender size (X,Y,Z): {size.x:.4f} x {size.y:.4f} x {size.z:.4f} m")
    print(f"[PICO Space Pro] glTF Y-up size (X,Y,Z): {size.x:.4f} x {size.z:.4f} x {size.y:.4f} m  (front visor faces +Z)")
    print(f"[PICO Space Pro] Total triangles: {tris}")
    for o in root_col.objects:
        if o.type == "MESH":
            ot = sum(max(1, len(p.vertices) - 2) for p in o.data.polygons)
            print(f"  - {o.name}: {ot} tris")

    cams = build_studio(studio_col, bmin.z)
    configure_render_and_viewport(samples=args.samples)

    bpy.ops.file.pack_all()
    BLEND_OUT.parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.wm.save_as_mainfile(filepath=str(BLEND_OUT))
    blend1 = Path(str(BLEND_OUT) + "1")
    if blend1.exists():
        blend1.unlink()

    export_glb(root_col, GLB_OUT)
    print(f"[PICO Space Pro] Saved {BLEND_OUT} ({BLEND_OUT.stat().st_size // 1024} KB)")
    print(f"[PICO Space Pro] Exported {GLB_OUT} ({GLB_OUT.stat().st_size // 1024} KB)")

    if args.render_dir and not args.skip_render:
        rdir = Path(args.render_dir)
        rdir.mkdir(parents=True, exist_ok=True)
        render_view(cams["hero_3q"], rdir / "pico_headset_3q.png", 960, 680)
        # Render raw front, right side, rear 3/4 for composite critique sheet
        render_view(cams["front"], rdir / "tmp_front.png", 640, 480)
        render_view(cams["side_right"], rdir / "tmp_side_right.png", 640, 480)
        render_view(cams["rear_3q"], rdir / "tmp_rear_3q.png", 640, 480)
        render_view(cams["inside"], rdir / "tmp_inside.png", 640, 480)
        print(f"[PICO Space Pro] Rendered Cycles views into {rdir}")


if __name__ == "__main__":
    main()
