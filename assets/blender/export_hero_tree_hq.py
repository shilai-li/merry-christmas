#!/usr/bin/env python3
"""Self-contained exporter for the luxury HQ Nordmann Fir runtime Christmas tree.

Builds all procedural PBR textures (saved as PNGs under assets/blender/textures/
and packed as standard JPEG/PNG inside the GLBs — never EXT_texture_webp),
sculpts all 4 modular Y-up glTF 2.0 assets, and runs a strict glTF 2.0 validator
compatible with PICO Spatial SDK 6.3.4:

  - app/src/main/assets/models/hero_tree_base.glb
  - app/src/main/assets/models/hero_tree_foliage.glb
  - app/src/main/assets/models/hero_tree_decor.glb
  - app/src/main/assets/models/hero_tree_star.glb

Usage (headless Blender):
  blender --background --python assets/blender/export_hero_tree_hq.py
"""

from __future__ import annotations

import json
import math
import random
import struct
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import bmesh
import bpy
import numpy as np
from mathutils import Matrix, Vector
from mathutils.bvhtree import BVHTree
from PIL import Image, ImageDraw, ImageFilter

REPO_ROOT = Path(__file__).resolve().parents[2]
TEX_DIR = REPO_ROOT / "assets" / "blender" / "textures"
OUT_DIR = REPO_ROOT / "app" / "src" / "main" / "assets" / "models"

OUT_BASE = OUT_DIR / "hero_tree_base.glb"
OUT_FOLIAGE = OUT_DIR / "hero_tree_foliage.glb"
OUT_DECOR = OUT_DIR / "hero_tree_decor.glb"
OUT_STAR = OUT_DIR / "hero_tree_star.glb"

SEED = 20261224
GOLDEN_ANGLE = math.pi * (3.0 - math.sqrt(5.0))  # ~137.508 deg

# Exact tree-local dimensions (meters). Blender Z-up -> glTF Y-up: (x, z, -y).
TRUNK_HEIGHT = 1.900
CROWN_PIVOT_Z = 1.965  # glTF Y of hero_tree_star.glb local origin (0, 0, 0)


# ---------------------------------------------------------------------------
# Scalar / Vector / Color Helpers
# ---------------------------------------------------------------------------

def clamp(x: float, lo: float, hi: float) -> float:
    return lo if x < lo else (hi if x > hi else x)


def lerp(a: float, b: float, t: float) -> float:
    return a + (b - a) * t


def smoothstep(e0: float, e1: float, x: float) -> float:
    if abs(e1 - e0) < 1e-8:
        return 0.0 if x < e0 else 1.0
    t = clamp((x - e0) / (e1 - e0), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def np_smoothstep(e0: float, e1: float, x: np.ndarray) -> np.ndarray:
    if e0 > e1:
        return 1.0 - np_smoothstep(e1, e0, x)
    t = np.clip((x - e0) / max(1e-8, e1 - e0), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def lerp_rgb(c0: Tuple[int, int, int], c1: Tuple[int, int, int], t: float) -> Tuple[int, int, int]:
    t = clamp(t, 0.0, 1.0)
    return (
        int(c0[0] + (c1[0] - c0[0]) * t),
        int(c0[1] + (c1[1] - c0[1]) * t),
        int(c0[2] + (c1[2] - c0[2]) * t),
    )


def jitter_rgb(c: Tuple[int, int, int], rng: random.Random, amt: int) -> Tuple[int, int, int]:
    return (
        int(clamp(c[0] + rng.randint(-amt, amt), 0, 255)),
        int(clamp(c[1] + rng.randint(-amt, amt), 0, 255)),
        int(clamp(c[2] + rng.randint(-amt, amt), 0, 255)),
    )


def srgb_to_linear(c: np.ndarray) -> np.ndarray:
    c = np.clip(c, 0.0, 1.0)
    return np.where(c <= 0.04045, c / 12.92, np.power((c + 0.055) / 1.055, 2.4))


def linear_to_srgb(c: np.ndarray) -> np.ndarray:
    c = np.clip(c, 0.0, 1.0)
    return np.where(c <= 0.0031308, c * 12.92, 1.055 * np.power(c, 1.0 / 2.4) - 0.055)


def orthonormal_frame(tangent: Vector, up_hint: Vector = Vector((0.0, 0.0, 1.0))) -> Tuple[Vector, Vector, Vector]:
    """Return right-handed (right, forward, up) basis with forward == tangent.normalized()."""
    fwd = tangent.normalized()
    if fwd.length_squared < 1e-10:
        fwd = Vector((0.0, 0.0, 1.0))
    hint = up_hint if abs(fwd.dot(up_hint)) < 0.96 else Vector((1.0, 0.0, 0.0))
    right = fwd.cross(hint).normalized()
    up = right.cross(fwd).normalized()
    return right, fwd, up


# ---------------------------------------------------------------------------
# Botanical Silhouette & Shared Surface Functions (Blender Z-up)
# ---------------------------------------------------------------------------

def trunk_center(z: float) -> Vector:
    """Gentle natural trunk sway returning to exact (0, 0) above z = 1.72 for a dead-center star pivot."""
    fade_top = 1.0 - smoothstep(1.38, 1.72, z)
    fade_bot = smoothstep(0.0, 0.25, z)
    amp = fade_top * fade_bot
    return Vector((
        0.0065 * math.sin(z * 2.8 + 0.35) * amp,
        0.0055 * math.cos(z * 2.2 - 0.55) * amp,
        z,
    ))


def branch_radius_profile(z: float) -> float:
    """Graceful lush Nordmann fir branch-tip envelope (meters).

    Plush outer needle sprays add ~0.14–0.17 m beyond the branch tip, giving a rich
    full organic A-line silhouette peaking at ~0.68 m radius near the bottom.
    """
    pts = [
        (0.24, 0.48),
        (0.35, 0.545),
        (0.49, 0.530),
        (0.68, 0.470),
        (0.89, 0.398),
        (1.10, 0.322),
        (1.31, 0.244),
        (1.50, 0.166),
        (1.66, 0.098),
        (1.78, 0.046),
        (1.86, 0.016),
        (1.90, 0.005),
    ]
    if z <= pts[0][0]:
        return pts[0][1]
    if z >= pts[-1][0]:
        return pts[-1][1]
    for i in range(len(pts) - 1):
        z0, r0 = pts[i]
        z1, r1 = pts[i + 1]
        if z0 <= z <= z1:
            t = (z - z0) / (z1 - z0)
            s = t * t * (3.0 - 2.0 * t)
            return lerp(r0, r1, 0.62 * s + 0.38 * t)
    return 0.008


def foliage_outer_radius(z: float) -> float:
    """Approximate visual outer envelope of foliage needles including terminal sprays."""
    t = clamp((z - 0.25) / 1.65, 0.0, 1.0)
    return branch_radius_profile(z) + lerp(0.145, 0.032, t ** 0.90)


def skirt_outer_radius(ang: float) -> float:
    """Softly organic perimeter radius of the draped tree skirt (~0.73–0.77 m)."""
    return (
        0.748
        + 0.014 * math.sin(ang * 5.0 + 0.6)
        + 0.008 * math.cos(ang * 9.0 - 0.9)
        + 0.004 * math.sin(ang * 13.0 + 1.7)
    )


def skirt_height(x: float, y: float) -> float:
    """Smooth height of the softly pleated quilted velvet tree skirt at Blender (x, y)."""
    r = math.hypot(x, y)
    ang = math.atan2(y, x)
    r_max = skirt_outer_radius(ang)
    if r >= r_max:
        return 0.0025
    r_in = 0.205
    u = clamp((r - r_in) / max(1e-5, r_max - r_in), 0.0, 1.0)
    # Multi-harmonic draped velvet folds radiating from the collar
    pleat = (
        0.54 * math.sin(ang * 11.0 + 0.45 + u * 0.85)
        + 0.30 * math.sin(ang * 6.0 - 1.25 - u * 0.55)
        + 0.16 * math.cos(ang * 17.0 + 0.90 + u * 1.20)
    )
    amp = 0.0155 * math.sin(u * math.pi * 0.88 + 0.18) * (1.0 - 0.24 * u)
    # Gentle rise toward collar, soft pillowy drape mid-span, rolled tuck at outer hem
    base = 0.024 * ((1.0 - u) ** 1.35) + 0.0115 * (1.0 - 0.35 * u)
    h = base + pleat * amp
    if u > 0.88:
        t_edge = smoothstep(0.88, 1.0, u)
        # Tiny puffy piping roll just before settling flush to floor
        roll_bump = 0.0035 * math.sin(t_edge * math.pi)
        h = lerp(h, 0.0045, t_edge) + roll_bump
    return max(0.0035, h)


# ---------------------------------------------------------------------------
# Fast Noise & Normal Map Utilities
# ---------------------------------------------------------------------------

def tileable_value_noise(h: int, w: int, fy: int, fx: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    grid = rng.random((fy, fx), dtype=np.float32)
    yy = np.linspace(0.0, fy, h, endpoint=False, dtype=np.float32)
    xx = np.linspace(0.0, fx, w, endpoint=False, dtype=np.float32)
    y0 = np.floor(yy).astype(np.int32) % fy
    x0 = np.floor(xx).astype(np.int32) % fx
    y1 = (y0 + 1) % fy
    x1 = (x0 + 1) % fx
    sy = yy - np.floor(yy)
    sx = xx - np.floor(xx)
    sy = sy * sy * (3.0 - 2.0 * sy)
    sx = sx * sx * (3.0 - 2.0 * sx)
    v00 = grid[np.ix_(y0, x0)]
    v10 = grid[np.ix_(y0, x1)]
    v01 = grid[np.ix_(y1, x0)]
    v11 = grid[np.ix_(y1, x1)]
    v0 = v00 * (1.0 - sx[None, :]) + v10 * sx[None, :]
    v1 = v01 * (1.0 - sx[None, :]) + v11 * sx[None, :]
    return v0 * (1.0 - sy[:, None]) + v1 * sy[:, None]


def tileable_fbm(h: int, w: int, octaves: Sequence[Tuple[int, int, float]], seed: int) -> np.ndarray:
    acc = np.zeros((h, w), dtype=np.float32)
    wsum = 0.0
    for i, (fy, fx, wt) in enumerate(octaves):
        acc += tileable_value_noise(h, w, fy, fx, seed + i * 37) * wt
        wsum += wt
    return acc / max(1e-6, wsum)


def tileable_voronoi_f1(size: int, cells: int, seed: int) -> np.ndarray:
    """Fast periodic Voronoi F1 distance field in [0, 1] for hammered bronze dimples."""
    rng = np.random.default_rng(seed)
    pts_y = rng.random((cells, cells), dtype=np.float32)
    pts_x = rng.random((cells, cells), dtype=np.float32)
    yy = np.linspace(0.0, cells, size, endpoint=False, dtype=np.float32)[:, None]
    xx = np.linspace(0.0, cells, size, endpoint=False, dtype=np.float32)[None, :]
    cy = np.floor(yy).astype(np.int32)
    cx = np.floor(xx).astype(np.int32)
    fy = yy - cy
    fx = xx - cx
    best = np.full((size, size), 9.0, dtype=np.float32)
    for dy in (-1, 0, 1):
        ny = (cy + dy) % cells
        for dx in (-1, 0, 1):
            nx = (cx + dx) % cells
            py = pts_y[ny, nx] + dy
            px = pts_x[ny, nx] + dx
            d2 = (py - fy) ** 2 + (px - fx) ** 2
            best = np.minimum(best, d2)
    return np.clip(np.sqrt(best) / 0.85, 0.0, 1.0)


def height_to_normal_u8(height_f: np.ndarray, strength: float = 2.4, wrap_x: bool = True, wrap_y: bool = True) -> np.ndarray:
    """Convert HxW float height [0..1] to OpenGL/glTF tangent-space RGB normal map (uint8)."""
    hp = height_f.astype(np.float32)
    hp = np.pad(hp, ((1, 1), (0, 0)), mode="wrap" if wrap_y else "edge")
    hp = np.pad(hp, ((0, 0), (1, 1)), mode="wrap" if wrap_x else "edge")
    tl, t, tr = hp[:-2, :-2], hp[:-2, 1:-1], hp[:-2, 2:]
    l, r = hp[1:-1, :-2], hp[1:-1, 2:]
    bl, b, br = hp[2:, :-2], hp[2:, 1:-1], hp[2:, 2:]
    dx = (tr + 2.0 * r + br) - (tl + 2.0 * l + bl)
    dy = (bl + 2.0 * b + br) - (tl + 2.0 * t + tr)
    nx = -dx * strength
    ny = dy * strength  # OpenGL +Y up
    nz = np.ones_like(nx)
    inv_len = 1.0 / np.sqrt(nx * nx + ny * ny + nz * nz + 1e-8)
    n = np.stack([nx * inv_len, ny * inv_len, nz * inv_len], axis=-1)
    return np.clip(np.round((n * 0.5 + 0.5) * 255.0), 0, 255).astype(np.uint8)


def save_master_and_pack(
    tmp_dir: Path,
    stem: str,
    arr_u8: np.ndarray,
    colorspace: str = "sRGB",
    pack_size: Optional[Tuple[int, int]] = None,
    pack_jpeg: bool = False,
    jpeg_quality: int = 90,
) -> bpy.types.Image:
    """Save lossless PNG master to assets/blender/textures/tree_hq_<stem>.png and pack standard PNG/JPEG into Blender."""
    TEX_DIR.mkdir(parents=True, exist_ok=True)
    if arr_u8.ndim == 2:
        pil = Image.fromarray(arr_u8, mode="L")
    elif arr_u8.shape[2] == 3:
        pil = Image.fromarray(arr_u8, mode="RGB")
    else:
        pil = Image.fromarray(arr_u8, mode="RGBA")

    master_path = TEX_DIR / f"tree_hq_{stem}.png"
    pil.save(master_path, format="PNG", optimize=True)

    if pack_size is not None and pil.size != pack_size:
        pil_pack = pil.resize(pack_size, resample=Image.Resampling.LANCZOS)
    else:
        pil_pack = pil

    if pack_jpeg:
        pack_path = tmp_dir / f"tree_hq_{stem}.jpg"
        subs = 2 if jpeg_quality <= 84 else 1
        pil_pack.convert("RGB").save(pack_path, format="JPEG", quality=jpeg_quality, optimize=True, subsampling=subs)
    else:
        pack_path = tmp_dir / f"tree_hq_{stem}.png"
        pil_pack.save(pack_path, format="PNG", optimize=True)

    img = bpy.data.images.load(str(pack_path), check_existing=False)
    img.name = f"tree_hq_{stem}"
    img.colorspace_settings.name = colorspace
    img.alpha_mode = "STRAIGHT"
    img.pack()
    return img


# ---------------------------------------------------------------------------
# Procedural PBR Texture Generators
# ---------------------------------------------------------------------------

def _render_bark_tile(size: int, seed: int) -> Tuple[np.ndarray, np.ndarray]:
    """Return (albedo RGB uint8, height float32 [0..1]) for furrowed dark Nordmann pine bark."""
    n_main = tileable_fbm(size, size, [(6, 18, 0.44), (12, 36, 0.30), (24, 72, 0.16), (48, 128, 0.10)], seed)
    n_plate = tileable_fbm(size, size, [(12, 26, 0.62), (24, 52, 0.38)], seed + 91)
    n_fine = tileable_fbm(size, size, [(48, 48, 0.55), (96, 96, 0.30), (192, 192, 0.15)], seed + 173)
    ridge = np.clip((n_main - 0.30) / 0.54, 0.0, 1.0) ** 0.72
    hgt = np.clip(0.64 * ridge + 0.22 * n_plate + 0.14 * n_fine, 0.0, 1.0)

    c_fis = np.array([26, 16, 11], dtype=np.float32)
    c_mid = np.array([68, 44, 29], dtype=np.float32)
    c_top = np.array([98, 67, 46], dtype=np.float32)
    c_res = np.array([128, 82, 42], dtype=np.float32)
    t1 = np.clip(hgt * 1.65, 0.0, 1.0)[:, :, None]
    t2 = np.clip((hgt - 0.54) / 0.46, 0.0, 1.0)[:, :, None]
    alb = c_fis * (1.0 - t1) + c_mid * t1
    alb = alb * (1.0 - t2) + c_top * t2
    resin = np.clip((n_plate * n_fine - 0.44) * 4.5, 0.0, 0.38)[:, :, None]
    alb = alb * (1.0 - resin) + c_res * resin
    return np.clip(alb, 0, 255).astype(np.uint8), hgt


def generate_foliage_atlas(tmp_dir: Path) -> Dict[str, bpy.types.Image]:
    """Build 2048x2048 4-quadrant 100% OPAQUE Nordmann fir needle-spray PBR atlas.

    Quadrants (in UV space, origin bottom-left):
      Q0 (u 0.0..0.5, v 0.5..1.0) = deep inner Nordmann fir (#0A2617 -> #1B4E30)
      Q1 (u 0.5..1.0, v 0.5..1.0) = rich lush mid fir (#0E301D -> #27633C)
      Q2 (u 0.0..0.5, v 0.0..0.5) = fresh sunlit outer tip (#133D25 -> #368250)
      Q3 (u 0.5..1.0, v 0.0..0.5) = delicately snow-flocked outer tip (powdery rime on tips)
    """
    q_out = 1024
    ss = 1408  # supersampled for razor-sharp antialiased individual pine needles

    def render_quad(variant: str, seed: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        rng = random.Random(seed)
        if variant == "deep":
            bg = (7, 22, 13)
            p_back = ((8, 25, 15), (14, 41, 24), (20, 54, 32))
            p_mid = ((11, 34, 20), (20, 56, 33), (29, 72, 42))
            p_front = ((16, 44, 26), (27, 70, 41), (38, 88, 51))
            p_glauc = ((22, 48, 36), (34, 68, 52), (46, 84, 66))
            frost_str = 0.0
        elif variant == "mid":
            bg = (9, 28, 16)
            p_back = ((10, 32, 19), (18, 52, 30), (26, 68, 40))
            p_mid = ((15, 44, 26), (26, 72, 42), (39, 96, 56))
            p_front = ((22, 56, 32), (36, 90, 52), (52, 114, 66))
            p_glauc = ((28, 60, 46), (44, 86, 66), (60, 108, 84))
            frost_str = 0.0
        elif variant == "fresh":
            bg = (11, 34, 20)
            p_back = ((12, 38, 22), (22, 62, 36), (32, 82, 47))
            p_mid = ((18, 52, 30), (32, 86, 49), (48, 114, 64))
            p_front = ((26, 68, 38), (46, 108, 60), (66, 134, 74))
            p_glauc = ((34, 70, 54), (54, 98, 76), (72, 122, 96))
            frost_str = 0.0
        else:  # frost (delicate wintry snow-dusted tips over rich evergreen base)
            bg = (10, 31, 19)
            p_back = ((11, 35, 21), (20, 58, 34), (30, 76, 45))
            p_mid = ((17, 49, 29), (30, 82, 48), (45, 108, 63))
            p_front = ((24, 64, 37), (42, 102, 58), (60, 126, 72))
            p_glauc = ((36, 72, 58), (58, 100, 82), (78, 124, 104))
            frost_str = 0.80

        im_a = Image.new("RGB", (ss, ss), bg)
        im_h = Image.new("L", (ss, ss), 18)
        im_o = Image.new("L", (ss, ss), 68)
        im_r = Image.new("L", (ss, ss), 214)
        da = ImageDraw.Draw(im_a)
        dh = ImageDraw.Draw(im_h)
        do = ImageDraw.Draw(im_o)
        dr = ImageDraw.Draw(im_r)

        cx = ss * 0.5

        def draw_needle(
            x0: float, y0: float, ang: float, length: float, width: float,
            curve: float, c_b: Tuple[int, int, int], c_m: Tuple[int, int, int],
            c_t: Tuple[int, int, int], h_v: int, o_v: int, r_v: int, frost: float
        ) -> None:
            ca, sa = math.cos(ang), math.sin(ang)
            px, py = -sa, ca
            p1x = x0 + ca * length * 0.50 + px * curve * length
            p1y = y0 + sa * length * 0.50 + py * curve * length
            p2x = x0 + ca * length
            p2y = y0 + sa * length

            # Soft dark contact shadow right beneath each raised needle for crisp depth
            if h_v >= 135:
                sh_w = max(2, int(width * 1.18))
                da.line([(x0, y0 + 2.0), (p1x, p1y + 2.0), (p2x, p2y + 2.0)], fill=(4, 13, 8), width=sh_w)
                do.line([(x0, y0 + 2.0), (p1x, p1y + 2.0), (p2x, p2y + 2.0)], fill=max(32, o_v - 95), width=sh_w)

            # 3-segment curved slender conifer needle polygon
            ts = (0.0, 0.36, 0.72, 1.0)
            wfs = (0.48, 1.0, 0.84, 0.08)
            left, right, center = [], [], []
            for u, wf in zip(ts, wfs):
                mt = 1.0 - u
                bx = mt * mt * x0 + 2 * mt * u * p1x + u * u * p2x
                by = mt * mt * y0 + 2 * mt * u * p1y + u * u * p2y
                tx = 2 * mt * (p1x - x0) + 2 * u * (p2x - p1x)
                ty = 2 * mt * (p1y - y0) + 2 * u * (p2y - p1y)
                tl = math.hypot(tx, ty) + 1e-6
                nx, ny = -ty / tl, tx / tl
                hw = max(0.8, 0.5 * width * wf)
                left.append((bx + nx * hw, by + ny * hw))
                right.append((bx - nx * hw, by - ny * hw))
                center.append((bx, by))

            cols = (c_b, c_m, c_t)
            for k in range(3):
                ck = cols[k]
                hk = min(252, h_v + k * 10)
                ok = min(255, o_v + k * 14)
                rk = max(92, r_v - k * 8)
                if frost > 0.0 and k >= 1:
                    fk = clamp(frost * (0.38 if k == 1 else 0.92), 0.0, 0.88)
                    fc = jitter_rgb((224, 236, 244), rng, 5)
                    ck = lerp_rgb(ck, fc, fk)
                    hk = min(255, int(hk + fk * 18))
                    rk = int(lerp(rk, 170, fk * 0.70))
                quad = [left[k], left[k + 1], right[k + 1], right[k]]
                da.polygon(quad, fill=ck)
                dh.polygon(quad, fill=hk)
                do.polygon(quad, fill=ok)
                dr.polygon(quad, fill=rk)

            # Glossy central midrib ridge highlight
            rib_c = (min(255, c_m[0] + 24), min(255, c_m[1] + 34), min(255, c_m[2] + 20))
            if frost > 0.45:
                rib_c = lerp_rgb(rib_c, (246, 250, 254), frost * 0.7)
            rw = max(1, int(width * 0.24))
            da.line(center[1:], fill=rib_c, width=rw)
            dh.line(center, fill=min(255, h_v + 32), width=rw)

        def draw_rachis(bright: float) -> None:
            for k in range(28):
                t0, t1 = k / 28.0, (k + 1) / 28.0
                yy0 = (1.0 - t0 * 0.92) * ss
                yy1 = (1.0 - t1 * 0.92) * ss
                sw = max(2, int((1.0 - t0 * 0.78) * ss * 0.017))
                sc = lerp_rgb((48, 27, 14), (82, 48, 24), t0)
                sc = tuple(int(clamp(c * bright, 0, 255)) for c in sc)
                da.line([(cx, yy0), (cx, yy1)], fill=sc, width=sw)
                dh.line([(cx, yy0), (cx, yy1)], fill=int(clamp(124 * bright, 40, 200)), width=sw)
                do.line([(cx, yy0), (cx, yy1)], fill=105, width=sw)
                dr.line([(cx, yy0), (cx, yy1)], fill=216, width=sw)

        # 3 layered needle passes (back shadowed bed -> mid plush comb -> front waxy sunlit bristles)
        # Note: draw rachis only before passes 1 & 2 (softly covered by forward-hugging front needles!)
        specs = [
            (1750, p_back, 0.48, (74, 122), (82, 132), (148, 182), (6.0, 10.2), (0.19, 0.36), (24.0, 60.0), False),
            (2150, p_mid, 0.42, (132, 186), (142, 206), (114, 148), (5.2, 8.8), (0.18, 0.37), (20.0, 54.0), True),
            (1380, p_front, 0.34, (186, 226), (192, 248), (102, 134), (4.4, 7.6), (0.16, 0.33), (8.0, 40.0), True),
        ]
        for li, (cnt, pal, x_span, h_rng, o_rng, r_rng, w_rng, l_rng, sp_rng, allow_frost) in enumerate(specs):
            if li == 1:
                draw_rachis(0.78)
            elif li == 2:
                draw_rachis(0.92)
            for _ in range(cnt):
                side = -1.0 if rng.random() < 0.5 else 1.0
                v = rng.uniform(-0.08, 1.03)  # 0=base(bottom), 1=tip(top)
                y0 = (1.0 - v) * ss
                xf = rng.random() ** (1.12 if li == 0 else (1.42 if li == 1 else 2.15))
                x0 = cx + side * xf * ss * x_span
                vc = clamp(v, 0.0, 1.0)
                # Taper needle angle tighter toward shoot tip
                spread = math.radians(rng.uniform(*sp_rng)) * (0.34 + 0.66 * (1.0 - 0.78 * vc))
                ang = -math.pi * 0.5 + side * spread + math.radians(rng.uniform(-9.0, 9.0))
                nlen = rng.uniform(*l_rng) * ss * (1.06 - 0.34 * vc)
                nw = rng.uniform(*w_rng) * (1.0 - 0.18 * vc)
                curve = -side * rng.uniform(0.01, 0.07)

                use_g = (li <= 1 and rng.random() < 0.14)
                p = p_glauc if use_g else pal
                # Subtle base-to-tip & outer-edge brightness lift so rich fir green reads vividly under AgX
                lift = 1.26 if variant == "fresh" else (1.22 if variant == "mid" else (1.16 if variant == "frost" else 1.12))
                br = (0.88 + 0.24 * vc + 0.10 * xf) * rng.uniform(0.92, 1.08) * lift
                cb = tuple(int(clamp(c * br, 0, 255)) for c in jitter_rgb(p[0], rng, 4))
                cm = tuple(int(clamp(c * br, 0, 255)) for c in jitter_rgb(p[1], rng, 6))
                ct = tuple(int(clamp(c * br, 0, 255)) for c in jitter_rgb(p[2], rng, 8))

                frost = 0.0
                if allow_frost and frost_str > 0.0:
                    drift = 0.5 + 0.5 * math.sin((x0 / ss) * 7.5 + vc * 6.5 + seed)
                    outer = clamp(1.06 * vc + 0.14 * xf, 0.0, 1.25)
                    thresh = 0.54 if li == 2 else 0.68
                    if outer * (0.86 + 0.32 * drift) > thresh:
                        frost = clamp((outer - thresh) * 2.15 * frost_str * (0.88 + 0.32 * drift) * rng.uniform(0.84, 1.12), 0.0, 0.92)

                draw_needle(
                    x0, y0, ang, nlen, nw, curve, cb, cm, ct,
                    rng.randint(*h_rng), rng.randint(*o_rng), rng.randint(*r_rng), frost,
                )

        im_h = im_h.filter(ImageFilter.GaussianBlur(radius=0.75))
        im_o = im_o.filter(ImageFilter.GaussianBlur(radius=0.6))

        a_arr = np.array(im_a.resize((q_out, q_out), Image.Resampling.LANCZOS), dtype=np.uint8)
        h_arr = np.array(im_h.resize((q_out, q_out), Image.Resampling.LANCZOS), dtype=np.float32) / 255.0
        o_arr = np.array(im_o.resize((q_out, q_out), Image.Resampling.LANCZOS), dtype=np.uint8)
        r_arr = np.array(im_r.resize((q_out, q_out), Image.Resampling.LANCZOS), dtype=np.uint8)

        # Subtle stem-root AO gradient + soft edge-vignette darkening so opaque shoot margins melt into pine shadow
        vy = np.linspace(1.06, 0.72, q_out, dtype=np.float32)[:, None]
        ux = np.abs(np.linspace(-1.0, 1.0, q_out, dtype=np.float32))[None, :]
        edge_soft = 1.0 - 0.30 * np_smoothstep(0.68, 1.0, ux)
        a_arr = np.clip(a_arr.astype(np.float32) * edge_soft[:, :, None], 0, 255).astype(np.uint8)
        o_arr = np.clip(o_arr.astype(np.float32) * vy * edge_soft, 45, 255).astype(np.uint8)
        return a_arr, h_arr, o_arr, r_arr

    # Image row 0 is top (UV v=1). Place Q0 top-left, Q1 top-right, Q2 bottom-left, Q3 bottom-right.
    q0 = render_quad("deep", SEED + 11)
    q1 = render_quad("mid", SEED + 23)
    q2 = render_quad("fresh", SEED + 37)
    q3 = render_quad("frost", SEED + 53)

    alb = np.vstack([
        np.hstack([q0[0], q1[0]]),
        np.hstack([q2[0], q3[0]]),
    ])
    hgt = np.vstack([
        np.hstack([q0[1], q1[1]]),
        np.hstack([q2[1], q3[1]]),
    ])
    occ = np.vstack([
        np.hstack([q0[2], q1[2]]),
        np.hstack([q2[2], q3[2]]),
    ])
    rgh = np.vstack([
        np.hstack([q0[3], q1[3]]),
        np.hstack([q2[3], q3[3]]),
    ])
    # Zero metallic for foliage; keep waxy roughness in [0.42, 0.68]
    rgh = np.clip(rgh, 107, 174)
    orm = np.stack([occ, rgh, np.zeros_like(occ)], axis=-1)

    # Save crisp 2K albedo PNG master; pack 2K JPEG q=78 albedo + 512 PNG normal/ORM to stay comfortably <= 12 MB
    hgt_1k = np.array(Image.fromarray(np.clip(hgt * 255, 0, 255).astype(np.uint8), "L").resize((1024, 1024), Image.Resampling.LANCZOS), dtype=np.float32) / 255.0
    nrm_1k = height_to_normal_u8(hgt_1k, strength=2.2, wrap_x=False, wrap_y=False)

    return {
        "albedo": save_master_and_pack(tmp_dir, "foliage_albedo", alb, "sRGB", pack_size=(2048, 2048), pack_jpeg=True, jpeg_quality=78),
        "orm": save_master_and_pack(tmp_dir, "foliage_orm", orm, "Non-Color", pack_size=(512, 512), pack_jpeg=False),
        "normal": save_master_and_pack(tmp_dir, "foliage_normal", nrm_1k, "Non-Color", pack_size=(512, 512), pack_jpeg=False),
    }


def generate_inner_core_textures(tmp_dir: Path) -> Dict[str, bpy.types.Image]:
    """Build seamless 1024x1024 dark shadowed deep-spruce inner occlusion core PBR textures."""
    s = 1024
    rng = random.Random(SEED + 109)
    im_a = Image.new("RGB", (s, s), (6, 19, 12))
    im_h = Image.new("L", (s, s), 28)
    im_o = Image.new("L", (s, s), 60)
    da = ImageDraw.Draw(im_a)
    dh = ImageDraw.Draw(im_h)
    do = ImageDraw.Draw(im_o)

    for layer, (cnt, c_lo, c_hi, h_v, o_v, lw) in enumerate((
        (3600, (7, 22, 13), (12, 36, 21), 86, 95, 5),
        (3200, (10, 30, 18), (18, 48, 28), 148, 150, 4),
        (2200, (13, 38, 22), (24, 60, 35), 206, 208, 3),
    )):
        for _ in range(cnt):
            x0 = rng.uniform(0, s)
            y0 = rng.uniform(0, s)
            # Downward-outward hanging tangled needle strokes
            ang = rng.uniform(0, 2.0 * math.pi)
            ln = rng.uniform(22.0, 58.0)
            x1 = x0 + math.cos(ang) * ln
            y1 = y0 + math.sin(ang) * ln
            col = lerp_rgb(c_lo, c_hi, rng.random())
            for ox in (-s, 0, s):
                if (x0 + ox < -64 and x1 + ox < -64) or (x0 + ox > s + 64 and x1 + ox > s + 64):
                    continue
                for oy in (-s, 0, s):
                    if (y0 + oy < -64 and y1 + oy < -64) or (y0 + oy > s + 64 and y1 + oy > s + 64):
                        continue
                    da.line([(x0 + ox, y0 + oy), (x1 + ox, y1 + oy)], fill=col, width=lw)
                    dh.line([(x0 + ox, y0 + oy), (x1 + ox, y1 + oy)], fill=h_v, width=lw)
                    do.line([(x0 + ox, y0 + oy), (x1 + ox, y1 + oy)], fill=o_v, width=lw)

    im_h = im_h.filter(ImageFilter.GaussianBlur(radius=1.0))
    alb = np.array(im_a, dtype=np.uint8)
    hgt_512 = np.array(im_h.resize((512, 512), Image.Resampling.LANCZOS), dtype=np.float32) / 255.0
    occ_512 = np.array(im_o.resize((512, 512), Image.Resampling.LANCZOS), dtype=np.uint8)
    rgh_512 = np.clip(236 - (occ_512.astype(np.int32) // 5), 192, 240).astype(np.uint8)
    orm_512 = np.stack([occ_512, rgh_512, np.zeros_like(occ_512)], axis=-1)
    nrm_512 = height_to_normal_u8(hgt_512, strength=2.8, wrap_x=True, wrap_y=True)

    return {
        "albedo": save_master_and_pack(tmp_dir, "core_albedo", alb, "sRGB", pack_size=(512, 512), pack_jpeg=True, jpeg_quality=84),
        "orm": save_master_and_pack(tmp_dir, "core_orm", orm_512, "Non-Color", pack_size=(256, 256), pack_jpeg=False),
        "normal": save_master_and_pack(tmp_dir, "core_normal", nrm_512, "Non-Color", pack_size=(256, 256), pack_jpeg=False),
    }


def generate_bark_textures(tmp_dir: Path) -> Dict[str, bpy.types.Image]:
    alb, hgt = _render_bark_tile(512, SEED + 201)
    nrm = height_to_normal_u8(hgt, strength=2.8, wrap_x=True, wrap_y=True)
    return {
        "albedo": save_master_and_pack(tmp_dir, "bark_albedo", alb, "sRGB", pack_size=(512, 512), pack_jpeg=True, jpeg_quality=86),
        "normal": save_master_and_pack(tmp_dir, "bark_normal", nrm, "Non-Color", pack_size=(256, 256), pack_jpeg=False),
    }


def generate_skirt_textures(tmp_dir: Path) -> Dict[str, bpy.types.Image]:
    """1024x1024 radial cream-ivory quilted velvet/knit tree skirt with burgundy & champagne-gold trim."""
    s = 1024
    yy, xx = np.mgrid[0:s, 0:s].astype(np.float32)
    u = (xx + 0.5) / s * 2.0 - 1.0
    v = (yy + 0.5) / s * 2.0 - 1.0
    r = np.sqrt(u * u + v * v)
    ang = np.arctan2(v, u)

    # Soft diagonal diamond quilting pattern (plush velvety pillows, never harsh dark grid!)
    freq = 9.5
    d1 = np.abs(((u + v) * freq) % 1.0 - 0.5) * 2.0  # 0 at stitch, 1 at center
    d2 = np.abs(((u - v) * freq) % 1.0 - 0.5) * 2.0
    seam = np.minimum(d1, d2)
    pillow = np_smoothstep(0.0, 0.34, seam) ** 0.58
    stitch_dot = (0.5 + 0.5 * np.sin((u + v) * freq * 14.0 * math.pi)) * (1.0 - np_smoothstep(0.0, 0.045, seam))

    # Fine soft velvet/knit fabric grain
    weave = tileable_fbm(s, s, [(18, 18, 0.45), (56, 56, 0.35), (128, 128, 0.20)], SEED + 307)
    knit = 0.5 + 0.5 * np.sin(u * 140.0 * math.pi) * np.sin(v * 140.0 * math.pi)
    fabric_h = 0.62 * pillow + 0.26 * weave + 0.12 * knit

    c_cream_hi = np.array([236, 228, 212], dtype=np.float32)
    c_cream_lo = np.array([212, 201, 182], dtype=np.float32)
    t_q = np.clip(0.36 + 0.64 * pillow + (weave - 0.5) * 0.12, 0.0, 1.0)[:, :, None]
    alb = c_cream_lo * (1.0 - t_q) + c_cream_hi * t_q
    # Very gentle warm taupe stitch groove tint
    st_m = stitch_dot[:, :, None] * 0.18
    alb = alb * (1.0 - st_m) + np.array([182, 168, 146], dtype=np.float32) * st_m

    rough = np.clip(0.88 - 0.10 * pillow + (weave - 0.5) * 0.08, 0.72, 0.94)
    metal = np.zeros((s, s), dtype=np.float32)
    ao = np.clip(0.76 + 0.24 * pillow, 0.65, 1.0)
    hgt = fabric_h.copy()

    # Concentric luxury border trim: inner gold cord -> deep burgundy velvet band -> delicate outer gold cord
    m_burg = np_smoothstep(0.860, 0.870, r) * (1.0 - np_smoothstep(0.946, 0.955, r))
    rope_twist = 0.5 + 0.5 * np.sin(ang * 140.0 + r * 260.0)
    m_gold_in = np_smoothstep(0.844, 0.852, r) * (1.0 - np_smoothstep(0.862, 0.871, r))
    m_gold_out = np_smoothstep(0.945, 0.954, r) * (1.0 - np_smoothstep(0.990, 1.02, r))
    m_gold = np.clip(m_gold_in + m_gold_out, 0.0, 1.0)

    # Subtle woven champagne-gold diamond motif inside the burgundy band
    ru = np.clip((r - 0.868) / 0.080, 0.0, 1.0)
    motif_wave = np.abs(np.sin(ang * 32.0))
    motif = (1.0 - np_smoothstep(0.08, 0.22, np.abs(ru - 0.5) * 1.3 + np.abs(motif_wave - 0.5) * 0.65)) * m_burg

    c_burg = np.array([104, 16, 28], dtype=np.float32) * (0.86 + 0.24 * weave[:, :, None])
    c_gold = np.array([224, 186, 108], dtype=np.float32) * (0.84 + 0.26 * rope_twist[:, :, None])

    alb = alb * (1.0 - m_burg[:, :, None]) + c_burg * m_burg[:, :, None]
    alb = alb * (1.0 - motif[:, :, None] * 0.72) + c_gold * (motif[:, :, None] * 0.72)
    alb = alb * (1.0 - m_gold[:, :, None]) + c_gold * m_gold[:, :, None]

    rough = rough * (1.0 - m_burg) + 0.80 * m_burg
    rough = rough * (1.0 - motif * 0.65) + 0.30 * (motif * 0.65)
    rough = rough * (1.0 - m_gold) + 0.26 * m_gold
    metal = np.clip(metal + motif * 0.68 + m_gold * 0.88, 0.0, 0.92)
    hgt = hgt * (1.0 - m_burg) + (0.62 + 0.16 * weave) * m_burg
    hgt = hgt + m_gold * (0.28 + 0.24 * rope_twist) + motif * 0.10
    ao = np.clip(ao - m_gold * 0.08 * (1.0 - rope_twist), 0.55, 1.0)
    # Soft inner collar shadow gradient
    ao *= np.clip(0.68 + 0.32 * np_smoothstep(0.24, 0.44, r), 0.60, 1.0)

    alb_u8 = np.clip(alb, 0, 255).astype(np.uint8)
    orm_u8 = np.stack([
        np.clip(ao * 255, 0, 255).astype(np.uint8),
        np.clip(rough * 255, 0, 255).astype(np.uint8),
        np.clip(metal * 255, 0, 255).astype(np.uint8),
    ], axis=-1)
    hgt_n = np.array(Image.fromarray(np.clip(hgt * 255, 0, 255).astype(np.uint8), "L").resize((512, 512), Image.Resampling.LANCZOS), dtype=np.float32) / 255.0
    nrm_u8 = height_to_normal_u8(hgt_n, strength=2.6, wrap_x=False, wrap_y=False)

    return {
        "albedo": save_master_and_pack(tmp_dir, "skirt_albedo", alb_u8, "sRGB", pack_size=(1024, 1024), pack_jpeg=True, jpeg_quality=90),
        "orm": save_master_and_pack(tmp_dir, "skirt_orm", orm_u8, "Non-Color", pack_size=(256, 256), pack_jpeg=False),
        "normal": save_master_and_pack(tmp_dir, "skirt_normal", nrm_u8, "Non-Color", pack_size=(512, 512), pack_jpeg=False),
    }


def generate_base_props_atlas(tmp_dir: Path) -> Dict[str, bpy.types.Image]:
    """1024x1024 3x3 padded atlas for trunk bark, willow collar, moss, 4 gift wraps, 2 satin ribbons."""
    cs = 342
    full = cs * 3  # 1026 -> resize to 1024
    alb = np.zeros((full, full, 3), dtype=np.uint8)
    orm = np.zeros((full, full, 3), dtype=np.uint8)
    nrm = np.full((full, full, 3), (128, 128, 255), dtype=np.uint8)

    def put(col: int, row_uv: int, a: np.ndarray, o: np.ndarray, r: np.ndarray, m: np.ndarray, h: np.ndarray, ns: float, wx: bool = True, wy: bool = True) -> None:
        # row_uv=0 is bottom (UV v in 0..1/3), row_uv=2 is top (UV v in 2/3..1)
        ry = (2 - row_uv) * cs
        rx = col * cs
        alb[ry:ry + cs, rx:rx + cs] = np.clip(a, 0, 255).astype(np.uint8)
        orm[ry:ry + cs, rx:rx + cs, 0] = np.clip(o * 255, 0, 255).astype(np.uint8)
        orm[ry:ry + cs, rx:rx + cs, 1] = np.clip(r * 255, 0, 255).astype(np.uint8)
        orm[ry:ry + cs, rx:rx + cs, 2] = np.clip(m * 255, 0, 255).astype(np.uint8)
        nrm[ry:ry + cs, rx:rx + cs] = height_to_normal_u8(h, strength=ns, wrap_x=wx, wrap_y=wy)

    yy, xx = np.mgrid[0:cs, 0:cs].astype(np.float32) / cs

    # (0, 2) Bark
    ba, bh = _render_bark_tile(cs, SEED + 401)
    put(0, 2, ba, 0.58 + 0.42 * bh, 0.90 - 0.12 * bh, np.zeros((cs, cs)), bh, 2.8)

    # (1, 2) Woven willow / rattan collar
    row_id = np.floor(yy * 14.0)
    sign = np.where((row_id % 2) == 0, 1.0, -1.0)
    reed = 0.5 + 0.5 * np.sin(2.0 * math.pi * (xx * 18.0 + yy * 14.0 * sign))
    band = np.abs(np.sin(math.pi * yy * 14.0)) ** 0.55
    grain = tileable_fbm(cs, cs, [(12, 36, 0.6), (24, 72, 0.4)], SEED + 409)
    wh = np.clip(0.50 * reed + 0.36 * band + 0.14 * grain, 0.0, 1.0)
    c0 = np.array([78, 48, 22], dtype=np.float32)
    c1 = np.array([164, 114, 62], dtype=np.float32)
    wa = c0 * (1.0 - wh[:, :, None]) + c1 * wh[:, :, None]
    put(1, 2, wa, 0.52 + 0.48 * wh, 0.86 - 0.14 * wh, np.zeros((cs, cs)), wh, 3.0)

    # (2, 2) Forest moss
    mn = tileable_fbm(cs, cs, [(16, 16, 0.45), (36, 36, 0.35), (84, 84, 0.20)], SEED + 419)
    ma = np.array([22, 42, 16])[None, None, :] * (1.0 - mn[:, :, None]) + np.array([50, 82, 30])[None, None, :] * mn[:, :, None]
    put(2, 2, ma, 0.55 + 0.45 * mn, np.full((cs, cs), 0.92), np.zeros((cs, cs)), mn, 2.2)

    # (0, 1) Deep burgundy velvet gift wrap
    vn = tileable_fbm(cs, cs, [(12, 12, 0.5), (36, 36, 0.35), (96, 96, 0.15)], SEED + 431)
    emb = 0.5 + 0.5 * np.sin((xx + yy) * 24.0 * math.pi) * np.sin((xx - yy) * 24.0 * math.pi)
    vh = 0.72 * vn + 0.28 * emb
    va = np.array([86, 10, 22])[None, None, :] * (1.0 - vh[:, :, None]) + np.array([134, 18, 36])[None, None, :] * vh[:, :, None]
    put(0, 1, va, 0.82 + 0.18 * vh, 0.82 - 0.10 * emb, np.full((cs, cs), 0.04), vh, 1.1)

    # (1, 1) Forest emerald embossed linen gift wrap
    en = tileable_fbm(cs, cs, [(18, 18, 0.5), (48, 48, 0.5)], SEED + 439)
    ew = 0.5 + 0.5 * np.sin(xx * 90.0 * math.pi) * np.sin(yy * 90.0 * math.pi)
    stripe = (0.5 + 0.5 * np.sin(xx * 28.0 * math.pi)) ** 4
    eh = 0.55 * ew + 0.30 * en + 0.15 * stripe
    ea = np.array([12, 62, 36])[None, None, :] * (1.0 - eh[:, :, None]) + np.array([26, 98, 58])[None, None, :] * eh[:, :, None]
    put(1, 1, ea, 0.85 + 0.15 * eh, 0.70 - 0.16 * stripe, stripe * 0.18, eh, 1.0)

    # (2, 1) Champagne-gold metallic foil gift wrap
    gn = tileable_fbm(cs, cs, [(6, 48, 0.65), (12, 96, 0.35)], SEED + 449)
    gs = (0.5 + 0.5 * np.sin(xx * 32.0 * math.pi)) ** 3
    gh = 0.70 * gn + 0.30 * gs
    ga = np.array([204, 168, 98])[None, None, :] * (1.0 - gh[:, :, None]) + np.array([236, 204, 134])[None, None, :] * gh[:, :, None]
    put(2, 1, ga, np.ones((cs, cs)), 0.28 - 0.08 * gs, np.full((cs, cs), 0.88), gh, 0.9)

    # (0, 0) Warm cream-ivory linen gift wrap
    ln = tileable_fbm(cs, cs, [(16, 16, 0.45), (52, 52, 0.55)], SEED + 457)
    lw = 0.5 + 0.5 * np.sin(xx * 88.0 * math.pi) + 0.25 * np.sin(yy * 88.0 * math.pi)
    lh = np.clip(0.55 * ln + 0.45 * np.clip(lw, 0, 1), 0, 1)
    la = np.array([206, 194, 174])[None, None, :] * (1.0 - lh[:, :, None]) + np.array([234, 224, 206])[None, None, :] * lh[:, :, None]
    put(0, 0, la, 0.88 + 0.12 * lh, np.full((cs, cs), 0.76), np.zeros((cs, cs)), lh, 1.0)

    # (1, 0) Champagne-gold satin gift ribbon (vertical strips along U so V wraps/runs)
    edge = np_smoothstep(0.41, 0.45, np.abs(xx - 0.5))
    sn = tileable_fbm(cs, cs, [(64, 8, 0.7), (128, 16, 0.3)], SEED + 463)
    sga = np.array([232, 198, 120])[None, None, :] * (0.90 + 0.14 * sn[:, :, None])
    sga = sga * (1.0 - edge[:, :, None]) + np.array([248, 222, 152]) * edge[:, :, None]
    put(1, 0, sga, np.ones((cs, cs)), 0.22 - 0.05 * edge, 0.78 + 0.16 * edge, 0.5 * sn + 0.5 * edge, 0.9, wx=False, wy=True)

    # (2, 0) Deep crimson satin gift ribbon with crisp gold edge
    sca = np.array([154, 16, 30])[None, None, :] * (0.88 + 0.18 * sn[:, :, None])
    sca = sca * (1.0 - edge[:, :, None]) + np.array([238, 200, 114]) * edge[:, :, None]
    put(2, 0, sca, np.ones((cs, cs)), 0.24 - 0.04 * edge, 0.24 + 0.68 * edge, 0.5 * sn + 0.5 * edge, 0.9, wx=False, wy=True)

    return {
        "albedo": save_master_and_pack(tmp_dir, "base_props_albedo", alb, "sRGB", pack_size=(1024, 1024), pack_jpeg=True, jpeg_quality=90),
        "orm": save_master_and_pack(tmp_dir, "base_props_orm", orm, "Non-Color", pack_size=(256, 256), pack_jpeg=False),
        "normal": save_master_and_pack(tmp_dir, "base_props_normal", nrm, "Non-Color", pack_size=(512, 512), pack_jpeg=False),
    }


def generate_contact_shadow_texture(tmp_dir: Path) -> bpy.types.Image:
    s = 256
    yy, xx = np.mgrid[0:s, 0:s].astype(np.float32)
    u = (xx + 0.5) / s * 2.0 - 1.0
    v = (yy + 0.5) / s * 2.0 - 1.0
    r = np.sqrt(u * u + v * v)
    core = np.exp(-((r / 0.48) ** 2)) * 0.48
    mid = np_smoothstep(0.92, 0.0, r) * 0.42
    edge = np_smoothstep(0.97, 0.66, r)
    alpha = np.clip((core + mid) * edge, 0.0, 0.72)
    rgba = np.zeros((s, s, 4), dtype=np.uint8)
    rgba[:, :, 3] = np.clip(np.round(alpha * 255.0), 0, 255).astype(np.uint8)
    return save_master_and_pack(tmp_dir, "contact_shadow", rgba, "sRGB", pack_size=(256, 256), pack_jpeg=False)


def generate_baubles_atlas(tmp_dir: Path) -> Dict[str, bpy.types.Image]:
    """1024x1024 3x2 padded PBR atlas for 5 luxury bauble finishes + antique brass caps/beads."""
    cw, ch = 342, 512
    W, H = cw * 3, ch * 2
    alb = np.zeros((H, W, 3), dtype=np.uint8)
    orm = np.zeros((H, W, 3), dtype=np.uint8)
    nrm = np.full((H, W, 3), (128, 128, 255), dtype=np.uint8)

    def put(col: int, row_uv: int, a: np.ndarray, o: np.ndarray, r: np.ndarray, m: np.ndarray, h: np.ndarray, ns: float) -> None:
        ry = (1 - row_uv) * ch
        rx = col * cw
        alb[ry:ry + ch, rx:rx + cw] = np.clip(a, 0, 255).astype(np.uint8)
        orm[ry:ry + ch, rx:rx + cw, 0] = np.clip(o * 255, 0, 255).astype(np.uint8)
        orm[ry:ry + ch, rx:rx + cw, 1] = np.clip(r * 255, 0, 255).astype(np.uint8)
        orm[ry:ry + ch, rx:rx + cw, 2] = np.clip(m * 255, 0, 255).astype(np.uint8)
        nrm[ry:ry + ch, rx:rx + cw] = height_to_normal_u8(h, strength=ns, wrap_x=True, wrap_y=True)

    yy, xx = np.mgrid[0:ch, 0:cw].astype(np.float32)
    u = xx / cw
    v = yy / ch
    fine = tileable_fbm(ch, cw, [(64, 64, 0.6), (128, 128, 0.4)], SEED + 503)
    brush = tileable_fbm(ch, cw, [(96, 8, 0.7), (192, 16, 0.3)], SEED + 509)

    # (0, 1) Rich crimson satin glass (metallic 0.35, roughness 0.16)
    ca = np.array([152, 12, 28], dtype=np.float32)[None, None, :] * (0.94 + 0.10 * fine[:, :, None])
    put(0, 1, ca, np.ones((ch, cw)), np.full((ch, cw), 0.16) + (fine - 0.5) * 0.03, np.full((ch, cw), 0.35), fine, 0.35)

    # (1, 1) Brushed champagne gold (metallic 0.92, roughness 0.24)
    ga = np.array([228, 194, 124], dtype=np.float32)[None, None, :] * (0.92 + 0.14 * brush[:, :, None])
    put(1, 1, ga, np.ones((ch, cw)), 0.24 + (brush - 0.5) * 0.08, np.full((ch, cw), 0.92), brush, 0.95)

    # (2, 1) Matte pearl-ivory (metallic 0.15, roughness 0.46) with delicate subtle equatorial gold shimmer stripe
    band = (1.0 - np_smoothstep(0.028, 0.045, np.abs(v - 0.5)))
    pa = np.array([236, 226, 208], dtype=np.float32)[None, None, :] * (0.95 + 0.08 * fine[:, :, None])
    pa = pa * (1.0 - band[:, :, None]) + np.array([228, 194, 118]) * band[:, :, None]
    pr = 0.46 * (1.0 - band) + 0.22 * band
    pm = 0.15 * (1.0 - band) + 0.88 * band
    put(2, 1, pa, np.ones((ch, cw)), pr, pm, 0.5 * fine + 0.5 * band, 0.55)

    # (0, 0) Deep antique emerald (metallic 0.55, roughness 0.20)
    swirl = 0.5 + 0.5 * np.sin((u * 12.0 + v * 6.0) * math.pi)
    ea = np.array([18, 96, 60], dtype=np.float32)[None, None, :] * (0.88 + 0.20 * swirl[:, :, None])
    put(0, 0, ea, np.ones((ch, cw)), 0.20 + (fine - 0.5) * 0.04, np.full((ch, cw), 0.55), 0.65 * fine + 0.35 * swirl, 0.65)

    # (1, 0) Hammered antique bronze (metallic 0.88, roughness 0.22)
    vor_sq = tileable_voronoi_f1(256, 12, SEED + 521)
    vor = np.array(Image.fromarray(np.clip(vor_sq * 255, 0, 255).astype(np.uint8), "L").resize((cw, ch), Image.Resampling.BILINEAR), dtype=np.float32) / 255.0
    dimple = 1.0 - vor ** 1.35
    ba = np.array([154, 102, 54], dtype=np.float32)[None, None, :] * (0.84 + 0.26 * dimple[:, :, None])
    put(1, 0, ba, 0.86 + 0.14 * dimple, 0.22 + (1.0 - dimple) * 0.08, np.full((ch, cw), 0.88), dimple, 2.2)

    # (2, 0) Polished antique brass caps & golden pearl garland (metallic 0.95, roughness 0.19)
    bra = np.array([236, 200, 110], dtype=np.float32)[None, None, :] * (0.94 + 0.10 * brush[:, :, None])
    put(2, 0, bra, np.ones((ch, cw)), np.full((ch, cw), 0.19), np.full((ch, cw), 0.95), brush, 0.55)

    return {
        "albedo": save_master_and_pack(tmp_dir, "baubles_albedo", alb, "sRGB", pack_size=(1024, 1024), pack_jpeg=True, jpeg_quality=90),
        "orm": save_master_and_pack(tmp_dir, "baubles_orm", orm, "Non-Color", pack_size=(256, 256), pack_jpeg=False),
        "normal": save_master_and_pack(tmp_dir, "baubles_normal", nrm, "Non-Color", pack_size=(512, 512), pack_jpeg=False),
    }


def generate_ribbons_atlas(tmp_dir: Path) -> Dict[str, bpy.types.Image]:
    """512x512 2-band horizontal-tiling ribbon atlas (U wraps along length, V across width).

    Bottom half (UV v 0.0..0.5): deep crimson wired velvet with champagne-gold woven hem borders.
    Top half    (UV v 0.5..1.0): lustrous champagne-gold satin with bright gold wired hem borders.
    """
    s = 512
    half = s // 2
    yy, xx = np.mgrid[0:half, 0:s].astype(np.float32)
    u = xx / s
    v = yy / half  # 0..1 within band
    d = np.abs(v - 0.5)
    hem = np_smoothstep(0.37, 0.41, d)
    pin = (1.0 - np_smoothstep(0.015, 0.032, np.abs(d - 0.31)))
    stitch = 0.5 + 0.5 * np.sin(u * 96.0 * math.pi)
    velvet = tileable_fbm(half, s, [(24, 24, 0.55), (64, 64, 0.45)], SEED + 601)
    silk = tileable_fbm(half, s, [(64, 8, 0.65), (128, 16, 0.35)], SEED + 607)

    # Top half in image (UV v 0.5..1.0): champagne-gold satin
    ga = np.array([228, 194, 118], dtype=np.float32)[None, None, :] * (0.90 + 0.16 * silk[:, :, None])
    ga = ga * (1.0 - hem[:, :, None]) + np.array([248, 224, 156]) * (0.88 + 0.16 * stitch[:, :, None]) * hem[:, :, None]
    gr = 0.25 * (1.0 - hem) + 0.18 * hem
    gm = 0.80 * (1.0 - hem) + 0.96 * hem
    gh = 0.45 * silk + 0.55 * hem * (0.7 + 0.3 * stitch)

    # Bottom half in image (UV v 0.0..0.5): deep royal crimson matte velvet + metallic gold hem
    ca = np.array([96, 6, 16], dtype=np.float32)[None, None, :] * (0.82 + 0.26 * velvet[:, :, None])
    gold_hem = np.array([234, 196, 110], dtype=np.float32) * (0.86 + 0.18 * stitch[:, :, None])
    gm_c = np.clip(hem + pin * 0.65, 0.0, 1.0)
    ca = ca * (1.0 - gm_c[:, :, None]) + gold_hem * gm_c[:, :, None]
    cr = 0.88 * (1.0 - gm_c) + 0.20 * gm_c
    cm = 0.00 * (1.0 - gm_c) + 0.94 * gm_c
    ch_h = 0.45 * velvet + 0.55 * gm_c * (0.7 + 0.3 * stitch)

    alb = np.vstack([ga, ca])
    rgh = np.vstack([gr, cr])
    met = np.vstack([gm, cm])
    hgt = np.vstack([gh, ch_h])
    occ = np.clip(0.84 + 0.16 * hgt, 0.70, 1.0)
    orm = np.stack([occ * 255, rgh * 255, met * 255], axis=-1)
    nrm = height_to_normal_u8(hgt, strength=1.8, wrap_x=True, wrap_y=False)

    return {
        "albedo": save_master_and_pack(tmp_dir, "ribbons_albedo", np.clip(alb, 0, 255).astype(np.uint8), "sRGB", pack_size=(512, 512), pack_jpeg=True, jpeg_quality=90),
        "orm": save_master_and_pack(tmp_dir, "ribbons_orm", np.clip(orm, 0, 255).astype(np.uint8), "Non-Color", pack_size=(256, 256), pack_jpeg=False),
        "normal": save_master_and_pack(tmp_dir, "ribbons_normal", nrm, "Non-Color", pack_size=(512, 512), pack_jpeg=False),
    }


def generate_pinecone_textures(tmp_dir: Path) -> Dict[str, bpy.types.Image]:
    """512x512 woody frosted-tip pinecone scale PBR textures (UV v=0 dark base, v=1 frosted tip)."""
    s = 512
    yy, xx = np.mgrid[0:s, 0:s].astype(np.float32) / s
    v = 1.0 - yy  # row 0 is v=1 (tip)
    grain = tileable_fbm(s, s, [(10, 44, 0.6), (20, 88, 0.4)], SEED + 701)
    edge_n = tileable_fbm(s, s, [(14, 14, 0.65), (32, 32, 0.35)], SEED + 709)

    c_base = np.array([34, 17, 8], dtype=np.float32)
    c_mid = np.array([106, 58, 28], dtype=np.float32)
    c_tip = np.array([144, 88, 48], dtype=np.float32)
    c_frost = np.array([232, 240, 246], dtype=np.float32)

    t1 = np_smoothstep(0.0, 0.62, v)[:, :, None]
    t2 = np_smoothstep(0.60, 0.86, v)[:, :, None]
    alb = c_base * (1.0 - t1) + c_mid * t1
    alb = alb * (1.0 - t2) + c_tip * t2
    alb *= (0.82 + 0.30 * grain[:, :, None])

    frost = np_smoothstep(0.76, 0.91, v + (edge_n - 0.5) * 0.14)
    alb = alb * (1.0 - frost[:, :, None] * 0.88) + c_frost * (frost[:, :, None] * 0.88)

    ao = np.clip(0.36 + 0.64 * np_smoothstep(0.05, 0.72, v) * (0.8 + 0.2 * grain), 0.30, 1.0)
    rgh = 0.82 * (1.0 - frost) + 0.62 * frost
    hgt = np.clip(0.55 * grain + 0.30 * v + 0.15 * frost, 0.0, 1.0)
    orm = np.stack([ao * 255, rgh * 255, np.zeros((s, s))], axis=-1)
    nrm = height_to_normal_u8(hgt, strength=2.6, wrap_x=True, wrap_y=False)

    return {
        "albedo": save_master_and_pack(tmp_dir, "pinecone_albedo", np.clip(alb, 0, 255).astype(np.uint8), "sRGB", pack_size=(512, 512), pack_jpeg=True, jpeg_quality=88),
        "orm": save_master_and_pack(tmp_dir, "pinecone_orm", np.clip(orm, 0, 255).astype(np.uint8), "Non-Color", pack_size=(256, 256), pack_jpeg=False),
        "normal": save_master_and_pack(tmp_dir, "pinecone_normal", nrm, "Non-Color", pack_size=(512, 512), pack_jpeg=False),
    }


def generate_fairy_light_texture(tmp_dir: Path) -> bpy.types.Image:
    """128x32 two-tone warm fairy-light tint (left = rich 2700K amber-gold, right = warm ivory)."""
    w, h = 128, 32
    arr = np.zeros((h, w, 3), dtype=np.uint8)
    # Multiplied by emissiveFactor [1.0, 0.78, 0.36] and emissiveStrength 2.0 (rich golden under AgX)
    arr[:, : w // 2] = (255, 168, 84)    # rich warm 2700K honey-amber
    arr[:, w // 2 :] = (255, 240, 200)   # luminous warm ivory-gold
    return save_master_and_pack(tmp_dir, "fairy_lights", arr, "sRGB", pack_size=(128, 32), pack_jpeg=False)


# ---------------------------------------------------------------------------
# Clean Standard glTF 2.0 Material & Mesh Helpers
# ---------------------------------------------------------------------------

def make_pbr_material(
    name: str,
    base_color: Tuple[float, float, float, float] = (1.0, 1.0, 1.0, 1.0),
    metallic: float = 0.0,
    roughness: float = 0.5,
    base_tex: Optional[bpy.types.Image] = None,
    orm_tex: Optional[bpy.types.Image] = None,
    normal_tex: Optional[bpy.types.Image] = None,
    normal_strength: float = 1.0,
    emissive_tex: Optional[bpy.types.Image] = None,
    emissive_color: Optional[Tuple[float, float, float]] = None,
    emissive_strength: float = 0.0,
    use_vcol: bool = False,
    double_sided: bool = False,
    clamp_uv: bool = False,
) -> bpy.types.Material:
    mat = bpy.data.materials.new(name)
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])

    # Keep strictly on standard glTF 2.0 Metallic-Roughness PBR (zero clearcoat/sheen/ior/specular)
    bsdf.inputs["Base Color"].default_value = base_color
    bsdf.inputs["Metallic"].default_value = metallic
    bsdf.inputs["Roughness"].default_value = roughness
    bsdf.inputs["IOR"].default_value = 1.5
    bsdf.inputs["Specular IOR Level"].default_value = 0.5
    bsdf.inputs["Alpha"].default_value = 1.0
    bsdf.inputs["Coat Weight"].default_value = 0.0
    bsdf.inputs["Sheen Weight"].default_value = 0.0
    bsdf.inputs["Subsurface Weight"].default_value = 0.0
    bsdf.inputs["Transmission Weight"].default_value = 0.0

    ext = "EXTEND" if clamp_uv else "REPEAT"
    uv_node = nt.nodes.new("ShaderNodeUVMap")
    uv_node.uv_map = "UVMap"

    def add_tex(img: bpy.types.Image) -> bpy.types.Node:
        tn = nt.nodes.new("ShaderNodeTexImage")
        tn.image = img
        tn.extension = ext
        nt.links.new(uv_node.outputs["UV"], tn.inputs["Vector"])
        return tn

    base_node = add_tex(base_tex) if base_tex is not None else None
    if use_vcol:
        vc = nt.nodes.new("ShaderNodeVertexColor")
        vc.layer_name = "Col"
        mix = nt.nodes.new("ShaderNodeMix")
        mix.data_type = "RGBA"
        mix.blend_type = "MULTIPLY"
        mix.inputs["Factor"].default_value = 1.0
        if base_node is not None:
            nt.links.new(base_node.outputs["Color"], mix.inputs["A"])
        else:
            mix.inputs["A"].default_value = base_color
        nt.links.new(vc.outputs["Color"], mix.inputs["B"])
        nt.links.new(mix.outputs["Result"], bsdf.inputs["Base Color"])
    elif base_node is not None:
        nt.links.new(base_node.outputs["Color"], bsdf.inputs["Base Color"])

    if orm_tex is not None:
        ot = add_tex(orm_tex)
        sep = nt.nodes.new("ShaderNodeSeparateColor")
        nt.links.new(ot.outputs["Color"], sep.inputs["Color"])
        nt.links.new(sep.outputs["Green"], bsdf.inputs["Roughness"])
        nt.links.new(sep.outputs["Blue"], bsdf.inputs["Metallic"])

    if normal_tex is not None:
        ntx = add_tex(normal_tex)
        nmap = nt.nodes.new("ShaderNodeNormalMap")
        nmap.uv_map = "UVMap"
        nmap.inputs["Strength"].default_value = normal_strength
        nt.links.new(ntx.outputs["Color"], nmap.inputs["Color"])
        nt.links.new(nmap.outputs["Normal"], bsdf.inputs["Normal"])

    if emissive_strength > 0.0:
        if emissive_tex is not None:
            et = add_tex(emissive_tex)
            nt.links.new(et.outputs["Color"], bsdf.inputs["Emission Color"])
        elif emissive_color is not None:
            bsdf.inputs["Emission Color"].default_value = (*emissive_color, 1.0)
        bsdf.inputs["Emission Strength"].default_value = emissive_strength

    mat.use_backface_culling = not double_sided
    return mat


def make_unlit_blend_material(name: str, tex: bpy.types.Image) -> bpy.types.Material:
    mat = bpy.data.materials.new(name)
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bg = nt.nodes.new("ShaderNodeBackground")
    tp = nt.nodes.new("ShaderNodeBsdfTransparent")
    mix = nt.nodes.new("ShaderNodeMixShader")
    uv = nt.nodes.new("ShaderNodeUVMap")
    uv.uv_map = "UVMap"
    ti = nt.nodes.new("ShaderNodeTexImage")
    ti.image = tex
    ti.extension = "EXTEND"
    nt.links.new(uv.outputs["UV"], ti.inputs["Vector"])
    nt.links.new(ti.outputs["Color"], bg.inputs["Color"])
    nt.links.new(ti.outputs["Alpha"], mix.inputs["Fac"])
    nt.links.new(tp.outputs["BSDF"], mix.inputs[1])
    nt.links.new(bg.outputs["Background"], mix.inputs[2])
    nt.links.new(mix.outputs["Shader"], out.inputs["Surface"])
    if hasattr(mat, "surface_render_method"):
        mat.surface_render_method = "BLENDED"
    mat.use_backface_culling = True
    return mat


def bm_to_obj(bm: bmesh.types.BMesh, name: str, mat: bpy.types.Material, ensure_uv: bool = True) -> bpy.types.Object:
    if ensure_uv and "UVMap" not in bm.loops.layers.uv:
        uv_l = bm.loops.layers.uv.new("UVMap")
        for f in bm.faces:
            for lp in f.loops:
                lp[uv_l].uv = (0.5, 0.5)
    mesh = bpy.data.meshes.new(name + "_Mesh")
    bm.normal_update()
    bm.to_mesh(mesh)
    bm.free()
    mesh.materials.append(mat)
    mesh.update()
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.scene.collection.objects.link(obj)
    return obj


def cell_uv_bounds(col: int, row: int, ncols: int, nrows: int, pad: float = 0.018) -> Tuple[float, float, float, float]:
    cw = 1.0 / ncols
    ch = 1.0 / nrows
    return (col * cw + pad * cw, (col + 1) * cw - pad * cw, row * ch + pad * ch, (row + 1) * ch - pad * ch)


def map_uv(u: float, v: float, bounds: Tuple[float, float, float, float]) -> Tuple[float, float]:
    u0, u1, v0, v1 = bounds
    return (u0 + (u1 - u0) * clamp(u, 0.0, 1.0), v0 + (v1 - v0) * clamp(v, 0.0, 1.0))


def add_tube(
    bm: bmesh.types.BMesh,
    uv_l,
    pts: Sequence[Vector],
    radii: Sequence[float],
    sides: int = 6,
    uv_bounds: Tuple[float, float, float, float] = (0.0, 1.0, 0.0, 1.0),
    tile_u: int = 1,
    v_period: Optional[float] = None,
    v_scale: float = 4.0,
    cap_start: bool = False,
    cap_end: bool = False,
    smooth: bool = True,
    wrap_uv: bool = True,
) -> None:
    if len(pts) < 2:
        return
    u0, u1, v0, v1 = uv_bounds
    rings = []
    cum = 0.0
    prev_up = Vector((0.0, 0.0, 1.0))
    for i, p in enumerate(pts):
        if i == 0:
            tg = pts[1] - pts[0]
        elif i == len(pts) - 1:
            tg = pts[-1] - pts[-2]
        else:
            tg = pts[i + 1] - pts[i - 1]
        right, _, up = orthonormal_frame(tg, prev_up)
        prev_up = up
        r = max(0.0005, radii[i])
        ring = [
            bm.verts.new(p + (right * math.cos(2.0 * math.pi * s / sides) + up * math.sin(2.0 * math.pi * s / sides)) * r)
            for s in range(sides)
        ]
        rings.append((ring, cum))
        if i < len(pts) - 1:
            cum += (pts[i + 1] - pts[i]).length

    for i in range(len(rings) - 1):
        r0, l0 = rings[i]
        r1, l1 = rings[i + 1]
        if wrap_uv:
            va = l0 * v_scale
            vb = l1 * v_scale
        elif v_period is not None and v_period > 1e-5:
            # Sawtooth inside atlas cell so bark tiles cleanly without bleeding into neighbor cells
            t_seg0 = (l0 / v_period) % 1.0
            t_seg1 = t_seg0 + (l1 - l0) / v_period
            if t_seg1 > 1.0:
                t_seg0 = 0.0
                t_seg1 = min(1.0, (l1 - l0) / v_period)
            va = lerp(v0, v1, t_seg0)
            vb = lerp(v0, v1, t_seg1)
        else:
            tot = max(cum, 1e-5)
            va = lerp(v0, v1, l0 / tot)
            vb = lerp(v0, v1, l1 / tot)

        for s in range(sides):
            sn = (s + 1) % sides
            if wrap_uv:
                ua = (s / sides) * tile_u
                ub = ((s + 1) / sides) * tile_u
            else:
                # Ping-pong / fractional within atlas cell
                tu0 = (s * tile_u / sides) % 1.0
                tu1 = tu0 + tile_u / sides
                if tu1 > 1.0:
                    tu0 = 0.0
                    tu1 = min(1.0, tile_u / sides)
                ua = lerp(u0, u1, tu0)
                ub = lerp(u0, u1, tu1)
            try:
                f = bm.faces.new((r0[s], r0[sn], r1[sn], r1[s]))
                f.smooth = smooth
                f.loops[0][uv_l].uv = (ua, va)
                f.loops[1][uv_l].uv = (ub, va)
                f.loops[2][uv_l].uv = (ub, vb)
                f.loops[3][uv_l].uv = (ua, vb)
            except ValueError:
                pass

    um, vm = 0.5 * (u0 + u1), 0.5 * (v0 + v1)
    if cap_start:
        try:
            f = bm.faces.new(list(reversed(rings[0][0])))
            f.smooth = False
            for lp in f.loops:
                lp[uv_l].uv = (um, vm)
        except ValueError:
            pass
    if cap_end:
        try:
            f = bm.faces.new(rings[-1][0])
            f.smooth = False
            for lp in f.loops:
                lp[uv_l].uv = (um, vm)
        except ValueError:
            pass


def add_uv_sphere(
    bm: bmesh.types.BMesh,
    uv_l,
    center: Vector,
    radius: float,
    u_segs: int,
    v_segs: int,
    uv_bounds: Tuple[float, float, float, float],
    style: str = "sphere",
    smooth: bool = True,
) -> Tuple[float, float]:
    """Append a UV-mapped sphere, fluted onion, or teardrop finial; returns (top_offset, bot_offset)."""
    u0, u1, v0, v1 = uv_bounds
    rings = []
    vs = []
    for j in range(1, v_segs):
        t = j / v_segs
        phi = (t - 0.5) * math.pi
        if style == "sphere":
            rl = math.cos(phi) * radius
            z = math.sin(phi) * radius
        elif style == "fluted":
            rl = math.cos(phi) * radius * 1.06
            z = math.sin(phi) * radius * 0.88
        else:  # teardrop finial
            if t < 0.44:
                ut = t / 0.44
                rl = (ut ** 1.15) * radius * 0.82
                z = lerp(-radius * 1.46, -radius * 0.10, ut)
            else:
                ut = (t - 0.44) / 0.56
                ang = ut * math.pi * 0.5
                rl = math.cos(ang) * radius * 0.86
                z = -radius * 0.10 + math.sin(ang) * radius * 1.08
        ring = []
        for i in range(u_segs):
            th = 2.0 * math.pi * i / u_segs
            rmod = (1.0 + 0.08 * math.cos(th * 8.0) * math.sin(t * math.pi)) if style == "fluted" else 1.0
            ring.append(bm.verts.new(center + Vector((math.cos(th) * rl * rmod, math.sin(th) * rl * rmod, z))))
        rings.append(ring)
        vs.append(lerp(v0, v1, t))

    top_off = radius * (0.98 if style == "finial" else (0.88 if style == "fluted" else 1.0))
    bot_off = radius * (1.46 if style == "finial" else (0.88 if style == "fluted" else 1.0))
    vb_v = bm.verts.new(center + Vector((0.0, 0.0, -bot_off)))
    vt_v = bm.verts.new(center + Vector((0.0, 0.0, top_off)))
    for i in range(u_segs):
        inext = (i + 1) % u_segs
        ua = lerp(u0, u1, i / u_segs)
        ub = lerp(u0, u1, (i + 1) / u_segs)
        um = 0.5 * (ua + ub)
        fb = bm.faces.new((vb_v, rings[0][inext], rings[0][i]))
        fb.smooth = smooth
        fb.loops[0][uv_l].uv = (um, v0)
        fb.loops[1][uv_l].uv = (ub, vs[0])
        fb.loops[2][uv_l].uv = (ua, vs[0])
        ft = bm.faces.new((rings[-1][i], rings[-1][inext], vt_v))
        ft.smooth = smooth
        ft.loops[0][uv_l].uv = (ua, vs[-1])
        ft.loops[1][uv_l].uv = (ub, vs[-1])
        ft.loops[2][uv_l].uv = (um, v1)
    for j in range(len(rings) - 1):
        r0, r1 = rings[j], rings[j + 1]
        for i in range(u_segs):
            inext = (i + 1) % u_segs
            ua = lerp(u0, u1, i / u_segs)
            ub = lerp(u0, u1, (i + 1) / u_segs)
            f = bm.faces.new((r0[i], r0[inext], r1[inext], r1[i]))
            f.smooth = smooth
            f.loops[0][uv_l].uv = (ua, vs[j])
            f.loops[1][uv_l].uv = (ub, vs[j])
            f.loops[2][uv_l].uv = (ub, vs[j + 1])
            f.loops[3][uv_l].uv = (ua, vs[j + 1])
    return top_off, bot_off


def bake_vertex_ao(
    obj: bpy.types.Object,
    occluders: Sequence[bpy.types.Object],
    max_dist: float = 0.22,
    min_ao: float = 0.52,
    n_rays: int = 18,
    strength: float = 0.62,
) -> None:
    bm = bmesh.new()
    for o in occluders:
        bm.from_mesh(o.data)
    bmesh.ops.triangulate(bm, faces=bm.faces)
    bvh = BVHTree.FromBMesh(bm)
    bm.free()

    dirs = []
    for i in range(n_rays):
        z = 0.14 + 0.84 * (i + 0.5) / n_rays
        r = math.sqrt(max(0.0, 1.0 - z * z))
        phi = GOLDEN_ANGLE * i
        dirs.append(Vector((math.cos(phi) * r, math.sin(phi) * r, z)))

    mesh = obj.data
    n_verts = len(mesh.vertices)
    vao = np.ones(n_verts, dtype=np.float32)
    eps = 0.0018
    for vi, v in enumerate(mesh.vertices):
        n = v.normal.normalized()
        if n.length_squared < 1e-6:
            continue
        ref = Vector((0.0, 0.0, 1.0)) if abs(n.z) < 0.9 else Vector((1.0, 0.0, 0.0))
        t = ref.cross(n).normalized()
        b = n.cross(t)
        orig = v.co + n * eps
        occ = 0.0
        for d in dirs:
            wd = t * d.x + b * d.y + n * d.z
            hit, _, _, dist = bvh.ray_cast(orig, wd, max_dist)
            if hit is not None and dist > eps * 0.6:
                occ += 1.0 - (dist / max_dist) * 0.55
        vao[vi] = clamp(1.0 - (occ / n_rays) * strength, min_ao, 1.0)

    n_loops = len(mesh.loops)
    lvi = np.empty(n_loops, dtype=np.int32)
    mesh.loops.foreach_get("vertex_index", lvi)
    cols = np.ones((n_loops, 4), dtype=np.float32)
    cols[:, 0] = vao[lvi]
    cols[:, 1] = vao[lvi] * 0.99
    cols[:, 2] = vao[lvi] * 0.96
    ca = mesh.color_attributes.get("Col")
    if ca is not None:
        mesh.color_attributes.remove(ca)
    ca = mesh.color_attributes.new("Col", "FLOAT_COLOR", "CORNER")
    ca.data.foreach_set("color", cols.ravel())
    mesh.update()


# ---------------------------------------------------------------------------
# Skeleton (15 Staggered Phyllotaxis Whorls)
# ---------------------------------------------------------------------------

@dataclass
class BranchCurve:
    pts: List[Vector]
    radii: List[float]
    is_primary: bool
    is_internodal: bool
    bough_t: float
    length: float
    az: float


@dataclass
class BranchSample:
    pos: Vector
    tangent: Vector
    s: float
    is_primary: bool
    bough_t: float
    branch_len: float
    az: float


def sample_curve(pts: Sequence[Vector], s: float) -> Tuple[Vector, Vector]:
    n = len(pts) - 1
    fs = clamp(s, 0.0, 1.0) * n
    i = min(int(fs), n - 1)
    lt = fs - i
    p = pts[i].lerp(pts[i + 1], lt)
    if i == 0:
        tg = pts[1] - pts[0]
    elif i == n - 1:
        tg = pts[-1] - pts[-2]
    else:
        tg = (pts[i + 1] - pts[i]).lerp(pts[i + 2] - pts[i + 1], lt)
    return p, tg.normalized()


def generate_skeleton(rng: random.Random) -> Tuple[List[BranchCurve], List[BranchCurve], List[BranchSample]]:
    # 15 staggered phyllotaxis whorls (137.5 deg golden angle + organic jitter)
    whorl_zs = [0.27, 0.37, 0.47, 0.58, 0.69, 0.80, 0.91, 1.02, 1.13, 1.24, 1.35, 1.46, 1.56, 1.66, 1.75]
    whorl_counts = [9, 9, 8, 8, 8, 7, 7, 7, 6, 6, 5, 5, 5, 4, 4]  # 98 whorl boughs
    primaries: List[BranchCurve] = []
    az_acc = -math.pi * 0.42

    def make_primary(z0: float, az: float, internodal: bool) -> BranchCurve:
        t = clamp((z0 - 0.25) / (1.82 - 0.25), 0.0, 1.0)
        # Subtle organic radial asymmetry so silhouette is never a rigid cone
        asym = 1.0 + 0.048 * math.sin(2.0 * az + 0.7) + 0.028 * math.cos(3.0 * az - 1.1)
        base_len = branch_radius_profile(z0) * asym
        # Natural tier breathing: alternating slight length jitter
        blen = base_len * (rng.uniform(0.56, 0.76) if internodal else rng.uniform(0.86, 1.08))
        orig = trunk_center(z0)
        rdir = Vector((math.cos(az), math.sin(az), 0.0))
        sdir = Vector((-math.sin(az), math.cos(az), 0.0))

        # Graceful gravity droop in lower/mid boughs + softly upturned Nordmann outer tips
        if t < 0.36:
            u = t / 0.36
            droop = -lerp(0.115, 0.072, u) * (blen / 0.54)
            tip_rise = lerp(0.005, 0.045, u)
        elif t < 0.72:
            u = (t - 0.36) / 0.36
            droop = -lerp(0.072, 0.024, u) * (blen / 0.42)
            tip_rise = lerp(0.045, 0.092, u)
        else:
            u = (t - 0.72) / 0.28
            droop = -lerp(0.024, 0.004, u)
            tip_rise = lerp(0.092, 0.115, u) * (blen / 0.18)
        droop *= rng.uniform(0.82, 1.20)
        tip_rise += rng.uniform(-0.018, 0.020)
        sway = rng.uniform(-0.055, 0.055) * blen

        segs = 6 if blen > 0.30 else 4
        r0 = lerp(0.016, 0.0042, t ** 0.85) * (0.72 if internodal else 1.0)
        pts, rads = [], []
        for k in range(segs + 1):
            s = k / segs
            z_off = droop * math.sin(s * math.pi) * (1.0 - 0.22 * s) + tip_rise * (s ** 1.85)
            z_off += lerp(-0.018, 0.050, t) * s
            horiz = blen * (s - 0.04 * (s ** 3))
            p = orig + rdir * horiz + sdir * (sway * math.sin(s * math.pi * 1.15)) + Vector((0.0, 0.0, z_off))
            if p.z < 0.225:
                p.z = 0.225 + 0.025 * s
            pts.append(p)
            rads.append(lerp(r0, 0.0018, s ** 0.82))
        return BranchCurve(pts, rads, True, internodal, t, blen, az)

    for wi, (wz, cnt) in enumerate(zip(whorl_zs, whorl_counts)):
        for bi in range(cnt):
            az = az_acc + (2.0 * math.pi * bi) / cnt + rng.uniform(-0.20, 0.20)
            z0 = wz + rng.uniform(-0.015, 0.015)
            primaries.append(make_primary(z0, az, internodal=False))
        az_acc += GOLDEN_ANGLE

        # Subtle internodal filler branches between lower/mid whorls
        if wi < len(whorl_zs) - 1 and wi <= 9 and wi % 2 == 0:
            nz = whorl_zs[wi + 1]
            icnt = 2 if wi < 6 else 1
            for ii in range(icnt):
                az = az_acc + (2.0 * math.pi * ii) / icnt + rng.uniform(-0.35, 0.35)
                primaries.append(make_primary(lerp(wz, nz, rng.uniform(0.40, 0.60)), az, internodal=True))
            az_acc += GOLDEN_ANGLE * 0.5

    # Small upper crown leader whorl at z = 1.795 (tapers naturally below the star coil!)
    for bi in range(4):
        az = az_acc + (2.0 * math.pi * bi) / 4.0 + rng.uniform(-0.2, 0.2)
        primaries.append(make_primary(1.795 + rng.uniform(-0.006, 0.006), az, internodal=True))

    # Secondary radiating lateral twigs
    secondaries: List[BranchCurve] = []
    for bc in primaries:
        if bc.length < 0.17:
            continue
        if bc.length >= 0.44:
            stations = [0.34, 0.70]
        elif bc.length >= 0.24:
            stations = [0.54]
        else:
            stations = []
        if bc.is_internodal and len(stations) > 1:
            stations = [stations[-1]]
        for st in stations:
            for side in (-1, 1):
                if bc.is_internodal and rng.random() < 0.32:
                    continue
                s0 = clamp(st + rng.uniform(-0.05, 0.05), 0.18, 0.84)
                p0, tg = sample_curve(bc.pts, s0)
                right, fwd, up = orthonormal_frame(tg)
                yaw = side * math.radians(rng.uniform(32.0, 50.0))
                pitch = math.radians(rng.uniform(-6.0, 14.0) + 10.0 * bc.bough_t)
                dv = (fwd * math.cos(yaw) + right * math.sin(yaw) + up * math.sin(pitch)).normalized()
                tlen = clamp(bc.length * lerp(0.46, 0.24, s0) * rng.uniform(0.84, 1.16), 0.055, 0.25)
                droop = -0.020 * (1.0 - bc.bough_t) * (tlen / 0.18)
                rise = 0.024 * (tlen / 0.18)
                pts, rads = [], []
                r0 = 0.0044 * (tlen / 0.20)
                for k in range(4):
                    u = k / 3.0
                    p = p0 + dv * (tlen * u) + Vector((0.0, 0.0, droop * math.sin(u * math.pi) + rise * u * u))
                    if p.z < 0.22:
                        p.z = 0.22 + 0.02 * u
                    pts.append(p)
                    rads.append(lerp(r0, 0.0012, u))
                secondaries.append(BranchCurve(pts, rads, False, bc.is_internodal, bc.bough_t, tlen, bc.az + yaw))

    samples: List[BranchSample] = []
    for bc in primaries + secondaries:
        steps = 8 if bc.is_primary else 5
        for k in range(1, steps + 1):
            s = k / steps
            p, tg = sample_curve(bc.pts, s)
            samples.append(BranchSample(p, tg, s, bc.is_primary, bc.bough_t, bc.length, bc.az))
    return primaries, secondaries, samples


# ---------------------------------------------------------------------------
# 1. hero_tree_foliage.glb (3 prims / 3 mats, 100% OPAQUE)
# ---------------------------------------------------------------------------

def build_foliage_objects(
    primaries: List[BranchCurve],
    secondaries: List[BranchCurve],
    mats: Dict[str, bpy.types.Material],
    rng: random.Random,
) -> List[bpy.types.Object]:
    # --- 1A. Sculpted bumpy ultra-dark shadowed spruce inner occlusion core ---
    bm_core = bmesh.new()
    uv_c = bm_core.loops.layers.uv.new("UVMap")
    col_c = bm_core.loops.layers.color.new("Col")
    n_z = 26
    n_a = 28
    rings = []
    for iz in range(n_z + 1):
        u = iz / n_z
        z = lerp(0.24, 1.83, u)
        tc = trunk_center(z)
        # Recessed deeply inside the outer canopy (0.46 -> 0.34) so it NEVER peeks out as a smooth cone!
        r_base = branch_radius_profile(z) * lerp(0.46, 0.34, u ** 0.85)
        if iz == 0:
            r_base *= 0.82
        elif iz == n_z:
            r_base = 0.004
        tier_bulge = 1.0 + 0.22 * math.sin(u * 15.0 * 2.0 * math.pi + 0.4) * (1.0 - 0.30 * u)
        ring = []
        for ia in range(n_a):
            ang = 2.0 * math.pi * ia / n_a
            lobe = (
                1.0
                + 0.22 * math.sin(ang * 5.0 + z * 10.5)
                + 0.14 * math.cos(ang * 9.0 - z * 14.0)
                + 0.08 * math.sin(ang * 13.0 + z * 20.0)
            )
            r = max(0.003, r_base * tier_bulge * lobe)
            p = tc + Vector((math.cos(ang) * r, math.sin(ang) * r, 0.0))
            ao = clamp(0.18 + 0.28 * (lobe - 0.56) / 0.88 + 0.08 * u, 0.14, 0.50)
            ring.append((bm_core.verts.new(p), ao, z, r))
        rings.append(ring)

    for iz in range(n_z):
        r0, r1 = rings[iz], rings[iz + 1]
        for ia in range(n_a):
            ian = (ia + 1) % n_a
            v00, a00, z0, _ = r0[ia]
            v10, a10, _, _ = r0[ian]
            v11, a11, z1, _ = r1[ian]
            v01, a01, _, _ = r1[ia]
            f = bm_core.faces.new((v00, v10, v11, v01))
            f.smooth = True
            ua = (ia / n_a) * 3.0
            ub = ((ia + 1) / n_a) * 3.0
            f.loops[0][uv_c].uv = (ua, z0 * 2.4)
            f.loops[1][uv_c].uv = (ub, z0 * 2.4)
            f.loops[2][uv_c].uv = (ub, z1 * 2.4)
            f.loops[3][uv_c].uv = (ua, z1 * 2.4)
            for lp, ao in zip(f.loops, (a00, a10, a11, a01)):
                lp[col_c] = (ao * 0.85, ao, ao * 0.90, 1.0)

    # Close bottom of core cleanly so looking up from underneath never reveals hollow shell
    bot_c = bm_core.verts.new(trunk_center(0.235))
    for ia in range(n_a):
        ian = (ia + 1) % n_a
        f = bm_core.faces.new((bot_c, rings[0][ian][0], rings[0][ia][0]))
        f.smooth = False
        for lp in f.loops:
            lp[uv_c].uv = (0.5, 0.5)
            lp[col_c] = (0.28, 0.34, 0.30, 1.0)
    core_obj = bm_to_obj(bm_core, "Tree_Inner_Core", mats["core"])

    # --- 1B. Visible dark-brown woody primary branch undersides (~2,400 tris, lean!) ---
    bm_br = bmesh.new()
    uv_b = bm_br.loops.layers.uv.new("UVMap")
    for bc in primaries:
        if bc.length < 0.14 or (bc.is_internodal and bc.bough_t > 0.50):
            continue
        # Decimate spine points slightly for tube mesh while keeping full curves for foliage placement
        pts_m = bc.pts[::2]
        rads_m = bc.radii[::2]
        if pts_m[-1] != bc.pts[-1]:
            pts_m = list(pts_m) + [bc.pts[-1]]
            rads_m = list(rads_m) + [bc.radii[-1]]
        sides = 4 if (not bc.is_internodal and bc.bough_t < 0.48) else 3
        add_tube(bm_br, uv_b, pts_m, rads_m, sides=sides, v_scale=5.5, cap_end=False, smooth=True, wrap_uv=True)
    for sc in secondaries:
        if sc.bough_t < 0.28 and sc.length >= 0.16 and not sc.is_internodal:
            add_tube(bm_br, uv_b, [sc.pts[0], sc.pts[-1]], [sc.radii[0] * 0.9, sc.radii[-1]], sides=3, v_scale=7.0, cap_end=False, smooth=True, wrap_uv=True)
    branches_obj = bm_to_obj(bm_br, "Tree_Branches", mats["bark_fol"])

    # --- 1C. ~1,900+ sculpted, curved, arched, V-folded 3D fir needle sprays (100% OPAQUE) ---
    bm_n = bmesh.new()
    uv_n = bm_n.loops.layers.uv.new("UVMap")
    col_n = bm_n.loops.layers.color.new("Col")

    # 2x2 atlas quadrant UV bounds (col, row_uv) with 2.2% safe padding
    q_bounds = {
        "deep": cell_uv_bounds(0, 1, 2, 2, pad=0.022),
        "mid": cell_uv_bounds(1, 1, 2, 2, pad=0.022),
        "fresh": cell_uv_bounds(0, 0, 2, 2, pad=0.022),
        "frost": cell_uv_bounds(1, 0, 2, 2, pad=0.022),
    }

    def pick_variant(pos: Vector, up_z: float, force_deep: bool = False) -> str:
        if force_deep:
            return "deep"
        tc = trunk_center(pos.z)
        rf = math.hypot(pos.x - tc.x, pos.y - tc.y) / max(0.05, foliage_outer_radius(pos.z))
        if rf < 0.48 or up_z < -0.22:
            return "deep"
        # Delicate powdery snow flocking on upward-facing outer tips (subtle wintry dusting, never solid white spikes)
        if up_z > 0.18 and rf > 0.60 and pos.z > 0.34:
            ang = math.atan2(pos.y, pos.x)
            drift = 0.5 + 0.5 * math.sin(ang * 2.4 + pos.z * 4.5 + 0.8)
            prob = lerp(0.16, 0.36, clamp((pos.z - 0.34) / 1.46, 0.0, 1.0)) * (0.64 + 0.66 * drift)
            if rng.random() < prob:
                return "frost"
        if rf > 0.66 and rng.random() < 0.66:
            return "fresh"
        return "mid" if rng.random() < 0.78 else "deep"

    def variant_vcol(var: str, rf: float, z: float, is_inner: bool) -> Tuple[Tuple[float, float, float], Tuple[float, float, float], Tuple[float, float, float]]:
        # Lift AO floor so albedo texture carries rich Nordmann fir saturation instead of crushing black
        ao_r = 0.68 + 0.32 * clamp(rf, 0.0, 1.0)
        z_lift = lerp(0.94, 1.06, clamp((z - 0.25) / 1.60, 0.0, 1.0))
        ao = ao_r * z_lift
        jit_g = rng.uniform(0.94, 1.06)
        jit_b = rng.uniform(0.92, 1.06)
        if is_inner:
            return (
                (0.50 * z_lift, 0.60 * z_lift, 0.54 * z_lift),
                (0.64 * z_lift, 0.76 * z_lift, 0.68 * z_lift),
                (0.76 * z_lift, 0.88 * z_lift, 0.78 * z_lift),
            )
        if var == "deep":
            return (
                (min(1.0, 0.64 * ao), min(1.0, 0.74 * ao * jit_g), min(1.0, 0.66 * ao * jit_b)),
                (min(1.0, 0.80 * ao), min(1.0, 0.90 * ao * jit_g), min(1.0, 0.82 * ao * jit_b)),
                (min(1.0, 0.92 * ao), min(1.0, 1.00 * ao * jit_g), min(1.0, 0.92 * ao * jit_b)),
            )
        if var == "frost":
            return (
                (min(1.0, 0.88 * ao), min(1.0, 0.94 * ao), min(1.0, 0.96 * ao)),
                (0.96, 0.99, 1.00),
                (1.00, 1.00, 1.00),
            )
        if var == "fresh":
            return (
                (min(1.0, 0.82 * ao), min(1.0, 0.94 * ao * jit_g), min(1.0, 0.84 * ao * jit_b)),
                (min(1.0, 0.94), min(1.0, 1.00 * jit_g), min(1.0, 0.94 * jit_b)),
                (1.00, 1.00, 0.98),
            )
        return (
            (min(1.0, 0.76 * ao), min(1.0, 0.88 * ao * jit_g), min(1.0, 0.78 * ao * jit_b)),
            (min(1.0, 0.90), min(1.0, 0.98 * jit_g), min(1.0, 0.90 * jit_b)),
            (0.98, 1.00, 0.96),
        )

    def add_shoot(
        origin: Vector, fwd: Vector, right: Vector, up: Vector,
        length: float, width: float, v_fold: float, arch: float, tip_lift: float,
        qb: Tuple[float, float, float, float],
        cb: Tuple[float, float, float], cm: Tuple[float, float, float], ct: Tuple[float, float, float],
        flip_u: bool,
    ) -> None:
        """Append a slender curved V-folded 4-tri 3D Nordmann fir shoot."""
        hw = width * 0.5
        u0, u1, v0, v1 = qb

        def mk(xn: float, v: float):
            zc = length * (arch * v * (1.0 - v) + tip_lift * v * v)
            zcup = abs(xn) * hw * v_fold * (0.40 + 0.60 * v)
            p = origin + fwd * (v * length) + right * (xn * hw) + up * (zc + zcup)
            ur = 0.5 + xn * 0.5
            if flip_u:
                ur = 1.0 - ur
            uv = (lerp(u0, u1, clamp(ur, 0.0, 1.0)), lerp(v0, v1, clamp(v, 0.0, 1.0)))
            if v < 0.5:
                t = v * 2.0
                c = (lerp(cb[0], cm[0], t), lerp(cb[1], cm[1], t), lerp(cb[2], cm[2], t))
            else:
                t = (v - 0.5) * 2.0
                c = (lerp(cm[0], ct[0], t), lerp(cm[1], ct[1], t), lerp(cm[2], ct[2], t))
            el = 0.88 + 0.14 * abs(xn)
            return bm_n.verts.new(p), uv, (min(1.0, c[0] * el), min(1.0, c[1] * el), min(1.0, c[2] * el), 1.0)

        def tri(a, b, c):
            try:
                f = bm_n.faces.new((a[0], b[0], c[0]))
                f.smooth = True
                f.loops[0][uv_n].uv = a[1]
                f.loops[1][uv_n].uv = b[1]
                f.loops[2][uv_n].uv = c[1]
                f.loops[0][col_n] = a[2]
                f.loops[1][col_n] = b[2]
                f.loops[2][col_n] = c[2]
            except ValueError:
                pass

        # Slender feathery Nordmann fir shoot (4 tris, narrower natural silhouette)
        vm = rng.uniform(0.38, 0.48)
        s0 = mk(0.0, 0.0)
        s1 = mk(0.0, 0.50)
        s2 = mk(0.0, 1.0)
        r1 = mk(rng.uniform(0.92, 1.06), vm)
        l1 = mk(-rng.uniform(0.92, 1.06), vm)
        tri(s0, r1, s1)
        tri(s1, r1, s2)
        tri(s0, s1, l1)
        tri(s1, s2, l1)

    def spawn_shoot_rot(
        base: Vector, fwd: Vector, right: Vector, up: Vector,
        yaw_d: float, pitch_d: float, roll_d: float,
        length: float, width: float, v_fold: float, arch: float, tip_lift: float,
        qb: Tuple[float, float, float, float], cb, cm, ct,
    ) -> None:
        yw, pi, rl = math.radians(yaw_d), math.radians(pitch_d), math.radians(roll_d)
        lf = (fwd * math.cos(yw) + right * math.sin(yw) + up * math.sin(pi)).normalized()
        lr0 = lf.cross(up)
        if lr0.length_squared < 1e-6:
            lr0 = lf.cross(Vector((0.0, 0.0, 1.0)))
        if lr0.length_squared < 1e-6:
            return
        lr0.normalize()
        lu0 = lr0.cross(lf).normalized()
        cr, sr = math.cos(rl), math.sin(rl)
        lr = lr0 * cr + lu0 * sr
        lu = -lr0 * sr + lu0 * cr
        add_shoot(base - lf * (length * 0.06), lf, lr, lu, length, width, v_fold, arch, tip_lift, qb, cb, cm, ct, rng.random() < 0.5)

    spray_count = 0

    def spawn_spray(
        pos: Vector, direction: Vector, length: float, width_ratio: float,
        roll_d: float, n_shoots: int = 5, force_deep: bool = False, is_inner: bool = False,
        arch: float = 0.09, tip_lift: float = 0.11,
    ) -> None:
        nonlocal spray_count
        spray_count += 1
        r0, fwd, u0 = orthonormal_frame(direction)
        # Keep top generally facing upward so snow-flocked tips & front faces align naturally
        if u0.z < -0.25 and not is_inner:
            u0 = -u0
            r0 = -r0
        rl = math.radians(roll_d)
        cr, sr = math.cos(rl), math.sin(rl)
        right = r0 * cr + u0 * sr
        up = -r0 * sr + u0 * cr

        var = pick_variant(pos, up.z, force_deep=force_deep)
        tc = trunk_center(pos.z)
        rf = math.hypot(pos.x - tc.x, pos.y - tc.y) / max(0.05, foliage_outer_radius(pos.z))
        qb = q_bounds[var]
        cb, cm, ct = variant_vcol(var, rf, pos.z, is_inner)
        w = max(0.011, length * width_ratio * 0.64)
        vf = rng.uniform(0.66, 0.98)
        base = pos - fwd * (length * 0.06)

        # Central arched leader shoot
        spawn_shoot_rot(base, fwd, right, up, 0.0, 2.0, 0.0, length, w, vf, arch, tip_lift, qb, cb, cm, ct)
        if n_shoots >= 3:
            p1 = base + fwd * (length * 0.14) + up * (length * arch * 0.10)
            for side in (-1.0, 1.0):
                spawn_shoot_rot(
                    p1, fwd, right, up,
                    side * rng.uniform(34.0, 50.0), rng.uniform(-6.0, 12.0), side * rng.uniform(28.0, 52.0),
                    length * rng.uniform(0.76, 0.88), w * rng.uniform(0.88, 1.02),
                    vf * 1.06, arch * 0.85, tip_lift, qb, cb, cm, ct,
                )
        if n_shoots >= 4:
            # Raised 3D dorsal bottlebrush shoot for cylindrical needle fullness
            spawn_shoot_rot(
                base + fwd * (length * 0.18), fwd, right, up,
                rng.uniform(-18.0, 18.0), rng.uniform(20.0, 34.0), rng.uniform(-42.0, 42.0),
                length * rng.uniform(0.70, 0.84), w * 0.90, vf * 1.12, arch * 0.78, tip_lift * 0.92, qb, cb, cm, ct,
            )
        if n_shoots >= 5:
            p2 = base + fwd * (length * 0.36) + up * (length * (arch * 0.22 + tip_lift * 0.14))
            for side in (-1.0, 1.0):
                spawn_shoot_rot(
                    p2, fwd, right, up,
                    side * rng.uniform(24.0, 38.0), rng.uniform(4.0, 18.0), side * rng.uniform(20.0, 42.0),
                    length * rng.uniform(0.60, 0.74), w * rng.uniform(0.82, 0.96),
                    vf * 1.16, arch * 0.82, tip_lift * 1.08, qb, cm, cm, ct,
                )
        if n_shoots >= 6:
            # Fine forward tip plume pair for delicate feathery fir silhouette
            p3 = base + fwd * (length * 0.58) + up * (length * (arch * 0.24 + tip_lift * 0.28))
            for side in (-1.0, 1.0):
                spawn_shoot_rot(
                    p3, fwd, right, up,
                    side * rng.uniform(14.0, 26.0), rng.uniform(8.0, 20.0), side * rng.uniform(14.0, 32.0),
                    length * rng.uniform(0.44, 0.56), w * rng.uniform(0.74, 0.88),
                    vf * 1.18, arch * 0.74, tip_lift * 1.12, qb, cm, ct, ct,
                )

    # 1) Along primary boughs (lush dense overlapping bottlebrush sprays — zero exposed inner cone!)
    for bc in primaries:
        # Smoothly taper upper crown sprays so the apex comes to a crisp delicate point below the star
        crown_taper = lerp(1.0, 0.52, smoothstep(0.84, 1.0, bc.bough_t))
        sz = lerp(1.12, 0.48, bc.bough_t ** 1.05) * crown_taper
        step_m = 0.106 if not bc.is_internodal else 0.138
        n_st = max(2, int(bc.length / step_m))
        for k in range(1, n_st + 1):
            s = k / n_st
            p, tg = sample_curve(bc.pts, s)
            right, fwd, up = orthonormal_frame(tg)
            is_in = s < 0.42
            L = rng.uniform(0.185, 0.228) * sz if is_in else rng.uniform(0.155, 0.198) * sz
            wr = rng.uniform(0.40, 0.48) if is_in else rng.uniform(0.28, 0.34)

            for side in (-1.0, 1.0):
                yw = side * math.radians(rng.uniform(28.0, 58.0))
                pi = math.radians(rng.uniform(-16.0, 16.0))
                d = (fwd * math.cos(yw) + right * math.sin(yw) + up * math.sin(pi)).normalized()
                spawn_spray(p, d, L * rng.uniform(0.90, 1.10), wr, side * rng.uniform(16.0, 38.0), n_shoots=4 if is_in else 6, force_deep=is_in)

            # Upper crest & slight drooping front tuft for full 3D plush bough volume
            if k % 2 == 1:
                yw = math.radians(rng.uniform(-24.0, 24.0))
                pi = math.radians(rng.uniform(18.0, 38.0))
                d = (fwd * math.cos(yw) + right * math.sin(yw) + up * math.sin(pi)).normalized()
                spawn_spray(p + up * 0.006, d, L * 0.90, wr * 0.98, rng.uniform(-32.0, 32.0), n_shoots=3, force_deep=is_in)
            elif not is_in and bc.bough_t < 0.78:
                yw = math.radians(rng.uniform(-22.0, 22.0))
                pi = math.radians(rng.uniform(-26.0, -10.0))
                d = (fwd * math.cos(yw) + right * math.sin(yw) + up * math.sin(pi)).normalized()
                spawn_spray(p - up * 0.006, d, L * 0.88, wr * 1.02, rng.uniform(-28.0, 28.0), n_shoots=3, force_deep=False, arch=0.06, tip_lift=0.04)

        # Proud 3-spray terminal fan at bough tip
        pt = bc.pts[-1]
        tg = (bc.pts[-1] - bc.pts[-2]).normalized()
        right, fwd, up = orthonormal_frame(tg)
        Lt = rng.uniform(0.140, 0.174) * sz
        fan = ((0.0, 10.0, 0.0, 6), (-36.0, 4.0, -24.0, 4), (36.0, 4.0, 24.0, 4)) if not bc.is_internodal else ((-22.0, 6.0, -14.0, 4), (22.0, 6.0, 14.0, 4))
        for ywd, pid, rld, ns in fan:
            yw, pi = math.radians(ywd), math.radians(pid)
            d = (fwd * math.cos(yw) + right * math.sin(yw) + up * math.sin(pi)).normalized()
            spawn_spray(pt, d, Lt, rng.uniform(0.25, 0.31), rld, n_shoots=ns, arch=0.10, tip_lift=0.13)

    # 2) Along secondary lateral twigs
    for sc in secondaries:
        sz = lerp(1.02, 0.48, sc.bough_t ** 1.05)
        n_st = max(1, int(sc.length / 0.148))
        for k in range(1, n_st + 1):
            s = k / n_st
            p, tg = sample_curve(sc.pts, s)
            right, fwd, up = orthonormal_frame(tg)
            L = rng.uniform(0.135, 0.172) * sz
            wr = rng.uniform(0.28, 0.34)
            for side in (-1.0, 1.0):
                yw = side * math.radians(rng.uniform(26.0, 52.0))
                pi = math.radians(rng.uniform(-12.0, 14.0))
                d = (fwd * math.cos(yw) + right * math.sin(yw) + up * math.sin(pi)).normalized()
                spawn_spray(p, d, L, wr, side * rng.uniform(16.0, 40.0), n_shoots=3)

        pt = sc.pts[-1]
        tg = (sc.pts[-1] - sc.pts[-2]).normalized()
        right, fwd, up = orthonormal_frame(tg)
        Lt = rng.uniform(0.128, 0.160) * sz
        spawn_spray(pt, (fwd + up * 0.16).normalized(), Lt, rng.uniform(0.25, 0.31), rng.uniform(-18.0, 18.0), n_shoots=6, tip_lift=0.12)

    # 3) Dense inner-to-mid bridging sprays (eliminates any exposed inner core from every 360 deg angle)
    az = 0.25
    for i in range(122):
        u = i / 121.0
        z = lerp(0.27, 1.70, u)
        r_off = branch_radius_profile(z) * rng.uniform(0.32, 0.62)
        tc = trunk_center(z)
        pos = tc + Vector((math.cos(az) * r_off, math.sin(az) * r_off, 0.0))
        d = Vector((math.cos(az), math.sin(az), rng.uniform(-0.32, 0.18))).normalized()
        L = lerp(0.228, 0.105, u) * rng.uniform(0.88, 1.14)
        spawn_spray(pos, d, L, rng.uniform(0.42, 0.50), rng.uniform(-44.0, 44.0), n_shoots=4, force_deep=(r_off < branch_radius_profile(z) * 0.48), is_inner=(r_off < branch_radius_profile(z) * 0.48), arch=0.08, tip_lift=0.03)
        az += GOLDEN_ANGLE

    # 4) Upright tapered crown leader spire (naturally pointed, z = 1.66 .. 1.815 m, no flat haircut!)
    az = 0.7
    for i in range(42):
        u = i / 41.0
        z = lerp(1.66, 1.815, u)
        r_off = lerp(0.028, 0.002, u ** 1.15)
        tc = trunk_center(z)
        pos = tc + Vector((math.cos(az) * r_off, math.sin(az) * r_off, 0.0))
        oxy = lerp(0.84, 0.16, u)
        d = Vector((math.cos(az) * oxy, math.sin(az) * oxy, 0.96)).normalized()
        L = lerp(0.072, 0.026, u) * rng.uniform(0.92, 1.06)
        spawn_spray(pos, d, L, rng.uniform(0.24, 0.30), rng.uniform(-18.0, 18.0), n_shoots=3, arch=0.06, tip_lift=0.08)
        az += GOLDEN_ANGLE

    # Softly keep outer radius <= 0.695 m & clear of gift lids (z >= 0.175); crown spire tapers naturally without flat clamp
    for v in bm_n.verts:
        r_xy = math.hypot(v.co.x, v.co.y)
        if r_xy > 0.695:
            sc_r = 0.695 / r_xy
            v.co.x *= sc_r
            v.co.y *= sc_r
        if v.co.z < 0.175:
            v.co.z = 0.175

    nm = bpy.data.meshes.new("Tree_Needles_Mesh")
    bm_n.normal_update()
    bm_n.to_mesh(nm)
    bm_n.free()
    nm.polygons.foreach_set("use_smooth", [True] * len(nm.polygons))
    nm.materials.append(mats["foliage"])
    nm.update()

    # Volumetric blended outward-upward custom normals for soft plush depth while preserving V-fold sparkle
    radial_w = 0.42
    norms = []
    for lp in nm.loops:
        v = nm.vertices[lp.vertex_index]
        tc = trunk_center(v.co.z)
        out = Vector((v.co.x - tc.x, v.co.y - tc.y, 0.0))
        rl = out.length
        out = ((out / rl) * 0.84 + Vector((0.0, 0.0, 0.54))).normalized() if rl > 1e-4 else Vector((0.0, 0.0, 1.0))
        vn = v.normal if v.normal.length_squared > 1e-8 else out
        norms.append(vn.lerp(out, radial_w).normalized())
    nm.normals_split_custom_set(norms)
    nm.update()

    needles_obj = bpy.data.objects.new("Tree_Needles", nm)
    bpy.context.scene.collection.objects.link(needles_obj)
    print(f"  [foliage] sprays={spray_count}, needles_tris={sum(len(p.vertices)-2 for p in nm.polygons)}")
    return [core_obj, branches_obj, needles_obj]


# ---------------------------------------------------------------------------
# 2. hero_tree_base.glb (3 prims / 3 mats)
# ---------------------------------------------------------------------------

def _append_beveled_box_uv(
    bm: bmesh.types.BMesh, uv_l, center: Vector, size: Vector, rot_z: float,
    bevel_w: float, uv_bounds: Tuple[float, float, float, float], tile_scale: float = 4.2,
) -> None:
    rot = Matrix.Rotation(rot_z, 4, "Z")
    rot_inv = rot.inverted()
    mat = Matrix.Translation(center) @ rot @ Matrix.Diagonal((size.x, size.y, size.z, 1.0))
    prev_faces = set(bm.faces)
    ret = bmesh.ops.create_cube(bm, size=1.0, matrix=mat)
    verts = ret["verts"]
    edges = list({e for v in verts for e in v.link_edges})
    bmesh.ops.bevel(bm, geom=edges, offset=bevel_w, segments=1, affect="EDGES", clamp_overlap=True)
    faces = [f for f in bm.faces if f not in prev_faces]
    u0, u1, v0, v1 = uv_bounds
    for f in faces:
        f.normal_update()
        f.smooth = False
        ln = (rot_inv.to_3x3() @ f.normal)
        ax, ay, az = abs(ln.x), abs(ln.y), abs(ln.z)
        for lp in f.loops:
            lc = rot_inv @ (lp.vert.co - center)
            if az >= ax and az >= ay:
                uu = lc.x / max(size.x, 1e-4) + 0.5
                vv = lc.y / max(size.y, 1e-4) + 0.5
            elif ax >= ay:
                uu = lc.y / max(size.y, 1e-4) + 0.5
                vv = lc.z / max(size.z, 1e-4) + 0.5
            else:
                uu = lc.x / max(size.x, 1e-4) + 0.5
                vv = lc.z / max(size.z, 1e-4) + 0.5
            lp[uv_l].uv = (lerp(u0, u1, clamp(uu, 0.0, 1.0)), lerp(v0, v1, clamp(vv, 0.0, 1.0)))


def _append_ribbon_strip(
    bm: bmesh.types.BMesh, uv_l, spine: Sequence[Vector], up_vecs: Sequence[Vector],
    widths: Sequence[float], camber: float, uv_bounds: Tuple[float, float, float, float],
    along_u: bool = False, smooth: bool = True,
) -> None:
    u0, u1, v0, v1 = uv_bounds
    xs = (-0.5, 0.0, 0.5)
    cs = (0.0, camber, 0.0)
    rows = []
    cum = 0.0
    for k, p in enumerate(spine):
        tg = (spine[1] - spine[0]) if k == 0 else ((spine[-1] - spine[-2]) if k == len(spine) - 1 else (spine[k + 1] - spine[k - 1]))
        right, _, up = orthonormal_frame(tg, up_vecs[k])
        w = widths[k]
        rows.append(([bm.verts.new(p + right * (xn * w) + up * c) for xn, c in zip(xs, cs)], cum))
        if k < len(spine) - 1:
            cum += (spine[k + 1] - spine[k]).length
    tot = max(cum, 1e-5)
    for k in range(len(rows) - 1):
        r0, l0 = rows[k]
        r1, l1 = rows[k + 1]
        t0, t1 = l0 / tot, l1 / tot
        for i in range(2):
            s0, s1 = i * 0.5, (i + 1) * 0.5
            f = bm.faces.new((r0[i], r0[i + 1], r1[i + 1], r1[i]))
            f.smooth = smooth
            if along_u:
                f.loops[0][uv_l].uv = (t0 * tot * 5.0, lerp(v0, v1, s0))
                f.loops[1][uv_l].uv = (t0 * tot * 5.0, lerp(v0, v1, s1))
                f.loops[2][uv_l].uv = (t1 * tot * 5.0, lerp(v0, v1, s1))
                f.loops[3][uv_l].uv = (t1 * tot * 5.0, lerp(v0, v1, s0))
            else:
                f.loops[0][uv_l].uv = (lerp(u0, u1, s0), lerp(v0, v1, t0))
                f.loops[1][uv_l].uv = (lerp(u0, u1, s1), lerp(v0, v1, t0))
                f.loops[2][uv_l].uv = (lerp(u0, u1, s1), lerp(v0, v1, t1))
                f.loops[3][uv_l].uv = (lerp(u0, u1, s0), lerp(v0, v1, t1))


def _append_gift_box(
    bm: bmesh.types.BMesh, uv_l, pos_xy: Tuple[float, float], size: Tuple[float, float, float],
    rot_z: float, wrap_uv: Tuple[float, float, float, float], rib_uv: Tuple[float, float, float, float],
    rng: random.Random,
) -> None:
    sx, sy, sz = size
    # Seat box cleanly on the skirt surface (sample 4 corners + center, rest slightly nestled)
    rot = Matrix.Rotation(rot_z, 3, "Z")
    zs = [skirt_height(pos_xy[0], pos_xy[1])]
    for dx in (-0.42, 0.42):
        for dy in (-0.42, 0.42):
            off = rot @ Vector((dx * sx, dy * sy, 0.0))
            zs.append(skirt_height(pos_xy[0] + off.x, pos_xy[1] + off.y))
    z_bot = min(zs) + 0.002
    lid_h = clamp(sz * 0.20, 0.022, 0.032)
    body_h = sz - lid_h

    # Main box body + crisp overhanging lid lip
    _append_beveled_box_uv(bm, uv_l, Vector((pos_xy[0], pos_xy[1], z_bot + body_h * 0.5)), Vector((sx, sy, body_h)), rot_z, 0.0025, wrap_uv)
    _append_beveled_box_uv(bm, uv_l, Vector((pos_xy[0], pos_xy[1], z_bot + body_h + lid_h * 0.5)), Vector((sx + 0.007, sy + 0.007, lid_h)), rot_z, 0.0025, wrap_uv)

    # Crisp cross satin ribbon bands hugging body & lid
    rw = clamp(min(sx, sy) * 0.145, 0.018, 0.026)
    rt = 0.0022
    top_z = z_bot + sz
    _append_beveled_box_uv(bm, uv_l, Vector((pos_xy[0], pos_xy[1], z_bot + sz * 0.5)), Vector((sx + 0.010 + rt, rw, sz + rt * 1.4)), rot_z, 0.0008, rib_uv)
    _append_beveled_box_uv(bm, uv_l, Vector((pos_xy[0], pos_xy[1], z_bot + sz * 0.5)), Vector((rw, sy + 0.010 + rt, sz + rt * 1.4)), rot_z, 0.0008, rib_uv)

    # Sculpted 6-loop plump satin florist bow + center knot + 2 curling swallowtail tails
    knot_c = Vector((pos_xy[0], pos_xy[1], top_z + 0.004))
    sc = clamp(min(sx, sy) / 0.16, 0.80, 1.22)
    for li in range(6):
        ang = (2.0 * math.pi * li) / 6.0 + rng.uniform(-0.14, 0.14)
        ll = 0.044 * sc * rng.uniform(0.92, 1.08)
        lh = 0.032 * sc * (1.16 if li % 2 == 0 else 0.88)
        dxy = rot @ Vector((math.cos(ang), math.sin(ang), 0.0))
        spine, ups, ws = [], [], []
        segs = 10
        for k in range(segs + 1):
            u = k / segs
            th = u * 2.0 * math.pi
            rad_f = math.sin(u * math.pi)
            r_out = ll * (0.52 * (1.0 - math.cos(th)))
            z_up = lh * (0.5 + 0.45 * math.sin(th - math.pi * 0.35)) * rad_f
            spine.append(knot_c + dxy * r_out + Vector((0.0, 0.0, z_up)))
            ups.append((dxy * (-math.cos(th) * 0.5) + Vector((0.0, 0.0, 1.0))).normalized())
            ws.append(rw * lerp(0.55, 1.08, rad_f))
        _append_ribbon_strip(bm, uv_l, spine, ups, ws, 0.002 * sc, rib_uv, along_u=False, smooth=True)

    # Center knot pillow
    add_uv_sphere(bm, uv_l, knot_c + Vector((0.0, 0.0, 0.008 * sc)), 0.011 * sc, 6, 4, rib_uv)

    # 2 curling ribbon tails
    for side in (-1.0, 1.0):
        ang = side * 0.58 + 0.25
        dxy = rot @ Vector((math.cos(ang), math.sin(ang), 0.0))
        sxy = rot @ Vector((-math.sin(ang), math.cos(ang), 0.0))
        spine, ups, ws = [], [], []
        for k in range(7):
            u = k / 6.0
            dist = 0.058 * sc * u
            z_t = 0.012 * sc * math.sin(u * math.pi * 1.15) * (1.0 - u * 0.6) + 0.002
            spine.append(knot_c + dxy * dist + sxy * (side * 0.010 * sc * u * u) + Vector((0.0, 0.0, z_t)))
            ups.append(Vector((0.0, 0.0, 1.0)))
            ws.append(rw * lerp(0.65, 0.92, u))
        _append_ribbon_strip(bm, uv_l, spine, ups, ws, 0.0012, rib_uv, along_u=False, smooth=True)


def build_base_objects(mats: Dict[str, bpy.types.Material], rng: random.Random) -> List[bpy.types.Object]:
    # --- 2A. Soft radial contact shadow disc at y = 0.001 ---
    bm_sh = bmesh.new()
    uv_s = bm_sh.loops.layers.uv.new("UVMap")
    r_sh = 0.94
    segs = 36
    vc = bm_sh.verts.new((0.0, 0.0, 0.001))
    ring = [bm_sh.verts.new((math.cos(2 * math.pi * i / segs) * r_sh, math.sin(2 * math.pi * i / segs) * r_sh, 0.001)) for i in range(segs)]
    for i in range(segs):
        f = bm_sh.faces.new((vc, ring[i], ring[(i + 1) % segs]))
        f.smooth = True
        for lp in f.loops:
            lp[uv_s].uv = (lp.vert.co.x / (2.0 * r_sh) + 0.5, lp.vert.co.y / (2.0 * r_sh) + 0.5)
    shadow_obj = bm_to_obj(bm_sh, "Tree_Contact_Shadow", mats["shadow"])

    # --- 2B. Softly pleated quilted cream-ivory velvet tree skirt with tucked hem ---
    bm_sk = bmesh.new()
    uv_k = bm_sk.loops.layers.uv.new("UVMap")
    na = 64
    nr = 13
    r_in = 0.195
    sk_rings = []
    for ir in range(nr + 1):
        u = ir / nr
        # Slight extra density near outer rolled trim hem
        u_r = u if u < 0.80 else lerp(0.80, 1.0, ((u - 0.80) / 0.20) ** 0.82)
        ring = []
        for ia in range(na):
            ang = 2.0 * math.pi * ia / na
            rm = skirt_outer_radius(ang)
            if ir == nr:
                # Tucked hem lip down to floor (z = 0.002)
                r = rm - 0.003
                z = 0.002
                uv_r = 0.985
            else:
                r = lerp(r_in, rm, u_r)
                x, y = math.cos(ang) * r, math.sin(ang) * r
                z = skirt_height(x, y)
                # Normalized radial UV so burgundy/gold trim stays constant width around organic edge
                uv_r = lerp(0.24, 0.975, u_r)
            x, y = math.cos(ang) * r, math.sin(ang) * r
            uv = (0.5 + math.cos(ang) * uv_r * 0.495, 0.5 + math.sin(ang) * uv_r * 0.495)
            ring.append((bm_sk.verts.new((x, y, z)), uv))
        sk_rings.append(ring)

    for ir in range(nr):
        r0, r1 = sk_rings[ir], sk_rings[ir + 1]
        for ia in range(na):
            ian = (ia + 1) % na
            f = bm_sk.faces.new((r0[ia][0], r1[ia][0], r1[ian][0], r0[ian][0]))
            f.smooth = True
            f.loops[0][uv_k].uv = r0[ia][1]
            f.loops[1][uv_k].uv = r1[ia][1]
            f.loops[2][uv_k].uv = r1[ian][1]
            f.loops[3][uv_k].uv = r0[ian][1]
    bmesh.ops.recalc_face_normals(bm_sk, faces=bm_sk.faces)
    skirt_obj = bm_to_obj(bm_sk, "Tree_Skirt", mats["skirt"])

    # --- 2C. Merged base props (trunk + woven willow collar + moss + 4 wrapped presents) ---
    bm_p = bmesh.new()
    uv_p = bm_p.loops.layers.uv.new("UVMap")

    uv_bark = cell_uv_bounds(0, 2, 3, 3, pad=0.025)
    uv_wicker = cell_uv_bounds(1, 2, 3, 3, pad=0.025)
    uv_moss = cell_uv_bounds(2, 2, 3, 3, pad=0.025)
    uv_w_burg = cell_uv_bounds(0, 1, 3, 3, pad=0.025)
    uv_w_emer = cell_uv_bounds(1, 1, 3, 3, pad=0.025)
    uv_w_gold = cell_uv_bounds(2, 1, 3, 3, pad=0.025)
    uv_w_ivor = cell_uv_bounds(0, 0, 3, 3, pad=0.025)
    uv_r_gold = cell_uv_bounds(1, 0, 3, 3, pad=0.025)
    uv_r_crim = cell_uv_bounds(2, 0, 3, 3, pad=0.025)

    # Trunk (z = 0.0 .. 1.900 m) with flared fluted base
    t_steps = 20
    t_sides = 12
    t_pts, t_rads = [], []
    for i in range(t_steps + 1):
        u = i / t_steps
        z = u * TRUNK_HEIGHT
        r = 0.044 * (1.0 - 0.84 * (u ** 0.90))
        if z < 0.28:
            r += 0.011 * ((0.28 - z) / 0.28) ** 1.6
        t_pts.append(trunk_center(z))
        t_rads.append(r)
    add_tube(bm_p, uv_p, t_pts, t_rads, sides=t_sides, uv_bounds=uv_bark, tile_u=2, v_period=0.38, cap_start=True, cap_end=True, smooth=True, wrap_uv=False)

    # Woven willow / rattan tapered collar (z = 0.0 .. 0.232 m) with rolled braided top & bottom rims
    c_sides = 36
    c_prof = [
        (0.000, 0.244),
        (0.012, 0.252),
        (0.026, 0.243),
        (0.075, 0.230),
        (0.130, 0.214),
        (0.185, 0.197),
        (0.214, 0.190),
        (0.226, 0.197),
        (0.234, 0.188),
        (0.224, 0.175),
        (0.205, 0.173),
    ]
    c_rings = []
    for z, rad in c_prof:
        ring = []
        for s in range(c_sides):
            a = 2.0 * math.pi * s / c_sides
            wob = 1.0 + 0.012 * math.sin(a * 9.0 + z * 12.0)
            ring.append(bm_p.verts.new((math.cos(a) * rad * wob, math.sin(a) * rad * wob, z)))
        c_rings.append((ring, z))
    for i in range(len(c_rings) - 1):
        r0, z0 = c_rings[i]
        r1, z1 = c_rings[i + 1]
        va = lerp(uv_wicker[2], uv_wicker[3], clamp(z0 / 0.235, 0.0, 1.0))
        vb = lerp(uv_wicker[2], uv_wicker[3], clamp(z1 / 0.235, 0.0, 1.0))
        for s in range(c_sides):
            sn = (s + 1) % c_sides
            tu0 = (s % 6) / 6.0
            tu1 = ((s % 6) + 1) / 6.0
            ua = lerp(uv_wicker[0], uv_wicker[1], tu0)
            ub = lerp(uv_wicker[0], uv_wicker[1], tu1)
            f = bm_p.faces.new((r0[s], r0[sn], r1[sn], r1[s]))
            f.smooth = True
            f.loops[0][uv_p].uv = (ua, va)
            f.loops[1][uv_p].uv = (ub, va)
            f.loops[2][uv_p].uv = (ub, vb)
            f.loops[3][uv_p].uv = (ua, vb)

    # Dark velvety forest moss bed inside collar
    m_vc = bm_p.verts.new((0.0, 0.0, 0.222))
    m_mid = []
    m_out = []
    for s in range(20):
        a = 2.0 * math.pi * s / 20
        m_mid.append(bm_p.verts.new((math.cos(a) * 0.105, math.sin(a) * 0.105, 0.218 + 0.006 * math.sin(a * 5.0))))
        m_out.append(bm_p.verts.new((math.cos(a) * 0.174, math.sin(a) * 0.174, 0.208)))
    mu, mv = 0.5 * (uv_moss[0] + uv_moss[1]), 0.5 * (uv_moss[2] + uv_moss[3])
    mru, mrv = 0.45 * (uv_moss[1] - uv_moss[0]), 0.45 * (uv_moss[3] - uv_moss[2])
    for s in range(20):
        sn = (s + 1) % 20
        for verts in ((m_vc, m_mid[s], m_mid[sn]), (m_mid[s], m_out[s], m_out[sn], m_mid[sn])):
            f = bm_p.faces.new(verts)
            f.smooth = True
            for lp in f.loops:
                lp[uv_p].uv = (mu + (lp.vert.co.x / 0.18) * mru, mv + (lp.vert.co.y / 0.18) * mrv)

    # 4 richly wrapped decorative static Christmas present boxes (in Blender XY, front faces -Y)
    gift_specs = [
        # (x, y), (sx, sy, sz), rot_z_deg, wrap_uv, ribbon_uv
        ((-0.26, -0.34), (0.23, 0.18, 0.135), 24.0, uv_w_burg, uv_r_gold),    # front-left burgundy velvet
        ((0.06, -0.40), (0.21, 0.16, 0.118), -16.0, uv_w_emer, uv_r_gold),    # front-center-right forest emerald
        ((0.36, -0.22), (0.165, 0.160, 0.155), 38.0, uv_w_gold, uv_r_crim),   # front-right champagne gold foil
        ((-0.22, 0.36), (0.20, 0.16, 0.125), -28.0, uv_w_ivor, uv_r_crim),    # back-left warm cream linen (360° polish)
    ]
    for xy, sz, rdeg, wuv, ruv in gift_specs:
        _append_gift_box(bm_p, uv_p, xy, sz, math.radians(rdeg), wuv, ruv, rng)

    # Clamp base props strictly flush on floor z >= 0.000
    for v in bm_p.verts:
        if v.co.z < 0.0:
            v.co.z = 0.0
    bmesh.ops.recalc_face_normals(bm_p, faces=bm_p.faces)
    props_obj = bm_to_obj(bm_p, "Tree_Base_Props", mats["base_props"])

    # Bake soft BVH contact AO onto quilted skirt & woven collar/gifts
    bake_vertex_ao(skirt_obj, [skirt_obj, props_obj], max_dist=0.22, min_ao=0.46, n_rays=20, strength=0.68)
    bake_vertex_ao(props_obj, [skirt_obj, props_obj], max_dist=0.14, min_ao=0.58, n_rays=14, strength=0.48)

    return [shadow_obj, skirt_obj, props_obj]


# ---------------------------------------------------------------------------
# 3. hero_tree_decor.glb (4 prims / 4 mats)
# ---------------------------------------------------------------------------

def _append_tree_bow(
    bm: bmesh.types.BMesh, uv_l, pos: Vector, out_dir: Vector, scale: float,
    rib_uv: Tuple[float, float, float, float], tilt_deg: float = 0.0,
) -> None:
    """Append a plush, silky-rounded tied velvet/satin ribbon bow perched on an outer bough tip."""
    fwd0 = Vector((out_dir.x, out_dir.y, 0.24)).normalized()
    r0, fwd, u0 = orthonormal_frame(fwd0, Vector((0.0, 0.0, 1.0)))
    tl = math.radians(tilt_deg)
    right = r0 * math.cos(tl) + u0 * math.sin(tl)
    up = -r0 * math.sin(tl) + u0 * math.cos(tl)
    rw = 0.025 * scale

    # 2 plump outer teardrop loops + 2 fuller angled inner loops (11 smooth segs each)
    for layer_sc, z_bias, spread_a in ((1.0, 0.04, 0.14), (0.66, 0.24, -0.10)):
        for side in (-1.0, 1.0):
            spine, ups, ws = [], [], []
            segs = 11
            for k in range(segs + 1):
                u = k / segs
                th = u * 2.0 * math.pi
                rf = math.sin(u * math.pi)
                x = side * 0.058 * scale * layer_sc * (0.50 * (1.0 - math.cos(th)))
                z = (0.028 * math.sin(th) + side * x * spread_a / max(scale, 0.1) + z_bias * 0.016 * rf) * scale * layer_sc
                y = (0.024 * (rf ** 0.78) + 0.012 * (1.0 - layer_sc)) * scale
                spine.append(pos + right * x + fwd * y + up * z)
                ups.append((fwd + up * (0.42 * math.cos(th)) + right * (side * 0.18 * math.sin(th))).normalized())
                # Tightly pinched at knot (0.34), lushly flared across outer bow ear (1.16)
                ws.append(rw * layer_sc * lerp(0.34, 1.16, rf ** 0.75))
            _append_ribbon_strip(bm, uv_l, spine, ups, ws, 0.0032 * scale, rib_uv, along_u=True, smooth=True)

    # Plump wrapped center knot collar hiding loop roots cleanly
    knot_uv = (0.0, 1.0, lerp(rib_uv[2], rib_uv[3], 0.28), lerp(rib_uv[2], rib_uv[3], 0.72))
    k_spine = [
        pos - up * (0.014 * scale) + fwd * (0.002 * scale),
        pos - up * (0.006 * scale) + fwd * (0.018 * scale),
        pos + up * (0.006 * scale) + fwd * (0.018 * scale),
        pos + up * (0.014 * scale) + fwd * (0.002 * scale),
    ]
    _append_ribbon_strip(bm, uv_l, k_spine, [fwd] * 4, [rw * 0.68] * 4, 0.0046 * scale, knot_uv, along_u=True, smooth=True)

    # 2 gracefully draping ribbon tails with crisp outward curl & gentle swallowtail taper
    for side in (-1.0, 1.0):
        spine, ups, ws = [], [], []
        for k in range(8):
            u = k / 7.0
            x = side * (0.010 + 0.038 * (u ** 0.88)) * scale
            z = -0.105 * scale * u
            y = (0.014 + 0.018 * math.sin(u * math.pi * 1.15)) * scale
            spine.append(pos + right * x + fwd * y + up * z)
            ups.append((fwd + right * (side * 0.14 * u)).normalized())
            ws.append(rw * lerp(0.46, 0.98, u ** 0.65))
        _append_ribbon_strip(bm, uv_l, spine, ups, ws, 0.0022 * scale, rib_uv, along_u=True, smooth=True)


def _append_pinecone(
    bm: bmesh.types.BMesh, uv_l, origin: Vector, axis: Vector, height: float, max_rad: float, n_scales: int = 34,
) -> None:
    """Append a sculpted frosted-tip natural pinecone with Fibonacci cupped overlapping woody scales."""
    right, fwd, up = orthonormal_frame(axis)
    # Dark inner axis spindle (6-sided tiny cone so no gaps)
    add_tube(
        bm, uv_l,
        [origin, origin + fwd * (height * 0.52), origin + fwd * (height * 0.92)],
        [max_rad * 0.22, max_rad * 0.30, max_rad * 0.06],
        sides=5, uv_bounds=(0.1, 0.9, 0.0, 0.25), cap_start=True, cap_end=True, smooth=False, wrap_uv=False,
    )
    for i in range(n_scales):
        u = i / (n_scales - 1)
        ang = i * GOLDEN_ANGLE
        env = math.sin(u * math.pi * 0.88 + 0.20) ** 0.78
        s_len = max_rad * lerp(0.62, 1.08, env) * lerp(1.0, 0.44, u ** 2.1)
        s_wid = s_len * 0.68
        flare = math.radians(lerp(66.0, 22.0, u ** 1.12))
        rv = right * math.cos(ang) + up * math.sin(ang)
        tv = -right * math.sin(ang) + up * math.cos(ang)
        sd = (rv * math.sin(flare) + fwd * math.cos(flare)).normalized()
        su = (rv * math.cos(flare) - fwd * math.sin(flare)).normalized()
        base = origin + fwd * (u * height) + rv * (max_rad * 0.18 * env)

        # Curved cupped 2-quad (4-tri) woody paddle scale
        rows = (0.0, 0.58, 1.0)
        wfs = (0.38, 1.0, 0.62)
        grid = []
        for rv_f, wf in zip(rows, wfs):
            hw = s_wid * 0.5 * wf
            curl = s_len * 0.24 * (rv_f ** 1.7)
            c = base + sd * (s_len * rv_f) + fwd * curl
            grid.append((bm.verts.new(c - tv * hw + su * (hw * 0.18)), bm.verts.new(c + tv * hw + su * (hw * 0.18))))
        for ri in range(2):
            v0, v1 = rows[ri], rows[ri + 1]
            f = bm.faces.new((grid[ri][0], grid[ri][1], grid[ri + 1][1], grid[ri + 1][0]))
            f.smooth = False
            f.loops[0][uv_l].uv = (0.12, v0)
            f.loops[1][uv_l].uv = (0.88, v0)
            f.loops[2][uv_l].uv = (0.88, v1)
            f.loops[3][uv_l].uv = (0.12, v1)


def build_decor_objects(
    samples: List[BranchSample],
    mats: Dict[str, bpy.types.Material],
    rng: random.Random,
) -> List[bpy.types.Object]:
    # --- 3A. Flowing C-infinity florist spiral ribbon garlands + 8 crisp tied velvet bows ---
    bm_rib = bmesh.new()
    uv_rib = bm_rib.loops.layers.uv.new("UVMap")
    uv_crim_band = (0.0, 1.0, 0.03, 0.47)
    uv_gold_band = (0.0, 1.0, 0.53, 0.97)
    ribbon_pts: List[Vector] = []

    # 4 smooth alternating spiral-draped garlands (2 crimson velvet, 2 champagne-gold satin)
    # Using smooth C-infinity sinusoidal catenary tuck-and-billow + parallel transport (ZERO kinks!)
    start_azs = [
        -math.pi * 0.5 - 1.15,
        -math.pi * 0.5 + 0.42,
        -math.pi * 0.5 + 1.99,
        -math.pi * 0.5 - 2.72,
    ]
    for ci, az0 in enumerate(start_azs):
        band_uv = uv_crim_band if ci % 2 == 0 else uv_gold_band
        steps = 48
        billows = 4.2 + (0.25 if ci % 2 == 1 else -0.15)
        phase = ci * 1.55
        spine, ups, ws = [], [], []
        prev_up = Vector((math.cos(az0), math.sin(az0), 0.20)).normalized()
        for k in range(steps + 1):
            u = k / steps
            z_base = lerp(1.66, 0.34, u ** 0.96)
            # Sweeping diagonal spiral wrapping ~145 deg around the tree (never vertical straps!)
            az = az0 + 2.52 * u + 0.16 * math.sin(u * math.pi * 2.0 + phase)
            # Smooth tuck into boughs (0.76) -> billowing out over tips (1.00) with gentle gravity droop
            ang_b = u * billows * 2.0 * math.pi + phase
            wave = 0.5 + 0.5 * math.sin(ang_b)
            # Taper & tuck both ends deeply inward into the dense boughs (no visible cut tape ends!)
            end_tuck = smoothstep(0.0, 0.13, u) * smoothstep(1.0, 0.87, u)
            r_env = foliage_outer_radius(z_base)
            r = r_env * lerp(0.36, lerp(0.76, 1.00, wave), end_tuck)
            # Gentle catenary sag on the outward billowing crests
            z_sag = -lerp(0.016, 0.032, u) * (wave ** 1.4) * end_tuck
            z = z_base + z_sag
            p = trunk_center(z) + Vector((math.cos(az) * r, math.sin(az) * r, 0.0))
            spine.append(p)
            ribbon_pts.append(p)
            out_h = Vector((math.cos(az), math.sin(az), 0.22 + 0.12 * math.cos(ang_b))).normalized()
            prev_up = prev_up.lerp(out_h, 0.26).normalized()
            ups.append(prev_up.copy())
            ws.append(lerp(0.008, lerp(0.030, 0.050, wave) * lerp(0.76, 1.02, u), end_tuck ** 0.65))
        _append_ribbon_strip(bm_rib, uv_rib, spine, ups, ws, 0.0042, band_uv, along_u=True, smooth=True)

    # 8 crisp tied velvet/satin ribbon bows perched on dark green bough pockets (contrasting with ribbons!)
    bow_specs = [
        (0.46, -2.02, 1.02, True, -10.0),
        (0.54, -0.84, 0.98, False, 11.0),
        (0.62, 0.92, 0.96, True, -8.0),
        (0.84, -2.62, 0.90, False, 9.0),
        (0.96, -0.78, 0.90, True, 8.0),     # shifted right onto lush dark pine pocket, clear of crimson cascade
        (1.04, 0.22, 0.88, True, -12.0),
        (1.24, 2.18, 0.82, False, 10.0),
        (1.38, -1.32, 0.78, False, -9.0),   # champagne gold accent in upper front-right pine pocket
    ]
    bow_pts: List[Vector] = []
    for bz, baz, bsc, is_crim, tilt in bow_specs:
        r = foliage_outer_radius(bz) * 0.99
        tc = trunk_center(bz)
        out = Vector((math.cos(baz), math.sin(baz), 0.0))
        bp = tc + out * r
        _append_tree_bow(bm_rib, uv_rib, bp, out, bsc, uv_crim_band if is_crim else uv_gold_band, tilt_deg=tilt)
        bow_pts.append(bp)
    ribbons_obj = bm_to_obj(bm_rib, "Tree_Ribbons_And_Bows", mats["ribbons"])

    # --- 3B. 78 multi-finish smooth baubles + brass caps + golden beaded pearl catenary garland ---
    bm_b = bmesh.new()
    uv_b = bm_b.loops.layers.uv.new("UVMap")

    finish_uv = {
        "crimson": cell_uv_bounds(0, 1, 3, 2, pad=0.025),
        "gold": cell_uv_bounds(1, 1, 3, 2, pad=0.025),
        "pearl": cell_uv_bounds(2, 1, 3, 2, pad=0.025),
        "emerald": cell_uv_bounds(0, 0, 3, 2, pad=0.025),
        "bronze": cell_uv_bounds(1, 0, 3, 2, pad=0.025),
        "brass": cell_uv_bounds(2, 0, 3, 2, pad=0.025),
    }
    palette = (
        ["crimson"] * 22
        + ["gold"] * 22
        + ["pearl"] * 14
        + ["bronze"] * 12
        + ["emerald"] * 10
    )
    rng.shuffle(palette)

    cands = []
    for sp in samples:
        if 0.48 <= sp.s <= 0.98 and 0.34 <= sp.pos.z <= 1.72:
            tc = trunk_center(sp.pos.z)
            rf = math.hypot(sp.pos.x - tc.x, sp.pos.y - tc.y) / max(0.05, branch_radius_profile(sp.pos.z))
            if rf >= 0.72:
                cands.append((sp, rf))
    rng.shuffle(cands)
    cands.sort(key=lambda it: it[1] + rng.uniform(-0.20, 0.20), reverse=True)

    placed_baubles: List[Tuple[Vector, float, str]] = []
    rib_check = ribbon_pts[::3]
    target_baubles = 70

    for min_pad in (0.044, 0.026, 0.012):
        if len(placed_baubles) >= target_baubles:
            break
        for sp, _ in cands:
            if len(placed_baubles) >= target_baubles:
                break
            t = clamp((sp.pos.z - 0.30) / 1.42, 0.0, 1.0)
            # 3 refined scales — smooth silhouettes within 14k–20k decor tri budget
            if t < 0.36:
                rad = rng.choice((0.036, 0.042, 0.046))
                u_s, v_s = 12, 7
            elif t < 0.72:
                rad = rng.choice((0.028, 0.033, 0.037))
                u_s, v_s = 10, 6
            else:
                rad = rng.choice((0.022, 0.026, 0.029))
                u_s, v_s = 8, 5

            out = Vector((sp.pos.x, sp.pos.y, 0.0)).normalized()
            # Sit visibly nestled in outer needle pockets (clean clearance, never floating!)
            r_env = foliage_outer_radius(sp.pos.z)
            tc = trunk_center(sp.pos.z)
            r_want = r_env * rng.uniform(0.87, 0.98)
            branch_pt = tc + out * r_want
            hook_len = rng.uniform(0.012, 0.022) * lerp(1.10, 0.76, t)

            fkey = palette[len(placed_baubles) % len(palette)]
            if fkey == "bronze" and rng.random() < 0.42:
                style = "fluted"
            elif fkey == "gold" and rng.random() < 0.24:
                style = "finial"
            elif fkey == "crimson" and rng.random() < 0.16:
                style = "finial"
            else:
                style = "sphere"

            top_off_est = rad * (0.98 if style == "finial" else (0.88 if style == "fluted" else 1.0))
            center = branch_pt - Vector((0.0, 0.0, hook_len + top_off_est))
            if center.z - rad * 1.15 < 0.26:
                continue
            if any((center - pc).length < (rad + pr) * 1.22 + min_pad for pc, pr, _ in placed_baubles):
                continue
            # Keep bows completely unobstructed (including hanging tails below bow!)
            if any(math.hypot(center.x - bp.x, center.y - bp.y) < rad + 0.085 and abs(center.z - (bp.z - 0.04)) < rad + 0.105 for bp in bow_pts):
                continue
            if any((center - rp).length < rad + 0.036 for rp in rib_check):
                continue

            top_off, _ = add_uv_sphere(bm_b, uv_b, center, rad, u_s, v_s, finish_uv[fkey], style=style, smooth=True)
            # Crisp 6-sided metallic gold crown cap + closed top collar (lean single taper)
            cap_p = center + Vector((0.0, 0.0, top_off - rad * 0.05))
            cap_r = clamp(rad * 0.24, 0.0052, 0.0094)
            cap_h = cap_r * 1.05
            add_tube(
                bm_b, uv_b,
                [cap_p, cap_p + Vector((0.0, 0.0, cap_h))],
                [cap_r * 1.06, cap_r * 0.68],
                sides=6, uv_bounds=finish_uv["brass"], cap_end=True, smooth=False, wrap_uv=False,
            )
            placed_baubles.append((center, rad, fkey))

    # Connected delicate golden beaded pearl garland spiralling organically with true gravity catenary sag
    turns = 3.6
    n_swags_g = 24
    beads_per_swag = 7
    g_anchors = []
    for i in range(n_swags_g + 1):
        u = i / n_swags_g
        z = lerp(0.42, 1.66, u ** 0.90)
        az = u * turns * 2.0 * math.pi + 0.45 + rng.uniform(-0.07, 0.07)
        r = foliage_outer_radius(z) * (0.91 + 0.04 * math.sin(i * 1.9))
        g_anchors.append((z, az, r, u))

    brass_uv = finish_uv["brass"]
    bm_um, bm_vm = 0.5 * (brass_uv[0] + brass_uv[1]), 0.5 * (brass_uv[2] + brass_uv[3])
    bead_count = 0
    thread_pts: List[Vector] = []
    for si in range(n_swags_g):
        z0, a0, r0, u0 = g_anchors[si]
        z1, a1, r1, u1 = g_anchors[si + 1]
        um = 0.5 * (u0 + u1)
        sag = lerp(0.068, 0.028, um) * rng.uniform(0.88, 1.14)
        b_rad = lerp(0.0068, 0.0048, um)
        for bi in range(beads_per_swag):
            t = bi / beads_per_swag
            # Smooth continuous draped catenary curve (soft rounded shoulders, zero angular kink!)
            cat = math.sin(t * math.pi) ** 1.35
            z = lerp(z0, z1, t) - sag * cat
            az = lerp(a0, a1, t)
            r = lerp(r0, r1, t) + lerp(0.020, 0.009, um) * cat
            p = trunk_center(z) + Vector((math.cos(az) * r, math.sin(az) * r, 0.0))
            thread_pts.append(p)
            # Smooth 8-tri octahedron pearl bead (reads round & gleaming at 6 mm, super lean!)
            vt = bm_b.verts.new(p + Vector((0.0, 0.0, b_rad)))
            vb = bm_b.verts.new(p + Vector((0.0, 0.0, -b_rad)))
            ring = [bm_b.verts.new(p + Vector((math.cos(2 * math.pi * j / 4) * b_rad, math.sin(2 * math.pi * j / 4) * b_rad, 0.0))) for j in range(4)]
            for j in range(4):
                jn = (j + 1) % 4
                for verts in ((vt, ring[j], ring[jn]), (vb, ring[jn], ring[j])):
                    f = bm_b.faces.new(verts)
                    f.smooth = True
                    for lp in f.loops:
                        lp[uv_b].uv = (bm_um, bm_vm)
            bead_count += 1
    # Slender golden filament threading smoothly through every bead along the catenary arc
    add_tube(bm_b, uv_b, thread_pts, [0.0015] * len(thread_pts), sides=3, uv_bounds=brass_uv, smooth=True, wrap_uv=False)

    bmesh.ops.recalc_face_normals(bm_b, faces=bm_b.faces)
    baubles_obj = bm_to_obj(bm_b, "Tree_Baubles_And_Garland", mats["baubles"])

    # --- 3C. 14 sculpted frosted-tip natural pinecones ---
    bm_pc = bmesh.new()
    uv_pc = bm_pc.loops.layers.uv.new("UVMap")
    pc_cands = [sp for sp in samples if 0.58 <= sp.s <= 0.96 and 0.40 <= sp.pos.z <= 1.54]
    rng.shuffle(pc_cands)
    placed_pc: List[Vector] = []
    for sp in pc_cands:
        if len(placed_pc) >= 14:
            break
        tc = trunk_center(sp.pos.z)
        out = Vector((sp.pos.x - tc.x, sp.pos.y - tc.y, 0.0)).normalized()
        r_env = foliage_outer_radius(sp.pos.z)
        p = tc + out * (r_env * rng.uniform(0.84, 0.96)) + Vector((0.0, 0.0, -0.008))
        if any((p - bp).length < br + 0.068 for bp, br, _ in placed_baubles):
            continue
        if any((p - pp).length < 0.19 for pp in placed_pc):
            continue
        axis = (out * 0.78 + Vector((rng.uniform(-0.30, 0.30), rng.uniform(-0.30, 0.30), rng.uniform(-0.42, 0.24)))).normalized()
        h = rng.uniform(0.072, 0.094)
        _append_pinecone(bm_pc, uv_pc, p - axis * (h * 0.22), axis, h, h * rng.uniform(0.34, 0.40), n_scales=25)
        placed_pc.append(p)
    pinecones_obj = bm_to_obj(bm_pc, "Tree_Pinecones", mats["pinecone"])

    # --- 3D. 236 warm golden micro fairy-light bulbs (distinct mesh & material!) ---
    bm_fl = bmesh.new()
    uv_fl = bm_fl.loops.layers.uv.new("UVMap")

    def add_bulb(pos: Vector, direction: Vector, is_ivory: bool, r_xy: float, r_z: float) -> None:
        _, fwd, _ = orthonormal_frame(direction)
        right, fwd, up = orthonormal_frame(fwd)
        segs = 6
        vt = bm_fl.verts.new(pos + fwd * r_z)
        vb = bm_fl.verts.new(pos - fwd * (r_z * 0.78))
        ring = [
            bm_fl.verts.new(pos + (right * math.cos(2 * math.pi * i / segs) + up * math.sin(2 * math.pi * i / segs)) * r_xy - fwd * (r_z * 0.06))
            for i in range(segs)
        ]
        uc = 0.75 if is_ivory else 0.25
        for i in range(segs):
            inext = (i + 1) % segs
            for verts in ((vt, ring[i], ring[inext]), (vb, ring[inext], ring[i])):
                f = bm_fl.faces.new(verts)
                f.smooth = True
                for lp in f.loops:
                    lp[uv_fl].uv = (uc, 0.5)

    bulb_count = 0
    # Inner glow bulbs (~80) nestled inside the outer mantle for rich warm lantern heart
    for i in range(80):
        u = i / 79.0
        z = lerp(0.34, 1.70, u ** 0.90)
        az = u * 10.5 * 2.0 * math.pi + 0.5
        r_env = foliage_outer_radius(z)
        r = r_env * (0.64 + 0.09 * math.sin(az * 3.1 + z * 8.0))
        sag = -0.020 * abs(math.sin(az * 4.3 + 0.2))
        p = trunk_center(z) + Vector((math.cos(az) * r, math.sin(az) * r, sag))
        d = Vector((math.cos(az), math.sin(az), rng.uniform(-0.3, 0.7)))
        add_bulb(p, d, is_ivory=(rng.random() < 0.35), r_xy=0.0050, r_z=0.0066)
        bulb_count += 1

    # Outer sparkling bulbs (~148) nestled right among outer branch tips (zero floating detached dots!)
    for i in range(148):
        u = i / 147.0
        z = lerp(0.30, 1.80, u ** 0.86)
        az = u * 14.5 * 2.0 * math.pi - 1.05
        r_env = foliage_outer_radius(z)
        in_out = 0.88 + 0.07 * math.sin(az * 3.7 + z * 7.2) + 0.03 * math.cos(az * 6.1 - z * 4.0)
        r = r_env * in_out
        zw = 0.022 * math.sin(az * 5.0 + z * 8.5) * (1.0 - 0.55 * u)
        sag = -0.018 * abs(math.sin(az * 3.9 + 0.3)) * (1.0 - 0.55 * u)
        p = trunk_center(z) + Vector((math.cos(az) * r, math.sin(az) * r, zw + sag))
        if p.z < 0.24:
            p.z = 0.24
        d = Vector((math.cos(az), math.sin(az), rng.uniform(-0.25, 0.80)))
        add_bulb(p, d, is_ivory=(rng.random() < 0.40), r_xy=0.0053, r_z=0.0070)
        bulb_count += 1

    bmesh.ops.recalc_face_normals(bm_fl, faces=bm_fl.faces)
    bulbs_obj = bm_to_obj(bm_fl, "Fairy_Light_Bulbs", mats["fairy"])

    print(f"  [decor] baubles={len(placed_baubles)}, beads={bead_count}, bows={len(bow_specs)}, pinecones={len(placed_pc)}, bulbs={bulb_count}")
    return [baubles_obj, ribbons_obj, pinecones_obj, bulbs_obj]


# ---------------------------------------------------------------------------
# 4. hero_tree_star.glb (2 prims / 2 mats, centered at local (0, 0, 0))
# ---------------------------------------------------------------------------

def build_star_objects(mats: Dict[str, bpy.types.Material]) -> List[bpy.types.Object]:
    """Sculpted 3D multi-faceted 8-point crystalline champagne-gold Bethlehem star centered at (0, 0, 0).

    Local Z=0 is the glowing crystal star center (mounted at tree-local y = CROWN_PIVOT_Z = 1.965 m).
    Coiled golden mount base extends below to local z = -0.115 m (tree-local y = 1.850 m),
    snugly gripping the 1.900 m leader tip. Top ray reaches local z = +0.108 m (tree-local y = 2.073 m).
    """
    bm_f = bmesh.new()
    uv_f = bm_f.loops.layers.uv.new("UVMap")
    bm_c = bmesh.new()
    uv_c = bm_c.loops.layers.uv.new("UVMap")

    def add_faceted_star(
        bm: bmesh.types.BMesh, uv_l, n_pts: int, r_outer_fn: Callable[[int], float],
        r_inner: float, depth: float, ang_off: float = 0.0, rot_y: float = 0.0,
    ) -> None:
        rm = Matrix.Rotation(rot_y, 3, "Z")
        cf = bm.verts.new(rm @ Vector((0.0, depth, 0.0)))
        cb = bm.verts.new(rm @ Vector((0.0, -depth, 0.0)))
        ring = []
        for i in range(n_pts * 2):
            ang = ang_off + math.pi * i / n_pts
            r = r_outer_fn(i // 2) if (i % 2 == 0) else r_inner
            ring.append(bm.verts.new(rm @ Vector((math.sin(ang) * r, 0.0, math.cos(ang) * r))))
        m = len(ring)
        for i in range(m):
            inext = (i + 1) % m
            for verts in ((cf, ring[i], ring[inext]), (cb, ring[inext], ring[i])):
                f = bm.faces.new(verts)
                f.smooth = False
                for lp in f.loops:
                    lp[uv_l].uv = (0.5 + lp.vert.co.x * 4.0, 0.5 + lp.vert.co.z * 4.0)

    # Primary crisp 8-point crystalline Bethlehem star (facing -Y/+Y so front faces viewer)
    def r_primary(idx: int) -> float:
        if idx == 0:
            return 0.108  # top -> total tree height 1.965 + 0.108 = 2.073 m
        if idx == 4:
            return 0.096  # bottom reaching cleanly into coil
        if idx in (2, 6):
            return 0.088  # left / right
        return 0.064      # 4 diagonals

    add_faceted_star(bm_f, uv_f, 8, r_primary, r_inner=0.022, depth=0.022)

    # Secondary offset 8-point sunburst rosette (layered through center)
    add_faceted_star(bm_f, uv_f, 8, lambda _: 0.050, r_inner=0.017, depth=0.028, ang_off=math.pi / 8.0)

    # Subtle perpendicular 4-point diamond flare so the star reads 3D even when rotating edge-on!
    def r_cross(idx: int) -> float:
        return 0.062 if idx in (0, 2) else 0.044
    add_faceted_star(bm_f, uv_f, 4, r_cross, r_inner=0.014, depth=0.014, rot_y=math.pi * 0.5)

    # Twin delicate concentric filigree halo rings
    for r_ring, tube_r, segs in ((0.042, 0.0022, 28), (0.054, 0.0017, 32)):
        pts = [Vector((math.sin(2 * math.pi * i / segs) * r_ring, 0.0, math.cos(2 * math.pi * i / segs) * r_ring)) for i in range(segs + 1)]
        add_tube(bm_f, uv_f, pts, [tube_r] * len(pts), sides=6, v_scale=6.0, smooth=True)

    # 8 tiny decorative golden bead accents nestled on the outer filigree ring between rays
    for i in range(8):
        ang = math.pi / 8.0 + i * (math.pi / 4.0)
        p = Vector((math.sin(ang) * 0.054, 0.0, math.cos(ang) * 0.054))
        add_uv_sphere(bm_f, uv_f, p, 0.0038, 6, 4, (0.0, 1.0, 0.0, 1.0), smooth=True)

    # Coiled tapered golden wire mount base (z = -0.115 .. -0.020 m)
    coil_pts = []
    steps = 56
    turns = 6.0
    for i in range(steps + 1):
        u = i / steps
        z = lerp(-0.115, -0.020, u)
        r = lerp(0.021, 0.0042, u ** 0.85)
        a = u * turns * 2.0 * math.pi
        coil_pts.append(Vector((math.cos(a) * r, math.sin(a) * r, z)))
    add_tube(bm_f, uv_f, coil_pts, [0.0020] * len(coil_pts), sides=5, cap_start=True, cap_end=True, smooth=True)

    # Warm glowing faceted 8-point crystalline inner core (double-tiered for radiant 3D jewel glow)
    add_faceted_star(bm_c, uv_c, 8, lambda i: 0.036 if i % 2 == 0 else 0.027, r_inner=0.015, depth=0.032)
    add_faceted_star(bm_c, uv_c, 4, lambda _: 0.028, r_inner=0.014, depth=0.018, rot_y=math.pi * 0.5)

    bmesh.ops.recalc_face_normals(bm_f, faces=bm_f.faces)
    bmesh.ops.recalc_face_normals(bm_c, faces=bm_c.faces)
    return [
        bm_to_obj(bm_f, "Star_Topper_Frame", mats["star_gold"]),
        bm_to_obj(bm_c, "Star_Topper_Core", mats["star_core"]),
    ]


# ---------------------------------------------------------------------------
# Export, Deterministic glTF 2.0 Patching & Strict Validator
# ---------------------------------------------------------------------------

def export_glb(objs: Sequence[bpy.types.Object], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.object.select_all(action="DESELECT")
    for o in objs:
        o.hide_set(False)
        o.hide_viewport = False
        o.select_set(True)
    bpy.context.view_layer.objects.active = objs[0]
    bpy.ops.export_scene.gltf(
        filepath=str(out_path),
        export_format="GLB",
        use_selection=True,
        export_apply=True,
        export_yup=True,
        export_materials="EXPORT",
        export_lights=False,
        export_cameras=False,
        export_animations=False,
        export_texcoords=True,
        export_normals=True,
        export_vertex_color="MATERIAL",
        export_all_vertex_colors=False,
        export_image_format="AUTO",
        export_jpeg_quality=90,
        export_keep_originals=False,
        export_draco_mesh_compression_enable=False,
    )


def patch_glb(
    glb_path: Path,
    mat_patches: Dict[str, dict],
    sampler_modes: Dict[str, Tuple[int, int]],
) -> dict:
    """Enforce exact glTF 2.0 material fields, shared ORM occlusionTexture, samplers, and clean extensions."""
    raw = glb_path.read_bytes()
    magic, ver, _ = struct.unpack_from("<4sII", raw, 0)
    assert magic == b"glTF" and ver == 2
    jlen, jtype = struct.unpack_from("<I4s", raw, 12)
    assert jtype == b"JSON"
    j = json.loads(raw[20 : 20 + jlen].decode("utf-8"))
    bin_chunk = raw[20 + jlen :]

    strip_exts = ("KHR_materials_ior", "KHR_materials_specular", "KHR_materials_sheen", "KHR_materials_clearcoat")
    samplers = j.setdefault("samplers", [])
    sampler_cache: Dict[Tuple[int, int], int] = {}

    def get_sampler(ws: int, wt: int) -> int:
        key = (ws, wt)
        if key not in sampler_cache:
            sampler_cache[key] = len(samplers)
            samplers.append({"magFilter": 9729, "minFilter": 9987, "wrapS": ws, "wrapT": wt})
        return sampler_cache[key]

    textures = j.get("textures", [])
    for mat in j.get("materials", []):
        mname = mat.get("name", "")
        if "extensions" in mat:
            for ex in strip_exts:
                mat["extensions"].pop(ex, None)
            if not mat["extensions"]:
                del mat["extensions"]

        mat.pop("alphaMode", None)
        mat.pop("alphaCutoff", None)

        patch = mat_patches.get(mname, {})
        pbr = mat.setdefault("pbrMetallicRoughness", {})
        if "alphaMode" in patch:
            mat["alphaMode"] = patch["alphaMode"]
        if "doubleSided" in patch:
            mat["doubleSided"] = patch["doubleSided"]
        if "baseColorFactor" in patch:
            pbr["baseColorFactor"] = patch["baseColorFactor"]
        if "metallicFactor" in patch:
            pbr["metallicFactor"] = patch["metallicFactor"]
        if "roughnessFactor" in patch:
            pbr["roughnessFactor"] = patch["roughnessFactor"]
        if "emissiveFactor" in patch:
            mat["emissiveFactor"] = patch["emissiveFactor"]
        if "emissiveStrength" in patch:
            mat.setdefault("extensions", {})["KHR_materials_emissive_strength"] = {
                "emissiveStrength": float(patch["emissiveStrength"])
            }
        if patch.get("unlit"):
            mat.setdefault("extensions", {})["KHR_materials_unlit"] = {}
            mat.pop("emissiveFactor", None)
        if patch.get("orm_occlusion") and "metallicRoughnessTexture" in pbr:
            mr_idx = pbr["metallicRoughnessTexture"]["index"]
            mat["occlusionTexture"] = {"index": mr_idx, "strength": float(patch.get("occlusionStrength", 0.85))}

        if mname in sampler_modes:
            si = get_sampler(*sampler_modes[mname])
            for key in ("baseColorTexture", "metallicRoughnessTexture"):
                if key in pbr and 0 <= pbr[key]["index"] < len(textures):
                    textures[pbr[key]["index"]]["sampler"] = si
            for key in ("normalTexture", "occlusionTexture", "emissiveTexture"):
                if key in mat and 0 <= mat[key]["index"] < len(textures):
                    textures[mat[key]["index"]]["sampler"] = si

    used = set()
    def _walk(node):
        if isinstance(node, dict):
            if "extensions" in node and isinstance(node["extensions"], dict):
                used.update(node["extensions"].keys())
            for v in node.values():
                _walk(v)
        elif isinstance(node, list):
            for v in node:
                _walk(v)
    _walk(j)
    if used:
        j["extensionsUsed"] = sorted(used)
    else:
        j.pop("extensionsUsed", None)
    j.pop("extensionsRequired", None)

    new_json = json.dumps(j, separators=(",", ":")).encode("utf-8")
    new_json += b" " * ((4 - (len(new_json) % 4)) % 4)
    out = bytearray()
    out += struct.pack("<4sII", b"glTF", 2, 12 + 8 + len(new_json) + len(bin_chunk))
    out += struct.pack("<I4s", len(new_json), b"JSON")
    out += new_json
    out += bin_chunk
    glb_path.write_bytes(bytes(out))
    return j


def validate_glb(glb_path: Path, is_foliage: bool = False) -> dict:
    raw = glb_path.read_bytes()
    magic, ver, total = struct.unpack_from("<4sII", raw, 0)
    assert magic == b"glTF" and ver == 2 and total == len(raw), f"Bad GLB header in {glb_path.name}"
    jlen, jtype = struct.unpack_from("<I4s", raw, 12)
    assert jtype == b"JSON"
    j = json.loads(raw[20 : 20 + jlen].decode("utf-8"))
    blen, btype = struct.unpack_from("<I4s", raw, 20 + jlen)
    assert btype == b"BIN\x00"
    bin_data = raw[28 + jlen : 28 + jlen + blen]

    errors = []
    exts = set(j.get("extensionsUsed", [])) | set(j.get("extensionsRequired", []))
    for forbidden in ("EXT_texture_webp", "KHR_draco_mesh_compression"):
        if forbidden in exts:
            errors.append(f"Forbidden extension: {forbidden}")
    if is_foliage and "KHR_materials_clearcoat" in exts:
        errors.append("Clearcoat forbidden on foliage")
    if j.get("cameras"):
        errors.append("Contains cameras")
    if j.get("extensions", {}).get("KHR_lights_punctual"):
        errors.append("Contains lights")

    def _check_tc(node, path="root"):
        if isinstance(node, dict):
            if "texCoord" in node and (not isinstance(node["texCoord"], int) or node["texCoord"] < 0):
                errors.append(f"Invalid texCoord at {path}: {node['texCoord']}")
            for k, v in node.items():
                _check_tc(v, f"{path}.{k}")
        elif isinstance(node, list):
            for i, v in enumerate(node):
                _check_tc(v, f"{path}[{i}]")
    _check_tc(j)

    mats = j.get("materials", [])
    mat_uses_tex = []
    for mi, m in enumerate(mats):
        am = m.get("alphaMode")
        if is_foliage and am == "MASK":
            errors.append(f"Foliage mat[{mi}] '{m.get('name')}' uses MASK alphaMode")
        if is_foliage and am == "BLEND":
            errors.append(f"Foliage mat[{mi}] '{m.get('name')}' uses BLEND alphaMode")
        pbr = m.get("pbrMetallicRoughness", {})
        uses = any(k in pbr for k in ("baseColorTexture", "metallicRoughnessTexture")) or any(
            k in m for k in ("normalTexture", "occlusionTexture", "emissiveTexture")
        )
        mat_uses_tex.append(uses)

    acc = j.get("accessors", [])
    tris = 0
    prims = 0
    mn = [1e9, 1e9, 1e9]
    mx = [-1e9, -1e9, -1e9]
    nodes = [n.get("name") for n in j.get("nodes", [])]
    for m in j.get("meshes", []):
        for p in m.get("primitives", []):
            prims += 1
            attrs = p.get("attributes", {})
            if "POSITION" not in attrs:
                errors.append(f"Missing POSITION in {m.get('name')}")
                continue
            pa = acc[attrs["POSITION"]]
            for c in pa.get("min", []) + pa.get("max", []):
                if not math.isfinite(c):
                    errors.append(f"Non-finite bound in {m.get('name')}")
            for k in range(3):
                mn[k] = min(mn[k], pa["min"][k])
                mx[k] = max(mx[k], pa["max"][k])
            tris += (acc[p["indices"]]["count"] // 3) if "indices" in p else (pa["count"] // 3)
            mi = p.get("material")
            if mi is not None and mat_uses_tex[mi] and "TEXCOORD_0" not in attrs:
                errors.append(f"Missing TEXCOORD_0 on textured primitive in {m.get('name')}")

    img_info = []
    from io import BytesIO
    for img in j.get("images", []):
        mime = img.get("mimeType")
        if mime not in ("image/png", "image/jpeg"):
            errors.append(f"Unsupported image mimeType: {mime}")
        bv = j["bufferViews"][img["bufferView"]]
        off = bv.get("byteOffset", 0)
        blob = bin_data[off : off + bv["byteLength"]]
        im = Image.open(BytesIO(blob))
        img_info.append((img.get("name"), mime, f"{im.width}x{im.height}", bv["byteLength"]))

    assert not errors, f"Validation failed for {glb_path.name}: {errors}"
    return {
        "file": glb_path.name,
        "tris": tris,
        "prims": prims,
        "mats": len(mats),
        "bytes": len(raw),
        "mb": len(raw) / (1024 * 1024),
        "min": [round(x, 4) for x in mn],
        "max": [round(x, 4) for x in mx],
        "nodes": nodes,
        "mat_names": [m.get("name") for m in mats],
        "extensions": sorted(exts),
        "images": img_info,
    }


def pack_existing_png(
    tmp_dir: Path,
    stem: str,
    colorspace: str = "sRGB",
    pack_size: Optional[Tuple[int, int]] = None,
    pack_jpeg: bool = False,
    jpeg_quality: int = 90,
) -> bpy.types.Image:
    pil = Image.open(TEX_DIR / f"tree_hq_{stem}.png")
    if pack_size is not None and pil.size != pack_size:
        pil_pack = pil.resize(pack_size, resample=Image.Resampling.LANCZOS)
    else:
        pil_pack = pil
    if pack_jpeg:
        pack_path = tmp_dir / f"tree_hq_{stem}.jpg"
        subs = 2 if jpeg_quality <= 84 else 1
        pil_pack.convert("RGB").save(pack_path, format="JPEG", quality=jpeg_quality, optimize=True, subsampling=subs)
    else:
        pack_path = tmp_dir / f"tree_hq_{stem}.png"
        pil_pack.save(pack_path, format="PNG", optimize=True)
    img = bpy.data.images.load(str(pack_path), check_existing=False)
    img.name = f"tree_hq_{stem}"
    img.colorspace_settings.name = colorspace
    img.alpha_mode = "STRAIGHT"
    img.pack()
    return img


def main() -> None:
    t0 = time.time()
    reuse_tex = "--reuse-textures" in sys.argv
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.context.scene.unit_settings.system = "METRIC"
    bpy.context.scene.unit_settings.scale_length = 1.0
    rng = random.Random(SEED)

    CLAMP = 33071
    REPEAT = 10497

    with tempfile.TemporaryDirectory(prefix="tree_hq_") as td:
        tmp = Path(td)
        if reuse_tex and all((TEX_DIR / f"tree_hq_{s}.png").exists() for s in ("foliage_albedo", "core_albedo", "skirt_albedo", "base_props_albedo", "baubles_albedo", "ribbons_albedo", "pinecone_albedo", "fairy_lights", "contact_shadow", "bark_albedo")):
            print("[1/4] Reusing existing procedural PBR textures from assets/blender/textures/...")
            tex_fol = {
                "albedo": pack_existing_png(tmp, "foliage_albedo", "sRGB", (2048, 2048), True, 78),
                "orm": pack_existing_png(tmp, "foliage_orm", "Non-Color", (512, 512), False),
                "normal": pack_existing_png(tmp, "foliage_normal", "Non-Color", (512, 512), False),
            }
            tex_core = {
                "albedo": pack_existing_png(tmp, "core_albedo", "sRGB", (512, 512), True, 84),
                "orm": pack_existing_png(tmp, "core_orm", "Non-Color", (256, 256), False),
                "normal": pack_existing_png(tmp, "core_normal", "Non-Color", (256, 256), False),
            }
            tex_bark = {
                "albedo": pack_existing_png(tmp, "bark_albedo", "sRGB", (512, 512), True, 86),
                "normal": pack_existing_png(tmp, "bark_normal", "Non-Color", (256, 256), False),
            }
            tex_skirt = {
                "albedo": pack_existing_png(tmp, "skirt_albedo", "sRGB", (1024, 1024), True, 90),
                "orm": pack_existing_png(tmp, "skirt_orm", "Non-Color", (256, 256), False),
                "normal": pack_existing_png(tmp, "skirt_normal", "Non-Color", (512, 512), False),
            }
            tex_bprops = {
                "albedo": pack_existing_png(tmp, "base_props_albedo", "sRGB", (1024, 1024), True, 90),
                "orm": pack_existing_png(tmp, "base_props_orm", "Non-Color", (256, 256), False),
                "normal": pack_existing_png(tmp, "base_props_normal", "Non-Color", (512, 512), False),
            }
            tex_shadow = pack_existing_png(tmp, "contact_shadow", "sRGB", (256, 256), False)
            tex_baubles = {
                "albedo": pack_existing_png(tmp, "baubles_albedo", "sRGB", (1024, 1024), True, 90),
                "orm": pack_existing_png(tmp, "baubles_orm", "Non-Color", (256, 256), False),
                "normal": pack_existing_png(tmp, "baubles_normal", "Non-Color", (512, 512), False),
            }
            tex_ribbons = {
                "albedo": pack_existing_png(tmp, "ribbons_albedo", "sRGB", (512, 512), True, 90),
                "orm": pack_existing_png(tmp, "ribbons_orm", "Non-Color", (256, 256), False),
                "normal": pack_existing_png(tmp, "ribbons_normal", "Non-Color", (512, 512), False),
            }
            tex_pine = {
                "albedo": pack_existing_png(tmp, "pinecone_albedo", "sRGB", (512, 512), True, 88),
                "orm": pack_existing_png(tmp, "pinecone_orm", "Non-Color", (256, 256), False),
                "normal": pack_existing_png(tmp, "pinecone_normal", "Non-Color", (512, 512), False),
            }
            tex_fairy = pack_existing_png(tmp, "fairy_lights", "sRGB", (128, 32), False)
        else:
            print("[1/4] Generating procedural PBR textures...")
            tex_fol = generate_foliage_atlas(tmp)
            tex_core = generate_inner_core_textures(tmp)
            tex_bark = generate_bark_textures(tmp)
            tex_skirt = generate_skirt_textures(tmp)
            tex_bprops = generate_base_props_atlas(tmp)
            tex_shadow = generate_contact_shadow_texture(tmp)
            tex_baubles = generate_baubles_atlas(tmp)
            tex_ribbons = generate_ribbons_atlas(tmp)
            tex_pine = generate_pinecone_textures(tmp)
            tex_fairy = generate_fairy_light_texture(tmp)

        mats = {
            # Foliage (3)
            "foliage": make_pbr_material("Mat_Fir_Foliage", base_tex=tex_fol["albedo"], orm_tex=tex_fol["orm"], normal_tex=tex_fol["normal"], normal_strength=0.72, use_vcol=True, double_sided=True, clamp_uv=True),
            "core": make_pbr_material("Mat_Fir_Inner_Core", base_tex=tex_core["albedo"], orm_tex=tex_core["orm"], normal_tex=tex_core["normal"], normal_strength=0.95, use_vcol=True, double_sided=False),
            "bark_fol": make_pbr_material("Mat_Fir_Bark", metallic=0.0, roughness=0.86, base_tex=tex_bark["albedo"], normal_tex=tex_bark["normal"], normal_strength=0.85),
            # Base (3)
            "shadow": make_unlit_blend_material("Mat_Tree_Contact_Shadow", tex_shadow),
            "skirt": make_pbr_material("Mat_Tree_Skirt_Quilted", base_tex=tex_skirt["albedo"], orm_tex=tex_skirt["orm"], normal_tex=tex_skirt["normal"], normal_strength=0.48, use_vcol=True, clamp_uv=True),
            "base_props": make_pbr_material("Mat_Tree_Base_Props", base_tex=tex_bprops["albedo"], orm_tex=tex_bprops["orm"], normal_tex=tex_bprops["normal"], normal_strength=0.82, use_vcol=True, clamp_uv=True),
            # Decor (4)
            "baubles": make_pbr_material("Mat_Baubles_Atlas", base_tex=tex_baubles["albedo"], orm_tex=tex_baubles["orm"], normal_tex=tex_baubles["normal"], normal_strength=0.40, clamp_uv=True),
            "ribbons": make_pbr_material("Mat_Ribbons_Atlas", base_tex=tex_ribbons["albedo"], orm_tex=tex_ribbons["orm"], normal_tex=tex_ribbons["normal"], normal_strength=0.50, double_sided=True),
            "pinecone": make_pbr_material("Mat_Pinecone_Frosted", base_tex=tex_pine["albedo"], orm_tex=tex_pine["orm"], normal_tex=tex_pine["normal"], normal_strength=0.85, double_sided=True, clamp_uv=True),
            "fairy": make_pbr_material("Mat_Fairy_Lights", base_tex=tex_fairy, metallic=0.0, roughness=0.12, emissive_tex=tex_fairy, emissive_strength=2.2, clamp_uv=True),
            # Star (2)
            "star_gold": make_pbr_material("Mat_Star_Gold", base_color=(0.88, 0.67, 0.27, 1.0), metallic=0.96, roughness=0.18),
            "star_core": make_pbr_material("Mat_Star_Core_Glow", base_color=(1.0, 0.86, 0.48, 1.0), metallic=0.0, roughness=0.10, emissive_color=(1.0, 0.72, 0.28), emissive_strength=2.3),
        }

        print("[2/4] Building 15-whorl Nordmann fir skeleton & 4 modular assemblies...")
        primaries, secondaries, samples = generate_skeleton(rng)
        print(f"  [skel] primaries={len(primaries)}, secondaries={len(secondaries)}")

        fol_objs = build_foliage_objects(primaries, secondaries, mats, rng)
        base_objs = build_base_objects(mats, rng)
        decor_objs = build_decor_objects(samples, mats, rng)
        star_objs = build_star_objects(mats)

        print("[3/4] Exporting & patching 4 GLBs...")
        export_glb(base_objs, OUT_BASE)
        patch_glb(
            OUT_BASE,
            {
                "Mat_Tree_Contact_Shadow": {"alphaMode": "BLEND", "doubleSided": False, "unlit": True, "baseColorFactor": [0.0, 0.0, 0.0, 1.0]},
                "Mat_Tree_Skirt_Quilted": {"doubleSided": False, "orm_occlusion": True, "occlusionStrength": 0.75},
                "Mat_Tree_Base_Props": {"doubleSided": False, "orm_occlusion": True, "occlusionStrength": 0.80},
            },
            {
                "Mat_Tree_Contact_Shadow": (CLAMP, CLAMP),
                "Mat_Tree_Skirt_Quilted": (CLAMP, CLAMP),
                "Mat_Tree_Base_Props": (CLAMP, CLAMP),
            },
        )

        export_glb(fol_objs, OUT_FOLIAGE)
        patch_glb(
            OUT_FOLIAGE,
            {
                "Mat_Fir_Foliage": {"doubleSided": True, "baseColorFactor": [1.0, 1.0, 1.0, 1.0], "metallicFactor": 0.0, "roughnessFactor": 1.0, "orm_occlusion": True, "occlusionStrength": 0.45},
                "Mat_Fir_Inner_Core": {"doubleSided": False, "baseColorFactor": [1.0, 1.0, 1.0, 1.0], "metallicFactor": 0.0, "roughnessFactor": 1.0, "orm_occlusion": True, "occlusionStrength": 0.90},
                "Mat_Fir_Bark": {"doubleSided": False, "metallicFactor": 0.0, "roughnessFactor": 0.86},
            },
            {
                "Mat_Fir_Foliage": (CLAMP, CLAMP),
                "Mat_Fir_Inner_Core": (REPEAT, REPEAT),
                "Mat_Fir_Bark": (REPEAT, REPEAT),
            },
        )

        export_glb(decor_objs, OUT_DECOR)
        patch_glb(
            OUT_DECOR,
            {
                "Mat_Baubles_Atlas": {"doubleSided": False, "baseColorFactor": [1.0, 1.0, 1.0, 1.0], "metallicFactor": 1.0, "roughnessFactor": 1.0, "orm_occlusion": True, "occlusionStrength": 0.65},
                "Mat_Ribbons_Atlas": {"doubleSided": True, "baseColorFactor": [1.0, 1.0, 1.0, 1.0], "metallicFactor": 1.0, "roughnessFactor": 1.0, "orm_occlusion": True, "occlusionStrength": 0.60},
                "Mat_Pinecone_Frosted": {"doubleSided": True, "baseColorFactor": [1.0, 1.0, 1.0, 1.0], "metallicFactor": 0.0, "roughnessFactor": 1.0, "orm_occlusion": True, "occlusionStrength": 0.85},
                "Mat_Fairy_Lights": {"doubleSided": False, "baseColorFactor": [1.0, 0.84, 0.50, 1.0], "emissiveFactor": [1.0, 0.78, 0.36], "emissiveStrength": 2.2},
            },
            {
                "Mat_Baubles_Atlas": (CLAMP, CLAMP),
                "Mat_Ribbons_Atlas": (REPEAT, CLAMP),
                "Mat_Pinecone_Frosted": (CLAMP, CLAMP),
                "Mat_Fairy_Lights": (CLAMP, CLAMP),
            },
        )

        export_glb(star_objs, OUT_STAR)
        patch_glb(
            OUT_STAR,
            {
                "Mat_Star_Gold": {"doubleSided": False, "metallicFactor": 0.96, "roughnessFactor": 0.18},
                "Mat_Star_Core_Glow": {"doubleSided": False, "emissiveFactor": [1.0, 0.72, 0.28], "emissiveStrength": 2.3},
            },
            {},
        )

    print("[4/4] Validating exported glTF 2.0 assets...")
    stats = [
        validate_glb(OUT_BASE, is_foliage=False),
        validate_glb(OUT_FOLIAGE, is_foliage=True),
        validate_glb(OUT_DECOR, is_foliage=False),
        validate_glb(OUT_STAR, is_foliage=False),
    ]
    tot_tris = sum(s["tris"] for s in stats)
    tot_prims = sum(s["prims"] for s in stats)
    tot_mats = sum(s["mats"] for s in stats)
    tot_bytes = sum(s["bytes"] for s in stats)
    for s in stats:
        print(f"  OK {s['file']:24s} tris={s['tris']:6d} prims={s['prims']} mats={s['mats']} size={s['mb']:.2f} MB  min={s['min']} max={s['max']}")
        print(f"     nodes={s['nodes']}  mats={s['mat_names']}  ext={s['extensions']}")
        for im in s["images"]:
            print(f"     img: {im[0]} {im[1]} {im[2]} {im[3]/1024:.1f} KB")
    star_s = stats[3]
    assembled_top_y = CROWN_PIVOT_Z + star_s["max"][1]
    print("-" * 78)
    print(f"  TOTAL: tris={tot_tris}, prims={tot_prims}, mats={tot_mats}, size={tot_bytes/(1024*1024):.2f} MB")
    print(f"  CROWN PIVOT (tree-local glTF Y-up): (0.0000, {CROWN_PIVOT_Z:.4f}, 0.0000)")
    print(f"  STAR LOCAL Y SPAN: [{star_s['min'][1]:.4f}, {star_s['max'][1]:.4f}]  -> assembled top Y = {assembled_top_y:.4f} m")
    print(f"  Done in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
