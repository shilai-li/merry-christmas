#!/usr/bin/env python3
"""Build a realistic, museum/film-grade 3D Nordmann Fir Christmas Tree in Blender.

Run strictly in isolated headless mode:
    blender --background --python assets/blender/build_real_christmas_tree.py -- [options]

Outputs:
    assets/blender/textures/tree/*.png
    assets/blender/real_christmas_tree.blend  (all textures packed, AgX, Material Preview)
    <render_dir>/tree_hero_front.png
    <render_dir>/tree_closeup_branches.png
    <render_dir>/tree_side_base.png
"""

from __future__ import annotations

import argparse
import math
import os
import random
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import bpy
import bmesh
from mathutils import Euler, Matrix, Vector
import numpy as np
from PIL import Image, ImageDraw, ImageFilter

REPO_ROOT = Path(__file__).resolve().parents[2]
BLEND_PATH = REPO_ROOT / "assets" / "blender" / "real_christmas_tree.blend"
TEX_DIR = REPO_ROOT / "assets" / "blender" / "textures" / "tree"
DEFAULT_RENDER_DIR = REPO_ROOT / "assets" / "blender" / "renders" / "tree"

GOLDEN_ANGLE = math.pi * (3.0 - math.sqrt(5.0))
HERO_AZIMUTH = math.radians(-76.0)  # Front 3/4 facing roughly -Y, slightly +X


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def clamp(x: float, lo: float, hi: float) -> float:
    return lo if x < lo else (hi if x > hi else x)


def lerp(a: float, b: float, t: float) -> float:
    return a + (b - a) * t


def smoothstep(e0: float, e1: float, x: float) -> float:
    t = clamp((x - e0) / (e1 - e0), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def lerp_rgb(c0: tuple[int, int, int], c1: tuple[int, int, int], t: float) -> tuple[int, int, int]:
    t = clamp(t, 0.0, 1.0)
    return (
        int(c0[0] + (c1[0] - c0[0]) * t),
        int(c0[1] + (c1[1] - c0[1]) * t),
        int(c0[2] + (c1[2] - c0[2]) * t),
    )


def jitter_rgb(c: tuple[int, int, int], rng: random.Random, amt: int) -> tuple[int, int, int]:
    return (
        int(clamp(c[0] + rng.randint(-amt, amt), 0, 255)),
        int(clamp(c[1] + rng.randint(-amt, amt), 0, 255)),
        int(clamp(c[2] + rng.randint(-amt, amt), 0, 255)),
    )


def tree_radius_profile(z: float) -> float:
    """Classic graceful Nordmann Fir radial envelope (meters), NOT a straight cone."""
    pts = [
        (0.24, 0.56),
        (0.36, 0.65),
        (0.50, 0.64),
        (0.72, 0.55),
        (0.96, 0.45),
        (1.20, 0.34),
        (1.42, 0.23),
        (1.60, 0.14),
        (1.74, 0.075),
        (1.85, 0.030),
        (1.92, 0.010),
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
            return lerp(r0, r1, 0.60 * s + 0.40 * t)
    return 0.015


def skirt_height(x: float, y: float) -> float:
    """Smooth height of the softly pleated Belgian ivory-linen tree skirt at world (x, y)."""
    r = math.hypot(x, y)
    if r >= 0.74:
        return 0.0
    ang = math.atan2(y, x)
    u = clamp((r - 0.17) / (0.72 - 0.17), 0.0, 1.0)
    # Soft, graceful, non-jagged radial drapery folds
    pleat = (
        0.62 * math.sin(ang * 14.0 + 0.4 + u * 0.9)
        + 0.38 * math.sin(ang * 8.0 - 1.1 - u * 0.6)
    )
    amp = 0.0135 * math.sin(u * math.pi * 0.85 + 0.25) * (1.0 - 0.14 * u)
    base = 0.024 * (1.0 - u) ** 1.15 + 0.011
    h = base + pleat * amp
    if r > 0.67:
        t_edge = smoothstep(0.67, 0.74, r)
        h = lerp(h, 0.0055, t_edge)
    return max(0.0055, h)


def orthonormal_frame(tangent: Vector, up_hint: Vector = Vector((0, 0, 1))) -> tuple[Vector, Vector, Vector]:
    """Return (right, forward, up) right-handed basis where forward == tangent.normalized()."""
    fwd = tangent.normalized()
    if abs(fwd.dot(up_hint)) > 0.96:
        up_hint = Vector((1, 0, 0))
    right = fwd.cross(up_hint).normalized()
    up = right.cross(fwd).normalized()
    return right, fwd, up


# ---------------------------------------------------------------------------
# Part 1: High-Resolution Botanical Textures (2048 -> 1024 supersampled)
# ---------------------------------------------------------------------------

def dilate_rgb_into_alpha(rgb: np.ndarray, alpha: np.ndarray, iters: int = 14) -> np.ndarray:
    """Bleed opaque RGB values outward into transparent pixels to avoid mipmap halos."""
    out = rgb.astype(np.float32).copy()
    valid = (alpha > 20).astype(np.float32)
    for _ in range(iters):
        acc = np.zeros_like(out)
        wsum = np.zeros_like(valid)
        for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1)):
            sv = np.roll(np.roll(valid, dy, axis=0), dx, axis=1)
            sc = np.roll(np.roll(out, dy, axis=0), dx, axis=1)
            acc += sc * sv[:, :, None]
            wsum += sv
        fill = (valid < 0.5) & (wsum > 0.0)
        if not np.any(fill):
            break
        out[fill] = acc[fill] / wsum[fill, None]
        valid[fill] = 1.0
    return np.clip(out, 0, 255).astype(np.uint8)


def quad_bezier(p0, p1, p2, t: float) -> tuple[float, float]:
    mt = 1.0 - t
    return (
        mt * mt * p0[0] + 2.0 * mt * t * p1[0] + t * t * p2[0],
        mt * mt * p0[1] + 2.0 * mt * t * p1[1] + t * t * p2[1],
    )


def eval_shoot(pts: list[tuple[float, float]], t: float) -> tuple[tuple[float, float], tuple[float, float]]:
    """Evaluate polyline at t in [0, 1], returning (pos, unit_tangent)."""
    n = len(pts) - 1
    ft = clamp(t, 0.0, 1.0) * n
    i = min(int(ft), n - 1)
    lt = ft - i
    x0, y0 = pts[i]
    x1, y1 = pts[i + 1]
    pos = (lerp(x0, x1, lt), lerp(y0, y1, lt))
    dx, dy = x1 - x0, y1 - y0
    ln = math.hypot(dx, dy) + 1e-8
    return pos, (dx / ln, dy / ln)


def make_curved_shoot(
    start: tuple[float, float],
    angle: float,
    length: float,
    bend: float,
    steps: int = 12,
) -> list[tuple[float, float]]:
    """Generate a gently curved shoot polyline in normalized image coords (0..1)."""
    ca, sa = math.cos(angle), math.sin(angle)
    nx, ny = -sa, ca
    p0 = start
    p2 = (start[0] + ca * length, start[1] + sa * length)
    p1 = (
        start[0] + ca * length * 0.52 + nx * bend,
        start[1] + sa * length * 0.52 + ny * bend,
    )
    return [quad_bezier(p0, p1, p2, i / steps) for i in range(steps + 1)]


def draw_needle(
    draw_col: ImageDraw.ImageDraw,
    draw_alp: ImageDraw.ImageDraw,
    draw_bmp: ImageDraw.ImageDraw,
    draw_rgh: ImageDraw.ImageDraw,
    S: int,
    base: tuple[float, float],
    angle: float,
    length: float,
    width: float,
    curve: float,
    col_base: tuple[int, int, int],
    col_mid: tuple[int, int, int],
    col_tip: tuple[int, int, int],
    col_rib: tuple[int, int, int],
    bmp_val: int,
    rgh_val: int,
    frost_amt: float,
    rng: random.Random,
) -> None:
    """Draw a single plump curved Nordmann fir needle with rounded tip & midrib."""
    ca, sa = math.cos(angle), math.sin(angle)
    nx, ny = -sa, ca
    p0 = (base[0] * S, base[1] * S)
    L = length * S
    W = width * S
    p2 = (p0[0] + ca * L, p0[1] + sa * L)
    p1 = (p0[0] + ca * L * 0.52 + nx * curve * L, p0[1] + sa * L * 0.52 + ny * curve * L)

    segs = 6
    left_pts = []
    right_pts = []
    center_pts = []
    for k in range(segs + 1):
        u = k / segs
        cx, cy = quad_bezier(p0, p1, p2, u)
        # Tangent
        tx = 2 * (1 - u) * (p1[0] - p0[0]) + 2 * u * (p2[0] - p1[0])
        ty = 2 * (1 - u) * (p1[1] - p0[1]) + 2 * u * (p2[1] - p1[1])
        tl = math.hypot(tx, ty) + 1e-6
        px, py = -ty / tl, tx / tl
        # Crisp slender conifer needle profile: thin base -> stiff narrow pin -> softly pointed tip
        if u < 0.10:
            wf = lerp(0.55, 1.0, u / 0.10)
        elif u < 0.76:
            wf = lerp(1.0, 0.82, (u - 0.10) / 0.66)
        else:
            wf = lerp(0.82, 0.08, (u - 0.76) / 0.24)
        hw = max(0.6, 0.5 * W * wf)
        left_pts.append((cx + px * hw, cy + py * hw))
        right_pts.append((cx - px * hw, cy - py * hw))
        center_pts.append((cx, cy))

    poly = left_pts + list(reversed(right_pts))
    draw_alp.polygon(poly, fill=255)

    # 3-band lengthwise shading along blade (base AO -> rich mid -> crisp tip)
    for k in range(segs):
        u = (k + 0.5) / segs
        if u < 0.42:
            c = lerp_rgb(col_base, col_mid, u / 0.42)
        else:
            c = lerp_rgb(col_mid, col_tip, (u - 0.42) / 0.58)
        b_seg = int(clamp(bmp_val + (u - 0.35) * 18, 25, 250))
        r_seg = int(clamp(rgh_val - u * 10, 48, 240))
        if frost_amt > 0.0 and u > (1.0 - frost_amt * 0.85):
            fu = smoothstep(1.0 - frost_amt * 0.85, 0.98, u) * frost_amt
            fu *= rng.uniform(0.78, 1.12)
            frost_col = jitter_rgb((242, 247, 252), rng, 6)
            c = lerp_rgb(c, frost_col, clamp(fu * 0.92, 0.0, 0.95))
            b_seg = int(clamp(b_seg + fu * 28, 30, 255))
            r_seg = int(clamp(lerp(r_seg, 66, fu * 0.8), 44, 220))
        quad = [left_pts[k], left_pts[k + 1], right_pts[k + 1], right_pts[k]]
        draw_col.polygon(quad, fill=c)
        draw_bmp.polygon(quad, fill=b_seg)
        draw_rgh.polygon(quad, fill=r_seg)

    # Subtle glossy central midrib groove/ridge
    rib_w = max(1, int(W * 0.22))
    draw_col.line(center_pts[1:-1], fill=col_rib, width=rib_w)
    draw_bmp.line(center_pts[1:-1], fill=int(clamp(bmp_val + 24, 30, 255)), width=rib_w)


def generate_sprig_texture(variant: str, seed: int, out_size: int = 1024) -> dict[str, Path]:
    """Generate 1024x1024 RGBA albedo, bump, and roughness for one Nordmann fir sprig."""
    S = out_size * 2  # 2048 supersample
    rng = random.Random(seed)

    img_col = Image.new("RGB", (S, S), (18, 36, 19))
    img_alp = Image.new("L", (S, S), 0)
    img_bmp = Image.new("L", (S, S), 40)
    img_rgh = Image.new("L", (S, S), 118)

    dc = ImageDraw.Draw(img_col)
    da = ImageDraw.Draw(img_alp)
    db = ImageDraw.Draw(img_bmp)
    dr = ImageDraw.Draw(img_rgh)

    # Palettes: authentic cool-rich Nordmann Fir / Norway Spruce blue-pine (NOT yellow laurel!)
    if variant == "deep":
        pal_back = ((6, 20, 12), (12, 34, 20), (18, 46, 27))
        pal_mid = ((11, 31, 18), (21, 52, 29), (30, 66, 36))
        pal_front = ((16, 40, 23), (28, 66, 35), (40, 82, 44))
        pal_under = ((32, 54, 42), (52, 80, 64), (68, 98, 82))
        step_scale = 0.82
        frost_base = 0.0
    elif variant == "fresh":
        pal_back = ((10, 28, 16), (18, 48, 26), (26, 62, 33))
        pal_mid = ((16, 42, 23), (30, 72, 38), (44, 92, 48))
        pal_front = ((22, 54, 29), (42, 88, 46), (62, 114, 58))
        pal_under = ((44, 70, 56), (68, 98, 82), (88, 120, 102))
        step_scale = 1.05
        frost_base = 0.0
    else:  # frost (rich fir softly dusted with smooth powdery rime along needle tips — NO polka dots!)
        pal_back = ((10, 28, 17), (18, 48, 28), (28, 64, 36))
        pal_mid = ((16, 42, 24), (30, 70, 39), (44, 90, 49))
        pal_front = ((22, 54, 30), (42, 86, 47), (60, 110, 58))
        pal_under = ((56, 82, 70), (84, 112, 98), (108, 134, 122))
        step_scale = 1.04
        frost_base = 0.92

    # Open feathery conifer spray: distinct projecting finger-like side shoots with real air gaps!
    shoots: list[tuple[list[tuple[float, float]], float, float, int]] = []
    main_ang = -math.pi * 0.5 + rng.uniform(-0.03, 0.03)
    main_pts = make_curved_shoot((0.50, 0.96), main_ang, 0.84, rng.uniform(-0.018, 0.018), steps=18)
    shoots.append((main_pts, 11.5, 1.05, 0))

    if variant == "deep":
        pairs = [
            (0.20, 0.44, 0.86, True),
            (0.42, 0.37, 0.74, False),
            (0.62, 0.27, 0.62, False),
            (0.79, 0.16, 0.48, False),
        ]
    elif variant == "fresh":
        pairs = [
            (0.23, 0.43, 0.84, False),
            (0.47, 0.34, 0.72, False),
            (0.69, 0.23, 0.58, False),
            (0.84, 0.12, 0.44, False),
        ]
    else:
        pairs = [
            (0.22, 0.42, 0.85, False),
            (0.46, 0.34, 0.73, False),
            (0.68, 0.23, 0.58, False),
            (0.83, 0.12, 0.45, False),
        ]

    for t_pos, slen, spread, has_tert in pairs:
        for side in (-1, 1):
            ts = clamp(t_pos + rng.uniform(-0.025, 0.025), 0.14, 0.88)
            pos, tang = eval_shoot(main_pts, ts)
            base_ang = math.atan2(tang[1], tang[0])
            ang = base_ang + side * (spread + rng.uniform(-0.07, 0.07))
            ln = slen * rng.uniform(0.92, 1.06)
            # Crisp subtle forward sweep (spruce/fir shoots are stiff, not droopy!)
            bend = -side * ln * rng.uniform(0.03, 0.09)
            spts = make_curved_shoot(pos, ang, ln, bend, steps=12)
            shoots.append((spts, 7.8 * (ln / 0.42), 0.90, 1))

            if has_tert and ln > 0.32:
                p_t, tg_t = eval_shoot(spts, 0.46)
                ba_t = math.atan2(tg_t[1], tg_t[0])
                a_t = ba_t + side * rng.uniform(0.58, 0.76)
                l_t = ln * 0.38
                tpts = make_curved_shoot(p_t, a_t, l_t, -side * l_t * 0.05, steps=8)
                shoots.append((tpts, 5.2, 0.74, 2))

    # Draw 3 layered passes of needles (0=back occluded, 1=mid comb, 2=front bottlebrush)
    def draw_stems(bright: float) -> None:
        for pts, thick, _, _ in shoots:
            for k in range(len(pts) - 1):
                u = k / max(1, len(pts) - 1)
                w = max(2, int(thick * lerp(1.0, 0.30, u)))
                p0 = (pts[k][0] * S, pts[k][1] * S)
                p1 = (pts[k + 1][0] * S, pts[k + 1][1] * S)
                sc = lerp_rgb((78, 44, 22), (126, 74, 36), u)
                sc = tuple(int(clamp(c * bright, 0, 255)) for c in sc)
                dc.line([p0, p1], fill=sc, width=w)
                da.line([p0, p1], fill=255, width=w)
                db.line([p0, p1], fill=int(clamp(124 * bright + 25, 40, 225)), width=w)
                dr.line([p0, p1], fill=214, width=w)

    def draw_buds() -> None:
        for pts, thick, _, _ in shoots:
            tip = (pts[-1][0] * S, pts[-1][1] * S)
            br = max(3.5, thick * 0.48)
            bbox = [tip[0] - br, tip[1] - br * 1.25, tip[0] + br, tip[1] + br * 1.25]
            dc.ellipse(bbox, fill=jitter_rgb((128, 74, 32), rng, 8))
            da.ellipse(bbox, fill=255)
            db.ellipse(bbox, fill=208)
            dr.ellipse(bbox, fill=148)

    for layer in (0, 1, 2):
        if layer == 1:
            draw_stems(0.84)
        if layer == 2:
            draw_stems(1.04)

        pal = (pal_back, pal_mid, pal_front)[layer]
        bmp_base = (86, 146, 206)[layer]
        rgh_base = (132, 98, 76)[layer]

        for pts, thick, nscale, order in shoots:
            slen = sum(
                math.hypot(pts[i + 1][0] - pts[i][0], pts[i + 1][1] - pts[i][1])
                for i in range(len(pts) - 1)
            )
            t_start = 0.08 if order == 0 else 0.06
            # Lush plush bottlebrush along each shoot while keeping crisp individual needle tips & air gaps!
            step_d = (0.0112 if layer == 1 else 0.0148) * step_scale
            count = max(8, int((slen * (1.0 - t_start)) / step_d))

            for idx in range(count):
                u = lerp(t_start, 0.99, (idx + rng.uniform(0.10, 0.90)) / count)
                pos, tang = eval_shoot(pts, u)
                if pos[0] < 0.09 or pos[0] > 0.91 or pos[1] < 0.08 or pos[1] > 0.94:
                    continue
                base_ang = math.atan2(tang[1], tang[0])
                sides = (-1, 1) if layer < 2 else (rng.choice((-1, 1)),)
                for side in sides:
                    if layer == 2:
                        # Crisp forward bottlebrush needles hugging the woody shoot
                        spread = rng.uniform(0.24, 0.78) * lerp(1.04, 0.54, u)
                        nlen = rng.uniform(0.066, 0.108) * nscale
                        nw = rng.uniform(0.0048, 0.0064)
                    elif layer == 1:
                        # Signature spiky plush spruce/fir comb sticking sharply outward!
                        spread = rng.uniform(0.74, 1.24) * lerp(1.06, 0.50, u)
                        nlen = rng.uniform(0.086, 0.128) * nscale
                        nw = rng.uniform(0.0054, 0.0072)
                    else:
                        spread = rng.uniform(0.82, 1.32) * lerp(1.06, 0.54, u)
                        nlen = rng.uniform(0.090, 0.135) * nscale
                        nw = rng.uniform(0.0056, 0.0074)

                    env = lerp(0.62, 1.0, smoothstep(0.0, 0.14, u)) * lerp(1.0, 0.38, u ** 1.9)
                    nlen *= env
                    if nlen < 0.018:
                        continue
                    ang = base_ang + side * spread + rng.uniform(-0.08, 0.08)
                    # Stiff conifer needles — barely curved!
                    curve = -side * rng.uniform(0.01, 0.06)

                    ex = pos[0] + math.cos(ang) * nlen
                    ey = pos[1] + math.sin(ang) * nlen
                    if ex < 0.015 or ex > 0.985 or ey < 0.015 or ey > 0.985:
                        nlen *= 0.68

                    use_under = (layer == 1 and rng.random() < 0.13) or (layer == 0 and rng.random() < 0.15)
                    p_use = pal_under if use_under else pal
                    cb = jitter_rgb(p_use[0], rng, 5)
                    cm = jitter_rgb(p_use[1], rng, 7)
                    ct = jitter_rgb(p_use[2], rng, 9)
                    rib = jitter_rgb(
                        (
                            min(255, cm[0] + 22),
                            min(255, cm[1] + 28),
                            min(255, cm[2] + 18),
                        ),
                        rng,
                        5,
                    )

                    # Smooth organic powdery hoarfrost on outer needle tips of 'frost' variant
                    frost_amt = 0.0
                    if frost_base > 0.0 and layer >= 1:
                        dist_tip = clamp(1.0 - pos[1], 0.0, 1.0)
                        dist_edge = clamp(abs(pos[0] - 0.5) * 2.0, 0.0, 1.0)
                        outer = clamp(0.45 * dist_tip + 0.35 * dist_edge + 0.58 * u, 0.0, 1.0)
                        drift = 0.5 + 0.5 * math.sin(pos[0] * 10.0 - pos[1] * 8.0 + seed)
                        if outer * (0.72 + 0.48 * drift) > 0.36:
                            frost_amt = clamp((outer - 0.18) * frost_base * (0.85 + 0.45 * drift) * rng.uniform(0.82, 1.20), 0.0, 1.0)

                    ox = pos[0] - tang[1] * side * (thick / S) * 0.24
                    oy = pos[1] + tang[0] * side * (thick / S) * 0.24
                    draw_needle(
                        dc, da, db, dr, S,
                        (ox, oy), ang, nlen, nw, curve,
                        cb, cm, ct, rib,
                        bmp_base + rng.randint(-12, 12),
                        rgh_base + rng.randint(-10, 10),
                        frost_amt,
                        rng,
                    )

    draw_buds()

    # Downsample 2x with Lanczos for crisp antialiased needles
    img_col = img_col.resize((out_size, out_size), Image.Resampling.LANCZOS)
    img_alp = img_alp.resize((out_size, out_size), Image.Resampling.LANCZOS)
    img_bmp = img_bmp.resize((out_size, out_size), Image.Resampling.LANCZOS)
    img_rgh = img_rgh.resize((out_size, out_size), Image.Resampling.LANCZOS)

    # Dilate RGB into transparent pixels to prevent black mipmap fringes
    rgb_arr = np.array(img_col)
    alp_arr = np.array(img_alp)
    rgb_dil = dilate_rgb_into_alpha(rgb_arr, alp_arr, iters=16)

    rgba = np.dstack([rgb_dil, alp_arr])
    p_alb = TEX_DIR / f"fir_sprig_{variant}_albedo.png"
    p_bmp = TEX_DIR / f"fir_sprig_{variant}_bump.png"
    p_rgh = TEX_DIR / f"fir_sprig_{variant}_rough.png"

    Image.fromarray(rgba, "RGBA").save(p_alb, optimize=True)
    img_bmp.save(p_bmp, optimize=True)
    img_rgh.save(p_rgh, optimize=True)

    cov = float((alp_arr > 128).mean())
    print(f"  [tex] {variant}: coverage={cov:.1%} -> {p_alb.name}")
    return {"albedo": p_alb, "bump": p_bmp, "rough": p_rgh}


def tileable_fbm(size: int, octaves: list[tuple[int, int, float]], seed: int) -> np.ndarray:
    """Fast tileable anisotropic 2D value-noise fBM in [0, 1]."""
    rng = np.random.default_rng(seed)
    acc = np.zeros((size, size), dtype=np.float32)
    wsum = 0.0
    yy, xx = np.mgrid[0:size, 0:size]
    for fx, fy, w in octaves:
        grid = rng.random((fy, fx), dtype=np.float32)
        gx = (xx / size) * fx
        gy = (yy / size) * fy
        x0 = np.floor(gx).astype(np.int32) % fx
        y0 = np.floor(gy).astype(np.int32) % fy
        x1 = (x0 + 1) % fx
        y1 = (y0 + 1) % fy
        tx = gx - np.floor(gx)
        ty = gy - np.floor(gy)
        sx = tx * tx * (3.0 - 2.0 * tx)
        sy = ty * ty * (3.0 - 2.0 * ty)
        v00 = grid[y0, x0]
        v10 = grid[y0, x1]
        v01 = grid[y1, x0]
        v11 = grid[y1, x1]
        v = (v00 * (1 - sx) + v10 * sx) * (1 - sy) + (v01 * (1 - sx) + v11 * sx) * sy
        acc += v * w
        wsum += w
    acc /= max(1e-6, wsum)
    return acc


def generate_bark_textures(size: int = 1024) -> dict[str, Path]:
    """Generate tileable furrowed fir/spruce bark PBR textures."""
    n_main = tileable_fbm(size, [(16, 4, 0.45), (32, 8, 0.30), (64, 16, 0.16), (128, 32, 0.09)], 101)
    n_fine = tileable_fbm(size, [(48, 48, 0.5), (96, 96, 0.3), (192, 192, 0.2)], 202)
    n_plate = tileable_fbm(size, [(24, 10, 0.6), (48, 22, 0.4)], 303)

    # Sharp vertical fissures with flatter scaly plates
    ridge = np.clip((n_main - 0.32) / 0.52, 0.0, 1.0)
    ridge = ridge ** 0.72
    height = np.clip(0.65 * ridge + 0.22 * n_plate + 0.13 * n_fine, 0.0, 1.0)

    # Deep dark furrow -> rich warm reddish-brown fir bark -> slightly lighter weathered ridge
    c_fissure = np.array([28, 17, 12], dtype=np.float32)
    c_mid = np.array([72, 46, 31], dtype=np.float32)
    c_ridge = np.array([102, 70, 49], dtype=np.float32)
    c_resin = np.array([138, 86, 42], dtype=np.float32)

    t1 = np.clip(height * 1.6, 0.0, 1.0)[:, :, None]
    t2 = np.clip((height - 0.52) / 0.48, 0.0, 1.0)[:, :, None]
    alb = c_fissure * (1 - t1) + c_mid * t1
    alb = alb * (1 - t2) + c_ridge * t2
    resin_mask = np.clip((n_plate * n_fine - 0.44) * 5.0, 0.0, 0.45)[:, :, None]
    alb = alb * (1 - resin_mask) + c_resin * resin_mask

    rough = np.clip(0.92 - 0.16 * height - 0.30 * resin_mask[:, :, 0] + (n_fine - 0.5) * 0.08, 0.48, 0.96)

    p_alb = TEX_DIR / "fir_bark_albedo.png"
    p_bmp = TEX_DIR / "fir_bark_bump.png"
    p_rgh = TEX_DIR / "fir_bark_rough.png"
    Image.fromarray(np.clip(alb, 0, 255).astype(np.uint8), "RGB").save(p_alb, optimize=True)
    Image.fromarray(np.clip(height * 255, 0, 255).astype(np.uint8), "L").save(p_bmp, optimize=True)
    Image.fromarray(np.clip(rough * 255, 0, 255).astype(np.uint8), "L").save(p_rgh, optimize=True)
    print(f"  [tex] bark -> {p_alb.name}")
    return {"albedo": p_alb, "bump": p_bmp, "rough": p_rgh}


def ensure_textures(rebuild: bool = False) -> dict[str, dict[str, Path]]:
    TEX_DIR.mkdir(parents=True, exist_ok=True)
    specs = [("deep", 1107), ("fresh", 2213), ("frost", 3329)]
    out: dict[str, dict[str, Path]] = {}
    for var, seed in specs:
        paths = {
            "albedo": TEX_DIR / f"fir_sprig_{var}_albedo.png",
            "bump": TEX_DIR / f"fir_sprig_{var}_bump.png",
            "rough": TEX_DIR / f"fir_sprig_{var}_rough.png",
        }
        if rebuild or not all(p.exists() for p in paths.values()):
            paths = generate_sprig_texture(var, seed, out_size=1024)
        out[var] = paths
    bpaths = {
        "albedo": TEX_DIR / "fir_bark_albedo.png",
        "bump": TEX_DIR / "fir_bark_bump.png",
        "rough": TEX_DIR / "fir_bark_rough.png",
    }
    if rebuild or not all(p.exists() for p in bpaths.values()):
        bpaths = generate_bark_textures(size=1024)
    out["bark"] = bpaths
    return out


# ---------------------------------------------------------------------------
# Part 2: Blender Scene & Collection Setup
# ---------------------------------------------------------------------------

def reset_scene() -> dict[str, bpy.types.Collection]:
    # Keep default Blender workspaces/UI so Material Preview & camera view persist on open.
    bpy.ops.wm.read_factory_settings(use_empty=False)
    for obj in list(bpy.data.objects):
        bpy.data.objects.remove(obj, do_unlink=True)
    for col in list(bpy.data.collections):
        bpy.data.collections.remove(col)
    for datablock in (bpy.data.meshes, bpy.data.materials, bpy.data.lights, bpy.data.cameras, bpy.data.worlds, bpy.data.images):
        for item in list(datablock):
            if item.users == 0:
                datablock.remove(item)
    scene = bpy.context.scene
    scene.unit_settings.system = "METRIC"
    scene.unit_settings.scale_length = 1.0

    scene.view_settings.view_transform = "AgX"
    try:
        scene.view_settings.look = "AgX - Medium High Contrast"
    except Exception:
        scene.view_settings.look = "None"
    scene.view_settings.exposure = 0.0
    scene.view_settings.gamma = 1.0

    root = scene.collection
    cols: dict[str, bpy.types.Collection] = {}

    def make_col(name: str, parent: bpy.types.Collection) -> bpy.types.Collection:
        c = bpy.data.collections.new(name)
        parent.children.link(c)
        cols[name] = c
        return c

    tree_col = make_col("ChristmasTree", root)
    for sub in (
        "Trunk_Branches",
        "Foliage_Needles",
        "Lights",
        "Ornaments",
        "Ribbons_Pinecones",
        "Star_Topper",
        "Base_Gifts",
    ):
        make_col(sub, tree_col)

    studio_col = make_col("Studio", root)
    make_col("Tree_Interior_Lights", studio_col)
    return cols


def link_obj(obj: bpy.types.Object, col: bpy.types.Collection) -> bpy.types.Object:
    col.objects.link(obj)
    return obj


def bm_to_object(
    bm: bmesh.types.BMesh,
    name: str,
    col: bpy.types.Collection,
    mat: bpy.types.Material | None = None,
    smooth: bool = True,
) -> bpy.types.Object:
    mesh = bpy.data.meshes.new(name)
    bm.normal_update()
    bm.to_mesh(mesh)
    bm.free()
    if smooth and len(mesh.polygons) > 0:
        mesh.polygons.foreach_set("use_smooth", [True] * len(mesh.polygons))
    if mat is not None:
        mesh.materials.append(mat)
    mesh.update()
    obj = bpy.data.objects.new(name, mesh)
    return link_obj(obj, col)


def add_tube(
    bm: bmesh.types.BMesh,
    uv_layer,
    pts: list[Vector],
    radii: list[float],
    sides: int = 8,
    v_scale: float = 4.0,
    cap_end: bool = True,
    cap_start: bool = False,
) -> None:
    """Append a tapered smooth UV-mapped tube along pts into bm."""
    if len(pts) < 2:
        return
    rings = []
    cum_len = 0.0
    prev_up = Vector((0, 0, 1))
    for i, p in enumerate(pts):
        if i == 0:
            tang = pts[1] - pts[0]
        elif i == len(pts) - 1:
            tang = pts[-1] - pts[-2]
        else:
            tang = pts[i + 1] - pts[i - 1]
        if tang.length < 1e-7:
            tang = Vector((0, 0, 1))
        right, fwd, up = orthonormal_frame(tang, prev_up)
        prev_up = up
        r = max(0.0005, radii[i])
        ring = []
        for s in range(sides):
            ang = (2.0 * math.pi * s) / sides
            v = bm.verts.new(p + (right * math.cos(ang) + up * math.sin(ang)) * r)
            ring.append(v)
        rings.append((ring, cum_len))
        if i < len(pts) - 1:
            cum_len += (pts[i + 1] - pts[i]).length

    for i in range(len(rings) - 1):
        r0, l0 = rings[i]
        r1, l1 = rings[i + 1]
        v0 = l0 * v_scale
        v1 = l1 * v_scale
        for s in range(sides):
            sn = (s + 1) % sides
            u0 = s / sides
            u1 = (s + 1) / sides
            try:
                f = bm.faces.new((r0[s], r0[sn], r1[sn], r1[s]))
                f.loops[0][uv_layer].uv = (u0, v0)
                f.loops[1][uv_layer].uv = (u1, v0)
                f.loops[2][uv_layer].uv = (u1, v1)
                f.loops[3][uv_layer].uv = (u0, v1)
            except ValueError:
                pass

    if cap_start and len(rings[0][0]) >= 3:
        try:
            bm.faces.new(list(reversed(rings[0][0])))
        except ValueError:
            pass
    if cap_end and len(rings[-1][0]) >= 3:
        try:
            bm.faces.new(rings[-1][0])
        except ValueError:
            pass


# ---------------------------------------------------------------------------
# Part 3: Materials (Cycles + Blender 5.3 EEVEE Material Preview + AgX)
# ---------------------------------------------------------------------------

def load_img(path: Path, colorspace: str = "sRGB") -> bpy.types.Image:
    img = bpy.data.images.load(str(path), check_existing=True)
    img.colorspace_settings.name = colorspace
    return img


def new_mat(name: str) -> tuple[bpy.types.Material, bpy.types.NodeTree, bpy.types.Node, bpy.types.Node]:
    mat = bpy.data.materials.new(name)
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    out.location = (600, 0)
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.location = (180, 0)
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    return mat, nt, bsdf, out


def set_input(node: bpy.types.Node, name: str, val) -> None:
    sock = node.inputs.get(name)
    if sock is not None:
        sock.default_value = val


def build_materials(tex: dict[str, dict[str, Path]]) -> dict[str, bpy.types.Material]:
    mats: dict[str, bpy.types.Material] = {}

    # 1. Fir sprig needle materials (deep, fresh, frost)
    for var in ("deep", "fresh", "frost"):
        mat, nt, bsdf, out = new_mat(f"Mat_Fir_Sprig_{var.capitalize()}")
        mat.surface_render_method = "DITHERED"
        mat.use_transparent_shadow = True
        mat.use_backface_culling = False

        uv = nt.nodes.new("ShaderNodeTexCoord")
        uv.location = (-950, 0)

        t_alb = nt.nodes.new("ShaderNodeTexImage")
        t_alb.image = load_img(tex[var]["albedo"], "sRGB")
        t_alb.extension = "CLIP"
        t_alb.location = (-620, 260)
        nt.links.new(uv.outputs["UV"], t_alb.inputs["Vector"])

        t_bmp = nt.nodes.new("ShaderNodeTexImage")
        t_bmp.image = load_img(tex[var]["bump"], "Non-Color")
        t_bmp.extension = "CLIP"
        t_bmp.location = (-620, -240)
        nt.links.new(uv.outputs["UV"], t_bmp.inputs["Vector"])

        t_rgh = nt.nodes.new("ShaderNodeTexImage")
        t_rgh.image = load_img(tex[var]["rough"], "Non-Color")
        t_rgh.extension = "CLIP"
        t_rgh.location = (-620, -10)
        nt.links.new(uv.outputs["UV"], t_rgh.inputs["Vector"])

        # Per-sprig AO + subtle organic tint from vertex color 'Col'
        vcol = nt.nodes.new("ShaderNodeVertexColor")
        vcol.layer_name = "Col"
        vcol.location = (-620, 480)

        mix_ao = nt.nodes.new("ShaderNodeMix")
        mix_ao.data_type = "RGBA"
        mix_ao.blend_type = "MULTIPLY"
        mix_ao.inputs["Factor"].default_value = 0.85 if var != "frost" else 0.72
        mix_ao.location = (-260, 300)
        nt.links.new(t_alb.outputs["Color"], mix_ao.inputs["A"])
        nt.links.new(vcol.outputs["Color"], mix_ao.inputs["B"])
        nt.links.new(mix_ao.outputs["Result"], bsdf.inputs["Base Color"])

        # Waxy fir cuticle catching warm fairy-light sparkles
        nt.links.new(t_rgh.outputs["Color"], bsdf.inputs["Roughness"])
        set_input(bsdf, "Specular IOR Level", 0.62)
        set_input(bsdf, "Coat Weight", 0.24 if var != "frost" else 0.30)
        set_input(bsdf, "Coat Roughness", 0.24)
        set_input(bsdf, "Subsurface Weight", 0.0)

        bump = nt.nodes.new("ShaderNodeBump")
        bump.inputs["Strength"].default_value = 0.68
        bump.inputs["Distance"].default_value = 0.004
        bump.location = (-200, -220)
        nt.links.new(t_bmp.outputs["Color"], bump.inputs["Height"])
        nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])

        # Soft backlit translucency for warm inner fairy-light glow through waxy needles
        trans = nt.nodes.new("ShaderNodeBsdfTranslucent")
        trans.location = (180, -340)
        hsv = nt.nodes.new("ShaderNodeHueSaturation")
        hsv.inputs["Hue"].default_value = 0.48
        hsv.inputs["Saturation"].default_value = 1.25
        hsv.inputs["Value"].default_value = 0.85
        hsv.location = (-40, -360)
        nt.links.new(mix_ao.outputs["Result"], hsv.inputs["Color"])
        nt.links.new(hsv.outputs["Color"], trans.inputs["Color"])
        nt.links.new(bump.outputs["Normal"], trans.inputs["Normal"])

        # Soft backlit translucency for warm inner fairy-light glow through waxy needles
        mix_tr = nt.nodes.new("ShaderNodeMixShader")
        mix_tr.inputs["Fac"].default_value = 0.16 if var != "deep" else 0.08
        mix_tr.location = (430, -80)
        nt.links.new(bsdf.outputs["BSDF"], mix_tr.inputs[1])
        nt.links.new(trans.outputs["BSDF"], mix_tr.inputs[2])

        # Crisp sharpened alpha mask (preserves fine individual spiky spruce needles!)
        mr = nt.nodes.new("ShaderNodeMapRange")
        mr.clamp = True
        mr.inputs["From Min"].default_value = 0.22
        mr.inputs["From Max"].default_value = 0.48
        mr.location = (-200, 110)
        nt.links.new(t_alb.outputs["Alpha"], mr.inputs["Value"])

        tp = nt.nodes.new("ShaderNodeBsdfTransparent")
        tp.location = (430, 120)

        mix_alp = nt.nodes.new("ShaderNodeMixShader")
        mix_alp.location = (640, 20)
        nt.links.new(mr.outputs["Result"], mix_alp.inputs["Fac"])
        nt.links.new(tp.outputs["BSDF"], mix_alp.inputs[1])
        nt.links.new(mix_tr.outputs["Shader"], mix_alp.inputs[2])

        out.location = (860, 20)
        nt.links.new(mix_alp.outputs["Shader"], out.inputs["Surface"])
        mats[f"sprig_{var}"] = mat

    # 2. Fir bark
    mat, nt, bsdf, _ = new_mat("Mat_Fir_Bark")
    uv = nt.nodes.new("ShaderNodeTexCoord")
    t_a = nt.nodes.new("ShaderNodeTexImage")
    t_a.image = load_img(tex["bark"]["albedo"], "sRGB")
    t_b = nt.nodes.new("ShaderNodeTexImage")
    t_b.image = load_img(tex["bark"]["bump"], "Non-Color")
    t_r = nt.nodes.new("ShaderNodeTexImage")
    t_r.image = load_img(tex["bark"]["rough"], "Non-Color")
    for n in (t_a, t_b, t_r):
        nt.links.new(uv.outputs["UV"], n.inputs["Vector"])
    nt.links.new(t_a.outputs["Color"], bsdf.inputs["Base Color"])
    nt.links.new(t_r.outputs["Color"], bsdf.inputs["Roughness"])
    bmp = nt.nodes.new("ShaderNodeBump")
    bmp.inputs["Strength"].default_value = 0.72
    bmp.inputs["Distance"].default_value = 0.008
    nt.links.new(t_b.outputs["Color"], bmp.inputs["Height"])
    nt.links.new(bmp.outputs["Normal"], bsdf.inputs["Normal"])
    mats["bark"] = mat

    # 3. Delicate sparkling snow tufts
    mat, nt, bsdf, _ = new_mat("Mat_Snow_Dusting")
    set_input(bsdf, "Base Color", (0.86, 0.90, 0.95, 1.0))
    set_input(bsdf, "Roughness", 0.36)
    set_input(bsdf, "Subsurface Weight", 0.38)
    set_input(bsdf, "Subsurface Scale", 0.018)
    set_input(bsdf, "Coat Weight", 0.25)
    set_input(bsdf, "Coat Roughness", 0.16)
    tc = nt.nodes.new("ShaderNodeTexCoord")
    ns = nt.nodes.new("ShaderNodeTexNoise")
    ns.inputs["Scale"].default_value = 68.0
    ns.inputs["Detail"].default_value = 8.0
    nt.links.new(tc.outputs["Object"], ns.inputs["Vector"])
    bmp = nt.nodes.new("ShaderNodeBump")
    bmp.inputs["Strength"].default_value = 0.38
    bmp.inputs["Distance"].default_value = 0.004
    nt.links.new(ns.outputs["Fac"], bmp.inputs["Height"])
    nt.links.new(bmp.outputs["Normal"], bsdf.inputs["Normal"])
    mats["snow"] = mat

    # 4. Fairy light wire, socket, and warm 2550K bulbs
    mat, nt, bsdf, _ = new_mat("Mat_Light_Wire")
    set_input(bsdf, "Base Color", (0.012, 0.028, 0.014, 1.0))
    set_input(bsdf, "Roughness", 0.78)
    mats["light_wire"] = mat

    mat, nt, bsdf, _ = new_mat("Mat_Fairy_Bulb")
    vcol = nt.nodes.new("ShaderNodeVertexColor")
    vcol.layer_name = "Col"
    set_input(bsdf, "Base Color", (1.0, 0.78, 0.42, 1.0))
    set_input(bsdf, "Roughness", 0.06)
    nt.links.new(vcol.outputs["Color"], bsdf.inputs["Emission Color"])
    set_input(bsdf, "Emission Strength", 2.5)
    mats["fairy_bulb"] = mat

    # 5. Luxury blown-glass & metallic baubles
    def make_bauble_mat(
        name: str,
        color: tuple[float, float, float, float],
        metallic: float,
        roughness: float,
        coat: float = 0.0,
        coat_rough: float = 0.03,
        bump_mode: str = "none",
        sheen: float = 0.0,
    ) -> bpy.types.Material:
        m, n_t, b, _ = new_mat(name)
        set_input(b, "Base Color", color)
        set_input(b, "Metallic", metallic)
        set_input(b, "Roughness", roughness)
        set_input(b, "Coat Weight", coat)
        set_input(b, "Coat Roughness", coat_rough)
        set_input(b, "Sheen Weight", sheen)
        if bump_mode == "hammered":
            tc = n_t.nodes.new("ShaderNodeTexCoord")
            vor = n_t.nodes.new("ShaderNodeTexVoronoi")
            vor.inputs["Scale"].default_value = 95.0
            n_t.links.new(tc.outputs["Object"], vor.inputs["Vector"])
            bp = n_t.nodes.new("ShaderNodeBump")
            bp.inputs["Strength"].default_value = 0.22
            bp.inputs["Distance"].default_value = 0.002
            n_t.links.new(vor.outputs["Distance"], bp.inputs["Height"])
            n_t.links.new(bp.outputs["Normal"], b.inputs["Normal"])
        elif bump_mode == "satin":
            tc = n_t.nodes.new("ShaderNodeTexCoord")
            ns = n_t.nodes.new("ShaderNodeTexNoise")
            ns.inputs["Scale"].default_value = 260.0
            ns.inputs["Detail"].default_value = 6.0
            n_t.links.new(tc.outputs["Object"], ns.inputs["Vector"])
            bp = n_t.nodes.new("ShaderNodeBump")
            bp.inputs["Strength"].default_value = 0.05
            bp.inputs["Distance"].default_value = 0.001
            n_t.links.new(ns.outputs["Fac"], bp.inputs["Height"])
            n_t.links.new(bp.outputs["Normal"], b.inputs["Normal"])
        elif bump_mode == "frost":
            tc = n_t.nodes.new("ShaderNodeTexCoord")
            vor = n_t.nodes.new("ShaderNodeTexVoronoi")
            vor.inputs["Scale"].default_value = 420.0
            n_t.links.new(tc.outputs["Object"], vor.inputs["Vector"])
            bp = n_t.nodes.new("ShaderNodeBump")
            bp.inputs["Strength"].default_value = 0.10
            bp.inputs["Distance"].default_value = 0.001
            n_t.links.new(vor.outputs["Distance"], bp.inputs["Height"])
            n_t.links.new(bp.outputs["Normal"], b.inputs["Normal"])
        return m

    mats["bauble_ruby"] = make_bauble_mat(
        "Mat_Bauble_Ruby", (0.28, 0.008, 0.022, 1.0), 0.32, 0.06, coat=1.0, coat_rough=0.015
    )
    mats["bauble_gold"] = make_bauble_mat(
        "Mat_Bauble_Champagne_Gold", (0.78, 0.59, 0.30, 1.0), 0.96, 0.21, coat=0.25, bump_mode="satin"
    )
    mats["bauble_bronze"] = make_bauble_mat(
        "Mat_Bauble_Antique_Bronze", (0.40, 0.20, 0.085, 1.0), 0.94, 0.19, coat=0.35, bump_mode="hammered"
    )
    mats["bauble_pearl"] = make_bauble_mat(
        "Mat_Bauble_Pearl_Ivory", (0.82, 0.76, 0.66, 1.0), 0.18, 0.28, coat=0.55, coat_rough=0.08, bump_mode="frost", sheen=0.25
    )
    mats["bauble_emerald"] = make_bauble_mat(
        "Mat_Bauble_Emerald", (0.012, 0.16, 0.085, 1.0), 0.52, 0.07, coat=1.0, coat_rough=0.02
    )
    mats["brass"] = make_bauble_mat(
        "Mat_Antique_Brass", (0.72, 0.52, 0.20, 1.0), 0.98, 0.22, bump_mode="satin"
    )

    # 6. Wired gold-edged crimson velvet ribbon (UV.x separates velvet center from gold border)
    mat, nt, bsdf, _ = new_mat("Mat_Velvet_Ribbon_Gold_Edge")
    uv = nt.nodes.new("ShaderNodeTexCoord")
    sep = nt.nodes.new("ShaderNodeSeparateXYZ")
    nt.links.new(uv.outputs["UV"], sep.inputs["Vector"])
    # Distance from center u = 0.5 -> [0, 0.5]
    sub = nt.nodes.new("ShaderNodeMath")
    sub.operation = "SUBTRACT"
    sub.inputs[1].default_value = 0.5
    nt.links.new(sep.outputs["X"], sub.inputs[0])
    ab = nt.nodes.new("ShaderNodeMath")
    ab.operation = "ABSOLUTE"
    nt.links.new(sub.outputs["Value"], ab.inputs[0])
    edge_mask = nt.nodes.new("ShaderNodeMapRange")
    edge_mask.clamp = True
    edge_mask.inputs["From Min"].default_value = 0.425
    edge_mask.inputs["From Max"].default_value = 0.442
    nt.links.new(ab.outputs["Value"], edge_mask.inputs["Value"])

    # Soft velvet micro-sheen + rich deep crimson color (tinted sheen, NEVER white!)
    mix_col = nt.nodes.new("ShaderNodeMix")
    mix_col.data_type = "RGBA"
    mix_col.inputs["A"].default_value = (0.11, 0.003, 0.011, 1.0)
    mix_col.inputs["B"].default_value = (0.82, 0.60, 0.22, 1.0)
    nt.links.new(edge_mask.outputs["Result"], mix_col.inputs["Factor"])
    nt.links.new(mix_col.outputs["Result"], bsdf.inputs["Base Color"])

    mix_met = nt.nodes.new("ShaderNodeMapRange")
    mix_met.inputs["From Min"].default_value = 0.0
    mix_met.inputs["From Max"].default_value = 1.0
    mix_met.inputs["To Min"].default_value = 0.0
    mix_met.inputs["To Max"].default_value = 0.98
    nt.links.new(edge_mask.outputs["Result"], mix_met.inputs["Value"])
    nt.links.new(mix_met.outputs["Result"], bsdf.inputs["Metallic"])

    mix_rgh = nt.nodes.new("ShaderNodeMapRange")
    mix_rgh.inputs["To Min"].default_value = 0.86
    mix_rgh.inputs["To Max"].default_value = 0.20
    nt.links.new(edge_mask.outputs["Result"], mix_rgh.inputs["Value"])
    nt.links.new(mix_rgh.outputs["Result"], bsdf.inputs["Roughness"])

    set_input(bsdf, "Sheen Weight", 0.52)
    set_input(bsdf, "Sheen Roughness", 0.42)
    set_input(bsdf, "Sheen Tint", (0.58, 0.04, 0.08, 1.0))

    ns = nt.nodes.new("ShaderNodeTexNoise")
    ns.inputs["Scale"].default_value = 380.0
    ns.inputs["Detail"].default_value = 8.0
    nt.links.new(uv.outputs["Object"], ns.inputs["Vector"])
    bmp = nt.nodes.new("ShaderNodeBump")
    bmp.inputs["Strength"].default_value = 0.14
    bmp.inputs["Distance"].default_value = 0.001
    nt.links.new(ns.outputs["Fac"], bmp.inputs["Height"])
    nt.links.new(bmp.outputs["Normal"], bsdf.inputs["Normal"])
    mats["velvet_ribbon"] = mat

    # 7. Frosted-tip Fibonacci pinecone (UV.y = 0 base -> 1 outer scale tip)
    mat, nt, bsdf, _ = new_mat("Mat_Pinecone_Frosted")
    uv = nt.nodes.new("ShaderNodeTexCoord")
    sep = nt.nodes.new("ShaderNodeSeparateXYZ")
    nt.links.new(uv.outputs["UV"], sep.inputs["Vector"])

    ns = nt.nodes.new("ShaderNodeTexNoise")
    ns.inputs["Scale"].default_value = 85.0
    ns.inputs["Detail"].default_value = 6.0
    nt.links.new(uv.outputs["Object"], ns.inputs["Vector"])

    ramp = nt.nodes.new("ShaderNodeValToRGB")
    elems = ramp.color_ramp.elements
    elems[0].position = 0.0
    elems[0].color = (0.045, 0.020, 0.009, 1.0)
    elems[1].position = 0.72
    elems[1].color = (0.20, 0.098, 0.042, 1.0)
    e2 = elems.new(0.84)
    e2.color = (0.30, 0.17, 0.085, 1.0)
    e3 = elems.new(0.92)
    e3.color = (0.76, 0.80, 0.84, 1.0)
    nt.links.new(sep.outputs["Y"], ramp.inputs["Fac"])

    mix_pc = nt.nodes.new("ShaderNodeMix")
    mix_pc.data_type = "RGBA"
    mix_pc.blend_type = "MULTIPLY"
    mix_pc.inputs["Factor"].default_value = 0.25
    nt.links.new(ramp.outputs["Color"], mix_pc.inputs["A"])
    nt.links.new(ns.outputs["Fac"], mix_pc.inputs["B"])
    nt.links.new(mix_pc.outputs["Result"], bsdf.inputs["Base Color"])
    set_input(bsdf, "Roughness", 0.78)
    bmp = nt.nodes.new("ShaderNodeBump")
    bmp.inputs["Strength"].default_value = 0.42
    bmp.inputs["Distance"].default_value = 0.003
    nt.links.new(ns.outputs["Fac"], bmp.inputs["Height"])
    nt.links.new(bmp.outputs["Normal"], bsdf.inputs["Normal"])
    mats["pinecone"] = mat

    # 8. Bethlehem star topper
    mats["star_gold"] = make_bauble_mat(
        "Mat_Star_Gold", (0.86, 0.65, 0.26, 1.0), 0.98, 0.16, coat=0.3, bump_mode="satin"
    )
    mat, nt, bsdf, _ = new_mat("Mat_Star_Core_Glow")
    set_input(bsdf, "Base Color", (1.0, 0.78, 0.34, 1.0))
    set_input(bsdf, "Roughness", 0.10)
    set_input(bsdf, "Emission Color", (1.0, 0.62, 0.16, 1.0))
    set_input(bsdf, "Emission Strength", 2.5)
    mats["star_core"] = mat

    # 9. Pleated ivory-linen tree skirt
    mat, nt, bsdf, _ = new_mat("Mat_Ivory_Linen_Skirt")
    set_input(bsdf, "Base Color", (0.72, 0.66, 0.56, 1.0))
    set_input(bsdf, "Roughness", 0.88)
    set_input(bsdf, "Sheen Weight", 0.55)
    set_input(bsdf, "Sheen Roughness", 0.55)
    tc = nt.nodes.new("ShaderNodeTexCoord")
    w1 = nt.nodes.new("ShaderNodeTexWave")
    w1.wave_type = "BANDS"
    w1.bands_direction = "X"
    w1.inputs["Scale"].default_value = 190.0
    w1.inputs["Distortion"].default_value = 1.6
    nt.links.new(tc.outputs["Object"], w1.inputs["Vector"])
    w2 = nt.nodes.new("ShaderNodeTexWave")
    w2.wave_type = "BANDS"
    w2.bands_direction = "Y"
    w2.inputs["Scale"].default_value = 190.0
    w2.inputs["Distortion"].default_value = 1.6
    nt.links.new(tc.outputs["Object"], w2.inputs["Vector"])
    mx = nt.nodes.new("ShaderNodeMath")
    mx.operation = "ADD"
    nt.links.new(w1.outputs["Fac"], mx.inputs[0])
    nt.links.new(w2.outputs["Fac"], mx.inputs[1])
    bmp = nt.nodes.new("ShaderNodeBump")
    bmp.inputs["Strength"].default_value = 0.14
    bmp.inputs["Distance"].default_value = 0.002
    nt.links.new(mx.outputs["Value"], bmp.inputs["Height"])
    nt.links.new(bmp.outputs["Normal"], bsdf.inputs["Normal"])
    mats["linen_skirt"] = mat

    # 10. Woven seagrass tree collar
    mat, nt, bsdf, _ = new_mat("Mat_Woven_Seagrass")
    tc = nt.nodes.new("ShaderNodeTexCoord")
    w = nt.nodes.new("ShaderNodeTexWave")
    w.wave_type = "BANDS"
    w.bands_direction = "DIAGONAL"
    w.inputs["Scale"].default_value = 85.0
    w.inputs["Distortion"].default_value = 4.2
    w.inputs["Detail"].default_value = 6.0
    nt.links.new(tc.outputs["Object"], w.inputs["Vector"])
    ramp = nt.nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.elements[0].color = (0.14, 0.085, 0.038, 1.0)
    ramp.color_ramp.elements[1].color = (0.34, 0.22, 0.105, 1.0)
    nt.links.new(w.outputs["Fac"], ramp.inputs["Fac"])
    nt.links.new(ramp.outputs["Color"], bsdf.inputs["Base Color"])
    set_input(bsdf, "Roughness", 0.80)
    bmp = nt.nodes.new("ShaderNodeBump")
    bmp.inputs["Strength"].default_value = 0.55
    bmp.inputs["Distance"].default_value = 0.004
    nt.links.new(w.outputs["Fac"], bmp.inputs["Height"])
    nt.links.new(bmp.outputs["Normal"], bsdf.inputs["Normal"])
    mats["seagrass"] = mat

    # 11. Dark forest moss inside collar
    mat, nt, bsdf, _ = new_mat("Mat_Forest_Moss")
    tc = nt.nodes.new("ShaderNodeTexCoord")
    ns = nt.nodes.new("ShaderNodeTexNoise")
    ns.inputs["Scale"].default_value = 120.0
    ns.inputs["Detail"].default_value = 10.0
    nt.links.new(tc.outputs["Object"], ns.inputs["Vector"])
    ramp = nt.nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.elements[0].color = (0.025, 0.048, 0.015, 1.0)
    ramp.color_ramp.elements[1].color = (0.075, 0.135, 0.038, 1.0)
    nt.links.new(ns.outputs["Fac"], ramp.inputs["Fac"])
    nt.links.new(ramp.outputs["Color"], bsdf.inputs["Base Color"])
    set_input(bsdf, "Roughness", 0.94)
    set_input(bsdf, "Sheen Weight", 0.65)
    bmp = nt.nodes.new("ShaderNodeBump")
    bmp.inputs["Strength"].default_value = 0.70
    bmp.inputs["Distance"].default_value = 0.005
    nt.links.new(ns.outputs["Fac"], bmp.inputs["Height"])
    nt.links.new(bmp.outputs["Normal"], bsdf.inputs["Normal"])
    mats["moss"] = mat

    # 12. Gift wrapping papers & satin ribbons (tinted sheen so velvet/satin stays rich, never chalky!)
    def make_paper(name, col, rough, met=0.0, sheen=0.0, sheen_tint=(1.0, 1.0, 1.0, 1.0), bump_s=0.10):
        m, n_t, b, _ = new_mat(name)
        set_input(b, "Base Color", col)
        set_input(b, "Roughness", rough)
        set_input(b, "Metallic", met)
        set_input(b, "Sheen Weight", sheen)
        set_input(b, "Sheen Roughness", 0.48)
        set_input(b, "Sheen Tint", sheen_tint)
        tc = n_t.nodes.new("ShaderNodeTexCoord")
        ns = n_t.nodes.new("ShaderNodeTexNoise")
        ns.inputs["Scale"].default_value = 240.0
        ns.inputs["Detail"].default_value = 8.0
        n_t.links.new(tc.outputs["Object"], ns.inputs["Vector"])
        bp = n_t.nodes.new("ShaderNodeBump")
        bp.inputs["Strength"].default_value = bump_s
        bp.inputs["Distance"].default_value = 0.001
        n_t.links.new(ns.outputs["Fac"], bp.inputs["Height"])
        n_t.links.new(bp.outputs["Normal"], b.inputs["Normal"])
        return m

    mats["wrap_forest"] = make_paper("Mat_Wrap_Forest_Green", (0.018, 0.085, 0.042, 1.0), 0.72, bump_s=0.12)
    mats["wrap_burgundy"] = make_paper("Mat_Wrap_Burgundy_Velvet", (0.14, 0.008, 0.020, 1.0), 0.82, sheen=0.38, sheen_tint=(0.48, 0.04, 0.08, 1.0), bump_s=0.14)
    mats["wrap_cream"] = make_paper("Mat_Wrap_Cream_Linen", (0.68, 0.61, 0.49, 1.0), 0.80, sheen=0.18, sheen_tint=(0.82, 0.75, 0.62, 1.0), bump_s=0.16)
    mats["wrap_gold_foil"] = make_paper("Mat_Wrap_Champagne_Foil", (0.72, 0.54, 0.25, 1.0), 0.26, met=0.86, bump_s=0.06)

    mats["satin_gold"] = make_paper("Mat_Satin_Champagne", (0.82, 0.63, 0.28, 1.0), 0.22, met=0.72, sheen=0.28, sheen_tint=(0.95, 0.78, 0.40, 1.0), bump_s=0.04)
    mats["satin_crimson"] = make_paper("Mat_Satin_Crimson", (0.22, 0.008, 0.020, 1.0), 0.26, met=0.18, sheen=0.35, sheen_tint=(0.68, 0.06, 0.10, 1.0), bump_s=0.04)
    mats["satin_emerald"] = make_paper("Mat_Satin_Emerald", (0.014, 0.13, 0.064, 1.0), 0.26, met=0.24, sheen=0.30, sheen_tint=(0.12, 0.46, 0.24, 1.0), bump_s=0.04)
    mats["satin_ivory"] = make_paper("Mat_Satin_Ivory", (0.78, 0.72, 0.60, 1.0), 0.28, met=0.10, sheen=0.28, sheen_tint=(0.90, 0.84, 0.72, 1.0), bump_s=0.04)

    return mats


# ---------------------------------------------------------------------------
# Part 4: True Botanical Branching Skeleton
# ---------------------------------------------------------------------------

@dataclass
class BranchSample:
    pos: Vector
    tangent: Vector
    s: float
    is_primary: bool
    is_internodal: bool
    bough_t: float
    branch_len: float


@dataclass
class BranchCurve:
    pts: list[Vector]
    radii: list[float]
    is_primary: bool
    is_internodal: bool
    bough_t: float
    length: float
    az: float


def sample_curve(pts: list[Vector], s: float) -> tuple[Vector, Vector]:
    n = len(pts) - 1
    fs = clamp(s, 0.0, 1.0) * n
    i = min(int(fs), n - 1)
    lt = fs - i
    p = pts[i].lerp(pts[i + 1], lt)
    if i == 0:
        t = pts[1] - pts[0]
    elif i == n - 1:
        t = pts[-1] - pts[-2]
    else:
        t = (pts[i + 1] - pts[i]).lerp(pts[i + 2] - pts[i + 1], lt) if i + 2 <= n else (pts[i + 1] - pts[i])
    return p, t.normalized()


def trunk_center(z: float) -> Vector:
    return Vector((
        0.010 * math.sin(z * 2.9 + 0.3),
        0.008 * math.cos(z * 2.3 - 0.5),
        z,
    ))


def build_skeleton(
    cols: dict[str, bpy.types.Collection],
    mats: dict[str, bpy.types.Material],
    rng: random.Random,
) -> tuple[list[BranchCurve], list[BranchCurve], list[BranchSample]]:
    col = cols["Trunk_Branches"]

    # 1. Gnarled tapered wooden trunk (Z = 0.00 .. 1.88 m)
    bm_trunk = bmesh.new()
    uv_t = bm_trunk.loops.layers.uv.new("UVMap")
    z_steps = 34
    sides = 14
    rings = []
    for i in range(z_steps + 1):
        u = i / z_steps
        z = u * 1.88
        c = trunk_center(z)
        # Base flare tapering gracefully to slender leader
        r_base = 0.046 * (1.0 - 0.85 * (u ** 0.92))
        if z < 0.28:
            r_base += 0.012 * ((0.28 - z) / 0.28) ** 1.7
        ring = []
        for s in range(sides):
            ang = 2.0 * math.pi * s / sides
            flute = 1.0
            if z < 0.45:
                flute += 0.08 * math.sin(ang * 5.0 + z * 9.0) * (1.0 - z / 0.45)
            flute += 0.03 * math.sin(ang * 3.0 - z * 14.0)
            r = r_base * flute
            ring.append(bm_trunk.verts.new(c + Vector((math.cos(ang) * r, math.sin(ang) * r, 0.0))))
        rings.append((ring, z))
    for i in range(len(rings) - 1):
        r0, z0 = rings[i]
        r1, z1 = rings[i + 1]
        for s in range(sides):
            sn = (s + 1) % sides
            f = bm_trunk.faces.new((r0[s], r0[sn], r1[sn], r1[s]))
            f.loops[0][uv_t].uv = (s / sides, z0 * 2.2)
            f.loops[1][uv_t].uv = ((s + 1) / sides, z0 * 2.2)
            f.loops[2][uv_t].uv = ((s + 1) / sides, z1 * 2.2)
            f.loops[3][uv_t].uv = (s / sides, z1 * 2.2)
    bm_trunk.faces.new(rings[-1][0])
    bm_trunk.faces.new(list(reversed(rings[0][0])))
    bm_to_object(bm_trunk, "Tree_Trunk", col, mats["bark"], smooth=True)

    # 2. Primary woody boughs: 12 major whorls + subtle internodal filler branches (~104 total)
    whorl_zs = [0.31, 0.43, 0.56, 0.70, 0.84, 0.99, 1.13, 1.27, 1.40, 1.52, 1.64, 1.75]
    whorl_counts = [9, 9, 8, 8, 8, 7, 7, 6, 6, 5, 5, 4]  # 82 whorl boughs

    primary_curves: list[BranchCurve] = []
    az_accum = HERO_AZIMUTH + 0.18

    def make_primary(z0: float, az: float, is_internodal: bool) -> BranchCurve:
        t = clamp((z0 - 0.28) / (1.84 - 0.28), 0.0, 1.0)
        asym = 1.0 + 0.055 * math.sin(2.0 * az + 0.65) + 0.03 * math.cos(3.0 * az - 1.2)
        base_len = tree_radius_profile(z0) * asym
        if is_internodal:
            blen = base_len * rng.uniform(0.58, 0.78)
        else:
            blen = base_len * rng.uniform(0.86, 1.14)
        # Keep slight room above gifts on very bottom whorl, still full & lush
        origin = trunk_center(z0)
        rad_dir = Vector((math.cos(az), math.sin(az), 0.0))
        side_dir = Vector((-math.sin(az), math.cos(az), 0.0))

        # Graceful gravity droop in mid-bough + proud upturned Nordmann tip!
        if t < 0.35:
            droop = -lerp(0.115, 0.075, t / 0.35) * (blen / 0.62)
            tip_rise = lerp(-0.015, 0.045, t / 0.35)
        elif t < 0.72:
            u = (t - 0.35) / 0.37
            droop = -lerp(0.075, 0.025, u) * (blen / 0.48)
            tip_rise = lerp(0.045, 0.11, u)
        else:
            u = (t - 0.72) / 0.28
            droop = -lerp(0.025, 0.005, u)
            tip_rise = lerp(0.11, 0.135, u) * (blen / 0.20)
        droop *= rng.uniform(0.80, 1.22)
        tip_rise += rng.uniform(-0.022, 0.024)
        lat_sway = rng.uniform(-0.055, 0.055) * blen

        segs = 10 if blen > 0.32 else 7
        pts = []
        rads = []
        r0 = lerp(0.0155, 0.0042, t ** 0.85) * (0.72 if is_internodal else 1.0)
        r1 = 0.0018
        for k in range(segs + 1):
            s = k / segs
            # S-curve: sweeps outward, sags cleanly in middle, curves proudly upward at tip
            z_off = droop * math.sin(s * math.pi) * (1.0 - 0.25 * s) + tip_rise * (s ** 1.85)
            # Subtle initial slope on upper whorls
            z_off += lerp(-0.02, 0.055, t) * s
            # Slight horizontal sweep foreshortening as tip curves up
            horiz = blen * (s - 0.04 * (s ** 3))
            p = origin + rad_dir * horiz + side_dir * (lat_sway * math.sin(s * math.pi * 1.15)) + Vector((0, 0, z_off))
            if p.z < 0.25:
                p.z = 0.25 + 0.025 * s
            pts.append(p)
            rads.append(lerp(r0, r1, s ** 0.82))
        return BranchCurve(pts, rads, True, is_internodal, t, blen, az)

    for wi, (wz, cnt) in enumerate(zip(whorl_zs, whorl_counts)):
        for bi in range(cnt):
            az = az_accum + (2.0 * math.pi * bi) / cnt + rng.uniform(-0.19, 0.19)
            z0 = wz + rng.uniform(-0.018, 0.018)
            primary_curves.append(make_primary(z0, az, is_internodal=False))
        az_accum += GOLDEN_ANGLE

        # Internodal filler branches between major whorls (keeps airy tiering without bare rings)
        if wi < len(whorl_zs) - 1 and wi <= 8:
            nz = whorl_zs[wi + 1]
            icnt = 2 if wi < 6 else 1
            for ii in range(icnt):
                az = az_accum + (2.0 * math.pi * ii) / icnt + rng.uniform(-0.35, 0.35)
                z0 = lerp(wz, nz, rng.uniform(0.38, 0.62))
                primary_curves.append(make_primary(z0, az, is_internodal=True))
            az_accum += GOLDEN_ANGLE * 0.5

    # Small upper crown leader tier at Z = 1.81..1.83
    for bi in range(4):
        az = az_accum + (2.0 * math.pi * bi) / 4 + rng.uniform(-0.2, 0.2)
        primary_curves.append(make_primary(1.815 + rng.uniform(-0.008, 0.012), az, is_internodal=True))

    bm_prim = bmesh.new()
    uv_p = bm_prim.loops.layers.uv.new("UVMap")
    for bc in primary_curves:
        add_tube(bm_prim, uv_p, bc.pts, bc.radii, sides=7 if bc.length > 0.30 else 5, v_scale=6.0)
    bm_to_object(bm_prim, "Primary_Branches", col, mats["bark"], smooth=True)

    # 3. Secondary lateral twigs (~320-370)
    secondary_curves: list[BranchCurve] = []
    for bc in primary_curves:
        if bc.length < 0.16:
            continue
        if bc.length >= 0.48:
            stations = [0.28, 0.54, 0.78]
        elif bc.length >= 0.28:
            stations = [0.34, 0.66]
        else:
            stations = [0.52]
        if bc.is_internodal and len(stations) > 1:
            stations = [stations[-1]]

        for st in stations:
            for side in (-1, 1):
                if bc.is_internodal and rng.random() < 0.28:
                    continue
                s0 = clamp(st + rng.uniform(-0.05, 0.05), 0.18, 0.84)
                p0, tang = sample_curve(bc.pts, s0)
                right, fwd, up = orthonormal_frame(tang)
                yaw = side * math.radians(rng.uniform(33.0, 51.0))
                pitch = math.radians(rng.uniform(-8.0, 14.0) + 12.0 * bc.bough_t)
                dir_v = (fwd * math.cos(yaw) + right * math.sin(yaw) + up * math.sin(pitch)).normalized()
                tlen = bc.length * lerp(0.46, 0.24, s0) * rng.uniform(0.84, 1.18)
                tlen = clamp(tlen, 0.065, 0.29)
                droop = -0.024 * (1.0 - bc.bough_t) * (tlen / 0.20)
                rise = 0.026 * (tlen / 0.20)
                segs = 5
                pts = []
                rads = []
                r0 = 0.0046 * (tlen / 0.22)
                for k in range(segs + 1):
                    u = k / segs
                    p = p0 + dir_v * (tlen * u) + Vector((0, 0, droop * math.sin(u * math.pi) + rise * u * u))
                    if p.z < 0.24:
                        p.z = 0.24 + 0.02 * u
                    pts.append(p)
                    rads.append(lerp(r0, 0.0012, u))
                secondary_curves.append(
                    BranchCurve(pts, rads, False, bc.is_internodal, bc.bough_t, tlen, bc.az + yaw)
                )

    bm_sec = bmesh.new()
    uv_s = bm_sec.loops.layers.uv.new("UVMap")
    for sc in secondary_curves:
        add_tube(bm_sec, uv_s, sc.pts, sc.radii, sides=4, v_scale=8.0)
    bm_to_object(bm_sec, "Secondary_Twigs", col, mats["bark"], smooth=True)

    # Collect sample anchor points for ornaments, pinecones, and snow
    samples: list[BranchSample] = []
    for bc in primary_curves + secondary_curves:
        steps = 8 if bc.is_primary else 5
        for k in range(1, steps + 1):
            s = k / steps
            p, tg = sample_curve(bc.pts, s)
            samples.append(BranchSample(p, tg, s, bc.is_primary, bc.is_internodal, bc.bough_t, bc.length))

    print(f"  [skel] primaries={len(primary_curves)}, secondaries={len(secondary_curves)}")
    return primary_curves, secondary_curves, samples


# ---------------------------------------------------------------------------
# Part 5: 3D Curved V-Folded Botanical Sprig Frond Cards (~4,000-4,600)
# ---------------------------------------------------------------------------

def append_sprig_card(
    bm: bmesh.types.BMesh,
    uv_layer,
    col_layer,
    origin: Vector,
    forward: Vector,
    up_hint: Vector,
    length: float,
    width: float,
    v_fold: float,
    arch: float,
    tip_lift: float,
    twist: float,
    roll: float,
    tint_rgb: tuple[float, float, float],
    ao_base: float,
    ao_tip: float,
    flip_u: bool = False,
) -> None:
    """Append a 3x4 curved, V-folded 3D sprig frond card (6 quads = 12 tris)."""
    right0, fwd, up0 = orthonormal_frame(forward, up_hint)
    cr, sr = math.cos(roll), math.sin(roll)
    right = right0 * cr + up0 * sr
    up = -right0 * sr + up0 * cr

    # Recess stem slightly into the twig so it never floats
    base = origin - fwd * (length * 0.08)

    cols_u = (0.0, 0.5, 1.0)
    rows_v = (0.0, 0.34, 0.68, 1.0)
    grid = []
    for v in rows_v:
        tw = twist * v
        ct, st = math.cos(tw), math.sin(tw)
        r_loc = right * ct + up * st
        u_loc = -right * st + up * ct
        y_pos = v * length
        z_curve = length * (arch * v * (1.0 - v) + tip_lift * v * v)
        row_verts = []
        for u in cols_u:
            x_norm = (u - 0.5) * 2.0  # -1..1
            x_pos = x_norm * (width * 0.5)
            # Cupped V-fold (strongest in middle-outer part of spray)
            z_cup = abs(x_norm) * width * 0.5 * v_fold * (0.35 + 0.65 * v)
            p = base + fwd * y_pos + r_loc * x_pos + u_loc * (z_curve + z_cup)
            row_verts.append(bm.verts.new(p))
        grid.append(row_verts)

    for j in range(len(rows_v) - 1):
        v0, v1 = rows_v[j], rows_v[j + 1]
        a0 = lerp(ao_base, ao_tip, v0)
        a1 = lerp(ao_base, ao_tip, v1)
        c0 = (tint_rgb[0] * a0, tint_rgb[1] * a0, tint_rgb[2] * a0, 1.0)
        c1 = (tint_rgb[0] * a1, tint_rgb[1] * a1, tint_rgb[2] * a1, 1.0)
        for i in range(len(cols_u) - 1):
            u0, u1 = cols_u[i], cols_u[i + 1]
            tu0 = (1.0 - u0) if flip_u else u0
            tu1 = (1.0 - u1) if flip_u else u1
            f = bm.faces.new((grid[j][i], grid[j][i + 1], grid[j + 1][i + 1], grid[j + 1][i]))
            f.loops[0][uv_layer].uv = (tu0, v0)
            f.loops[1][uv_layer].uv = (tu1, v0)
            f.loops[2][uv_layer].uv = (tu1, v1)
            f.loops[3][uv_layer].uv = (tu0, v1)
            f.loops[0][col_layer] = c0
            f.loops[1][col_layer] = c0
            f.loops[2][col_layer] = c1
            f.loops[3][col_layer] = c1


def apply_blended_foliage_normals(obj: bpy.types.Object, radial_weight: float = 0.42) -> None:
    """Blend V-folded card normals slightly toward outward-upward tree envelope for silky volumetric shading."""
    mesh = obj.data
    mesh.calc_normals_split() if hasattr(mesh, "calc_normals_split") else None
    verts = mesh.vertices
    nloops = len(mesh.loops)
    if nloops == 0:
        return
    norms = []
    for lp in mesh.loops:
        v = verts[lp.vertex_index]
        co = v.co
        # Smooth upward-outward vector relative to trunk
        tc = trunk_center(co.z)
        out = Vector((co.x - tc.x, co.y - tc.y, 0.0))
        r = out.length
        if r > 1e-4:
            out = (out / r) * 0.85 + Vector((0, 0, 0.52))
        else:
            out = Vector((0, 0, 1))
        out.normalize()
        vn = v.normal
        if vn.length < 1e-5:
            vn = out
        blended = vn.lerp(out, radial_weight).normalized()
        norms.append(blended)
    try:
        mesh.normals_split_custom_set(norms)
    except Exception:
        pass


def build_foliage(
    cols: dict[str, bpy.types.Collection],
    mats: dict[str, bpy.types.Material],
    primary_curves: list[BranchCurve],
    secondary_curves: list[BranchCurve],
    rng: random.Random,
) -> tuple[int, list[bpy.types.Object]]:
    bms = {k: bmesh.new() for k in ("deep", "fresh", "frost")}
    uvs = {k: bm.loops.layers.uv.new("UVMap") for k, bm in bms.items()}
    clrs = {k: bm.loops.layers.color.new("Col") for k, bm in bms.items()}
    counts = {"deep": 0, "fresh": 0, "frost": 0}

    def pick_bucket(pos: Vector, up_z: float, force_deep: bool = False) -> str:
        if force_deep:
            return "deep"
        tc = trunk_center(pos.z)
        r = math.hypot(pos.x - tc.x, pos.y - tc.y)
        r_env = max(0.06, tree_radius_profile(pos.z))
        rf = r / r_env
        if rf < 0.54 or up_z < -0.18:
            return "deep"
        # Soft wind-drifted frosting on upward-facing outer needles
        if up_z > 0.22 and pos.z > 0.40:
            ang = math.atan2(pos.y, pos.x)
            drift = 0.5 + 0.5 * math.sin(ang * 2.5 + pos.z * 4.8 + 0.9)
            prob = lerp(0.24, 0.52, clamp((pos.z - 0.4) / 1.40, 0.0, 1.0)) * (0.65 + 0.65 * drift)
            if rf > 0.66 and rng.random() < prob:
                return "frost"
        return "fresh" if rng.random() < 0.76 else "deep"

    def spawn_sprig(
        pos: Vector,
        fwd: Vector,
        length: float,
        width: float,
        roll: float,
        arch: float,
        tip_lift: float,
        force_deep: bool = False,
        up_bias: float = 1.0,
    ) -> None:
        right0, f_n, up0 = orthonormal_frame(fwd)
        cr, sr = math.cos(roll), math.sin(roll)
        up_vec = -right0 * sr + up0 * cr
        bucket = pick_bucket(pos, up_vec.z * up_bias, force_deep=force_deep)
        tc = trunk_center(pos.z)
        r = math.hypot(pos.x - tc.x, pos.y - tc.y)
        rf = clamp(r / max(0.06, tree_radius_profile(pos.z)), 0.0, 1.15)
        ao = lerp(0.46, 1.04, rf ** 0.70)
        ao_base = clamp(ao * 0.78, 0.30, 1.05)
        ao_tip = clamp(ao * 1.08, 0.45, 1.18)
        tint = (
            rng.uniform(0.92, 1.08),
            rng.uniform(0.94, 1.07),
            rng.uniform(0.90, 1.06),
        )
        v_fold = rng.uniform(0.22, 0.42)
        twist = math.radians(rng.uniform(-16.0, 16.0))
        append_sprig_card(
            bms[bucket], uvs[bucket], clrs[bucket],
            pos, f_n, Vector((0, 0, 1)),
            length, width, v_fold, arch, tip_lift, twist, roll,
            tint, ao_base, ao_tip, flip_u=(rng.random() < 0.5),
        )
        counts[bucket] += 1

    # 1. Along primary boughs (dense dark core + feathery outer sprays + proud 3-sprig terminal fans)
    for bc in primary_curves:
        size_scale = lerp(1.08, 0.56, bc.bough_t ** 1.15)
        n_st = max(4, int(bc.length / 0.088))
        for k in range(1, n_st + 1):
            s = k / n_st
            p, tg = sample_curve(bc.pts, s)
            right, fwd, up = orthonormal_frame(tg)
            is_inner = s < 0.46
            L_base = rng.uniform(0.20, 0.25) * size_scale if is_inner else rng.uniform(0.175, 0.225) * size_scale
            W_base = L_base * rng.uniform(0.76, 0.90)

            # Left & right horizontal fanned sprigs
            for side in (-1, 1):
                yaw = side * math.radians(rng.uniform(28.0, 56.0))
                pitch = math.radians(rng.uniform(-6.0, 18.0))
                d = (fwd * math.cos(yaw) + right * math.sin(yaw) + up * math.sin(pitch)).normalized()
                roll = side * math.radians(rng.uniform(16.0, 42.0))
                spawn_sprig(
                    p, d, L_base * rng.uniform(0.88, 1.12), W_base,
                    roll, rng.uniform(0.06, 0.14), rng.uniform(0.05, 0.14),
                    force_deep=is_inner,
                )

            # Upper crest tilted sprig for vertical bristly loft
            if k % 2 == 1 or s > 0.78:
                yaw = math.radians(rng.uniform(-24.0, 24.0))
                pitch = math.radians(rng.uniform(20.0, 40.0))
                d = (fwd * math.cos(yaw) + right * math.sin(yaw) + up * math.sin(pitch)).normalized()
                roll = math.radians(rng.uniform(-38.0, 38.0))
                spawn_sprig(
                    p + up * 0.005, d, L_base * 0.84, W_base * 0.84,
                    roll, rng.uniform(0.04, 0.12), rng.uniform(0.04, 0.12),
                    force_deep=is_inner,
                )

            # Lower underside dark fill sprig (prevents thin hollow underside)
            if is_inner and bc.bough_t < 0.72 and k % 2 == 0:
                yaw = math.radians(rng.uniform(-38.0, 38.0))
                pitch = math.radians(rng.uniform(-30.0, -14.0))
                d = (fwd * math.cos(yaw) + right * math.sin(yaw) + up * math.sin(pitch)).normalized()
                roll = math.pi + math.radians(rng.uniform(-34.0, 34.0))
                spawn_sprig(
                    p - up * 0.005, d, L_base * 0.82, W_base * 0.84,
                    roll, -0.05, -0.03,
                    force_deep=True, up_bias=-1.0,
                )

        # Proud 3-sprig terminal fan at bough tip
        pt, tg = bc.pts[-1], (bc.pts[-1] - bc.pts[-2]).normalized()
        right, fwd, up = orthonormal_frame(tg)
        Lt = rng.uniform(0.16, 0.20) * size_scale
        Wt = Lt * 0.82
        for yaw_d, pitch_d, roll_d in ((0.0, 14.0, 0.0), (-34.0, 8.0, -26.0), (34.0, 8.0, 26.0)):
            yw, pi = math.radians(yaw_d), math.radians(pitch_d)
            d = (fwd * math.cos(yw) + right * math.sin(yw) + up * math.sin(pi)).normalized()
            spawn_sprig(pt, d, Lt, Wt, math.radians(roll_d), 0.10, 0.14)

    # 2. Along secondary lateral twigs
    for sc in secondary_curves:
        size_scale = lerp(0.96, 0.54, sc.bough_t ** 1.15)
        n_st = max(2, int(sc.length / 0.118))
        for k in range(1, n_st + 1):
            s = k / n_st
            p, tg = sample_curve(sc.pts, s)
            right, fwd, up = orthonormal_frame(tg)
            L_base = rng.uniform(0.15, 0.195) * size_scale
            W_base = L_base * rng.uniform(0.76, 0.88)
            for side in (-1, 1):
                yaw = side * math.radians(rng.uniform(28.0, 52.0))
                pitch = math.radians(rng.uniform(-4.0, 18.0))
                d = (fwd * math.cos(yaw) + right * math.sin(yaw) + up * math.sin(pitch)).normalized()
                roll = side * math.radians(rng.uniform(18.0, 44.0))
                spawn_sprig(p, d, L_base, W_base, roll, 0.08, 0.10)
            if k == n_st and rng.random() < 0.72:
                pitch = math.radians(rng.uniform(18.0, 34.0))
                d = (fwd + right * rng.uniform(-0.22, 0.22) + up * math.sin(pitch)).normalized()
                spawn_sprig(p, d, L_base * 0.82, W_base * 0.82, math.radians(rng.uniform(-30, 30)), 0.06, 0.10)

        # Terminal 2-3 sprig fan
        pt, tg = sc.pts[-1], (sc.pts[-1] - sc.pts[-2]).normalized()
        right, fwd, up = orthonormal_frame(tg)
        Lt = rng.uniform(0.14, 0.175) * size_scale
        fan = ((0.0, 12.0), (-28.0, 6.0), (28.0, 6.0)) if sc.length > 0.16 else ((-18.0, 10.0), (18.0, 10.0))
        for yaw_d, pitch_d in fan:
            yw, pi = math.radians(yaw_d), math.radians(pitch_d)
            d = (fwd * math.cos(yw) + right * math.sin(yw) + up * math.sin(pi)).normalized()
            spawn_sprig(pt, d, Lt, Lt * 0.80, math.radians(yaw_d * 0.7), 0.08, 0.12)

    # 3. Inner trunk heart filler sprigs (eliminates bare central corridor while keeping depth pockets)
    az = 0.0
    for i in range(72):
        u = i / 71.0
        z = lerp(0.36, 1.72, u)
        r_off = lerp(0.05, 0.16, rng.random()) * lerp(1.0, 0.26, u)
        tc = trunk_center(z)
        pos = tc + Vector((math.cos(az) * r_off, math.sin(az) * r_off, 0.0))
        d = Vector((math.cos(az), math.sin(az), rng.uniform(-0.18, 0.42))).normalized()
        L = lerp(0.22, 0.10, u) * rng.uniform(0.85, 1.15)
        spawn_sprig(pos, d, L, L * 0.90, math.radians(rng.uniform(-55, 55)), 0.08, 0.04, force_deep=True)
        az += GOLDEN_ANGLE

    # 4. Crisp tapered crown leader spire (Z = 1.70 .. 1.855 m) — keeps Bethlehem star cleanly proud!
    az = 0.4
    for i in range(42):
        u = i / 41.0
        z = lerp(1.70, 1.855, u)
        r_off = lerp(0.032, 0.005, u)
        tc = trunk_center(z)
        pos = tc + Vector((math.cos(az) * r_off, math.sin(az) * r_off, 0.0))
        out_xy = lerp(0.82, 0.24, u)
        d = Vector((math.cos(az) * out_xy, math.sin(az) * out_xy, 0.95)).normalized()
        L = lerp(0.095, 0.048, u) * rng.uniform(0.9, 1.1)
        spawn_sprig(pos, d, L, L * 0.80, math.radians(rng.uniform(-20, 20)), 0.08, 0.10)
        az += GOLDEN_ANGLE

    objs = []
    col = cols["Foliage_Needles"]
    for var in ("deep", "fresh", "frost"):
        obj = bm_to_object(bms[var], f"Needles_{var.capitalize()}", col, mats[f"sprig_{var}"], smooth=True)
        apply_blended_foliage_normals(obj, radial_weight=0.38)
        objs.append(obj)

    total = sum(counts.values())
    print(f"  [foliage] sprigs total={total} (deep={counts['deep']}, fresh={counts['fresh']}, frost={counts['frost']})")
    return total, objs


# ---------------------------------------------------------------------------
# Part 6: Luxury Decorations (Lights, Ribbons, Baubles, Pinecones, Star)
# ---------------------------------------------------------------------------

def build_fairy_lights(
    cols: dict[str, bpy.types.Collection],
    mats: dict[str, bpy.types.Material],
    rng: random.Random,
) -> tuple[int, list[Vector]]:
    col = cols["Lights"]
    bm_wire = bmesh.new()
    uv_w = bm_wire.loops.layers.uv.new("UVMap")
    bm_sock = bmesh.new()
    uv_k = bm_sock.loops.layers.uv.new("UVMap")
    bm_bulb = bmesh.new()
    col_b = bm_bulb.loops.layers.color.new("Col")

    # Reusable teardrop bulb template (height 0.0115 m, radius 0.0044 m)
    def add_bulb_at(pos: Vector, direction: Vector) -> None:
        d = direction.normalized()
        right, fwd, up = orthonormal_frame(d)
        # Socket cylinder
        sp0 = pos - fwd * 0.002
        sp1 = pos + fwd * 0.0055
        add_tube(bm_sock, uv_k, [sp0, sp1], [0.0028, 0.0031], sides=6, cap_start=True, cap_end=False)
        # Rounded teardrop glass bulb (slightly plumper so warm sparkle reads clearly in full hero)
        prof = [
            (0.0052, 0.0031),
            (0.0080, 0.0050),
            (0.0118, 0.0052),
            (0.0152, 0.0036),
            (0.0174, 0.0012),
        ]
        sides = 7
        rings = []
        for dist, rad in prof:
            c = pos + fwd * dist
            ring = []
            for s in range(sides):
                ang = 2.0 * math.pi * s / sides
                ring.append(bm_bulb.verts.new(c + (right * math.cos(ang) + up * math.sin(ang)) * rad))
            rings.append(ring)
        tip = bm_bulb.verts.new(pos + fwd * 0.0165)

        # Warm 2450K-2850K golden-amber variation
        w = rng.random()
        bc = (1.0, lerp(0.50, 0.68, w), lerp(0.09, 0.22, w), 1.0)
        for i in range(len(rings) - 1):
            r0, r1 = rings[i], rings[i + 1]
            for s in range(sides):
                sn = (s + 1) % sides
                f = bm_bulb.faces.new((r0[s], r0[sn], r1[sn], r1[s]))
                for lp in f.loops:
                    lp[col_b] = bc
        for s in range(sides):
            sn = (s + 1) % sides
            f = bm_bulb.faces.new((rings[-1][s], rings[-1][sn], tip))
            for lp in f.loops:
                lp[col_b] = bc

    bulb_positions: list[Vector] = []

    # 1. Inner heart strand (~130 bulbs) — deep warm golden glow!
    inner_n = 130
    inner_wire = []
    turns_in = 11.5
    for i in range(inner_n):
        u = i / (inner_n - 1)
        z = lerp(0.34, 1.72, u ** 0.90)
        ang = u * turns_in * 2.0 * math.pi + 0.5
        r_env = tree_radius_profile(z)
        r = r_env * (0.46 + 0.14 * math.sin(ang * 3.1 + z * 8.0))
        sag = -0.028 * abs(math.sin(ang * 4.7 + 0.2))
        tc = trunk_center(z)
        p = tc + Vector((math.cos(ang) * r, math.sin(ang) * r, sag))
        inner_wire.append(p)
        d = Vector((math.cos(ang) + rng.uniform(-0.5, 0.5), math.sin(ang) + rng.uniform(-0.5, 0.5), rng.uniform(-0.5, 0.8)))
        add_bulb_at(p, d)
        bulb_positions.append(p)
    add_tube(bm_wire, uv_w, inner_wire, [0.00062] * len(inner_wire), sides=4)

    # 2. Outer hand-draped strand (~230 bulbs) — organic irregular zig-zag weaving along boughs!
    outer_n = 230
    outer_wire = []
    turns_out = 16.0
    for i in range(outer_n):
        u = i / (outer_n - 1)
        z = lerp(0.30, 1.82, u ** 0.86)
        ang = u * turns_out * 2.0 * math.pi - 1.1
        r_env = tree_radius_profile(z)
        # Organic in-and-out tucking & gentle natural droop (never a stiff horizontal clothesline!)
        in_out = 0.89 + 0.14 * math.sin(ang * 3.7 + z * 7.5) + 0.06 * math.cos(ang * 6.3 - z * 4.2)
        r = r_env * in_out
        z_wave = 0.032 * math.sin(ang * 5.2 + z * 9.0) * (1.0 - 0.55 * u)
        sag = -0.026 * abs(math.sin(ang * 4.1 + 0.3)) * (1.0 - 0.55 * u)
        tc = trunk_center(z)
        p = tc + Vector((math.cos(ang) * r, math.sin(ang) * r, z_wave + sag))
        if p.z < 0.25:
            p.z = 0.25
        outer_wire.append(p)
        d = Vector((math.cos(ang) + rng.uniform(-0.45, 0.45), math.sin(ang) + rng.uniform(-0.45, 0.45), rng.uniform(-0.35, 0.85)))
        add_bulb_at(p, d)
        bulb_positions.append(p)
    add_tube(bm_wire, uv_w, outer_wire, [0.00062] * len(outer_wire), sides=4)

    bm_to_object(bm_wire, "Fairy_Light_Wires", col, mats["light_wire"], smooth=True)
    bm_to_object(bm_sock, "Fairy_Light_Sockets", col, mats["light_wire"], smooth=True)
    bm_to_object(bm_bulb, "Fairy_Light_Bulbs", col, mats["fairy_bulb"], smooth=True)
    print(f"  [lights] bulbs={len(bulb_positions)}")
    return len(bulb_positions), bulb_positions


def build_velvet_ribbons(
    cols: dict[str, bpy.types.Collection],
    mats: dict[str, bpy.types.Material],
    rng: random.Random,
) -> list[Vector]:
    """Build 4 organic florist tuck-and-billow wired gold-edged crimson velvet ribbon cascades."""
    col = cols["Ribbons_Pinecones"]
    bm = bmesh.new()
    uv_l = bm.loops.layers.uv.new("UVMap")
    ribbon_pts_all: list[Vector] = []

    # 4 cascades drifting in the same graceful diagonal florist sweep (never colliding in a symmetric V!)
    start_azs = [
        HERO_AZIMUTH - math.radians(52.0),
        HERO_AZIMUTH + math.radians(38.0),
        HERO_AZIMUTH + math.radians(128.0),
        HERO_AZIMUTH - math.radians(142.0),
    ]
    for ci, az0 in enumerate(start_azs):
        steps = 160
        billows = 4.3 + rng.uniform(-0.20, 0.25)
        drift_dir = 1.0
        spine = []
        widths = []
        twists = []
        phase = ci * 1.48 + rng.uniform(0.0, 0.45)
        for k in range(steps + 1):
            u = k / steps
            z = lerp(1.72, 0.35, u ** 0.96)
            # Gentle graceful S-sweep downward across the face of the tree
            az = az0 + drift_dir * (0.66 * u + 0.18 * math.sin(u * math.pi * 2.0 + phase))
            # Rhythmic smooth tuck (deep in boughs) -> billow (puffing gently outward)
            wave = 0.5 + 0.5 * math.sin(u * billows * 2.0 * math.pi + phase)
            r_env = tree_radius_profile(z)
            r = r_env * lerp(0.76, 1.03, wave)
            z_puff = 0.016 * math.sin(u * billows * 2.0 * math.pi + phase - 0.6)
            tc = trunk_center(z)
            p = tc + Vector((math.cos(az) * r, math.sin(az) * r, z_puff))
            spine.append(p)
            ribbon_pts_all.append(p)
            # Pinch subtly at tucks, flare lushly across billows
            widths.append(lerp(0.032, 0.056, wave) * lerp(0.78, 1.04, u))
            twists.append(math.radians(16.0 * math.cos(u * billows * 2.0 * math.pi + phase)))

        # Cross-section with 7 points across width (cambered + slight raised gold wired hems)
        us = (0.0, 0.07, 0.16, 0.50, 0.84, 0.93, 1.0)
        camber = (-0.002, 0.0012, 0.0026, 0.0048, 0.0026, 0.0012, -0.002)
        rings = []
        cum_v = 0.0
        prev_up = Vector((math.cos(az0), math.sin(az0), 0.15)).normalized()
        for k, p in enumerate(spine):
            if k == 0:
                tg = spine[1] - spine[0]
            elif k == len(spine) - 1:
                tg = spine[-1] - spine[-2]
            else:
                tg = spine[k + 1] - spine[k - 1]
            # Smooth parallel transport blended gently toward outward normal (zero ribbon kinks!)
            out_h = Vector((p.x, p.y, 0.18)).normalized()
            up_hint = prev_up.lerp(out_h, 0.22).normalized()
            right, fwd, up = orthonormal_frame(tg, up_hint)
            prev_up = up
            ct, st = math.cos(twists[k]), math.sin(twists[k])
            r_vec = right * ct + up * st
            u_vec = -right * st + up * ct
            w = widths[k]
            row = []
            for ui, u_val in enumerate(us):
                off_x = (u_val - 0.5) * w
                off_z = camber[ui] * (w / 0.052)
                row.append(bm.verts.new(p + r_vec * off_x + u_vec * off_z))
            rings.append((row, cum_v))
            if k < len(spine) - 1:
                cum_v += (spine[k + 1] - spine[k]).length * 4.0

        for k in range(len(rings) - 1):
            r0, v0 = rings[k]
            r1, v1 = rings[k + 1]
            for i in range(len(us) - 1):
                f = bm.faces.new((r0[i], r0[i + 1], r1[i + 1], r1[i]))
                f.loops[0][uv_l].uv = (us[i], v0)
                f.loops[1][uv_l].uv = (us[i + 1], v0)
                f.loops[2][uv_l].uv = (us[i + 1], v1)
                f.loops[3][uv_l].uv = (us[i], v1)

    bm_to_object(bm, "Velvet_Ribbon_Garlands", col, mats["velvet_ribbon"], smooth=True)
    return ribbon_pts_all


def append_bauble_glass(
    bm: bmesh.types.BMesh,
    center: Vector,
    radius: float,
    style: str,
) -> None:
    """Append a classic sphere, fluted vintage onion, or elongated teardrop finial."""
    u_seg = 24 if style == "fluted" else 18
    v_seg = 14
    rings = []
    for j in range(1, v_seg):
        t = j / v_seg  # 0=bottom, 1=top
        phi = (t - 0.5) * math.pi
        if style == "sphere":
            r_lat = math.cos(phi) * radius
            z = math.sin(phi) * radius
        elif style == "fluted":
            r_lat = math.cos(phi) * radius * 1.05
            z = math.sin(phi) * radius * 0.90
        else:  # teardrop finial
            if t < 0.45:
                u = t / 0.45
                r_lat = (u ** 1.15) * radius * 0.82
                z = lerp(-radius * 1.48, -radius * 0.12, u)
            else:
                u = (t - 0.45) / 0.55
                ang = u * math.pi * 0.5
                r_lat = math.cos(ang) * radius * 0.86
                z = -radius * 0.12 + math.sin(ang) * radius * 1.10
        ring = []
        for i in range(u_seg):
            th = (2.0 * math.pi * i) / u_seg
            rmod = 1.0
            if style == "fluted":
                rmod = 1.0 + 0.085 * math.cos(th * 12.0) * math.sin(t * math.pi)
            ring.append(bm.verts.new(center + Vector((math.cos(th) * r_lat * rmod, math.sin(th) * r_lat * rmod, z))))
        rings.append(ring)

    z_bot = -radius * (1.48 if style == "finial" else (0.90 if style == "fluted" else 1.0))
    z_top = radius * (0.98 if style == "finial" else (0.90 if style == "fluted" else 1.0))
    v_bot = bm.verts.new(center + Vector((0, 0, z_bot)))
    v_top = bm.verts.new(center + Vector((0, 0, z_top)))

    for i in range(u_seg):
        inext = (i + 1) % u_seg
        bm.faces.new((v_bot, rings[0][inext], rings[0][i]))
        bm.faces.new((rings[-1][i], rings[-1][inext], v_top))
    for j in range(len(rings) - 1):
        r0, r1 = rings[j], rings[j + 1]
        for i in range(u_seg):
            inext = (i + 1) % u_seg
            bm.faces.new((r0[i], r0[inext], r1[inext], r1[i]))


def append_bauble_cap_and_hook(
    bm: bmesh.types.BMesh,
    uv_l,
    top_pos: Vector,
    branch_pos: Vector,
    radius: float,
    yaw: float,
) -> None:
    """Append scalloped metallic brass crown cap + eyelet + thin wire hook up to branch_pos."""
    cr = clamp(radius * 0.24, 0.0052, 0.0095)
    ch = cr * 1.15
    sides = 16
    rings = []
    # 3 vertical rings for scalloped skirt + cylindrical neck + flat shoulder
    for ri, (z_off, r_mul, sc_amp) in enumerate((
        (-ch * 0.35, 1.06, 0.14),
        (ch * 0.30, 0.96, 0.08),
        (ch * 0.85, 0.68, 0.0),
    )):
        ring = []
        for i in range(sides):
            th = 2.0 * math.pi * i / sides + yaw
            scallop = 1.0 + sc_amp * math.cos(i * math.pi)  # 8 crisp crown lobes
            z_sc = -ch * 0.12 * math.cos(i * math.pi) if ri == 0 else 0.0
            r = cr * r_mul * scallop
            ring.append(bm.verts.new(top_pos + Vector((math.cos(th) * r, math.sin(th) * r, z_off + z_sc))))
        rings.append(ring)
    for j in range(2):
        r0, r1 = rings[j], rings[j + 1]
        for i in range(sides):
            inext = (i + 1) % sides
            bm.faces.new((r0[i], r0[inext], r1[inext], r1[i]))
    bm.faces.new(rings[-1])

    # Small brass wire eyelet ring on top of cap
    eye_c = top_pos + Vector((0, 0, ch * 0.95 + cr * 0.38))
    eye_r = cr * 0.38
    tx = Vector((math.cos(yaw), math.sin(yaw), 0.0))
    eye_pts = []
    for i in range(11):
        a = 2.0 * math.pi * i / 10
        eye_pts.append(eye_c + tx * (math.cos(a) * eye_r) + Vector((0, 0, math.sin(a) * eye_r)))
    add_tube(bm, uv_l, eye_pts, [0.00085] * len(eye_pts), sides=5, cap_end=False)

    # Wire hanger rising cleanly from eyelet to hook around the real branch point
    p0 = eye_c + Vector((0, 0, eye_r * 0.9))
    p1 = branch_pos - Vector((0, 0, 0.004))
    p2 = branch_pos + tx * 0.003 + Vector((0, 0, 0.003))
    p3 = branch_pos - tx * 0.002 + Vector((0, 0, 0.004))
    add_tube(bm, uv_l, [p0, p0.lerp(p1, 0.5), p1, p2, p3], [0.00065] * 5, sides=4)


def build_baubles(
    cols: dict[str, bpy.types.Collection],
    mats: dict[str, bpy.types.Material],
    samples: list[BranchSample],
    ribbon_pts: list[Vector],
    rng: random.Random,
) -> list[tuple[Vector, float, str]]:
    """Hang ~92 realistic baubles cleanly beneath actual branch sample points."""
    col = cols["Ornaments"]
    palette = (
        ["ruby"] * 28
        + ["gold"] * 26
        + ["bronze"] * 16
        + ["pearl"] * 14
        + ["emerald"] * 8
    )
    rng.shuffle(palette)

    bms = {k: bmesh.new() for k in ("ruby", "gold", "bronze", "pearl", "emerald")}
    bm_caps = bmesh.new()
    uv_c = bm_caps.loops.layers.uv.new("UVMap")

    # Filter suitable hanging points on outer/mid branches
    cands = []
    for sp in samples:
        if sp.s < 0.42 or sp.s > 0.95:
            continue
        if sp.pos.z < 0.34 or sp.pos.z > 1.78:
            continue
        tc = trunk_center(sp.pos.z)
        rf = math.hypot(sp.pos.x - tc.x, sp.pos.y - tc.y) / max(0.06, tree_radius_profile(sp.pos.z))
        if rf < 0.62:
            continue
        # Score slightly favors outer visible hanging spots & keeps good balance across heights
        cands.append((sp, rf))
    rng.shuffle(cands)
    # Sort so we consider outer prominent candidates first, with randomness
    cands.sort(key=lambda item: item[1] + rng.uniform(-0.22, 0.22), reverse=True)

    placed: list[tuple[Vector, float, str]] = []
    ribbon_sample = ribbon_pts[::3]

    def too_close_ribbon(p: Vector, rad: float) -> bool:
        lim2 = (rad + 0.032) ** 2
        for rp in ribbon_sample:
            if (p - rp).length_squared < lim2:
                return True
        return False

    # Stratified height bands so upper crown and lower skirt are both evenly dressed
    target_total = 96
    for min_pad in (0.044, 0.026, 0.014):
        if len(placed) >= target_total:
            break
        for sp, rf in cands:
            if len(placed) >= target_total:
                break
            t = clamp((sp.pos.z - 0.30) / 1.46, 0.0, 1.0)
            # Realistic 3 sizes (4.6, 6.2, 8.2 cm Ø): larger lower/inner, delicate smaller higher/outer
            if t < 0.38:
                rad = rng.choice((0.032, 0.039, 0.041))
            elif t < 0.72:
                rad = rng.choice((0.026, 0.032, 0.038))
            else:
                rad = rng.choice((0.022, 0.024, 0.030))

            hook_len = rng.uniform(0.020, 0.036) * lerp(1.15, 0.72, t)
            # Slight outward hang offset so ornaments peek clear of needles while still attached to branch
            out_dir = Vector((sp.pos.x, sp.pos.y, 0.0)).normalized()
            branch_pt = sp.pos + out_dir * rng.uniform(0.012, 0.030)
            color_key = palette[len(placed) % len(palette)]
            if color_key == "bronze" and rng.random() < 0.45:
                style = "fluted"
            elif color_key == "gold" and rng.random() < 0.30:
                style = rng.choice(("fluted", "finial"))
            elif color_key == "ruby" and rng.random() < 0.18:
                style = "finial"
            else:
                style = "sphere"

            top_off = rad * (0.98 if style == "finial" else (0.90 if style == "fluted" else 1.0))
            bot_off = rad * (1.48 if style == "finial" else (0.90 if style == "fluted" else 1.0))
            center = branch_pt - Vector((0, 0, hook_len + top_off))
            if center.z - bot_off < 0.25:
                continue

            # Separation check
            ok = True
            for pc, pr, _ in placed:
                if (center - pc).length < (rad + pr) * 1.18 + min_pad:
                    ok = False
                    break
            if not ok or too_close_ribbon(center, rad):
                continue

            append_bauble_glass(bms[color_key], center, rad, style)
            append_bauble_cap_and_hook(
                bm_caps, uv_c,
                center + Vector((0, 0, top_off)),
                branch_pt, rad, rng.uniform(0, 2.0 * math.pi),
            )
            placed.append((center, rad, color_key))

    for k, bm in bms.items():
        bm_to_object(bm, f"Baubles_{k.capitalize()}", col, mats[f"bauble_{k}"], smooth=True)
    bm_to_object(bm_caps, "Bauble_Caps_Hooks", col, mats["brass"], smooth=True)
    print(f"  [baubles] count={len(placed)}")
    return placed


def append_pinecone(
    bm: bmesh.types.BMesh,
    uv_l,
    origin: Vector,
    axis: Vector,
    height: float,
    max_rad: float,
    n_scales: int = 50,
) -> None:
    """Append a realistic sculpted pinecone with Fibonacci-spiral overlapping woody scales."""
    right, fwd, up = orthonormal_frame(axis)
    for i in range(n_scales):
        u = i / (n_scales - 1)  # 0=base, 1=apex
        ang = i * GOLDEN_ANGLE
        z_local = u * height
        # Plump ovoid cone profile
        env = math.sin(u * math.pi * 0.88 + 0.22) ** 0.78
        s_len = max_rad * lerp(0.58, 1.05, env) * lerp(1.0, 0.42, u ** 2.2)
        s_wid = s_len * 0.56
        # Scales flare wide open in mid-section, stay tighter at base & apex
        flare = math.radians(lerp(68.0, 22.0, u ** 1.15))

        rad_v = right * math.cos(ang) + up * math.sin(ang)
        tan_v = -right * math.sin(ang) + up * math.cos(ang)
        s_dir = (rad_v * math.sin(flare) + fwd * math.cos(flare)).normalized()
        s_up = (rad_v * math.cos(flare) - fwd * math.sin(flare)).normalized()
        base = origin + fwd * z_local + rad_v * (max_rad * 0.16 * env)

        # Curved cupped paddle scale (3 rows x 3 cols -> 4 quads, clean woody tip)
        rows = (0.0, 0.58, 1.0)
        wfacs = (0.36, 1.0, 0.52)
        grid = []
        for ri, rv in enumerate(rows):
            hw = s_wid * 0.5 * wfacs[ri]
            curl = s_len * 0.20 * (rv ** 1.8)  # gentle upward/inward cup
            c = base + s_dir * (s_len * rv) + fwd * curl
            p_l = c - tan_v * hw + s_up * (hw * 0.18)
            p_m = c + s_up * (-hw * 0.10 if ri < 2 else hw * 0.08)
            p_r = c + tan_v * hw + s_up * (hw * 0.18)
            grid.append([bm.verts.new(p_l), bm.verts.new(p_m), bm.verts.new(p_r)])
        for ri in range(2):
            v0, v1 = rows[ri], rows[ri + 1]
            for ci in range(2):
                f = bm.faces.new((grid[ri][ci], grid[ri][ci + 1], grid[ri + 1][ci + 1], grid[ri + 1][ci]))
                f.loops[0][uv_l].uv = (ci * 0.5, v0)
                f.loops[1][uv_l].uv = ((ci + 1) * 0.5, v0)
                f.loops[2][uv_l].uv = ((ci + 1) * 0.5, v1)
                f.loops[3][uv_l].uv = (ci * 0.5, v1)


def build_pinecones(
    cols: dict[str, bpy.types.Collection],
    mats: dict[str, bpy.types.Material],
    samples: list[BranchSample],
    baubles: list[tuple[Vector, float, str]],
    rng: random.Random,
) -> list[Vector]:
    col = cols["Ribbons_Pinecones"]
    bm = bmesh.new()
    uv_l = bm.loops.layers.uv.new("UVMap")

    cands = []
    for sp in samples:
        if 0.56 <= sp.s <= 0.90 and 0.42 <= sp.pos.z <= 1.62:
            tc = trunk_center(sp.pos.z)
            rf = math.hypot(sp.pos.x - tc.x, sp.pos.y - tc.y) / max(0.06, tree_radius_profile(sp.pos.z))
            if rf >= 0.72:
                cands.append(sp)
    rng.shuffle(cands)

    placed: list[Vector] = []
    for sp in cands:
        if len(placed) >= 20:
            break
        out = Vector((sp.pos.x, sp.pos.y, 0.0)).normalized()
        p = sp.pos + out * 0.018 + Vector((0, 0, -0.008))
        if any((p - bp).length < br + 0.065 for bp, br, _ in baubles):
            continue
        if any((p - pp).length < 0.16 for pp in placed):
            continue
        # Natural tilted posture nestled in the bough
        axis = (out * 0.75 + Vector((rng.uniform(-0.35, 0.35), rng.uniform(-0.35, 0.35), rng.uniform(-0.45, 0.35)))).normalized()
        h = rng.uniform(0.068, 0.092)
        mr = h * rng.uniform(0.32, 0.38)
        append_pinecone(bm, uv_l, p - axis * (h * 0.25), axis, h, mr, n_scales=50)
        placed.append(p)

    bm_to_object(bm, "Pinecones", col, mats["pinecone"], smooth=False)
    print(f"  [pinecones] count={len(placed)}")
    return placed


def build_star_topper(
    cols: dict[str, bpy.types.Collection],
    mats: dict[str, bpy.types.Material],
) -> None:
    """Build a multifaceted 3D metallic gold 8-point Bethlehem star with glowing core & coiled collar."""
    col = cols["Star_Topper"]
    top_c = trunk_center(1.88)
    star_center = Vector((top_c.x, top_c.y, 2.02))
    # Orient facing HERO_AZIMUTH (local +Y = forward toward viewer, +X = right, +Z = up)
    fwd = Vector((math.cos(HERO_AZIMUTH), math.sin(HERO_AZIMUTH), 0.0)).normalized()
    right = Vector((-fwd.y, fwd.x, 0.0))
    up = Vector((0.0, 0.0, 1.0))

    def to_world(x: float, y: float, z: float) -> Vector:
        return star_center + right * x + fwd * y + up * z

    bm_frame = bmesh.new()
    bm_core = bmesh.new()
    bm_coil = bmesh.new()
    uv_coil = bm_coil.loops.layers.uv.new("UVMap")

    def add_faceted_star(
        bm: bmesh.types.BMesh,
        n_pts: int,
        r_outer_fn,
        r_inner: float,
        depth: float,
        angle_offset: float = 0.0,
        y_shift: float = 0.0,
    ) -> None:
        cf = bm.verts.new(to_world(0, y_shift + depth, 0))
        cb = bm.verts.new(to_world(0, y_shift - depth, 0))
        ring = []
        for i in range(n_pts * 2):
            ang = angle_offset + (math.pi * i) / n_pts
            is_outer = (i % 2 == 0)
            r = r_outer_fn(i // 2, ang) if is_outer else r_inner
            x = math.sin(ang) * r
            z = math.cos(ang) * r
            ring.append(bm.verts.new(to_world(x, y_shift, z)))
        m = len(ring)
        for i in range(m):
            inext = (i + 1) % m
            bm.faces.new((cf, ring[i], ring[inext]))
            bm.faces.new((cb, ring[inext], ring[i]))

    # Primary slender 8-point Bethlehem star standing proudly above the tapered crown!
    def r_primary(idx: int, ang: float) -> float:
        if idx == 0:  # top
            return 0.128
        if idx == 4:  # bottom (gracefully elongated into spire collar)
            return 0.132
        if idx in (2, 6):  # left/right
            return 0.106
        return 0.072  # 4 diagonals

    add_faceted_star(bm_frame, 8, r_primary, r_inner=0.022, depth=0.020)

    # Secondary crisp offset 8-point metallic sunburst rosette layered behind/through
    def r_secondary(idx: int, ang: float) -> float:
        return 0.048

    add_faceted_star(bm_frame, 8, r_secondary, r_inner=0.017, depth=0.026, angle_offset=math.pi / 8.0)

    # Delicate circular filigree halo ring around inner star
    ring_pts = []
    for i in range(33):
        a = 2.0 * math.pi * i / 32
        ring_pts.append(to_world(math.sin(a) * 0.044, 0.0, math.cos(a) * 0.044))
    uv_f = bm_frame.loops.layers.uv.new("UVMap")
    add_tube(bm_frame, uv_f, ring_pts, [0.0024] * len(ring_pts), sides=6, cap_end=False)

    # Warm glowing faceted crystal core star (front & back proud of inner valleys)
    def r_core(idx: int, ang: float) -> float:
        return 0.036 if idx % 2 == 0 else 0.026

    add_faceted_star(bm_core, 8, r_core, r_inner=0.015, depth=0.029)

    # Coiled tapered brass wire spire holder wrapping snugly around crown leader (Z = 1.81 .. 1.93)
    coil_pts = []
    turns = 6.5
    steps = 72
    for i in range(steps + 1):
        u = i / steps
        z = lerp(1.81, 1.93, u)
        r = lerp(0.020, 0.0045, u ** 0.85)
        a = u * turns * 2.0 * math.pi
        tc = trunk_center(min(z, 1.88))
        coil_pts.append(Vector((tc.x + math.cos(a) * r, tc.y + math.sin(a) * r, z)))
    add_tube(bm_coil, uv_coil, coil_pts, [0.0019] * len(coil_pts), sides=6, cap_start=True, cap_end=True)

    bm_to_object(bm_frame, "Star_Topper_Frame", col, mats["star_gold"], smooth=False)
    bm_to_object(bm_core, "Star_Topper_Core", col, mats["star_core"], smooth=False)
    bm_to_object(bm_coil, "Star_Topper_Coil", col, mats["star_gold"], smooth=True)


# ---------------------------------------------------------------------------
# Part 7: Base (Pleated Linen Skirt, Woven Seagrass Collar, Moss, Gift Boxes)
# ---------------------------------------------------------------------------

def append_beveled_box(
    bm: bmesh.types.BMesh,
    center: Vector,
    size: Vector,
    rot_z: float,
    bevel_w: float = 0.003,
) -> None:
    """Append a crisp beveled rectangular box centered at `center`."""
    mat = Matrix.Translation(center) @ Matrix.Rotation(rot_z, 4, "Z") @ Matrix.Diagonal((size.x, size.y, size.z, 1.0))
    ret = bmesh.ops.create_cube(bm, size=1.0, matrix=mat)
    verts = ret["verts"]
    edges = list({e for v in verts for e in v.link_edges})
    bmesh.ops.bevel(bm, geom=edges, offset=bevel_w, segments=2, affect="EDGES", clamp_overlap=True)


def append_gift_bow(
    bm: bmesh.types.BMesh,
    top_center: Vector,
    rot_z: float,
    scale: float,
    rng: random.Random,
) -> None:
    """Append a sculpted 6-loop satin florist bow + center knot + 2 curling notched tails."""
    rot = Matrix.Rotation(rot_z, 3, "Z")

    # 8 plump arching teardrop ribbon loops (lush luxury department-store bow!)
    n_loops = 8
    for li in range(n_loops):
        ang = (2.0 * math.pi * li) / n_loops + rng.uniform(-0.12, 0.12)
        l_len = 0.048 * scale * rng.uniform(0.90, 1.12)
        l_h = 0.036 * scale * (1.18 if li % 2 == 0 else 0.88)
        l_w = 0.019 * scale
        dir_xy = rot @ Vector((math.cos(ang), math.sin(ang), 0.0))
        side_xy = rot @ Vector((-math.sin(ang), math.cos(ang), 0.0))
        up = Vector((0, 0, 1))
        segs = 14
        rows = []
        for k in range(segs + 1):
            u = k / segs
            # Smooth teardrop florist loop starting & returning cleanly to center knot
            s_pi = math.sin(u * math.pi)
            r_out = l_len * (0.5 - 0.5 * math.cos(u * 2.0 * math.pi)) ** 0.72
            z_out = l_h * s_pi * (0.14 + 0.98 * (u ** 1.15))
            # Pinch width at knot, flare wide around outer loop belly
            wf = 0.24 + 0.76 * (s_pi ** 0.75)
            c = top_center + Vector((0, 0, 0.004 * scale)) + dir_xy * r_out + up * z_out
            hw = 0.5 * l_w * wf
            rows.append((bm.verts.new(c - side_xy * hw), bm.verts.new(c), bm.verts.new(c + side_xy * hw)))
        for k in range(segs):
            bm.faces.new((rows[k][0], rows[k][1], rows[k + 1][1], rows[k + 1][0]))
            bm.faces.new((rows[k][1], rows[k][2], rows[k + 1][2], rows[k + 1][1]))

    # Soft central knot pillow
    ret = bmesh.ops.create_icosphere(bm, subdivisions=2, radius=0.011 * scale)
    for v in ret["verts"]:
        v.co.z *= 0.72
        v.co = top_center + Vector((0, 0, 0.010 * scale)) + (rot @ v.co)

    # 2 gracefully draping notched swallowtail ribbon tails
    for side in (-1, 1):
        ang = side * rng.uniform(0.42, 0.78) + 0.2
        dir_xy = rot @ Vector((math.cos(ang), math.sin(ang), 0.0))
        side_xy = rot @ Vector((-math.sin(ang), math.cos(ang), 0.0))
        t_len = 0.062 * scale * rng.uniform(0.88, 1.14)
        t_w = 0.016 * scale
        segs = 8
        rows = []
        for k in range(segs + 1):
            u = k / segs
            sway = side * 0.010 * scale * math.sin(u * math.pi * 1.4)
            z_off = 0.008 * scale * (1.0 - u) + 0.0025 * scale * math.sin(u * math.pi)
            c = top_center + Vector((0, 0, 0.002)) + dir_xy * (t_len * u) + side_xy * sway + Vector((0, 0, z_off))
            hw = 0.5 * t_w * lerp(0.55, 1.0, u)
            mid_shift = -dir_xy * (0.009 * scale) if k == segs else Vector((0, 0, 0))
            rows.append((bm.verts.new(c - side_xy * hw), bm.verts.new(c + mid_shift), bm.verts.new(c + side_xy * hw)))
        for k in range(segs):
            bm.faces.new((rows[k][0], rows[k][1], rows[k + 1][1], rows[k + 1][0]))
            bm.faces.new((rows[k][1], rows[k][2], rows[k + 1][2], rows[k + 1][1]))


def build_base_and_gifts(
    cols: dict[str, bpy.types.Collection],
    mats: dict[str, bpy.types.Material],
    rng: random.Random,
) -> None:
    col = cols["Base_Gifts"]

    # 1. Pleated ivory-linen tree skirt (high-res smooth folds, grounded cleanly at Z = 0)
    bm_sk = bmesh.new()
    n_ang = 160
    n_rad = 32
    rings = []
    for j in range(n_rad + 1):
        u = j / n_rad
        r = lerp(0.16, 0.72, u)
        ring = []
        for i in range(n_ang):
            ang = 2.0 * math.pi * i / n_ang
            # Gentle organic scalloped outer hem matching soft radial pleats
            rr = r * (1.0 + 0.016 * math.sin(ang * 14.0 + 0.4 + 0.9) * (u ** 1.6))
            x, y = math.cos(ang) * rr, math.sin(ang) * rr
            z = skirt_height(x, y)
            ring.append(bm_sk.verts.new(Vector((x, y, z))))
        rings.append(ring)
    for j in range(n_rad):
        r0, r1 = rings[j], rings[j + 1]
        for i in range(n_ang):
            inext = (i + 1) % n_ang
            bm_sk.faces.new((r0[i], r1[i], r1[inext], r0[inext]))
    bmesh.ops.solidify(bm_sk, geom=bm_sk.faces[:], thickness=0.004)
    bm_to_object(bm_sk, "Tree_Skirt", col, mats["linen_skirt"], smooth=True)

    # 2. Woven natural seagrass/rattan tree collar (17 stacked plump braided coils)
    bm_col = bmesh.new()
    n_coils = 17
    seg_a = 64
    seg_p = 10
    for ci in range(n_coils):
        u = ci / (n_coils - 1)
        zc = lerp(0.010, 0.228, u)
        rmaj = lerp(0.212, 0.174, u)
        rmin = 0.0092 if ci not in (0, n_coils - 1) else 0.0125
        phase = ci * 0.45
        rings = []
        for i in range(seg_a):
            a = 2.0 * math.pi * i / seg_a
            # Subtle braided herringbone wave modulation around each coil
            braid = 1.0 + 0.16 * math.sin(a * 28.0 + phase)
            r_loc = rmaj + 0.0022 * math.sin(a * 14.0 - phase)
            rad_v = Vector((math.cos(a), math.sin(a), 0.0))
            center = rad_v * r_loc + Vector((0, 0, zc))
            ring = []
            for j in range(seg_p):
                p = 2.0 * math.pi * j / seg_p
                rp = rmin * (braid if math.cos(p) > 0 else 0.85)
                ring.append(bm_col.verts.new(center + rad_v * (math.cos(p) * rp) + Vector((0, 0, math.sin(p) * rmin * 0.92))))
            rings.append(ring)
        for i in range(seg_a):
            inext = (i + 1) % seg_a
            r0, r1 = rings[i], rings[inext]
            for j in range(seg_p):
                jnext = (j + 1) % seg_p
                bm_col.faces.new((r0[j], r1[j], r1[jnext], r0[jnext]))
    bm_to_object(bm_col, "Tree_Collar", col, mats["seagrass"], smooth=True)

    # 3. Dark forest moss mound nestled inside collar around trunk
    bm_m = bmesh.new()
    ret = bmesh.ops.create_icosphere(bm_m, subdivisions=3, radius=0.170)
    for v in ret["verts"]:
        x, y, z = v.co.x, v.co.y, v.co.z
        bump = 1.0 + 0.14 * math.sin(x * 38.0) * math.cos(y * 42.0) + 0.08 * math.sin((x + y) * 65.0)
        if z < 0:
            v.co.z = 0.195
        else:
            v.co.z = 0.205 + z * 0.18 * bump
    bm_to_object(bm_m, "Collar_Moss", col, mats["moss"], smooth=True)

    # 4. 9 Realistic gift boxes with overhanging lids, crossed ribbons & 6-loop bows
    # (x, y, z_override_or_None, sx, sy, sz, rot_deg, wrap_key, ribbon_key, has_lid)
    # Carefully positioned in a natural cohesive cluster around HERO_AZIMUTH (-76 deg -> +X, -Y front)
    gift_specs = [
        # Front-center-left hero burgundy box
        (-0.24, -0.43, None, 0.23, 0.18, 0.14, 18.0, "wrap_burgundy", "satin_gold", True),
        # Stacked petite champagne-gold box resting crisply on top of burgundy hero box!
        (-0.23, -0.42, 0.14, 0.125, 0.115, 0.075, -14.0, "wrap_gold_foil", "satin_emerald", True),
        # Front-right lush forest green wide box (clean breathing gap from cream box!)
        (0.28, -0.41, None, 0.24, 0.185, 0.12, -24.0, "wrap_forest", "satin_gold", True),
        # Front-center warm cream linen cube shifted cleanly so woven collar peeks behind!
        (0.00, -0.46, None, 0.15, 0.14, 0.115, 11.0, "wrap_cream", "satin_crimson", False),
        # Front-far-right champagne-gold metallic tall box
        (0.45, -0.25, None, 0.17, 0.16, 0.175, 22.0, "wrap_gold_foil", "satin_crimson", True),
        # Mid-left cream linen box
        (-0.44, -0.18, None, 0.20, 0.16, 0.115, -31.0, "wrap_cream", "satin_emerald", True),
        # Right side deep burgundy tallish box
        (0.44, 0.14, None, 0.21, 0.18, 0.155, -12.0, "wrap_burgundy", "satin_ivory", False),
        # Back-right forest green box (for 360 orbit completeness)
        (0.18, 0.42, None, 0.23, 0.19, 0.14, 27.0, "wrap_forest", "satin_gold", True),
        # Back-left cream & gold box
        (-0.26, 0.36, None, 0.22, 0.18, 0.13, -19.0, "wrap_cream", "satin_crimson", False),
    ]

    wrap_bms = {k: bmesh.new() for k in ("wrap_forest", "wrap_burgundy", "wrap_cream", "wrap_gold_foil")}
    rib_bms = {k: bmesh.new() for k in ("satin_gold", "satin_crimson", "satin_emerald", "satin_ivory")}

    for gx, gy, z_stack, sx, sy, sz, rot_d, wkey, rkey, has_lid in gift_specs:
        base_z = skirt_height(gx, gy) - 0.0025
        if z_stack is not None:
            base_z += z_stack
        rot_z = math.radians(rot_d)
        bm_w = wrap_bms[wkey]
        bm_r = rib_bms[rkey]

        if has_lid:
            lid_h = min(0.032, sz * 0.26)
            body_h = sz - lid_h * 0.65
            append_beveled_box(bm_w, Vector((gx, gy, base_z + body_h * 0.5)), Vector((sx, sy, body_h)), rot_z, 0.0025)
            append_beveled_box(
                bm_w,
                Vector((gx, gy, base_z + sz - lid_h * 0.5)),
                Vector((sx + 0.009, sy + 0.009, lid_h)),
                rot_z,
                0.0025,
            )
            rx_outer = sx + 0.012
            ry_outer = sy + 0.012
        else:
            append_beveled_box(bm_w, Vector((gx, gy, base_z + sz * 0.5)), Vector((sx, sy, sz)), rot_z, 0.0028)
            rx_outer = sx + 0.003
            ry_outer = sy + 0.003

        # Crossed satin ribbon bands wrapped cleanly around both axes
        rw = clamp(min(sx, sy) * 0.14, 0.014, 0.025)
        append_beveled_box(bm_r, Vector((gx, gy, base_z + sz * 0.5)), Vector((rw, ry_outer, sz + 0.0035)), rot_z, 0.001)
        append_beveled_box(bm_r, Vector((gx, gy, base_z + sz * 0.5)), Vector((rx_outer, rw, sz + 0.0035)), rot_z, 0.001)

        # Skip bow only on the burgundy box that carries the stacked gold box
        if (gx, gy) == (-0.24, -0.43):
            continue
        bow_scale = clamp((sx + sy) * 3.0, 0.85, 1.38)
        append_gift_bow(bm_r, Vector((gx, gy, base_z + sz + 0.0015)), rot_z, bow_scale, rng)

    for k, bm in wrap_bms.items():
        if len(bm.verts) > 0:
            # Keep flat wrapped paper panels razor-crisp while smoothing tiny beveled edges
            for f in bm.faces:
                f.smooth = f.calc_area() < 0.0018
            bm_to_object(bm, f"Gifts_{k}", col, mats[k], smooth=False)
        else:
            bm.free()
    for k, bm in rib_bms.items():
        if len(bm.verts) > 0:
            for f in bm.faces:
                f.smooth = f.calc_area() < 0.00055
            bm_to_object(bm, f"Gift_Ribbons_{k}", col, mats[k], smooth=False)
        else:
            bm.free()


# ---------------------------------------------------------------------------
# Part 8: Cozy Evening Studio, Lighting, Cameras & Viewport Setup
# ---------------------------------------------------------------------------

def build_studio(cols: dict[str, bpy.types.Collection]) -> dict[str, bpy.types.Object]:
    col = cols["Studio"]
    lcol = cols["Tree_Interior_Lights"]

    # 1. Warm dark cozy walnut-charcoal studio floor (subtle sheen reflecting lights & gifts)
    mat_floor, nt, bsdf, _ = new_mat("Mat_Studio_Floor")
    tc = nt.nodes.new("ShaderNodeTexCoord")
    grad = nt.nodes.new("ShaderNodeTexGradient")
    grad.gradient_type = "QUADRATIC_SPHERE"
    mp = nt.nodes.new("ShaderNodeMapping")
    mp.inputs["Scale"].default_value = (0.34, 0.34, 1.0)
    nt.links.new(tc.outputs["Object"], mp.inputs["Vector"])
    nt.links.new(mp.outputs["Vector"], grad.inputs["Vector"])

    ns = nt.nodes.new("ShaderNodeTexNoise")
    ns.inputs["Scale"].default_value = (18.0, 2.2, 2.0) if hasattr(ns.inputs["Scale"].default_value, "__len__") else 14.0
    ns.inputs["Detail"].default_value = 6.0
    mp2 = nt.nodes.new("ShaderNodeMapping")
    mp2.inputs["Scale"].default_value = (1.0, 6.5, 1.0)
    nt.links.new(tc.outputs["Object"], mp2.inputs["Vector"])
    nt.links.new(mp2.outputs["Vector"], ns.inputs["Vector"])

    ramp = nt.nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.elements[0].color = (0.006, 0.004, 0.003, 1.0)
    ramp.color_ramp.elements[1].color = (0.026, 0.015, 0.009, 1.0)
    nt.links.new(grad.outputs["Fac"], ramp.inputs["Fac"])
    nt.links.new(ramp.outputs["Color"], bsdf.inputs["Base Color"])

    mr = nt.nodes.new("ShaderNodeMapRange")
    mr.inputs["To Min"].default_value = 0.58
    mr.inputs["To Max"].default_value = 0.76
    nt.links.new(ns.outputs["Fac"], mr.inputs["Value"])
    nt.links.new(mr.outputs["Result"], bsdf.inputs["Roughness"])
    set_input(bsdf, "Specular IOR Level", 0.16)

    bmp = nt.nodes.new("ShaderNodeBump")
    bmp.inputs["Strength"].default_value = 0.05
    bmp.inputs["Distance"].default_value = 0.002
    nt.links.new(ns.outputs["Fac"], bmp.inputs["Height"])
    nt.links.new(bmp.outputs["Normal"], bsdf.inputs["Normal"])

    bm_fl = bmesh.new()
    bmesh.ops.create_circle(bm_fl, cap_ends=True, radius=5.5, segments=64)
    bm_to_object(bm_fl, "Studio_Floor", col, mat_floor, smooth=True)

    # 2. Curved seamless cozy dark-midnight evening cyclorama backdrop
    mat_bg, nt, bsdf, _ = new_mat("Mat_Studio_Backdrop")
    tc = nt.nodes.new("ShaderNodeTexCoord")
    sep = nt.nodes.new("ShaderNodeSeparateXYZ")
    nt.links.new(tc.outputs["Generated"], sep.inputs["Vector"])
    ramp = nt.nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.elements[0].color = (0.018, 0.014, 0.022, 1.0)
    ramp.color_ramp.elements[1].color = (0.008, 0.012, 0.024, 1.0)
    nt.links.new(sep.outputs["Z"], ramp.inputs["Fac"])
    nt.links.new(ramp.outputs["Color"], bsdf.inputs["Base Color"])
    set_input(bsdf, "Roughness", 0.96)
    set_input(bsdf, "Specular IOR Level", 0.05)

    bm_bg = bmesh.new()
    # Curved cyclorama wall wrapping around the back/sides (radius 4.6 m, height 4.4 m)
    bmesh.ops.create_cone(
        bm_bg, cap_ends=False, cap_tris=False, segments=64,
        radius1=4.8, radius2=4.8, depth=4.6,
        matrix=Matrix.Translation((0, 0, 2.25)),
    )
    bmesh.ops.reverse_faces(bm_bg, faces=bm_bg.faces[:])
    bm_to_object(bm_bg, "Studio_Backdrop", col, mat_bg, smooth=True)

    # 3. Subtle rich twilight world (for metallic bauble reflections)
    world = bpy.data.worlds.new("Studio_World")
    bpy.context.scene.world = world
    wnt = world.node_tree
    wnt.nodes.clear()
    wout = wnt.nodes.new("ShaderNodeOutputWorld")
    wbg = wnt.nodes.new("ShaderNodeBackground")
    wbg.inputs["Strength"].default_value = 0.22
    wtc = wnt.nodes.new("ShaderNodeTexCoord")
    wsep = wnt.nodes.new("ShaderNodeSeparateXYZ")
    wramp = wnt.nodes.new("ShaderNodeValToRGB")
    wramp.color_ramp.elements[0].color = (0.14, 0.09, 0.055, 1.0)  # warm horizon
    wramp.color_ramp.elements[1].color = (0.05, 0.08, 0.16, 1.0)   # cool midnight zenith
    wnt.links.new(wtc.outputs["Generated"], wsep.inputs["Vector"])
    wnt.links.new(wsep.outputs["Z"], wramp.inputs["Fac"])
    wnt.links.new(wramp.outputs["Color"], wbg.inputs["Color"])
    wnt.links.new(wbg.outputs["Background"], wout.inputs["Surface"])

    # Helper to create aimed area light
    def add_area(name: str, loc: tuple[float, float, float], target: tuple[float, float, float],
                 color: tuple[float, float, float], energy: float, size: float) -> bpy.types.Object:
        ld = bpy.data.lights.new(name, type="AREA")
        ld.color = color
        ld.energy = energy
        ld.size = size
        ld.shape = "DISK"
        lo = bpy.data.objects.new(name, ld)
        lo.location = Vector(loc)
        d = Vector(target) - lo.location
        lo.rotation_euler = d.to_track_quat("-Z", "Y").to_euler()
        return link_obj(lo, col)

    # Front-right warm cozy fireside key
    add_area("Key_Warm_Fireside", (2.15, -2.05, 1.65), (0.0, 0.0, 0.92), (1.0, 0.78, 0.56), 195.0, 1.9)
    # Back-left crisp cool moonlight rim (carves individual spiky spruce needles!)
    add_area("Rim_Cool_Moonlight", (-2.10, 1.75, 2.25), (0.0, 0.0, 1.08), (0.62, 0.80, 1.0), 210.0, 1.6)
    # Back-right gentle cool-neutral separation rim
    add_area("Rim_Right_Soft", (1.95, 1.85, 1.95), (0.0, 0.0, 1.05), (0.74, 0.86, 1.0), 88.0, 1.8)
    # Soft front-left ambient fill (preserves lush emerald detail; hide glossy so floor stays rich dark walnut)
    fill_amb = add_area("Fill_Ambient_Soft", (-2.35, -1.75, 1.38), (0.0, 0.0, 0.92), (0.86, 0.92, 1.0), 46.0, 2.4)
    fill_amb.visible_glossy = False
    # Gentle warm floor-level gift & trunk accent
    fill_base = add_area("Fill_Base_Warm", (0.75, -2.05, 0.48), (0.0, -0.22, 0.16), (1.0, 0.84, 0.64), 26.0, 1.4)
    fill_base.visible_glossy = False

    # 4. Warm interior core point lights (velvety golden glow — soft radius, no bleached sprig hotspots!)
    interior_specs = [
        (0.10, -0.12, 0.46, 15.0, 0.22),
        (-0.12, -0.08, 0.68, 17.0, 0.22),
        (0.08, 0.10, 0.88, 15.0, 0.20),
        (0.04, -0.10, 1.06, 17.0, 0.20),
        (-0.08, 0.06, 1.24, 14.0, 0.18),
        (0.06, -0.06, 1.42, 12.0, 0.16),
        (-0.04, -0.04, 1.58, 10.0, 0.15),
        (0.01, -0.02, 1.72, 8.0, 0.13),
    ]
    for idx, (x, y, z, en, rad) in enumerate(interior_specs):
        ld = bpy.data.lights.new(f"Tree_Inner_Glow_{idx + 1}", type="POINT")
        ld.color = (1.0, 0.50, 0.10)
        ld.energy = en
        ld.shadow_soft_size = rad
        lo = bpy.data.objects.new(f"Tree_Inner_Glow_{idx + 1}", ld)
        lo.location = Vector((x, y, z))
        link_obj(lo, lcol)

    # Tiny warm point light just in front of the Bethlehem star topper core
    fwd = Vector((math.cos(HERO_AZIMUTH), math.sin(HERO_AZIMUTH), 0.0))
    ld = bpy.data.lights.new("Star_Topper_Glow_Light", type="POINT")
    ld.color = (1.0, 0.66, 0.22)
    ld.energy = 14.0
    ld.shadow_soft_size = 0.06
    lo = bpy.data.objects.new("Star_Topper_Glow_Light", ld)
    lo.location = Vector((0.0, 0.0, 2.02)) + fwd * 0.14
    link_obj(lo, lcol)

    # 5. Cameras
    def add_cam(name: str, loc: tuple[float, float, float], target: tuple[float, float, float],
                lens: float, fstop: float | None = None) -> bpy.types.Object:
        cd = bpy.data.cameras.new(name)
        cd.lens = lens
        cd.clip_start = 0.02
        cd.clip_end = 50.0
        if fstop is not None:
            cd.dof.use_dof = True
            cd.dof.focus_distance = (Vector(target) - Vector(loc)).length
            cd.dof.aperture_fstop = fstop
        co = bpy.data.objects.new(name, cd)
        co.location = Vector(loc)
        d = Vector(target) - co.location
        co.rotation_euler = d.to_track_quat("-Z", "Y").to_euler()
        return link_obj(co, col)

    cams = {}
    # Hero front 3/4 portrait (full tree with generous breathing room above star tip & below skirt)
    cams["hero"] = add_cam("Cam_Hero_Front", (0.86, -3.52, 1.08), (0.0, 0.0, 1.05), lens=48.0, fstop=8.0)
    # Tight crisp close-up of front-right mid boughs (needles, baubles, pinecone, fairy lights, ribbon)
    cams["closeup"] = add_cam("Cam_Closeup_Branches", (0.36, -1.28, 0.94), (0.10, -0.34, 0.88), lens=62.0, fstop=10.0)
    # 3/4 low-mid view of drooping lower boughs, trunk, woven collar, linen skirt & gift boxes
    cams["base"] = add_cam("Cam_Side_Base", (0.94, -1.56, 0.50), (0.0, -0.18, 0.22), lens=44.0, fstop=8.0)

    bpy.context.scene.camera = cams["hero"]
    return cams


def configure_viewport_and_cycles(samples: int = 96) -> None:
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    prefs = bpy.context.preferences.addons["cycles"].preferences
    try:
        prefs.compute_device_type = "ONEAPI"
        prefs.get_devices()
        has_gpu = any(d.type == "ONEAPI" for d in prefs.devices)
        for d in prefs.devices:
            d.use = (d.type == "ONEAPI") if has_gpu else (d.type == "CPU")
        scene.cycles.device = "GPU" if has_gpu else "CPU"
    except Exception:
        scene.cycles.device = "CPU"

    scene.cycles.samples = samples
    scene.cycles.use_adaptive_sampling = True
    scene.cycles.adaptive_threshold = 0.02
    scene.cycles.use_denoising = True
    scene.cycles.max_bounces = 8
    scene.cycles.diffuse_bounces = 4
    scene.cycles.glossy_bounces = 4
    scene.cycles.transmission_bounces = 4
    # Crucial for thousands of overlapping alpha-mapped spruce sprigs!
    scene.cycles.transparent_max_bounces = 56

    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGB"
    scene.render.image_settings.color_depth = "8"
    scene.render.image_settings.compression = 100

    # Subtle warm optical Bloom/Fog Glow on fairy bulbs & Bethlehem star topper (Blender 5.3)
    try:
        ng = bpy.data.node_groups.new("Tree_Compositor", "CompositorNodeTree")
        scene.compositing_node_group = ng
        ng.interface.new_socket("Image", in_out="OUTPUT", socket_type="NodeSocketColor")
        rl = ng.nodes.new("CompositorNodeRLayers")
        gl = ng.nodes.new("CompositorNodeGlare")
        for gtype in ("Bloom", "Fog Glow"):
            try:
                gl.inputs["Type"].default_value = gtype
                break
            except Exception:
                pass
        gl.inputs["Quality"].default_value = "High"
        gl.inputs["Threshold"].default_value = 1.40
        gl.inputs["Smoothness"].default_value = 0.25
        gl.inputs["Strength"].default_value = 0.24
        gl.inputs["Size"].default_value = 0.62
        gl.inputs["Tint"].default_value = (1.0, 0.86, 0.68, 1.0)
        out = ng.nodes.new("NodeGroupOutput")
        ng.links.new(rl.outputs["Image"], gl.inputs["Image"])
        ng.links.new(gl.outputs["Image"], out.inputs["Image"])
    except Exception as exc:
        print(f"  [comp] skipped glare: {exc}")

    # Set EEVEE/Material Preview defaults for instant gorgeous look when user opens .blend
    for screen in bpy.data.screens:
        for area in screen.areas:
            if area.type == "VIEW_3D":
                for space in area.spaces:
                    if space.type == "VIEW_3D":
                        space.shading.type = "MATERIAL"
                        space.shading.use_scene_lights = True
                        space.shading.use_scene_world = False
                        try:
                            space.shading.studio_light = "interior.exr"
                            space.shading.studiolight_intensity = 0.42
                            space.shading.studiolight_background_alpha = 0.0
                        except Exception:
                            pass
                        space.region_3d.view_perspective = "CAMERA"


def count_tree_triangles(cols: dict[str, bpy.types.Collection]) -> int:
    total = 0

    def walk(col: bpy.types.Collection) -> None:
        nonlocal total
        for obj in col.objects:
            if obj.type == "MESH":
                obj.data.calc_loop_triangles()
                total += len(obj.data.loop_triangles)
        for ch in col.children:
            walk(ch)

    walk(cols["ChristmasTree"])
    return total


def save_blend() -> None:
    BLEND_PATH.parent.mkdir(parents=True, exist_ok=True)
    bpy.context.preferences.filepaths.save_version = 0
    bpy.ops.file.pack_all()
    bpy.ops.wm.save_as_mainfile(filepath=str(BLEND_PATH), compress=True)
    backup = Path(str(BLEND_PATH) + "1")
    if backup.exists():
        backup.unlink()
    sz_mb = BLEND_PATH.stat().st_size / (1024 * 1024)
    print(f"  [save] {BLEND_PATH} ({sz_mb:.2f} MB, packed_images={len(bpy.data.images)})")


def render_views(
    cams: dict[str, bpy.types.Object],
    render_dir: Path,
    views: list[str],
    samples: int,
) -> None:
    render_dir.mkdir(parents=True, exist_ok=True)
    scene = bpy.context.scene
    scene.cycles.samples = samples
    specs = {
        "hero": ("tree_hero_front.png", 960, 1200),
        "closeup": ("tree_closeup_branches.png", 920, 920),
        "base": ("tree_side_base.png", 960, 960),
    }
    for v in views:
        if v not in specs:
            continue
        fname, rx, ry = specs[v]
        scene.camera = cams[v]
        scene.render.resolution_x = rx
        scene.render.resolution_y = ry
        out_path = render_dir / fname
        scene.render.filepath = str(out_path)
        t0 = time.time()
        bpy.ops.render.render(write_still=True)
        dt = time.time() - t0
        kb = out_path.stat().st_size / 1024
        print(f"  [render] {fname} ({rx}x{ry}, {samples} spp) in {dt:.1f}s -> {kb:.0f} KB")
    # Restore active hero camera
    scene.camera = cams["hero"]


def parse_args() -> argparse.Namespace:
    argv = sys.argv
    if "--" in argv:
        argv = argv[argv.index("--") + 1 :]
    else:
        argv = []
    p = argparse.ArgumentParser()
    p.add_argument("--rebuild-textures", action="store_true")
    p.add_argument("--textures-only", action="store_true")
    p.add_argument("--no-render", action="store_true")
    p.add_argument("--views", default="hero,closeup,base")
    p.add_argument("--samples", type=int, default=96)
    p.add_argument("--render-dir", default=str(DEFAULT_RENDER_DIR))
    return p.parse_args(argv)


def main() -> None:
    args = parse_args()
    t_start = time.time()
    print("=== Building Realistic Nordmann Fir Christmas Tree ===")
    tex = ensure_textures(rebuild=args.rebuild_textures)
    if args.textures_only:
        print(f"Textures ready in {time.time() - t_start:.1f}s")
        return

    rng = random.Random(20261224)
    cols = reset_scene()
    mats = build_materials(tex)
    prim, sec, samples = build_skeleton(cols, mats, rng)
    build_foliage(cols, mats, prim, sec, rng)
    build_fairy_lights(cols, mats, rng)
    ribbon_pts = build_velvet_ribbons(cols, mats, rng)
    baubles = build_baubles(cols, mats, samples, ribbon_pts, rng)
    build_pinecones(cols, mats, samples, baubles, rng)
    build_star_topper(cols, mats)
    build_base_and_gifts(cols, mats, rng)
    cams = build_studio(cols)
    configure_viewport_and_cycles(samples=args.samples)

    tris = count_tree_triangles(cols)
    print(f"  [stats] ChristmasTree total triangles = {tris:,}")
    save_blend()

    if not args.no_render:
        views = [v.strip() for v in args.views.split(",") if v.strip()]
        render_views(cams, Path(args.render_dir), views, args.samples)
    print(f"=== Done in {time.time() - t_start:.1f}s ===")


if __name__ == "__main__":
    main()
