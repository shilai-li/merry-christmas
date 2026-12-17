#!/usr/bin/env python3
"""Build a realistic, warm, believable 3D Santa Claus in Blender 5.3.1.

Run headless:
    blender --background --python assets/blender/build_real_santa_claus.py

Outputs:
    assets/blender/real_santa_claus.blend
    assets/blender/textures/santa/*.png   (all packed into the .blend)
    Preview renders when --render-dir <path> is passed (or env SANTA_RENDER_DIR).
"""

from __future__ import annotations

import math
import os
import random
import sys
import time
from typing import Dict, List, Optional, Sequence, Tuple

import bmesh
import bpy
import numpy as np
from mathutils import Euler, Matrix, Quaternion, Vector, noise
from mathutils.bvhtree import BVHTree
from PIL import Image, ImageDraw, ImageFilter

from bl_ext.user_default.mpfb.services.humanservice import HumanService
from bl_ext.user_default.mpfb.services.materialservice import MaterialService
from bl_ext.user_default.mpfb.services.targetservice import TargetService

# ---------------------------------------------------------------------------
# Paths & constants
# ---------------------------------------------------------------------------
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
BLEND_OUT = os.path.join(SCRIPT_DIR, "real_santa_claus.blend")
TEX_DIR = os.path.join(SCRIPT_DIR, "textures", "santa")
MPFB_TARGET_ROOT = os.path.expanduser(
    "~/.config/blender/5.3/extensions/user_default/mpfb/data/targets"
)
DEFAULT_RENDER_DIR = os.path.join(SCRIPT_DIR, "renders", "santa")

TARGET_TOTAL_HEIGHT = 1.75  # meters, grounded at Z = 0.0
RNG = random.Random(20261224)


def log(msg: str) -> None:
    print(f"[santa] {msg}", flush=True)


# ---------------------------------------------------------------------------
# Utility helpers
# ---------------------------------------------------------------------------
def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def clamp(v: float, lo: float, hi: float) -> float:
    return lo if v < lo else (hi if v > hi else v)


def smoothstep(e0: float, e1: float, x: float) -> float:
    if e1 == e0:
        return 0.0
    t = clamp((x - e0) / (e1 - e0), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def lerp(a: float, b: float, t: float) -> float:
    return a + (b - a) * t


def lerp_v(a: Vector, b: Vector, t: float) -> Vector:
    return a * (1.0 - t) + b * t


def catmull_rom(pts: Sequence[Vector], t: float) -> Vector:
    n = len(pts)
    if n == 1:
        return pts[0].copy()
    u = clamp(t, 0.0, 1.0) * (n - 1)
    i = min(int(u), n - 2)
    f = u - i
    p0 = pts[max(i - 1, 0)]
    p1 = pts[i]
    p2 = pts[i + 1]
    p3 = pts[min(i + 2, n - 1)]
    f2 = f * f
    f3 = f2 * f
    return 0.5 * (
        (2.0 * p1)
        + (-p0 + p2) * f
        + (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * f2
        + (-p0 + 3.0 * p1 - 3.0 * p2 + p3) * f3
    )


def set_smooth(obj: bpy.types.Object) -> None:
    mesh = obj.data
    if not isinstance(mesh, bpy.types.Mesh):
        return
    n = len(mesh.polygons)
    if n:
        mesh.polygons.foreach_set("use_smooth", [True] * n)
    mesh.update()


def link_to_collection(obj: bpy.types.Object, col: bpy.types.Collection) -> None:
    for c in list(obj.users_collection):
        c.objects.unlink(obj)
    col.objects.link(obj)


def get_or_create_collection(name: str) -> bpy.types.Collection:
    col = bpy.data.collections.get(name)
    if col is None:
        col = bpy.data.collections.new(name)
        bpy.context.scene.collection.children.link(col)
    return col


def build_bvh(obj: bpy.types.Object, depsgraph=None) -> BVHTree:
    if depsgraph is None:
        depsgraph = bpy.context.evaluated_depsgraph_get()
    ev = obj.evaluated_get(depsgraph)
    mesh = ev.to_mesh()
    mesh.transform(obj.matrix_world)
    bvh = BVHTree.FromPolygons(
        [v.co for v in mesh.vertices],
        [p.vertices[:] for p in mesh.polygons],
    )
    ev.to_mesh_clear()
    return bvh


def make_mesh_object(
    name: str,
    bm: bmesh.BMesh,
    col: bpy.types.Collection,
    mat: Optional[bpy.types.Material] = None,
    smooth: bool = True,
) -> bpy.types.Object:
    mesh = bpy.data.meshes.new(name)
    bm.normal_update()
    bm.to_mesh(mesh)
    bm.free()
    obj = bpy.data.objects.new(name, mesh)
    col.objects.link(obj)
    if mat is not None:
        obj.data.materials.append(mat)
    if smooth:
        set_smooth(obj)
    return obj


def load_image_cached(path: str, colorspace: str = "sRGB") -> bpy.types.Image:
    name = os.path.basename(path)
    img = bpy.data.images.get(name)
    if img is None:
        img = bpy.data.images.load(path, check_existing=True)
    img.colorspace_settings.name = colorspace
    return img


def parallel_transport_frames(
    pts: Sequence[Vector], init_up: Vector = Vector((0, 0, 1))
) -> Tuple[List[Vector], List[Vector], List[Vector]]:
    n = len(pts)
    tangents: List[Vector] = []
    for i in range(n):
        if i == 0:
            t = pts[1] - pts[0]
        elif i == n - 1:
            t = pts[-1] - pts[-2]
        else:
            t = pts[i + 1] - pts[i - 1]
        if t.length < 1e-7:
            t = Vector((0, 0, 1))
        else:
            t = t.normalized()
        tangents.append(t)

    up = init_up.normalized()
    if abs(up.dot(tangents[0])) > 0.94:
        up = Vector((1, 0, 0)) if abs(tangents[0].x) < 0.8 else Vector((0, 1, 0))
    n0 = up.cross(tangents[0]).normalized()
    b0 = tangents[0].cross(n0).normalized()
    normals = [n0]
    binormals = [b0]
    for i in range(1, n):
        q = tangents[i - 1].rotation_difference(tangents[i])
        ni = (q @ normals[-1]).normalized()
        bi = tangents[i].cross(ni).normalized()
        normals.append(ni)
        binormals.append(bi)
    return tangents, normals, binormals


def fbm3(p: Vector, octaves: int = 3, lacunarity: float = 2.05, gain: float = 0.5) -> float:
    val = 0.0
    amp = 0.5
    freq = 1.0
    norm = 0.0
    for _ in range(octaves):
        val += amp * noise.noise(p * freq)
        norm += amp
        freq *= lacunarity
        amp *= gain
    return val / max(norm, 1e-6)


# ---------------------------------------------------------------------------
# Fast tileable & custom PBR texture generation (numpy + PIL)
# ---------------------------------------------------------------------------
def _tileable_fbm(
    size: int, base_freq: int, octaves: int, seed: int, persistence: float = 0.5
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    out = np.zeros((size, size), dtype=np.float32)
    amp = 1.0
    norm = 0.0
    freq = base_freq
    lin = np.linspace(0.0, 1.0, size, endpoint=False, dtype=np.float32)
    yy, xx = np.meshgrid(lin, lin, indexing="ij")
    for _ in range(octaves):
        grid = rng.random((freq, freq), dtype=np.float32)
        fx = xx * freq
        fy = yy * freq
        ix = np.floor(fx).astype(np.int32)
        iy = np.floor(fy).astype(np.int32)
        tx = fx - ix
        ty = fy - iy
        tx = tx * tx * (3.0 - 2.0 * tx)
        ty = ty * ty * (3.0 - 2.0 * ty)
        ix0 = ix % freq
        iy0 = iy % freq
        ix1 = (ix + 1) % freq
        iy1 = (iy + 1) % freq
        v00 = grid[iy0, ix0]
        v10 = grid[iy0, ix1]
        v01 = grid[iy1, ix0]
        v11 = grid[iy1, ix1]
        vx0 = v00 + (v10 - v00) * tx
        vx1 = v01 + (v11 - v01) * tx
        out += amp * (vx0 + (vx1 - vx0) * ty)
        norm += amp
        amp *= persistence
        freq = min(freq * 2, size)
    return out / norm


def _tileable_worley(size: int, cells: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    px = rng.random((cells, cells), dtype=np.float32)
    py = rng.random((cells, cells), dtype=np.float32)
    lin = np.linspace(0.0, cells, size, endpoint=False, dtype=np.float32)
    yy, xx = np.meshgrid(lin, lin, indexing="ij")
    ix = np.floor(xx).astype(np.int32)
    iy = np.floor(yy).astype(np.int32)
    fx = xx - ix
    fy = yy - iy
    d1 = np.full((size, size), 1e9, dtype=np.float32)
    d2 = np.full((size, size), 1e9, dtype=np.float32)
    for dy in (-1, 0, 1):
        ny = (iy + dy) % cells
        for dx in (-1, 0, 1):
            nx = (ix + dx) % cells
            rx = dx + px[ny, nx] - fx
            ry = dy + py[ny, nx] - fy
            dist = rx * rx + ry * ry
            m = dist < d1
            d2 = np.where(m, d1, np.minimum(d2, dist))
            d1 = np.where(m, dist, d1)
    d1 = np.sqrt(d1)
    d2 = np.sqrt(d2)
    # Rounded pebble dome height
    edge = np.clip((d2 - d1) * 3.0, 0.0, 1.0)
    pebble = np.sqrt(edge) * (1.0 - 0.18 * d1)
    return np.clip(pebble, 0.0, 1.0)


def generate_shared_textures() -> Dict[str, str]:
    ensure_dir(TEX_DIR)
    paths: Dict[str, str] = {}

    # 1. Warm twinkling blue-hazel iris + sclera (1024x1024, centered polar UV)
    iris_path = os.path.join(TEX_DIR, "santa_iris.png")
    sz = 1024
    lin = np.linspace(-1.0, 1.0, sz, dtype=np.float32)
    yy, xx = np.meshgrid(lin, lin, indexing="ij")
    r = np.sqrt(xx * xx + yy * yy)
    ang = np.arctan2(yy, xx)

    # Radial stroma fiber noise
    ang_bins = 720
    rng = np.random.default_rng(77)
    f1 = rng.normal(0.0, 1.0, ang_bins).astype(np.float32)
    f2 = rng.normal(0.0, 1.0, ang_bins // 3).astype(np.float32)
    f3 = rng.normal(0.0, 1.0, ang_bins // 10).astype(np.float32)
    ai = ((ang + math.pi) / (2.0 * math.pi))
    s1 = np.interp(ai * ang_bins, np.arange(ang_bins), f1, period=ang_bins)
    s2 = np.interp(ai * (ang_bins // 3), np.arange(ang_bins // 3), f2, period=ang_bins // 3)
    s3 = np.interp(ai * (ang_bins // 10), np.arange(ang_bins // 10), f3, period=ang_bins // 10)
    # Slightly swirl fibers with radius
    ai_sw = (ai + 0.018 * np.sin(r * 28.0 + s3 * 1.4)) % 1.0
    s_sw = np.interp(ai_sw * ang_bins, np.arange(ang_bins), f1, period=ang_bins)
    fibers = np.clip(0.5 + 0.22 * s1 + 0.20 * s_sw + 0.16 * s2 + 0.12 * s3, 0.0, 1.0)

    # Slight extra warmth on mustache & slightly richer dark pupil for sparkling twinkle in close-up
    r_pupil = 0.165
    r_coll = 0.255
    r_iris = 0.460
    r_limbus = 0.495

    img = np.zeros((sz, sz, 3), dtype=np.float32)
    # Warm ivory sclera with subtle peripheral rosiness and fine veins
    scl_noise = _tileable_fbm(sz, 8, 4, 19)
    scl_col = np.array([0.92, 0.89, 0.85], dtype=np.float32)[None, None, :]
    scl_edge = np.clip((r - r_limbus) / 0.50, 0.0, 1.0)[:, :, None]
    scl_tint = scl_col * (1.0 - 0.14 * scl_edge) + np.array([0.16, 0.03, 0.02], dtype=np.float32)[None, None, :] * scl_edge * (0.4 + 0.8 * scl_noise[:, :, None])
    # Fine scleral capillaries near edges
    vein_field = np.abs(np.sin(ang * 22.0 + scl_noise * 12.0))
    veins = np.clip(1.0 - vein_field * 18.0, 0.0, 1.0) * np.clip((r - 0.56) / 0.25, 0.0, 1.0)
    scl_tint[:, :, 0] += 0.10 * veins
    scl_tint[:, :, 1] -= 0.09 * veins
    scl_tint[:, :, 2] -= 0.10 * veins

    # Warm kindly steel-blue-hazel iris
    t_ir = np.clip((r - r_pupil) / (r_iris - r_pupil), 0.0, 1.0)
    deep_blue = np.array([0.11, 0.24, 0.38], dtype=np.float32)
    mid_blue = np.array([0.24, 0.45, 0.62], dtype=np.float32)
    bright_ice = np.array([0.52, 0.70, 0.82], dtype=np.float32)
    warm_amber = np.array([0.56, 0.44, 0.24], dtype=np.float32)
    limbal_dark = np.array([0.05, 0.11, 0.19], dtype=np.float32)

    iris_col = (
        deep_blue[None, None, :] * (1.0 - fibers[:, :, None])
        + mid_blue[None, None, :] * fibers[:, :, None]
    )
    # Highlight radial streaks
    streak = np.clip((fibers - 0.56) * 2.6, 0.0, 1.0)[:, :, None]
    iris_col = iris_col * (1.0 - 0.55 * streak) + bright_ice[None, None, :] * (0.55 * streak)
    # Warm golden-hazel collarette ring around pupil (gives kindly human warmth!)
    coll_w = np.exp(-((r - (r_pupil + 0.075)) / 0.068) ** 2) * (0.45 + 0.75 * fibers)
    coll_w = np.clip(coll_w, 0.0, 0.82)[:, :, None]
    iris_col = iris_col * (1.0 - coll_w) + warm_amber[None, None, :] * coll_w
    # Slight darkening towards limbus
    limb_w = np.clip((t_ir - 0.72) / 0.28, 0.0, 1.0) ** 1.6
    iris_col = iris_col * (1.0 - 0.78 * limb_w[:, :, None]) + limbal_dark[None, None, :] * (0.78 * limb_w[:, :, None])
    # Subtle darker upper iris shadow (realistic upper-lid occlusion)
    top_sh = np.clip((-yy / r_iris - 0.15) * 0.9, 0.0, 0.45)[:, :, None]
    iris_col *= 1.0 - top_sh
    # Concentric contraction furrows
    furrow = 0.92 + 0.08 * np.sin(r * 130.0 + s2 * 1.5)
    iris_col *= furrow[:, :, None]

    # Blend sclera -> iris with soft limbal ring transition
    m_iris = 1.0 - np.clip((r - r_iris) / (r_limbus - r_iris), 0.0, 1.0)
    m_iris = m_iris * m_iris * (3.0 - 2.0 * m_iris)
    img = scl_tint * (1.0 - m_iris[:, :, None]) + iris_col * m_iris[:, :, None]
    # Dark pupil with tiny soft edge
    m_pup = 1.0 - np.clip((r - (r_pupil - 0.012)) / 0.022, 0.0, 1.0)
    img *= 1.0 - 0.985 * m_pup[:, :, None]

    Image.fromarray(np.clip(img * 255.0, 0, 255).astype(np.uint8)).save(iris_path)
    paths["iris"] = iris_path

    # 2. Velvet pile bump (512x512 tileable)
    vel_path = os.path.join(TEX_DIR, "santa_velvet_bump.png")
    vb = 0.55 * _tileable_fbm(512, 32, 4, 11, 0.58) + 0.45 * _tileable_fbm(512, 8, 3, 12, 0.5)
    vb = np.clip((vb - 0.25) / 0.5, 0.0, 1.0)
    Image.fromarray((vb * 255).astype(np.uint8)).save(vel_path)
    paths["velvet_bump"] = vel_path

    # 3. Pebbled full-grain leather bump & roughness (512x512 tileable)
    lb_path = os.path.join(TEX_DIR, "santa_leather_bump.png")
    lr_path = os.path.join(TEX_DIR, "santa_leather_rough.png")
    peb = _tileable_worley(512, 44, 31)
    fine = _tileable_fbm(512, 32, 3, 32, 0.55)
    lb = np.clip(0.78 * peb + 0.22 * fine, 0.0, 1.0)
    # Crevices slightly rougher, pebble tops slightly burnished sheen
    lr = np.clip(0.56 - 0.24 * peb + 0.08 * (fine - 0.5), 0.26, 0.62)
    Image.fromarray((lb * 255).astype(np.uint8)).save(lb_path)
    Image.fromarray((lr * 255).astype(np.uint8)).save(lr_path)
    paths["leather_bump"] = lb_path
    paths["leather_rough"] = lr_path

    # 4. Vintage woven burlap color & bump (512x512 tileable)
    bc_path = os.path.join(TEX_DIR, "santa_burlap_col.png")
    bb_path = os.path.join(TEX_DIR, "santa_burlap_bump.png")
    bsz = 512
    g = np.linspace(0, 64 * 2 * math.pi, bsz, endpoint=False, dtype=np.float32)
    gy, gx = np.meshgrid(g, g, indexing="ij")
    jit = _tileable_fbm(bsz, 16, 3, 41) * 1.4
    warp = 0.5 + 0.5 * np.cos(gx + jit)
    weft = 0.5 + 0.5 * np.cos(gy + jit.T)
    checker = ((np.floor(gx / (2 * math.pi)).astype(np.int32) + np.floor(gy / (2 * math.pi)).astype(np.int32)) & 1).astype(np.float32)
    weave = np.maximum(warp * (0.45 + 0.55 * checker), weft * (0.45 + 0.55 * (1.0 - checker)))
    mac = _tileable_fbm(bsz, 6, 4, 42)
    bb = np.clip(0.75 * weave + 0.25 * mac, 0.0, 1.0)
    base_a = np.array([0.28, 0.17, 0.075], dtype=np.float32)
    base_b = np.array([0.48, 0.31, 0.145], dtype=np.float32)
    dark_gap = np.array([0.10, 0.055, 0.022], dtype=np.float32)
    t_col = np.clip(0.6 * mac + 0.4 * checker * 0.6 + 0.15 * weave, 0.0, 1.0)[:, :, None]
    bcol = base_a * (1.0 - t_col) + base_b * t_col
    gap_m = np.clip((weave - 0.15) / 0.55, 0.0, 1.0)[:, :, None]
    bcol = dark_gap * (1.0 - gap_m) + bcol * gap_m
    Image.fromarray(np.clip(bcol * 255, 0, 255).astype(np.uint8)).save(bc_path)
    Image.fromarray((bb * 255).astype(np.uint8)).save(bb_path)
    paths["burlap_col"] = bc_path
    paths["burlap_bump"] = bb_path

    # 5. Subtle vintage tartan gift wrap (512x512)
    gw_path = os.path.join(TEX_DIR, "santa_gift_wrap_green.png")
    tarr = np.zeros((512, 512, 3), dtype=np.float32)
    tarr[:, :] = np.array([0.07, 0.24, 0.13], dtype=np.float32)
    idx = np.arange(512) % 128
    stripe_navy = (idx >= 24) & (idx < 52)
    stripe_red = (idx >= 86) & (idx < 100)
    stripe_gold = (idx >= 91) & (idx < 95)
    tarr[stripe_navy, :] = tarr[stripe_navy, :] * 0.5 + np.array([0.04, 0.09, 0.14]) * 0.5
    tarr[:, stripe_navy] = tarr[:, stripe_navy] * 0.5 + np.array([0.04, 0.09, 0.14]) * 0.5
    tarr[stripe_red, :] = tarr[stripe_red, :] * 0.45 + np.array([0.52, 0.08, 0.08]) * 0.55
    tarr[:, stripe_red] = tarr[:, stripe_red] * 0.45 + np.array([0.52, 0.08, 0.08]) * 0.55
    tarr[stripe_gold, :] = np.array([0.78, 0.62, 0.26])
    tarr[:, stripe_gold] = np.array([0.78, 0.62, 0.26])
    grain = _tileable_fbm(512, 32, 2, 55)
    tarr *= (0.94 + 0.10 * grain)[:, :, None]
    Image.fromarray(np.clip(tarr * 255, 0, 255).astype(np.uint8)).save(gw_path)
    paths["gift_wrap_green"] = gw_path

    # 6. Warm champagne-ivory gold-star gift wrap (512x512)
    gw2_path = os.path.join(TEX_DIR, "santa_gift_wrap_cream.png")
    cimg = Image.new("RGB", (512, 512), (222, 206, 176))
    draw = ImageDraw.Draw(cimg)
    for gy_i in range(0, 512, 64):
        for gx_i in range(0, 512, 64):
            cx = gx_i + (32 if (gy_i // 64) % 2 else 0) + 16
            cy = gy_i + 32
            pts = []
            for k in range(10):
                a = k * math.pi / 5.0 - math.pi / 2.0
                rad = 11 if k % 2 == 0 else 4.5
                pts.append((cx + math.cos(a) * rad, cy + math.sin(a) * rad))
            draw.polygon(pts, fill=(184, 142, 66))
    cimg.save(gw2_path)
    paths["gift_wrap_cream"] = gw2_path

    log("Generated shared procedural PBR textures.")
    return paths


def bake_face_skin_maps(
    body_obj: bpy.types.Object, lm: Dict[str, Vector]
) -> Tuple[str, str, str]:
    """Rasterize landmark-aligned blush/color & wrinkle bump maps onto MPFB2 UVMap."""
    sz = 2048
    blush_path = os.path.join(TEX_DIR, "santa_skin_blush.png")
    wrink_path = os.path.join(TEX_DIR, "santa_skin_wrinkles.png")

    deps = bpy.context.evaluated_depsgraph_get()
    ev = body_obj.evaluated_get(deps)
    mesh = ev.data
    uv_layer = mesh.uv_layers["UVMap"].data

    nose = lm["nose_tip"]
    le = lm["l_eye"]
    re = lm["r_eye"]
    le_out = lm["l_eye_out"]
    re_out = lm["r_eye_out"]
    mouth = lm["mouth_center"]
    brow_z = lm["brow_z"]
    head_c = lm["head_center"]
    ear_l = lm["ear_l"]
    ear_r = lm["ear_r"]

    # Rasterize per-vertex 3D coordinates of head/face into UV buffer via barycentric scanline
    pos_x = np.zeros((sz, sz), dtype=np.float32)
    pos_y = np.zeros((sz, sz), dtype=np.float32)
    pos_z = np.zeros((sz, sz), dtype=np.float32)
    mask = np.zeros((sz, sz), dtype=np.float32)

    body_vg = body_obj.vertex_groups.get("body")
    body_idx = body_vg.index if body_vg else -1

    for poly in mesh.polygons:
        if len(poly.loop_indices) < 3:
            continue
        v0_co = mesh.vertices[poly.vertices[0]].co
        if v0_co.z < lm["neck_z"] - 0.08:
            continue
        # Only body verts
        if body_idx >= 0:
            v0 = body_obj.data.vertices[poly.vertices[0]]
            if not any(g.group == body_idx and g.weight > 0.5 for g in v0.groups):
                continue

        # Fan triangulate polygon
        ls = poly.loop_indices
        for k in range(1, len(ls) - 1):
            l0, l1, l2 = ls[0], ls[k], ls[k + 1]
            u0, w0 = uv_layer[l0].uv
            u1, w1 = uv_layer[l1].uv
            u2, w2 = uv_layer[l2].uv
            x0, y0 = u0 * (sz - 1), (1.0 - w0) * (sz - 1)
            x1, y1 = u1 * (sz - 1), (1.0 - w1) * (sz - 1)
            x2, y2 = u2 * (sz - 1), (1.0 - w2) * (sz - 1)
            minx = max(0, int(math.floor(min(x0, x1, x2))))
            maxx = min(sz - 1, int(math.ceil(max(x0, x1, x2))))
            miny = max(0, int(math.floor(min(y0, y1, y2))))
            maxy = min(sz - 1, int(math.ceil(max(y0, y1, y2))))
            if maxx < minx or maxy < miny:
                continue
            denom = (y1 - y2) * (x0 - x2) + (x2 - x1) * (y0 - y2)
            if abs(denom) < 1e-6:
                continue
            inv_d = 1.0 / denom
            xs = np.arange(minx, maxx + 1, dtype=np.float32)[None, :]
            ys = np.arange(miny, maxy + 1, dtype=np.float32)[:, None]
            a = ((y1 - y2) * (xs - x2) + (x2 - x1) * (ys - y2)) * inv_d
            b = ((y2 - y0) * (xs - x2) + (x0 - x2) * (ys - y2)) * inv_d
            c = 1.0 - a - b
            inside = (a >= -0.02) & (b >= -0.02) & (c >= -0.02)
            if not np.any(inside):
                continue
            p0 = mesh.vertices[mesh.loops[l0].vertex_index].co
            p1 = mesh.vertices[mesh.loops[l1].vertex_index].co
            p2 = mesh.vertices[mesh.loops[l2].vertex_index].co
            sub_m = mask[miny : maxy + 1, minx : maxx + 1]
            pos_x[miny : maxy + 1, minx : maxx + 1] = np.where(
                inside, a * p0.x + b * p1.x + c * p2.x, pos_x[miny : maxy + 1, minx : maxx + 1]
            )
            pos_y[miny : maxy + 1, minx : maxx + 1] = np.where(
                inside, a * p0.y + b * p1.y + c * p2.y, pos_y[miny : maxy + 1, minx : maxx + 1]
            )
            pos_z[miny : maxy + 1, minx : maxx + 1] = np.where(
                inside, a * p0.z + b * p1.z + c * p2.z, pos_z[miny : maxy + 1, minx : maxx + 1]
            )
            mask[miny : maxy + 1, minx : maxx + 1] = np.where(inside, 1.0, sub_m)

    # Multi-scale organic skin noise
    n_low = _tileable_fbm(sz, 16, 4, 101, 0.55)
    n_mid = _tileable_fbm(sz, 64, 3, 102, 0.55)
    n_hi = _tileable_fbm(sz, 256, 2, 103, 0.55)

    # Warm fair healthy rosy-peach elderly skin base (sRGB — rich under AgX, never pale chalk)
    base = np.zeros((sz, sz, 3), dtype=np.float32)
    base[:, :, 0] = 0.805
    base[:, :, 1] = 0.605
    base[:, :, 2] = 0.495

    # Natural subtle skin mottling & warm elderly vitality
    base[:, :, 0] += (n_low - 0.5) * 0.060 + (n_mid - 0.5) * 0.030
    base[:, :, 1] += (n_low - 0.5) * 0.050 + (n_mid - 0.5) * 0.026
    base[:, :, 2] += (n_low - 0.5) * 0.044 + (n_mid - 0.5) * 0.022

    ax = np.abs(pos_x)
    # Front-facing weight (avoid painting blush onto back of head)
    front_w = np.clip((-pos_y + head_c.y - 0.01) / 0.08, 0.0, 1.0)

    # Rosy apple-cheek blush (classic cozy winter-air warmth, organic not clown!)
    ck_x = 0.041
    ck_z = nose.z + 0.008
    ck_y = nose.y + 0.024
    d_cheek = np.sqrt(((ax - ck_x) / 0.030) ** 2 + ((pos_z - ck_z) / 0.022) ** 2 + ((pos_y - ck_y) / 0.034) ** 2)
    blush_cheek = np.exp(-d_cheek * d_cheek * 1.15) * (0.72 + 0.45 * n_mid) * front_w

    # Rosy nose tip & alae
    d_nose = np.sqrt((ax / 0.020) ** 2 + ((pos_z - (nose.z + 0.002)) / 0.015) ** 2 + ((pos_y - nose.y) / 0.020) ** 2)
    blush_nose = np.exp(-d_nose * d_nose * 1.35) * (0.76 + 0.35 * n_mid) * front_w

    # Subtle warmth across nose bridge & ears
    d_bridge = np.sqrt((ax / 0.016) ** 2 + ((pos_z - (nose.z + 0.022)) / 0.016) ** 2) * (1.0 + 2.0 * (1.0 - front_w))
    blush_bridge = np.exp(-d_bridge * d_bridge) * 0.28 * front_w
    d_ear_l = np.sqrt(((pos_x - ear_l.x) / 0.026) ** 2 + ((pos_y - ear_l.y) / 0.028) ** 2 + ((pos_z - ear_l.z) / 0.034) ** 2)
    d_ear_r = np.sqrt(((pos_x - ear_r.x) / 0.026) ** 2 + ((pos_y - ear_r.y) / 0.028) ** 2 + ((pos_z - ear_r.z) / 0.034) ** 2)
    blush_ears = np.maximum(np.exp(-d_ear_l * d_ear_l), np.exp(-d_ear_r * d_ear_r)) * 0.42

    rosy_col = np.array([0.74, 0.26, 0.21], dtype=np.float32)
    rosy_w = np.clip(0.48 * blush_cheek + 0.50 * blush_nose + 0.20 * blush_bridge + 0.30 * blush_ears, 0.0, 0.62)
    base = base * (1.0 - rosy_w[:, :, None]) + rosy_col[None, None, :] * rosy_w[:, :, None]

    # Slightly warmer golden-peach forehead
    fh_w = np.clip((pos_z - brow_z) / 0.045, 0.0, 1.0) * front_w * 0.20
    base[:, :, 0] += 0.025 * fh_w
    base[:, :, 1] += 0.012 * fh_w
    base[:, :, 2] -= 0.022 * fh_w

    # Soft subtle upper-eyelid crease & lash-line shadow (adds twinkle & depth!)
    ey_x = abs(le.x)
    ey_z = le.z
    d_eye_ring = np.sqrt(((ax - ey_x) / 0.019) ** 2 + ((pos_z - (ey_z + 0.002)) / 0.011) ** 2)
    lid_w = np.exp(-d_eye_ring * d_eye_ring * 1.4) * front_w
    base[:, :, 0] -= 0.095 * lid_w
    base[:, :, 1] -= 0.105 * lid_w
    base[:, :, 2] -= 0.092 * lid_w

    # Warm gentle tear-trough / lower eye-bag shading
    d_bag = np.sqrt(((ax - ey_x) / 0.020) ** 2 + ((pos_z - (ey_z - 0.011)) / 0.006) ** 2)
    bag_w = np.exp(-d_bag * d_bag * 1.6) * front_w * 0.08
    base[:, :, 0] -= 0.05 * bag_w
    base[:, :, 1] -= 0.07 * bag_w
    base[:, :, 2] -= 0.03 * bag_w

    # Very subtle warm rosy natural lips (so lower lip peeking under mustache looks alive!)
    d_lip = np.sqrt((ax / 0.028) ** 2 + ((pos_z - mouth.z) / 0.010) ** 2 + ((pos_y - mouth.y) / 0.018) ** 2)
    lip_w = np.exp(-d_lip * d_lip * 1.9) * front_w * 0.70
    lip_col = np.array([0.62, 0.25, 0.23], dtype=np.float32)
    base = base * (1.0 - lip_w[:, :, None]) + lip_col[None, None, :] * lip_w[:, :, None]

    # Subtle dark warm nostril shading beneath nose alae
    d_nost = np.sqrt(((ax - 0.0085) / 0.0055) ** 2 + ((pos_z - (nose.z - 0.0045)) / 0.0038) ** 2 + ((pos_y - (nose.y + 0.007)) / 0.007) ** 2)
    nost_w = np.exp(-d_nost * d_nost * 2.0) * front_w * 0.48
    base *= 1.0 - nost_w[:, :, None]

    # Subtle dark lash-root margin right around eye aperture for expressive definition
    d_lash = np.sqrt(((ax - ey_x) / 0.0155) ** 2 + ((pos_z - (ey_z + 0.0005)) / 0.0058) ** 2 + ((pos_y - (le.y - 0.016)) / 0.008) ** 2)
    lash_w = np.exp(-d_lash * d_lash * 2.2) * front_w * 0.36
    base *= 1.0 - lash_w[:, :, None]

    # Subtle elderly warm freckles/sun-spots across cheeks & nose bridge
    spot_mask = np.clip((n_mid - 0.69) * 8.0, 0.0, 1.0) * np.clip(blush_cheek + blush_nose + 0.25 * fh_w, 0.0, 1.0) * 0.16
    spot_col = np.array([0.52, 0.34, 0.23], dtype=np.float32)
    base = base * (1.0 - spot_mask[:, :, None]) + spot_col[None, None, :] * spot_mask[:, :, None]

    # Subtle warm darker beard-root skin shadow beneath jaw/chin/lower cheeks
    d_jaw = np.clip((nose.z - 0.018 - pos_z) / 0.045, 0.0, 1.0) * np.clip((0.082 - ax) / 0.03, 0.0, 1.0)
    base *= 1.0 - 0.08 * d_jaw[:, :, None]

    # Keep unmapped pixels neutral warm skin
    neutral = np.array([0.78, 0.58, 0.48], dtype=np.float32)
    base = neutral[None, None, :] * (1.0 - mask[:, :, None]) + base * mask[:, :, None]

    # Build spatially varying roughness map (oilier/fresher nose tip, brow, lips; softer matte cheeks)
    rough = np.full((sz, sz), 0.48, dtype=np.float32)
    rough -= 0.14 * blush_nose
    rough -= 0.10 * lip_w
    rough -= 0.07 * blush_bridge
    rough -= 0.05 * fh_w
    rough += (n_hi - 0.5) * 0.06
    rough = np.clip(0.48 * (1.0 - mask) + rough * mask, 0.26, 0.62)
    rough_path = os.path.join(TEX_DIR, "santa_skin_rough.png")
    Image.fromarray((rough * 255.0).astype(np.uint8)).filter(ImageFilter.GaussianBlur(radius=1.0)).save(rough_path)

    b_img = Image.fromarray(np.clip(base * 255.0, 0, 255).astype(np.uint8))
    b_img = b_img.filter(ImageFilter.GaussianBlur(radius=1.4))
    b_img.save(blush_path)

    # --- Wrinkle & pore bump map (0.5 = flat, <0.5 = crease) ---
    bump = np.full((sz, sz), 0.5, dtype=np.float32)
    # Fine skin pores across nose & cheeks & forehead
    pore_zone = np.clip(blush_cheek * 1.4 + blush_nose * 1.8 + fh_w * 1.2 + 0.3, 0.0, 1.0) * front_w
    bump += (n_hi - 0.5) * 0.14 * pore_zone

    # Crow's-feet laugh lines fanning from outer eye corners
    dx_c = ax - (abs(le_out.x) + 0.002)
    dz_c = pos_z - (le_out.z - 0.001)
    r_c = np.sqrt(dx_c * dx_c + dz_c * dz_c)
    ang_c = np.arctan2(dz_c, np.maximum(dx_c, 1e-4))
    cf_env = (
        np.clip((dx_c + 0.002) / 0.008, 0.0, 1.0)
        * np.exp(-((r_c - 0.014) / 0.014) ** 2)
        * np.exp(-(ang_c / 0.72) ** 2)
        * front_w
    )
    cf_wave = np.sin(ang_c * 9.5 + n_mid * 1.4)
    cf_crease = np.clip(-cf_wave, 0.0, 1.0) ** 2.2
    bump -= 0.28 * cf_env * cf_crease

    # Gentle horizontal forehead expression lines
    fh_env = (
        np.clip((pos_z - (brow_z + 0.008)) / 0.012, 0.0, 1.0)
        * np.clip(((brow_z + 0.056) - pos_z) / 0.016, 0.0, 1.0)
        * np.exp(-(ax / 0.058) ** 2.4)
        * front_w
    )
    fh_wave = np.sin((pos_z - brow_z) * 420.0 + np.cos(ax * 48.0) * 0.65 + n_mid * 1.2)
    bump -= 0.20 * fh_env * (np.clip(-fh_wave, 0.0, 1.0) ** 2.6)

    # Under-eye Duchenne smile crinkles
    ue_env = np.exp(-((ax - ey_x) / 0.018) ** 2) * np.exp(-((pos_z - (ey_z - 0.009)) / 0.0065) ** 2) * front_w
    ue_wave = np.sin((pos_z - ey_z) * 780.0 + n_mid * 1.1)
    bump -= 0.16 * ue_env * (np.clip(-ue_wave, 0.0, 1.0) ** 2.4)

    # Warm nasolabial smile folds curving from nose alae to mouth corners
    nl_t = np.clip((nose.z + 0.004 - pos_z) / 0.036, 0.0, 1.0)
    nl_target_x = 0.017 + 0.022 * (nl_t ** 0.85)
    nl_dist = np.abs(ax - nl_target_x)
    nl_env = np.exp(-(nl_dist / 0.0038) ** 2) * np.sin(nl_t * math.pi) * front_w
    bump -= 0.22 * nl_env

    # Subtle glabella laugh creases between brows
    gl_env = np.exp(-((ax - 0.006) / 0.005) ** 2) * np.exp(-((pos_z - (brow_z + 0.004)) / 0.011) ** 2) * front_w
    bump -= 0.12 * gl_env

    bump = 0.5 * (1.0 - mask) + bump * mask
    w_img = Image.fromarray(np.clip(bump * 255.0, 0, 255).astype(np.uint8))
    w_img = w_img.filter(ImageFilter.GaussianBlur(radius=1.4))
    w_img.save(wrink_path)
    log("Baked landmark-aligned 2048x2048 face skin blush, rough & wrinkle bump maps.")
    return blush_path, wrink_path, rough_path


# ---------------------------------------------------------------------------
# Materials (all AgX calibrated, realistic Cycles + Material Preview)
# ---------------------------------------------------------------------------
def build_materials(tex: Dict[str, str]) -> Dict[str, bpy.types.Material]:
    mats: Dict[str, bpy.types.Material] = {}

    # 1. Deep burgundy-crimson heirloom velvet (coat & hat)
    def make_velvet(name: str, base_col, edge_col, sheen_col, dark_col, rough=0.68):
        m = bpy.data.materials.new(name)
        m.use_nodes = True
        nt = m.node_tree
        nt.nodes.clear()
        out = nt.nodes.new("ShaderNodeOutputMaterial")
        bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
        nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])

        tc = nt.nodes.new("ShaderNodeTexCoord")
        mp = nt.nodes.new("ShaderNodeMapping")
        mp.inputs["Scale"].default_value = (14.0, 14.0, 14.0)
        nt.links.new(tc.outputs["Object"], mp.inputs["Vector"])

        img = nt.nodes.new("ShaderNodeTexImage")
        img.image = load_image_cached(tex["velvet_bump"], "Non-Color")
        img.projection = "BOX"
        img.projection_blend = 0.25
        nt.links.new(mp.outputs["Vector"], img.inputs["Vector"])

        # Macro subtle velvet crush variation
        noise_n = nt.nodes.new("ShaderNodeTexNoise")
        noise_n.inputs["Scale"].default_value = 9.0
        noise_n.inputs["Detail"].default_value = 5.0
        noise_n.inputs["Roughness"].default_value = 0.6
        nt.links.new(tc.outputs["Object"], noise_n.inputs["Vector"])

        lw = nt.nodes.new("ShaderNodeLayerWeight")
        lw.inputs["Blend"].default_value = 0.42

        ao = nt.nodes.new("ShaderNodeAmbientOcclusion")
        ao.samples = 4
        ao.inputs["Distance"].default_value = 0.09

        mix_crush = nt.nodes.new("ShaderNodeMix")
        mix_crush.data_type = "RGBA"
        mix_crush.inputs["A"].default_value = (*dark_col, 1.0)
        mix_crush.inputs["B"].default_value = (*base_col, 1.0)
        nt.links.new(noise_n.outputs["Fac"], mix_crush.inputs["Factor"])

        mix_edge = nt.nodes.new("ShaderNodeMix")
        mix_edge.data_type = "RGBA"
        mix_edge.inputs["B"].default_value = (*edge_col, 1.0)
        nt.links.new(lw.outputs["Facing"], mix_edge.inputs["Factor"])
        nt.links.new(mix_crush.outputs["Result"], mix_edge.inputs["A"])

        mix_ao = nt.nodes.new("ShaderNodeMix")
        mix_ao.data_type = "RGBA"
        mix_ao.blend_type = "MULTIPLY"
        mix_ao.inputs["Factor"].default_value = 0.55
        nt.links.new(mix_edge.outputs["Result"], mix_ao.inputs["A"])
        nt.links.new(ao.outputs["AO"], mix_ao.inputs["B"])

        nt.links.new(mix_ao.outputs["Result"], bsdf.inputs["Base Color"])
        bsdf.inputs["Roughness"].default_value = rough
        bsdf.inputs["Specular IOR Level"].default_value = 0.09
        if "Sheen Weight" in bsdf.inputs:
            bsdf.inputs["Sheen Weight"].default_value = 0.72
            bsdf.inputs["Sheen Roughness"].default_value = 0.42
            bsdf.inputs["Sheen Tint"].default_value = (*sheen_col, 1.0)

        bump = nt.nodes.new("ShaderNodeBump")
        bump.inputs["Strength"].default_value = 0.22
        bump.inputs["Distance"].default_value = 0.0020
        nt.links.new(img.outputs["Color"], bump.inputs["Height"])
        nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])
        return m

    mats["velvet_coat"] = make_velvet(
        "Santa_Velvet_Coat",
        base_col=(0.145, 0.006, 0.009),
        edge_col=(0.34, 0.022, 0.020),
        sheen_col=(0.52, 0.070, 0.060),
        dark_col=(0.048, 0.002, 0.003),
        rough=0.72,
    )
    mats["velvet_trousers"] = make_velvet(
        "Santa_Velvet_Trousers",
        base_col=(0.105, 0.005, 0.008),
        edge_col=(0.24, 0.016, 0.016),
        sheen_col=(0.40, 0.055, 0.048),
        dark_col=(0.036, 0.001, 0.002),
        rough=0.76,
    )
    mats["coat_lining"] = make_velvet(
        "Santa_Coat_Lining",
        base_col=(0.09, 0.008, 0.012),
        edge_col=(0.18, 0.018, 0.022),
        sheen_col=(0.45, 0.12, 0.12),
        dark_col=(0.04, 0.004, 0.006),
        rough=0.55,
    )

    # 2. Subtle antique-gold woven brocade braid piping
    m_braid = bpy.data.materials.new("Santa_Gold_Brocade")
    m_braid.use_nodes = True
    nt = m_braid.node_tree
    bsdf = nt.nodes["Principled BSDF"]
    bsdf.inputs["Base Color"].default_value = (0.68, 0.49, 0.18, 1.0)
    bsdf.inputs["Metallic"].default_value = 0.72
    bsdf.inputs["Roughness"].default_value = 0.36
    tc = nt.nodes.new("ShaderNodeTexCoord")
    wn = nt.nodes.new("ShaderNodeTexWave")
    wn.inputs["Scale"].default_value = 45.0
    wn.inputs["Distortion"].default_value = 2.0
    nt.links.new(tc.outputs["Object"], wn.inputs["Vector"])
    bp = nt.nodes.new("ShaderNodeBump")
    bp.inputs["Strength"].default_value = 0.28
    bp.inputs["Distance"].default_value = 0.0015
    nt.links.new(wn.outputs["Fac"], bp.inputs["Height"])
    nt.links.new(bp.outputs["Normal"], bsdf.inputs["Normal"])
    mats["gold_braid"] = m_braid

    # 3. Plush ivory-white shearling fur trim (base + tufts)
    m_fur = bpy.data.materials.new("Santa_Shearling_Fur")
    m_fur.use_nodes = True
    nt = m_fur.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    tc = nt.nodes.new("ShaderNodeTexCoord")
    ao = nt.nodes.new("ShaderNodeAmbientOcclusion")
    ao.samples = 4
    ao.inputs["Distance"].default_value = 0.045
    nn = nt.nodes.new("ShaderNodeTexNoise")
    nn.inputs["Scale"].default_value = 65.0
    nn.inputs["Detail"].default_value = 8.0
    nn.inputs["Roughness"].default_value = 0.72
    nt.links.new(tc.outputs["Object"], nn.inputs["Vector"])
    vor = nt.nodes.new("ShaderNodeTexVoronoi")
    vor.inputs["Scale"].default_value = 95.0
    nt.links.new(tc.outputs["Object"], vor.inputs["Vector"])

    # Warm cream crevices -> luminous soft ivory tips (calibrated under AgX, never clipped white!)
    mix_col = nt.nodes.new("ShaderNodeMix")
    mix_col.data_type = "RGBA"
    mix_col.inputs["A"].default_value = (0.34, 0.31, 0.27, 1.0)
    mix_col.inputs["B"].default_value = (0.78, 0.74, 0.68, 1.0)
    nt.links.new(ao.outputs["AO"], mix_col.inputs["Factor"])

    nt.links.new(mix_col.outputs["Result"], bsdf.inputs["Base Color"])
    bsdf.inputs["Roughness"].default_value = 0.88
    bsdf.inputs["Specular IOR Level"].default_value = 0.06
    if "Sheen Weight" in bsdf.inputs:
        bsdf.inputs["Sheen Weight"].default_value = 0.85
        bsdf.inputs["Sheen Roughness"].default_value = 0.56
        bsdf.inputs["Sheen Tint"].default_value = (0.86, 0.82, 0.75, 1.0)
    if "Subsurface Weight" in bsdf.inputs:
        bsdf.inputs["Subsurface Weight"].default_value = 0.16
        bsdf.inputs["Subsurface Scale"].default_value = 0.012

    mix_b = nt.nodes.new("ShaderNodeMath")
    mix_b.operation = "MULTIPLY_ADD"
    mix_b.inputs[1].default_value = 0.6
    nt.links.new(nn.outputs["Fac"], mix_b.inputs[0])
    nt.links.new(vor.outputs["Distance"], mix_b.inputs[2])
    bp = nt.nodes.new("ShaderNodeBump")
    bp.inputs["Strength"].default_value = 0.45
    bp.inputs["Distance"].default_value = 0.004
    nt.links.new(mix_b.outputs["Value"], bp.inputs["Height"])
    nt.links.new(bp.outputs["Normal"], bsdf.inputs["Normal"])
    mats["fur"] = m_fur

    # 4. Silky silver-white curly beard / mustache / hair (strands with longitudinal fibers)
    def make_hair_mat(name: str, root_col, mid_col, tip_col, rough=0.46, ao_dist=0.040):
        m = bpy.data.materials.new(name)
        m.use_nodes = True
        nt = m.node_tree
        nt.nodes.clear()
        out = nt.nodes.new("ShaderNodeOutputMaterial")
        bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
        nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])

        uv = nt.nodes.new("ShaderNodeUVMap")
        uv.uv_map = "UVMap"
        sep = nt.nodes.new("ShaderNodeSeparateXYZ")
        nt.links.new(uv.outputs["UV"], sep.inputs["Vector"])

        attr = nt.nodes.new("ShaderNodeAttribute")
        attr.attribute_name = "strand_id"

        ao = nt.nodes.new("ShaderNodeAmbientOcclusion")
        ao.samples = 4
        ao.inputs["Distance"].default_value = ao_dist

        # Stretched longitudinal hair-fiber noise along V (root-to-tip) so each lock reads as silky individual hairs!
        comb = nt.nodes.new("ShaderNodeCombineXYZ")
        mul_u = nt.nodes.new("ShaderNodeMath")
        mul_u.operation = "MULTIPLY"
        mul_u.inputs[1].default_value = 52.0
        mul_v = nt.nodes.new("ShaderNodeMath")
        mul_v.operation = "MULTIPLY"
        mul_v.inputs[1].default_value = 2.0
        nt.links.new(sep.outputs["X"], mul_u.inputs[0])
        nt.links.new(sep.outputs["Y"], mul_v.inputs[0])
        nt.links.new(mul_u.outputs["Value"], comb.inputs["X"])
        nt.links.new(mul_v.outputs["Value"], comb.inputs["Y"])
        nt.links.new(attr.outputs["Fac"], comb.inputs["Z"])

        fn = nt.nodes.new("ShaderNodeTexNoise")
        fn.inputs["Scale"].default_value = 1.0
        fn.inputs["Detail"].default_value = 5.0
        fn.inputs["Roughness"].default_value = 0.65
        nt.links.new(comb.outputs["Vector"], fn.inputs["Vector"])

        # Color ramp root -> mid -> tip
        ramp = nt.nodes.new("ShaderNodeValToRGB")
        elts = ramp.color_ramp.elements
        elts[0].position = 0.0
        elts[0].color = (*root_col, 1.0)
        e_mid = elts.new(0.45)
        e_mid.color = (*mid_col, 1.0)
        elts[1].position = 1.0
        elts[1].color = (*tip_col, 1.0)
        nt.links.new(sep.outputs["Y"], ramp.inputs["Fac"])

        # Per-strand subtle silver/warm-ivory modulation
        mix_var = nt.nodes.new("ShaderNodeMix")
        mix_var.data_type = "RGBA"
        mix_var.blend_type = "MULTIPLY"
        mix_var.inputs["Factor"].default_value = 0.22
        var_ramp = nt.nodes.new("ShaderNodeValToRGB")
        var_ramp.color_ramp.elements[0].color = (0.76, 0.78, 0.82, 1.0)  # cool silver lock
        var_ramp.color_ramp.elements[1].color = (1.00, 0.97, 0.91, 1.0)  # warm ivory lock
        nt.links.new(attr.outputs["Fac"], var_ramp.inputs["Fac"])
        nt.links.new(ramp.outputs["Color"], mix_var.inputs["A"])
        nt.links.new(var_ramp.outputs["Color"], mix_var.inputs["B"])

        # Subtle micro-fiber brightness striations
        mix_str = nt.nodes.new("ShaderNodeMix")
        mix_str.data_type = "RGBA"
        mix_str.blend_type = "MULTIPLY"
        mix_str.inputs["Factor"].default_value = 0.28
        nt.links.new(mix_var.outputs["Result"], mix_str.inputs["A"])
        nt.links.new(fn.outputs["Fac"], mix_str.inputs["B"])

        # AO crevice depth (warm grey-taupe shadow, never flat white blob!)
        mix_ao = nt.nodes.new("ShaderNodeMix")
        mix_ao.data_type = "RGBA"
        mix_ao.blend_type = "MULTIPLY"
        mix_ao.inputs["Factor"].default_value = 0.62
        ao_ramp = nt.nodes.new("ShaderNodeValToRGB")
        ao_ramp.color_ramp.elements[0].position = 0.15
        ao_ramp.color_ramp.elements[0].color = (0.42, 0.41, 0.43, 1.0)
        ao_ramp.color_ramp.elements[1].position = 0.92
        ao_ramp.color_ramp.elements[1].color = (1.0, 1.0, 1.0, 1.0)
        nt.links.new(ao.outputs["AO"], ao_ramp.inputs["Fac"])
        nt.links.new(mix_str.outputs["Result"], mix_ao.inputs["A"])
        nt.links.new(ao_ramp.outputs["Color"], mix_ao.inputs["B"])

        nt.links.new(mix_ao.outputs["Result"], bsdf.inputs["Base Color"])
        bsdf.inputs["Roughness"].default_value = rough
        bsdf.inputs["Specular IOR Level"].default_value = 0.36
        if "Sheen Weight" in bsdf.inputs:
            bsdf.inputs["Sheen Weight"].default_value = 0.72
            bsdf.inputs["Sheen Roughness"].default_value = 0.40
            bsdf.inputs["Sheen Tint"].default_value = (0.98, 0.96, 0.92, 1.0)
        if "Subsurface Weight" in bsdf.inputs:
            bsdf.inputs["Subsurface Weight"].default_value = 0.20
            bsdf.inputs["Subsurface Scale"].default_value = 0.008

        bp = nt.nodes.new("ShaderNodeBump")
        bp.inputs["Strength"].default_value = 0.78
        bp.inputs["Distance"].default_value = 0.0024
        nt.links.new(fn.outputs["Fac"], bp.inputs["Height"])
        nt.links.new(bp.outputs["Normal"], bsdf.inputs["Normal"])
        return m

    mats["beard"] = make_hair_mat(
        "Santa_Beard_Hair",
        root_col=(0.48, 0.47, 0.46),
        mid_col=(0.74, 0.72, 0.68),
        tip_col=(0.84, 0.82, 0.78),
        rough=0.44,
        ao_dist=0.044,
    )
    mats["beard_core"] = make_hair_mat(
        "Santa_Beard_Core",
        root_col=(0.50, 0.48, 0.46),
        mid_col=(0.66, 0.64, 0.60),
        tip_col=(0.74, 0.72, 0.68),
        rough=0.68,
        ao_dist=0.050,
    )
    mats["eyelash"] = make_hair_mat(
        "Santa_Eyelash",
        root_col=(0.24, 0.21, 0.19),
        mid_col=(0.36, 0.33, 0.30),
        tip_col=(0.52, 0.49, 0.46),
        rough=0.48,
        ao_dist=0.010,
    )

    # 5. Pebbled black leather (belt, boots, gloves)
    def make_leather(name: str, col_a, col_b, scale=18.0, bump_str=0.30, rough_shift=0.0):
        m = bpy.data.materials.new(name)
        m.use_nodes = True
        nt = m.node_tree
        nt.nodes.clear()
        out = nt.nodes.new("ShaderNodeOutputMaterial")
        bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
        nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
        tc = nt.nodes.new("ShaderNodeTexCoord")
        mp = nt.nodes.new("ShaderNodeMapping")
        mp.inputs["Scale"].default_value = (scale, scale, scale)
        nt.links.new(tc.outputs["Object"], mp.inputs["Vector"])

        ib = nt.nodes.new("ShaderNodeTexImage")
        ib.image = load_image_cached(tex["leather_bump"], "Non-Color")
        ib.projection = "BOX"
        ib.projection_blend = 0.2
        nt.links.new(mp.outputs["Vector"], ib.inputs["Vector"])

        ir = nt.nodes.new("ShaderNodeTexImage")
        ir.image = load_image_cached(tex["leather_rough"], "Non-Color")
        ir.projection = "BOX"
        ir.projection_blend = 0.2
        nt.links.new(mp.outputs["Vector"], ir.inputs["Vector"])

        mix_c = nt.nodes.new("ShaderNodeMix")
        mix_c.data_type = "RGBA"
        mix_c.inputs["A"].default_value = (*col_a, 1.0)
        mix_c.inputs["B"].default_value = (*col_b, 1.0)
        nt.links.new(ib.outputs["Color"], mix_c.inputs["Factor"])
        nt.links.new(mix_c.outputs["Result"], bsdf.inputs["Base Color"])

        add_r = nt.nodes.new("ShaderNodeMath")
        add_r.operation = "ADD"
        add_r.use_clamp = True
        add_r.inputs[1].default_value = rough_shift
        nt.links.new(ir.outputs["Color"], add_r.inputs[0])
        nt.links.new(add_r.outputs["Value"], bsdf.inputs["Roughness"])

        bsdf.inputs["Specular IOR Level"].default_value = 0.48
        if "Coat Weight" in bsdf.inputs:
            bsdf.inputs["Coat Weight"].default_value = 0.14
            bsdf.inputs["Coat Roughness"].default_value = 0.28

        bp = nt.nodes.new("ShaderNodeBump")
        bp.inputs["Strength"].default_value = bump_str
        bp.inputs["Distance"].default_value = 0.0014
        nt.links.new(ib.outputs["Color"], bp.inputs["Height"])
        nt.links.new(bp.outputs["Normal"], bsdf.inputs["Normal"])
        return m

    mats["leather_belt"] = make_leather(
        "Santa_Leather_Belt", (0.006, 0.005, 0.005), (0.022, 0.018, 0.016), scale=28.0, bump_str=0.58
    )
    mats["leather_boot"] = make_leather(
        "Santa_Leather_Boot", (0.005, 0.005, 0.005), (0.017, 0.015, 0.014), scale=20.0, bump_str=0.34, rough_shift=-0.04
    )
    mats["leather_glove"] = make_leather(
        "Santa_Leather_Glove", (0.008, 0.007, 0.006), (0.022, 0.019, 0.017), scale=38.0, bump_str=0.24, rough_shift=0.04
    )

    m_sole = bpy.data.materials.new("Santa_Boot_Sole")
    m_sole.use_nodes = True
    bsdf = m_sole.node_tree.nodes["Principled BSDF"]
    bsdf.inputs["Base Color"].default_value = (0.032, 0.026, 0.022, 1.0)
    bsdf.inputs["Roughness"].default_value = 0.78
    mats["boot_sole"] = m_sole

    # 6. Brushed antique brass (buckle, eyelets, boot buckles, glasses wire)
    m_brass = bpy.data.materials.new("Santa_Antique_Brass")
    m_brass.use_nodes = True
    nt = m_brass.node_tree
    bsdf = nt.nodes["Principled BSDF"]
    ao = nt.nodes.new("ShaderNodeAmbientOcclusion")
    ao.inputs["Distance"].default_value = 0.025
    tc = nt.nodes.new("ShaderNodeTexCoord")
    nn = nt.nodes.new("ShaderNodeTexNoise")
    nn.inputs["Scale"].default_value = 140.0
    nn.inputs["Detail"].default_value = 6.0
    nt.links.new(tc.outputs["Object"], nn.inputs["Vector"])
    mix_c = nt.nodes.new("ShaderNodeMix")
    mix_c.data_type = "RGBA"
    mix_c.inputs["A"].default_value = (0.36, 0.25, 0.09, 1.0)
    mix_c.inputs["B"].default_value = (0.82, 0.63, 0.26, 1.0)
    nt.links.new(ao.outputs["AO"], mix_c.inputs["Factor"])
    nt.links.new(mix_c.outputs["Result"], bsdf.inputs["Base Color"])
    bsdf.inputs["Metallic"].default_value = 1.0
    mr = nt.nodes.new("ShaderNodeMapRange")
    mr.inputs["To Min"].default_value = 0.19
    mr.inputs["To Max"].default_value = 0.34
    nt.links.new(nn.outputs["Fac"], mr.inputs["Value"])
    nt.links.new(mr.outputs["Result"], bsdf.inputs["Roughness"])
    bp = nt.nodes.new("ShaderNodeBump")
    bp.inputs["Strength"].default_value = 0.06
    bp.inputs["Distance"].default_value = 0.0006
    nt.links.new(nn.outputs["Fac"], bp.inputs["Height"])
    nt.links.new(bp.outputs["Normal"], bsdf.inputs["Normal"])
    mats["brass"] = m_brass

    # 7. Clear optical glass lens (shadow-transparent so eyes stay bright!)
    m_glass = bpy.data.materials.new("Santa_Spectacle_Glass")
    m_glass.use_nodes = True
    nt = m_glass.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    mix_s = nt.nodes.new("ShaderNodeMixShader")
    trans = nt.nodes.new("ShaderNodeBsdfTransparent")
    trans.inputs["Color"].default_value = (0.99, 0.995, 1.0, 1.0)
    gloss = nt.nodes.new("ShaderNodeBsdfGlossy")
    gloss.inputs["Color"].default_value = (1.0, 1.0, 1.0, 1.0)
    gloss.inputs["Roughness"].default_value = 0.015
    fres = nt.nodes.new("ShaderNodeFresnel")
    fres.inputs["IOR"].default_value = 1.48
    mul = nt.nodes.new("ShaderNodeMath")
    mul.operation = "MULTIPLY"
    mul.inputs[1].default_value = 0.14
    nt.links.new(fres.outputs["Fac"], mul.inputs[0])
    lp = nt.nodes.new("ShaderNodeLightPath")
    mix_sh = nt.nodes.new("ShaderNodeMixShader")
    nt.links.new(mul.outputs["Value"], mix_s.inputs["Fac"])
    nt.links.new(trans.outputs["BSDF"], mix_s.inputs[1])
    nt.links.new(gloss.outputs["BSDF"], mix_s.inputs[2])
    nt.links.new(lp.outputs["Is Shadow Ray"], mix_sh.inputs["Fac"])
    nt.links.new(mix_s.outputs["Shader"], mix_sh.inputs[1])
    nt.links.new(trans.outputs["BSDF"], mix_sh.inputs[2])
    nt.links.new(mix_sh.outputs["Shader"], out.inputs["Surface"])
    m_glass.surface_render_method = "BLENDED" if hasattr(m_glass, "surface_render_method") else "DITHERED"
    mats["glass"] = m_glass

    # 8. Cornea (crisp eye twinkle catchlight, shadow-transparent)
    m_corn = bpy.data.materials.new("Santa_Eye_Cornea")
    m_corn.use_nodes = True
    nt = m_corn.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    trans = nt.nodes.new("ShaderNodeBsdfTransparent")
    gloss = nt.nodes.new("ShaderNodeBsdfGlossy")
    gloss.inputs["Roughness"].default_value = 0.008
    fres = nt.nodes.new("ShaderNodeFresnel")
    fres.inputs["IOR"].default_value = 1.38
    mul = nt.nodes.new("ShaderNodeMath")
    mul.operation = "MULTIPLY"
    mul.inputs[1].default_value = 0.28
    nt.links.new(fres.outputs["Fac"], mul.inputs[0])
    mix_s = nt.nodes.new("ShaderNodeMixShader")
    nt.links.new(mul.outputs["Value"], mix_s.inputs["Fac"])
    nt.links.new(trans.outputs["BSDF"], mix_s.inputs[1])
    nt.links.new(gloss.outputs["BSDF"], mix_s.inputs[2])
    lp = nt.nodes.new("ShaderNodeLightPath")
    mix_sh = nt.nodes.new("ShaderNodeMixShader")
    nt.links.new(lp.outputs["Is Shadow Ray"], mix_sh.inputs["Fac"])
    nt.links.new(mix_s.outputs["Shader"], mix_sh.inputs[1])
    nt.links.new(trans.outputs["BSDF"], mix_sh.inputs[2])
    nt.links.new(mix_sh.outputs["Shader"], out.inputs["Surface"])
    if hasattr(m_corn, "surface_render_method"):
        m_corn.surface_render_method = "BLENDED"
    mats["cornea"] = m_corn

    # 9. Inner eyeball (iris + sclera texture)
    m_eye = bpy.data.materials.new("Santa_Eye_Iris")
    m_eye.use_nodes = True
    nt = m_eye.node_tree
    bsdf = nt.nodes["Principled BSDF"]
    ti = nt.nodes.new("ShaderNodeTexImage")
    ti.image = load_image_cached(tex["iris"], "sRGB")
    nt.links.new(ti.outputs["Color"], bsdf.inputs["Base Color"])
    bsdf.inputs["Roughness"].default_value = 0.08
    bsdf.inputs["Specular IOR Level"].default_value = 0.65
    if "Coat Weight" in bsdf.inputs:
        bsdf.inputs["Coat Weight"].default_value = 0.85
        bsdf.inputs["Coat Roughness"].default_value = 0.015
    if "Subsurface Weight" in bsdf.inputs:
        bsdf.inputs["Subsurface Weight"].default_value = 0.12
        bsdf.inputs["Subsurface Scale"].default_value = 0.004
    mats["eye_iris"] = m_eye

    # 10. Warm ivory teeth & dark mouth interior
    m_teeth = bpy.data.materials.new("Santa_Teeth")
    m_teeth.use_nodes = True
    bsdf = m_teeth.node_tree.nodes["Principled BSDF"]
    bsdf.inputs["Base Color"].default_value = (0.86, 0.82, 0.72, 1.0)
    bsdf.inputs["Roughness"].default_value = 0.22
    if "Subsurface Weight" in bsdf.inputs:
        bsdf.inputs["Subsurface Weight"].default_value = 0.25
        bsdf.inputs["Subsurface Scale"].default_value = 0.005
    mats["teeth"] = m_teeth

    # 11. Vintage woven burlap
    m_burlap = bpy.data.materials.new("Santa_Burlap")
    m_burlap.use_nodes = True
    nt = m_burlap.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    tc = nt.nodes.new("ShaderNodeTexCoord")
    mp = nt.nodes.new("ShaderNodeMapping")
    mp.inputs["Scale"].default_value = (7.5, 7.5, 7.5)
    nt.links.new(tc.outputs["Object"], mp.inputs["Vector"])
    ic = nt.nodes.new("ShaderNodeTexImage")
    ic.image = load_image_cached(tex["burlap_col"], "sRGB")
    ic.projection = "BOX"
    ic.projection_blend = 0.25
    nt.links.new(mp.outputs["Vector"], ic.inputs["Vector"])
    ib = nt.nodes.new("ShaderNodeTexImage")
    ib.image = load_image_cached(tex["burlap_bump"], "Non-Color")
    ib.projection = "BOX"
    ib.projection_blend = 0.25
    nt.links.new(mp.outputs["Vector"], ib.inputs["Vector"])
    ao = nt.nodes.new("ShaderNodeAmbientOcclusion")
    ao.inputs["Distance"].default_value = 0.10
    mix_ao = nt.nodes.new("ShaderNodeMix")
    mix_ao.data_type = "RGBA"
    mix_ao.blend_type = "MULTIPLY"
    mix_ao.inputs["Factor"].default_value = 0.60
    nt.links.new(ic.outputs["Color"], mix_ao.inputs["A"])
    nt.links.new(ao.outputs["AO"], mix_ao.inputs["B"])
    nt.links.new(mix_ao.outputs["Result"], bsdf.inputs["Base Color"])
    bsdf.inputs["Roughness"].default_value = 0.90
    bsdf.inputs["Specular IOR Level"].default_value = 0.08
    if "Sheen Weight" in bsdf.inputs:
        bsdf.inputs["Sheen Weight"].default_value = 0.45
        bsdf.inputs["Sheen Roughness"].default_value = 0.72
    bp = nt.nodes.new("ShaderNodeBump")
    bp.inputs["Strength"].default_value = 0.66
    bp.inputs["Distance"].default_value = 0.0034
    nt.links.new(ib.outputs["Color"], bp.inputs["Height"])
    nt.links.new(bp.outputs["Normal"], bsdf.inputs["Normal"])
    mats["burlap"] = m_burlap

    # 12. Hemp/leather drawstring rope
    m_rope = bpy.data.materials.new("Santa_Sack_Rope")
    m_rope.use_nodes = True
    bsdf = m_rope.node_tree.nodes["Principled BSDF"]
    bsdf.inputs["Base Color"].default_value = (0.32, 0.21, 0.12, 1.0)
    bsdf.inputs["Roughness"].default_value = 0.82
    mats["rope"] = m_rope

    # 13. Peeking gift wraps & satin ribbons
    def make_wrap(name: str, img_path: str):
        m = bpy.data.materials.new(name)
        m.use_nodes = True
        nt = m.node_tree
        bsdf = nt.nodes["Principled BSDF"]
        tc = nt.nodes.new("ShaderNodeTexCoord")
        mp = nt.nodes.new("ShaderNodeMapping")
        mp.inputs["Scale"].default_value = (6.0, 6.0, 6.0)
        nt.links.new(tc.outputs["Object"], mp.inputs["Vector"])
        ti = nt.nodes.new("ShaderNodeTexImage")
        ti.image = load_image_cached(img_path, "sRGB")
        ti.projection = "BOX"
        ti.projection_blend = 0.08
        nt.links.new(mp.outputs["Vector"], ti.inputs["Vector"])
        nt.links.new(ti.outputs["Color"], bsdf.inputs["Base Color"])
        bsdf.inputs["Roughness"].default_value = 0.48
        return m

    mats["gift_green"] = make_wrap("Santa_Gift_Green", tex["gift_wrap_green"])
    mats["gift_cream"] = make_wrap("Santa_Gift_Cream", tex["gift_wrap_cream"])

    def make_satin(name: str, col):
        m = bpy.data.materials.new(name)
        m.use_nodes = True
        bsdf = m.node_tree.nodes["Principled BSDF"]
        bsdf.inputs["Base Color"].default_value = (*col, 1.0)
        bsdf.inputs["Roughness"].default_value = 0.28
        bsdf.inputs["Metallic"].default_value = 0.18
        if "Sheen Weight" in bsdf.inputs:
            bsdf.inputs["Sheen Weight"].default_value = 0.65
        return m

    mats["ribbon_gold"] = make_satin("Santa_Ribbon_Gold", (0.82, 0.60, 0.20))
    mats["ribbon_red"] = make_satin("Santa_Ribbon_Red", (0.55, 0.04, 0.05))

    # 14. Subtle warm amber-skin nose pads (never glaring opaque white dots!)
    m_pad = bpy.data.materials.new("Santa_NosePad")
    m_pad.use_nodes = True
    bsdf = m_pad.node_tree.nodes["Principled BSDF"]
    bsdf.inputs["Base Color"].default_value = (0.72, 0.54, 0.40, 1.0)
    bsdf.inputs["Roughness"].default_value = 0.32
    mats["nose_pad"] = m_pad

    # 15. Subtle brass-cream thread stitching
    m_stitch = bpy.data.materials.new("Santa_Leather_Stitch")
    m_stitch.use_nodes = True
    bsdf = m_stitch.node_tree.nodes["Principled BSDF"]
    bsdf.inputs["Base Color"].default_value = (0.45, 0.36, 0.22, 1.0)
    bsdf.inputs["Roughness"].default_value = 0.72
    mats["stitch"] = m_stitch

    return mats


def configure_skin_material(
    body_obj: bpy.types.Object, blush_path: str, wrink_path: str, rough_path: str
) -> bpy.types.Material:
    """Clean, fast, physically accurate Cycles Principled BSDF skin shader with Random Walk SSS."""
    mat = bpy.data.materials.new("Santa_Skin")
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])

    uv = nt.nodes.new("ShaderNodeUVMap")
    uv.uv_map = "UVMap"
    tc = nt.nodes.new("ShaderNodeTexCoord")

    t_col = nt.nodes.new("ShaderNodeTexImage")
    t_col.image = load_image_cached(blush_path, "sRGB")
    nt.links.new(uv.outputs["UV"], t_col.inputs["Vector"])

    t_rgh = nt.nodes.new("ShaderNodeTexImage")
    t_rgh.image = load_image_cached(rough_path, "Non-Color")
    nt.links.new(uv.outputs["UV"], t_rgh.inputs["Vector"])

    t_wrk = nt.nodes.new("ShaderNodeTexImage")
    t_wrk.image = load_image_cached(wrink_path, "Non-Color")
    nt.links.new(uv.outputs["UV"], t_wrk.inputs["Vector"])

    # Warm deep fleshy AO crevice shading (nostrils, eye corners, eyelids, smile folds)
    ao = nt.nodes.new("ShaderNodeAmbientOcclusion")
    ao.samples = 4
    ao.inputs["Distance"].default_value = 0.022
    ao_ramp = nt.nodes.new("ShaderNodeValToRGB")
    ao_ramp.color_ramp.elements[0].position = 0.12
    ao_ramp.color_ramp.elements[0].color = (0.48, 0.24, 0.19, 1.0)
    ao_ramp.color_ramp.elements[1].position = 0.92
    ao_ramp.color_ramp.elements[1].color = (1.0, 1.0, 1.0, 1.0)
    nt.links.new(ao.outputs["AO"], ao_ramp.inputs["Fac"])

    mix_ao = nt.nodes.new("ShaderNodeMix")
    mix_ao.data_type = "RGBA"
    mix_ao.blend_type = "MULTIPLY"
    mix_ao.inputs["Factor"].default_value = 0.55
    nt.links.new(t_col.outputs["Color"], mix_ao.inputs["A"])
    nt.links.new(ao_ramp.outputs["Color"], mix_ao.inputs["B"])

    nt.links.new(mix_ao.outputs["Result"], bsdf.inputs["Base Color"])
    nt.links.new(t_rgh.outputs["Color"], bsdf.inputs["Roughness"])
    bsdf.inputs["Specular IOR Level"].default_value = 0.42
    if "Subsurface Weight" in bsdf.inputs:
        bsdf.inputs["Subsurface Weight"].default_value = 0.28
        bsdf.inputs["Subsurface Scale"].default_value = 0.0075
        bsdf.inputs["Subsurface Radius"].default_value = (1.0, 0.35, 0.20)
    if "Coat Weight" in bsdf.inputs:
        bsdf.inputs["Coat Weight"].default_value = 0.07
        bsdf.inputs["Coat Roughness"].default_value = 0.28

    # Layered wrinkle + ultra-fine procedural skin pore bump
    pore = nt.nodes.new("ShaderNodeTexNoise")
    pore.inputs["Scale"].default_value = 460.0
    pore.inputs["Detail"].default_value = 6.0
    pore.inputs["Roughness"].default_value = 0.65
    nt.links.new(tc.outputs["Object"], pore.inputs["Vector"])

    bp_pore = nt.nodes.new("ShaderNodeBump")
    bp_pore.inputs["Strength"].default_value = 0.10
    bp_pore.inputs["Distance"].default_value = 0.0006
    nt.links.new(pore.outputs["Fac"], bp_pore.inputs["Height"])

    bp_wrk = nt.nodes.new("ShaderNodeBump")
    bp_wrk.inputs["Strength"].default_value = 0.52
    bp_wrk.inputs["Distance"].default_value = 0.0028
    nt.links.new(t_wrk.outputs["Color"], bp_wrk.inputs["Height"])
    nt.links.new(bp_pore.outputs["Normal"], bp_wrk.inputs["Normal"])
    nt.links.new(bp_wrk.outputs["Normal"], bsdf.inputs["Normal"])

    body_obj.data.materials.clear()
    body_obj.data.materials.append(mat)
    log("Configured clean Principled BSDF skin shader with Random Walk SSS + blush/rough/wrinkle maps.")
    return mat


# ---------------------------------------------------------------------------
# MPFB2 Human creation, facial landmarks, and posing
# ---------------------------------------------------------------------------
def apply_target(obj: bpy.types.Object, rel_path: str, value: float) -> None:
    full = os.path.join(MPFB_TARGET_ROOT, rel_path + ".target.gz")
    if not os.path.exists(full):
        log(f"WARN: missing target {rel_path}")
        return
    name = TargetService.filename_to_shapekey_name(full)
    TargetService.load_target(obj, full, weight=value, name=name)


def get_vg_center(obj: bpy.types.Object, ev_mesh: bpy.types.Mesh, vg_name: str, world: bool = False) -> Vector:
    vg = obj.vertex_groups.get(vg_name)
    if vg is None:
        return Vector()
    pts = [
        ev_mesh.vertices[v.index].co
        for v in obj.data.vertices
        if any(g.group == vg.index and g.weight > 0.5 for g in v.groups)
    ]
    if not pts:
        return Vector()
    c = sum(pts, Vector()) / len(pts)
    return obj.matrix_world @ c if world else c


def get_vg_points(obj: bpy.types.Object, ev_mesh: bpy.types.Mesh, vg_name: str, world: bool = False) -> List[Vector]:
    vg = obj.vertex_groups.get(vg_name)
    if vg is None:
        return []
    mw = obj.matrix_world
    out = []
    for v in obj.data.vertices:
        if any(g.group == vg.index and g.weight > 0.5 for g in v.groups):
            p = ev_mesh.vertices[v.index].co
            out.append(mw @ p if world else p.copy())
    return out


def create_santa_human(col: bpy.types.Collection) -> Tuple[bpy.types.Object, bpy.types.Object, Dict[str, Vector]]:
    macro = {
        "gender": 1.0,
        "age": 0.88,
        "muscle": 0.48,
        "weight": 0.88,
        "proportions": 0.54,
        "height": 0.52,
        "cupsize": 0.5,
        "firmness": 0.5,
        "race": {"asian": 0.0, "caucasian": 1.0, "african": 0.0},
    }
    bm = HumanService.create_human(
        mask_helpers=False,
        detailed_helpers=True,
        extra_vertex_groups=True,
        feet_on_ground=True,
        scale=0.1,
        macro_detail_dict=macro,
    )
    bm.name = "SantaBody"
    link_to_collection(bm, col)

    # Warm, jolly, dignified grandfatherly sculpt (authentic human, NOT caricature!)
    morphs = {
        # Stout hearty grandfatherly torso
        "stomach/stomach-pregnant-incr": 0.44,
        "stomach/stomach-tone-decr": 0.36,
        "torso/measure-waist-circ-incr": 0.42,
        "torso/measure-shoulder-dist-incr": 0.36,
        "torso/measure-frontchest-dist-incr": 0.25,
        # Warm kind elderly face
        "head/head-round": 0.22,
        "head/head-age-incr": 0.42,
        "head/head-fat-incr": 0.24,
        "cheek/l-cheek-volume-incr": 0.48,
        "cheek/r-cheek-volume-incr": 0.48,
        "cheek/l-cheek-bones-incr": 0.24,
        "cheek/r-cheek-bones-incr": 0.24,
        "cheek/l-cheek-trans-up": 0.26,
        "cheek/r-cheek-trans-up": 0.26,
        "eyes/l-eye-bag-incr": 0.36,
        "eyes/r-eye-bag-incr": 0.36,
        "eyes/l-eye-scale-incr": 0.14,
        "eyes/r-eye-scale-incr": 0.14,
        "eyes/l-eye-eyefold-down": 0.12,
        "eyes/r-eye-eyefold-down": 0.12,
        "nose/nose-volume-incr": 0.30,
        "nose/nose-point-width-incr": 0.38,
        "nose/nose-nostrils-width-incr": 0.18,
        "nose/nose-scale-horiz-incr": 0.18,
        "nose/nose-curve-convex": 0.12,
        "eyebrows/eyebrows-angle-up": 0.22,
        "eyebrows/eyebrows-trans-up": 0.16,
        "mouth/mouth-laugh-lines-out": 0.55,
        "mouth/mouth-angles-up": 0.48,
        "mouth/mouth-dimples-in": 0.24,
        "mouth/mouth-scale-horiz-incr": 0.14,
        # Genuine warm Duchenne smile expression
        "expression/units/caucasian/mouth-corner-puller": 0.65,
        "expression/units/caucasian/mouth-part-later": 0.05,
        "expression/units/caucasian/mouth-open": 0.04,
        "expression/units/caucasian/eye-left-slit": 0.28,
        "expression/units/caucasian/eye-right-slit": 0.28,
        "expression/units/caucasian/eye-left-closure": 0.06,
        "expression/units/caucasian/eye-right-closure": 0.06,
        "expression/units/caucasian/eyebrows-left-inner-up": 0.20,
        "expression/units/caucasian/eyebrows-right-inner-up": 0.20,
        "expression/units/caucasian/eyebrows-left-up": 0.14,
        "expression/units/caucasian/eyebrows-right-up": 0.14,
        "expression/units/caucasian/nose-left-elevation": 0.12,
        "expression/units/caucasian/nose-right-elevation": 0.12,
    }
    for rel, val in morphs.items():
        apply_target(bm, rel, val)

    bpy.context.view_layer.update()
    deps = bpy.context.evaluated_depsgraph_get()
    ev = bm.evaluated_get(deps)
    lm = extract_face_landmarks(bm, ev.data, world=False)
    log(
        f"Rest body created: crown_z={lm['crown'].z:.3f} nose={tuple(round(x,3) for x in lm['nose_tip'])}"
    )

    rig = HumanService.add_builtin_rig(bm, "game_engine", import_weights=True)
    rig.name = "SantaRig"
    link_to_collection(rig, col)
    return bm, rig, lm


def extract_face_landmarks(
    bm: bpy.types.Object, ev_mesh: bpy.types.Mesh, world: bool = True
) -> Dict[str, Vector | float]:
    body_pts = get_vg_points(bm, ev_mesh, "body", world=world)
    head_c = get_vg_center(bm, ev_mesh, "joint-head", world=world)
    neck_c = get_vg_center(bm, ev_mesh, "joint-neck", world=world)
    head_pts = [p for p in body_pts if p.z > neck_c.z - 0.02]

    crown = max(head_pts, key=lambda p: p.z)
    le = get_vg_center(bm, ev_mesh, "helper-l-eye", world=world)
    re = get_vg_center(bm, ev_mesh, "helper-r-eye", world=world)
    le_lash_lo = get_vg_points(bm, ev_mesh, "helper-l-eyelashes-1", world=world)
    le_lash_hi = get_vg_points(bm, ev_mesh, "helper-l-eyelashes-2", world=world)
    re_lash_lo = get_vg_points(bm, ev_mesh, "helper-r-eyelashes-1", world=world)
    re_lash_hi = get_vg_points(bm, ev_mesh, "helper-r-eyelashes-2", world=world)
    le_mid = (sum(le_lash_lo, Vector()) / len(le_lash_lo) + sum(le_lash_hi, Vector()) / len(le_lash_hi)) * 0.5
    re_mid = (sum(re_lash_lo, Vector()) / len(re_lash_lo) + sum(re_lash_hi, Vector()) / len(re_lash_hi)) * 0.5
    le_out = max(le_lash_hi, key=lambda p: p.x)
    re_out = min(re_lash_hi, key=lambda p: p.x)
    le_in = min(le_lash_hi, key=lambda p: p.x)
    re_in = max(re_lash_hi, key=lambda p: p.x)

    eye_mid_x = 0.5 * (le_mid.x + re_mid.x)
    nose_cands = [
        p for p in head_pts if abs(p.x - eye_mid_x) < 0.012 and le_mid.z - 0.068 < p.z < le_mid.z - 0.018
    ]
    nose_tip = min(nose_cands, key=lambda p: p.y)
    # Nose bridge (nasion) right between eyes
    bridge_cands = [
        p for p in head_pts if abs(p.x - eye_mid_x) < 0.010 and abs(p.z - (le_mid.z - 0.002)) < 0.012 and p.y < head_c.y
    ]
    nose_bridge = min(bridge_cands, key=lambda p: p.y)

    # Mouth center (between nose tip and chin)
    mouth_z = nose_tip.z - 0.025
    mouth_cands = [
        p for p in head_pts if abs(p.x - eye_mid_x) < 0.010 and abs(p.z - mouth_z) < 0.010 and p.y < head_c.y
    ]
    mouth_center = min(mouth_cands, key=lambda p: p.y) if mouth_cands else Vector((eye_mid_x, nose_tip.y + 0.018, mouth_z))

    chin_cands = [
        p for p in head_pts if abs(p.x - eye_mid_x) < 0.014 and nose_tip.z - 0.075 < p.z < mouth_center.z - 0.014 and p.y < head_c.y
    ]
    chin = min(chin_cands, key=lambda p: p.y) if chin_cands else mouth_center + Vector((0, 0.008, -0.028))

    ear_l_cands = [p for p in head_pts if abs(p.z - le_mid.z) < 0.032 and p.x > head_c.x + 0.04 and abs(p.y - head_c.y) < 0.045]
    ear_r_cands = [p for p in head_pts if abs(p.z - re_mid.z) < 0.032 and p.x < head_c.x - 0.04 and abs(p.y - head_c.y) < 0.045]
    ear_l = max(ear_l_cands, key=lambda p: p.x) if ear_l_cands else head_c + Vector((0.085, 0, 0.04))
    ear_r = min(ear_r_cands, key=lambda p: p.x) if ear_r_cands else head_c + Vector((-0.085, 0, 0.04))

    brow_z = 0.5 * (le_mid.z + re_mid.z) + 0.018

    return {
        "crown": crown,
        "head_center": head_c,
        "neck_z": neck_c.z,
        "neck_center": neck_c,
        "l_eye": le,
        "r_eye": re,
        "l_eye_mid": le_mid,
        "r_eye_mid": re_mid,
        "l_eye_out": le_out,
        "r_eye_out": re_out,
        "l_eye_in": le_in,
        "r_eye_in": re_in,
        "l_lash_lo": le_lash_lo,
        "l_lash_hi": le_lash_hi,
        "r_lash_lo": re_lash_lo,
        "r_lash_hi": re_lash_hi,
        "nose_tip": nose_tip,
        "nose_bridge": nose_bridge,
        "mouth_center": mouth_center,
        "chin": chin,
        "ear_l": ear_l,
        "ear_r": ear_r,
        "brow_z": brow_z,
        "upper_teeth_pts": get_vg_points(bm, ev_mesh, "helper-upper-teeth", world=world),
    }


def _apply_world_bone_rot(rig: bpy.types.Object, bname: str, world_rot: Matrix) -> None:
    pb = rig.pose.bones[bname]
    cur = rig.matrix_world @ pb.matrix
    new_m = world_rot.to_4x4() @ cur.to_3x3().to_4x4()
    new_m.translation = cur.translation
    pb.matrix = rig.matrix_world.inverted() @ new_m
    bpy.context.view_layer.update()


def _aim_bone_world(
    rig: bpy.types.Object,
    bname: str,
    target_dir: Vector,
    twist_rad: float = 0.0,
) -> None:
    pb = rig.pose.bones[bname]
    cur = rig.matrix_world @ pb.matrix
    cur_y = (cur.to_3x3() @ Vector((0, 1, 0))).normalized()
    td = target_dir.normalized()
    q = cur_y.rotation_difference(td)
    if abs(twist_rad) > 1e-6:
        q = Quaternion(td, twist_rad) @ q
    rot3 = q.to_matrix() @ cur.to_3x3()
    m = rot3.to_4x4()
    m.translation = cur.translation
    pb.matrix = rig.matrix_world.inverted() @ m
    bpy.context.view_layer.update()


def _solve_2bone_ik(
    rig: bpy.types.Object,
    upper_name: str,
    lower_name: str,
    target_pos: Vector,
    pole_pos: Vector,
) -> None:
    pb_u = rig.pose.bones[upper_name]
    pb_l = rig.pose.bones[lower_name]
    h_u = rig.matrix_world @ pb_u.head
    h_l = rig.matrix_world @ pb_l.head
    t_l = rig.matrix_world @ pb_l.tail
    l1 = (h_l - h_u).length
    l2 = (t_l - h_l).length
    to_t = target_pos - h_u
    d = clamp(to_t.length, abs(l1 - l2) + 0.005, l1 + l2 - 0.005)
    fwd = to_t.normalized()
    pole_v = pole_pos - h_u
    pole_proj = pole_v - fwd * pole_v.dot(fwd)
    if pole_proj.length < 1e-5:
        pole_proj = Vector((0, 1, 0))
    else:
        pole_proj.normalize()
    cos_a = clamp((l1 * l1 + d * d - l2 * l2) / (2.0 * l1 * d), -1.0, 1.0)
    sin_a = math.sqrt(max(0.0, 1.0 - cos_a * cos_a))
    elbow_pos = h_u + fwd * (l1 * cos_a) + pole_proj * (l1 * sin_a)
    _aim_bone_world(rig, upper_name, elbow_pos - h_u)
    bpy.context.view_layer.update()
    h_l_new = rig.matrix_world @ pb_l.head
    _aim_bone_world(rig, lower_name, target_pos - h_l_new)


def build_gloves_in_rest(
    bm: bpy.types.Object, rig: bpy.types.Object, col: bpy.types.Collection, mat: bpy.types.Material
) -> List[bpy.types.Object]:
    """Extract anatomically exact 5-fingered leather gloves straight from MPFB2 hands."""
    deps = bpy.context.evaluated_depsgraph_get()
    ev = bm.evaluated_get(deps)
    src = ev.data
    body_vg = bm.vertex_groups["body"].index

    gloves = []
    for side in ("l", "r"):
        hand_bones = {
            f"hand_{side}",
            f"thumb_01_{side}", f"thumb_02_{side}", f"thumb_03_{side}",
            f"index_01_{side}", f"index_02_{side}", f"index_03_{side}",
            f"middle_01_{side}", f"middle_02_{side}", f"middle_03_{side}",
            f"ring_01_{side}", f"ring_02_{side}", f"ring_03_{side}",
            f"pinky_01_{side}", f"pinky_02_{side}", f"pinky_03_{side}",
        }
        bone_idx_set = {bm.vertex_groups[n].index for n in hand_bones if n in bm.vertex_groups}
        wrist_head = rig.data.bones[f"hand_{side}"].head_local
        elbow_head = rig.data.bones[f"lowerarm_{side}"].head_local
        fore_dir = (wrist_head - elbow_head).normalized()

        keep_v = set()
        for v in bm.data.vertices:
            if not any(g.group == body_vg and g.weight > 0.5 for g in v.groups):
                continue
            wsum = sum(g.weight for g in v.groups if g.group in bone_idx_set)
            co = src.vertices[v.index].co
            proj = (co - wrist_head).dot(fore_dir)
            if wsum > 0.12 or proj > -0.048:
                if (co - wrist_head).length < 0.24:
                    keep_v.add(v.index)

        out_bm = bmesh.new()
        vmap = {}
        for vi in keep_v:
            v = src.vertices[vi]
            # Slight supple leather offset; slightly smaller inside tight finger webs
            co = v.co + v.normal * 0.0020
            nv = out_bm.verts.new(co)
            vmap[vi] = nv
        for p in src.polygons:
            if all(vi in vmap for vi in p.vertices):
                try:
                    out_bm.faces.new([vmap[vi] for vi in p.vertices])
                except ValueError:
                    pass
        # Gentle smoothing of glove shell to remove fine knuckle-web overlaps
        bmesh.ops.smooth_vert(out_bm, verts=list(out_bm.verts), factor=0.25, use_axis_x=True, use_axis_y=True, use_axis_z=True)

        gmesh = bpy.data.meshes.new(f"SantaGlove_{side.upper()}")
        out_bm.normal_update()
        out_bm.to_mesh(gmesh)
        out_bm.free()
        gobj = bpy.data.objects.new(f"SantaGlove_{side.upper()}", gmesh)
        col.objects.link(gobj)
        gobj.data.materials.append(mat)
        gobj.parent = rig

        # Copy exact vertex weights from original MPFB2 vertices
        inv_map = {}
        # Rebuild exact ordering
        for vg in bm.vertex_groups:
            if vg.name in hand_bones or vg.name == f"lowerarm_{side}":
                gobj.vertex_groups.new(name=vg.name)
        # Use ordered list of keep_v matching bmesh vert creation
        keep_list = list(vmap.keys())
        for new_i, old_i in enumerate(keep_list):
            for g in bm.data.vertices[old_i].groups:
                gname = bm.vertex_groups[g.group].name
                dvg = gobj.vertex_groups.get(gname)
                if dvg is not None and g.weight > 1e-4:
                    dvg.add([new_i], g.weight, "REPLACE")

        amod = gobj.modifiers.new("Armature", "ARMATURE")
        amod.object = rig
        smod = gobj.modifiers.new("Solidify", "SOLIDIFY")
        smod.thickness = 0.0016
        smod.offset = 1.0
        sub = gobj.modifiers.new("Subsurf", "SUBSURF")
        sub.levels = 1
        sub.render_levels = 1
        set_smooth(gobj)
        gloves.append(gobj)
    return gloves


def pose_santa(rig: bpy.types.Object) -> None:
    """Natural warm contrapposto stance: right hand raised waving, left hand holding sack."""
    bpy.context.view_layer.update()

    # Slight contrapposto weight shift to left (+X), warm upright posture
    pb_pelvis = rig.pose.bones["pelvis"]
    pb_pelvis.location = Vector((0.022, 0.0, -0.012))
    bpy.context.view_layer.update()
    _apply_world_bone_rot(rig, "pelvis", Euler((math.radians(-2.0), math.radians(-3.0), math.radians(5.0))).to_matrix())

    # Straighten elderly slight hunch so Santa feels hearty, regal, and warm!
    _apply_world_bone_rot(rig, "spine_01", Euler((math.radians(-3.0), math.radians(1.5), math.radians(-2.0))).to_matrix())
    _apply_world_bone_rot(rig, "spine_02", Euler((math.radians(-4.5), math.radians(1.5), math.radians(-3.0))).to_matrix())
    _apply_world_bone_rot(rig, "spine_03", Euler((math.radians(-4.5), math.radians(1.0), math.radians(-2.0))).to_matrix())
    _apply_world_bone_rot(rig, "neck_01", Euler((math.radians(-5.0), math.radians(-1.0), math.radians(-1.5))).to_matrix())
    # Warm slight kindly head tilt & direct friendly eye contact
    _apply_world_bone_rot(rig, "head", Euler((math.radians(-6.0), math.radians(4.2), math.radians(-2.5))).to_matrix())

    # Legs: left sturdy planted, right relaxed slightly forward-outward
    l_hip = rig.matrix_world @ rig.pose.bones["thigh_l"].head
    r_hip = rig.matrix_world @ rig.pose.bones["thigh_r"].head
    _solve_2bone_ik(
        rig, "thigh_l", "calf_l",
        Vector((l_hip.x + 0.015, 0.025, 0.088)),
        Vector((l_hip.x + 0.05, -0.55, 0.52)),
    )
    _solve_2bone_ik(
        rig, "thigh_r", "calf_r",
        Vector((r_hip.x - 0.032, -0.075, 0.090)),
        Vector((r_hip.x - 0.11, -0.60, 0.52)),
    )
    # Level both feet horizontally
    _aim_bone_world(rig, "foot_l", Vector((0.20, -0.96, -0.18)))
    _aim_bone_world(rig, "foot_r", Vector((-0.30, -0.93, -0.18)))

    # Right arm (-X): warm, natural, friendly open-hand greeting wave!
    _apply_world_bone_rot(rig, "clavicle_r", Euler((math.radians(3.0), math.radians(11.0), math.radians(4.0))).to_matrix())
    _solve_2bone_ik(
        rig, "upperarm_r", "lowerarm_r",
        target_pos=Vector((-0.44, -0.22, 1.44)),
        pole_pos=Vector((-0.62, 0.18, 1.12)),
    )
    # Orient right forearm twist so palm faces warmly forward (-Y)
    pb_hr = rig.pose.bones["hand_r"]
    _aim_bone_world(rig, "hand_r", Vector((-0.18, -0.16, 0.96)))
    # Align palm normal (thumb-index plane) facing front (-Y)
    for _ in range(2):
        bpy.context.view_layer.update()
        idx_h = rig.matrix_world @ rig.pose.bones["index_01_r"].head
        pnk_h = rig.matrix_world @ rig.pose.bones["pinky_01_r"].head
        mid_t = rig.matrix_world @ rig.pose.bones["middle_02_r"].head
        across = (idx_h - pnk_h).normalized()  # right hand: pinky -> index points inward (+X)
        along = (mid_t - (rig.matrix_world @ pb_hr.head)).normalized()
        palm_n = along.cross(across).normalized()
        desired_n = Vector((0.14, -0.96, 0.18)).normalized()
        # Project both perpendicular to along
        pn = (palm_n - along * palm_n.dot(along)).normalized()
        dn = (desired_n - along * desired_n.dot(along)).normalized()
        ang = math.atan2(along.dot(pn.cross(dn)), clamp(pn.dot(dn), -1.0, 1.0))
        _aim_bone_world(rig, "lowerarm_r", (rig.matrix_world @ pb_hr.head) - (rig.matrix_world @ rig.pose.bones["lowerarm_r"].head), twist_rad=ang * 0.55)
        _aim_bone_world(rig, "hand_r", Vector((-0.16, -0.14, 0.97)), twist_rad=ang * 0.45)

    # Gentle relaxed splayed fingers on right waving hand
    curl_r = {
        "index": (0.14, 0.16, 0.12),
        "middle": (0.12, 0.14, 0.10),
        "ring": (0.18, 0.22, 0.16),
        "pinky": (0.24, 0.26, 0.18),
        "thumb": (0.10, 0.14, 0.10),
    }
    spread_r = {"index": 0.11, "middle": 0.02, "ring": -0.07, "pinky": -0.16, "thumb": 0.28}
    for f, cs in curl_r.items():
        for j, c in enumerate(cs, 1):
            pb = rig.pose.bones[f"{f}_0{j}_r"]
            pb.rotation_mode = "XYZ"
            pb.rotation_euler = Euler((c, 0.0, spread_r[f] if j == 1 else 0.0))

    # Left arm (+X): gripping knotted burlap gift sack neck over left front shoulder!
    _apply_world_bone_rot(rig, "clavicle_l", Euler((math.radians(-4.0), math.radians(-8.0), math.radians(-5.0))).to_matrix())
    _solve_2bone_ik(
        rig, "upperarm_l", "lowerarm_l",
        target_pos=Vector((0.255, -0.205, 1.325)),
        pole_pos=Vector((0.58, -0.05, 1.12)),
    )
    _aim_bone_world(rig, "hand_l", Vector((-0.18, -0.45, 0.87)))
    # Orient left fist palm inward-upward gripping the sack rope
    for _ in range(2):
        bpy.context.view_layer.update()
        pb_hl = rig.pose.bones["hand_l"]
        idx_h = rig.matrix_world @ rig.pose.bones["index_01_l"].head
        pnk_h = rig.matrix_world @ rig.pose.bones["pinky_01_l"].head
        mid_t = rig.matrix_world @ rig.pose.bones["middle_02_l"].head
        across = (pnk_h - idx_h).normalized()
        along = (mid_t - (rig.matrix_world @ pb_hl.head)).normalized()
        palm_n = along.cross(across).normalized()
        desired_n = Vector((-0.25, 0.88, -0.35)).normalized()
        pn = (palm_n - along * palm_n.dot(along)).normalized()
        dn = (desired_n - along * desired_n.dot(along)).normalized()
        ang = math.atan2(along.dot(pn.cross(dn)), clamp(pn.dot(dn), -1.0, 1.0))
        _aim_bone_world(rig, "lowerarm_l", (rig.matrix_world @ pb_hl.head) - (rig.matrix_world @ rig.pose.bones["lowerarm_l"].head), twist_rad=ang * 0.5)
        _aim_bone_world(rig, "hand_l", Vector((-0.22, -0.40, 0.88)), twist_rad=ang * 0.5)

    # Curled gripping fingers on left hand
    curl_l = {
        "index": (0.88, 1.05, 0.72),
        "middle": (0.94, 1.12, 0.78),
        "ring": (0.96, 1.12, 0.78),
        "pinky": (0.92, 1.04, 0.72),
        "thumb": (0.45, 0.55, 0.42),
    }
    for f, cs in curl_l.items():
        for j, c in enumerate(cs, 1):
            pb = rig.pose.bones[f"{f}_0{j}_l"]
            pb.rotation_mode = "XYZ"
            pb.rotation_euler = Euler((c, 0.0, -0.22 if (f == "thumb" and j == 1) else 0.0))

    bpy.context.view_layer.update()
    log("Applied natural contrapposto wave & sack-hold pose.")


def build_eyes_and_mouth_details(
    lm: Dict[str, Vector],
    col: bpy.types.Collection,
    mats: Dict[str, bpy.types.Material],
) -> None:
    """Build dual-shell anatomical eyeballs (iris+sclera + glossy cornea), lashes, and upper teeth."""
    for side in ("l", "r"):
        e_mid = lm[f"{side}_eye_mid"]
        e_out = lm[f"{side}_eye_out"]
        e_in = lm[f"{side}_eye_in"]
        e_helper = lm[f"{side}_eye"]
        # Eyeball radius ~0.0134 m, warm direct eye contact centered right in the smiling lid opening!
        rad = 0.0134
        gaze = Vector((-0.05, -1.0, -0.065)).normalized()
        right = (e_out - e_in).normalized()
        if side == "r":
            right = -right
        up = gaze.cross(right).normalized()
        right = up.cross(gaze).normalized()
        center = e_mid - gaze * (rad - 0.0018) + Vector((0.0, 0.0, -0.0005))
        center.x = lerp(center.x, e_helper.x, 0.18)

        rot_m = Matrix((right, gaze, up)).transposed().to_4x4()
        rot_m.translation = center

        # Inner eyeball with planar polar UV on front pole (-Y -> local +Y = gaze)
        bm = bmesh.new()
        uv_layer = bm.loops.layers.uv.new("UVMap")
        rings = 24
        segs = 32
        verts_grid = []
        for i in range(rings + 1):
            theta = (i / rings) * math.pi  # 0 at front pole (+Y = gaze), pi at back
            r_ring = math.sin(theta) * rad
            y_val = math.cos(theta) * rad
            # Subtle concave iris bowl on front
            if theta < 0.44:
                y_val -= (1.0 - theta / 0.44) * 0.0012
            row = []
            for j in range(segs):
                phi = (j / segs) * 2.0 * math.pi
                v = bm.verts.new(Vector((math.cos(phi) * r_ring, y_val, math.sin(phi) * r_ring)))
                row.append(v)
            verts_grid.append(row)
        for i in range(rings):
            for j in range(segs):
                jn = (j + 1) % segs
                f = bm.faces.new((verts_grid[i][j], verts_grid[i + 1][j], verts_grid[i + 1][jn], verts_grid[i][jn]))
                for loop in f.loops:
                    co = loop.vert.co
                    # Use normalized direction angle (NOT dipped co.y / rad!) so front pole maps to exact pupil center (0.5, 0.5)!
                    th = math.acos(clamp(co.y / max(co.length, 1e-6), -1.0, 1.0))
                    rr = min(th / 0.96, 0.98)
                    ph = math.atan2(co.z, co.x)
                    u = 0.5 + 0.5 * rr * math.cos(ph)
                    v_uv = 0.5 + 0.5 * rr * math.sin(ph)
                    loop[uv_layer].uv = (u, v_uv)
        eye_obj = make_mesh_object(f"SantaEye_{side.upper()}", bm, col, mats["eye_iris"])
        eye_obj.matrix_world = rot_m

        # Outer cornea shell with slight realistic anterior bulge
        bmc = bmesh.new()
        bmesh.ops.create_uvsphere(bmc, u_segments=28, v_segments=18, radius=rad + 0.0007)
        for v in bmc.verts:
            if v.co.y > 0:
                th = math.acos(clamp(v.co.y / (rad + 0.0007), -1.0, 1.0))
                if th < 0.52:
                    v.co.y += (math.cos(th / 0.52 * math.pi * 0.5)) * 0.0014
        corn_obj = make_mesh_object(f"SantaCornea_{side.upper()}", bmc, col, mats["cornea"])
        corn_obj.matrix_world = rot_m

        # Delicate tapered upper eyelashes along actual eyelid helper arc
        lash_bm = bmesh.new()
        uv_l = lash_bm.loops.layers.uv.new("UVMap")
        sid_l = lash_bm.verts.layers.float.new("strand_id")
        hi_pts = sorted(lm[f"{side}_lash_hi"], key=lambda p: p.x)
        # Filter to lid rim (closest frontmost points per x bucket)
        buckets = 18
        xs = [p.x for p in hi_pts]
        xmin, xmax = min(xs), max(xs)
        for bi in range(buckets):
            xa = lerp(xmin, xmax, bi / buckets)
            xb = lerp(xmin, xmax, (bi + 1) / buckets)
            cand = [p for p in hi_pts if xa <= p.x <= xb]
            if not cand:
                continue
            root = min(cand, key=lambda p: p.y) + Vector((0, 0.0008, -0.0002))
            t = (bi + 0.5) / buckets
            length = (0.0032 + 0.0016 * math.sin(t * math.pi))
            out_dir = Vector(((t - 0.5) * 0.22, -0.90, -0.10)).normalized()
            pts = [
                root,
                root + out_dir * (length * 0.55) + Vector((0, 0, 0.0005)),
                root + out_dir * length + Vector((0, 0, 0.0014)),
            ]
            add_hair_lock(lash_bm, uv_l, sid_l, pts, 0.00024, 0.00018, 0.0, 0.0, RNG.random(), rings=4, segs=4, flutes=0)
        make_mesh_object(f"SantaEyelashes_{side.upper()}", lash_bm, col, mats["eyelash"])

    # Subtle curved warm ivory upper teeth arc tucked behind lips
    tpts = lm["upper_teeth_pts"]
    if tpts:
        tc = sum(tpts, Vector()) / len(tpts)
        bm_t = bmesh.new()
        segs = 18
        rings = 5
        rx, ry, h = 0.023, 0.014, 0.0085
        grid = []
        for i in range(rings + 1):
            vz = (i / rings - 0.5) * h
            row = []
            for j in range(segs + 1):
                a = lerp(-0.85, 0.85, j / segs)
                vx = math.sin(a) * rx
                vy = -math.cos(a) * ry
                # Subtle tooth-gap scallops
                sc = 1.0 - 0.03 * (abs(math.sin(a * 9.5)) ** 4)
                row.append(bm_t.verts.new(tc + Vector((vx * 0.88, vy * sc + 0.009, vz - 0.002))))
            grid.append(row)
        for i in range(rings):
            for j in range(segs):
                bm_t.faces.new((grid[i][j], grid[i][j + 1], grid[i + 1][j + 1], grid[i + 1][j]))
        tobj = make_mesh_object("SantaTeeth", bm_t, col, mats["teeth"])
        sm = tobj.modifiers.new("Solidify", "SOLIDIFY")
        sm.thickness = 0.003
    log("Built dual-shell eyes, eyelashes, and upper teeth.")


# ---------------------------------------------------------------------------
# Sculpted fluted hair-lock & fur-tuft builder
# ---------------------------------------------------------------------------
def add_hair_lock(
    bm: bmesh.BMesh,
    uv_layer,
    sid_layer,
    pts: Sequence[Vector],
    width: float,
    thickness: float,
    twist_rad: float,
    curl_amp: float,
    strand_id: float,
    rings: int = 14,
    segs: int = 10,
    flutes: int = 4,
    flute_depth: float = 0.08,
    curl_freq: float = 1.4,
    curl_phase: float = 0.0,
    root_scale: float = 0.68,
) -> None:
    sampled = [catmull_rom(pts, i / (rings - 1)) for i in range(rings)]
    _, norms, binorms = parallel_transport_frames(sampled, Vector((0, -1, 0)))

    # Clamp curl frequency against ring count so curves are ALWAYS silky-smooth (no zig-zag aliasing!)
    eff_freq = min(curl_freq, max(0.35, (rings - 2) / 9.0))
    # Prevent star-shaped aliasing when segs is small (require segs >= 3 * flutes)
    eff_flutes = flutes if (flutes > 0 and segs >= flutes * 3) else 0

    grid = []
    centers = []
    for i in range(rings):
        v = i / (rings - 1)
        if v < 0.14:
            taper = lerp(root_scale, 1.0, smoothstep(0.0, 0.14, v))
        else:
            u = (v - 0.14) / 0.86
            taper = math.sqrt(max(0.0, 1.0 - u * u)) * 0.92 + (1.0 - u) * 0.08
            taper = max(taper, 0.05)

        c_env = smoothstep(0.08, 0.92, v) * curl_amp
        ang_c = v * eff_freq * math.pi * 2.0 + curl_phase
        center = (
            sampled[i]
            + norms[i] * (math.sin(ang_c) * c_env)
            + binorms[i] * (math.cos(ang_c * 0.85) * c_env * 0.50)
        )
        centers.append(center)

        tw = v * twist_rad
        ct, st = math.cos(tw), math.sin(tw)
        ni = norms[i] * ct + binorms[i] * st
        bi = -norms[i] * st + binorms[i] * ct

        w = width * taper
        th = thickness * taper
        row = []
        for j in range(segs):
            u = j / segs
            ph = u * math.pi * 2.0
            fl = 1.0 + flute_depth * math.cos(ph * eff_flutes) if eff_flutes > 0 else 1.0
            off = ni * (math.cos(ph) * w * fl) + bi * (math.sin(ph) * th * fl)
            vt = bm.verts.new(center + off)
            vt[sid_layer] = strand_id
            row.append(vt)
        grid.append(row)

    for i in range(rings - 1):
        v0 = i / (rings - 1)
        v1 = (i + 1) / (rings - 1)
        for j in range(segs):
            jn = (j + 1) % segs
            u0 = j / segs
            u1 = (j + 1) / segs
            f = bm.faces.new((grid[i][j], grid[i][jn], grid[i + 1][jn], grid[i + 1][j]))
            f.smooth = True
            f.loops[0][uv_layer].uv = (u0, v0)
            f.loops[1][uv_layer].uv = (u1, v0)
            f.loops[2][uv_layer].uv = (u1, v1)
            f.loops[3][uv_layer].uv = (u0, v1)
    # Soft rounded closed root & tip caps (ZERO open hollow cups/craters!)
    if len(centers) >= 2:
        root_dir = (centers[0] - centers[1])
        root_dir = root_dir.normalized() if root_dir.length > 1e-6 else Vector((0, 0, 1))
        root_v = bm.verts.new(centers[0] + root_dir * (width * 0.14))
        root_v[sid_layer] = strand_id
        first = grid[0]
        for j in range(segs):
            jn = (j + 1) % segs
            try:
                fr = bm.faces.new((first[jn], first[j], root_v))
                fr.smooth = True
                for lp in fr.loops:
                    lp[uv_layer].uv = (j / segs, 0.0)
            except ValueError:
                pass
        tip_dir = (centers[-1] - centers[-2])
        tip_dir = tip_dir.normalized() if tip_dir.length > 1e-6 else Vector((0, 0, -1))
        tip_v = bm.verts.new(centers[-1] + tip_dir * (width * 0.08))
        tip_v[sid_layer] = strand_id
        last = grid[-1]
        for j in range(segs):
            jn = (j + 1) % segs
            try:
                ft = bm.faces.new((last[j], last[jn], tip_v))
                ft.smooth = True
                for lp in ft.loops:
                    lp[uv_layer].uv = (j / segs, 1.0)
            except ValueError:
                pass


def _snap_to_bvh(bvh: BVHTree, pt: Vector, embed: float = 0.002) -> Tuple[Vector, Vector]:
    loc, norm, _, _ = bvh.find_nearest(pt)
    if loc is None:
        return pt, Vector((0, -1, 0))
    return loc - norm * embed, norm


def build_beard_mustache_hair(
    lm: Dict[str, Vector],
    head_bvh: BVHTree,
    coat_bvh: BVHTree,
    col: bpy.types.Collection,
    mats: Dict[str, bpy.types.Material],
) -> None:
    """Build 3-layer realistic curly silver-white beard, walrus mustache, brows & hair."""
    nose = lm["nose_tip"]
    mouth = lm["mouth_center"]
    chin = lm["chin"]
    le_mid = lm["l_eye_mid"]
    re_mid = lm["r_eye_mid"]
    le_in = lm["l_eye_in"]
    le_out = lm["l_eye_out"]
    re_in = lm["r_eye_in"]
    re_out = lm["r_eye_out"]
    ear_l = lm["ear_l"]
    ear_r = lm["ear_r"]
    hc = lm["head_center"]
    brow_z = lm["brow_z"]
    cx = 0.5 * (le_mid.x + re_mid.x)

    # 1. Inner lush sculpted beard core volume (tucked slightly beneath outer curls, zero gaps!)
    core_bm = bmesh.new()
    core_uv = core_bm.loops.layers.uv.new("UVMap")
    core_sid = core_bm.verts.layers.float.new("strand_id")
    u_n, v_n = 26, 16
    grid = []
    for iv in range(v_n):
        tv = iv / (v_n - 1)  # 0 = upper cheek/chin rim, 1 = beard bottom over chest
        row = []
        for iu in range(u_n):
            tu = (iu / (u_n - 1)) * 2.0 - 1.0  # -1 right -> +1 left
            # Upper rim follows natural beardline: ear/sideburn -> hollow of cheek -> below lower lip
            at = abs(tu)
            rim_x = cx + tu * 0.088
            rim_z = lerp(mouth.z - 0.018, le_mid.z - 0.028, smoothstep(0.28, 0.95, at))
            rim_y = lerp(mouth.y + 0.002, ear_l.y - 0.006, at ** 1.7)
            top_pt, top_n = _snap_to_bvh(head_bvh, Vector((rim_x, rim_y, rim_z)), embed=0.004)

            # Bottom cascades gracefully over upper chest (rounded full noble shape)
            drop = 0.215 * (1.0 - 0.38 * (at ** 1.9))
            bot_x = cx + tu * 0.118 * (1.0 - 0.18 * smoothstep(0.5, 1.0, tv))
            bot_z = top_pt.z - drop
            bot_y = top_pt.y - 0.036 * (1.0 - 0.55 * at)
            p = lerp_v(top_pt, Vector((bot_x, bot_y, bot_z)), tv)
            # Belly-out pillow fullness
            bulge = math.sin(tv * math.pi) * (1.0 - 0.35 * at) * 0.034
            p.y -= bulge
            p.x += tu * math.sin(tv * math.pi) * 0.014
            # Organic clumpy ruffle displacement
            nval = fbm3(p * 26.0 + Vector((1.7, 3.1, 0.9)), 3)
            p += Vector((tu * 0.3, -1.0, -0.2)).normalized() * (nval * 0.014 * math.sin(tv * math.pi))
            # Push clear of coat surface so beard drapes over chest
            cloc, cnorm, _, _ = coat_bvh.find_nearest(p)
            if cloc is not None and (p - cloc).dot(cnorm) < 0.010:
                p = cloc + cnorm * 0.010
            vt = core_bm.verts.new(p)
            vt[core_sid] = 0.35
            row.append(vt)
        grid.append(row)
    for iv in range(v_n - 1):
        for iu in range(u_n - 1):
            f = core_bm.faces.new((grid[iv][iu], grid[iv][iu + 1], grid[iv + 1][iu + 1], grid[iv + 1][iu]))
            f.smooth = True
            for li, lp in enumerate(f.loops):
                lp[core_uv].uv = ((iu + (1 if li in (1, 2) else 0)) / u_n, (iv + (1 if li in (2, 3) else 0)) / v_n)
    bmesh.ops.solidify(core_bm, geom=list(core_bm.faces), thickness=0.028)
    make_mesh_object("SantaBeard_Core", core_bm, col, mats["beard_core"])

    # 2. Multi-tiered curly sculpted beard locks (~340 locks) + flyaways
    b_bm = bmesh.new()
    b_uv = b_bm.loops.layers.uv.new("UVMap")
    b_sid = b_bm.verts.layers.float.new("strand_id")

    def drape_clear_coat(pt: Vector, pad: float = 0.014) -> Vector:
        cloc, cnorm, _, _ = coat_bvh.find_nearest(pt)
        if cloc is not None and (pt - cloc).dot(cnorm) < pad:
            return cloc + cnorm * pad
        return pt

    # 5 overlapping tiers of silky voluminous layered curls (extra dense across upper chin!)
    tiers = [
        (72, (0.040, 0.115), 0.80, 0.014, 0.0155, 0.0100, 0.012),  # deep lower inner
        (88, (0.010, 0.068), 0.98, 0.030, 0.0138, 0.0088, 0.014),  # mid lush body
        (114, (-0.002, 0.036), 1.08, 0.046, 0.0108, 0.0068, 0.015),  # outer hero curls
        (78, (-0.006, 0.018), 0.58, 0.026, 0.0076, 0.0050, 0.010),  # upper cheek/chin layer
        (58, (-0.005, 0.024), 0.68, 0.020, 0.0105, 0.0068, 0.009),  # dense center-chin fill (zero dark gap!)
    ]
    for t_idx, (cnt, z_off_r, lmul, out_p, w_base, th_base, c_amp) in enumerate(tiers):
        for k in range(cnt):
            if t_idx == 4:
                tu = lerp(-0.52, 0.52, (k + RNG.uniform(0.1, 0.9)) / cnt)
            else:
                tu = lerp(-1.0, 1.0, (k + RNG.uniform(0.1, 0.9)) / cnt)
            at = abs(tu)
            # Cheekline arc dipping below smiling lower lip & leaving rosy cheeks clearly exposed!
            rim_x = cx + tu * 0.090
            rim_z = lerp(mouth.z - 0.016, le_mid.z - 0.026, smoothstep(0.28, 0.94, at))
            rim_y = lerp(mouth.y + 0.001, ear_l.y - 0.004, at ** 1.65)
            z_shift = RNG.uniform(*z_off_r) * (1.0 - 0.25 * at)
            seed_pt = Vector((rim_x + RNG.uniform(-0.004, 0.004), rim_y - z_shift * 0.18, rim_z - z_shift))
            if z_shift < 0.030:
                root, rnorm = _snap_to_bvh(head_bvh, seed_pt, embed=0.0025)
            else:
                root = seed_pt + Vector((0, -out_p * 0.45, 0))
                rnorm = Vector((tu * 0.55, -0.85, -0.15)).normalized()

            length = (0.205 * (1.0 - 0.34 * (at ** 1.85)) - z_shift * 0.58) * lmul * RNG.uniform(0.84, 1.16)
            length = max(length, 0.048)

            # Natural graceful outward flare & curling tip hook
            flare_x = tu * (0.036 + 0.018 * (1.0 - at)) + RNG.uniform(-0.012, 0.012)
            # Subtle center-part sway
            flare_x += math.copysign(0.007, tu) * (1.0 - at)
            p0 = root
            p1 = drape_clear_coat(root + rnorm * (out_p * 0.72) + Vector((flare_x * 0.28, -0.008, -length * 0.26)), pad=0.012 + out_p * 0.25)
            p2 = drape_clear_coat(root + rnorm * (out_p * 1.12) + Vector((flare_x * 0.72, -0.010, -length * 0.60)), pad=0.016 + out_p * 0.30)
            hook_dir = math.copysign(1.0, tu if abs(tu) > 0.12 else RNG.choice([-1, 1]))
            p3 = drape_clear_coat(
                root + rnorm * (out_p * 0.85) + Vector((flare_x + hook_dir * 0.010, 0.012, -length)),
                pad=0.012 + out_p * 0.20,
            )
            add_hair_lock(
                b_bm, b_uv, b_sid,
                [p0, p1, p2, p3],
                width=w_base * RNG.uniform(0.82, 1.22),
                thickness=th_base * RNG.uniform(0.82, 1.22),
                twist_rad=RNG.uniform(-1.7, 1.7),
                curl_amp=c_amp * RNG.uniform(0.7, 1.35),
                strand_id=RNG.random(),
                rings=13,
                segs=8,
                flutes=0,
                flute_depth=0.0,
                curl_freq=RNG.uniform(0.95, 1.40),
                curl_phase=RNG.uniform(0, math.tau),
            )

    # Fine soft cheek-transition feather locks (so beard blends organically out of rosy cheeks!)
    for k in range(56):
        tu = lerp(-0.95, 0.95, (k + 0.5) / 56)
        at = abs(tu)
        if at < 0.20:
            continue
        rim_x = cx + tu * 0.088
        rim_z = lerp(mouth.z - 0.013, le_mid.z - 0.022, smoothstep(0.26, 0.94, at)) + RNG.uniform(-0.004, 0.005)
        rim_y = lerp(mouth.y + 0.002, ear_l.y - 0.004, at ** 1.65)
        root, rnorm = _snap_to_bvh(head_bvh, Vector((rim_x, rim_y, rim_z)), embed=0.0012)
        ln = RNG.uniform(0.022, 0.046)
        p1 = root + rnorm * 0.005 + Vector((tu * 0.006, -0.003, -ln * 0.5))
        p2 = root + rnorm * 0.009 + Vector((tu * 0.010, -0.002, -ln))
        add_hair_lock(b_bm, b_uv, b_sid, [root, p1, p2], 0.0034, 0.0020, 0.5, 0.004, RNG.random(), rings=6, segs=6, flutes=2, root_scale=0.35)

    # Subtle soul-patch tuft right beneath the smiling lower lip
    for k in range(11):
        tu = lerp(-1.0, 1.0, k / 10)
        root, rnorm = _snap_to_bvh(head_bvh, Vector((cx + tu * 0.011, mouth.y + 0.001, mouth.z - 0.0095)), embed=0.0015)
        ln = RNG.uniform(0.022, 0.036)
        p1 = root + rnorm * 0.006 + Vector((tu * 0.004, -0.002, -ln * 0.5))
        p2 = root + rnorm * 0.008 + Vector((tu * 0.005, 0.001, -ln))
        add_hair_lock(b_bm, b_uv, b_sid, [root, p1, p2], 0.0036, 0.0024, 0.3, 0.003, RNG.random(), rings=6, segs=6, flutes=2, root_scale=0.45)

    # Delicate silky backlit flyaway wisps (smooth high-ring gentle curves, zero zig-zags!)
    for k in range(64):
        tu = lerp(-0.98, 0.98, RNG.random())
        at = abs(tu)
        rim_x = cx + tu * 0.090
        rim_z = lerp(mouth.z - 0.024, le_mid.z - 0.024, at) - RNG.uniform(0.0, 0.07)
        rim_y = lerp(mouth.y - 0.012, ear_l.y, at ** 1.6)
        root = Vector((rim_x, rim_y - 0.016, rim_z))
        ln = RNG.uniform(0.08, 0.16)
        p1 = root + Vector((tu * 0.024 + RNG.uniform(-0.008, 0.008), -0.022, -ln * 0.35))
        p2 = root + Vector((tu * 0.042 + RNG.uniform(-0.012, 0.012), -0.016, -ln * 0.72))
        p3 = root + Vector((tu * 0.032 + RNG.uniform(-0.016, 0.016), 0.006, -ln))
        add_hair_lock(b_bm, b_uv, b_sid, [root, p1, p2, p3], 0.0018, 0.0013, RNG.uniform(-1.6, 1.6), RNG.uniform(0.007, 0.013), RNG.random(), rings=14, segs=6, flutes=0, curl_freq=RNG.uniform(0.85, 1.25))

    make_mesh_object("SantaBeard_Strands", b_bm, col, mats["beard"])

    # 3. Lush sweeping curled walrus mustache (anchored cleanly BELOW nose tip & nostrils, symmetrical warmth!)
    m_bm = bmesh.new()
    m_uv = m_bm.loops.layers.uv.new("UVMap")
    m_sid = m_bm.verts.layers.float.new("strand_id")
    # Also compute true philtrum center directly between nose tip and mouth center
    phil_z = lerp(mouth.z + 0.002, nose.z - 0.006, 0.52)
    for side in (-1.0, 1.0):
        for layer, cnt, w_b, th_b, fwd_p, len_m in [
            (0, 22, 0.0072, 0.0054, 0.009, 0.94),
            (1, 28, 0.0052, 0.0038, 0.016, 1.08),
        ]:
            for k in range(cnt):
                t = (k + RNG.uniform(0.15, 0.85)) / cnt
                rx = cx + side * (0.001 + t * 0.024)
                rz = phil_z - t * 0.0055 + RNG.uniform(-0.0018, 0.0018)
                root, _ = _snap_to_bvh(head_bvh, Vector((rx, mouth.y - 0.003, rz)), embed=0.002)
                # Keep y strictly close to symmetric philtrum plane (prevents BVH catching nostril on one side!)
                root.y = min(root.y, mouth.y + 0.008 * t + 0.002)
                span = lerp(0.062, 0.042, t) * len_m * RNG.uniform(0.92, 1.08)
                p0 = root
                p1 = root + Vector((side * span * 0.34, -fwd_p * (1.0 - 0.28 * t), -0.004 - 0.002 * t))
                p2 = root + Vector((side * span * 0.72, -fwd_p * 0.45 + 0.009, -0.018 - 0.004 * (1.0 - t)))
                tip_up = lerp(0.006, -0.006, t) + RNG.uniform(-0.004, 0.006)
                p3 = root + Vector((side * span * 1.02, 0.030 + t * 0.014, -0.028 + tip_up))
                add_hair_lock(
                    m_bm, m_uv, m_sid, [p0, p1, p2, p3],
                    width=w_b * RNG.uniform(0.88, 1.15),
                    thickness=th_b * RNG.uniform(0.88, 1.15),
                    twist_rad=side * RNG.uniform(0.5, 1.4),
                    curl_amp=RNG.uniform(0.0022, 0.0044),
                    strand_id=RNG.random(),
                    rings=12, segs=8, flutes=0, curl_freq=1.0, root_scale=0.52,
                )
    make_mesh_object("SantaMustache_Strands", m_bm, col, mats["beard"])

    # 4. Bushy warmly-arched white eyebrows (~52 locks per brow!)
    eb_bm = bmesh.new()
    eb_uv = eb_bm.loops.layers.uv.new("UVMap")
    eb_sid = eb_bm.verts.layers.float.new("strand_id")
    for side_s, side, e_in, e_out, e_mid in [("l", 1.0, le_in, le_out, le_mid), ("r", -1.0, re_in, re_out, re_mid)]:
        for layer, cnt, wb, tb, push in [(0, 24, 0.0046, 0.0032, 0.004), (1, 30, 0.0028, 0.0020, 0.0085)]:
            for k in range(cnt):
                t = (k + RNG.uniform(0.05, 0.95)) / cnt  # 0 = inner bridge -> 1 = outer temple
                bx = lerp(e_in.x - side * 0.003, e_out.x + side * 0.007, t)
                arch = math.sin((t ** 0.78) * math.pi) * 0.0068
                bz = e_mid.z + 0.0135 + arch + RNG.uniform(-0.0028, 0.0030)
                root, rnorm = _snap_to_bvh(head_bvh, Vector((bx, e_mid.y - 0.012, bz)), embed=0.0018)
                ln = lerp(0.014, 0.019, math.sin(t * math.pi)) * RNG.uniform(0.82, 1.22)
                # Inner elderly hairs sweep slightly upward-outward; outer sweep smoothly outward
                dir_v = Vector((side * lerp(0.58, 0.94, t), -0.34, lerp(0.68, -0.08, t) + RNG.uniform(-0.18, 0.22))).normalized()
                p1 = root + rnorm * push + dir_v * (ln * 0.52)
                p2 = root + rnorm * (push * 0.72) + dir_v * ln + Vector((0, 0.002, -0.001))
                add_hair_lock(
                    eb_bm, eb_uv, eb_sid, [root, p1, p2],
                    width=wb, thickness=tb, twist_rad=side * 0.5, curl_amp=0.0014,
                    strand_id=RNG.random(), rings=9, segs=8, flutes=0, root_scale=0.52,
                )
    make_mesh_object("SantaEyebrows_Strands", eb_bm, col, mats["beard"])

    # 5. Soft curling white hair & sideburns peeking out beneath hat brim around ears & nape
    h_bm = bmesh.new()
    h_uv = h_bm.loops.layers.uv.new("UVMap")
    h_sid = h_bm.verts.layers.float.new("strand_id")
    for k in range(118):
        # Wrap around from left temple -> back of head -> right temple
        ang = lerp(-0.16 * math.pi, 1.16 * math.pi, (k + RNG.uniform(0.1, 0.9)) / 118)
        # 0 = left (+X), pi/2 = back (+Y), pi = right (-X)
        dx = math.cos(ang)
        dy = math.sin(ang)
        bz = lerp(le_mid.z + 0.022, le_mid.z + 0.004, max(0.0, dy)) + RNG.uniform(-0.008, 0.012)
        seed = Vector((cx + dx * 0.102, hc.y + dy * 0.112 - 0.025, bz))
        root, rnorm = _snap_to_bvh(head_bvh, seed, embed=0.003)
        # Slightly tuck right over ear top or peek lushly behind ear
        ln = lerp(0.085, 0.135, 0.5 + 0.5 * dy) * RNG.uniform(0.80, 1.22)
        out_v = Vector((dx, dy, 0.0)).normalized()
        # Extra outward curl flare around ears & collar
        p1 = root + out_v * 0.018 + Vector((0, 0, -ln * 0.30))
        p2 = root + out_v * 0.028 + Vector((RNG.uniform(-0.008, 0.008), RNG.uniform(-0.006, 0.006), -ln * 0.68))
        p3 = root + out_v * 0.016 + Vector((math.copysign(0.008, dx), 0.008, -ln))
        add_hair_lock(
            h_bm, h_uv, h_sid, [root, p1, p2, p3],
            width=RNG.uniform(0.0090, 0.0140),
            thickness=RNG.uniform(0.0060, 0.0090),
            twist_rad=RNG.uniform(-1.6, 1.6),
            curl_amp=RNG.uniform(0.007, 0.013),
            strand_id=RNG.random(),
            rings=12, segs=8, flutes=0, curl_freq=RNG.uniform(1.0, 1.35),
        )
    make_mesh_object("SantaHair_Strands", h_bm, col, mats["beard"])
    log("Built 3-layer curly beard, mustache, eyebrows, and curling hair.")


def add_fur_tufts_on_mesh(
    target_bm: bmesh.BMesh,
    tuft_bm: bmesh.BMesh,
    uv_layer,
    sid_layer,
    count: int,
    length_range: Tuple[float, float] = (0.018, 0.032),
    width_range: Tuple[float, float] = (0.0075, 0.0125),
    droop: float = 0.45,
) -> None:
    """Scatter fluffy overlapping curved shearling-fur tufts across a mesh surface."""
    faces = list(target_bm.faces)
    if not faces:
        return
    areas = [f.calc_area() for f in faces]
    total = sum(areas)
    if total < 1e-8:
        return
    cum = []
    acc = 0.0
    for a in areas:
        acc += a / total
        cum.append(acc)

    import bisect
    for _ in range(count):
        fi = min(bisect.bisect_left(cum, RNG.random()), len(faces) - 1)
        f = faces[fi]
        vs = f.verts
        if len(vs) == 3:
            r1, r2 = RNG.random(), RNG.random()
            if r1 + r2 > 1.0:
                r1, r2 = 1.0 - r1, 1.0 - r2
            p = vs[0].co * (1 - r1 - r2) + vs[1].co * r1 + vs[2].co * r2
        else:
            u, v = RNG.random(), RNG.random()
            p = lerp_v(lerp_v(vs[0].co, vs[1].co, u), lerp_v(vs[3].co, vs[2].co, u), v)
        n = f.normal.normalized()
        ln = RNG.uniform(*length_range)
        w = RNG.uniform(*width_range)
        rand_t = Vector((RNG.uniform(-1, 1), RNG.uniform(-1, 1), RNG.uniform(-1, 1))).normalized()
        # Lay soft fluffy shearling tufts tangentially along the trim surface (no spiky porcupine needles!)
        tang = (rand_t - n * rand_t.dot(n))
        tang = tang.normalized() if tang.length > 1e-4 else Vector((1, 0, 0))
        # Fine silky flat-lying faux-fur locks with deeply embedded root caps (soft downy plush look, zero pellets!)
        d1 = (n * 0.24 + tang * 0.80 + Vector((0, 0, -droop * 0.85))).normalized()
        d2 = (n * 0.06 + tang * 0.82 + Vector((0, 0, -droop * 1.15))).normalized()
        p0 = p - n * 0.008
        ln_f = ln * 1.18
        p1 = p + d1 * (ln_f * 0.52)
        p2 = p1 + d2 * (ln_f * 0.58)
        w_soft = w * 0.48
        add_hair_lock(
            tuft_bm, uv_layer, sid_layer, [p0, p1, p2],
            width=w_soft, thickness=w_soft * 0.72, twist_rad=RNG.uniform(-0.9, 0.9),
            curl_amp=ln_f * 0.16, strand_id=RNG.random(),
            rings=5, segs=6, flutes=0, root_scale=0.22,
        )


def displace_shearling_bm(bm: bmesh.BMesh, amp: float = 0.010, freq: float = 32.0) -> None:
    """Billowy rounded lambskin wool-cloud puff displacement (1 - |noise|, zero jagged spikes!)."""
    bm.normal_update()
    for v in bm.verts:
        p = v.co * freq
        # Smooth rounded wool-cloud puffs
        b1 = 1.0 - abs(noise.noise(p))
        b2 = 1.0 - abs(noise.noise(p * 1.95 + Vector((4.2, -1.7, 2.9))))
        puff = (b1 * 0.72 + b2 * 0.28 - 0.58)
        v.co += v.normal * (puff * amp * 1.35)
    bm.normal_update()


# ---------------------------------------------------------------------------
# Tailored Wardrobe (built in posed space directly onto posed body BVH!)
# ---------------------------------------------------------------------------
def build_body_part_bvh(
    bm_obj: bpy.types.Object, ev_mesh: bpy.types.Mesh, exclude_bones: set
) -> BVHTree:
    body_vg = bm_obj.vertex_groups["body"].index
    excl_idx = {bm_obj.vertex_groups[n].index for n in exclude_bones if n in bm_obj.vertex_groups}
    keep = set()
    for v in bm_obj.data.vertices:
        if not any(g.group == body_vg and g.weight > 0.5 for g in v.groups):
            continue
        ew = sum(g.weight for g in v.groups if g.group in excl_idx)
        if ew < 0.35:
            keep.add(v.index)
    mw = bm_obj.matrix_world
    verts = [mw @ ev_mesh.vertices[i].co for i in range(len(ev_mesh.vertices))]
    polys = [p.vertices[:] for p in ev_mesh.polygons if all(vi in keep for vi in p.vertices)]
    return BVHTree.FromPolygons(verts, polys)


def build_coat_and_trim(
    rig: bpy.types.Object,
    torso_bvh: BVHTree,
    full_bvh: BVHTree,
    lm: Dict[str, Vector],
    col: bpy.types.Collection,
    mats: Dict[str, bpy.types.Material],
) -> Tuple[bpy.types.Object, BVHTree, List[Vector], List[Vector], List[Vector], List[Vector]]:
    """Build tailored crimson velvet coat with organic cloth folds, sleeves, capelet & plush fur."""
    bpy.context.view_layer.update()
    mw = rig.matrix_world
    pelvis = mw @ rig.pose.bones["pelvis"].head
    sp1 = mw @ rig.pose.bones["spine_01"].head
    sp2 = mw @ rig.pose.bones["spine_02"].head
    sp3 = mw @ rig.pose.bones["spine_03"].head
    neck = mw @ rig.pose.bones["neck_01"].head
    sh_l = mw @ rig.pose.bones["upperarm_l"].head
    sh_r = mw @ rig.pose.bones["upperarm_r"].head
    el_l = mw @ rig.pose.bones["lowerarm_l"].head
    el_r = mw @ rig.pose.bones["lowerarm_r"].head
    wr_l = mw @ rig.pose.bones["hand_l"].head
    wr_r = mw @ rig.pose.bones["hand_r"].head
    th_l = mw @ rig.pose.bones["thigh_l"].head
    th_r = mw @ rig.pose.bones["thigh_r"].head
    kn_l = mw @ rig.pose.bones["calf_l"].head
    kn_r = mw @ rig.pose.bones["calf_r"].head

    z_hem = 0.655
    z_belt = 1.075
    z_collar = neck.z + 0.008

    # Spine centerline helper from hem to collar
    hip_mid = 0.5 * (th_l + th_r)
    knee_mid = 0.5 * (kn_l + kn_r)
    spine_pts = [
        lerp_v(knee_mid, hip_mid, 0.35),
        hip_mid,
        pelvis,
        sp1,
        sp2,
        sp3,
        lerp_v(sp3, neck, 0.62),
        neck + Vector((0, 0, 0.015)),
    ]

    def spine_at_z(z: float) -> Vector:
        best = spine_pts[0]
        for i in range(len(spine_pts) - 1):
            a, b = spine_pts[i], spine_pts[i + 1]
            if (a.z <= z <= b.z) or (b.z <= z <= a.z):
                t = (z - a.z) / max(abs(b.z - a.z), 1e-5)
                return lerp_v(a, b, clamp(t, 0.0, 1.0))
        return spine_pts[-1] if z > spine_pts[-1].z else best

    # --- 1. Coat Torso + Flared A-line Skirt ---
    rings = 56
    segs = 72
    bm = bmesh.new()
    grid: List[List[bmesh.types.BMVert]] = []
    belt_ring: List[Vector] = []
    hem_ring: List[Vector] = []
    collar_ring: List[Vector] = []
    placket_pts: List[Vector] = []

    # Pre-sample raw radii for smooth tailored envelope
    raw_r = np.zeros((rings, segs), dtype=np.float32)
    zs = np.linspace(z_hem, z_collar, rings)
    angles = np.linspace(-math.pi, math.pi, segs, endpoint=False)  # 0 = front (-Y)

    # Coat front-facing angle offset (follows torso twist slightly)
    sh_vec = (sh_l - sh_r)
    sh_vec.z = 0
    front_yaw = math.atan2(sh_vec.y, sh_vec.x)  # 0 if shoulders along +X

    for ir, z in enumerate(zs):
        c = spine_at_z(float(z))
        # Height zones
        is_skirt = smoothstep(z_belt, z_hem, float(z))
        is_sh = smoothstep(z_belt + 0.14, sh_l.z, float(z)) * (1.0 - smoothstep(sh_l.z + 0.04, z_collar, float(z)))
        is_neck = smoothstep(sh_l.z + 0.015, z_collar, float(z))
        for ia, a in enumerate(angles):
            wa = float(a) + front_yaw
            d = Vector((math.sin(wa), -math.cos(wa), 0.0))
            hit, _, _, dist = torso_bvh.ray_cast(c, d, 0.55)
            if hit is not None and dist > 0.04:
                r = dist
            else:
                r = 0.16
            # Also check outward-in raycast from outside in case ray missed hollow
            hit2, _, _, dist2 = torso_bvh.ray_cast(c + d * 0.55, -d, 0.55)
            if hit2 is not None:
                r2 = 0.55 - dist2
                r = max(r, r2)

            # Tailored heavy winter velvet ease + stout grandfatherly silhouette
            front_f = max(0.0, math.cos(float(a)))
            side_f = abs(math.sin(float(a)))
            ease = 0.022 + 0.010 * front_f
            # Generous cozy belly contour centered around z_belt + 0.06
            belly = math.exp(-((float(z) - (z_belt + 0.06)) / 0.145) ** 2) * (front_f ** 1.3)
            ease += 0.036 * belly
            # Broad padded tailored shoulders
            ease += 0.028 * is_sh * (side_f ** 1.2)
            # Clean tailored cinch right at belt waist (belt curves slightly down in front under belly!)
            belt_z_a = z_belt - 0.026 * (front_f ** 1.6) + 0.014 * max(0.0, -math.cos(float(a)))
            cinch = math.exp(-((float(z) - belt_z_a) / 0.055) ** 2)
            ease -= 0.028 * cinch
            # Heavy tailored A-line flare skirt (smoothly drapes over both posed thighs!)
            if float(z) < z_belt:
                min_skirt_r = lerp(0.205 + 0.028 * front_f + 0.020 * side_f, 0.285 + 0.038 * front_f + 0.025 * side_f, is_skirt ** 0.88)
                r = max(r + 0.028, min_skirt_r)
                ease = 0.012
            # Smooth collar taper around neck
            if is_neck > 0.0:
                collar_r = 0.098 + 0.010 * front_f
                r = lerp(r + ease, collar_r, is_neck ** 0.85)
                ease = 0.0

            raw_r[ir, ia] = r + ease

    # Smooth the tailored radius envelope horizontally & vertically (removes raw body lumps!)
    def smooth_wrap_2d(arr: np.ndarray, sig_a: int, sig_z: int, passes: int = 3) -> np.ndarray:
        out = arr.copy()
        for _ in range(passes):
            if sig_a > 0:
                acc = np.zeros_like(out)
                for k in range(-sig_a, sig_a + 1):
                    acc += np.roll(out, k, axis=1)
                out = acc / (2 * sig_a + 1)
            if sig_z > 0:
                pad = np.pad(out, ((sig_z, sig_z), (0, 0)), mode="edge")
                acc = np.zeros_like(out)
                for k in range(2 * sig_z + 1):
                    acc += pad[k : k + out.shape[0], :]
                out = acc / (2 * sig_z + 1)
        return out

    base_r = smooth_wrap_2d(raw_r, sig_a=3, sig_z=2, passes=4)
    # Re-apply crisp belt waist cinch after smoothing so the waist really cinches!
    for ir, z in enumerate(zs):
        for ia, a in enumerate(angles):
            front_f = max(0.0, math.cos(float(a)))
            back_f = max(0.0, -math.cos(float(a)))
            belt_z_a = z_belt - 0.026 * (front_f ** 1.6) + 0.014 * back_f
            cinch = math.exp(-((float(z) - belt_z_a) / 0.044) ** 2)
            base_r[ir, ia] -= 0.022 * cinch

    # Add rich, authentic organic cloth folds & draped skirt flutes!
    for ir, z in enumerate(zs):
        c = spine_at_z(float(z))
        is_skirt = smoothstep(z_belt, z_hem, float(z))
        is_neck = smoothstep(sh_l.z + 0.01, z_collar, float(z))
        row = []
        for ia, a in enumerate(angles):
            af = float(a)
            wa = af + front_yaw
            d = Vector((math.sin(wa), -math.cos(wa), 0.0))
            front_f = max(0.0, math.cos(af))
            back_f = max(0.0, -math.cos(af))
            belt_z_a = z_belt - 0.026 * (front_f ** 1.6) + 0.014 * back_f
            dz_b = float(z) - belt_z_a

            r = float(base_r[ir, ia])
            # Radial gathering folds fanning above & below the cinched belt (bold, realistic heavy velvet!)
            waist_env = math.exp(-((abs(dz_b) - 0.062) / 0.115) ** 2) * (1.0 - is_neck)
            fold1 = math.sin(af * 11.0 + dz_b * 8.5 + 0.8) * 0.58
            fold2 = math.sin(af * 19.0 - dz_b * 5.6 + 2.1) * 0.30
            fold3 = fbm3(Vector((math.sin(af) * 3.4, math.cos(af) * 3.4, float(z) * 5.8)), 3) * 0.90
            r += (fold1 + fold2 + fold3) * 0.0155 * waist_env

            # Graceful heavy vertical drapery pleats down the flared coat skirt!
            if is_skirt > 0.0:
                pleat_a = math.sin(af * 9.0 + 0.45 + 0.42 * is_skirt)
                pleat_b = math.sin(af * 15.0 - 1.15 - 0.30 * is_skirt)
                pleat_c = fbm3(Vector((math.sin(af) * 2.6, math.cos(af) * 2.6, float(z) * 3.2 + 4.0)), 2)
                r += (pleat_a * 0.022 + pleat_b * 0.011 + pleat_c * 0.014) * (is_skirt ** 0.65)

            # Diagonal chest/shoulder drag fold toward raised waving right arm (af ~ -pi/2)
            drag = math.exp(-((af + 1.15) / 0.82) ** 2) * math.exp(-((float(z) - 1.30) / 0.16) ** 2)
            r += math.sin((float(z) * 56.0) - af * 6.5) * 0.0085 * drag

            # Subtle front hem slight dip / organic wave
            zv = float(z)
            if ir < 6:
                zv += math.sin(af * 8.0 + 0.45) * 0.005 * (1.0 - ir / 6.0)
            p = Vector((c.x + d.x * r, c.y + d.y * r, zv))
            # Never clip inside posed legs/body
            if float(z) < z_belt - 0.06:
                hl, hn, _, _ = full_bvh.find_nearest(p)
                if hl is not None and (p - hl).dot(hn) < 0.018:
                    p = hl + hn * 0.018
            row.append(bm.verts.new(p))
        grid.append(row)

    for ir in range(rings - 1):
        for ia in range(segs):
            ian = (ia + 1) % segs
            f = bm.faces.new((grid[ir][ia], grid[ir][ian], grid[ir + 1][ian], grid[ir + 1][ia]))
            f.smooth = True

    # Collect exact seam rings for fur trim & belt
    hem_ring = [v.co.copy() for v in grid[0]]
    collar_ring = [v.co.copy() for v in grid[-1]]
    front_ia = segs // 2  # angle = 0 -> front (-Y)
    for ir in range(rings):
        placket_pts.append(grid[ir][front_ia].co.copy())
    for ia in range(segs):
        af = float(angles[ia])
        front_f = max(0.0, math.cos(af))
        back_f = max(0.0, -math.cos(af))
        belt_z_a = z_belt - 0.026 * (front_f ** 1.6) + 0.014 * back_f
        # Interpolate vertex along column ia at belt_z_a
        f_ir = clamp((belt_z_a - z_hem) / (z_collar - z_hem) * (rings - 1), 0, rings - 1.001)
        i0 = int(f_ir)
        t0 = f_ir - i0
        belt_ring.append(lerp_v(grid[i0][ia].co, grid[i0 + 1][ia].co, t0))

    # --- 2. Tailored Sleeves (with real elbow-bend compression folds!) ---
    cuff_rings = {}
    for side, sh, el, wr, b_sign in [("l", sh_l, el_l, wr_l, 1.0), ("r", sh_r, el_r, wr_r, -1.0)]:
        # Slight inward shoulder root so sleeve embeds cleanly into coat torso with tailored cap
        sh_in = lerp_v(sh, Vector((spine_at_z(sh.z).x, spine_at_z(sh.z).y, sh.z - 0.025)), 0.34)
        # Bend-inside vector at elbow
        u_dir = (sh - el).normalized()
        l_dir = (wr - el).normalized()
        in_bend = (u_dir + l_dir)
        in_bend = in_bend.normalized() if in_bend.length > 0.05 else Vector((0, -1, 0))

        # Slight upward curve at shoulder cap + natural path to wrist
        pts = [
            sh_in + Vector((0, 0, 0.010)),
            sh + Vector((0, 0, 0.012)),
            lerp_v(sh, el, 0.55) + Vector((0, 0, -0.006)),
            el,
            lerp_v(el, wr, 0.55),
            wr - l_dir * 0.012,
        ]
        s_rings = 34
        s_segs = 32
        sampled = [catmull_rom(pts, i / (s_rings - 1)) for i in range(s_rings)]
        _, norms, binorms = parallel_transport_frames(sampled, Vector((0, 0, 1)))
        s_grid = []
        for i in range(s_rings):
            t = i / (s_rings - 1)
            # Tailored winter sleeve radius: generous shoulder cap -> full upper arm -> elbow -> gentle taper into fur cuff
            if t < 0.22:
                r_base = lerp(0.118, 0.098, smoothstep(0.0, 0.22, t))
            elif t < 0.62:
                r_base = lerp(0.098, 0.084, smoothstep(0.22, 0.62, t))
            else:
                r_base = lerp(0.084, 0.068, smoothstep(0.62, 1.0, t))
            row = []
            for j in range(s_segs):
                ph = (j / s_segs) * math.tau
                rad_d = (norms[i] * math.cos(ph) + binorms[i] * math.sin(ph)).normalized()
                # Subtle tailored oval shoulder height
                sh_oval = 1.0 + 0.14 * (1.0 - smoothstep(0.0, 0.28, t)) * (rad_d.z ** 2)
                r = r_base * sh_oval
                # Real inner-elbow compression folds (crisp expressive velvet creases!)
                el_env = math.exp(-((t - 0.58) / 0.15) ** 2)
                in_f = max(0.0, rad_d.dot(in_bend))
                el_fold = math.sin(t * 76.0 + math.sin(ph * 2.0) * 0.9) * 0.0145 * el_env * (0.25 + 1.05 * in_f)
                # Subtle outer elbow pull tension & forearm drape
                cuff_env = math.exp(-((t - 0.90) / 0.10) ** 2)
                cuff_fold = math.sin(ph * 8.0 + t * 14.0) * 0.0072 * cuff_env
                # Subtle armpit/shoulder creases
                arm_env = math.exp(-((t - 0.20) / 0.12) ** 2)
                arm_fold = math.sin(t * 62.0 + ph * 3.0) * 0.0075 * arm_env * max(0.0, -rad_d.z)
                nval = fbm3(sampled[i] * 14.0 + rad_d * 2.5, 2) * 0.0038
                r += el_fold + cuff_fold + arm_fold + nval
                row.append(bm.verts.new(sampled[i] + rad_d * r))
            s_grid.append(row)
        for i in range(s_rings - 1):
            for j in range(s_segs):
                jn = (j + 1) % s_segs
                f = bm.faces.new((s_grid[i][j], s_grid[i][jn], s_grid[i + 1][jn], s_grid[i + 1][j]))
                f.smooth = True
        cuff_rings[side] = [v.co.copy() for v in s_grid[-2]]

    coat_obj = make_mesh_object("SantaCoat", bm, col, mats["velvet_coat"])
    smod = coat_obj.modifiers.new("Solidify", "SOLIDIFY")
    smod.thickness = 0.0075
    smod.offset = -1.0
    sub = coat_obj.modifiers.new("Subsurf", "SUBSURF")
    sub.levels = 1
    sub.render_levels = 1

    bpy.context.view_layer.update()
    coat_bvh = build_bvh(coat_obj)

    # --- 3. Plush Sculpted Faux-Fur Trim (Collar, Front Placket, Hem, Cuffs) + Gold Brocade Braid ---
    fur_base_bm = bmesh.new()
    fur_tuft_bm = bmesh.new()
    ft_uv = fur_tuft_bm.loops.layers.uv.new("UVMap")
    ft_sid = fur_tuft_bm.verts.layers.float.new("strand_id")
    braid_bm = bmesh.new()

    def add_fur_tube(
        loop_pts: Sequence[Vector],
        rx: float,
        rz: float,
        closed: bool,
        tufts: int,
        out_bias: Optional[Vector] = None,
        t_segs: int = 18,
        disp_amp: float = 0.011,
        add_braid_off: Optional[Vector] = None,
    ) -> None:
        pts = list(loop_pts)
        n = len(pts)
        if closed:
            pts_ext = [pts[-1]] + pts + [pts[0], pts[1]]
            tangents = [(pts[(i + 1) % n] - pts[(i - 1) % n]).normalized() for i in range(n)]
            center_loop = sum(pts, Vector()) / n
        else:
            tangents, _, _ = parallel_transport_frames(pts, Vector((0, -1, 0)))
            center_loop = None

        sub_bm = bmesh.new()
        t_grid = []
        b_pts = []
        for i in range(n):
            p = pts[i]
            t = tangents[i]
            if out_bias is not None:
                o = (out_bias - t * out_bias.dot(t)).normalized()
            elif center_loop is not None:
                o = (p - center_loop)
                o.z = 0
                o = (o - t * o.dot(t)).normalized() if o.length > 1e-4 else Vector((0, -1, 0))
            else:
                o = Vector((0, -1, 0))
                o = (o - t * o.dot(t)).normalized()
            b = t.cross(o).normalized()
            row = []
            for j in range(t_segs):
                ph = (j / t_segs) * math.tau
                q = p + o * (math.cos(ph) * rx) + b * (math.sin(ph) * rz)
                row.append(sub_bm.verts.new(q))
            t_grid.append(row)
            if add_braid_off is not None:
                b_pts.append(p + add_braid_off + o * (rx * 0.15))

        cnt_r = n if closed else n - 1
        for i in range(cnt_r):
            inext = (i + 1) % n
            for j in range(t_segs):
                jn = (j + 1) % t_segs
                f = sub_bm.faces.new((t_grid[i][j], t_grid[inext][j], t_grid[inext][jn], t_grid[i][jn]))
                f.smooth = True
        if not closed:
            sub_bm.faces.new(t_grid[0][::-1])
            sub_bm.faces.new(t_grid[-1])

        displace_shearling_bm(sub_bm, amp=disp_amp, freq=38.0)
        add_fur_tufts_on_mesh(sub_bm, fur_tuft_bm, ft_uv, ft_sid, count=tufts, length_range=(0.018, 0.032), width_range=(0.0085, 0.0135), droop=0.52)

        # Merge sub_bm into fur_base_bm
        sub_bm.verts.index_update()
        vmap = {v.index: fur_base_bm.verts.new(v.co) for v in sub_bm.verts}
        for f in sub_bm.faces:
            try:
                nf = fur_base_bm.faces.new([vmap[v.index] for v in f.verts])
                nf.smooth = True
            except ValueError:
                pass
        sub_bm.free()

        # Optional subtle antique-gold woven brocade piping right along the fur-to-velvet seam
        if b_pts:
            bn = len(b_pts)
            bt = [(b_pts[(i + 1) % bn] - b_pts[(i - 1) % bn]).normalized() for i in range(bn)] if closed else tangents
            bg = []
            for i in range(bn):
                t_v = bt[i]
                o_v = (b_pts[i] - center_loop).normalized() if center_loop is not None else Vector((0, -1, 0))
                o_v = (o_v - t_v * o_v.dot(t_v)).normalized()
                b_v = t_v.cross(o_v).normalized()
                bg.append([braid_bm.verts.new(b_pts[i] + o_v * math.cos(k * math.tau / 8) * 0.0055 + b_v * math.sin(k * math.tau / 8) * 0.0055) for k in range(8)])
            for i in range(bn if closed else bn - 1):
                inext = (i + 1) % bn
                for k in range(8):
                    kn = (k + 1) % 8
                    braid_bm.faces.new((bg[i][k], bg[inext][k], bg[inext][kn], bg[i][kn])).smooth = True

    # Coat hem plush fur band (rich ~9 cm tall fluffy trim!)
    hem_center = sum(hem_ring, Vector()) / len(hem_ring)
    hem_pts = [p + (Vector((p.x - hem_center.x, p.y - hem_center.y, 0)).normalized()) * 0.008 + Vector((0, 0, 0.012)) for p in hem_ring]
    add_fur_tube(hem_pts, rx=0.030, rz=0.046, closed=True, tufts=620, t_segs=26, disp_amp=0.012, add_braid_off=Vector((0, 0, 0.048)))

    # Plush shawl collar wrapping warmly around neck — tucked slightly flatter/back at front center behind the beard!
    col_c = sum(collar_ring, Vector()) / len(collar_ring)
    col_pts = []
    for p in collar_ring:
        rad_v = Vector((p.x - col_c.x, p.y - col_c.y, 0.0))
        rn = rad_v.normalized() if rad_v.length > 1e-4 else Vector((0, -1, 0))
        front_f = max(0.0, -rn.y) ** 1.5
        col_pts.append(p + rn * lerp(0.024, -0.012, front_f) + Vector((0, 0, -0.008 - 0.022 * front_f)))
    add_fur_tube(col_pts, rx=0.036, rz=0.036, closed=True, tufts=360, t_segs=26, disp_amp=0.010, add_braid_off=Vector((0, 0, -0.038)))

    # Front center fur placket — leave a clean gap right behind the black leather belt & brass buckle!
    z_front_belt = z_belt - 0.026
    lower_p = [p + Vector((0, -0.006, 0)) for p in placket_pts if p.z < z_front_belt - 0.056]
    upper_p = [p + Vector((0, -0.006, 0)) for p in placket_pts if p.z > z_front_belt + 0.056]
    if len(lower_p) >= 4:
        add_fur_tube(lower_p, rx=0.020, rz=0.044, closed=False, tufts=220, out_bias=Vector((0, -1, 0)), disp_amp=0.009, t_segs=24, add_braid_off=Vector((0.044, 0.003, 0)))
        add_fur_tube(lower_p, rx=0.001, rz=0.001, closed=False, tufts=0, out_bias=Vector((0, -1, 0)), disp_amp=0.0, add_braid_off=Vector((-0.044, 0.003, 0)))
    if len(upper_p) >= 4:
        add_fur_tube(upper_p, rx=0.020, rz=0.044, closed=False, tufts=210, out_bias=Vector((0, -1, 0)), disp_amp=0.009, t_segs=24, add_braid_off=Vector((0.044, 0.003, 0)))
        add_fur_tube(upper_p, rx=0.001, rz=0.001, closed=False, tufts=0, out_bias=Vector((0, -1, 0)), disp_amp=0.0, add_braid_off=Vector((-0.044, 0.003, 0)))

    # Sleeve fur cuffs (lush rolled shearling framing each gloved wrist!)
    for side, wr, el in [("l", wr_l, el_l), ("r", wr_r, el_r)]:
        f_dir = (wr - el).normalized()
        cpts = cuff_rings[side]
        cc = sum(cpts, Vector()) / len(cpts)
        # Slightly shift right over glove/sleeve seam
        shifted = [p + f_dir * 0.006 for p in cpts]
        # Compute local outward vectors manually via center cc
        sub_bm = bmesh.new()
        n = len(shifted)
        t_segs = 18
        tg = []
        bg = []
        for i in range(n):
            p = shifted[i]
            t_v = (shifted[(i + 1) % n] - shifted[(i - 1) % n]).normalized()
            o_v = (p - cc)
            o_v = (o_v - t_v * o_v.dot(t_v)).normalized()
            b_v = t_v.cross(o_v).normalized()
            tg.append([sub_bm.verts.new(p + o_v * (math.cos(j * math.tau / t_segs) * 0.028) + b_v * (math.sin(j * math.tau / t_segs) * 0.040)) for j in range(t_segs)])
            bp_c = p - f_dir * 0.040 + o_v * 0.004
            bg.append([braid_bm.verts.new(bp_c + o_v * math.cos(k * math.tau / 8) * 0.0048 + f_dir * math.sin(k * math.tau / 8) * 0.0048) for k in range(8)])
        for i in range(n):
            inext = (i + 1) % n
            for j in range(t_segs):
                jn = (j + 1) % t_segs
                sub_bm.faces.new((tg[i][j], tg[inext][j], tg[inext][jn], tg[i][jn])).smooth = True
            for k in range(8):
                kn = (k + 1) % 8
                braid_bm.faces.new((bg[i][k], bg[inext][k], bg[inext][kn], bg[i][kn])).smooth = True
        displace_shearling_bm(sub_bm, amp=0.010, freq=44.0)
        add_fur_tufts_on_mesh(sub_bm, fur_tuft_bm, ft_uv, ft_sid, count=240, length_range=(0.015, 0.028), width_range=(0.008, 0.0125), droop=0.35)
        sub_bm.verts.index_update()
        vmap = {v.index: fur_base_bm.verts.new(v.co) for v in sub_bm.verts}
        for f in sub_bm.faces:
            try:
                fur_base_bm.faces.new([vmap[v.index] for v in f.verts]).smooth = True
            except ValueError:
                pass
        sub_bm.free()

    # Remove degenerate orphan verts in fur_base_bm from double-braid trick
    bmesh.ops.delete(fur_base_bm, geom=[v for v in fur_base_bm.verts if not v.link_faces], context="VERTS")
    fur_obj = make_mesh_object("SantaFur_Trim_Base", fur_base_bm, col, mats["fur"])
    sub_f = fur_obj.modifiers.new("Subsurf", "SUBSURF")
    sub_f.levels = 1
    sub_f.render_levels = 1
    make_mesh_object("SantaFur_Trim_Tufts", fur_tuft_bm, col, mats["fur"])
    make_mesh_object("SantaCoat_GoldBraid", braid_bm, col, mats["gold_braid"])
    # Rebuild coat_bvh including fur_obj so the beard cascades cleanly OVER the collar & upper placket!
    bpy.context.view_layer.update()
    deps_c = bpy.context.evaluated_depsgraph_get()
    all_v, all_p = [], []
    for co_o in (coat_obj, fur_obj):
        ev_c = co_o.evaluated_get(deps_c)
        mc = ev_c.to_mesh()
        mc.transform(co_o.matrix_world)
        off = len(all_v)
        all_v.extend(v.co.copy() for v in mc.vertices)
        all_p.extend(tuple(vi + off for vi in p.vertices) for p in mc.polygons)
        ev_c.to_mesh_clear()
    coat_bvh = BVHTree.FromPolygons(all_v, all_p)
    log("Built tailored velvet coat, sleeves, gold brocade piping, and plush shearling trim.")
    return coat_obj, coat_bvh, belt_ring, hem_ring, collar_ring, placket_pts


def build_trousers_and_boots(
    rig: bpy.types.Object,
    full_bvh: BVHTree,
    col: bpy.types.Collection,
    mats: Dict[str, bpy.types.Material],
) -> None:
    """Build draped velvet trousers blousing into tall cuffed black pebbled-leather boots."""
    mw = rig.matrix_world
    t_bm = bmesh.new()
    boot_bm = bmesh.new()
    sole_bm = bmesh.new()
    buckle_bm = bmesh.new()
    fur_bm = bmesh.new()
    ft_bm = bmesh.new()
    ft_uv = ft_bm.loops.layers.uv.new("UVMap")
    ft_sid = ft_bm.verts.layers.float.new("strand_id")

    for side, s_sign in [("l", 1.0), ("r", -1.0)]:
        hip = mw @ rig.pose.bones[f"thigh_{side}"].head
        knee = mw @ rig.pose.bones[f"calf_{side}"].head
        ank = mw @ rig.pose.bones[f"foot_{side}"].head
        toe = mw @ rig.pose.bones[f"foot_{side}"].tail

        # 1. Trousers leg from pelvis/hip blousing softly ABOVE boot cuff (Z ~ 0.38) then tucking cleanly inside (Z ~ 0.30)
        z_boot_top = 0.355
        tuck_pt = Vector((lerp(knee.x, ank.x, 0.50), lerp(knee.y, ank.y, 0.50), z_boot_top + 0.032))
        in_boot = Vector((lerp(knee.x, ank.x, 0.58), lerp(knee.y, ank.y, 0.58), z_boot_top - 0.048))
        pts = [
            hip + Vector((0, 0, 0.04)),
            lerp_v(hip, knee, 0.50),
            knee,
            tuck_pt,
            in_boot,
        ]
        rings = 28
        segs = 28
        sampled = [catmull_rom(pts, i / (rings - 1)) for i in range(rings)]
        _, norms, binorms = parallel_transport_frames(sampled, Vector((0, -1, 0)))
        grid = []
        for i in range(rings):
            t = i / (rings - 1)
            pz = sampled[i].z
            if pz > z_boot_top + 0.045:
                rb = lerp(0.118, 0.094, smoothstep(hip.z, z_boot_top + 0.055, pz))
            else:
                # Taper strictly inside boot shaft (0.042 < 0.068 boot cuff radius) so white fur rim shows 360°!
                rb = lerp(0.094, 0.040, smoothstep(z_boot_top + 0.045, z_boot_top + 0.006, pz))
            blouse = math.exp(-((pz - (z_boot_top + 0.068)) / 0.038) ** 2) * 0.018
            row = []
            for j in range(segs):
                ph = (j / segs) * math.tau
                rd = (norms[i] * math.cos(ph) + binorms[i] * math.sin(ph)).normalized()
                # Horizontal blousing folds strictly ABOVE the boot cuff + soft knee creases
                kn_fold = math.sin(t * 58.0 + math.sin(ph * 2.0)) * 0.005 * math.exp(-((t - 0.50) / 0.10) ** 2)
                above_w = smoothstep(z_boot_top + 0.012, z_boot_top + 0.038, pz)
                bl_fold = math.sin(pz * 155.0 + ph * 2.0) * 0.0075 * math.exp(-((pz - (z_boot_top + 0.068)) / 0.038) ** 2)
                nv = fbm3(sampled[i] * 12.0 + rd * 2.0, 2) * 0.0035
                row.append(t_bm.verts.new(sampled[i] + rd * (rb + (blouse + kn_fold + bl_fold + nv) * above_w)))
            grid.append(row)
        for i in range(rings - 1):
            for j in range(segs):
                jn = (j + 1) % segs
                t_bm.faces.new((grid[i][j], grid[i][jn], grid[i + 1][jn], grid[i + 1][j])).smooth = True

        # 2. Tall black leather winter boot (shaft + vamp + toe box + welted sole + stacked heel!)
        fwd = Vector((toe.x - ank.x, toe.y - ank.y, 0.0)).normalized()
        up = Vector((0, 0, 1))
        right = fwd.cross(up).normalized()
        heel_c = Vector((ank.x, ank.y, 0.0))

        def to_boot_w(lx: float, ly: float, lz: float) -> Vector:
            # ly = forward (+ toward toe), lx = right, lz = up from Z = 0
            return heel_c + right * lx + fwd * ly + up * lz

        # Boot horizontal footprint envelope (keep hw non-zero at ends so sin(a)*hw traces a smooth round toe/heel — NO cusp!)
        def foot_profile(u: float) -> Tuple[float, float]:
            """u in [0, 1] -> (half_width_x, center_x_offset)."""
            if u < 0.30:
                hw = lerp(0.046, 0.048, smoothstep(0.0, 0.30, u))
            elif u < 0.50:
                hw = lerp(0.048, 0.044, smoothstep(0.30, 0.50, u))  # subtle sleek waist arch
            elif u < 0.74:
                hw = lerp(0.044, 0.058, smoothstep(0.50, 0.74, u))  # wide comfortable ball
            else:
                hw = lerp(0.058, 0.052, smoothstep(0.74, 1.0, u))   # smooth broad rounded winter boot toe!
            cx_off = s_sign * -0.004 * math.sin(u * math.pi)
            return hw, cx_off

        # 2a. Boot lower foot (vamp + toe box + heel counter) sculpted as lofted vertical rings Z = 0.022 -> 0.14
        # Plus boot shaft Z = 0.11 -> 0.355 seamlessly merging!
        y_back = -0.072
        y_front = 0.212
        b_rings = 24
        b_segs = 36
        b_grid = []
        shaft_top_ring = []
        for ir in range(b_rings):
            t = ir / (b_rings - 1)
            z = lerp(0.024, z_boot_top, t)
            # Foot shrinks back into ankle shaft as z rises from 0.024 -> 0.145
            toe_t = smoothstep(0.024, 0.135, z)
            y_f = lerp(y_front, 0.068, toe_t ** 0.62)
            # Crisp rounded winter toe dome cap
            if z < 0.062:
                y_f = lerp(y_front, y_front - 0.012, ((z - 0.024) / 0.038) ** 2)
            elif z < 0.135:
                y_f = lerp(y_front - 0.012, 0.068, ((z - 0.062) / 0.073) ** 0.78)
            y_b = lerp(y_back, -0.064, smoothstep(0.024, 0.16, z))
            # Shaft tapers slightly at ankle, then flares gently to mid-calf
            shaft_flare = 0.018 * smoothstep(0.16, z_boot_top, z)
            y_f += shaft_flare
            y_b -= shaft_flare * 0.85
            y_mid = 0.5 * (y_f + y_b)
            ry = 0.5 * (y_f - y_b)

            # Follow slight calf slant along shaft
            calf_off = lerp_v(Vector((0, 0, 0)), Vector(((knee.x - ank.x) * 0.42, (knee.y - ank.y) * 0.42, 0.0)), smoothstep(0.11, z_boot_top, z))
            row = []
            for ia in range(b_segs):
                a = (ia / b_segs) * math.tau  # 0 = forward, pi = back
                ly = y_mid + math.cos(a) * ry
                u = clamp((ly - y_back) / (y_front - y_back), 0.0, 1.0)
                hw_foot, cx_f = foot_profile(u)
                hw_shaft = 0.062 + shaft_flare * 0.95
                hw = lerp(hw_foot, hw_shaft, smoothstep(0.09, 0.18, z))
                sa = math.sin(a)
                lx = cx_f * (1.0 - toe_t) + sa * hw

                # Realistic horizontal leather ankle-flex creases on front instep!
                instep = math.exp(-((z - 0.135) / 0.042) ** 2) * max(0.0, math.cos(a)) ** 1.3
                crease = math.sin(z * 145.0 + math.cos(a) * 1.6) * 0.0038 * instep
                p = to_boot_w(lx, ly + crease, z) + calf_off
                row.append(boot_bm.verts.new(p))
            b_grid.append(row)
            if ir == b_rings - 1:
                shaft_top_ring = [v.co.copy() for v in row]

        for ir in range(b_rings - 1):
            for ia in range(b_segs):
                ian = (ia + 1) % b_segs
                boot_bm.faces.new((b_grid[ir][ia], b_grid[ir][ian], b_grid[ir + 1][ian], b_grid[ir + 1][ia])).smooth = True
        # Slight rolled inner cuff collar at boot top
        boot_bm.faces.new(b_grid[0][::-1])

        # Folded leather outer top cuff band (classic heavy Santa winter boot)
        cuff_c = sum(shaft_top_ring, Vector()) / len(shaft_top_ring)
        cg = []
        for ic in range(6):
            tc = ic / 5.0
            cz = lerp(0.0, -0.068, tc)
            out_r = 0.011 + 0.003 * math.sin(tc * math.pi)
            row = []
            for p in shaft_top_ring:
                rv = Vector((p.x - cuff_c.x, p.y - cuff_c.y, 0.0)).normalized()
                row.append(boot_bm.verts.new(p + rv * out_r + Vector((0, 0, cz))))
            cg.append(row)
        for ic in range(5):
            for ia in range(b_segs):
                ian = (ia + 1) % b_segs
                boot_bm.faces.new((cg[ic][ia], cg[ic][ian], cg[ic + 1][ian], cg[ic + 1][ia])).smooth = True
        # Bridge top of cuff to shaft top
        for ia in range(b_segs):
            ian = (ia + 1) % b_segs
            boot_bm.faces.new((b_grid[-1][ia], b_grid[-1][ian], cg[0][ian], cg[0][ia])).smooth = True

        # Thin plush ivory shearling lining rim peeking neatly along boot cuff top!
        sub_fb = bmesh.new()
        n = len(shaft_top_ring)
        fg = []
        for i in range(n):
            p = shaft_top_ring[i] + Vector((0, 0, 0.008))
            tv = (shaft_top_ring[(i + 1) % n] - shaft_top_ring[(i - 1) % n]).normalized()
            ov = (p - cuff_c)
            ov.z = 0
            ov = ov.normalized()
            fg.append([sub_fb.verts.new(p + ov * (math.cos(j * math.tau / 12) * 0.017) + Vector((0, 0, math.sin(j * math.tau / 12) * 0.020))) for j in range(12)])
        for i in range(n):
            inext = (i + 1) % n
            for j in range(12):
                jn = (j + 1) % 12
                sub_fb.faces.new((fg[i][j], fg[inext][j], fg[inext][jn], fg[i][jn])).smooth = True
        displace_shearling_bm(sub_fb, amp=0.007, freq=52.0)
        add_fur_tufts_on_mesh(sub_fb, ft_bm, ft_uv, ft_sid, count=150, length_range=(0.012, 0.022), width_range=(0.0065, 0.010), droop=0.35)
        sub_fb.verts.index_update()
        vmap = {v.index: fur_bm.verts.new(v.co) for v in sub_fb.verts}
        for f in sub_fb.faces:
            fur_bm.faces.new([vmap[v.index] for v in f.verts]).smooth = True
        sub_fb.free()

        # 2b. Welted thick boot sole + distinct stacked block heel grounded flush on Z = 0.000!
        s_segs = 36
        def make_sole_slab(u0: float, u1: float, z0: float, z1: float, pad: float):
            ya = lerp(y_back, y_front, u0) - (pad if u0 == 0 else 0)
            yb = lerp(y_back, y_front, u1) + (pad if u1 == 1 else 0)
            ym = 0.5 * (ya + yb)
            ry = 0.5 * (yb - ya)
            bot_r = []
            top_r = []
            for ia in range(s_segs):
                a = (ia / s_segs) * math.tau
                ly = ym + math.cos(a) * ry
                u = clamp((ly - y_back) / (y_front - y_back), 0.0, 1.0)
                hw, cx_f = foot_profile(u)
                sa = math.sin(a)
                lx = cx_f + sa * (hw + pad)
                bot_r.append(sole_bm.verts.new(to_boot_w(lx * 0.985, ly, z0)))
                top_r.append(sole_bm.verts.new(to_boot_w(lx, ly, z1)))
            for ia in range(s_segs):
                ian = (ia + 1) % s_segs
                sole_bm.faces.new((bot_r[ia], bot_r[ian], top_r[ian], top_r[ia]))
            sole_bm.faces.new(bot_r[::-1])
            sole_bm.faces.new(top_r)

        # Full midsole/welt (Z = 0.010 -> 0.030)
        make_sole_slab(0.0, 1.0, 0.010, 0.030, pad=0.009)
        # Forefoot outsole tread resting flush at Z = 0.000
        make_sole_slab(0.42, 1.0, 0.000, 0.013, pad=0.007)
        # Distinct stacked block heel resting flush at Z = 0.000
        make_sole_slab(0.0, 0.31, 0.000, 0.014, pad=0.008)

        # 2c. Decorative ankle leather strap + small antique-brass side buckle
        strap_z = 0.165
        strap_row_idx = int((strap_z - 0.024) / (z_boot_top - 0.024) * (b_rings - 1))
        s_ring = [v.co.copy() for v in b_grid[strap_row_idx]]
        sc = sum(s_ring, Vector()) / len(s_ring)
        st_g = []
        for iz in (-0.010, 0.010):
            row = []
            for p in s_ring:
                rv = Vector((p.x - sc.x, p.y - sc.y, 0.0)).normalized()
                row.append(boot_bm.verts.new(p + rv * 0.005 + Vector((0, 0, iz))))
            st_g.append(row)
        for ia in range(b_segs):
            ian = (ia + 1) % b_segs
            boot_bm.faces.new((st_g[0][ia], st_g[0][ian], st_g[1][ian], st_g[1][ia]))
        # Small brass buckle on outer ankle side
        outer_ia = b_segs // 4 if side == "l" else (3 * b_segs) // 4
        # Match actual +s_sign * right side
        bp_center = max(s_ring, key=lambda p: (p - sc).dot(right * s_sign))
        out_n = (bp_center - sc)
        out_n.z = 0
        out_n.normalize()
        tan_n = up.cross(out_n).normalized()
        bp_center += out_n * 0.007
        _add_rect_buckle_frame(buckle_bm, bp_center, tan_n, up, out_n, w=0.028, h=0.030, bar=0.0045, depth=0.005)

    t_obj = make_mesh_object("SantaTrousers", t_bm, col, mats["velvet_trousers"])
    t_obj.modifiers.new("Subsurf", "SUBSURF").levels = 1
    b_obj = make_mesh_object("SantaBoots", boot_bm, col, mats["leather_boot"])
    b_obj.modifiers.new("Solidify", "SOLIDIFY").thickness = 0.003
    b_obj.modifiers.new("Subsurf", "SUBSURF").levels = 1
    s_obj = make_mesh_object("SantaBoot_Soles", sole_bm, col, mats["boot_sole"], smooth=False)
    bev = s_obj.modifiers.new("Bevel", "BEVEL")
    bev.width = 0.0025
    bev.segments = 2
    make_mesh_object("SantaBoot_Buckles", buckle_bm, col, mats["brass"])
    make_mesh_object("SantaBoot_FurRim", fur_bm, col, mats["fur"]).modifiers.new("Subsurf", "SUBSURF").levels = 1
    make_mesh_object("SantaBoot_FurTufts", ft_bm, col, mats["fur"])
    log("Built draped velvet trousers and tall cuffed leather boots.")


def _add_rect_buckle_frame(
    bm: bmesh.BMesh,
    center: Vector,
    right: Vector,
    up: Vector,
    normal: Vector,
    w: float,
    h: float,
    bar: float,
    depth: float,
    curve_r: float = 0.0,
) -> None:
    """Create a rounded-corner beveled rectangular brass buckle frame + center bar & prong."""
    segs = 36
    hw, hh = w * 0.5, h * 0.5
    c_segs = 8
    grid = []
    for i in range(segs):
        a = (i / segs) * math.tau
        ca, sa = math.cos(a), math.sin(a)
        # Superellipse rounded rectangle
        sx = math.copysign(abs(ca) ** 0.36, ca) * hw
        sy = math.copysign(abs(sa) ** 0.36, sa) * hh
        # Outward normal of rounded rect
        ox = math.copysign(abs(ca) ** 0.36, ca)
        oy = math.copysign(abs(sa) ** 0.36, sa)
        olen = math.hypot(ox, oy)
        ox /= max(olen, 1e-5)
        oy /= max(olen, 1e-5)
        # Slight horizontal wrap curve around belly
        cz = -(sx * sx) / (2.0 * curve_r) if curve_r > 0.05 else 0.0
        base_p = center + right * sx + up * sy + normal * cz
        out_v = right * ox + up * oy
        row = []
        for j in range(c_segs):
            ph = (j / c_segs) * math.tau
            # Slight sculpted raised ridge along front edge
            q = base_p + out_v * (math.cos(ph) * bar) + normal * (math.sin(ph) * depth)
            row.append(bm.verts.new(q))
        grid.append(row)
    for i in range(segs):
        inext = (i + 1) % segs
        for j in range(c_segs):
            jn = (j + 1) % c_segs
            bm.faces.new((grid[i][j], grid[inext][j], grid[inext][jn], grid[i][jn])).smooth = True


def build_belt_and_buckle(
    belt_ring: Sequence[Vector],
    col: bpy.types.Collection,
    mats: Dict[str, bpy.types.Material],
) -> None:
    """Wide pebbled-leather belt hugging the cinched waist, ornate brass buckle, keeper & tongue."""
    n = len(belt_ring)
    c = sum(belt_ring, Vector()) / n
    bm = bmesh.new()
    st_bm = bmesh.new()
    bk_bm = bmesh.new()

    half_h = 0.044  # 8.8 cm wide heirloom belt
    thick = 0.011
    prof = [
        (0.0, -half_h),
        (thick * 0.78, -half_h),
        (thick, -half_h + 0.005),
        (thick, half_h - 0.005),
        (thick * 0.78, half_h),
        (0.0, half_h),
    ]
    grid = []
    for i in range(n):
        p = belt_ring[i]
        out = Vector((p.x - c.x, p.y - c.y, 0.0)).normalized()
        row = [bm.verts.new(p + out * (px - 0.002) + Vector((0, 0, pz))) for px, pz in prof]
        grid.append(row)
    for i in range(n):
        inext = (i + 1) % n
        for j in range(len(prof)):
            jn = (j + 1) % len(prof)
            bm.faces.new((grid[i][j], grid[inext][j], grid[inext][jn], grid[i][jn])).smooth = True

    # Overlapping belt tongue extending to Santa's left (+X) from front center through keeper loop
    front_i = n // 2
    tongue_steps = 11
    t_grid = []
    for k in range(tongue_steps):
        idx = (front_i + k) % n
        p = belt_ring[idx]
        out = Vector((p.x - c.x, p.y - c.y, 0.0)).normalized()
        tk = k / (tongue_steps - 1)
        hh = half_h * (1.0 - 0.14 * (tk ** 3))  # pointed/rounded belt tip
        if k == tongue_steps - 1:
            hh *= 0.45
        off_out = thick + 0.002 + 0.003 * math.sin(tk * math.pi)
        t_prof = [(off_out, -hh), (off_out + 0.007, -hh + 0.003), (off_out + 0.007, hh - 0.003), (off_out, hh)]
        t_grid.append([bm.verts.new(p + out * px + Vector((0, 0, pz))) for px, pz in t_prof])
    for k in range(tongue_steps - 1):
        for j in range(4):
            jn = (j + 1) % 4
            bm.faces.new((t_grid[k][j], t_grid[k + 1][j], t_grid[k + 1][jn], t_grid[k][jn])).smooth = True
    bm.faces.new(t_grid[-1])

    # Stitched leather keeper loop holding the tongue
    keep_i = (front_i + 5) % n
    kp = belt_ring[keep_i]
    k_out = Vector((kp.x - c.x, kp.y - c.y, 0.0)).normalized()
    k_tan = (belt_ring[(keep_i + 1) % n] - belt_ring[(keep_i - 1) % n]).normalized()
    _add_rect_buckle_frame(bm, kp + k_out * (thick + 0.007), k_tan, Vector((0, 0, 1)), k_out, w=0.022, h=half_h * 2.15, bar=0.0055, depth=0.009)

    # Ornate curved beveled antique-brass buckle at front center
    fp = belt_ring[front_i]
    f_out = Vector((fp.x - c.x, fp.y - c.y, 0.0)).normalized()
    f_up = Vector((0, 0, 1))
    f_right = f_up.cross(f_out).normalized()
    bc = fp + f_out * (thick + 0.011)
    _add_rect_buckle_frame(bk_bm, bc, f_right, f_up, f_out, w=0.118, h=0.116, bar=0.0115, depth=0.0085, curve_r=0.28)
    # Subtle inner double-bevel molding ring on buckle
    _add_rect_buckle_frame(bk_bm, bc + f_out * 0.004, f_right, f_up, f_out, w=0.104, h=0.102, bar=0.0032, depth=0.004, curve_r=0.28)
    # Center crossbar & brass prong
    m_bar = Matrix((f_right, f_out, f_up)).transposed().to_4x4()
    m_bar.translation = bc - f_out * 0.002
    bmesh.ops.create_cone(bk_bm, cap_ends=True, segments=10, radius1=0.0045, radius2=0.0045, depth=0.108, matrix=m_bar)
    m_prong = Matrix((f_up, f_out, f_right)).transposed().to_4x4()
    m_prong.translation = bc + f_right * 0.028 + f_out * 0.006
    bmesh.ops.create_cone(bk_bm, cap_ends=True, segments=10, radius1=0.0042, radius2=0.0028, depth=0.062, matrix=m_prong)

    # 3 punched brass eyelet grommets along the belt tongue
    for ek in (7, 8, 9):
        idx = (front_i + ek) % n
        ep = belt_ring[idx]
        e_out = Vector((ep.x - c.x, ep.y - c.y, 0.0)).normalized()
        m_e = Matrix((f_up.cross(e_out).normalized(), f_up, e_out)).transposed().to_4x4()
        m_e.translation = ep + e_out * (thick + 0.009)
        bmesh.ops.create_cone(bk_bm, cap_ends=True, segments=12, radius1=0.0052, radius2=0.0052, depth=0.004, matrix=m_e)

    # Subtle twin top-stitching ticks along belt edges
    for i in range(0, n, 2):
        p = belt_ring[i]
        out = Vector((p.x - c.x, p.y - c.y, 0.0)).normalized()
        tan = (belt_ring[(i + 1) % n] - belt_ring[(i - 1) % n]).normalized()
        for sz_off in (-half_h + 0.0085, half_h - 0.0085):
            ms = Matrix((tan, out, f_up)).transposed().to_4x4()
            ms.translation = p + out * (thick + 0.0008) + Vector((0, 0, sz_off))
            bmesh.ops.create_cube(st_bm, size=1.0, matrix=ms @ Matrix.Diagonal((0.008, 0.0018, 0.0018, 1.0)))

    b_obj = make_mesh_object("SantaBelt", bm, col, mats["leather_belt"])
    b_obj.modifiers.new("Subsurf", "SUBSURF").levels = 1
    make_mesh_object("SantaBelt_Buckle", bk_bm, col, mats["brass"])
    make_mesh_object("SantaBelt_Stitching", st_bm, col, mats["stitch"])
    log("Built wide pebbled-leather belt and antique brass buckle.")


def build_hat_and_glasses(
    lm: Dict[str, Vector],
    head_bvh: BVHTree,
    col: bpy.types.Collection,
    mats: Dict[str, bpy.types.Material],
) -> None:
    """Build drooping folded crimson velvet stocking cap with plush fur brim/pom-pom + gold glasses."""
    crown = lm["crown"]
    hc = lm["head_center"]
    le_mid = lm["l_eye_mid"]
    re_mid = lm["r_eye_mid"]
    ear_l = lm["ear_l"]
    ear_r = lm["ear_r"]
    brow_z = lm["brow_z"]
    nb = lm["nose_bridge"]
    ntip = lm["nose_tip"]
    cx = 0.5 * (le_mid.x + re_mid.x)

    # --- 1. Plush Hat Fur Brim hugging forehead & curving behind ears ---
    n = 48
    brim_pts = []
    for i in range(n):
        a = (i / n) * math.tau  # 0 = front (-Y)
        dx = math.sin(a)
        dy = -math.cos(a)
        front_f = max(0.0, -dy)
        # Sit comfortably higher on the forehead so BOTH bushy eyebrows & crinkled forehead show clearly!
        bz = lerp(le_mid.z + 0.032, brow_z + 0.056, front_f ** 0.65)
        # Subtle jaunty tilt (slightly lower on right where tail droops, without covering right eyebrow!)
        bz += dx * 0.005
        origin = Vector((cx, hc.y - 0.015, bz))
        d = Vector((dx, dy, 0.0))
        hit, _, _, dist = head_bvh.ray_cast(origin, d, 0.25)
        r = (dist if hit is not None else 0.095) + 0.010
        brim_pts.append(origin + d * r)

    fur_bm = bmesh.new()
    ft_bm = bmesh.new()
    ft_uv = ft_bm.loops.layers.uv.new("UVMap")
    ft_sid = ft_bm.verts.layers.float.new("strand_id")
    bc = sum(brim_pts, Vector()) / n
    t_segs = 26
    fg = []
    for i in range(n):
        p = brim_pts[i]
        tv = (brim_pts[(i + 1) % n] - brim_pts[(i - 1) % n]).normalized()
        ov = (p - bc)
        ov.z = 0
        ov = ov.normalized()
        bv = tv.cross(ov).normalized()
        fg.append([fur_bm.verts.new(p + ov * (math.cos(j * math.tau / t_segs) * 0.026) + bv * (math.sin(j * math.tau / t_segs) * 0.032)) for j in range(t_segs)])
    for i in range(n):
        inext = (i + 1) % n
        for j in range(t_segs):
            jn = (j + 1) % t_segs
            fur_bm.faces.new((fg[i][j], fg[inext][j], fg[inext][jn], fg[i][jn])).smooth = True
    displace_shearling_bm(fur_bm, amp=0.010, freq=42.0)
    add_fur_tufts_on_mesh(fur_bm, ft_bm, ft_uv, ft_sid, count=520, length_range=(0.016, 0.028), width_range=(0.0075, 0.0115), droop=0.40)

    # --- 2. Drooping Folded Velvet Stocking Cap (draping to Santa's right -X to balance gift sack on +X!) ---
    hat_bm = bmesh.new()
    spline = [
        bc + Vector((0.0, 0.0, 0.012)),
        Vector((cx - 0.006, hc.y - 0.008, crown.z + 0.020)),
        Vector((cx - 0.055, hc.y + 0.018, crown.z + 0.044)),
        Vector((cx - 0.135, hc.y + 0.042, crown.z + 0.020)),
        Vector((cx - 0.185, hc.y + 0.048, crown.z - 0.055)),
        Vector((cx - 0.195, hc.y + 0.032, crown.z - 0.145)),
    ]
    h_rings = 34
    h_segs = 48
    sampled = [catmull_rom(spline, i / (h_rings - 1)) for i in range(h_rings)]
    _, norms, binorms = parallel_transport_frames(sampled, Vector((0, 0, 1)))
    hg = []
    for i in range(h_rings):
        t = i / (h_rings - 1)
        # First ring locks directly inside fur brim!
        row = []
        for j in range(h_segs):
            a = (j / h_segs) * math.tau
            if i == 0:
                p = lerp_v(bc, brim_pts[j], 0.96) + Vector((0, 0, 0.008))
            else:
                rad = lerp(0.118, 0.020, t ** 1.15)
                # Natural slight droop-flatten of heavy velvet tail
                rd = (norms[i] * math.cos(a) + binorms[i] * math.sin(a)).normalized()
                # Soft organic slouch/fold pleats where velvet bends over itself!
                slouch = math.sin(t * 28.0 + math.cos(a * 2.0) * 1.1) * 0.011 * math.sin(t * math.pi)
                slouch2 = fbm3(sampled[i] * 14.0 + rd * 2.5, 3) * 0.009 * math.sin(t * math.pi)
                # Blend smoothly from exact brim ellipse into circular/slouched crown tube
                p_tube = sampled[i] + rd * (rad + slouch + slouch2)
                p_brim = brim_pts[j] + Vector((0, 0, (sampled[i].z - bc.z)))
                p = lerp_v(p_brim, p_tube, smoothstep(0.0, 0.24, t))
            row.append(hat_bm.verts.new(p))
        hg.append(row)
    for i in range(h_rings - 1):
        for j in range(h_segs):
            jn = (j + 1) % h_segs
            hat_bm.faces.new((hg[i][j], hg[i][jn], hg[i + 1][jn], hg[i + 1][j])).smooth = True
    hat_bm.faces.new(hg[-1])

    hat_obj = make_mesh_object("SantaHat", hat_bm, col, mats["velvet_coat"])
    hat_obj.modifiers.new("Solidify", "SOLIDIFY").thickness = 0.005
    hat_obj.modifiers.new("Subsurf", "SUBSURF").levels = 1

    # --- 3. Big Fluffy Fur Pom-Pom at drooping tail tip ---
    pom_c = spline[-1] + Vector((-0.004, -0.004, -0.012))
    pom_bm = bmesh.new()
    bmesh.ops.create_icosphere(pom_bm, subdivisions=3, radius=0.044, matrix=Matrix.Translation(pom_c))
    displace_shearling_bm(pom_bm, amp=0.012, freq=46.0)
    add_fur_tufts_on_mesh(pom_bm, ft_bm, ft_uv, ft_sid, count=190, length_range=(0.018, 0.030), width_range=(0.0085, 0.013), droop=0.18)
    pom_bm.verts.index_update()
    vmap = {v.index: fur_bm.verts.new(v.co) for v in pom_bm.verts}
    for f in pom_bm.faces:
        fur_bm.faces.new([vmap[v.index] for v in f.verts]).smooth = True
    pom_bm.free()

    make_mesh_object("SantaHat_Fur_Base", fur_bm, col, mats["fur"]).modifiers.new("Subsurf", "SUBSURF").levels = 1
    make_mesh_object("SantaHat_Fur_Tufts", ft_bm, col, mats["fur"])

    # --- 4. Delicate Gold-Wire Round Spectacles perched warmly on nose bridge ---
    g_bm = bmesh.new()
    lens_bm = bmesh.new()
    pad_bm = bmesh.new()

    def add_wire_tube(bm_t: bmesh.BMesh, pts: Sequence[Vector], rad: float, closed: bool = False, segs: int = 10):
        n_p = len(pts)
        _, ns, bs = parallel_transport_frames(pts, Vector((0, -1, 0)))
        wg = []
        for i in range(n_p):
            row = [bm_t.verts.new(pts[i] + (ns[i] * math.cos(j * math.tau / segs) + bs[i] * math.sin(j * math.tau / segs)) * rad) for j in range(segs)]
            wg.append(row)
        for i in range(n_p if closed else n_p - 1):
            inext = (i + 1) % n_p
            for j in range(segs):
                jn = (j + 1) % segs
                bm_t.faces.new((wg[i][j], wg[inext][j], wg[inext][jn], wg[i][jn])).smooth = True

    eye_r = (le_mid - re_mid).normalized()
    eye_up = Vector((0, 0, 1))
    eye_fwd = eye_up.cross(eye_r).normalized()
    eye_up = eye_r.cross(eye_fwd).normalized()
    # Slight warm pantoscopic tilt forward
    eye_up = (eye_up - eye_fwd * 0.14).normalized()
    eye_fwd = eye_r.cross(-eye_up).normalized()
    if eye_fwd.y > 0:
        eye_fwd = -eye_fwd

    lens_rx = 0.0218
    lens_ry = 0.0188
    lens_y_off = 0.0195  # clear of eyelashes, eyebrows & nose bridge
    lens_centers = {}
    for side, s_sign, em, ear in [("l", 1.0, le_mid, ear_l), ("r", -1.0, re_mid, ear_r)]:
        lc = em + eye_fwd * lens_y_off + Vector((s_sign * 0.0028, 0.0, -0.0028))
        lens_centers[side] = lc
        rim_pts = []
        for k in range(36):
            a = (k / 36) * math.tau
            p = lc + eye_r * (math.cos(a) * lens_rx) + eye_up * (math.sin(a) * lens_ry)
            rim_pts.append(p)
        add_wire_tube(g_bm, rim_pts, rad=0.0013, closed=True, segs=10)

        # Slightly curved clear optical glass lens
        center_v = lens_bm.verts.new(lc + eye_fwd * 0.0016)
        l_verts = [lens_bm.verts.new(p) for p in rim_pts]
        for k in range(36):
            lens_bm.faces.new((center_v, l_verts[k], l_verts[(k + 1) % 36])).smooth = True

        # Hinge barrel & slim temple arm hooking cleanly behind ear
        hinge = lc + eye_r * (s_sign * (lens_rx + 0.003)) + eye_up * 0.002
        add_wire_tube(g_bm, [lc + eye_r * (s_sign * lens_rx) + eye_up * 0.002, hinge], rad=0.0018, segs=8)
        ear_top = ear + Vector((s_sign * -0.004, -0.006, 0.022))
        arm_pts = [
            hinge,
            hinge - eye_fwd * 0.035 + eye_r * (s_sign * 0.010),
            ear_top + Vector((s_sign * 0.003, -0.018, 0.004)),
            ear_top + Vector((s_sign * -0.001, 0.008, 0.002)),
            ear_top + Vector((s_sign * -0.003, 0.018, -0.018)),
        ]
        add_wire_tube(g_bm, [catmull_rom(arm_pts, t / 14) for t in range(15)], rad=0.0011, segs=8)

        # Tiny pearl nose pad tucked snug against side of upper nose bridge
        pad_p = lerp_v(nb, ntip, 0.18) + eye_r * (s_sign * 0.0072) + Vector((0, 0.001, 0.002))
        rim_in = lc - eye_r * (s_sign * lens_rx * 0.94) + eye_up * 0.001
        add_wire_tube(g_bm, [rim_in, lerp_v(rim_in, pad_p, 0.5) - eye_up * 0.002, pad_p], rad=0.0006, segs=6)
        bmesh.ops.create_icosphere(
            pad_bm, subdivisions=2, radius=0.0014,
            matrix=Matrix.Translation(pad_p) @ Matrix.Diagonal((0.40, 0.80, 1.15, 1.0)),
        )

    # Gracefully arched nose bridge wire
    br_l = lens_centers["l"] - eye_r * lens_rx + eye_up * 0.002
    br_r = lens_centers["r"] + eye_r * lens_rx + eye_up * 0.002
    br_mid = 0.5 * (br_l + br_r) + eye_up * 0.0055 + eye_fwd * 0.0015
    add_wire_tube(g_bm, [catmull_rom([br_l, br_mid, br_r], t / 10) for t in range(11)], rad=0.0012, segs=8)

    make_mesh_object("SantaGlasses_Frame", g_bm, col, mats["brass"])
    make_mesh_object("SantaGlasses_Lenses", lens_bm, col, mats["glass"])
    make_mesh_object("SantaGlasses_NosePads", pad_bm, col, mats["nose_pad"])
    log("Built drooping velvet hat, plush fur trim/pom-pom, and gold-wire spectacles.")


def build_gift_sack(
    rig: bpy.types.Object,
    coat_bvh: BVHTree,
    col: bpy.types.Collection,
    mats: Dict[str, bpy.types.Material],
) -> None:
    """Build wrinkled heavy vintage burlap gift sack slung over left shoulder into left fist."""
    mw = rig.matrix_world
    hand_l = mw @ rig.pose.bones["hand_l"].head
    mid_l = mw @ rig.pose.bones["middle_02_l"].head
    sh_l = mw @ rig.pose.bones["upperarm_l"].head
    sp2 = mw @ rig.pose.bones["spine_02"].head

    # Cinch neck sits tightly inside Santa's curled left fist!
    grip = lerp_v(hand_l, mid_l, 0.52) + Vector((-0.008, 0.008, 0.004))

    # Well-proportioned classic Santa toy sack slung low behind left shoulder (clear of head/ear/collar & showing coat back + belt!)
    spline = [
        grip + Vector((-0.022, -0.042, 0.092)),  # crisp flared ruffled open mouth
        grip + Vector((-0.008, -0.012, 0.036)),  # just above grip
        grip,                                     # cinched rope neck inside hand
        grip + Vector((0.045, 0.095, 0.098)),    # curving low over left shoulder
        sh_l + Vector((0.145, 0.205, 0.020)),    # draping past outer left shoulder (clear of ear/face!)
        sp2 + Vector((0.235, 0.295, -0.075)),    # compact plump sack belly behind left-mid back
        sp2 + Vector((0.205, 0.285, -0.295)),    # heavy gravity-sagging bottom near left hip
    ]
    rings = 52
    segs = 52
    sampled = [catmull_rom(spline, i / (rings - 1)) for i in range(rings)]
    _, norms, binorms = parallel_transport_frames(sampled, Vector((0, 0, 1)))

    bm = bmesh.new()
    grid = []
    # Expressive irregular interior gift lumps (box corners & round toys pushing against burlap!)
    lumps = [
        (0.60, 0.5, 0.038, 0.09),
        (0.70, -1.1, 0.044, 0.10),
        (0.56, 2.2, 0.032, 0.09),
        (0.80, 1.3, 0.040, 0.10),
        (0.76, -2.5, 0.030, 0.08),
    ]
    for i in range(rings):
        t = i / (rings - 1)
        if t < 0.24:
            r_base = lerp(0.082, 0.022, smoothstep(0.0, 0.24, t) ** 0.72)
        elif t < 0.44:
            r_base = lerp(0.022, 0.092, smoothstep(0.24, 0.44, t) ** 1.05)
        elif t < 0.78:
            r_base = lerp(0.092, 0.165, math.sin(smoothstep(0.44, 0.78, t) * math.pi * 0.5))
        else:
            u = smoothstep(0.78, 1.0, t)
            r_base = 0.165 * math.sqrt(max(0.002, 1.0 - u * u))

        row = []
        for j in range(segs):
            a = (j / segs) * math.tau
            rd = (norms[i] * math.cos(a) + binorms[i] * math.sin(a)).normalized()
            r = r_base
            # Deep dramatic radial gathering pleats fanning from cinched neck down across the burlap!
            cinch_env = math.exp(-((t - 0.24) / 0.28) ** 2) * (1.0 - 0.78 * math.exp(-((t - 0.24) / 0.028) ** 2))
            pleat = (math.sin(a * 10.0 + 0.5 + t * 2.5) * 0.62 + math.sin(a * 17.0 - 1.2 - t * 1.8) * 0.34) * 0.030 * cinch_env
            if t < 0.16:
                pleat *= 1.35
            # Natural sagging cloth creases along the full belly (reads unmistakably as heavy cloth, NOT a smooth bean!)
            body_env = smoothstep(0.32, 0.52, t) * (1.0 - smoothstep(0.86, 1.0, t))
            body_fold = (math.sin(a * 6.0 + t * 5.0) * 0.014 + math.sin(a * 11.0 - t * 8.0) * 0.009) * body_env
            lump_d = 0.0
            for lt, la, lamp, lsig in lumps:
                da = math.atan2(math.sin(a - la), math.cos(a - la))
                lump_d += lamp * math.exp(-((t - lt) / lsig) ** 2 - (da / 0.72) ** 2)
            cr = fbm3(sampled[i] * 11.0 + rd * 2.6, 3) * 0.022 * smoothstep(0.20, 0.48, t)
            r += pleat + body_fold + lump_d + cr
            p = sampled[i] + rd * max(r, 0.012)
            # Keep sack cleanly outside coat back (never clip into torso!)
            if t > 0.30:
                cl, cn, _, _ = coat_bvh.find_nearest(p)
                if cl is not None and (p - cl).dot(cn) < 0.012:
                    p = cl + cn * 0.012
            row.append(bm.verts.new(p))
        grid.append(row)

    for i in range(rings - 1):
        for j in range(segs):
            jn = (j + 1) % segs
            bm.faces.new((grid[i][j], grid[i][jn], grid[i + 1][jn], grid[i + 1][j])).smooth = True
    bm.faces.new(grid[-1])

    sack_obj = make_mesh_object("SantaGiftSack", bm, col, mats["burlap"])
    sack_obj.modifiers.new("Solidify", "SOLIDIFY").thickness = 0.0055
    sack_obj.modifiers.new("Subsurf", "SUBSURF").levels = 1

    # Braided drawstring rope coiled 3 times tightly around cinched neck + hanging tails
    rope_bm = bmesh.new()
    neck_i = int(0.24 * (rings - 1))
    nc = sampled[neck_i]
    nt = (sampled[neck_i + 1] - sampled[neck_i - 1]).normalized()
    nn, nb = norms[neck_i], binorms[neck_i]
    coil_pts = []
    for k in range(60):
        tk = k / 59.0
        a = tk * math.tau * 3.0
        off_t = (tk - 0.5) * 0.032
        rad = 0.031 + 0.002 * math.sin(a * 3.0)
        coil_pts.append(nc + nt * off_t + (nn * math.cos(a) + nb * math.sin(a)) * rad)
    _, rns, rbs = parallel_transport_frames(coil_pts, nt)
    rg = [[rope_bm.verts.new(coil_pts[i] + (rns[i] * math.cos(j * math.tau / 8) + rbs[i] * math.sin(j * math.tau / 8)) * 0.0055) for j in range(8)] for i in range(len(coil_pts))]
    for i in range(len(coil_pts) - 1):
        for j in range(8):
            jn = (j + 1) % 8
            rope_bm.faces.new((rg[i][j], rg[i + 1][j], rg[i + 1][jn], rg[i][jn])).smooth = True
    # Two knotted dangling rope tails
    knot_p = nc + Vector((-0.022, -0.026, -0.010))
    bmesh.ops.create_icosphere(rope_bm, subdivisions=2, radius=0.011, matrix=Matrix.Translation(knot_p))
    for dx, dy in [(-0.025, -0.018), (0.018, -0.028)]:
        tpts = [knot_p, knot_p + Vector((dx * 0.6, dy * 0.6, -0.048)), knot_p + Vector((dx * 1.15, dy * 0.9, -0.105))]
        st = [catmull_rom(tpts, u / 10) for u in range(11)]
        _, tns, tbs = parallel_transport_frames(st, Vector((0, -1, 0)))
        tg = [[rope_bm.verts.new(st[i] + (tns[i] * math.cos(j * math.tau / 7) + tbs[i] * math.sin(j * math.tau / 7)) * 0.0046) for j in range(7)] for i in range(11)]
        for i in range(10):
            for j in range(7):
                jn = (j + 1) % 7
                rope_bm.faces.new((tg[i][j], tg[i + 1][j], tg[i + 1][jn], tg[i][jn])).smooth = True
    make_mesh_object("SantaSack_Rope", rope_bm, col, mats["rope"])

    # Two subtle wrapped Christmas gift boxes peeking out of the open ruffled sack mouth!
    mouth_c = spline[0] + Vector((0.005, 0.010, 0.008))
    def add_gift(name: str, pos: Vector, rot_deg, size, wrap_mat, rib_mat):
        gbm = bmesh.new()
        mat4 = Matrix.Translation(pos) @ Euler([math.radians(d) for d in rot_deg]).to_matrix().to_4x4()
        bmesh.ops.create_cube(gbm, size=1.0, matrix=mat4 @ Matrix.Diagonal((*size, 1.0)))
        bmesh.ops.bevel(gbm, geom=list(gbm.edges), offset=0.004, segments=2, affect="EDGES", clamp_overlap=True)
        make_mesh_object(name, gbm, col, wrap_mat, smooth=False)
        rbm = bmesh.new()
        sx, sy, sz = size
        rw = 0.014
        bmesh.ops.create_cube(rbm, size=1.0, matrix=mat4 @ Matrix.Diagonal((rw, sy + 0.003, sz + 0.003, 1.0)))
        bmesh.ops.create_cube(rbm, size=1.0, matrix=mat4 @ Matrix.Diagonal((sx + 0.003, rw, sz + 0.003, 1.0)))
        # Ribbon bow loops on top
        for ang in (0.0, 1.57, 3.14, 4.71):
            lm4 = mat4 @ Matrix.Translation((math.cos(ang) * 0.018, math.sin(ang) * 0.018, sz * 0.5 + 0.010)) @ Euler((0.45 * math.sin(ang), -0.45 * math.cos(ang), ang)).to_matrix().to_4x4() @ Matrix.Diagonal((0.022, 0.010, 0.012, 1.0))
            bmesh.ops.create_icosphere(rbm, subdivisions=2, radius=1.0, matrix=lm4)
        make_mesh_object(name + "_Ribbon", rbm, col, rib_mat)

    add_gift("SantaGift_Green", mouth_c + Vector((-0.016, -0.008, 0.012)), (18, -22, 28), (0.072, 0.062, 0.070), mats["gift_green"], mats["ribbon_gold"])
    add_gift("SantaGift_Cream", mouth_c + Vector((0.026, 0.014, 0.006)), (-14, 24, -18), (0.060, 0.056, 0.060), mats["gift_cream"], mats["ribbon_red"])
    log("Built wrinkled vintage burlap gift sack, rope, and peeking wrapped gifts.")


# ---------------------------------------------------------------------------
# Clean up, normalize exact 1.75 m height, & Studio setup
# ---------------------------------------------------------------------------
def finalize_santa_hierarchy(
    body_obj: bpy.types.Object,
    rig: bpy.types.Object,
    gloves: List[bpy.types.Object],
    col: bpy.types.Collection,
) -> Tuple[float, float]:
    """Bake posed MPFB2 body & gloves to standalone meshes (no hidden skin poke-through), scale to 1.75 m."""
    # Remove interior covered torso/leg/arm/hand polygons from body_obj & remove helper geometry!
    deps = bpy.context.evaluated_depsgraph_get()
    ev = body_obj.evaluated_get(deps)
    eval_mesh = ev.to_mesh()
    eval_mesh.transform(body_obj.matrix_world)

    body_vg = body_obj.vertex_groups["body"].index
    head_bones = {"head", "neck_01"}
    hb_idx = {body_obj.vertex_groups[n].index for n in head_bones if n in body_obj.vertex_groups}

    keep_v = set()
    for v in body_obj.data.vertices:
        if not any(g.group == body_vg and g.weight > 0.5 for g in v.groups):
            continue
        hw = sum(g.weight for g in v.groups if g.group in hb_idx)
        co = eval_mesh.vertices[v.index].co
        if hw > 0.05 or co.z > 1.43:
            keep_v.add(v.index)

    bm = bmesh.new()
    uv_src = eval_mesh.uv_layers["UVMap"].data
    uv_dst = bm.loops.layers.uv.new("UVMap")
    vmap = {}
    for vi in keep_v:
        vmap[vi] = bm.verts.new(eval_mesh.vertices[vi].co)
    for p in eval_mesh.polygons:
        if all(vi in vmap for vi in p.vertices):
            try:
                nf = bm.faces.new([vmap[vi] for vi in p.vertices])
                nf.smooth = True
                for lp_d, li_s in zip(nf.loops, p.loop_indices):
                    lp_d[uv_dst].uv = uv_src[li_s].uv
            except ValueError:
                pass
    ev.to_mesh_clear()

    new_mesh = bpy.data.meshes.new("SantaHead_Mesh")
    bm.normal_update()
    bmesh.ops.recalc_face_normals(bm, faces=list(bm.faces))
    bm.to_mesh(new_mesh)
    bm.free()
    head_obj = bpy.data.objects.new("SantaHead", new_mesh)
    col.objects.link(head_obj)
    if body_obj.data.materials:
        head_obj.data.materials.append(body_obj.data.materials[0])
    sub = head_obj.modifiers.new("Subsurf", "SUBSURF")
    sub.levels = 1
    sub.render_levels = 2
    set_smooth(head_obj)

    # Bake posed gloves to standalone meshes
    for gobj in gloves:
        deps = bpy.context.evaluated_depsgraph_get()
        gev = gobj.evaluated_get(deps)
        gm = bpy.data.meshes.new_from_object(gev)
        gm.transform(gobj.matrix_world)
        gobj.modifiers.clear()
        gobj.parent = None
        gobj.matrix_world = Matrix.Identity(4)
        old = gobj.data
        gobj.data = gm
        bpy.data.meshes.remove(old)
        set_smooth(gobj)

    # Remove original MPFB2 body & rig so .blend is 100% self-contained without MPFB addon required
    bpy.data.objects.remove(body_obj, do_unlink=True)
    bpy.data.objects.remove(rig, do_unlink=True)

    # Parent all SantaClaus meshes under SantaRoot empty and normalize exact 1.75 m height on Z = 0.0!
    root = bpy.data.objects.new("SantaRoot", None)
    root.empty_display_type = "PLAIN_AXES"
    root.empty_display_size = 0.25
    col.objects.link(root)

    bpy.context.view_layer.update()
    deps = bpy.context.evaluated_depsgraph_get()
    min_z = 1e9
    max_z = -1e9
    xs_c, ys_c = [], []
    objs = [o for o in col.objects if o.type == "MESH"]
    for o in objs:
        ev_o = o.evaluated_get(deps)
        for corner in ev_o.bound_box:
            wc = o.matrix_world @ Vector(corner)
            min_z = min(min_z, wc.z)
            max_z = max(max_z, wc.z)
            xs_c.append(wc.x)
            ys_c.append(wc.y)

    cur_h = max_z - min_z
    scale = TARGET_TOTAL_HEIGHT / max(cur_h, 0.1)
    for o in objs:
        o.parent = root
    root.scale = (scale, scale, scale)
    root.location = (0.0, 0.0, -min_z * scale)
    bpy.context.view_layer.update()
    log(f"Normalized Santa height: {cur_h:.3f} m -> {TARGET_TOTAL_HEIGHT:.3f} m (scale={scale:.4f}), grounded at Z=0.")
    return scale, -min_z * scale


def build_studio(col: bpy.types.Collection) -> Dict[str, bpy.types.Object]:
    """Warm dark cozy studio cyclorama, flattering 4-point portrait lighting, and cameras."""
    # Seamless 360-degree curved studio cyclorama bowl (works for front, 3/4, AND back cameras!)
    bm = bmesh.new()
    prof = [
        (0.0, 0.0),
        (2.4, 0.0),
        (3.8, 0.0),
        (4.6, 0.25),
        (5.2, 0.90),
        (5.5, 1.95),
        (5.5, 4.8),
    ]
    n_u = 48
    grid = []
    for rad, pz in prof:
        row = [bm.verts.new(Vector((math.cos(iu * math.tau / n_u) * rad, math.sin(iu * math.tau / n_u) * rad, pz))) for iu in range(n_u)]
        grid.append(row)
    for i in range(len(prof) - 1):
        for j in range(n_u):
            jn = (j + 1) % n_u
            bm.faces.new((grid[i][j], grid[i][jn], grid[i + 1][jn], grid[i + 1][j])).smooth = True
    m_bg = bpy.data.materials.new("Studio_Cyclorama")
    m_bg.use_nodes = True
    nt = m_bg.node_tree
    bsdf = nt.nodes["Principled BSDF"]
    tc = nt.nodes.new("ShaderNodeTexCoord")
    sep = nt.nodes.new("ShaderNodeSeparateXYZ")
    nt.links.new(tc.outputs["Object"], sep.inputs["Vector"])
    mr = nt.nodes.new("ShaderNodeMapRange")
    mr.inputs["From Min"].default_value = 0.0
    mr.inputs["From Max"].default_value = 2.8
    nt.links.new(sep.outputs["Z"], mr.inputs["Value"])
    mix = nt.nodes.new("ShaderNodeMix")
    mix.data_type = "RGBA"
    mix.inputs["A"].default_value = (0.026, 0.022, 0.020, 1.0)  # warm dark charcoal-espresso floor
    mix.inputs["B"].default_value = (0.014, 0.017, 0.028, 1.0)  # cozy deep midnight upper backdrop
    nt.links.new(mr.outputs["Result"], mix.inputs["Factor"])
    nt.links.new(mix.outputs["Result"], bsdf.inputs["Base Color"])
    bsdf.inputs["Roughness"].default_value = 0.68
    bsdf.inputs["Specular IOR Level"].default_value = 0.25
    # Also remove degenerate zero-area faces at cyclorama center pole
    bmesh.ops.remove_doubles(bm, verts=list(bm.verts), dist=1e-4)
    bmesh.ops.recalc_face_normals(bm, faces=list(bm.faces))
    cyc = make_mesh_object("Studio_Backdrop", bm, col, m_bg)
    cyc.modifiers.new("Subsurf", "SUBSURF").levels = 2

    # Subtle cozy dark world environment so metallic brass & glass always reflect cleanly
    world = bpy.data.worlds.get("Studio_World") or bpy.data.worlds.new("Studio_World")
    bpy.context.scene.world = world
    world.use_nodes = True
    wnt = world.node_tree
    bg = wnt.nodes.get("Background")
    if bg:
        bg.inputs["Color"].default_value = (0.035, 0.042, 0.058, 1.0)
        bg.inputs["Strength"].default_value = 0.16

    def add_area(name: str, pos, target, energy, color, size_x, size_y, spread_deg=85.0):
        ldata = bpy.data.lights.new(name, type="AREA")
        ldata.energy = energy
        ldata.color = color
        ldata.shape = "RECTANGLE"
        ldata.size = size_x
        ldata.size_y = size_y
        if hasattr(ldata, "spread"):
            ldata.spread = math.radians(spread_deg)
        lobj = bpy.data.objects.new(name, ldata)
        col.objects.link(lobj)
        lobj.location = Vector(pos)
        direction = Vector(target) - lobj.location
        lobj.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()
        return lobj

    # 4-point flattering portrait lighting (calibrated for Blender 5.3 spread + AgX!)
    add_area("Key_WarmSoftbox", (-1.85, -2.45, 2.25), (0.0, 0.0, 1.12), 68.0, (1.0, 0.89, 0.76), 1.45, 1.75, 92.0)
    add_area("Fill_CoolSky", (2.25, -2.10, 1.65), (0.0, 0.0, 1.08), 20.0, (0.72, 0.85, 1.0), 1.95, 1.95, 110.0)
    add_area("Rim_GoldRight", (-1.55, 1.95, 2.35), (0.0, 0.0, 1.18), 98.0, (1.0, 0.79, 0.52), 1.25, 1.85, 80.0)
    add_area("Rim_GoldLeft", (1.75, 1.85, 2.15), (0.0, 0.0, 1.15), 72.0, (1.0, 0.83, 0.60), 1.20, 1.65, 84.0)
    # Soft gentle front-low face bounce so eyes sparkle warmly under hat brim & smile glows under mustache
    add_area("Bounce_FaceSparkle", (-0.28, -1.75, 1.18), (0.0, -0.10, 1.56), 8.5, (1.0, 0.94, 0.86), 0.70, 0.50, 88.0)

    def add_cam(name: str, pos, target, lens=65.0):
        cdata = bpy.data.cameras.new(name)
        cdata.lens = lens
        cdata.clip_start = 0.02
        cdata.clip_end = 50.0
        cobj = bpy.data.objects.new(name, cdata)
        col.objects.link(cobj)
        cobj.location = Vector(pos)
        direction = Vector(target) - cobj.location
        cobj.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()
        return cobj

    cams = {
        "hero": add_cam("Camera_Hero", (-1.15, -3.55, 1.18), (0.0, 0.0, 0.90), lens=58.0),
        "face": add_cam("Camera_Face", (-0.24, -0.96, 1.54), (0.0, -0.06, 1.49), lens=88.0),
        "front": add_cam("Camera_Front", (0.02, -3.75, 1.10), (0.0, 0.0, 0.89), lens=58.0),
        "back": add_cam("Camera_Back", (1.35, 3.45, 1.20), (0.05, 0.05, 0.90), lens=58.0),
    }
    bpy.context.scene.camera = cams["hero"]
    log("Built warm studio cyclorama, 4-point portrait lighting, and cameras.")
    return cams


def configure_render_and_viewport(samples: int = 48) -> None:
    scene = bpy.context.scene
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
    scene.cycles.transmission_bounces = 4
    scene.cycles.transparent_max_bounces = 8

    vs = scene.view_settings
    vs.view_transform = "AgX"
    try:
        vs.look = "AgX - Medium High Contrast"
    except Exception:
        vs.look = "None"
    vs.exposure = -0.25
    vs.gamma = 1.0

    # Set 3D Viewports to Material Preview with scene lights so opening .blend looks great immediately!
    for screen in bpy.data.screens:
        for area in screen.areas:
            if area.type == "VIEW_3D":
                for space in area.spaces:
                    if space.type == "VIEW_3D":
                        space.shading.type = "MATERIAL"
                        space.shading.use_scene_lights = True
                        space.shading.use_scene_world = True
                        space.region_3d.view_perspective = "CAMERA"
                        space.overlay.show_relationship_lines = False
                        space.overlay.show_bones = False
                        space.overlay.show_extras = False
                        space.overlay.show_floor = False
                        space.overlay.show_axis_x = False
                        space.overlay.show_axis_y = False


def render_previews(cams: Dict[str, bpy.types.Object], out_dir: str, samples: int = 40) -> None:
    ensure_dir(out_dir)
    scene = bpy.context.scene
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGB"
    scene.render.image_settings.compression = 95
    scene.cycles.samples = samples

    jobs = [
        ("hero", 960, 1200, os.path.join(out_dir, "santa_hero_3q.png")),
        ("face", 900, 900, os.path.join(out_dir, "santa_face_closeup.png")),
        ("front", 640, 960, os.path.join(out_dir, "_tmp_santa_front.png")),
        ("back", 640, 960, os.path.join(out_dir, "_tmp_santa_back.png")),
    ]
    for key, w, h, path in jobs:
        t0 = time.time()
        scene.camera = cams[key]
        scene.render.resolution_x = w
        scene.render.resolution_y = h
        scene.render.resolution_percentage = 100
        scene.render.filepath = path
        bpy.ops.render.render(write_still=True)
        log(f"Rendered {os.path.basename(path)} ({w}x{h}) in {time.time() - t0:.1f}s")

    # Combine front & back into crisp side-by-side contact sheet
    f_img = Image.open(os.path.join(out_dir, "_tmp_santa_front.png"))
    b_img = Image.open(os.path.join(out_dir, "_tmp_santa_back.png"))
    comb = Image.new("RGB", (f_img.width + b_img.width, f_img.height))
    comb.paste(f_img, (0, 0))
    comb.paste(b_img, (f_img.width, 0))
    fb_path = os.path.join(out_dir, "santa_front_back.png")
    comb.save(fb_path, optimize=True)
    os.remove(os.path.join(out_dir, "_tmp_santa_front.png"))
    os.remove(os.path.join(out_dir, "_tmp_santa_back.png"))
    scene.camera = cams["hero"]
    log(f"Saved combined {os.path.basename(fb_path)}")


def count_scene_triangles(col: bpy.types.Collection) -> Tuple[int, int]:
    deps = bpy.context.evaluated_depsgraph_get()
    tris = 0
    verts = 0
    for o in col.objects:
        if o.type != "MESH":
            continue
        ev = o.evaluated_get(deps)
        m = ev.to_mesh()
        m.calc_loop_triangles()
        tris += len(m.loop_triangles)
        verts += len(m.vertices)
        ev.to_mesh_clear()
    return tris, verts


def main() -> None:
    t_start = time.time()
    argv = sys.argv
    extra = argv[argv.index("--") + 1 :] if "--" in argv else []
    render_dir = os.environ.get("SANTA_RENDER_DIR", DEFAULT_RENDER_DIR)
    skip_render = "--no-render" in extra
    samples = 40
    for i, a in enumerate(extra):
        if a == "--render-dir" and i + 1 < len(extra):
            render_dir = extra[i + 1]
        if a == "--samples" and i + 1 < len(extra):
            samples = int(extra[i + 1])

    # Keep default Blender UI layout workspace while clearing default objects
    bpy.ops.wm.read_factory_settings(use_empty=False)
    for o in list(bpy.data.objects):
        bpy.data.objects.remove(o, do_unlink=True)
    for c in list(bpy.data.collections):
        bpy.data.collections.remove(c)
    for m in list(bpy.data.meshes):
        bpy.data.meshes.remove(m)
    for mat in list(bpy.data.materials):
        bpy.data.materials.remove(mat)

    bpy.context.scene.unit_settings.system = "METRIC"
    bpy.context.scene.unit_settings.scale_length = 1.0

    col_santa = get_or_create_collection("SantaClaus")
    col_studio = get_or_create_collection("Studio")

    tex = generate_shared_textures()
    body_obj, rig, rest_lm = create_santa_human(col_santa)
    blush_p, wrink_p, rough_p = bake_face_skin_maps(body_obj, rest_lm)
    skin_mat = configure_skin_material(body_obj, blush_p, wrink_p, rough_p)
    skin_mat.use_fake_user = True
    mats = build_materials(tex)
    for _m in mats.values():
        _m.use_fake_user = True

    gloves = build_gloves_in_rest(body_obj, rig, col_santa, mats["leather_glove"])
    pose_santa(rig)

    # Extract posed facial landmarks & BVHs
    bpy.context.view_layer.update()
    deps = bpy.context.evaluated_depsgraph_get()
    ev_body = body_obj.evaluated_get(deps)
    posed_lm = extract_face_landmarks(body_obj, ev_body.data, world=True)
    log(
        f"Posed landmarks: l_eye={tuple(round(x,3) for x in posed_lm['l_eye_mid'])} "
        f"nose={tuple(round(x,3) for x in posed_lm['nose_tip'])} "
        f"mouth={tuple(round(x,3) for x in posed_lm['mouth_center'])} "
        f"crown={tuple(round(x,3) for x in posed_lm['crown'])}"
    )
    arm_bones = {
        f"{p}_{s}"
        for s in ("l", "r")
        for p in ("upperarm", "lowerarm", "hand", "thumb_01", "thumb_02", "thumb_03",
                  "index_01", "index_02", "index_03", "middle_01", "middle_02", "middle_03",
                  "ring_01", "ring_02", "ring_03", "pinky_01", "pinky_02", "pinky_03")
    }
    torso_bvh = build_body_part_bvh(body_obj, ev_body.data, arm_bones)
    full_bvh = build_body_part_bvh(body_obj, ev_body.data, set())

    # Head-only BVH for exact beard/mustache/eyebrow/hat snapping
    non_head = {
        b.name for b in rig.data.bones if b.name not in ("head", "neck_01")
    }
    head_bvh = build_body_part_bvh(body_obj, ev_body.data, non_head)

    build_eyes_and_mouth_details(posed_lm, col_santa, mats)
    coat_obj, coat_bvh, belt_ring, hem_ring, collar_ring, placket_pts = build_coat_and_trim(
        rig, torso_bvh, full_bvh, posed_lm, col_santa, mats
    )
    build_trousers_and_boots(rig, full_bvh, col_santa, mats)
    build_belt_and_buckle(belt_ring, col_santa, mats)
    build_hat_and_glasses(posed_lm, head_bvh, col_santa, mats)
    build_beard_mustache_hair(posed_lm, head_bvh, coat_bvh, col_santa, mats)
    build_gift_sack(rig, coat_bvh, col_santa, mats)

    scale, z_shift = finalize_santa_hierarchy(body_obj, rig, gloves, col_santa)
    for _m in mats.values():
        _m.use_fake_user = False
    skin_mat.use_fake_user = False
    # Remove any orphaned data-blocks
    bpy.ops.outliner.orphans_purge(do_local_ids=True, do_linked_ids=True, do_recursive=True)

    cams = build_studio(col_studio)
    # Re-aim close-up camera nicely to frame hat brim, both brows, glasses, rosy cheeks, mustache, full beard & collar!
    nose_scaled = posed_lm["nose_tip"] * scale + Vector((0.0, 0.0, z_shift))
    cams["face"].location = Vector((nose_scaled.x - 0.14, nose_scaled.y - 0.74, nose_scaled.z + 0.02))
    cams["face"].rotation_euler = (Vector((nose_scaled.x, nose_scaled.y + 0.03, nose_scaled.z - 0.028)) - cams["face"].location).to_track_quat("-Z", "Y").to_euler()

    configure_render_and_viewport(samples=64)

    # Skip the v1 unused MPFB image import so only crisp Santa textures are packed
    for img in list(bpy.data.images):
        if img.users == 0:
            bpy.data.images.remove(img)
    # Pack all generated & active textures inside the .blend
    bpy.ops.file.pack_all()
    bpy.context.preferences.filepaths.save_version = 0  # avoid .blend1 clutter
    bpy.ops.wm.save_as_mainfile(filepath=BLEND_OUT, compress=True)
    backup = BLEND_OUT + "1"
    if os.path.exists(backup):
        os.remove(backup)

    tris, verts = count_scene_triangles(col_santa)
    packed_imgs = [img.name for img in bpy.data.images if img.packed_file is not None]
    log(f"Saved {BLEND_OUT} ({os.path.getsize(BLEND_OUT)/1e6:.2f} MB) | SantaClaus: {tris:,} tris, {verts:,} verts | packed images: {len(packed_imgs)} {packed_imgs}")

    if not skip_render:
        render_previews(cams, render_dir, samples=samples)

    log(f"All done in {time.time() - t_start:.1f}s.")


if __name__ == "__main__":
    main()
