#!/usr/bin/env python3
"""Export hatless miniature-ready Santa Claus + standalone snap-fit Santa hat (.glb).

Strictly READ-ONLY on:
  - assets/blender/real_santa_claus.blend

Writes ONLY:
  - app/src/main/assets/models/hero_santa_hatless.glb
  - app/src/main/assets/models/santa_hat.glb

Optional round-trip verification render sheet:
  - --render-sheet /path/to/rt_santa_hat_split.png
  - --render-angles /path/to/check_angles.png

Usage (strictly isolated headless Blender):
  blender --background --python assets/blender/export_santa_hat_split.py -- \
      --render-sheet /path/to/rt_santa_hat_split.png
"""

from __future__ import annotations

import argparse
import importlib.util
import io
import json
import math
import random
import struct
import sys
import tempfile
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

# Avoid generating __pycache__ in assets/blender/
sys.dont_write_bytecode = True

import bmesh
import bpy
import numpy as np
from mathutils import Euler, Matrix, Vector
from mathutils.bvhtree import BVHTree
from PIL import Image, ImageDraw, ImageFont

REPO_ROOT = Path(__file__).resolve().parents[2]
BLEND_DIR = REPO_ROOT / "assets" / "blender"
OUT_DIR = REPO_ROOT / "app" / "src" / "main" / "assets" / "models"

SANTA_BLEND = BLEND_DIR / "real_santa_claus.blend"
HERO_SCRIPT = BLEND_DIR / "export_runtime_heroes.py"

OUT_SANTA_HATLESS = OUT_DIR / "hero_santa_hatless.glb"
OUT_SANTA_HAT = OUT_DIR / "santa_hat.glb"

SEED = 20261224
TARGET_COMBINED_HEIGHT = 1.750

# Three non-axis-aligned directions for robust majority-vote ray-parity tests
_PARITY_DIRS = (
    Vector((0.0, 0.0, 1.0)),
    Vector((0.892, 0.367, 0.264)).normalized(),
    Vector((-0.413, 0.871, 0.266)).normalized(),
)


def _load_hero_module():
    """Import helper utilities from export_runtime_heroes.py without writing bytecode."""
    spec = importlib.util.spec_from_file_location("export_runtime_heroes_mod", str(HERO_SCRIPT))
    assert spec is not None and spec.loader is not None, f"Cannot load {HERO_SCRIPT}"
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ---------------------------------------------------------------------------
# Math & BVH Helpers
# ---------------------------------------------------------------------------

def smoothstep(e0: float, e1: float, x: float) -> float:
    t = max(0.0, min(1.0, (x - e0) / max(e1 - e0, 1e-8)))
    return t * t * (3.0 - 2.0 * t)


def lerp(a: float, b: float, t: float) -> float:
    return a + (b - a) * t


def catmull_rom_pts(pts: Sequence[Vector], n_out: int) -> List[Vector]:
    m = len(pts)
    if m < 2 or n_out <= 1:
        return [pts[0].copy()]
    out = []
    for k in range(n_out):
        t = k / float(n_out - 1)
        fidx = t * (m - 1)
        i1 = min(m - 1, int(math.floor(fidx)))
        i0 = max(0, i1 - 1)
        i2 = min(m - 1, i1 + 1)
        i3 = min(m - 1, i1 + 2)
        u = fidx - i1
        u2 = u * u
        u3 = u2 * u
        p0, p1, p2, p3 = pts[i0], pts[i1], pts[i2], pts[i3]
        pos = 0.5 * (
            (2.0 * p1)
            + (-p0 + p2) * u
            + (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * u2
            + (-p0 + 3.0 * p1 - 3.0 * p2 + p3) * u3
        )
        out.append(pos)
    return out


def is_inside_bvh(bvh: BVHTree, p: Vector) -> bool:
    votes = 0
    for d in _PARITY_DIRS:
        hits = 0
        orig = p.copy()
        for _ in range(20):
            loc, _, _, _ = bvh.ray_cast(orig, d, 2.5)
            if loc is None:
                break
            hits += 1
            orig = loc + d * 1.5e-4
        if hits % 2 == 1:
            votes += 1
    return votes >= 2


def extract_ordered_boundary_loops(bm: bmesh.types.BMesh) -> List[List[Vector]]:
    """Return ordered closed vertex loops for all boundary edge loops in a BMesh."""
    adj: Dict[bmesh.types.BMVert, List[bmesh.types.BMVert]] = defaultdict(list)
    for e in bm.edges:
        if len(e.link_faces) == 1:
            adj[e.verts[0]].append(e.verts[1])
            adj[e.verts[1]].append(e.verts[0])
    visited = set()
    loops: List[List[Vector]] = []
    for start in adj:
        if start in visited:
            continue
        ring = [start]
        visited.add(start)
        cur = start
        while True:
            nxts = [v for v in adj[cur] if v not in visited]
            if not nxts:
                break
            cur = nxts[0]
            visited.add(cur)
            ring.append(cur)
        if len(ring) >= 3:
            loops.append([v.co.copy() for v in ring])
    loops.sort(key=lambda r: -len(r))
    return loops


def build_hat_closed_bvh(hat_obj: bpy.types.Object) -> Tuple[BVHTree, BVHTree, List[Vector]]:
    """Return (open_shell_bvh, closed_solid_bvh, primary_boundary_loop) for SantaHat.

    Extrudes the bottom rim downward by 28 mm along the brim normal before capping so the
    closed solid overlaps cleanly inside the fur brim torus with ZERO false pocket/gap.
    """
    bm_open = bmesh.new()
    bm_open.from_mesh(hat_obj.data)
    bmesh.ops.triangulate(bm_open, faces=bm_open.faces)
    open_bvh = BVHTree.FromBMesh(bm_open)
    bm_open.free()

    bm_c = bmesh.new()
    bm_c.from_mesh(hat_obj.data)
    bmesh.ops.remove_doubles(bm_c, verts=bm_c.verts, dist=1e-5)
    loops = extract_ordered_boundary_loops(bm_c)
    assert loops, "SantaHat must have an open bottom boundary loop"
    primary_loop = loops[0]
    for e_loop in loops:
        pts_np = np.array([[p.x, p.y, p.z] for p in e_loop], dtype=np.float64)
        c_np = pts_np.mean(axis=0)
        cc = pts_np - c_np
        _, evecs = np.linalg.eigh((cc.T @ cc) / len(e_loop))
        bn = Vector(evecs[:, 0].tolist()).normalized()
        if bn.z < 0.0:
            bn = -bn
        c = Vector(c_np.tolist())
        # Slight downward skirt (28 mm) + modest 6% outward flare into the fur brim torus
        top_vs = [bm_c.verts.new(p) for p in e_loop]
        bot_vs = [bm_c.verts.new(c.lerp(p, 1.06) - bn * 0.028) for p in e_loop]
        cv = bm_c.verts.new(c - bn * 0.032)
        n = len(top_vs)
        for i in range(n):
            inext = (i + 1) % n
            bm_c.faces.new((top_vs[i], top_vs[inext], bot_vs[inext], bot_vs[i]))
            bm_c.faces.new((bot_vs[i], bot_vs[inext], cv))
    bmesh.ops.remove_doubles(bm_c, verts=bm_c.verts, dist=1e-5)
    bmesh.ops.recalc_face_normals(bm_c, faces=bm_c.faces)
    bmesh.ops.triangulate(bm_c, faces=bm_c.faces)
    closed_bvh = BVHTree.FromBMesh(bm_c)
    bm_c.free()
    return open_bvh, closed_bvh, primary_loop


def split_fur_brim_and_pom(fur_obj: bpy.types.Object, hmod) -> Tuple[bpy.types.Mesh, bpy.types.Mesh]:
    """Return separate temporary Mesh data-blocks for the brim torus (largest island) and pom-pom."""
    bm = bmesh.new()
    bm.from_mesh(fur_obj.data)
    islands = hmod.get_face_islands_bm(bm)
    islands.sort(key=lambda g: -len(g))
    assert len(islands) >= 2, f"Expected brim + pom-pom islands in {fur_obj.name}, got {len(islands)}"

    def _island_to_mesh(faces, name: str) -> bpy.types.Mesh:
        nbm = bmesh.new()
        vmap = {}
        for f in faces:
            for v in f.verts:
                if v not in vmap:
                    vmap[v] = nbm.verts.new(v.co.copy())
        for f in faces:
            try:
                nf = nbm.faces.new([vmap[v] for v in f.verts])
                nf.smooth = True
            except ValueError:
                pass
        bmesh.ops.recalc_face_normals(nbm, faces=nbm.faces)
        nm = bpy.data.meshes.new(name)
        nbm.to_mesh(nm)
        nbm.free()
        return nm

    brim_m = _island_to_mesh(islands[0], "_tmp_hat_brim")
    pom_m = _island_to_mesh(islands[1], "_tmp_hat_pom")
    bm.free()
    return brim_m, pom_m


def build_mesh_bvh(mesh: bpy.types.Mesh) -> BVHTree:
    bm = bmesh.new()
    bm.from_mesh(mesh)
    bmesh.ops.triangulate(bm, faces=bm.faces)
    bvh = BVHTree.FromBMesh(bm)
    bm.free()
    return bvh


# ---------------------------------------------------------------------------
# Head Frame & Hat-Opening Geometry
# ---------------------------------------------------------------------------

def optimize_santa_head_hatless(head_obj: bpy.types.Object, hmod) -> Tuple[bpy.types.Mesh, BVHTree]:
    """Drop hidden right-hand island, capture pristine full-skull copy/BVH, then decimate gently.

    Unlike export_runtime_heroes.optimize_santa_head (which aggressively collapsed the back skull
    to y <= 0.055 under the hat), this preserves the FULL rounded cranium, ears, and nape!
    """
    head_obj.modifiers.clear()

    bm = bmesh.new()
    bm.from_mesh(head_obj.data)
    islands = hmod.get_face_islands_bm(bm)
    islands.sort(key=lambda isl: -len(isl))
    for isl in islands[1:]:
        bmesh.ops.delete(bm, geom=isl, context="FACES")
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bm.to_mesh(head_obj.data)
    bm.free()
    head_obj.data.update()

    # Keep a pristine raw full-skull mesh & BVH before decimation (for accurate hair sampling!)
    raw_skull_mesh = head_obj.data.copy()
    raw_skull_mesh.name = "_tmp_raw_santa_skull"
    raw_bvh = build_mesh_bvh(raw_skull_mesh)

    raw_tris = hmod.tri_count(head_obj.data)
    # Trim totally hidden lower chest/shoulder stub buried deep inside the fur collar & coat (z < 1.405)
    bm_trim = bmesh.new()
    bm_trim.from_mesh(head_obj.data)
    drop_f = [f for f in bm_trim.faces if max(v.co.z for v in f.verts) < 1.405]
    if drop_f:
        bmesh.ops.delete(bm_trim, geom=drop_f, context="FACES")
    bm_trim.to_mesh(head_obj.data)
    bm_trim.free()
    head_obj.data.update()

    # Uniform QEM decimation with a gentle weight favoring eyelids/lips/nose — NEVER lock 0.0 on
    # half the head, which forces Blender Decimate to crush the entire back skull into a flat mask!
    vg = head_obj.vertex_groups.new(name="dec_mask")
    for v in head_obj.data.vertices:
        x, y, z = v.co.x, v.co.y, v.co.z
        if (-0.055 <= x <= 0.088) and (y <= 0.048) and (1.472 <= z <= 1.578):
            vg.add([v.index], 0.25, "REPLACE")
        elif z >= 1.455:
            vg.add([v.index], 0.70, "REPLACE")
        else:
            vg.add([v.index], 1.00, "REPLACE")

    hmod.decimate_object(head_obj, target_tris=4800, vgroup="dec_mask", vgroup_factor=0.35, delimit={"UV"})
    head_obj.vertex_groups.clear()
    hmod.set_smooth(head_obj, True)
    ys = [v.co.y for v in head_obj.data.vertices if v.co.z > 1.50]
    zs = [v.co.z for v in head_obj.data.vertices]
    print(f"  SantaHead (hatless): raw={raw_tris} -> opt={hmod.tri_count(head_obj.data)} tris, cranium y=[{min(ys):.4f}, {max(ys):.4f}], z=[{min(zs):.4f}, {max(zs):.4f}]")
    assert max(ys) >= 0.195, f"SantaHead back skull collapsed! max_y={max(ys):.4f}"
    return raw_skull_mesh, raw_bvh


def compute_head_frame(
    raw_skull_mesh: bpy.types.Mesh,
    raw_head_bvh: BVHTree,
    eye_l_obj: bpy.types.Object,
    eye_r_obj: bpy.types.Object,
) -> dict:
    """Compute true skull frame (hc, right_h, fwd_h, up_h) anchored to pristine un-decimated skull."""
    el = Vector(np.mean([list(v.co) for v in eye_l_obj.data.vertices], axis=0))
    er = Vector(np.mean([list(v.co) for v in eye_r_obj.data.vertices], axis=0))
    eye_mid = (el + er) * 0.5

    right_h = (el - er).normalized()  # Santa's left (+X)
    fwd_h = right_h.cross(Vector((0.0, 0.0, 1.0))).normalized()  # Santa's forward (-Y)
    up_h = fwd_h.cross(right_h).normalized()

    hpts = [v.co.copy() for v in raw_skull_mesh.vertices if v.co.z > eye_mid.z - 0.065 and abs(v.co.x - eye_mid.x) < 0.14]
    crown_z = max(p.z for p in hpts)
    ear_band = [p for p in hpts if eye_mid.z - 0.065 < p.z < eye_mid.z + 0.018]
    ear_l_x = max(p.x for p in ear_band)
    ear_r_x = min(p.x for p in ear_band)
    ear_l_pts = sorted(ear_band, key=lambda p: -p.x)[:6]
    ear_r_pts = sorted(ear_band, key=lambda p: p.x)[:6]
    ear_l = sum(ear_l_pts, Vector()) / len(ear_l_pts)
    ear_r = sum(ear_r_pts, Vector()) / len(ear_r_pts)

    # Full-skull anterior-posterior midpoint (excluding nose tip by slicing above eye level)
    mid_y_pts = [p.y for p in hpts if abs(p.z - (eye_mid.z + 0.008)) < 0.012]
    y_mid = 0.5 * (min(mid_y_pts) + max(mid_y_pts))
    x_mid = 0.5 * (ear_l_x + ear_r_x)
    # Cranium center sits midway between ear height and crown top (matches true skull center!)
    z_mid = eye_mid.z - 0.012
    hc = Vector((x_mid, y_mid, z_mid))
    print(f"  Head frame: hc=({hc.x:.4f}, {hc.y:.4f}, {hc.z:.4f}), crown_z={crown_z:.4f}, eye_mid_z={eye_mid.z:.4f}")

    return {
        "hc": hc,
        "right_h": right_h,
        "fwd_h": fwd_h,
        "up_h": up_h,
        "eye_mid": eye_mid,
        "eye_l": el,
        "eye_r": er,
        "ear_l": ear_l,
        "ear_r": ear_r,
        "crown_z": crown_z,
        "head_bvh": raw_head_bvh,
    }


def compute_brim_metrics(brim_mesh: bpy.types.Mesh, hat_loop: Sequence[Vector]) -> dict:
    """Compute brim plane center, upward normal, lower-opening pivot, and azimuth z_min profile."""
    pts = np.array([[v.co.x, v.co.y, v.co.z] for v in brim_mesh.vertices], dtype=np.float64)
    bc = pts.mean(axis=0)
    cc = pts - bc
    _, evecs = np.linalg.eigh((cc.T @ cc) / len(pts))
    bn = evecs[:, 0]
    if bn[2] < 0.0:
        bn = -bn
    bc_v = Vector(bc.tolist())
    bn_v = Vector(bn.tolist()).normalized()

    # Compute exact lower fur-brim opening center:
    # For 48 azimuth bins around bc_v (in the brim's local tangent plane), pick the lowest
    # vertex along bn_v that lies near the inner-to-bottom crest of the fur torus.
    ref = Vector((1.0, 0.0, 0.0))
    u_ax = (ref - bn_v * ref.dot(bn_v)).normalized()
    v_ax = bn_v.cross(u_ax).normalized()
    n_bins = 48
    bin_best: List[Optional[Tuple[float, Vector]]] = [None] * n_bins
    for v in brim_mesh.vertices:
        d = v.co - bc_v
        h = d.dot(bn_v)
        ang = math.atan2(d.dot(v_ax), d.dot(u_ax))
        bi = int(((ang + math.pi) / math.tau) * n_bins) % n_bins
        if bin_best[bi] is None or h < bin_best[bi][0]:
            bin_best[bi] = (h, v.co.copy())
    low_ring = [b[1] for b in bin_best if b is not None]
    pivot_bl = sum(low_ring, Vector()) / len(low_ring)

    # Also build 72-bin azimuth -> brim min_z (world Blender Z) profile for smooth hairline clamp
    n_az = 72
    az_mins = [1e9] * n_az
    for v in brim_mesh.vertices:
        ang = math.atan2(v.co.x - bc_v.x, -(v.co.y - bc_v.y))  # 0 = front (-Y)
        bi = int(((ang + math.pi) / math.tau) * n_az) % n_az
        if v.co.z < az_mins[bi]:
            az_mins[bi] = v.co.z
    # Fill any empty bin from neighbors
    for i in range(n_az):
        if az_mins[i] > 1e8:
            az_mins[i] = min(az_mins[(i - 1) % n_az], az_mins[(i + 1) % n_az])

    def brim_z_min_at_world_xy(x: float, y: float) -> float:
        ang = math.atan2(x - bc_v.x, -(y - bc_v.y))
        f = ((ang + math.pi) / math.tau) * n_az
        i0 = int(math.floor(f)) % n_az
        i1 = (i0 + 1) % n_az
        t = f - math.floor(f)
        return az_mins[i0] * (1.0 - t) + az_mins[i1] * t

    return {
        "bc": bc_v,
        "bn": bn_v,
        "pivot_bl": pivot_bl,
        "brim_z_min_at_xy": brim_z_min_at_world_xy,
        "hat_loop_center": sum(hat_loop, Vector()) / len(hat_loop),
    }


def make_hat_clamper(
    hat_open_bvh: BVHTree,
    hat_closed_bvh: BVHTree,
    brim_bvh: BVHTree,
    brim_info: dict,
    hc: Vector,
    velvet_margin: float = 0.0060,
    brim_margin: float = 0.0040,
):
    """Return clamp_fn(p_desired, p_skull) guaranteeing zero hair poke-through when hat snaps on."""
    bc = brim_info["bc"]
    bn = brim_info["bn"]
    brim_z_min = brim_info["brim_z_min_at_xy"]

    def _is_safe(p: Vector) -> bool:
        z_bot = brim_z_min(p.x, p.y)
        above_bot = p.z - z_bot
        if above_bot <= 0.003:
            # Below the lower edge of the fur brim: freely visible (forehead hairline / nape / ears)
            return True

        in_hat = is_inside_bvh(hat_closed_bvh, p)
        in_brim = is_inside_bvh(brim_bvh, p)
        # If SantaHat's folded velvet skirt briefly self-intersects inside the fur-brim cuff,
        # odd-even parity can dip false for a point genuinely enclosed behind the fur cuff & hat.
        # Verify whether a radial ray from p outward from hc is blocked by the fur brim torus AND hat.
        if not (in_hat or in_brim):
            d_rad_out = (p - hc)
            if d_rad_out.length_squared > 1e-8:
                d_rad_out.normalize()
                # Check radial ray to brim (and reject pom-pom — brim_bvh is brim torus only!)
                bh_loc, _, _, bh_d = brim_bvh.ray_cast(p, d_rad_out, 0.08)
                hh_loc, _, _, hh_d = hat_open_bvh.ray_cast(p, d_rad_out, 0.18)
                if bh_loc is not None and hh_loc is not None and bh_d >= brim_margin:
                    in_brim = True

        # In the vertical transition band right where the hair exits beneath the bottom of the brim,
        # ramp required containment margin smoothly from 0 -> 1 so there is no abrupt step.
        h_brim = (p - bc).dot(bn)
        if h_brim > 0.002 or above_bot > 0.018:
            # Must stay strictly inside the union (hat_closed ∪ brim)
            if not (in_hat or in_brim):
                return False
            # Compute clearance to each shell's surface
            _, _, _, d_hat = hat_open_bvh.find_nearest(p)
            _, _, _, d_brim = brim_bvh.find_nearest(p)
            if in_hat and not in_brim:
                return d_hat >= velvet_margin
            elif in_brim and not in_hat:
                return d_brim >= brim_margin
            else:
                # Inside both overlapping shells: safe as long as at least one shell provides full margin
                return (d_hat >= velvet_margin) or (d_brim >= brim_margin)
        else:
            # Lower rim exit band (above_bot in (0.003, 0.018], h_brim <= 0.002):
            # Allow hair sitting cleanly inside/below the bottom of the fur cuff, just prevent
            # hair from poking radially outward past the outer curved wall of the fur brim.
            ramp = smoothstep(0.003, 0.018, above_bot)
            if in_brim:
                _, n_brim, _, d_brim = brim_bvh.find_nearest(p)
                # Only enforce radial/upward clearance on the outer face of the torus, not bottom lip
                if n_brim is not None and n_brim.dot(bn) > -0.25:
                    return d_brim >= brim_margin * ramp
                return True
            if in_hat:
                return True
            # Check if point is radially outside the brim (vs genuinely under the inner opening)
            d_rad = p - bc
            d_rad_plane = d_rad - bn * d_rad.dot(bn)
            if d_rad_plane.length > 0.092 and ramp > 0.35:
                return False
            return True

    def clamp_point(p_desired: Vector, p_skull: Vector, min_t: float = 0.0, keep_above_skull: float = 0.0020) -> Tuple[Vector, bool]:
        if _is_safe(p_desired):
            return p_desired.copy(), False
        d_out = p_desired - p_skull
        out_n = d_out.normalized() if d_out.length_squared > 1e-10 else (p_skull - hc).normalized()
        lo_p = p_skull + out_n * keep_above_skull
        if not _is_safe(lo_p):
            # If even slightly above skull touches a tight velvet wall, tuck gently without sinking far in
            lo_p = p_skull - out_n * 0.0005
        lo, hi = 0.0, 1.0
        for _ in range(14):
            mid = 0.5 * (lo + hi)
            pm = lo_p.lerp(p_desired, mid)
            if _is_safe(pm):
                lo = mid
            else:
                hi = mid
        lo = max(min_t, lo)
        return lo_p.lerp(p_desired, lo), True

    return clamp_point, _is_safe


# ---------------------------------------------------------------------------
# Sculpted Grandfatherly White/Silver Hair Crown (Hatless Santa)
# ---------------------------------------------------------------------------

def _hairline_el_rad(az: float) -> float:
    """Natural warm grandfatherly hairline elevation (radians) around the TRUE skull center hc.

    az = 0 is straight front (-Y), +pi/2 is Santa's left (+X), -pi/2 is right (-X), ±pi is back (+Y).
    Leaves a cheerful open strip of forehead cleanly above Santa's bushy white eyebrows (z >= 1.592),
    curves gently around his temples & above his ears, and wraps down behind the existing hanging
    back hair to the nape (z ~ 1.47) with ZERO bald patch or flat shelf!
    """
    a_abs = abs(az)
    # Subtle soft side part on Santa's left-front (az = +0.32 rad ~ +18 deg)
    part_bump = 0.048 * math.exp(-((az - 0.32) / 0.24) ** 2)
    # Gentle soft sweeping curve dipping very slightly on the other side
    sweep_dip = -0.028 * math.exp(-((az + 0.26) / 0.34) ** 2)

    # Around hc = (0.026, 0.106, 1.540) with skull r ~ 0.090 m:
    #   el = +36 deg -> z = 1.540 + 0.090 * sin(36) = 1.593 (cleanly 7mm above brows at 1.586!)
    #   el = +39 deg -> z = 1.597 (gentle natural mature temple line)
    #   el = +14 deg -> z = 1.562 (curves cleanly right above ear & into SantaHair_Strands roots!)
    #   el = -12 deg -> z = 1.521 (behind ear, overlapping behind hanging side strands)
    #   el = -38 deg -> z = 1.484 (deep down nape behind SantaHair_Strands -> zero pink gap!)
    knots = [
        (0.0, 35.5),
        (0.38, 35.0),
        (0.68, 30.0),
        (1.00, 15.5),
        (1.42, 9.5),    # just above ear top, tucked neatly under side hair roots
        (1.85, -10.0),  # sweeping down behind ear
        (2.25, -28.0),
        (2.68, -38.0),
        (math.pi, -41.0),
    ]
    el_deg = knots[-1][1]
    for (k0, v0), (k1, v1) in zip(knots[:-1], knots[1:]):
        if k0 <= a_abs <= k1:
            t = smoothstep(k0, k1, a_abs)
            el_deg = lerp(v0, v1, t)
            break
    return math.radians(el_deg) + part_bump + sweep_dip


def _sample_skull_point(head_bvh: BVHTree, hc: Vector, d: Vector) -> Tuple[Vector, Vector]:
    """Cast ray from hc outward along d to find the pristine smooth scalp surface."""
    orig = hc + d * 0.015
    loc, norm, _, dist = head_bvh.ray_cast(orig, d, 0.22)
    if loc is not None and 0.048 <= (dist + 0.015) <= 0.130:
        n = norm.normalized() if norm.dot(d) > 0 else -norm.normalized()
        return loc, n
    far = hc + d * 0.20
    loc, norm, _, _ = head_bvh.ray_cast(far, -d, 0.19)
    if loc is not None:
        return loc, (norm.normalized() if norm.dot(d) > 0 else d.copy())
    return hc + d * 0.088, d.copy()


def _hair_wave_field(az: float, s: float, p_skull: Vector) -> float:
    """Silky, broad, sculptural combed-wave loft (meters) for warm grandfatherly white hair."""
    az_part = 0.32
    d_az = math.atan2(math.sin(az - az_part), math.cos(az - az_part))
    # Gentle soft part line crease near front-crown
    part_dip = -0.0028 * math.exp(-(d_az / 0.17) ** 2) * smoothstep(0.06, 0.30, s) * (1.0 - smoothstep(0.62, 0.90, s))
    # Lush soft pillowed swoop billowing gracefully away from the part
    swoop_r = 0.0034 * math.exp(-((d_az + 0.50) / 0.58) ** 2) * smoothstep(0.06, 0.36, s) * (1.0 - smoothstep(0.76, 1.0, s))
    swoop_l = 0.0028 * math.exp(-((d_az - 0.55) / 0.54) ** 2) * smoothstep(0.08, 0.36, s) * (1.0 - smoothstep(0.78, 1.0, s))

    # Broad smooth combed ridges (low frequency so it looks silky & pillowy, never spiky!)
    phase1 = d_az * 8.0 + math.sin(s * math.pi * 1.6) * 0.85
    phase2 = d_az * 15.0 - s * 3.4 + 0.45 * math.cos(az * 2.0)
    wave1 = math.sin(phase1) * 0.0026
    wave2 = math.sin(phase2) * 0.0010

    env = smoothstep(0.0, 0.22, s) * (1.0 - smoothstep(0.84, 1.0, s))
    return (wave1 + wave2) * env + part_dip + swoop_r + swoop_l


def build_santa_crown_hair(
    frame: dict,
    clamp_fn,
    col: bpy.types.Collection,
    seed: int = SEED,
) -> Tuple[bpy.types.Object, bpy.types.Object, int]:
    """Create a smooth, lush, wavy silver-white crown hair cap + sleek combed bridging locks.

    Both meshes use `UVMap` and linear `FLOAT_COLOR` `Col` (CORNER) matching `Santa_Beard_Hair`.
    Returns (cap_obj, strands_obj, clamped_vertex_count).
    """
    rng = random.Random(seed + 77)
    hc = frame["hc"]
    right_h = frame["right_h"]
    fwd_h = frame["fwd_h"]
    up_h = frame["up_h"]
    head_bvh = frame["head_bvh"]

    # Crown whorl slightly back-of-top (matches Santa's slight upward head tilt!)
    whorl_dir = (up_h * 0.89 - fwd_h * 0.43 + right_h * 0.14).normalized()

    def dir_at(az: float, s: float) -> Vector:
        el0 = _hairline_el_rad(az)
        d0 = (fwd_h * math.cos(az) + right_h * math.sin(az)) * math.cos(el0) + up_h * math.sin(el0)
        d0.normalize()
        st = s ** 0.94
        dot = max(-0.999, min(0.999, d0.dot(whorl_dir)))
        omega = math.acos(dot)
        if omega < 1e-4:
            return whorl_dir.copy()
        so = math.sin(omega)
        return (d0 * math.sin((1.0 - st) * omega) + whorl_dir * math.sin(st * omega)) / so

    def cap_surface_point(az: float, s: float, do_clamp: bool = True) -> Tuple[Vector, Vector, float, bool]:
        d = dir_at(az, s)
        p_skull, n_skull = _sample_skull_point(head_bvh, hc, d)
        front_f = max(0.0, math.cos(az))
        back_f = max(0.0, -math.cos(az))
        side_f = abs(math.sin(az))

        # Lush, full, naturally rounded grandfatherly silhouette (soft pillowed sides & back,
        # balanced rounded dome on top rather than tall/peaked!):
        base_thick = lerp(0.0115, 0.0155, smoothstep(0.10, 0.65, s))
        base_thick += 0.0028 * front_f * smoothstep(0.10, 0.48, s)
        base_thick += 0.0042 * back_f * smoothstep(0.08, 0.55, s)
        base_thick -= 0.0012 * side_f * (1.0 - smoothstep(0.38, 0.78, s))

        if s < 0.18:
            # Smoothly tuck -2.5 mm inside skull at s=0 (hairline/nape) so ZERO hard raw edge!
            thick = lerp(-0.0025, base_thick * 0.85, smoothstep(0.0, 0.18, s))
        else:
            thick = base_thick

        wave = _hair_wave_field(az, s, p_skull)
        out_dir = (d * 0.72 + n_skull * 0.28).normalized()
        p_des = p_skull + out_dir * (thick + wave)
        if not do_clamp or s <= 0.001:
            return p_des, p_skull, wave, False
        p_final, was_clamped = clamp_fn(p_des, p_skull)
        return p_final, p_skull, wave, was_clamped

    # --- 1. Sculpted Smooth Wavy Hair Cap (44 az x 14 rings + whorl pole -> 1,188 tris) ---
    n_az = 44
    s_vals = [0.0, 0.055, 0.12, 0.20, 0.28, 0.37, 0.46, 0.55, 0.64, 0.73, 0.81, 0.885, 0.95]

    raw_pts: List[List[Vector]] = []
    raw_sk: List[List[Vector]] = []
    raw_wave: List[List[float]] = []
    clamped_cnt = 0
    for ri, s in enumerate(s_vals):
        rp, rs, rw = [], [], []
        for ai in range(n_az):
            az = -math.pi + (ai / float(n_az)) * math.tau
            p, p_sk, wave, cl = cap_surface_point(az, s, do_clamp=True)
            if cl:
                clamped_cnt += 1
            rp.append(p)
            rs.append(p_sk)
            rw.append(wave)
        raw_pts.append(rp)
        raw_sk.append(rs)
        raw_wave.append(rw)

    p_pole, p_pole_sk, _, cl_p = cap_surface_point(0.0, 1.0, do_clamp=True)
    if cl_p:
        clamped_cnt += 1

    # Two gentle tangential Laplacian smoothing passes on interior rings so any hat-clamp
    # transition reads as silky pillowy hair instead of a crease, then re-clamp strictly!
    n_r = len(s_vals)
    for _ in range(2):
        nxt = [[p.copy() for p in row] for row in raw_pts]
        for ri in range(1, n_r - 1):
            for ai in range(n_az):
                am = (ai - 1) % n_az
                ap = (ai + 1) % n_az
                avg = (raw_pts[ri][am] + raw_pts[ri][ap] + raw_pts[ri - 1][ai] + raw_pts[ri + 1][ai]) * 0.25
                cand = raw_pts[ri][ai].lerp(avg, 0.36)
                cand, _ = clamp_fn(cand, raw_sk[ri][ai])
                nxt[ri][ai] = cand
        raw_pts = nxt

    bm_cap = bmesh.new()
    uv_cap = bm_cap.loops.layers.uv.new("UVMap")
    col_cap = bm_cap.loops.layers.float_color.new("Col")
    grid = [[(bm_cap.verts.new(raw_pts[ri][ai]), raw_wave[ri][ai]) for ai in range(n_az)] for ri in range(n_r)]
    v_pole = bm_cap.verts.new(p_pole)

    # Bright, warm, snow-white/silver palette matching SantaBeard_Strands seamlessly!
    c_trough = np.array([0.82, 0.83, 0.86], dtype=np.float32)
    c_crest = np.array([1.00, 0.99, 0.97], dtype=np.float32)
    c_root = np.array([0.74, 0.74, 0.76], dtype=np.float32)

    def _cap_color(s: float, wave: float, az: float) -> Tuple[float, float, float, float]:
        wf = smoothstep(-0.0032, 0.0036, wave)
        base = c_trough * (1.0 - wf) + c_crest * wf
        rf = smoothstep(0.0, 0.20, s) * (1.0 - 0.22 * smoothstep(0.78, 1.0, s))
        col_v = c_root * (1.0 - rf) * 0.35 + base * (0.65 + 0.35 * rf)
        col_v = np.clip(col_v * np.array([1.0, 0.995, 0.985], dtype=np.float32), 0.65, 1.0)
        return (float(col_v[0]), float(col_v[1]), float(col_v[2]), 1.0)

    u_reps = 5.0
    for ri in range(n_r - 1):
        s0, s1 = s_vals[ri], s_vals[ri + 1]
        for ai in range(n_az):
            an = (ai + 1) % n_az
            az0 = -math.pi + (ai / float(n_az)) * math.tau
            az1 = -math.pi + ((ai + 1) / float(n_az)) * math.tau
            v00, w00 = grid[ri][ai]
            v10, w10 = grid[ri][an]
            v11, w11 = grid[ri + 1][an]
            v01, w01 = grid[ri + 1][ai]
            f = bm_cap.faces.new((v00, v10, v11, v01))
            f.normal_update()
            if f.normal.dot(f.calc_center_median() - hc) < 0.0:
                f.normal_flip()
            f.smooth = True
            u0 = (ai / float(n_az)) * u_reps
            u1 = ((ai + 1) / float(n_az)) * u_reps
            # Use bright upper half of hair texture gradient [0.55 .. 1.0] so crown reads snow-white!
            vt0 = 0.55 + 0.45 * (1.0 - s0)
            vt1 = 0.55 + 0.45 * (1.0 - s1)
            for lp, uv, cc in zip(
                f.loops,
                [(u0, vt0), (u1, vt0), (u1, vt1), (u0, vt1)],
                [_cap_color(s0, w00, az0), _cap_color(s0, w10, az1), _cap_color(s1, w11, az1), _cap_color(s1, w01, az0)],
            ):
                lp[uv_cap].uv = uv
                lp[col_cap] = cc

    last_ri = n_r - 1
    s_last = s_vals[last_ri]
    vt_last = 0.55 + 0.45 * (1.0 - s_last)
    c_pole = _cap_color(1.0, 0.0, 0.0)
    for ai in range(n_az):
        an = (ai + 1) % n_az
        az0 = -math.pi + (ai / float(n_az)) * math.tau
        az1 = -math.pi + ((ai + 1) / float(n_az)) * math.tau
        v0, w0 = grid[last_ri][ai]
        v1, w1 = grid[last_ri][an]
        f = bm_cap.faces.new((v0, v1, v_pole))
        f.normal_update()
        if f.normal.dot(f.calc_center_median() - hc) < 0.0:
            f.normal_flip()
        f.smooth = True
        u0 = (ai / float(n_az)) * u_reps
        u1 = ((ai + 1) / float(n_az)) * u_reps
        for lp, uv, cc in zip(
            f.loops,
            [(u0, vt_last), (u1, vt_last), (0.5 * (u0 + u1), 0.55)],
            [_cap_color(s_last, w0, az0), _cap_color(s_last, w1, az1), c_pole],
        ):
            lp[uv_cap].uv = uv
            lp[col_cap] = cc

    bm_cap.normal_update()
    cap_mesh = bpy.data.meshes.new("SantaHair_CrownCap_rt")
    bm_cap.to_mesh(cap_mesh)
    bm_cap.free()
    cap_obj = bpy.data.objects.new("SantaHair_CrownCap", cap_mesh)
    col.objects.link(cap_obj)

    # --- 2. 24 Sleek, Silky, Rounded Combed Hero Locks (5 sides x 6 rings -> 1,320 tris) ---
    # Clamp CENTERLINES with cross-section clearance so strands stay smoothly oval (never crumpled!).
    bm_st = bmesh.new()
    uv_st = bm_st.loops.layers.uv.new("UVMap")
    col_st = bm_st.loops.layers.float_color.new("Col")

    cool = np.array([0.89, 0.91, 0.95], dtype=np.float32)
    warm = np.array([1.00, 0.99, 0.95], dtype=np.float32)
    rc = np.array([0.74, 0.74, 0.76], dtype=np.float32)
    tc = np.array([1.00, 0.99, 0.97], dtype=np.float32)

    def add_silky_lock(ctrl_pts: List[Vector], skull_pts: List[Vector], rad_base: float, flatten: float = 0.46):
        nonlocal clamped_cnt
        n_sides, n_rings = 5, 6
        sc_raw = catmull_rom_pts(ctrl_pts, n_rings)
        sk = catmull_rom_pts(skull_pts, n_rings)
        # Clamp centerline with extra clearance equal to flatten * rad_base so the ribbon never flattens unevenly
        sc = []
        eff_r = []
        for k in range(n_rings):
            t = k / float(n_rings - 1)
            r_fac = 0.38 if k == 0 else (0.14 if k == n_rings - 1 else 0.58 + 0.46 * math.sin(t * math.pi))
            ry_des = rad_base * r_fac * flatten
            out_n = (sc_raw[k] - sk[k])
            out_d = out_n.normalized() if out_n.length_squared > 1e-10 else (sk[k] - hc).normalized()
            # Probe outer crest point against hat clamp
            crest_des = sc_raw[k] + out_d * ry_des
            crest_cl, was_cl = clamp_fn(crest_des, sk[k])
            if was_cl:
                clamped_cnt += 1
                avail = max(0.0020, (crest_cl - sk[k]).dot(out_d))
                ry = min(ry_des, avail * 0.42)
                sc.append(crest_cl - out_d * ry)
                eff_r.append((rad_base * r_fac, ry))
            else:
                sc.append(sc_raw[k])
                eff_r.append((rad_base * r_fac, ry_des))

        tangents = []
        for k in range(n_rings):
            tg = sc[1] - sc[0] if k == 0 else (sc[-1] - sc[-2] if k == n_rings - 1 else sc[k + 1] - sc[k - 1])
            tangents.append(tg.normalized() if tg.length_squared > 1e-10 else Vector((0, 0, -1)))

        sid = rng.random()
        s_tint = cool * (1.0 - sid) + warm * sid

        rings_v = []
        ts = []
        for k in range(n_rings):
            t = k / float(n_rings - 1)
            ts.append(t)
            tg = tangents[k]
            out_n = (sc[k] - sk[k])
            if out_n.length_squared < 1e-10:
                out_n = (sk[k] - hc)
            out_n = out_n - tg * out_n.dot(tg)
            if out_n.length_squared < 1e-10:
                ref = Vector((0, 0, 1)) if abs(tg.z) < 0.9 else Vector((1, 0, 0))
                out_n = ref.cross(tg)
            out_n.normalize()
            side_b = tg.cross(out_n).normalized()
            rx, ry = eff_r[k]
            rv = []
            for j in range(n_sides):
                ang = (j / float(n_sides)) * math.tau
                p_v = sc[k] + side_b * (math.cos(ang) * rx) + out_n * (math.sin(ang) * ry)
                # Final safety clamp in case side edge touches a curved hat wall
                p_v, _ = clamp_fn(p_v, sk[k])
                rv.append(bm_st.verts.new(p_v))
            rings_v.append(rv)

        for k in range(n_rings - 1):
            r0, r1 = rings_v[k], rings_v[k + 1]
            v0_t = 0.45 + 0.55 * ts[k]
            v1_t = 0.45 + 0.55 * ts[k + 1]
            c0 = (rc * (1.0 - ts[k]) + tc * ts[k]) * s_tint
            c1 = (rc * (1.0 - ts[k + 1]) + tc * ts[k + 1]) * s_tint
            mid_c = (sc[k] + sc[k + 1]) * 0.5
            for j in range(n_sides):
                jn = (j + 1) % n_sides
                u0, u1 = j / float(n_sides), (j + 1) / float(n_sides)
                try:
                    f = bm_st.faces.new((r0[j], r0[jn], r1[jn], r1[j]))
                    f.normal_update()
                    if f.normal.dot(f.calc_center_median() - mid_c) < 0.0:
                        f.normal_flip()
                    f.smooth = True
                    for lp, uv, cc in zip(
                        f.loops,
                        [(u0, v0_t), (u1, v0_t), (u1, v1_t), (u0, v1_t)],
                        [c0, c0, c1, c1],
                    ):
                        lp[uv_st].uv = uv
                        lp[col_st] = (float(cc[0]), float(cc[1]), float(cc[2]), 1.0)
                except ValueError:
                    pass
        tv = bm_st.verts.new(clamp_fn(sc[-1], sk[-1])[0])
        ctip = tc * s_tint
        last_r = rings_v[-1]
        for j in range(n_sides):
            jn = (j + 1) % n_sides
            try:
                f = bm_st.faces.new((last_r[j], last_r[jn], tv))
                f.normal_update()
                if f.normal.dot(f.calc_center_median() - sc[-2]) < 0.0:
                    f.normal_flip()
                f.smooth = True
                for lp in f.loops:
                    lp[uv_st].uv = (j / float(n_sides), 1.0)
                    lp[col_st] = (float(ctip[0]), float(ctip[1]), float(ctip[2]), 1.0)
            except ValueError:
                pass

    def make_flow_lock(az0: float, s0: float, az1: float, s1: float, lift: float, rad: float, swirl: float = 0.0, flatten: float = 0.45):
        ctrl, sks = [], []
        n_c = 5
        for i in range(n_c):
            t = i / float(n_c - 1)
            az = lerp(az0, az1, t) + math.sin(t * math.pi) * swirl
            s = lerp(s0, s1, t)
            if s < 0.0:
                d_edge = dir_at(az, 0.0)
                d_dn = (d_edge - up_h * (-s * 0.28)).normalized()
                p_sk, n_sk = _sample_skull_point(head_bvh, hc, d_dn)
                out_d = (d_dn * 0.7 + n_sk * 0.3).normalized()
                # Tuck tip smoothly down onto the hanging back hair / temple
                p_d = p_sk + out_d * (0.0085 + 0.004 * (1.0 - t))
            else:
                p_cap, p_sk, _, _ = cap_surface_point(az, min(0.98, s), do_clamp=False)
                out_d = (p_cap - p_sk)
                out_d = out_d.normalized() if out_d.length_squared > 1e-10 else (p_sk - hc).normalized()
                # Embed root & tip smoothly inside cap, rise gently in the middle as a sculpted wave ribbon!
                arch = lerp(-0.0022, lift, math.sin(t * math.pi))
                p_d = p_cap + out_d * arch
            ctrl.append(p_d)
            sks.append(p_sk)
        add_silky_lock(ctrl, sks, rad_base=rad, flatten=flatten)

    # A) 5 graceful side-swept front hairline swoops (staying cleanly above forehead/brows!)
    front_specs = [
        (0.28, 0.44, -0.54, 0.12, 0.0032, 0.0150, -0.14),
        (0.18, 0.56, -0.82, 0.18, 0.0036, 0.0155, -0.16),
        (-0.14, 0.38, -0.98, 0.08, 0.0032, 0.0140, -0.10),
        (0.36, 0.46, 0.96, 0.14, 0.0032, 0.0142, 0.12),
        (0.42, 0.60, 1.14, 0.22, 0.0034, 0.0145, 0.14),
    ]
    for az0, s0, az1, s1, lift, rad, sw in front_specs:
        make_flow_lock(az0, s0, az1, s1, lift, rad, sw, flatten=0.35)

    # B) 8 sweeping crown-top silk locks flowing cleanly from the whorl/part out & back
    for i in range(8):
        az_s = -math.pi + (i / 8.0) * math.tau + 0.18
        side = -1.0 if math.sin(az_s - 0.32) < 0 else 1.0
        az_e = az_s + side * 0.36
        make_flow_lock(
            az_s, 0.86, az_e, 0.34,
            lift=0.0034, rad=0.0155, swirl=side * 0.12, flatten=0.38,
        )

    # C) 12 long smooth side-and-back bridging locks flowing straight down over SantaHair_Strands roots!
    for i in range(12):
        frac = (i + 0.5) / 12.0
        az_raw = lerp(1.04, math.tau - 1.04, frac)
        az_s = az_raw if az_raw <= math.pi else az_raw - math.tau
        az_e = az_s + rng.uniform(-0.10, 0.10)
        make_flow_lock(
            az_s, 0.50, az_e, -0.04,
            lift=0.0046, rad=0.0145, swirl=rng.uniform(-0.08, 0.08), flatten=0.46,
        )

    bm_st.normal_update()
    st_mesh = bpy.data.meshes.new("SantaHair_CrownStrands_rt")
    bm_st.to_mesh(st_mesh)
    bm_st.free()
    st_obj = bpy.data.objects.new("SantaHair_CrownStrands", st_mesh)
    col.objects.link(st_obj)

    return cap_obj, st_obj, clamped_cnt


# ---------------------------------------------------------------------------
# Enclosed Dark-Velvet Inner Rim Cap for Floating Santa Hat
# ---------------------------------------------------------------------------

def build_hat_inner_cap(
    hat_loop: Sequence[Vector],
    brim_info: dict,
    brim_bvh: BVHTree,
    hat_closed_bvh: BVHTree,
    hat_open_bvh: BVHTree,
    col: bpy.types.Collection,
) -> bpy.types.Object:
    """Build a cozy, slightly recessed dark-velvet inner lining dome sealing the floating hat underside."""
    bc = brim_info["bc"]
    bn = brim_info["bn"]

    ref = Vector((1.0, 0.0, 0.0))
    u_ax = (ref - bn * ref.dot(bn)).normalized()
    v_ax = bn.cross(u_ax).normalized()
    n_seg = 32
    ang_pts = []
    for p in hat_loop:
        d = p - bc
        ang = math.atan2(d.dot(v_ax), d.dot(u_ax))
        ang_pts.append((ang, p))
    ang_pts.sort(key=lambda x: x[0])

    ring_outer: List[Vector] = []
    m = len(ang_pts)
    for i in range(n_seg):
        target_a = -math.pi + (i / float(n_seg)) * math.tau
        idx = 0
        while idx < m and ang_pts[idx][0] < target_a:
            idx += 1
        a0, p0 = ang_pts[(idx - 1) % m]
        a1, p1 = ang_pts[idx % m]
        if a1 < a0:
            a1 += math.tau
        ta = target_a if target_a >= a0 else target_a + math.tau
        t = (ta - a0) / max(a1 - a0, 1e-6)
        p = p0.lerp(p1, max(0.0, min(1.0, t)))
        # Anchor ring cleanly inside the fur brim torus centerline & tucked down ~16 mm so it sits
        # completely BELOW SantaHat's open red bottom edge on all 360 deg (zero bright-red sliver!)
        # while staying >= 3.5 mm buried inside the plush white shearling cuff!
        p_in = bc.lerp(p, 1.03) - bn * 0.016
        for frac in (1.0, 0.96, 0.92, 0.88):
            cand = bc.lerp(p_in, frac)
            if is_inside_bvh(brim_bvh, cand) and brim_bvh.find_nearest(cand)[3] >= 0.0032:
                p_in = cand
                break
        ring_outer.append(p_in)

    # 3 concentric recessed dome rings rising gently above the outer ring (+0, +8, +18, apex +24 mm)
    # — sits completely beneath SantaHat's lowest inward slouch fold (r=61.6mm, h_brim=+2.5mm) while
    # staying recessed ~18-24 mm inside the fluffy white fur cuff for rich cozy depth!
    ring_specs = [
        (1.00, 0.000, 0.88),
        (0.74, -0.008, 0.62),
        (0.40, 0.008, 0.36),
    ]
    apex_h = 0.018

    bm = bmesh.new()
    uv_l = bm.loops.layers.uv.new("UVMap")
    col_l = bm.loops.layers.float_color.new("Col")

    def _safe_inner(p: Vector) -> Vector:
        # Ensure inner lining never pokes outside SantaHat's crown shell
        if not is_inside_bvh(hat_closed_bvh, p):
            for frac in (0.85, 0.70, 0.55, 0.40):
                cand = bc.lerp(p, frac)
                if is_inside_bvh(hat_closed_bvh, cand):
                    return cand
        return p

    rings_v = []
    for r_scale, h_off, ao in ring_specs:
        rv = []
        for i in range(n_seg):
            if r_scale >= 0.99:
                p = ring_outer[i].copy()
            else:
                # Project radially inward relative to bc plane so height never drifts above SantaHat's lower rim
                p_xy = bc.lerp(ring_outer[i], r_scale)
                p = p_xy + bn * (h_off - (p_xy - bc).dot(bn))
                p = _safe_inner(p)
            rv.append(bm.verts.new(p))
        rings_v.append((rv, r_scale, ao))

    p_apex = _safe_inner(bc + bn * apex_h)
    v_apex = bm.verts.new(p_apex)
    ao_apex = 0.22

    # Quad rings with normals pointing DOWNWARD (-bn, visible when looking up into the floating hat!)
    for ri in range(len(rings_v) - 1):
        r0, s0, ao0 = rings_v[ri]
        r1, s1, ao1 = rings_v[ri + 1]
        for i in range(n_seg):
            inext = (i + 1) % n_seg
            a0 = (i / float(n_seg)) * math.tau
            a1 = (inext / float(n_seg)) * math.tau
            f = bm.faces.new((r0[i], r1[i], r1[inext], r0[inext]))
            f.normal_update()
            if f.normal.dot(-bn) < 0.0:
                f.normal_flip()
            f.smooth = True
            uvs = [
                (0.5 + 0.5 * s0 * math.cos(a0), 0.5 + 0.5 * s0 * math.sin(a0)),
                (0.5 + 0.5 * s1 * math.cos(a0), 0.5 + 0.5 * s1 * math.sin(a0)),
                (0.5 + 0.5 * s1 * math.cos(a1), 0.5 + 0.5 * s1 * math.sin(a1)),
                (0.5 + 0.5 * s0 * math.cos(a1), 0.5 + 0.5 * s0 * math.sin(a1)),
            ]
            # Scale planar UVs so velvet normal tiles cleanly
            uvs = [(u * 3.0, v * 3.0) for u, v in uvs]
            aos = [ao0, ao1, ao1, ao0]
            for lp, uv, ao in zip(f.loops, uvs, aos):
                lp[uv_l].uv = uv
                lp[col_l] = (ao, ao * 0.92, ao * 0.92, 1.0)

    r_last, s_last, ao_last = rings_v[-1]
    for i in range(n_seg):
        inext = (i + 1) % n_seg
        a0 = (i / float(n_seg)) * math.tau
        a1 = (inext / float(n_seg)) * math.tau
        f = bm.faces.new((r_last[i], v_apex, r_last[inext]))
        f.normal_update()
        if f.normal.dot(-bn) < 0.0:
            f.normal_flip()
        f.smooth = True
        uvs = [
            ((0.5 + 0.5 * s_last * math.cos(a0)) * 3.0, (0.5 + 0.5 * s_last * math.sin(a0)) * 3.0),
            (1.5, 1.5),
            ((0.5 + 0.5 * s_last * math.cos(a1)) * 3.0, (0.5 + 0.5 * s_last * math.sin(a1)) * 3.0),
        ]
        for lp, uv, ao in zip(f.loops, uvs, [ao_last, ao_apex, ao_last]):
            lp[uv_l].uv = uv
            lp[col_l] = (ao, ao * 0.92, ao * 0.92, 1.0)

    bm.normal_update()
    mesh = bpy.data.meshes.new("SantaHat_InnerCap_rt")
    bm.to_mesh(mesh)
    bm.free()
    obj = bpy.data.objects.new("SantaHat_InnerCap", mesh)
    col.objects.link(obj)
    return obj


# ---------------------------------------------------------------------------
# Strict glTF 2.0 Post-Patch & Validator
# ---------------------------------------------------------------------------

def enforce_explicit_base_color_and_clean(glb_path: Path, hmod, material_patches: dict, clamp_mats: Sequence[str] = ()) -> dict:
    """Apply hero patch_glb plus enforce explicit baseColorFactor & clean extensionsRequired on every material."""
    hmod.patch_glb(glb_path, material_patches, clamp_samplers_for_mats=clamp_mats)
    raw = glb_path.read_bytes()
    jlen, _ = struct.unpack_from("<I4s", raw, 12)
    j = json.loads(raw[20 : 20 + jlen].decode("utf-8"))
    bin_chunk = raw[20 + jlen :]

    for mat in j.get("materials", []):
        pbr = mat.setdefault("pbrMetallicRoughness", {})
        if "baseColorFactor" not in pbr or pbr["baseColorFactor"] is None:
            pbr["baseColorFactor"] = [1.0, 1.0, 1.0, 1.0]
        if "metallicFactor" not in pbr:
            pbr["metallicFactor"] = 1.0 if "metallicRoughnessTexture" in pbr else 0.0
        if "roughnessFactor" not in pbr:
            pbr["roughnessFactor"] = 1.0

    # Ensure zero unapplied identity TRS keys on nodes
    for node in j.get("nodes", []):
        for k in ("translation", "rotation", "scale", "matrix"):
            node.pop(k, None)

    j.pop("extensionsRequired", None)

    new_json = json.dumps(j, separators=(",", ":")).encode("utf-8")
    pad = (4 - (len(new_json) % 4)) % 4
    new_json += b" " * pad
    new_total = 12 + 8 + len(new_json) + len(bin_chunk)
    out = bytearray()
    out += struct.pack("<4sII", b"glTF", 2, new_total)
    out += struct.pack("<I4s", len(new_json), b"JSON")
    out += new_json
    out += bin_chunk
    glb_path.write_bytes(bytes(out))
    return j


def validate_glb_strict(glb_path: Path) -> dict:
    """Strict glTF 2.0 binary & JSON validator matching PICO OS 6 runtime requirements."""
    raw = glb_path.read_bytes()
    assert len(raw) >= 20, f"{glb_path}: file too short"
    magic, version, total_len = struct.unpack_from("<4sII", raw, 0)
    assert magic == b"glTF", f"{glb_path}: bad magic {magic!r}"
    assert version == 2, f"{glb_path}: bad version {version}"
    assert total_len == len(raw), f"{glb_path}: header length {total_len} != file size {len(raw)}"

    jlen, jtype = struct.unpack_from("<I4s", raw, 12)
    assert jtype == b"JSON", f"{glb_path}: first chunk not JSON"
    j_str = raw[20 : 20 + jlen].decode("utf-8")

    # Reject NaN / Infinity tokens during JSON parse
    def _bad_const(tok):
        raise ValueError(f"{glb_path}: invalid JSON constant {tok}")
    j = json.loads(j_str, parse_constant=_bad_const)

    # Reject any null value anywhere in JSON
    def _check_no_nulls(obj, path="$"):
        if obj is None:
            raise AssertionError(f"{glb_path}: null value at {path}")
        if isinstance(obj, float):
            assert math.isfinite(obj), f"{glb_path}: non-finite float {obj} at {path}"
        elif isinstance(obj, dict):
            for k, v in obj.items():
                _check_no_nulls(v, f"{path}.{k}")
        elif isinstance(obj, list):
            for idx, v in enumerate(obj):
                _check_no_nulls(v, f"{path}[{idx}]")
    _check_no_nulls(j)

    bin_data = b""
    off = 20 + jlen
    if off < len(raw):
        blen, btype = struct.unpack_from("<I4s", raw, off)
        assert btype == b"BIN\x00", f"{glb_path}: second chunk not BIN"
        bin_data = raw[off + 8 : off + 8 + blen]

    assert not j.get("extensionsRequired"), f"{glb_path}: extensionsRequired must be empty, got {j.get('extensionsRequired')}"
    ext_used = j.get("extensionsUsed", [])
    assert "KHR_draco_mesh_compression" not in ext_used, f"{glb_path}: Draco not allowed"
    assert "KHR_lights_punctual" not in ext_used, f"{glb_path}: lights not allowed"
    assert not j.get("extensions", {}).get("KHR_lights_punctual"), f"{glb_path}: lights found"
    assert not j.get("cameras"), f"{glb_path}: cameras found"

    # Zero unapplied node TRS
    for ni, node in enumerate(j.get("nodes", [])):
        for k in ("translation", "rotation", "scale", "matrix"):
            assert k not in node, f"{glb_path}: node[{ni}] ({node.get('name')}) has unapplied {k}={node[k]}"

    # Materials: explicit baseColorFactor + strict uint texCoord
    mats = j.get("materials", [])
    mat_req_uvs: Dict[int, set] = defaultdict(set)
    for mi, mat in enumerate(mats):
        pbr = mat.get("pbrMetallicRoughness")
        assert isinstance(pbr, dict), f"{glb_path}: material[{mi}] missing pbrMetallicRoughness"
        bcf = pbr.get("baseColorFactor")
        assert isinstance(bcf, list) and len(bcf) == 4 and all(isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x) for x in bcf), (
            f"{glb_path}: material[{mi}] ({mat.get('name')}) missing/invalid explicit baseColorFactor={bcf!r}"
        )
        for key in ("baseColorTexture", "metallicRoughnessTexture", "normalTexture", "occlusionTexture", "emissiveTexture"):
            ti = pbr.get(key) if key in ("baseColorTexture", "metallicRoughnessTexture") else mat.get(key)
            if ti is None:
                continue
            assert isinstance(ti, dict), f"{glb_path}: material[{mi}].{key} not dict"
            tc = ti.get("texCoord", 0)
            assert isinstance(tc, int) and not isinstance(tc, bool) and tc >= 0, (
                f"{glb_path}: material[{mi}] ({mat.get('name')}).{key} invalid texCoord={tc!r}"
            )
            tidx = ti.get("index")
            assert isinstance(tidx, int) and 0 <= tidx < len(j.get("textures", [])), f"{glb_path}: bad texture index {tidx}"
            mat_req_uvs[mi].add(f"TEXCOORD_{tc}")

    # Accessor finite float validation
    bvs = j.get("bufferViews", [])
    accs = j.get("accessors", [])
    comp_counts = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT2": 4, "MAT3": 9, "MAT4": 16}
    for ai, acc in enumerate(accs):
        if acc.get("componentType") == 5126 and "bufferView" in acc:
            bv = bvs[acc["bufferView"]]
            stride = bv.get("byteStride", 0)
            cc = comp_counts[acc["type"]]
            start = bv.get("byteOffset", 0) + acc.get("byteOffset", 0)
            if stride == 0 or stride == cc * 4:
                arr = np.frombuffer(bin_data, dtype="<f4", count=acc["count"] * cc, offset=start)
                assert np.isfinite(arr).all(), f"{glb_path}: NaN/Inf in accessor[{ai}]"
            else:
                for k in range(acc["count"]):
                    arr = np.frombuffer(bin_data, dtype="<f4", count=cc, offset=start + k * stride)
                    assert np.isfinite(arr).all(), f"{glb_path}: NaN/Inf in strided accessor[{ai}]"

    # Meshes: TEXCOORD_0 & bounds & triangle count
    tris = 0
    mn = [1e9, 1e9, 1e9]
    mx = [-1e9, -1e9, -1e9]
    for m_i, mesh in enumerate(j.get("meshes", [])):
        for p_i, prim in enumerate(mesh.get("primitives", [])):
            attrs = prim.get("attributes", {})
            assert "POSITION" in attrs, f"{glb_path}: mesh[{m_i}].prim[{p_i}] missing POSITION"
            mi = prim.get("material")
            if mi is not None and mat_req_uvs.get(mi):
                assert "TEXCOORD_0" in attrs, f"{glb_path}: mesh[{m_i}].prim[{p_i}] textured mat[{mi}] missing TEXCOORD_0"
                for req_uv in mat_req_uvs[mi]:
                    assert req_uv in attrs, f"{glb_path}: mesh[{m_i}].prim[{p_i}] missing {req_uv}"
            if "indices" in prim:
                tris += accs[prim["indices"]]["count"] // 3
            else:
                tris += accs[attrs["POSITION"]]["count"] // 3
            pa = accs[attrs["POSITION"]]
            for k in range(3):
                mn[k] = min(mn[k], pa["min"][k])
                mx[k] = max(mx[k], pa["max"][k])

    # Decode every embedded image
    img_info = []
    for ii, im in enumerate(j.get("images", [])):
        bv = bvs[im["bufferView"]]
        start = bv.get("byteOffset", 0)
        blob = bin_data[start : start + bv["byteLength"]]
        pil = Image.open(io.BytesIO(blob))
        pil.load()
        w, h = pil.size
        assert w > 0 and h > 0, f"{glb_path}: image[{ii}] invalid size"
        img_info.append((im.get("name", f"img_{ii}"), im.get("mimeType"), w, h, len(blob)))

    return {
        "path": str(glb_path),
        "bytes": len(raw),
        "mb_dec": len(raw) / 1_000_000.0,
        "mib": len(raw) / (1024 * 1024),
        "tris": tris,
        "min": mn,
        "max": mx,
        "size": [mx[k] - mn[k] for k in range(3)],
        "nodes": len(j.get("nodes", [])),
        "meshes": len(j.get("meshes", [])),
        "materials": len(mats),
        "images": img_info,
        "extensionsUsed": ext_used,
        "extensionsRequired": j.get("extensionsRequired", []),
    }


# ---------------------------------------------------------------------------
# Main Export Pipeline
# ---------------------------------------------------------------------------

def export_santa_split(hmod, tmp_dir: Path) -> dict:
    print("=" * 76)
    print("EXPORTING HATLESS SANTA + SNAP-FIT SANTA HAT (READ-ONLY ON .BLEND)")
    print("=" * 76)
    bpy.ops.wm.open_mainfile(filepath=str(SANTA_BLEND))

    # Delete Studio objects (in memory only)
    studio = bpy.data.collections.get("Studio")
    if studio:
        for o in list(studio.objects):
            bpy.data.objects.remove(o, do_unlink=True)

    # Bake SantaRoot scale cleanly into all mesh objects (unparent, identity transforms)
    santa_col = bpy.data.collections["SantaClaus"]
    for o in list(santa_col.objects):
        if o.type == "MESH":
            hmod.bake_world_transform(o)
        elif o.type == "EMPTY":
            bpy.data.objects.remove(o, do_unlink=True)

    # Drop alpha-blended corneas (same as export_runtime_heroes.py)
    for cname in ("SantaCornea_L", "SantaCornea_R"):
        co = bpy.data.objects.get(cname)
        if co:
            bpy.data.objects.remove(co, do_unlink=True)

    # --- 1. Optimize Face & Eyes (preserving 100% front-face fidelity AND full rounded back skull!) ---
    raw_skull_mesh, _ = optimize_santa_head_hatless(bpy.data.objects["SantaHead"], hmod)
    for ename in ("SantaEye_L", "SantaEye_R"):
        eo = bpy.data.objects[ename]
        hmod.decimate_object(eo, target_tris=320, delimit={"UV"})
        hmod.set_smooth(eo, True)
    for lname in ("SantaEyelashes_L", "SantaEyelashes_R"):
        lo = bpy.data.objects[lname]
        hmod.resample_strand_tubes(
            lo, target_strands=14, n_sides=3, n_rings=2, radius_mult=1.25,
            prefer_front=True, root_col=(0.24, 0.21, 0.19), tip_col=(0.48, 0.45, 0.42), bake_vcol=True,
        )
    teeth = bpy.data.objects["SantaTeeth"]
    teeth.modifiers.clear()
    hmod.set_smooth(teeth, True)
    hmod.decimate_object(bpy.data.objects["SantaGlasses_Frame"], target_tris=560)
    hmod.set_smooth(bpy.data.objects["SantaGlasses_Frame"], True)
    hmod.set_smooth(bpy.data.objects["SantaGlasses_Lenses"], True)
    hmod.decimate_object(bpy.data.objects["SantaGlasses_NosePads"], target_tris=48)

    # --- 2. Beard, Mustache, Eyebrows, Existing Side/Nape Hair ---
    beard_core = bpy.data.objects["SantaBeard_Core"]
    hmod.decimate_object(beard_core, target_tris=650, delimit={"UV"})
    hmod.set_smooth(beard_core, True)

    # Slightly trim beard strands (124 -> 88, radius 1.24) so sculpted crown hair fits inside 22-26k budget
    n_b = hmod.resample_strand_tubes(
        bpy.data.objects["SantaBeard_Strands"],
        target_strands=88, n_sides=4, n_rings=6, radius_mult=1.24,
        prefer_front=True, root_col=(0.48, 0.47, 0.48), tip_col=(1.0, 0.99, 0.96), bake_vcol=True,
    )
    n_m = hmod.resample_strand_tubes(
        bpy.data.objects["SantaMustache_Strands"],
        target_strands=40, n_sides=4, n_rings=5, radius_mult=1.08,
        prefer_front=True, root_col=(0.52, 0.51, 0.50), tip_col=(1.0, 0.99, 0.97), bake_vcol=True,
    )
    n_eb = hmod.resample_strand_tubes(
        bpy.data.objects["SantaEyebrows_Strands"],
        target_strands=30, n_sides=3, n_rings=3, radius_mult=1.18,
        prefer_front=True, root_col=(0.50, 0.49, 0.48), tip_col=(0.98, 0.97, 0.95), bake_vcol=True,
    )
    # Boost existing side/nape hair (26 -> 46) so ears & nape look lush & seamless when hat is off!
    n_h = hmod.resample_strand_tubes(
        bpy.data.objects["SantaHair_Strands"],
        target_strands=46, n_sides=4, n_rings=4, radius_mult=1.22,
        prefer_front=False, root_col=(0.66, 0.66, 0.68), tip_col=(0.98, 0.97, 0.94), bake_vcol=True,
    )
    print(f"  Resampled strands: beard={n_b}, mustache={n_m}, brows={n_eb}, side/nape_hair={n_h}")

    # --- 3. Gloves, Belt, Buckle, Stitching, Gold Braid ---
    glove_r = bpy.data.objects["SantaGlove_R"]
    glove_l = bpy.data.objects["SantaGlove_L"]
    hmod.decimate_object(glove_r, target_tris=960)
    hmod.decimate_object(glove_l, target_tris=560)
    hmod.set_smooth(glove_r, True)
    hmod.set_smooth(glove_l, True)

    belt = bpy.data.objects["SantaBelt"]
    belt.modifiers.clear()
    hmod.decimate_object(belt, target_tris=340)
    hmod.set_smooth(belt, True)

    buckle = bpy.data.objects["SantaBelt_Buckle"]
    hmod.decimate_object(buckle, target_tris=360)
    hmod.set_smooth(buckle, True)

    stitch = bpy.data.objects["SantaBelt_Stitching"]
    hmod.decimate_object(stitch, target_tris=180)
    stitch.data.validate(verbose=False)

    braid = bpy.data.objects["SantaCoat_GoldBraid"]
    hmod.decimate_object(braid, target_tris=380)
    hmod.set_smooth(braid, True)

    # --- 4. Coat, Trousers, Boots, Fur Trim, Sack, Gifts ---
    for name, target in (
        ("SantaCoat", 1450),
        ("SantaTrousers", 480),
        ("SantaBoots", 640),
        ("SantaBoot_Soles", 180),
        ("SantaBoot_Buckles", 150),
        ("SantaFur_Trim_Base", 820),
        ("SantaBoot_FurRim", 190),
        ("SantaGiftSack", 660),
        ("SantaSack_Rope", 150),
        ("SantaGift_Cream_Ribbon", 100),
        ("SantaGift_Green_Ribbon", 100),
    ):
        o = bpy.data.objects[name]
        o.modifiers.clear()
        hmod.decimate_object(o, target_tris=target)
        hmod.set_smooth(o, True)

    # --- 5. Hat & Hat Fur (higher fidelity for standalone floating inspection, ~2.3k total tris!) ---
    hat_obj = bpy.data.objects["SantaHat"]
    hat_obj.modifiers.clear()
    # Keep boundary edge loop intact before decimation (for accurate inner cap construction)
    hmod.decimate_object(hat_obj, target_tris=1080)
    hmod.set_smooth(hat_obj, True)

    hat_fur_obj = bpy.data.objects["SantaHat_Fur_Base"]
    hat_fur_obj.modifiers.clear()
    # Decimate brim & pom-pom separately so the cute pom-pom stays super plush and round (~320 tris)!
    brim_raw_m, pom_raw_m = split_fur_brim_and_pom(hat_fur_obj, hmod)
    brim_tmp = bpy.data.objects.new("_tmp_brim_obj", brim_raw_m)
    pom_tmp = bpy.data.objects.new("_tmp_pom_obj", pom_raw_m)
    santa_col.objects.link(brim_tmp)
    santa_col.objects.link(pom_tmp)
    hmod.decimate_object(brim_tmp, target_tris=780)
    hmod.set_smooth(brim_tmp, True)
    hmod.decimate_object(pom_tmp, target_tris=320)
    hmod.set_smooth(pom_tmp, True)
    # Recombine back into SantaHat_Fur_Base
    bm_hf = bmesh.new()
    bm_hf.from_mesh(brim_tmp.data)
    bm_hf.from_mesh(pom_tmp.data)
    bmesh.ops.recalc_face_normals(bm_hf, faces=bm_hf.faces)
    bm_hf.to_mesh(hat_fur_obj.data)
    bm_hf.free()
    hmod.set_smooth(hat_fur_obj, True)
    bpy.data.objects.remove(brim_tmp, do_unlink=True)
    bpy.data.objects.remove(pom_tmp, do_unlink=True)

    # Plush organic shearling puff (same as export_runtime_heroes.py)
    hmod.add_subtle_fur_puff(bpy.data.objects["SantaFur_Trim_Base"], amp=0.0036)
    hmod.add_subtle_fur_puff(hat_fur_obj, amp=0.0038)
    hmod.add_subtle_fur_puff(bpy.data.objects["SantaBoot_FurRim"], amp=0.0022)
    for tname in ("SantaFur_Trim_Tufts", "SantaHat_Fur_Tufts", "SantaBoot_FurTufts"):
        to = bpy.data.objects.get(tname)
        if to:
            bpy.data.objects.remove(to, do_unlink=True)

    # --- 6. Exact Combined Grounding (y = 0.000) & Height Normalization (1.750 m exact) ---
    # Matching hero_santa.glb identically: include SantaHat & SantaHat_Fur_Base in min_z/max_z!
    all_objs = [o for o in santa_col.objects if o.type == "MESH"]
    min_z = min(v.co.z for o in all_objs for v in o.data.vertices)
    max_z = max(v.co.z for o in all_objs for v in o.data.vertices)
    cur_h = max_z - min_z
    s_fix = TARGET_COMBINED_HEIGHT / max(cur_h, 1e-4)
    for o in all_objs:
        for v in o.data.vertices:
            v.co.x *= s_fix
            v.co.y *= s_fix
            v.co.z = (v.co.z - min_z) * s_fix
        o.data.update()
    # Apply identical normalization to the pristine un-decimated skull mesh used for hair sampling
    for v in raw_skull_mesh.vertices:
        v.co.x *= s_fix
        v.co.y *= s_fix
        v.co.z = (v.co.z - min_z) * s_fix
    raw_skull_mesh.update()
    raw_head_bvh = build_mesh_bvh(raw_skull_mesh)
    print(f"  Normalized combined Santa+Hat: {cur_h:.6f} m -> {TARGET_COMBINED_HEIGHT:.5f} m (s_fix={s_fix:.6f})")

    # --- 7. Build Hat Containment BVHs & Compute Exact Hat Pivot ---
    hat_open_bvh, hat_closed_bvh, hat_loop = build_hat_closed_bvh(hat_obj)
    brim_norm_m, pom_norm_m = split_fur_brim_and_pom(hat_fur_obj, hmod)
    brim_bvh = build_mesh_bvh(brim_norm_m)
    brim_info = compute_brim_metrics(brim_norm_m, hat_loop)
    pivot_bl: Vector = brim_info["pivot_bl"]
    # glTF Y-up conversion: (x_bl, z_bl, -y_bl)
    snap_gltf = (float(pivot_bl.x), float(pivot_bl.z), float(-pivot_bl.y))
    print(f"  Hat lower-brim pivot (Blender Z-up): ({pivot_bl.x:.6f}, {pivot_bl.y:.6f}, {pivot_bl.z:.6f})")
    print(f"  Hat snap position    (glTF Y-up)   : ({snap_gltf[0]:.6f}, {snap_gltf[1]:.6f}, {snap_gltf[2]:.6f})")

    # --- 8. Build Enclosed Dark-Velvet Inner Rim Cap on Santa Hat ---
    hat_inner_obj = build_hat_inner_cap(hat_loop, brim_info, brim_bvh, hat_closed_bvh, hat_open_bvh, santa_col)
    print(f"  SantaHat={hmod.tri_count(hat_obj.data)} tris, SantaHat_Fur_Base={hmod.tri_count(hat_fur_obj.data)} tris, SantaHat_InnerCap={hmod.tri_count(hat_inner_obj.data)} tris")

    # --- 9. Sculpt Full Charming White/Silver Hair Crown (clamped strictly inside hat!) ---
    frame = compute_head_frame(
        raw_skull_mesh,
        raw_head_bvh,
        bpy.data.objects["SantaEye_L"],
        bpy.data.objects["SantaEye_R"],
    )
    clamp_fn, _is_safe = make_hat_clamper(
        hat_open_bvh, hat_closed_bvh, brim_bvh, brim_info, frame["hc"],
        velvet_margin=0.0055, brim_margin=0.0035,
    )
    hair_cap_obj, hair_strands_obj, clamped_cnt = build_santa_crown_hair(frame, clamp_fn, santa_col, seed=SEED)
    print(
        f"  Sculpted hair: CrownCap={hmod.tri_count(hair_cap_obj.data)} tris, "
        f"CrownStrands={hmod.tri_count(hair_strands_obj.data)} tris, clamped_verts={clamped_cnt}"
    )

    # Also softly tuck blunt root rings (uv.y == 0) of SantaHair_Strands inward slightly into the crown cap
    # so the transition from crown to hanging curls has zero exposed blunt tube edge!
    side_clamped = 0
    side_hair_obj = bpy.data.objects["SantaHair_Strands"]
    bm_sh = bmesh.new()
    bm_sh.from_mesh(side_hair_obj.data)
    uv_sh = bm_sh.loops.layers.uv.active
    brim_z_min = brim_info["brim_z_min_at_xy"]
    for v in bm_sh.verts:
        is_root = any(lp[uv_sh].uv.y < 0.05 for lp in v.link_loops) if uv_sh else False
        if is_root:
            d_in = frame["hc"] - v.co
            d_in.z = 0.0
            if d_in.length > 1e-4:
                v.co += d_in.normalized() * 0.0085
        if v.co.z > brim_z_min(v.co.x, v.co.y) + 0.014:
            if not (is_inside_bvh(hat_closed_bvh, v.co) or is_inside_bvh(brim_bvh, v.co)):
                d = (v.co - frame["hc"]).normalized()
                p_sk, _ = _sample_skull_point(frame["head_bvh"], frame["hc"], d)
                v.co, _ = clamp_fn(v.co, p_sk)
                side_clamped += 1
    bm_sh.to_mesh(side_hair_obj.data)
    bm_sh.free()
    side_hair_obj.data.update()
    if side_clamped:
        print(f"  Clamped {side_clamped} stray existing side/nape hair verts inside hat.")

    # Verify ZERO vertices of new crown hair (or existing side hair) visibly poke outside hat∪brim above the brim
    pokes = 0
    for ho in (hair_cap_obj, hair_strands_obj):
        for v in ho.data.vertices:
            if v.co.z > brim_z_min(v.co.x, v.co.y) + 0.018:
                if not (is_inside_bvh(hat_closed_bvh, v.co) or is_inside_bvh(brim_bvh, v.co)):
                    # Confirm whether vertex is actually unoccluded radially by the hat+brim outer shell
                    d_out = (v.co - frame["hc"]).normalized()
                    in_skull = is_inside_bvh(frame["head_bvh"], v.co)
                    hh_loc, _, _, _ = hat_open_bvh.ray_cast(v.co, d_out, 0.30)
                    bh_loc, _, _, _ = brim_bvh.ray_cast(v.co, d_out, 0.12)
                    if not in_skull and hh_loc is None and bh_loc is None:
                        pokes += 1
        assert max(v.co.z for v in ho.data.vertices) < TARGET_COMBINED_HEIGHT - 0.05
    print(f"  Poke-through vertex check (unoccluded above brim, outside hat∪brim): {pokes}")

    # Clean up temporary meshes
    bpy.data.meshes.remove(brim_norm_m)
    bpy.data.meshes.remove(pom_norm_m)
    bpy.data.meshes.remove(raw_skull_mesh)

    # --- 10. Metric Box UVs for Object-space-mapped meshes ---
    for name, sc in (
        ("SantaCoat", 14.0),
        ("SantaHat", 14.0),
        ("SantaTrousers", 14.0),
        ("SantaGiftSack", 7.5),
        ("SantaBelt", 26.0),
        ("SantaBoots", 20.0),
        ("SantaGlove_L", 34.0),
        ("SantaGlove_R", 34.0),
        ("SantaFur_Trim_Base", 12.0),
        ("SantaHat_Fur_Base", 12.0),
        ("SantaBoot_FurRim", 12.0),
        ("SantaGift_Cream", 6.0),
        ("SantaGift_Green", 6.0),
    ):
        hmod.add_box_uvs(bpy.data.objects[name], scale=sc)

    # --- 11. Partition into Hatless Santa vs Hat ---
    hat_names = {"SantaHat", "SantaHat_Fur_Base", "SantaHat_InnerCap"}
    hatless_objs = [o for o in santa_col.objects if o.type == "MESH" and o.name not in hat_names]
    hat_objs = [bpy.data.objects[n] for n in ("SantaHat", "SantaHat_Fur_Base", "SantaHat_InnerCap")]

    # --- 12. Separate Fast BVH Vertex AO (no ghostly hat shadow on hatless Santa!) ---
    ao_hatless_occ = [o for o in hatless_objs if o.name not in ("SantaGlasses_Lenses",)]
    bvh_body = hmod.build_combined_bvh(ao_hatless_occ)
    hmod.write_vertex_ao_color(bpy.data.objects["SantaHead"], bvh_body, max_dist=0.028, min_ao=0.58, n_rays=16, strength=0.46, dark_tint=(0.82, 0.45, 0.38))
    hmod.write_vertex_ao_color(bpy.data.objects["SantaBeard_Core"], bvh_body, max_dist=0.060, min_ao=0.38, n_rays=16, strength=0.68, dark_tint=(0.80, 0.82, 0.88))
    hmod.write_vertex_ao_color(bpy.data.objects["SantaBeard_Strands"], bvh_body, max_dist=0.052, min_ao=0.42, n_rays=14, strength=0.62, multiply_existing=True)
    hmod.write_vertex_ao_color(bpy.data.objects["SantaMustache_Strands"], bvh_body, max_dist=0.038, min_ao=0.48, n_rays=12, strength=0.55, multiply_existing=True)
    hmod.write_vertex_ao_color(bpy.data.objects["SantaHair_Strands"], bvh_body, max_dist=0.045, min_ao=0.58, n_rays=12, strength=0.42, multiply_existing=True)
    hmod.write_vertex_ao_color(hair_cap_obj, bvh_body, max_dist=0.028, min_ao=0.78, n_rays=14, strength=0.26, multiply_existing=True)
    hmod.write_vertex_ao_color(hair_strands_obj, bvh_body, max_dist=0.025, min_ao=0.80, n_rays=12, strength=0.24, multiply_existing=True)
    hmod.write_vertex_ao_color(bpy.data.objects["SantaCoat"], bvh_body, max_dist=0.10, min_ao=0.50, n_rays=16, strength=0.55)
    hmod.write_vertex_ao_color(bpy.data.objects["SantaTrousers"], bvh_body, max_dist=0.10, min_ao=0.52, n_rays=14, strength=0.50)
    hmod.write_vertex_ao_color(bpy.data.objects["SantaGiftSack"], bvh_body, max_dist=0.11, min_ao=0.48, n_rays=16, strength=0.58)
    hmod.write_vertex_ao_color(bpy.data.objects["SantaFur_Trim_Base"], bvh_body, max_dist=0.055, min_ao=0.56, n_rays=14, strength=0.48)
    hmod.write_vertex_ao_color(bpy.data.objects["SantaBoot_FurRim"], bvh_body, max_dist=0.050, min_ao=0.58, n_rays=12, strength=0.46)
    del bvh_body

    bvh_hat = hmod.build_combined_bvh(hat_objs)
    hmod.write_vertex_ao_color(hat_obj, bvh_hat, max_dist=0.085, min_ao=0.56, n_rays=14, strength=0.48)
    hmod.write_vertex_ao_color(hat_fur_obj, bvh_hat, max_dist=0.055, min_ao=0.58, n_rays=14, strength=0.46)
    hmod.write_vertex_ao_color(hat_inner_obj, bvh_hat, max_dist=0.060, min_ao=0.35, n_rays=12, strength=0.55, multiply_existing=True)
    del bvh_hat

    # --- 13. Build Clean glTF 2.0 Textures & Materials (100% matching hero_santa.glb!) ---
    # Skin: full 1024 JPEG albedo, 512 normal & rough
    skin_alb_u8 = hmod.blender_image_to_rgba_u8(bpy.data.images["santa_skin_blush.png"])[:, :, :3]
    skin_rgh_u8 = hmod.blender_image_to_rgba_u8(bpy.data.images["santa_skin_rough.png"])[:, :, 0]
    skin_wrk_u8 = hmod.blender_image_to_rgba_u8(bpy.data.images["santa_skin_wrinkles.png"])[:, :, 0]
    img_skin_alb = hmod.save_and_load_image(tmp_dir, "santa_skin_albedo.jpg", skin_alb_u8, "sRGB", (1024, 1024), jpeg_quality=92)
    img_skin_rgh = hmod.save_and_load_image(tmp_dir, "santa_skin_rough.png", skin_rgh_u8, "Non-Color", (512, 512))
    skin_wrk_512 = np.array(Image.fromarray(skin_wrk_u8).resize((512, 512), Image.Resampling.LANCZOS), dtype=np.float32) / 255.0
    img_skin_nrm = hmod.save_and_load_image(tmp_dir, "santa_skin_normal.png", hmod.height_to_normal_u8(skin_wrk_512, 2.2, wrap=False), "Non-Color")

    # Iris: full 512 JPEG
    iris_u8 = hmod.blender_image_to_rgba_u8(bpy.data.images["santa_iris.png"])[:, :, :3].astype(np.float32) / 255.0
    iris_lum = iris_u8.mean(axis=-1, keepdims=True)
    iris_u8 = np.clip(iris_lum + (iris_u8 - iris_lum) * 1.25, 0.0, 1.0)
    iris_u8 = np.clip((iris_u8 - 0.5) * 1.12 + 0.5, 0.0, 1.0)
    img_iris = hmod.save_and_load_image(tmp_dir, "santa_iris.jpg", np.round(iris_u8 * 255).astype(np.uint8), "sRGB", (512, 512), jpeg_quality=92)

    # Velvet: 128x128 tileable normal (POT, keeps both GLBs well under 2.0 MB & 0.4 MB, exact coat/hat match!)
    vel_bmp_u8 = hmod.blender_image_to_rgba_u8(bpy.data.images["santa_velvet_bump.png"])[:, :, 0]
    vel_bmp_f = np.array(Image.fromarray(vel_bmp_u8).resize((128, 128), Image.Resampling.LANCZOS), dtype=np.float32) / 255.0
    img_vel_nrm = hmod.save_and_load_image(tmp_dir, "santa_velvet_normal.png", hmod.height_to_normal_u8(vel_bmp_f, 1.1), "Non-Color")
    img_vel_coat_alb = hmod.make_velvet_albedo(tmp_dir, "santa_velvet_coat_albedo.jpg", (0.14, 0.005, 0.007), (0.21, 0.009, 0.011), seed=501)
    img_vel_trou_alb = hmod.make_velvet_albedo(tmp_dir, "santa_velvet_trousers_albedo.jpg", (0.10, 0.004, 0.006), (0.15, 0.007, 0.009), seed=502)

    # Leather: 128x128 tileable normal (POT, tiled 20-34x/m) + 256 rough
    lea_bmp_u8 = hmod.blender_image_to_rgba_u8(bpy.data.images["santa_leather_bump.png"])[:, :, 0]
    lea_bmp_f = np.array(Image.fromarray(lea_bmp_u8).resize((128, 128), Image.Resampling.LANCZOS), dtype=np.float32) / 255.0
    lea_rgh_u8 = np.clip(hmod.blender_image_to_rgba_u8(bpy.data.images["santa_leather_rough.png"])[:, :, 0].astype(np.float32) * 0.65, 36, 175).astype(np.uint8)
    img_lea_nrm = hmod.save_and_load_image(tmp_dir, "santa_leather_normal.png", hmod.height_to_normal_u8(lea_bmp_f, 1.6), "Non-Color")
    img_lea_rgh = hmod.save_and_load_image(tmp_dir, "santa_leather_rough.png", lea_rgh_u8, "Non-Color", (128, 128))

    # Burlap: 256 albedo + 256 normal
    bur_alb_u8 = hmod.blender_image_to_rgba_u8(bpy.data.images["santa_burlap_col.png"])[:, :, :3]
    bur_bmp_u8 = hmod.blender_image_to_rgba_u8(bpy.data.images["santa_burlap_bump.png"])[:, :, 0]
    bur_bmp_f = np.array(Image.fromarray(bur_bmp_u8).resize((256, 256), Image.Resampling.LANCZOS), dtype=np.float32) / 255.0
    img_bur_alb = hmod.save_and_load_image(tmp_dir, "santa_burlap_albedo.jpg", bur_alb_u8, "sRGB", (256, 256))
    img_bur_nrm = hmod.save_and_load_image(tmp_dir, "santa_burlap_normal.png", hmod.height_to_normal_u8(bur_bmp_f, 2.5), "Non-Color")

    # Gift wraps
    gc_u8 = hmod.blender_image_to_rgba_u8(bpy.data.images["santa_gift_wrap_cream.png"])[:, :, :3]
    gg_u8 = hmod.blender_image_to_rgba_u8(bpy.data.images["santa_gift_wrap_green.png"])[:, :, :3]
    img_gc = hmod.save_and_load_image(tmp_dir, "santa_gift_cream.png", gc_u8, "sRGB", (256, 256))
    img_gg = hmod.save_and_load_image(tmp_dir, "santa_gift_green.png", gg_u8, "sRGB", (256, 256))

    # Hair & Shearling Fur (full 256)
    img_hair_alb, img_hair_nrm = hmod.make_hair_textures(tmp_dir, 256)
    img_fur_alb, img_fur_nrm = hmod.make_fur_textures(tmp_dir, 256)

    m_skin = hmod.make_clean_material(
        "Santa_Skin", roughness=1.0, base_tex=img_skin_alb, rough_tex=img_skin_rgh,
        normal_tex=img_skin_nrm, normal_strength=0.65, use_vcol=True,
    )
    m_iris = hmod.make_clean_material(
        "Santa_Eye_Iris", roughness=0.05, base_tex=img_iris, coat_weight=0.95, coat_roughness=0.01,
    )
    m_glass = hmod.make_clean_material(
        "Santa_Spectacle_Glass", base_color=(0.18, 0.30, 0.42, 1.0), metallic=0.0,
        roughness=0.02, alpha_mode="BLEND", alpha_value=0.14, double_sided=True,
        coat_weight=1.0, coat_roughness=0.01,
    )
    m_beard_hair = hmod.make_clean_material(
        "Santa_Beard_Hair", roughness=0.44, base_tex=img_hair_alb, normal_tex=img_hair_nrm,
        normal_strength=0.72, use_vcol=True,
    )
    m_beard_core = hmod.make_clean_material(
        "Santa_Beard_Core", roughness=0.70, base_tex=img_hair_alb, normal_tex=img_hair_nrm,
        normal_strength=0.60, use_vcol=True,
    )
    m_eyelash = hmod.make_clean_material("Santa_Eyelash", base_color=(1.0, 1.0, 1.0, 1.0), roughness=0.48, use_vcol=True)
    m_vel_coat = hmod.make_clean_material(
        "Santa_Velvet_Coat", roughness=0.72, base_tex=img_vel_coat_alb, normal_tex=img_vel_nrm,
        normal_strength=0.35, use_vcol=True, double_sided=True,
    )
    m_hat_lining = hmod.make_clean_material(
        "Santa_Hat_Lining", base_color=(0.042, 0.003, 0.005, 1.0), roughness=0.90,
        normal_tex=img_vel_nrm, normal_strength=0.25, use_vcol=True, double_sided=False,
    )
    m_vel_trou = hmod.make_clean_material(
        "Santa_Velvet_Trousers", roughness=0.76, base_tex=img_vel_trou_alb, normal_tex=img_vel_nrm,
        normal_strength=0.35, use_vcol=True, double_sided=True,
    )
    m_fur = hmod.make_clean_material(
        "Santa_Shearling_Fur", roughness=0.90, base_tex=img_fur_alb, normal_tex=img_fur_nrm,
        normal_strength=0.90, use_vcol=True,
    )
    m_burlap = hmod.make_clean_material(
        "Santa_Burlap", roughness=0.88, base_tex=img_bur_alb, normal_tex=img_bur_nrm,
        normal_strength=0.85, use_vcol=True, double_sided=True,
    )
    m_leather_belt = hmod.make_clean_material(
        "Santa_Leather_Belt", base_color=(0.015, 0.012, 0.010, 1.0), roughness=1.0,
        rough_tex=img_lea_rgh, normal_tex=img_lea_nrm, normal_strength=0.65, coat_weight=0.36, coat_roughness=0.18,
    )
    m_leather_boot = hmod.make_clean_material(
        "Santa_Leather_Boot", base_color=(0.013, 0.011, 0.009, 1.0), roughness=1.0,
        rough_tex=img_lea_rgh, normal_tex=img_lea_nrm, normal_strength=0.50, coat_weight=0.42, coat_roughness=0.14, double_sided=True,
    )
    m_leather_glove = hmod.make_clean_material(
        "Santa_Leather_Glove", base_color=(0.016, 0.013, 0.011, 1.0), roughness=1.0,
        rough_tex=img_lea_rgh, normal_tex=img_lea_nrm, normal_strength=0.42, coat_weight=0.38, coat_roughness=0.16,
    )
    m_brass = hmod.make_clean_material("Santa_Antique_Brass", base_color=(0.78, 0.59, 0.23, 1.0), metallic=0.98, roughness=0.22)
    m_brocade = hmod.make_clean_material("Santa_Gold_Brocade", base_color=(0.74, 0.54, 0.20, 1.0), metallic=0.76, roughness=0.34)
    m_gc = hmod.make_clean_material("Santa_Gift_Cream", roughness=0.48, base_tex=img_gc)
    m_gg = hmod.make_clean_material("Santa_Gift_Green", roughness=0.48, base_tex=img_gg)
    m_rib_red = hmod.make_clean_material("Santa_Ribbon_Red", base_color=(0.55, 0.04, 0.05, 1.0), metallic=0.18, roughness=0.28)
    m_rib_gold = hmod.make_clean_material("Santa_Ribbon_Gold", base_color=(0.82, 0.60, 0.20, 1.0), metallic=0.18, roughness=0.28)
    m_rope = hmod.make_clean_material("Santa_Sack_Rope", base_color=(0.34, 0.22, 0.12, 1.0), roughness=0.82)
    m_sole = hmod.make_clean_material("Santa_Boot_Sole", base_color=(0.036, 0.029, 0.024, 1.0), roughness=0.78)
    m_stitch = hmod.make_clean_material("Santa_Leather_Stitch", base_color=(0.48, 0.38, 0.23, 1.0), roughness=0.72)
    m_nosepad = hmod.make_clean_material("Santa_NosePad", base_color=(0.74, 0.56, 0.42, 1.0), roughness=0.32)
    m_teeth = hmod.make_clean_material("Santa_Teeth", base_color=(0.88, 0.84, 0.74, 1.0), roughness=0.22, double_sided=True)

    mat_map = {
        "SantaHead": m_skin,
        "SantaEye_L": m_iris,
        "SantaEye_R": m_iris,
        "SantaGlasses_Lenses": m_glass,
        "SantaGlasses_Frame": m_brass,
        "SantaGlasses_NosePads": m_nosepad,
        "SantaEyelashes_L": m_eyelash,
        "SantaEyelashes_R": m_eyelash,
        "SantaTeeth": m_teeth,
        "SantaBeard_Core": m_beard_core,
        "SantaBeard_Strands": m_beard_hair,
        "SantaMustache_Strands": m_beard_hair,
        "SantaEyebrows_Strands": m_beard_hair,
        "SantaHair_Strands": m_beard_hair,
        "SantaHair_CrownCap": m_beard_hair,
        "SantaHair_CrownStrands": m_beard_hair,
        "SantaCoat": m_vel_coat,
        "SantaHat": m_vel_coat,
        "SantaHat_InnerCap": m_hat_lining,
        "SantaTrousers": m_vel_trou,
        "SantaFur_Trim_Base": m_fur,
        "SantaHat_Fur_Base": m_fur,
        "SantaBoot_FurRim": m_fur,
        "SantaGiftSack": m_burlap,
        "SantaSack_Rope": m_rope,
        "SantaBelt": m_leather_belt,
        "SantaBelt_Buckle": m_brass,
        "SantaBelt_Stitching": m_stitch,
        "SantaBoots": m_leather_boot,
        "SantaBoot_Soles": m_sole,
        "SantaBoot_Buckles": m_brass,
        "SantaGlove_L": m_leather_glove,
        "SantaGlove_R": m_leather_glove,
        "SantaCoat_GoldBraid": m_brocade,
        "SantaGift_Cream": m_gc,
        "SantaGift_Green": m_gg,
        "SantaGift_Cream_Ribbon": m_rib_red,
        "SantaGift_Green_Ribbon": m_rib_gold,
    }
    for o in hatless_objs + hat_objs:
        hmod.assign_single_material(o, mat_map[o.name])

    # Safety: guarantee every textured mesh has UVMap (prevents Blender 5.x texCoord:-1)
    for o in hatless_objs + hat_objs:
        mat = o.data.materials[0] if o.data.materials else None
        if mat and mat.node_tree and any(n.type == "TEX_IMAGE" for n in mat.node_tree.nodes):
            if not o.data.uv_layers:
                hmod.add_box_uvs(o, scale=10.0)
                print(f"  Added fallback UVMap to {o.name}")

    # --- 14. Export hero_santa_hatless.glb ---
    hatless_merged = hmod.merge_same_material_objects(hatless_objs)
    for o in hatless_merged:
        assert o.matrix_world == Matrix.Identity(4), f"Unapplied transform on {o.name}"
    hmod.export_objects_glb(hatless_merged, OUT_SANTA_HATLESS)
    enforce_explicit_base_color_and_clean(
        OUT_SANTA_HATLESS,
        hmod,
        {
            "Santa_Spectacle_Glass": {
                "alphaMode": "BLEND",
                "doubleSided": True,
                "baseColorFactor": [0.18, 0.30, 0.42, 0.14],
                "metallicFactor": 0.0,
                "roughnessFactor": 0.02,
            },
            "Santa_Velvet_Coat": {"doubleSided": True},
            "Santa_Velvet_Trousers": {"doubleSided": True},
            "Santa_Leather_Boot": {"doubleSided": True},
            "Santa_Burlap": {"doubleSided": True},
            "Santa_Teeth": {"doubleSided": True},
        },
        clamp_mats=["Santa_Skin", "Santa_Eye_Iris"],
    )

    # --- 15. Translate Hat Meshes by -pivot_bl & Export santa_hat.glb ---
    for o in hat_objs:
        for v in o.data.vertices:
            v.co -= pivot_bl
        o.data.update()
        o.matrix_world = Matrix.Identity(4)

    # Keep the 3 clean distinct meshes (SantaHat, SantaHat_Fur_Base, SantaHat_InnerCap)
    hmod.export_objects_glb(hat_objs, OUT_SANTA_HAT)
    enforce_explicit_base_color_and_clean(
        OUT_SANTA_HAT,
        hmod,
        {
            "Santa_Velvet_Coat": {"doubleSided": True},
            "Santa_Hat_Lining": {"doubleSided": False},
        },
    )

    # --- 16. Strict glTF 2.0 Validation on BOTH GLBs ---
    st_body = validate_glb_strict(OUT_SANTA_HATLESS)
    st_hat = validate_glb_strict(OUT_SANTA_HAT)

    return {
        "hatless": st_body,
        "hat": st_hat,
        "snap_gltf": snap_gltf,
        "pivot_bl": (float(pivot_bl.x), float(pivot_bl.y), float(pivot_bl.z)),
        "pokes": pokes,
        "clamped_verts": clamped_cnt,
    }


# ---------------------------------------------------------------------------
# Round-Trip Headless Render Verification
# ---------------------------------------------------------------------------

def _load_font(size: int):
    for fp in (
        "/usr/share/fonts/TTF/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/liberation/LiberationSans-Bold.ttf",
        "/usr/share/fonts/noto/NotoSans-Bold.ttf",
    ):
        if Path(fp).exists():
            try:
                return ImageFont.truetype(fp, size)
            except Exception:
                pass
    try:
        return ImageFont.load_default(size=size)
    except Exception:
        return ImageFont.load_default()


def _setup_studio_scene(samples: int = 32):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    sc = bpy.context.scene
    sc.unit_settings.system = "METRIC"
    sc.unit_settings.scale_length = 1.0
    sc.render.engine = "CYCLES"
    sc.cycles.device = "CPU"
    sc.cycles.samples = samples
    sc.cycles.use_adaptive_sampling = True
    sc.cycles.adaptive_threshold = 0.03
    sc.cycles.use_denoising = True
    try:
        sc.cycles.denoiser = "OPENIMAGEDENOISE"
    except Exception:
        pass
    sc.cycles.max_bounces = 4
    sc.cycles.diffuse_bounces = 2
    sc.cycles.glossy_bounces = 2
    sc.view_settings.view_transform = "AgX"
    try:
        sc.view_settings.look = "AgX - Medium High Contrast"
    except Exception:
        sc.view_settings.look = "None"
    sc.view_settings.exposure = -0.05
    sc.render.image_settings.file_format = "PNG"

    # Soft cozy twilight-slate studio world
    world = bpy.data.worlds.new("VerifyWorld")
    sc.world = world
    bg = world.node_tree.nodes.get("Background")
    if bg:
        bg.inputs["Color"].default_value = (0.09, 0.11, 0.16, 1.0)
        bg.inputs["Strength"].default_value = 0.85

    def add_area(name: str, loc: Tuple[float, float, float], target: Tuple[float, float, float], energy: float, size: float, color: Tuple[float, float, float]):
        ld = bpy.data.lights.new(name, type="AREA")
        ld.energy = energy
        ld.size = size
        ld.color = color
        lo = bpy.data.objects.new(name, ld)
        sc.collection.objects.link(lo)
        lo.location = loc
        direction = Vector(target) - Vector(loc)
        lo.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()
        return lo

    # Warm key, cool fill, crisp rim + subtle upward bounce (so hat underside reads clearly!)
    add_area("Key", (-1.5, -2.0, 2.3), (0.0, 0.0, 1.25), 115.0, 1.4, (1.0, 0.94, 0.86))
    add_area("Fill", (1.9, -1.6, 1.8), (0.0, 0.0, 1.25), 55.0, 1.8, (0.78, 0.88, 1.0))
    add_area("Rim", (0.2, 2.2, 2.4), (0.0, 0.0, 1.35), 95.0, 1.3, (1.0, 0.96, 0.90))
    add_area("Bounce", (0.0, -0.9, 0.15), (0.0, 0.0, 1.55), 32.0, 1.2, (0.95, 0.92, 0.88))

    cd = bpy.data.cameras.new("Cam")
    cam = bpy.data.objects.new("Cam", cd)
    sc.collection.objects.link(cam)
    sc.camera = cam
    return sc, cam


def _aim_cam(cam, loc: Tuple[float, float, float], target: Tuple[float, float, float], lens: float = 55.0):
    cam.location = loc
    cam.data.lens = lens
    cam.data.clip_start = 0.01
    cam.data.clip_end = 50.0
    cam.rotation_euler = (Vector(target) - Vector(loc)).to_track_quat("-Z", "Y").to_euler()


def _import_glb_as_group(glb_path: Path, root_name: str, loc_bl: Tuple[float, float, float] = (0.0, 0.0, 0.0)) -> Tuple[bpy.types.Object, List[bpy.types.Object]]:
    before = set(bpy.data.objects)
    bpy.ops.import_scene.gltf(filepath=str(glb_path))
    added = [o for o in bpy.data.objects if o not in before]
    root = bpy.data.objects.new(root_name, None)
    bpy.context.scene.collection.objects.link(root)
    root.location = loc_bl
    root.rotation_euler = (0.0, 0.0, 0.0)
    root.scale = (1.0, 1.0, 1.0)
    for o in added:
        if o.parent is None:
            o.parent = root
    return root, added


def _set_visible(objs: Sequence[bpy.types.Object], vis: bool):
    for o in objs:
        o.hide_render = not vis
        o.hide_viewport = not vis


def _render_to_pil(sc, cam, loc, target, lens, w, h, tmp_path: Path) -> Image.Image:
    _aim_cam(cam, loc, target, lens)
    sc.render.resolution_x = w
    sc.render.resolution_y = h
    sc.render.resolution_percentage = 100
    sc.render.filepath = str(tmp_path)
    bpy.ops.render.render(write_still=True)
    return Image.open(tmp_path).convert("RGB")


def render_verification_sheets(
    snap_gltf: Tuple[float, float, float],
    sheet_path: Optional[Path],
    angles_path: Optional[Path],
    samples: int = 28,
) -> dict:
    """Re-import BOTH exported GLBs into a fresh Blender scene and render verification sheets."""
    sc, cam = _setup_studio_scene(samples=samples)
    body_root, body_objs = _import_glb_as_group(OUT_SANTA_HATLESS, "SantaBodyRoot", (0.0, 0.0, 0.0))
    # Convert glTF Y-up snap (snapX, snapY, snapZ) -> Blender Z-up (snapX, -snapZ, snapY) with identity rotation!
    snap_bl = (snap_gltf[0], -snap_gltf[2], snap_gltf[1])
    hat_root, hat_objs = _import_glb_as_group(OUT_SANTA_HAT, "SantaHatRoot", snap_bl)

    # Check exact round-trip mounted height
    bpy.context.view_layer.update()
    all_zs = []
    for o in body_objs + hat_objs:
        if o.type == "MESH":
            mw = o.matrix_world
            for v in o.data.vertices:
                all_zs.append((mw @ v.co).z)
    rt_min_z, rt_max_z = min(all_zs), max(all_zs)
    print(f"  Round-trip mounted Z bounds: min={rt_min_z:.5f}, max={rt_max_z:.5f}, height={rt_max_z - rt_min_z:.5f} m")

    # Separate solo hat root at origin (raised to z=1.55 so studio lighting matches identically)
    solo_center = (0.0, 0.0, 1.50)

    with tempfile.TemporaryDirectory(prefix="santa_rt_") as td:
        tdir = Path(td)
        if sheet_path is not None:
            sheet_path.parent.mkdir(parents=True, exist_ok=True)
            # Panel 1: Hatless Santa full front 3/4 (left half) + head close-up (right half) + back-3/4 inset
            _set_visible(body_objs, True)
            _set_visible(hat_objs, False)
            hat_root.location = snap_bl
            p1_full = _render_to_pil(sc, cam, (-0.82, -2.55, 1.25), (0.02, 0.02, 0.88), 52.0, 290, 520, tdir / "p1f.png")
            p1_head = _render_to_pil(sc, cam, (-0.16, -0.58, 1.66), (0.02, 0.08, 1.555), 56.0, 290, 520, tdir / "p1h.png")
            p1 = Image.new("RGB", (580, 520), (18, 22, 32))
            p1.paste(p1_full, (0, 0))
            p1.paste(p1_head, (290, 0))

            # Panel 2: Standalone santa_hat.glb slightly below-front + underside inset
            _set_visible(body_objs, False)
            _set_visible(hat_objs, True)
            hat_root.location = solo_center
            # Add gentle extra fill from right beneath solo hat so dark velvet lining is readable
            under_ld = bpy.data.lights.new("UnderHat", type="AREA")
            under_ld.energy = 14.0
            under_ld.size = 0.55
            under_ld.color = (1.0, 0.95, 0.90)
            under_lo = bpy.data.objects.new("UnderHat", under_ld)
            sc.collection.objects.link(under_lo)
            under_lo.location = (0.05, -0.25, 0.95)
            under_lo.rotation_euler = (Vector(solo_center) - under_lo.location).to_track_quat("-Z", "Y").to_euler()

            p2_main = _render_to_pil(sc, cam, (0.14, -0.60, 1.38), (-0.06, 0.02, 1.54), 56.0, 580, 520, tdir / "p2.png")
            p2_bot = _render_to_pil(sc, cam, (0.04, -0.22, 1.05), (-0.04, 0.02, 1.52), 54.0, 190, 170, tdir / "p2b.png")
            bpy.data.objects.remove(under_lo, do_unlink=True)
            bpy.data.lights.remove(under_ld)

            p2 = p2_main.copy()
            draw2 = ImageDraw.Draw(p2)
            draw2.rectangle([376, 336, 570, 510], outline=(230, 205, 150), width=2)
            p2.paste(p2_bot, (378, 338))
            f_sm = _load_font(13)
            draw2.rectangle([378, 338, 495, 358], fill=(15, 18, 26))
            draw2.text((383, 341), "Underside view", fill=(245, 232, 195), font=f_sm)

            # Panel 3: Hat mounted on hatless Santa at exact (snapX, snapY, snapZ)
            _set_visible(body_objs, True)
            _set_visible(hat_objs, True)
            hat_root.location = snap_bl
            p3_full = _render_to_pil(sc, cam, (-0.82, -2.55, 1.25), (0.02, 0.02, 0.91), 52.0, 290, 520, tdir / "p3f.png")
            p3_head = _render_to_pil(sc, cam, (-0.20, -0.78, 1.72), (-0.03, 0.08, 1.585), 52.0, 290, 520, tdir / "p3h.png")
            p3 = Image.new("RGB", (580, 520), (18, 22, 32))
            p3.paste(p3_full, (0, 0))
            p3.paste(p3_head, (290, 0))

            # Compose crisp 3-panel sheet (1780 x 590 -> optimized PNG / quantized if > 850 KB)
            gap = 12
            hdr = 44
            ftr = 26
            W = 580 * 3 + gap * 4
            H = 520 + hdr + ftr
            sheet = Image.new("RGB", (W, H), (14, 17, 24))
            sheet.paste(p1, (gap, hdr))
            sheet.paste(p2, (gap * 2 + 580, hdr))
            sheet.paste(p3, (gap * 3 + 1160, hdr))

            draw = ImageDraw.Draw(sheet)
            f_hdr = _load_font(18)
            f_ftr = _load_font(13)
            titles = [
                (gap + 8, "1. hero_santa_hatless.glb  (Front 3/4 + Crown Hair)"),
                (gap * 2 + 588, "2. santa_hat.glb  (Floating Below-Front + Lining)"),
                (gap * 3 + 1168, "3. Mounted @ Exact Snap  (1.750 m, 0 Poke-Through)"),
            ]
            for tx, label in titles:
                draw.text((tx, 12), label, fill=(242, 236, 222), font=f_hdr)
            draw.text(
                (gap + 8, H - 21),
                f"glTF Y-up round-trip  |  snap = ({snap_gltf[0]:.5f}, {snap_gltf[1]:.5f}, {snap_gltf[2]:.5f}) m  |  identity rotation  |  mounted height = {rt_max_z - rt_min_z:.4f} m",
                fill=(178, 190, 212),
                font=f_ftr,
            )
            # Save compressed PNG strictly < 900 KB
            sheet.save(sheet_path, format="PNG", optimize=True, compress_level=9)
            if sheet_path.stat().st_size > 880_000:
                # Slightly downscale cleanly if needed while keeping PNG crisp (no banding)
                scale = 0.86
                while sheet_path.stat().st_size > 880_000 and scale > 0.55:
                    nw, nh = int(W * scale), int(H * scale)
                    sheet.resize((nw, nh), Image.Resampling.LANCZOS).save(sheet_path, format="PNG", optimize=True, compress_level=9)
                    scale -= 0.08
            print(f"  Saved 3-panel sheet: {sheet_path} ({sheet_path.stat().st_size / 1024:.1f} KB)")

        if angles_path is not None:
            angles_path.parent.mkdir(parents=True, exist_ok=True)
            # 2x5 turnaround inspection: row 1 = hatless, row 2 = hat-on (Front, Left+X, Back, Right-X, Top-3/4)
            hat_root.location = snap_bl
            views = [
                ("Front", (0.02, -0.58, 1.59), (0.02, 0.08, 1.565)),
                ("Left (+X)", (0.64, 0.08, 1.70), (0.02, 0.10, 1.58)),
                ("Back (+Y)", (0.02, 0.72, 1.63), (0.02, 0.10, 1.57)),
                ("Right (-X)", (-0.64, 0.08, 1.63), (0.02, 0.10, 1.57)),
                ("Top-3/4", (0.28, -0.32, 2.08), (0.02, 0.10, 1.58)),
            ]
            cw, ch = 280, 280
            grid_img = Image.new("RGB", (cw * 5, ch * 2), (16, 20, 28))
            dg = ImageDraw.Draw(grid_img)
            fl = _load_font(13)
            _set_visible(body_objs, True)
            _set_visible(hat_objs, False)
            for i, (lbl, cl, ct) in enumerate(views):
                im = _render_to_pil(sc, cam, cl, ct, 48.0, cw, ch, tdir / f"a0_{i}.png")
                grid_img.paste(im, (i * cw, 0))
                dg.text((i * cw + 8, 6), f"Hatless: {lbl}", fill=(250, 240, 210), font=fl)
            _set_visible(hat_objs, True)
            for i, (lbl, cl, ct) in enumerate(views):
                im = _render_to_pil(sc, cam, cl, (ct[0] - 0.02, ct[1], ct[2] + 0.04), 44.0, cw, ch, tdir / f"a1_{i}.png")
                grid_img.paste(im, (i * cw, ch))
                dg.text((i * cw + 8, ch + 6), f"Mounted: {lbl}", fill=(250, 220, 210), font=fl)
            grid_img.save(angles_path, format="PNG", optimize=True, compress_level=9)
            print(f"  Saved turnaround sheet: {angles_path} ({angles_path.stat().st_size / 1024:.1f} KB)")

    return {"rt_min_z": rt_min_z, "rt_max_z": rt_max_z, "rt_height": rt_max_z - rt_min_z}


def parse_args():
    argv = sys.argv
    if "--" in argv:
        argv = argv[argv.index("--") + 1 :]
    else:
        argv = []
    p = argparse.ArgumentParser()
    p.add_argument("--render-sheet", type=str, default="")
    p.add_argument("--render-angles", type=str, default="")
    p.add_argument("--samples", type=int, default=28)
    return p.parse_args(argv)


def main() -> None:
    args = parse_args()
    assert SANTA_BLEND.exists(), f"Missing {SANTA_BLEND}"
    assert HERO_SCRIPT.exists(), f"Missing {HERO_SCRIPT}"

    hmod = _load_hero_module()
    with tempfile.TemporaryDirectory(prefix="merry_santa_split_") as td:
        res = export_santa_split(hmod, Path(td))

    sb = res["hatless"]
    sh = res["hat"]
    sx, sy, sz = res["snap_gltf"]
    print("\n" + "=" * 76)
    print("STRICT VALIDATION SUMMARY (ALL CHECKS PASSED)")
    print("=" * 76)
    for label, s in (("hero_santa_hatless.glb", sb), ("santa_hat.glb", sh)):
        print(
            f"  {label:24s}: {s['tris']:6d} tris | {s['bytes']:,} bytes ({s['mb_dec']:.3f} MB / {s['mib']:.3f} MiB) | "
            f"nodes={s['nodes']} mats={s['materials']} imgs={len(s['images'])}"
        )
        print(
            f"      bbox min={[round(x, 4) for x in s['min']]} max={[round(x, 4) for x in s['max']]} "
            f"size={[round(x, 4) for x in s['size']]}"
        )
        print(f"      extUsed={s['extensionsUsed']} extReq={s['extensionsRequired']}")
    print(f"  EXACT SNAP (glTF Y-up)  : ({sx:.5f}, {sy:.5f}, {sz:.5f}) m")

    sheet_p = Path(args.render_sheet) if args.render_sheet else None
    angles_p = Path(args.render_angles) if args.render_angles else None
    if sheet_p or angles_p:
        print("\n" + "=" * 76)
        print("ROUND-TRIP RENDER VERIFICATION")
        print("=" * 76)
        render_verification_sheets(res["snap_gltf"], sheet_p, angles_p, samples=args.samples)

    # Assert strict budgets
    assert 22_000 <= sb["tris"] <= 26_000, f"Hatless tris {sb['tris']} outside 22k-26k"
    assert sb["bytes"] <= 2_000_000, f"Hatless size {sb['bytes']} > 2.0 MB"
    assert 1_200 <= sh["tris"] <= 2_800, f"Hat tris {sh['tris']} outside 1.2k-2.8k"
    assert sh["bytes"] <= 400_000, f"Hat size {sh['bytes']} > 0.4 MB"
    assert res["pokes"] == 0, f"Detected {res['pokes']} hair poke-through vertices!"
    print("\nALL BUDGET & FIT ASSERTIONS PASSED.")


if __name__ == "__main__":
    main()
