"""Procedural builder for the luxury Mysterious Gift Box (base + separate lift-off lid + 8-loop bow).

Design:
- Deep royal-burgundy luxury linen-textured rigid gift box (`0.300 x 0.300 x 0.190 m` base)
  with champagne-gold satin cross ribbons, brushed champagne-gold inner rim collar,
  plush champagne-ivory velvet interior cradle pillow (so the dark PICO Space Pro pops!),
  and subtle warm-gold glowing magic-seam trim (`emissive = 1.9` under AgX).
- Matching lift-off rigid lid (`0.314 x 0.314 m`, rigid body `z = 0.165..0.225 m` in Blender /
  `y = 0.165..0.225 m` in glTF Y-up when both base & lid are mounted at `(0, 0, 0)`) topped
  with a sculpted 8-loop champagne-gold satin bow + pleated knot + swallowtail ribbon tails.
- All PBR textures are synthesized procedurally via NumPy and packed directly into
  `assets/blender/mystery_gift.blend` (`pack_all()`).

Usage:
    blender --background --python assets/blender/build_mystery_gift.py -- \
        --render-dir /path/to/renders --samples 40
"""

import argparse
import math
import sys
import tempfile
from pathlib import Path

import bmesh
import bpy
import numpy as np
from mathutils import Euler, Matrix, Vector

REPO_ROOT = Path(__file__).resolve().parents[2]
BLEND_OUT = REPO_ROOT / "assets" / "blender" / "mystery_gift.blend"
BASE_GLB_OUT = REPO_ROOT / "app" / "src" / "main" / "assets" / "models" / "mystery_gift_base.glb"
LID_GLB_OUT = REPO_ROOT / "app" / "src" / "main" / "assets" / "models" / "mystery_gift_lid.glb"
HEADSET_GLB = REPO_ROOT / "app" / "src" / "main" / "assets" / "models" / "pico_space_pro.glb"


# ---------------------------------------------------------------------------
# NumPy texture synthesis (packed straight into .blend, zero stray repo files)
# ---------------------------------------------------------------------------
def np_smoothstep(e0: float, e1: float, x: np.ndarray) -> np.ndarray:
    t = np.clip((x - e0) / (e1 - e0), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def height_to_normal(h: np.ndarray, strength: float = 2.0) -> np.ndarray:
    dx = (np.roll(h, -1, axis=1) - np.roll(h, 1, axis=1)) * 0.5 * strength
    dy = (np.roll(h, -1, axis=0) - np.roll(h, 1, axis=0)) * 0.5 * strength
    nx, ny, nz = -dx, -dy, np.ones_like(h)
    inv = 1.0 / np.sqrt(nx * nx + ny * ny + nz * nz + 1e-8)
    out = np.empty((h.shape[0], h.shape[1], 4), dtype=np.float32)
    out[..., 0] = nx * inv * 0.5 + 0.5
    out[..., 1] = ny * inv * 0.5 + 0.5
    out[..., 2] = nz * inv * 0.5 + 0.5
    out[..., 3] = 1.0
    return out


def pack_rgba_image(name: str, rgba: np.ndarray, colorspace: str = "sRGB") -> bpy.types.Image:
    h, w, _ = rgba.shape
    img = bpy.data.images.new(name=name, width=w, height=h, alpha=False, float_buffer=False)
    img.colorspace_settings.name = colorspace
    img.pixels.foreach_set(np.clip(rgba, 0.0, 1.0).astype(np.float32).ravel())
    img.pack()
    return img


def make_gray_rgba(g: np.ndarray) -> np.ndarray:
    out = np.empty((g.shape[0], g.shape[1], 4), dtype=np.float32)
    out[..., 0] = g
    out[..., 1] = g
    out[..., 2] = g
    out[..., 3] = 1.0
    return out


def generate_textures() -> dict[str, bpy.types.Image]:
    tex: dict[str, bpy.types.Image] = {}
    rng = np.random.default_rng(1225)
    n = 256
    yy, xx = np.mgrid[0:n, 0:n].astype(np.float32) / n

    # 1. Luxury linen crosshatch rigid-box paper grain
    w1 = 0.5 + 0.5 * np.sin(2.0 * np.pi * xx * 64.0)
    w2 = 0.5 + 0.5 * np.sin(2.0 * np.pi * yy * 64.0)
    checker = ((np.floor(xx * 64.0) + np.floor(yy * 64.0)) % 2).astype(np.float32)
    linen = w1 * checker + w2 * (1.0 - checker)
    noise = rng.normal(0.0, 0.04, (n, n)).astype(np.float32)
    h_p = np.clip(0.25 + 0.55 * linen + noise, 0.0, 1.0)
    pa = np.empty((n, n, 4), dtype=np.float32)
    # Deep royal burgundy linen paper (sRGB #3C0611 -> #5E0C1D, lush jewel tone under AgX!)
    pa[..., 0] = 0.24 + 0.14 * h_p
    pa[..., 1] = 0.022 + 0.024 * h_p
    pa[..., 2] = 0.050 + 0.042 * h_p
    pa[..., 3] = 1.0
    tex["paper_albedo"] = pack_rgba_image("gift_paper_albedo", pa, "sRGB")
    tex["paper_normal"] = pack_rgba_image("gift_paper_normal", height_to_normal(h_p, 1.6), "Non-Color")
    tex["paper_rough"] = pack_rgba_image("gift_paper_rough", make_gray_rgba(np.clip(0.68 - 0.14 * h_p, 0.48, 0.78)), "Non-Color")

    # 2. Champagne-gold satin ribbon (U across ribbon width [0..1], V along length)
    edge_d = np.minimum(xx, 1.0 - xx)
    selvedge = 1.0 - np_smoothstep(0.030, 0.068, edge_d)
    pin_line = np.exp(-((edge_d - 0.088) / 0.014) ** 2)
    twill = 0.5 + 0.5 * np.sin(2.0 * np.pi * (xx * 32.0 + yy * 96.0))
    warp = 0.5 + 0.5 * np.sin(2.0 * np.pi * xx * 112.0)
    h_s = np.clip(0.45 + 0.18 * twill + 0.12 * warp + 0.32 * selvedge + 0.16 * pin_line, 0.0, 1.0)
    sa = np.empty((n, n, 4), dtype=np.float32)
    # Rich metallic champagne gold (sRGB #C8A252 -> #EAD086 on woven selvedge border)
    lift = 0.16 * selvedge + 0.10 * pin_line + 0.06 * warp
    sa[..., 0] = np.clip(0.76 + lift, 0.0, 0.94)
    sa[..., 1] = np.clip(0.60 + lift * 0.85, 0.0, 0.84)
    sa[..., 2] = np.clip(0.28 + lift * 0.55, 0.0, 0.54)
    sa[..., 3] = 1.0
    tex["satin_albedo"] = pack_rgba_image("gift_satin_albedo", sa, "sRGB")
    tex["satin_normal"] = pack_rgba_image("gift_satin_normal", height_to_normal(h_s, 1.4), "Non-Color")
    tex["satin_rough"] = pack_rgba_image(
        "gift_satin_rough",
        make_gray_rgba(np.clip(0.27 - 0.10 * selvedge - 0.05 * twill + 0.03 * noise, 0.14, 0.38)),
        "Non-Color",
    )

    # 3. Soft plush velvet micro-nap normal
    vn = rng.normal(0.5, 0.18, (n, n)).astype(np.float32)
    vn = (vn + np.roll(vn, 1, 0) + np.roll(vn, -1, 0) + np.roll(vn, 1, 1) + np.roll(vn, -1, 1)) / 5.0
    tex["velvet_normal"] = pack_rgba_image("gift_velvet_normal", height_to_normal(vn, 1.6), "Non-Color")

    return tex


# ---------------------------------------------------------------------------
# Materials (AgX + glTF 2.0 compatible)
# ---------------------------------------------------------------------------
def make_mat(
    name: str,
    base_color=(0.5, 0.5, 0.5, 1.0),
    metallic: float = 0.0,
    roughness: float = 0.5,
    coat_weight: float = 0.0,
    coat_roughness: float = 0.1,
    emission_color=None,
    emission_strength: float = 0.0,
    albedo_img=None,
    rough_img=None,
    normal_img=None,
    normal_strength: float = 1.0,
    uv_scale=(1.0, 1.0),
) -> bpy.types.Material:
    mat = bpy.data.materials.new(name=name)
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Base Color"].default_value = base_color
    bsdf.inputs["Metallic"].default_value = metallic
    bsdf.inputs["Roughness"].default_value = roughness
    if "Coat Weight" in bsdf.inputs:
        bsdf.inputs["Coat Weight"].default_value = coat_weight
        bsdf.inputs["Coat Roughness"].default_value = coat_roughness
    if emission_color is not None and emission_strength > 0.0:
        bsdf.inputs["Emission Color"].default_value = emission_color
        bsdf.inputs["Emission Strength"].default_value = emission_strength
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])

    vec_out = None
    if uv_scale != (1.0, 1.0) and (albedo_img or rough_img or normal_img):
        tc = nt.nodes.new("ShaderNodeTexCoord")
        mp = nt.nodes.new("ShaderNodeMapping")
        mp.inputs["Scale"].default_value = (uv_scale[0], uv_scale[1], 1.0)
        nt.links.new(tc.outputs["UV"], mp.inputs["Vector"])
        vec_out = mp.outputs["Vector"]

    def add_img(img):
        t = nt.nodes.new("ShaderNodeTexImage")
        t.image = img
        if vec_out is not None:
            nt.links.new(vec_out, t.inputs["Vector"])
        return t

    if albedo_img is not None:
        nt.links.new(add_img(albedo_img).outputs["Color"], bsdf.inputs["Base Color"])
    if rough_img is not None:
        nt.links.new(add_img(rough_img).outputs["Color"], bsdf.inputs["Roughness"])
    if normal_img is not None:
        nm = nt.nodes.new("ShaderNodeNormalMap")
        nm.inputs["Strength"].default_value = normal_strength
        nt.links.new(add_img(normal_img).outputs["Color"], nm.inputs["Color"])
        nt.links.new(nm.outputs["Normal"], bsdf.inputs["Normal"])
    return mat


def build_materials(tex: dict[str, bpy.types.Image]) -> dict[str, bpy.types.Material]:
    return {
        "box_burgundy": make_mat(
            "Gift_BoxBurgundy",
            metallic=0.02,
            roughness=0.62,
            coat_weight=0.05,
            coat_roughness=0.45,
            albedo_img=tex["paper_albedo"],
            rough_img=tex["paper_rough"],
            normal_img=tex["paper_normal"],
            normal_strength=0.60,
            uv_scale=(3.5, 3.5),
        ),
        "ribbon_satin": make_mat(
            "Gift_RibbonSatin",
            metallic=0.86,
            roughness=0.22,
            coat_weight=0.25,
            coat_roughness=0.16,
            albedo_img=tex["satin_albedo"],
            rough_img=tex["satin_rough"],
            normal_img=tex["satin_normal"],
            normal_strength=0.65,
            uv_scale=(1.0, 2.5),
        ),
        "gold_brushed": make_mat(
            "Gift_GoldBrushed",
            base_color=(0.74, 0.52, 0.18, 1.0),
            metallic=0.94,
            roughness=0.22,
            normal_img=tex["satin_normal"],
            normal_strength=0.16,
            uv_scale=(4.0, 4.0),
        ),
        # Subtle warm-gold glowing accent trim (AgX-safe 1.9 strength, vivid warm amber-gold!)
        "gold_glow": make_mat(
            "Gift_GoldGlow",
            base_color=(0.95, 0.68, 0.22, 1.0),
            metallic=0.20,
            roughness=0.28,
            emission_color=(1.0, 0.66, 0.18, 1.0),
            emission_strength=1.9,
        ),
        # Plush deep burgundy velvet for inner cavity walls
        "velvet_burgundy": make_mat(
            "Gift_VelvetBurgundy",
            base_color=(0.032, 0.0018, 0.0045, 1.0),
            metallic=0.0,
            roughness=0.92,
            normal_img=tex["velvet_normal"],
            normal_strength=0.55,
            uv_scale=(5.0, 5.0),
        ),
        # Plush warm champagne-ivory velvet cradle cushion (contrasts cleanly with obsidian PICO Space Pro!)
        "velvet_ivory": make_mat(
            "Gift_VelvetIvory",
            base_color=(0.58, 0.48, 0.34, 1.0),
            metallic=0.0,
            roughness=0.84,
            normal_img=tex["velvet_normal"],
            normal_strength=0.50,
            uv_scale=(4.5, 4.5),
        ),
    }


# ---------------------------------------------------------------------------
# Geometry helpers
# ---------------------------------------------------------------------------
def finish_bm(bm: bmesh.types.BMesh, name: str, col: bpy.types.Collection, mats, smooth: bool = True):
    bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=1e-6)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    if smooth:
        for f in bm.faces:
            f.smooth = True
    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()
    obj = bpy.data.objects.new(name, mesh)
    col.objects.link(obj)
    if isinstance(mats, list):
        for m in mats:
            obj.data.materials.append(m)
    else:
        obj.data.materials.append(mats)
    return obj


def rounded_rect_pts(half_w: float, corner_r: float, segs_corner: int = 5) -> list[tuple[float, float]]:
    """CCW list of (x, y) on a centered rounded square."""
    r = min(corner_r, half_w * 0.48)
    s = half_w - r
    pts = []
    corners = [
        (s, s, 0.0),
        (-s, s, math.pi * 0.5),
        (-s, -s, math.pi),
        (s, -s, math.pi * 1.5),
    ]
    for cx, cy, a0 in corners:
        for i in range(segs_corner + 1):
            a = a0 + (math.pi * 0.5) * i / segs_corner
            pts.append((cx + r * math.cos(a), cy + r * math.sin(a)))
    return pts


def add_rounded_box_shell(
    bm: bmesh.types.BMesh,
    uv_layer,
    profile_rings: list[tuple[float, float, float, int]],
    cap_bottom_z: float | None = None,
    cap_bottom_mat: int = 0,
    cap_top_z: float | None = None,
    cap_top_mat: int = 0,
    cap_top_dome: float = 0.0,
    segs_corner: int = 5,
) -> None:
    """Sweep a rounded-square perimeter through (half_w, corner_r, z, mat_idx) rings."""
    rings = []
    arc_z = 0.0
    prev_hz = None
    for hw, cr, z, _ in profile_rings:
        if prev_hz is not None:
            arc_z += math.hypot(hw - prev_hz[0], z - prev_hz[1])
        prev_hz = (hw, z)
        pts = rounded_rect_pts(hw, cr, segs_corner=segs_corner)
        ring = [bm.verts.new((x, y, z)) for x, y in pts]
        rings.append((ring, pts, arc_z))

    m = len(rings[0][0])
    # Compute normalized perimeter u along ring 0
    u_vals = [0.0]
    p0_list = rings[0][1]
    for i in range(1, m + 1):
        a = p0_list[i - 1]
        b = p0_list[i % m]
        u_vals.append(u_vals[-1] + math.hypot(b[0] - a[0], b[1] - a[1]))
    perim = u_vals[-1] + 1e-8
    u_vals = [u / perim * 4.0 for u in u_vals]

    for ri in range(len(rings) - 1):
        r0, _, v0 = rings[ri]
        r1, _, v1 = rings[ri + 1]
        mi = profile_rings[ri + 1][3]
        for i in range(m):
            j = (i + 1) % m
            f = bm.faces.new((r0[i], r0[j], r1[j], r1[i]))
            f.material_index = mi
            for lp, (uu, vv) in zip(f.loops, [
                (u_vals[i], v0 * 3.0), (u_vals[i + 1], v0 * 3.0),
                (u_vals[i + 1], v1 * 3.0), (u_vals[i], v1 * 3.0),
            ]):
                lp[uv_layer].uv = (uu, vv)

    if cap_bottom_z is not None:
        r0, pts0, _ = rings[0]
        vc = bm.verts.new((0.0, 0.0, cap_bottom_z))
        for i in range(m):
            j = (i + 1) % m
            f = bm.faces.new((r0[j], r0[i], vc))
            f.material_index = cap_bottom_mat
            for lp in f.loops:
                lp[uv_layer].uv = (lp.vert.co.x * 3.0 + 0.5, lp.vert.co.y * 3.0 + 0.5)

    if cap_top_z is not None:
        rt, ptst, _ = rings[-1]
        # Intermediate ring for clean gentle top dome without pinch
        hw_t = profile_rings[-1][0]
        cr_t = profile_rings[-1][1]
        mid_pts = rounded_rect_pts(hw_t * 0.52, cr_t * 0.52, segs_corner=segs_corner)
        rm = [bm.verts.new((x, y, cap_top_z + cap_top_dome * 0.72)) for x, y in mid_pts]
        for i in range(m):
            j = (i + 1) % m
            f = bm.faces.new((rt[i], rt[j], rm[j], rm[i]))
            f.material_index = cap_top_mat
            for lp in f.loops:
                lp[uv_layer].uv = (lp.vert.co.x * 3.0 + 0.5, lp.vert.co.y * 3.0 + 0.5)
        vc = bm.verts.new((0.0, 0.0, cap_top_z + cap_top_dome))
        for i in range(m):
            j = (i + 1) % m
            f = bm.faces.new((rm[i], rm[j], vc))
            f.material_index = cap_top_mat
            for lp in f.loops:
                lp[uv_layer].uv = (lp.vert.co.x * 3.0 + 0.5, lp.vert.co.y * 3.0 + 0.5)


def add_ribbon_strip(
    bm: bmesh.types.BMesh,
    uv_layer,
    spine: list[tuple[Vector, Vector, float, float]],
    mat_idx: int = 0,
    closed: bool = False,
) -> None:
    """Sweep a thick pillowed rectangular ribbon (6-vert cross section, double-sided, no backface issues).
    spine entries: (center_pos, outward_normal, width, thickness)."""
    n = len(spine)
    # 6-point cross-section (u_frac in [-0.5..0.5], t_frac in [-0.5..0.5], uv_u)
    prof = [
        (-0.50, 0.00, 0.00),
        (-0.36, 0.48, 0.14),
        (0.00, 0.56, 0.50),
        (0.36, 0.48, 0.86),
        (0.50, 0.00, 1.00),
        (0.36, -0.44, 0.86),
        (0.00, -0.48, 0.50),
        (-0.36, -0.44, 0.14),
    ]
    m = len(prof)
    rings = []
    arc = 0.0
    for i, (pos, nrm, w, th) in enumerate(spine):
        if i > 0:
            arc += (pos - spine[i - 1][0]).length
        p_prev = spine[(i - 1) % n][0] if closed else spine[max(0, i - 1)][0]
        p_next = spine[(i + 1) % n][0] if closed else spine[min(n - 1, i + 1)][0]
        tang = (p_next - p_prev).normalized()
        nn = (nrm - tang * nrm.dot(tang))
        if nn.length < 1e-6:
            nn = Vector((0, 0, 1)).cross(tang)
        nn.normalize()
        side = tang.cross(nn).normalized()
        ring = []
        for uf, tf, _ in prof:
            ring.append(bm.verts.new(pos + side * (uf * w) + nn * (tf * th)))
        rings.append((ring, arc))

    tot = max(rings[-1][1], 1e-6)
    cnt = n if closed else n - 1
    for i in range(cnt):
        ni = (i + 1) % n
        r0, a0 = rings[i]
        r1, a1 = rings[ni]
        v0 = a0 / tot
        v1 = (a1 if ni > 0 else tot) / tot
        for k in range(m):
            j = (k + 1) % m
            f = bm.faces.new((r0[k], r1[k], r1[j], r0[j]))
            f.material_index = mat_idx
            for lp, (uu, vv) in zip(f.loops, [
                (prof[k][2], v0), (prof[k][2], v1), (prof[j][2], v1), (prof[j][2], v0)
            ]):
                lp[uv_layer].uv = (uu, vv)

    if not closed:
        f_start = bm.faces.new(list(reversed(rings[0][0])))
        f_start.material_index = mat_idx
        f_end = bm.faces.new(rings[-1][0])
        f_end.material_index = mat_idx


# ---------------------------------------------------------------------------
# Sub-assembly 1: MysteryGiftBase (0.300 x 0.300 x 0.190 m, grounded at z=0)
# ---------------------------------------------------------------------------
def build_gift_base(col: bpy.types.Collection, mats: dict[str, bpy.types.Material]) -> None:
    bm = bmesh.new()
    uv = bm.loops.layers.uv.new("UVMap")

    # Mat indices: 0=box_burgundy, 1=gold_brushed, 2=velvet_burgundy, 3=gold_glow, 4=velvet_ivory
    profile = [
        (0.145, 0.008, 0.0000, 0),  # flush bottom base bevel (grounded at z=0.000!)
        (0.149, 0.0095, 0.0022, 0),
        (0.150, 0.010, 0.0055, 0),  # outer rigid wall 0.300 m
        (0.150, 0.010, 0.1845, 0),
        (0.1485, 0.009, 0.1885, 1), # brushed champagne-gold top outer bevel
        (0.1455, 0.008, 0.1905, 1), # brushed gold rim top peak (y ≈ 0.190 m)
        (0.1385, 0.006, 0.1905, 1),
        (0.1360, 0.005, 0.1880, 3), # subtle warm-gold glowing inner magic rim strip!
        (0.1355, 0.005, 0.1852, 3),
        (0.1360, 0.005, 0.1835, 1), # brushed gold inner collar descending into cavity
        (0.1360, 0.005, 0.1680, 1),
        (0.1360, 0.005, 0.1660, 2), # plush deep-burgundy velvet inner wall
        (0.1350, 0.005, 0.0360, 2), # cavity floor
    ]
    add_rounded_box_shell(
        bm, uv, profile,
        cap_bottom_z=0.0000, cap_bottom_mat=0,
        cap_top_z=0.0360, cap_top_mat=2,
        segs_corner=5,
    )

    # Sculpted plush champagne-ivory velvet interior cradle pillow (z = 0.036..0.088 m)
    # Features a subtle concave elliptical jewel bed so the PICO Space Pro pops on reveal!
    nx, ny = 22, 22
    half_c = 0.134
    grid = []
    for iy in range(ny + 1):
        vy = -1.0 + 2.0 * iy / ny
        row = []
        for ix in range(nx + 1):
            vx = -1.0 + 2.0 * ix / nx
            # Softly round corners inside the square cavity
            x = vx * half_c
            y = vy * half_c
            # Plump pillow dome with gentle concave cradle recess in center
            edge_r = max(abs(vx), abs(vy))
            pillow = 1.0 - (edge_r ** 3.6) * 0.62
            cradle = math.exp(-((vx / 0.56) ** 2 + (vy / 0.62) ** 2))
            z = 0.062 + 0.056 * pillow - 0.028 * cradle
            row.append(bm.verts.new((x, y, z)))
        grid.append(row)
    for iy in range(ny):
        for ix in range(nx):
            f = bm.faces.new((grid[iy][ix], grid[iy][ix + 1], grid[iy + 1][ix + 1], grid[iy + 1][ix]))
            f.material_index = 4
            for lp in f.loops:
                lp[uv].uv = (lp.vert.co.x * 4.0 + 0.5, lp.vert.co.y * 4.0 + 0.5)

    # Delicate brushed-gold thin framing band right around the bottom perimeter (z = 0.008..0.015)
    trim_prof = [
        (0.1502, 0.010, 0.0085, 1),
        (0.1510, 0.010, 0.0095, 1),
        (0.1510, 0.010, 0.0145, 1),
        (0.1502, 0.010, 0.0155, 1),
    ]
    add_rounded_box_shell(bm, uv, trim_prof, segs_corner=5)

    finish_bm(bm, "GiftBase_Body", col, [
        mats["box_burgundy"],
        mats["gold_brushed"],
        mats["velvet_burgundy"],
        mats["gold_glow"],
        mats["velvet_ivory"],
    ])

    # Vertical champagne-gold satin ribbon bands wrapping all 4 sides of the base
    bm_r = bmesh.new()
    uv_r = bm_r.loops.layers.uv.new("UVMap")
    rw = 0.044
    rth = 0.0022
    for ang_deg in (0, 90, 180, 270):
        a = math.radians(ang_deg)
        nrm = Vector((math.cos(a), math.sin(a), 0.0))
        spine = [
            (nrm * 0.1495 + Vector((0, 0, 0.0020)), (nrm + Vector((0, 0, -0.5))).normalized(), rw, rth),
            (nrm * 0.1512 + Vector((0, 0, 0.0065)), nrm, rw, rth),
            (nrm * 0.1513 + Vector((0, 0, 0.0950)), nrm, rw, rth),
            (nrm * 0.1512 + Vector((0, 0, 0.1840)), nrm, rw, rth),
            (nrm * 0.1488 + Vector((0, 0, 0.1895)), (nrm + Vector((0, 0, 0.65))).normalized(), rw, rth),
            (nrm * 0.1430 + Vector((0, 0, 0.1912)), Vector((0, 0, 1.0)), rw, rth * 0.85),
        ]
        add_ribbon_strip(bm_r, uv_r, spine, mat_idx=0)
    finish_bm(bm_r, "GiftBase_Ribbons", col, mats["ribbon_satin"])


# ---------------------------------------------------------------------------
# Sub-assembly 2: MysteryGiftLid (0.314 x 0.314 m, z=0.165..0.225 m + 8-loop bow)
# ---------------------------------------------------------------------------
def build_bow_loop(
    bm: bmesh.types.BMesh,
    uv_layer,
    azimuth: float,
    reach: float,
    height: float,
    width: float,
    base_z: float,
    tilt_out: float = 0.12,
    twist: float = 0.0,
    steps: int = 22,
    mat_idx: int = 0,
) -> None:
    """Create one plump couture hand-tied satin bow loop rising from (0, 0, base_z)."""
    dir_r = Vector((math.cos(azimuth), math.sin(azimuth), 0.0))
    dir_t = Vector((-math.sin(azimuth), math.cos(azimuth), 0.0))
    up = Vector((0.0, 0.0, 1.0))

    spine = []
    for i in range(steps + 1):
        s = i / steps  # 0 -> 1 closed C-infinity teardrop loop (zero crease!)
        ang = 2.0 * math.pi * s
        # Smooth pear/teardrop closed curve starting & ending at knot (0, 0.004)
        # r = reach * 0.5 * (1 - cos(ang)) * (1 + 0.14 * sin(ang))
        # z arches generously high on upper outbound arc (ang in 0..pi), rests softly low on return (pi..2pi)
        r_val = reach * 0.5 * (1.0 - math.cos(ang))
        sin_h = math.sin(math.pi * s)  # 0 at knot, 1 at outer belly
        z_center = 0.006 + height * 0.44 * (sin_h ** 0.75)
        z_half = height * 0.46 * (sin_h ** 0.85)
        z_val = z_center + z_half * math.sin(ang) * 0.92
        z_val = max(0.003, z_val)
        pos = Vector((0.0, 0.0, base_z)) + dir_r * r_val + up * z_val

        # Ribbon pinches tight at knot (s=0,1), blooms full across outer belly (s=0.5)
        w = width * (0.28 + 0.72 * (sin_h ** 0.58))
        th = 0.0018

        centroid = Vector((0.0, 0.0, base_z)) + dir_r * (reach * 0.50) + up * (height * 0.42)
        nrm = (pos - centroid).normalized()
        if abs(twist) > 1e-4:
            rot = Matrix.Rotation(twist * sin_h, 3, dir_r)
            nrm = rot @ nrm
        spine.append((pos, nrm, w, th))

    add_ribbon_strip(bm, uv_layer, spine, mat_idx=mat_idx, closed=False)


def build_ribbon_tail(
    bm: bmesh.types.BMesh,
    uv_layer,
    azimuth: float,
    length: float,
    width: float,
    base_z: float,
    steps: int = 16,
    mat_idx: int = 0,
) -> None:
    """Create a softly undulating ribbon tail with a crisp V-cut swallowtail tip."""
    dir_r = Vector((math.cos(azimuth), math.sin(azimuth), 0.0))
    dir_t = Vector((-math.sin(azimuth), math.cos(azimuth), 0.0))
    up = Vector((0.0, 0.0, 1.0))

    # Build top & bottom surface strips with V-notch at the final row
    nu = 6
    u_fracs = [-0.5, -0.32, -0.14, 0.0, 0.14, 0.32, 0.5]
    top_rows = []
    bot_rows = []
    th = 0.0014
    for i in range(steps + 1):
        s = i / steps
        r = 0.012 + length * s
        sway = 0.010 * math.sin(s * math.pi * 1.45) * s
        wave_z = 0.0045 + 0.0085 * math.exp(-((s - 0.25) / 0.20) ** 2) + 0.0028 * math.sin(s * math.pi * 2.2) * (1.0 - 0.5 * s)
        # Gently settle onto lid surface near tip
        if s > 0.75:
            wave_z *= 1.0 - 0.55 * ((s - 0.75) / 0.25)
        w = width * (0.42 + 0.58 * (s ** 0.35))
        t_row = []
        b_row = []
        for uf in u_fracs:
            # Crisp swallowtail V-cut recessed at center (uf=0) near the end (s=1)
            notch = -0.018 * (1.0 - abs(uf) * 2.0) * (s ** 6.0)
            p = Vector((0.0, 0.0, base_z + wave_z)) + dir_r * (r + notch) + dir_t * (sway + uf * w)
            t_row.append((bm.verts.new(p + up * (th * 0.5)), uf + 0.5, s))
            b_row.append((bm.verts.new(p - up * (th * 0.5)), uf + 0.5, s))
        top_rows.append(t_row)
        bot_rows.append(b_row)

    nu_pts = len(u_fracs)
    for i in range(steps):
        for k in range(nu_pts - 1):
            ft = bm.faces.new((top_rows[i][k][0], top_rows[i + 1][k][0], top_rows[i + 1][k + 1][0], top_rows[i][k + 1][0]))
            ft.material_index = mat_idx
            for lp, (uu, vv) in zip(ft.loops, [
                top_rows[i][k][1:], top_rows[i + 1][k][1:], top_rows[i + 1][k + 1][1:], top_rows[i][k + 1][1:]
            ]):
                lp[uv_layer].uv = (uu, vv)
            fb = bm.faces.new((bot_rows[i][k + 1][0], bot_rows[i + 1][k + 1][0], bot_rows[i + 1][k][0], bot_rows[i][k][0]))
            fb.material_index = mat_idx
            for lp, (uu, vv) in zip(fb.loops, [
                bot_rows[i][k + 1][1:], bot_rows[i + 1][k + 1][1:], bot_rows[i + 1][k][1:], bot_rows[i][k][1:]
            ]):
                lp[uv_layer].uv = (uu, vv)

        # Side edges
        f_l = bm.faces.new((bot_rows[i][0][0], bot_rows[i + 1][0][0], top_rows[i + 1][0][0], top_rows[i][0][0]))
        f_l.material_index = mat_idx
        f_r = bm.faces.new((top_rows[i][-1][0], top_rows[i + 1][-1][0], bot_rows[i + 1][-1][0], bot_rows[i][-1][0]))
        f_r.material_index = mat_idx

    # Swallowtail end edge
    for k in range(nu_pts - 1):
        fe = bm.faces.new((top_rows[-1][k][0], bot_rows[-1][k][0], bot_rows[-1][k + 1][0], top_rows[-1][k + 1][0]))
        fe.material_index = mat_idx


def build_gift_lid(col: bpy.types.Collection, mats: dict[str, bpy.types.Material]) -> None:
    bm = bmesh.new()
    uv = bm.loops.layers.uv.new("UVMap")

    # Rigid lid body: 0.314 x 0.314 m, resting cleanly at z = 0.165..0.225 m!
    # Mat indices: 0=box_burgundy, 1=gold_brushed, 2=velvet_burgundy, 3=gold_glow
    profile = [
        (0.1520, 0.0085, 0.2190, 2),  # inner hollow ceiling rim
        (0.1525, 0.0090, 0.1670, 2),  # inner skirt (2.5 mm clearance around 0.150 base!)
        (0.1538, 0.0095, 0.1650, 1),  # delicate brushed-gold bottom edge rim
        (0.1560, 0.0102, 0.1650, 1),
        (0.1570, 0.0108, 0.1675, 1),
        (0.1572, 0.0108, 0.1695, 3),  # razor-thin subtle warm-gold glowing seam on lid edge!
        (0.1570, 0.0108, 0.1712, 3),
        (0.1570, 0.0108, 0.1730, 0),  # outer lid wall 0.314 m
        (0.1570, 0.0108, 0.2205, 0),
        (0.1552, 0.0098, 0.2236, 0),  # sleek top bevel
        (0.1520, 0.0086, 0.2250, 0),  # crisp top face at z = 0.225 m
    ]
    add_rounded_box_shell(
        bm, uv, profile,
        cap_bottom_z=0.2190, cap_bottom_mat=2,
        cap_top_z=0.2250, cap_top_mat=0,
        cap_top_dome=0.0018,  # subtle luxury pillow sheen on top
        segs_corner=5,
    )
    finish_bm(bm, "GiftLid_Body", col, [
        mats["box_burgundy"],
        mats["gold_brushed"],
        mats["velvet_burgundy"],
        mats["gold_glow"],
    ])

    # Cross champagne-gold satin ribbon bands over lid top + all 4 sides + sculpted 8-loop bow
    bm_r = bmesh.new()
    uv_r = bm_r.loops.layers.uv.new("UVMap")
    rw = 0.044
    rth = 0.0022
    for axis_i in (0, 1):
        d = Vector((1, 0, 0)) if axis_i == 0 else Vector((0, 1, 0))
        z_off = 0.0005 if axis_i == 1 else 0.0
        spine = [
            (-d * 0.1568 + Vector((0, 0, 0.1665)), -d, rw, rth),
            (-d * 0.1584 + Vector((0, 0, 0.1730)), -d, rw, rth),
            (-d * 0.1584 + Vector((0, 0, 0.2200)), -d, rw, rth),
            (-d * 0.1556 + Vector((0, 0, 0.2248 + z_off)), (-d * 0.65 + Vector((0, 0, 1.0))).normalized(), rw, rth),
            (-d * 0.0800 + Vector((0, 0, 0.2270 + z_off)), Vector((0, 0, 1.0)), rw, rth),
            (Vector((0, 0, 0.2278 + z_off)), Vector((0, 0, 1.0)), rw, rth),
            (d * 0.0800 + Vector((0, 0, 0.2270 + z_off)), Vector((0, 0, 1.0)), rw, rth),
            (d * 0.1556 + Vector((0, 0, 0.2248 + z_off)), (d * 0.65 + Vector((0, 0, 1.0))).normalized(), rw, rth),
            (d * 0.1584 + Vector((0, 0, 0.2200)), d, rw, rth),
            (d * 0.1584 + Vector((0, 0, 0.1730)), d, rw, rth),
            (d * 0.1568 + Vector((0, 0, 0.1665)), d, rw, rth),
        ]
        add_ribbon_strip(bm_r, uv_r, spine, mat_idx=0)

    # 8-loop sculpted satin bow!
    bow_z = 0.2275
    # 4 generous outer primary loops (diagonals 45, 135, 225, 315 deg)
    for k in range(4):
        az = math.radians(45.0 + k * 90.0)
        build_bow_loop(bm_r, uv_r, az, reach=0.094, height=0.052, width=0.036, base_z=bow_z, twist=0.08 * (1 if k % 2 == 0 else -1), steps=20, mat_idx=0)
    # 4 perky elevated inner secondary loops (cardinals 0, 90, 180, 270 deg)
    for k in range(4):
        az = math.radians(k * 90.0)
        build_bow_loop(bm_r, uv_r, az, reach=0.068, height=0.060, width=0.029, base_z=bow_z + 0.004, twist=-0.06 * (1 if k % 2 == 0 else -1), steps=18, mat_idx=0)

    # 2 gracefully draped swallowtail ribbon tails (offset ~18 deg from diagonal)
    build_ribbon_tail(bm_r, uv_r, math.radians(-22.0), length=0.118, width=0.032, base_z=bow_z, steps=14, mat_idx=0)
    build_ribbon_tail(bm_r, uv_r, math.radians(158.0), length=0.118, width=0.032, base_z=bow_z, steps=14, mat_idx=0)

    # Plump pleated central satin knot pillow
    ret = bmesh.ops.create_uvsphere(bm_r, u_segments=20, v_segments=12, radius=0.019)
    for v in ret["verts"]:
        p = v.co
        # Soft pillow squash + subtle satin pleat ridges
        pleat = 1.0 + 0.055 * math.cos(math.atan2(p.y, p.x) * 4.0)
        v.co = Vector((p.x * 1.18 * pleat, p.y * 0.96 * pleat, p.z * 0.72 + bow_z + 0.0135))
        for f in v.link_faces:
            f.material_index = 0
            for lp in f.loops:
                lp[uv_r].uv = (lp.vert.co.x * 18.0 + 0.5, lp.vert.co.y * 18.0 + 0.5)

    finish_bm(bm_r, "GiftLid_RibbonAndBow", col, mats["ribbon_satin"])


# ---------------------------------------------------------------------------
# Studio, Render, Export & Reveal Composite
# ---------------------------------------------------------------------------
def bounds_of(col):
    bpy.context.view_layer.update()
    mn = Vector((1e9, 1e9, 1e9))
    mx = Vector((-1e9, -1e9, -1e9))
    for o in col.objects:
        if o.type == "MESH":
            for c in o.bound_box:
                w = o.matrix_world @ Vector(c)
                mn = Vector((min(mn.x, w.x), min(mn.y, w.y), min(mn.z, w.z)))
                mx = Vector((max(mx.x, w.x), max(mx.y, w.y), max(mx.z, w.z)))
    return mn, mx


def count_tris(col) -> int:
    return sum(max(1, len(p.vertices) - 2) for o in col.objects if o.type == "MESH" for p in o.data.polygons)


def apply_transforms(col):
    objs = [o for o in col.objects if o.type == "MESH"]
    if not objs:
        return
    bpy.ops.object.select_all(action="DESELECT")
    for o in objs:
        o.select_set(True)
    bpy.context.view_layer.objects.active = objs[0]
    bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)


def bake_uv_scales_into_meshes(cols: list[bpy.types.Collection]) -> None:
    """Bake Mapping UV scales into mesh UVs so glTF exports with `extensionsRequired: []`."""
    mat_scales: dict[bpy.types.Material, tuple[float, float]] = {}
    for col in cols:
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
    for col in cols:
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
    for mat in mat_scales:
        nt = mat.node_tree
        for n in list(nt.nodes):
            if n.type in ("MAPPING", "TEX_COORD"):
                nt.nodes.remove(n)


def export_glb(col, out_path: Path):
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


def add_light(col, name, loc, target, energy, sx, sy=None, color=(1, 1, 1), spread=70.0):
    ld = bpy.data.lights.new(name, type="AREA")
    ld.energy = energy
    ld.color = color
    ld.shape = "RECTANGLE" if sy else "SQUARE"
    ld.size = sx
    if sy:
        ld.size_y = sy
    if hasattr(ld, "spread"):
        ld.spread = math.radians(spread)
    lo = bpy.data.objects.new(name, ld)
    col.objects.link(lo)
    lo.location = Vector(loc)
    lo.rotation_euler = (Vector(target) - lo.location).to_track_quat("-Z", "Y").to_euler()
    return lo


def add_cam(col, name, loc, target, lens=58.0):
    cd = bpy.data.cameras.new(name)
    cd.lens = lens
    cd.clip_start = 0.01
    co = bpy.data.objects.new(name, cd)
    col.objects.link(co)
    co.location = Vector(loc)
    co.rotation_euler = (Vector(target) - co.location).to_track_quat("-Z", "Y").to_euler()
    return co


def build_studio(col):
    # Seamless wide matte dark midnight-charcoal floor for warm luxury holiday reveal
    bm = bmesh.new()
    bmesh.ops.create_grid(bm, x_segments=4, y_segments=4, size=6.0, matrix=Matrix.Translation((0, 0, -0.001)))
    mat_bg = make_mat("Studio_HolidayFloor", base_color=(0.007, 0.010, 0.015, 1.0), metallic=0.03, roughness=0.80)
    finish_bm(bm, "Studio_Backdrop", col, mat_bg)

    world = bpy.data.worlds.new("Studio_World")
    bpy.context.scene.world = world
    bg = world.node_tree.nodes.get("Background")
    if bg:
        bg.inputs["Color"].default_value = (0.014, 0.019, 0.028, 1.0)
        bg.inputs["Strength"].default_value = 0.32

    tgt = (0.0, 0.0, 0.22)
    # Physically calibrated studio lighting for ~1.1-1.3 m distance (rich burgundy + gleaming gold!)
    add_light(col, "Key_Warm", (0.72, -0.98, 0.88), tgt, 10.5, 0.72, 0.48, (1.0, 0.94, 0.86), 68.0)
    add_light(col, "Fill_Cool", (-1.05, -0.68, 0.56), tgt, 5.2, 0.68, 0.55, (0.82, 0.91, 1.0), 84.0)
    add_light(col, "Rim_Gold", (-0.42, 1.05, 0.78), tgt, 9.5, 0.85, 0.28, (1.0, 0.88, 0.70), 60.0)

    # Soft warm showcase glow point light rising from inside the gift box during reveal!
    pd = bpy.data.lights.new("Box_InnerGlow", type="POINT")
    pd.energy = 1.15
    pd.color = (1.0, 0.76, 0.36)
    pd.shadow_soft_size = 0.09
    po = bpy.data.objects.new("Box_InnerGlow", pd)
    col.objects.link(po)
    po.location = Vector((0.0, 0.0, 0.21))

    return {
        "closed": add_cam(col, "Cam_Closed", (0.58, -0.78, 0.48), (0.0, 0.0, 0.14), lens=50.0),
        "reveal": add_cam(col, "Cam_Reveal", (0.68, -1.08, 0.56), (0.06, 0.0, 0.26), lens=48.0),
    }


def configure_render(samples: int = 40):
    sc = bpy.context.scene
    sc.unit_settings.system = "METRIC"
    sc.unit_settings.scale_length = 1.0
    sc.render.engine = "CYCLES"
    sc.cycles.device = "CPU"
    sc.cycles.samples = samples
    sc.cycles.use_adaptive_sampling = True
    sc.cycles.adaptive_threshold = 0.025
    sc.cycles.use_denoising = True
    try:
        sc.cycles.denoiser = "OPENIMAGEDENOISE"
    except Exception:
        pass
    sc.cycles.max_bounces = 6
    sc.cycles.diffuse_bounces = 3
    sc.cycles.glossy_bounces = 3
    sc.view_settings.view_transform = "AgX"
    try:
        sc.view_settings.look = "AgX - Medium High Contrast"
    except Exception:
        sc.view_settings.look = "None"
    sc.view_settings.exposure = -0.20

    for screen in bpy.data.screens:
        for area in screen.areas:
            if area.type == "VIEW_3D":
                for space in area.spaces:
                    if space.type == "VIEW_3D":
                        space.shading.type = "MATERIAL"
                        space.shading.use_scene_lights = True
                        space.shading.use_scene_world = True
                        space.region_3d.view_perspective = "CAMERA"


def render_cam(cam, path: Path, w: int, h: int):
    sc = bpy.context.scene
    sc.camera = cam
    sc.render.resolution_x = w
    sc.render.resolution_y = h
    sc.render.image_settings.file_format = "PNG"
    sc.render.image_settings.compression = 15
    sc.render.filepath = str(path)
    bpy.ops.render.render(write_still=True)


def parse_args():
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    p = argparse.ArgumentParser()
    p.add_argument("--render-dir", type=str, default="")
    p.add_argument("--samples", type=int, default=40)
    return p.parse_args(argv)


def main():
    args = parse_args()
    bpy.ops.wm.read_factory_settings()
    for o in list(bpy.data.objects):
        bpy.data.objects.remove(o, do_unlink=True)
    for c in list(bpy.data.collections):
        bpy.data.collections.remove(c)

    base_col = bpy.data.collections.new("MysteryGiftBase")
    lid_col = bpy.data.collections.new("MysteryGiftLid")
    studio_col = bpy.data.collections.new("Studio")
    bpy.context.scene.collection.children.link(base_col)
    bpy.context.scene.collection.children.link(lid_col)
    bpy.context.scene.collection.children.link(studio_col)

    tex = generate_textures()
    mats = build_materials(tex)
    build_gift_base(base_col, mats)
    build_gift_lid(lid_col, mats)
    apply_transforms(base_col)
    apply_transforms(lid_col)
    bake_uv_scales_into_meshes([base_col, lid_col])

    bmin, bmax = bounds_of(base_col)
    lmin, lmax = bounds_of(lid_col)
    tb = count_tris(base_col)
    tl = count_tris(lid_col)
    print(f"[GiftBase] Blender min={tuple(round(v,4) for v in bmin)} max={tuple(round(v,4) for v in bmax)} tris={tb}")
    print(f"[GiftLid]  Blender min={tuple(round(v,4) for v in lmin)} max={tuple(round(v,4) for v in lmax)} tris={tl}  (total={tb+tl})")

    cams = build_studio(studio_col)
    bpy.context.scene.camera = cams["closed"]
    configure_render(samples=args.samples)

    bpy.ops.file.pack_all()
    BLEND_OUT.parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.wm.save_as_mainfile(filepath=str(BLEND_OUT))
    b1 = Path(str(BLEND_OUT) + "1")
    if b1.exists():
        b1.unlink()

    export_glb(base_col, BASE_GLB_OUT)
    export_glb(lid_col, LID_GLB_OUT)
    print(f"[Gift] Saved {BLEND_OUT} ({BLEND_OUT.stat().st_size // 1024} KB)")
    print(f"[Gift] Exported base={BASE_GLB_OUT.stat().st_size // 1024} KB, lid={LID_GLB_OUT.stat().st_size // 1024} KB")

    if args.render_dir:
        rdir = Path(args.render_dir)
        rdir.mkdir(parents=True, exist_ok=True)
        render_cam(cams["closed"], rdir / "tmp_gift_closed.png", 640, 480)

        # Render the dramatic reveal shot with lid lifted/tilted and PICO Space Pro rising out!
        if HEADSET_GLB.exists():
            # Lift & gracefully tilt lid aside
            pivot = Vector((0.0, 0.0, 0.195))
            rot_m = Euler((math.radians(-10.0), math.radians(28.0), math.radians(-16.0)), "XYZ").to_matrix().to_4x4()
            shift = Vector((0.23, 0.06, 0.21))
            for o in lid_col.objects:
                o.matrix_world = Matrix.Translation(pivot + shift) @ rot_m @ Matrix.Translation(-pivot) @ o.matrix_world

            before = set(bpy.data.objects)
            bpy.ops.import_scene.gltf(filepath=str(HEADSET_GLB))
            imported = [o for o in bpy.data.objects if o not in before]
            parent_empty = bpy.data.objects.new("Reveal_Headset", None)
            studio_col.objects.link(parent_empty)
            for o in imported:
                if o.parent is None:
                    o.parent = parent_empty
            parent_empty.location = Vector((0.00, 0.00, 0.375))
            parent_empty.rotation_euler = Euler((math.radians(-8.0), math.radians(3.0), math.radians(8.0)), "XYZ")
            parent_empty.scale = Vector((1.26, 1.26, 1.26))

            render_cam(cams["reveal"], rdir / "pico_headset_gift_reveal.png", 960, 720)
            print(f"[Gift] Rendered reveal shot to {rdir / 'pico_headset_gift_reveal.png'}")


if __name__ == "__main__":
    main()
