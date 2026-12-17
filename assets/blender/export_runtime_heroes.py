#!/usr/bin/env python3
"""Export optimized, 90 FPS glTF 2.0 (.glb) runtime hero models for PICO Space Pro.

Strictly READ-ONLY on:
  - assets/blender/real_christmas_tree.blend
  - assets/blender/real_santa_claus.blend

Writes ONLY:
  - app/src/main/assets/models/hero_tree_base.glb
  - app/src/main/assets/models/hero_tree_foliage.glb
  - app/src/main/assets/models/hero_tree_decor.glb
  - app/src/main/assets/models/hero_tree_star.glb
  - app/src/main/assets/models/hero_santa.glb

Usage (strictly isolated headless Blender):
  blender --background --python assets/blender/export_runtime_heroes.py
"""

from __future__ import annotations

import json
import math
import os
import random
import struct
import sys
import tempfile
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import bmesh
import bpy
import numpy as np
from mathutils import Matrix, Vector
from mathutils.bvhtree import BVHTree
from PIL import Image, ImageDraw, ImageFilter

REPO_ROOT = Path(__file__).resolve().parents[2]
BLEND_DIR = REPO_ROOT / "assets" / "blender"
OUT_DIR = REPO_ROOT / "app" / "src" / "main" / "assets" / "models"

TREE_BLEND = BLEND_DIR / "real_christmas_tree.blend"
SANTA_BLEND = BLEND_DIR / "real_santa_claus.blend"

OUT_TREE_BASE = OUT_DIR / "hero_tree_base.glb"
OUT_TREE_FOLIAGE = OUT_DIR / "hero_tree_foliage.glb"
OUT_TREE_DECOR = OUT_DIR / "hero_tree_decor.glb"
OUT_TREE_STAR = OUT_DIR / "hero_tree_star.glb"
OUT_SANTA = OUT_DIR / "hero_santa.glb"

SEED = 20261224


# ---------------------------------------------------------------------------
# Color & Image Utilities
# ---------------------------------------------------------------------------

def linear_to_srgb(c: np.ndarray) -> np.ndarray:
    c = np.clip(c, 0.0, 1.0)
    return np.where(c <= 0.0031308, c * 12.92, 1.055 * np.power(c, 1.0 / 2.4) - 0.055)


def srgb_to_linear(c: np.ndarray) -> np.ndarray:
    c = np.clip(c, 0.0, 1.0)
    return np.where(c <= 0.04045, c / 12.92, np.power((c + 0.055) / 1.055, 2.4))


def blender_image_to_rgba_u8(img: bpy.types.Image) -> np.ndarray:
    """Return HxWx4 uint8 array in top-down row order, in the image's stored encoding."""
    w, h = img.size[0], img.size[1]
    buf = np.empty(w * h * 4, dtype=np.float32)
    img.pixels.foreach_get(buf)
    arr = buf.reshape(h, w, 4)[::-1, :, :]  # Blender is bottom-up
    return np.clip(np.round(arr * 255.0), 0, 255).astype(np.uint8)


def dilate_rgb_by_alpha(rgba: np.ndarray, alpha_thresh: int = 16, iters: int = 14) -> np.ndarray:
    """Propagate opaque RGB into transparent border pixels to stop dark mipmap halos."""
    out = rgba.copy()
    rgb = out[:, :, :3].astype(np.float32)
    valid = out[:, :, 3] >= alpha_thresh
    for _ in range(iters):
        if valid.all():
            break
        v_pad = np.pad(valid, 1, mode="edge")
        r_pad = np.pad(rgb, ((1, 1), (1, 1), (0, 0)), mode="edge")
        acc = np.zeros_like(rgb)
        cnt = np.zeros(valid.shape, dtype=np.float32)
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                if dy == 0 and dx == 0:
                    continue
                nv = v_pad[1 + dy : 1 + dy + valid.shape[0], 1 + dx : 1 + dx + valid.shape[1]]
                nr = r_pad[1 + dy : 1 + dy + valid.shape[0], 1 + dx : 1 + dx + valid.shape[1], :]
                acc += nr * nv[:, :, None]
                cnt += nv.astype(np.float32)
        fill = (~valid) & (cnt > 0)
        if not fill.any():
            break
        rgb[fill] = acc[fill] / cnt[fill, None]
        valid[fill] = True
    out[:, :, :3] = np.clip(np.round(rgb), 0, 255).astype(np.uint8)
    return out


def height_to_normal_u8(height_f: np.ndarray, strength: float = 2.0, wrap: bool = True) -> np.ndarray:
    """Convert HxW float height [0..1] to OpenGL/glTF tangent-space RGB normal map (uint8)."""
    mode = "wrap" if wrap else "edge"
    hp = np.pad(height_f.astype(np.float32), 1, mode=mode)
    # Sobel filter
    tl, t, tr = hp[:-2, :-2], hp[:-2, 1:-1], hp[:-2, 2:]
    l, r = hp[1:-1, :-2], hp[1:-1, 2:]
    bl, b, br = hp[2:, :-2], hp[2:, 1:-1], hp[2:, 2:]
    dx = (tr + 2.0 * r + br) - (tl + 2.0 * l + bl)
    dy = (bl + 2.0 * b + br) - (tl + 2.0 * t + tr)  # row increases downward -> -V
    nx = -dx * strength
    ny = dy * strength  # OpenGL +Y up
    nz = np.ones_like(nx)
    inv_len = 1.0 / np.sqrt(nx * nx + ny * ny + nz * nz + 1e-8)
    n = np.stack([nx * inv_len, ny * inv_len, nz * inv_len], axis=-1)
    return np.clip(np.round((n * 0.5 + 0.5) * 255.0), 0, 255).astype(np.uint8)


def save_and_load_image(
    tmp_dir: Path,
    filename: str,
    arr_u8: np.ndarray,
    colorspace: str = "sRGB",
    resize: Optional[Tuple[int, int]] = None,
    jpeg_quality: int = 88,
) -> bpy.types.Image:
    if arr_u8.ndim == 2:
        pil_img = Image.fromarray(arr_u8, mode="L")
    elif arr_u8.shape[2] == 3:
        pil_img = Image.fromarray(arr_u8, mode="RGB")
    else:
        pil_img = Image.fromarray(arr_u8, mode="RGBA")

    if resize is not None and pil_img.size != resize:
        pil_img = pil_img.resize(resize, resample=Image.Resampling.LANCZOS)

    out_path = tmp_dir / filename
    ext = out_path.suffix.lower()
    if ext in (".jpg", ".jpeg"):
        if pil_img.mode != "RGB":
            pil_img = pil_img.convert("RGB")
        pil_img.save(out_path, format="JPEG", quality=jpeg_quality, optimize=True)
    else:
        pil_img.save(out_path, format="PNG", optimize=True)

    img = bpy.data.images.load(str(out_path), check_existing=False)
    img.name = filename
    img.colorspace_settings.name = colorspace
    img.alpha_mode = "STRAIGHT"
    img.pack()
    return img


def tileable_value_noise(h: int, w: int, freq_y: int, freq_x: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    grid = rng.random((freq_y, freq_x), dtype=np.float32)
    yy = np.linspace(0.0, freq_y, h, endpoint=False, dtype=np.float32)
    xx = np.linspace(0.0, freq_x, w, endpoint=False, dtype=np.float32)
    y0 = np.floor(yy).astype(np.int32)
    x0 = np.floor(xx).astype(np.int32)
    y1 = (y0 + 1) % freq_y
    x1 = (x0 + 1) % freq_x
    fy = yy - y0
    fx = xx - x0
    fy = fy * fy * (3.0 - 2.0 * fy)
    fx = fx * fx * (3.0 - 2.0 * fx)
    v00 = grid[np.ix_(y0, x0)]
    v10 = grid[np.ix_(y0, x1)]
    v01 = grid[np.ix_(y1, x0)]
    v11 = grid[np.ix_(y1, x1)]
    v0 = v00 * (1.0 - fx[None, :]) + v10 * fx[None, :]
    v1 = v01 * (1.0 - fx[None, :]) + v11 * fx[None, :]
    return v0 * (1.0 - fy[:, None]) + v1 * fy[:, None]


def tileable_fbm(h: int, w: int, base_y: int, base_x: int, octaves: int, seed: int) -> np.ndarray:
    acc = np.zeros((h, w), dtype=np.float32)
    amp = 0.5
    norm = 0.0
    for i in range(octaves):
        acc += amp * tileable_value_noise(h, w, base_y * (2 ** i), base_x * (2 ** i), seed + i * 31)
        norm += amp
        amp *= 0.5
    return acc / max(norm, 1e-6)


# ---------------------------------------------------------------------------
# Material Helpers (Clean Standard glTF 2.0 Principled BSDF)
# ---------------------------------------------------------------------------

def clear_and_make_principled(mat: bpy.types.Material) -> Tuple[bpy.types.NodeTree, bpy.types.Node, bpy.types.Node]:
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    out.location = (400, 0)
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.location = (0, 0)
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    # Reset defaults so no stray glTF extensions (ior/specular/subsurface/sheen/transmission)
    bsdf.inputs["Metallic"].default_value = 0.0
    bsdf.inputs["Roughness"].default_value = 0.5
    bsdf.inputs["IOR"].default_value = 1.5
    bsdf.inputs["Specular IOR Level"].default_value = 0.5
    bsdf.inputs["Alpha"].default_value = 1.0
    bsdf.inputs["Subsurface Weight"].default_value = 0.0
    bsdf.inputs["Transmission Weight"].default_value = 0.0
    bsdf.inputs["Coat Weight"].default_value = 0.0
    bsdf.inputs["Coat Roughness"].default_value = 0.03
    bsdf.inputs["Sheen Weight"].default_value = 0.0
    bsdf.inputs["Emission Color"].default_value = (0.0, 0.0, 0.0, 1.0)
    bsdf.inputs["Emission Strength"].default_value = 0.0
    mat.use_backface_culling = True
    return nt, bsdf, out


def make_clean_material(
    name: str,
    base_color: Tuple[float, float, float, float] = (1.0, 1.0, 1.0, 1.0),
    metallic: float = 0.0,
    roughness: float = 0.5,
    base_tex: Optional[bpy.types.Image] = None,
    rough_tex: Optional[bpy.types.Image] = None,
    orm_tex: Optional[bpy.types.Image] = None,
    normal_tex: Optional[bpy.types.Image] = None,
    normal_strength: float = 1.0,
    use_vcol: bool = False,
    vcol_name: str = "Col",
    alpha_mode: str = "OPAQUE",
    alpha_value: float = 1.0,
    double_sided: bool = False,
    coat_weight: float = 0.0,
    coat_roughness: float = 0.03,
    emission_color: Optional[Tuple[float, float, float]] = None,
    emission_strength: float = 0.0,
    clamp_uv: bool = False,
) -> bpy.types.Material:
    mat = bpy.data.materials.get(name) or bpy.data.materials.new(name)
    nt, bsdf, _ = clear_and_make_principled(mat)
    bsdf.inputs["Base Color"].default_value = base_color
    bsdf.inputs["Metallic"].default_value = metallic
    bsdf.inputs["Roughness"].default_value = roughness
    bsdf.inputs["Coat Weight"].default_value = coat_weight
    bsdf.inputs["Coat Roughness"].default_value = coat_roughness
    bsdf.inputs["Alpha"].default_value = alpha_value
    if emission_color is not None and emission_strength > 0.0:
        bsdf.inputs["Emission Color"].default_value = (*emission_color, 1.0)
        bsdf.inputs["Emission Strength"].default_value = emission_strength

    ext = "EXTEND" if clamp_uv else "REPEAT"

    tex_node = None
    if base_tex is not None:
        tex_node = nt.nodes.new("ShaderNodeTexImage")
        tex_node.image = base_tex
        tex_node.extension = ext
        tex_node.location = (-500, 260)

    if use_vcol:
        vc = nt.nodes.new("ShaderNodeVertexColor")
        vc.layer_name = vcol_name
        vc.location = (-500, 20)
        if tex_node is not None:
            mix = nt.nodes.new("ShaderNodeMix")
            mix.data_type = "RGBA"
            mix.blend_type = "MULTIPLY"
            mix.inputs["Factor"].default_value = 1.0
            mix.location = (-220, 200)
            nt.links.new(tex_node.outputs["Color"], mix.inputs["A"])
            nt.links.new(vc.outputs["Color"], mix.inputs["B"])
            nt.links.new(mix.outputs["Result"], bsdf.inputs["Base Color"])
        else:
            mix = nt.nodes.new("ShaderNodeMix")
            mix.data_type = "RGBA"
            mix.blend_type = "MULTIPLY"
            mix.inputs["Factor"].default_value = 1.0
            mix.inputs["A"].default_value = base_color
            mix.location = (-220, 200)
            nt.links.new(vc.outputs["Color"], mix.inputs["B"])
            nt.links.new(mix.outputs["Result"], bsdf.inputs["Base Color"])
    elif tex_node is not None:
        nt.links.new(tex_node.outputs["Color"], bsdf.inputs["Base Color"])

    if alpha_mode in ("MASK", "BLEND"):
        if tex_node is not None:
            nt.links.new(tex_node.outputs["Alpha"], bsdf.inputs["Alpha"])
        if alpha_mode == "BLEND":
            if hasattr(mat, "surface_render_method"):
                mat.surface_render_method = "BLENDED"
        else:
            if hasattr(mat, "surface_render_method"):
                mat.surface_render_method = "DITHERED"

    if orm_tex is not None:
        ot = nt.nodes.new("ShaderNodeTexImage")
        ot.image = orm_tex
        ot.extension = ext
        ot.location = (-500, -180)
        sep = nt.nodes.new("ShaderNodeSeparateColor")
        sep.location = (-240, -180)
        nt.links.new(ot.outputs["Color"], sep.inputs["Color"])
        nt.links.new(sep.outputs["Green"], bsdf.inputs["Roughness"])
        nt.links.new(sep.outputs["Blue"], bsdf.inputs["Metallic"])
    elif rough_tex is not None:
        rt = nt.nodes.new("ShaderNodeTexImage")
        rt.image = rough_tex
        rt.extension = ext
        rt.location = (-500, -180)
        nt.links.new(rt.outputs["Color"], bsdf.inputs["Roughness"])

    if normal_tex is not None:
        ntex = nt.nodes.new("ShaderNodeTexImage")
        ntex.image = normal_tex
        ntex.extension = ext
        ntex.location = (-500, -440)
        nmap = nt.nodes.new("ShaderNodeNormalMap")
        nmap.inputs["Strength"].default_value = normal_strength
        nmap.location = (-220, -440)
        nt.links.new(ntex.outputs["Color"], nmap.inputs["Color"])
        nt.links.new(nmap.outputs["Normal"], bsdf.inputs["Normal"])

    mat.use_backface_culling = not double_sided
    return mat


def make_unlit_blend_material(name: str, tex: bpy.types.Image, double_sided: bool = False) -> bpy.types.Material:
    """Blender glTF unlit material with alpha blend (Background + Transparent + MixShader)."""
    mat = bpy.data.materials.get(name) or bpy.data.materials.new(name)
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bg = nt.nodes.new("ShaderNodeBackground")
    transp = nt.nodes.new("ShaderNodeBsdfTransparent")
    mix = nt.nodes.new("ShaderNodeMixShader")
    ti = nt.nodes.new("ShaderNodeTexImage")
    ti.image = tex
    ti.extension = "EXTEND"
    nt.links.new(ti.outputs["Color"], bg.inputs["Color"])
    nt.links.new(ti.outputs["Alpha"], mix.inputs["Fac"])
    nt.links.new(transp.outputs["BSDF"], mix.inputs[1])
    nt.links.new(bg.outputs["Background"], mix.inputs[2])
    nt.links.new(mix.outputs["Shader"], out.inputs["Surface"])
    if hasattr(mat, "surface_render_method"):
        mat.surface_render_method = "BLENDED"
    mat.use_backface_culling = not double_sided
    return mat


def assign_single_material(obj: bpy.types.Object, mat: bpy.types.Material) -> None:
    obj.data.materials.clear()
    obj.data.materials.append(mat)


def merge_same_material_objects(objs: Sequence[bpy.types.Object]) -> List[bpy.types.Object]:
    """Join single-material mesh objects that share material + color-attribute layout to minimize draw calls."""
    groups: Dict[tuple, List[bpy.types.Object]] = defaultdict(list)
    passthrough: List[bpy.types.Object] = []
    for o in objs:
        if o.type != "MESH" or len(o.data.materials) != 1 or o.data.materials[0] is None:
            passthrough.append(o)
            continue
        mname = o.data.materials[0].name
        col_sig = tuple((c.name, c.data_type, c.domain) for c in o.data.color_attributes)
        uv_sig = tuple(u.name for u in o.data.uv_layers)
        groups[(mname, col_sig, uv_sig)].append(o)

    result: List[bpy.types.Object] = list(passthrough)
    for (_, _, _), grp in groups.items():
        if len(grp) == 1:
            result.append(grp[0])
            continue
        bpy.ops.object.select_all(action="DESELECT")
        base = grp[0]
        for o in grp:
            o.hide_set(False)
            o.hide_viewport = False
            o.select_set(True)
        bpy.context.view_layer.objects.active = base
        bpy.ops.object.join()
        base.data.update()
        result.append(base)
    return result


# ---------------------------------------------------------------------------
# Mesh Utilities
# ---------------------------------------------------------------------------

def tri_count(mesh: bpy.types.Mesh) -> int:
    return sum(max(0, len(p.vertices) - 2) for p in mesh.polygons)


def set_smooth(obj: bpy.types.Object, smooth: bool = True) -> None:
    n = len(obj.data.polygons)
    if n > 0:
        obj.data.polygons.foreach_set("use_smooth", [smooth] * n)
    obj.data.update()


def bake_world_transform(obj: bpy.types.Object) -> None:
    """Unparent and bake world matrix directly into mesh data (identity transform)."""
    mw = obj.matrix_world.copy()
    obj.parent = None
    obj.matrix_world = Matrix.Identity(4)
    if mw != Matrix.Identity(4):
        obj.data.transform(mw)
        obj.data.update()


def apply_modifiers_clean(obj: bpy.types.Object) -> None:
    if not obj.modifiers:
        return
    deps = bpy.context.evaluated_depsgraph_get()
    eo = obj.evaluated_get(deps)
    new_mesh = bpy.data.meshes.new_from_object(eo, preserve_all_data_layers=True, depsgraph=deps)
    new_mesh.name = obj.data.name + "_eval"
    old = obj.data
    obj.modifiers.clear()
    obj.data = new_mesh
    if old.users == 0:
        bpy.data.meshes.remove(old)


def decimate_object(
    obj: bpy.types.Object,
    ratio: Optional[float] = None,
    target_tris: Optional[int] = None,
    delimit: Optional[set] = None,
    vgroup: Optional[str] = None,
    vgroup_factor: float = 1.0,
    invert_vgroup: bool = False,
    triangulate: bool = False,
) -> None:
    cur = tri_count(obj.data)
    if cur == 0:
        return
    if target_tris is not None:
        if cur <= target_tris:
            return
        ratio = max(0.01, min(0.99, target_tris / float(cur)))
    assert ratio is not None
    if ratio >= 0.995:
        return
    mod = obj.modifiers.new("Decimate_RT", "DECIMATE")
    mod.decimate_type = "COLLAPSE"
    mod.ratio = float(ratio)
    mod.use_collapse_triangulate = triangulate
    if delimit:
        mod.delimit = delimit
    if vgroup:
        mod.vertex_group = vgroup
        mod.vertex_group_factor = vgroup_factor
        mod.invert_vertex_group = invert_vgroup
    apply_modifiers_clean(obj)
    obj.data.update()


def add_box_uvs(obj: bpy.types.Object, scale: float = 1.0, uv_name: str = "UVMap") -> None:
    """Metric dominant-axis triplanar box projection UVs (matches Object-space tiling)."""
    bm = bmesh.new()
    bm.from_mesh(obj.data)
    bm.normal_update()
    uv_layer = bm.loops.layers.uv.get(uv_name) or bm.loops.layers.uv.new(uv_name)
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
    bm.to_mesh(obj.data)
    bm.free()
    obj.data.update()


def add_cylindrical_uvs(obj: bpy.types.Object, scale_u: float = 4.0, scale_v: float = 4.0, uv_name: str = "UVMap") -> None:
    bm = bmesh.new()
    bm.from_mesh(obj.data)
    uv_layer = bm.loops.layers.uv.get(uv_name) or bm.loops.layers.uv.new(uv_name)
    for f in bm.faces:
        us = []
        for loop in f.loops:
            co = loop.vert.co
            ang = math.atan2(co.y, co.x) / (2.0 * math.pi) + 0.5
            us.append(ang)
        # Fix seam wrap across 0/1
        if max(us) - min(us) > 0.5:
            us = [u + 1.0 if u < 0.5 else u for u in us]
        for loop, u in zip(f.loops, us):
            loop[uv_layer].uv = (u * scale_u, loop.vert.co.z * scale_v)
    bm.to_mesh(obj.data)
    bm.free()
    obj.data.update()


def add_planar_top_uvs(obj: bpy.types.Object, radius: float, uv_name: str = "UVMap") -> None:
    bm = bmesh.new()
    bm.from_mesh(obj.data)
    uv_layer = bm.loops.layers.uv.get(uv_name) or bm.loops.layers.uv.new(uv_name)
    inv = 1.0 / max(radius * 2.0, 1e-5)
    for f in bm.faces:
        for loop in f.loops:
            co = loop.vert.co
            loop[uv_layer].uv = (co.x * inv + 0.5, co.y * inv + 0.5)
    bm.to_mesh(obj.data)
    bm.free()
    obj.data.update()


def get_face_islands_bm(bm: bmesh.types.BMesh) -> List[List[bmesh.types.BMFace]]:
    bm.faces.ensure_lookup_table()
    visited = [False] * len(bm.faces)
    islands = []
    for f in bm.faces:
        if visited[f.index]:
            continue
        stack = [f]
        visited[f.index] = True
        grp = []
        while stack:
            cf = stack.pop()
            grp.append(cf)
            for v in cf.verts:
                for lf in v.link_faces:
                    if not visited[lf.index]:
                        visited[lf.index] = True
                        stack.append(lf)
        islands.append(grp)
    return islands


def remove_custom_normals(mesh: bpy.types.Mesh) -> None:
    if mesh.has_custom_normals:
        mesh.normals_split_custom_set_from_vertices([v.normal for v in mesh.vertices])


def write_vertex_ao_color(
    obj: bpy.types.Object,
    bvh: BVHTree,
    max_dist: float = 0.08,
    min_ao: float = 0.45,
    n_rays: int = 16,
    strength: float = 0.60,
    dark_tint: Tuple[float, float, float] = (1.0, 1.0, 1.0),
    multiply_existing: bool = False,
    attr_name: str = "Col",
) -> None:
    """Fast hemisphere BVH vertex ambient occlusion written into LINEAR FLOAT_COLOR CORNER attr."""
    mesh = obj.data
    n_verts = len(mesh.vertices)
    if n_verts == 0:
        return

    # Golden-angle Fibonacci hemisphere directions (z > 0.1)
    dirs = []
    ga = math.pi * (3.0 - math.sqrt(5.0))
    for i in range(n_rays):
        z = 0.12 + 0.86 * (i + 0.5) / n_rays
        r = math.sqrt(max(0.0, 1.0 - z * z))
        phi = ga * i
        dirs.append(Vector((math.cos(phi) * r, math.sin(phi) * r, z)))

    eps = 0.0012
    vert_ao = np.ones((n_verts, 3), dtype=np.float32)
    up_ref1 = Vector((0.0, 0.0, 1.0))
    up_ref2 = Vector((1.0, 0.0, 0.0))

    for vi, v in enumerate(mesh.vertices):
        n = v.normal.normalized()
        if n.length_squared < 1e-6:
            continue
        ref = up_ref1 if abs(n.z) < 0.9 else up_ref2
        t = ref.cross(n).normalized()
        b = n.cross(t)
        origin = v.co + n * eps
        occ = 0.0
        for d in dirs:
            wdir = t * d.x + b * d.y + n * d.z
            hit_loc, _, _, hit_dist = bvh.ray_cast(origin, wdir, max_dist)
            if hit_loc is not None and hit_dist > eps * 0.5:
                occ += 1.0 - (hit_dist / max_dist) * 0.5
        ao = 1.0 - (occ / n_rays) * strength
        ao = max(min_ao, min(1.0, ao))
        # Optional tinted occlusion shadow
        t_inv = 1.0 - ao
        vert_ao[vi, 0] = ao + t_inv * (dark_tint[0] - 1.0) * 0.5
        vert_ao[vi, 1] = ao + t_inv * (dark_tint[1] - 1.0) * 0.5
        vert_ao[vi, 2] = ao + t_inv * (dark_tint[2] - 1.0) * 0.5
    vert_ao = np.clip(vert_ao, 0.05, 1.0)

    n_loops = len(mesh.loops)
    loop_vi = np.empty(n_loops, dtype=np.int32)
    mesh.loops.foreach_get("vertex_index", loop_vi)
    cols = np.ones((n_loops, 4), dtype=np.float32)
    cols[:, :3] = vert_ao[loop_vi]

    ca = mesh.color_attributes.get(attr_name)
    if multiply_existing and ca is not None and ca.domain == "CORNER":
        prev = np.empty(n_loops * 4, dtype=np.float32)
        ca.data.foreach_get("color", prev)
        prev = prev.reshape(n_loops, 4)
        cols[:, :3] *= prev[:, :3]
    if ca is not None:
        mesh.color_attributes.remove(ca)
    ca = mesh.color_attributes.new(attr_name, "FLOAT_COLOR", "CORNER")
    ca.data.foreach_set("color", cols.ravel())
    mesh.update()


def build_combined_bvh(objs: Sequence[bpy.types.Object]) -> BVHTree:
    bm = bmesh.new()
    for o in objs:
        if o.type == "MESH":
            bm.from_mesh(o.data)
    bmesh.ops.triangulate(bm, faces=bm.faces)
    bvh = BVHTree.FromBMesh(bm)
    bm.free()
    return bvh


def export_objects_glb(objs: Sequence[bpy.types.Object], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.object.select_all(action="DESELECT")
    for o in objs:
        o.hide_set(False)
        o.hide_viewport = False
        o.select_set(True)
    if objs:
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
        export_jpeg_quality=88,
        export_keep_originals=False,
        export_draco_mesh_compression_enable=False,
    )


def patch_glb(
    glb_path: Path,
    material_patches: Dict[str, dict],
    clamp_samplers_for_mats: Sequence[str] = (),
    strip_extensions: Sequence[str] = ("KHR_materials_ior", "KHR_materials_specular", "KHR_materials_sheen"),
) -> dict:
    """Deterministically enforce glTF 2.0 material alphaMode, alphaCutoff, doubleSided, emissiveStrength, and samplers."""
    raw = glb_path.read_bytes()
    magic, version, total_len = struct.unpack_from("<4sII", raw, 0)
    assert magic == b"glTF" and version == 2, f"Invalid GLB header in {glb_path}"
    jlen, jtype = struct.unpack_from("<I4s", raw, 12)
    assert jtype == b"JSON"
    jdata = json.loads(raw[20 : 20 + jlen].decode("utf-8"))
    bin_offset = 20 + jlen
    bin_chunk = raw[bin_offset:]

    # Track texture indices needing CLAMP_TO_EDGE
    clamp_tex_indices = set()

    for mat in jdata.get("materials", []):
        mname = mat.get("name", "")
        # Strip unwanted extensions unless explicitly added by patch
        if "extensions" in mat:
            for ext_name in strip_extensions:
                mat["extensions"].pop(ext_name, None)
            if not mat["extensions"]:
                del mat["extensions"]

        # Remove stray alphaMode/alphaCutoff unless explicitly set
        mat.pop("alphaMode", None)
        mat.pop("alphaCutoff", None)

        if mname in material_patches:
            patch = material_patches[mname]
            if "alphaMode" in patch:
                mat["alphaMode"] = patch["alphaMode"]
            if "alphaCutoff" in patch:
                mat["alphaCutoff"] = patch["alphaCutoff"]
            if "doubleSided" in patch:
                mat["doubleSided"] = patch["doubleSided"]
            if "baseColorFactor" in patch:
                mat.setdefault("pbrMetallicRoughness", {})["baseColorFactor"] = patch["baseColorFactor"]
            if "metallicFactor" in patch:
                mat.setdefault("pbrMetallicRoughness", {})["metallicFactor"] = patch["metallicFactor"]
            if "roughnessFactor" in patch:
                mat.setdefault("pbrMetallicRoughness", {})["roughnessFactor"] = patch["roughnessFactor"]
            if "emissiveFactor" in patch:
                mat["emissiveFactor"] = patch["emissiveFactor"]
            if "emissiveStrength" in patch:
                mat.setdefault("extensions", {})["KHR_materials_emissive_strength"] = {
                    "emissiveStrength": float(patch["emissiveStrength"])
                }
            if patch.get("unlit"):
                mat.setdefault("extensions", {})["KHR_materials_unlit"] = {}
                mat.pop("emissiveFactor", None)

        if mname in clamp_samplers_for_mats:
            pbr = mat.get("pbrMetallicRoughness", {})
            for key in ("baseColorTexture", "metallicRoughnessTexture"):
                if key in pbr:
                    clamp_tex_indices.add(pbr[key]["index"])
            if "normalTexture" in mat:
                clamp_tex_indices.add(mat["normalTexture"]["index"])

    if clamp_tex_indices:
        samplers = jdata.setdefault("samplers", [])
        clamp_sampler = {
            "magFilter": 9729,  # LINEAR
            "minFilter": 9987,  # LINEAR_MIPMAP_LINEAR
            "wrapS": 33071,     # CLAMP_TO_EDGE
            "wrapT": 33071,     # CLAMP_TO_EDGE
        }
        clamp_idx = len(samplers)
        samplers.append(clamp_sampler)
        textures = jdata.get("textures", [])
        for ti in clamp_tex_indices:
            if 0 <= ti < len(textures):
                textures[ti]["sampler"] = clamp_idx

    # Rebuild extensionsUsed accurately
    used = set()
    def _collect_ext(node):
        if isinstance(node, dict):
            if "extensions" in node and isinstance(node["extensions"], dict):
                used.update(node["extensions"].keys())
            for v in node.values():
                _collect_ext(v)
        elif isinstance(node, list):
            for v in node:
                _collect_ext(v)
    _collect_ext(jdata)
    if used:
        jdata["extensionsUsed"] = sorted(used)
    else:
        jdata.pop("extensionsUsed", None)
    jdata.pop("extensionsRequired", None)

    new_json = json.dumps(jdata, separators=(",", ":")).encode("utf-8")
    pad = (4 - (len(new_json) % 4)) % 4
    new_json += b" " * pad
    new_total = 12 + 8 + len(new_json) + len(bin_chunk)
    out = bytearray()
    out += struct.pack("<4sII", b"glTF", 2, new_total)
    out += struct.pack("<I4s", len(new_json), b"JSON")
    out += new_json
    out += bin_chunk
    glb_path.write_bytes(bytes(out))
    return jdata


def glb_stats(glb_path: Path) -> dict:
    raw = glb_path.read_bytes()
    magic, version, length = struct.unpack_from("<4sII", raw, 0)
    jlen, _ = struct.unpack_from("<I4s", raw, 12)
    j = json.loads(raw[20 : 20 + jlen].decode("utf-8"))
    tris = 0
    mn = [1e9, 1e9, 1e9]
    mx = [-1e9, -1e9, -1e9]
    accessors = j.get("accessors", [])
    for m in j.get("meshes", []):
        for p in m.get("primitives", []):
            if "indices" in p:
                tris += accessors[p["indices"]]["count"] // 3
            else:
                tris += accessors[p["attributes"]["POSITION"]]["count"] // 3
            pa = accessors[p["attributes"]["POSITION"]]
            if "min" in pa and "max" in pa:
                for k in range(3):
                    mn[k] = min(mn[k], pa["min"][k])
                    mx[k] = max(mx[k], pa["max"][k])
    return {
        "path": str(glb_path),
        "bytes": len(raw),
        "mb": len(raw) / (1024 * 1024),
        "tris": tris,
        "min": mn,
        "max": mx,
        "materials": len(j.get("materials", [])),
        "images": len(j.get("images", [])),
        "extensionsUsed": j.get("extensionsUsed", []),
        "lights": len(j.get("extensions", {}).get("KHR_lights_punctual", {}).get("lights", [])),
        "cameras": len(j.get("cameras", [])),
    }


# ---------------------------------------------------------------------------
# Procedural Texture Generators (Compact, Fast, Seamless)
# ---------------------------------------------------------------------------

def make_contact_shadow_tex(tmp_dir: Path, size: int = 256) -> bpy.types.Image:
    """Soft radial dark AO disc alpha texture (zero hard edge at perimeter)."""
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    u = (xx + 0.5) / size * 2.0 - 1.0
    v = (yy + 0.5) / size * 2.0 - 1.0
    r = np.sqrt(u * u + v * v)
    # Strong AO under collar/skirt (r < 0.72), ultra-soft falloff out to r = 0.96
    core = np.exp(-((r / 0.46) ** 2)) * 0.46
    mid = np.clip((0.90 - r) / 0.90, 0.0, 1.0)
    mid = mid * mid * (3.0 - 2.0 * mid) * 0.44
    # Guarantee zero at outer rim r >= 0.97
    edge = np.clip((0.97 - r) / 0.30, 0.0, 1.0)
    edge = edge * edge * (3.0 - 2.0 * edge)
    alpha = np.clip((core + mid) * edge, 0.0, 0.74)
    rgba = np.zeros((size, size, 4), dtype=np.uint8)
    rgba[:, :, 3] = np.clip(np.round(alpha * 255.0), 0, 255).astype(np.uint8)
    return save_and_load_image(tmp_dir, "tree_contact_shadow.png", rgba, colorspace="sRGB")


def make_ribbon_textures(tmp_dir: Path) -> Tuple[bpy.types.Image, bpy.types.Image]:
    """256x4 horizontal UV strip for gold-edged crimson velvet ribbon (exact UV.X match)."""
    w, h = 256, 4
    u = (np.arange(w, dtype=np.float32) + 0.5) / w
    d = np.abs(u - 0.5)
    t = np.clip((d - 0.420) / (0.442 - 0.420), 0.0, 1.0)
    t = t * t * (3.0 - 2.0 * t)
    crimson_lin = np.array([0.19, 0.006, 0.016], dtype=np.float32)
    gold_lin = np.array([0.84, 0.62, 0.24], dtype=np.float32)
    rgb_lin = crimson_lin[None, :] * (1.0 - t[:, None]) + gold_lin[None, :] * t[:, None]
    rgb_srgb = np.clip(np.round(linear_to_srgb(rgb_lin) * 255.0), 0, 255).astype(np.uint8)
    albedo = np.broadcast_to(rgb_srgb[None, :, :], (h, w, 3)).copy()

    rough = 0.84 * (1.0 - t) + 0.20 * t
    metal = 0.0 * (1.0 - t) + 0.98 * t
    orm = np.zeros((h, w, 3), dtype=np.uint8)
    orm[:, :, 0] = 255
    orm[:, :, 1] = np.clip(np.round(rough * 255.0), 0, 255).astype(np.uint8)[None, :]
    orm[:, :, 2] = np.clip(np.round(metal * 255.0), 0, 255).astype(np.uint8)[None, :]

    return (
        save_and_load_image(tmp_dir, "ribbon_gold_edge_albedo.png", albedo, colorspace="sRGB"),
        save_and_load_image(tmp_dir, "ribbon_gold_edge_orm.png", orm, colorspace="Non-Color"),
    )


def make_pinecone_texture(tmp_dir: Path) -> bpy.types.Image:
    """4x128 vertical UV strip for frosted pinecone ColorRamp (UV.Y = 0 bottom, 1 top)."""
    w, h = 4, 128
    # Row 0 is top (V = 1.0)
    v = np.linspace(1.0, 0.0, h, dtype=np.float32)
    stops_p = np.array([0.0, 0.72, 0.84, 0.92, 1.0], dtype=np.float32)
    stops_c = np.array([
        [0.06, 0.028, 0.012],
        [0.24, 0.12, 0.052],
        [0.34, 0.19, 0.095],
        [0.80, 0.84, 0.88],
        [0.82, 0.86, 0.90],
    ], dtype=np.float32)
    rgb_lin = np.stack([np.interp(v, stops_p, stops_c[:, k]) for k in range(3)], axis=-1)
    rgb_srgb = np.clip(np.round(linear_to_srgb(rgb_lin) * 255.0), 0, 255).astype(np.uint8)
    img = np.broadcast_to(rgb_srgb[:, None, :], (h, w, 3)).copy()
    return save_and_load_image(tmp_dir, "pinecone_frosted_albedo.png", img, colorspace="sRGB")


def make_seagrass_textures(tmp_dir: Path, size: int = 256) -> Tuple[bpy.types.Image, bpy.types.Image]:
    """Seamless braided seagrass albedo + normal map."""
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32) / size
    # Braided diagonal weave pattern
    row = np.floor(yy * 16.0)
    sign = np.where((row % 2) == 0, 1.0, -1.0)
    phase = 2.0 * math.pi * (xx * 24.0 + yy * 16.0 * sign)
    strand = 0.5 + 0.5 * np.sin(phase)
    band = 0.5 + 0.5 * np.sin(2.0 * math.pi * yy * 16.0)
    n = tileable_fbm(size, size, 16, 16, 3, seed=101)
    hmap = np.clip(0.55 * strand + 0.30 * band + 0.15 * n, 0.0, 1.0)
    c0 = np.array([0.14, 0.085, 0.038], dtype=np.float32)
    c1 = np.array([0.36, 0.23, 0.11], dtype=np.float32)
    rgb_lin = c0[None, None, :] * (1.0 - hmap[:, :, None]) + c1[None, None, :] * hmap[:, :, None]
    albedo = np.clip(np.round(linear_to_srgb(rgb_lin) * 255.0), 0, 255).astype(np.uint8)
    normal = height_to_normal_u8(hmap, strength=2.6, wrap=True)
    return (
        save_and_load_image(tmp_dir, "seagrass_albedo.jpg", albedo, colorspace="sRGB"),
        save_and_load_image(tmp_dir, "seagrass_normal.png", normal, colorspace="Non-Color"),
    )


def make_linen_normal(tmp_dir: Path, size: int = 256) -> bpy.types.Image:
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32) / size
    w1 = 0.5 + 0.5 * np.sin(2.0 * math.pi * xx * 48.0)
    w2 = 0.5 + 0.5 * np.sin(2.0 * math.pi * yy * 48.0)
    n = tileable_fbm(size, size, 8, 8, 3, seed=202)
    hmap = 0.35 * w1 + 0.35 * w2 + 0.30 * n
    return save_and_load_image(tmp_dir, "linen_normal.png", height_to_normal_u8(hmap, strength=1.2), colorspace="Non-Color")


def make_velvet_albedo(tmp_dir: Path, filename: str, c_dark: Tuple[float, ...], c_light: Tuple[float, ...], seed: int) -> bpy.types.Image:
    """Cohesive plush royal velvet albedo with subtle fine nap variation (no blotchy patches)."""
    size = 256
    f = tileable_fbm(size, size, 16, 16, 3, seed=seed)
    f = np.clip((f - 0.30) / 0.40, 0.0, 1.0)
    c0 = np.array(c_dark, dtype=np.float32)
    c1 = np.array(c_light, dtype=np.float32)
    rgb_lin = c0[None, None, :] * (1.0 - f[:, :, None]) + c1[None, None, :] * f[:, :, None]
    u8 = np.clip(np.round(linear_to_srgb(rgb_lin) * 255.0), 0, 255).astype(np.uint8)
    return save_and_load_image(tmp_dir, filename, u8, colorspace="sRGB")


def make_hair_textures(tmp_dir: Path, size: int = 256) -> Tuple[bpy.types.Image, bpy.types.Image]:
    """Longitudinal silky hair fiber streaks (U across strand, V along strand)."""
    streaks = tileable_fbm(size, size, 4, 64, 3, seed=303)
    fine = tileable_value_noise(size, size, 8, 128, seed=304)
    hmap = np.clip(0.65 * streaks + 0.35 * fine, 0.0, 1.0)
    # Subtle root-to-tip tonal lift (top row = V=1 tip brightest, bottom row = V=0 root deeper silver)
    v = np.linspace(1.0, 0.62, size, dtype=np.float32)[:, None]
    val = np.clip((0.72 + 0.28 * hmap) * v, 0.0, 1.0)
    rgb_lin = np.stack([val * 0.99, val * 0.98, val * 0.96], axis=-1)
    albedo = np.clip(np.round(linear_to_srgb(rgb_lin) * 255.0), 0, 255).astype(np.uint8)
    normal = height_to_normal_u8(hmap, strength=3.0, wrap=True)
    return (
        save_and_load_image(tmp_dir, "santa_hair_albedo.jpg", albedo, colorspace="sRGB"),
        save_and_load_image(tmp_dir, "santa_hair_normal.png", normal, colorspace="Non-Color"),
    )


def make_fur_textures(tmp_dir: Path, size: int = 256) -> Tuple[bpy.types.Image, bpy.types.Image]:
    """Plush creamy-white shearling fleece albedo + puffy bump normal."""
    coarse = tileable_fbm(size, size, 12, 12, 4, seed=401)
    fine = tileable_value_noise(size, size, 48, 48, seed=402)
    hmap = np.clip(0.72 * coarse + 0.28 * fine, 0.0, 1.0)
    c0 = np.array([0.62, 0.59, 0.54], dtype=np.float32)
    c1 = np.array([0.88, 0.85, 0.80], dtype=np.float32)
    rgb_lin = c0[None, None, :] * (1.0 - hmap[:, :, None]) + c1[None, None, :] * hmap[:, :, None]
    albedo = np.clip(np.round(linear_to_srgb(rgb_lin) * 255.0), 0, 255).astype(np.uint8)
    normal = height_to_normal_u8(hmap, strength=3.4, wrap=True)
    return (
        save_and_load_image(tmp_dir, "santa_fur_albedo.jpg", albedo, colorspace="sRGB"),
        save_and_load_image(tmp_dir, "santa_fur_normal.png", normal, colorspace="Non-Color"),
    )


def make_opaque_fir_foliage_textures(
    tmp_dir: Path, size: int = 512
) -> Tuple[bpy.types.Image, bpy.types.Image, bpy.types.Image]:
    """Generate a single shared 100% OPAQUE 2-half Nordmann fir needle-cluster PBR atlas.

    - Left half  (UV u in [0.02, 0.48]): rich deep-to-fresh evergreen Nordmann fir needles
      fanning upward-outward from a slender tapered reddish-brown woody rachis.
    - Right half (UV u in [0.52, 0.98]): matching lush needles with delicate powdery
      silvery-white frost dusting along the needle tips and upper half.
    """
    ss = size * 2  # 2x supersampled (1024x1024 -> 512x512)
    half = ss // 2

    def render_half(frosted: bool, seed: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        rng = random.Random(seed)
        # Deep shadowed pine-needle under-bed (no black, no white, no transparency)
        alb_img = Image.new("RGB", (half, ss), (16, 42, 23))
        hgt_img = Image.new("L", (half, ss), 32)
        rgh_img = Image.new("L", (half, ss), 208)

        da = ImageDraw.Draw(alb_img)
        dh = ImageDraw.Draw(hgt_img)
        dr = ImageDraw.Draw(rgh_img)

        cx = half * 0.5

        def draw_needle(
            x0: float,
            y0: float,
            angle: float,
            length: float,
            width: float,
            rgb_base: Tuple[int, int, int],
            rgb_tip: Tuple[int, int, int],
            h_val: int,
            r_val: int,
        ) -> None:
            ca, sa = math.cos(angle), math.sin(angle)
            px, py = -sa, ca
            xm = x0 + ca * length * 0.56
            ym = y0 + sa * length * 0.56
            xt = x0 + ca * length
            yt = y0 + sa * length
            hw0 = width * 0.42
            hwm = width * 0.52
            poly_full = [
                (x0 - px * hw0, y0 - py * hw0),
                (xm - px * hwm, ym - py * hwm),
                (xt, yt),
                (xm + px * hwm, ym + py * hwm),
                (x0 + px * hw0, y0 + py * hw0),
            ]
            da.polygon(poly_full, fill=rgb_base)
            # Subtle brighter tip half for crisp directional needle read
            poly_tip = [
                (xm - px * (hwm * 0.78), ym - py * (hwm * 0.78)),
                (xt, yt),
                (xm + px * (hwm * 0.78), ym + py * (hwm * 0.78)),
            ]
            da.polygon(poly_tip, fill=rgb_tip)
            # Crisp central highlight spine line on glossy Nordmann fir needles
            hi = (
                min(255, int(rgb_tip[0] * 1.18 + 6)),
                min(255, int(rgb_tip[1] * 1.18 + 8)),
                min(255, int(rgb_tip[2] * 1.15 + 5)),
            )
            da.line([(x0 + ca * length * 0.18, y0 + sa * length * 0.18), (xt, yt)], fill=hi, width=max(1, int(width * 0.22)))
            dh.polygon(poly_full, fill=h_val)
            dh.line([(x0, y0), (xt, yt)], fill=min(255, h_val + 26), width=max(1, int(width * 0.34)))
            dr.polygon(poly_full, fill=r_val)

        # Layer 1: Dense dark interior shadow needles covering entire canvas edge-to-edge
        for _ in range(1150):
            side = -1.0 if rng.random() < 0.5 else 1.0
            v = rng.uniform(-0.08, 1.04)  # 0=base(bottom), 1=tip(top)
            y0 = (1.0 - v) * ss
            x_off = side * (rng.random() ** 1.15) * (half * 0.48)
            x0 = cx + x_off
            spread = math.radians(rng.uniform(22.0, 68.0)) * (0.48 + 0.52 * (1.0 - max(0.0, v)))
            angle = -math.pi * 0.5 + side * spread + math.radians(rng.uniform(-10.0, 10.0))
            length = rng.uniform(half * 0.18, half * 0.44)
            width = rng.uniform(4.2, 8.2)
            jit = rng.randint(-6, 8)
            rb = (max(8, 16 + jit), max(28, 52 + jit), max(12, 26 + jit))
            rt = (max(12, 24 + jit), max(38, 70 + jit), max(16, 34 + jit))
            draw_needle(x0, y0, angle, length, width, rb, rt, rng.randint(68, 118), rng.randint(142, 178))

        # Layer 2: Slender tapered reddish-brown woody rachis stem along center spine
        for k in range(18):
            t0 = k / 18.0
            t1 = (k + 1) / 18.0
            yy0 = (1.0 - t0 * 0.90) * ss
            yy1 = (1.0 - t1 * 0.90) * ss
            w_stem = max(3, int((1.0 - t0 * 0.72) * (half * 0.048)))
            da.line([(cx, yy0), (cx, yy1)], fill=(78, 48, 28), width=w_stem)
            dh.line([(cx, yy0), (cx, yy1)], fill=138, width=w_stem)
            dr.line([(cx, yy0), (cx, yy1)], fill=214, width=w_stem)

        # Layer 3: Rich lush mid-layer Nordmann fir needles (emerald + subtle blue-spruce hues)
        for _ in range(1350):
            side = -1.0 if rng.random() < 0.5 else 1.0
            v = rng.uniform(-0.04, 1.02)
            y0 = (1.0 - v) * ss
            # Concentrate along central rachis and feather outward across whole width
            x_frac = rng.random() ** 1.35
            x0 = cx + side * x_frac * (half * 0.44)
            spread = math.radians(rng.uniform(20.0, 62.0)) * (0.42 + 0.58 * (1.0 - 0.78 * max(0.0, v)))
            angle = -math.pi * 0.5 + side * spread + math.radians(rng.uniform(-9.0, 9.0))
            length = rng.uniform(half * 0.22, half * 0.50) * (1.06 - 0.30 * max(0.0, v))
            width = rng.uniform(4.5, 8.6)
            cool = rng.random()
            bright = 0.80 + 0.28 * max(0.0, v) + 0.12 * x_frac
            rb = (
                int(min(255, (16 + 10 * (1.0 - cool)) * bright)),
                int(min(255, (58 + 18 * cool) * bright)),
                int(min(255, (30 + 18 * cool) * bright)),
            )
            rt = (
                int(min(255, (28 + 16 * (1.0 - cool)) * bright)),
                int(min(255, (88 + 20 * cool) * bright)),
                int(min(255, (42 + 20 * cool) * bright)),
            )
            draw_needle(x0, y0, angle, length, width, rb, rt, rng.randint(128, 192), rng.randint(96, 134))

        # Layer 4: Vivid fresh sunlit outer needles + optional delicate silvery-white frost tips
        for _ in range(780):
            side = -1.0 if rng.random() < 0.5 else 1.0
            v = rng.uniform(0.02, 1.00)
            y0 = (1.0 - v) * ss
            x_frac = rng.random() ** 1.25
            x0 = cx + side * x_frac * (half * 0.42)
            spread = math.radians(rng.uniform(16.0, 56.0)) * (0.36 + 0.64 * (1.0 - 0.82 * v))
            angle = -math.pi * 0.5 + side * spread + math.radians(rng.uniform(-8.0, 8.0))
            length = rng.uniform(half * 0.20, half * 0.44) * (1.02 - 0.28 * v)
            width = rng.uniform(3.8, 7.2)
            bright = 0.88 + 0.24 * v + 0.12 * x_frac
            rb = (
                int(min(255, 30 * bright)),
                int(min(255, 90 * bright)),
                int(min(255, 44 * bright)),
            )
            rt = (
                int(min(255, 56 * bright)),
                int(min(255, 128 * bright)),
                int(min(255, 62 * bright)),
            )
            r_val = rng.randint(86, 120)
            if frosted and (v > 0.22 or x_frac > 0.36) and rng.random() < (0.38 + 0.52 * v):
                f_amt = rng.uniform(0.55, 0.92) * min(1.0, 0.52 + 0.65 * v)
                rt = (
                    int(rt[0] * (1.0 - f_amt) + 230 * f_amt),
                    int(rt[1] * (1.0 - f_amt) + 240 * f_amt),
                    int(rt[2] * (1.0 - f_amt) + 238 * f_amt),
                )
                r_val = int(r_val * (1.0 - f_amt) + 162 * f_amt)
            draw_needle(x0, y0, angle, length, width, rb, rt, rng.randint(188, 228), r_val)

        # Gentle specular/depth micro-blur on height for smooth tangent-space normals
        hgt_img = hgt_img.filter(ImageFilter.GaussianBlur(radius=0.8))
        return np.array(alb_img, dtype=np.uint8), np.array(hgt_img, dtype=np.uint8), np.array(rgh_img, dtype=np.uint8)

    alb_l, hgt_l, rgh_l = render_half(frosted=False, seed=SEED + 101)
    alb_r, hgt_r, rgh_r = render_half(frosted=True, seed=SEED + 101)

    alb = np.concatenate([alb_l, alb_r], axis=1)
    hgt = np.concatenate([hgt_l, hgt_r], axis=1)
    rgh = np.concatenate([rgh_l, rgh_r], axis=1)

    # Keep albedo crisp at 512x512 JPEG; downsample normal & rough to 256x256 PNG (~650 KB saved!)
    n_size = max(256, size // 2)
    alb_512 = np.array(Image.fromarray(alb, mode="RGB").resize((size, size), Image.Resampling.LANCZOS), dtype=np.uint8)
    hgt_n = np.array(Image.fromarray(hgt, mode="L").resize((n_size, n_size), Image.Resampling.LANCZOS), dtype=np.float32) / 255.0
    rgh_n = np.array(Image.fromarray(rgh, mode="L").resize((n_size, n_size), Image.Resampling.LANCZOS), dtype=np.uint8)
    nrm_n = height_to_normal_u8(hgt_n, strength=2.4, wrap=False)

    # Subtle vertical darkening near base + 1.12x lift so needles stay vibrant in dim MR passthrough
    vy = np.linspace(1.18, 0.90, size, dtype=np.float32)[:, None, None]
    alb_lin = np.clip(srgb_to_linear(alb_512.astype(np.float32) / 255.0) * vy, 0.0, 1.0)
    alb_512 = np.clip(np.round(linear_to_srgb(alb_lin) * 255.0), 0, 255).astype(np.uint8)

    return (
        save_and_load_image(tmp_dir, "fir_foliage_atlas_albedo.jpg", alb_512, "sRGB", jpeg_quality=90),
        save_and_load_image(tmp_dir, "fir_foliage_atlas_normal.png", nrm_n, "Non-Color"),
        save_and_load_image(tmp_dir, "fir_foliage_atlas_rough.png", rgh_n, "Non-Color"),
    )


# ---------------------------------------------------------------------------
# Tree-Specific Geometry Optimizers
# ---------------------------------------------------------------------------

def _append_serrated_fir_shoot(
    bm: bmesh.types.BMesh,
    uv_layer,
    col_layer,
    origin: Vector,
    fwd: Vector,
    right: Vector,
    up: Vector,
    length: float,
    width: float,
    v_fold: float,
    arch: float,
    tip_lift: float,
    u_min: float,
    u_max: float,
    c_base: Tuple[float, float, float],
    c_mid: Tuple[float, float, float],
    c_tip: Tuple[float, float, float],
    lobes: int = 2,
    flip_u: bool = False,
    rng: Optional[random.Random] = None,
) -> None:
    """Append a crisp 100% opaque V-folded, forward-serrated 3D Nordmann fir shoot.

    - lobes=2: 8 triangles (twin bold forward-swept needle-tuft teeth/side + pointed tip).
    - lobes=3: 12 triangles (triple forward-swept teeth/side + pointed tip, for crown spire).
    """
    half_w = width * 0.5
    u_mid = 0.5 * (u_min + u_max)
    v_pad_min, v_pad_max = 0.02, 0.98

    def pt_uv_col(xn: float, v: float):
        z_curve = length * (arch * v * (1.0 - v) + tip_lift * v * v)
        z_cup = abs(xn) * half_w * v_fold * (0.42 + 0.58 * v)
        p = origin + fwd * (v * length) + right * (xn * half_w) + up * (z_curve + z_cup)
        u_raw = 0.5 + xn * 0.5
        if flip_u:
            u_raw = 1.0 - u_raw
        u = u_min + (u_max - u_min) * max(0.0, min(1.0, u_raw))
        vv = v_pad_min + (v_pad_max - v_pad_min) * max(0.0, min(1.0, v))
        if v < 0.5:
            t = v * 2.0
            cr = c_base[0] * (1.0 - t) + c_mid[0] * t
            cg = c_base[1] * (1.0 - t) + c_mid[1] * t
            cb = c_base[2] * (1.0 - t) + c_mid[2] * t
        else:
            t = (v - 0.5) * 2.0
            cr = c_mid[0] * (1.0 - t) + c_tip[0] * t
            cg = c_mid[1] * (1.0 - t) + c_tip[1] * t
            cb = c_mid[2] * (1.0 - t) + c_tip[2] * t
        # Subtle micro-AO: slightly deeper along central spine crease, brighter at outer needle tips
        edge_lift = 0.88 + 0.16 * abs(xn)
        col = (min(1.0, cr * edge_lift), min(1.0, cg * edge_lift), min(1.0, cb * edge_lift), 1.0)
        return bm.verts.new(p), (u, vv), col

    def add_tri(a, b, c):
        va, uva, ca = a
        vb, uvb, cb = b
        vc, uvc, cc = c
        try:
            f = bm.faces.new((va, vb, vc))
            f.smooth = True
            f.loops[0][uv_layer].uv = uva
            f.loops[1][uv_layer].uv = uvb
            f.loops[2][uv_layer].uv = uvc
            f.loops[0][col_layer] = ca
            f.loops[1][col_layer] = cb
            f.loops[2][col_layer] = cc
        except ValueError:
            pass

    j = (lambda lo, hi: rng.uniform(lo, hi)) if rng is not None else (lambda lo, hi: 0.5 * (lo + hi))

    if lobes == 1:
        # Ultra-crisp 4-tri slender tapered V-folded lancet pine shoot
        s0 = pt_uv_col(0.0, 0.00)
        s1 = pt_uv_col(0.0, 0.42)
        s2 = pt_uv_col(0.0, 1.00)
        r1 = pt_uv_col(j(0.90, 1.08), j(0.30, 0.40))
        l1 = pt_uv_col(-j(0.90, 1.08), j(0.30, 0.40))
        add_tri(s0, r1, s1)
        add_tri(s1, r1, s2)
        add_tri(s0, s1, l1)
        add_tri(s1, s2, l1)
    elif lobes == 0:
        # 6-tri slender twin-shoulder V-folded bottlebrush pine shoot (adds taper elegance for hero center shoots)
        s0 = pt_uv_col(0.0, 0.00)
        s1 = pt_uv_col(0.0, 0.36)
        s2 = pt_uv_col(0.0, 0.72)
        s3 = pt_uv_col(0.0, 1.00)
        for side in (1.0, -1.0):
            e1 = pt_uv_col(side * j(0.92, 1.06), j(0.28, 0.35))
            e2 = pt_uv_col(side * j(0.62, 0.74), j(0.66, 0.73))
            if side > 0:
                add_tri(s0, e1, s1); add_tri(s1, e1, e2); add_tri(s1, e2, s2); add_tri(s2, e2, s3)
            else:
                add_tri(s0, s1, e1); add_tri(s1, e2, e1); add_tri(s1, s2, e2); add_tri(s2, s3, e2)
    elif lobes == 3:
        s0 = pt_uv_col(0.0, 0.00)
        s1 = pt_uv_col(0.0, 0.34)
        s2 = pt_uv_col(0.0, 0.68)
        s3 = pt_uv_col(0.0, 1.00)
        for side in (1.0, -1.0):
            t1 = pt_uv_col(side * j(0.84, 0.96), j(0.26, 0.31))
            n1 = pt_uv_col(side * j(0.36, 0.44), j(0.34, 0.38))
            t2 = pt_uv_col(side * j(0.92, 1.04), j(0.56, 0.61))
            n2 = pt_uv_col(side * j(0.36, 0.44), j(0.64, 0.68))
            t3 = pt_uv_col(side * j(0.62, 0.74), j(0.83, 0.88))
            if side > 0:
                add_tri(s0, t1, n1); add_tri(s0, n1, s1)
                add_tri(s1, n1, t2); add_tri(s1, t2, n2); add_tri(s1, n2, s2)
                add_tri(s2, n2, t3); add_tri(s2, t3, s3)
            else:
                add_tri(s0, n1, t1); add_tri(s0, s1, n1)
                add_tri(s1, t2, n1); add_tri(s1, n2, t2); add_tri(s1, s2, n2)
                add_tri(s2, t3, n2); add_tri(s2, s3, t3)
    else:
        s0 = pt_uv_col(0.0, 0.00)
        s1 = pt_uv_col(0.0, 0.48)
        s2 = pt_uv_col(0.0, 1.00)
        for side in (1.0, -1.0):
            t1 = pt_uv_col(side * j(0.92, 1.06), j(0.34, 0.41))
            n1 = pt_uv_col(side * j(0.36, 0.46), j(0.45, 0.50))
            t2 = pt_uv_col(side * j(0.68, 0.80), j(0.74, 0.81))
            if side > 0:
                add_tri(s0, t1, n1)
                add_tri(s0, n1, s1)
                add_tri(s1, n1, t2)
                add_tri(s1, t2, s2)
            else:
                add_tri(s0, n1, t1)
                add_tri(s0, s1, n1)
                add_tri(s1, t2, n1)
                add_tri(s1, s2, t2)


def _extract_sprig_frames(obj: bpy.types.Object, variant: str) -> List[dict]:
    """Extract 3D orthonormal frames, dimensions, and AO from 6-quad sprig cards in `real_christmas_tree.blend`."""
    mesh = obj.data
    n_polys = len(mesh.polygons)
    assert n_polys % 6 == 0, f"Expected 6 faces per sprig in {obj.name}, got {n_polys}"
    n_verts = len(mesh.vertices)
    n_loops = len(mesh.loops)

    verts_co = np.empty(n_verts * 3, dtype=np.float32)
    mesh.vertices.foreach_get("co", verts_co)
    verts_co = verts_co.reshape(n_verts, 3)

    loop_vi = np.empty(n_loops, dtype=np.int32)
    mesh.loops.foreach_get("vertex_index", loop_vi)

    uv_data = np.empty(n_loops * 2, dtype=np.float32)
    mesh.uv_layers["UVMap"].data.foreach_get("uv", uv_data)
    uv_data = uv_data.reshape(n_loops, 2)

    col_data = np.ones((n_loops, 4), dtype=np.float32)
    if "Col" in mesh.color_attributes:
        raw_c = np.empty(n_loops * 4, dtype=np.float32)
        mesh.color_attributes["Col"].data.foreach_get("color", raw_c)
        col_data = raw_c.reshape(n_loops, 4)

    poly_ls = np.empty(n_polys, dtype=np.int32)
    poly_lt = np.empty(n_polys, dtype=np.int32)
    mesh.polygons.foreach_get("loop_start", poly_ls)
    mesh.polygons.foreach_get("loop_total", poly_lt)

    bm = bmesh.new()
    bm.from_mesh(mesh)
    bm.faces.ensure_lookup_table()
    islands = [[f.index for f in isl] for isl in get_face_islands_bm(bm)]
    bm.free()

    frames = []
    for fids in islands:
        v_uv: Dict[int, Tuple[float, float]] = {}
        cols = []
        for fi in fids:
            ls, lt = int(poly_ls[fi]), int(poly_lt[fi])
            for li in range(ls, ls + lt):
                vi = int(loop_vi[li])
                v_uv[vi] = (float(uv_data[li, 0]), float(uv_data[li, 1]))
                cols.append(col_data[li, :3])

        def nearest(tu: float, tv: float) -> Vector:
            vi = min(v_uv.keys(), key=lambda k: (v_uv[k][0] - tu) ** 2 + (v_uv[k][1] - tv) ** 2)
            c = verts_co[vi]
            return Vector((float(c[0]), float(c[1]), float(c[2])))

        p_base = nearest(0.5, 0.0)
        p_mid = nearest(0.5, 0.50)
        p_tip = nearest(0.5, 1.0)
        p_left = nearest(0.0, 0.50)
        p_right = nearest(1.0, 0.50)

        chord = p_tip - p_base
        length = chord.length
        if length < 1e-4:
            continue
        fwd = chord / length
        span = p_right - p_left
        width = span.length
        if width < 1e-4:
            continue
        right = span - fwd * span.dot(fwd)
        if right.length < 1e-4:
            continue
        right.normalize()
        up = right.cross(fwd)
        if up.length < 1e-4:
            continue
        up.normalize()
        # Keep frame right-handed with up generally pointing toward +Z when not intentionally inverted
        if variant != "deep" and up.z < -0.25:
            up = -up
            right = -right

        # Recover arch displacement perpendicular to chord
        mid_dev = (p_mid - (p_base + chord * 0.5)).dot(up)
        arch = max(-0.12, min(0.24, (mid_dev / length) * 2.4))

        cen = (p_base + p_tip) * 0.5
        r = math.hypot(cen.x, cen.y)
        ang = math.atan2(cen.y, cen.x)
        ao_mean = float(np.mean(cols)) if cols else 0.8
        frames.append({
            "variant": variant,
            "origin": p_base,
            "fwd": fwd,
            "right": right,
            "up": up,
            "length": length,
            "width": width,
            "arch": arch,
            "cen": cen,
            "r": r,
            "ang": ang,
            "z": cen.z,
            "ao": ao_mean,
        })
    return frames


def build_opaque_botanical_foliage(
    n_deep: bpy.types.Object,
    n_fresh: bpy.types.Object,
    n_frost: bpy.types.Object,
    target_body_sprays: int = 560,
    target_crown_sprays: int = 38,
    target_core_sprays: int = 72,
) -> Tuple[bpy.types.Object, int]:
    """Replace 4,556 alpha-masked sprig cards with ~670 lush 100% OPAQUE 5-shoot feathery fir sprays.

    Each body spray consists of 5 slender, tapered, V-folded 4-tri conifer shoots (20 tris:
    1 center shoot + 2 lower sweeping lateral shoots + 2 upper lateral shoots) giving ~3,100+
    distinct needle-like 3D evergreen tips (NOT broad maple-like leaves and NOT giant cones!).
    All variants share 1 merged mesh and 1 OPAQUE material (1 draw call, 100% hardware Early-Z).
    """
    all_frames = (
        _extract_sprig_frames(n_deep, "deep")
        + _extract_sprig_frames(n_fresh, "fresh")
        + _extract_sprig_frames(n_frost, "frost")
    )
    rng = random.Random(SEED + 314)

    def env_r(z: float) -> float:
        t = max(0.0, min(1.0, (z - 0.22) / 1.66))
        return max(0.06, 0.72 * ((1.0 - t) ** 0.88))

    crown_pool = [f for f in all_frames if f["z"] > 1.70]
    body_pool = [f for f in all_frames if f["z"] <= 1.70]

    # 1. Crown leader spire (even stride across height, preserving slender feathery tip below star)
    crown_pool.sort(key=lambda f: (f["z"], f["ang"]))
    chosen_crown = []
    if crown_pool:
        n_c = min(len(crown_pool), target_crown_sprays)
        step = len(crown_pool) / float(n_c)
        for k in range(n_c):
            chosen_crown.append(crown_pool[min(len(crown_pool) - 1, int((k + 0.5) * step))])

    # 2. Dense inner trunk-hugging dark filler sprays (eliminates bare vertical center corridor)
    chosen_inner: List[dict] = []
    ga = math.pi * (3.0 - math.sqrt(5.0))
    for i in range(target_core_sprays):
        u = i / max(1.0, float(target_core_sprays - 1))
        z = 0.28 + u * 1.44
        az = i * ga + 0.37
        r_off = (0.025 + rng.uniform(0.0, 0.085)) * (1.0 - 0.68 * u)
        ca, sa = math.cos(az), math.sin(az)
        pitch = rng.uniform(-0.32, 0.14) - 0.12 * (1.0 - u)
        fwd = Vector((ca, sa, pitch)).normalized()
        right0 = fwd.cross(Vector((0.0, 0.0, 1.0))).normalized()
        up0 = right0.cross(fwd).normalized()
        roll = math.radians(rng.uniform(-32.0, 32.0))
        cr, sr = math.cos(roll), math.sin(roll)
        right = right0 * cr + up0 * sr
        up = -right0 * sr + up0 * cr
        L = (0.30 * (1.0 - 0.62 * u)) * rng.uniform(0.90, 1.16)
        chosen_inner.append({
            "variant": "deep",
            "origin": Vector((ca * r_off, sa * r_off, z)),
            "fwd": fwd,
            "right": right,
            "up": up,
            "length": L,
            "width": L * 0.92,
            "arch": 0.10,
            "cen": Vector((ca * (r_off + L * 0.4), sa * (r_off + L * 0.4), z)),
            "r": r_off + L * 0.3,
            "ang": az,
            "z": z,
            "ao": 0.45,
        })

    # 3. Stratified mid & outer whorl body sprays across height (dz=0.11m) x 12 azimuth sectors
    bins: Dict[Tuple[int, int], List[dict]] = defaultdict(list)
    for f in body_pool:
        zb = int(f["z"] / 0.11)
        ab = int(((f["ang"] + math.pi) / (2.0 * math.pi)) * 12.0) % 12
        bins[(zb, ab)].append(f)

    rem_total = sum(len(v) for v in bins.values())
    chosen_body: List[dict] = []
    chosen_ids = set()

    for key in sorted(bins.keys()):
        items = bins[key]
        items.sort(key=lambda f: (-f["r"], f["z"]))
        quota = max(1, int(round(target_body_sprays * len(items) / max(rem_total, 1))))
        quota = min(quota, len(items))
        n_outer = max(1, int(math.ceil(quota * 0.34)))
        pick = items[:n_outer]
        rest = items[n_outer:]
        need = quota - len(pick)
        if need > 0 and rest:
            step = len(rest) / float(need)
            for k in range(need):
                pick.append(rest[min(len(rest) - 1, int((k + 0.5) * step))])
        for f in pick:
            if id(f) not in chosen_ids:
                chosen_ids.add(id(f))
                chosen_body.append(f)

    if len(chosen_body) > target_body_sprays:
        chosen_body.sort(key=lambda f: f["r"])
        chosen_body = chosen_body[len(chosen_body) - target_body_sprays :]
    elif len(chosen_body) < target_body_sprays:
        leftover = [f for f in body_pool if id(f) not in chosen_ids]
        leftover.sort(key=lambda f: -f["r"])
        chosen_body.extend(leftover[: target_body_sprays - len(chosen_body)])

    bm = bmesh.new()
    uv_l = bm.loops.layers.uv.new("UVMap")
    col_l = bm.loops.layers.color.new("Col")

    def variant_colors(variant: str, rf: float, is_inner: bool):
        ao_r = 0.52 + 0.48 * max(0.0, min(1.0, rf))
        if is_inner:
            return (
                (0.38, 0.48, 0.42),
                (0.48, 0.60, 0.52),
                (0.60, 0.72, 0.62),
            )
        if variant == "deep":
            return (
                (0.42 * ao_r, 0.52 * ao_r, 0.46 * ao_r),
                (0.62 * ao_r, 0.74 * ao_r, 0.66 * ao_r),
                (0.80 * ao_r, 0.90 * ao_r, 0.80 * ao_r),
            )
        if variant == "frost":
            return (
                (0.76 * ao_r, 0.86 * ao_r, 0.84 * ao_r),
                (0.92, 0.98, 0.96),
                (1.00, 1.00, 1.00),
            )
        tint_g = rng.uniform(0.94, 1.04)
        tint_c = rng.uniform(0.92, 1.06)
        return (
            (min(1.0, 0.64 * ao_r), min(1.0, 0.80 * ao_r * tint_g), min(1.0, 0.68 * ao_r * tint_c)),
            (min(1.0, 0.82), min(1.0, 0.94 * tint_g), min(1.0, 0.84 * tint_c)),
            (min(1.0, 0.96), 1.00, min(1.0, 0.92 * tint_c)),
        )

    def spawn_shoot_angled(base_p, fwd, right, up, yaw_deg, pitch_deg, roll_deg, length, width, v_fold, arch, tip_lift, u_min, u_max, c_base, c_mid, c_tip, lobes=1):
        yw = math.radians(yaw_deg)
        pi = math.radians(pitch_deg)
        rl = math.radians(roll_deg)
        lfwd = (fwd * math.cos(yw) + right * math.sin(yw) + up * math.sin(pi)).normalized()
        lr0 = lfwd.cross(up)
        if lr0.length < 1e-4:
            lr0 = lfwd.cross(Vector((0.0, 0.0, 1.0)))
        if lr0.length < 1e-4:
            return
        lr0.normalize()
        lu0 = lr0.cross(lfwd).normalized()
        cr, sr = math.cos(rl), math.sin(rl)
        lright = lr0 * cr + lu0 * sr
        lup = -lr0 * sr + lu0 * cr
        _append_serrated_fir_shoot(
            bm, uv_l, col_l, base_p - lfwd * (length * 0.06), lfwd, lright, lup,
            length, width, v_fold, arch, tip_lift,
            u_min, u_max, c_base, c_mid, c_tip, lobes=lobes, flip_u=(rng.random() < 0.5), rng=rng,
        )

    def spawn_feathery_spray(fr: dict, is_inner: bool = False, is_crown: bool = False) -> None:
        variant = fr["variant"]
        origin = fr["origin"]
        fwd = fr["fwd"].copy()
        right = fr["right"].copy()
        up = fr["up"].copy()
        z_frac = max(0.0, min(1.0, (fr["z"] - 0.25) / 1.55))
        rf = fr["r"] / env_r(fr["z"])

        # Gentle classic Nordmann fir horizontal-drooping bough sweep on lower & mid outer sprays
        if not is_crown and not is_inner and fr["z"] < 1.48:
            droop = -0.22 * (1.0 - z_frac)
            fwd.z = fwd.z * 0.62 + droop
            if fwd.length > 1e-4:
                fwd.normalize()
                right = right - fwd * right.dot(fwd)
                if right.length > 1e-4:
                    right.normalize()
                    up = right.cross(fwd).normalized()

        sc = 1.32 if is_inner else (1.18 if is_crown else (1.28 if variant == "deep" else 1.24))
        L = fr["length"] * sc
        # Slender needle-like shoot width (~0.30 of length) so tips read as feathery pine, never broad leaves!
        W = max(0.022, L * rng.uniform(0.28, 0.34))
        arch = max(0.04, min(0.16, fr["arch"] + 0.05))
        v_fold = rng.uniform(0.45, 0.72)  # crisp bristly V-fold bottlebrush loft
        tip_lift = rng.uniform(0.05, 0.14)
        u_min, u_max = (0.52, 0.98) if variant == "frost" else (0.02, 0.48)
        c_base, c_mid, c_tip = variant_colors(variant, rf, is_inner)
        base = origin - fwd * (L * 0.06)

        if is_crown:
            # 3 slender 4-tri shoots (12 tris): dainty bristly apex spire
            spawn_shoot_angled(base, fwd, right, up, 0.0, 0.0, 0.0, L * 1.05, W * 1.05, v_fold, arch, tip_lift, u_min, u_max, c_base, c_mid, c_tip, lobes=1)
            mid_p = base + fwd * (L * 0.24)
            spawn_shoot_angled(mid_p, fwd, right, up, -36.0, 8.0, -24.0, L * 0.72, W * 0.90, v_fold, arch, tip_lift, u_min, u_max, c_base, c_mid, c_tip, lobes=1)
            spawn_shoot_angled(mid_p, fwd, right, up, 36.0, 8.0, 24.0, L * 0.72, W * 0.90, v_fold, arch, tip_lift, u_min, u_max, c_base, c_mid, c_tip, lobes=1)
            return

        if is_inner:
            # 4 fuller dark overlapping shoots (16 tris) to densely pack the tree heart around trunk
            Wi = W * 1.45
            spawn_shoot_angled(base, fwd, right, up, 0.0, -4.0, 0.0, L * 1.02, Wi, v_fold * 0.9, arch, tip_lift * 0.5, u_min, u_max, c_base, c_mid, c_tip, lobes=1)
            p1 = base + fwd * (L * 0.18)
            spawn_shoot_angled(p1, fwd, right, up, -50.0, -2.0, -26.0, L * 0.86, Wi * 0.95, v_fold, arch, 0.04, u_min, u_max, c_base, c_mid, c_tip, lobes=1)
            spawn_shoot_angled(p1, fwd, right, up, 50.0, -2.0, 26.0, L * 0.86, Wi * 0.95, v_fold, arch, 0.04, u_min, u_max, c_base, c_mid, c_tip, lobes=1)
            spawn_shoot_angled(base + fwd * (L * 0.12), fwd, right, up, rng.uniform(-14, 14), 24.0, rng.uniform(-30, 30), L * 0.78, Wi * 0.90, v_fold, arch, 0.06, u_min, u_max, c_base, c_mid, c_tip, lobes=1)
            return

        # Standard lush 5-shoot pinnate Nordmann fir spray (5 x 4 = 20 tris):
        # 1. Central slender leader shoot
        spawn_shoot_angled(base, fwd, right, up, 0.0, 2.0, 0.0, L, W * 1.05, v_fold, arch, tip_lift, u_min, u_max, c_base, c_mid, c_tip, lobes=1)
        # 2-3. Lower wide sweeping lateral shoots (v=0.14)
        p_low = base + fwd * (L * 0.14) + up * (L * arch * 0.12)
        for side in (-1.0, 1.0):
            spawn_shoot_angled(
                p_low, fwd, right, up,
                side * rng.uniform(46.0, 58.0), rng.uniform(0.0, 10.0), side * rng.uniform(22.0, 38.0),
                L * rng.uniform(0.76, 0.88), W * rng.uniform(0.92, 1.08),
                v_fold * 1.05, arch * 0.85, tip_lift, u_min, u_max, c_base, c_mid, c_tip, lobes=1,
            )
        # 4-5. Upper forward-swept feathered lateral shoots (v=0.44)
        p_hi = base + fwd * (L * 0.44) + up * (L * (arch * 0.24 + tip_lift * 0.18))
        for side in (-1.0, 1.0):
            spawn_shoot_angled(
                p_hi, fwd, right, up,
                side * rng.uniform(28.0, 40.0), rng.uniform(6.0, 18.0), side * rng.uniform(14.0, 30.0),
                L * rng.uniform(0.56, 0.68), W * rng.uniform(0.84, 0.98),
                v_fold * 1.15, arch * 0.80, tip_lift * 1.1, u_min, u_max, c_mid, c_mid, c_tip, lobes=1,
            )

    for fr in chosen_inner:
        spawn_feathery_spray(fr, is_inner=True, is_crown=False)
    for fr in chosen_body:
        spawn_feathery_spray(fr, is_inner=False, is_crown=False)
    for fr in chosen_crown:
        spawn_feathery_spray(fr, is_inner=False, is_crown=True)

    nm = bpy.data.meshes.new("Tree_Needles_rt")
    bm.to_mesh(nm)
    bm.free()

    # Smooth shading + volumetric outward-upward blended normals so tiers read soft & lush
    n_polys = len(nm.polygons)
    nm.polygons.foreach_set("use_smooth", [True] * n_polys)
    nm.update()
    radial_w = 0.52
    norms = []
    for lp in nm.loops:
        co = nm.vertices[lp.vertex_index].co
        out = Vector((co.x, co.y, 0.0))
        r = out.length
        out = ((out / r) * 0.82 + Vector((0.0, 0.0, 0.57))).normalized() if r > 1e-4 else Vector((0.0, 0.0, 1.0))
        vn = nm.vertices[lp.vertex_index].normal
        if vn.length < 1e-5:
            vn = out
        norms.append(vn.lerp(out, radial_w).normalized())
    nm.normals_split_custom_set(norms)
    nm.update()

    old_m = n_deep.data
    n_deep.name = "Tree_Needles"
    n_deep.data = nm
    if old_m.users == 0:
        bpy.data.meshes.remove(old_m)

    for extra in (n_fresh, n_frost):
        em = extra.data
        bpy.data.objects.remove(extra, do_unlink=True)
        if em and em.users == 0:
            bpy.data.meshes.remove(em)

    total_sprays = len(chosen_body) + len(chosen_inner) + len(chosen_crown)
    print(f"  [foliage] opaque 5-shoot feathery sprays: body={len(chosen_body)}, inner={len(chosen_inner)}, crown={len(chosen_crown)}, tris={tri_count(nm)}")
    return n_deep, total_sprays

def curate_sprig_cards(
    obj: bpy.types.Object,
    target_sprigs: int,
    scale_factor: float = 1.13,
    vcol_lift: float = 0.26,
) -> int:
    """Stratified spatial-angular pruning of 6-quad V-folded sprig cards.

    Preserves crown apex, extreme outer radial silhouette, exact UVs, exact
    custom normals, and lifts baked vertex-color AO to compensate for removing
    Cycles Translucent BSDF / GI bounce lighting.
    """
    mesh = obj.data
    n_polys = len(mesh.polygons)
    assert n_polys % 6 == 0, f"Expected 6 faces per sprig in {obj.name}, got {n_polys}"
    n_sprigs = n_polys // 6
    n_verts = len(mesh.vertices)
    n_loops = len(mesh.loops)

    verts_co = np.empty(n_verts * 3, dtype=np.float32)
    mesh.vertices.foreach_get("co", verts_co)
    verts_co = verts_co.reshape(n_verts, 3)

    loop_vi = np.empty(n_loops, dtype=np.int32)
    mesh.loops.foreach_get("vertex_index", loop_vi)

    uv_data = np.empty(n_loops * 2, dtype=np.float32)
    mesh.uv_layers["UVMap"].data.foreach_get("uv", uv_data)
    uv_data = uv_data.reshape(n_loops, 2)

    cn_data = np.empty(n_loops * 3, dtype=np.float32)
    mesh.corner_normals.foreach_get("vector", cn_data)
    cn_data = cn_data.reshape(n_loops, 3)

    col_data = np.ones((n_loops, 4), dtype=np.float32)
    if "Col" in mesh.color_attributes:
        raw_c = np.empty(n_loops * 4, dtype=np.float32)
        mesh.color_attributes["Col"].data.foreach_get("color", raw_c)
        col_data = raw_c.reshape(n_loops, 4)

    # Group faces by sprig (verify contiguous 6-quad chunks via connected components if needed)
    bm = bmesh.new()
    bm.from_mesh(mesh)
    bm.faces.ensure_lookup_table()
    islands = get_face_islands_bm(bm)
    island_face_indices = [[f.index for f in isl] for isl in islands]
    bm.free()

    poly_loop_start = np.empty(n_polys, dtype=np.int32)
    poly_loop_total = np.empty(n_polys, dtype=np.int32)
    mesh.polygons.foreach_get("loop_start", poly_loop_start)
    mesh.polygons.foreach_get("loop_total", poly_loop_total)

    # Compute centroid, root (u~0.5, v~0), radius, angle, z per island
    meta = []
    for idx, fids in enumerate(island_face_indices):
        vis = set()
        root_vi = None
        best_d = 1e9
        for fi in fids:
            ls, lt = poly_loop_start[fi], poly_loop_total[fi]
            for li in range(ls, ls + lt):
                vi = int(loop_vi[li])
                vis.add(vi)
                du = uv_data[li, 0] - 0.5
                dv = uv_data[li, 1] - 0.0
                d = du * du + dv * dv
                if d < best_d:
                    best_d = d
                    root_vi = vi
        vis_list = sorted(vis)
        pts = verts_co[vis_list]
        cen = pts.mean(axis=0)
        r = float(math.hypot(cen[0], cen[1]))
        ang = float(math.atan2(cen[1], cen[0]))
        z = float(cen[2])
        meta.append((idx, vis_list, fids, root_vi, r, ang, z))

    actual_n = len(meta)
    keep_target = min(actual_n, target_sprigs)
    if keep_target >= actual_n:
        keep_ids = set(range(actual_n))
    else:
        # Bin by height (dz=0.14m) and azimuth (8 sectors)
        bins = defaultdict(list)
        keep_ids = set()
        for m in meta:
            idx, _, _, _, r, ang, z = m
            # Always keep crown-top sprigs so silhouette tip stays sharp & full
            if z > 1.76:
                keep_ids.add(idx)
                continue
            zb = int(z / 0.14)
            ab = int(((ang + math.pi) / (2.0 * math.pi)) * 8.0) % 8
            bins[(zb, ab)].append(m)

        rem_target = max(0, keep_target - len(keep_ids))
        rem_total = sum(len(v) for v in bins.values())
        rng = random.Random(SEED + hash(obj.name) % 10000)
        for key in sorted(bins.keys()):
            items = bins[key]
            # Sort outermost first so we keep silhouette & spread across inner-to-outer
            items.sort(key=lambda m: (-m[4], m[6]))
            quota = max(1, int(round(rem_target * len(items) / max(rem_total, 1))))
            quota = min(quota, len(items))
            # Always keep top 25% outermost silhouette in each bin
            n_outer = max(1, int(math.ceil(quota * 0.30)))
            chosen = items[:n_outer]
            rest = items[n_outer:]
            need = quota - len(chosen)
            if need > 0 and rest:
                # Even stride across remaining (outer -> inner)
                step = len(rest) / float(need)
                for k in range(need):
                    chosen.append(rest[min(len(rest) - 1, int((k + 0.5) * step))])
            for m in chosen:
                keep_ids.add(m[0])

        # Trim or top-up to exact keep_target
        if len(keep_ids) > keep_target:
            cands = [m for m in meta if m[0] in keep_ids and m[6] <= 1.76]
            cands.sort(key=lambda m: m[4])  # drop innermost extras first
            for m in cands[: len(keep_ids) - keep_target]:
                keep_ids.remove(m[0])
        elif len(keep_ids) < keep_target:
            cands = [m for m in meta if m[0] not in keep_ids]
            rng.shuffle(cands)
            cands.sort(key=lambda m: -m[4])
            for m in cands[: keep_target - len(keep_ids)]:
                keep_ids.add(m[0])

    # Build new mesh preserving exact custom normals, UVs, and lifted vertex color
    new_verts = []
    new_faces = []
    new_uvs = []
    new_cn = []
    new_cols = []
    for idx, vis_list, fids, root_vi, _, _, _ in meta:
        if idx not in keep_ids:
            continue
        root_co = verts_co[root_vi]
        vremap = {}
        for vi in vis_list:
            co = root_co + (verts_co[vi] - root_co) * scale_factor
            vremap[vi] = len(new_verts)
            new_verts.append((float(co[0]), float(co[1]), float(co[2])))
        for fi in fids:
            ls, lt = poly_loop_start[fi], poly_loop_total[fi]
            face_v = []
            for li in range(ls, ls + lt):
                vi = int(loop_vi[li])
                face_v.append(vremap[vi])
                new_uvs.append((float(uv_data[li, 0]), float(uv_data[li, 1])))
                n = cn_data[li]
                new_cn.append((float(n[0]), float(n[1]), float(n[2])))
                # Lift linear vertex AO so interior needles stay rich emerald without GI bounce
                c = col_data[li]
                lr = vcol_lift + (1.0 - vcol_lift) * float(c[0])
                lg = vcol_lift + (1.0 - vcol_lift) * float(c[1])
                lb = vcol_lift + (1.0 - vcol_lift) * float(c[2])
                new_cols.append((min(1.0, lr), min(1.0, lg), min(1.0, lb), 1.0))
            new_faces.append(face_v)

    nm = bpy.data.meshes.new(obj.name + "_rt")
    nm.from_pydata(new_verts, [], new_faces)
    uv_l = nm.uv_layers.new(name="UVMap")
    uv_l.data.foreach_set("uv", np.array(new_uvs, dtype=np.float32).ravel())
    ca = nm.color_attributes.new("Col", "FLOAT_COLOR", "CORNER")
    ca.data.foreach_set("color", np.array(new_cols, dtype=np.float32).ravel())
    nm.polygons.foreach_set("use_smooth", [True] * len(nm.polygons))
    nm.normals_split_custom_set(new_cn)
    nm.update()

    old = obj.data
    obj.data = nm
    if old.users == 0:
        bpy.data.meshes.remove(old)
    return len(keep_ids)


def prune_secondary_twigs(obj: bpy.types.Object, keep_frac: float = 0.62, dec_ratio: float = 0.30) -> None:
    bm = bmesh.new()
    bm.from_mesh(obj.data)
    islands = get_face_islands_bm(bm)
    scored = []
    for isl in islands:
        vs = {v for f in isl for v in f.verts}
        pts = np.array([list(v.co) for v in vs])
        ext = float(np.linalg.norm(pts.max(0) - pts.min(0)))
        r = float(math.hypot(pts[:, 0].mean(), pts[:, 1].mean()))
        scored.append((ext * 0.6 + r * 0.4, isl))
    scored.sort(key=lambda x: -x[0])
    keep_n = max(1, int(round(len(scored) * keep_frac)))
    drop_faces = []
    for _, isl in scored[keep_n:]:
        drop_faces.extend(isl)
    if drop_faces:
        bmesh.ops.delete(bm, geom=drop_faces, context="FACES")
    bm.to_mesh(obj.data)
    bm.free()
    decimate_object(obj, ratio=dec_ratio, delimit={"UV"})
    set_smooth(obj, True)


def optimize_baubles_and_caps(
    bauble_objs: Sequence[bpy.types.Object],
    caps_obj: bpy.types.Object,
) -> None:
    """Replace spherical baubles with crisp 64/80-tri icospheres; decimate elongated finials cleanly."""
    bauble_tops = []
    for bo in bauble_objs:
        bm_src = bmesh.new()
        bm_src.from_mesh(bo.data)
        islands = get_face_islands_bm(bm_src)

        bm_sph = bmesh.new()
        finial_faces_keep = []
        for isl in islands:
            vs = {v for f in isl for v in f.verts}
            pts = np.array([list(v.co) for v in vs], dtype=np.float64)
            mn, mx = pts.min(0), pts.max(0)
            ext = mx - mn
            cen = (mn + mx) * 0.5
            ar = float(ext.max() / max(ext.min(), 1e-5))
            bauble_tops.append((Vector((cen[0], cen[1], mx[2])), float(ext.min() * 0.5)))
            if ar <= 1.08:
                rad = float(ext.mean() * 0.5)
                if rad >= 0.036:
                    # Smooth 10x5 UV sphere (80 tris) for large hero baubles so close-up silhouettes stay round
                    ret = bmesh.ops.create_uvsphere(bm_sph, u_segments=10, v_segments=5, radius=rad, matrix=Matrix.Translation(cen))
                elif rad >= 0.026:
                    # Smooth 8x4 UV sphere (48 tris) for medium baubles
                    ret = bmesh.ops.create_uvsphere(bm_sph, u_segments=8, v_segments=4, radius=rad, matrix=Matrix.Translation(cen))
                else:
                    # Smooth 6x4 UV sphere (36 tris) for smaller baubles
                    ret = bmesh.ops.create_uvsphere(bm_sph, u_segments=6, v_segments=4, radius=rad, matrix=Matrix.Translation(cen))
                for v in ret["verts"]:
                    for f in v.link_faces:
                        f.smooth = True
            else:
                finial_faces_keep.extend(isl)

        # Build clean finials mesh by deleting spherical islands and decimating finials
        keep_set = set(finial_faces_keep)
        drop = [f for f in bm_src.faces if f not in keep_set]
        if drop:
            bmesh.ops.delete(bm_src, geom=drop, context="FACES")

        if len(bm_src.faces) > 0:
            tmp_m = bpy.data.meshes.new(bo.name + "_fin")
            bm_src.to_mesh(tmp_m)
            bm_src.free()
            tmp_o = bpy.data.objects.new(bo.name + "_fin", tmp_m)
            bpy.context.scene.collection.objects.link(tmp_o)
            decimate_object(tmp_o, ratio=0.10)
            bm_fin = bmesh.new()
            bm_fin.from_mesh(tmp_o.data)
            for f in bm_fin.faces:
                f.smooth = True
            # Merge into bm_sph
            vmap = {v: bm_sph.verts.new(v.co) for v in bm_fin.verts}
            for f in bm_fin.faces:
                try:
                    nf = bm_sph.faces.new([vmap[v] for v in f.verts])
                    nf.smooth = True
                except ValueError:
                    pass
            bm_fin.free()
            final_fin_m = tmp_o.data
            bpy.data.objects.remove(tmp_o, do_unlink=True)
            if final_fin_m and final_fin_m.users == 0:
                bpy.data.meshes.remove(final_fin_m)
        else:
            bm_src.free()

        bmesh.ops.recalc_face_normals(bm_sph, faces=bm_sph.faces)
        nm = bpy.data.meshes.new(bo.name + "_rt")
        bm_sph.to_mesh(nm)
        bm_sph.free()
        nm.polygons.foreach_set("use_smooth", [True] * len(nm.polygons))
        old = bo.data
        bo.data = nm
        if old.users == 0:
            bpy.data.meshes.remove(old)

    # Replace heavy Bauble_Caps_Hooks with crisp 5-sided open-bottom brass cap collars (10 tris each)
    bm_cap = bmesh.new()
    for top, rad in bauble_tops:
        cap_r = max(0.0045, rad * 0.22)
        cap_h = max(0.0055, rad * 0.24)
        mat = Matrix.Translation((top.x, top.y, top.z + cap_h * 0.25))
        ret = bmesh.ops.create_cone(
            bm_cap,
            cap_ends=False,
            segments=3,
            radius1=cap_r,
            radius2=cap_r * 0.72,
            depth=cap_h,
            matrix=mat,
        )
        for v in ret["verts"]:
            for f in v.link_faces:
                f.smooth = False
    bmesh.ops.recalc_face_normals(bm_cap, faces=bm_cap.faces)
    cm = bpy.data.meshes.new("Bauble_Caps_rt")
    bm_cap.to_mesh(cm)
    bm_cap.free()
    old_c = caps_obj.data
    caps_obj.data = cm
    if old_c.users == 0:
        bpy.data.meshes.remove(old_c)


def optimize_fairy_bulbs(bulbs_obj: bpy.types.Object) -> Tuple[int, List[bpy.types.Material]]:
    """Replace 360 high-poly bulbs (22.7k tris) with 360 smooth 10-tri 5-sided teardrops (3,600 tris).

    Assigns 3 warm golden-amber emissive materials (emissiveStrength = 2.2) via percentile split
    of original per-bulb warmth color.
    """
    bm_src = bmesh.new()
    bm_src.from_mesh(bulbs_obj.data)
    col_layer = bm_src.loops.layers.color.get("Col")
    islands = get_face_islands_bm(bm_src)

    # Create 2 rich warm golden-amber emissive materials (emissiveStrength = 2.2)
    m_amber = make_clean_material(
        "Mat_Fairy_Bulb_Amber",
        base_color=(1.0, 0.52, 0.12, 1.0),
        roughness=0.10,
        emission_color=(1.0, 0.34, 0.03),
        emission_strength=2.2,
    )
    m_gold = make_clean_material(
        "Mat_Fairy_Bulb_Gold",
        base_color=(1.0, 0.72, 0.28, 1.0),
        roughness=0.10,
        emission_color=(1.0, 0.54, 0.10),
        emission_strength=2.2,
    )
    mats = [m_amber, m_gold]

    g_vals = []
    bulb_meta = []
    for isl in islands:
        vs = {v for f in isl for v in f.verts}
        pts = np.array([list(v.co) for v in vs], dtype=np.float64)
        cen = pts.mean(0)
        ext = pts.max(0) - pts.min(0)
        gv = float(isl[0].loops[0][col_layer][1]) if col_layer is not None else 0.5
        g_vals.append(gv)
        bulb_meta.append((cen, ext, gv))
    bm_src.free()

    # Keep 175 spatially distributed bulbs as crisp 6-tri 3-sided emissive bipyramids (~1,050 tris)
    bulb_meta.sort(key=lambda b: (round(float(b[0][2]), 2), math.atan2(float(b[0][1]), float(b[0][0]))))
    target_bulbs = min(len(bulb_meta), 175)
    if target_bulbs < len(bulb_meta):
        step = len(bulb_meta) / float(target_bulbs)
        bulb_meta = [bulb_meta[min(len(bulb_meta) - 1, int((k + 0.5) * step))] for k in range(target_bulbs)]
    g_vals = [b[2] for b in bulb_meta]

    p50 = float(np.median(g_vals)) if g_vals else 0.5
    bm_out = bmesh.new()
    segs = 3
    rng = random.Random(SEED + 77)
    for cen, ext, gv in bulb_meta:
        r_xy = max(0.0048, float(min(ext[0], ext[1])) * 0.52)
        r_z = max(0.0056, float(ext[2]) * 0.56)
        mi = 0 if gv <= p50 else 1
        rot = Matrix.Rotation(rng.uniform(0, 2 * math.pi), 4, "Z") @ Matrix.Rotation(rng.uniform(-0.6, 0.6), 4, "X")
        xform = Matrix.Translation(cen) @ rot @ Matrix.Diagonal((r_xy, r_xy, r_z, 1.0))
        v_top = bm_out.verts.new(xform @ Vector((0, 0, 1.0)))
        v_bot = bm_out.verts.new(xform @ Vector((0, 0, -0.85)))
        ring = [
            bm_out.verts.new(xform @ Vector((math.cos(2 * math.pi * i / segs), math.sin(2 * math.pi * i / segs), -0.05)))
            for i in range(segs)
        ]
        for i in range(segs):
            inext = (i + 1) % segs
            f1 = bm_out.faces.new((v_top, ring[i], ring[inext]))
            f2 = bm_out.faces.new((v_bot, ring[inext], ring[i]))
            f1.smooth = True
            f2.smooth = True
            f1.material_index = mi
            f2.material_index = mi

    bmesh.ops.recalc_face_normals(bm_out, faces=bm_out.faces)
    nm = bpy.data.meshes.new("Fairy_Light_Bulbs_rt")
    bm_out.to_mesh(nm)
    bm_out.free()
    for m in mats:
        nm.materials.append(m)
    old = bulbs_obj.data
    bulbs_obj.data = nm
    if old.users == 0:
        bpy.data.meshes.remove(old)
    return len(bulb_meta), mats


def optimize_pinecones(obj: bpy.types.Object) -> None:
    """Simplify each 4-quad pinecone scale into a single crisp diamond quad/2 tris -> ~2,000 tris."""
    bm_src = bmesh.new()
    bm_src.from_mesh(obj.data)
    uv_src = bm_src.loops.layers.uv.active
    islands = get_face_islands_bm(bm_src)

    bm_out = bmesh.new()
    uv_out = bm_out.loops.layers.uv.new("UVMap")
    for idx_isl, isl in enumerate(islands):
        # Keep every 4th Fibonacci scale and widen 1.55x so pinecones stay full at ~500 tris
        if idx_isl % 4 != 0:
            continue
        # Collect unique verts with their UV
        v_uv = {}
        for f in isl:
            for l in f.loops:
                v_uv[l.vert] = (l.vert.co.copy(), l[uv_src].uv.copy())
        items = list(v_uv.values())
        if len(items) < 3:
            continue
        # Pick 4 extreme UV corners: min V (base), max V (frosted tip), min U, max U
        p_base = min(items, key=lambda x: x[1].y)
        p_tip = max(items, key=lambda x: x[1].y)
        p_left = min(items, key=lambda x: x[1].x + abs(x[1].y - 0.5) * 0.4)
        p_right = max(items, key=lambda x: x[1].x - abs(x[1].y - 0.5) * 0.4)
        cen = (p_base[0] + p_tip[0] + p_left[0] + p_right[0]) * 0.25
        pts = [(cen + (co - cen) * 1.40, uv) for co, uv in (p_base, p_right, p_tip, p_left)]
        # Avoid degenerate faces
        if len({tuple(round(c, 5) for c in p[0]) for p in pts}) < 3:
            continue
        uniq = []
        seen = set()
        for co, uv in pts:
            k = (round(co.x, 5), round(co.y, 5), round(co.z, 5))
            if k not in seen:
                seen.add(k)
                uniq.append((co, uv))
        if len(uniq) < 3:
            continue
        vs = [bm_out.verts.new(co) for co, _ in uniq]
        try:
            nf = bm_out.faces.new(vs)
            nf.smooth = False
            for l, (_, uv) in zip(nf.loops, uniq):
                l[uv_out].uv = uv
        except ValueError:
            pass
    bm_src.free()
    nm = bpy.data.meshes.new("Pinecones_rt")
    bm_out.to_mesh(nm)
    bm_out.free()
    old = obj.data
    obj.data = nm
    if old.users == 0:
        bpy.data.meshes.remove(old)


def create_contact_shadow_disc(radius: float = 0.95, z: float = 0.002, segs: int = 48) -> bpy.types.Object:
    bm = bmesh.new()
    uv_layer = bm.loops.layers.uv.new("UVMap")
    v_center = bm.verts.new((0.0, 0.0, z))
    ring = []
    for i in range(segs):
        a = 2.0 * math.pi * i / segs
        ring.append(bm.verts.new((math.cos(a) * radius, math.sin(a) * radius, z)))
    for i in range(segs):
        va = ring[i]
        vb = ring[(i + 1) % segs]
        f = bm.faces.new((v_center, va, vb))
        f.smooth = True
        for l in f.loops:
            co = l.vert.co
            l[uv_layer].uv = (co.x / (2.0 * radius) + 0.5, co.y / (2.0 * radius) + 0.5)
    bm.normal_update()
    m = bpy.data.meshes.new("Tree_Contact_Shadow_Mesh")
    bm.to_mesh(m)
    bm.free()
    obj = bpy.data.objects.new("Tree_Contact_Shadow", m)
    bpy.context.scene.collection.objects.link(obj)
    return obj


# ---------------------------------------------------------------------------
# Export 1: Real Nordmann Fir Christmas Tree (4 modular GLBs)
# ---------------------------------------------------------------------------

def export_christmas_tree(tmp_dir: Path) -> dict:
    print("\n" + "=" * 72)
    print("EXPORTING MODULAR REAL CHRISTMAS TREE")
    print("=" * 72)
    bpy.ops.wm.open_mainfile(filepath=str(TREE_BLEND))

    # Delete Studio objects (never exported)
    for col_name in ("Studio", "Tree_Interior_Lights"):
        col = bpy.data.collections.get(col_name)
        if col:
            for o in list(col.objects):
                bpy.data.objects.remove(o, do_unlink=True)

    # Bake world transforms on all remaining mesh objects
    for o in bpy.data.objects:
        if o.type == "MESH":
            bake_world_transform(o)

    # --- Build optimized textures ---
    # 1. Bark (256x256 JPEG albedo + normal + scalar roughness=0.88 for compact footprint)
    bark_alb_u8 = blender_image_to_rgba_u8(bpy.data.images["fir_bark_albedo.png"])[:, :, :3]
    bark_bmp_u8 = blender_image_to_rgba_u8(bpy.data.images["fir_bark_bump.png"])[:, :, 0]
    img_bark_alb = save_and_load_image(tmp_dir, "fir_bark_albedo.jpg", bark_alb_u8, "sRGB", (256, 256))
    bark_bmp_256 = np.array(Image.fromarray(bark_bmp_u8).resize((256, 256), Image.Resampling.LANCZOS), dtype=np.float32) / 255.0
    img_bark_nrm = save_and_load_image(tmp_dir, "fir_bark_normal.png", height_to_normal_u8(bark_bmp_256, 2.4), "Non-Color")

    mat_bark = make_clean_material(
        "Mat_Fir_Bark",
        metallic=0.0,
        roughness=0.88,
        base_tex=img_bark_alb,
        normal_tex=img_bark_nrm,
        normal_strength=0.85,
    )

    # 2. Single shared 100% OPAQUE 512x512 Nordmann fir needle-cluster atlas (zero MASK discard!)
    img_fol_alb, img_fol_nrm, img_fol_rgh = make_opaque_fir_foliage_textures(tmp_dir, size=512)
    mat_foliage = make_clean_material(
        "Mat_Fir_Foliage",
        metallic=0.0,
        roughness=1.0,
        base_tex=img_fol_alb,
        rough_tex=img_fol_rgh,
        normal_tex=img_fol_nrm,
        normal_strength=0.78,
        use_vcol=True,
        vcol_name="Col",
        alpha_mode="OPAQUE",
        double_sided=True,
        coat_weight=0.0,
        clamp_uv=True,
    )

    # 3. Base textures & materials
    img_shadow = make_contact_shadow_tex(tmp_dir, 256)
    img_sea_alb, img_sea_nrm = make_seagrass_textures(tmp_dir, 256)
    img_linen_nrm = make_linen_normal(tmp_dir, 256)

    mat_shadow = make_unlit_blend_material("Mat_Tree_Contact_Shadow", img_shadow, double_sided=False)
    mat_seagrass = make_clean_material(
        "Mat_Woven_Seagrass", roughness=0.82, base_tex=img_sea_alb, normal_tex=img_sea_nrm, normal_strength=0.75, use_vcol=True
    )
    mat_moss = make_clean_material("Mat_Forest_Moss", base_color=(0.048, 0.088, 0.025, 1.0), roughness=0.94)
    mat_skirt = make_clean_material(
        "Mat_Ivory_Linen_Skirt",
        base_color=(0.76, 0.70, 0.60, 1.0),
        roughness=0.88,
        normal_tex=img_linen_nrm,
        normal_strength=0.16,
        use_vcol=True,
    )
    mat_wrap_cream = make_clean_material("Mat_Wrap_Cream_Linen", base_color=(0.72, 0.65, 0.52, 1.0), roughness=0.80, normal_tex=img_linen_nrm, normal_strength=0.30)
    mat_wrap_forest = make_clean_material("Mat_Wrap_Forest_Green", base_color=(0.024, 0.11, 0.052, 1.0), roughness=0.72)
    mat_wrap_gold = make_clean_material("Mat_Wrap_Champagne_Foil", base_color=(0.76, 0.58, 0.27, 1.0), metallic=0.86, roughness=0.26)
    mat_wrap_burg = make_clean_material("Mat_Wrap_Burgundy_Velvet", base_color=(0.20, 0.012, 0.028, 1.0), roughness=0.80)
    mat_sat_crim = make_clean_material("Mat_Satin_Crimson", base_color=(0.28, 0.012, 0.028, 1.0), metallic=0.20, roughness=0.26)
    mat_sat_gold = make_clean_material("Mat_Satin_Champagne", base_color=(0.84, 0.65, 0.29, 1.0), metallic=0.74, roughness=0.22)
    mat_sat_emer = make_clean_material("Mat_Satin_Emerald", base_color=(0.018, 0.16, 0.078, 1.0), metallic=0.24, roughness=0.26)
    mat_sat_ivory = make_clean_material("Mat_Satin_Ivory", base_color=(0.80, 0.74, 0.62, 1.0), metallic=0.10, roughness=0.28)

    # 4. Decor textures & materials
    img_rib_alb, img_rib_orm = make_ribbon_textures(tmp_dir)
    img_pine_alb = make_pinecone_texture(tmp_dir)

    mat_brass = make_clean_material("Mat_Antique_Brass", base_color=(0.74, 0.54, 0.21, 1.0), metallic=0.98, roughness=0.22)
    mat_b_gold = make_clean_material("Mat_Bauble_Champagne_Gold", base_color=(0.82, 0.63, 0.32, 1.0), metallic=0.96, roughness=0.20, coat_weight=0.25, coat_roughness=0.03)
    mat_b_ruby = make_clean_material("Mat_Bauble_Ruby", base_color=(0.34, 0.012, 0.028, 1.0), metallic=0.35, roughness=0.07, coat_weight=1.0, coat_roughness=0.02)
    mat_b_bronze = make_clean_material("Mat_Bauble_Antique_Bronze", base_color=(0.46, 0.24, 0.10, 1.0), metallic=0.94, roughness=0.20, coat_weight=0.35, coat_roughness=0.03)
    mat_b_pearl = make_clean_material("Mat_Bauble_Pearl_Ivory", base_color=(0.84, 0.78, 0.68, 1.0), metallic=0.18, roughness=0.26, coat_weight=0.55, coat_roughness=0.07)
    mat_b_emerald = make_clean_material("Mat_Bauble_Emerald", base_color=(0.018, 0.20, 0.105, 1.0), metallic=0.52, roughness=0.08, coat_weight=1.0, coat_roughness=0.02)
    mat_ribbon = make_clean_material(
        "Mat_Velvet_Ribbon_Gold_Edge",
        metallic=1.0,
        roughness=1.0,
        base_tex=img_rib_alb,
        orm_tex=img_rib_orm,
        double_sided=True,
        clamp_uv=True,
    )
    mat_pinecone = make_clean_material(
        "Mat_Pinecone_Frosted", roughness=0.78, base_tex=img_pine_alb, double_sided=True, clamp_uv=True
    )

    # 5. Star materials
    mat_star_gold = make_clean_material(
        "Mat_Star_Gold",
        base_color=(0.90, 0.69, 0.28, 1.0),
        metallic=0.98,
        roughness=0.15,
        coat_weight=0.30,
        coat_roughness=0.03,
    )
    mat_star_core = make_clean_material(
        "Mat_Star_Core_Glow",
        base_color=(1.0, 0.78, 0.34, 1.0),
        roughness=0.10,
        emission_color=(1.0, 0.62, 0.16),
        emission_strength=2.4,
    )

    # --- Optimize & Export 1A: hero_tree_base.glb ---
    trunk = bpy.data.objects["Tree_Trunk"]
    collar = bpy.data.objects["Tree_Collar"]
    moss = bpy.data.objects["Collar_Moss"]
    skirt = bpy.data.objects["Tree_Skirt"]
    gifts = [
        ("Gifts_wrap_cream", mat_wrap_cream, True),
        ("Gifts_wrap_forest", mat_wrap_forest, False),
        ("Gifts_wrap_gold_foil", mat_wrap_gold, False),
        ("Gifts_wrap_burgundy", mat_wrap_burg, False),
    ]
    g_ribbons = [
        ("Gift_Ribbons_satin_crimson", mat_sat_crim, 0.14),
        ("Gift_Ribbons_satin_gold", mat_sat_gold, 0.14),
        ("Gift_Ribbons_satin_emerald", mat_sat_emer, 0.14),
        ("Gift_Ribbons_satin_ivory", mat_sat_ivory, 0.18),
    ]

    decimate_object(trunk, target_tris=320, delimit={"UV"})
    decimate_object(collar, target_tris=560)
    decimate_object(moss, target_tris=120)
    # Ground Tree_Collar cleanly at z >= 0.000
    for v in collar.data.vertices:
        if v.co.z < 0.0:
            v.co.z = 0.0
    collar.data.update()
    add_cylindrical_uvs(collar, scale_u=2.0, scale_v=1.5)
    set_smooth(collar, True)

    # Strip occluded underside faces of double-sheet skirt (Mat_Ivory_Linen_Skirt is doubleSided) to prevent
    # black decimation pinch creases and keep the ruffled linen silhouette silky & lean.
    bm_sk = bmesh.new()
    bm_sk.from_mesh(skirt.data)
    bm_sk.normal_update()
    under = [f for f in bm_sk.faces if f.normal.z < -0.25]
    if under and len(under) < len(bm_sk.faces) // 2 + len(bm_sk.faces) // 4:
        bmesh.ops.delete(bm_sk, geom=under, context="FACES")
    bmesh.ops.recalc_face_normals(bm_sk, faces=bm_sk.faces)
    bm_sk.to_mesh(skirt.data)
    bm_sk.free()
    skirt.data.update()
    decimate_object(skirt, target_tris=720)
    # Keep ruffled skirt cleanly above contact-shadow disc (z=0.001) and force smooth upward-biased normals
    for v in skirt.data.vertices:
        if v.co.z < 0.005:
            v.co.z = 0.005
    skirt.data.update()
    add_planar_top_uvs(skirt, radius=0.30)  # tiled linen
    set_smooth(skirt, True)

    assign_single_material(trunk, mat_bark)
    assign_single_material(collar, mat_seagrass)
    assign_single_material(moss, mat_moss)
    assign_single_material(skirt, mat_skirt)

    base_objs = [trunk, collar, moss, skirt]
    for gname, gmat, need_uv in gifts:
        go = bpy.data.objects[gname]
        if need_uv:
            add_box_uvs(go, scale=4.0)
        assign_single_material(go, gmat)
        base_objs.append(go)
    for rname, rmat, ratio in g_ribbons:
        ro = bpy.data.objects[rname]
        decimate_object(ro, ratio=ratio)
        set_smooth(ro, True)
        assign_single_material(ro, rmat)
        base_objs.append(ro)

    # Bake gentle AO onto collar & skirt (against collar, skirt, gifts, trunk)
    base_bvh = build_combined_bvh(base_objs)
    write_vertex_ao_color(collar, base_bvh, max_dist=0.12, min_ao=0.52, n_rays=16, strength=0.55)
    write_vertex_ao_color(skirt, base_bvh, max_dist=0.18, min_ao=0.50, n_rays=16, strength=0.60)
    del base_bvh

    shadow_disc = create_contact_shadow_disc(radius=0.95, z=0.001, segs=24)
    assign_single_material(shadow_disc, mat_shadow)
    base_objs.append(shadow_disc)

    export_objects_glb(base_objs, OUT_TREE_BASE)
    patch_glb(
        OUT_TREE_BASE,
        {
            "Mat_Tree_Contact_Shadow": {
                "alphaMode": "BLEND",
                "doubleSided": False,
                "unlit": True,
                "baseColorFactor": [0.0, 0.0, 0.0, 1.0],
            },
            "Mat_Woven_Seagrass": {"doubleSided": False},
            "Mat_Ivory_Linen_Skirt": {"doubleSided": True},
        },
        clamp_samplers_for_mats=["Mat_Tree_Contact_Shadow"],
    )

    # --- Optimize & Export 1B: hero_tree_foliage.glb (100% OPAQUE, 2 draw calls!) ---
    prim = bpy.data.objects["Primary_Branches"]
    sec = bpy.data.objects["Secondary_Twigs"]
    decimate_object(prim, target_tris=580, delimit={"UV"})
    set_smooth(prim, True)
    prune_secondary_twigs(sec, keep_frac=0.14, dec_ratio=0.12)
    assign_single_material(prim, mat_bark)
    assign_single_material(sec, mat_bark)
    branches_list = merge_same_material_objects([prim, sec])
    branches_list[0].name = "Tree_Branches"

    n_deep = bpy.data.objects["Needles_Deep"]
    n_fresh = bpy.data.objects["Needles_Fresh"]
    n_frost = bpy.data.objects["Needles_Frost"]
    needles_obj, total_sprays = build_opaque_botanical_foliage(
        n_deep, n_fresh, n_frost, target_body_sprays=535, target_crown_sprays=38, target_core_sprays=74
    )
    assign_single_material(needles_obj, mat_foliage)

    foliage_objs = branches_list + [needles_obj]
    export_objects_glb(foliage_objs, OUT_TREE_FOLIAGE)
    patch_glb(
        OUT_TREE_FOLIAGE,
        {
            # Strictly OPAQUE (alphaMode omitted) + no clearcoat -> 100% Early-Z & guaranteed visible!
            "Mat_Fir_Foliage": {"doubleSided": True, "baseColorFactor": [1.0, 1.0, 1.0, 1.0]},
            "Mat_Fir_Bark": {"doubleSided": False},
        },
        clamp_samplers_for_mats=["Mat_Fir_Foliage"],
    )

    # --- Optimize & Export 1C: hero_tree_decor.glb ---
    bauble_pairs = [
        ("Baubles_Gold", mat_b_gold),
        ("Baubles_Ruby", mat_b_ruby),
        ("Baubles_Bronze", mat_b_bronze),
        ("Baubles_Pearl", mat_b_pearl),
        ("Baubles_Emerald", mat_b_emerald),
    ]
    bauble_objs = [bpy.data.objects[n] for n, _ in bauble_pairs]
    caps_obj = bpy.data.objects["Bauble_Caps_Hooks"]
    optimize_baubles_and_caps(bauble_objs, caps_obj)
    for bo, (_, bmat) in zip(bauble_objs, bauble_pairs):
        assign_single_material(bo, bmat)
    assign_single_material(caps_obj, mat_brass)

    ribbon_obj = bpy.data.objects["Velvet_Ribbon_Garlands"]
    decimate_object(ribbon_obj, target_tris=560, delimit={"UV"})
    set_smooth(ribbon_obj, True)
    assign_single_material(ribbon_obj, mat_ribbon)

    pine_obj = bpy.data.objects["Pinecones"]
    optimize_pinecones(pine_obj)
    assign_single_material(pine_obj, mat_pinecone)

    bulbs_obj = bpy.data.objects["Fairy_Light_Bulbs"]
    n_bulbs, _ = optimize_fairy_bulbs(bulbs_obj)
    print(f"  Optimized fairy bulbs: {n_bulbs} bulbs ({tri_count(bulbs_obj.data)} tris)")

    # Drop invisible Fairy_Light_Sockets & Fairy_Light_Wires
    decor_objs = bauble_objs + [caps_obj, ribbon_obj, pine_obj, bulbs_obj]
    export_objects_glb(decor_objs, OUT_TREE_DECOR)
    patch_glb(
        OUT_TREE_DECOR,
        {
            "Mat_Velvet_Ribbon_Gold_Edge": {"doubleSided": True},
            "Mat_Pinecone_Frosted": {"doubleSided": True},
            "Mat_Fairy_Bulb_Amber": {"emissiveStrength": 2.2, "emissiveFactor": [1.0, 0.34, 0.03]},
            "Mat_Fairy_Bulb_Gold": {"emissiveStrength": 2.2, "emissiveFactor": [1.0, 0.54, 0.10]},
        },
        clamp_samplers_for_mats=["Mat_Velvet_Ribbon_Gold_Edge", "Mat_Pinecone_Frosted"],
    )

    # --- Optimize & Export 1D: hero_tree_star.glb ---
    coil = bpy.data.objects["Star_Topper_Coil"]
    frame = bpy.data.objects["Star_Topper_Frame"]
    core = bpy.data.objects["Star_Topper_Core"]
    decimate_object(coil, target_tris=220)
    set_smooth(coil, True)
    assign_single_material(coil, mat_star_gold)
    assign_single_material(frame, mat_star_gold)
    assign_single_material(core, mat_star_core)

    # Exact star core centroid & frame bbox in Blender Z-up -> glTF Y-up (x, z, -y)
    core_pts = np.array([list(v.co) for v in core.data.vertices])
    core_cen_b = core_pts.mean(0)
    frame_pts = np.array([list(v.co) for v in frame.data.vertices])
    frame_cen_b = (frame_pts.min(0) + frame_pts.max(0)) * 0.5

    star_objs = merge_same_material_objects([coil, frame, core])

    export_objects_glb(star_objs, OUT_TREE_STAR)
    patch_glb(
        OUT_TREE_STAR,
        {
            "Mat_Star_Core_Glow": {"emissiveStrength": 2.4, "emissiveFactor": [1.0, 0.62, 0.16]},
        },
    )

    stats = {
        "base": glb_stats(OUT_TREE_BASE),
        "foliage": glb_stats(OUT_TREE_FOLIAGE),
        "decor": glb_stats(OUT_TREE_DECOR),
        "star": glb_stats(OUT_TREE_STAR),
        "sprigs_kept": total_sprays,
        "star_core_centroid_gltf": [float(core_cen_b[0]), float(core_cen_b[2]), float(-core_cen_b[1])],
        "star_frame_center_gltf": [float(frame_cen_b[0]), float(frame_cen_b[2]), float(-frame_cen_b[1])],
    }
    return stats


# ---------------------------------------------------------------------------
# Santa-Specific Geometry Optimizers
# ---------------------------------------------------------------------------

def resample_strand_tubes(
    obj: bpy.types.Object,
    target_strands: int,
    n_sides: int,
    n_rings: int,
    radius_mult: float = 1.20,
    prefer_front: bool = True,
    root_col: Tuple[float, float, float] = (0.58, 0.57, 0.56),
    tip_col: Tuple[float, float, float] = (1.0, 0.99, 0.96),
    seed: int = 1,
    bake_vcol: bool = True,
) -> int:
    """Resample UV-mapped curled tube strands into smooth tapered low-poly tubes.

    Preserves exact curl silhouette, smooth shading, UVMap, and strand_id vertex-color variation.
    """
    mesh = obj.data
    bm_src = bmesh.new()
    bm_src.from_mesh(mesh)
    uv_src = bm_src.loops.layers.uv.get("UVMap")
    sid_layer = bm_src.verts.layers.float.get("strand_id")
    islands = get_face_islands_bm(bm_src)

    parsed = []
    for idx, isl in enumerate(islands):
        v_uvs = defaultdict(list)
        for f in isl:
            for l in f.loops:
                if uv_src is not None:
                    v_uvs[l.vert].append(l[uv_src].uv.y)
                else:
                    v_uvs[l.vert].append(0.5)
        sid = 0.5
        if sid_layer is not None:
            sid = float(next(iter(v_uvs.keys()))[sid_layer])

        # Group vertices into V-rings
        ring_bins = defaultdict(list)
        for v, vs_list in v_uvs.items():
            vm = round(sum(vs_list) / len(vs_list), 2)
            ring_bins[vm].append(v.co.copy())
        sorted_vs = sorted(ring_bins.keys())
        if len(sorted_vs) < 2:
            continue
        centers = []
        radii = []
        for vk in sorted_vs:
            pts = ring_bins[vk]
            c = sum(pts, Vector((0, 0, 0))) / len(pts)
            r = sum((p - c).length for p in pts) / len(pts)
            centers.append(c)
            radii.append(r)

        # Compute arc length & front exposure score
        arc = 0.0
        for a, b in zip(centers[:-1], centers[1:]):
            arc += (b - a).length
        avg_r = sum(radii) / len(radii)
        mid = centers[len(centers) // 2]
        # Santa faces -Y in Blender
        front_bonus = (-mid.y) * 0.45 if prefer_front else 0.0
        parsed.append((idx, arc, avg_r, mid, front_bonus, centers, radii, sid))
    bm_src.free()

    actual_n = len(parsed)
    keep_n = min(actual_n, target_strands)
    if keep_n < actual_n:
        # Spatial bucketing so strands stay evenly distributed without bald patches
        bins = defaultdict(list)
        for item in parsed:
            mid = item[3]
            key = (int(mid.x / 0.045), int(mid.z / 0.055), int(mid.y / 0.055))
            bins[key].append(item)
        keep_ids = set()
        for key in sorted(bins.keys()):
            items = bins[key]
            items.sort(key=lambda x: -(x[1] * 0.65 + x[2] * 3.0 + x[4]))
            q = max(1, int(round(keep_n * len(items) / actual_n)))
            for it in items[:q]:
                keep_ids.add(it[0])
        if len(keep_ids) > keep_n:
            cands = [it for it in parsed if it[0] in keep_ids]
            cands.sort(key=lambda x: (x[1] * 0.65 + x[2] * 3.0 + x[4]))
            for it in cands[: len(keep_ids) - keep_n]:
                keep_ids.remove(it[0])
        elif len(keep_ids) < keep_n:
            cands = [it for it in parsed if it[0] not in keep_ids]
            cands.sort(key=lambda x: -(x[1] * 0.65 + x[2] * 3.0 + x[4]))
            for it in cands[: keep_n - len(keep_ids)]:
                keep_ids.add(it[0])
        kept = [it for it in parsed if it[0] in keep_ids]
    else:
        kept = parsed

    bm_out = bmesh.new()
    uv_out = bm_out.loops.layers.uv.new("UVMap")
    col_out = bm_out.loops.layers.float_color.new("Col") if bake_vcol else None
    rc = np.array(root_col, dtype=np.float32)
    tc = np.array(tip_col, dtype=np.float32)
    cool = np.array([0.82, 0.85, 0.90], dtype=np.float32)
    warm = np.array([1.0, 0.98, 0.93], dtype=np.float32)

    for _, _, _, _, _, centers, radii, sid in kept:
        m_src = len(centers)
        # Smooth Catmull-Rom centerline resampling along index [0 .. m_src-1]
        sc = []
        sr = []
        st = []
        for k in range(n_rings):
            t = k / float(max(n_rings - 1, 1))
            fidx = t * (m_src - 1)
            i1 = min(m_src - 1, int(math.floor(fidx)))
            i0 = max(0, i1 - 1)
            i2 = min(m_src - 1, i1 + 1)
            i3 = min(m_src - 1, i1 + 2)
            u = fidx - i1
            u2 = u * u
            u3 = u2 * u
            p0, p1, p2, p3 = centers[i0], centers[i1], centers[i2], centers[i3]
            pos = 0.5 * (
                (2.0 * p1)
                + (-p0 + p2) * u
                + (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * u2
                + (-p0 + 3.0 * p1 - 3.0 * p2 + p3) * u3
            )
            sc.append(pos)
            r_interp = radii[i1] * (1.0 - u) + radii[i2] * u
            # Gentle root and tip taper for organic wispy curls (avoid chunky slabs)
            if k == 0:
                r_interp *= 0.85
            elif k == n_rings - 1:
                r_interp *= 0.14
            sr.append(max(0.0004, min(0.0095, r_interp * radius_mult)))
            st.append(t)

        # Parallel-transport frame along centerline
        tangents = []
        for k in range(n_rings):
            if k == 0:
                tg = sc[1] - sc[0]
            elif k == n_rings - 1:
                tg = sc[-1] - sc[-2]
            else:
                tg = sc[k + 1] - sc[k - 1]
            if tg.length_squared < 1e-10:
                tg = Vector((0, 0, -1))
            else:
                tg.normalize()
            tangents.append(tg)

        ref = Vector((0, 0, 1)) if abs(tangents[0].z) < 0.9 else Vector((1, 0, 0))
        norm = ref.cross(tangents[0]).normalized()
        binorm = tangents[0].cross(norm).normalized()

        # Per-strand cool/warm tint from strand_id
        s_fac = max(0.0, min(1.0, sid))
        s_tint = cool * (1.0 - s_fac) + warm * s_fac

        rings_verts = []
        for k in range(n_rings):
            tg = tangents[k]
            if k > 0:
                rot = tangents[k - 1].rotation_difference(tg)
                norm = (rot @ norm).normalized()
                binorm = tg.cross(norm).normalized()
            rv = []
            for j in range(n_sides):
                ang = 2.0 * math.pi * j / n_sides
                off = (norm * math.cos(ang) + binorm * math.sin(ang)) * sr[k]
                rv.append(bm_out.verts.new(sc[k] + off))
            rings_verts.append(rv)

        for k in range(n_rings - 1):
            r0 = rings_verts[k]
            r1 = rings_verts[k + 1]
            v0_t, v1_t = st[k], st[k + 1]
            c0 = (rc * (1.0 - v0_t) + tc * v0_t) * s_tint
            c1 = (rc * (1.0 - v1_t) + tc * v1_t) * s_tint
            for j in range(n_sides):
                jn = (j + 1) % n_sides
                u0 = j / float(n_sides)
                u1 = (j + 1) / float(n_sides)
                try:
                    # Outward winding: verify explicitly against ring midpoint
                    f = bm_out.faces.new((r0[j], r0[jn], r1[jn], r1[j]))
                    f.normal_update()
                    mid_c = (sc[k] + sc[k + 1]) * 0.5
                    if f.normal.dot(f.calc_center_median() - mid_c) < 0.0:
                        f.normal_flip()
                    f.smooth = True
                    uvs = [(u0, v0_t), (u1, v0_t), (u1, v1_t), (u0, v1_t)]
                    cs = [c0, c0, c1, c1]
                    for lp, uv, cc in zip(f.loops, uvs, cs):
                        lp[uv_out].uv = uv
                        if col_out is not None:
                            lp[col_out] = (float(cc[0]), float(cc[1]), float(cc[2]), 1.0)
                except ValueError:
                    pass
        # Cap tip with single tiny point
        tip_v = bm_out.verts.new(sc[-1])
        ctip = tc * s_tint
        last_r = rings_verts[-1]
        for j in range(n_sides):
            jn = (j + 1) % n_sides
            try:
                f = bm_out.faces.new((last_r[j], last_r[jn], tip_v))
                f.normal_update()
                if f.normal.dot(f.calc_center_median() - sc[-2]) < 0.0:
                    f.normal_flip()
                f.smooth = True
                for lp in f.loops:
                    lp[uv_out].uv = (j / float(n_sides), 1.0)
                    if col_out is not None:
                        lp[col_out] = (float(ctip[0]), float(ctip[1]), float(ctip[2]), 1.0)
            except ValueError:
                pass

    bm_out.normal_update()
    nm = bpy.data.meshes.new(obj.name + "_rt")
    bm_out.to_mesh(nm)
    bm_out.free()
    old = obj.data
    obj.data = nm
    if old.users == 0:
        bpy.data.meshes.remove(old)
    return len(kept)


def optimize_santa_head(head_obj: bpy.types.Object) -> None:
    """Drop hidden right-hand island (inside SantaGlove_R), preserve front face 100%, decimate back skull/neck."""
    head_obj.modifiers.clear()  # remove Subsurf (raw is already 4,544 smooth quads for head!)

    bm = bmesh.new()
    bm.from_mesh(head_obj.data)
    islands = get_face_islands_bm(bm)
    # Keep only largest island (the head itself)
    islands.sort(key=lambda isl: -len(isl))
    for isl in islands[1:]:
        bmesh.ops.delete(bm, geom=isl, context="FACES")
    bm.to_mesh(head_obj.data)
    bm.free()

    # Vertex group: 1.0 = allowed to decimate heavily, 0.0 = locked 100% fidelity (eyes/nose/mouth!)
    vg = head_obj.vertex_groups.new(name="dec_mask")
    face_locked = 0
    for v in head_obj.data.vertices:
        x, y, z = v.co.x, v.co.y, v.co.z
        if (-0.068 <= x <= 0.098) and (y <= 0.055) and (1.465 <= z <= 1.595):
            vg.add([v.index], 0.0, "REPLACE")
            face_locked += 1
        elif (-0.098 <= x <= 0.128) and (y <= 0.088) and (1.430 <= z <= 1.620):
            vg.add([v.index], 0.25, "REPLACE")
        else:
            vg.add([v.index], 1.0, "REPLACE")

    print(f"  SantaHead: raw head tris={tri_count(head_obj.data)}, face_locked_verts={face_locked}")
    decimate_object(head_obj, target_tris=3800, vgroup="dec_mask", vgroup_factor=1.0, delimit={"UV"})
    head_obj.vertex_groups.clear()
    set_smooth(head_obj, True)
    print(f"  SantaHead: optimized tris={tri_count(head_obj.data)}")


def add_subtle_fur_puff(obj: bpy.types.Object, amp: float = 0.0028) -> None:
    """Gentle deterministic displacement along vertex normals so decimated shearling trim looks plush."""
    mesh = obj.data
    for v in mesh.vertices:
        p = v.co
        n = (
            math.sin(p.x * 95.0 + p.y * 71.0)
            * math.cos(p.z * 83.0 - p.x * 61.0)
            + 0.5 * math.sin(p.y * 170.0 + p.z * 145.0)
        ) / 1.5
        v.co += v.normal * (n * amp)
    mesh.update()


# ---------------------------------------------------------------------------
# Export 2: Real Santa Claus (hero_santa.glb)
# ---------------------------------------------------------------------------

def export_santa(tmp_dir: Path) -> dict:
    print("\n" + "=" * 72)
    print("EXPORTING REAL SANTA CLAUS")
    print("=" * 72)
    bpy.ops.wm.open_mainfile(filepath=str(SANTA_BLEND))

    # Delete Studio objects
    studio = bpy.data.collections.get("Studio")
    if studio:
        for o in list(studio.objects):
            bpy.data.objects.remove(o, do_unlink=True)

    # Bake SantaRoot scale (~0.9395) cleanly into all mesh objects (unparent, identity transforms)
    santa_col = bpy.data.collections["SantaClaus"]
    for o in list(santa_col.objects):
        if o.type == "MESH":
            bake_world_transform(o)
        elif o.type == "EMPTY":
            bpy.data.objects.remove(o, do_unlink=True)

    # Drop alpha-blended corneas to prevent double-BLEND sorting glitches behind glass spectacle lenses;
    # Santa_Eye_Iris uses crisp glossy clearcoat (Coat=0.95, Roughness=0.04) for lively wet-eye catchlights!
    for cname in ("SantaCornea_L", "SantaCornea_R"):
        co = bpy.data.objects.get(cname)
        if co:
            bpy.data.objects.remove(co, do_unlink=True)

    # --- Geometry Optimization (Target ~36-40k tris) ---
    # 1. Face & Eyes (high fidelity!)
    optimize_santa_head(bpy.data.objects["SantaHead"])
    for ename in ("SantaEye_L", "SantaEye_R"):
        eo = bpy.data.objects[ename]
        decimate_object(eo, target_tris=320, delimit={"UV"})
        set_smooth(eo, True)
    for lname in ("SantaEyelashes_L", "SantaEyelashes_R"):
        lo = bpy.data.objects[lname]
        resample_strand_tubes(
            lo, target_strands=14, n_sides=3, n_rings=2, radius_mult=1.25,
            prefer_front=True, root_col=(0.24, 0.21, 0.19), tip_col=(0.48, 0.45, 0.42), bake_vcol=True,
        )
    teeth = bpy.data.objects["SantaTeeth"]
    teeth.modifiers.clear()  # remove Solidify, double-sided
    set_smooth(teeth, True)
    decimate_object(bpy.data.objects["SantaGlasses_Frame"], target_tris=680)
    set_smooth(bpy.data.objects["SantaGlasses_Frame"], True)
    set_smooth(bpy.data.objects["SantaGlasses_Lenses"], True)
    decimate_object(bpy.data.objects["SantaGlasses_NosePads"], target_tris=48)

    # 2. Beard, Mustache, Eyebrows, Hair (smooth Catmull-Rom UV-ring resampled curls!)
    beard_core = bpy.data.objects["SantaBeard_Core"]
    decimate_object(beard_core, target_tris=650, delimit={"UV"})
    set_smooth(beard_core, True)

    n_b = resample_strand_tubes(
        bpy.data.objects["SantaBeard_Strands"],
        target_strands=124, n_sides=4, n_rings=6, radius_mult=1.12,
        prefer_front=True, root_col=(0.48, 0.47, 0.48), tip_col=(1.0, 0.99, 0.96), bake_vcol=True,
    )
    n_m = resample_strand_tubes(
        bpy.data.objects["SantaMustache_Strands"],
        target_strands=42, n_sides=4, n_rings=5, radius_mult=1.06,
        prefer_front=True, root_col=(0.52, 0.51, 0.50), tip_col=(1.0, 0.99, 0.97), bake_vcol=True,
    )
    n_eb = resample_strand_tubes(
        bpy.data.objects["SantaEyebrows_Strands"],
        target_strands=30, n_sides=3, n_rings=3, radius_mult=1.18,
        prefer_front=True, root_col=(0.50, 0.49, 0.48), tip_col=(0.98, 0.97, 0.95), bake_vcol=True,
    )
    n_h = resample_strand_tubes(
        bpy.data.objects["SantaHair_Strands"],
        target_strands=26, n_sides=4, n_rings=4, radius_mult=1.12,
        prefer_front=False, root_col=(0.48, 0.47, 0.48), tip_col=(0.96, 0.95, 0.92), bake_vcol=True,
    )
    print(f"  Resampled strands: beard={n_b}, mustache={n_m}, brows={n_eb}, hair={n_h}")

    # 3. 5-Fingered Gloves, Belt & Buckle, Gold Braid (crisp silhouettes, trimmed for 90 FPS!)
    glove_r = bpy.data.objects["SantaGlove_R"]
    glove_l = bpy.data.objects["SantaGlove_L"]
    decimate_object(glove_r, target_tris=1150)
    decimate_object(glove_l, target_tris=700)
    set_smooth(glove_r, True)
    set_smooth(glove_l, True)

    belt = bpy.data.objects["SantaBelt"]
    belt.modifiers.clear()
    decimate_object(belt, target_tris=360)
    set_smooth(belt, True)

    buckle = bpy.data.objects["SantaBelt_Buckle"]
    decimate_object(buckle, target_tris=420)
    set_smooth(buckle, True)

    stitch = bpy.data.objects["SantaBelt_Stitching"]
    decimate_object(stitch, target_tris=220)
    stitch.data.validate(verbose=False)

    braid = bpy.data.objects["SantaCoat_GoldBraid"]
    decimate_object(braid, target_tris=480)
    set_smooth(braid, True)

    # 4. Coat, Trousers, Hat, Boots, Fur Trim, Sack (smart aggressive decimation!)
    for name, target in (
        ("SantaCoat", 1500),
        ("SantaTrousers", 500),
        ("SantaHat", 540),
        ("SantaBoots", 680),
        ("SantaBoot_Soles", 180),
        ("SantaBoot_Buckles", 160),
        ("SantaFur_Trim_Base", 860),
        ("SantaHat_Fur_Base", 420),
        ("SantaBoot_FurRim", 200),
        ("SantaGiftSack", 760),
        ("SantaSack_Rope", 160),
        ("SantaGift_Cream_Ribbon", 100),
        ("SantaGift_Green_Ribbon", 100),
    ):
        o = bpy.data.objects[name]
        o.modifiers.clear()  # remove Subsurf / Solidify / Bevel; single-shell doubleSided where open
        decimate_object(o, target_tris=target)
        set_smooth(o, True)

    # Plush organic shearling puff on solid fur bases; drop sparse micro-tuft needles (avoids spiky silhouette)
    add_subtle_fur_puff(bpy.data.objects["SantaFur_Trim_Base"], amp=0.0036)
    add_subtle_fur_puff(bpy.data.objects["SantaHat_Fur_Base"], amp=0.0034)
    add_subtle_fur_puff(bpy.data.objects["SantaBoot_FurRim"], amp=0.0022)
    for tname in ("SantaFur_Trim_Tufts", "SantaHat_Fur_Tufts", "SantaBoot_FurTufts"):
        to = bpy.data.objects.get(tname)
        if to:
            bpy.data.objects.remove(to, do_unlink=True)

    # --- Exact Grounding (y = 0.000) and Height Normalization (1.750 m exact) ---
    santa_objs = [o for o in santa_col.objects if o.type == "MESH"]
    min_z = min(v.co.z for o in santa_objs for v in o.data.vertices)
    max_z = max(v.co.z for o in santa_objs for v in o.data.vertices)
    cur_h = max_z - min_z
    s_fix = 1.750 / max(cur_h, 1e-4)
    for o in santa_objs:
        for v in o.data.vertices:
            v.co.x *= s_fix
            v.co.y *= s_fix
            v.co.z = (v.co.z - min_z) * s_fix
        o.data.update()
    print(f"  Normalized Santa height: {cur_h:.5f} m -> 1.75000 m (scale_fix={s_fix:.6f}), min_z -> 0.00000")

    # --- Metric Box UVs for originally Object-space-mapped meshes ---
    add_box_uvs(bpy.data.objects["SantaCoat"], scale=14.0)
    add_box_uvs(bpy.data.objects["SantaHat"], scale=14.0)
    add_box_uvs(bpy.data.objects["SantaTrousers"], scale=14.0)
    add_box_uvs(bpy.data.objects["SantaGiftSack"], scale=7.5)
    add_box_uvs(bpy.data.objects["SantaBelt"], scale=26.0)
    add_box_uvs(bpy.data.objects["SantaBoots"], scale=20.0)
    add_box_uvs(bpy.data.objects["SantaGlove_L"], scale=34.0)
    add_box_uvs(bpy.data.objects["SantaGlove_R"], scale=34.0)
    add_box_uvs(bpy.data.objects["SantaFur_Trim_Base"], scale=12.0)
    add_box_uvs(bpy.data.objects["SantaHat_Fur_Base"], scale=12.0)
    add_box_uvs(bpy.data.objects["SantaBoot_FurRim"], scale=12.0)
    add_box_uvs(bpy.data.objects["SantaGift_Cream"], scale=6.0)
    add_box_uvs(bpy.data.objects["SantaGift_Green"], scale=6.0)

    # --- Fast BVH Vertex AO for rich Cycles-like crease depth ---
    ao_occluders = [o for o in santa_objs if o.name not in ("SantaGlasses_Lenses",)]
    bvh = build_combined_bvh(ao_occluders)
    write_vertex_ao_color(bpy.data.objects["SantaHead"], bvh, max_dist=0.028, min_ao=0.58, n_rays=16, strength=0.48, dark_tint=(0.82, 0.45, 0.38))
    write_vertex_ao_color(bpy.data.objects["SantaBeard_Core"], bvh, max_dist=0.060, min_ao=0.38, n_rays=16, strength=0.68, dark_tint=(0.80, 0.82, 0.88))
    write_vertex_ao_color(bpy.data.objects["SantaBeard_Strands"], bvh, max_dist=0.052, min_ao=0.42, n_rays=14, strength=0.62, multiply_existing=True)
    write_vertex_ao_color(bpy.data.objects["SantaMustache_Strands"], bvh, max_dist=0.038, min_ao=0.48, n_rays=12, strength=0.55, multiply_existing=True)
    write_vertex_ao_color(bpy.data.objects["SantaHair_Strands"], bvh, max_dist=0.050, min_ao=0.44, n_rays=12, strength=0.58, multiply_existing=True)
    write_vertex_ao_color(bpy.data.objects["SantaCoat"], bvh, max_dist=0.10, min_ao=0.50, n_rays=16, strength=0.55)
    write_vertex_ao_color(bpy.data.objects["SantaHat"], bvh, max_dist=0.09, min_ao=0.54, n_rays=14, strength=0.48)
    write_vertex_ao_color(bpy.data.objects["SantaTrousers"], bvh, max_dist=0.10, min_ao=0.52, n_rays=14, strength=0.50)
    write_vertex_ao_color(bpy.data.objects["SantaGiftSack"], bvh, max_dist=0.11, min_ao=0.48, n_rays=16, strength=0.58)
    write_vertex_ao_color(bpy.data.objects["SantaFur_Trim_Base"], bvh, max_dist=0.055, min_ao=0.56, n_rays=14, strength=0.48)
    write_vertex_ao_color(bpy.data.objects["SantaHat_Fur_Base"], bvh, max_dist=0.055, min_ao=0.58, n_rays=14, strength=0.46)
    write_vertex_ao_color(bpy.data.objects["SantaBoot_FurRim"], bvh, max_dist=0.050, min_ao=0.58, n_rays=12, strength=0.46)
    del bvh

    # --- Build Clean glTF 2.0 Textures & Materials ---
    # Skin (keep crisp 1024 JPEG albedo; 512 normal/rough for compact GLB)
    skin_alb_u8 = blender_image_to_rgba_u8(bpy.data.images["santa_skin_blush.png"])[:, :, :3]
    skin_rgh_u8 = blender_image_to_rgba_u8(bpy.data.images["santa_skin_rough.png"])[:, :, 0]
    skin_wrk_u8 = blender_image_to_rgba_u8(bpy.data.images["santa_skin_wrinkles.png"])[:, :, 0]
    img_skin_alb = save_and_load_image(tmp_dir, "santa_skin_albedo.jpg", skin_alb_u8, "sRGB", (1024, 1024), jpeg_quality=92)
    img_skin_rgh = save_and_load_image(tmp_dir, "santa_skin_rough.png", skin_rgh_u8, "Non-Color", (512, 512))
    skin_wrk_512 = np.array(Image.fromarray(skin_wrk_u8).resize((512, 512), Image.Resampling.LANCZOS), dtype=np.float32) / 255.0
    img_skin_nrm = save_and_load_image(tmp_dir, "santa_skin_normal.png", height_to_normal_u8(skin_wrk_512, 2.2, wrap=False), "Non-Color")

    # Iris (1024 -> 512, gentle saturation boost so twinkling blue eyes read vividly behind glasses)
    iris_u8 = blender_image_to_rgba_u8(bpy.data.images["santa_iris.png"])[:, :, :3].astype(np.float32) / 255.0
    iris_lum = iris_u8.mean(axis=-1, keepdims=True)
    iris_u8 = np.clip(iris_lum + (iris_u8 - iris_lum) * 1.25, 0.0, 1.0)
    iris_u8 = np.clip((iris_u8 - 0.5) * 1.12 + 0.5, 0.0, 1.0)
    img_iris = save_and_load_image(tmp_dir, "santa_iris.jpg", np.round(iris_u8 * 255).astype(np.uint8), "sRGB", (512, 512), jpeg_quality=92)

    # Velvet bump -> normal (256 tiled) + cohesive rich royal crimson velvet albedo
    vel_bmp_u8 = blender_image_to_rgba_u8(bpy.data.images["santa_velvet_bump.png"])[:, :, 0]
    vel_bmp_f = np.array(Image.fromarray(vel_bmp_u8).resize((256, 256), Image.Resampling.LANCZOS), dtype=np.float32) / 255.0
    img_vel_nrm = save_and_load_image(tmp_dir, "santa_velvet_normal.png", height_to_normal_u8(vel_bmp_f, 1.1), "Non-Color")
    img_vel_coat_alb = make_velvet_albedo(tmp_dir, "santa_velvet_coat_albedo.jpg", (0.14, 0.005, 0.007), (0.21, 0.009, 0.011), seed=501)
    img_vel_trou_alb = make_velvet_albedo(tmp_dir, "santa_velvet_trousers_albedo.jpg", (0.10, 0.004, 0.006), (0.15, 0.007, 0.009), seed=502)

    # Leather bump -> normal + rough (256 tiled, slightly shinier polished obsidian leather)
    lea_bmp_u8 = blender_image_to_rgba_u8(bpy.data.images["santa_leather_bump.png"])[:, :, 0]
    lea_bmp_f = np.array(Image.fromarray(lea_bmp_u8).resize((256, 256), Image.Resampling.LANCZOS), dtype=np.float32) / 255.0
    lea_rgh_u8 = np.clip(blender_image_to_rgba_u8(bpy.data.images["santa_leather_rough.png"])[:, :, 0].astype(np.float32) * 0.65, 36, 175).astype(np.uint8)
    img_lea_nrm = save_and_load_image(tmp_dir, "santa_leather_normal.png", height_to_normal_u8(lea_bmp_f, 1.6), "Non-Color")
    img_lea_rgh = save_and_load_image(tmp_dir, "santa_leather_rough.png", lea_rgh_u8, "Non-Color", (256, 256))

    # Burlap col + bump -> normal (256 tiled)
    bur_alb_u8 = blender_image_to_rgba_u8(bpy.data.images["santa_burlap_col.png"])[:, :, :3]
    bur_bmp_u8 = blender_image_to_rgba_u8(bpy.data.images["santa_burlap_bump.png"])[:, :, 0]
    bur_bmp_f = np.array(Image.fromarray(bur_bmp_u8).resize((256, 256), Image.Resampling.LANCZOS), dtype=np.float32) / 255.0
    img_bur_alb = save_and_load_image(tmp_dir, "santa_burlap_albedo.jpg", bur_alb_u8, "sRGB", (256, 256))
    img_bur_nrm = save_and_load_image(tmp_dir, "santa_burlap_normal.png", height_to_normal_u8(bur_bmp_f, 2.5), "Non-Color")

    # Gift wraps (512 -> 256)
    gc_u8 = blender_image_to_rgba_u8(bpy.data.images["santa_gift_wrap_cream.png"])[:, :, :3]
    gg_u8 = blender_image_to_rgba_u8(bpy.data.images["santa_gift_wrap_green.png"])[:, :, :3]
    img_gc = save_and_load_image(tmp_dir, "santa_gift_cream.png", gc_u8, "sRGB", (256, 256))
    img_gg = save_and_load_image(tmp_dir, "santa_gift_green.png", gg_u8, "sRGB", (256, 256))

    # Hair & Shearling Fur
    img_hair_alb, img_hair_nrm = make_hair_textures(tmp_dir, 256)
    img_fur_alb, img_fur_nrm = make_fur_textures(tmp_dir, 256)

    # Create all clean materials
    m_skin = make_clean_material(
        "Santa_Skin", roughness=1.0, base_tex=img_skin_alb, rough_tex=img_skin_rgh,
        normal_tex=img_skin_nrm, normal_strength=0.65, use_vcol=True,
    )
    m_iris = make_clean_material(
        "Santa_Eye_Iris", roughness=0.05, base_tex=img_iris, coat_weight=0.95, coat_roughness=0.01,
    )
    m_glass = make_clean_material(
        "Santa_Spectacle_Glass", base_color=(0.18, 0.30, 0.42, 1.0), metallic=0.0,
        roughness=0.02, alpha_mode="BLEND", alpha_value=0.14, double_sided=True,
        coat_weight=1.0, coat_roughness=0.01,
    )
    m_beard_hair = make_clean_material(
        "Santa_Beard_Hair", roughness=0.44, base_tex=img_hair_alb, normal_tex=img_hair_nrm,
        normal_strength=0.72, use_vcol=True,
    )
    m_beard_core = make_clean_material(
        "Santa_Beard_Core", roughness=0.70, base_tex=img_hair_alb, normal_tex=img_hair_nrm,
        normal_strength=0.60, use_vcol=True,
    )
    m_eyelash = make_clean_material("Santa_Eyelash", base_color=(1.0, 1.0, 1.0, 1.0), roughness=0.48, use_vcol=True)
    m_vel_coat = make_clean_material(
        "Santa_Velvet_Coat", roughness=0.72, base_tex=img_vel_coat_alb, normal_tex=img_vel_nrm,
        normal_strength=0.35, use_vcol=True, double_sided=True,
    )
    m_vel_trou = make_clean_material(
        "Santa_Velvet_Trousers", roughness=0.76, base_tex=img_vel_trou_alb, normal_tex=img_vel_nrm,
        normal_strength=0.35, use_vcol=True, double_sided=True,
    )
    m_fur = make_clean_material(
        "Santa_Shearling_Fur", roughness=0.90, base_tex=img_fur_alb, normal_tex=img_fur_nrm,
        normal_strength=0.90, use_vcol=True,
    )
    m_burlap = make_clean_material(
        "Santa_Burlap", roughness=0.88, base_tex=img_bur_alb, normal_tex=img_bur_nrm,
        normal_strength=0.85, use_vcol=True, double_sided=True,
    )
    # Rich polished obsidian-black leather with crisp clearcoat highlights
    m_leather_belt = make_clean_material(
        "Santa_Leather_Belt", base_color=(0.015, 0.012, 0.010, 1.0), roughness=1.0,
        rough_tex=img_lea_rgh, normal_tex=img_lea_nrm, normal_strength=0.65, coat_weight=0.36, coat_roughness=0.18,
    )
    m_leather_boot = make_clean_material(
        "Santa_Leather_Boot", base_color=(0.013, 0.011, 0.009, 1.0), roughness=1.0,
        rough_tex=img_lea_rgh, normal_tex=img_lea_nrm, normal_strength=0.50, coat_weight=0.42, coat_roughness=0.14, double_sided=True,
    )
    m_leather_glove = make_clean_material(
        "Santa_Leather_Glove", base_color=(0.016, 0.013, 0.011, 1.0), roughness=1.0,
        rough_tex=img_lea_rgh, normal_tex=img_lea_nrm, normal_strength=0.42, coat_weight=0.38, coat_roughness=0.16,
    )
    m_brass = make_clean_material("Santa_Antique_Brass", base_color=(0.78, 0.59, 0.23, 1.0), metallic=0.98, roughness=0.22)
    m_brocade = make_clean_material("Santa_Gold_Brocade", base_color=(0.74, 0.54, 0.20, 1.0), metallic=0.76, roughness=0.34)
    m_gc = make_clean_material("Santa_Gift_Cream", roughness=0.48, base_tex=img_gc)
    m_gg = make_clean_material("Santa_Gift_Green", roughness=0.48, base_tex=img_gg)
    m_rib_red = make_clean_material("Santa_Ribbon_Red", base_color=(0.55, 0.04, 0.05, 1.0), metallic=0.18, roughness=0.28)
    m_rib_gold = make_clean_material("Santa_Ribbon_Gold", base_color=(0.82, 0.60, 0.20, 1.0), metallic=0.18, roughness=0.28)
    m_rope = make_clean_material("Santa_Sack_Rope", base_color=(0.34, 0.22, 0.12, 1.0), roughness=0.82)
    m_sole = make_clean_material("Santa_Boot_Sole", base_color=(0.036, 0.029, 0.024, 1.0), roughness=0.78)
    m_stitch = make_clean_material("Santa_Leather_Stitch", base_color=(0.48, 0.38, 0.23, 1.0), roughness=0.72)
    m_nosepad = make_clean_material("Santa_NosePad", base_color=(0.74, 0.56, 0.42, 1.0), roughness=0.32)
    m_teeth = make_clean_material("Santa_Teeth", base_color=(0.88, 0.84, 0.74, 1.0), roughness=0.22, double_sided=True)

    # Assign materials cleanly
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
        "SantaCoat": m_vel_coat,
        "SantaHat": m_vel_coat,
        "SantaTrousers": m_vel_trou,
        "SantaFur_Trim_Base": m_fur,
        "SantaFur_Trim_Tufts": m_fur,
        "SantaHat_Fur_Base": m_fur,
        "SantaHat_Fur_Tufts": m_fur,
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
    for o in santa_objs:
        assign_single_material(o, mat_map[o.name])

    # Print per-part tri summary
    print("  Santa per-part tris (top 15):")
    for o in sorted(santa_objs, key=lambda x: -tri_count(x.data))[:15]:
        print(f"    {o.name:28s}: {tri_count(o.data):6d}")

    # Verify forward direction in Blender Z-up -> glTF Y-up
    buckle_pts = np.array([list(v.co) for v in bpy.data.objects["SantaBelt_Buckle"].data.vertices])
    sack_pts = np.array([list(v.co) for v in bpy.data.objects["SantaGiftSack"].data.vertices])
    glasses_pts = np.array([list(v.co) for v in bpy.data.objects["SantaGlasses_Lenses"].data.vertices])
    eye_l = np.array([list(v.co) for v in bpy.data.objects["SantaEye_L"].data.vertices]).mean(0)
    eye_r = np.array([list(v.co) for v in bpy.data.objects["SantaEye_R"].data.vertices]).mean(0)
    # Blender -Y -> glTF +Z
    print(f"  Forward check (glTF Y-up Z = -Blender Y): buckle_z={-buckle_pts[:,1].mean():.3f}, glasses_z={-glasses_pts[:,1].mean():.3f}, eyes_z={-(eye_l[1]+eye_r[1])/2:.3f}, sack_z={-sack_pts[:,1].mean():.3f}")

    # Merge same-material meshes to minimize draw calls (35 -> ~24 primitives)
    santa_objs = merge_same_material_objects(santa_objs)
    export_objects_glb(santa_objs, OUT_SANTA)
    patch_glb(
        OUT_SANTA,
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
        clamp_samplers_for_mats=["Santa_Skin", "Santa_Eye_Iris"],
    )

    st = glb_stats(OUT_SANTA)
    st["forward_axis_gltf"] = "+Z"
    st["eye_line_y_gltf"] = float((eye_l[2] + eye_r[2]) * 0.5)
    return st


def main() -> None:
    assert TREE_BLEND.exists(), f"Missing {TREE_BLEND}"
    assert SANTA_BLEND.exists(), f"Missing {SANTA_BLEND}"
    with tempfile.TemporaryDirectory(prefix="merry_hero_export_") as td:
        tmp_dir = Path(td)
        tree_stats = export_christmas_tree(tmp_dir)
        santa_stats = export_santa(tmp_dir)

    print("\n" + "=" * 72)
    print("EXPORT SUMMARY")
    print("=" * 72)
    t_tris = sum(tree_stats[k]["tris"] for k in ("base", "foliage", "decor", "star"))
    t_mb = sum(tree_stats[k]["mb"] for k in ("base", "foliage", "decor", "star"))
    for k in ("base", "foliage", "decor", "star"):
        s = tree_stats[k]
        print(
            f"  hero_tree_{k:7s}.glb : {s['tris']:6d} tris | {s['mb']:5.2f} MB | "
            f"mats={s['materials']:2d} imgs={s['images']:2d} | "
            f"min={[round(x,3) for x in s['min']]} max={[round(x,3) for x in s['max']]} | "
            f"ext={s['extensionsUsed']}"
        )
    print(f"  TREE TOTAL         : {t_tris:6d} tris | {t_mb:5.2f} MB | sprigs={tree_stats['sprigs_kept']}")
    print(f"  STAR CORE CENTROID : {[round(x,4) for x in tree_stats['star_core_centroid_gltf']]} (glTF Y-up)")
    print(f"  STAR FRAME CENTER  : {[round(x,4) for x in tree_stats['star_frame_center_gltf']]} (glTF Y-up)")

    s = santa_stats
    print(
        f"  hero_santa.glb     : {s['tris']:6d} tris | {s['mb']:5.2f} MB | "
        f"mats={s['materials']:2d} imgs={s['images']:2d} | "
        f"min={[round(x,4) for x in s['min']]} max={[round(x,4) for x in s['max']]} | "
        f"ext={s['extensionsUsed']}"
    )
    print(f"  SANTA HEIGHT       : {s['max'][1] - s['min'][1]:.5f} m | forward={s['forward_axis_gltf']}")


if __name__ == "__main__":
    main()
