#!/usr/bin/env python3
"""
Assembles assets/blender/real_infinite_sky_review.blend at true 1:1 metric scale for
interactive viewport review in Blender:
  - 01_Room_Skylight:       4.6 x 4.6 x 2.75 m living room with open roof skylight cutout
  - 02_Real_Sky_180m:       180 m sky_hemisphere.glb bound with pure 6K photographic starfield
                            (plus Mat_Sky_Christmas_6K and Mat_Sky_Midnight_6K ready to swap)
  - 03_Aurora_120m:         118.5..136.2 m aurora_curtain_1..3.glb with striated additive aurora
  - 04_Night_Clouds_96m:    96 m wispy translucent moonlit winter cirrus cloud canopy
  - 05_Hero_Christmas_Tree: 4-part HQ Nordmann fir on the living room floor with dual light rig
  - 06_Review_Cameras:      Cam_01_Standing_Lookup (active), Cam_02_Room_And_Tree, Cam_03_Outer_Scale

Run via:
    blender --background --python assets/blender/build_real_sky_review.py
"""

from __future__ import annotations

import math
import random
from pathlib import Path

import bmesh
import bpy
import numpy as np
from mathutils import Euler, Vector
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[2]
MODELS_DIR = REPO_ROOT / "app" / "src" / "main" / "assets" / "models"
SKY_DIR = REPO_ROOT / "app" / "src" / "main" / "assets" / "sky"
TEX_DIR = REPO_ROOT / "assets" / "blender" / "textures"
BLEND_OUT = REPO_ROOT / "assets" / "blender" / "real_infinite_sky_review.blend"
PREVIEW_OUT = Path("/tmp/preview_real_infinite_sky.png")


def smoothstep_np(x: np.ndarray) -> np.ndarray:
    c = np.clip(x, 0.0, 1.0)
    return c * c * (3.0 - 2.0 * c)


def generate_aurora_texture(out_path: Path, theme_idx: int = 0) -> Path:
    """Exact match of SkyTextureGenerator.kt AuroraCurtainProfile (1024x512 RGBA)."""
    W, H = 1024, 512
    palettes = [
        ((0.92, 0.28, 0.58), (0.14, 1.00, 0.64), (0.10, 0.84, 0.86), (0.56, 0.22, 0.90), 0.96),
        ((0.98, 0.36, 0.58), (0.24, 0.98, 0.68), (0.98, 0.56, 0.70), (0.76, 0.24, 0.62), 0.90),
    ]
    fringe, low, mid, high, master = palettes[theme_idx]
    u = np.linspace(0.0, 1.0, W, dtype=np.float32)
    phase = theme_idx * 2.05

    g1 = smoothstep_np((u - 0.002) / 0.048)
    g2 = smoothstep_np((0.998 - u) / 0.048)
    edge_u = np.where((u <= 0.002) | (u >= 0.998), 0.0, np.power(np.clip(np.sin(u * math.pi), 0.0, 1.0), 1.65) * g1 * g2)
    edge_u[:2] = 0.0
    edge_u[-2:] = 0.0

    scallop = np.clip(
        0.810
        - 0.048 * np.sin(u * 4.0 * math.pi + phase)
        - 0.022 * np.cos(u * 9.0 * math.pi - phase * 0.7)
        - 0.010 * np.sin(u * 17.0 * math.pi + phase * 1.4),
        0.71,
        0.89,
    )
    fold = 0.36 + 0.64 * (0.5 + 0.5 * np.sin(u * 5.0 * math.pi + phase) * np.cos(u * 2.3 * math.pi - phase * 0.4))

    rng = random.Random(20261224 + theme_idx * 131)
    sharp = np.zeros(W, dtype=np.float32)
    soft = np.zeros(W, dtype=np.float32)
    hnum = np.zeros(W, dtype=np.float32)
    hden = np.zeros(W, dtype=np.float32)
    for i in range(180):
        raw_u = (0.03 + rng.random() * 0.94) if i % 3 == 0 else (i + rng.random() * 0.98) / 180.0
        cu = max(0.025, min(0.975, raw_u))
        cl = 0.24 + 0.76 * (0.5 + 0.5 * math.sin(cu * 6.5 * math.pi + phase + 0.4))
        scl = 0.30 + 0.70 * (0.5 + 0.5 * math.cos(cu * 17.0 * math.pi - phase * 0.8))
        amp = (0.18 + 0.98 * (rng.random() ** 1.25)) * cl * scl
        ss = 0.0012 + 0.0044 * (rng.random() ** 1.6)
        sf = ss * 2.85
        lh = max(0.50, min(0.84, 0.58 + 0.24 * cl * (0.5 + 0.5 * rng.random())))
        du = u - cu
        ws = np.exp(-0.5 * (du / ss) ** 2)
        wf = np.exp(-0.5 * (du / sf) ** 2)
        sharp += amp * ws
        soft += amp * wf
        hnum += amp * wf * lh
        hden += amp * wf

    sharp = (sharp / max(1e-4, float(sharp.max()))) ** 1.12
    soft = (soft / max(1e-4, float(soft.max()))) ** 0.95
    span = np.clip(np.where(hden > 1e-5, hnum / np.maximum(1e-5, hden), 0.62), 0.46, 0.80)

    v = np.linspace(0.0, 1.0, H, dtype=np.float32)[:, None]
    bv = np.where((v <= 0.004) | (v >= 0.996), 0.0, smoothstep_np((v - 0.004) / 0.070) * smoothstep_np((0.996 - v) / 0.055))
    dv = v - scallop[None, :]
    alt = np.clip(-dv / span[None, :], 0.0, 1.0)

    below = np.where(dv <= 0.11, np.exp(-((dv / 0.025) ** 2)), 0.0)
    base_rim = 0.62 * math.exp(-((-0.036 / 0.030) ** 2)) * (0.45 + 0.55 * sharp[None, :])
    d_below = (0.34 * fold[None, :] + 0.72 * sharp[None, :] + base_rim) * below

    sheet = np.exp(-alt * 2.40) * (1.0 - smoothstep_np((alt - 0.54) / 0.46))
    rblend = sharp[None, :] + (soft[None, :] - sharp[None, :]) * smoothstep_np((alt - 0.08) / 0.66)
    rays = rblend * np.exp(-alt * 1.85) * (1.0 - smoothstep_np((alt - 0.30) / 0.70))
    rim = 0.62 * np.exp(-(((alt - 0.036) / 0.030) ** 2)) * (0.45 + 0.55 * sharp[None, :])
    d_above = np.where(alt < 1.0, 0.34 * fold[None, :] * sheet + 0.72 * rays + rim, 0.0)

    dens = np.where(dv >= 0.0, d_below, d_above)
    alpha = np.clip(1.0 - np.exp(-1.55 * dens * edge_u[None, :] * bv * master), 0.0, 0.92)

    fLm = smoothstep_np((alt - 0.06) / 0.38)
    fMh = smoothstep_np((alt - 0.40) / 0.50)
    rgb = np.zeros((H, W, 3), dtype=np.float32)
    for c in range(3):
        val = low[c] + (mid[c] - low[c]) * fLm
        val = val + (high[c] - val) * fMh
        fb = np.exp(-(((dv - 0.008) / 0.017) ** 2))
        fw = np.clip(fb * smoothstep_np((sharp[None, :] - 0.35) / 0.55) * 0.46, 0.0, 0.46)
        rgb[:, :, c] = val + (fringe[c] - val) * fw

    rgba = np.zeros((H, W, 4), dtype=np.uint8)
    rgba[:, :, :3] = np.clip(rgb * 255.0 + 0.5, 0, 255).astype(np.uint8)
    rgba[:, :, 3] = np.clip(alpha * 255.0 + 0.5, 0, 255).astype(np.uint8)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(rgba, "RGBA").save(out_path)
    return out_path


def generate_night_cloud_texture(out_path: Path) -> Path:
    """Exact match of SkyTextureGenerator.kt createNightCloudCanopyBitmap (512x512 RGBA)."""
    size = 512
    coords = np.linspace(-1.0, 1.0, size, dtype=np.float32)
    nx, ny = np.meshgrid(coords, coords)
    r2 = nx * nx + ny * ny
    r = np.sqrt(r2)
    horizon_fade = 1.0 - smoothstep_np((r - 0.64) / 0.29)
    mask = r < 0.94

    wx = nx * 2.65 + ny * 1.15
    wy = -nx * 0.95 + ny * 3.10
    warp_x = wx + 0.55 * np.sin(wy * 1.7) + 0.24 * np.cos(wx * 2.9)
    warp_y = wy + 0.48 * np.cos(wx * 1.9) + 0.22 * np.sin(wy * 3.2)

    n1 = 0.5 + 0.5 * np.sin(warp_x * 1.85) * np.cos(warp_y * 1.45)
    n2 = 0.5 + 0.5 * np.sin(warp_x * 3.9 - warp_y * 2.4 + 1.2)
    n3 = 0.5 + 0.5 * np.cos(warp_x * 7.6 + warp_y * 5.8 - 0.7)
    n4 = 0.5 + 0.5 * np.sin(warp_x * 13.5 - warp_y * 9.2 + 2.1)
    fbm = n1 * 0.48 + n2 * 0.28 + n3 * 0.16 + n4 * 0.08

    cloud = smoothstep_np((fbm - 0.54) / 0.34)
    alpha = np.where(mask, np.clip(cloud * cloud * horizon_fade * 0.30, 0.0, 0.36), 0.0)

    moon_r = (90.0 - 42.0) / 90.0
    moon_az = math.radians(35.0)
    moon_nx = math.sin(moon_az) * moon_r
    moon_ny = math.cos(moon_az) * moon_r
    md2 = (nx - moon_nx) ** 2 + (ny - moon_ny) ** 2
    scatter = np.exp(-md2 / (2.0 * 0.24 * 0.24)) * (0.45 + 0.55 * n3)

    base = np.array([0.24, 0.36, 0.48], dtype=np.float32)
    moon_c = np.array([0.62, 0.78, 0.88], dtype=np.float32)
    rgb = base[None, None, :] + (moon_c - base)[None, None, :] * scatter[:, :, None]

    rgba = np.zeros((size, size, 4), dtype=np.uint8)
    rgba[:, :, :3] = np.clip(rgb * 255.0 + 0.5, 0, 255).astype(np.uint8)
    rgba[:, :, 3] = np.clip(alpha * 255.0 + 0.5, 0, 255).astype(np.uint8)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(rgba, "RGBA").save(out_path)
    return out_path


def make_sky_material(name: str, webp_path: Path) -> bpy.types.Material:
    img = bpy.data.images.load(str(webp_path), check_existing=False)
    img.colorspace_settings.name = "sRGB"
    img.pack()
    mat = bpy.data.materials.new(name=name)
    mat.use_backface_culling = False
    nt = mat.node_tree
    nt.nodes.clear()
    tex = nt.nodes.new("ShaderNodeTexImage")
    tex.image = img
    tex.extension = "EXTEND"
    emis = nt.nodes.new("ShaderNodeEmission")
    emis.inputs["Strength"].default_value = 1.0
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    nt.links.new(tex.outputs["Color"], emis.inputs["Color"])
    nt.links.new(emis.outputs["Emission"], out.inputs["Surface"])
    return mat


def make_additive_aurora_material(name: str, png_path: Path, gain: float = 0.82) -> bpy.types.Material:
    img = bpy.data.images.load(str(png_path), check_existing=True)
    img.colorspace_settings.name = "sRGB"
    img.pack()
    mat = bpy.data.materials.new(name=name)
    mat.use_backface_culling = False
    nt = mat.node_tree
    nt.nodes.clear()
    tex = nt.nodes.new("ShaderNodeTexImage")
    tex.image = img
    tex.extension = "CLIP"
    mul = nt.nodes.new("ShaderNodeMath")
    mul.operation = "MULTIPLY"
    mul.inputs[1].default_value = gain
    nt.links.new(tex.outputs["Alpha"], mul.inputs[0])
    emis = nt.nodes.new("ShaderNodeEmission")
    nt.links.new(tex.outputs["Color"], emis.inputs["Color"])
    nt.links.new(mul.outputs["Value"], emis.inputs["Strength"])
    trans = nt.nodes.new("ShaderNodeBsdfTransparent")
    add_sh = nt.nodes.new("ShaderNodeAddShader")
    nt.links.new(trans.outputs["BSDF"], add_sh.inputs[0])
    nt.links.new(emis.outputs["Emission"], add_sh.inputs[1])
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    nt.links.new(add_sh.outputs["Shader"], out.inputs["Surface"])
    return mat


def make_cloud_material(name: str, png_path: Path) -> bpy.types.Material:
    img = bpy.data.images.load(str(png_path), check_existing=True)
    img.colorspace_settings.name = "sRGB"
    img.pack()
    mat = bpy.data.materials.new(name=name)
    mat.use_backface_culling = False
    nt = mat.node_tree
    nt.nodes.clear()
    tex = nt.nodes.new("ShaderNodeTexImage")
    tex.image = img
    tex.extension = "CLIP"
    emis = nt.nodes.new("ShaderNodeEmission")
    emis.inputs["Strength"].default_value = 0.90
    nt.links.new(tex.outputs["Color"], emis.inputs["Color"])
    trans = nt.nodes.new("ShaderNodeBsdfTransparent")
    mix = nt.nodes.new("ShaderNodeMixShader")
    nt.links.new(tex.outputs["Alpha"], mix.inputs["Fac"])
    nt.links.new(trans.outputs["BSDF"], mix.inputs[1])
    nt.links.new(emis.outputs["Emission"], mix.inputs[2])
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    nt.links.new(mix.outputs["Shader"], out.inputs["Surface"])
    return mat


def build_room_with_open_ceiling(col: bpy.types.Collection) -> None:
    """4.6 x 4.6 x 2.75 m cozy dark evening room with a wide open roof skylight cutout."""
    w, d, h = 4.60, 4.60, 2.75
    hw, hd = w * 0.5, d * 0.5

    wall_mat = bpy.data.materials.new("Mat_Room_Wall")
    bsdf = wall_mat.node_tree.nodes.get("Principled BSDF")
    bsdf.inputs["Base Color"].default_value = (0.09, 0.08, 0.075, 1.0)
    bsdf.inputs["Roughness"].default_value = 0.85

    floor_mat = bpy.data.materials.new("Mat_Room_Floor")
    fbsdf = floor_mat.node_tree.nodes.get("Principled BSDF")
    fbsdf.inputs["Base Color"].default_value = (0.055, 0.042, 0.032, 1.0)
    fbsdf.inputs["Roughness"].default_value = 0.62

    # Floor
    bm = bmesh.new()
    v0 = bm.verts.new((-hw, -hd, 0.0))
    v1 = bm.verts.new((hw, -hd, 0.0))
    v2 = bm.verts.new((hw, hd, 0.0))
    v3 = bm.verts.new((-hw, hd, 0.0))
    bm.faces.new((v0, v1, v2, v3))
    fmesh = bpy.data.meshes.new("Room_Floor_Mesh")
    bm.to_mesh(fmesh)
    bm.free()
    fobj = bpy.data.objects.new("Room_Floor", fmesh)
    fobj.data.materials.append(floor_mat)
    col.objects.link(fobj)

    # 4 Walls (open roof above z = 2.75 m!)
    bm = bmesh.new()
    corners_b = [bm.verts.new((-hw, -hd, 0)), bm.verts.new((hw, -hd, 0)), bm.verts.new((hw, hd, 0)), bm.verts.new((-hw, hd, 0))]
    corners_t = [bm.verts.new((-hw, -hd, h)), bm.verts.new((hw, -hd, h)), bm.verts.new((hw, hd, h)), bm.verts.new((-hw, hd, h))]
    for i in range(4):
        ni = (i + 1) % 4
        bm.faces.new((corners_b[i], corners_b[ni], corners_t[ni], corners_t[i]))
    # Subtle 12 cm roof-parapet coping lip around the open ceiling edge
    lip = 0.14
    inner_t = [
        bm.verts.new((-hw + lip, -hd + lip, h)),
        bm.verts.new((hw - lip, -hd + lip, h)),
        bm.verts.new((hw - lip, hd - lip, h)),
        bm.verts.new((-hw + lip, hd - lip, h)),
    ]
    for i in range(4):
        ni = (i + 1) % 4
        bm.faces.new((corners_t[i], corners_t[ni], inner_t[ni], inner_t[i]))
    wmesh = bpy.data.meshes.new("Room_Walls_Skylight_Mesh")
    bm.to_mesh(wmesh)
    bm.free()
    wobj = bpy.data.objects.new("Room_Walls_Open_Ceiling", wmesh)
    wobj.data.materials.append(wall_mat)
    col.objects.link(wobj)


def import_glb_into_collection(glb_path: Path, col: bpy.types.Collection) -> list[bpy.types.Object]:
    before = set(bpy.data.objects)
    bpy.ops.import_scene.gltf(filepath=str(glb_path))
    added = [o for o in (set(bpy.data.objects) - before)]
    for obj in added:
        for c in list(obj.users_collection):
            c.objects.unlink(obj)
        col.objects.link(obj)
    return added


def look_at(obj: bpy.types.Object, target: tuple[float, float, float]) -> None:
    d = Vector(target) - obj.location
    obj.rotation_euler = d.to_track_quat("-Z", "Y").to_euler()


def main() -> None:
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.unit_settings.system = "METRIC"
    scene.unit_settings.scale_length = 1.0
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.samples = 24
    scene.cycles.transparent_max_bounces = 8
    scene.view_settings.view_transform = "Standard"
    scene.view_settings.look = "None"

    world = bpy.data.worlds.new("Night_World")
    scene.world = world
    nt = world.node_tree
    bg = nt.nodes.get("Background")
    bg.inputs[0].default_value = (0.002, 0.005, 0.014, 1.0)
    bg.inputs[1].default_value = 0.5

    col_room = bpy.data.collections.new("01_Room_Skylight")
    col_sky = bpy.data.collections.new("02_Real_Sky_180m")
    col_aurora = bpy.data.collections.new("03_Aurora_120m")
    col_clouds = bpy.data.collections.new("04_Night_Clouds_96m")
    col_tree = bpy.data.collections.new("05_Hero_Christmas_Tree")
    col_cams = bpy.data.collections.new("06_Review_Cameras")
    for c in (col_room, col_sky, col_aurora, col_clouds, col_tree, col_cams):
        scene.collection.children.link(c)

    # 1. Room with open roof skylight at z = 2.75 m
    build_room_with_open_ceiling(col_room)

    # 2. 180 m Sky Hemisphere + all 3 6K photographic materials
    mat_nordic = make_sky_material("Mat_Sky_Nordic_6K", SKY_DIR / "sky_nordic_6k.webp")
    mat_christmas = make_sky_material("Mat_Sky_Christmas_6K", SKY_DIR / "sky_christmas_6k.webp")
    mat_midnight = make_sky_material("Mat_Sky_Midnight_6K", SKY_DIR / "sky_midnight_6k.webp")
    mat_christmas.use_fake_user = True
    mat_midnight.use_fake_user = True

    sky_objs = import_glb_into_collection(MODELS_DIR / "sky_hemisphere.glb", col_sky)
    for o in sky_objs:
        if o.type == "MESH":
            o.name = "Sky_Hemisphere_180m"
            o.location.z = 2.75 + 0.40
            o.data.materials.clear()
            o.data.materials.append(mat_nordic)

    # 3. 118.5..136.2 m High-Altitude 3D Aurora Curtains
    aurora_tex_path = generate_aurora_texture(TEX_DIR / "review_aurora_nordic.png", theme_idx=0)
    aurora_tex_xmas = generate_aurora_texture(TEX_DIR / "review_aurora_christmas.png", theme_idx=1)
    mat_aurora_xmas = make_additive_aurora_material("Mat_Aurora_Christmas", aurora_tex_xmas, gain=0.76)
    mat_aurora_xmas.use_fake_user = True

    gains = (0.82 * 0.92, 0.82 * 0.72, 0.82 * 0.78)
    for idx, gain in enumerate(gains, start=1):
        objs = import_glb_into_collection(MODELS_DIR / f"aurora_curtain_{idx}.glb", col_aurora)
        amat = make_additive_aurora_material(f"Mat_Aurora_Nordic_{idx}", aurora_tex_path, gain=gain)
        for o in objs:
            if o.type == "MESH":
                o.name = f"Aurora_Curtain_{idx}_120m"
                o.location.z = 2.75 + 0.40
                o.data.materials.clear()
                o.data.materials.append(amat)

    # 4. 96 m Wispy Translucent Moonlit Winter Night Clouds
    cloud_tex_path = generate_night_cloud_texture(TEX_DIR / "review_night_clouds.png")
    cloud_mat = make_cloud_material("Mat_Night_Clouds_96m", cloud_tex_path)
    cloud_objs = import_glb_into_collection(MODELS_DIR / "sky_hemisphere.glb", col_clouds)
    for o in cloud_objs:
        if o.type == "MESH":
            o.name = "Night_Clouds_Canopy_96m"
            o.location.z = 2.75 + 0.40
            s = 96.0 / 180.0
            o.scale = (s, s, s)
            o.data.materials.clear()
            o.data.materials.append(cloud_mat)

    # 5. Hero Nordmann Fir Christmas Tree standing at (0, 1.35, 0) inside the room
    tree_root = bpy.data.objects.new("Hero_Tree_Root", None)
    tree_root.location = (0.0, 1.35, 0.0)
    col_tree.objects.link(tree_root)
    for part in ("hero_tree_base.glb", "hero_tree_foliage.glb", "hero_tree_decor.glb", "hero_tree_star.glb"):
        added = import_glb_into_collection(MODELS_DIR / part, col_tree)
        for o in added:
            if o.parent is None:
                o.parent = tree_root
                if part == "hero_tree_star.glb":
                    o.location.z += 1.965

    # Lighting matching PICO Space Pro scene
    sun_d = bpy.data.lights.new("Sky_Directional_Light", type="SUN")
    sun_d.energy = 1.4
    sun_d.color = (0.84, 0.93, 0.98)
    sun_o = bpy.data.objects.new("Sky_Directional_Light", sun_d)
    sun_o.rotation_euler = (math.radians(52), math.radians(15), math.radians(20))
    col_tree.objects.link(sun_o)

    warm_d = bpy.data.lights.new("Tree_Crown_Warm_Light", type="POINT")
    warm_d.energy = 38.0
    warm_d.color = (1.0, 0.824, 0.541)
    warm_o = bpy.data.objects.new("Tree_Crown_Warm_Light", warm_d)
    warm_o.location = (0.16, 1.00, 1.08)
    col_tree.objects.link(warm_o)

    rim_d = bpy.data.lights.new("Tree_Rim_Sky_Light", type="POINT")
    rim_d.energy = 32.0
    rim_d.color = (0.64, 0.92, 0.94)
    rim_o = bpy.data.objects.new("Tree_Rim_Sky_Light", rim_d)
    rim_o.location = (-0.62, 0.78, 2.24)
    col_tree.objects.link(rim_o)

    # 6. Review Cameras (all clip_end = 1000 m so 180 m sky is never clipped!)
    def add_cam(name: str, loc: tuple[float, float, float], target: tuple[float, float, float], lens: float = 18.0):
        cd = bpy.data.cameras.new(name)
        cd.lens = lens
        cd.sensor_width = 36.0
        cd.clip_start = 0.05
        cd.clip_end = 1000.0
        co = bpy.data.objects.new(name, cd)
        co.location = loc
        look_at(co, target)
        col_cams.objects.link(co)
        return co

    cam_lookup = add_cam("Cam_01_Standing_Lookup", (0.0, -1.25, 1.55), (0.35, 1.80, 6.20), lens=18.0)
    add_cam("Cam_02_Room_And_Tree", (0.0, -1.75, 1.48), (0.0, 1.35, 1.55), lens=24.0)
    add_cam("Cam_03_Outer_Scale_180m", (0.0, -320.0, 140.0), (0.0, 0.0, 60.0), lens=32.0)

    scene.camera = cam_lookup
    scene.render.resolution_x = 1280
    scene.render.resolution_y = 900
    scene.render.filepath = str(PREVIEW_OUT)

    # Render quick verification preview of standing-in-room looking up through open ceiling
    bpy.ops.render.render(write_still=True)
    print(f"[Preview] Saved {PREVIEW_OUT}")

    # Configure viewport clip_end & Material Preview before saving .blend
    for screen in bpy.data.screens:
        for area in screen.areas:
            if area.type == "VIEW_3D":
                for space in area.spaces:
                    if space.type == "VIEW_3D":
                        space.clip_start = 0.05
                        space.clip_end = 2000.0
                        space.shading.type = "MATERIAL"
                        if space.region_3d:
                            space.region_3d.view_perspective = "CAMERA"

    BLEND_OUT.parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.wm.save_as_mainfile(filepath=str(BLEND_OUT))
    print(f"[Save] Saved {BLEND_OUT} ({BLEND_OUT.stat().st_size / (1024*1024):.2f} MB)")


if __name__ == "__main__":
    main()
