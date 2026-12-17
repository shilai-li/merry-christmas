#!/usr/bin/env python3
"""
Builds assets/blender/winter_sky.blend, exports app/src/main/assets/models/sky_hemisphere.glb,
and renders the three 6144x6144 Cycles upper-hemisphere azimuthal winter night sky HDR passes
for final astronomical starfield & crescent moon compositing.

Run via:
    blender --background --python assets/blender/build_winter_sky.py -- [--res 6144] [--samples 4] [--skip-render]
"""

import argparse
import math
import os
import sys
import time
import bmesh
import bpy
import numpy as np
from mathutils import Euler, Vector

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
BLEND_OUT = os.path.join(REPO_ROOT, "assets", "blender", "winter_sky.blend")
GLB_OUT = os.path.join(REPO_ROOT, "app", "src", "main", "assets", "models", "sky_hemisphere.glb")

# Galactic North Pole in Blender Z-up: az=30 deg, el=16 deg
# Places the Milky Way spine sweeping gracefully overhead (peak el=74 deg at az=210 deg)
# from az=300 deg (Cygnus) to az=120 deg (Cassiopeia), leaving a deep velvet dark sky bay
# around the crescent moon at (az=35 deg, el=42 deg).
GAL_AZ_RAD = math.radians(30.0)
GAL_EL_RAD = math.radians(16.0)
GAL_POLE = (
    math.cos(GAL_EL_RAD) * math.sin(GAL_AZ_RAD),
    math.cos(GAL_EL_RAD) * math.cos(GAL_AZ_RAD),
    math.sin(GAL_EL_RAD),
)

# Moon direction in Blender Z-up: az=35 deg, el=42 deg
MOON_AZ_RAD = math.radians(35.0)
MOON_EL_RAD = math.radians(42.0)
MOON_DIR = (
    math.cos(MOON_EL_RAD) * math.sin(MOON_AZ_RAD),
    math.cos(MOON_EL_RAD) * math.cos(MOON_AZ_RAD),
    math.sin(MOON_EL_RAD),
)

# Three rich winter night sky themes (linear RGB values calibrated for deep night contrast)
THEMES = {
    "nordic": {
        "world_name": "World_Nordic_Emerald",
        "zenith_color": (0.0010, 0.0028, 0.0085),
        "mid_sky_color": (0.0032, 0.0095, 0.0240),
        "horizon_color": (0.0110, 0.0360, 0.0640),
        "horizon_warmth": (0.0065, 0.0240, 0.0380),
        "mw_outer_color": (0.0420, 0.0880, 0.1450),
        "mw_core_color": (0.1450, 0.1720, 0.2200),
        "mw_nebula_color": (0.0320, 0.1450, 0.1300),
        "mw_strength": 1.22,
        "dust_strength": 0.89,
        "airglow_primary": (0.0120, 0.1450, 0.1050),
        "airglow_secondary": (0.0160, 0.0820, 0.1450),
        "airglow_strength": 0.30,
        "moon_halo_color": (0.1100, 0.1850, 0.2800),
        "moon_color": (0.92, 0.96, 1.00),
        "noise_offset": (1.7, -3.2, 0.9),
    },
    "christmas": {
        "world_name": "World_Christmas_Starlight",
        "zenith_color": (0.0020, 0.0014, 0.0092),
        "mid_sky_color": (0.0085, 0.0052, 0.0255),
        "horizon_color": (0.0320, 0.0170, 0.0420),
        "horizon_warmth": (0.0420, 0.0220, 0.0280),
        "mw_outer_color": (0.1050, 0.0720, 0.1350),
        "mw_core_color": (0.2550, 0.1820, 0.1120),
        "mw_nebula_color": (0.2200, 0.0560, 0.0950),
        "mw_strength": 1.28,
        "dust_strength": 0.87,
        "airglow_primary": (0.1350, 0.0380, 0.0720),
        "airglow_secondary": (0.1400, 0.0950, 0.0450),
        "airglow_strength": 0.24,
        "moon_halo_color": (0.2500, 0.1850, 0.1100),
        "moon_color": (1.00, 0.91, 0.74),
        "noise_offset": (4.3, 1.9, -2.4),
    },
    "midnight": {
        "world_name": "World_Midnight_Clear",
        "zenith_color": (0.0005, 0.0012, 0.0046),
        "mid_sky_color": (0.0022, 0.0052, 0.0165),
        "horizon_color": (0.0110, 0.0250, 0.0620),
        "horizon_warmth": (0.0080, 0.0180, 0.0480),
        "mw_outer_color": (0.0520, 0.0950, 0.1850),
        "mw_core_color": (0.1850, 0.2150, 0.2900),
        "mw_nebula_color": (0.0720, 0.0920, 0.2200),
        "mw_strength": 1.38,
        "dust_strength": 0.92,
        "airglow_primary": (0.0150, 0.0420, 0.1100),
        "airglow_secondary": (0.0280, 0.0520, 0.1250),
        "airglow_strength": 0.16,
        "moon_halo_color": (0.1350, 0.1850, 0.2950),
        "moon_color": (0.94, 0.97, 1.00),
        "noise_offset": (-2.6, 5.1, 1.3),
    },
}


def parse_args():
    argv = sys.argv
    if "--" in argv:
        argv = argv[argv.index("--") + 1:]
    else:
        argv = []
    parser = argparse.ArgumentParser()
    parser.add_argument("--res", type=int, default=6144)
    parser.add_argument("--samples", type=int, default=4)
    parser.add_argument("--hdr-dir", type=str, default="/tmp/sky_hdr_6k")
    parser.add_argument("--themes", type=str, default="nordic,christmas,midnight")
    parser.add_argument("--skip-render", action="store_true")
    parser.add_argument("--device", type=str, default="GPU", choices=["GPU", "CPU"])
    return parser.parse_args(argv)


def reset_scene():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.unit_settings.system = "METRIC"
    scene.unit_settings.scale_length = 1.0
    scene.render.engine = "CYCLES"
    scene.cycles.use_denoising = False
    scene.cycles.max_bounces = 1
    scene.cycles.diffuse_bounces = 0
    scene.cycles.glossy_bounces = 0
    scene.cycles.transmission_bounces = 0
    scene.cycles.volume_bounces = 0
    scene.cycles.transparent_max_bounces = 1
    scene.view_settings.view_transform = "AgX"
    scene.view_settings.look = "None"
    return scene


def configure_cycles_device(scene, device_pref="GPU"):
    if device_pref == "GPU":
        prefs = bpy.context.preferences.addons["cycles"].preferences
        for backend in ("ONEAPI", "CUDA", "OPTIX", "HIP"):
            try:
                prefs.compute_device_type = backend
                prefs.refresh_devices()
                gpu_devs = [d for d in prefs.devices if d.type == backend]
                if gpu_devs:
                    for d in prefs.devices:
                        d.use = (d.type == backend)
                    scene.cycles.device = "GPU"
                    print(f"[Cycles] Using GPU backend={backend}: {[d.name for d in gpu_devs]}")
                    return
            except Exception:
                continue
    scene.cycles.device = "CPU"
    print("[Cycles] Falling back to CPU")


def build_sky_dome_mesh(sky_collection):
    """
    Creates the smooth upper-hemisphere sky dome mesh (radius=12.0 m, skirt down to z=-1.2 m
    in Blender Z-up -> y=-1.2 m in glTF Y-up) with INWARD-facing normals and exact
    Equidistant Azimuthal UV mapping matching our 180 deg FISHEYE_EQUIDISTANT camera.
    """
    radius = 12.0
    n_az = 72
    # Elevation rings (deg): skirt at -5.739 deg (y=-1.2 m), exact horizon at 0 deg,
    # then 29 smooth rings up to 87 deg + exact zenith pole at 90 deg.
    el_degs = [-5.73917] + [90.0 * (i / 30.0) for i in range(30)]  # 0..87 deg

    mesh = bpy.data.meshes.new("sky_hemisphere_mesh")
    obj = bpy.data.objects.new("sky_hemisphere", mesh)
    sky_collection.objects.link(obj)

    bm = bmesh.new()
    uv_layer = bm.loops.layers.uv.new("UVMap")

    rings = []
    for el_deg in el_degs:
        el = math.radians(el_deg)
        cos_el = math.cos(el)
        sin_el = math.sin(el)
        ring = []
        for j in range(n_az):
            az = 2.0 * math.pi * j / n_az
            # Blender Z-up: az=0 -> +Y (glTF -Z), az=90 -> +X (glTF +X), el=90 -> +Z (glTF +Y)
            xb = radius * cos_el * math.sin(az)
            yb = radius * cos_el * math.cos(az)
            zb = radius * sin_el
            ring.append(bm.verts.new((xb, yb, zb)))
        rings.append(ring)

    zenith_vert = bm.verts.new((0.0, 0.0, radius))

    # Build quads with INWARD-facing winding (viewed from inside origin looking outward, CCW):
    # As j increases, az increases (clockwise from above, rightward when looking outward),
    # and as r_idx increases, el increases (upward).
    # Looking from origin outward at (az, el): right = +j, up = +r_idx.
    # For inward normal (pointing toward origin = toward viewer), CCW from viewer is:
    # (v00, v01_right, v11_up_right, v10_up).
    # Let's verify cross((v01 - v00), (v10 - v00)) = right x up = TOWARD VIEWER (inward)!
    # Wait: in right-handed coords, if viewer looks along +F, right=+R, up=+U:
    # R x U = -F (pointing BACK toward viewer = INWARD!). Yes!
    for r_idx in range(len(rings) - 1):
        r0 = rings[r_idx]
        r1 = rings[r_idx + 1]
        for j in range(n_az):
            jn = (j + 1) % n_az
            bm.faces.new((r0[j], r0[jn], r1[jn], r1[j]))

    # Top cap triangles meeting zenith_vert (inward-facing: v0, v1_right, zenith)
    top_ring = rings[-1]
    for j in range(n_az):
        jn = (j + 1) % n_az
        bm.faces.new((top_ring[j], top_ring[jn], zenith_vert))

    bm.faces.ensure_lookup_table()
    bm.normal_update()

    # Verify every single face normal points INWARD toward origin
    inward_dots = [f.normal.dot(-f.calc_center_median().normalized()) for f in bm.faces]
    min_dot = min(inward_dots)
    if min_dot < 0.9:
        # Safety flip if ever needed
        bmesh.ops.reverse_faces(bm, faces=bm.faces)
        bm.normal_update()
        inward_dots = [f.normal.dot(-f.calc_center_median().normalized()) for f in bm.faces]
        min_dot = min(inward_dots)
    print(f"[SkyDome] Built {len(bm.verts)} verts, {len(bm.faces)} faces; min inward normal dot={min_dot:.4f}")
    assert min_dot > 0.95, f"Expected inward-facing normals, got min_dot={min_dot}"

    # Assign exact Equidistant Azimuthal UVs matching SkyCam (rotation_euler=(pi, 0, 0)):
    # In Blender UV space (origin bottom-left):
    #   u_blender = 0.5 + r * (Xb / hypot(Xb, Yb))
    #   v_blender = 0.5 - r * (Yb / hypot(Xb, Yb))
    # On glTF export (v_gltf = 1 - v_blender, Xg=Xb, Yg=Zb, Zg=-Yb):
    #   u_gltf = 0.5 + r * (Xg / hypot(Xg, Zg))
    #   v_gltf = 0.5 - r * (Zg / hypot(Xg, Zg))
    half_pi = math.pi * 0.5
    for face in bm.faces:
        face.smooth = True
        for loop in face.loops:
            v = loop.vert.co
            p = v.normalized()
            horiz = math.hypot(p.x, p.y)
            if horiz < 1e-6:
                u_b, v_b = 0.5, 0.5
            else:
                dz_clamped = max(0.0, min(1.0, p.z))
                theta = math.acos(dz_clamped)
                r = (theta / half_pi) * 0.5
                u_b = 0.5 + r * (p.x / horiz)
                v_b = 0.5 - r * (p.y / horiz)
            loop[uv_layer].uv = (u_b, v_b)

    bm.to_mesh(mesh)
    bm.free()

    # Clean placeholder unlit-style material named 'sky_dome_mat'
    mat = bpy.data.materials.new(name="sky_dome_mat")
    mat.use_backface_culling = True
    nt = mat.node_tree
    nt.nodes.clear()
    bg = nt.nodes.new("ShaderNodeBackground")
    bg.inputs["Color"].default_value = (1.0, 1.0, 1.0, 1.0)
    bg.inputs["Strength"].default_value = 1.0
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    nt.links.new(bg.outputs["Background"], out.inputs["Surface"])
    obj.data.materials.append(mat)
    return obj


def build_sky_camera(studio_collection):
    cam_data = bpy.data.cameras.new("SkyCam")
    cam_data.type = "PANO"
    cam_data.panorama_type = "FISHEYE_EQUIDISTANT"
    cam_data.fisheye_fov = math.pi  # exact 180 deg upper hemisphere
    cam_data.clip_start = 0.01
    cam_data.clip_end = 1000.0
    cam_obj = bpy.data.objects.new("SkyCam", cam_data)
    studio_collection.objects.link(cam_obj)
    cam_obj.location = (0.0, 0.0, 0.0)
    cam_obj.rotation_euler = Euler((math.pi, 0.0, 0.0), "XYZ")
    return cam_obj


def add_vec_math(nt, op, a=None, b=None, scale=None, loc=(0, 0)):
    n = nt.nodes.new("ShaderNodeVectorMath")
    n.operation = op
    n.location = loc
    if a is not None:
        if isinstance(a, tuple):
            n.inputs[0].default_value = a
        else:
            nt.links.new(a, n.inputs[0])
    if b is not None:
        if isinstance(b, tuple):
            n.inputs[1].default_value = b
        else:
            nt.links.new(b, n.inputs[1])
    if scale is not None:
        n.inputs["Scale"].default_value = scale
    return n


def add_math(nt, op, a=None, b=None, clamp=False, loc=(0, 0)):
    n = nt.nodes.new("ShaderNodeMath")
    n.operation = op
    n.use_clamp = clamp
    n.location = loc
    if a is not None:
        if isinstance(a, (int, float)):
            n.inputs[0].default_value = float(a)
        else:
            nt.links.new(a, n.inputs[0])
    if b is not None:
        if isinstance(b, (int, float)):
            n.inputs[1].default_value = float(b)
        else:
            nt.links.new(b, n.inputs[1])
    return n


def add_rgb_mix(nt, blend_type, fac, col_a, col_b, clamp_fac=True, loc=(0, 0)):
    n = nt.nodes.new("ShaderNodeMix")
    n.data_type = "RGBA"
    n.blend_type = blend_type
    n.clamp_factor = clamp_fac
    n.clamp_result = False
    n.location = loc
    if isinstance(fac, (int, float)):
        n.inputs["Factor"].default_value = float(fac)
    else:
        nt.links.new(fac, n.inputs["Factor"])
    if isinstance(col_a, tuple):
        n.inputs["A"].default_value = (*col_a, 1.0)
    else:
        nt.links.new(col_a, n.inputs["A"])
    if isinstance(col_b, tuple):
        n.inputs["B"].default_value = (*col_b, 1.0)
    else:
        nt.links.new(col_b, n.inputs["B"])
    return n


def add_map_range(nt, val, fmin, fmax, tmin=0.0, tmax=1.0, clamp=True, interp="SMOOTHSTEP", loc=(0, 0)):
    n = nt.nodes.new("ShaderNodeMapRange")
    n.clamp = clamp
    n.interpolation_type = interp
    n.location = loc
    nt.links.new(val, n.inputs["Value"])
    n.inputs["From Min"].default_value = fmin
    n.inputs["From Max"].default_value = fmax
    n.inputs["To Min"].default_value = tmin
    n.inputs["To Max"].default_value = tmax
    return n


def build_winter_sky_world(theme_key, cfg, include_shader_moon=True):
    """
    Constructs a rich 3D-ray-driven Cycles World shader with:
      1. Deep velvety night zenith -> subtle atmospheric twilight horizon gradient
      2. Volumetric domain-warped 3D Milky Way star clouds & glowing galactic core
      3. High-detail branching dark interstellar dust rifts (Great Rift)
      4. Theme-specific H-II nebula pockets & high-altitude atmospheric aurora airglow
      5. Soft lunar Mie atmospheric halo (and optional crescent moon disc in .blend)
    """
    world = bpy.data.worlds.new(cfg["world_name"])
    nt = world.node_tree
    nt.nodes.clear()

    # Ray direction D (normalized 3D vector in Blender Z-up)
    tc = nt.nodes.new("ShaderNodeTexCoord")
    tc.location = (-1600, 0)
    d_norm = add_vec_math(nt, "NORMALIZE", tc.outputs["Generated"], loc=(-1400, 0))
    sep = nt.nodes.new("ShaderNodeSeparateXYZ")
    sep.location = (-1200, 260)
    nt.links.new(d_norm.outputs["Vector"], sep.inputs["Vector"])

    # Clamped elevation sin(el) = max(dz, 0)
    dz_pos = add_math(nt, "MAXIMUM", sep.outputs["Z"], 0.0, loc=(-1000, 260))
    one_minus_dz = add_math(nt, "SUBTRACT", 1.0, dz_pos.outputs["Value"], clamp=True, loc=(-820, 260))

    # 1. Atmospheric Zenith -> Mid -> Horizon Gradient
    mid_fac = add_math(nt, "POWER", one_minus_dz.outputs["Value"], 1.55, clamp=True, loc=(-640, 340))
    hor_fac = add_math(nt, "POWER", one_minus_dz.outputs["Value"], 4.2, clamp=True, loc=(-640, 180))

    sky_zm = add_rgb_mix(nt, "MIX", mid_fac.outputs["Value"], cfg["zenith_color"], cfg["mid_sky_color"], loc=(-420, 340))
    sky_base = add_rgb_mix(nt, "MIX", hor_fac.outputs["Value"], sky_zm.outputs["Result"], cfg["horizon_color"], loc=(-200, 300))

    # Subtle directional twilight glow variation around horizon azimuth
    hor_noise = nt.nodes.new("ShaderNodeTexNoise")
    hor_noise.location = (-640, 20)
    hor_noise.inputs["Scale"].default_value = 1.6
    hor_noise.inputs["Detail"].default_value = 4.0
    hor_noise.inputs["Roughness"].default_value = 0.55
    d_off = add_vec_math(nt, "ADD", d_norm.outputs["Vector"], cfg["noise_offset"], loc=(-1180, -140))
    nt.links.new(d_off.outputs["Vector"], hor_noise.inputs["Vector"])
    hor_var = add_math(nt, "MULTIPLY", hor_fac.outputs["Value"], hor_noise.outputs["Fac"], clamp=True, loc=(-420, 40))
    sky_atmo = add_rgb_mix(nt, "ADD", hor_var.outputs["Value"], sky_base.outputs["Result"], cfg["horizon_warmth"], loc=(20, 280))

    # 2. Tilted 3D Milky Way Galactic Band + Domain Warping
    # Galactic latitude b = dot(D, GAL_POLE)
    gal_b = add_vec_math(nt, "DOT_PRODUCT", d_norm.outputs["Vector"], GAL_POLE, loc=(-1180, -340))

    # Domain warp noise for organic swirling star clouds
    warp_n = nt.nodes.new("ShaderNodeTexNoise")
    warp_n.location = (-1000, -540)
    warp_n.inputs["Scale"].default_value = 2.4
    warp_n.inputs["Detail"].default_value = 6.0
    warp_n.inputs["Roughness"].default_value = 0.58
    nt.links.new(d_off.outputs["Vector"], warp_n.inputs["Vector"])

    warp_centered = add_vec_math(nt, "SUBTRACT", warp_n.outputs["Color"], (0.5, 0.5, 0.5), loc=(-800, -540))
    warp_scaled = add_vec_math(nt, "SCALE", warp_centered.outputs["Vector"], scale=0.34, loc=(-620, -540))
    d_warped = add_vec_math(nt, "ADD", d_off.outputs["Vector"], warp_scaled.outputs["Vector"], loc=(-440, -540))

    # Slightly meandered galactic latitude
    b_jitter = add_math(nt, "SUBTRACT", warp_n.outputs["Fac"], 0.5, loc=(-800, -340))
    b_jitter_s = add_math(nt, "MULTIPLY", b_jitter.outputs["Value"], 0.085, loc=(-620, -340))
    b_eff = add_math(nt, "ADD", gal_b.outputs["Value"], b_jitter_s.outputs["Value"], loc=(-440, -340))

    # Broad outer Milky Way Gaussian envelope: exp(-(b / 0.25)^2)
    b_broad_div = add_math(nt, "DIVIDE", b_eff.outputs["Value"], 0.24, loc=(-260, -260))
    b_broad_sq = add_math(nt, "POWER", b_broad_div.outputs["Value"], 2.0, loc=(-100, -260))
    b_broad_neg = add_math(nt, "MULTIPLY", b_broad_sq.outputs["Value"], -1.0, loc=(60, -260))
    mw_broad_env = add_math(nt, "EXPONENT", b_broad_neg.outputs["Value"], clamp=True, loc=(220, -260))

    # Inner bright star-cloud spine envelope: exp(-(b / 0.115)^2)
    b_core_div = add_math(nt, "DIVIDE", b_eff.outputs["Value"], 0.115, loc=(-260, -400))
    b_core_sq = add_math(nt, "POWER", b_core_div.outputs["Value"], 2.0, loc=(-100, -400))
    b_core_neg = add_math(nt, "MULTIPLY", b_core_sq.outputs["Value"], -1.0, loc=(60, -400))
    mw_core_env = add_math(nt, "EXPONENT", b_core_neg.outputs["Value"], clamp=True, loc=(220, -400))

    # Multi-scale FBM star clouds
    cloud_coarse = nt.nodes.new("ShaderNodeTexNoise")
    cloud_coarse.location = (-260, -580)
    cloud_coarse.inputs["Scale"].default_value = 3.8
    cloud_coarse.inputs["Detail"].default_value = 10.0
    cloud_coarse.inputs["Roughness"].default_value = 0.62
    cloud_coarse.inputs["Distortion"].default_value = 0.25
    nt.links.new(d_warped.outputs["Vector"], cloud_coarse.inputs["Vector"])

    cloud_fine = nt.nodes.new("ShaderNodeTexNoise")
    cloud_fine.location = (-260, -800)
    cloud_fine.inputs["Scale"].default_value = 11.5
    cloud_fine.inputs["Detail"].default_value = 12.0
    cloud_fine.inputs["Roughness"].default_value = 0.65
    nt.links.new(d_warped.outputs["Vector"], cloud_fine.inputs["Vector"])

    cloud_coarse_r = add_map_range(nt, cloud_coarse.outputs["Fac"], 0.30, 0.78, 0.15, 1.0, loc=(-40, -580))
    cloud_fine_r = add_map_range(nt, cloud_fine.outputs["Fac"], 0.28, 0.76, 0.45, 1.25, loc=(-40, -800))
    cloud_detail = add_math(nt, "MULTIPLY", cloud_coarse_r.outputs["Result"], cloud_fine_r.outputs["Result"], loc=(180, -640))

    # Broad + Core star-cloud brightness
    mw_outer_mask = add_math(nt, "MULTIPLY", mw_broad_env.outputs["Value"], cloud_detail.outputs["Value"], loc=(400, -300))
    mw_core_raw = add_math(nt, "MULTIPLY", mw_core_env.outputs["Value"], cloud_detail.outputs["Value"], loc=(400, -460))
    mw_core_pow = add_math(nt, "POWER", mw_core_raw.outputs["Value"], 1.45, clamp=True, loc=(560, -460))

    # 3. Dark Interstellar Dust Rift (The Great Rift)
    b_rift_off = add_math(nt, "ADD", b_eff.outputs["Value"], 0.014, loc=(-260, -1000))
    b_rift_div = add_math(nt, "DIVIDE", b_rift_off.outputs["Value"], 0.072, loc=(-100, -1000))
    b_rift_sq = add_math(nt, "POWER", b_rift_div.outputs["Value"], 2.0, loc=(60, -1000))
    b_rift_neg = add_math(nt, "MULTIPLY", b_rift_sq.outputs["Value"], -1.0, loc=(220, -1000))
    rift_env = add_math(nt, "EXPONENT", b_rift_neg.outputs["Value"], clamp=True, loc=(380, -1000))

    rift_noise = nt.nodes.new("ShaderNodeTexNoise")
    rift_noise.location = (-260, -1180)
    rift_noise.inputs["Scale"].default_value = 6.8
    rift_noise.inputs["Detail"].default_value = 14.0
    rift_noise.inputs["Roughness"].default_value = 0.68
    rift_noise.inputs["Distortion"].default_value = 0.55
    nt.links.new(d_warped.outputs["Vector"], rift_noise.inputs["Vector"])

    # Branching dark tendrils: sharp filaments where rift_noise > 0.44
    rift_fil = add_map_range(nt, rift_noise.outputs["Fac"], 0.41, 0.66, 0.0, 1.0, loc=(-40, -1180))
    rift_fine = nt.nodes.new("ShaderNodeTexNoise")
    rift_fine.location = (-260, -1380)
    rift_fine.inputs["Scale"].default_value = 18.0
    rift_fine.inputs["Detail"].default_value = 10.0
    rift_fine.inputs["Roughness"].default_value = 0.70
    nt.links.new(d_warped.outputs["Vector"], rift_fine.inputs["Vector"])
    rift_fine_r = add_map_range(nt, rift_fine.outputs["Fac"], 0.32, 0.72, 0.55, 1.0, loc=(-40, -1380))
    rift_comb = add_math(nt, "MULTIPLY", rift_fil.outputs["Result"], rift_fine_r.outputs["Result"], loc=(180, -1220))
    rift_mask = add_math(nt, "MULTIPLY", rift_env.outputs["Value"], rift_comb.outputs["Value"], clamp=True, loc=(560, -1060))
    rift_atten = add_math(nt, "MULTIPLY", rift_mask.outputs["Value"], cfg["dust_strength"], clamp=True, loc=(720, -1060))
    dust_trans = add_math(nt, "SUBTRACT", 1.0, rift_atten.outputs["Value"], clamp=True, loc=(880, -1060))

    # Fade Milky Way gently very close to the horizon (atmospheric extinction below el ~8 deg)
    ext_fac = add_map_range(nt, dz_pos.outputs["Value"], 0.02, 0.24, 0.18, 1.0, loc=(560, -160))

    # Colorize Milky Way outer + core + H-II nebula pockets
    mw_col_1 = add_rgb_mix(nt, "MIX", mw_outer_mask.outputs["Value"], (0.0, 0.0, 0.0), cfg["mw_outer_color"], loc=(760, -300))
    mw_col_2 = add_rgb_mix(nt, "ADD", mw_core_pow.outputs["Value"], mw_col_1.outputs["Result"], cfg["mw_core_color"], loc=(960, -380))

    # H-II emission nebulae pockets along the galactic spine
    neb_noise = nt.nodes.new("ShaderNodeTexNoise")
    neb_noise.location = (560, -760)
    neb_noise.inputs["Scale"].default_value = 5.2
    neb_noise.inputs["Detail"].default_value = 8.0
    neb_noise.inputs["Roughness"].default_value = 0.60
    nt.links.new(d_warped.outputs["Vector"], neb_noise.inputs["Vector"])
    neb_pockets = add_map_range(nt, neb_noise.outputs["Fac"], 0.56, 0.78, 0.0, 0.85, loc=(760, -760))
    neb_mask = add_math(nt, "MULTIPLY", mw_core_env.outputs["Value"], neb_pockets.outputs["Result"], clamp=True, loc=(960, -760))
    mw_col_3 = add_rgb_mix(nt, "ADD", neb_mask.outputs["Value"], mw_col_2.outputs["Result"], cfg["mw_nebula_color"], loc=(1140, -480))

    # Apply dust absorption & horizon atmospheric extinction & theme strength
    mw_trans_ext = add_math(nt, "MULTIPLY", dust_trans.outputs["Value"], ext_fac.outputs["Result"], loc=(1120, -900))
    mw_scale_val = add_math(nt, "MULTIPLY", mw_trans_ext.outputs["Value"], cfg["mw_strength"], loc=(1280, -900))
    mw_final = add_vec_math(nt, "SCALE", mw_col_3.outputs["Result"], loc=(1360, -480))
    nt.links.new(mw_scale_val.outputs["Value"], mw_final.inputs["Scale"])

    sky_plus_mw = add_rgb_mix(nt, "ADD", 1.0, sky_atmo.outputs["Result"], mw_final.outputs["Vector"], loc=(1560, 120))

    # 4. Subtle High-Altitude Atmospheric Aurora Airglow Veil (el ~ 14..52 deg)
    # Soft wavy band in low-mid elevations so zenith stays crisp & 3D aurora ribbons pop on top
    air_el = add_map_range(nt, dz_pos.outputs["Value"], 0.14, 0.45, 0.0, 1.0, loc=(400, 560))
    air_el_top = add_map_range(nt, dz_pos.outputs["Value"], 0.42, 0.82, 1.0, 0.0, loc=(400, 740))
    air_band = add_math(nt, "MULTIPLY", air_el.outputs["Result"], air_el_top.outputs["Result"], clamp=True, loc=(620, 640))

    # Broad, silky atmospheric airglow veil (smooth low-frequency wash, never busy curls)
    d_air = add_vec_math(nt, "MULTIPLY", d_norm.outputs["Vector"], (1.35, 1.35, 0.70), loc=(400, 920))
    air_n = nt.nodes.new("ShaderNodeTexNoise")
    air_n.location = (620, 920)
    air_n.inputs["Scale"].default_value = 1.15
    air_n.inputs["Detail"].default_value = 3.5
    air_n.inputs["Roughness"].default_value = 0.48
    air_n.inputs["Distortion"].default_value = 0.18
    nt.links.new(d_air.outputs["Vector"], air_n.inputs["Vector"])

    air_shape = add_map_range(nt, air_n.outputs["Fac"], 0.38, 0.76, 0.0, 1.0, loc=(840, 920))
    air_mask = add_math(nt, "MULTIPLY", air_band.outputs["Value"], air_shape.outputs["Result"], clamp=True, loc=(1040, 760))
    air_str = add_math(nt, "MULTIPLY", air_mask.outputs["Value"], cfg["airglow_strength"], clamp=True, loc=(1220, 760))

    # Blend primary (lower) -> secondary (higher) airglow tint
    air_tint_fac = add_map_range(nt, dz_pos.outputs["Value"], 0.25, 0.68, 0.0, 1.0, loc=(1040, 560))
    air_col = add_rgb_mix(nt, "MIX", air_tint_fac.outputs["Result"], cfg["airglow_primary"], cfg["airglow_secondary"], loc=(1240, 560))
    sky_plus_air = add_rgb_mix(nt, "ADD", air_str.outputs["Value"], sky_plus_mw.outputs["Result"], air_col.outputs["Result"], loc=(1760, 220))

    # 5. Soft Lunar Mie Atmospheric Scattering Halo around Moon (az=35 deg, el=42 deg)
    moon_dot = add_vec_math(nt, "DOT_PRODUCT", d_norm.outputs["Vector"], MOON_DIR, loc=(1040, 1180))
    moon_dot_clamped = add_math(nt, "MAXIMUM", moon_dot.outputs["Value"], 0.0, loc=(1220, 1180))
    # Wide soft aureole (power 26) + tighter inner corona (power 160)
    halo_wide = add_math(nt, "POWER", moon_dot_clamped.outputs["Value"], 28.0, clamp=True, loc=(1400, 1260))
    halo_wide_s = add_math(nt, "MULTIPLY", halo_wide.outputs["Value"], 0.26, loc=(1580, 1260))
    halo_tight = add_math(nt, "POWER", moon_dot_clamped.outputs["Value"], 180.0, clamp=True, loc=(1400, 1100))
    halo_tight_s = add_math(nt, "MULTIPLY", halo_tight.outputs["Value"], 0.55, loc=(1580, 1100))
    halo_sum = add_math(nt, "ADD", halo_wide_s.outputs["Value"], halo_tight_s.outputs["Value"], loc=(1740, 1180))

    sky_with_halo = add_rgb_mix(nt, "ADD", halo_sum.outputs["Value"], sky_plus_air.outputs["Result"], cfg["moon_halo_color"], loc=(1980, 320))

    final_col_socket = sky_with_halo.outputs["Result"]

    # Optional procedural crescent moon inside the .blend shader itself so opening .blend is complete;
    # during HDR render for composite_6k_skies.py we composite an even crisper 4x supersampled
    # telescopic lunar crescent with maria/craters/earthshine & 30k pinpoint stars.
    if include_shader_moon:
        # Cosine of angular radius 1.55 deg -> cos(1.55 deg) = 0.999634
        moon_disc = add_map_range(nt, moon_dot.outputs["Value"], 0.99958, 0.99966, 0.0, 1.0, loc=(1740, 920))
        # Shadow offset vector for waxing crescent
        shadow_az = math.radians(36.35)
        shadow_el = math.radians(42.55)
        shadow_dir = (
            math.cos(shadow_el) * math.sin(shadow_az),
            math.cos(shadow_el) * math.cos(shadow_az),
            math.sin(shadow_el),
        )
        sh_dot = add_vec_math(nt, "DOT_PRODUCT", d_norm.outputs["Vector"], shadow_dir, loc=(1540, 760))
        sh_disc = add_map_range(nt, sh_dot.outputs["Value"], 0.99955, 0.99968, 1.0, 0.0, loc=(1740, 760))
        crescent = add_math(nt, "MULTIPLY", moon_disc.outputs["Result"], sh_disc.outputs["Result"], clamp=True, loc=(1940, 840))
        crescent_s = add_math(nt, "MULTIPLY", crescent.outputs["Value"], 2.1, loc=(2100, 840))
        sky_moon = add_rgb_mix(nt, "ADD", crescent_s.outputs["Value"], final_col_socket, cfg["moon_color"], loc=(2220, 420))
        final_col_socket = sky_moon.outputs["Result"]

    bg = nt.nodes.new("ShaderNodeBackground")
    bg.location = (2440, 320)
    bg.inputs["Strength"].default_value = 1.0
    nt.links.new(final_col_socket, bg.inputs["Color"])

    out = nt.nodes.new("ShaderNodeOutputWorld")
    out.location = (2640, 320)
    nt.links.new(bg.outputs["Background"], out.inputs["Surface"])

    return world


def export_sky_hemisphere_glb(sky_obj):
    os.makedirs(os.path.dirname(GLB_OUT), exist_ok=True)
    bpy.ops.object.select_all(action="DESELECT")
    sky_obj.select_set(True)
    bpy.context.view_layer.objects.active = sky_obj
    bpy.ops.export_scene.gltf(
        filepath=GLB_OUT,
        export_format="GLB",
        use_selection=True,
        export_apply=True,
        export_yup=True,
        export_materials="EXPORT",
        export_lights=False,
        export_cameras=False,
    )
    size_kb = os.path.getsize(GLB_OUT) / 1024.0
    print(f"[Export] Saved {GLB_OUT} ({size_kb:.1f} KB)")


def render_world_to_npy(scene, world, out_npy_path, res, samples):
    """Renders the Cycles World at res x res linear float32 RGB via 16-bit half-float EXR -> .npy."""
    scene.world = world
    scene.render.resolution_x = res
    scene.render.resolution_y = res
    scene.render.resolution_percentage = 100
    scene.cycles.samples = samples
    scene.render.image_settings.file_format = "OPEN_EXR"
    scene.render.image_settings.color_mode = "RGB"
    scene.render.image_settings.color_depth = "16"

    exr_path = out_npy_path.replace(".npy", ".exr")
    scene.render.filepath = exr_path

    t0 = time.time()
    bpy.ops.render.render(write_still=True)
    t_render = time.time() - t0

    # Load EXR inside Blender and dump compact float16 .npy (top-down row order matching PIL)
    img = bpy.data.images.load(exr_path, check_existing=False)
    w, h = img.size
    buf = np.empty(w * h * 4, dtype=np.float32)
    img.pixels.foreach_get(buf)
    bpy.data.images.remove(img)
    os.remove(exr_path)

    # Blender images are bottom-to-top; flip vertically so row 0 is TOP of image (py=0, v_gltf=0)
    rgb = buf.reshape((h, w, 4))[::-1, :, :3].astype(np.float16)
    np.save(out_npy_path, rgb)
    print(f"[Render] {world.name} ({w}x{h}, {samples}spp) rendered in {t_render:.1f}s -> {out_npy_path}")


def main():
    args = parse_args()
    scene = reset_scene()
    configure_cycles_device(scene, args.device)

    # Collections: SkyDome (exportable mesh) and Studio (camera)
    sky_col = bpy.data.collections.new("SkyDome")
    studio_col = bpy.data.collections.new("Studio")
    scene.collection.children.link(sky_col)
    scene.collection.children.link(studio_col)

    sky_obj = build_sky_dome_mesh(sky_col)
    cam_obj = build_sky_camera(studio_col)
    scene.camera = cam_obj

    # Build the 3 self-contained Blender Worlds (with shader moon for interactive .blend viewing)
    blend_worlds = {}
    for key, cfg in THEMES.items():
        w = build_winter_sky_world(key, cfg, include_shader_moon=True)
        w.use_fake_user = True
        blend_worlds[key] = w
    scene.world = blend_worlds["nordic"]

    # Export sky_hemisphere.glb cleanly (SkyDome mesh only, zero lights/cameras)
    export_sky_hemisphere_glb(sky_obj)

    # Save assets/blender/winter_sky.blend
    os.makedirs(os.path.dirname(BLEND_OUT), exist_ok=True)
    bpy.ops.wm.save_as_mainfile(filepath=BLEND_OUT)
    print(f"[Save] Saved {BLEND_OUT} ({os.path.getsize(BLEND_OUT)/1024:.1f} KB)")

    if args.skip_render:
        return

    # Hide sky dome mesh during World fisheye render so camera sees pure 3D World sky
    sky_obj.hide_render = True
    os.makedirs(args.hdr_dir, exist_ok=True)

    selected = [t.strip() for t in args.themes.split(",") if t.strip() in THEMES]
    for key in selected:
        cfg = THEMES[key]
        # Render backdrop without shader moon disc (halo IS kept!), so composite_6k_skies.py
        # can composite the ultra-crisp 4x supersampled telescopic crescent moon + 30k stars
        render_world = build_winter_sky_world(key, cfg, include_shader_moon=False)
        out_npy = os.path.join(args.hdr_dir, f"sky_{key}_hdr.npy")
        render_world_to_npy(scene, render_world, out_npy, args.res, args.samples)


if __name__ == "__main__":
    main()
