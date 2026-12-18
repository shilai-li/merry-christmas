#!/usr/bin/env python3
"""
Builds assets/blender/winter_sky.blend, exports app/src/main/assets/models/sky_hemisphere.glb,
and renders the three 6144x6144 Cycles upper-hemisphere azimuthal winter night sky HDR passes
(deep obsidian-indigo atmosphere, dual-tone domain-warped 3D Milky Way with ridged Great Rift
dust lanes, interstellar dust-edge reddening, H-II emission & icy-blue reflection wisps, and
delicate lunar Mie aureole) for final compositing in composite_6k_skies.py.

Run via:
    blender --background --python assets/blender/build_winter_sky.py -- [--res 6144] [--samples 2] [--skip-render]
"""

import argparse
import math
import os
from pathlib import Path
import sys
import time
import bmesh
import bpy
import numpy as np
from mathutils import Euler

REPO_ROOT = Path(__file__).resolve().parents[2]
BLEND_OUT = REPO_ROOT / "assets" / "blender" / "winter_sky.blend"
GLB_OUT = REPO_ROOT / "app" / "src" / "main" / "assets" / "models" / "sky_hemisphere.glb"

# Galactic North Pole in Blender Z-up: az=30 deg, el=16 deg.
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

# Direction of the richer galactic star-cloud bulge (near az=265 deg, el=45 deg projected onto plane)
GAL_CORE_RAW = (
    math.cos(math.radians(42.0)) * math.sin(math.radians(248.0)),
    math.cos(math.radians(42.0)) * math.cos(math.radians(248.0)),
    math.sin(math.radians(42.0)),
)
_gc_dot = sum(a * b for a, b in zip(GAL_CORE_RAW, GAL_POLE))
_gc_proj = tuple(a - _gc_dot * b for a, b in zip(GAL_CORE_RAW, GAL_POLE))
_gc_len = math.sqrt(sum(c * c for c in _gc_proj))
GAL_CORE_DIR = tuple(c / _gc_len for c in _gc_proj)

# Moon direction in Blender Z-up: az=35 deg, el=42 deg (clear of Orion & Taurus constellations).
MOON_AZ_RAD = math.radians(35.0)
MOON_EL_RAD = math.radians(42.0)
MOON_DIR = (
    math.cos(MOON_EL_RAD) * math.sin(MOON_AZ_RAD),
    math.cos(MOON_EL_RAD) * math.cos(MOON_AZ_RAD),
    math.sin(MOON_EL_RAD),
)

# Three genuinely distinct winter night sky themes (linear RGB calibrated for deep OLED night contrast;
# zenith values land cleanly in sRGB #02050D..#040814 after filmic tonemapping).
THEMES = {
    "nordic": {
        "world_name": "World_Nordic_Emerald",
        "zenith_color": (0.00048, 0.00125, 0.00440),
        "mid_sky_color": (0.00165, 0.00460, 0.01320),
        "horizon_color": (0.00620, 0.02050, 0.03900),
        "horizon_warmth": (0.00380, 0.01450, 0.02100),
        "mw_outer_color": (0.0260, 0.0480, 0.0920),
        "mw_cloud_color": (0.0920, 0.1120, 0.1480),
        "mw_core_color": (0.1450, 0.1320, 0.1080),
        "mw_dust_redden": (0.0720, 0.0420, 0.0220),
        "mw_hii_color": (0.1850, 0.0440, 0.0880),
        "mw_refl_color": (0.0380, 0.1180, 0.2450),
        "mw_strength": 0.96,  # Subtle crisp Milky Way behind layered photorealistic aurora arcs
        "dust_strength": 0.91,
        "airglow_primary": (0.0060, 0.0360, 0.0280),
        "airglow_secondary": (0.0070, 0.0240, 0.0460),
        "airglow_strength": 0.16,
        "moon_halo_color": (0.0320, 0.0560, 0.0920),
        "moon_color": (0.94, 0.97, 1.00),
        "noise_offset": (1.7, -3.2, 0.9),
    },
    "christmas": {
        "world_name": "World_Christmas_Starlight",
        "zenith_color": (0.00095, 0.00080, 0.00520),
        "mid_sky_color": (0.00400, 0.00290, 0.01550),
        "horizon_color": (0.01950, 0.01080, 0.02850),
        "horizon_warmth": (0.02600, 0.01450, 0.01400),
        "mw_outer_color": (0.0480, 0.0400, 0.0920),
        "mw_cloud_color": (0.1450, 0.1220, 0.1050),
        "mw_core_color": (0.2850, 0.1950, 0.1020),
        "mw_dust_redden": (0.1350, 0.0680, 0.0280),
        "mw_hii_color": (0.2650, 0.0580, 0.1180),
        "mw_refl_color": (0.0620, 0.1180, 0.2550),
        "mw_strength": 1.16,  # Warm golden-champagne Milky Way harmonizing with festive aurora veil
        "dust_strength": 0.90,
        "airglow_primary": (0.0280, 0.0120, 0.0260),
        "airglow_secondary": (0.0300, 0.0180, 0.0160),
        "airglow_strength": 0.14,
        "moon_halo_color": (0.0580, 0.0460, 0.0320),
        "moon_color": (1.00, 0.93, 0.78),
        "noise_offset": (4.3, 1.9, -2.4),
    },
    "midnight": {
        "world_name": "World_Midnight_Clear",
        "zenith_color": (0.00030, 0.00072, 0.00310),
        "mid_sky_color": (0.00120, 0.00310, 0.01120),
        "horizon_color": (0.00580, 0.01550, 0.03900),
        "horizon_warmth": (0.00450, 0.01150, 0.03000),
        "mw_outer_color": (0.0380, 0.0680, 0.1420),
        "mw_cloud_color": (0.1480, 0.1580, 0.1950),
        "mw_core_color": (0.2450, 0.1950, 0.1320),  # Natural photographic warm-ivory star-cloud core
        "mw_dust_redden": (0.1280, 0.0660, 0.0300),
        "mw_hii_color": (0.2950, 0.0640, 0.1260),
        "mw_refl_color": (0.0560, 0.1580, 0.3400),
        "mw_strength": 1.38,  # Dramatic high-altitude stargazer's Milky Way (zero aurora!)
        "dust_strength": 0.94,
        "airglow_primary": (0.0055, 0.0140, 0.0380),
        "airglow_secondary": (0.0080, 0.0180, 0.0440),
        "airglow_strength": 0.10,
        "moon_halo_color": (0.0380, 0.0580, 0.0980),
        "moon_color": (0.96, 0.98, 1.00),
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
    parser.add_argument("--samples", type=int, default=2)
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
    Creates the ultra-smooth upper-hemisphere sky dome mesh (radius=180.0 m, skirt down to z=-18.0 m
    in Blender Z-up -> y=-18.0 m in glTF Y-up) with INWARD-facing normals and exact Equidistant
    Azimuthal UV mapping matching our 180 deg FISHEYE_EQUIDISTANT camera.
    At R=180 m, binocular vergence (<0.02 deg) is perceptually indistinguishable from optical
    infinity while staying cleanly inside PICO Spatial SDK's far clip plane.
    Uses 96 azimuth x 36 elevation rings (+ skirt) to eliminate any horizon faceting or UV chord drift.
    """
    radius = 180.0
    n_az = 96
    n_el = 36
    el_degs = [-5.73917] + [90.0 * (i / float(n_el)) for i in range(n_el)]  # 0..87.5 deg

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
            xb = radius * cos_el * math.sin(az)
            yb = radius * cos_el * math.cos(az)
            zb = radius * sin_el
            ring.append(bm.verts.new((xb, yb, zb)))
        rings.append(ring)

    zenith_vert = bm.verts.new((0.0, 0.0, radius))

    for r_idx in range(len(rings) - 1):
        r0 = rings[r_idx]
        r1 = rings[r_idx + 1]
        for j in range(n_az):
            jn = (j + 1) % n_az
            bm.faces.new((r0[j], r0[jn], r1[jn], r1[j]))

    top_ring = rings[-1]
    for j in range(n_az):
        jn = (j + 1) % n_az
        bm.faces.new((top_ring[j], top_ring[jn], zenith_vert))

    bm.faces.ensure_lookup_table()
    bm.normal_update()

    inward_dots = [f.normal.dot(-f.calc_center_median().normalized()) for f in bm.faces]
    min_dot = min(inward_dots)
    if min_dot < 0.9:
        bmesh.ops.reverse_faces(bm, faces=bm.faces)
        bm.normal_update()
        min_dot = min(f.normal.dot(-f.calc_center_median().normalized()) for f in bm.faces)
    tri_count = (len(rings) - 1) * n_az * 2 + n_az
    print(f"[SkyDome] Built {len(bm.verts)} verts, {len(bm.faces)} faces ({tri_count} tris); min inward dot={min_dot:.4f}")
    assert min_dot > 0.98, f"Expected inward-facing normals, got min_dot={min_dot}"

    # Exact Equidistant Azimuthal UVs matching SkyCam (rotation_euler=(pi, 0, 0)):
    #   u_blender = 0.5 + r * (Xb / hypot(Xb, Yb))
    #   v_blender = 0.5 - r * (Yb / hypot(Xb, Yb))
    # On glTF export (v_gltf = 1 - v_blender, Xg=Xb, Yg=Zb, Zg=-Yb):
    #   u_gltf = 0.5 + r * (Xg / hypot(Xg, Zg))
    #   v_gltf = 0.5 - r * (Zg / hypot(Xg, Zg))
    half_pi = math.pi * 0.5
    for face in bm.faces:
        face.smooth = True
        for loop in face.loops:
            p = loop.vert.co.normalized()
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
    cam_data.fisheye_fov = math.pi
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


def add_ridged_noise(nt, vec_socket, scale, detail, roughness, distortion=0.0, loc=(0, 0)):
    """Seamless 3D ridged multifractal-like filament signal: (1 - |2*noise - 1|)^2."""
    n = nt.nodes.new("ShaderNodeTexNoise")
    n.location = loc
    n.inputs["Scale"].default_value = scale
    n.inputs["Detail"].default_value = detail
    n.inputs["Roughness"].default_value = roughness
    n.inputs["Distortion"].default_value = distortion
    nt.links.new(vec_socket, n.inputs["Vector"])

    m2 = add_math(nt, "MULTIPLY", n.outputs["Fac"], 2.0, loc=(loc[0] + 180, loc[1]))
    sub1 = add_math(nt, "SUBTRACT", m2.outputs["Value"], 1.0, loc=(loc[0] + 340, loc[1]))
    ab = add_math(nt, "ABSOLUTE", sub1.outputs["Value"], loc=(loc[0] + 500, loc[1]))
    inv = add_math(nt, "SUBTRACT", 1.0, ab.outputs["Value"], clamp=True, loc=(loc[0] + 660, loc[1]))
    sq = add_math(nt, "POWER", inv.outputs["Value"], 1.85, clamp=True, loc=(loc[0] + 820, loc[1]))
    return sq.outputs["Value"]


def build_winter_sky_world(theme_key, cfg, include_shader_moon=True):
    """
    Constructs a seamless 3D-ray-driven Cycles World shader with:
      1. Deep velvety obsidian-indigo zenith -> subtle alpine twilight horizon airglow
      2. Dual-stage domain-warped 3D Milky Way star clouds with galactic bulge & warm/cool tone split
      3. Branching ridged dark interstellar dust-lane filaments (Great Rift) + warm dust-edge reddening
      4. Localized muted rose-magenta H-II emission knots & icy-blue reflection wisps
      5. Whisper-soft high-altitude atmospheric airglow & delicate lunar Mie aureole
    (Fine vertical-ray aurora borealis arcs, 22-deg lunar halo, 23k-29k multi-magnitude stars,
    and 4x supersampled cratered crescent moon are composited in float32 by composite_6k_skies.py.)
    """
    world = bpy.data.worlds.new(cfg["world_name"])
    nt = world.node_tree
    nt.nodes.clear()

    tc = nt.nodes.new("ShaderNodeTexCoord")
    d_norm = add_vec_math(nt, "NORMALIZE", tc.outputs["Generated"])
    sep = nt.nodes.new("ShaderNodeSeparateXYZ")
    nt.links.new(d_norm.outputs["Vector"], sep.inputs["Vector"])

    dz_pos = add_math(nt, "MAXIMUM", sep.outputs["Z"], 0.0)
    one_minus_dz = add_math(nt, "SUBTRACT", 1.0, dz_pos.outputs["Value"], clamp=True)

    # 1. Deep Zenith -> Mid -> Subtle Alpine Horizon Gradient
    mid_fac = add_math(nt, "POWER", one_minus_dz.outputs["Value"], 1.85, clamp=True)
    hor_fac = add_math(nt, "POWER", one_minus_dz.outputs["Value"], 5.2, clamp=True)

    sky_zm = add_rgb_mix(nt, "MIX", mid_fac.outputs["Value"], cfg["zenith_color"], cfg["mid_sky_color"])
    sky_base = add_rgb_mix(nt, "MIX", hor_fac.outputs["Value"], sky_zm.outputs["Result"], cfg["horizon_color"])

    d_off = add_vec_math(nt, "ADD", d_norm.outputs["Vector"], cfg["noise_offset"])
    hor_noise = nt.nodes.new("ShaderNodeTexNoise")
    hor_noise.inputs["Scale"].default_value = 1.5
    hor_noise.inputs["Detail"].default_value = 3.5
    hor_noise.inputs["Roughness"].default_value = 0.52
    nt.links.new(d_off.outputs["Vector"], hor_noise.inputs["Vector"])
    hor_var = add_math(nt, "MULTIPLY", hor_fac.outputs["Value"], hor_noise.outputs["Fac"], clamp=True)
    sky_atmo = add_rgb_mix(nt, "ADD", hor_var.outputs["Value"], sky_base.outputs["Result"], cfg["horizon_warmth"])

    # 2. Dual-Stage Domain-Warped 3D Milky Way Galactic Band
    gal_b = add_vec_math(nt, "DOT_PRODUCT", d_norm.outputs["Vector"], GAL_POLE)
    gal_core_dot = add_vec_math(nt, "DOT_PRODUCT", d_norm.outputs["Vector"], GAL_CORE_DIR)
    bulge_fac = add_map_range(nt, gal_core_dot.outputs["Value"], -0.35, 0.92, 0.42, 1.38)

    warp_1 = nt.nodes.new("ShaderNodeTexNoise")
    warp_1.inputs["Scale"].default_value = 2.1
    warp_1.inputs["Detail"].default_value = 6.0
    warp_1.inputs["Roughness"].default_value = 0.56
    nt.links.new(d_off.outputs["Vector"], warp_1.inputs["Vector"])
    w1_c = add_vec_math(nt, "SUBTRACT", warp_1.outputs["Color"], (0.5, 0.5, 0.5))
    w1_s = add_vec_math(nt, "SCALE", w1_c.outputs["Vector"], scale=0.30)
    d_w1 = add_vec_math(nt, "ADD", d_off.outputs["Vector"], w1_s.outputs["Vector"])

    warp_2 = nt.nodes.new("ShaderNodeTexNoise")
    warp_2.inputs["Scale"].default_value = 6.4
    warp_2.inputs["Detail"].default_value = 6.0
    warp_2.inputs["Roughness"].default_value = 0.60
    nt.links.new(d_w1.outputs["Vector"], warp_2.inputs["Vector"])
    w2_c = add_vec_math(nt, "SUBTRACT", warp_2.outputs["Color"], (0.5, 0.5, 0.5))
    w2_s = add_vec_math(nt, "SCALE", w2_c.outputs["Vector"], scale=0.11)
    d_warped = add_vec_math(nt, "ADD", d_w1.outputs["Vector"], w2_s.outputs["Vector"])

    b_jit = add_math(nt, "MULTIPLY", add_math(nt, "SUBTRACT", warp_1.outputs["Fac"], 0.5).outputs["Value"], 0.072)
    b_eff = add_math(nt, "ADD", gal_b.outputs["Value"], b_jit.outputs["Value"])

    # Outer stellar halo envelope exp(-(b / 0.25)^2)
    b_broad_sq = add_math(nt, "POWER", add_math(nt, "DIVIDE", b_eff.outputs["Value"], 0.25).outputs["Value"], 2.0)
    mw_broad_env = add_math(nt, "EXPONENT", add_math(nt, "MULTIPLY", b_broad_sq.outputs["Value"], -1.0).outputs["Value"], clamp=True)

    # Mid unresolved star-cloud band exp(-(b / 0.135)^2)
    b_mid_sq = add_math(nt, "POWER", add_math(nt, "DIVIDE", b_eff.outputs["Value"], 0.135).outputs["Value"], 2.0)
    mw_mid_env = add_math(nt, "EXPONENT", add_math(nt, "MULTIPLY", b_mid_sq.outputs["Value"], -1.0).outputs["Value"], clamp=True)

    # Tight luminous warm galactic core spine exp(-(b / 0.078)^2) * bulge_fac
    b_core_sq = add_math(nt, "POWER", add_math(nt, "DIVIDE", b_eff.outputs["Value"], 0.078).outputs["Value"], 2.0)
    mw_core_env_raw = add_math(nt, "EXPONENT", add_math(nt, "MULTIPLY", b_core_sq.outputs["Value"], -1.0).outputs["Value"], clamp=True)
    mw_core_env = add_math(nt, "MULTIPLY", mw_core_env_raw.outputs["Value"], bulge_fac.outputs["Result"], clamp=True)

    # Multi-scale FBM star-cloud clumps (coarse + medium + fine)
    cloud_c = nt.nodes.new("ShaderNodeTexNoise")
    cloud_c.inputs["Scale"].default_value = 3.4
    cloud_c.inputs["Detail"].default_value = 10.0
    cloud_c.inputs["Roughness"].default_value = 0.62
    cloud_c.inputs["Distortion"].default_value = 0.22
    nt.links.new(d_warped.outputs["Vector"], cloud_c.inputs["Vector"])

    cloud_m = nt.nodes.new("ShaderNodeTexNoise")
    cloud_m.inputs["Scale"].default_value = 9.8
    cloud_m.inputs["Detail"].default_value = 12.0
    cloud_m.inputs["Roughness"].default_value = 0.65
    nt.links.new(d_warped.outputs["Vector"], cloud_m.inputs["Vector"])

    cloud_f = nt.nodes.new("ShaderNodeTexNoise")
    cloud_f.inputs["Scale"].default_value = 28.0
    cloud_f.inputs["Detail"].default_value = 10.0
    cloud_f.inputs["Roughness"].default_value = 0.68
    nt.links.new(d_warped.outputs["Vector"], cloud_f.inputs["Vector"])

    cc_r = add_map_range(nt, cloud_c.outputs["Fac"], 0.28, 0.78, 0.14, 1.0)
    cm_r = add_map_range(nt, cloud_m.outputs["Fac"], 0.26, 0.76, 0.42, 1.25)
    cf_r = add_map_range(nt, cloud_f.outputs["Fac"], 0.28, 0.74, 0.68, 1.22)
    cloud_detail = add_math(
        nt, "MULTIPLY",
        add_math(nt, "MULTIPLY", cc_r.outputs["Result"], cm_r.outputs["Result"]).outputs["Value"],
        cf_r.outputs["Result"],
    )

    mw_outer_mask = add_math(nt, "MULTIPLY", mw_broad_env.outputs["Value"], cc_r.outputs["Result"])
    mw_mid_mask = add_math(nt, "MULTIPLY", mw_mid_env.outputs["Value"], cloud_detail.outputs["Value"])
    mw_core_mask = add_math(
        nt, "POWER",
        add_math(nt, "MULTIPLY", mw_core_env.outputs["Value"], cloud_detail.outputs["Value"]).outputs["Value"],
        1.55, clamp=True,
    )

    # 3. Sharp Branching Ridged Dark Interstellar Dust-Lane Filaments (Great Rift)
    b_rift = add_math(nt, "ADD", b_eff.outputs["Value"], 0.011)
    rift_env_sq = add_math(nt, "POWER", add_math(nt, "DIVIDE", b_rift.outputs["Value"], 0.068).outputs["Value"], 2.0)
    rift_env = add_math(nt, "EXPONENT", add_math(nt, "MULTIPLY", rift_env_sq.outputs["Value"], -1.0).outputs["Value"], clamp=True)

    # Secondary flanking dust tendrils slightly wider along the band
    rift_wide_sq = add_math(nt, "POWER", add_math(nt, "DIVIDE", b_eff.outputs["Value"], 0.135).outputs["Value"], 2.0)
    rift_wide_env = add_math(nt, "EXPONENT", add_math(nt, "MULTIPLY", rift_wide_sq.outputs["Value"], -1.0).outputs["Value"], clamp=True)

    ridge_coarse = add_ridged_noise(nt, d_warped.outputs["Vector"], scale=5.6, detail=12.0, roughness=0.66, distortion=0.42)
    ridge_fine = add_ridged_noise(nt, d_warped.outputs["Vector"], scale=16.5, detail=12.0, roughness=0.70, distortion=0.28)

    rc_r = add_map_range(nt, ridge_coarse, 0.34, 0.86, 0.0, 1.0)
    rf_r = add_map_range(nt, ridge_fine, 0.38, 0.88, 0.0, 1.0)

    # Combine primary broad Great Rift + crisp fine branching dark veins
    rift_primary = add_math(nt, "MULTIPLY", rift_env.outputs["Value"], rc_r.outputs["Result"], clamp=True)
    rift_veins = add_math(
        nt, "MULTIPLY",
        add_math(nt, "MULTIPLY", rift_wide_env.outputs["Value"], rf_r.outputs["Result"]).outputs["Value"],
        0.72, clamp=True,
    )
    rift_comb = add_math(nt, "MAXIMUM", rift_primary.outputs["Value"], rift_veins.outputs["Value"], clamp=True)
    rift_atten = add_math(nt, "MULTIPLY", rift_comb.outputs["Value"], cfg["dust_strength"], clamp=True)
    dust_trans = add_math(nt, "SUBTRACT", 1.0, rift_atten.outputs["Value"], clamp=True)

    # Interstellar dust-edge reddening bell: peaks at partial extinction (rift_comb ~ 0.42)
    dust_edge_a = add_map_range(nt, rift_comb.outputs["Value"], 0.14, 0.46, 0.0, 1.0)
    dust_edge_b = add_map_range(nt, rift_comb.outputs["Value"], 0.46, 0.86, 1.0, 0.0)
    dust_edge_mask = add_math(
        nt, "MULTIPLY",
        add_math(nt, "MULTIPLY", dust_edge_a.outputs["Result"], dust_edge_b.outputs["Result"]).outputs["Value"],
        mw_mid_mask.outputs["Value"], clamp=True,
    )

    # Clean horizon extinction -> hits 0.0 by el ~ 1.5 deg so corner padding never smears streaks
    ext_fac = add_map_range(nt, dz_pos.outputs["Value"], 0.026, 0.22, 0.0, 1.0)

    # Assemble dual-tone Milky Way colors
    mw_c1 = add_rgb_mix(nt, "MIX", mw_outer_mask.outputs["Value"], (0.0, 0.0, 0.0), cfg["mw_outer_color"])
    mw_c2 = add_rgb_mix(nt, "ADD", mw_mid_mask.outputs["Value"], mw_c1.outputs["Result"], cfg["mw_cloud_color"])
    mw_c3 = add_rgb_mix(nt, "ADD", mw_core_mask.outputs["Value"], mw_c2.outputs["Result"], cfg["mw_core_color"])

    # Compact localized muted rose-magenta H-II emission knots inside galactic spine
    hii_n = nt.nodes.new("ShaderNodeTexNoise")
    hii_n.inputs["Scale"].default_value = 9.2
    hii_n.inputs["Detail"].default_value = 8.0
    hii_n.inputs["Roughness"].default_value = 0.60
    nt.links.new(d_warped.outputs["Vector"], hii_n.inputs["Vector"])
    hii_pk = add_map_range(nt, hii_n.outputs["Fac"], 0.64, 0.84, 0.0, 0.72)
    hii_mask = add_math(nt, "MULTIPLY", mw_mid_env.outputs["Value"], hii_pk.outputs["Result"], clamp=True)
    mw_c4 = add_rgb_mix(nt, "ADD", hii_mask.outputs["Value"], mw_c3.outputs["Result"], cfg["mw_hii_color"])

    # Tiny icy-blue Pleiades-like reflection wisps sparingly along the band flanks
    d_refl = add_vec_math(nt, "ADD", d_warped.outputs["Vector"], (11.4, -7.8, 5.2))
    refl_n = nt.nodes.new("ShaderNodeTexNoise")
    refl_n.inputs["Scale"].default_value = 11.8
    refl_n.inputs["Detail"].default_value = 8.0
    refl_n.inputs["Roughness"].default_value = 0.58
    nt.links.new(d_refl.outputs["Vector"], refl_n.inputs["Vector"])
    refl_pk = add_map_range(nt, refl_n.outputs["Fac"], 0.67, 0.86, 0.0, 0.52)
    refl_mask = add_math(nt, "MULTIPLY", mw_broad_env.outputs["Value"], refl_pk.outputs["Result"], clamp=True)
    mw_c5 = add_rgb_mix(nt, "ADD", refl_mask.outputs["Value"], mw_c4.outputs["Result"], cfg["mw_refl_color"])

    # Apply dust absorption, then add warm sepia dust-edge reddening (partially scattered forward)
    mw_absorbed = add_vec_math(nt, "SCALE", mw_c5.outputs["Result"])
    nt.links.new(dust_trans.outputs["Value"], mw_absorbed.inputs["Scale"])
    mw_with_red = add_rgb_mix(nt, "ADD", dust_edge_mask.outputs["Value"], mw_absorbed.outputs["Vector"], cfg["mw_dust_redden"])

    mw_scale_val = add_math(nt, "MULTIPLY", ext_fac.outputs["Result"], cfg["mw_strength"])
    mw_final = add_vec_math(nt, "SCALE", mw_with_red.outputs["Result"])
    nt.links.new(mw_scale_val.outputs["Value"], mw_final.inputs["Scale"])

    sky_plus_mw = add_rgb_mix(nt, "ADD", 1.0, sky_atmo.outputs["Result"], mw_final.outputs["Vector"])

    # 4. Whisper-Soft High-Altitude Atmospheric Airglow Wash (el ~ 10..46 deg)
    air_el = add_map_range(nt, dz_pos.outputs["Value"], 0.08, 0.34, 0.0, 1.0)
    air_top = add_map_range(nt, dz_pos.outputs["Value"], 0.32, 0.72, 1.0, 0.0)
    air_band = add_math(nt, "MULTIPLY", air_el.outputs["Result"], air_top.outputs["Result"], clamp=True)

    d_air = add_vec_math(nt, "MULTIPLY", d_off.outputs["Vector"], (1.25, 1.25, 0.65))
    air_n = nt.nodes.new("ShaderNodeTexNoise")
    air_n.inputs["Scale"].default_value = 1.05
    air_n.inputs["Detail"].default_value = 3.0
    air_n.inputs["Roughness"].default_value = 0.45
    nt.links.new(d_air.outputs["Vector"], air_n.inputs["Vector"])
    air_shape = add_map_range(nt, air_n.outputs["Fac"], 0.42, 0.78, 0.0, 1.0)
    air_str = add_math(
        nt, "MULTIPLY",
        add_math(nt, "MULTIPLY", air_band.outputs["Value"], air_shape.outputs["Result"]).outputs["Value"],
        cfg["airglow_strength"], clamp=True,
    )
    air_tint_fac = add_map_range(nt, dz_pos.outputs["Value"], 0.16, 0.56, 0.0, 1.0)
    air_col = add_rgb_mix(nt, "MIX", air_tint_fac.outputs["Result"], cfg["airglow_primary"], cfg["airglow_secondary"])
    sky_plus_air = add_rgb_mix(nt, "ADD", air_str.outputs["Value"], sky_plus_mw.outputs["Result"], air_col.outputs["Result"])

    # 5. Delicate Lunar Mie Atmospheric Aureole (subtle so deep velvet sky contrast stays intact;
    # crisp 22-deg ice-crystal lunar halo & tight sunlit corona are composited in composite_6k_skies.py)
    moon_dot = add_vec_math(nt, "DOT_PRODUCT", d_norm.outputs["Vector"], MOON_DIR)
    moon_dot_c = add_math(nt, "MAXIMUM", moon_dot.outputs["Value"], 0.0)
    halo_wide = add_math(nt, "MULTIPLY", add_math(nt, "POWER", moon_dot_c.outputs["Value"], 22.0, clamp=True).outputs["Value"], 0.24)
    halo_mid = add_math(nt, "MULTIPLY", add_math(nt, "POWER", moon_dot_c.outputs["Value"], 140.0, clamp=True).outputs["Value"], 0.48)
    halo_sum = add_math(nt, "ADD", halo_wide.outputs["Value"], halo_mid.outputs["Value"])
    sky_with_halo = add_rgb_mix(nt, "ADD", halo_sum.outputs["Value"], sky_plus_air.outputs["Result"], cfg["moon_halo_color"])

    final_col_socket = sky_with_halo.outputs["Result"]

    if include_shader_moon:
        moon_disc = add_map_range(nt, moon_dot.outputs["Value"], 0.99956, 0.99964, 0.0, 1.0)
        shadow_az = math.radians(36.35)
        shadow_el = math.radians(42.55)
        shadow_dir = (
            math.cos(shadow_el) * math.sin(shadow_az),
            math.cos(shadow_el) * math.cos(shadow_az),
            math.sin(shadow_el),
        )
        sh_dot = add_vec_math(nt, "DOT_PRODUCT", d_norm.outputs["Vector"], shadow_dir)
        sh_disc = add_map_range(nt, sh_dot.outputs["Value"], 0.99953, 0.99966, 1.0, 0.0)
        crescent = add_math(nt, "MULTIPLY", moon_disc.outputs["Result"], sh_disc.outputs["Result"], clamp=True)
        crescent_s = add_math(nt, "MULTIPLY", crescent.outputs["Value"], 1.8)
        sky_moon = add_rgb_mix(nt, "ADD", crescent_s.outputs["Value"], final_col_socket, cfg["moon_color"])
        final_col_socket = sky_moon.outputs["Result"]

    bg = nt.nodes.new("ShaderNodeBackground")
    bg.inputs["Strength"].default_value = 1.0
    nt.links.new(final_col_socket, bg.inputs["Color"])

    out = nt.nodes.new("ShaderNodeOutputWorld")
    nt.links.new(bg.outputs["Background"], out.inputs["Surface"])
    return world


def export_sky_hemisphere_glb(sky_obj):
    GLB_OUT.parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.object.select_all(action="DESELECT")
    sky_obj.select_set(True)
    bpy.context.view_layer.objects.active = sky_obj
    bpy.ops.export_scene.gltf(
        filepath=str(GLB_OUT),
        export_format="GLB",
        use_selection=True,
        export_apply=True,
        export_yup=True,
        export_materials="EXPORT",
        export_lights=False,
        export_cameras=False,
        export_draco_mesh_compression_enable=False,
    )
    print(f"[Export] Saved {GLB_OUT} ({GLB_OUT.stat().st_size / 1024.0:.1f} KB)")


def render_world_to_npy(scene, world, out_npy_path, res, samples):
    """Renders Cycles World at res x res linear float32 RGB via 32-bit EXR -> float32 .npy."""
    scene.world = world
    scene.render.resolution_x = res
    scene.render.resolution_y = res
    scene.render.resolution_percentage = 100
    scene.cycles.samples = samples
    scene.render.image_settings.file_format = "OPEN_EXR"
    scene.render.image_settings.color_mode = "RGB"
    scene.render.image_settings.color_depth = "32"

    exr_path = Path(str(out_npy_path).replace(".npy", ".exr"))
    scene.render.filepath = str(exr_path)

    t0 = time.time()
    bpy.ops.render.render(write_still=True)
    t_render = time.time() - t0

    img = bpy.data.images.load(str(exr_path), check_existing=False)
    w, h = img.size
    buf = np.empty(w * h * 4, dtype=np.float32)
    img.pixels.foreach_get(buf)
    bpy.data.images.remove(img)
    if exr_path.exists():
        exr_path.unlink()

    # Flip vertically so row 0 is TOP of image (py=0, v_gltf=0)
    rgb = np.ascontiguousarray(buf.reshape((h, w, 4))[::-1, :, :3], dtype=np.float32)
    np.save(str(out_npy_path), rgb)
    print(f"[Render] {world.name} ({w}x{h}, {samples}spp) rendered in {t_render:.1f}s -> {out_npy_path}")


def main():
    args = parse_args()
    scene = reset_scene()
    configure_cycles_device(scene, args.device)

    sky_col = bpy.data.collections.new("SkyDome")
    studio_col = bpy.data.collections.new("Studio")
    scene.collection.children.link(sky_col)
    scene.collection.children.link(studio_col)

    sky_obj = build_sky_dome_mesh(sky_col)
    cam_obj = build_sky_camera(studio_col)
    scene.camera = cam_obj

    blend_worlds = {}
    for key, cfg in THEMES.items():
        w = build_winter_sky_world(key, cfg, include_shader_moon=True)
        w.use_fake_user = True
        blend_worlds[key] = w
    scene.world = blend_worlds["nordic"]

    export_sky_hemisphere_glb(sky_obj)

    BLEND_OUT.parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.wm.save_as_mainfile(filepath=str(BLEND_OUT))
    print(f"[Save] Saved {BLEND_OUT} ({BLEND_OUT.stat().st_size / 1024.0:.1f} KB)")

    if args.skip_render:
        return

    sky_obj.hide_render = True
    hdr_dir = Path(args.hdr_dir)
    hdr_dir.mkdir(parents=True, exist_ok=True)

    selected = [t.strip() for t in args.themes.split(",") if t.strip() in THEMES]
    for key in selected:
        cfg = THEMES[key]
        render_world = build_winter_sky_world(key, cfg, include_shader_moon=False)
        out_npy = hdr_dir / f"sky_{key}_hdr.npy"
        render_world_to_npy(scene, render_world, out_npy, args.res, args.samples)


if __name__ == "__main__":
    main()
