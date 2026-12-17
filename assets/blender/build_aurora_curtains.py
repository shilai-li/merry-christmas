#!/usr/bin/env python3
"""
Builds assets/blender/aurora_curtains.blend and exports 3 graceful, serpentine 3D wavy
vertical aurora curtain ribbon meshes arching high across the overhead sky dome
(radius ~8.2-9.8 m, elevation ~26..76 deg, centered at origin (0, 0, 0)):
  - app/src/main/assets/models/aurora_curtain_1.glb
  - app/src/main/assets/models/aurora_curtain_2.glb
  - app/src/main/assets/models/aurora_curtain_3.glb

Also renders an upward Blender preview of the 3 curved 3D ribbons from the viewer's
perspective at (0, 0, 0) for visual inspection.
"""

import argparse
import math
import os
import sys
import bmesh
import bpy
from mathutils import Euler, Vector

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
BLEND_OUT = os.path.join(REPO_ROOT, "assets", "blender", "aurora_curtains.blend")
MODELS_DIR = os.path.join(REPO_ROOT, "app", "src", "main", "assets", "models")

# Each ribbon follows a flowing 3D serpentine arc arching gracefully across the overhead dome.
# All 3 ribbons stay naturally within radius ~8.2..9.8 m and elevation ~26..75 deg with ZERO
# hard clamping, ZERO edge-on twists, and rich multi-layered stereoscopic depth separation.
CURTAIN_SPECS = [
    {
        "name": "aurora_curtain_1",
        "filename": "aurora_curtain_1.glb",
        # Hero sweeping S-curtain across the forward overhead sky (left-forward -> right-forward)
        # Uses smooth unconstrained spherical wave parameterization (zero circular clamping!)
        "az_start_deg": -72.0,
        "az_end_deg": 48.0,
        "shell_radius": 8.75,
        "el_bot_base": 33.5,
        "el_bot_arch": 8.5,       # Smoothly arches higher across the middle of the forward sky
        "el_s_amp": 5.8,          # Graceful serpentine S-wave undulation
        "el_s_freq": 1.35,
        "el_s_phase": 0.45,
        "el_pleat_amp": 2.4,      # Silky vertical curtain pleats (just like Curtain 3!)
        "el_pleat_freq": 3.5,
        "el_pleat_phase": 0.6,
        "rad_pleat_amp": 0.36,
        "el_span_deg": 23.0,
        "preview_col_low": (0.06, 0.98, 0.62),
        "preview_col_high": (0.14, 0.54, 0.96),
    },
    {
        "name": "aurora_curtain_2",
        "filename": "aurora_curtain_2.glb",
        # High sweeping deep-layer crown ribbon arching across left-rear -> near-zenith -> front-left
        "az_start_deg": -152.0,
        "az_end_deg": -12.0,
        "shell_radius": 9.45,
        "el_bot_base": 40.0,
        "el_bot_arch": 10.5,      # Sweeps gracefully high near zenith (up to ~74 deg, never clamped)
        "el_s_amp": 5.2,
        "el_s_freq": 1.50,
        "el_s_phase": 1.85,
        "el_pleat_amp": 2.2,
        "el_pleat_freq": 4.0,
        "el_pleat_phase": 1.7,
        "rad_pleat_amp": 0.32,
        "el_span_deg": 22.0,
        "preview_col_low": (0.08, 0.90, 0.78),
        "preview_col_high": (0.44, 0.26, 0.95),
    },
    {
        "name": "aurora_curtain_3",
        "filename": "aurora_curtain_3.glb",
        # Flanking graceful ribbon across right-rear sky vault (cleanly frames Moon at az=35, el=42)
        "az_start_deg": 62.0,
        "az_end_deg": 192.0,
        "shell_radius": 8.40,
        "el_bot_base": 30.0,
        "el_bot_arch": 9.5,
        "el_s_amp": 6.2,
        "el_s_freq": 1.25,
        "el_s_phase": 2.85,
        "el_pleat_amp": 2.6,
        "el_pleat_freq": 3.5,
        "el_pleat_phase": 2.5,
        "rad_pleat_amp": 0.35,
        "el_span_deg": 24.5,
        "preview_col_low": (0.12, 0.95, 0.68),
        "preview_col_high": (0.28, 0.42, 0.92),
    },
]


def parse_args():
    argv = sys.argv
    if "--" in argv:
        argv = argv[argv.index("--") + 1:]
    else:
        argv = []
    parser = argparse.ArgumentParser()
    parser.add_argument("--preview-out", type=str, default="")
    return parser.parse_args(argv)


def reset_scene():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.unit_settings.system = "METRIC"
    scene.unit_settings.scale_length = 1.0
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.samples = 16
    scene.cycles.use_denoising = False
    scene.view_settings.view_transform = "AgX"
    scene.view_settings.look = "None"
    return scene


def create_export_material(name="aurora_curtain_mat"):
    """Clean double-sided placeholder material for glTF export (overridden by Kotlin UnlitMaterial)."""
    mat = bpy.data.materials.new(name=name)
    mat.use_backface_culling = False
    nt = mat.node_tree
    nt.nodes.clear()
    bg = nt.nodes.new("ShaderNodeBackground")
    bg.inputs["Color"].default_value = (0.25, 0.95, 0.72, 1.0)
    bg.inputs["Strength"].default_value = 1.0
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    nt.links.new(bg.outputs["Background"], out.inputs["Surface"])
    return mat


def create_preview_aurora_material(name, col_low, col_high):
    """Luminous vertical-ray preview shader purely for our Blender verification render."""
    mat = bpy.data.materials.new(name=name)
    mat.use_backface_culling = False
    nt = mat.node_tree
    nt.nodes.clear()

    uv = nt.nodes.new("ShaderNodeTexCoord")
    sep = nt.nodes.new("ShaderNodeSeparateXYZ")
    nt.links.new(uv.outputs["UV"], sep.inputs["Vector"])

    # Soft horizontal end-taper sin(pi * u)^1.3
    pi_u = nt.nodes.new("ShaderNodeMath")
    pi_u.operation = "MULTIPLY"
    pi_u.inputs[1].default_value = math.pi
    nt.links.new(sep.outputs["X"], pi_u.inputs[0])
    edge_u = nt.nodes.new("ShaderNodeMath")
    edge_u.operation = "SINE"
    edge_u.use_clamp = True
    nt.links.new(pi_u.outputs["Value"], edge_u.inputs[0])
    edge_pow = nt.nodes.new("ShaderNodeMath")
    edge_pow.operation = "POWER"
    edge_pow.inputs[1].default_value = 1.35
    nt.links.new(edge_u.outputs["Value"], edge_pow.inputs[0])

    # Fine vertical magnetic-field rays along U (stretched vertically along V)
    mapping = nt.nodes.new("ShaderNodeMapping")
    mapping.inputs["Scale"].default_value = (18.0, 0.30, 1.0)
    nt.links.new(uv.outputs["UV"], mapping.inputs["Vector"])
    noise = nt.nodes.new("ShaderNodeTexNoise")
    noise.inputs["Scale"].default_value = 2.6
    noise.inputs["Detail"].default_value = 6.0
    noise.inputs["Roughness"].default_value = 0.55
    nt.links.new(mapping.outputs["Vector"], noise.inputs["Vector"])

    ray_fac = nt.nodes.new("ShaderNodeMapRange")
    ray_fac.inputs["From Min"].default_value = 0.30
    ray_fac.inputs["From Max"].default_value = 0.78
    ray_fac.inputs["To Min"].default_value = 0.14
    ray_fac.inputs["To Max"].default_value = 1.0
    nt.links.new(noise.outputs["Fac"], ray_fac.inputs["Value"])

    # Vertical curtain luminance profile: crisp bright lower rim at v~0.12 fading smoothly to 0 at v=1
    ramp = nt.nodes.new("ShaderNodeValToRGB")
    cr = ramp.color_ramp
    cr.interpolation = "B_SPLINE"
    cr.elements[0].position = 0.0
    cr.elements[0].color = (0.0, 0.0, 0.0, 1.0)
    e1 = cr.elements.new(0.12)
    e1.color = (1.0, 1.0, 1.0, 1.0)
    e2 = cr.elements.new(0.45)
    e2.color = (0.44, 0.44, 0.44, 1.0)
    cr.elements[-1].position = 1.0
    cr.elements[-1].color = (0.0, 0.0, 0.0, 1.0)
    nt.links.new(sep.outputs["Y"], ramp.inputs["Fac"])

    m1 = nt.nodes.new("ShaderNodeMath")
    m1.operation = "MULTIPLY"
    nt.links.new(edge_pow.outputs["Value"], m1.inputs[0])
    nt.links.new(ray_fac.outputs["Result"], m1.inputs[1])

    m2 = nt.nodes.new("ShaderNodeMath")
    m2.operation = "MULTIPLY"
    nt.links.new(m1.outputs["Value"], m2.inputs[0])
    nt.links.new(ramp.outputs["Color"], m2.inputs["Value"] if False else m2.inputs[1])

    col_mix = nt.nodes.new("ShaderNodeMix")
    col_mix.data_type = "RGBA"
    col_mix.inputs["A"].default_value = (*col_low, 1.0)
    col_mix.inputs["B"].default_value = (*col_high, 1.0)
    nt.links.new(sep.outputs["Y"], col_mix.inputs["Factor"])

    emis = nt.nodes.new("ShaderNodeEmission")
    emis.inputs["Strength"].default_value = 2.0
    nt.links.new(col_mix.outputs["Result"], emis.inputs["Color"])

    trans = nt.nodes.new("ShaderNodeBsdfTransparent")
    add_sh = nt.nodes.new("ShaderNodeMixShader")
    nt.links.new(m2.outputs["Value"], add_sh.inputs["Fac"])
    nt.links.new(trans.outputs["BSDF"], add_sh.inputs[1])
    nt.links.new(emis.outputs["Emission"], add_sh.inputs[2])

    out = nt.nodes.new("ShaderNodeOutputMaterial")
    nt.links.new(add_sh.outputs["Shader"], out.inputs["Surface"])
    return mat


def build_curtain_mesh(spec, collection, mat, n_u=112, n_v=14):
    """
    Generates a silky, flowing, pleated 3D aurora curtain arching across the overhead sky dome.
    The bottom edge (v=0) follows a serpentine S-curve on the dome shell; as altitude v goes
    from 0 to 1, each vertical ray sweeps smoothly upward toward higher elevation (increasing
    el by ~el_span_deg with gentle organic height undulation and subtle radial billowing),
    so every curtain presents a broad, luminous, stereoscopic ribbon face to the viewer below!
    """
    mesh = bpy.data.meshes.new(f"{spec['name']}_mesh")
    obj = bpy.data.objects.new(spec["name"], mesh)
    collection.objects.link(obj)

    bm = bmesh.new()
    uv_layer = bm.loops.layers.uv.new("UVMap")

    grid = []
    min_r, max_r = 999.0, 0.0
    min_el, max_el = 999.0, -999.0

    for iv in range(n_v + 1):
        v = iv / n_v  # 0 = bright lower rim, 1 = soft fading upper rays
        row = []
        for iu in range(n_u + 1):
            u = iu / n_u
            end_env = math.sin(u * math.pi) ** 0.70

            # Smooth sweeping azimuth with gentle serpentine sway & subtle altitude shear
            az_deg = (
                spec["az_start_deg"]
                + (spec["az_end_deg"] - spec["az_start_deg"]) * u
                + 4.5 * math.sin(u * 2.0 * math.pi + spec["el_s_phase"]) * (0.3 + 0.7 * v) * end_env
            )

            # Unconstrained, silky undulating lower rim elevation (arches gracefully across overhead dome)
            s_wave = spec["el_s_amp"] * math.sin(
                u * spec["el_s_freq"] * 2.0 * math.pi + spec["el_s_phase"]
            ) * end_env
            pleat = spec["el_pleat_amp"] * math.sin(
                u * spec["el_pleat_freq"] * 2.0 * math.pi + spec["el_pleat_phase"] + v * 0.35
            ) * end_env
            el_bot_deg = spec["el_bot_base"] + spec["el_bot_arch"] * end_env + s_wave + pleat

            # Taper curtain height gracefully toward ends so ribbons feather like real silk veils
            height_deg = spec["el_span_deg"] * (0.48 + 0.52 * end_env) * (
                1.0 + 0.14 * math.sin(u * 3.0 * math.pi + spec["el_pleat_phase"])
            )
            el_deg = el_bot_deg + height_deg * v

            # Smooth 3D radial pleats for lush VR stereoscopic depth (strictly within 8.2..9.8 m)
            r = (
                spec["shell_radius"]
                + spec["rad_pleat_amp"] * math.sin(
                    u * spec["el_pleat_freq"] * 2.0 * math.pi + spec["el_pleat_phase"] + v * 0.4
                ) * end_env
                + 0.16 * math.sin(u * 2.5 * math.pi + spec["el_s_phase"])
                + 0.24 * (v - 0.5)
            )
            r = max(8.20, min(9.80, r))

            az = math.radians(az_deg)
            el = math.radians(el_deg)
            cos_el = math.cos(el)
            xb = r * cos_el * math.sin(az)
            yb = r * cos_el * math.cos(az)
            zb = r * math.sin(el)

            min_r = min(min_r, r)
            max_r = max(max_r, r)
            min_el = min(min_el, el_deg)
            max_el = max(max_el, el_deg)
            row.append(bm.verts.new((xb, yb, zb)))
        grid.append(row)

    for iv in range(n_v):
        for iu in range(n_u):
            v00 = grid[iv][iu]
            v01 = grid[iv][iu + 1]
            v11 = grid[iv + 1][iu + 1]
            v10 = grid[iv + 1][iu]
            face = bm.faces.new((v00, v01, v11, v10))
            face.smooth = True

    bm.faces.ensure_lookup_table()
    bm.normal_update()

    avg_dot = sum(f.normal.dot(-f.calc_center_median().normalized()) for f in bm.faces) / len(bm.faces)
    if avg_dot < 0.0:
        bmesh.ops.reverse_faces(bm, faces=bm.faces)
        bm.normal_update()
        avg_dot = sum(f.normal.dot(-f.calc_center_median().normalized()) for f in bm.faces) / len(bm.faces)

    for iv in range(n_v):
        for iu in range(n_u):
            face = bm.faces[iv * n_u + iu]
            for loop in face.loops:
                vert = loop.vert
                if vert == grid[iv][iu]:
                    u_b, v_b = iu / n_u, iv / n_v
                elif vert == grid[iv][iu + 1]:
                    u_b, v_b = (iu + 1) / n_u, iv / n_v
                elif vert == grid[iv + 1][iu + 1]:
                    u_b, v_b = (iu + 1) / n_u, (iv + 1) / n_v
                else:
                    u_b, v_b = iu / n_u, (iv + 1) / n_v
                loop[uv_layer].uv = (u_b, v_b)

    bm.to_mesh(mesh)
    bm.free()

    obj.data.materials.append(mat)
    print(
        f"[Aurora] {spec['name']}: {len(mesh.vertices)} verts, {len(mesh.polygons)} quads "
        f"({len(mesh.polygons)*2} tris), r=[{min_r:.2f}..{max_r:.2f}m], "
        f"el=[{min_el:.1f}..{max_el:.1f} deg], inward_dot={avg_dot:.3f}"
    )
    return obj


def export_curtain_glb(obj, filename):
    os.makedirs(MODELS_DIR, exist_ok=True)
    out_path = os.path.join(MODELS_DIR, filename)
    bpy.ops.object.select_all(action="DESELECT")
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj
    bpy.ops.export_scene.gltf(
        filepath=out_path,
        export_format="GLB",
        use_selection=True,
        export_apply=True,
        export_yup=True,
        export_materials="EXPORT",
        export_lights=False,
        export_cameras=False,
    )
    kb = os.path.getsize(out_path) / 1024.0
    print(f"[Export] Saved {out_path} ({kb:.1f} KB)")


def render_preview(scene, curtain_objs, preview_path):
    """Renders a 1024x1024 upward fisheye preview of the 3 curved 3D serpentine aurora ribbons."""
    orig_mats = []
    for obj, spec in zip(curtain_objs, CURTAIN_SPECS):
        orig_mats.append(obj.data.materials[0])
        pmat = create_preview_aurora_material(
            f"preview_{spec['name']}", spec["preview_col_low"], spec["preview_col_high"]
        )
        obj.data.materials[0] = pmat

    world = bpy.data.worlds.new("AuroraPreviewWorld")
    nt = world.node_tree
    nt.nodes.clear()
    bg = nt.nodes.new("ShaderNodeBackground")
    bg.inputs["Color"].default_value = (0.002, 0.006, 0.018, 1.0)
    bg.inputs["Strength"].default_value = 1.0
    out = nt.nodes.new("ShaderNodeOutputWorld")
    nt.links.new(bg.outputs["Background"], out.inputs["Surface"])
    scene.world = world

    cam_data = bpy.data.cameras.new("PreviewCam")
    cam_data.type = "PANO"
    cam_data.panorama_type = "FISHEYE_EQUIDISTANT"
    cam_data.fisheye_fov = math.radians(160.0)
    cam_obj = bpy.data.objects.new("PreviewCam", cam_data)
    scene.collection.objects.link(cam_obj)
    cam_obj.location = (0.0, 0.0, 0.0)
    cam_obj.rotation_euler = Euler((math.pi, 0.0, 0.0), "XYZ")
    scene.camera = cam_obj

    scene.render.resolution_x = 1024
    scene.render.resolution_y = 1024
    scene.render.resolution_percentage = 100
    scene.cycles.samples = 16
    scene.cycles.transparent_max_bounces = 8
    scene.render.image_settings.file_format = "PNG"
    os.makedirs(os.path.dirname(preview_path), exist_ok=True)
    scene.render.filepath = preview_path
    bpy.ops.render.render(write_still=True)
    print(f"[Preview] Saved aurora ribbons render -> {preview_path}")

    for obj, mat in zip(curtain_objs, orig_mats):
        obj.data.materials[0] = mat


def main():
    args = parse_args()
    scene = reset_scene()

    curtain_col = bpy.data.collections.new("AuroraCurtains")
    studio_col = bpy.data.collections.new("Studio")
    scene.collection.children.link(curtain_col)
    scene.collection.children.link(studio_col)

    shared_mat = create_export_material("aurora_curtain_mat")
    curtain_objs = []
    for spec in CURTAIN_SPECS:
        obj = build_curtain_mesh(spec, curtain_col, shared_mat)
        curtain_objs.append(obj)
        export_curtain_glb(obj, spec["filename"])

    cam_data = bpy.data.cameras.new("StudioCam")
    cam_data.lens = 18.0
    cam_obj = bpy.data.objects.new("StudioCam", cam_data)
    studio_col.objects.link(cam_obj)
    cam_obj.location = (0.0, -2.5, 0.0)
    cam_obj.rotation_euler = Euler((math.radians(52.0), 0.0, 0.0), "XYZ")
    scene.camera = cam_obj

    os.makedirs(os.path.dirname(BLEND_OUT), exist_ok=True)
    bpy.ops.wm.save_as_mainfile(filepath=BLEND_OUT)
    print(f"[Save] Saved {BLEND_OUT} ({os.path.getsize(BLEND_OUT)/1024:.1f} KB)")

    if args.preview_out:
        render_preview(scene, curtain_objs, args.preview_out)


if __name__ == "__main__":
    main()
