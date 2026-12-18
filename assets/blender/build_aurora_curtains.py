#!/usr/bin/env python3
"""
Builds assets/blender/aurora_curtains.blend and exports 3 graceful, undulating, serpentine 3D
aurora curtain ribbon meshes arching wide & high across the overhead sky dome:
  - app/src/main/assets/models/aurora_curtain_1.glb
  - app/src/main/assets/models/aurora_curtain_2.glb
  - app/src/main/assets/models/aurora_curtain_3.glb

Depth separation (true far-field real-sky scale, 15x original):
  - sky_hemisphere.glb:  R = 180.0 m (perceptually optical infinity, vergence < 0.02 deg)
  - background stars:    R = 159.0 m
  - shooting stars:      R = 153.0 m
  - constellations:      R = 141.0 m
  - aurora_curtain_1..3: R = 118.5..136.2 m (high-altitude upper atmosphere!)
  - drifting night clouds: R = 96.0 m (high-altitude cirrus wisps below aurora)

UV convention:
  - Blender UV v_b = 0 -> bottom ionization rim (lower elevation)
  - Blender UV v_b = 1 -> top fading crown (higher elevation toward zenith)
  - On glTF export, v_gltf = 1 - v_b, so v_gltf = 1.0 is the bright bottom rim and
    v_gltf = 0.0 is the fading upper crown (matching Android Bitmap top-down y = 0..H-1).
"""

import argparse
import math
from pathlib import Path
import sys
import bmesh
import bpy
from mathutils import Euler

REPO_ROOT = Path(__file__).resolve().parents[2]
BLEND_OUT = REPO_ROOT / "assets" / "blender" / "aurora_curtains.blend"
MODELS_DIR = REPO_ROOT / "app" / "src" / "main" / "assets" / "models"
SKY_GLB = MODELS_DIR / "sky_hemisphere.glb"

CURTAIN_SPECS = [
    {
        "name": "aurora_curtain_1",
        "filename": "aurora_curtain_1.glb",
        # Hero sweeping S-curtain across left -> forward overhead sky (frames left of Moon at az=35, el=42)
        "az_start_deg": -82.0,
        "az_end_deg": 28.0,
        "shell_radius": 126.0,
        "el_bot_base": 30.0,
        "el_bot_arch": 11.5,
        "el_s_amp": 6.0,
        "el_s_freq": 1.30,
        "el_s_phase": 0.42,
        "el_pleat_amp": 2.6,
        "el_pleat_freq": 3.5,
        "el_pleat_phase": 0.65,
        "el_pleat2_amp": 0.85,
        "el_pleat2_freq": 7.0,
        "rad_pleat_amp": 5.1,
        "el_span_deg": 25.0,
    },
    {
        "name": "aurora_curtain_2",
        "filename": "aurora_curtain_2.glb",
        # High sweeping deep-layer crown ribbon arching across left-rear -> near-zenith -> front-left
        "az_start_deg": -158.0,
        "az_end_deg": -6.0,
        "shell_radius": 131.7,
        "el_bot_base": 40.5,
        "el_bot_arch": 12.0,
        "el_s_amp": 5.2,
        "el_s_freq": 1.45,
        "el_s_phase": 1.90,
        "el_pleat_amp": 2.3,
        "el_pleat_freq": 4.0,
        "el_pleat_phase": 1.72,
        "el_pleat2_amp": 0.72,
        "el_pleat2_freq": 8.0,
        "rad_pleat_amp": 3.9,
        "el_span_deg": 23.5,
    },
    {
        "name": "aurora_curtain_3",
        "filename": "aurora_curtain_3.glb",
        # Flanking graceful ribbon across right-rear sky vault (cleanly frames right of Moon at az=35, el=42)
        "az_start_deg": 58.0,
        "az_end_deg": 198.0,
        "shell_radius": 122.25,
        "el_bot_base": 28.5,
        "el_bot_arch": 10.8,
        "el_s_amp": 6.4,
        "el_s_freq": 1.25,
        "el_s_phase": 2.85,
        "el_pleat_amp": 2.5,
        "el_pleat_freq": 3.5,
        "el_pleat_phase": 2.48,
        "el_pleat2_amp": 0.80,
        "el_pleat2_freq": 6.5,
        "rad_pleat_amp": 4.2,
        "el_span_deg": 25.0,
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
    parser.add_argument("--sky-tex", type=str, default="")
    parser.add_argument("--aurora-tex", type=str, default="")
    parser.add_argument("--skip-export", action="store_true")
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
    scene.view_settings.view_transform = "Standard"
    scene.view_settings.look = "None"
    return scene


def create_export_material(name="aurora_curtain_mat"):
    """Clean double-sided placeholder material for glTF export (overridden by Kotlin UnlitMaterial)."""
    mat = bpy.data.materials.new(name=name)
    mat.use_backface_culling = False
    nt = mat.node_tree
    nt.nodes.clear()
    bg = nt.nodes.new("ShaderNodeBackground")
    bg.inputs["Color"].default_value = (0.18, 0.98, 0.68, 1.0)
    bg.inputs["Strength"].default_value = 1.0
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    nt.links.new(bg.outputs["Background"], out.inputs["Surface"])
    return mat


def create_textured_additive_aurora_material(name, aurora_img, gain=1.0):
    """Matches runtime UnlitMaterial(BlendingMode.ADD, applyToneMapping=false, CLAMP_TO_EDGE)."""
    mat = bpy.data.materials.new(name=name)
    mat.use_backface_culling = False
    nt = mat.node_tree
    nt.nodes.clear()

    tex = nt.nodes.new("ShaderNodeTexImage")
    tex.image = aurora_img
    tex.extension = "CLIP"

    mul_a = nt.nodes.new("ShaderNodeMath")
    mul_a.operation = "MULTIPLY"
    mul_a.inputs[1].default_value = gain
    nt.links.new(tex.outputs["Alpha"], mul_a.inputs[0])

    emis = nt.nodes.new("ShaderNodeEmission")
    nt.links.new(tex.outputs["Color"], emis.inputs["Color"])
    nt.links.new(mul_a.outputs["Value"], emis.inputs["Strength"])

    trans = nt.nodes.new("ShaderNodeBsdfTransparent")
    add_sh = nt.nodes.new("ShaderNodeAddShader")
    nt.links.new(trans.outputs["BSDF"], add_sh.inputs[0])
    nt.links.new(emis.outputs["Emission"], add_sh.inputs[1])

    out = nt.nodes.new("ShaderNodeOutputMaterial")
    nt.links.new(add_sh.outputs["Shader"], out.inputs["Surface"])
    return mat


def build_curtain_mesh(spec, collection, mat, n_u=92, n_v=10):
    """
    Generates a silky, pleated, undulating 3D aurora curtain (92 x 10 quads = 1,840 tris each;
    5,520 tris total across all 3 curtains). Vertical rows concentrate slightly near the crisp
    scalloped lower rim (v^1.16) for smooth silhouette curvature while keeping UVs uniform.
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
        v = iv / float(n_v)       # Uniform UV altitude [0 bottom .. 1 top]
        vg = v ** 1.16            # Slightly finer geometry near the crisp bright lower rim
        row = []
        for iu in range(n_u + 1):
            u = iu / float(n_u)
            end_env = math.sin(u * math.pi) ** 0.72

            az_deg = (
                spec["az_start_deg"]
                + (spec["az_end_deg"] - spec["az_start_deg"]) * u
                + 4.8 * math.sin(u * 2.0 * math.pi + spec["el_s_phase"]) * (0.28 + 0.72 * vg) * end_env
            )

            s_wave = spec["el_s_amp"] * math.sin(
                u * spec["el_s_freq"] * 2.0 * math.pi + spec["el_s_phase"]
            ) * end_env
            pleat = spec["el_pleat_amp"] * math.sin(
                u * spec["el_pleat_freq"] * 2.0 * math.pi + spec["el_pleat_phase"] + vg * 0.30
            ) * end_env
            pleat2 = spec["el_pleat2_amp"] * math.sin(
                u * spec["el_pleat2_freq"] * 2.0 * math.pi + spec["el_pleat_phase"] * 1.7 + vg * 0.20
            ) * end_env
            el_bot_deg = spec["el_bot_base"] + spec["el_bot_arch"] * end_env + s_wave + pleat + pleat2

            height_deg = spec["el_span_deg"] * (0.46 + 0.54 * end_env) * (
                1.0 + 0.14 * math.sin(u * 3.0 * math.pi + spec["el_pleat_phase"])
            )
            el_deg = min(84.5, el_bot_deg + height_deg * vg)

            # Smooth 3D radial pleats for lush VR stereoscopic depth (strictly inside 118.5..136.2 m,
            # well in front of the 141 m constellation sphere and 180 m sky dome)
            r = (
                spec["shell_radius"]
                + spec["rad_pleat_amp"] * math.sin(
                    u * spec["el_pleat_freq"] * 2.0 * math.pi + spec["el_pleat_phase"] + vg * 0.35
                ) * end_env
                + 1.5 * math.sin(u * 2.5 * math.pi + spec["el_s_phase"]) * end_env
                + 2.7 * (vg - 0.5)
            )
            r = max(118.5, min(136.2, r))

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
                    u_b, v_b = iu / float(n_u), iv / float(n_v)
                elif vert == grid[iv][iu + 1]:
                    u_b, v_b = (iu + 1) / float(n_u), iv / float(n_v)
                elif vert == grid[iv + 1][iu + 1]:
                    u_b, v_b = (iu + 1) / float(n_u), (iv + 1) / float(n_v)
                else:
                    u_b, v_b = iu / float(n_u), (iv + 1) / float(n_v)
                loop[uv_layer].uv = (u_b, v_b)

    bm.to_mesh(mesh)
    bm.free()

    obj.data.materials.append(mat)
    tris = len(mesh.polygons) * 2
    print(
        f"[Aurora] {spec['name']}: {len(mesh.vertices)} verts, {len(mesh.polygons)} quads "
        f"({tris} tris), r=[{min_r:.2f}..{max_r:.2f}m], "
        f"el=[{min_el:.1f}..{max_el:.1f} deg], inward_dot={avg_dot:.3f}"
    )
    return obj, tris


def export_curtain_glb(obj, filename):
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = MODELS_DIR / filename
    bpy.ops.object.select_all(action="DESELECT")
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj
    bpy.ops.export_scene.gltf(
        filepath=str(out_path),
        export_format="GLB",
        use_selection=True,
        export_apply=True,
        export_yup=True,
        export_materials="EXPORT",
        export_lights=False,
        export_cameras=False,
        export_draco_mesh_compression_enable=False,
    )
    print(f"[Export] Saved {out_path} ({out_path.stat().st_size / 1024.0:.1f} KB)")


def render_preview(scene, curtain_objs, preview_path, sky_tex_path="", aurora_tex_path=""):
    """
    Renders a 1280x960 upward-looking room-ceiling perspective showing the 3 re-imported
    aurora curtains with the actual upgraded striated texture hovering over sky_hemisphere.glb
    textured with sky_nordic_6k.webp (standard sRGB unlit view, matching runtime BlendingMode.ADD
    and setApplyToneMapping(false)).
    """
    scene.view_settings.view_transform = "Standard"
    scene.view_settings.look = "None"
    scene.view_settings.exposure = 0.0

    # Replace viewport curtains by importing the exported GLBs to verify exact exported glTF UVs!
    for o in curtain_objs:
        o.hide_render = True

    imported_curtains = []
    gains = [0.88, 0.72, 0.78]
    aurora_img = None
    if aurora_tex_path and Path(aurora_tex_path).exists():
        aurora_img = bpy.data.images.load(aurora_tex_path, check_existing=False)
        aurora_img.colorspace_settings.name = "sRGB"

    for spec, gain in zip(CURTAIN_SPECS, gains):
        glb_path = MODELS_DIR / spec["filename"]
        before = set(bpy.data.objects)
        bpy.ops.import_scene.gltf(filepath=str(glb_path))
        new_objs = [o for o in set(bpy.data.objects) - before if o.type == "MESH"]
        for no in new_objs:
            if aurora_img is not None:
                pmat = create_textured_additive_aurora_material(f"prev_{spec['name']}", aurora_img, gain=gain)
                no.data.materials.clear()
                no.data.materials.append(pmat)
            imported_curtains.append(no)

    # Import sky_hemisphere.glb and bind sky_nordic_6k.webp
    if SKY_GLB.exists() and sky_tex_path and Path(sky_tex_path).exists():
        before = set(bpy.data.objects)
        bpy.ops.import_scene.gltf(filepath=str(SKY_GLB))
        sky_img = bpy.data.images.load(sky_tex_path, check_existing=False)
        sky_img.colorspace_settings.name = "sRGB"
        sky_mat = bpy.data.materials.new("prev_sky_mat")
        sky_mat.use_backface_culling = False
        nt = sky_mat.node_tree
        nt.nodes.clear()
        tex = nt.nodes.new("ShaderNodeTexImage")
        tex.image = sky_img
        tex.extension = "EXTEND"
        emis = nt.nodes.new("ShaderNodeEmission")
        emis.inputs["Strength"].default_value = 1.0
        out = nt.nodes.new("ShaderNodeOutputMaterial")
        nt.links.new(tex.outputs["Color"], emis.inputs["Color"])
        nt.links.new(emis.outputs["Emission"], out.inputs["Surface"])
        for so in [o for o in set(bpy.data.objects) - before if o.type == "MESH"]:
            so.data.materials.clear()
            so.data.materials.append(sky_mat)

    world = bpy.data.worlds.new("AuroraPreviewWorld")
    nt = world.node_tree
    nt.nodes.clear()
    bg = nt.nodes.new("ShaderNodeBackground")
    bg.inputs["Color"].default_value = (0.002, 0.005, 0.014, 1.0)
    bg.inputs["Strength"].default_value = 1.0
    out = nt.nodes.new("ShaderNodeOutputWorld")
    nt.links.new(bg.outputs["Background"], out.inputs["Surface"])
    scene.world = world

    # Wide-angle upward room-ceiling perspective looking slightly forward (+Y in Blender Z-up = -Z in glTF)
    cam_data = bpy.data.cameras.new("PreviewCam")
    cam_data.type = "PERSP"
    cam_data.lens = 14.0
    cam_data.sensor_width = 36.0
    cam_data.clip_end = 1000.0
    cam_obj = bpy.data.objects.new("PreviewCam", cam_data)
    scene.collection.objects.link(cam_obj)
    cam_obj.location = (0.0, -0.3, 0.0)
    # In Blender: rot_x = 0 looks straight down (-Z), rot_x = 180 looks straight up (+Z),
    # rot_x = 146 looks forward-up (+Y, +Z) at elevation ~56 deg — classic standing-in-room ceiling view!
    cam_obj.rotation_euler = Euler((math.radians(148.0), 0.0, 0.0), "XYZ")
    scene.camera = cam_obj

    scene.render.resolution_x = 1280
    scene.render.resolution_y = 960
    scene.render.resolution_percentage = 100
    scene.cycles.samples = 12
    scene.cycles.transparent_max_bounces = 8
    scene.render.image_settings.file_format = "PNG"
    out_p = Path(preview_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    scene.render.filepath = str(out_p)
    bpy.ops.render.render(write_still=True)
    print(f"[Preview] Saved aurora 3D perspective render -> {out_p}")


def main():
    args = parse_args()
    scene = reset_scene()

    curtain_col = bpy.data.collections.new("AuroraCurtains")
    studio_col = bpy.data.collections.new("Studio")
    scene.collection.children.link(curtain_col)
    scene.collection.children.link(studio_col)

    shared_mat = create_export_material("aurora_curtain_mat")
    curtain_objs = []
    total_tris = 0
    for spec in CURTAIN_SPECS:
        obj, tris = build_curtain_mesh(spec, curtain_col, shared_mat)
        curtain_objs.append(obj)
        total_tris += tris
        if not args.skip_export:
            export_curtain_glb(obj, spec["filename"])
    print(f"[Aurora] Total triangles across 3 curtains: {total_tris}")

    cam_data = bpy.data.cameras.new("StudioCam")
    cam_data.lens = 14.0
    cam_obj = bpy.data.objects.new("StudioCam", cam_data)
    studio_col.objects.link(cam_obj)
    cam_obj.location = (0.0, -0.3, 0.0)
    cam_obj.rotation_euler = Euler((math.radians(148.0), 0.0, 0.0), "XYZ")
    scene.camera = cam_obj

    if not args.skip_export:
        BLEND_OUT.parent.mkdir(parents=True, exist_ok=True)
        bpy.ops.wm.save_as_mainfile(filepath=str(BLEND_OUT))
        print(f"[Save] Saved {BLEND_OUT} ({BLEND_OUT.stat().st_size / 1024.0:.1f} KB)")

    if args.preview_out:
        render_preview(
            scene,
            curtain_objs,
            args.preview_out,
            sky_tex_path=args.sky_tex,
            aurora_tex_path=args.aurora_tex,
        )


if __name__ == "__main__":
    main()
