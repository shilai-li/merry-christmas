#!/usr/bin/env python3
"""
Sculpts assets/blender/pull_cord_switch.blend and exports two modular glTF 2.0 assets
for PICO Spatial SDK 6.3.4:
  - app/src/main/assets/models/sky_pull_rosette.glb  (ceiling brass canopy mount at y = 0)
  - app/src/main/assets/models/sky_pull_pendant.glb  (beaded brass chain + weighted lamp acorn + glowing crystal tip)

Coordinate convention (Blender Z-up -> glTF Y-up):
  - sky_pull_rosette.glb: top rim flush at z = 0 (glTF y = 0), drops down to z = -0.024 m.
  - sky_pull_pendant.glb: pendant grip centered around z = 0 (glTF y = 0), crystal tip at z = -0.062 m,
    beaded brass chain extending cleanly upward from z = +0.036 m to z = +1.45 m so it reaches
    any room ceiling cleanly even during a 10 cm downward pull!

Usage:
    blender --background --python assets/blender/build_pull_cord_switch.py
"""

from __future__ import annotations

import json
import math
import struct
from pathlib import Path

import bmesh
import bpy
from mathutils import Matrix, Vector

REPO_ROOT = Path(__file__).resolve().parents[2]
MODELS_DIR = REPO_ROOT / "app" / "src" / "main" / "assets" / "models"
BLEND_OUT = REPO_ROOT / "assets" / "blender" / "pull_cord_switch.blend"
ROSETTE_OUT = MODELS_DIR / "sky_pull_rosette.glb"
PENDANT_OUT = MODELS_DIR / "sky_pull_pendant.glb"
PREVIEW_OUT = Path("/tmp/preview_pull_cord_switch.png")


def make_pbr_mat(
    name: str,
    base_color: tuple[float, float, float, float],
    metallic: float,
    roughness: float,
    emissive: tuple[float, float, float] | None = None,
    emissive_strength: float = 0.0,
) -> bpy.types.Material:
    mat = bpy.data.materials.new(name=name)
    mat.use_backface_culling = True
    nt = mat.node_tree
    bsdf = nt.nodes.get("Principled BSDF")
    bsdf.inputs["Base Color"].default_value = base_color
    bsdf.inputs["Metallic"].default_value = metallic
    bsdf.inputs["Roughness"].default_value = roughness
    if emissive is not None and emissive_strength > 0.0:
        bsdf.inputs["Emission Color"].default_value = (*emissive, 1.0)
        bsdf.inputs["Emission Strength"].default_value = emissive_strength
    return mat


def lathe_profile(
    bm: bmesh.types.BMesh,
    profile_rz: list[tuple[float, float]],
    segments: int = 36,
    cap_bottom: bool = True,
    cap_top: bool = True,
) -> None:
    """Revolves a (radius, z) profile around +Z into bm with smooth normals."""
    rings = []
    for r, z in profile_rz:
        ring = []
        for i in range(segments):
            ang = 2.0 * math.pi * i / segments
            ring.append(bm.verts.new((r * math.cos(ang), r * math.sin(ang), z)))
        rings.append(ring)

    for k in range(len(rings) - 1):
        r0, r1 = rings[k], rings[k + 1]
        for i in range(segments):
            ni = (i + 1) % segments
            f = bm.faces.new((r0[i], r0[ni], r1[ni], r1[i]))
            f.smooth = True

    if cap_bottom and profile_rz[0][0] > 1e-5:
        c = bm.verts.new((0.0, 0.0, profile_rz[0][1]))
        r0 = rings[0]
        for i in range(segments):
            ni = (i + 1) % segments
            f = bm.faces.new((c, r0[ni], r0[i]))
            f.smooth = False

    if cap_top and profile_rz[-1][0] > 1e-5:
        c = bm.verts.new((0.0, 0.0, profile_rz[-1][1]))
        rt = rings[-1]
        for i in range(segments):
            ni = (i + 1) % segments
            f = bm.faces.new((c, rt[i], rt[ni]))
            f.smooth = False


def build_rosette(col: bpy.types.Collection, mat_brass: bpy.types.Material, mat_dark: bpy.types.Material) -> list[bpy.types.Object]:
    """Stepped vintage brass ceiling canopy rosette (7.6 cm diameter, flush at z = 0)."""
    bm = bmesh.new()
    profile = [
        (0.008, -0.024),
        (0.011, -0.022),
        (0.012, -0.016),
        (0.024, -0.012),
        (0.032, -0.008),
        (0.036, -0.004),
        (0.038, -0.001),
        (0.038,  0.000),
    ]
    lathe_profile(bm, profile, segments=40, cap_bottom=True, cap_top=True)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    mesh = bpy.data.meshes.new("Sky_Pull_Rosette_Mesh")
    bm.to_mesh(mesh)
    bm.free()
    obj = bpy.data.objects.new("Sky_Pull_Rosette", mesh)
    obj.data.materials.append(mat_brass)
    col.objects.link(obj)

    # Recessed dark-bronze grommet eyelet at center bottom
    bm2 = bmesh.new()
    lathe_profile(
        bm2,
        [(0.0055, -0.0255), (0.0085, -0.0245), (0.0085, -0.0225), (0.0055, -0.0225)],
        segments=24,
        cap_bottom=True,
        cap_top=False,
    )
    bmesh.ops.recalc_face_normals(bm2, faces=bm2.faces)
    m2 = bpy.data.meshes.new("Sky_Pull_Grommet_Mesh")
    bm2.to_mesh(m2)
    bm2.free()
    o2 = bpy.data.objects.new("Sky_Pull_Grommet", m2)
    o2.data.materials.append(mat_dark)
    col.objects.link(o2)
    return [obj, o2]


def build_pendant_and_chain(
    col: bpy.types.Collection,
    mat_brass: bpy.types.Material,
    mat_knurl: bpy.types.Material,
    mat_crystal: bpy.types.Material,
) -> list[bpy.types.Object]:
    """Weighted champagne-brass lamp acorn pendant + glowing faceted crystal tip + 1.45 m beaded chain."""
    # 1. Main machined brass acorn body (centered around z = 0, radius ~2.0 cm, height ~8.2 cm)
    bm_body = bmesh.new()
    acorn_profile = [
        (0.0060, -0.044),
        (0.0095, -0.041),
        (0.0135, -0.034),
        (0.0172, -0.024),
        (0.0195, -0.012),
        (0.0205,  0.000),
        (0.0202,  0.010),
        (0.0180,  0.017),
        (0.0212,  0.020),  # crisp lip collar
        (0.0212,  0.023),
        (0.0165,  0.026),
        (0.0115,  0.031),
        (0.0075,  0.036),
        (0.0055,  0.042),
    ]
    lathe_profile(bm_body, acorn_profile, segments=40, cap_bottom=True, cap_top=True)

    # Beaded brass pull-chain extending upward from z = +0.044 m to z = +1.45 m
    # Thin continuous brass core wire + spaced machined beads (low-poly, ultra crisp in VR!)
    lathe_profile(
        bm_body,
        [(0.0014, 0.040), (0.0014, 1.450)],
        segments=8,
        cap_bottom=False,
        cap_top=True,
    )
    bead_z = 0.048
    while bead_z <= 1.44:
        bmesh.ops.create_icosphere(
            bm_body,
            subdivisions=1,
            radius=0.0029,
            matrix=Matrix.Translation((0.0, 0.0, bead_z)),
        )
        bead_z += 0.014

    bmesh.ops.recalc_face_normals(bm_body, faces=bm_body.faces)
    for f in bm_body.faces:
        f.smooth = True
    m_body = bpy.data.meshes.new("Sky_Pull_Acorn_Brass_Mesh")
    bm_body.to_mesh(m_body)
    bm_body.free()
    o_body = bpy.data.objects.new("Sky_Pull_Acorn_Brass", m_body)
    o_body.data.materials.append(mat_brass)
    col.objects.link(o_body)

    # 2. Tactile knurled bronze-brass grip ring around the upper waist (z = +0.008 .. +0.017 m)
    bm_knurl = bmesh.new()
    n_flutes = 32
    z0, z1 = 0.0075, 0.0175
    r_in, r_out = 0.0196, 0.0216
    ring_b, ring_t = [], []
    for i in range(n_flutes * 2):
        ang = 2.0 * math.pi * i / (n_flutes * 2)
        r = r_out if (i % 2 == 0) else r_in
        ring_b.append(bm_knurl.verts.new((r * math.cos(ang), r * math.sin(ang), z0)))
        ring_t.append(bm_knurl.verts.new((r * math.cos(ang), r * math.sin(ang), z1)))
    m = len(ring_b)
    for i in range(m):
        ni = (i + 1) % m
        f = bm_knurl.faces.new((ring_b[i], ring_b[ni], ring_t[ni], ring_t[i]))
        f.smooth = False
    bmesh.ops.recalc_face_normals(bm_knurl, faces=bm_knurl.faces)
    m_knurl = bpy.data.meshes.new("Sky_Pull_Knurl_Band_Mesh")
    bm_knurl.to_mesh(m_knurl)
    bm_knurl.free()
    o_knurl = bpy.data.objects.new("Sky_Pull_Knurl_Band", m_knurl)
    o_knurl.data.materials.append(mat_knurl)
    col.objects.link(o_knurl)

    # 3. Faceted glowing warm-gold starlight crystal drop at the bottom tip (z = -0.043 .. -0.064 m)
    bm_crys = bmesh.new()
    top_v = bm_crys.verts.new((0.0, 0.0, -0.042))
    bot_v = bm_crys.verts.new((0.0, 0.0, -0.064))
    mid_ring = []
    n_facets = 8
    for i in range(n_facets):
        ang = 2.0 * math.pi * i / n_facets
        mid_ring.append(bm_crys.verts.new((0.0092 * math.cos(ang), 0.0092 * math.sin(ang), -0.052)))
    for i in range(n_facets):
        ni = (i + 1) % n_facets
        bm_crys.faces.new((top_v, mid_ring[i], mid_ring[ni]))
        bm_crys.faces.new((bot_v, mid_ring[ni], mid_ring[i]))
    bmesh.ops.recalc_face_normals(bm_crys, faces=bm_crys.faces)
    for f in bm_crys.faces:
        f.smooth = False
    m_crys = bpy.data.meshes.new("Sky_Pull_Crystal_Tip_Mesh")
    bm_crys.to_mesh(m_crys)
    bm_crys.free()
    o_crys = bpy.data.objects.new("Sky_Pull_Crystal_Tip", m_crys)
    o_crys.data.materials.append(mat_crystal)
    col.objects.link(o_crys)

    return [o_body, o_knurl, o_crys]


def export_glb(objs: list[bpy.types.Object], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.object.select_all(action="DESELECT")
    for o in objs:
        o.select_set(True)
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
        export_draco_mesh_compression_enable=False,
    )
    raw = out_path.read_bytes()
    jlen, _ = struct.unpack_from("<I4s", raw, 12)
    j = json.loads(raw[20 : 20 + jlen].decode("utf-8"))
    tris = sum(j["accessors"][p["indices"]]["count"] // 3 for m in j["meshes"] for p in m["primitives"])
    print(f"[Export] {out_path.name}: {tris} tris, {len(raw)/1024:.1f} KB, mats={[m['name'] for m in j['materials']]}")


def main() -> None:
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.unit_settings.system = "METRIC"
    scene.unit_settings.scale_length = 1.0
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.samples = 32
    scene.view_settings.view_transform = "AgX"

    world = bpy.data.worlds.new("Studio_World")
    scene.world = world
    bg = world.node_tree.nodes.get("Background")
    bg.inputs[0].default_value = (0.04, 0.055, 0.085, 1.0)
    bg.inputs[1].default_value = 0.8

    col_rosette = bpy.data.collections.new("01_Ceiling_Rosette")
    col_pendant = bpy.data.collections.new("02_Pull_Pendant_And_Chain")
    col_studio = bpy.data.collections.new("Studio")
    for c in (col_rosette, col_pendant, col_studio):
        scene.collection.children.link(c)

    mat_brass = make_pbr_mat("Mat_Champagne_Brass", (0.90, 0.72, 0.34, 1.0), metallic=0.95, roughness=0.21)
    mat_knurl = make_pbr_mat("Mat_Knurled_Bronze", (0.58, 0.43, 0.19, 1.0), metallic=0.88, roughness=0.38)
    mat_dark = make_pbr_mat("Mat_Dark_Bronze", (0.20, 0.15, 0.08, 1.0), metallic=0.82, roughness=0.45)
    mat_crystal = make_pbr_mat(
        "Mat_Starlight_Crystal_Tip",
        (1.00, 0.90, 0.62, 1.0),
        metallic=0.05,
        roughness=0.10,
        emissive=(1.00, 0.82, 0.44),
        emissive_strength=2.1,
    )

    rosette_objs = build_rosette(col_rosette, mat_brass, mat_dark)
    pendant_objs = build_pendant_and_chain(col_pendant, mat_brass, mat_knurl, mat_crystal)

    # Export both GLBs cleanly at their canonical local origins (z = 0)
    export_glb(rosette_objs, ROSETTE_OUT)
    export_glb(pendant_objs, PENDANT_OUT)

    # Position rosette at z = +0.55 m in the .blend review scene so user sees both rosette + pendant cleanly
    for o in rosette_objs:
        o.location.z = 0.55

    # Studio lights & hero review camera
    key_d = bpy.data.lights.new("Key_Light", type="AREA")
    key_d.energy = 28.0
    key_d.size = 0.6
    key_d.color = (1.0, 0.95, 0.86)
    key_o = bpy.data.objects.new("Key_Light", key_d)
    key_o.location = (0.35, -0.45, 0.25)
    key_o.rotation_euler = (Vector((0, 0, 0)) - key_o.location).to_track_quat("-Z", "Y").to_euler()
    col_studio.objects.link(key_o)

    rim_d = bpy.data.lights.new("Rim_Light", type="AREA")
    rim_d.energy = 18.0
    rim_d.size = 0.5
    rim_d.color = (0.72, 0.88, 1.0)
    rim_o = bpy.data.objects.new("Rim_Light", rim_d)
    rim_o.location = (-0.40, 0.35, 0.15)
    rim_o.rotation_euler = (Vector((0, 0, 0)) - rim_o.location).to_track_quat("-Z", "Y").to_euler()
    col_studio.objects.link(rim_o)

    cam_d = bpy.data.cameras.new("Preview_Cam")
    cam_d.lens = 55.0
    cam_o = bpy.data.objects.new("Preview_Cam", cam_d)
    cam_o.location = (0.0, -0.34, 0.02)
    cam_o.rotation_euler = (Vector((0.0, 0.0, 0.0)) - cam_o.location).to_track_quat("-Z", "Y").to_euler()
    col_studio.objects.link(cam_o)
    scene.camera = cam_o

    scene.render.resolution_x = 800
    scene.render.resolution_y = 960
    scene.render.filepath = str(PREVIEW_OUT)
    bpy.ops.render.render(write_still=True)
    print(f"[Preview] Saved {PREVIEW_OUT}")

    BLEND_OUT.parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.wm.save_as_mainfile(filepath=str(BLEND_OUT))
    print(f"[Save] Saved {BLEND_OUT}")


if __name__ == "__main__":
    main()
