#!/usr/bin/env python3
"""
Sculpts assets/blender/christmas_balloon.blend and exports a realistic, glossy festive
Christmas balloon + tied knot + curling gold string:
  - app/src/main/assets/models/christmas_balloon.glb

Coordinate convention (Blender Z-up -> glTF Y-up):
  - Origin (0, 0, 0) sits at the center of the balloon bulb (~22 cm diameter, ~28 cm tall).
  - Tied latex neck knot at z = -0.145 m.
  - Graceful curling golden ribbon string hangs from z = -0.145 m down to z = -0.46 m.

Usage:
    blender --background --python assets/blender/build_christmas_balloon.py
"""

from __future__ import annotations

import json
import math
import struct
from pathlib import Path

import bmesh
import bpy
from mathutils import Vector

REPO_ROOT = Path(__file__).resolve().parents[2]
MODELS_DIR = REPO_ROOT / "app" / "src" / "main" / "assets" / "models"
BLEND_OUT = REPO_ROOT / "assets" / "blender" / "christmas_balloon.blend"
GLB_OUT = MODELS_DIR / "christmas_balloon.glb"
PREVIEW_OUT = Path("/tmp/preview_christmas_balloon.png")


def make_pbr_mat(
    name: str,
    base_color: tuple[float, float, float, float],
    metallic: float,
    roughness: float,
) -> bpy.types.Material:
    mat = bpy.data.materials.new(name=name)
    mat.use_backface_culling = True
    bsdf = mat.node_tree.nodes.get("Principled BSDF")
    bsdf.inputs["Base Color"].default_value = base_color
    bsdf.inputs["Metallic"].default_value = metallic
    bsdf.inputs["Roughness"].default_value = roughness
    return mat


def lathe_profile(bm: bmesh.types.BMesh, profile_rz: list[tuple[float, float]], segments: int = 36) -> None:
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

    # Bottom cap
    if profile_rz[0][0] > 1e-5:
        c = bm.verts.new((0.0, 0.0, profile_rz[0][1]))
        for i in range(segments):
            ni = (i + 1) % segments
            f = bm.faces.new((c, rings[0][ni], rings[0][i]))
            f.smooth = True
    # Top cap
    if profile_rz[-1][0] > 1e-5:
        c = bm.verts.new((0.0, 0.0, profile_rz[-1][1]))
        for i in range(segments):
            ni = (i + 1) % segments
            f = bm.faces.new((c, rings[-1][i], rings[-1][ni]))
            f.smooth = True


def build_balloon_body(col: bpy.types.Collection, mat_body: bpy.types.Material) -> bpy.types.Object:
    """Classic plump teardrop/pear-shaped balloon bulb + realistic tied rubber neck knot."""
    bm = bmesh.new()
    # Tied neck nozzle + collar + smooth pear-shaped balloon profile (meters)
    profile = [
        (0.0110, -0.158),
        (0.0135, -0.154),
        (0.0085, -0.146),
        (0.0055, -0.139),  # tight knot pinch
        (0.0140, -0.130),
        (0.0340, -0.112),
        (0.0580, -0.088),
        (0.0810, -0.056),
        (0.0990, -0.020),
        (0.1100,  0.020),  # fullest equator slightly above center
        (0.1120,  0.055),
        (0.1040,  0.090),
        (0.0860,  0.118),
        (0.0580,  0.136),
        (0.0260,  0.145),
        (0.0020,  0.148),
    ]
    lathe_profile(bm, profile, segments=36)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    mesh = bpy.data.meshes.new("Balloon_Body_Mesh")
    bm.to_mesh(mesh)
    bm.free()
    obj = bpy.data.objects.new("Balloon_Body", mesh)
    obj.data.materials.append(mat_body)
    col.objects.link(obj)
    return obj


def build_curling_string(col: bpy.types.Collection, mat_string: bpy.types.Material) -> bpy.types.Object:
    """Delicate curling golden ribbon string hanging gracefully beneath the balloon knot."""
    bm = bmesh.new()
    steps = 34
    sides = 6
    radius = 0.0017
    pts = []
    for k in range(steps + 1):
        t = k / float(steps)
        z = -0.144 - t * 0.34
        amp = 0.012 * (t ** 1.35)
        x = amp * math.sin(t * 10.5)
        y = amp * math.cos(t * 8.2)
        pts.append(Vector((x, y, z)))

    rings = []
    for i, p in enumerate(pts):
        if i == 0:
            tg = (pts[1] - pts[0]).normalized()
        elif i == len(pts) - 1:
            tg = (pts[-1] - pts[-2]).normalized()
        else:
            tg = (pts[i + 1] - pts[i - 1]).normalized()
        up_hint = Vector((1.0, 0.0, 0.0)) if abs(tg.x) < 0.8 else Vector((0.0, 1.0, 0.0))
        rx = tg.cross(up_hint).normalized()
        ry = tg.cross(rx).normalized()
        ring = []
        for s in range(sides):
            ang = 2.0 * math.pi * s / sides
            v = p + (rx * math.cos(ang) + ry * math.sin(ang)) * radius
            ring.append(bm.verts.new(v))
        rings.append(ring)

    for k in range(len(rings) - 1):
        r0, r1 = rings[k], rings[k + 1]
        for s in range(sides):
            ns = (s + 1) % sides
            f = bm.faces.new((r0[s], r0[ns], r1[ns], r1[s]))
            f.smooth = True

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    mesh = bpy.data.meshes.new("Balloon_String_Mesh")
    bm.to_mesh(mesh)
    bm.free()
    obj = bpy.data.objects.new("Balloon_String", mesh)
    obj.data.materials.append(mat_string)
    col.objects.link(obj)
    return obj


def main() -> None:
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.unit_settings.system = "METRIC"
    scene.unit_settings.scale_length = 1.0
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.samples = 24
    scene.view_settings.view_transform = "AgX"

    world = bpy.data.worlds.new("Studio_World")
    scene.world = world
    bg = world.node_tree.nodes.get("Background")
    bg.inputs[0].default_value = (0.04, 0.055, 0.085, 1.0)
    bg.inputs[1].default_value = 0.7

    col_balloon = bpy.data.collections.new("Christmas_Balloon")
    col_studio = bpy.data.collections.new("Studio")
    scene.collection.children.link(col_balloon)
    scene.collection.children.link(col_studio)

    mat_body = make_pbr_mat("Mat_Balloon_Body", (0.86, 0.14, 0.18, 1.0), metallic=0.22, roughness=0.14)
    mat_string = make_pbr_mat("Mat_Balloon_Gold_String", (0.94, 0.78, 0.36, 1.0), metallic=0.92, roughness=0.24)

    body = build_balloon_body(col_balloon, mat_body)
    string = build_curling_string(col_balloon, mat_string)

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    bpy.ops.object.select_all(action="DESELECT")
    body.select_set(True)
    string.select_set(True)
    bpy.context.view_layer.objects.active = body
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
    raw = GLB_OUT.read_bytes()
    jlen, _ = struct.unpack_from("<I4s", raw, 12)
    j = json.loads(raw[20 : 20 + jlen].decode("utf-8"))
    tris = sum(j["accessors"][p["indices"]]["count"] // 3 for m in j["meshes"] for p in m["primitives"])
    print(f"[Export] {GLB_OUT.name}: {tris} tris, {len(raw)/1024:.1f} KB, nodes={[n['name'] for n in j['nodes']]}")

    # Studio preview render
    key_d = bpy.data.lights.new("Key", type="AREA")
    key_d.energy = 32.0
    key_d.size = 0.8
    key_o = bpy.data.objects.new("Key", key_d)
    key_o.location = (0.55, -0.75, 0.45)
    key_o.rotation_euler = (Vector((0, 0, 0)) - key_o.location).to_track_quat("-Z", "Y").to_euler()
    col_studio.objects.link(key_o)

    cam_d = bpy.data.cameras.new("Cam")
    cam_d.lens = 50.0
    cam_o = bpy.data.objects.new("Cam", cam_d)
    cam_o.location = (0.0, -0.85, -0.05)
    cam_o.rotation_euler = (Vector((0, 0, -0.08)) - cam_o.location).to_track_quat("-Z", "Y").to_euler()
    col_studio.objects.link(cam_o)
    scene.camera = cam_o
    scene.render.resolution_x = 640
    scene.render.resolution_y = 840
    scene.render.filepath = str(PREVIEW_OUT)
    bpy.ops.render.render(write_still=True)

    BLEND_OUT.parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.wm.save_as_mainfile(filepath=str(BLEND_OUT))
    print(f"[Save] {BLEND_OUT}")


if __name__ == "__main__":
    main()
