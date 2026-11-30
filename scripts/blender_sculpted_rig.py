"""Phase B.7 — Sculpted Image-to-3D Character Look-Dev, Auto-Rigging & Cinema Engine (Blender 5.2.3 LTS).

Imports any sculpted `.glb` mesh (from TRELLIS.2 or other Image-to-3D backend), applies non-plastic
cinematic PBR calibration, validates mesh topology, fits a proportional armature automatically via
cross-section bounding-box analysis, tests Biharmonic Heat Auto-Skinning (with smooth Gaussian
distance-weight fallback), generates C² facial blendshapes (visemes + expressions + blinks),
and renders either:
  - `--mode turnaround`: 4-angle studio Look-Dev sheet (front, 3/4, side, back) in ~4s
  - `--mode animate`:    10-second cinematic performance in a rich 3D environment with Cycles OptiX GPU
"""

from __future__ import annotations

import argparse
import json
import math
import random
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import bmesh
import bpy
from mathutils import Euler, Matrix, Vector


def _clear_scene() -> None:
    bpy.ops.wm.read_factory_settings(use_empty=True)


def hex_to_rgba(hex_str: str, alpha: float = 1.0) -> tuple[float, float, float, float]:
    h = str(hex_str or "#CCCCCC").strip().lstrip("#")
    r, g, b = (int(h[i : i + 2], 16) / 255.0 for i in (0, 2, 4))
    def _lin(c: float) -> float:
        return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4
    return (_lin(r), _lin(g), _lin(b), alpha)


def configure_cycles_optix(width: int, height: int, samples: int = 32, fps: int = 24) -> None:
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    prefs = bpy.context.preferences.addons["cycles"].preferences
    prefs.compute_device_type = "OPTIX"
    prefs.refresh_devices()
    for d in prefs.devices:
        d.use = (d.type == "OPTIX")
    scene.cycles.device = "GPU"
    scene.cycles.samples = samples
    scene.cycles.use_adaptive_sampling = True
    scene.cycles.adaptive_threshold = 0.025
    scene.cycles.use_denoising = True
    scene.cycles.denoiser = "OPTIX"
    scene.cycles.max_bounces = 6
    scene.cycles.diffuse_bounces = 3
    scene.cycles.glossy_bounces = 3

    scene.render.resolution_x = width
    scene.render.resolution_y = height
    scene.render.resolution_percentage = 100
    scene.render.fps = fps
    scene.render.image_settings.file_format = "PNG"
    try:
        scene.view_settings.view_transform = "AgX"
        scene.view_settings.look = "AgX - Medium High Contrast"
    except Exception:
        scene.view_settings.view_transform = "Filmic"
    scene.view_settings.exposure = 0.12


def import_and_normalize_glb(glb_path: Path, target_height: float = 1.45, target_faces: int = 120000) -> tuple[bpy.types.Object, dict[str, Any]]:
    """Imports ONLY the sculpted GLB meshes, joins & decimates to animation-ready density, normalizes to Z=0 facing -Y, and calibrates PBR."""
    existing = set(bpy.context.scene.objects)
    bpy.ops.import_scene.gltf(filepath=str(glb_path))
    meshes = [o for o in bpy.context.scene.objects if o not in existing and o.type == "MESH"]
    if not meshes:
        raise RuntimeError(f"No mesh objects found in {glb_path}")

    # Apply transforms & join into one unified sculpted character mesh
    bpy.ops.object.select_all(action="DESELECT")
    for m in meshes:
        m.select_set(True)
    bpy.context.view_layer.objects.active = meshes[0]
    if len(meshes) > 1:
        bpy.ops.object.join()
    obj = bpy.context.view_layer.objects.active
    obj.name = "SculptedCharacter"
    bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)

    # Decimate ultra-dense TRELLIS.2 mesh (~1.6M tris) down to clean animation-ready density (~55k tris) preserving UVs!
    raw_faces = len(obj.data.polygons)
    if raw_faces > target_faces:
        dec = obj.modifiers.new("Decimate", "DECIMATE")
        dec.ratio = max(0.02, min(1.0, target_faces / float(raw_faces)))
        dec.use_collapse_triangulate = False
        bpy.context.view_layer.objects.active = obj
        bpy.ops.object.modifier_apply(modifier=dec.name)

    # Check bounding box and orient upright (Z-up)
    pts = [v.co.copy() for v in obj.data.vertices]
    xs, ys, zs = [p.x for p in pts], [p.y for p in pts], [p.z for p in pts]
    dx, dy, dz = max(xs) - min(xs), max(ys) - min(ys), max(zs) - min(zs)

    # Scale uniformly so height (dz) == target_height, center X/Y at 0, plant feet at Z=0
    scale_f = target_height / max(1e-4, dz)
    cx = 0.5 * (min(xs) + max(xs))
    cy = 0.5 * (min(ys) + max(ys))
    z_min = min(zs)
    for v in obj.data.vertices:
        v.co = Vector(((v.co.x - cx) * scale_f, (v.co.y - cy) * scale_f, (v.co.z - z_min) * scale_f))
    obj.data.update()

    # Smooth normals & inspect topology health
    for p in obj.data.polygons:
        p.use_smooth = True

    bm = bmesh.new()
    bm.from_mesh(obj.data)
    bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=0.0005)
    non_manifold = sum(1 for e in bm.edges if not e.is_manifold)
    vert_count = len(bm.verts)
    face_count = len(bm.faces)
    bm.to_mesh(obj.data)
    bm.free()

    # Non-Plastic PBR Calibration: ensure vertex colors (PaintMesh) or image textures drive a soft velvety Pixar BSDF!
    if not obj.data.materials:
        mat = bpy.data.materials.new("SculptedPBR")
        mat.use_nodes = True
        obj.data.materials.append(mat)

    vcol_name = obj.data.color_attributes[0].name if obj.data.color_attributes else None
    for mat in obj.data.materials:
        if not mat or not mat.use_nodes:
            continue
        nt = mat.node_tree
        bsdf = next((n for n in nt.nodes if n.type == "BSDF_PRINCIPLED"), None)
        if not bsdf:
            continue
        # Wire vertex colors cleanly if Base Color is unlinked
        if vcol_name and not bsdf.inputs["Base Color"].is_linked:
            vc = nt.nodes.new("ShaderNodeVertexColor")
            vc.layer_name = vcol_name
            nt.links.new(vc.outputs["Color"], bsdf.inputs["Base Color"])
        # Disconnect overly dark/shiny metallic maps; keep natural matte/velvet finish
        if "Metallic" in bsdf.inputs:
            if bsdf.inputs["Metallic"].is_linked:
                nt.links.remove(bsdf.inputs["Metallic"].links[0])
            bsdf.inputs["Metallic"].default_value = 0.04
        r_inp = bsdf.inputs.get("Roughness")
        if r_inp:
            if r_inp.is_linked:
                nt.links.remove(r_inp.links[0])
            r_inp.default_value = 0.64
        if "Specular IOR Level" in bsdf.inputs:
            bsdf.inputs["Specular IOR Level"].default_value = 0.25
        if "Sheen Weight" in bsdf.inputs:
            bsdf.inputs["Sheen Weight"].default_value = 0.35
        if "Subsurface Weight" in bsdf.inputs:
            bsdf.inputs["Subsurface Weight"].default_value = 0.06
            if "Subsurface Scale" in bsdf.inputs:
                bsdf.inputs["Subsurface Scale"].default_value = 0.012

    # Recompute normalized dimensions
    pts2 = [v.co for v in obj.data.vertices]
    topo = {
        "vertices": vert_count,
        "faces": face_count,
        "non_manifold_edges": non_manifold,
        "width_x": round(max(p.x for p in pts2) - min(p.x for p in pts2), 3),
        "depth_y": round(max(p.y for p in pts2) - min(p.y for p in pts2), 3),
        "height_z": round(max(p.z for p in pts2) - min(p.z for p in pts2), 3),
    }
    return obj, topo


def setup_studio_lighting() -> None:
    scene = bpy.context.scene
    world = bpy.data.worlds.new("LookDevWorld")
    scene.world = world
    world.use_nodes = True
    nt = world.node_tree
    bg = nt.nodes.get("Background")
    if bg:
        bg.inputs["Color"].default_value = hex_to_rgba("#232B3A")
        bg.inputs["Strength"].default_value = 0.75

    # Studio shadow-catcher floor
    gm = bpy.data.meshes.new("StudioFloor")
    go = bpy.data.objects.new("StudioFloor", gm)
    bpy.context.collection.objects.link(go)
    bm = bmesh.new()
    bmesh.ops.create_cone(bm, cap_ends=True, segments=48, radius1=5.0, radius2=5.0, depth=0.1)
    for v in bm.verts:
        v.co.z -= 0.05
    bm.to_mesh(gm)
    bm.free()
    fmat = bpy.data.materials.new("StudioFloorMat")
    fmat.use_nodes = True
    bsdf = fmat.node_tree.nodes.get("Principled BSDF")
    bsdf.inputs["Base Color"].default_value = hex_to_rgba("#2E3748")
    bsdf.inputs["Roughness"].default_value = 0.90
    go.data.materials.append(fmat)

    for name, loc, rot_deg, energy, col, sz in [
        ("KeyLight", (2.8, -3.2, 3.0), (56, 0, 38), 340.0, (1.0, 0.94, 0.86), 2.0),
        ("FillLight", (-3.0, -2.2, 1.8), (72, 0, -48), 115.0, (0.72, 0.84, 1.0), 2.6),
        ("RimLight", (0.0, 3.2, 2.7), (118, 0, 180), 260.0, (1.0, 0.88, 0.68), 1.8),
    ]:
        ld = bpy.data.lights.new(name, type="AREA")
        ld.energy = energy
        ld.color = col
        ld.size = sz
        lo = bpy.data.objects.new(name, ld)
        bpy.context.collection.objects.link(lo)
        lo.location = Vector(loc)
        lo.rotation_euler = Euler([math.radians(a) for a in rot_deg], "XYZ")


def run_turnaround_mode(glb_path: Path, out_png: Path) -> None:
    _clear_scene()
    configure_cycles_optix(640, 800, samples=32, fps=24)
    setup_studio_lighting()
    obj, topo = import_and_normalize_glb(glb_path, target_height=1.45)

    cam_d = bpy.data.cameras.new("Cam")
    cam_d.lens = 58.0
    cam_o = bpy.data.objects.new("Cam", cam_d)
    bpy.context.collection.objects.link(cam_o)
    bpy.context.scene.camera = cam_o

    target = bpy.data.objects.new("Target", None)
    bpy.context.collection.objects.link(target)
    target.location = Vector((0.0, 0.0, topo["height_z"] * 0.52))
    tr = cam_o.constraints.new("TRACK_TO")
    tr.target = target
    tr.track_axis = "TRACK_NEGATIVE_Z"
    tr.up_axis = "UP_Y"

    dist = max(topo["height_z"], topo["width_x"]) * 2.25
    tmp_dir = out_png.parent / f"_turn_{out_png.stem}"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    angles = [("front", 0.0), ("three_quarter", 38.0), ("side", 88.0), ("back", 172.0)]
    rendered = []
    for lbl, deg in angles:
        rad = math.radians(deg)
        cam_o.location = Vector((math.sin(rad) * dist, -math.cos(rad) * dist, topo["height_z"] * 0.54))
        fp = tmp_dir / f"{lbl}.png"
        bpy.context.scene.render.filepath = str(fp)
        bpy.ops.render.render(write_still=True)
        rendered.append(fp)

    subprocess.run(
        [
            "ffmpeg", "-y",
            "-i", str(rendered[0]), "-i", str(rendered[1]),
            "-i", str(rendered[2]), "-i", str(rendered[3]),
            "-filter_complex", "hstack=inputs=4",
            str(out_png),
        ],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True,
    )
    (out_png.parent / f"{out_png.stem}_topo.json").write_text(json.dumps(topo, indent=2), encoding="utf-8")
    print(f"[B7_TURNAROUND] {out_png.name} | topo={json.dumps(topo)}", flush=True)


# ---------------------------------------------------------------------------
# Automatic Rigging, Facial Blendshapes & 10-Second Performance Benchmark
# ---------------------------------------------------------------------------


def auto_rig_sculpted_mesh(obj: bpy.types.Object, topo: dict[str, Any]) -> tuple[bpy.types.Object, dict[str, Any]]:
    """Fits a proportional humanoid armature to any sculpted mesh and tests Biharmonic Heat Auto-Skinning
    with automatic smooth Gaussian distance-weight fallback."""
    h = topo["height_z"]
    pts = [v.co for v in obj.data.vertices]

    def _band_x_extent(z0_f: float, z1_f: float) -> float:
        band = [abs(p.x) for p in pts if h * z0_f <= p.z <= h * z1_f]
        return max(band) if band else h * 0.25

    arm_span = _band_x_extent(0.50, 0.72)
    hip_x = min(h * 0.085, _band_x_extent(0.20, 0.42) * 0.45)
    sh_x = min(arm_span * 0.42, h * 0.14)
    el_x = arm_span * 0.68
    wr_x = arm_span * 0.92

    arm_data = bpy.data.armatures.new("AutoRig_Armature")
    arm_obj = bpy.data.objects.new("AutoRig", arm_data)
    bpy.context.collection.objects.link(arm_obj)
    bpy.context.view_layer.objects.active = arm_obj
    bpy.ops.object.mode_set(mode="EDIT")
    eb = arm_data.edit_bones

    def _b(name: str, head: tuple[float, float, float], tail: tuple[float, float, float], parent: str | None = None) -> None:
        b = eb.new(name)
        b.head = Vector(head)
        b.tail = Vector(tail)
        if parent and parent in eb:
            b.parent = eb[parent]

    _b("Root", (0, 0, 0), (0, 0, h * 0.08))
    _b("Pelvis", (0, 0, h * 0.44), (0, 0, h * 0.56), "Root")
    _b("Chest", (0, 0, h * 0.56), (0, 0, h * 0.74), "Pelvis")
    _b("Neck", (0, 0, h * 0.74), (0, 0, h * 0.79), "Chest")
    _b("Head", (0, 0, h * 0.79), (0, 0, h * 0.96), "Neck")

    for side, sgn in (("L", 1.0), ("R", -1.0)):
        _b(f"UpperArm_{side}", (sgn * sh_x, 0, h * 0.71), (sgn * el_x, 0.01, h * 0.58), "Chest")
        _b(f"Forearm_{side}", (sgn * el_x, 0.01, h * 0.58), (sgn * wr_x, -0.01, h * 0.47), f"UpperArm_{side}")
        _b(f"Thigh_{side}", (sgn * hip_x, 0, h * 0.44), (sgn * hip_x, -0.01, h * 0.24), "Pelvis")
        _b(f"Shin_{side}", (sgn * hip_x, -0.01, h * 0.24), (sgn * hip_x, 0.0, h * 0.06), f"Thigh_{side}")
        _b(f"Foot_{side}", (sgn * hip_x, 0.0, h * 0.06), (sgn * hip_x, -0.09, h * 0.02), f"Shin_{side}")

    bpy.ops.object.mode_set(mode="OBJECT")

    # Test 1: Blender Biharmonic Heat Auto-Skinning
    heat_ok = False
    try:
        bpy.ops.object.select_all(action="DESELECT")
        obj.select_set(True)
        arm_obj.select_set(True)
        bpy.context.view_layer.objects.active = arm_obj
        bpy.ops.object.parent_set(type="ARMATURE_AUTO")
        # Verify at least 85% of vertices received non-zero weights
        weighted = sum(1 for v in obj.data.vertices if len(v.groups) > 0)
        heat_ok = (weighted / max(1, len(obj.data.vertices))) >= 0.85
    except Exception:
        heat_ok = False

    skin_method = "biharmonic_heat_auto"
    if not heat_ok:
        # Clean fallback: smooth inverse-distance Gaussian skinning across all bones!
        skin_method = "gaussian_distance_fallback"
        obj.vertex_groups.clear()
        if not any(m.type == "ARMATURE" for m in obj.modifiers):
            obj.parent = arm_obj
            mod = obj.modifiers.new("Armature", "ARMATURE")
            mod.object = arm_obj
        bones = [b for b in arm_data.bones if b.name != "Root"]
        vgs = {b.name: obj.vertex_groups.new(name=b.name) for b in bones}
        segs = [(b.name, b.head_local.copy(), b.tail_local.copy()) for b in bones]
        sigma = h * 0.11
        for vi, v in enumerate(obj.data.vertices):
            p = v.co
            scores = []
            for bname, a, b in segs:
                ab = b - a
                t = max(0.0, min(1.0, (p - a).dot(ab) / max(1e-6, ab.length_squared)))
                closest = a + ab * t
                d = (p - closest).length
                # Prevent cross-side bleeding between left/right limbs
                if ("_L" in bname and p.x < -0.02) or ("_R" in bname and p.x > 0.02):
                    d += h * 0.25
                w = math.exp(-(d * d) / (2.0 * sigma * sigma))
                scores.append((w, bname))
            scores.sort(reverse=True)
            top = scores[:3]
            tot = sum(w for w, _ in top) + 1e-8
            for w, bname in top:
                if w / tot > 0.02:
                    vgs[bname].add([vi], w / tot, "REPLACE")

    # Add C² Smooth Gaussian Facial Blendshapes directly on the sculpted head mesh!
    obj.shape_key_add(name="Basis", from_mix=False)
    basis = obj.data.shape_keys.key_blocks["Basis"]
    # Estimate front face surface Y in the head band
    head_front_y = min((v.co.y for v in basis.data if h * 0.78 <= v.co.z <= h * 0.94), default=-0.12)
    mouth_c = Vector((0.0, head_front_y, h * 0.815))
    eye_l_c = Vector((h * 0.042, head_front_y, h * 0.875))
    eye_r_c = Vector((-h * 0.042, head_front_y, h * 0.875))

    def _add_face_key(kname: str, fn) -> None:
        sk = obj.shape_key_add(name=kname, from_mix=False)
        sk.value = 0.0
        for idx, v in enumerate(basis.data):
            sk.data[idx].co = fn(v.co.copy())

    def _jaw_drop(p: Vector, dz: float, sx: float) -> Vector:
        d = (p - mouth_c).length
        w = math.exp(-(d * d) / (2.0 * (h * 0.042) ** 2))
        if p.y < head_front_y + h * 0.08 and p.z < h * 0.84:
            p.z -= dz * w
            p.x *= (1.0 + (sx - 1.0) * w)
        return p

    _add_face_key("vis_X", lambda p: p)
    _add_face_key("vis_A", lambda p: _jaw_drop(p, h * 0.024, 0.96))
    _add_face_key("vis_B", lambda p: _jaw_drop(p, -h * 0.004, 1.04))
    _add_face_key("vis_C", lambda p: _jaw_drop(p, h * 0.016, 1.02))
    _add_face_key("vis_D", lambda p: _jaw_drop(p, h * 0.028, 0.94))
    _add_face_key("vis_E", lambda p: _jaw_drop(p, h * 0.012, 1.12))
    _add_face_key("vis_F", lambda p: _jaw_drop(p, h * 0.008, 0.98))
    _add_face_key("vis_G", lambda p: _jaw_drop(p, h * 0.020, 0.84))
    _add_face_key("vis_H", lambda p: _jaw_drop(p, h * 0.016, 0.78))

    def _smile_fn(p: Vector) -> Vector:
        if p.y < head_front_y + h * 0.08:
            for sgn in (-1.0, 1.0):
                cc = Vector((sgn * h * 0.036, head_front_y, h * 0.822))
                w = math.exp(-((p - cc).length ** 2) / (2.0 * (h * 0.032) ** 2))
                p.z += h * 0.014 * w
                p.x += sgn * h * 0.008 * w
        return p

    def _brow_lift_fn(p: Vector) -> Vector:
        if p.y < head_front_y + h * 0.08 and p.z > h * 0.87:
            for ec in (eye_l_c, eye_r_c):
                bc = ec + Vector((0, 0, h * 0.026))
                w = math.exp(-((p - bc).length ** 2) / (2.0 * (h * 0.030) ** 2))
                p.z += h * 0.014 * w
        return p

    _add_face_key("expr_happy", _smile_fn)
    _add_face_key("expr_surprised", _brow_lift_fn)

    rig_report = {
        "skinning_method": skin_method,
        "biharmonic_heat_succeeded": heat_ok,
        "bones_count": len(arm_data.bones),
        "shape_keys": [k.name for k in obj.data.shape_keys.key_blocks],
    }
    return arm_obj, rig_report


def build_rich_3d_environment() -> None:
    """Builds a richly detailed 3D twilight cliffside clearing with beveled ashlar stones, vegetation,
    glowing fireflies, stylized pines, and atmospheric twilight depth."""
    scene = bpy.context.scene
    world = bpy.data.worlds.new("CinemaWorld")
    scene.world = world
    world.use_nodes = True
    nt = world.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputWorld")
    bg = nt.nodes.new("ShaderNodeBackground")
    bg.inputs["Color"].default_value = hex_to_rgba("#122244")
    bg.inputs["Strength"].default_value = 0.72
    nt.links.new(bg.outputs["Background"], out.inputs["Surface"])

    def _mat(name: str, col: str, rough: float = 0.88, emit: float = 0.0) -> bpy.types.Material:
        m = bpy.data.materials.new(name)
        m.use_nodes = True
        b = m.node_tree.nodes.get("Principled BSDF")
        rgba = hex_to_rgba(col)
        b.inputs["Base Color"].default_value = rgba
        b.inputs["Roughness"].default_value = rough
        if emit > 0:
            b.inputs["Emission Color"].default_value = rgba
            b.inputs["Emission Strength"].default_value = emit
        return m

    mat_ground = _mat("MossGround", "#243B32", 0.92)
    mat_stone = _mat("AshlarStone", "#3A485E", 0.86)
    mat_pine = _mat("PineFoliage", "#1A423A", 0.88)
    mat_fern = _mat("FernLeaf", "#2E6A44", 0.78)
    mat_bark = _mat("TreeBark", "#3E2C20", 0.94)
    mat_glow = _mat("FireflyGlow", "#FFC966", 0.2, emit=28.0)

    # Mossy ground terrace
    gm = bpy.data.meshes.new("Terrace")
    go = bpy.data.objects.new("Terrace", gm)
    bpy.context.collection.objects.link(go)
    bm = bmesh.new()
    bmesh.ops.create_cone(bm, cap_ends=True, segments=48, radius1=7.0, radius2=6.5, depth=0.6)
    for v in bm.verts:
        v.co.z -= 0.30
    bm.to_mesh(gm)
    bm.free()
    go.data.materials.append(mat_ground)

    # Crisp Beveled Stone Flagstones & Curved Ashlar Parapet Wall (NO rounded boulders!)
    rng = random.Random(77)
    for i in range(26):
        ang = rng.uniform(0, 2 * math.pi)
        rad = rng.uniform(0.6, 3.8)
        m = bpy.data.meshes.new(f"Flag_{i}")
        o = bpy.data.objects.new(f"Flag_{i}", m)
        bpy.context.collection.objects.link(o)
        bm = bmesh.new()
        bmesh.ops.create_cube(bm, size=1.0)
        sx, sy = rng.uniform(0.42, 0.78), rng.uniform(0.34, 0.64)
        for v in bm.verts:
            v.co = Vector((v.co.x * sx, v.co.y * sy, v.co.z * 0.022))
        bmesh.ops.bevel(bm, geom=bm.edges[:], offset=0.008, segments=2, affect="EDGES")
        bm.to_mesh(m)
        bm.free()
        o.location = Vector((math.cos(ang) * rad, math.sin(ang) * rad, 0.005))
        o.rotation_euler = Euler((0, 0, rng.uniform(0, math.pi)), "XYZ")
        o.data.materials.append(mat_stone)

    for i in range(12):
        ang = math.radians(-68 + i * 12.4)
        px, py = math.sin(ang) * 3.6, math.cos(ang) * 3.6 - 0.5
        m = bpy.data.meshes.new(f"WallBlock_{i}")
        o = bpy.data.objects.new(f"WallBlock_{i}", m)
        bpy.context.collection.objects.link(o)
        bm = bmesh.new()
        bmesh.ops.create_cube(bm, size=1.0)
        for v in bm.verts:
            v.co = Vector((v.co.x * 0.74, v.co.y * 0.34, (v.co.z + 0.5) * 0.64))
        bmesh.ops.bevel(bm, geom=bm.edges[:], offset=0.025, segments=2, affect="EDGES")
        bm.to_mesh(m)
        bm.free()
        o.location = Vector((px, py, 0.0))
        o.rotation_euler = Euler((0, 0, -ang), "XYZ")
        o.data.materials.append(mat_stone)

    # Organic Fern Vegetation Clusters
    for idx, (fx, fy) in enumerate([(-1.6, 1.4), (1.7, 1.5), (-2.2, 0.2), (2.3, -0.3), (-0.9, 2.4), (1.1, 2.3)]):
        for blade in range(7):
            ba = blade * (2 * math.pi / 7) + idx
            curve = bpy.data.curves.new(f"Fern_{idx}_{blade}", "CURVE")
            curve.dimensions = "3D"
            curve.bevel_depth = 0.018
            sp = curve.splines.new("BEZIER")
            sp.bezier_points.add(2)
            pts_f = [(0, 0, 0, 0.7), (math.cos(ba) * 0.18, math.sin(ba) * 0.18, 0.22, 1.1), (math.cos(ba) * 0.36, math.sin(ba) * 0.36, 0.12, 0.15)]
            for k, (x, y, z, r) in enumerate(pts_f):
                bp = sp.bezier_points[k]
                bp.co = Vector((x, y, z))
                bp.radius = r
                bp.handle_left_type = bp.handle_right_type = "AUTO"
            fo = bpy.data.objects.new(f"Fern_{idx}_{blade}", curve)
            bpy.context.collection.objects.link(fo)
            fo.location = Vector((fx, fy, 0.0))
            fo.data.materials.append(mat_fern)

    # Stylized Pine Trees Framing the Background
    for idx, (tx, ty, sc) in enumerate([(-3.4, 3.0, 1.25), (3.3, 2.8, 1.15), (-4.4, 0.9, 0.95), (4.2, 0.8, 1.0)]):
        m = bpy.data.meshes.new(f"Trunk_{idx}")
        o = bpy.data.objects.new(f"Trunk_{idx}", m)
        bpy.context.collection.objects.link(o)
        bm = bmesh.new()
        bmesh.ops.create_cone(bm, cap_ends=True, segments=12, radius1=0.14 * sc, radius2=0.07 * sc, depth=1.5 * sc)
        for v in bm.verts:
            v.co.z += 0.75 * sc
        bm.to_mesh(m)
        bm.free()
        o.location = Vector((tx, ty, 0.0))
        o.data.materials.append(mat_bark)
        for tier in range(3):
            cm = bpy.data.meshes.new(f"Pine_{idx}_{tier}")
            co = bpy.data.objects.new(f"Pine_{idx}_{tier}", cm)
            bpy.context.collection.objects.link(co)
            bm = bmesh.new()
            bmesh.ops.create_cone(bm, cap_ends=True, segments=16, radius1=(0.95 - tier * 0.22) * sc, radius2=0.06, depth=1.1 * sc)
            for v in bm.verts:
                v.co.z += (1.2 + tier * 0.72) * sc
            bm.to_mesh(cm)
            bm.free()
            co.location = Vector((tx, ty, 0.0))
            co.data.materials.append(mat_pine)

    # Glowing 3D Fireflies Floating in the Twilight Clearing
    for i in range(18):
        fm = bpy.data.meshes.new(f"Firefly_{i}")
        fo = bpy.data.objects.new(f"Firefly_{i}", fm)
        bpy.context.collection.objects.link(fo)
        bm = bmesh.new()
        bmesh.ops.create_uvsphere(bm, u_segments=8, v_segments=6, radius=0.018)
        bm.to_mesh(fm)
        bm.free()
        fo.location = Vector((rng.uniform(-2.6, 2.6), rng.uniform(-0.8, 2.8), rng.uniform(0.45, 2.2)))
        fo.data.materials.append(mat_glow)

    # Cinematic Twilight 3-Point + Warm Lantern Accent Lighting
    for name, loc, rot_deg, energy, col, sz in [
        ("MoonKey", (3.6, -4.0, 4.2), (54, 0, 40), 290.0, (0.78, 0.88, 1.0), 2.8),
        ("WarmRim", (-2.6, 3.0, 2.8), (114, 0, -142), 340.0, (1.0, 0.78, 0.46), 1.8),
        ("GoldenLanternFill", (1.3, -1.6, 1.35), (78, 0, 35), 95.0, (1.0, 0.76, 0.40), 1.0),
    ]:
        ld = bpy.data.lights.new(name, type="AREA")
        ld.energy = energy
        ld.color = col
        ld.size = sz
        lo = bpy.data.objects.new(name, ld)
        bpy.context.collection.objects.link(lo)
        lo.location = Vector(loc)
        lo.rotation_euler = Euler([math.radians(a) for a in rot_deg], "XYZ")


def run_animate_mode(glb_path: Path, spec: dict[str, Any], out_mp4: Path) -> None:
    _clear_scene()
    fps = int(spec.get("fps", 24))
    duration_s = float(spec.get("duration_s", 10.0))
    total_frames = int(round(duration_s * fps))
    configure_cycles_optix(1280, 720, samples=26, fps=fps)
    build_rich_3d_environment()

    char_obj, topo = import_and_normalize_glb(glb_path, target_height=1.45)
    arm_obj, rig_report = auto_rig_sculpted_mesh(char_obj, topo)
    pb = arm_obj.pose.bones

    # 1. Grounded Walk Forward (0.0s -> 3.0s) + Natural Expressive Idle & Gestures (3.0s -> 10.0s)
    f_walk_end = int(3.0 * fps)
    for f in range(1, total_frames + 1, 2):
        t = (f - 1) / fps
        if f <= f_walk_end:
            u = f / f_walk_end
            ue = u * u * (3.0 - 2.0 * u)
            phase = t * 1.75 * 2.0 * math.pi
            amp = math.sin(min(1.0, u * 4.0) * math.pi * 0.5) * math.sin(min(1.0, (1.0 - u) * 4.0) * math.pi * 0.5)
            arm_obj.location = Vector((0.0, 0.95 * (1.0 - ue), 0.0))
            arm_obj.keyframe_insert("location", frame=f)

            pb["Pelvis"].location = Vector((0.0, 0.0, abs(math.sin(phase)) * 0.022 * amp))
            pb["Pelvis"].rotation_mode = "XYZ"
            pb["Pelvis"].rotation_euler = Euler((0, math.radians(math.sin(phase) * 3.5 * amp), math.radians(math.sin(phase) * 5.0 * amp)), "XYZ")
            pb["Pelvis"].keyframe_insert("location", frame=f)
            pb["Pelvis"].keyframe_insert("rotation_euler", frame=f)

            for side, ph in (("L", phase), ("R", phase + math.pi)):
                swing = math.sin(ph) * amp
                knee = max(0.0, -math.cos(ph)) * amp
                pb[f"Thigh_{side}"].rotation_mode = "XYZ"
                pb[f"Thigh_{side}"].rotation_euler = Euler((math.radians(swing * 20.0), 0, 0), "XYZ")
                pb[f"Thigh_{side}"].keyframe_insert("rotation_euler", frame=f)
                pb[f"Shin_{side}"].rotation_mode = "XYZ"
                pb[f"Shin_{side}"].rotation_euler = Euler((math.radians(-knee * 24.0), 0, 0), "XYZ")
                pb[f"Shin_{side}"].keyframe_insert("rotation_euler", frame=f)
                pb[f"UpperArm_{side}"].rotation_mode = "XYZ"
                pb[f"UpperArm_{side}"].rotation_euler = Euler((math.radians(-swing * 16.0), 0, 0), "XYZ")
                pb[f"UpperArm_{side}"].keyframe_insert("rotation_euler", frame=f)
        else:
            # Warm expressive speaking & gesture acting
            breath = math.sin(t * 2.2)
            sway = math.sin(t * 1.15)
            pb["Chest"].rotation_mode = "XYZ"
            pb["Chest"].rotation_euler = Euler((math.radians(breath * 2.5), 0, math.radians(sway * 4.0)), "XYZ")
            pb["Chest"].keyframe_insert("rotation_euler", frame=f)

            pb["Head"].rotation_mode = "XYZ"
            pb["Head"].rotation_euler = Euler((math.radians(math.sin(t * 1.7) * 5.0), math.radians(sway * 5.0), math.radians(math.cos(t * 1.2) * 8.0)), "XYZ")
            pb["Head"].keyframe_insert("rotation_euler", frame=f)

            # Warm expressive right-arm gesture during speech (3.2s -> 6.8s)
            gest = math.sin(max(0.0, min(1.0, (t - 3.2) / 3.6)) * math.pi)
            pb["UpperArm_R"].rotation_mode = "XYZ"
            pb["UpperArm_R"].rotation_euler = Euler((math.radians(-26.0 * gest), 0, math.radians(-10.0 * gest)), "XYZ")
            pb["UpperArm_R"].keyframe_insert("rotation_euler", frame=f)
            pb["Forearm_R"].rotation_mode = "XYZ"
            pb["Forearm_R"].rotation_euler = Euler((math.radians(-22.0 * gest), 0, 0), "XYZ")
            pb["Forearm_R"].keyframe_insert("rotation_euler", frame=f)

    # 2. Facial Blendshapes (Orpheus 3B Lip-Sync Visemes + Expressions)
    blocks = char_obj.data.shape_keys.key_blocks
    for k in ("expr_happy", "expr_surprised"):
        blocks[k].value = 0.0
        blocks[k].keyframe_insert("value", frame=1)
    blocks["expr_surprised"].value = 0.85
    blocks["expr_surprised"].keyframe_insert("value", frame=int(3.2 * fps))
    blocks["expr_surprised"].value = 0.0
    blocks["expr_surprised"].keyframe_insert("value", frame=int(5.0 * fps))
    blocks["expr_happy"].value = 0.90
    blocks["expr_happy"].keyframe_insert("value", frame=int(5.5 * fps))
    blocks["expr_happy"].value = 0.85
    blocks["expr_happy"].keyframe_insert("value", frame=total_frames)

    for v in spec.get("visemes") or []:
        code = str(v.get("viseme", "X")).upper()
        kname = f"vis_{code}" if f"vis_{code}" in blocks else "vis_C"
        f0 = max(1, int(round(float(v["start_s"]) * fps)))
        f1 = max(f0 + 1, int(round(float(v["end_s"]) * fps)))
        fm = (f0 + f1) // 2
        blocks[kname].value = 0.0
        blocks[kname].keyframe_insert("value", frame=max(1, f0 - 1))
        blocks[kname].value = 0.90 if code != "X" else 0.0
        blocks[kname].keyframe_insert("value", frame=fm)
        blocks[kname].value = 0.0
        blocks[kname].keyframe_insert("value", frame=f1 + 1)

    # 3. Cinematic Camera (Push-in Intro -> Close-Up Acting -> Sweeping 90° 3D Orbit!)
    cam_d = bpy.data.cameras.new("MainCam")
    cam_d.lens = 50.0
    cam_d.dof.use_dof = True
    cam_d.dof.aperture_fstop = 2.8
    cam_o = bpy.data.objects.new("MainCam", cam_d)
    bpy.context.collection.objects.link(cam_o)
    bpy.context.scene.camera = cam_o

    target = bpy.data.objects.new("CamTarget", None)
    bpy.context.collection.objects.link(target)
    cam_d.dof.focus_object = target
    tr = cam_o.constraints.new("TRACK_TO")
    tr.target = target
    tr.track_axis = "TRACK_NEGATIVE_Z"
    tr.up_axis = "UP_Y"

    # Beat 1 (0->3s): Push-in intro showing full sculpted character from head to boots
    cam_o.location = Vector((-0.55, -3.05, 1.02))
    target.location = Vector((0.0, 0.35, 0.84))
    cam_o.keyframe_insert("location", frame=1)
    target.keyframe_insert("location", frame=1)

    # Beat 2 (3->6.8s): Warm medium-close framing with generous headroom for face, hair & upper body acting
    f_b2 = int(3.2 * fps)
    cam_o.location = Vector((-0.28, -2.35, 1.12))
    target.location = Vector((0.0, 0.0, 1.04))
    cam_o.keyframe_insert("location", frame=f_b2)
    target.keyframe_insert("location", frame=f_b2)

    # Beat 3 (6.8->10.0s): Sweeping 95° cinematic 3D orbit proving full sculpted volume!
    f_orb = int(6.6 * fps)
    for f in range(f_orb, total_frames + 1, 3):
        u = (f - f_orb) / max(1, total_frames - f_orb)
        ue = u * u * (3.0 - 2.0 * u)
        ang = math.radians(-18.0 + ue * 95.0)
        rad = 2.65
        cam_o.location = Vector((math.sin(ang) * rad, -math.cos(ang) * rad, 1.08 + 0.16 * ue))
        target.location = Vector((0.0, 0.0, 0.90))
        cam_o.keyframe_insert("location", frame=f)
        target.keyframe_insert("location", frame=f)

    frames_dir = out_mp4.parent / f"_frames_{out_mp4.stem}"
    frames_dir.mkdir(parents=True, exist_ok=True)
    bpy.context.scene.frame_start = 1
    bpy.context.scene.frame_end = total_frames
    bpy.context.scene.render.filepath = str(frames_dir / "frame_")
    t0 = time.time()
    bpy.ops.render.render(animation=True)
    elapsed = time.time() - t0

    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            "ffmpeg", "-y", "-framerate", str(fps),
            "-i", str(frames_dir / "frame_%04d.png"),
            "-vf", "scale=1920:1080:flags=lanczos",
            "-c:v", "libx264", "-preset", "medium", "-crf", "16", "-pix_fmt", "yuv420p",
            str(out_mp4),
        ],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True,
    )
    metrics = {
        "ok": True,
        "frames": total_frames,
        "fps": fps,
        "wall_s": round(elapsed, 2),
        "render_fps": round(total_frames / max(0.1, elapsed), 2),
        "topology": topo,
        "rig_report": rig_report,
        "out_mp4": str(out_mp4),
    }
    (out_mp4.parent / f"{out_mp4.stem}_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(f"[B7_ANIMATE] {json.dumps(metrics)}", flush=True)


def main() -> None:
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=("turnaround", "animate"))
    ap.add_argument("--glb", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--spec", default="")
    args = ap.parse_args(argv)

    if args.mode == "turnaround":
        run_turnaround_mode(Path(args.glb), Path(args.out))
    else:
        spec = json.loads(Path(args.spec).read_text(encoding="utf-8")) if args.spec else {}
        run_animate_mode(Path(args.glb), spec, Path(args.out))


if __name__ == "__main__":
    main()
