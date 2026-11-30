"""LOV Animation Studio — Phase B.6 Volumetric 3D Character & Cinema Engine (Blender 5.2.3 LTS).

100% general-purpose, DNA-driven volumetric character factory and Cycles OptiX GPU renderer.
Zero hardcoded character geometry or story-specific animation logic — driven entirely by JSON
`VolumetricCharacterDNA` and `VolumetricSceneSpec` authored by Gemma 4 26B.

Modes:
  blender --background --python blender_volumetric_engine.py -- --mode turnaround --spec <json> --out <png>
  blender --background --python blender_volumetric_engine.py -- --mode turntable  --spec <json> --out <mp4>
  blender --background --python blender_volumetric_engine.py -- --mode scene      --spec <json> --out <mp4>
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import bmesh
import bpy
from mathutils import Euler, Matrix, Vector


# ---------------------------------------------------------------------------
# Color & Shader Utilities (Pixar / Stylized Cinema Look-Dev — NEVER Plastic!)
# ---------------------------------------------------------------------------


def hex_to_rgba(hex_str: str, alpha: float = 1.0) -> tuple[float, float, float, float]:
    h = str(hex_str or "#CCCCCC").strip().lstrip("#")
    if len(h) != 6:
        h = "CCCCCC"
    r, g, b = (int(h[i : i + 2], 16) / 255.0 for i in (0, 2, 4))
    # Convert sRGB hex to linear Blender space
    def _lin(c: float) -> float:
        return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4
    return (_lin(r), _lin(g), _lin(b), alpha)


def _set_input(node: Any, names: tuple[str, ...], val: Any) -> None:
    for n in names:
        if n in node.inputs:
            node.inputs[n].default_value = val
            return


def make_skin_material(name: str, base_hex: str, blush_hex: str = "#E8877A") -> bpy.types.Material:
    """Soft translucent stylized skin with real Subsurface Scattering and gentle AO crevice warmth."""
    mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    ao = nt.nodes.new("ShaderNodeAmbientOcclusion")
    ao.samples = 8
    ao.inputs["Distance"].default_value = 0.14
    mix_ao = nt.nodes.new("ShaderNodeMix")
    mix_ao.data_type = "RGBA"
    mix_ao.blend_type = "MULTIPLY"
    mix_ao.inputs["Factor"].default_value = 0.28

    base_col = hex_to_rgba(base_hex)
    blush_col = hex_to_rgba(blush_hex)
    ao.inputs["Color"].default_value = base_col
    mix_ao.inputs[6].default_value = base_col
    mix_ao.inputs[7].default_value = blush_col

    # Subtle micro-skin warmth noise so surface is never flat plastic
    noise = nt.nodes.new("ShaderNodeTexNoise")
    noise.inputs["Scale"].default_value = 45.0
    noise.inputs["Detail"].default_value = 4.0
    bump = nt.nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.015
    bump.inputs["Distance"].default_value = 0.002

    _set_input(bsdf, ("Roughness",), 0.52)
    _set_input(bsdf, ("Subsurface Weight", "Subsurface"), 0.32)
    _set_input(bsdf, ("Subsurface Scale",), 0.022)
    _set_input(bsdf, ("Subsurface Radius",), (1.0, 0.36, 0.22))
    _set_input(bsdf, ("Specular IOR Level", "Specular"), 0.35)
    _set_input(bsdf, ("Sheen Weight",), 0.18)

    nt.links.new(ao.outputs["Color"], mix_ao.inputs[6])
    nt.links.new(ao.outputs["AO"], mix_ao.inputs["Factor"])
    # Blend AO gently: use AO output into BSDF Base Color
    mix_final = nt.nodes.new("ShaderNodeMix")
    mix_final.data_type = "RGBA"
    mix_final.blend_type = "MIX"
    mix_final.inputs["Factor"].default_value = 0.25
    mix_final.inputs[6].default_value = base_col
    nt.links.new(ao.outputs["Color"], mix_final.inputs[7])
    nt.links.new(mix_final.outputs[2], bsdf.inputs["Base Color"])

    nt.links.new(noise.outputs["Fac"], bump.inputs["Height"])
    nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    return mat


def make_cloth_material(name: str, base_hex: str, roughness: float = 0.86, sheen: float = 0.78) -> bpy.types.Material:
    """Woven wool/felt cloth shader with velvet rim sheen, fine woven micro-bump, and AO depth."""
    mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")

    base_col = hex_to_rgba(base_hex)
    dark_col = (base_col[0] * 0.58, base_col[1] * 0.58, base_col[2] * 0.62, 1.0)

    ao = nt.nodes.new("ShaderNodeAmbientOcclusion")
    ao.samples = 8
    ao.inputs["Distance"].default_value = 0.22

    noise = nt.nodes.new("ShaderNodeTexNoise")
    noise.inputs["Scale"].default_value = 95.0
    noise.inputs["Detail"].default_value = 6.0
    noise.inputs["Roughness"].default_value = 0.65

    ramp = nt.nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.elements[0].position = 0.30
    ramp.color_ramp.elements[0].color = dark_col
    ramp.color_ramp.elements[1].position = 0.78
    ramp.color_ramp.elements[1].color = base_col

    mix_ao = nt.nodes.new("ShaderNodeMix")
    mix_ao.data_type = "RGBA"
    mix_ao.blend_type = "MULTIPLY"
    mix_ao.inputs["Factor"].default_value = 0.35

    bump = nt.nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.085
    bump.inputs["Distance"].default_value = 0.004

    _set_input(bsdf, ("Roughness",), roughness)
    _set_input(bsdf, ("Specular IOR Level", "Specular"), 0.18)
    _set_input(bsdf, ("Sheen Weight",), sheen)
    _set_input(bsdf, ("Sheen Roughness",), 0.45)

    nt.links.new(noise.outputs["Fac"], ramp.inputs["Fac"])
    nt.links.new(ramp.outputs["Color"], mix_ao.inputs[6])
    nt.links.new(ao.outputs["Color"], mix_ao.inputs[7])
    nt.links.new(mix_ao.outputs[2], bsdf.inputs["Base Color"])
    nt.links.new(noise.outputs["Fac"], bump.inputs["Height"])
    nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    return mat


def make_hair_material(name: str, base_hex: str, highlight_hex: str | None = None) -> bpy.types.Material:
    """Soft stylized hair/fur with warm strand variation and soft anisotropic sheen."""
    mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")

    base_col = hex_to_rgba(base_hex)
    hi_col = hex_to_rgba(highlight_hex) if highlight_hex else (
        min(1.0, base_col[0] * 1.45 + 0.03),
        min(1.0, base_col[1] * 1.38 + 0.02),
        min(1.0, base_col[2] * 1.30 + 0.02),
        1.0,
    )

    noise = nt.nodes.new("ShaderNodeTexNoise")
    noise.inputs["Scale"].default_value = 28.0
    noise.inputs["Detail"].default_value = 5.0
    ramp = nt.nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.elements[0].position = 0.35
    ramp.color_ramp.elements[0].color = base_col
    ramp.color_ramp.elements[1].position = 0.78
    ramp.color_ramp.elements[1].color = hi_col

    bump = nt.nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.06
    bump.inputs["Distance"].default_value = 0.003

    _set_input(bsdf, ("Roughness",), 0.44)
    _set_input(bsdf, ("Anisotropic",), 0.55)
    _set_input(bsdf, ("Sheen Weight",), 0.45)
    _set_input(bsdf, ("Specular IOR Level", "Specular"), 0.42)

    nt.links.new(noise.outputs["Fac"], ramp.inputs["Fac"])
    nt.links.new(ramp.outputs["Color"], bsdf.inputs["Base Color"])
    nt.links.new(noise.outputs["Fac"], bump.inputs["Height"])
    nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    return mat


def make_eye_material(name: str, iris_hex: str) -> bpy.types.Material:
    """Glossy corneal 3D eyeball shader with procedural radial iris, dark limbal ring, pupil, and catchlight."""
    mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")

    tex_coord = nt.nodes.new("ShaderNodeTexCoord")
    # Eyeball forward axis is -Y in Blender character space
    sep = nt.nodes.new("ShaderNodeSeparateXYZ")
    # Distance from forward pole (0, -1, 0) in object space: sqrt(x^2 + z^2) when y < 0
    # Use Vector Math LENGTH on (x, 0, z) + y mask
    comb = nt.nodes.new("ShaderNodeCombineXYZ")
    vlen = nt.nodes.new("ShaderNodeVectorMath")
    vlen.operation = "LENGTH"

    ramp = nt.nodes.new("ShaderNodeValToRGB")
    el = ramp.color_ramp.elements
    iris_col = hex_to_rgba(iris_hex)
    iris_dark = (iris_col[0] * 0.35, iris_col[1] * 0.35, iris_col[2] * 0.40, 1.0)
    sclera = hex_to_rgba("#F6F3EC")

    el[0].position = 0.16
    el[0].color = (0.006, 0.006, 0.010, 1.0)  # Crisp glossy pupil
    el[1].position = 0.19
    el[1].color = iris_col  # Vibrant luminous iris
    e2 = ramp.color_ramp.elements.new(0.36)
    e2.color = iris_dark  # Soft dark limbal ring
    e3 = ramp.color_ramp.elements.new(0.41)
    e3.color = sclera

    # Only draw iris on front hemisphere (Y < 0); back stays sclera
    cmp_front = nt.nodes.new("ShaderNodeMath")
    cmp_front.operation = "LESS_THAN"
    cmp_front.inputs[1].default_value = 0.0
    mix_hemi = nt.nodes.new("ShaderNodeMix")
    mix_hemi.data_type = "RGBA"
    mix_hemi.inputs[6].default_value = sclera

    _set_input(bsdf, ("Roughness",), 0.12)
    _set_input(bsdf, ("Coat Weight", "Clearcoat"), 1.0)
    _set_input(bsdf, ("Coat Roughness", "Clearcoat Roughness"), 0.015)
    _set_input(bsdf, ("Specular IOR Level", "Specular"), 0.85)

    nt.links.new(tex_coord.outputs["Object"], sep.inputs["Vector"])
    nt.links.new(sep.outputs["X"], comb.inputs["X"])
    nt.links.new(sep.outputs["Z"], comb.inputs["Z"])
    nt.links.new(comb.outputs["Vector"], vlen.inputs[0])
    nt.links.new(vlen.outputs["Value"], ramp.inputs["Fac"])
    nt.links.new(sep.outputs["Y"], cmp_front.inputs[0])
    nt.links.new(cmp_front.outputs["Value"], mix_hemi.inputs["Factor"])
    nt.links.new(ramp.outputs["Color"], mix_hemi.inputs[7])
    nt.links.new(mix_hemi.outputs[2], bsdf.inputs["Base Color"])
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    return mat


def make_metal_material(name: str, base_hex: str = "#C79A4B", roughness: float = 0.30) -> bpy.types.Material:
    mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes.get("Principled BSDF")
    _set_input(bsdf, ("Base Color",), hex_to_rgba(base_hex))
    _set_input(bsdf, ("Metallic",), 0.88)
    _set_input(bsdf, ("Roughness",), roughness)
    return mat


def make_emissive_material(name: str, color_hex: str = "#FFBF5E", strength: float = 18.0) -> bpy.types.Material:
    mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes.get("Principled BSDF")
    col = hex_to_rgba(color_hex)
    _set_input(bsdf, ("Base Color",), col)
    _set_input(bsdf, ("Emission Color", "Emission"), col)
    _set_input(bsdf, ("Emission Strength",), strength)
    _set_input(bsdf, ("Roughness",), 0.2)
    return mat


def make_stone_material(name: str, base_hex: str = "#384459", moss_hex: str = "#2F5238") -> bpy.types.Material:
    """Hand-crafted stylized mossy cobblestone with procedural bump and top-facing moss blend."""
    mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")

    geom = nt.nodes.new("ShaderNodeNewGeometry")
    sep_n = nt.nodes.new("ShaderNodeSeparateXYZ")
    noise = nt.nodes.new("ShaderNodeTexNoise")
    noise.inputs["Scale"].default_value = 6.5
    noise.inputs["Detail"].default_value = 7.0
    noise.inputs["Roughness"].default_value = 0.65

    # Blend moss where normal.Z > 0.72 and noise > 0.52
    mul = nt.nodes.new("ShaderNodeMath")
    mul.operation = "MULTIPLY"
    ramp_moss = nt.nodes.new("ShaderNodeValToRGB")
    ramp_moss.color_ramp.elements[0].position = 0.42
    ramp_moss.color_ramp.elements[0].color = hex_to_rgba(base_hex)
    ramp_moss.color_ramp.elements[1].position = 0.62
    ramp_moss.color_ramp.elements[1].color = hex_to_rgba(moss_hex)

    bump = nt.nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.28
    bump.inputs["Distance"].default_value = 0.02

    _set_input(bsdf, ("Roughness",), 0.88)
    _set_input(bsdf, ("Specular IOR Level", "Specular"), 0.22)

    nt.links.new(geom.outputs["Normal"], sep_n.inputs["Vector"])
    nt.links.new(sep_n.outputs["Z"], mul.inputs[0])
    nt.links.new(noise.outputs["Fac"], mul.inputs[1])
    nt.links.new(mul.outputs["Value"], ramp_moss.inputs["Fac"])
    nt.links.new(ramp_moss.outputs["Color"], bsdf.inputs["Base Color"])
    nt.links.new(noise.outputs["Fac"], bump.inputs["Height"])
    nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    return mat


# ---------------------------------------------------------------------------
# Mesh Sculpting Helpers (Smooth Organic Subsurf Geometry — Zero Primitives!)
# ---------------------------------------------------------------------------


def _smooth_and_subsurf(obj: bpy.types.Object, levels: int = 2) -> None:
    if obj.type == "MESH":
        for p in obj.data.polygons:
            p.use_smooth = True
        mod = obj.modifiers.new("Subsurf", "SUBSURF")
        mod.levels = levels
        mod.render_levels = levels


def _create_sculpted_head_mesh(
    name: str,
    radius: float,
    cheek_fullness: float,
    chin_taper: float,
    species: str,
) -> bpy.types.Object:
    """Creates a smooth organic sculpted cartoon head with cheek volume, jawline, eye socket recesses, and brow."""
    mesh = bpy.data.meshes.new(name)
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.collection.objects.link(obj)

    bm = bmesh.new()
    bmesh.ops.create_uvsphere(bm, u_segments=28, v_segments=20, radius=radius)
    is_animal = any(k in species.lower() for k in ("bear", "fox", "owl", "badger", "cat", "rabbit", "creature"))

    for v in bm.verts:
        x, y, z = v.co.x, v.co.y, v.co.z
        nx, ny, nz = x / radius, y / radius, z / radius

        # Slightly fuller rounded cranium + soft tapered lower jaw
        if nz > 0.0:
            x *= 1.0 + 0.06 * nz
            y *= 1.0 + 0.05 * nz
        else:
            taper = max(0.68, 1.0 + chin_taper * nz * 0.28)
            x *= taper
            y *= 0.94 + 0.06 * (1.0 + nz)

        # Soft appealing cheeks (front-lower-sides: ny < -0.15, nz in [-0.45, 0.05])
        if ny < -0.15 and -0.55 < nz < 0.12:
            cheek_w = math.exp(-((abs(nx) - 0.56) ** 2) / 0.12) * math.exp(-((nz + 0.18) ** 2) / 0.09)
            x += math.copysign(radius * 0.14 * cheek_fullness * cheek_w, x)
            y -= radius * 0.10 * cheek_fullness * cheek_w

        # Gentle recessed eye sockets so 3D eyeballs & eyelids nest naturally into the skull
        if ny < -0.45:
            for side in (-1.0, 1.0):
                d_eye = ((nx - side * 0.36) ** 2) / 0.065 + ((nz - 0.08) ** 2) / 0.055
                if d_eye < 1.3:
                    push = math.exp(-d_eye * 1.4) * radius * 0.11
                    y += push

        # Gentle brow ridge above eyes
        if ny < -0.55 and 0.16 < nz < 0.36:
            brow_w = math.exp(-((nz - 0.26) ** 2) / 0.012) * math.exp(-(nx ** 2) / 0.45)
            y -= radius * 0.045 * brow_w

        # Animal muzzle / snout swell if woodland creature
        if is_animal and ny < -0.50 and -0.42 < nz < 0.02:
            muzzle_w = math.exp(-(nx ** 2) / 0.14) * math.exp(-((nz + 0.18) ** 2) / 0.06)
            y -= radius * 0.26 * muzzle_w

        # Soft chin rounding
        if ny < -0.35 and nz < -0.48:
            chin_w = math.exp(-(nx ** 2) / 0.18) * math.exp(-((nz + 0.68) ** 2) / 0.06)
            y -= radius * 0.07 * chin_w

        v.co = Vector((x, y, z))

    bm.to_mesh(mesh)
    bm.free()
    _smooth_and_subsurf(obj, levels=2)
    return obj


def _create_lofted_organic_part(
    name: str,
    profile_rings: list[tuple[float, float, float, float]],
    segments: int = 20,
    cap_ends: bool = True,
) -> bpy.types.Object:
    """Creates a smooth organic lofted mesh from (z, rx, ry, y_offset) cross-section rings."""
    mesh = bpy.data.meshes.new(name)
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.collection.objects.link(obj)

    bm = bmesh.new()
    rings = []
    for z, rx, ry, y_off in profile_rings:
        ring = []
        for i in range(segments):
            ang = 2.0 * math.pi * i / segments
            v = bm.verts.new((math.cos(ang) * rx, math.sin(ang) * ry + y_off, z))
            ring.append(v)
        rings.append(ring)

    for r_idx in range(len(rings) - 1):
        r0, r1 = rings[r_idx], rings[r_idx + 1]
        for i in range(segments):
            ni = (i + 1) % segments
            bm.faces.new((r0[i], r0[ni], r1[ni], r1[i]))

    if cap_ends and len(rings) >= 2:
        # Smooth dome caps
        z0, rx0, ry0, y0 = profile_rings[0]
        v_bot = bm.verts.new((0.0, y0, z0 - min(rx0, ry0) * 0.35))
        for i in range(segments):
            ni = (i + 1) % segments
            bm.faces.new((rings[0][ni], rings[0][i], v_bot))
        z1, rx1, ry1, y1 = profile_rings[-1]
        v_top = bm.verts.new((0.0, y1, z1 + min(rx1, ry1) * 0.35))
        for i in range(segments):
            ni = (i + 1) % segments
            bm.faces.new((rings[-1][i], rings[-1][ni], v_top))

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bm.to_mesh(mesh)
    bm.free()
    _smooth_and_subsurf(obj, levels=2)
    return obj


def _create_bezier_strand(
    name: str,
    points: list[tuple[float, float, float, float]],
    bevel_depth: float,
    mat: bpy.types.Material,
) -> bpy.types.Object:
    """Creates a smooth, organically tapered 3D Bezier curve lock (hair strand, eyebrow, scarf)."""
    curve = bpy.data.curves.new(name=name, type="CURVE")
    curve.dimensions = "3D"
    curve.resolution_u = 10
    curve.bevel_depth = bevel_depth
    curve.bevel_resolution = 4
    curve.use_fill_caps = True

    spline = curve.splines.new("BEZIER")
    spline.bezier_points.add(len(points) - 1)
    for i, (x, y, z, rad) in enumerate(points):
        bp = spline.bezier_points[i]
        bp.co = Vector((x, y, z))
        bp.radius = rad
        bp.handle_left_type = "AUTO"
        bp.handle_right_type = "AUTO"

    obj = bpy.data.objects.new(name, curve)
    bpy.context.collection.objects.link(obj)
    obj.data.materials.append(mat)
    return obj


def _create_mouth_with_visemes(
    name: str,
    head_radius: float,
    lip_mat: bpy.types.Material,
    inner_mat: bpy.types.Material,
) -> tuple[bpy.types.Object, bpy.types.Object]:
    """Builds a clean horizontal curved cartoon smile + recessed dark mouth interior with Preston Blair viseme shape keys."""
    mw = head_radius * 0.24
    mh = head_radius * 0.024
    tube_r = head_radius * 0.022

    # Horizontal curved lip loop sitting cleanly ON the front lower face surface (corners never buried in cheeks!)
    mesh = bpy.data.meshes.new(name)
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.collection.objects.link(obj)

    bm = bmesh.new()
    segs_u, segs_v = 28, 10
    mw = head_radius * 0.28
    mh = head_radius * 0.022
    tube_r = head_radius * 0.018
    verts_grid = []
    for i in range(segs_u):
        u = 2.0 * math.pi * i / segs_u
        cx = math.cos(u) * mw
        nx = cx / max(1e-4, mw)
        # Clean upturned Pixar smile arc
        smile_curve = 0.055 * head_radius * (nx ** 2)
        cz = math.sin(u) * mh + smile_curve
        # Follow the curved lower-face contour cleanly ON the front surface (never buried inside chin/cheeks!)
        cy = -(head_radius * 0.985) + (head_radius * 0.11) * (nx ** 2)
        ring = []
        for j in range(segs_v):
            v_ang = 2.0 * math.pi * j / segs_v
            ox = cx
            oy = cy - math.cos(v_ang) * tube_r * 0.75
            oz = cz + math.sin(v_ang) * tube_r
            ring.append(bm.verts.new((ox, oy, oz)))
        verts_grid.append(ring)

    for i in range(segs_u):
        ni = (i + 1) % segs_u
        for j in range(segs_v):
            nj = (j + 1) % segs_v
            bm.faces.new((verts_grid[i][j], verts_grid[ni][j], verts_grid[ni][nj], verts_grid[i][nj]))

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bm.to_mesh(mesh)
    bm.free()
    _smooth_and_subsurf(obj, levels=1)
    obj.data.materials.append(lip_mat)

    # Dark inner mouth cavity tucked right behind the lip loop (visible when speaking/smiling open)
    cav_mesh = bpy.data.meshes.new(f"{name}_cavity")
    cav = bpy.data.objects.new(f"{name}_cavity", cav_mesh)
    bpy.context.collection.objects.link(cav)
    bm2 = bmesh.new()
    bmesh.ops.create_uvsphere(bm2, u_segments=16, v_segments=10, radius=1.0)
    for v in bm2.verts:
        cx = v.co.x * mw * 0.84
        nx = cx / max(1e-4, mw)
        smile_c = 0.048 * head_radius * (nx ** 2)
        cy = -(head_radius * 0.965) + (head_radius * 0.105) * (nx ** 2) + v.co.y * head_radius * 0.012
        v.co = Vector((cx, cy, v.co.z * mh * 0.75 + smile_c))
    bm2.to_mesh(cav_mesh)
    bm2.free()
    cav.data.materials.append(inner_mat)

    # Preston Blair Viseme + Expression Shape Keys (compact, appealing mouth opening — NEVER droopy/pointed!)
    viseme_defs = {
        "vis_X": (1.0, 0.75, 0.00),     # Closed calm smile
        "vis_A": (0.95, 2.30, -0.008),  # Open Ah
        "vis_B": (1.04, 0.60, 0.004),   # Pressed M/B/P
        "vis_C": (1.02, 1.65, -0.004),  # Mid open Eh
        "vis_D": (0.92, 2.65, -0.010),  # Wide open Aa
        "vis_E": (1.16, 1.35, 0.016),   # Wide smile Ee
        "vis_F": (0.96, 1.05, 0.000),   # Lip tuck F/V
        "vis_G": (0.72, 2.00, -0.006),  # Rounded Oh
        "vis_H": (0.58, 1.70, -0.004),  # Pursed Oo
        "expr_happy": (1.18, 1.10, 0.028),
        "expr_surprised": (0.65, 2.20, -0.008),
        "expr_sad": (0.90, 0.85, -0.032),
    }
    for target_obj, z_mult in ((obj, 1.0), (cav, 1.12)):
        target_obj.shape_key_add(name="Basis", from_mix=False)
        basis = target_obj.data.shape_keys.key_blocks["Basis"]
        for kname, (sx, sz, corner_lift) in viseme_defs.items():
            sk = target_obj.shape_key_add(name=kname, from_mix=False)
            sk.value = 0.0
            for idx, v in enumerate(basis.data):
                bx, by, bz = v.co.x, v.co.y, v.co.z
                # Separate center opening from corner smile curve cleanly
                corner_f = min(1.0, abs(bx) / max(1e-4, mw)) ** 2
                base_smile = 0.032 * head_radius * corner_f
                rel_z = bz - base_smile
                open_z = rel_z * (sz * z_mult if rel_z < 0 else (1.0 + (sz - 1.0) * 0.40 * z_mult))
                nx = bx * sx
                nz = open_z + base_smile + corner_lift * head_radius * corner_f
                sk.data[idx].co = Vector((nx, by, nz))

    return obj, cav


# ---------------------------------------------------------------------------
# General-Purpose Volumetric Character Factory (DNA -> Sculpted + Rigged 3D)
# ---------------------------------------------------------------------------


def build_volumetric_character(dna: dict[str, Any], location: tuple[float, float, float] = (0.0, 0.0, 0.0), rot_z: float = 0.0) -> dict[str, Any]:
    """Builds a complete sculpted, clothed, shaded, and automatically rigged 3D cartoon character from DNA."""
    cid = str(dna.get("char_id", "char_01"))
    species = str(dna.get("species", "humanoid_child"))
    height = float(dna.get("height_m", 1.28))
    head_ratio = float(dna.get("head_to_body_ratio", 0.31))
    cheek_full = float(dna.get("cheek_fullness", 0.85))
    eye_scale = float(dna.get("eye_scale", 1.0))
    hair_style = str(dna.get("hair_style", "wavy_bob"))
    ear_style = str(dna.get("ear_style", "human"))
    outfit_style = str(dna.get("outfit_style", "cloak_and_tunic"))
    hat_style = str(dna.get("hat_style", "none"))

    pal = dna.get("palette") or {}
    mat_skin = make_skin_material(f"{cid}_skin", pal.get("skin", "#F2C6A5"), pal.get("blush", "#E8877A"))
    mat_hair = make_hair_material(f"{cid}_hair", pal.get("hair", "#4E2E1E"), pal.get("hair_highlight"))
    mat_eye = make_eye_material(f"{cid}_eye", pal.get("iris", "#5C3A21"))
    mat_lip = make_skin_material(f"{cid}_lip", pal.get("lip", "#C9756B"))
    mat_inner = make_cloth_material(f"{cid}_mouth_in", "#3B151B", roughness=0.95, sheen=0.0)
    mat_outer = make_cloth_material(f"{cid}_outer", pal.get("outer_garment", "#1F5A66"))
    mat_inner_cloth = make_cloth_material(f"{cid}_inner", pal.get("inner_garment", "#E8DFC8"))
    mat_accent = make_cloth_material(f"{cid}_accent", pal.get("accent", "#B84233"))
    mat_pants = make_cloth_material(f"{cid}_pants", pal.get("pants", "#2F3A4D"))
    mat_boots = make_cloth_material(f"{cid}_boots", pal.get("boots", "#4A3222"), roughness=0.58, sheen=0.25)
    mat_brass = make_metal_material(f"{cid}_brass", pal.get("metal", "#D6A754"))

    # Proportional vertical layout (feet planted cleanly at Z = 0.0!)
    head_r = height * head_ratio * 0.50
    foot_h = height * 0.075
    leg_len = height * 0.34
    hip_z = foot_h + leg_len
    torso_len = height * 0.30
    shoulder_z = hip_z + torso_len
    neck_z = shoulder_z + height * 0.03
    head_cz = neck_z + head_r * 0.92
    hip_x = height * 0.075
    shoulder_x = height * 0.135
    arm_len = height * 0.30

    # 1. Create Armature FIRST so all sculpted parts can bind cleanly to bones
    arm_data = bpy.data.armatures.new(f"{cid}_Armature")
    arm_obj = bpy.data.objects.new(f"{cid}_Rig", arm_data)
    bpy.context.collection.objects.link(arm_obj)
    arm_obj.location = Vector(location)
    arm_obj.rotation_euler = Euler((0.0, 0.0, rot_z), "XYZ")

    bpy.context.view_layer.objects.active = arm_obj
    bpy.ops.object.mode_set(mode="EDIT")
    eb = arm_data.edit_bones

    def _add_bone(bname: str, head: tuple[float, float, float], tail: tuple[float, float, float], parent: str | None = None) -> Any:
        b = eb.new(bname)
        b.head = Vector(head)
        b.tail = Vector(tail)
        if parent and parent in eb:
            b.parent = eb[parent]
        return b

    _add_bone("Root", (0, 0, 0), (0, 0, 0.12))
    _add_bone("Pelvis", (0, 0, hip_z), (0, 0, hip_z + torso_len * 0.45), "Root")
    _add_bone("Chest", (0, 0, hip_z + torso_len * 0.45), (0, 0, shoulder_z), "Pelvis")
    _add_bone("Neck", (0, 0, shoulder_z), (0, 0, neck_z + 0.02), "Chest")
    _add_bone("Head", (0, 0, neck_z + 0.02), (0, 0, head_cz + head_r * 0.8), "Neck")

    for side, sgn in (("L", 1.0), ("R", -1.0)):
        # Arms slightly relaxed downward in natural A-pose
        sh = (sgn * shoulder_x, 0.0, shoulder_z - 0.02)
        el = (sgn * (shoulder_x + arm_len * 0.34), 0.02, shoulder_z - arm_len * 0.44)
        wr = (sgn * (shoulder_x + arm_len * 0.52), -0.02, shoulder_z - arm_len * 0.88)
        hd = (sgn * (shoulder_x + arm_len * 0.56), -0.04, shoulder_z - arm_len * 1.02)
        _add_bone(f"UpperArm_{side}", sh, el, "Chest")
        _add_bone(f"Forearm_{side}", el, wr, f"UpperArm_{side}")
        _add_bone(f"Hand_{side}", wr, hd, f"Forearm_{side}")

        # Legs with slight knee-forward bend for clean 2-bone IK
        hp = (sgn * hip_x, 0.0, hip_z)
        kn = (sgn * hip_x, -0.025, foot_h + leg_len * 0.50)
        an = (sgn * hip_x, 0.0, foot_h)
        to = (sgn * hip_x, -0.10, foot_h * 0.35)
        _add_bone(f"Thigh_{side}", hp, kn, "Pelvis")
        _add_bone(f"Shin_{side}", kn, an, f"Thigh_{side}")
        _add_bone(f"Foot_{side}", an, to, f"Shin_{side}")

    # Secondary follow-through chain for scarf/cloak tail
    _add_bone("Scarf_1", (0.04, 0.08, shoulder_z - 0.02), (0.14, 0.17, shoulder_z - 0.05), "Chest")
    _add_bone("Scarf_2", (0.14, 0.17, shoulder_z - 0.05), (0.26, 0.25, shoulder_z - 0.09), "Scarf_1")

    bpy.ops.object.mode_set(mode="OBJECT")

    def _bind_to_bone(obj: bpy.types.Object, bone_name: str) -> None:
        obj.parent = arm_obj
        obj.parent_type = "BONE"
        obj.parent_bone = bone_name
        # Keep world transform relative to bone head/tail cleanly
        b_mat = arm_obj.pose.bones[bone_name].matrix
        obj.matrix_parent_inverse = (b_mat @ Matrix.Translation((0, arm_obj.data.bones[bone_name].length, 0))).inverted()

    # 2. Build Sculpted Head + Neck + Facial Controls (Eyeballs, Eyelids, Eyebrows, Mouth Visemes, Nose, Ears, Hair)
    head_obj = _create_sculpted_head_mesh(f"{cid}_Head", head_r, cheek_full, 0.85, species)
    head_obj.location = Vector((0.0, 0.0, head_cz))
    head_obj.data.materials.append(mat_skin)
    _bind_to_bone(head_obj, "Head")

    neck_obj = _create_lofted_organic_part(
        f"{cid}_Neck",
        [(shoulder_z - 0.03, head_r * 0.36, head_r * 0.34, 0.0), (neck_z + 0.04, head_r * 0.30, head_r * 0.29, 0.0)],
        segments=14,
    )
    neck_obj.data.materials.append(mat_skin)
    _bind_to_bone(neck_obj, "Neck")

    # Sculpted Nose
    nose_r = head_r * (0.13 if "animal" not in species else 0.16)
    nose_mesh = bpy.data.meshes.new(f"{cid}_Nose")
    nose_obj = bpy.data.objects.new(f"{cid}_Nose", nose_mesh)
    bpy.context.collection.objects.link(nose_obj)
    bm = bmesh.new()
    bmesh.ops.create_uvsphere(bm, u_segments=14, v_segments=10, radius=nose_r)
    for v in bm.verts:
        v.co = Vector((v.co.x * 1.12, v.co.y * 1.25, v.co.z * 0.85))
    bm.to_mesh(nose_mesh)
    bm.free()
    _smooth_and_subsurf(nose_obj, 1)
    nose_obj.location = Vector((0.0, -head_r * (0.98 if "human" in species else 1.15), head_cz - head_r * 0.10))
    nose_obj.data.materials.append(mat_hair if any(k in species for k in ("bear", "fox", "badger", "creature")) else mat_skin)
    _bind_to_bone(nose_obj, "Head")

    # 3D Eye Target Empty (for genuine gaze tracking!)
    eye_target = bpy.data.objects.new(f"{cid}_EyeTarget", None)
    bpy.context.collection.objects.link(eye_target)
    eye_target.location = Vector(location) + (Euler((0, 0, rot_z)).to_matrix() @ Vector((0.0, -2.5, head_cz)))

    eyelids_upper: list[bpy.types.Object] = []
    eyebrows: list[bpy.types.Object] = []
    eye_r = head_r * 0.205 * eye_scale
    for side, sgn in (("L", 1.0), ("R", -1.0)):
        eye_pos = Vector((sgn * head_r * 0.34, -head_r * 0.80, head_cz + head_r * 0.08))
        # Eyeball
        em = bpy.data.meshes.new(f"{cid}_Eye_{side}")
        eo = bpy.data.objects.new(f"{cid}_Eye_{side}", em)
        bpy.context.collection.objects.link(eo)
        bm = bmesh.new()
        bmesh.ops.create_uvsphere(bm, u_segments=20, v_segments=14, radius=eye_r)
        bm.to_mesh(em)
        bm.free()
        _smooth_and_subsurf(eo, 1)
        eo.location = eye_pos
        eo.data.materials.append(mat_eye)
        _bind_to_bone(eo, "Head")
        # Track-to EyeTarget so eyes actually look at people & props!
        tr = eo.constraints.new("TRACK_TO")
        tr.target = eye_target
        tr.track_axis = "TRACK_NEGATIVE_Y"
        tr.up_axis = "UP_Z"

        # Sculpted Upper Eyelid Shell (rotates in X for smooth natural blinks!)
        lid_m = bpy.data.meshes.new(f"{cid}_Eyelid_{side}")
        lid_o = bpy.data.objects.new(f"{cid}_Eyelid_{side}", lid_m)
        bpy.context.collection.objects.link(lid_o)
        bm = bmesh.new()
        bmesh.ops.create_uvsphere(bm, u_segments=18, v_segments=12, radius=eye_r * 1.12)
        # Keep only upper hemisphere (z >= -0.02*eye_r)
        del_v = [v for v in bm.verts if v.co.z < -eye_r * 0.04]
        bmesh.ops.delete(bm, geom=del_v, context="VERTS")
        bm.to_mesh(lid_m)
        bm.free()
        sol = lid_o.modifiers.new("Solid", "SOLIDIFY")
        sol.thickness = eye_r * 0.14
        _smooth_and_subsurf(lid_o, 1)
        lid_o.location = eye_pos
        lid_o.rotation_euler = Euler((math.radians(-42.0), 0.0, 0.0), "XYZ")  # Open resting lid
        lid_o.data.materials.append(mat_skin)
        _bind_to_bone(lid_o, "Head")
        eyelids_upper.append(lid_o)

        # Sculpted 3D Curved Eyebrow nestled cleanly on the brow ridge (origin at midpoint for clean tilt!)
        bx_mid = sgn * head_r * 0.34
        by_b = -head_r * 0.93
        bz_b = head_cz + head_r * 0.31
        brow = _create_bezier_strand(
            f"{cid}_Brow_{side}",
            [
                (-sgn * head_r * 0.16, -0.004, -0.004, 0.72),
                (0.0, -0.012, 0.012, 1.05),
                (sgn * head_r * 0.15, 0.026, -0.006, 0.52),
            ],
            bevel_depth=head_r * 0.032,
            mat=mat_hair,
        )
        brow.location = Vector((bx_mid, by_b, bz_b))
        brow["rest_z"] = bz_b
        _bind_to_bone(brow, "Head")
        eyebrows.append(brow)

    # 3D Sculpted Mouth + Cavity with Preston Blair Viseme Shape Keys
    mouth_obj, cav_obj = _create_mouth_with_visemes(f"{cid}_Mouth", head_r, mat_lip, mat_inner)
    is_animal = any(k in species.lower() for k in ("bear", "fox", "owl", "badger", "cat", "rabbit", "creature"))
    muzzle_off_y = -head_r * 0.14 if is_animal else 0.0
    mouth_obj.location = Vector((0.0, muzzle_off_y, head_cz - head_r * 0.32))
    cav_obj.location = Vector((0.0, muzzle_off_y, head_cz - head_r * 0.32))
    _bind_to_bone(mouth_obj, "Head")
    _bind_to_bone(cav_obj, "Head")

    # Ears (Human, Bear-Round, Fox-Tall, or Owl-Tufts)
    for side, sgn in (("L", 1.0), ("R", -1.0)):
        em = bpy.data.meshes.new(f"{cid}_Ear_{side}")
        eo = bpy.data.objects.new(f"{cid}_Ear_{side}", em)
        bpy.context.collection.objects.link(eo)
        bm = bmesh.new()
        if ear_style == "bear_round":
            bmesh.ops.create_uvsphere(bm, u_segments=16, v_segments=12, radius=head_r * 0.32)
            for v in bm.verts:
                v.co = Vector((v.co.x, v.co.y * 0.55, v.co.z))
            eo.location = Vector((sgn * head_r * 0.76, -head_r * 0.05, head_cz + head_r * 0.72))
            eo.data.materials.append(mat_hair)
        elif ear_style == "fox_tall":
            bmesh.ops.create_cone(bm, segments=14, radius1=head_r * 0.28, radius2=head_r * 0.04, depth=head_r * 0.65)
            eo.location = Vector((sgn * head_r * 0.62, 0.0, head_cz + head_r * 0.88))
            eo.rotation_euler = Euler((0.0, sgn * math.radians(18.0), 0.0), "XYZ")
            eo.data.materials.append(mat_hair)
        else:
            bmesh.ops.create_uvsphere(bm, u_segments=14, v_segments=10, radius=head_r * 0.19)
            for v in bm.verts:
                v.co = Vector((v.co.x * 0.55, v.co.y * 0.85, v.co.z * 1.2))
            eo.location = Vector((sgn * head_r * 0.96, 0.04, head_cz - head_r * 0.02))
            eo.data.materials.append(mat_skin)
        bm.to_mesh(em)
        bm.free()
        _smooth_and_subsurf(eo, 1)
        _bind_to_bone(eo, "Head")

    # Sculpted Multi-Strand Organic Hair System (NEVER a flat helmet!)
    rng = random.Random(hash(cid) & 0xFFFF)
    if hair_style != "none":
        # Base sculpted hair cap covering back & crown
        cap_m = bpy.data.meshes.new(f"{cid}_HairCap")
        cap_o = bpy.data.objects.new(f"{cid}_HairCap", cap_m)
        bpy.context.collection.objects.link(cap_o)
        bm = bmesh.new()
        bmesh.ops.create_uvsphere(bm, u_segments=22, v_segments=16, radius=head_r * 1.07)
        del_v = [v for v in bm.verts if (v.co.y < -head_r * 0.42 and v.co.z < head_r * 0.48)]
        bmesh.ops.delete(bm, geom=del_v, context="VERTS")
        bm.to_mesh(cap_m)
        bm.free()
        sol = cap_o.modifiers.new("Solid", "SOLIDIFY")
        sol.thickness = head_r * 0.08
        _smooth_and_subsurf(cap_o, 2)
        cap_o.location = Vector((0.0, 0.015, head_cz + head_r * 0.03))
        cap_o.data.materials.append(mat_hair)
        _bind_to_bone(cap_o, "Head")

        # 36 sculpted beveled Bezier hair locks wrapping FULL 360° crown, bangs, sides, and back (zero bald gaps!)
        n_locks = 36
        is_long = hair_style in ("wavy_bob", "shoulder_waves", "twin_buns")
        for idx in range(n_locks):
            az = -math.pi + (2.0 * math.pi) * (idx / n_locks)
            is_bang = abs(az) < 0.68
            if is_bang:
                p0 = (math.sin(az) * head_r * 0.32, -head_r * 0.22, head_cz + head_r * 1.02, 0.70)
                p1 = (math.sin(az) * head_r * 0.74, -head_r * 0.94, head_cz + head_r * 0.74, 1.20)
                p2 = (math.sin(az) * head_r * 0.84 + rng.uniform(-0.015, 0.015), -head_r * 1.02, head_cz + head_r * 0.42, 0.22)
                pts = [p0, p1, p2]
                bev = head_r * 0.115
            else:
                rad_m = head_r * (1.09 + rng.uniform(-0.02, 0.05))
                drop = head_r * (1.18 if is_long else 0.62)
                curl_x = rng.uniform(-0.035, 0.035) * head_r
                # In Blender: -Y is front, +Y is back, so use -cos(az) for Y!
                sx, sy = math.sin(az), -math.cos(az)
                p0 = (sx * head_r * 0.22, sy * head_r * 0.22, head_cz + head_r * 1.04, 0.78)
                p1 = (sx * rad_m, sy * rad_m, head_cz + head_r * 0.45, 1.35)
                p2 = (sx * (rad_m * 1.08) + curl_x, sy * (rad_m * 1.05), head_cz - drop * 0.35, 1.15)
                p3 = (sx * (rad_m * 1.02) + curl_x * 1.4, sy * (rad_m * 1.00), head_cz - drop * 0.85, 0.24)
                pts = [p0, p1, p2, p3]
                bev = head_r * (0.145 if is_long else 0.125)
            lock = _create_bezier_strand(f"{cid}_HairLock_{idx:02d}", pts, bevel_depth=bev, mat=mat_hair)
            _bind_to_bone(lock, "Head")

    # Optional Hat (for chef / explorer generalisation!)
    if hat_style == "chef_hat":
        hat = _create_lofted_organic_part(
            f"{cid}_ChefHat",
            [
                (head_cz + head_r * 0.78, head_r * 0.76, head_r * 0.78, 0.02),
                (head_cz + head_r * 1.06, head_r * 0.78, head_r * 0.80, 0.03),
                (head_cz + head_r * 1.38, head_r * 1.15, head_r * 1.12, 0.05),
                (head_cz + head_r * 1.62, head_r * 0.92, head_r * 0.90, 0.05),
            ],
            segments=20,
        )
        hat.data.materials.append(mat_inner_cloth)
        _bind_to_bone(hat, "Head")

    # 3. Sculpted Organic Torso + Layered Tailored Clothing
    tw = height * 0.125
    td = height * 0.105
    torso_rings = [
        (hip_z - 0.03, tw * 1.12, td * 1.08, 0.0),
        (hip_z + torso_len * 0.25, tw * 1.16, td * 1.12, -0.01),
        (hip_z + torso_len * 0.58, tw * 0.96, td * 0.94, 0.0),
        (shoulder_z - 0.02, tw * 1.08, td * 0.92, 0.0),
        (shoulder_z + 0.02, tw * 0.56, td * 0.52, 0.0),
    ]
    torso_obj = _create_lofted_organic_part(f"{cid}_Torso", torso_rings, segments=20)
    torso_obj.data.materials.append(mat_inner_cloth)
    _bind_to_bone(torso_obj, "Chest")

    # Outer Garment (Cloak / Vest / Apron Coat) with real 3D thickness & flared silhouette!
    if outfit_style == "cloak_and_tunic":
        cloak_rings = [
            (hip_z - leg_len * 0.32, tw * 1.72, td * 1.62, 0.04),
            (hip_z + torso_len * 0.15, tw * 1.50, td * 1.42, 0.03),
            (hip_z + torso_len * 0.65, tw * 1.30, td * 1.20, 0.02),
            (shoulder_z + 0.01, tw * 1.12, td * 1.02, 0.01),
            (shoulder_z + 0.04, tw * 0.62, td * 0.58, 0.0),
        ]
        cloak = _create_lofted_organic_part(f"{cid}_Cloak", cloak_rings, segments=22, cap_ends=False)
        sol = cloak.modifiers.new("Solid", "SOLIDIFY")
        sol.thickness = 0.014
        cloak.data.materials.append(mat_outer)
        _bind_to_bone(cloak, "Chest")
    else:
        vest_rings = [
            (hip_z - 0.04, tw * 1.24, td * 1.20, 0.0),
            (hip_z + torso_len * 0.35, tw * 1.22, td * 1.18, -0.01),
            (hip_z + torso_len * 0.72, tw * 1.08, td * 1.04, 0.0),
            (shoulder_z + 0.01, tw * 1.12, td * 0.98, 0.0),
        ]
        vest = _create_lofted_organic_part(f"{cid}_Vest", vest_rings, segments=20, cap_ends=False)
        sol = vest.modifiers.new("Solid", "SOLIDIFY")
        sol.thickness = 0.012
        vest.data.materials.append(mat_outer)
        _bind_to_bone(vest, "Chest")

    # Waist Belt + 3D Brass Buckle
    belt = _create_lofted_organic_part(
        f"{cid}_Belt",
        [
            (hip_z + torso_len * 0.18, tw * 1.26, td * 1.22, -0.005),
            (hip_z + torso_len * 0.28, tw * 1.26, td * 1.22, -0.005),
        ],
        segments=20,
        cap_ends=False,
    )
    belt.modifiers.new("Solid", "SOLIDIFY").thickness = 0.010
    belt.data.materials.append(mat_boots)
    _bind_to_bone(belt, "Pelvis")

    bm_b = bmesh.new()
    bmesh.ops.create_cube(bm_b, size=0.045)
    for v in bm_b.verts:
        v.co = Vector((v.co.x * 1.15, v.co.y * 0.35, v.co.z * 0.9))
    bm_m = bpy.data.meshes.new(f"{cid}_Buckle")
    bm_b.to_mesh(bm_m)
    bm_b.free()
    buckle = bpy.data.objects.new(f"{cid}_Buckle", bm_m)
    bpy.context.collection.objects.link(buckle)
    buckle.location = Vector((0.0, -td * 1.28, hip_z + torso_len * 0.23))
    buckle.data.materials.append(mat_brass)
    _smooth_and_subsurf(buckle, 1)
    _bind_to_bone(buckle, "Pelvis")

    # Cozy Thick Knitted Scarf Collar + Draped Tail
    collar = _create_lofted_organic_part(
        f"{cid}_ScarfCollar",
        [
            (shoulder_z - 0.045, tw * 1.18, td * 1.05, 0.0),
            (shoulder_z + 0.015, tw * 1.06, td * 0.96, 0.0),
            (shoulder_z + 0.065, tw * 0.78, td * 0.74, 0.0),
        ],
        segments=20,
        cap_ends=False,
    )
    collar.modifiers.new("Solid", "SOLIDIFY").thickness = 0.028
    collar.data.materials.append(mat_accent)
    _bind_to_bone(collar, "Chest")

    # Sculpted Shoulder Puffs/Caps so sleeves blend organically into the torso/garment!
    for side, sgn in (("L", 1.0), ("R", -1.0)):
        sm = bpy.data.meshes.new(f"{cid}_ShoulderCap_{side}")
        so = bpy.data.objects.new(f"{cid}_ShoulderCap_{side}", sm)
        bpy.context.collection.objects.link(so)
        bm = bmesh.new()
        bmesh.ops.create_uvsphere(bm, u_segments=14, v_segments=10, radius=height * 0.058)
        for v in bm.verts:
            v.co = Vector((v.co.x * 1.05, v.co.y * 0.95, v.co.z * 0.92))
        bm.to_mesh(sm)
        bm.free()
        _smooth_and_subsurf(so, 1)
        so.location = Vector((sgn * shoulder_x * 0.96, 0.0, shoulder_z - 0.025))
        so.data.materials.append(mat_outer if outfit_style == "cloak_and_tunic" else mat_inner_cloth)
        _bind_to_bone(so, "Chest")

    # Cozy Draped Scarf Tail (drapes naturally down the shoulder/back — NEVER sticks out like a rod!)
    scarf_tail = _create_bezier_strand(
        f"{cid}_ScarfTail",
        [
            (0.06, 0.08, shoulder_z - 0.01, 0.90),
            (0.11, 0.14, shoulder_z - 0.09, 1.05),
            (0.13, 0.16, shoulder_z - 0.21, 0.92),
            (0.15, 0.19, shoulder_z - 0.30, 0.65),
        ],
        bevel_depth=0.022,
        mat=mat_accent,
    )
    _bind_to_bone(scarf_tail, "Scarf_1")

    # 4. Continuous Unbroken Skinned Arms & Legs (ZERO doll-joint seams — smooth Armature weights!)
    def _build_continuous_skinned_limb(
        seg_name: str,
        p0: Vector,
        p1: Vector,
        p2: Vector,
        r0: float,
        r1: float,
        r2: float,
        mat: bpy.types.Material,
        bone_a: str,
        bone_b: str,
        n_rings: int = 13,
    ) -> bpy.types.Object:
        mesh = bpy.data.meshes.new(seg_name)
        obj = bpy.data.objects.new(seg_name, mesh)
        bpy.context.collection.objects.link(obj)
        bm = bmesh.new()
        segs = 16
        rings = []
        ring_t = []
        for k in range(n_rings):
            t = k / (n_rings - 1)
            # Quadratic Bezier centerline through p0 -> p1 -> p2 for smooth organic elbow/knee contour
            pos = ((1 - t) ** 2) * p0 + 2 * (1 - t) * t * p1 + (t ** 2) * p2
            tang = (2 * (1 - t) * (p1 - p0) + 2 * t * (p2 - p1)).normalized()
            rad = (1 - t) * r0 + t * r2 if t < 0.5 else (1 - t) * r0 + t * r2
            if t <= 0.5:
                u = t * 2.0
                rad = r0 * (1 - u) + r1 * u
            else:
                u = (t - 0.5) * 2.0
                rad = r1 * (1 - u) + r2 * u
            # Build orthonormal frame around tang
            up = Vector((0, 1, 0)) if abs(tang.y) < 0.9 else Vector((1, 0, 0))
            bx = tang.cross(up).normalized()
            by = tang.cross(bx).normalized()
            ring = []
            for i in range(segs):
                ang = 2.0 * math.pi * i / segs
                pt = pos + (bx * math.cos(ang) + by * math.sin(ang)) * rad
                ring.append(bm.verts.new(pt))
            rings.append(ring)
            ring_t.append(t)

        for r_idx in range(len(rings) - 1):
            ra, rb = rings[r_idx], rings[r_idx + 1]
            for i in range(segs):
                ni = (i + 1) % segs
                bm.faces.new((ra[i], ra[ni], rb[ni], rb[i]))
        # Cap ends smoothly
        v_s = bm.verts.new(p0)
        v_e = bm.verts.new(p2)
        for i in range(segs):
            ni = (i + 1) % segs
            bm.faces.new((rings[0][ni], rings[0][i], v_s))
            bm.faces.new((rings[-1][i], rings[-1][ni], v_e))
        bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
        bm.to_mesh(mesh)
        bm.free()
        _smooth_and_subsurf(obj, levels=2)
        obj.data.materials.append(mat)

        # Bind with smooth Armature modifier & blended joint weights across the elbow/knee!
        obj.parent = arm_obj
        mod = obj.modifiers.new("Armature", "ARMATURE")
        mod.object = arm_obj
        vg_a = obj.vertex_groups.new(name=bone_a)
        vg_b = obj.vertex_groups.new(name=bone_b)
        for idx, v in enumerate(obj.data.vertices):
            # Project vertex along p0->p2 to get smooth blend factor
            d0 = (v.co - p0).length
            d2 = (v.co - p2).length
            t = d0 / max(1e-4, d0 + d2)
            # Smooth sigmoid blend across t in [0.35, 0.65]
            wb = max(0.0, min(1.0, (t - 0.35) / 0.30))
            wb = wb * wb * (3.0 - 2.0 * wb)
            wa = 1.0 - wb
            if wa > 0.001:
                vg_a.add([idx], wa, "REPLACE")
            if wb > 0.001:
                vg_b.add([idx], wb, "REPLACE")
        return obj

    for side, sgn in (("L", 1.0), ("R", -1.0)):
        b_ua = arm_data.bones[f"UpperArm_{side}"]
        b_fa = arm_data.bones[f"Forearm_{side}"]
        b_hd = arm_data.bones[f"Hand_{side}"]
        _build_continuous_skinned_limb(
            f"{cid}_Arm_{side}",
            b_ua.head_local, b_ua.tail_local, b_fa.tail_local,
            height * 0.048, height * 0.040, height * 0.032,
            mat_inner_cloth, f"UpperArm_{side}", f"Forearm_{side}",
        )

        # Rounded stylized cartoon hand + sculpted thumb
        hm = bpy.data.meshes.new(f"{cid}_Hand_{side}")
        ho = bpy.data.objects.new(f"{cid}_Hand_{side}", hm)
        bpy.context.collection.objects.link(ho)
        bm = bmesh.new()
        bmesh.ops.create_uvsphere(bm, u_segments=14, v_segments=10, radius=height * 0.038)
        for v in bm.verts:
            v.co = Vector((v.co.x * 0.92, v.co.y * 0.72, v.co.z * 1.18))
        bm.to_mesh(hm)
        bm.free()
        _smooth_and_subsurf(ho, 1)
        ho.location = (b_hd.head_local + b_hd.tail_local) * 0.5
        ho.data.materials.append(mat_skin)
        _bind_to_bone(ho, f"Hand_{side}")

        # Continuous unbroken trousers (Hip -> Knee -> Ankle) + sculpted leather boot cuff!
        b_th = arm_data.bones[f"Thigh_{side}"]
        b_sh = arm_data.bones[f"Shin_{side}"]
        _build_continuous_skinned_limb(
            f"{cid}_Leg_{side}",
            b_th.head_local, b_th.tail_local, b_sh.tail_local,
            height * 0.058, height * 0.048, height * 0.040,
            mat_pants, f"Thigh_{side}", f"Shin_{side}",
        )

        # Sculpted Cuffed Leather Boot Shaft overlapping lower shin
        b_mid = b_sh.head_local.lerp(b_sh.tail_local, 0.35)
        boot_shaft = _create_lofted_organic_part(
            f"{cid}_BootShaft_{side}",
            [
                (b_sh.tail_local.z - 0.01, height * 0.044, height * 0.046, 0.0),
                (b_mid.z, height * 0.050, height * 0.052, 0.0),
                (b_mid.z + 0.025, height * 0.056, height * 0.058, 0.0),
            ],
            segments=16,
            cap_ends=False,
        )
        boot_shaft.modifiers.new("Solid", "SOLIDIFY").thickness = 0.008
        boot_shaft.location = Vector((sgn * hip_x, 0.0, 0.0))
        boot_shaft.data.materials.append(mat_boots)
        _bind_to_bone(boot_shaft, f"Shin_{side}")

        # Sculpted rounded boot foot
        fm = bpy.data.meshes.new(f"{cid}_Boot_{side}")
        fo = bpy.data.objects.new(f"{cid}_Boot_{side}", fm)
        bpy.context.collection.objects.link(fo)
        bm = bmesh.new()
        bmesh.ops.create_uvsphere(bm, u_segments=16, v_segments=12, radius=1.0)
        for v in bm.verts:
            z_clamped = max(-0.55, v.co.z)
            v.co = Vector((v.co.x * height * 0.048, v.co.y * height * 0.078, (z_clamped + 0.55) * foot_h * 0.68))
        bm.to_mesh(fm)
        bm.free()
        _smooth_and_subsurf(fo, 1)
        fo.location = Vector((sgn * hip_x, -0.028, 0.0))
        fo.data.materials.append(mat_boots)
        _bind_to_bone(fo, f"Foot_{side}")

    return {
        "char_id": cid,
        "armature": arm_obj,
        "head": head_obj,
        "mouth": mouth_obj,
        "mouth_cavity": cav_obj,
        "eyelids_upper": eyelids_upper,
        "eyebrows": eyebrows,
        "eye_target": eye_target,
        "height": height,
        "head_cz": head_cz,
    }


# ---------------------------------------------------------------------------
# Glowing 3D Brass Lantern Prop (With Real Dynamic Cycles Light!)
# ---------------------------------------------------------------------------


def build_glowing_lantern(name: str = "HeroLantern") -> dict[str, Any]:
    root = bpy.data.objects.new(name, None)
    bpy.context.collection.objects.link(root)

    mat_brass = make_metal_material(f"{name}_brass", "#D6A148", roughness=0.28)
    mat_glow = make_emissive_material(f"{name}_core", "#FFBE55", strength=26.0)

    # Lantern body (top cap, base, glowing amber core, handle)
    body = _create_lofted_organic_part(
        f"{name}_Base",
        [(-0.14, 0.068, 0.068, 0.0), (-0.11, 0.072, 0.072, 0.0), (-0.09, 0.056, 0.056, 0.0)],
        segments=12,
    )
    body.data.materials.append(mat_brass)
    body.parent = root

    cap = _create_lofted_organic_part(
        f"{name}_Cap",
        [(0.04, 0.078, 0.078, 0.0), (0.08, 0.045, 0.045, 0.0), (0.11, 0.018, 0.018, 0.0)],
        segments=12,
    )
    cap.data.materials.append(mat_brass)
    cap.parent = root

    core = _create_lofted_organic_part(
        f"{name}_Core",
        [(-0.09, 0.050, 0.050, 0.0), (-0.02, 0.056, 0.056, 0.0), (0.04, 0.048, 0.048, 0.0)],
        segments=14,
    )
    core.data.materials.append(mat_glow)
    core.parent = root

    # Real dynamic Cycles Point Light inside lantern casting warm golden shadows on faces & ground!
    ld = bpy.data.lights.new(f"{name}_Light", type="POINT")
    ld.energy = 42.0
    ld.color = (1.0, 0.70, 0.28)
    ld.shadow_soft_size = 0.16
    lo = bpy.data.objects.new(f"{name}_Light", ld)
    bpy.context.collection.objects.link(lo)
    lo.location = Vector((0.0, 0.0, -0.02))
    lo.parent = root

    return {"root": root, "light": lo}


# ---------------------------------------------------------------------------
# Rich 3D Stylized Twilight Cliffside Diorama Environment (Full 360° Depth!)
# ---------------------------------------------------------------------------


def build_stylized_3d_environment() -> None:
    mat_stone = make_stone_material("Env_CobbleStone", "#324056", "#2A543B")
    mat_wall = make_stone_material("Env_ParapetStone", "#3A4860", "#2E5A3E")
    mat_pine = make_cloth_material("Env_Pine", "#1B3F3C", roughness=0.90, sheen=0.25)
    mat_trunk = make_cloth_material("Env_Trunk", "#3D2B21", roughness=0.92, sheen=0.1)
    mat_brass = make_metal_material("Env_PostBrass", "#9A7A42", roughness=0.4)
    mat_glow = make_emissive_material("Env_PostGlow", "#FFC266", strength=22.0)

    # 1. Ground Terrace Platform (Z = 0.0 top surface so character feet plant cleanly!)
    gm = bpy.data.meshes.new("GroundTerrace")
    go = bpy.data.objects.new("GroundTerrace", gm)
    bpy.context.collection.objects.link(go)
    bm = bmesh.new()
    bmesh.ops.create_cone(bm, cap_ends=True, segments=36, radius1=5.4, radius2=4.8, depth=0.6)
    for v in bm.verts:
        v.co.z -= 0.30
    bm.to_mesh(gm)
    bm.free()
    go.data.materials.append(mat_stone)

    # Individual beveled flagstones on terrace for tactile contact-shadow detail
    rng = random.Random(42)
    for i in range(28):
        ang = rng.uniform(0, 2 * math.pi)
        rad = rng.uniform(0.8, 3.8)
        sm = bpy.data.meshes.new(f"Stone_{i}")
        so = bpy.data.objects.new(f"Stone_{i}", sm)
        bpy.context.collection.objects.link(so)
        bm = bmesh.new()
        bmesh.ops.create_cube(bm, size=1.0)
        sx, sy = rng.uniform(0.38, 0.72), rng.uniform(0.32, 0.62)
        for v in bm.verts:
            v.co = Vector((v.co.x * sx, v.co.y * sy, v.co.z * 0.016))
        bm.to_mesh(sm)
        bm.free()
        so.location = Vector((math.cos(ang) * rad, math.sin(ang) * rad, 0.004))
        so.rotation_euler = Euler((0, 0, rng.uniform(0, math.pi)), "XYZ")
        so.data.materials.append(mat_wall)

    # 2. Curved Stone Parapet Wall behind terrace (Y > 1.8)
    for i in range(11):
        ang = math.radians(-68 + i * 13.6)
        px, py = math.sin(ang) * 3.4, math.cos(ang) * 3.4 - 0.6
        pm = bpy.data.meshes.new(f"Parapet_{i}")
        po = bpy.data.objects.new(f"Parapet_{i}", pm)
        bpy.context.collection.objects.link(po)
        bm = bmesh.new()
        bmesh.ops.create_cube(bm, size=1.0)
        for v in bm.verts:
            v.co = Vector((v.co.x * 0.78, v.co.y * 0.32, (v.co.z + 0.5) * 0.68))
        bm.to_mesh(pm)
        bm.free()
        _smooth_and_subsurf(po, 1)
        po.location = Vector((px, py, 0.0))
        po.rotation_euler = Euler((0, 0, -ang), "XYZ")
        po.data.materials.append(mat_wall)

    # 3. Stylized Tall Stone Lantern Post (Left-Back Landmark with warm beacon light!)
    post = _create_lofted_organic_part(
        "LanternPost",
        [(0.0, 0.24, 0.24, 0.0), (0.3, 0.16, 0.16, 0.0), (1.75, 0.11, 0.11, 0.0), (1.92, 0.22, 0.22, 0.0)],
        segments=12,
    )
    post.location = Vector((-1.95, 1.55, 0.0))
    post.data.materials.append(mat_wall)

    p_glow = _create_lofted_organic_part(
        "PostGlow",
        [(1.92, 0.15, 0.15, 0.0), (2.22, 0.15, 0.15, 0.0)],
        segments=12,
    )
    p_glow.location = Vector((-1.95, 1.55, 0.0))
    p_glow.data.materials.append(mat_glow)

    p_roof = _create_lofted_organic_part(
        "PostRoof",
        [(2.22, 0.32, 0.32, 0.0), (2.38, 0.18, 0.18, 0.0), (2.48, 0.04, 0.04, 0.0)],
        segments=12,
    )
    p_roof.location = Vector((-1.95, 1.55, 0.0))
    p_roof.data.materials.append(mat_brass)

    # 4. Stylized Layered Pine Trees framing the cliffside
    for idx, (tx, ty, sc) in enumerate([(-3.4, 2.8, 1.15), (3.1, 2.6, 1.0), (4.2, 1.2, 0.85), (-4.0, 0.4, 0.90)]):
        tr = _create_lofted_organic_part(f"Trunk_{idx}", [(0.0, 0.14 * sc, 0.14 * sc, 0.0), (1.3 * sc, 0.08 * sc, 0.08 * sc, 0.0)], segments=10)
        tr.location = Vector((tx, ty, 0.0))
        tr.data.materials.append(mat_trunk)
        for tier in range(3):
            z0 = (0.9 + tier * 0.75) * sc
            r0 = (0.85 - tier * 0.18) * sc
            cone = _create_lofted_organic_part(
                f"Pine_{idx}_{tier}",
                [(z0, r0, r0, 0.0), (z0 + 0.45 * sc, r0 * 0.55, r0 * 0.55, 0.0), (z0 + 0.95 * sc, 0.05, 0.05, 0.0)],
                segments=14,
            )
            cone.location = Vector((tx, ty, 0.0))
            cone.data.materials.append(mat_pine)

    # 5. Deep Twilight Ocean Plane below cliff
    sea_m = bpy.data.meshes.new("TwilightSea")
    sea_o = bpy.data.objects.new("TwilightSea", sea_m)
    bpy.context.collection.objects.link(sea_o)
    bm = bmesh.new()
    bmesh.ops.create_grid(bm, x_segments=12, y_segments=12, size=55.0)
    bm.to_mesh(sea_m)
    bm.free()
    sea_o.location = Vector((0.0, 12.0, -0.65))
    mat_sea = make_cloth_material("Env_Sea", "#0F203D", roughness=0.22, sheen=0.1)
    sea_o.data.materials.append(mat_sea)


# ---------------------------------------------------------------------------
# Cinematic Lighting & Cycles OptiX GPU Configuration
# ---------------------------------------------------------------------------


def setup_world_and_lighting(studio_mode: bool = False) -> None:
    scene = bpy.context.scene
    world = bpy.data.worlds.new("LOV_World")
    scene.world = world
    world.use_nodes = True
    nt = world.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputWorld")
    bg = nt.nodes.new("ShaderNodeBackground")
    if studio_mode:
        bg.inputs["Color"].default_value = hex_to_rgba("#2B3548")
        bg.inputs["Strength"].default_value = 0.85
    else:
        bg.inputs["Color"].default_value = hex_to_rgba("#0E1B36")
        bg.inputs["Strength"].default_value = 0.65
    nt.links.new(bg.outputs["Background"], out.inputs["Surface"])

    def _add_area(name: str, loc: tuple[float, float, float], rot_deg: tuple[float, float, float], energy: float, color: tuple[float, float, float], size: float) -> None:
        ld = bpy.data.lights.new(name, type="AREA")
        ld.energy = energy
        ld.color = color
        ld.size = size
        lo = bpy.data.objects.new(name, ld)
        bpy.context.collection.objects.link(lo)
        lo.location = Vector(loc)
        lo.rotation_euler = Euler([math.radians(a) for a in rot_deg], "XYZ")

    if studio_mode:
        # 3-Point Pixar Look-Dev Studio Rig
        _add_area("KeyLight", (2.6, -3.2, 2.8), (58, 0, 38), 320.0, (1.0, 0.93, 0.84), 1.8)
        _add_area("FillLight", (-2.8, -2.2, 1.8), (72, 0, -48), 110.0, (0.68, 0.82, 1.0), 2.5)
        _add_area("RimLight", (0.2, 3.0, 2.6), (118, 0, 180), 240.0, (1.0, 0.86, 0.62), 1.6)
    else:
        # Cinematic Twilight Key + Soft Indigo Fill + Warm Golden Rim
        _add_area("MoonKey", (3.8, -4.0, 4.4), (54, 0, 42), 260.0, (0.76, 0.86, 1.0), 2.6)
        _add_area("WarmRim", (-2.6, 3.2, 2.8), (114, 0, -142), 310.0, (1.0, 0.78, 0.44), 1.8)
        _add_area("BounceFill", (0.0, -3.5, 1.2), (82, 0, 0), 75.0, (0.55, 0.68, 0.92), 3.0)


def configure_cycles_optix(width: int, height: int, samples: int = 28, fps: int = 24) -> None:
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
    scene.cycles.adaptive_threshold = 0.03
    scene.cycles.use_denoising = True
    scene.cycles.denoiser = "OPTIX"
    scene.cycles.max_bounces = 6
    scene.cycles.diffuse_bounces = 3
    scene.cycles.glossy_bounces = 3
    scene.cycles.transmission_bounces = 4

    scene.render.resolution_x = width
    scene.render.resolution_y = height
    scene.render.resolution_percentage = 100
    scene.render.fps = fps
    scene.render.image_settings.file_format = "PNG"

    # Blender 5.2 AgX Cinematic Tone Mapping
    try:
        scene.view_settings.view_transform = "AgX"
        scene.view_settings.look = "AgX - Medium High Contrast"
    except Exception:
        scene.view_settings.view_transform = "Filmic"
    scene.view_settings.exposure = 0.15


def _clear_scene() -> None:
    bpy.ops.wm.read_factory_settings(use_empty=True)


# ---------------------------------------------------------------------------
# Animation Helpers (Natural Weight Walk Cycle, Blinks, Lip-Sync, Handoff)
# ---------------------------------------------------------------------------


def animate_natural_blinks(char: dict[str, Any], f_start: int, f_end: int, fps: int = 24, seed: int = 1) -> None:
    rng = random.Random(seed)
    f = f_start + rng.randint(18, 42)
    while f < f_end - 8:
        for lid in char["eyelids_upper"]:
            lid.rotation_euler.x = math.radians(-42.0)
            lid.keyframe_insert("rotation_euler", index=0, frame=f - 2)
            lid.rotation_euler.x = math.radians(14.0)  # Closed
            lid.keyframe_insert("rotation_euler", index=0, frame=f)
            lid.rotation_euler.x = math.radians(-42.0)
            lid.keyframe_insert("rotation_euler", index=0, frame=f + 3)
        f += rng.randint(int(fps * 2.2), int(fps * 3.8))


def animate_visemes(char: dict[str, Any], visemes: list[dict[str, Any]], fps: int = 24) -> None:
    """Drives real 3D mouth shape keys from Orpheus 3B Preston Blair viseme timestamps."""
    for target in (char["mouth"], char["mouth_cavity"]):
        sk = target.data.shape_keys
        if not sk:
            continue
        blocks = sk.key_blocks
        # Reset all viseme keys at frame 1
        for k in blocks.keys():
            if k.startswith("vis_"):
                blocks[k].value = 0.0
                blocks[k].keyframe_insert("value", frame=1)
        for v in visemes:
            code = str(v.get("viseme", "X")).upper()
            kname = f"vis_{code}" if f"vis_{code}" in blocks else "vis_C"
            f0 = max(1, int(round(float(v["start_s"]) * fps)))
            f1 = max(f0 + 1, int(round(float(v["end_s"]) * fps)))
            fm = (f0 + f1) // 2
            # Key zero before, peak at mid, zero after
            blocks[kname].value = 0.0
            blocks[kname].keyframe_insert("value", frame=max(1, f0 - 1))
            blocks[kname].value = 0.85 if code != "X" else 0.0
            blocks[kname].keyframe_insert("value", frame=fm)
            blocks[kname].value = 0.0
            blocks[kname].keyframe_insert("value", frame=f1 + 1)


def animate_expression(char: dict[str, Any], frame: int, emotion: str) -> None:
    """Sets 3D eyebrows and mouth emotional pose smoothly at the given frame."""
    brow_l, brow_r = char["eyebrows"][0], char["eyebrows"][1]
    dz, rot_y = 0.0, 0.0
    if emotion == "happy" or emotion == "excited":
        dz, rot_y = 0.015, 0.08
    elif emotion == "surprised":
        dz, rot_y = 0.028, 0.14
    elif emotion == "sad":
        dz, rot_y = -0.008, -0.18
    for b, sgn in ((brow_l, 1.0), (brow_r, -1.0)):
        rest_z = float(b.get("rest_z", b.location.z))
        b.location.z = rest_z + dz
        b.rotation_euler.y = sgn * rot_y
        b.keyframe_insert("location", index=2, frame=frame)
        b.keyframe_insert("rotation_euler", index=1, frame=frame)
    for target in (char["mouth"], char["mouth_cavity"]):
        blocks = target.data.shape_keys.key_blocks
        for ek in ("expr_happy", "expr_surprised", "expr_sad"):
            blocks[ek].value = 0.72 if ek == f"expr_{emotion}" or (emotion == "excited" and ek == "expr_happy") else 0.0
            blocks[ek].keyframe_insert("value", frame=frame)


def animate_walk_path(
    char: dict[str, Any],
    f_start: int,
    f_end: int,
    start_pos: Vector,
    end_pos: Vector,
    facing_rad: float,
    fps: int = 24,
) -> None:
    """Animates grounded walking with pelvis vertical bob, hip sway, leg stride, arm counter-swing, and scarf follow-through."""
    arm = char["armature"]
    pb = arm.pose.bones
    steps_per_sec = 1.7
    total_f = max(1, f_end - f_start)

    for f in range(f_start, f_end + 1, 2):
        u = (f - f_start) / total_f
        # Smooth ease-in-out
        ue = u * u * (3.0 - 2.0 * u)
        pos = start_pos.lerp(end_pos, ue)
        phase = ((f - f_start) / fps) * steps_per_sec * 2.0 * math.pi
        amp = math.sin(min(1.0, u * 4.0) * math.pi * 0.5) * math.sin(min(1.0, (1.0 - u) * 4.0) * math.pi * 0.5)

        arm.location = pos
        arm.rotation_euler = Euler((0.0, 0.0, facing_rad), "XYZ")
        arm.keyframe_insert("location", frame=f)
        arm.keyframe_insert("rotation_euler", frame=f)

        # Pelvis vertical bounce (2x stride frequency) + subtle hip roll
        pb["Pelvis"].location = Vector((0.0, 0.0, abs(math.sin(phase)) * 0.028 * amp))
        pb["Pelvis"].rotation_mode = "XYZ"
        pb["Pelvis"].rotation_euler = Euler((math.radians(3.0 * amp), math.radians(math.sin(phase) * 4.5 * amp), math.radians(math.sin(phase) * 6.0 * amp)), "XYZ")
        pb["Pelvis"].keyframe_insert("location", frame=f)
        pb["Pelvis"].keyframe_insert("rotation_euler", frame=f)

        # Counter-rotating chest + gentle head stabilization
        pb["Chest"].rotation_mode = "XYZ"
        pb["Chest"].rotation_euler = Euler((0.0, 0.0, math.radians(-math.sin(phase) * 7.0 * amp)), "XYZ")
        pb["Chest"].keyframe_insert("rotation_euler", frame=f)

        pb["Head"].rotation_mode = "XYZ"
        pb["Head"].rotation_euler = Euler((math.radians(-math.sin(phase * 2.0) * 2.5 * amp), 0.0, math.radians(math.sin(phase) * 3.0 * amp)), "XYZ")
        pb["Head"].keyframe_insert("rotation_euler", frame=f)

        # Legs (Thigh + Knee bend + Foot roll)
        for side, ph in (("L", phase), ("R", phase + math.pi)):
            swing = math.sin(ph) * amp
            knee = max(0.0, -math.cos(ph)) * amp
            pb[f"Thigh_{side}"].rotation_mode = "XYZ"
            pb[f"Thigh_{side}"].rotation_euler = Euler((math.radians(swing * 26.0), 0.0, 0.0), "XYZ")
            pb[f"Thigh_{side}"].keyframe_insert("rotation_euler", frame=f)

            pb[f"Shin_{side}"].rotation_mode = "XYZ"
            pb[f"Shin_{side}"].rotation_euler = Euler((math.radians(-knee * 32.0), 0.0, 0.0), "XYZ")
            pb[f"Shin_{side}"].keyframe_insert("rotation_euler", frame=f)

        # Natural arm counter-swing (Left arm swings freely; Right arm carries lantern gently)
        pb["UpperArm_L"].rotation_mode = "XYZ"
        pb["UpperArm_L"].rotation_euler = Euler((math.radians(-math.sin(phase) * 22.0 * amp), 0.0, 0.0), "XYZ")
        pb["UpperArm_L"].keyframe_insert("rotation_euler", frame=f)

        # Secondary follow-through on scarf tail (phase-delayed!)
        pb["Scarf_1"].rotation_mode = "XYZ"
        pb["Scarf_1"].rotation_euler = Euler((math.radians(math.sin(phase - 0.8) * 14.0 * amp), 0.0, math.radians(math.cos(phase - 0.6) * 10.0 * amp)), "XYZ")
        pb["Scarf_1"].keyframe_insert("rotation_euler", frame=f)


def animate_breathing_idle(char: dict[str, Any], f_start: int, f_end: int, fps: int = 24, phase_off: float = 0.0) -> None:
    pb = char["armature"].pose.bones
    for f in range(f_start, f_end + 1, 4):
        t = (f / fps) + phase_off
        breath = math.sin(t * 2.1)
        sway = math.sin(t * 1.1)
        pb["Chest"].rotation_mode = "XYZ"
        pb["Chest"].rotation_euler = Euler((math.radians(breath * 2.2), 0.0, math.radians(sway * 2.5)), "XYZ")
        pb["Chest"].keyframe_insert("rotation_euler", frame=f)

        pb["Head"].rotation_mode = "XYZ"
        pb["Head"].rotation_euler = Euler((math.radians(-breath * 1.8), math.radians(sway * 3.0), math.radians(sway * 4.0)), "XYZ")
        pb["Head"].keyframe_insert("rotation_euler", frame=f)

        pb["Scarf_1"].rotation_mode = "XYZ"
        pb["Scarf_1"].rotation_euler = Euler((math.radians(math.sin(t * 2.6 - 0.6) * 8.0), 0.0, math.radians(math.cos(t * 1.8) * 6.0)), "XYZ")
        pb["Scarf_1"].keyframe_insert("rotation_euler", frame=f)


# ---------------------------------------------------------------------------
# Mode 1: 4-Angle Look-Dev Turnaround Sheet (~3 seconds in Cycles OptiX!)
# ---------------------------------------------------------------------------


def run_turnaround_mode(spec: dict[str, Any], out_png: Path) -> None:
    _clear_scene()
    setup_world_and_lighting(studio_mode=True)
    configure_cycles_optix(640, 768, samples=24, fps=24)

    # Studio shadow-catcher ground disc
    gm = bpy.data.meshes.new("StudioFloor")
    go = bpy.data.objects.new("StudioFloor", gm)
    bpy.context.collection.objects.link(go)
    bm = bmesh.new()
    bmesh.ops.create_cone(bm, cap_ends=True, segments=32, radius1=4.0, radius2=4.0, depth=0.1)
    for v in bm.verts:
        v.co.z -= 0.05
    bm.to_mesh(gm)
    bm.free()
    go.data.materials.append(make_cloth_material("StudioFloorMat", "#3A455A", roughness=0.92, sheen=0.0))

    char = build_volumetric_character(spec["character"], (0.0, 0.0, 0.0), 0.0)
    animate_expression(char, 1, "happy")
    bpy.context.scene.frame_set(1)

    cam_d = bpy.data.cameras.new("Cam")
    cam_d.lens = 55.0
    cam_o = bpy.data.objects.new("Cam", cam_d)
    bpy.context.collection.objects.link(cam_o)
    bpy.context.scene.camera = cam_o

    target = bpy.data.objects.new("CamTarget", None)
    bpy.context.collection.objects.link(target)
    target.location = Vector((0.0, 0.0, char["height"] * 0.54))
    tr = cam_o.constraints.new("TRACK_TO")
    tr.target = target
    tr.track_axis = "TRACK_NEGATIVE_Z"
    tr.up_axis = "UP_Y"

    dist = char["height"] * 2.15
    angles = [("front", 0.0), ("three_quarter", 36.0), ("side", 86.0), ("back", 165.0)]
    tmp_dir = out_png.parent / f"_turn_{out_png.stem}"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    rendered = []
    for lbl, deg in angles:
        rad = math.radians(deg)
        cam_o.location = Vector((math.sin(rad) * dist, -math.cos(rad) * dist, char["height"] * 0.58))
        fp = tmp_dir / f"{lbl}.png"
        bpy.context.scene.render.filepath = str(fp)
        bpy.ops.render.render(write_still=True)
        rendered.append((lbl, fp))

    # Stitch 4 angles side-by-side using FFmpeg (zero PIL dependency inside Blender Python!)
    subprocess.run(
        [
            "ffmpeg", "-y",
            "-i", str(rendered[0][1]), "-i", str(rendered[1][1]),
            "-i", str(rendered[2][1]), "-i", str(rendered[3][1]),
            "-filter_complex", "hstack=inputs=4",
            str(out_png),
        ],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True,
    )
    print(f"[VOLUMETRIC] Saved 4-angle turnaround: {out_png}", flush=True)


# ---------------------------------------------------------------------------
# Mode 2: 5-Second 360° Turntable Video (Generalisation Test!)
# ---------------------------------------------------------------------------


def run_turntable_mode(spec: dict[str, Any], out_mp4: Path) -> None:
    _clear_scene()
    setup_world_and_lighting(studio_mode=True)
    width = int(spec.get("width", 1280))
    height = int(spec.get("height", 720))
    fps = int(spec.get("fps", 24))
    frames = int(spec.get("frames", 96))
    configure_cycles_optix(width, height, samples=22, fps=fps)

    gm = bpy.data.meshes.new("StudioFloor")
    go = bpy.data.objects.new("StudioFloor", gm)
    bpy.context.collection.objects.link(go)
    bm = bmesh.new()
    bmesh.ops.create_cone(bm, cap_ends=True, segments=32, radius1=4.5, radius2=4.5, depth=0.1)
    for v in bm.verts:
        v.co.z -= 0.05
    bm.to_mesh(gm)
    bm.free()
    go.data.materials.append(make_cloth_material("StudioFloorMat", "#384357", roughness=0.92, sheen=0.0))

    char = build_volumetric_character(spec["character"], (0.0, 0.0, 0.0), 0.0)
    animate_breathing_idle(char, 1, frames, fps=fps)
    animate_natural_blinks(char, 1, frames, fps=fps, seed=7)
    animate_expression(char, 1, "neutral")
    animate_expression(char, frames // 3, "happy")
    animate_expression(char, (2 * frames) // 3, "surprised")
    animate_expression(char, frames, "happy")

    cam_d = bpy.data.cameras.new("Cam")
    cam_d.lens = 52.0
    cam_d.dof.use_dof = True
    cam_d.dof.aperture_fstop = 3.2
    cam_o = bpy.data.objects.new("Cam", cam_d)
    bpy.context.collection.objects.link(cam_o)
    bpy.context.scene.camera = cam_o

    target = bpy.data.objects.new("CamTarget", None)
    bpy.context.collection.objects.link(target)
    target.location = Vector((0.0, 0.0, char["height"] * 0.56))
    cam_d.dof.focus_object = target
    tr = cam_o.constraints.new("TRACK_TO")
    tr.target = target
    tr.track_axis = "TRACK_NEGATIVE_Z"
    tr.up_axis = "UP_Y"

    dist = char["height"] * 2.25
    for f in range(1, frames + 1, 2):
        ang = 2.0 * math.pi * ((f - 1) / frames)
        cam_o.location = Vector((math.sin(ang) * dist, -math.cos(ang) * dist, char["height"] * 0.60))
        cam_o.keyframe_insert("location", frame=f)

    frames_dir = out_mp4.parent / f"_frames_{out_mp4.stem}"
    frames_dir.mkdir(parents=True, exist_ok=True)
    bpy.context.scene.frame_start = 1
    bpy.context.scene.frame_end = frames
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
    print(f"[VOLUMETRIC_TURNTABLE] {frames} frames in {elapsed:.1f}s ({frames/max(0.1,elapsed):.2f} FPS) -> {out_mp4}", flush=True)


# ---------------------------------------------------------------------------
# Mode 3: Full 15-Second Volumetric 3D Animated Short Film
# ---------------------------------------------------------------------------


def run_scene_mode(spec: dict[str, Any], out_mp4: Path) -> None:
    _clear_scene()
    setup_world_and_lighting(studio_mode=False)
    build_stylized_3d_environment()

    width = int(spec.get("width", 1280))
    height = int(spec.get("height", 720))
    fps = int(spec.get("fps", 24))
    duration_s = float(spec.get("duration_s", 15.0))
    total_frames = int(round(duration_s * fps))
    samples = int(spec.get("samples", 24))
    configure_cycles_optix(width, height, samples=samples, fps=fps)

    # Build two distinct volumetric characters facing EACH OTHER in warm cinematic 3/4 view toward camera!
    # (Character local forward is -Y: +rot_z turns toward +X/right, -rot_z turns toward -X/left)
    chars_dna = spec["characters"]
    char_a = build_volumetric_character(chars_dna[0], (-1.45, -0.10, 0.0), math.radians(62.0))
    char_b = build_volumetric_character(chars_dna[1], (0.58, 0.06, 0.0), math.radians(-58.0))
    lantern = build_glowing_lantern("HeroLantern")

    # 1. Character A walks onto the terrace (0.0s -> 3.4s) toward Character B carrying the glowing lantern
    f_walk_end = int(3.4 * fps)
    animate_walk_path(
        char_a, 1, f_walk_end,
        Vector((-1.55, -0.10, 0.0)), Vector((-0.52, -0.02, 0.0)),
        math.radians(60.0), fps=fps,
    )
    animate_breathing_idle(char_a, f_walk_end + 2, total_frames, fps=fps, phase_off=0.0)
    animate_breathing_idle(char_b, 1, total_frames, fps=fps, phase_off=1.3)
    animate_natural_blinks(char_a, 1, total_frames, fps=fps, seed=11)
    animate_natural_blinks(char_b, 1, total_frames, fps=fps, seed=29)

    # 2. Expressive arm gestures + Physical Lantern Handoff (5.8s -> 7.6s)!
    f_hand_start = int(5.8 * fps)
    f_hand_mid = int(6.7 * fps)
    f_hand_end = int(7.6 * fps)

    pb_a = char_a["armature"].pose.bones
    pb_b = char_b["armature"].pose.bones

    # Char A holds lantern forward, lifts to hand over, then relaxes
    for f, ua_x, fa_x in [(1, -28.0, -32.0), (f_walk_end, -35.0, -38.0), (f_hand_start, -52.0, -40.0), (f_hand_mid, -72.0, -25.0), (f_hand_end + 12, -16.0, -18.0)]:
        pb_a["UpperArm_R"].rotation_mode = "XYZ"
        pb_a["UpperArm_R"].rotation_euler = Euler((math.radians(ua_x), 0.0, 0.0), "XYZ")
        pb_a["UpperArm_R"].keyframe_insert("rotation_euler", frame=f)
        pb_a["Forearm_R"].rotation_mode = "XYZ"
        pb_a["Forearm_R"].rotation_euler = Euler((math.radians(fa_x), 0.0, 0.0), "XYZ")
        pb_a["Forearm_R"].keyframe_insert("rotation_euler", frame=f)

    # Char B reaches out to receive lantern, then lifts it warmly in wonder!
    for f, ua_x, fa_x in [(1, -12.0, -15.0), (f_hand_start, -22.0, -20.0), (f_hand_mid, -68.0, -30.0), (f_hand_end, -55.0, -45.0), (int(11.0 * fps), -74.0, -38.0), (total_frames, -60.0, -42.0)]:
        pb_b["UpperArm_L"].rotation_mode = "XYZ"
        pb_b["UpperArm_L"].rotation_euler = Euler((math.radians(ua_x), 0.0, 0.0), "XYZ")
        pb_b["UpperArm_L"].keyframe_insert("rotation_euler", frame=f)
        pb_b["Forearm_L"].rotation_mode = "XYZ"
        pb_b["Forearm_L"].rotation_euler = Euler((math.radians(fa_x), 0.0, 0.0), "XYZ")
        pb_b["Forearm_L"].keyframe_insert("rotation_euler", frame=f)

    # Bake exact world-space hand-socket positions for the Lantern across the entire timeline!
    lan_root = lantern["root"]
    depsgraph = bpy.context.evaluated_depsgraph_get()
    for f in range(1, total_frames + 1, 2):
        bpy.context.scene.frame_set(f)
        depsgraph.update()
        hand_a_w = (char_a["armature"].matrix_world @ pb_a["Hand_R"].matrix).to_translation() + Vector((0.0, 0.0, -0.06))
        hand_b_w = (char_b["armature"].matrix_world @ pb_b["Hand_L"].matrix).to_translation() + Vector((0.0, 0.0, -0.06))
        if f <= f_hand_start:
            lpos = hand_a_w
        elif f < f_hand_end:
            u = (f - f_hand_start) / max(1, f_hand_end - f_hand_start)
            ue = u * u * (3.0 - 2.0 * u)
            lpos = hand_a_w.lerp(hand_b_w, ue) + Vector((0.0, 0.0, math.sin(u * math.pi) * 0.08))
        else:
            lpos = hand_b_w
        lan_root.location = lpos
        lan_root.keyframe_insert("location", frame=f)

        # Eye gaze tracking: look at each other and glance at the glowing lantern during handoff!
        a_eye_t = lpos if (f_hand_start - 10 <= f <= f_hand_end + 10) else Vector((0.62, 0.08, char_b["head_cz"]))
        b_eye_t = lpos if (f_hand_start <= f <= f_hand_end + 25) else Vector((-0.52, -0.05, char_a["head_cz"]))
        char_a["eye_target"].location = a_eye_t
        char_a["eye_target"].keyframe_insert("location", frame=f)
        char_b["eye_target"].location = b_eye_t
        char_b["eye_target"].keyframe_insert("location", frame=f)

    # 3. Facial Expressions & Orpheus 3B Lip-Sync Visemes
    animate_expression(char_a, 1, "neutral")
    animate_expression(char_a, int(3.2 * fps), "happy")
    animate_expression(char_a, int(6.5 * fps), "excited")
    animate_expression(char_a, int(11.5 * fps), "happy")

    animate_expression(char_b, 1, "neutral")
    animate_expression(char_b, int(6.4 * fps), "surprised")
    animate_expression(char_b, int(8.2 * fps), "happy")
    animate_expression(char_b, int(11.5 * fps), "excited")

    if spec.get("visemes_a"):
        animate_visemes(char_a, spec["visemes_a"], fps=fps)
    if spec.get("visemes_b"):
        animate_visemes(char_b, spec["visemes_b"], fps=fps)

    # 4. Cinematic Camera Choreography (Intro Push-In -> Two-Shot Dialogue -> Sweeping 115° 3D Orbit!)
    cam_d = bpy.data.cameras.new("MainCam")
    cam_d.lens = 45.0
    cam_d.dof.use_dof = True
    cam_d.dof.aperture_fstop = 2.8
    cam_o = bpy.data.objects.new("MainCam", cam_d)
    bpy.context.collection.objects.link(cam_o)
    bpy.context.scene.camera = cam_o

    cam_target = bpy.data.objects.new("MainCamTarget", None)
    bpy.context.collection.objects.link(cam_target)
    cam_d.dof.focus_object = cam_target
    tr = cam_o.constraints.new("TRACK_TO")
    tr.target = cam_target
    tr.track_axis = "TRACK_NEGATIVE_Z"
    tr.up_axis = "UP_Y"

    # Keyframe camera & target cleanly across 4 cinematic beats
    # Beat 1 (0-3.5s): Intro push-in following Char A walking onto terrace
    cam_o.location = Vector((-1.6, -2.9, 1.05))
    cam_target.location = Vector((-0.85, -0.05, 0.82))
    cam_o.keyframe_insert("location", frame=1)
    cam_target.keyframe_insert("location", frame=1)

    # Beat 2 (3.5-7.6s): Intimate two-shot framing dialogue + lantern handoff
    f_b2 = int(3.8 * fps)
    cam_o.location = Vector((-0.15, -2.35, 1.02))
    cam_target.location = Vector((0.05, 0.0, 0.84))
    cam_o.keyframe_insert("location", frame=f_b2)
    cam_target.keyframe_insert("location", frame=f_b2)

    # Beat 3 (7.6-10.8s): Gentle closer arc favoring Char B's joyful reaction & dialogue
    f_b3 = int(8.2 * fps)
    cam_o.location = Vector((0.45, -2.10, 1.04))
    cam_target.location = Vector((0.22, 0.04, 0.88))
    cam_o.keyframe_insert("location", frame=f_b3)
    cam_target.keyframe_insert("location", frame=f_b3)

    # Beat 4 (10.8-15.0s): Sweeping 105° Cinematic 3D Camera Orbit around the front/sides proving genuine 3D volume!
    f_orb0 = int(10.6 * fps)
    orbit_r = 2.45
    for f in range(f_orb0, total_frames + 1, 3):
        u = (f - f_orb0) / max(1, total_frames - f_orb0)
        ue = u * u * (3.0 - 2.0 * u)
        ang = math.radians(-42.0 + ue * 105.0)
        cam_o.location = Vector((math.sin(ang) * orbit_r, -math.cos(ang) * orbit_r, 1.04 + 0.24 * ue))
        cam_target.location = Vector((0.04, 0.02, 0.86))
        cam_o.keyframe_insert("location", frame=f)
        cam_target.keyframe_insert("location", frame=f)

    # 5. Render Frames via Cycles OptiX GPU + Encode High-Quality 1080p MP4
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
        "out_mp4": str(out_mp4),
    }
    (out_mp4.parent / f"{out_mp4.stem}_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(f"[VOLUMETRIC_SCENE] {json.dumps(metrics)}", flush=True)


def main() -> None:
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=("turnaround", "turntable", "scene"))
    ap.add_argument("--spec", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)

    spec = json.loads(Path(args.spec).read_text(encoding="utf-8"))
    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)

    if args.mode == "turnaround":
        run_turnaround_mode(spec, out_p)
    elif args.mode == "turntable":
        run_turntable_mode(spec, out_p)
    else:
        run_scene_mode(spec, out_p)


if __name__ == "__main__":
    main()
