"""Autonomous Asset Compiler — turns any Gemma-designed AssetSpec into a validated vendor-neutral RigSpec.

Zero hardcoding to any specific character anatomy: works identically for bipedal historical
characters, sci-fi robots with antennae/thrusters, or underwater creatures with deformable fins/tentacles.
"""

from __future__ import annotations

import math

from lov_anim.schemas import (
    AssetSpec,
    BoneDef,
    IKConstraintDef,
    MeshBindingDef,
    PartGeometry,
    RigSpec,
)

# Default Preston Blair A-H + X viseme mouth SVG paths (centered around 0,0 in local mouth coords)
DEFAULT_VISEME_MOUTHS: dict[str, str] = {
    "X": "M -14 0 Q 0 3 14 0",
    "A": "M -15 0 Q 0 1 15 0",
    "B": "M -14 -2 Q 0 5 14 -2 Q 0 3 -14 -2 Z",
    "C": "M -14 -3 Q 0 10 14 -3 Q 0 -6 -14 -3 Z",
    "D": "M -16 -5 Q 0 18 16 -5 Q 0 -9 -16 -5 Z",
    "E": "M -12 -3 Q 0 12 12 -3 Q 0 -7 -12 -3 Z",
    "F": "M -13 -1 Q 0 4 13 -1",
    "G": "M -11 -4 Q 0 9 11 -4 Q 0 -6 -11 -4 Z",
    "H": "M -12 -2 Q 0 11 12 -2 Q 0 -5 -12 -2 Z",
}


def _generate_strip_mesh(part: PartGeometry, bone_id: str, parent_bone_id: str | None) -> MeshBindingDef:
    """Auto-generates a 4-segment deformable 2D quad strip mesh with smooth dual-bone skin weights."""
    bx, by, bw, bh = part.bounds
    segs = 4
    vertices: list[tuple[float, float]] = []
    uvs: list[tuple[float, float]] = []
    bone_weights: list[list[tuple[str, float]]] = []
    indices: list[int] = []

    for s in range(segs + 1):
        frac = s / segs
        y = by + bh * frac
        vertices.append((round(bx, 2), round(y, 2)))
        vertices.append((round(bx + bw, 2), round(y, 2)))
        uvs.append((0.0, round(frac, 4)))
        uvs.append((1.0, round(frac, 4)))

        if parent_bone_id:
            w_self = round(min(1.0, max(0.0, frac)), 3)
            w_parent = round(1.0 - w_self, 3)
            weights = [(bone_id, w_self), (parent_bone_id, w_parent)]
        else:
            weights = [(bone_id, 1.0)]
        bone_weights.append(weights)
        bone_weights.append(weights)

    for s in range(segs):
        r0 = s * 2
        r1 = (s + 1) * 2
        indices.extend([r0, r0 + 1, r1, r0 + 1, r1 + 1, r1])

    return MeshBindingDef(
        part_id=part.part_id,
        vertices=vertices,
        uvs=uvs,
        indices=indices,
        bone_weights=bone_weights,
    )


def compile_asset_to_rig(asset: AssetSpec) -> RigSpec:
    """Deterministically compiles an AssetSpec into a validated RigSpec with bones, IK, meshes, and visemes."""
    part_map = {p.part_id: p for p in asset.parts}
    root_bone_id = "root"

    bones: list[BoneDef] = [
        BoneDef(bone_id=root_bone_id, parent_id=None, x=0.0, y=0.0, length=40.0)
    ]
    mesh_bindings: list[MeshBindingDef] = []

    # Build hierarchical bone tree; convert world-space part pivots into parent-relative local offsets
    for p in asset.parts:
        parent_pid = p.parent_part_id if (p.parent_part_id in part_map and p.parent_part_id != p.part_id) else None
        parent_bid = parent_pid if parent_pid else root_bone_id
        px, py = p.pivot
        if parent_pid:
            ppx, ppy = part_map[parent_pid].pivot
            local_x, local_y = round(px - ppx, 2), round(py - ppy, 2)
        else:
            local_x, local_y = round(px, 2), round(py, 2)

        length = max(12.0, round(math.hypot(p.bounds[2], p.bounds[3]) * 0.55, 2))
        bones.append(
            BoneDef(
                bone_id=p.part_id,
                parent_id=parent_bid,
                x=local_x,
                y=local_y,
                length=length,
                secondary_sway=p.secondary_sway,
            )
        )
        if p.deformable:
            mesh_bindings.append(_generate_strip_mesh(p, p.part_id, parent_bid))

    bone_ids = {b.bone_id for b in bones}

    # Compile validated 2-bone IK constraints
    ik_constraints: list[IKConstraintDef] = []
    for chain in asset.ik_chains:
        c_bones = chain.get("bones") or []
        if len(c_bones) >= 2 and c_bones[0] in bone_ids and c_bones[1] in bone_ids:
            ik_constraints.append(
                IKConstraintDef(
                    name=str(chain.get("name") or f"ik_{c_bones[0]}"),
                    upper_bone=str(c_bones[0]),
                    lower_bone=str(c_bones[1]),
                    bend_direction=-1 if int(chain.get("bend_direction", 1)) < 0 else 1,
                    mix=float(chain.get("mix", 1.0)),
                )
            )

    # Merge any Gemma-supplied visemes over complete Preston Blair A-H + X fallback table
    visemes = dict(DEFAULT_VISEME_MOUTHS)
    for k, path_d in asset.viseme_mouths.items():
        ku = k.strip().upper()
        if ku in visemes and path_d.strip():
            visemes[ku] = path_d.strip()

    expressions = dict(asset.expressions)
    expressions.setdefault("neutral", {"eyebrow_offset": 0, "eye_scale_y": 1.0, "mouth_curve": 0.0})
    expressions.setdefault("happy", {"eyebrow_offset": -4, "eye_scale_y": 0.85, "mouth_curve": 0.8})
    expressions.setdefault("curious", {"eyebrow_offset": -6, "eye_scale_y": 1.12, "mouth_curve": 0.2})
    expressions.setdefault("worried", {"eyebrow_offset": 4, "eye_scale_y": 0.92, "mouth_curve": -0.6})

    return RigSpec(
        rig_id=f"rig_{asset.asset_id}",
        asset_id=asset.asset_id,
        version=asset.version,
        root_bone=root_bone_id,
        bones=bones,
        parts=sorted(asset.parts, key=lambda x: x.z_order),
        ik_constraints=ik_constraints,
        mesh_bindings=mesh_bindings,
        expressions=expressions,
        viseme_mouths=visemes,
    )
