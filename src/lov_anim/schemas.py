"""Five Core Pydantic Data Contracts for LOV Animation Studio.

Gemma 4 26B outputs strictly validated instances of these 5 contracts — never raw rendering code:
1. WorldSpec  : World rules, palette, contour style, lighting moods
2. AssetSpec  : Character, environment, and prop part definitions + joint anchors
3. RigSpec    : Vendor-neutral hierarchical bones, 2-bone IK, mesh skin weights, expressions, visemes
4. MotionSpec : Reusable and dynamically generated skeletal/acting primitives
5. ShotSpec   : Shot-level acting, camera, lighting, dialogue, visemes, parameterized GLSL FX, timing
"""

from __future__ import annotations

import re
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator, model_validator

_HEX_RE = re.compile(r"^#[0-9A-Fa-f]{6}$")


def _validate_hex(v: str) -> str:
    if not _HEX_RE.match(v):
        raise ValueError(f"Expected 6-digit hex color like #162C50, got {v!r}")
    return v.upper()


# ---------------------------------------------------------------------------
# 1. WorldSpec
# ---------------------------------------------------------------------------


class ColorPalette(BaseModel):
    primary: str = "#162C50"
    secondary: str = "#28625E"
    accent: str = "#FFD58B"
    highlight: str = "#FFF5BC"
    shadow_tint: str = "#101E36"
    outline_dark: str = "#1C1F2B"

    @field_validator("primary", "secondary", "accent", "highlight", "shadow_tint", "outline_dark")
    @classmethod
    def check_hex(cls, v: str) -> str:
        return _validate_hex(v)


class LightMoodPreset(BaseModel):
    name: str
    key_angle_deg: float = Field(default=35.0, ge=-180.0, le=180.0)
    key_color: str = "#FFD58B"
    key_intensity: float = Field(default=0.85, ge=0.0, le=2.0)
    ambient_color: str = "#28625E"
    ambient_intensity: float = Field(default=0.35, ge=0.0, le=1.5)
    rim_color: str = "#FFF5BC"
    rim_intensity: float = Field(default=0.4, ge=0.0, le=1.5)
    bloom_strength: float = Field(default=0.25, ge=0.0, le=1.5)
    shadow_opacity: float = Field(default=0.35, ge=0.0, le=0.95)

    @field_validator("key_color", "ambient_color", "rim_color")
    @classmethod
    def check_hex(cls, v: str) -> str:
        return _validate_hex(v)


class WorldSpec(BaseModel):
    world_id: str = Field(min_length=2, max_length=64)
    title: str
    genre: str = Field(description="e.g., sci-fi, fantasy, underwater, historical")
    art_direction: str
    palette: ColorPalette = Field(default_factory=ColorPalette)
    outer_contour_px: float = Field(default=5.0, ge=0.0, le=12.0)
    inner_contour_px: float = Field(default=2.2, ge=0.0, le=8.0)
    paper_grain: float = Field(default=0.08, ge=0.0, le=0.5)
    character_fps: Literal[12, 15, 24, 30] = 12
    render_fps: Literal[24, 30] = 30
    resolution: tuple[int, int] = (1920, 1080)
    light_moods: list[LightMoodPreset] = Field(default_factory=lambda: [LightMoodPreset(name="default")])
    environment_bible: dict[str, Any] = Field(
        default_factory=dict,
        description="Persistent spatial layout, landmarks, horizon, and camera coordinate presets per location",
    )
    color_profile: dict[str, Any] = Field(
        default_factory=dict,
        description="Canonical CIE-Lab scene lighting & colour management profile shared across all backends",
    )


# ---------------------------------------------------------------------------
# 2. AssetSpec
# ---------------------------------------------------------------------------


class PartGeometry(BaseModel):
    """A single visual part of a character, prop, or environment layer."""

    part_id: str = Field(min_length=1, max_length=64)
    parent_part_id: str | None = None
    z_order: int = 0
    pivot: tuple[float, float] = Field(
        default=(0.0, 0.0), description="Local attachment pivot (x, y) in character-space pixels"
    )
    svg_path: str = Field(
        default="", description="Custom cubic Bezier SVG path data (M/C/Q/Z) or compound SVG markup"
    )
    svg_markup: str = Field(
        default="", description="Optional rich inner SVG elements (paths, gradients, highlights) in local coords"
    )
    image_path: str | None = Field(
        default=None, description="Optional painted RGBA PNG path (Z-Image-Turbo + BiRefNet segmented part)"
    )
    image_size: tuple[int, int] | None = Field(
        default=None, description="(width, height) in pixels of the painted RGBA PNG part"
    )
    fill: str = "#78BA8A"
    stroke: str = "#1C1F2B"
    stroke_width: float = Field(default=4.5, ge=0.0, le=14.0)
    deformable: bool = Field(default=False, description="Enable mesh skinning/bend deformation")
    secondary_sway: float = Field(
        default=0.0, ge=0.0, le=1.0, description="Automatic follow-through sway amplitude (cloaks, fins, antennae)"
    )
    bounds: tuple[float, float, float, float] = Field(
        default=(-50.0, -50.0, 100.0, 100.0), description="(x, y, width, height) in local part coordinates"
    )

    @field_validator("fill", "stroke")
    @classmethod
    def check_hex(cls, v: str) -> str:
        return _validate_hex(v)


class AssetSpec(BaseModel):
    """Gemma-authored asset blueprint (character, environment, or prop) ready for RigCompiler."""

    asset_id: str = Field(min_length=2, max_length=64)
    version: str = "1.0.0"
    asset_type: Literal["character", "environment", "prop"]
    world_id: str
    description: str
    canvas_size: tuple[int, int] = (400, 600)
    parts: list[PartGeometry] = Field(min_length=1)
    ik_chains: list[dict[str, Any]] = Field(
        default_factory=list,
        description="Optional IK chain requests, e.g. [{'name': 'leg_l', 'bones': ['thigh_l', 'shin_l']}]",
    )
    expressions: dict[str, dict[str, Any]] = Field(
        default_factory=dict, description="Named facial expression overrides (happy, curious, worried, determined)"
    )
    viseme_mouths: dict[str, str] = Field(
        default_factory=dict, description="Preston Blair viseme keys (A-H, X) -> SVG path data"
    )
    parallax_depths: dict[str, float] = Field(
        default_factory=dict, description="For environment assets: part_id -> parallax multiplier (0.1..1.6)"
    )
    identity_bible: dict[str, Any] = Field(
        default_factory=dict,
        description="Canonical character model sheet metadata: reference_image, hair/costume lock, palette signature",
    )


# ---------------------------------------------------------------------------
# 3. RigSpec (Vendor-Neutral Runtime Contract)
# ---------------------------------------------------------------------------


class BoneDef(BaseModel):
    bone_id: str
    parent_id: str | None = None
    x: float = 0.0
    y: float = 0.0
    rotation_deg: float = 0.0
    scale_x: float = 1.0
    scale_y: float = 1.0
    length: float = Field(default=60.0, ge=1.0)
    secondary_sway: float = Field(default=0.0, ge=0.0, le=1.0)


class IKConstraintDef(BaseModel):
    name: str
    upper_bone: str
    lower_bone: str
    bend_direction: Literal[-1, 1] = 1
    mix: float = Field(default=1.0, ge=0.0, le=1.0)


class MeshBindingDef(BaseModel):
    """Deformable 2D mesh vertices & bone skin weights (compatible with PixiJS MeshSimple)."""

    part_id: str
    vertices: list[tuple[float, float]] = Field(default_factory=list)
    uvs: list[tuple[float, float]] = Field(default_factory=list)
    indices: list[int] = Field(default_factory=list)
    bone_weights: list[list[tuple[str, float]]] = Field(default_factory=list)


class RigSpec(BaseModel):
    """Compiled, vendor-neutral character/prop rig consumed by the PixiJS v8 runtime."""

    rig_id: str
    asset_id: str
    version: str = "1.0.0"
    root_bone: str
    bones: list[BoneDef] = Field(min_length=1)
    parts: list[PartGeometry] = Field(min_length=1)
    ik_constraints: list[IKConstraintDef] = Field(default_factory=list)
    mesh_bindings: list[MeshBindingDef] = Field(default_factory=list)
    expressions: dict[str, dict[str, Any]] = Field(default_factory=dict)
    viseme_mouths: dict[str, str] = Field(default_factory=dict)

    @model_validator(mode="after")
    def validate_bone_tree(self) -> RigSpec:
        bone_ids = {b.bone_id for b in self.bones}
        if self.root_bone not in bone_ids:
            raise ValueError(f"root_bone {self.root_bone!r} not found in bones")
        for b in self.bones:
            if b.parent_id is not None and b.parent_id not in bone_ids:
                raise ValueError(f"Bone {b.bone_id!r} references missing parent {b.parent_id!r}")
        for ik in self.ik_constraints:
            if ik.upper_bone not in bone_ids or ik.lower_bone not in bone_ids:
                raise ValueError(f"IK constraint {ik.name!r} references unknown bone")
        return self


# ---------------------------------------------------------------------------
# 4. MotionSpec
# ---------------------------------------------------------------------------


class BoneKeyframe(BaseModel):
    t: float = Field(ge=0.0)
    rotation_deg: float | None = None
    x: float | None = None
    y: float | None = None
    scale_x: float | None = None
    scale_y: float | None = None
    ease: str = "power1.inOut"


class MotionSpec(BaseModel):
    motion_id: str
    description: str = ""
    duration_s: float = Field(gt=0.0, le=30.0)
    loop: bool = True
    bone_tracks: dict[str, list[BoneKeyframe]] = Field(default_factory=dict)
    ik_targets: dict[str, list[dict[str, float]]] = Field(default_factory=dict)


# ---------------------------------------------------------------------------
# 5. ShotSpec
# ---------------------------------------------------------------------------


class CameraKeyframe(BaseModel):
    t: float = Field(ge=0.0)
    x: float = 0.0
    y: float = 0.0
    zoom: float = Field(default=1.0, ge=0.4, le=4.0)
    ease: str = "power2.inOut"


class PointLightDef(BaseModel):
    light_id: str
    x: float
    y: float
    color: str = "#FFD58B"
    radius: float = Field(default=320.0, ge=20.0, le=2000.0)
    intensity: float = Field(default=0.85, ge=0.0, le=2.5)
    flicker: float = Field(default=0.0, ge=0.0, le=0.5)
    attach_to_actor: str | None = None

    @field_validator("color")
    @classmethod
    def check_hex(cls, v: str) -> str:
        return _validate_hex(v)


class ShaderFXCue(BaseModel):
    fx_type: Literal["particles", "water_ripple", "wind_sway", "volumetric_rays", "bloom_pulse"]
    intensity: float = Field(default=0.6, ge=0.0, le=2.0)
    color: str = "#FFF5BC"
    count: int = Field(default=36, ge=0, le=300)
    speed: float = Field(default=1.0, ge=0.1, le=5.0)

    @field_validator("color")
    @classmethod
    def check_hex(cls, v: str) -> str:
        return _validate_hex(v)


class PerformanceBeat(BaseModel):
    """Narrative-intent-driven choreography beat generated autonomously by Gemma 4."""

    t_start: float = Field(ge=0.0)
    t_end: float = Field(gt=0.0)
    pose: Literal[
        "idle",
        "walk",
        "sprint_run",
        "crouch_anticipate",
        "airborne_leap",
        "land_squash",
        "slip_fall",
        "recover_stand",
        "slumped_sad",
        "realization_lift",
        "excited_joy",
    ] = "idle"
    emotion: Literal["neutral", "sad", "surprised", "embarrassed", "determined", "excited", "happy"] = "neutral"
    target_x: float | None = None
    jump_height: float = Field(default=0.0, ge=0.0, le=320.0)
    lean_deg: float = Field(default=0.0, ge=-85.0, le=85.0)
    arm_energy: float = Field(default=0.4, ge=0.0, le=1.5)
    squash_y: float = Field(default=1.0, ge=0.65, le=1.35)


class ActorPlacement(BaseModel):
    actor_id: str
    rig_id: str
    start_x: float
    start_y: float
    end_x: float | None = None
    end_y: float | None = None
    z_depth: float = Field(default=0.72, ge=0.0, le=1.0, description="World depth on ground plane (0=far, 1=near)")
    scale: float = Field(default=1.0, ge=0.1, le=4.0)
    facing: Literal[-1, 1] = 1
    view: Literal["front", "three_quarter", "side", "rear"] = "three_quarter"
    flip_at_t: float | None = None
    motion_id: str = "idle"
    expression: str = "neutral"
    pose_textures: dict[str, str] = Field(
        default_factory=dict,
        description="Optional emotion/pose -> painted RGBA PNG path for multi-pose/multi-expression swapping",
    )
    performance_beats: list[PerformanceBeat] = Field(default_factory=list)
    gaze_target_actor_id: str | None = None
    gaze_target_prop_id: str | None = None
    interact_prop_id: str | None = None
    interact_at_t: float | None = None


class GroundPlaneDef(BaseModel):
    """World-space ground plane for deterministic foot planting and perspective scaling."""

    y_far: float = 840.0
    y_near: float = 1015.0
    scale_far: float = 0.72
    scale_near: float = 1.18


class PropPlacement(BaseModel):
    prop_id: str
    image_path: str | None = None
    color: str = "#FFD58B"
    x: float = 960.0
    y: float = 920.0
    height: float = 120.0
    owner_actor_id: str | None = None
    transfer_to_actor_id: str | None = None
    transfer_at_t: float | None = None


class VisemeCue(BaseModel):
    start_s: float = Field(ge=0.0)
    end_s: float = Field(gt=0.0)
    viseme: Literal["A", "B", "C", "D", "E", "F", "G", "H", "X"] = "X"


class DialogueCue(BaseModel):
    actor_id: str
    text: str
    voice: str = "orpheus:jess"
    start_s: float = Field(default=0.3, ge=0.0)
    audio_path: str | None = None
    visemes: list[VisemeCue] = Field(default_factory=list)


class EnvironmentLayer(BaseModel):
    """Independent painted environment layer (sky/bg, midground, foreground framing) for multi-layer parallax."""

    layer_id: str
    image_path: str
    parallax: float = Field(default=0.5, ge=0.0, le=2.0)
    z_order: int = 0
    y_offset: float = 0.0
    scale: float = Field(default=1.0, ge=0.2, le=3.0)
    blur: float = Field(default=0.0, ge=0.0, le=20.0)
    alpha: float = Field(default=1.0, ge=0.0, le=1.0)


class ShotSpec(BaseModel):
    episode_id: str
    shot_id: str
    world_id: str
    environment_id: str
    environment_layers: list[EnvironmentLayer] = Field(default_factory=list)
    shot_type: Literal["wide", "medium", "closeup", "over_shoulder_reverse"] = "medium"
    ground_plane: GroundPlaneDef = Field(default_factory=GroundPlaneDef)
    duration_s: float = Field(gt=0.5, le=30.0)
    renderer: Literal["pixi_procedural", "wan22_i2v"] = "pixi_procedural"
    light_mood: str = "default"
    cast_shadow_angle_end_deg: float | None = Field(default=None, ge=-180.0, le=180.0)
    point_lights: list[PointLightDef] = Field(default_factory=list)
    actors: list[ActorPlacement] = Field(default_factory=list)
    props: list[dict[str, Any]] = Field(default_factory=list)
    camera_track: list[CameraKeyframe] = Field(default_factory=lambda: [CameraKeyframe(t=0.0, x=0.0, y=0.0, zoom=1.0)])
    dialogue: list[DialogueCue] = Field(default_factory=list)
    fx: list[ShaderFXCue] = Field(default_factory=list)
    transition_in: Literal["cut", "fade", "dip_to_black"] = "cut"
    continuity_notes: str = ""

    @model_validator(mode="after")
    def validate_shot_timings(self) -> ShotSpec:
        for kf in self.camera_track:
            if kf.t > self.duration_s + 0.05:
                raise ValueError(f"Camera keyframe t={kf.t} exceeds shot duration {self.duration_s}")
        return self
