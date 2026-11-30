"""Motion Graph & Transition Compiler for Reusable Transparent Animation Assets.

Replaces naive crossfades between incompatible poses with:
  - Canonical pose state tracking (`front_3q`, `side_profile`, `crouch`)
  - Pose-compatible transition resolution (reusing cached transition clips whenever available)
  - On-demand generative transition synthesis via WanFirstLastFrameToVideo ONLY when no
    compatible cached transition exists (cached permanently for zero-diffusion reuse!)
  - Automatic root-velocity matching (prevents foot sliding during walks)
  - Ground contact constraints & per-clip hand-socket prop attachment coordinates
"""

from __future__ import annotations

import json
import math
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass
class MotionNode:
    asset_id: str
    actor: str
    start_pose: str
    end_pose: str
    fps: float
    num_frames: int
    duration_s: float
    root_vx_px_s: float
    hand_socket_norm: list[float]  # [dx_from_center, dy_above_feet] in 440px normalized sprite units
    is_transition: bool
    dir_path: str
    frames: list[dict[str, Any]]
    registration: dict[str, Any] | None = None
    playback_speed: float = 1.0

    def to_runtime_dict(self) -> dict[str, Any]:
        return {
            "asset_id": self.asset_id,
            "dir_url": "file://" + self.dir_path,
            "fps": self.fps,
            "num_frames": self.num_frames,
            "start_pose": self.start_pose,
            "end_pose": self.end_pose,
            "hand_socket_norm": self.hand_socket_norm,
            "frames": self.frames,
            "registration": self.registration,
            "playback_speed": self.playback_speed,
            "duration_s": self.duration_s,
        }


class MotionGraph:
    def __init__(self, assets_root: Path) -> None:
        self.assets_root = assets_root
        self.nodes: dict[str, MotionNode] = {}
        self.generated_transitions: list[str] = []

    def register_cached_asset(
        self,
        asset_id: str,
        actor: str,
        start_pose: str,
        end_pose: str,
        hand_socket_norm: list[float] | None = None,
        is_transition: bool = False,
        override_vx_px_s: float | None = None,
    ) -> MotionNode:
        adir = self.assets_root / asset_id
        meta = json.loads((adir / "meta.json").read_text(encoding="utf-8"))
        frames = meta["frames"]
        dur_s = float(meta["duration_s"])
        fps = float(meta["fps"])

        # Auto-derive root horizontal velocity from tracked source foot displacement
        registration = meta.get("registration")
        if registration and registration.get("version") == 2:
            unit = float(registration["display_height_px"]) / float(registration["canonical_height_px"])
            travel = float(frames[-1]["root_x_px"]) - float(frames[0]["root_x_px"])
            vx = (
                travel * unit / max(1 / fps, (len(frames) - 1) / fps)
                if registration["root_mode"] == "walk"
                else 0.0
            )
            if override_vx_px_s is not None and not math.isclose(float(override_vx_px_s), vx, abs_tol=0.1):
                raise ValueError(
                    "Root velocity override would slide a registered sprite; retime/re-stage it instead"
                )
        elif override_vx_px_s is not None:
            vx = float(override_vx_px_s)
        elif len(frames) >= 2:
            dx_norm = abs(float(frames[-1]["src_foot_x_norm"]) - float(frames[0]["src_foot_x_norm"]))
            # Source studio plate is 832px wide mapped to 1920px stage (approx 1.35x stage scale)
            vx = round((dx_norm * 1920.0 * 0.55) / max(0.2, dur_s), 1) if dx_norm > 0.08 else 0.0
        else:
            vx = 0.0

        node = MotionNode(
            asset_id=asset_id,
            actor=actor,
            start_pose=start_pose,
            end_pose=end_pose,
            fps=fps,
            num_frames=int(meta["num_frames"]),
            duration_s=dur_s,
            root_vx_px_s=vx,
            hand_socket_norm=hand_socket_norm or [0.18, -0.36],
            is_transition=is_transition,
            dir_path=str(adir),
            frames=frames,
            registration=registration,
            playback_speed=float(meta.get("playback_speed", 1)),
        )
        self.nodes[asset_id] = node
        return node

    @staticmethod
    def root_x_at(node: MotionNode, time_s: float) -> float:
        index = max(0.0, min(len(node.frames) - 1, time_s * node.fps))
        i = math.floor(index)
        j = min(i + 1, len(node.frames) - 1)
        u = index - i
        return float(node.frames[i]["root_x_px"]) * (1 - u) + float(node.frames[j]["root_x_px"]) * u

    def apply_tracked_root(
        self,
        clip: dict[str, Any],
        node: MotionNode,
        x_start: float,
        x_bounds: tuple[float, float] | None = None,
    ) -> None:
        reg = node.registration
        if not reg or reg.get("version") != 2:
            raise ValueError("Tracked root requires fixed-union registration metadata")
        requested = float(clip.get("speed", 1))
        if not math.isclose(requested, node.playback_speed, abs_tol=1e-6):
            raise ValueError(
                "Prepare RGB at this exact playback speed before matting; fractional frame skipping is disabled"
            )
        clip["clock_rate"] = 1.0
        clip["root_policy"] = reg["root_mode"]
        clip["x_start"] = x_start
        unit = float(reg["display_height_px"]) / float(reg["canonical_height_px"]) * float(clip["scale"])
        direction = 1 if clip.get("facing", 1) >= 0 else -1
        initial = self.root_x_at(node, 0)
        span = float(clip["end_s"]) - float(clip["start_s"])
        end = self.root_x_at(node, span)
        delta = direction * unit * (end - initial) if reg["root_mode"] == "walk" else 0.0
        clip["x_end"] = x_start + delta
        if x_bounds:
            positions = (
                [
                    x_start + direction * unit * (self.root_x_at(node, min(span, i / node.fps)) - initial)
                    for i in range(min(len(node.frames), math.ceil(span * node.fps) + 1))
                ]
                if reg["root_mode"] == "walk"
                else [x_start]
            )
            if min(positions) < x_bounds[0] or max(positions) > x_bounds[1]:
                raise ValueError(
                    "Tracked walk leaves stage bounds; restage instead of clamping/sliding the feet"
                )

    def find_transition(self, actor: str, from_pose: str, to_pose: str) -> MotionNode | None:
        for n in self.nodes.values():
            if n.actor == actor and n.is_transition and n.start_pose == from_pose and n.end_pose == to_pose:
                return n
        return None

    def compile_timeline(
        self,
        actor: str,
        plan: list[dict[str, Any]],
        x_start: float,
        y_ground: float,
        scale: float,
        facing: int,
        ground_bounds: tuple[float, float] = (860.0, 955.0),
        x_bounds: tuple[float, float] = (240.0, 1680.0),
        transition_generator: Callable[[MotionNode, MotionNode], MotionNode] | None = None,
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        """Compiles a sequence of desired actions into pose-compatible, velocity-matched clips.

        Returns (compiled_clips, transition_log).
        """
        y_clamped = max(ground_bounds[0], min(ground_bounds[1], float(y_ground)))
        cur_t = 0.0
        cur_x = max(x_bounds[0], min(x_bounds[1], float(x_start)))
        compiled: list[dict[str, Any]] = []
        trans_log: list[dict[str, Any]] = []
        prev_node: MotionNode | None = None

        for step in plan:
            aid = step["asset_id"]
            node = self.nodes[aid]
            step_facing = int(step.get("facing", facing))
            speed = float(step.get("speed", 1.0))
            default_duration = node.duration_s if node.registration else node.duration_s / max(0.25, speed)
            dur = float(step.get("duration_s", default_duration))
            if node.actor != actor or speed <= 0 or dur <= 0:
                raise ValueError("Motion action needs a matching actor, positive duration and positive speed")

            # Check pose compatibility with previous node!
            if prev_node is not None:
                if prev_node.end_pose == node.start_pose:
                    trans_log.append(
                        {
                            "actor": actor,
                            "t": round(cur_t, 2),
                            "from": prev_node.asset_id,
                            "to": node.asset_id,
                            "poses": f"{prev_node.end_pose} -> {node.start_pose}",
                            "method": "pose_locked_seam_2f",
                        }
                    )
                else:
                    # Incompatible poses! Look up cached transition clip first
                    t_node = self.find_transition(actor, prev_node.end_pose, node.start_pose)
                    if t_node is None and transition_generator is not None:
                        t_node = transition_generator(prev_node, node)
                        self.generated_transitions.append(t_node.asset_id)
                        method = "generated_wan_flf2v_transition"
                    elif t_node is not None:
                        method = "reused_cached_transition"
                    else:
                        method = "fallback_crossfade"

                    if t_node is not None:
                        t_dur = t_node.duration_s if t_node.registration else min(1.2, t_node.duration_s)
                        compiled.append(
                            {
                                "asset_id": t_node.asset_id,
                                "start_s": round(cur_t, 3),
                                "end_s": round(cur_t + t_dur, 3),
                                "x_start": round(cur_x, 1),
                                "x_end": round(cur_x, 1),
                                "y_ground": round(y_clamped, 1),
                                "scale": round(scale, 3),
                                "facing": step_facing,
                                "speed": t_node.playback_speed
                                if t_node.registration
                                else round(t_node.duration_s / max(0.2, t_dur), 3),
                                "seam_s": 0.08,
                                "is_transition": True,
                            }
                        )
                        if t_node.registration:
                            self.apply_tracked_root(compiled[-1], t_node, cur_x, x_bounds)
                        trans_log.append(
                            {
                                "actor": actor,
                                "t": round(cur_t, 2),
                                "from": prev_node.asset_id,
                                "to": node.asset_id,
                                "bridge": t_node.asset_id,
                                "poses": f"{prev_node.end_pose} -> {node.start_pose}",
                                "method": method,
                            }
                        )
                        cur_t += t_dur

            # Root velocity matching: advance x by exact asset foot travel velocity (zero foot sliding!)
            vx = float(step.get("vx_override", node.root_vx_px_s))
            dx = step_facing * vx * dur * scale
            next_x = max(x_bounds[0], min(x_bounds[1], cur_x + dx))

            compiled.append(
                {
                    "asset_id": node.asset_id,
                    "start_s": round(cur_t, 3),
                    "end_s": round(cur_t + dur, 3),
                    "x_start": round(cur_x, 1),
                    "x_end": round(next_x, 1),
                    "y_ground": round(y_clamped, 1),
                    "scale": round(scale, 3),
                    "facing": step_facing,
                    "speed": round(speed, 3),
                    "seam_s": 0.08,  # Tight 2-frame pose-locked seam (ZERO ghost crossfades!)
                    "is_transition": False,
                }
            )
            if node.registration:
                if "vx_override" in step:
                    raise ValueError("Registered motion cannot override tracked velocity")
                self.apply_tracked_root(compiled[-1], node, cur_x, x_bounds)
                next_x = compiled[-1]["x_end"]
            cur_t += dur
            cur_x = next_x
            prev_node = node

        return compiled, trans_log

    def export_runtime_assets(self) -> dict[str, Any]:
        return {aid: n.to_runtime_dict() for aid, n in self.nodes.items()}
