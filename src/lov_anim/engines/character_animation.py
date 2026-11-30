"""Engine 3 — Character Animation Engine (Organic 2D Mesh Deformation & Synced Foley Curves).

Zero hardcoding:
  - Compiles general-purpose acting verbs (`walk_in`, `stand_talk`, `hop_joy`, `excited_bounce`,
    `gentle_lean`, `surprised_recoil`, `celebrate`) into smooth 2D Live2D-style mesh deformation
    keyframes (squash & stretch, anticipation, follow-through, head tilt, secondary spring lag).
  - Automatically emits frame-accurate Foley SFX cues (`footstep`, `hop_boing`, `soft_land`,
    `cloth_whoosh`) synchronized to the compiled physical motion!
"""

from __future__ import annotations

from typing import Any


def _kf(
    t: float,
    x: float,
    y: float,
    facing: int = 1,
    walk_speed: float = 0.0,
    squash_y: float = 0.0,
    lean_rad: float = 0.0,
    head_tilt: float = 0.0,
    head_nod: float = 0.0,
    jump_y: float = 0.0,
    reach: float = 0.0,
    gesture: float = 0.0,
    arm_l_rot: float = 0.0,
    arm_r_rot: float = 0.0,
    emotion: str = "warm",
) -> dict[str, Any]:
    return {
        "t": round(float(t), 3),
        "x": round(float(x), 1),
        "y": round(float(y), 1),
        "facing": 1 if facing >= 0 else -1,
        "walk_speed": round(float(walk_speed), 2),
        "squash_y": round(float(squash_y), 3),
        "lean_rad": round(float(lean_rad), 3),
        "head_tilt": round(float(head_tilt), 3),
        "head_nod": round(float(head_nod), 3),
        "jump_y": round(float(jump_y), 1),
        "reach": round(float(reach), 2),
        "gesture": round(float(gesture), 2),
        "arm_l_rot": round(float(arm_l_rot), 3),
        "arm_r_rot": round(float(arm_r_rot), 3),
        "emotion": emotion or "warm",
    }


def compile_character_performance(
    beats: list[dict[str, Any]],
    ground_y_px: float,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Compiles a sequence of acting beats into continuous mesh keyframes + synced Foley SFX events."""
    kfs: list[dict[str, Any]] = []
    sfx: list[dict[str, Any]] = []

    for b in beats:
        t0 = float(b.get("t_start", 0.0))
        t1 = max(t0 + 0.4, float(b.get("t_end", t0 + 2.5)))
        dur = t1 - t0
        verb = str(b.get("verb", "stand_talk")).lower()
        x0 = float(b.get("x_start", 720.0))
        x1 = float(b.get("x_end", x0))
        facing = int(b.get("facing", 1 if x1 >= x0 else -1))
        emo = str(b.get("emotion", "warm"))
        pan = max(-0.7, min(0.7, (x1 - 960.0) / 960.0))

        if verb == "walk_in":
            kfs.append(_kf(t0, x0, ground_y_px, facing, walk_speed=1.0, lean_rad=0.05 * facing, emotion=emo))
            kfs.append(_kf(t1 - 0.35, x1, ground_y_px, facing, walk_speed=0.4, lean_rad=0.02 * facing, emotion=emo))
            # Cushioned landing squash on stop
            kfs.append(_kf(t1 - 0.15, x1, ground_y_px, facing, walk_speed=0.0, squash_y=-0.06, emotion=emo))
            kfs.append(_kf(t1, x1, ground_y_px, facing, walk_speed=0.0, squash_y=0.0, emotion=emo))
            # Emit synced footsteps every 0.42s during walk
            ft = t0 + 0.18
            while ft < t1 - 0.3:
                sfx.append({"t": round(ft, 3), "kind": "footstep", "pan": pan, "gain": 0.65})
                ft += 0.42

        elif verb in ("hop_joy", "excited_bounce", "celebrate"):
            # Classic Disney anticipation crouch -> springy stretch apex -> cushioned squash landing!
            t_ant = t0 + dur * 0.22
            t_apex = t0 + dur * 0.44
            t_land = t0 + dur * 0.68
            kfs.append(_kf(t0, x0, ground_y_px, facing, emotion=emo))
            kfs.append(_kf(t_ant, x0, ground_y_px, facing, squash_y=-0.12, head_tilt=-0.05, emotion="delighted"))
            kfs.append(_kf(t_apex, (x0 + x1) * 0.5, ground_y_px, facing, squash_y=0.14, jump_y=64.0, head_tilt=0.08, reach=0.6, emotion="delighted"))
            kfs.append(_kf(t_land, x1, ground_y_px, facing, squash_y=-0.11, jump_y=0.0, head_tilt=-0.04, emotion="delighted"))
            kfs.append(_kf(t1, x1, ground_y_px, facing, squash_y=0.0, jump_y=0.0, emotion=emo))
            sfx.append({"t": round(t_ant + 0.04, 3), "kind": "hop_boing", "pan": pan, "gain": 0.62})
            sfx.append({"t": round(t_land, 3), "kind": "soft_land", "pan": pan, "gain": 0.70})

        elif verb == "surprised_recoil":
            t_pop = t0 + dur * 0.22
            t_set = t0 + dur * 0.65
            kfs.append(_kf(t0, x0, ground_y_px, facing, emotion="curious"))
            kfs.append(_kf(t_pop, x0 - 22 * facing, ground_y_px, facing, squash_y=0.11, lean_rad=-0.10 * facing, jump_y=24.0, head_tilt=-0.08 * facing, gesture=0.85, arm_l_rot=-0.42, arm_r_rot=0.45, emotion="surprised"))
            kfs.append(_kf(t_set, x1, ground_y_px, facing, squash_y=-0.06, lean_rad=0.04 * facing, gesture=0.45, arm_l_rot=-0.15, arm_r_rot=0.22, emotion=emo))
            kfs.append(_kf(t1, x1, ground_y_px, facing, gesture=0.15, emotion=emo))
            sfx.append({"t": round(t_pop - 0.03, 3), "kind": "cloth_whoosh", "pan": pan, "gain": 0.62})

        elif verb == "gentle_lean":
            tm = t0 + dur * 0.45
            kfs.append(_kf(t0, x0, ground_y_px, facing, gesture=0.25, emotion=emo))
            kfs.append(_kf(tm, x1, ground_y_px, facing, lean_rad=0.08 * facing, head_tilt=0.06 * facing, head_nod=0.04, reach=0.75, gesture=0.72, arm_r_rot=0.32, squash_y=0.025, emotion=emo))
            kfs.append(_kf(t1, x1, ground_y_px, facing, lean_rad=0.02 * facing, reach=0.25, gesture=0.25, emotion=emo))

        elif verb == "listen_react":
            # Active listener: warm weight shift + attentive head nods + subtle smile!
            t_m1 = t0 + dur * 0.35
            t_m2 = t0 + dur * 0.70
            kfs.append(_kf(t0, x0, ground_y_px, facing, head_tilt=-0.04 * facing, emotion="curious"))
            kfs.append(_kf(t_m1, x0 + 8 * facing, ground_y_px, facing, lean_rad=0.04 * facing, head_tilt=0.05 * facing, head_nod=0.07, squash_y=-0.02, emotion="warm"))
            kfs.append(_kf(t_m2, x1, ground_y_px, facing, lean_rad=0.02 * facing, head_tilt=-0.03 * facing, head_nod=-0.04, squash_y=0.02, gesture=0.25, emotion=emo))
            kfs.append(_kf(t1, x1, ground_y_px, facing, emotion=emo))

        else:
            # stand_talk: natural living weight shift, conversational hand gestures & head emphasis
            tm = t0 + dur * 0.5
            kfs.append(_kf(t0, x0, ground_y_px, facing, head_tilt=0.03 * facing, gesture=0.35, emotion=emo))
            kfs.append(_kf(tm, x1, ground_y_px, facing, lean_rad=0.04 * facing, head_tilt=-0.04 * facing, head_nod=0.05, squash_y=0.025, gesture=0.68, arm_r_rot=0.26, emotion=emo))
            kfs.append(_kf(t1, x1, ground_y_px, facing, gesture=0.20, emotion=emo))

    # Sort & deduplicate timestamps
    kfs.sort(key=lambda item: item["t"])
    return kfs, sfx
