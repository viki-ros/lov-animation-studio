"""Story-Agnostic Organic Vector Motion, Ground-Contact & Camera Compiler.

Compiles arbitrary Gemma-authored shot choreography (actor action verbs, multi-view
orientations, prop interactions, and camera framing styles) into deterministic
Canvas2D keyframe tracks without any story-specific hardcoding.
"""

from __future__ import annotations

from typing import Any


def _clamp(v: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, v))


def _safe_float(v: Any, default: float) -> float:
    try:
        return float(v)
    except (TypeError, ValueError):
        return float(default)


def ground_y_for_env(ground_type: str, x: float) -> float:
    """Compute deterministic ground-contact Y coordinate for any terrain type."""
    if ground_type == "winding_brook_bridge":
        # Matches arched wooden bridge (460..1460) seamlessly
        if 460.0 <= x <= 1460.0:
            u = (x - 460.0) / 1000.0
            return round(898.0 - 4.0 * u * (1.0 - u) * 78.0, 1)
        return 908.0
    if ground_type == "harbor_dock":
        return 895.0
    if ground_type == "hilltop_terrace":
        return 900.0
    if ground_type == "cobble_plaza":
        return 930.0
    return 924.0


def _kf(
    t: float,
    x: float,
    y: float,
    facing: int,
    walk_speed: float = 0.0,
    view: str = "three_quarter",
    emotion: str = "happy",
    arm_reach: float = 0.0,
    arm_wave: float = 0.0,
    jump_y: float = 0.0,
    hop_stretch: float = 0.0,
    lean: float = 0.0,
    slip_amt: float = 0.0,
) -> dict[str, Any]:
    return {
        "t": round(float(t), 2),
        "x": round(float(x), 1),
        "y": round(float(y), 1),
        "facing": 1 if facing >= 0 else -1,
        "walk_speed": round(float(walk_speed), 2),
        "view": view if view in ("front", "three_quarter", "side") else "three_quarter",
        "emotion": emotion or "happy",
        "arm_reach": round(float(arm_reach), 2),
        "arm_wave": round(float(arm_wave), 2),
        "jump_y": round(float(jump_y), 1),
        "hop_stretch": round(float(hop_stretch), 3),
        "lean": round(float(lean), 3),
        "slip_amt": round(float(slip_amt), 2),
    }


def compile_actor_action(action: dict[str, Any], duration_s: float, ground_type: str) -> list[dict[str, Any]]:
    """Compile a general-purpose Gemma animation verb into expressive keyframe curves."""
    verb = str(action.get("verb", "stand_talk")).lower()
    x0 = _clamp(float(action.get("x_start", 760)), 180.0, 1740.0)
    x1 = _clamp(float(action.get("x_end", x0)), 180.0, 1740.0)
    facing = int(action.get("facing", 1 if x1 >= x0 else -1))
    view = str(action.get("view", "three_quarter"))
    emo = str(action.get("emotion", "happy"))
    hold_prop = bool(action.get("holds_prop", False))
    base_reach = 0.55 if hold_prop else 0.0
    y0 = ground_y_for_env(ground_type, x0)
    y1 = ground_y_for_env(ground_type, x1)
    ym = ground_y_for_env(ground_type, (x0 + x1) * 0.5)
    d = max(2.0, float(duration_s))

    if verb == "walk_in":
        arrive_t = round(d * 0.36, 2)
        return [
            _kf(0.0, x0, y0, facing, walk_speed=0.95, view="side", emotion=emo, arm_reach=base_reach, lean=0.04),
            _kf(arrive_t, x1, y1, facing, walk_speed=0.0, view=view, emotion=emo, arm_reach=base_reach, hop_stretch=-0.05),
            _kf(arrive_t + 0.5, x1, y1, facing, walk_speed=0.0, view=view, emotion=emo, arm_reach=base_reach, arm_wave=0.0 if hold_prop else 0.55),
            _kf(d, x1, y1, facing, walk_speed=0.0, view=view, emotion=emo, arm_reach=base_reach),
        ]

    if verb == "walk_across":
        t_mid = round(d * 0.52, 2)
        xm = (x0 + x1) * 0.5
        return [
            _kf(0.0, x0, y0, facing, walk_speed=1.05, view="side", emotion=emo, arm_reach=base_reach, lean=0.04),
            _kf(t_mid, xm, ym, facing, walk_speed=1.05, view="side", emotion=emo, arm_reach=base_reach, lean=0.04),
            _kf(d * 0.88, x1, y1, facing, walk_speed=0.45, view=view, emotion=emo, arm_reach=base_reach, lean=0.02),
            _kf(d, x1, y1, facing, walk_speed=0.0, view=view, emotion=emo, arm_reach=base_reach),
        ]

    if verb == "hop_joy":
        return [
            _kf(0.0, x0, y0, facing, view=view, emotion=emo, arm_reach=base_reach),
            _kf(d * 0.22, x0, y0, facing, view="front", emotion="delighted", arm_reach=base_reach, hop_stretch=-0.09),
            _kf(d * 0.30, x1, y1, facing, view="front", emotion="delighted", arm_reach=base_reach, arm_wave=0.0 if hold_prop else 0.85, jump_y=46, hop_stretch=0.13),
            _kf(d * 0.38, x1, y1, facing, view=view, emotion=emo, arm_reach=base_reach, hop_stretch=-0.08),
            _kf(d, x1, y1, facing, view=view, emotion=emo, arm_reach=base_reach),
        ]

    if verb == "slip_comedy":
        return [
            _kf(0.0, x0, y0, facing, view="three_quarter", emotion="surprised", arm_reach=0.60, lean=-0.06, slip_amt=0.18),
            _kf(d * 0.16, x0 + 20 * facing, y0, facing, view="front", emotion="surprised", arm_wave=1.0, jump_y=64, hop_stretch=0.14, lean=-0.16, slip_amt=1.0),
            _kf(d * 0.32, x1, y1, facing, view="front", emotion="surprised", arm_wave=0.85, jump_y=30, hop_stretch=0.05, lean=-0.12, slip_amt=0.82),
            _kf(d * 0.42, x1, y1, facing, view="three_quarter", emotion="worried", hop_stretch=-0.16, slip_amt=0.18),
            _kf(d * 0.56, x1, y1, facing, view="three_quarter", emotion="delighted", arm_wave=0.80, jump_y=26, hop_stretch=0.09, slip_amt=0.0),
            _kf(d, x1, y1, facing, view=view, emotion="happy", arm_wave=0.25, slip_amt=0.0),
        ]

    if verb == "hero_catch":
        return [
            _kf(0.0, x0, y0, facing, view="three_quarter", emotion="surprised", arm_reach=0.35, lean=0.06),
            _kf(d * 0.24, (x0 + x1) * 0.5, ym, facing, walk_speed=1.2, view="side", emotion="surprised", arm_reach=0.85, jump_y=24, hop_stretch=0.11, lean=0.14),
            _kf(d * 0.36, x1, y1, facing, view="three_quarter", emotion="delighted", arm_reach=0.95, hop_stretch=-0.12, lean=0.08),
            _kf(d * 0.58, x1, y1, facing, view="three_quarter", emotion="delighted", arm_reach=0.60),
            _kf(d, x1, y1, facing, view="front", emotion="happy", arm_reach=0.55),
        ]

    if verb == "celebrate":
        return [
            _kf(0.0, x0, y0, facing, view=view, emotion="delighted", arm_reach=base_reach, arm_wave=0.0 if hold_prop else 0.55),
            _kf(d * 0.50, x1, y1, facing, view="front", emotion="delighted", arm_reach=base_reach, hop_stretch=-0.08),
            _kf(d * 0.58, x1, y1, facing, view="front", emotion="delighted", arm_reach=base_reach, arm_wave=0.0 if hold_prop else 0.95, jump_y=42, hop_stretch=0.13),
            _kf(d * 0.66, x1, y1, facing, view="front", emotion="delighted", arm_reach=base_reach, arm_wave=0.0 if hold_prop else 0.75, hop_stretch=-0.07),
            _kf(d, x1, y1, facing, view="front", emotion="delighted", arm_reach=base_reach, arm_wave=0.0 if hold_prop else 0.60),
        ]

    # Default: stand_talk / wave_greet
    wave = 0.65 if (verb == "wave_greet" and not hold_prop) else (0.0 if hold_prop else 0.22)
    return [
        _kf(0.0, x0, y0, facing, view=view, emotion=emo, arm_reach=base_reach, arm_wave=wave),
        _kf(d * 0.5, x1, y1, facing, view=view, emotion=emo, arm_reach=base_reach, arm_wave=wave * 0.7, hop_stretch=0.02),
        _kf(d, x1, y1, facing, view=view, emotion=emo, arm_reach=base_reach),
    ]


def compile_camera(style: str, actor_xs: list[float], duration_s: float) -> list[dict[str, Any]]:
    """Compile general-purpose cinematic camera composition around active characters."""
    d = max(2.0, float(duration_s))
    cx = (sum(actor_xs) / len(actor_xs) - 960.0) if actor_xs else 0.0
    cx = _clamp(cx, -260.0, 260.0)
    st = str(style or "medium_group").lower()

    if st == "wide_establish":
        return [
            {"t": 0.0, "x": round(cx - 100, 1), "y": 35, "zoom": 1.04},
            {"t": round(d * 0.45, 2), "x": round(cx, 1), "y": 90, "zoom": 1.24},
            {"t": d, "x": round(cx + 20, 1), "y": 110, "zoom": 1.32},
        ]
    if st == "closeup_dialogue":
        return [
            {"t": 0.0, "x": round(cx, 1), "y": 140, "zoom": 1.48},
            {"t": round(d * 0.5, 2), "x": round(cx - 25, 1), "y": 148, "zoom": 1.56},
            {"t": d, "x": round(cx + 10, 1), "y": 138, "zoom": 1.46},
        ]
    if st == "tracking_pan":
        return [
            {"t": 0.0, "x": round(cx - 170, 1), "y": 25, "zoom": 1.08},
            {"t": round(d * 0.55, 2), "x": round(cx, 1), "y": 48, "zoom": 1.18},
            {"t": d, "x": round(cx + 75, 1), "y": 72, "zoom": 1.26},
        ]
    if st == "action_comedy":
        return [
            {"t": 0.0, "x": round(cx, 1), "y": 70, "zoom": 1.36},
            {"t": round(d * 0.25, 2), "x": round(cx - 25, 1), "y": 38, "zoom": 1.30},
            {"t": round(d * 0.45, 2), "x": round(cx, 1), "y": 88, "zoom": 1.48},
            {"t": d, "x": round(cx + 10, 1), "y": 95, "zoom": 1.46},
        ]
    if st == "pullback_finale":
        return [
            {"t": 0.0, "x": round(cx, 1), "y": 132, "zoom": 1.50},
            {"t": round(d * 0.48, 2), "x": round(cx * 0.5, 1), "y": 88, "zoom": 1.30},
            {"t": d, "x": 0.0, "y": 18, "zoom": 1.02},
        ]
    # medium_group
    return [
        {"t": 0.0, "x": round(cx, 1), "y": 55, "zoom": 1.16},
        {"t": round(d * 0.5, 2), "x": round(cx + 10, 1), "y": 115, "zoom": 1.42},
        {"t": d, "x": round(cx, 1), "y": 122, "zoom": 1.46},
    ]


def compile_episode_shots(
    raw_shots: list[dict[str, Any]],
    environments: dict[str, dict[str, Any]],
    char_ids: list[str],
    total_duration_s: float = 60.0,
) -> list[dict[str, Any]]:
    """Compile Gemma-authored high-level shot plan into deterministic engine shots."""
    n = max(1, len(raw_shots))
    slot_s = total_duration_s / n
    compiled: list[dict[str, Any]] = []

    for idx, rs in enumerate(raw_shots):
        t_start = round(idx * slot_s, 2)
        t_end = round((idx + 1) * slot_s, 2)
        dur = t_end - t_start
        env_id = rs.get("environment_id")
        if env_id not in environments:
            env_id = next(iter(environments.keys()))
        gtype = str(environments[env_id].get("ground_type", "meadow_path"))

        actor_kfs: dict[str, list[dict[str, Any]]] = {}
        actor_xs: list[float] = []
        raw_actions = rs.get("actor_actions") or {}
        # Normalize & enforce minimum horizontal separation (>= 200px) so no characters overlap!
        default_xs = [650.0, 960.0, 1260.0]
        resolved_actions: list[tuple[str, dict[str, Any]]] = []
        for ci, cid in enumerate(char_ids):
            act = dict(raw_actions.get(cid)) if isinstance(raw_actions.get(cid), dict) else {
                "verb": "stand_talk", "x_start": default_xs[ci % 3], "x_end": default_xs[ci % 3],
                "facing": 1 if ci < 2 else -1, "view": "three_quarter", "emotion": "happy",
            }
            act["x_start"] = _clamp(_safe_float(act.get("x_start"), default_xs[ci % 3]), 260.0, 1660.0)
            act["x_end"] = _clamp(_safe_float(act.get("x_end"), act["x_start"]), 260.0, 1660.0)
            resolved_actions.append((cid, act))

        # Sort by x_end and gently push apart if closer than 205px
        by_end = sorted(resolved_actions, key=lambda item: item[1]["x_end"])
        for k in range(1, len(by_end)):
            prev_x = by_end[k - 1][1]["x_end"]
            if by_end[k][1]["x_end"] - prev_x < 205.0:
                by_end[k][1]["x_end"] = _clamp(prev_x + 210.0, 260.0, 1660.0)

        for cid, act in resolved_actions:
            actor_kfs[cid] = compile_actor_action(act, dur, gtype)
            actor_xs.append(float(act["x_end"]))

        # Auto-wire natural gaze between characters
        gaze_map: dict[str, str] = {}
        for ci, cid in enumerate(char_ids):
            gaze_map[cid] = char_ids[(ci + 1) % len(char_ids)]

        # Prop action compilation
        pa = rs.get("prop_action") or {"mode": "none"}
        pmode = str(pa.get("mode", "none")).lower()
        prop_compiled: dict[str, Any] = {"mode": "none"}
        if pmode == "holder" and pa.get("holder") in char_ids:
            prop_compiled = {"mode": "holder", "holder": pa["holder"]}
        elif pmode == "toss_catch" and pa.get("from") in char_ids and pa.get("to") in char_ids:
            prop_compiled = {
                "mode": "toss_catch",
                "from": pa["from"],
                "to": pa["to"],
                "t_toss": round(_safe_float(pa.get("t_toss"), dur * 0.14), 2),
                "t_catch": round(_safe_float(pa.get("t_catch"), dur * 0.36), 2),
            }
        elif pmode == "world":
            wx = _clamp(_safe_float(pa.get("x"), 960.0), 300.0, 1620.0)
            prop_compiled = {"mode": "world", "x": wx, "y": round(ground_y_for_env(gtype, wx) - 48, 1)}

        # Smooth, monotonic morning -> golden afternoon -> sunset -> twilight arc
        smooth_tod_start = round(idx / n * 0.94, 2)
        smooth_tod_end = round((idx + 1) / n * 0.94, 2)

        compiled.append({
            "shot_id": rs.get("shot_id", f"shot_{idx + 1:02d}"),
            "t_start": t_start,
            "t_end": t_end,
            "environment_id": env_id,
            "tod_start": smooth_tod_start,
            "tod_end": smooth_tod_end,
            "camera": compile_camera(rs.get("camera_style", "medium_group"), actor_xs, dur),
            "gaze_map": gaze_map,
            "actor_keyframes": actor_kfs,
            "prop": prop_compiled,
        })
    return compiled
