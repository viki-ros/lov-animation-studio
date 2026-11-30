"""Persistent SQLite + JSON Asset Bible & Shot Checkpoint Store."""

from __future__ import annotations

import json
import sqlite3
import time
from pathlib import Path
from typing import Any

from lov_anim.schemas import AssetSpec, MotionSpec, RigSpec, ShotSpec, WorldSpec


class StudioStore:
    """Stores versioned worlds, assets, rigs, motions, and shot render checkpoints."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _conn(self) -> sqlite3.Connection:
        return sqlite3.connect(self.db_path)

    def _init_db(self) -> None:
        with self._conn() as c:
            c.executescript(
                """
                CREATE TABLE IF NOT EXISTS worlds (
                    world_id TEXT PRIMARY KEY,
                    json_data TEXT NOT NULL,
                    updated_at REAL NOT NULL
                );
                CREATE TABLE IF NOT EXISTS assets (
                    asset_id TEXT PRIMARY KEY,
                    world_id TEXT NOT NULL,
                    asset_type TEXT NOT NULL,
                    version TEXT NOT NULL,
                    json_data TEXT NOT NULL,
                    updated_at REAL NOT NULL
                );
                CREATE TABLE IF NOT EXISTS rigs (
                    rig_id TEXT PRIMARY KEY,
                    asset_id TEXT NOT NULL,
                    version TEXT NOT NULL,
                    json_data TEXT NOT NULL,
                    updated_at REAL NOT NULL
                );
                CREATE TABLE IF NOT EXISTS motions (
                    motion_id TEXT PRIMARY KEY,
                    json_data TEXT NOT NULL,
                    updated_at REAL NOT NULL
                );
                CREATE TABLE IF NOT EXISTS shots (
                    episode_id TEXT NOT NULL,
                    shot_id TEXT NOT NULL,
                    status TEXT NOT NULL DEFAULT 'pending',
                    mp4_path TEXT,
                    render_fps REAL,
                    wall_s REAL,
                    peak_vram_mb REAL,
                    retries INTEGER NOT NULL DEFAULT 0,
                    error_msg TEXT,
                    json_data TEXT NOT NULL,
                    updated_at REAL NOT NULL,
                    PRIMARY KEY (episode_id, shot_id)
                );
                """
            )

    def save_world(self, world: WorldSpec) -> None:
        with self._conn() as c:
            c.execute(
                "INSERT OR REPLACE INTO worlds VALUES (?, ?, ?)",
                (world.world_id, world.model_dump_json(), time.time()),
            )

    def get_world(self, world_id: str) -> WorldSpec | None:
        with self._conn() as c:
            row = c.execute("SELECT json_data FROM worlds WHERE world_id=?", (world_id,)).fetchone()
            return WorldSpec.model_validate_json(row[0]) if row else None

    def save_asset(self, asset: AssetSpec) -> None:
        with self._conn() as c:
            c.execute(
                "INSERT OR REPLACE INTO assets VALUES (?, ?, ?, ?, ?, ?)",
                (asset.asset_id, asset.world_id, asset.asset_type, asset.version, asset.model_dump_json(), time.time()),
            )

    def get_asset(self, asset_id: str) -> AssetSpec | None:
        with self._conn() as c:
            row = c.execute("SELECT json_data FROM assets WHERE asset_id=?", (asset_id,)).fetchone()
            return AssetSpec.model_validate_json(row[0]) if row else None

    def save_rig(self, rig: RigSpec) -> None:
        with self._conn() as c:
            c.execute(
                "INSERT OR REPLACE INTO rigs VALUES (?, ?, ?, ?, ?)",
                (rig.rig_id, rig.asset_id, rig.version, rig.model_dump_json(), time.time()),
            )

    def get_rig(self, rig_id: str) -> RigSpec | None:
        with self._conn() as c:
            row = c.execute("SELECT json_data FROM rigs WHERE rig_id=?", (rig_id,)).fetchone()
            return RigSpec.model_validate_json(row[0]) if row else None

    def save_motion(self, motion: MotionSpec) -> None:
        with self._conn() as c:
            c.execute(
                "INSERT OR REPLACE INTO motions VALUES (?, ?, ?)",
                (motion.motion_id, motion.model_dump_json(), time.time()),
            )

    def save_shot(self, shot: ShotSpec, status: str = "pending") -> None:
        with self._conn() as c:
            c.execute(
                """
                INSERT OR REPLACE INTO shots
                (episode_id, shot_id, status, json_data, updated_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (shot.episode_id, shot.shot_id, status, shot.model_dump_json(), time.time()),
            )

    def record_shot_result(
        self,
        episode_id: str,
        shot_id: str,
        status: str,
        mp4_path: str | None = None,
        render_fps: float | None = None,
        wall_s: float | None = None,
        peak_vram_mb: float | None = None,
        retries: int = 0,
        error_msg: str | None = None,
    ) -> None:
        with self._conn() as c:
            c.execute(
                """
                UPDATE shots
                SET status=?, mp4_path=?, render_fps=?, wall_s=?, peak_vram_mb=?,
                    retries=?, error_msg=?, updated_at=?
                WHERE episode_id=? AND shot_id=?
                """,
                (status, mp4_path, render_fps, wall_s, peak_vram_mb, retries, error_msg, time.time(), episode_id, shot_id),
            )

    def list_episode_shots(self, episode_id: str) -> list[dict[str, Any]]:
        with self._conn() as c:
            rows = c.execute(
                "SELECT shot_id, status, mp4_path, render_fps, wall_s, peak_vram_mb, retries, error_msg, json_data "
                "FROM shots WHERE episode_id=? ORDER BY shot_id",
                (episode_id,),
            ).fetchall()
        out = []
        for r in rows:
            out.append(
                {
                    "shot_id": r[0],
                    "status": r[1],
                    "mp4_path": r[2],
                    "render_fps": r[3],
                    "wall_s": r[4],
                    "peak_vram_mb": r[5],
                    "retries": r[6],
                    "error_msg": r[7],
                    "spec": json.loads(r[8]),
                }
            )
        return out
