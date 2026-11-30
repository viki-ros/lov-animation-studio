"""Read-only baseline audit and a review pack for the next painted-asset task."""

import json
import shutil
import time
from pathlib import Path

from lov_anim.asset_readiness import assess_asset, sha256

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT / "benchmarks/2026-11-30_readiness_v001"
BASELINE = ROOT / "benchmarks/2026-11-28_P052_v001"


def main():
    start = time.perf_counter()
    results, inputs = {}, {}
    for folder in sorted((BASELINE / "compiled_assets").iterdir()):
        spec_path = folder / "spec.json"
        spec = json.loads(spec_path.read_text())
        inputs[str(spec_path.relative_to(ROOT))] = sha256(spec_path)
        package = ARCHIVE / "reference_pack" / folder.name
        package.mkdir(parents=True, exist_ok=True)
        canonical = Path(spec["reference_metadata"]["path"])
        shutil.copy2(canonical, package / "canonical.png")
        shutil.copy2(folder / "REFERENCE_ANNOTATION_UNAPPROVED.jpg", package / "annotation_UNAPPROVED.jpg")
        inputs[str(canonical)] = sha256(canonical)
        manifest = {
            "schema_version": 1,
            "asset_id": folder.name,
            "joints": {},
            "evidence": {
                "canonical_art": {
                    "path": "canonical.png",
                    "sha256": sha256(package / "canonical.png"),
                    "human_review": {"decision": "pending"},
                },
            },
            "legacy_status": spec["annotation_status"],
            "legacy_hidden_reconstruction_pixels": spec["hidden_reconstruction_pixels"],
        }
        (package / "asset_manifest_PROPOSED.json").write_text(json.dumps(manifest, indent=2))
        results[folder.name] = assess_asset(manifest, package, ["locomotion", "grasp", "gaze", "turn"])
        results[folder.name]["legacy_hidden_reconstruction_pixels"] = spec["hidden_reconstruction_pixels"]
        results[folder.name]["note"] = (
            "Legacy graph/parts not auto-promoted: no reviewed semantic-joint or completed-part contract. Canonical art approval history is preserved; new contract binding is pending."
        )
    poses = {}
    for name in ["A", "B", "C"]:
        path = BASELINE / f"{name}_FRAME_AUDIT.json"
        rows = json.loads(path.read_text())
        inputs[str(path.relative_to(ROOT))] = sha256(path)
        poses[name] = {
            "frames": len(rows),
            "frames_with_flipped_mesh": sum(
                any(m.get("flipped_triangles", 0) > 0 for m in r.get("mesh", {}).values()) for r in rows
            ),
            "unreachable_frames": sum(bool(r.get("unreachable")) for r in rows),
            "kind": "Recount of archived diagnostic data; not a fresh render or independent image observation",
        }
    report = {
        "asset_results": results,
        "archived_pose_diagnostics": poses,
        "audit_wall_s": time.perf_counter() - start,
        "gpu_jobs": 0,
        "render_time_s": None,
        "peak_vram": "not applicable; no GPU job",
        "human_approval": "UNAPPROVED",
        "input_sha256": inputs,
    }
    (ARCHIVE / "readiness_audit.json").write_text(json.dumps(report, indent=2))
    print(json.dumps({"poses": poses, "audit_wall_s": report["audit_wall_s"]}, indent=2))


if __name__ == "__main__":
    main()
