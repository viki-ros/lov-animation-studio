"""Audit a painted asset manifest; exit 2 means ineligible, not a render failure."""

import argparse
import json
from pathlib import Path

from lov_anim.asset_readiness import assess_asset


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--capability", action="append", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = assess_asset(json.loads(args.manifest.read_text()), args.manifest.parent, args.capability)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))
    raise SystemExit(0 if result["eligible"] else 2)


if __name__ == "__main__":
    main()
