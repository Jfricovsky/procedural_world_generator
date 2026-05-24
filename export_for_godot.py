"""
export_for_godot.py — Generate world and optionally push JSON to Godot WorldViewer.

Usage:
    python export_for_godot.py                         # seed 42 → output/world_data.json only
    python export_for_godot.py --seed 7                # custom seed
    python export_for_godot.py --godot-dir PATH      # also copy to Godot data folder
    python export_for_godot.py --seed 7 --no-rl        # faster generation

The script always writes output/world_data.json. Copy to Godot is optional (--godot-dir).
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

# Default local output (relative to cwd when run from project root)
OUTPUT_JSON = Path("output/world_data.json")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate world → export for Godot")
    parser.add_argument("--seed", type=int, default=42, help="RNG seed")
    parser.add_argument("--no-rl", action="store_true", help="Disable RL POI")
    parser.add_argument("--no-diffusion", action="store_true", help="Disable diffusion refiner")
    parser.add_argument(
        "--godot-dir",
        type=Path,
        default=None,
        help="Optional: copy world_data.json into this folder (e.g. WorldViewer/data)",
    )
    args = parser.parse_args()

    print(f"\n{'=' * 60}")
    print(f"  Generating world  (seed={args.seed})")
    print(f"{'=' * 60}\n")

    from src.world_generator import generate_world, load_default_params, save_world

    params = load_default_params()
    if args.no_rl:
        params["use_rl_pois"] = False
    if args.no_diffusion:
        params["use_diffusion_refinement"] = False

    t0 = time.perf_counter()
    world = generate_world(seed=args.seed, params=params)
    print(f"\n  Generation: {time.perf_counter() - t0:.1f}s")

    OUTPUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    save_world(world, str(OUTPUT_JSON))
    print(f"\n  [Export] Wrote {OUTPUT_JSON.resolve()}")

    with open(OUTPUT_JSON, "r", encoding="utf-8") as f:
        exported = json.load(f)

    checks = {
        "river_mask_flat": "rivers (mask)",
        "lake_mask_flat": "lakes",
        "road_mask_flat": "roads (mask)",
        "road_polylines": "roads (polylines)",
        "shade_flat": "hillshade",
        "rivers": "river polylines",
        "biome_colors": "biome palette",
        "tilemap": "tilemap",
    }

    print("\n  Field check:")
    all_ok = True
    for key, label in checks.items():
        val = exported.get(key)
        if val is None:
            print(f"    ✗ MISSING  {label:30s} ({key})")
            all_ok = False
        elif isinstance(val, list):
            print(f"    ✓ ok       {label:30s} — {len(val)} items")
        else:
            print(f"    ✓ ok       {label:30s}")

    if not all_ok:
        print("\n  ⚠ Some fields are missing — Godot may use fallbacks.")
        sys.exit(1)

    if args.godot_dir is not None:
        godot_dir = args.godot_dir.expanduser().resolve()
        godot_dir.mkdir(parents=True, exist_ok=True)
        dest = godot_dir / "world_data.json"
        shutil.copy2(OUTPUT_JSON, dest)
        size_mb = dest.stat().st_size / 1_048_576
        print(f"\n  [Godot Export] Copied → {dest}  ({size_mb:.2f} MB)")
        print("  Press F5 in Godot to reload the scene.\n")
    else:
        print("\n  No --godot-dir set — JSON saved locally only.")
        print("  To copy to Godot: python export_for_godot.py --godot-dir /path/to/WorldViewer/data\n")

    print(f"{'=' * 60}")
    print("  Done.")
    print(f"{'=' * 60}\n")


if __name__ == "__main__":
    main()
