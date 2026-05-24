#!/usr/bin/env python3
"""
Standalone preview generator for the procedural world.
Bypasses Streamlit completely.

Usage:
    python generate_preview.py
    python generate_preview.py --seed 123 --bias 0.08
"""

import sys
import argparse
from pathlib import Path

# Ensure we can import from src/
project_root = Path(__file__).parent.resolve()
sys.path.insert(0, str(project_root))

import numpy as np
import matplotlib.pyplot as plt
import importlib

import src.world_generator as wg
import src.biome_generator as bg
import src.visualizer as vis

# Force reload in case of caching
importlib.reload(wg)
importlib.reload(bg)
importlib.reload(vis)


def main():
    parser = argparse.ArgumentParser(description="Generate a correct procedural world preview PNG")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--bias", type=float, default=0.06, help="moisture_bias (higher = more Forest)")
    parser.add_argument("--output", type=str, default="preview_seed42.png", help="Output PNG filename")
    args = parser.parse_args()

    print(f"Generating world (seed={args.seed}, moisture_bias={args.bias})...")

    params = wg.load_default_params()
    params["moisture_bias"] = args.bias

    world = wg.generate_world(seed=args.seed, params=params)

    tilemap = np.array(world["tilemap"])
    print("\nBiome distribution:")
    names = ["Ocean", "Beach", "Plains", "Forest", "Desert", "Mountains", "Snow"]
    for b, name in enumerate(names):
        pct = 100 * np.sum(tilemap == b) / tilemap.size
        if pct > 0.1:
            print(f"  {name:10s}: {pct:5.1f}%")

    print("\nCreating high-quality preview image...")
    fig = vis.visualize_world(
        world,
        figsize=(16, 11),
        title=f"Procedural World — Seed {args.seed}  (bias={args.bias})"
    )

    output_path = project_root / args.output
    fig.savefig(
        output_path,
        dpi=220,
        bbox_inches="tight",
        facecolor=fig.get_facecolor(),
        edgecolor="none"
    )
    plt.close(fig)

    print(f"\n✅ Saved preview → {output_path}")
    print("Open the PNG to see the correct balanced map (mostly green + light green with small orange pockets).")


if __name__ == "__main__":
    main()