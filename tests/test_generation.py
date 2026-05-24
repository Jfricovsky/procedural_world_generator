"""
Basic tests for the procedural world generator.
Run with: pytest tests/ -q
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
from src.world_generator import generate_world, load_default_params


def test_generate_world_runs():
    """Smoke test: generation completes without error."""
    world = generate_world(seed=42)
    assert "tilemap" in world
    assert "metadata" in world
    assert world["metadata"]["seed"] == 42


def test_reproducibility():
    """Same seed + params must produce identical output."""
    w1 = generate_world(seed=123, params=load_default_params())
    w2 = generate_world(seed=123, params=load_default_params())
    
    assert w1["tilemap"] == w2["tilemap"]
    assert len(w1["rivers"]) == len(w2["rivers"])
    assert len(w1["pois"]) == len(w2["pois"])


def test_biome_ids_valid():
    """All biome IDs in tilemap must be in 0-6 range."""
    world = generate_world(seed=7, params={"width": 64, "height": 64})
    tilemap = np.array(world["tilemap"])
    assert tilemap.min() >= 0
    assert tilemap.max() <= 6


def test_poi_spacing():
    """POIs should respect minimum distance (approximately)."""
    world = generate_world(seed=99)
    pois = world["pois"]
    if len(pois) < 2:
        return
    
    positions = np.array([p["pos"] for p in pois])
    from scipy.spatial.distance import pdist
    min_dist = pdist(positions).min()
    # Allow some tolerance because of greedy nature
    assert min_dist >= 20.0, f"POIs too close: {min_dist:.1f} px"
