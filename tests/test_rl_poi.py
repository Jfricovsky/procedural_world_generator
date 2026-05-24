"""Tests for RL / reward-guided POI placement."""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
from src.rl_poi_placer import (
    build_placement_candidates,
    place_pois_reward_greedy,
    place_pois_with_rl,
    N_CANDIDATES,
)
from src.rl_world_curator import curate_climate_layers, score_world_layout
from src.biome_generator import generate_biome_map


def test_candidates_nonempty():
    biome = np.random.randint(0, 8, (128, 128))
    res = np.random.rand(128, 128).astype(np.float32)
    cands = build_placement_candidates(biome, res, min_distance=20.0)
    assert len(cands) >= 10
    assert len(cands) <= N_CANDIDATES


def test_reward_greedy_fills_count():
    elev = np.random.rand(128, 128).astype(np.float32)
    temp = np.random.rand(128, 128).astype(np.float32)
    moist = np.random.rand(128, 128).astype(np.float32)
    data = generate_biome_map(elev, temp, moist)
    pois = place_pois_reward_greedy(
        data["biome_id"], data["resource_density"], num_pois=18, min_distance=22.0, seed=7
    )
    assert len(pois) == 18


def test_place_pois_with_rl_returns_debug():
    elev = np.random.rand(128, 128).astype(np.float32)
    temp = np.random.rand(128, 128).astype(np.float32)
    moist = np.random.rand(128, 128).astype(np.float32)
    data = generate_biome_map(elev, temp, moist)
    pois, dbg = place_pois_with_rl(
        data["biome_id"],
        data["resource_density"],
        model_path="models/nonexistent.zip",
        num_pois=12,
        min_distance=20.0,
        seed=1,
    )
    assert len(pois) == 12
    assert dbg["total_placed"] == 12


def test_curator_improves_or_runs():
    elev = np.random.rand(64, 64).astype(np.float32)
    temp = np.random.rand(64, 64).astype(np.float32)
    moist = np.random.rand(64, 64).astype(np.float32)
    t2, m2, meta = curate_climate_layers(elev, temp, moist, {"moisture_bias": 0.1}, seed=3)
    assert t2.shape == temp.shape
    assert meta["enabled"] is not True  # meta doesn't have enabled - curator adds in world_gen
    assert "layout_score" in meta
    bio = generate_biome_map(elev, t2, m2)
    s = score_world_layout(bio["biome_id"], bio["resource_density"])
    assert isinstance(s, float)
