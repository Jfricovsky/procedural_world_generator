"""
Smoke tests for the procedural world generator.

These tests verify the public API contracts without running any RL inference:
  - generate_world() returns a structurally valid world dict
  - generate_rivers() always returns exactly 3 values
  - generate_biome_map() always produces all 8 biomes when min_frac is set
  - WorldQualityScorer extracts 10 features and returns a valid tier
  - export_to_godot_json() round-trips cleanly

Run with:  pytest tests/ -v
"""

from __future__ import annotations

import numpy as np
import pytest
import sys
import os

# Allow running from project root without installing the package
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))


# ── Fixtures ──────────────────────────────────────────────────────────────────

@pytest.fixture(scope="session")
def small_world():
    """128×128 world generated with all AI components disabled (fast)."""
    from src.world_generator import generate_world, load_default_params

    params = load_default_params()
    params.update({
        "width":  128,
        "height": 128,
        "num_rivers":  4,
        "num_pois":    6,
        "use_rl_curator": False,
        "use_rl_pois":    False,
        "generate_roads": False,
        "use_diffusion_refinement": False,
        "biome_min_frac": 0.03,
    })
    return generate_world(seed=42, params=params)


# ── generate_world() ──────────────────────────────────────────────────────────

class TestGenerateWorld:
    def test_returns_required_keys(self, small_world):
        required = {
            "width", "height", "seed", "tilemap",
            "height_map", "rivers", "river_mask", "lake_mask",
            "road_mask", "pois", "metadata",
        }
        assert required.issubset(small_world.keys())

    def test_tilemap_shape(self, small_world):
        tm = np.array(small_world["tilemap"])
        assert tm.shape == (128, 128)

    def test_tilemap_biome_ids_valid(self, small_world):
        tm = np.array(small_world["tilemap"])
        assert int(tm.min()) >= 0
        assert int(tm.max()) <= 7

    def test_height_map_normalised(self, small_world):
        hm = np.array(small_world["height_map"], dtype=np.float32)
        assert hm.min() >= 0.0
        assert hm.max() <= 1.0

    def test_river_mask_shape(self, small_world):
        rm = np.array(small_world["river_mask"])
        assert rm.shape == (128, 128)

    def test_metadata_present(self, small_world):
        md = small_world["metadata"]
        assert "version" in md
        assert md["width"] == 128
        assert md["height"] == 128

    def test_deterministic(self):
        """Same seed + params → identical tilemap."""
        from src.world_generator import generate_world, load_default_params
        params = load_default_params()
        params.update({
            "width": 64, "height": 64, "num_rivers": 2, "num_pois": 4,
            "use_rl_curator": False, "use_rl_pois": False,
            "generate_roads": False, "use_diffusion_refinement": False,
        })
        w1 = generate_world(seed=7, params=params)
        w2 = generate_world(seed=7, params=params)
        assert w1["tilemap"] == w2["tilemap"]


# ── generate_rivers() ─────────────────────────────────────────────────────────

class TestGenerateRivers:
    def test_always_returns_three_values(self):
        """Regression: early-exit path must return 3 values not 2."""
        from src.feature_generators import generate_rivers

        elev = np.random.default_rng(0).uniform(0, 1, (64, 64)).astype(np.float32)
        result = generate_rivers(elev, num_rivers=0)
        assert len(result) == 3, "generate_rivers must always return (rivers, river_mask, lake_mask)"

    def test_normal_run_returns_three_values(self):
        from src.feature_generators import generate_rivers

        elev = np.random.default_rng(1).uniform(0, 1, (64, 64)).astype(np.float32)
        rivers, river_mask, lake_mask = generate_rivers(elev, num_rivers=3, seed=1)
        assert isinstance(rivers, list)
        assert river_mask.shape == (64, 64)
        assert lake_mask.shape  == (64, 64)

    def test_river_mask_is_boolean(self):
        from src.feature_generators import generate_rivers

        elev = np.random.default_rng(2).uniform(0, 1, (64, 64)).astype(np.float32)
        _, river_mask, _ = generate_rivers(elev, num_rivers=2, seed=2)
        assert river_mask.dtype == bool


# ── generate_biome_map() ──────────────────────────────────────────────────────

class TestGenerateBiomeMap:
    def test_all_8_biomes_present_with_min_frac(self):
        """min_frac=0.03 guarantees all 8 biomes appear on any 256×256 map."""
        from src.biome_generator import generate_biome_map
        from src.noise_utils import generate_fbm

        rng   = np.random.default_rng(99)
        elev  = generate_fbm(256, 256, seed=0,  scale=0.048)
        temp  = generate_fbm(256, 256, seed=1001, scale=0.020)
        moist = generate_fbm(256, 256, seed=2002, scale=0.024)

        result = generate_biome_map(elev, temp, moist, {"biome_min_frac": 0.03})
        biome_id = result["biome_id"]
        present = set(int(b) for b in np.unique(biome_id))
        assert present == set(range(8)), f"Expected all 8 biomes, got {present}"

    def test_output_keys(self):
        from src.biome_generator import generate_biome_map
        from src.noise_utils import generate_fbm

        elev  = generate_fbm(64, 64, seed=0)
        temp  = generate_fbm(64, 64, seed=1)
        moist = generate_fbm(64, 64, seed=2)
        result = generate_biome_map(elev, temp, moist)
        assert {"biome_id", "resource_density", "tree_density", "rock_density"}.issubset(result.keys())


# ── WorldQualityScorer ────────────────────────────────────────────────────────

class TestWorldQualityScorer:
    def test_feature_vector_length(self, small_world):
        from src.world_quality_scorer import extract_features
        feat = extract_features(small_world)
        assert feat.shape == (10,)

    def test_features_in_range(self, small_world):
        from src.world_quality_scorer import extract_features
        feat = extract_features(small_world)
        assert feat.min() >= 0.0
        assert feat.max() <= 1.0 + 1e-6

    def test_scorer_returns_valid_tier(self, small_world):
        from src.world_quality_scorer import build_scorer, score_world, TIER_LABELS
        model  = build_scorer()
        result = score_world(small_world, model)
        assert result["tier"] in TIER_LABELS
        assert 0 <= result["score_pct"] <= 100
        assert len(result["features"]) == 10


# ── Exporter ──────────────────────────────────────────────────────────────────

class TestExporter:
    def test_export_roundtrip(self, small_world):
        """export_to_godot_json should produce valid JSON-serialisable output."""
        import json
        from src.exporters import export_to_godot_json

        exported = export_to_godot_json(small_world)
        # Should be serialisable
        raw = json.dumps(exported)
        restored = json.loads(raw)
        assert "tilemap" in restored
        assert "metadata" in restored
