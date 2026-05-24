"""
Procedural 2D World Generator — AI/ML Portfolio
================================================
Pipeline:
  1. Multi-layer FBM noise      (elevation · temperature · moisture)
  2. Diffusion terrain refinement  (lightweight U-Net)        ← AI ①
  3. RL world curation             (climate / biome search)   ← AI ②
  4. Biome assignment              (8 biomes, score-based)
  5. RL POI placement (v3)         (PPO + SE-CNN)             ← AI ③  ★
  6. River + lake carving          (watershed hydrology)
  7. Road network                  (MST + terrain A*)         ← AI ④
  8. Structured JSON export        (Godot-ready)
"""

import json
import os
import time
import numpy as np
from typing import Dict, Any, Optional

from .noise_utils import generate_fbm
from .biome_generator import generate_biome_map, BIOME_DEFINITIONS, get_default_biome_rules
from .diffusion_refiner import create_terrain_refiner
from .rl_poi_placer import place_pois_with_rl
from .exporters import export_to_godot_json, BIOME_PALETTE


# ─────────────────────────────────────────────────────────────────────────────
# Default parameters
# ─────────────────────────────────────────────────────────────────────────────

def load_default_params() -> Dict[str, Any]:
    """Default parameters tuned for portfolio-quality 512×512 worlds."""
    return {
        "width":  512,
        "height": 512,

        # ── Noise layers ──────────────────────────────────────────────────────
        "height_noise": {
            "scale": 0.048,
            "octaves": 5,
            "persistence": 0.52,
            "lacunarity": 2.05
        },
        # Higher persistence (0.55) retains more high-frequency detail so
        # mountain peaks are rugged and valleys are sharper — the z_factor=5.5
        # hillshade then turns this into dramatic visual cliffs.
        "elevation_noise": {
            "scale": 0.042, "octaves": 6,
            "persistence": 0.55, "lacunarity": 2.1,
        },
        # Ultra-low frequency climate noise → large continent-scale biome zones
        # (~80-120 tile wavelength).  scale=0.012-0.014 gives coherent regions
        # dozens of tiles wide — the "game map" look with clearly distinct zones.
        "moisture_noise": {
            "scale": 0.014, "octaves": 2,
            "persistence": 0.55, "lacunarity": 2.0,
        },
        "temperature_noise": {
            "scale": 0.012, "octaves": 2,
            "persistence": 0.50, "lacunarity": 2.0,
        },

        # Low bias so the curator can explore both wet AND dry configurations,
        # allowing Desert (needs moisture < 0.25) to actually form.
        "temperature_bias": 0.0,
        "moisture_bias":    0.05,

        # ── Biome system ──────────────────────────────────────────────────────
        "biome_rules": get_default_biome_rules(),

        # ── AI: Diffusion refinement ──────────────────────────────────────────
        # Lighter diffusion strength preserves the rugged high-frequency
        # terrain detail that higher persistence now produces.
        "use_diffusion_refinement": True,
        "diffusion_strength":       0.50,

        # ── AI: World curator + RL POI placement ★ ────────────────────────────
        "use_rl_curator":          True,
        "use_rl_pois":             True,
        "rl_model_path":           "models/poi_placer_ppo.zip",
        "rl_headwater_model_path": "models/headwater_selector_ppo.zip",
        "num_pois":                22,
        "min_poi_distance":        27.0,

        # ── Rivers ────────────────────────────────────────────────────────────
        "num_rivers": 12,

        # ── Road network ──────────────────────────────────────────────────────
        "generate_roads": True,
        "road_width":     2,

        # ── Caves ────────────────────────────────────────────────────────────
        "cave_params": {
            "density": 0.335,
            "iterations": 3,
            "noise_scale": 0.115
        },
    }


# ─────────────────────────────────────────────────────────────────────────────
# Main generation function
# ─────────────────────────────────────────────────────────────────────────────

def generate_world(
    seed: int = 42,
    params: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Generate a complete procedural world and return a Godot-ready dict.

    The RL POI placement agent is always attempted first; greedy fallback
    activates only when no trained model exists (i.e. before first training run).

    Args:
        seed:   Master random seed — identical seed+params → identical world.
        params: Override any default parameters.

    Returns:
        World dict with keys: width, height, seed, tilemap, rivers, pois,
        biome_legend, metadata.  Pass directly to export_to_godot_json().
    """
    t0 = time.perf_counter()
    step_times: Dict[str, float] = {}

    if params is None:
        params = load_default_params()

    w = int(params.get("width",  512))
    h = int(params.get("height", 512))
    num_rivers    = int(params.get("num_rivers", 12))
    num_pois      = int(params.get("num_pois",   22))
    use_rl        = bool(params.get("use_rl_pois", True))
    gen_roads     = bool(params.get("generate_roads", True))

    print(f"\n{'='*60}")
    print(f"  World Generator v3.1  |  seed={seed}  |  {w}×{h}")
    print(f"  RL POI: {'✓ v3 SE-CNN' if use_rl else '✗ greedy'}  |  Rivers: {num_rivers}  |  Roads: {'✓' if gen_roads else '✗'}")
    print(f"{'='*60}")

    # ── 1. Noise layers ───────────────────────────────────────────────────────
    _t = time.perf_counter()
    print("[1/7] Generating noise layers …")
    elev_key = "elevation_noise" if "elevation_noise" in params else "height_noise"
    elevation   = generate_fbm(w, h, seed,        **params.get(elev_key, {}))
    temperature = generate_fbm(w, h, seed + 1001, **params.get("temperature_noise", {}))
    moisture    = generate_fbm(w, h, seed + 2002, **params.get("moisture_noise", {}))
    step_times["noise"] = round(time.perf_counter() - _t, 3)

    # Store pre-diffusion elevation for before/after comparison in dashboard
    elevation_raw = elevation.copy()

    # ── 2. Diffusion terrain refinement (AI ①) ────────────────────────────────
    _t = time.perf_counter()
    if params.get("use_diffusion_refinement", True):
        print("[2/7] Diffusion terrain refinement (U-Net) …")
        refiner   = create_terrain_refiner(device="cpu")
        elevation = refiner.refine(elevation, strength=params.get("diffusion_strength", 0.65))
    else:
        print("[2/7] Diffusion refinement skipped.")
    step_times["diffusion"] = round(time.perf_counter() - _t, 3)

    # ── 3. RL world curation — climate tuning (AI ②) ─────────────────────────
    _t = time.perf_counter()
    curator_meta: Dict[str, Any] = {"enabled": False}
    if params.get("use_rl_curator", True):
        print("[3/7] ★ RL world curation (climate layout) …")
        from .rl_world_curator import curate_climate_layers
        temperature, moisture, curator_meta = curate_climate_layers(
            elevation, temperature, moisture, params, seed=seed + 5005
        )
        curator_meta["enabled"] = True
        print(
            f"      Curator Δmoist={curator_meta.get('moisture_delta', 0):+.3f} "
            f"Δtemp={curator_meta.get('temperature_delta', 0):+.3f} "
            f"score={curator_meta.get('layout_score', 0):.2f}"
        )
    else:
        temperature = np.clip(temperature + params.get("temperature_bias", 0.06), 0.0, 1.0)
        moisture    = np.clip(moisture    + params.get("moisture_bias",    0.25), 0.0, 1.0)
        print("[3/7] World curation skipped.")
    step_times["curator"] = round(time.perf_counter() - _t, 3)

    # ── 4. Biome assignment ───────────────────────────────────────────────────
    _t = time.perf_counter()
    print("[4/7] Assigning biomes …")
    biome_data       = generate_biome_map(elevation, temperature, moisture, params)
    biome_id_map     = biome_data["biome_id"]
    resource_density = biome_data["resource_density"]
    step_times["biomes"] = round(time.perf_counter() - _t, 3)

    # ── 5. Rivers + Lakes ─────────────────────────────────────────────────────
    _t = time.perf_counter()
    print("[5/7] Carving rivers & lakes …")
    from .feature_generators import generate_rivers
    elevation_carved     = elevation.copy()
    rl_hw_path           = params.get("rl_headwater_model_path", "models/headwater_selector_ppo.zip")
    use_rl_hw            = os.path.exists(rl_hw_path)
    if use_rl_hw:
        print(f"      ★ RL headwater selector active → {rl_hw_path}")
    rivers_raw, river_mask, lake_mask = generate_rivers(
        elevation_carved, num_rivers=num_rivers, seed=seed + 3000,
        biome_map=biome_id_map,
        rl_headwater_path=rl_hw_path if use_rl_hw else None,
        carve_amount=float(params.get("carve_amount", 0.06)),
    )
    rivers = [[[int(x), int(y)] for x, y in r] for r in rivers_raw]

    # Build water proximity map for v3 RL (normalised distance to any water)
    combined_water = river_mask | lake_mask
    water_proximity = _compute_water_proximity(combined_water)

    river_cells = int(np.sum(river_mask))
    lake_cells  = int(np.sum(lake_mask))
    river_pct   = 100.0 * river_cells / max(w * h, 1)
    print(
        f"      Rivers: {len(rivers)} channels, {river_cells:,} tiles ({river_pct:.1f}%)  |"
        f"  Lakes: {lake_cells:,} tiles"
    )
    step_times["rivers"] = round(time.perf_counter() - _t, 3)

    # ── 6. RL POI placement (AI ③ ★) ──────────────────────────────────────────
    _t = time.perf_counter()
    print("[6/7] ★ RL POI placement (v3 SE-CNN) …")
    rl_model_path = params.get("rl_model_path", "models/poi_placer_ppo.zip")
    poi_debug: Dict[str, Any] = {}
    min_poi_dist = float(params.get("min_poi_distance", 27.0))

    if use_rl:
        if os.path.exists(rl_model_path):
            print(f"      Loading PPO model → {rl_model_path}")
        else:
            print("      No PPO model — reward-guided placement (train: python train_rl_agent.py).")
        raw_pois, poi_debug = place_pois_with_rl(
            biome_map=biome_id_map,
            resource_density=resource_density,
            model_path=rl_model_path,
            num_pois=num_pois,
            min_distance=min_poi_dist,
            seed=seed + 4004,
            elevation=elevation,
            water_mask=water_proximity,
        )
        poi_method = poi_debug.get("method", "rl_ppo")
    else:
        print("      RL disabled — reward-guided placement.")
        from .rl_poi_placer import place_pois_reward_greedy
        raw_pois = place_pois_reward_greedy(
            biome_id_map, resource_density, num_pois,
            min_distance=min_poi_dist, seed=seed + 4004,
            elevation=elevation, water_mask=water_proximity,
        )
        poi_debug  = {"method": "reward_greedy", "rl_placed": 0}
        poi_method = "reward_greedy"

    poi_type_cycle = ["dungeon", "shrine", "ruin", "village", "ancient_tree"]
    pois = []
    for i, p in enumerate(raw_pois):
        pos = p.get("pos", [0, 0])
        pois.append({
            "pos":      [int(pos[0]), int(pos[1])],
            "type":     p.get("type", poi_type_cycle[i % len(poi_type_cycle)]),
            "score":    round(float(p.get("score", 1.0)), 4),
            "biome_id": int(p.get("biome_id", p.get("biome", int(biome_id_map[pos[1], pos[0]])))),
        })
    rl_n = poi_debug.get("rl_placed", 0) if use_rl else 0
    print(f"      Placed {len(pois)}/{num_pois} POIs via {poi_method} (RL core: {rl_n}).")
    step_times["poi"] = round(time.perf_counter() - _t, 3)

    # ── 7. Road network (AI ④ — MST + A*) ────────────────────────────────────
    _t = time.perf_counter()
    road_mask  = np.zeros((h, w), dtype=bool)
    road_paths: list = []
    if gen_roads and len(pois) >= 2:
        print("[7/7] ★ Road network (MST + terrain A*) …")
        from .road_generator import generate_road_network
        road_mask, road_paths = generate_road_network(
            pois, elevation_carved, river_mask | lake_mask,
            seed=seed + 6000,
            road_width=int(params.get("road_width", 2)),
        )
        road_tiles = int(np.sum(road_mask))
        print(f"      Roads: {len(road_paths)} segments, {road_tiles:,} tiles")
    else:
        print("[7/7] Road network skipped.")
    step_times["roads"] = round(time.perf_counter() - _t, 3)

    # ── Caves ─────────────────────────────────────────────────────────────────
    cave_params = params.get("cave_params", {})
    if cave_params.get("enabled", True) and cave_params.get("density", 0) > 0:
        from .feature_generators import generate_caves
        cave_map = generate_caves(
            w, h, seed + 2002,
            density=cave_params.get("density", 0.34),
            iterations=cave_params.get("iterations", 3),
            noise_scale=cave_params.get("noise_scale", 0.12),
        ).tolist()
    else:
        cave_map = np.zeros((h, w), dtype=bool).tolist()

    # ── Build output ──────────────────────────────────────────────────────────
    elapsed = time.perf_counter() - t0
    print(f"\n✓ World generated in {elapsed:.1f}s  {step_times}")
    print(f"  Biome dist: { {BIOME_PALETTE[b][0]: int(np.sum(biome_id_map == b)) for b in range(8) if np.any(biome_id_map == b)} }")

    return {
        "width":        w,
        "height":       h,
        "seed":         seed,
        "tilemap":      biome_id_map.astype(np.int16).tolist(),
        "height_map":   elevation_carved.astype(np.float32).tolist(),
        "height_map_raw": elevation_raw.astype(np.float32).tolist(),
        "rivers":       rivers,
        "river_mask":   river_mask.tolist(),
        "lake_mask":    lake_mask.tolist(),
        "road_mask":    road_mask.tolist(),
        "road_paths":   road_paths,
        "pois":         pois,
        "cave_map":     cave_map,
        "resource_density": resource_density.astype(np.float32).tolist(),
        "biome_legend": {str(bid): name for bid, (name, _) in BIOME_PALETTE.items()},
        "metadata": {
            "seed":              seed,
            "width":             w,
            "height":            h,
            "version":           "3.1-ai-portfolio",
            "num_biomes":        8,
            "num_rivers":        len(rivers),
            "num_rivers_requested": num_rivers,
            "river_tiles":       river_cells,
            "lake_tiles":        lake_cells,
            "num_pois":          len(pois),
            "num_pois_requested": num_pois,
            "poi_method":        poi_method,
            "road_segments":     len(road_paths),
            "curator":           curator_meta,
            "poi_placement":     poi_debug,
            "rl_headwater_active": use_rl_hw,
            "ai_components": [
                "diffusion_refiner (U-Net)",
                "rl_world_curator_v2 (climate grid-search + river potential)",
                "rl_river_headwater (PPO seed selection)",
                "rl_poi_placer_v3 (PPO + SE-CNN, 6-ch obs)",
                "road_generator (MST + terrain A*)",
            ],
            "step_times_s":      step_times,
            "generation_time_s": round(elapsed, 2),
        },
    }


def _compute_water_proximity(water_mask: np.ndarray) -> np.ndarray:
    """
    Normalised proximity to any water tile (rivers + lakes), used as
    observation channel 5 in the RL v3 agent.

    Returns float32 array in [0, 1] where 1.0 = adjacent to water.
    """
    from scipy.ndimage import distance_transform_edt, gaussian_filter
    if not water_mask.any():
        return np.zeros(water_mask.shape, dtype=np.float32)
    dist = distance_transform_edt(~water_mask).astype(np.float32)
    dist = gaussian_filter(dist, sigma=3.0)
    max_d = float(dist.max()) or 1.0
    return np.clip(1.0 - dist / max_d, 0.0, 1.0)


def save_world(world: Dict[str, Any], filepath: str) -> None:
    """Save world to compact JSON (use this instead of raw json.dump)."""
    export_to_godot_json(world, filepath)


# ─────────────────────────────────────────────────────────────────────────────
# CLI entry point
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Procedural World Generator v3")
    parser.add_argument("--seed",   type=int,   default=42)
    parser.add_argument("--output", type=str,   default="output/world_data.json")
    parser.add_argument("--no-rl",  action="store_true", help="Disable RL POI placement")
    parser.add_argument("--no-diffusion", action="store_true")
    args = parser.parse_args()

    params = load_default_params()
    if args.no_rl:
        params["use_rl_pois"] = False
    if args.no_diffusion:
        params["use_diffusion_refinement"] = False

    world = generate_world(seed=args.seed, params=params)
    save_world(world, args.output)