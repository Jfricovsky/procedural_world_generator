"""
RL World Curator — macro layout optimization.

Runs after noise layers, before biome assignment. Searches a 5×5 grid of
climate adjustments (moisture / temperature bias) and picks the layout that
maximises a multi-objective quality score:

  • Biome diversity (Shannon entropy over 8 biomes)
  • Playable fraction (meadow / forest / hills / swamp)
  • Desert / forest / mountain targets
  • Resource spread (std of resource_density)
  • River potential  ← NEW v2: estimates how well moisture+elevation
                              will support a varied river network

The river potential term means the curator now favours climate configurations
that produce river networks with good spatial coverage — not just good biomes.
This is the "physics-informed ML boundary conditions" story: RL tunes the
inputs to a physics engine (watershed hydrology) for better outputs.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from .biome_generator import generate_biome_map

# Biome ids: 0 meadow, 1 forest, 2 hills, 3 swamp, 4 tundra, 5 desert, 6 mountains, 7 snow
PLAYABLE_BIOMES = {0, 1, 2, 3}
HARD_BIOMES     = {6, 7}


# ── River potential scoring (Option A) ────────────────────────────────────────

def score_river_potential(
    elevation: np.ndarray,
    moisture: np.ndarray,
    *,
    num_quadrant_samples: int = 4,
) -> float:
    """
    Estimate river-network quality from elevation + moisture without running
    the full watershed pipeline. Fast O(n) numpy — ~0.3 ms on 128×128.

    Score components
    ----------------
    elevation_relief : std(elevation) weighted by mean(moisture)
        High relief + high moisture = mountain runoff → good rivers.
    quadrant_coverage : fraction of quadrants that contain a "drainable"
        region (cells where elevation > 60th percentile of that quadrant,
        i.e. potential headwaters exist in all corners of the map).
    moisture_gradient : std(moisture) penalised if moisture is too uniform
        (flat moisture = boring single-corridor river systems).
    moisture_floor : bonus when mean(moisture) > 0.35 so enough rainfall
        exists to form visible channels.

    Returns a score in roughly [0, 4].
    """
    h, w = elevation.shape

    # ── elevation relief × moisture ───────────────────────────────────────────
    elev_std  = float(np.std(elevation))
    moist_avg = float(np.mean(moisture))
    relief_score = elev_std * moist_avg * 8.0     # ~0–2 for typical maps

    # ── quadrant headwater coverage ───────────────────────────────────────────
    mh, mw = h // 2, w // 2
    quads = [
        elevation[:mh, :mw],
        elevation[:mh, mw:],
        elevation[mh:, :mw],
        elevation[mh:, mw:],
    ]
    covered = 0
    for q in quads:
        p60 = float(np.percentile(q, 60))
        high_frac = float(np.mean(q > p60))
        # A quadrant "has headwaters" if at least 15 % of it is elevated
        if high_frac >= 0.15:
            covered += 1
    coverage_score = (covered / 4.0) * 1.5   # 0 → 1.5

    # ── moisture gradient (spatial variability) ───────────────────────────────
    moist_std = float(np.std(moisture))
    gradient_score = np.clip(moist_std * 4.0, 0.0, 0.8)

    # ── moisture floor bonus ─────────────────────────────────────────────────
    floor_bonus = 0.5 if moist_avg > 0.35 else 0.0

    return float(relief_score + coverage_score + gradient_score + floor_bonus)


def score_world_layout(
    biome_id: np.ndarray,
    resource_density: np.ndarray,
    elevation: Optional[np.ndarray] = None,
    moisture: Optional[np.ndarray] = None,
    *,
    target_desert: float = 0.14,
    target_forest: float = 0.22,
    target_mountain: float = 0.12,
) -> float:
    """
    Multi-objective layout score (higher = better).

    Components
    ----------
    Biome diversity (Shannon entropy) · playable fraction · desert/forest/
    mountain targets · resource spread · river potential (when elev+moist
    provided).
    """
    flat = biome_id.ravel()
    n    = max(len(flat), 1)
    counts = np.bincount(flat.astype(np.int32), minlength=8).astype(np.float64)
    fracs  = counts / n

    # Shannon entropy (normalised by log(8))
    nz      = fracs[fracs > 1e-6]
    entropy = float(-np.sum(nz * np.log(nz + 1e-12))) / np.log(8.0)

    # All-8-biomes bonus: reward every biome that has at least 1% coverage.
    present_count  = int(np.sum(counts >= n * 0.01))
    all_biome_bonus = float(present_count) * 0.40   # up to +3.2 for all 8

    # Asymmetric target penalties — missing a biome hurts far more than excess.
    # Desert:    absence is penalised 3× harder than having too much.
    desert_absent  = max(0.0, target_desert  - fracs[5]) * 7.0
    desert_excess  = max(0.0, fracs[5] - target_desert - 0.10) * 2.5
    desert_pen     = desert_absent + desert_excess

    # Tundra:    ensure at least 6 % coverage (cold biome should be visible).
    tundra_pen     = max(0.0, 0.06 - fracs[4]) * 4.0

    # Forest:    penalise both absence and extreme dominance.
    forest_pen     = max(0.0, target_forest  - fracs[1]) * 2.0 \
                   + max(0.0, fracs[1] - target_forest - 0.15) * 3.0

    # Mountains / Snow: only penalise excess (they're naturally rare).
    mountain_pen   = max(0.0, fracs[6] - target_mountain - 0.08) * 3.0
    snow_pen       = max(0.0, fracs[7] - 0.10) * 2.0

    playable = float(sum(fracs[b] for b in PLAYABLE_BIOMES))
    hard     = float(sum(fracs[b] for b in HARD_BIOMES))
    res_std  = float(np.std(resource_density))
    res_mean = float(np.mean(resource_density))

    river_score = 0.0
    if elevation is not None and moisture is not None:
        river_score = score_river_potential(elevation, moisture) * 0.6

    return float(
        entropy * 3.5
        + all_biome_bonus          # ← reward every biome that shows up
        + playable * 2.0
        - desert_pen
        - tundra_pen
        - forest_pen
        - mountain_pen
        - snow_pen
        - hard * 0.8
        + res_std  * 4.0
        + res_mean * 0.6
        + river_score
    )


def curate_climate_layers(
    elevation: np.ndarray,
    temperature: np.ndarray,
    moisture: np.ndarray,
    params: Optional[Dict[str, Any]] = None,
    *,
    proxy_size: int = 128,
    seed: int = 0,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    """
    Pick best moisture/temperature fields from a local search grid.

    Works on a downscaled proxy for speed, then applies the winning deltas
    to the full-resolution arrays.
    """
    params = params or {}
    h, w = elevation.shape
    rng = np.random.default_rng(seed)

    m0 = float(params.get("moisture_bias", 0.0))
    t0 = float(params.get("temperature_bias", 0.0))
    target_desert = float(params.get("curator_target_desert", 0.14))
    target_forest = float(params.get("curator_target_forest", 0.22))

    if h > proxy_size or w > proxy_size:
        from scipy.ndimage import zoom

        zy, zx = proxy_size / h, proxy_size / w
        elev_s = zoom(elevation.astype(np.float32), (zy, zx), order=1)
        temp_s = zoom(temperature.astype(np.float32), (zy, zx), order=1)
        moist_s = zoom(moisture.astype(np.float32), (zy, zx), order=1)
    else:
        elev_s, temp_s, moist_s = elevation, temperature, moisture

    moisture_deltas = [-0.10, -0.05, 0.0, 0.05, 0.10]
    temp_deltas = [-0.08, -0.04, 0.0, 0.04, 0.08]

    best_score            = -1e18
    best_dm, best_dt      = 0.0, 0.0
    best_fracs: Dict[str, float] = {}
    best_river_potential  = 0.0

    for dm in moisture_deltas:
        for dt in temp_deltas:
            m = np.clip(moist_s + m0 + dm, 0.0, 1.0)
            t = np.clip(temp_s + t0 + dt, 0.0, 1.0)
            bio = generate_biome_map(elev_s, t, m, params)
            s = score_world_layout(
                bio["biome_id"],
                bio["resource_density"],
                elev_s,   # ← pass proxy elevation …
                m,        # … and adjusted moisture for river scoring
                target_desert=target_desert,
                target_forest=target_forest,
            )
            if s > best_score:
                best_score = s
                best_dm, best_dt = dm, dt
                counts = np.bincount(bio["biome_id"].ravel(), minlength=8)
                tot = max(counts.sum(), 1)
                best_fracs = {
                    "meadow":    counts[0] / tot,
                    "forest":    counts[1] / tot,
                    "desert":    counts[5] / tot,
                    "mountains": counts[6] / tot,
                }
                best_river_potential = score_river_potential(elev_s, m)

    temperature_out = np.clip(temperature + t0 + best_dt, 0.0, 1.0)
    moisture_out    = np.clip(moisture    + m0 + best_dm, 0.0, 1.0)

    meta = {
        "method":              "heuristic_grid_search_v2",
        "moisture_delta":      round(best_dm, 4),
        "temperature_delta":   round(best_dt, 4),
        "layout_score":        round(best_score, 4),
        "river_potential":     round(best_river_potential, 4),
        "proxy_biome_fracs":   {k: round(v, 4) for k, v in best_fracs.items()},
    }
    return temperature_out, moisture_out, meta
