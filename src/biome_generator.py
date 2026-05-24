"""
Advanced Biome System — 8-biome score-based assignment with spatial smoothing.

Pipeline (all stages configurable, defaults tuned for 512×512):

  Stage 1 — Input smoothing (biome_input_sigma, default 1.2):
    Gaussian-blur temperature + moisture before scoring.  Elevation is NOT
    blurred — keeps mountain/snow boundaries sharp.

  Stage 2 — Score smoothing (biome_score_sigma, default 0.8):
    Gaussian-blur each biome's score map before argmax.  Reduces boundary
    flickering where two biomes are nearly tied.

  Stage 3 — Minimum-presence enforcement:
    Guarantees each biome covers at least biome_min_frac of the map by
    re-assigning the best-scoring unused cells.  Runs BEFORE the GBI pass
    so the enforced cells get smoothed into coherent regions rather than
    appearing as isolated forced pixels.

  Stage 4 — GBI post-processing (biome_region_sigma, default 1.5):
    Gaussian-Blurred Indicator: for each biome blur its binary mask, then
    reassign via argmax of blurred fields.  Organic smooth borders.

  Stage 5 — Micro-patch removal (biome_min_patch, default 20):
    Merge disconnected patches smaller than this threshold.
"""

from __future__ import annotations

import numpy as np
from typing import Any, Dict, List, Optional, Tuple


# ── Palette ────────────────────────────────────────────────────────────────────
# Each biome is given a visually distinct hue so the map is readable at a
# glance.  Avoid the old pattern where Meadow/Swamp/Tundra/Hills were all
# shades of desaturated green — that caused the "camouflage" look.

DEFAULT_BIOME_PALETTE = {
    # Fantasy-RPG palette — high contrast, saturated hues for each biome.
    # Modelled on Zelda overworld / fantasy strategy map aesthetics.
    # visualizer.py applies a further +45 % chroma boost at render time.
    0: ("Meadow",    "#90cc48"),  # bright yellow-green — sunlit open plains
    1: ("Forest",    "#1e7018"),  # deep emerald — dense canopy shadow
    2: ("Hills",     "#c09850"),  # warm golden-tan — rolling terrain
    3: ("Swamp",     "#4a6428"),  # dark murky olive-green
    4: ("Tundra",    "#5878a2"),  # cold steel-blue — frozen plateau
    5: ("Desert",    "#e8c038"),  # warm bright golden-sand — arid zone
    6: ("Mountains", "#4c5864"),  # dark charcoal-slate — heavy rock
    7: ("Snow",      "#c8e0f4"),  # bright icy white-blue — glacial peaks
}

BIOME_DEFINITIONS: Dict[int, Dict[str, Any]] = {
    # ideal_temp / ideal_moisture define the PEAK of the Gaussian score.
    # The Gaussian half-width is (range/2 + 0.04) — intentionally narrow so
    # biomes are well-separated and don't all compete in the same climate zone.
    0: {
        "name": "Meadow",
        "color": "#90cc48",
        "ideal_temp":     (0.45, 0.70),
        "ideal_moisture": (0.35, 0.60),
        "elev_pref":      (0.00, 0.55),
        "tree_density":   0.35,
        "rock_density":   0.12,
        "water_feature":  0.08,
    },
    1: {
        "name": "Forest",
        "color": "#1e7018",
        "ideal_temp":     (0.35, 0.60),
        "ideal_moisture": (0.65, 0.90),
        "elev_pref":      (0.00, 0.52),
        "tree_density":   0.82,
        "rock_density":   0.15,
        "water_feature":  0.12,
    },
    2: {
        "name": "Hills",
        "color": "#9b8860",
        "ideal_temp":     (0.25, 0.55),
        "ideal_moisture": (0.30, 0.58),
        "elev_pref":      (0.50, 0.88),
        "tree_density":   0.22,
        "rock_density":   0.78,
        "water_feature":  0.05,
    },
    3: {
        "name": "Swamp",
        "color": "#4a6428",
        "ideal_temp":     (0.52, 0.80),
        "ideal_moisture": (0.78, 1.00),
        "elev_pref":      (0.00, 0.32),
        "tree_density":   0.48,
        "rock_density":   0.08,
        "water_feature":  0.65,
    },
    4: {
        "name": "Tundra",
        "color": "#5878a2",
        "ideal_temp":     (0.00, 0.28),
        "ideal_moisture": (0.20, 0.60),
        "elev_pref":      (0.00, 1.00),  # flat prior — temperature drives it
        "tree_density":   0.08,
        "rock_density":   0.38,
        "water_feature":  0.03,
    },
    5: {
        "name": "Desert",
        "color": "#e8c038",
        "ideal_temp":     (0.68, 1.00),
        "ideal_moisture": (0.00, 0.28),  # slightly wider so it can form
        "elev_pref":      (0.15, 0.72),
        "tree_density":   0.02,
        "rock_density":   0.85,
        "water_feature":  0.01,
    },
    6: {
        "name": "Mountains",
        "color": "#4c5864",
        "ideal_temp":     (0.10, 0.45),
        "ideal_moisture": (0.25, 0.65),
        "elev_pref":      (0.72, 1.00),
        "tree_density":   0.15,
        "rock_density":   0.92,
        "water_feature":  0.02,
    },
    7: {
        "name": "Snow",
        "color": "#c8e0f4",
        "ideal_temp":     (0.00, 0.18),
        "ideal_moisture": (0.25, 0.80),
        "elev_pref":      (0.82, 1.00),
        "tree_density":   0.01,
        "rock_density":   0.45,
        "water_feature":  0.01,
    },
}


# ── Smoothing helpers ──────────────────────────────────────────────────────────

def _gbi_smooth(biome_id: np.ndarray, sigma: float) -> np.ndarray:
    """
    Gaussian-Blurred Indicator (GBI) post-processing.

    For each of the 8 biomes:
      1. Build a binary membership mask (1 where biome == b, else 0)
      2. Blur with Gaussian(sigma) → soft "influence field"
    Then reassign every cell to the biome with the strongest local influence.

    Effect:
      - Isolated 1-8 cell patches are absorbed by surrounding biomes
      - Biome boundaries become smooth organic curves
      - Continental-scale biome regions emerge naturally
    """
    from scipy.ndimage import gaussian_filter

    n_biomes = len(BIOME_DEFINITIONS)
    h, w = biome_id.shape
    soft = np.empty((n_biomes, h, w), dtype=np.float32)

    for b in range(n_biomes):
        mask = (biome_id == b).astype(np.float32)
        soft[b] = gaussian_filter(mask, sigma=sigma)

    return np.argmax(soft, axis=0).astype(np.int16)


def _merge_small_patches(
    biome_id: np.ndarray,
    min_cells: int,
) -> np.ndarray:
    """
    Remove disconnected biome regions smaller than ``min_cells``.

    For each small region, replace it with the most common biome in the
    3-pixel ring around its border.  Runs after GBI to catch any residual
    specks that survived the Gaussian smoothing.
    """
    from scipy.ndimage import binary_dilation, label

    result   = biome_id.copy()
    n_biomes = len(BIOME_DEFINITIONS)
    struct   = np.ones((3, 3), dtype=bool)   # 8-connected structure

    for b in range(n_biomes):
        mask = result == b
        if not mask.any():
            continue
        labeled, n_comp = label(mask, structure=struct)
        if n_comp == 0:
            continue
        sizes = np.bincount(labeled.ravel())          # index 0 = background
        for comp_id in range(1, n_comp + 1):
            if sizes[comp_id] >= min_cells:
                continue
            region  = labeled == comp_id
            ring    = binary_dilation(region, structure=struct, iterations=2) & ~region
            nbr_ids = result[ring]
            if nbr_ids.size == 0:
                continue
            counts      = np.bincount(nbr_ids.ravel().astype(np.int32), minlength=n_biomes)
            counts[b]   = 0                           # don't replace with self
            best        = int(counts.argmax())
            if counts[best] > 0:
                result[region] = best

    return result


def _enforce_biome_minimums(
    biome_id: np.ndarray,
    scores: np.ndarray,
    min_frac: float = 0.030,
) -> np.ndarray:
    """
    Guarantee every biome covers at least ``min_frac`` of the map.

    For each under-represented biome, take the cells NOT currently assigned
    to it that have the highest score for that biome and flip them.  This runs
    BEFORE the GBI pass so the forced cells are smoothed into coherent regions
    rather than appearing as isolated dots.

    Args:
        biome_id:  Current biome assignment array (H, W).
        scores:    Per-biome score cube (H, W, n_biomes).
        min_frac:  Minimum fraction of total cells each biome must cover.

    Returns:
        Updated biome_id with minimums enforced.
    """
    h, w      = biome_id.shape
    total     = h * w
    min_cells = int(total * min_frac)
    result    = biome_id.copy()

    for b in range(len(BIOME_DEFINITIONS)):
        current = int((result == b).sum())
        if current >= min_cells:
            continue
        need          = min_cells - current
        not_b         = result != b
        cand_scores   = np.where(not_b, scores[:, :, b], -np.inf)
        flat          = cand_scores.ravel()
        top_idx       = np.argpartition(flat, -need)[-need:]
        ys, xs        = np.unravel_index(top_idx, (h, w))
        result[ys, xs] = b

    return result


# ── Main biome assignment ──────────────────────────────────────────────────────

def generate_biome_map(
    elevation:   np.ndarray,
    temperature: np.ndarray,
    moisture:    np.ndarray,
    params: Optional[Dict[str, Any]] = None,
) -> Dict[str, np.ndarray]:
    """
    Score-based 8-biome assignment with five-stage spatial smoothing.

    Params (all in ``params``, tuned for 512×512):
    ──────────────────────────────────────────────
    biome_input_sigma   float  0.8   Pre-smooth temp+moisture before scoring.
    biome_score_sigma   float  0.5   Smooth per-biome score maps before argmax.
    biome_min_frac      float  0.030 Minimum map fraction for each biome.
    biome_region_sigma  float  1.0   GBI post-processing sigma.
    biome_min_patch     int    20    Min cells for a patch to survive GBI.

    Returns
    -------
    Dict with keys: biome_id, resource_density, tree_density, rock_density,
                    water_feature, biome_names, biome_colors.
    """
    from scipy.ndimage import gaussian_filter

    params = params or {}
    h, w   = elevation.shape
    n_bio  = len(BIOME_DEFINITIONS)

    # ── Read smoothing params ─────────────────────────────────────────────────
    # Tighter defaults (0.8 / 0.5 / 1.0) work well with the ultra-low-freq
    # climate noise (scale≈0.012-0.014) that already produces large zones.
    # Less smoothing → sharper boundaries → fantasy-map zone clarity.
    input_sigma  = float(params.get("biome_input_sigma",  0.8))
    score_sigma  = float(params.get("biome_score_sigma",  0.5))
    min_frac     = float(params.get("biome_min_frac",     0.030))
    region_sigma = float(params.get("biome_region_sigma", 1.0))
    min_patch    = int(  params.get("biome_min_patch",    20))

    # Scale sigmas proportionally to map size (defaults tuned for 512×512)
    ref   = 512.0
    scale = float(np.sqrt(h * w)) / ref
    input_sigma  = max(0.0, input_sigma  * scale)
    score_sigma  = max(0.0, score_sigma  * scale)
    region_sigma = max(0.0, region_sigma * scale)
    min_patch    = max(4,   int(min_patch * scale * scale))

    # ── Stage 1: smooth climate inputs (not elevation — keep mountain edges) ──
    if input_sigma > 0:
        temp  = gaussian_filter(temperature.astype(np.float32), sigma=input_sigma)
        moist = gaussian_filter(moisture.astype(np.float32),    sigma=input_sigma)
        temp  = np.clip(temp,  0.0, 1.0)
        moist = np.clip(moist, 0.0, 1.0)
    else:
        temp  = temperature.astype(np.float32)
        moist = moisture.astype(np.float32)

    elev = elevation.astype(np.float32)

    # ── Score each biome ──────────────────────────────────────────────────────
    scores = np.zeros((h, w, n_bio), dtype=np.float32)

    for b_id, biome in BIOME_DEFINITIONS.items():
        # Gaussian-shaped temperature fit — +0.04 keeps peaks non-zero at
        # boundaries but keeps biomes well-separated (avoids +0.08 overlap).
        t_ctr = (biome["ideal_temp"][0]     + biome["ideal_temp"][1])     / 2.0
        t_wid = (biome["ideal_temp"][1]     - biome["ideal_temp"][0])     / 2.0 + 0.04
        t_score = np.exp(-((temp - t_ctr) ** 2) / (2.0 * t_wid ** 2))

        # Gaussian-shaped moisture fit — same narrow-peak approach
        m_ctr = (biome["ideal_moisture"][0] + biome["ideal_moisture"][1]) / 2.0
        m_wid = (biome["ideal_moisture"][1] - biome["ideal_moisture"][0]) / 2.0 + 0.04
        m_score = np.exp(-((moist - m_ctr) ** 2) / (2.0 * m_wid ** 2))

        # Elevation preference (soft ramp)
        e_min, e_max = biome["elev_pref"]
        e_score = np.clip((elev - e_min) / max(e_max - e_min, 0.01), 0.0, 1.0)
        e_score = np.where(elev < e_min, 0.3, e_score)

        # Per-biome weighting
        if b_id in (6, 7):     # Mountains / Snow — elevation dominates
            scores[:, :, b_id] = t_score * 0.20 + m_score * 0.15 + e_score * 0.65
        elif b_id == 5:        # Desert — temperature + low moisture
            scores[:, :, b_id] = t_score * 0.55 + m_score * 0.35 + e_score * 0.10
        elif b_id == 4:        # Tundra — temperature dominates
            scores[:, :, b_id] = t_score * 0.55 + m_score * 0.25 + e_score * 0.20
        else:
            scores[:, :, b_id] = t_score * 0.40 + m_score * 0.40 + e_score * 0.20

    # ── Stage 2: smooth per-biome score maps ──────────────────────────────────
    if score_sigma > 0:
        for b in range(n_bio):
            scores[:, :, b] = gaussian_filter(scores[:, :, b], sigma=score_sigma)

    # Tiny noise to break exact ties (deterministic per map-size)
    rng = np.random.default_rng(42)
    scores += rng.uniform(0, 0.008, (h, w, n_bio)).astype(np.float32)

    # ── Argmax → raw biome assignment ─────────────────────────────────────────
    biome_id: np.ndarray = np.argmax(scores, axis=2).astype(np.int16)

    # ── Stage 3: minimum-presence guarantee ───────────────────────────────────
    # Must run BEFORE GBI so the enforced seeds are smoothed into coherent
    # regions rather than remaining as isolated forced pixels.
    if min_frac > 0:
        biome_id = _enforce_biome_minimums(biome_id, scores, min_frac)

    # ── Stage 4: GBI spatial coherence ────────────────────────────────────────
    if region_sigma > 0:
        biome_id = _gbi_smooth(biome_id, region_sigma)

    # ── Stage 5: eliminate residual micro-patches ─────────────────────────────
    if min_patch > 0:
        biome_id = _merge_small_patches(biome_id, min_patch)

    # ── Fill density maps ─────────────────────────────────────────────────────
    tree_density  = np.zeros((h, w), dtype=np.float32)
    rock_density  = np.zeros((h, w), dtype=np.float32)
    water_feature = np.zeros((h, w), dtype=np.float32)

    for b_id, biome in BIOME_DEFINITIONS.items():
        mask = biome_id == b_id
        tree_density[mask]  = biome["tree_density"]
        rock_density[mask]  = biome["rock_density"]
        water_feature[mask] = biome["water_feature"]

    variation    = rng.uniform(-0.08, 0.08, (h, w)).astype(np.float32)
    tree_density  = np.clip(tree_density  + variation * 0.3,  0.02, 0.95)
    rock_density  = np.clip(rock_density  + variation * 0.25, 0.02, 0.95)
    resource_density = (tree_density * 0.55 + rock_density * 0.35 + water_feature * 0.10)

    return {
        "biome_id":        biome_id,
        "resource_density": resource_density.astype(np.float32),
        "tree_density":    tree_density.astype(np.float32),
        "rock_density":    rock_density.astype(np.float32),
        "water_feature":   water_feature.astype(np.float32),
        "biome_names":     [BIOME_DEFINITIONS[i]["name"]  for i in range(n_bio)],
        "biome_colors":    [BIOME_DEFINITIONS[i]["color"] for i in range(n_bio)],
    }


# ── Helpers for world_generator / curator compatibility ───────────────────────

def get_biome_name(biome_id: int) -> str:
    return BIOME_DEFINITIONS.get(biome_id, {"name": "Unknown"})["name"]


def get_biome_color(biome_id: int) -> str:
    return BIOME_DEFINITIONS.get(biome_id, {"color": "#ff00ff"})["color"]


def get_default_biome_rules() -> List[Tuple[float, float, float, float, int]]:
    """Return (temp_min, temp_max, moist_min, moist_max, biome_id) tuples."""
    return [
        (b["ideal_temp"][0], b["ideal_temp"][1],
         b["ideal_moisture"][0], b["ideal_moisture"][1], bid)
        for bid, b in BIOME_DEFINITIONS.items()
    ]
