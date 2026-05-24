"""
POI (Points of Interest) placement with greedy score optimization.
"""

import numpy as np
from scipy.spatial import cKDTree
from typing import List, Dict, Any, Tuple
import random


def place_pois(
    biome_map: np.ndarray,
    resources: List[Dict[str, Any]],
    num_pois: int = 20,
    min_distance: float = 28.0,
    seed: int = 42,
    resource_bonus: float = 8.0,
    edge_penalty: float = 2.0
) -> List[Dict[str, Any]]:
    """
    Place POIs using greedy selection with composite scoring:
    - Bonus for proximity to resources
    - Penalty for being too close to map edge or other POIs
    """
    rng = np.random.default_rng(seed)
    h, w = biome_map.shape
    pois = []
    selected_positions = []
    tree = None
    
    # Precompute resource positions for fast distance queries
    resource_positions = np.array([r["pos"][::-1] for r in resources]) if resources else np.empty((0, 2))
    
    # Candidate pool (avoid edges)
    margin = 8
    candidates = np.argwhere(
        (biome_map > 0) &  # not ocean
        (np.arange(h)[:, None] > margin) &
        (np.arange(h)[:, None] < h - margin) &
        (np.arange(w)[None, :] > margin) &
        (np.arange(w)[None, :] < w - margin)
    )
    
    if len(candidates) == 0:
        return []
    
    for i in range(num_pois * 4):  # Allow extra trials
        if len(pois) >= num_pois:
            break
        
        # Pick random candidate
        idx = rng.integers(0, len(candidates))
        pos = candidates[idx]  # (y, x)
        
        # Check min distance to existing POIs
        if tree is not None:
            dist, _ = tree.query(pos, k=1)
            if dist < min_distance:
                continue
        
        # Compute score
        score = 1.0
        
        # Resource proximity bonus
        if len(resource_positions) > 0:
            min_dist = np.min(np.linalg.norm(resource_positions - pos, axis=1))
            score += resource_bonus / (1.0 + min_dist)
        
        # Edge penalty (prefer center)
        edge_dist = min(pos[0], h - pos[0], pos[1], w - pos[1])
        score -= edge_penalty * (margin / max(edge_dist, 1))
        
        # Accept with probability proportional to score (soft greedy)
        if rng.random() < min(1.0, score / 12.0):
            pois.append({
                "pos": (int(pos[1]), int(pos[0])),  # (x, y)
                "type": ["village", "ruin", "dungeon", "shrine", "ancient_tree"][i % 5],
                "score": round(float(score), 3),
                "biome": int(biome_map[pos[0], pos[1]])
            })
            selected_positions.append(pos)
            tree = cKDTree(selected_positions)
    
    return pois
