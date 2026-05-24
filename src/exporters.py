"""
Export utilities: JSON for Godot, PNG previews, etc.

Primary entry point: export_to_godot_json(world, filepath)
See docs/GODOT_INTEGRATION.md in the portfolio repo for the full schema.

BIOME ID CONTRACT (8 biomes, IDs 0-7, must match Godot world_controller.gd):
    0 = Meadow    1 = Forest    2 = Hills    3 = Swamp
    4 = Tundra    5 = Desert    6 = Mountains    7 = Snow

JSON payload (v4):
  tilemap        – 2-D list[list[int]]   biome ID per tile (0-7)
  rivers         – list[list[[x,y]]]     one polyline per river channel
  pois           – list[{pos,type,score,biome_id}]
  biome_legend   – {str_id: name}
  biome_colors   – {str_id: "#rrggbb"}   exact palette Godot should use
  shade_flat     – list[int] 0-255, row-major hillshade (null if no height_map)
  road_mask_flat – list[int] 0/1, row-major road pixels (null if no road_mask)
  metadata       – dict
"""

import json
import numpy as np
from pathlib import Path
from typing import Dict, Any, List, Optional


# ── Canonical palette — kept for external callers; Godot uses biome_colors ──
BIOME_PALETTE = {
    0: ("Meadow",    "#90cc48"),
    1: ("Forest",    "#1e7018"),
    2: ("Hills",     "#c09850"),
    3: ("Swamp",     "#4a6428"),
    4: ("Tundra",    "#5878a2"),
    5: ("Desert",    "#e8c038"),
    6: ("Mountains", "#4c5864"),
    7: ("Snow",      "#c8e0f4"),
}


def _compute_shade_flat(height_map: np.ndarray) -> List[int]:
    """
    Return a row-major list of ints (0-255) encoding NW hillshade.

    Uses z_factor=5.5 to match the matplotlib visualizer's setting so the
    Godot view has the same dramatic shadow profile as the portfolio preview.
    """
    from scipy.ndimage import sobel, uniform_filter

    elev  = uniform_filter(height_map.astype(np.float32), size=3)
    dx    = sobel(elev, axis=1)
    dy    = sobel(elev, axis=0)

    z     = 5.5
    light = np.array([-1.0, -1.0, z], dtype=np.float32)
    light /= np.linalg.norm(light)

    normals  = np.stack([-dx, -dy, np.ones_like(dx)], axis=-1)
    norms    = np.linalg.norm(normals, axis=-1, keepdims=True)
    normals /= np.maximum(norms, 1e-6)

    shade = np.einsum("...i,i->...", normals, light)
    shade = np.clip(shade, 0.0, 1.0)
    shade = 0.20 + 0.80 * shade          # [0.20, 1.0] — matches visualizer floor

    # Normalise to 0-255 and flatten row-major
    return ((shade - 0.20) / 0.80 * 255.0).astype(np.uint8).ravel().tolist()


def _rivers_to_serializable(rivers) -> list:
    """Convert river data to plain [[x,y], ...] lists regardless of input type."""
    out = []
    for river in rivers:
        pts = []
        for pt in river:
            if isinstance(pt, (list, tuple)):
                pts.append([int(pt[0]), int(pt[1])])
            else:
                pts.append([int(pt.x), int(pt.y)])
        if pts:
            out.append(pts)
    return out


def _pois_to_serializable(pois) -> list:
    """Normalise POI dicts to a consistent schema."""
    out = []
    for p in pois:
        pos = p.get("pos", [0, 0])
        out.append({
            "pos":      [int(pos[0]), int(pos[1])],
            "type":     p.get("type", "unknown"),
            "score":    round(float(p.get("score", 0.0)), 4),
            "biome_id": int(p.get("biome_id", p.get("biome", 0))),
        })
    return out


def export_to_godot_json(world: Dict[str, Any], filepath: str) -> None:
    """
    Export world data in the unified Godot-compatible JSON format (v4).

    New in v4:
      • biome_colors   — {str_id: "#rrggbb"} so Godot uses the exact same
                         palette as the matplotlib visualizer
      • shade_flat     — NW hillshade 0-255 array (null if no height_map)
                         lets Godot apply per-pixel hillshading via Image API
      • road_mask_flat — 0/1 road pixels (null if no road_mask)
    """
    w    = int(world.get("width",  world.get("metadata", {}).get("width",  512)))
    h    = int(world.get("height", world.get("metadata", {}).get("height", 512)))
    seed = int(world.get("seed",   world.get("metadata", {}).get("seed", 0)))

    # ── Tilemap ───────────────────────────────────────────────────────────────
    if "tilemap" in world:
        tilemap = world["tilemap"]
    elif "cells" in world:
        tilemap = [[0] * w for _ in range(h)]
        for cell in world["cells"]:
            tilemap[cell["y"]][cell["x"]] = int(cell["biome_id"])
    else:
        tilemap = [[0] * w for _ in range(h)]

    # ── Biome palette (legend + colors) ──────────────────────────────────────
    # Prefer the live palette from biome_generator (updated by the user) over
    # the stale fallback in BIOME_PALETTE.
    try:
        from .biome_generator import DEFAULT_BIOME_PALETTE as _LIVE
        live_palette = _LIVE
    except Exception:
        live_palette = BIOME_PALETTE

    biome_legend = {str(bid): name    for bid, (name, _)  in live_palette.items()}
    biome_colors = {str(bid): color   for bid, (_, color) in live_palette.items()}

    # ── Rivers + width hints ──────────────────────────────────────────────────
    rivers = _rivers_to_serializable(world.get("rivers", []))
    # Width progression 0.25 → 1.0 (source → mouth) so Godot can drive a
    # WidthCurve on Line2D for realistic source-to-mouth widening.
    river_widths: List[List[float]] = []
    for river in rivers:
        n = len(river)
        if n <= 1:
            river_widths.append([1.0] * max(n, 1))
        else:
            river_widths.append(
                [round(0.25 + 0.75 * float(i) / (n - 1), 3) for i in range(n)]
            )

    # ── POIs ──────────────────────────────────────────────────────────────────
    pois = _pois_to_serializable(world.get("pois", []))

    # ── Hillshade (shade_flat) ────────────────────────────────────────────────
    shade_flat: Optional[List[int]] = None
    raw_hm = world.get("height_map")
    if raw_hm is not None:
        try:
            hm = np.asarray(raw_hm, dtype=np.float32)
            shade_flat = _compute_shade_flat(hm)
        except Exception as exc:
            print(f"  (shade_flat skipped: {exc})")

    # ── Height (normalized 0–255) for Godot V2 elevation / snow / valley haze ──
    height_flat: Optional[List[int]] = None
    if raw_hm is not None:
        try:
            hm = np.asarray(raw_hm, dtype=np.float32)
            h_min = float(hm.min())
            h_max = float(hm.max())
            if h_max > h_min:
                norm = (hm - h_min) / (h_max - h_min)
            else:
                norm = np.zeros_like(hm, dtype=np.float32)
            height_flat = (np.clip(norm, 0.0, 1.0) * 255.0).astype(np.uint8).ravel().tolist()
        except Exception as exc:
            print(f"  (height_flat skipped: {exc})")

    # ── Road mask ─────────────────────────────────────────────────────────────
    road_mask_flat: Optional[List[int]] = None
    raw_roads = world.get("road_mask")
    if raw_roads is not None:
        try:
            rm = np.asarray(raw_roads, dtype=bool)
            road_mask_flat = rm.ravel().astype(np.uint8).tolist()
        except Exception as exc:
            print(f"  (road_mask_flat skipped: {exc})")

    # ── Lake mask ─────────────────────────────────────────────────────────────
    lake_mask_flat: Optional[List[int]] = None
    raw_lakes = world.get("lake_mask")
    if raw_lakes is not None:
        try:
            lm = np.asarray(raw_lakes, dtype=bool)
            lake_mask_flat = lm.ravel().astype(np.uint8).tolist()
        except Exception as exc:
            print(f"  (lake_mask_flat skipped: {exc})")

    # ── River mask (pixel-accurate, unlike polylines which are just centrelines)
    river_mask_flat: Optional[List[int]] = None
    raw_rvm = world.get("river_mask")
    if raw_rvm is not None:
        try:
            rvm = np.asarray(raw_rvm, dtype=bool)
            river_mask_flat = rvm.ravel().astype(np.uint8).tolist()
        except Exception as exc:
            print(f"  (river_mask_flat skipped: {exc})")

    # ── Road polylines (A* paths as [[x,y], ...] per segment) ─────────────────
    # Exported alongside road_mask_flat so Godot can fall back to Line2D if
    # the mask is unavailable (e.g. older JSON).
    road_polylines: List[List[List[int]]] = []
    raw_rpaths = world.get("road_paths")
    if raw_rpaths:
        try:
            for path in raw_rpaths:
                pts = []
                for pt in path:
                    try:
                        # A* grid returns (row, col) = (y, x); swap to (x, y)
                        pts.append([int(pt[1]), int(pt[0])])
                    except (TypeError, IndexError):
                        continue
                if len(pts) >= 2:
                    road_polylines.append(pts)
        except Exception as exc:
            print(f"  (road_polylines skipped: {exc})")

    # ── Metadata ──────────────────────────────────────────────────────────────
    meta = dict(world.get("metadata", {}))
    meta.update({
        "width":        w,
        "height":       h,
        "seed":         seed,
        "num_rivers":   len(rivers),
        "num_pois":     len(pois),
        "exporter":     "v5",
        "has_shade":    shade_flat is not None,
        "has_height":   height_flat is not None,
        "has_rivers":   river_mask_flat is not None,
        "has_roads":    road_mask_flat is not None or len(road_polylines) > 0,
        "has_lakes":    lake_mask_flat is not None,
        "biome_palette": biome_legend,
    })

    export_data = {
        "width":          w,
        "height":         h,
        "seed":           seed,
        "tilemap":        tilemap,
        "rivers":         rivers,
        "river_widths":   river_widths,       # NEW: per-point width 0.25→1.0
        "pois":           pois,
        "biome_legend":   biome_legend,
        "biome_colors":    biome_colors,        # exact hex palette
        "shade_flat":      shade_flat,          # hillshade 0-255 per tile
        "height_flat":     height_flat,         # normalized elev 0-255 for V2 shaders
        "river_mask_flat": river_mask_flat,     # 0/1 river pixels (all widths)
        "road_mask_flat":  road_mask_flat,      # 0/1 road pixels
        "road_polylines":  road_polylines,      # [[x,y],...] per A* segment
        "lake_mask_flat":  lake_mask_flat,      # 0/1 lake pixels
        "metadata":        meta,
    }

    Path(filepath).parent.mkdir(parents=True, exist_ok=True)
    with open(filepath, "w", encoding="utf-8") as f:
        json.dump(export_data, f, separators=(",", ":"))

    size_mb = Path(filepath).stat().st_size / 1_048_576
    print(f"✓ Exported → {filepath}  ({size_mb:.2f} MB)")
    print(f"  {w}×{h} | {len(rivers)} rivers | {len(pois)} POIs"
          f" | shade={'yes' if shade_flat else 'NO'}"
          f" | height={'yes' if height_flat else 'NO'}"
          f" | river_mask={'yes' if river_mask_flat else 'NO'}"
          f" | roads={'yes' if road_mask_flat else 'NO'} ({len(road_polylines)} segs)"
          f" | lakes={'yes' if lake_mask_flat else 'NO'}")


def export_full_package(world: Dict[str, Any], base_path: str) -> None:
    """Export JSON + high-res PNG preview."""
    import os
    os.makedirs(base_path, exist_ok=True)

    json_path = os.path.join(base_path, "world_data.json")
    export_to_godot_json(world, json_path)

    try:
        from .visualizer import save_preview
        png_path = os.path.join(base_path, "preview.png")
        save_preview(world, png_path, figsize=(16, 11))
        print(f"✓ Preview → {png_path}")
    except Exception as e:
        print(f"  (PNG skipped: {e})")


def load_godot_json(filepath: str) -> Dict[str, Any]:
    """Load a previously exported Godot JSON."""
    with open(filepath, "r", encoding="utf-8") as f:
        return json.load(f)