"""
Visualization helpers for generated worlds — Map v3 renderer.

Rendering pipeline:
  1. Base RGB           — biome palette; distinct hues per biome (v3 palette).
  2. Hillshade          — NW-lit cartographic shade (z=3.5, shadow floor 0.28).
  3. Elevation tint     — subtle warm↔cool shift with altitude (±3 %).
  4. Biome-specific     — per-biome noise amplitude: Desert/Forest high variation,
     micro-texture        Snow/Tundra stay flat.
  5. Saturation boost   — +30 % chroma push so biome colours pop (game-map style).
  6. Biome-edge halo    — σ=1.8 dark ring around zone boundaries for crisp reads.
  7. Vignette           — radial edge darkening (≤10 %).
  6. 2× upscale         — nearest-neighbour integer upscale.
  7. Boundary AA        — σ=0.7 blend ONLY at biome edges (interior stays sharp).
  8. Unified water      — rivers normalized to consistent ~5 px width via EDT
                          centerline + re-dilation; lakes rendered with sky-blue
                          fill + depth gradient + bathymetric contour rings.
  9. Road overlay       — warm sandy terracotta with dark outline.
 10. Map frame + legend — decorative border; styled title with backdrop box.
 11. POI markers        — zorder=20 ensures they sit above all overlays.
"""

from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.colors import ListedColormap
from typing import Any, Dict, Optional

from .biome_generator import DEFAULT_BIOME_PALETTE, get_biome_name


# ── Palette helpers ────────────────────────────────────────────────────────────

def create_biome_colormap() -> ListedColormap:
    """ListedColormap matching our biome IDs (kept for dashboard heatmaps)."""
    colors = [DEFAULT_BIOME_PALETTE[i][1] for i in range(len(DEFAULT_BIOME_PALETTE))]
    return ListedColormap(colors)


def _hex_to_rgb(hex_color: str) -> tuple[float, float, float]:
    """'#rrggbb' → (r, g, b) floats in [0, 1]."""
    h = hex_color.lstrip("#")
    return (int(h[0:2], 16) / 255.0,
            int(h[2:4], 16) / 255.0,
            int(h[4:6], 16) / 255.0)


# ── Rendering helpers ──────────────────────────────────────────────────────────

def _compute_hillshade(
    elevation: np.ndarray,
    z_factor:  float = 5.5,
) -> np.ndarray:
    """
    Classic cartographic hillshade, NW (315°, 45°) light source.

    z_factor=5.5 gives dramatic fantasy-map peaks and deep valley shadows.
    Shadow floor 0.20 lets dark faces go near-black for cliff drama.
    Returns float array in [0.20, 1.0].
    """
    from scipy.ndimage import sobel, uniform_filter

    elev = uniform_filter(elevation.astype(np.float32), size=3)
    dx   = sobel(elev, axis=1)
    dy   = sobel(elev, axis=0)

    light    = np.array([-1.0, -1.0, z_factor], dtype=np.float32)
    light   /= np.linalg.norm(light)
    normals  = np.stack([-dx, -dy, np.ones_like(dx)], axis=-1)
    norms    = np.linalg.norm(normals, axis=-1, keepdims=True)
    normals /= np.maximum(norms, 1e-6)

    shade = np.einsum("...i,i->...", normals, light)
    shade = np.clip(shade, 0.0, 1.0)
    return (0.20 + 0.80 * shade).astype(np.float32)


def _upscale_crisp(
    rgb:     np.ndarray,
    tilemap: np.ndarray,
    scale:   int = 2,
) -> np.ndarray:
    """
    Integer nearest-neighbour upscale followed by boundary-only AA.

    Interior biome pixels stay pixel-perfect.
    Only the 1-pixel ring around biome boundaries gets a σ=0.7 blend
    so edges are smooth without any global blur.
    """
    from scipy.ndimage import gaussian_filter

    # Nearest-neighbour 2× upscale
    rgb2 = np.repeat(np.repeat(rgb, scale, axis=0), scale, axis=1)
    tm2  = np.repeat(np.repeat(tilemap, scale, axis=0), scale, axis=1)

    # Find boundary pixels at 2× resolution
    bnd  = np.zeros(tm2.shape, dtype=bool)
    bnd[:, :-1] |= tm2[:, :-1] != tm2[:, 1:]
    bnd[:-1, :] |= tm2[:-1, :] != tm2[1:, :]

    # Blur only at boundaries
    out = rgb2.copy()
    for c in range(3):
        blurred      = gaussian_filter(rgb2[:, :, c], sigma=0.7)
        out[:, :, c] = np.where(bnd, blurred, rgb2[:, :, c])

    return out


# Per-biome noise amplitude (index = biome ID):
# Higher → more surface texture variation (Forest/Desert); lower → flat (Snow/Tundra).
_BIOME_TEX_AMP: np.ndarray = np.array(
    [0.022, 0.040, 0.030, 0.018, 0.012, 0.044, 0.036, 0.007],
    dtype=np.float32,
)  # Meadow, Forest, Hills, Swamp, Tundra, Desert, Mountains, Snow


def _build_base_rgb(
    tilemap:   np.ndarray,
    elevation: np.ndarray | None,
    seed:      int = 42,
) -> np.ndarray:
    """
    Build a HxWx3 float RGB image — kept at native 1× resolution.

    Map v3 changes vs HDv2:
      • Hillshade z_factor restored to 3.5 for more topographic depth.
      • Biome-specific texture amplitude: Desert/Forest get rich variation,
        Snow/Tundra stay visually flat (as they should).
      • Vignette reduced to ≤10 % (was 12 %) for a lighter frame effect.
    Boundary AA and 2× upscale happen in _upscale_crisp().
    """
    from scipy.ndimage import gaussian_filter

    h, w = tilemap.shape
    rgb  = np.zeros((h, w, 3), dtype=np.float32)

    # ── 1. Base biome colours ─────────────────────────────────────────────────
    for b_id, (_, hex_color) in DEFAULT_BIOME_PALETTE.items():
        r, g, b = _hex_to_rgb(hex_color)
        mask = tilemap == b_id
        rgb[mask, 0] = r
        rgb[mask, 1] = g
        rgb[mask, 2] = b

    # ── 2 + 3. Hillshade + elevation tint ────────────────────────────────────
    if elevation is not None:
        elev      = np.asarray(elevation, dtype=np.float32)
        elev_norm = np.clip(
            (elev - elev.min()) / ((elev.max() - elev.min()) + 1e-6), 0.0, 1.0,
        )
        shade = _compute_hillshade(elev)
        rgb  *= shade[:, :, np.newaxis]

        warm = (0.5 - elev_norm) * 0.03
        rgb[:, :, 0] = np.clip(rgb[:, :, 0] + warm,       0.0, 1.0)
        rgb[:, :, 2] = np.clip(rgb[:, :, 2] - warm * 0.5, 0.0, 1.0)

    # ── 4. Biome-specific micro-texture ───────────────────────────────────────
    rng   = np.random.default_rng(seed)
    noise = rng.standard_normal((h, w)).astype(np.float32)
    noise = gaussian_filter(noise, sigma=2.0)
    noise /= max(float(np.abs(noise).max()), 1e-6)

    amp = np.zeros((h, w), dtype=np.float32)
    for b_id in range(len(_BIOME_TEX_AMP)):
        amp[tilemap == b_id] = _BIOME_TEX_AMP[b_id]

    rgb = np.clip(rgb + noise[:, :, np.newaxis] * amp[:, :, np.newaxis], 0.0, 1.0)

    # ── 5. Saturation boost — vibrant fantasy-map colours (+45 % chroma) ─────
    gray = rgb.mean(axis=-1, keepdims=True)
    rgb  = np.clip(gray + (rgb - gray) * 1.45, 0.0, 1.0)

    # ── 6. Biome-edge darkening — sharp dark halo between zones ──────────────
    # σ=2.0 spreads the halo slightly wider; 45 % darkening gives the clear
    # territorial separation visible in fantasy and strategy game maps.
    edge = np.zeros((h, w), dtype=bool)
    edge[:, :-1] |= tilemap[:, :-1] != tilemap[:, 1:]
    edge[:-1, :] |= tilemap[:-1, :] != tilemap[1:, :]
    edge[:, 1:]  |= tilemap[:, :-1] != tilemap[:, 1:]
    edge[1:, :]  |= tilemap[:-1, :] != tilemap[1:, :]
    edge_halo = gaussian_filter(edge.astype(np.float32), sigma=2.0)
    rgb = np.clip(rgb * (1.0 - edge_halo[:, :, np.newaxis] * 0.45), 0.0, 1.0)

    # ── 7. Vignette ───────────────────────────────────────────────────────────
    yy, xx   = np.mgrid[0:h, 0:w]
    dist     = np.sqrt(((yy - h / 2) / h) ** 2 + ((xx - w / 2) / w) ** 2)
    vignette = np.clip(0.90 + 0.10 * (1.0 - dist / dist.max()), 0.90, 1.0)
    rgb     *= vignette[:, :, np.newaxis]

    return np.clip(rgb, 0.0, 1.0)


# ── Main visualizer ───────────────────────────────────────────────────────────

def visualize_world(
    world:          Dict[str, Any],
    figsize:        tuple = (14, 10),
    show_rivers:    bool = True,
    show_resources: bool = True,
    show_pois:      bool = True,
    title:          Optional[str] = None,
) -> plt.Figure:
    """
    Create a high-quality composite visualization of the generated world.

    Returns a matplotlib Figure suitable for st.pyplot() or fig.savefig().
    """
    from scipy.ndimage import gaussian_filter

    # ── Extract tilemap & elevation ───────────────────────────────────────────
    if "cells" in world:
        w_size = world["width"]
        h_size = world["height"]
        tilemap = np.zeros((h_size, w_size), dtype=np.int16)
        for cell in world["cells"]:
            tilemap[cell["y"], cell["x"]] = cell["biome_id"]
    else:
        tilemap = np.array(world["tilemap"], dtype=np.int16)

    h, w   = tilemap.shape
    pois   = world.get("pois", [])
    seed   = world.get("seed", 42)

    raw_hm = world.get("height_map")
    elev   = np.array(raw_hm, dtype=np.float32) if raw_hm is not None else None

    # ── Build rich RGB base image ─────────────────────────────────────────────
    rgb     = _build_base_rgb(tilemap, elev, seed=seed)
    # 2× nearest-neighbour upscale + boundary-only anti-aliasing
    rgb_hd  = _upscale_crisp(rgb, tilemap, scale=2)

    # ── Figure setup ──────────────────────────────────────────────────────────
    _BG = "#0d1117"  # deep navy-black — warmer than pure #000, less harsh than #111827
    fig, ax = plt.subplots(figsize=figsize, facecolor=_BG, dpi=130)
    ax.set_facecolor(_BG)

    # Display upscaled image mapped back to original tile coordinate space so
    # all overlay layers (rivers, roads, POI scatter) stay perfectly aligned.
    ax.imshow(
        rgb_hd,
        interpolation="nearest",
        origin="upper",
        extent=[-0.5, w - 0.5, h - 0.5, -0.5],
    )

    # ── Water / road helpers ──────────────────────────────────────────────────
    from scipy.ndimage import binary_dilation, binary_fill_holes, distance_transform_edt

    def _rgba(h: int, w: int, r: float, g: float, b: float, alpha: np.ndarray) -> np.ndarray:
        layer = np.zeros((h, w, 4), dtype=np.float32)
        layer[..., 0] = r
        layer[..., 1] = g
        layer[..., 2] = b
        layer[..., 3] = alpha
        return layer

    def _imshow_overlay(arr: np.ndarray, zorder: int) -> None:
        ax.imshow(arr, interpolation="bilinear", origin="upper", zorder=zorder)

    # ── Fantasy water palette ─────────────────────────────────────────────────
    # Inspired by Zelda overworld / fantasy RPG reference maps.
    # Turquoise-cyan water reads immediately as "game water" and contrasts
    # strongly against every biome.
    #
    # Bank (sandy-brown halo):  (0.68, 0.52, 0.28)  rendered BELOW water
    # Shared outline (teal):    (0.02, 0.22, 0.36)
    # River fill (turquoise):   (0.18, 0.74, 0.88)
    # Lake fill (deeper teal):  (0.10, 0.60, 0.80)
    # Shared shimmer:           (0.78, 0.96, 1.00)  bright white-cyan

    river_mask = world.get("river_mask")
    lake_mask  = world.get("lake_mask")

    if show_rivers and river_mask is not None:
        rmask = np.array(river_mask, dtype=bool)
        if rmask.shape == tilemap.shape and np.any(rmask):
            lmask_arr = (
                np.array(lake_mask, dtype=bool)
                if lake_mask is not None
                else np.zeros_like(rmask)
            )
            river_only = rmask & ~lmask_arr

            # The generation pipeline already applies progressive dilation
            # (1-3 tiers based on flow accumulation) so source-to-mouth width
            # variation is baked into river_only.  Adding ONE extra iteration
            # here just smooths the 3×3 structuring-element staircase edges.
            river_render = binary_dilation(river_only, iterations=1)

            # -1. Wide soft glow — wide faint halo for a magical water effect
            glow = binary_dilation(river_render, iterations=5)
            glow_alpha = gaussian_filter(glow.astype(np.float32), sigma=4.0)
            _imshow_overlay(_rgba(h, w, 0.10, 0.55, 0.80,
                                  np.clip(glow_alpha * 0.22, 0.0, 1.0)), zorder=1)

            # 0. Sandy river banks — drawn FIRST so water renders on top
            bank = binary_dilation(river_render, iterations=2)
            b_alpha = gaussian_filter(bank.astype(np.float32), sigma=1.4)
            _imshow_overlay(_rgba(h, w, 0.68, 0.52, 0.28,
                                  np.clip(b_alpha * 0.65, 0.0, 1.0)), zorder=2)

            # 1. Dark teal outline
            outline = binary_dilation(river_render, iterations=1)
            o_alpha = gaussian_filter(outline.astype(np.float32), sigma=0.6)
            _imshow_overlay(_rgba(h, w, 0.02, 0.22, 0.36,
                                  np.clip(o_alpha * 0.88, 0.0, 1.0)), zorder=3)

            # 2. Turquoise water fill
            w_alpha = gaussian_filter(river_render.astype(np.float32), sigma=0.8)
            w_alpha = np.clip(w_alpha, 0.0, 1.0)
            _imshow_overlay(_rgba(h, w, 0.18, 0.74, 0.88,
                                  w_alpha * 0.97), zorder=4)

            # 3. Bright white-cyan specular shimmer on channel centre
            s_alpha = gaussian_filter(river_render.astype(np.float32), sigma=0.4)
            _imshow_overlay(_rgba(h, w, 0.78, 0.96, 1.00,
                                  np.clip(s_alpha * 0.42, 0.0, 1.0)), zorder=5)

    # ── Lake overlay — fantasy cartographic style ─────────────────────────────
    # Same turquoise family as rivers so the whole water system reads as one.
    # Depth gradient + bathymetric contour rings add the cartographic depth.

    if show_rivers and lake_mask is not None:
        lmask = np.array(lake_mask, dtype=bool)
        if lmask.shape == tilemap.shape and np.any(lmask):
            lmask_filled = binary_fill_holes(lmask)

            # Distance from shoreline → depth proxy
            lake_dist  = distance_transform_edt(lmask_filled)
            d_max      = float(lake_dist.max())
            lake_depth = np.clip(lake_dist / (d_max + 1e-6), 0.0, 1.0)

            # 0. Sandy lake banks (same as rivers — visual consistency)
            l_bank = binary_dilation(lmask_filled, iterations=3)
            lb_alpha = gaussian_filter(l_bank.astype(np.float32), sigma=1.6)
            _imshow_overlay(_rgba(h, w, 0.68, 0.52, 0.28,
                                  np.clip(lb_alpha * 0.60, 0.0, 1.0)), zorder=5)

            # 1. Dark teal outline
            l_outline = binary_dilation(lmask_filled, iterations=2)
            lo_alpha  = gaussian_filter(l_outline.astype(np.float32), sigma=0.7)
            _imshow_overlay(_rgba(h, w, 0.02, 0.22, 0.36,
                                  np.clip(lo_alpha * 0.92, 0.0, 1.0)), zorder=6)

            # 2. Turquoise lake fill — slightly deeper than rivers
            l_alpha = gaussian_filter(lmask_filled.astype(np.float32), sigma=0.8)
            peak    = float(l_alpha.max())
            if peak > 0:
                l_alpha = np.clip(l_alpha / peak, 0.0, 1.0)
            _imshow_overlay(_rgba(h, w, 0.10, 0.60, 0.80,
                                  l_alpha * 0.97), zorder=7)

            # 3. Depth gradient — deeper teal towards the centre
            depth_alpha = gaussian_filter(
                (lake_depth * lmask_filled).astype(np.float32), sigma=4.0,
            )
            _imshow_overlay(_rgba(h, w, 0.02, 0.30, 0.55,
                                  np.clip(depth_alpha * 0.45, 0.0, 1.0)), zorder=8)

            # 4. Bathymetric contour rings
            if d_max > 8:
                ring_period = max(4.0, d_max / 7)
                ring_phase  = lake_dist % ring_period
                contour     = (ring_phase < 0.9) & lmask_filled
                c_alpha     = gaussian_filter(contour.astype(np.float32), sigma=0.5)
                _imshow_overlay(_rgba(h, w, 0.04, 0.32, 0.60,
                                      np.clip(c_alpha * 0.20, 0.0, 1.0)), zorder=9)

            # 5. Shore shimmer
            inner_alpha   = gaussian_filter(lmask_filled.astype(np.float32), sigma=2.5)
            shore_shimmer = np.clip(l_alpha - inner_alpha * 0.80, 0.0, 1.0)
            _imshow_overlay(_rgba(h, w, 0.80, 0.96, 1.00,
                                  np.clip(shore_shimmer * 0.55, 0.0, 1.0)), zorder=10)

    # ── Road overlay ──────────────────────────────────────────────────────────
    # zorder 12-14 — sits above all water layers (max water zorder = 10).

    road_mask = world.get("road_mask")
    if road_mask is not None:
        road_arr = np.array(road_mask, dtype=bool)
        if road_arr.shape == tilemap.shape and np.any(road_arr):
            # 1. Dark brown outline
            r_outline = binary_dilation(road_arr, iterations=1)
            ro_alpha  = gaussian_filter(r_outline.astype(np.float32), sigma=0.6)
            _imshow_overlay(_rgba(h, w, 0.22, 0.14, 0.05,
                                  np.clip(ro_alpha * 0.88, 0.0, 1.0)), zorder=12)

            # 2. Warm sandy road fill
            r_alpha = gaussian_filter(road_arr.astype(np.float32), sigma=0.7)
            r_alpha = np.clip(r_alpha, 0.0, 1.0)
            _imshow_overlay(_rgba(h, w, 0.82, 0.60, 0.28,
                                  r_alpha * 0.96), zorder=13)

            # 3. Pale dust shimmer on centre
            d_alpha = gaussian_filter(road_arr.astype(np.float32), sigma=0.3)
            _imshow_overlay(_rgba(h, w, 0.97, 0.88, 0.65,
                                  np.clip(d_alpha * 0.35, 0.0, 1.0)), zorder=14)

    # ── POI markers ───────────────────────────────────────────────────────────
    if show_pois and pois:
        type_markers: dict[str, tuple[str, str, int]] = {
            "village":      ("*",  "#f5a623", 220),
            "ruin":         ("s",  "#9b59b6", 80),
            "dungeon":      ("D",  "#e74c3c", 100),
            "shrine":       ("^",  "#1abc9c", 90),
            "ancient_tree": ("p",  "#2ecc71", 120),
        }
        for poi in pois:
            x, y = poi["pos"]
            poi_type           = poi.get("type", "rl_placed")
            marker, color, sz  = type_markers.get(poi_type, ("*", "#f1c40f", 100))
            ax.scatter(
                x, y,
                marker=marker, c=color, s=sz,
                edgecolors="white", linewidths=0.8,
                zorder=20,
            )

    # ── Axes styling ──────────────────────────────────────────────────────────
    ax.set_xlim(-1, w)
    ax.set_ylim(h, -1)
    ax.set_aspect("equal")
    ax.axis("off")

    # Decorative map border — thin ivory-gold line just inside the axes edge
    ax.add_patch(mpatches.FancyBboxPatch(
        (-0.5, -0.5), w, h,
        boxstyle="square,pad=0",
        linewidth=1.5,
        edgecolor="#8a9bb0",
        facecolor="none",
        zorder=30,
    ))

    if title is None:
        meta      = world.get("metadata", {})
        seed_val  = meta.get("seed", world.get("seed", "?"))
        title     = f"Procedural World — Seed {seed_val} — {w}×{h}"

    ax.set_title(
        title,
        color="#dce8f5",          # cool parchment-white matches Snow biome tone
        fontsize=14,
        pad=9,
        fontweight="bold",
        fontfamily="sans-serif",
        bbox=dict(
            boxstyle="round,pad=0.45",
            facecolor="#1a2332",
            alpha=0.88,
            edgecolor="#4a6080",
            linewidth=1.2,
        ),
    )

    # ── Legend ────────────────────────────────────────────────────────────────
    legend_elements = []
    for bid, (name, color) in DEFAULT_BIOME_PALETTE.items():
        legend_elements.append(
            mpatches.Patch(facecolor=color, edgecolor="#ffffff44", label=name, alpha=0.95),
        )
    legend_elements.append(
        plt.Line2D([0], [0], color="#2ebde0", linewidth=2.5, label="Rivers"),
    )
    legend_elements.append(
        mpatches.Patch(facecolor="#1a99cc", edgecolor="#04384e", label="Lakes"),
    )
    if road_mask is not None and np.any(np.array(road_mask)):
        legend_elements.append(
            mpatches.Patch(facecolor="#bc8040", edgecolor="#d9b580", label="Roads (MST+A*)"),
        )
    legend_elements.append(
        plt.Line2D([0], [0], marker="o", color="w", markerfacecolor="#27ae60",
                   markersize=7, label="Resources"),
    )
    legend_elements.append(
        plt.Line2D([0], [0], marker="*", color="w", markerfacecolor="#f5a623",
                   markersize=10, label="POIs"),
    )

    ax.legend(
        handles=legend_elements,
        loc="upper right",
        facecolor="#0d1117",
        edgecolor="#3a5070",
        labelcolor="#dce8f5",
        fontsize=8.5,
        framealpha=0.92,
        borderpad=0.75,
    )

    fig.tight_layout(pad=0.4)
    return fig


def save_preview(world: Dict[str, Any], filepath: str, **kwargs) -> None:
    """Save a high-resolution preview PNG (240 DPI — portfolio-quality)."""
    fig = visualize_world(world, **kwargs)
    fig.savefig(
        filepath,
        dpi=240,
        facecolor=fig.get_facecolor(),
        bbox_inches="tight",
        pad_inches=0.2,
    )
    plt.close(fig)
