"""
Feature generators: rivers, caves, and resources.
"""

import numpy as np
from typing import List, Tuple, Optional, Set

# D8 neighbor offsets (dy, dx)
_D8 = (
    (-1, -1), (-1, 0), (-1, 1),
    (0, -1),           (0, 1),
    (1, -1),  (1, 0),  (1, 1),
)


def generate_rivers(
    height_map: np.ndarray,
    num_rivers: int = 12,
    max_length: Optional[int] = None,
    carve_amount: float = 0.06,
    seed: int = 42,
    meander_strength: float = 0.55,
    biome_map: Optional[np.ndarray] = None,
    rl_headwater_path: Optional[str] = None,
) -> Tuple[List[List[Tuple[int, int]]], np.ndarray, np.ndarray]:
    """
    Real watershed hydrology — priority-flood + accumulation + lakes.

    Pipeline:
      1. Correlated roughness to break D8 diagonal locking
      2. Sink edges so water exits all four sides
      3. Priority-flood pit fill → every cell has a downhill path to boundary
      4. D8 flow direction + full-map flow accumulation
      5. ★ RL headwater selection (or percentile fallback) — picks WHERE
         rivers start for maximum spatial coverage + biome diversity
      6. Accumulation threshold → connected channel cells (trees, not blobs)
      7. Minimum 2px width everywhere; extra width for high-flow trunk (3px)
      8. Lakes at natural confluence basins, connected to river channels
      9. Trim to coverage budget, carve elevation

    Args:
        biome_map:          Optional biome grid passed to headwater RL agent
                            for biome-diversity scoring of seed placement.
        rl_headwater_path:  Path to trained headwater PPO model.  When set and
                            model exists the RL agent selects headwater seeds;
                            otherwise falls back to percentile selection.

    Returns:
        rivers     – up to ``num_rivers`` (x, y) polylines, longest first
        river_mask – bool (H, W) raster covering channels + lakes
        lake_mask  – bool (H, W) raster covering lake tiles only
    """
    h, w = height_map.shape
    rng = np.random.default_rng(seed)
    empty = np.zeros((h, w), dtype=bool)
    if num_rivers <= 0:
        return [], empty, empty

    from scipy.ndimage import binary_dilation, gaussian_filter

    # ── 1. Correlated roughness ───────────────────────────────────────────────
    elev = height_map.astype(np.float64, copy=True)
    fine   = gaussian_filter(rng.normal(0, 1.0, (h, w)).astype(np.float64), sigma=2.5)
    coarse = gaussian_filter(rng.normal(0, 1.0, (h, w)).astype(np.float64), sigma=9.0)
    elev  += fine * 0.04 + coarse * 0.06

    # ── 2. Edge sinks ─────────────────────────────────────────────────────────
    elev[ 0,  :] -= 0.12
    elev[-1,  :] -= 0.12
    elev[ :,  0] -= 0.12
    elev[ :, -1] -= 0.12

    # ── 3. Priority-flood pit fill ────────────────────────────────────────────
    elev = _priority_flood(elev)

    # ── 4. D8 + accumulation ──────────────────────────────────────────────────
    flow_to = _compute_flow_to(elev)
    acc     = _flow_accumulation(flow_to, (h, w)).astype(np.float32)

    # ── 5. Channel mask ───────────────────────────────────────────────────────
    pos = acc[acc > 1]
    if len(pos) == 0:
        return [], empty

    density = float(np.clip(num_rivers / 12.0, 0.4, 3.0))
    pct     = float(np.clip(96.0 - density * 2.0, 88.0, 96.0))
    thresh  = float(np.percentile(pos, pct))
    channel = acc >= thresh

    # ── 6. Progressive width ──────────────────────────────────────────────────
    la     = np.log1p(acc)
    la_max = float(la.max()) or 1.0
    acc_n  = la / la_max
    s3     = np.ones((3, 3), dtype=np.uint8)

    # Every channel cell gets at least 2px width (eliminates single-pixel trails)
    river_mask = binary_dilation(channel, s3, iterations=1)
    # Mid-flow gets +1 more
    river_mask |= binary_dilation(channel & (acc_n >= 0.55), s3, iterations=1)
    # Trunk gets +1 more (3px total)
    river_mask |= binary_dilation(channel & (acc_n >= 0.75), s3, iterations=1)

    # ── 7. Lakes at natural confluence basins ─────────────────────────────────
    num_lakes = max(2, num_rivers // 4)
    lake_mask, _lake_polys = _generate_lakes(
        acc, flow_to, elev, channel, rng, num_lakes, h, w
    )
    river_mask |= lake_mask

    # ── 8. Coverage cap ───────────────────────────────────────────────────────
    # Raise ceiling slightly to make room for lakes (each ~0.6% of map)
    max_frac  = min(0.15, 0.06 + density * 0.02)
    max_tiles = int(h * w * max_frac)
    n_water   = int(river_mask.sum())
    if n_water > max_tiles:
        ys, xs = np.where(river_mask)
        keep   = np.argsort(-acc[ys, xs])[:max_tiles]
        slim   = np.zeros_like(river_mask)
        slim[ys[keep], xs[keep]] = True
        # Always preserve lake tiles — never trim lakes from the coverage cap
        river_mask = slim | lake_mask

    # ── 9. Polylines — RL or percentile headwater selection, cap to num_rivers ─
    hw_seeds = None
    hw_debug: dict = {}
    if rl_headwater_path is not None:
        try:
            from .rl_river_headwater import select_headwaters_with_rl
            hw_seeds, hw_debug = select_headwaters_with_rl(
                acc, elev, flow_to, biome_map,
                num_rivers, rl_headwater_path,
            )
        except Exception:
            hw_seeds = None  # silently fall back

    chains = _extract_flow_chains(
        acc, flow_to, channel, num_rivers * 3, h, w,
        seed_override=hw_seeds,
    )
    chains.sort(key=len, reverse=True)
    rivers = chains[:num_rivers]

    # ── 10. Carve elevation — deep channel + valley rim ──────────────────────
    # Deep carve along the water channel itself
    height_map[river_mask] = np.maximum(
        height_map[river_mask].astype(np.float64) - carve_amount, 0.02
    )

    # Valley rim: wider corridor at 35 % depth — creates the sloping banks /
    # valley walls that the hillshader turns into visible cliffs and shadows.
    valley_rim = binary_dilation(river_mask, iterations=4) & ~river_mask
    height_map[valley_rim] = np.maximum(
        height_map[valley_rim].astype(np.float64) - carve_amount * 0.35, 0.01
    )

    return rivers, river_mask, lake_mask


def _generate_lakes(
    acc: np.ndarray,
    flow_to: np.ndarray,
    elev: np.ndarray,
    channel: np.ndarray,
    rng: np.random.Generator,
    num_lakes: int,
    h: int,
    w: int,
) -> Tuple[np.ndarray, List[List[Tuple[int, int]]]]:
    """
    Place lakes at natural river confluences.

    Strategy:
    - Candidate sites = channel cells with the highest flow accumulation
      (high in-degree in the flow graph ≈ many tributaries converging)
    - Each lake is an oval grown outward from the candidate, expanding
      preferentially to lower elevation (natural bowl shape)
    - Lakes are connected to existing channels so rivers flow in/out

    Returns lake_mask (H, W bool) and a list of lake boundary polylines.
    """
    lake_mask = np.zeros((h, w), dtype=bool)
    polys: List[List[Tuple[int, int]]] = []

    if num_lakes <= 0:
        return lake_mask, polys

    # Target lake area per lake, scaled to map size
    # ~0.6% of map each = ~1573 cells on 512×512, radius ≈ 22px (clearly visible)
    map_area    = h * w
    lake_area   = int(map_area * 0.006)
    lake_area   = max(400, min(lake_area, 4000))
    lake_radius = int(np.sqrt(lake_area / np.pi))

    # High-confluence candidates: top-accumulation channel cells
    la    = np.log1p(acc)
    la_mx = float(la.max()) or 1.0
    # Bias toward interior (not right on the edge)
    margin  = max(lake_radius + 4, 20)
    valid_y = (np.arange(h)[:, None] >= margin) & (np.arange(h)[:, None] < h - margin)
    valid_x = (np.arange(w)[None, :] >= margin) & (np.arange(w)[None, :] < w - margin)
    interior = valid_y & valid_x

    score_map = (la / la_mx) * channel.astype(np.float32) * interior
    flat_order = np.argsort(-score_map.ravel())

    placed: List[Tuple[int, int]] = []
    min_sep2 = (max(lake_radius * 4, min(h, w) // 5)) ** 2

    for flat in flat_order:
        if len(placed) >= num_lakes:
            break
        cy, cx = int(flat // w), int(flat % w)
        if score_map[cy, cx] <= 0:
            break
        if any((cy - py) ** 2 + (cx - px) ** 2 < min_sep2 for py, px in placed):
            continue

        lake_cells = _grow_lake(elev, cy, cx, lake_area, lake_radius, rng, h, w)
        if len(lake_cells) < lake_area // 5:
            continue

        for ly, lx in lake_cells:
            lake_mask[ly, lx] = True
        placed.append((cy, cx))

        # Boundary polyline (clockwise outline of the lake)
        outline = [(lx, ly) for ly, lx in lake_cells
                   if not all(
                       lake_mask[ly + dy, lx + dx]
                       for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1))
                       if 0 <= ly + dy < h and 0 <= lx + dx < w
                   )]
        if outline:
            polys.append(outline)

    return lake_mask, polys


def _grow_lake(
    elev: np.ndarray,
    cy: int,
    cx: int,
    target_cells: int,
    radius: int,
    rng: np.random.Generator,
    h: int,
    w: int,
) -> List[Tuple[int, int]]:
    """
    Grow a lake from (cy, cx) by expanding to the lowest neighbouring cells.

    Uses a min-heap keyed on elevation so the lake fills natural bowls.
    An oval aspect-ratio is applied as a secondary bias so lakes aren't
    perfectly circular — they follow terrain contours.
    """
    import heapq

    # Random aspect ratio and orientation — gives natural irregular shapes
    aspect   = rng.uniform(0.55, 1.55)
    angle    = rng.uniform(0, np.pi)
    cos_a, sin_a = np.cos(angle), np.sin(angle)
    # Generous bounding ellipse (2.2x instead of 1.6x) so flat pit-filled
    # terrain can still expand to the target_cells count
    bound = 2.2

    def _in_oval(dy: int, dx: int) -> bool:
        rx = dx * cos_a + dy * sin_a
        ry = -dx * sin_a + dy * cos_a
        return (rx / radius) ** 2 + (ry / (radius * aspect)) ** 2 <= bound

    heap: list = [(float(elev[cy, cx]), cy, cx)]
    visited  = np.zeros((h, w), dtype=bool)
    visited[cy, cx] = True
    cells: List[Tuple[int, int]] = []

    while heap and len(cells) < target_cells:
        z, y, x = heapq.heappop(heap)
        cells.append((y, x))
        for dy, dx in _D8:
            ny, nx = y + dy, x + dx
            if not (0 <= ny < h and 0 <= nx < w) or visited[ny, nx]:
                continue
            if not _in_oval(ny - cy, nx - cx):
                continue
            visited[ny, nx] = True
            heapq.heappush(heap, (float(elev[ny, nx]), ny, nx))

    return cells


def _priority_flood(elev: np.ndarray) -> np.ndarray:
    """
    Priority-flood depression filling (Wang & Liu 2006 variant).

    Seeds a min-heap with all boundary cells, then expands inward.
    Any interior cell lower than the current flood level is raised to that
    level + epsilon, guaranteeing a continuous downhill path to the boundary
    for every cell — essential for connected D8 accumulation networks.
    """
    import heapq

    h, w = elev.shape
    filled    = elev.copy()
    processed = np.zeros((h, w), dtype=bool)
    heap: list = []

    # Seed with all four border edges (avoids full-grid double loop)
    border_yx: List[Tuple[int, int]] = []
    for x in range(w):
        border_yx.append((0, x))
        border_yx.append((h - 1, x))
    for y in range(1, h - 1):
        border_yx.append((y, 0))
        border_yx.append((y, w - 1))
    for y, x in border_yx:
        heapq.heappush(heap, (float(filled[y, x]), y, x))
        processed[y, x] = True

    while heap:
        z, y, x = heapq.heappop(heap)
        for dy, dx in _D8:
            ny, nx = y + dy, x + dx
            if not (0 <= ny < h and 0 <= nx < w) or processed[ny, nx]:
                continue
            processed[ny, nx] = True
            if filled[ny, nx] < z:
                filled[ny, nx] = z + 1e-5  # raise pit above current flood level
            heapq.heappush(heap, (float(filled[ny, nx]), ny, nx))

    return filled


def _extract_flow_chains(
    acc: np.ndarray,
    flow_to: np.ndarray,
    channel: np.ndarray,
    max_chains: int,
    h: int,
    w: int,
    seed_override: Optional[List[Tuple[int, int]]] = None,
) -> List[List[Tuple[int, int]]]:
    """
    Walk the D8 graph from channel headwaters downstream.

    If ``seed_override`` is provided (RL-selected headwaters as (y, x) pairs)
    those cells are used as starting points instead of auto-detecting
    zero-in-degree channel cells.  This is the Option C integration point.

    Returns at most ``max_chains`` polylines (unsorted — caller sorts).
    """
    flow_flat    = flow_to.ravel()
    channel_flat = channel.ravel().astype(np.uint8)

    if seed_override is not None and len(seed_override) > 0:
        # Use RL-selected headwaters — filter to valid channel cells
        hw_flat = np.array([y * w + x for y, x in seed_override
                            if 0 <= y < h and 0 <= x < w], dtype=np.int32)
        hw_flat = hw_flat[channel_flat[hw_flat].astype(bool)]
        if len(hw_flat) > 0:
            heads = hw_flat[np.argsort(-acc.ravel()[hw_flat])]
        else:
            seed_override = None  # fall through to auto-detection

    if seed_override is None or len(seed_override) == 0:
        # Auto-detect: headwater = channel cell with no upstream channel neighbour
        valid   = flow_flat >= 0
        up_idx  = np.where(valid)[0]
        dn_idx  = flow_flat[valid]
        both_ch = channel_flat[up_idx] & channel_flat[dn_idx]
        in_deg  = np.zeros(h * w, dtype=np.int32)
        np.add.at(in_deg, dn_idx[both_ch.astype(bool)], 1)
        channel_cells = np.where(channel_flat)[0]
        heads = channel_cells[in_deg[channel_cells] == 0]
        heads = heads[np.argsort(-acc.ravel()[heads])]

    visited = np.zeros(h * w, dtype=bool)
    chains: List[List[Tuple[int, int]]] = []
    min_len = max(6, min(h, w) // 22)

    for head in heads:
        if visited[head] or len(chains) >= max_chains:
            break
        path: List[Tuple[int, int]] = []
        cur = int(head)
        while True:
            if visited[cur]:
                break
            ry, rx = cur // w, cur % w
            path.append((rx, ry))
            visited[cur] = True
            nxt = int(flow_flat[cur])
            if nxt < 0 or not channel_flat[nxt]:
                break
            cur = nxt
        if len(path) >= min_len:
            chains.append(path)

    return chains


def _trace_meandering(
    start: Tuple[int, int],
    mouth: Tuple[int, int],
    work: np.ndarray,
    flow_to: np.ndarray,
    rng: np.random.Generator,
    seed: int,
    max_steps: int,
    carve: float,
    meander_strength: float,
) -> List[Tuple[int, int]]:
    """Downhill walk with OpenSimplex lateral meander — avoids straight beelines."""
    from opensimplex import OpenSimplex

    h, w = work.shape
    x, y = start
    mx, my = mouth
    path: List[Tuple[int, int]] = [(x, y)]
    noise = OpenSimplex(seed=seed + 8800)
    mom_x, mom_y = 0.0, 0.0
    # Bounded visit grid — set lookups on 512² were freezing generation
    visits = np.zeros((h, w), dtype=np.uint8)

    for step in range(max_steps):
        if (x - mx) ** 2 + (y - my) ** 2 <= 25:
            if (x, y) != (mx, my):
                path.append((mx, my))
            break

        cur_h = float(work[y, x])
        to_mx, to_my = mx - x, my - y
        tlen = max(np.hypot(to_mx, to_my), 1.0)
        pmx, pmy = -to_my / tlen, to_mx / tlen  # perpendicular unit vector

        best: Optional[Tuple[int, int, float]] = None
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                if dx == 0 and dy == 0:
                    continue
                nx, ny = x + dx, y + dy
                if not (0 <= nx < w and 0 <= ny < h) or visits[ny, nx]:
                    continue
                nh = float(work[ny, nx])
                drop = cur_h - nh
                toward = ((x - mx) ** 2 + (y - my) ** 2) - ((nx - mx) ** 2 + (ny - my) ** 2)
                lateral = noise.noise3(nx * 0.07, ny * 0.07, step * 0.11) * meander_strength
                bend = (dx * pmx + dy * pmy) * lateral * 14.0
                score = drop * 70.0 + toward * 2.5 + bend
                score += 0.35 * (dx * mom_x + dy * mom_y)
                if drop < -0.004:
                    score -= 4.0
                if best is None or score > best[2]:
                    best = (nx, ny, score)

        if best is None:
            break
        nx, ny, _ = best
        path.append((nx, ny))
        visits[ny, nx] = 1
        work[ny, nx] = max(0.02, work[ny, nx] - carve)
        mom_x = 0.6 * mom_x + 0.4 * (nx - x)
        mom_y = 0.6 * mom_y + 0.4 * (ny - y)
        x, y = nx, ny

    return path


def _skeletonize(mask: np.ndarray, max_passes: int = 80) -> np.ndarray:
    """Thin binary mask to ~1px-wide skeleton (Zhang–Suen, iteration cap)."""
    img = mask.astype(np.uint8).copy()
    h, w = img.shape
    changed = True
    passes = 0
    while changed and passes < max_passes:
        passes += 1
        changed = False
        to_zero: List[Tuple[int, int]] = []
        for y in range(1, h - 1):
            for x in range(1, w - 1):
                if img[y, x] == 0:
                    continue
                n = int(np.sum(img[y - 1 : y + 2, x - 1 : x + 2])) - 1
                if n < 2 or n > 6:
                    continue
                seq = 0
                ring = [
                    (y - 1, x), (y - 1, x + 1), (y, x + 1), (y + 1, x + 1),
                    (y + 1, x), (y + 1, x - 1), (y, x - 1), (y - 1, x - 1),
                ]
                for i in range(8):
                    if img[ring[i]] == 0 and img[ring[(i + 1) % 8]] == 1:
                        seq += 1
                if seq != 1:
                    continue
                if img[y - 1, x] * img[y, x + 1] * img[y + 1, x] != 0:
                    continue
                if img[y, x + 1] * img[y + 1, x] * img[y, x - 1] != 0:
                    continue
                to_zero.append((y, x))
        if to_zero:
            changed = True
            for y, x in to_zero:
                img[y, x] = 0
        to_zero = []
        for y in range(1, h - 1):
            for x in range(1, w - 1):
                if img[y, x] == 0:
                    continue
                n = int(np.sum(img[y - 1 : y + 2, x - 1 : x + 2])) - 1
                if n < 2 or n > 6:
                    continue
                seq = 0
                ring = [
                    (y - 1, x), (y - 1, x + 1), (y, x + 1), (y + 1, x + 1),
                    (y + 1, x), (y + 1, x - 1), (y, x - 1), (y - 1, x - 1),
                ]
                for i in range(8):
                    if img[ring[i]] == 0 and img[ring[(i + 1) % 8]] == 1:
                        seq += 1
                if seq != 1:
                    continue
                if img[y - 1, x] * img[y, x + 1] * img[y + 1, x] != 0:
                    continue
                if img[y - 1, x] * img[y, x + 1] * img[y + 1, x] != 0:
                    continue
                to_zero.append((y, x))
        if to_zero:
            changed = True
            for y, x in to_zero:
                img[y, x] = 0
    return img.astype(bool)


def _extract_skeleton_paths(
    skel: np.ndarray,
    max_paths: int,
    min_len: int,
) -> List[List[Tuple[int, int]]]:
    """Walk skeleton graph from endpoints to junctions/mouths."""
    h, w = skel.shape
    if not np.any(skel):
        return []

    def nbrs(y: int, x: int) -> List[Tuple[int, int]]:
        out: List[Tuple[int, int]] = []
        for dy, dx in _D8:
            ny, nx = y + dy, x + dx
            if 0 <= ny < h and 0 <= nx < w and skel[ny, nx]:
                out.append((ny, nx))
        return out

    endpoints: List[Tuple[int, int]] = []
    for y, x in zip(*np.where(skel)):
        if len(nbrs(y, x)) == 1:
            endpoints.append((int(x), int(y)))

    visited = np.zeros((h, w), dtype=bool)
    paths: List[List[Tuple[int, int]]] = []

    for sx, sy in endpoints:
        if visited[sy, sx] or len(paths) >= max_paths:
            continue
        path: List[Tuple[int, int]] = [(sx, sy)]
        visited[sy, sx] = True
        px, py = sx, sy
        cx, cy = sx, sy
        while True:
            options = [(nx, ny) for ny, nx in nbrs(cy, cx) if not visited[ny, nx]]
            if not options:
                break
            if len(options) > 1:
                break
            ny, nx = options[0]
            path.append((nx, ny))
            visited[ny, nx] = True
            px, py, cx, cy = cx, cy, nx, ny
        if _path_length(path) >= min_len:
            paths.append(path)

    return paths


def _compute_flow_to(elev: np.ndarray) -> np.ndarray:
    """Per-cell flat index of downstream neighbor, or -1 for pit/outlet."""
    h, w = elev.shape
    cur = elev.astype(np.float64)
    best_drop = np.zeros((h, w), dtype=np.float64)
    best_y = np.full((h, w), -1, dtype=np.int32)
    best_x = np.full((h, w), -1, dtype=np.int32)
    yy, xx = np.mgrid[0:h, 0:w]
    for dy, dx in _D8:
        ny = yy + dy
        nx = xx + dx
        valid = (ny >= 0) & (ny < h) & (nx >= 0) & (nx < w)
        drop = np.zeros((h, w), dtype=np.float64)
        drop[valid] = cur[valid] - cur[ny[valid], nx[valid]]
        mask = valid & (drop > best_drop)
        best_drop = np.where(mask, drop, best_drop)
        best_y = np.where(mask, ny, best_y)
        best_x = np.where(mask, nx, best_x)
    out = np.full((h, w), -1, dtype=np.int32)
    has = best_drop > 0
    out[has] = best_y[has] * w + best_x[has]
    return out


def _flow_accumulation(flow_to: np.ndarray, shape: Tuple[int, int]) -> np.ndarray:
    """Upstream cell count (D8 flow accumulation via topological sort)."""
    h, w = shape
    n = h * w
    flow_flat = flow_to.ravel()

    # Vectorised in-degree computation (replaces O(n) Python loop)
    in_deg = np.zeros(n, dtype=np.int32)
    valid_dn = flow_flat[flow_flat >= 0]
    np.add.at(in_deg, valid_dn, 1)

    acc = np.ones(n, dtype=np.int32)
    queue = list(np.where(in_deg == 0)[0])
    while queue:
        cell = queue.pop()
        d = int(flow_flat[cell])
        if d >= 0:
            acc[d] += acc[cell]
            in_deg[d] -= 1
            if in_deg[d] == 0:
                queue.append(d)
    return acc.reshape((h, w))


def _pick_mouths(
    elev: np.ndarray,
    flow_to: np.ndarray,
    rng: np.random.Generator,
    count: int,
) -> List[Tuple[int, int]]:
    """Low coastal cells where rivers exit the map."""
    h, w = elev.shape
    border: List[Tuple[int, int, float]] = []
    for x in range(w):
        border.append((0, x, float(elev[0, x])))
        border.append((h - 1, x, float(elev[h - 1, x])))
    for y in range(1, h - 1):
        border.append((y, 0, float(elev[y, 0])))
        border.append((y, w - 1, float(elev[y, w - 1])))
    border.sort(key=lambda t: t[2])
    mouths: List[Tuple[int, int]] = []
    min_sep = max(20, min(h, w) // 10)
    for y, x, _ in border:
        if all((y - my) ** 2 + (x - mx) ** 2 >= min_sep ** 2 for my, mx in mouths):
            mouths.append((y, x))
            if len(mouths) >= count:
                break
    if not mouths:
        pit = np.argwhere(flow_to < 0)
        if len(pit):
            idx = pit[rng.integers(len(pit))]
            mouths.append((int(idx[0]), int(idx[1])))
        else:
            mouths.append((h - 1, w // 2))
    return mouths


def _pick_headwaters(
    acc: np.ndarray,
    elev: np.ndarray,
    thresh: int,
    count: int,
    rng: np.random.Generator,
) -> List[Tuple[int, int]]:
    h, w = acc.shape
    cands = np.argwhere(acc >= thresh)
    if len(cands) == 0:
        cands = np.argwhere(elev >= np.percentile(elev, 85))
    if len(cands) == 0:
        return [(h // 4, w // 4)]
    scores = acc[cands[:, 0], cands[:, 1]] * 2 + (elev[cands[:, 0], cands[:, 1]] * 100).astype(np.int32)
    order = np.argsort(-scores)
    picked: List[Tuple[int, int]] = []
    min_d2 = max(14, min(h, w) // 18) ** 2
    for idx in order:
        y, x = int(cands[idx][0]), int(cands[idx][1])
        if all((y - py) ** 2 + (x - px) ** 2 >= min_d2 for py, px in picked):
            picked.append((y, x))
            if len(picked) >= count:
                break
    return picked


def _nearest_mouth_xy(start: Tuple[int, int], mouths: List[Tuple[int, int]]) -> Tuple[int, int]:
    sx, sy = start
    best = mouths[0]
    best_d = 1e18
    for my, mx in mouths:
        d = (sx - mx) ** 2 + (sy - my) ** 2
        if d < best_d:
            best_d = d
            best = (mx, my)
    return best


def _path_length(path: List[Tuple[int, int]]) -> int:
    if len(path) < 2:
        return len(path)
    total = 0
    for i in range(1, len(path)):
        total += abs(path[i][0] - path[i - 1][0]) + abs(path[i][1] - path[i - 1][1])
    return total


def _trace_to_mouth(
    start: Tuple[int, int],
    mouth: Tuple[int, int],
    flow_to: np.ndarray,
    work: np.ndarray,
    max_steps: int,
    carve: float,
) -> List[Tuple[int, int]]:
    """Follow flow downhill; when stuck, step toward the coastal mouth."""
    x, y = start
    mx, my = mouth
    h, w = flow_to.shape
    path: List[Tuple[int, int]] = [(x, y)]
    seen: Set[Tuple[int, int]] = {(x, y)}

    for _ in range(max_steps):
        if (x - mx) ** 2 + (y - my) ** 2 <= 16:
            if (x, y) != (mx, my):
                path.append((mx, my))
            break

        moved = False
        d = flow_to[y, x]
        if d >= 0:
            ny, nx = d // w, d % w
            if (nx, ny) not in seen:
                nd = (nx - mx) ** 2 + (ny - my) ** 2
                cd = (x - mx) ** 2 + (y - my) ** 2
                if nd <= cd + 4:
                    path.append((nx, ny))
                    seen.add((nx, ny))
                    work[ny, nx] = max(0.02, work[ny, nx] - carve)
                    x, y = nx, ny
                    moved = True

        if not moved:
            best = None
            best_score = -1e18
            cd = (x - mx) ** 2 + (y - my) ** 2
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    if dx == 0 and dy == 0:
                        continue
                    nx, ny = x + dx, y + dy
                    if not (0 <= nx < w and 0 <= ny < h) or (nx, ny) in seen:
                        continue
                    nd = (nx - mx) ** 2 + (ny - my) ** 2
                    score = (cd - nd) * 12.0 + (float(work[y, x]) - float(work[ny, nx])) * 80.0
                    if score > best_score:
                        best_score = score
                        best = (nx, ny)
            if best is None:
                break
            nx, ny = best
            path.append((nx, ny))
            seen.add((nx, ny))
            work[ny, nx] = max(0.02, work[ny, nx] - carve)
            x, y = nx, ny

    return path


def _rivers_from_accumulation_mask(
    acc: np.ndarray,
    mouths: List[Tuple[int, int]],
    thresh: int,
    count: int,
    min_len: int,
) -> List[List[Tuple[int, int]]]:
    """Extract long polylines from high-accumulation cells."""
    h, w = acc.shape
    mask = acc >= thresh
    if not np.any(mask):
        return []
    my, mx = mouths[0]
    mouth_xy = (int(mx), int(my))
    paths: List[List[Tuple[int, int]]] = []
    starts = np.argwhere(mask & (acc >= np.percentile(acc[mask], 85)))
    if len(starts) == 0:
        starts = np.argwhere(mask)
    order = starts[np.argsort(-acc[starts[:, 0], starts[:, 1]].ravel())]
    for sy, sx in order:
        if len(paths) >= count:
            break
        path = _walk_to_mouth((int(sx), int(sy)), mouth_xy, np.full((h, w), -1, dtype=np.int32), acc.astype(np.float64), h * w)
        path = _resample_path(path, spacing=3)
        if _path_length(path) >= min_len:
            paths.append(path)
    return paths


def _walk_to_mouth(
    start: Tuple[int, int],
    mouth: Tuple[int, int],
    flow_to: np.ndarray,
    work: np.ndarray,
    max_steps: int,
) -> List[Tuple[int, int]]:
    """Follow flow field from start; if stuck, step toward mouth."""
    x, y = start
    mx, my = mouth
    h, w = flow_to.shape
    path = [(x, y)]
    for _ in range(max_steps):
        if (x, y) == (mx, my) or (x - mx) ** 2 + (y - my) ** 2 <= 9:
            path.append((mx, my))
            break
        d = flow_to[y, x]
        if d >= 0:
            ny, nx = d // w, d % w
            if (nx, ny) != (x, y):
                x, y = nx, ny
                path.append((x, y))
                continue
        best = None
        best_score = -1e9
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                if dx == 0 and dy == 0:
                    continue
                nx, ny = x + dx, y + dy
                if not (0 <= nx < w and 0 <= ny < h):
                    continue
                pd = (x - mx) ** 2 + (y - my) ** 2
                nd = (nx - mx) ** 2 + (ny - my) ** 2
                score = (pd - nd) * 10 + (float(work[y, x]) - float(work[ny, nx])) * 50
                if score > best_score:
                    best_score = score
                    best = (nx, ny)
        if best is None:
            break
        x, y = best
        path.append((x, y))
    return _resample_path(path, spacing=2)


def _meander_path(
    path: List[Tuple[int, int]],
    elev: np.ndarray,
    rng: np.random.Generator,
    strength: float,
    passes: int = 1,
) -> List[Tuple[int, int]]:
    """Light lateral jitter while staying on downhill flow."""
    if len(path) < 4 or strength <= 0:
        return path
    h, w = elev.shape
    out = list(path)
    for _ in range(passes):
        curved: List[Tuple[int, int]] = [out[0]]
        for i in range(1, len(out) - 1):
            x, y = out[i]
            if rng.random() > strength:
                curved.append((x, y))
                continue
            dx, dy = out[i + 1][0] - out[i - 1][0], out[i + 1][1] - out[i - 1][1]
            perp = (-dy, dx)
            mag = max(abs(perp[0]), abs(perp[1]), 1)
            step = int(rng.choice([-1, 1]))
            nx = int(np.clip(x + step * perp[0] // mag, 0, w - 1))
            ny = int(np.clip(y + step * perp[1] // mag, 0, h - 1))
            if float(elev[y, x]) >= float(elev[ny, nx]) - 0.01:
                curved.append((nx, ny))
            else:
                curved.append((x, y))
        curved.append(out[-1])
        out = curved
    return out


def _resample_path(path: List[Tuple[int, int]], spacing: int = 3) -> List[Tuple[int, int]]:
    if len(path) <= 2:
        return path
    out = [path[0]]
    acc = 0
    for i in range(1, len(path)):
        acc += abs(path[i][0] - path[i - 1][0]) + abs(path[i][1] - path[i - 1][1])
        if acc >= spacing or i == len(path) - 1:
            if path[i] != out[-1]:
                out.append(path[i])
            acc = 0
    if out[-1] != path[-1]:
        out.append(path[-1])
    return out


def _pick_spaced_cells(
    candidates: np.ndarray,
    count: int,
    rng: np.random.Generator,
    min_dist: float,
) -> List[Tuple[int, int]]:
    if len(candidates) == 0 or count <= 0:
        return []
    order = rng.permutation(len(candidates))
    picked: List[Tuple[int, int]] = []
    min_d2 = min_dist * min_dist
    for idx in order:
        cell = tuple(candidates[idx])
        if all((cell[0] - p[0]) ** 2 + (cell[1] - p[1]) ** 2 >= min_d2 for p in picked):
            picked.append(cell)
            if len(picked) >= count:
                break
    return picked


def generate_caves(
    width: int,
    height: int,
    seed: int,
    density: float = 0.34,
    iterations: int = 3,
    noise_scale: float = 0.12,
) -> np.ndarray:
    """Generate cave systems using noise threshold + cellular automata."""
    from .noise_utils import generate_fbm

    cave_noise = generate_fbm(
        width, height, seed + 777,
        scale=noise_scale, octaves=3, persistence=0.6, lacunarity=2.1,
    )
    caves = cave_noise < density
    for _ in range(iterations):
        new_caves = caves.copy()
        for y in range(1, height - 1):
            for x in range(1, width - 1):
                count = np.sum(caves[y - 1 : y + 2, x - 1 : x + 1]) - caves[y, x]
                if count >= 5:
                    new_caves[y, x] = True
                elif count <= 2:
                    new_caves[y, x] = False
        caves = new_caves
    return caves
