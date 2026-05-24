"""
RL River Headwater Selector — PPO agent that picks WHERE rivers start.

The physics (D8 flow direction, priority-flood, accumulation, channel tracing)
runs unchanged.  Only the SEED SELECTION step is learned:

  Physics pipeline:                           RL decision point
  ─────────────────────────────────────────────────────────────
  FBM elevation → pit-fill → D8 → accumulation
                                    ↓
               [find top-K headwater candidate cells]
                                    ↓
               ★ RL agent picks which N to use as river starts ★
                                    ↓
               walk D8 downstream from selected seeds → polylines

Without RL the selection is a simple percentile threshold.  With RL the agent
learns to choose seeds that produce rivers with good spatial coverage and
biome diversity — the same objectives a human designer would care about.

Architecture
────────────
Observation : (3, 64, 64) CHW float32
  ch 0  log-normalised flow accumulation (where water naturally concentrates)
  ch 1  elevation (headwaters should start high)
  ch 2  selection mask  (which candidates already chosen this episode)

Action      : Discrete(N_HW_CANDIDATES=64) → index into candidate list
Reward      : incremental coverage score per selection
              + quadrant-diversity bonus at episode end
              + biome-diversity bonus at episode end

Fallback    : percentile-based seed selection (original behaviour) when no
              trained model is found.

Resume value: demonstrates ML used to optimise boundary conditions for a
              physics simulation — a defensible, interview-ready architecture.
"""

from __future__ import annotations

import os
from typing import Any, Dict, List, Optional, Tuple

import gymnasium as gym
import numpy as np
import torch as th
from gymnasium import spaces
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor
from torch import nn

# ── Constants ──────────────────────────────────────────────────────────────────

N_HW_CANDIDATES = 64    # candidate headwater slots (padded)
HW_OBS_SIDE     = 64    # spatial observation resolution
HW_TRAIN_SIZE   = 128   # proxy map side-length for training


# ── CNN backbone (simpler than POI agent — 3 channels, no SE needed) ──────────

class HeadwaterCNN(BaseFeaturesExtractor):
    """
    Lightweight 3-channel CNN for headwater selection.

    Input: (B, 3, 64, 64) — accumulation · elevation · selection mask
    Output: (B, features_dim=128)
    """

    def __init__(self, observation_space: spaces.Box, features_dim: int = 128) -> None:
        super().__init__(observation_space, features_dim)
        n_ch = int(observation_space.shape[0])
        self.cnn = nn.Sequential(
            nn.Conv2d(n_ch, 16, kernel_size=3, stride=2, padding=1), nn.ReLU(),
            nn.Conv2d(16,   32, kernel_size=3, stride=2, padding=1), nn.ReLU(),
            nn.Conv2d(32,   32, kernel_size=3, stride=2, padding=1), nn.ReLU(),
            nn.Flatten(),
        )
        with th.no_grad():
            dummy = th.zeros(1, n_ch, HW_OBS_SIDE, HW_OBS_SIDE)
            n_flat = self.cnn(dummy).shape[1]
        self.linear = nn.Sequential(nn.Linear(n_flat, features_dim), nn.ReLU())

    def forward(self, obs: th.Tensor) -> th.Tensor:
        return self.linear(self.cnn(obs))


# ── Candidate extraction ───────────────────────────────────────────────────────

def build_headwater_candidates(
    acc: np.ndarray,
    elev: np.ndarray,
    flow_to: np.ndarray,
    num_rivers: int,
    *,
    max_candidates: int = N_HW_CANDIDATES,
    margin_frac: float = 0.06,
) -> List[Tuple[int, int]]:
    """
    Return up to ``max_candidates`` high-accumulation headwater cells.

    A headwater is a channel cell (top-accumulation) with zero upstream
    channel neighbours in the D8 graph — it is a natural river source.
    We over-sample by 4× relative to ``num_rivers`` and let the RL agent
    (or fallback) pick which ones to actually use.

    Returns list of (y, x) tuples sorted descending by accumulation.
    """
    h, w = acc.shape
    margin = max(4, int(min(h, w) * margin_frac))

    # Accumulation percentile threshold — generous to give agent real choice
    pos = acc[acc > 1]
    if len(pos) == 0:
        return []
    density = float(np.clip(num_rivers / 12.0, 0.4, 3.0))
    pct      = float(np.clip(96.0 - density * 2.0, 82.0, 94.0))
    thresh   = float(np.percentile(pos, pct))
    channel  = (acc >= thresh).ravel()

    # Vectorised in-degree: headwater = zero upstream neighbours in channel
    flow_flat = flow_to.ravel()
    valid_dn  = flow_flat[flow_flat >= 0]
    in_deg    = np.zeros(h * w, dtype=np.int32)
    np.add.at(in_deg, valid_dn, 1)
    # But we only count in-degree within channel cells
    channel_u8 = channel.astype(np.uint8)
    up_idx     = np.where(flow_flat >= 0)[0]
    dn_idx     = flow_flat[up_idx]
    both_ch    = channel_u8[up_idx] & channel_u8[dn_idx]
    in_deg_ch  = np.zeros(h * w, dtype=np.int32)
    np.add.at(in_deg_ch, dn_idx[both_ch.astype(bool)], 1)

    ch_cells  = np.where(channel)[0]
    heads     = ch_cells[in_deg_ch[ch_cells] == 0]

    # Remove border-adjacent cells (they're usually map-edge artefacts)
    hy, hx = heads // w, heads % w
    interior = (
        (hy >= margin) & (hy < h - margin) &
        (hx >= margin) & (hx < w - margin)
    )
    heads = heads[interior]
    if len(heads) == 0:
        # Fallback: take any interior high-acc cell
        interior_mask = np.zeros(h * w, dtype=bool)
        yy, xx = np.mgrid[margin:h-margin, margin:w-margin]
        interior_mask[yy.ravel() * w + xx.ravel()] = True
        heads = np.where(interior_mask & channel)[0]
        if len(heads) == 0:
            return []

    # Sort by accumulation descending; take top max_candidates
    order = np.argsort(-acc.ravel()[heads])
    heads = heads[order[:max_candidates]]
    return [(int(i // w), int(i % w)) for i in heads]


# ── Reward helper ──────────────────────────────────────────────────────────────

def score_headwater_selection(
    selected: List[Tuple[int, int]],
    acc: np.ndarray,
    elev: np.ndarray,
    biome_map: Optional[np.ndarray],
    h: int,
    w: int,
) -> float:
    """
    Evaluate a set of selected headwater seeds (y, x).

    Score components
    ----------------
    quadrant_coverage : fraction of map quadrants that contain at least one
                        headwater (ideal = 1.0, all 4 quadrants covered)
    spacing_bonus     : reward for seeds spread far apart (avg pairwise dist)
    elevation_quality : fraction of selected cells above 60th-pct elevation
    biome_diversity   : unique biomes at seed locations (if biome_map given)
    """
    if not selected:
        return 0.0

    mh, mw = h // 2, w // 2
    quadrant_set: set = set()
    for y, x in selected:
        q = (int(y >= mh), int(x >= mw))
        quadrant_set.add(q)
    coverage = len(quadrant_set) / 4.0

    # Average pairwise distance (normalised)
    if len(selected) > 1:
        ys = np.array([p[0] for p in selected], dtype=np.float32)
        xs = np.array([p[1] for p in selected], dtype=np.float32)
        dy = ys[:, None] - ys[None, :]
        dx = xs[:, None] - xs[None, :]
        dists = np.hypot(dy, dx)
        avg_dist = float(dists.sum()) / max(len(selected) * (len(selected) - 1), 1)
        diag = float(np.hypot(h, w))
        spacing = float(np.clip(avg_dist / (diag * 0.25), 0.0, 1.5))
    else:
        spacing = 0.0

    # Elevation quality
    elev_thresh = float(np.percentile(elev, 60))
    high_count  = sum(1 for y, x in selected if float(elev[y, x]) >= elev_thresh)
    elev_quality = high_count / max(len(selected), 1)

    # Biome diversity
    biome_div = 0.0
    if biome_map is not None and len(selected) > 1:
        unique_biomes = len({int(biome_map[y, x]) for y, x in selected
                             if 0 <= y < h and 0 <= x < w})
        biome_div = unique_biomes / 8.0

    return float(
        coverage    * 2.0   # biggest weight — coverage is the main goal
        + spacing   * 1.0
        + elev_quality * 0.8
        + biome_div * 0.6
    )


# ── Gymnasium environment ─────────────────────────────────────────────────────

class HeadwaterSelectionEnv(gym.Env):
    """
    Select ``num_rivers`` river source cells from N_HW_CANDIDATES candidates.

    Observation: (3, 64, 64) CHW
      ch 0  log-norm accumulation — where the water naturally concentrates
      ch 1  elevation (normalised)
      ch 2  current selection mask (1 where a headwater was already chosen)

    Action: Discrete(N_HW_CANDIDATES) → pick candidate index
    Reward: incremental coverage + spacing gain per pick;
            bonus at terminal step for full quadrant + biome diversity
    """

    metadata = {"render_modes": []}

    def __init__(
        self,
        acc: np.ndarray,
        elev: np.ndarray,
        flow_to: np.ndarray,
        biome_map: Optional[np.ndarray],
        num_rivers: int = 12,
    ) -> None:
        super().__init__()
        self.acc       = acc.astype(np.float32)
        self.elev      = elev.astype(np.float32)
        self.flow_to   = flow_to
        self.biome_map = biome_map
        self.num_rivers = int(num_rivers)
        self.h, self.w = acc.shape

        self.action_space = spaces.Discrete(N_HW_CANDIDATES)
        self.observation_space = spaces.Box(
            low=0.0, high=1.0,
            shape=(3, HW_OBS_SIDE, HW_OBS_SIDE),
            dtype=np.float32,
        )

        self._candidates: List[Tuple[int, int]] = []
        self._selected:   List[Tuple[int, int]] = []
        self._used        = np.zeros(N_HW_CANDIDATES, dtype=bool)
        self._done        = False

        # Pre-compute normalised spatial maps at 64×64 (reused across steps)
        from scipy.ndimage import zoom
        zy, zx = HW_OBS_SIDE / self.h, HW_OBS_SIDE / self.w
        log_acc = np.log1p(self.acc)
        mx = float(log_acc.max()) or 1.0
        self._acc_small  = zoom(log_acc / mx, (zy, zx), order=1).astype(np.float32)
        self._elev_small = zoom(
            (self.elev - self.elev.min()) / max(float(self.elev.max() - self.elev.min()), 1e-6),
            (zy, zx), order=1,
        ).astype(np.float32)

    def reset(self, seed: Optional[int] = None, options: Optional[Dict] = None):
        super().reset(seed=seed)
        self._selected = []
        self._used     = np.zeros(N_HW_CANDIDATES, dtype=bool)
        self._done     = False
        self._candidates = build_headwater_candidates(
            self.acc, self.elev, self.flow_to, self.num_rivers,
            max_candidates=N_HW_CANDIDATES,
        )
        n = len(self._candidates)
        if n > 0:
            self._used_valid_mask = np.zeros(N_HW_CANDIDATES, dtype=bool)
            self._used_valid_mask[:n] = True
        return self._obs(), {}

    def _obs(self) -> np.ndarray:
        sel_map = np.zeros((self.h, self.w), dtype=np.float32)
        for y, x in self._selected:
            if 0 <= y < self.h and 0 <= x < self.w:
                sel_map[y, x] = 1.0
        from scipy.ndimage import zoom
        zy, zx = HW_OBS_SIDE / self.h, HW_OBS_SIDE / self.w
        sel_small = zoom(sel_map, (zy, zx), order=0).astype(np.float32)
        return np.clip(np.stack([self._acc_small, self._elev_small, sel_small], axis=0), 0.0, 1.0)

    def step(self, action: int):
        if self._done:
            return self._obs(), 0.0, True, False, {}

        idx = int(action) % N_HW_CANDIDATES
        prev_score = score_headwater_selection(
            self._selected, self.acc, self.elev, self.biome_map, self.h, self.w
        )

        if idx >= len(self._candidates) or self._used[idx]:
            reward = -0.3
        else:
            y, x = self._candidates[idx]
            self._selected.append((y, x))
            self._used[idx] = True
            new_score = score_headwater_selection(
                self._selected, self.acc, self.elev, self.biome_map, self.h, self.w
            )
            reward = float(new_score - prev_score)

        done = len(self._selected) >= self.num_rivers
        if done:
            # Terminal bonus: extra reward if all 4 quadrants covered
            final = score_headwater_selection(
                self._selected, self.acc, self.elev, self.biome_map, self.h, self.w
            )
            mh, mw = self.h // 2, self.w // 2
            quads = {(int(y >= mh), int(x >= mw)) for y, x in self._selected}
            if len(quads) == 4:
                reward += 2.0
            reward += final * 0.5
            self._done = True

        return self._obs(), float(reward), done, False, {}


# ── Training ───────────────────────────────────────────────────────────────────

def _make_training_env(train_size: int = HW_TRAIN_SIZE) -> "HeadwaterSelectionEnv":
    """Build one fresh training env with a random procedural map."""
    from scipy.ndimage import gaussian_filter

    rng = np.random.default_rng()
    elev = gaussian_filter(rng.random((train_size, train_size)), sigma=train_size * 0.07)
    elev = (elev - elev.min()) / max(float(elev.max() - elev.min()), 1e-6)
    elev = elev.astype(np.float32)

    # Add correlated roughness (same as feature_generators to match test distribution)
    fine   = gaussian_filter(rng.normal(0, 1.0, (train_size, train_size)), sigma=2.5)
    coarse = gaussian_filter(rng.normal(0, 1.0, (train_size, train_size)), sigma=9.0)
    elev  += (fine * 0.04 + coarse * 0.06).astype(np.float32)

    from .feature_generators import _compute_flow_to, _flow_accumulation, _priority_flood
    elev_d = elev.astype(np.float64)
    elev_d[0, :] -= 0.12; elev_d[-1, :] -= 0.12
    elev_d[:, 0] -= 0.12; elev_d[:, -1] -= 0.12
    filled   = _priority_flood(elev_d)
    flow_to  = _compute_flow_to(filled)
    acc      = _flow_accumulation(flow_to, (train_size, train_size))

    try:
        moist = np.clip(
            gaussian_filter(rng.random((train_size, train_size)), sigma=train_size * 0.05) +
            rng.uniform(-0.1, 0.1), 0.0, 1.0
        ).astype(np.float32)
        temp = np.clip(
            gaussian_filter(rng.random((train_size, train_size)), sigma=train_size * 0.05) +
            rng.uniform(-0.1, 0.1), 0.0, 1.0
        ).astype(np.float32)
        from .biome_generator import generate_biome_map
        biome_map = generate_biome_map(elev, temp, moist)["biome_id"].astype(np.int32)
    except Exception:
        biome_map = None

    num_rivers = int(rng.integers(6, 16))
    return HeadwaterSelectionEnv(acc, elev, flow_to, biome_map, num_rivers=num_rivers)


def train_headwater_agent(
    total_timesteps: int = 100_000,
    save_path: str = "models/headwater_selector_ppo.zip",
    n_envs: int = 8,
) -> Any:
    """
    Train the headwater selector PPO on procedural maps.

    Trains ~3–5× faster than the POI agent (shorter episodes, simpler reward).
    Typical wall-clock: ~10 min CPU for 100k steps on 8 parallel envs.
    """
    from stable_baselines3 import PPO
    from stable_baselines3.common.env_util import make_vec_env
    from stable_baselines3.common.vec_env import DummyVecEnv

    os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)

    vec_env = make_vec_env(_make_training_env, n_envs=n_envs, vec_env_cls=DummyVecEnv)
    model = PPO(
        "CnnPolicy",
        vec_env,
        verbose=1,
        learning_rate=3e-4,
        n_steps=256,
        batch_size=128,
        n_epochs=8,
        gamma=0.99,
        gae_lambda=0.95,
        clip_range=0.2,
        ent_coef=0.03,
        policy_kwargs={
            "features_extractor_class":  HeadwaterCNN,
            "features_extractor_kwargs": {"features_dim": 128},
            "normalize_images": False,
            "net_arch": dict(pi=[64, 64], vf=[64, 64]),
        },
        tensorboard_log="./logs/ppo_headwater/",
    )
    print(f"Training headwater selector PPO ({N_HW_CANDIDATES} candidates, "
          f"3-ch CNN, {total_timesteps} steps) …")
    model.learn(total_timesteps=total_timesteps, progress_bar=True)
    model.save(save_path)
    print(f"Headwater model saved → {save_path}")
    vec_env.close()
    return model


# ── Inference ─────────────────────────────────────────────────────────────────

def select_headwaters_with_rl(
    acc: np.ndarray,
    elev: np.ndarray,
    flow_to: np.ndarray,
    biome_map: Optional[np.ndarray],
    num_rivers: int,
    model_path: str = "models/headwater_selector_ppo.zip",
    *,
    n_rollouts: int = 3,
) -> Tuple[Optional[List[Tuple[int, int]]], Dict[str, Any]]:
    """
    Select headwater seeds using the trained PPO agent (multi-rollout best-of-N).

    Returns (seeds, debug_info).  Seeds are (y, x) tuples.
    Returns (None, debug) when no model exists — caller falls back to
    percentile selection.
    """
    debug: Dict[str, Any] = {"method": "percentile_fallback", "rl_selected": 0}

    candidates = build_headwater_candidates(
        acc, elev, flow_to, num_rivers, max_candidates=N_HW_CANDIDATES
    )
    if not candidates:
        return None, debug

    if not os.path.exists(model_path):
        return None, debug

    try:
        from stable_baselines3 import PPO
        model = PPO.load(
            model_path,
            custom_objects={"HeadwaterCNN": HeadwaterCNN},
        )
        # Verify action space matches
        if int(model.action_space.n) != N_HW_CANDIDATES:
            debug["method"] = "percentile_fallback_incompatible_model"
            return None, debug

        best_seeds:  List[Tuple[int, int]] = []
        best_score   = -1e18

        for i in range(max(1, n_rollouts)):
            env = HeadwaterSelectionEnv(acc, elev, flow_to, biome_map, num_rivers)
            obs, _ = env.reset()
            done = False
            while not done:
                action, _ = model.predict(obs, deterministic=(i == 0))
                obs, _, done, _, _ = env.step(int(action))
            score = score_headwater_selection(
                env._selected, acc, elev, biome_map, acc.shape[0], acc.shape[1]
            )
            if len(env._selected) > len(best_seeds) or score > best_score:
                best_seeds, best_score = list(env._selected), score

        debug = {
            "method":       "ppo_headwater",
            "rl_selected":  len(best_seeds),
            "rollouts":     n_rollouts,
            "quality_score": round(best_score, 4),
        }
        return best_seeds if best_seeds else None, debug

    except Exception as exc:
        debug["method"] = f"percentile_fallback_error({exc})"
        return None, debug
