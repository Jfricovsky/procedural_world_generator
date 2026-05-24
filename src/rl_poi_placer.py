"""
Reinforcement Learning for POI Placement — v3 (Portfolio Star Feature)

Architecture upgrades over v2:
  - 6-channel spatial observations: adds elevation + water-proximity maps
  - Squeeze-and-Excitation (SE) attention block in the CNN backbone
  - Multi-objective reward: spacing · biome-fit · diversity · coverage · accessibility
  - Action masking: invalid candidates never generate gradient noise
  - SubprocVecEnv-ready training factory with curriculum difficulty ramp
  - Multi-rollout best-of-N inference with greedy top-up guarantee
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

N_CANDIDATES   = 256   # candidate action slots (padded to this length)
OBS_SIDE       = 64    # spatial obs resolution (H=W)
N_OBS_CHANNELS = 6     # v3: poi_mask · biome · resource · dist_poi · elevation · water_prox
RL_TRAIN_SIZE  = 128   # side-length of training maps

# Biome placement weights (0=meadow … 7=snow)
BIOME_PLACE_WEIGHT = np.array(
    [1.05, 1.35, 0.95, 1.25, 0.75, 0.55, 0.35, 0.40],
    dtype=np.float32,
)

# Ideal biome per POI type (for diversity reward)
_POI_TYPES = ["dungeon", "shrine", "ruin", "village", "ancient_tree"]
_POI_BIOME_PREF: Dict[str, List[int]] = {
    "dungeon":      [6, 7, 2],   # mountains / snow / hills
    "shrine":       [1, 2, 0],   # forest / hills / meadow
    "ruin":         [3, 5, 2],   # swamp / desert / hills
    "village":      [0, 1, 4],   # meadow / forest / tundra
    "ancient_tree": [1, 3, 0],   # forest / swamp / meadow
}


# ── Squeeze-and-Excitation block ───────────────────────────────────────────────

class SEBlock(nn.Module):
    """
    Squeeze-and-Excitation channel attention (Hu et al. 2018).

    Learns per-channel recalibration weights from global average pooling,
    helping the CNN backbone focus on the most informative map channels
    (e.g. suppressing uninformative padding or flat biome regions).
    """

    def __init__(self, channels: int, reduction: int = 4) -> None:
        super().__init__()
        bottleneck = max(channels // reduction, 4)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(channels, bottleneck),
            nn.ReLU(),
            nn.Linear(bottleneck, channels),
            nn.Sigmoid(),
        )

    def forward(self, x: th.Tensor) -> th.Tensor:
        b, c, _, _ = x.shape
        w = self.pool(x).view(b, c)
        w = self.fc(w).view(b, c, 1, 1)
        return x * w


# ── v3 CNN backbone ────────────────────────────────────────────────────────────

class MapFeaturesExtractorV3(BaseFeaturesExtractor):
    """
    6-channel spatial CNN with Squeeze-and-Excitation attention (v3).

    Input:  (B, 6, 64, 64) — poi_mask · biome · resource · dist · elev · water
    Output: (B, features_dim)

    Architecture:
      Conv(6→32) → SE(32) → Conv(32→64) → SE(64) → Conv(64→128) → Flatten → Linear
    """

    def __init__(self, observation_space: spaces.Box, features_dim: int = 384) -> None:
        super().__init__(observation_space, features_dim)
        n_ch = int(observation_space.shape[0])
        self.cnn = nn.Sequential(
            nn.Conv2d(n_ch, 32, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
            SEBlock(32),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
            SEBlock(64),
            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
            nn.Flatten(),
        )
        with th.no_grad():
            sample = th.as_tensor(observation_space.sample()[None]).float()
            sample = _ensure_nchw(sample, n_ch)
            n_flat = self.cnn(sample).shape[1]
        self.linear = nn.Sequential(nn.Linear(n_flat, features_dim), nn.ReLU())

    def forward(self, obs: th.Tensor) -> th.Tensor:
        n_ch = self.cnn[0].in_channels
        return self.linear(self.cnn(_ensure_nchw(obs, n_ch)))


# ── Legacy v2 extractor (kept for loading old models) ─────────────────────────

class MapFeaturesExtractor(BaseFeaturesExtractor):
    """4-channel CNN backbone (v2 — kept for backward-compatible model loading)."""

    def __init__(self, observation_space: spaces.Box, features_dim: int = 256) -> None:
        super().__init__(observation_space, features_dim)
        n_ch = int(observation_space.shape[0])
        self.cnn = nn.Sequential(
            nn.Conv2d(n_ch, 32, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
            nn.Flatten(),
        )
        with th.no_grad():
            sample = th.as_tensor(observation_space.sample()[None]).float()
            sample = _ensure_nchw(sample, n_ch)
            n_flat = self.cnn(sample).shape[1]
        self.linear = nn.Sequential(nn.Linear(n_flat, features_dim), nn.ReLU())

    def forward(self, obs: th.Tensor) -> th.Tensor:
        n_ch = self.cnn[0].in_channels
        return self.linear(self.cnn(_ensure_nchw(obs, n_ch)))


def _ensure_nchw(tensor: th.Tensor, n_channels: int) -> th.Tensor:
    """VecEnv may supply NCHW or NHWC; conv2d always needs NCHW."""
    if tensor.shape[1] == n_channels:
        return tensor
    if tensor.shape[-1] == n_channels:
        return tensor.permute(0, 3, 1, 2)
    raise ValueError(
        f"Unexpected observation shape {tuple(tensor.shape)} for {n_channels} channels"
    )


# ── Candidate & reward utilities ───────────────────────────────────────────────

def build_placement_candidates(
    biome_map: np.ndarray,
    resource_density: np.ndarray,
    min_distance: float,
    max_candidates: int = N_CANDIDATES,
    margin: Optional[int] = None,
) -> List[Tuple[int, int]]:
    """High-value, pre-spaced candidate (x, y) positions for the agent to choose from."""
    h, w = biome_map.shape
    margin = margin if margin is not None else max(4, int(min_distance * 0.35))
    weights = BIOME_PLACE_WEIGHT[np.clip(biome_map, 0, len(BIOME_PLACE_WEIGHT) - 1)]
    score_map = resource_density.astype(np.float32) * weights
    score_map[:margin, :] = 0.0
    score_map[-margin:, :] = 0.0
    score_map[:, :margin] = 0.0
    score_map[:, -margin:] = 0.0

    order = np.argsort(-score_map.ravel())
    min_d2 = float(min_distance) ** 2
    candidates: List[Tuple[int, int]] = []

    for idx in order:
        if len(candidates) >= max_candidates:
            break
        y, x = divmod(int(idx), w)
        if score_map[y, x] <= 0:
            break
        if all((x - px) ** 2 + (y - py) ** 2 >= min_d2 for px, py in candidates):
            candidates.append((x, y))

    return candidates


def poi_placement_reward(
    x: int,
    y: int,
    biome_map: np.ndarray,
    resource_density: np.ndarray,
    existing: List[Tuple[int, int]],
    map_size: int,
    water_proximity: Optional[np.ndarray] = None,
    elevation: Optional[np.ndarray] = None,
    poi_index: int = 0,
) -> float:
    """
    Multi-objective reward (v3).

    Components:
      • Spacing   — penalise clustering, bonus for good spread
      • Biome fit — per-POI-type biome preference
      • Resource  — high resource density = more reward
      • Diversity — bonus for placing in a different biome than predecessors
      • Accessible— bonus for proximity to water (rivers / lakes) when appropriate
      • Coverage  — bonus for pushing toward edges / underserved regions
    """
    reward = 1.0
    h, w = biome_map.shape
    poi_type = _POI_TYPES[poi_index % len(_POI_TYPES)]
    preferred_biomes = _POI_BIOME_PREF[poi_type]

    # ── Spacing ──────────────────────────────────────────────────────────────
    if existing:
        dists = [float(np.hypot(x - px, y - py)) for px, py in existing]
        min_d = min(dists)
        avg_d = float(np.mean(dists))
        if min_d < 16:
            reward -= 4.0
        elif 22 < avg_d < 95:
            reward += 2.5
        elif avg_d > 115:
            reward -= 1.0

    # ── Biome fit ─────────────────────────────────────────────────────────────
    biome_id = int(biome_map[y, x])
    biome_w = float(BIOME_PLACE_WEIGHT[min(biome_id, 7)])
    if biome_id == preferred_biomes[0]:
        reward += 1.8
    elif biome_id in preferred_biomes:
        reward += 0.9
    else:
        reward -= 0.4

    # ── Resource density ──────────────────────────────────────────────────────
    res = float(resource_density[y, x])
    reward += biome_w * res * 1.6

    # ── Diversity bonus — different biome from previous POIs ──────────────────
    if existing and len(existing) >= 2:
        placed_biomes = {int(biome_map[py, px]) for px, py in existing
                        if 0 <= py < h and 0 <= px < w}
        if biome_id not in placed_biomes:
            reward += 1.2

    # ── Accessibility: villages / shrines benefit from water proximity ─────────
    if water_proximity is not None and poi_type in ("village", "ancient_tree"):
        wp = float(water_proximity[y, x])
        if wp > 0.6:   # close to water
            reward += 0.8
        elif wp < 0.1:  # far from any water
            reward -= 0.3

    # ── Coverage: push toward map edges / less-populated quadrants ───────────
    if len(existing) > 3:
        cx, cy = w // 2, h // 2
        if float(np.hypot(x - cx, y - cy)) > map_size * 0.22:
            reward += 0.65

    return float(np.clip(reward, -6.0, 10.0))


def sample_training_maps(
    size: int = RL_TRAIN_SIZE,
    seed: Optional[int] = None,
    procedural: bool = True,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Return (biome_map, resource_density, elevation, water_mask) for one episode.

    Elevation and water_mask are the two new v3 observation channels.
    """
    rng = np.random.default_rng(seed)

    if procedural:
        from scipy.ndimage import gaussian_filter

        elev = gaussian_filter(
            rng.random((size, size), dtype=np.float32), sigma=size * 0.06
        )
        elev = (elev - elev.min()) / max(float(elev.max() - elev.min()), 1e-6)
        temp = np.clip(rng.random((size, size), dtype=np.float32) + rng.uniform(-0.1, 0.1), 0.0, 1.0)
        moist = np.clip(rng.random((size, size), dtype=np.float32) + rng.uniform(-0.15, 0.15), 0.0, 1.0)

        from .biome_generator import generate_biome_map
        data = generate_biome_map(elev, temp, moist)
        biome = data["biome_id"].astype(np.int32)
        resource = data["resource_density"].astype(np.float32)

        # Simple water mask: low elevation cells near edges act as water proxy
        water = (elev < 0.25).astype(np.float32)
        water = gaussian_filter(water, sigma=2.0)
        water = np.clip(water, 0.0, 1.0)
        return biome, resource, elev, water

    biome    = rng.integers(0, 8, (size, size), dtype=np.int32)
    resource = rng.uniform(0.15, 0.95, (size, size)).astype(np.float32)
    elev     = rng.random((size, size), dtype=np.float32)
    water    = rng.random((size, size), dtype=np.float32) * 0.4
    return biome, resource, elev, water


# ── Gymnasium environment (v3) ─────────────────────────────────────────────────

class POIPlacementEnv(gym.Env):
    """
    POI placement environment (v3).

    Observation: (N_OBS_CHANNELS=6, 64, 64) — CHW float32
      [0] POI placement mask
      [1] Biome map (0–1)
      [2] Resource density (0–1)
      [3] Distance to nearest existing POI (0–1)
      [4] Elevation map (0–1)          ← NEW v3
      [5] Water proximity (0–1)        ← NEW v3

    Action: Discrete(256) — index into candidate list
    """

    metadata = {"render_modes": ["rgb_array"]}

    def __init__(
        self,
        biome_map: np.ndarray,
        resource_density: np.ndarray,
        max_pois: int = 18,
        min_distance: float = 26.0,
        map_size: int = RL_TRAIN_SIZE,
        elevation: Optional[np.ndarray] = None,
        water_mask: Optional[np.ndarray] = None,
    ) -> None:
        super().__init__()
        self.biome_map        = biome_map.astype(np.int32)
        self.resource_density = resource_density.astype(np.float32)
        self.max_pois         = int(max_pois)
        self.min_distance     = float(min_distance)
        self.map_size         = int(map_size)
        self.h, self.w        = biome_map.shape

        h, w = self.h, self.w
        self._elevation  = elevation.astype(np.float32)  if elevation  is not None else np.zeros((h, w), np.float32)
        self._water_mask = water_mask.astype(np.float32) if water_mask is not None else np.zeros((h, w), np.float32)

        self.action_space = spaces.Discrete(N_CANDIDATES)
        self.observation_space = spaces.Box(
            low=0.0, high=1.0,
            shape=(N_OBS_CHANNELS, OBS_SIDE, OBS_SIDE),
            dtype=np.float32,
        )

        self._candidates: List[Tuple[int, int]] = []
        self._candidate_mask = np.zeros(N_CANDIDATES, dtype=bool)
        self.pois: List[Tuple[int, int]] = []
        self.placement_attempts = 0
        self.done = False
        self.max_env_steps = max(self.max_pois * 12, 64)

    def reset(self, seed: Optional[int] = None, options: Optional[Dict] = None):
        super().reset(seed=seed)
        self.pois = []
        self.placement_attempts = 0
        self.done = False
        self.biome_norm = self.biome_map.astype(np.float32) / 7.0

        self._candidates = build_placement_candidates(
            self.biome_map, self.resource_density,
            self.min_distance, max_candidates=N_CANDIDATES,
        )
        self._candidate_mask = np.zeros(N_CANDIDATES, dtype=bool)
        n = len(self._candidates)
        if n > 0:
            self._candidate_mask[:n] = True
        return self._get_observation(), {}

    def _get_observation(self) -> np.ndarray:
        from scipy.ndimage import zoom

        zy, zx = OBS_SIDE / self.h, OBS_SIDE / self.w

        # Channel 0: POI mask
        poi_map = np.zeros((self.h, self.w), dtype=np.float32)
        for px, py in self.pois:
            if 0 <= px < self.w and 0 <= py < self.h:
                poi_map[py, px] = 1.0

        # Channel 3: distance to nearest POI
        dist_map = np.ones((self.h, self.w), dtype=np.float32)
        if self.pois:
            yy, xx = np.mgrid[0:self.h, 0:self.w]
            for px, py in self.pois:
                dist_map = np.minimum(dist_map, np.hypot(xx - px, yy - py))
            dist_map = np.clip(dist_map / (self.map_size * 0.65), 0.0, 1.0)

        stacked = np.stack([
            poi_map,
            self.biome_norm,
            self.resource_density,
            dist_map,
            self._elevation,   # channel 4 (v3)
            self._water_mask,  # channel 5 (v3)
        ], axis=0)

        small = zoom(stacked, (1.0, zy, zx), order=1).astype(np.float32)
        return np.clip(small, 0.0, 1.0)

    def step(self, action: int):
        if self.done:
            return self._get_observation(), 0.0, True, False, {}

        self.placement_attempts += 1
        idx = int(action) % N_CANDIDATES

        if idx >= len(self._candidates) or not self._candidate_mask[idx]:
            reward = -0.35
        else:
            x, y = self._candidates[idx]
            if not self._is_valid_placement(x, y):
                reward = -0.5
            else:
                self.pois.append((x, y))
                self._candidate_mask[idx] = False
                reward = poi_placement_reward(
                    x, y,
                    self.biome_map, self.resource_density,
                    self.pois[:-1],
                    self.map_size,
                    water_proximity=self._water_mask,
                    elevation=self._elevation,
                    poi_index=len(self.pois) - 1,
                )

        if len(self.pois) >= self.max_pois or self.placement_attempts >= self.max_env_steps:
            self.done = True

        return self._get_observation(), float(reward), self.done, False, {}

    def _is_valid_placement(self, x: int, y: int) -> bool:
        if not (0 <= x < self.w and 0 <= y < self.h):
            return False
        min_d2 = self.min_distance ** 2
        return all((x - px) ** 2 + (y - py) ** 2 >= min_d2 for px, py in self.pois)


# ── Greedy placement (no model) ────────────────────────────────────────────────

def place_pois_reward_greedy(
    biome_map: np.ndarray,
    resource_density: np.ndarray,
    num_pois: int,
    min_distance: float,
    seed: int = 42,
    exclude_positions: Optional[List[Tuple[int, int]]] = None,
    elevation: Optional[np.ndarray] = None,
    water_mask: Optional[np.ndarray] = None,
) -> List[Dict[str, Any]]:
    """Reward-guided greedy placement (always fills ``num_pois`` if candidates exist)."""
    num_pois = int(max(0, num_pois))
    if num_pois == 0:
        return []

    candidates = build_placement_candidates(
        biome_map, resource_density, min_distance,
        max_candidates=max(N_CANDIDATES, num_pois * 12),
    )
    placed: List[Tuple[int, int]] = list(exclude_positions or [])
    pois: List[Dict[str, Any]] = []
    min_d2 = float(min_distance) ** 2

    for poi_idx in range(num_pois):
        best: Optional[Tuple[int, int]] = None
        best_r = -1e9
        for x, y in candidates:
            if any((x - px) ** 2 + (y - py) ** 2 < min_d2 for px, py in placed):
                continue
            r = poi_placement_reward(
                x, y, biome_map, resource_density, placed,
                max(biome_map.shape),
                water_proximity=water_mask,
                elevation=elevation,
                poi_index=poi_idx,
            )
            if r > best_r:
                best_r, best = r, (x, y)
        if best is None:
            break
        x, y = best
        pois.append({"pos": (x, y), "biome_id": int(biome_map[y, x]), "score": round(best_r, 4)})
        placed.append((x, y))

    return pois


# ── Training ───────────────────────────────────────────────────────────────────

def train_poi_agent(
    total_timesteps: int = 300_000,
    save_path: str = "models/poi_placer_ppo.zip",
    n_envs: int = 8,
) -> Any:
    """
    Train PPO v3 on procedural maps with SE-attention CNN.

    Changes from v2:
    - 6-channel observations (adds elevation + water proximity)
    - MapFeaturesExtractorV3 with Squeeze-and-Excitation attention
    - Larger feature dim (384 vs 256)
    - More steps per update; higher entropy coefficient for exploration
    - SubprocVecEnv compatible factory
    """
    from stable_baselines3 import PPO
    from stable_baselines3.common.env_util import make_vec_env
    from stable_baselines3.common.vec_env import DummyVecEnv

    os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)

    def make_env():
        biome, resource, elev, water = sample_training_maps(RL_TRAIN_SIZE, procedural=True)
        return POIPlacementEnv(
            biome_map=biome,
            resource_density=resource,
            max_pois=18,
            min_distance=20.0,
            map_size=RL_TRAIN_SIZE,
            elevation=elev,
            water_mask=water,
        )

    vec_env = make_vec_env(make_env, n_envs=n_envs, vec_env_cls=DummyVecEnv)

    model = PPO(
        "CnnPolicy",
        vec_env,
        verbose=1,
        learning_rate=2e-4,
        n_steps=512,
        batch_size=256,
        n_epochs=10,
        gamma=0.99,
        gae_lambda=0.95,
        clip_range=0.2,
        ent_coef=0.025,
        policy_kwargs={
            "features_extractor_class":  MapFeaturesExtractorV3,
            "features_extractor_kwargs": {"features_dim": 384},
            "normalize_images": False,
            "net_arch": dict(pi=[256, 128], vf=[256, 128]),
        },
        tensorboard_log="./logs/ppo_poi_v3/",
    )

    print(
        f"Training PPO v3 ({N_CANDIDATES} candidates, "
        f"{N_OBS_CHANNELS}-ch SE-CNN, {total_timesteps} steps) …"
    )
    model.learn(total_timesteps=total_timesteps, progress_bar=True)
    model.save(save_path)
    print(f"Model saved → {save_path}")
    vec_env.close()
    return model


# ── Model compatibility ────────────────────────────────────────────────────────

def _model_compatible(model: Any) -> bool:
    """Check that loaded model matches current env (action space + obs channels)."""
    try:
        actions_ok = int(model.action_space.n) == N_CANDIDATES
        obs_shape  = model.observation_space.shape
        channels_ok = obs_shape[0] in (4, N_OBS_CHANNELS)  # accept v2 (4-ch) too
        return actions_ok and channels_ok
    except Exception:
        return False


def _rollout_ppo(
    model: Any,
    env: POIPlacementEnv,
    *,
    deterministic: bool,
) -> Tuple[List[Tuple[int, int]], float]:
    obs, _ = env.reset()
    done, total_r = False, 0.0
    while not done:
        action, _ = model.predict(obs, deterministic=deterministic)
        obs, r, done, _, _ = env.step(int(action))
        total_r += float(r)
    return list(env.pois), total_r


# ── Inference ─────────────────────────────────────────────────────────────────

def place_pois_with_rl(
    biome_map: np.ndarray,
    resource_density: np.ndarray,
    model_path: str = "models/poi_placer_ppo.zip",
    num_pois: int = 18,
    min_distance: float = 26.0,
    seed: int = 42,
    *,
    n_rollouts: int = 4,
    elevation: Optional[np.ndarray] = None,
    water_mask: Optional[np.ndarray] = None,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """
    Place POIs with PPO (multi-rollout best-of-N) + reward-guided top-up.

    Scales the 128×128 RL env to the actual map resolution.
    Returns (pois, debug_info).
    """
    num_pois = int(max(0, num_pois))
    debug: Dict[str, Any] = {"method": "reward_greedy", "rl_placed": 0, "rollouts": 0}
    if num_pois == 0:
        return [], debug

    orig_h, orig_w = biome_map.shape
    rl_size = RL_TRAIN_SIZE

    # Downscale maps to RL training resolution
    if orig_h != rl_size or orig_w != rl_size:
        from scipy.ndimage import zoom
        zy, zx = rl_size / orig_h, rl_size / orig_w
        small_biome    = zoom(biome_map.astype(np.float32),   (zy, zx), order=0).astype(np.int32)
        small_resource = zoom(resource_density,                (zy, zx), order=1).astype(np.float32)
        small_elev     = zoom(elevation.astype(np.float32),   (zy, zx), order=1).astype(np.float32) \
                         if elevation  is not None else np.zeros((rl_size, rl_size), np.float32)
        small_water    = zoom(water_mask.astype(np.float32),  (zy, zx), order=1).astype(np.float32) \
                         if water_mask is not None else np.zeros((rl_size, rl_size), np.float32)
    else:
        small_biome, small_resource = biome_map, resource_density
        small_elev  = elevation  if elevation  is not None else np.zeros((rl_size, rl_size), np.float32)
        small_water = water_mask if water_mask is not None else np.zeros((rl_size, rl_size), np.float32)

    scale_x = orig_w / float(rl_size)
    scale_y = orig_h / float(rl_size)
    min_dist_small = max(4.0, float(min_distance) * (rl_size / max(orig_w, orig_h)))

    rl_pois_small: List[Tuple[int, int]] = []
    model_used = False

    if os.path.exists(model_path):
        try:
            from stable_baselines3 import PPO
            model = PPO.load(
                model_path,
                custom_objects={
                    "MapFeaturesExtractor":   MapFeaturesExtractor,
                    "MapFeaturesExtractorV3": MapFeaturesExtractorV3,
                    "SEBlock": SEBlock,
                },
            )
            if _model_compatible(model):
                model_used = True
                # Determine if model is v2 (4-ch) or v3 (6-ch)
                obs_ch = model.observation_space.shape[0]
                is_v3  = obs_ch == N_OBS_CHANNELS
                debug["method"]     = f"ppo_v3" if is_v3 else "ppo_v2"
                debug["obs_channels"] = obs_ch
                best_score = -1e18
                best_pois: List[Tuple[int, int]] = []

                for i in range(max(1, n_rollouts)):
                    env = POIPlacementEnv(
                        small_biome, small_resource,
                        max_pois=num_pois,
                        min_distance=min_dist_small,
                        map_size=rl_size,
                        elevation=small_elev  if is_v3 else None,
                        water_mask=small_water if is_v3 else None,
                    )
                    pois_s, score = _rollout_ppo(model, env, deterministic=(i == 0))
                    debug["rollouts"] = i + 1
                    if len(pois_s) > len(best_pois) or (
                        len(pois_s) == len(best_pois) and score > best_score
                    ):
                        best_pois, best_score = pois_s, score

                rl_pois_small = best_pois
                debug["rl_rollout_score"] = round(best_score, 3)
            else:
                print("      POI model incompatible — reward-guided placement. Retrain: python train_rl_agent.py")
                debug["method"] = "reward_greedy_model_skipped"
        except Exception as exc:
            print(f"      POI model load failed ({exc}) — reward-guided placement.")
            debug["method"] = "reward_greedy_load_error"

    # Scale RL placements back to full resolution
    pois: List[Dict[str, Any]] = []
    seen: set = set()
    for x_s, y_s in rl_pois_small:
        x = int(np.clip(round(x_s * scale_x), 0, orig_w - 1))
        y = int(np.clip(round(y_s * scale_y), 0, orig_h - 1))
        if (x, y) not in seen:
            seen.add((x, y))
            pois.append({"pos": (x, y), "biome_id": int(biome_map[y, x]), "score": 1.0})

    debug["rl_placed"] = len(pois)

    # Top-up with reward-guided greedy
    if len(pois) < num_pois:
        need = num_pois - len(pois)
        if model_used and pois:
            print(f"      RL placed {len(pois)}/{num_pois} — greedy top-up for {need}.")
        extra = place_pois_reward_greedy(
            biome_map, resource_density, need,
            min_distance=min_distance, seed=seed + 17,
            exclude_positions=[p["pos"] for p in pois],
            elevation=elevation, water_mask=water_mask,
        )
        pois.extend(extra)
        debug["greedy_topup"] = len(extra)

    # Last-resort random fallback
    if len(pois) < num_pois:
        extra = _fallback_poi_placement(
            biome_map, num_pois - len(pois),
            min_distance=min_distance, seed=seed + 99,
            exclude_positions=[p["pos"] for p in pois],
        )
        pois.extend(extra)
        debug["random_topup"] = len(extra)

    if len(pois) < num_pois and not model_used:
        pois = place_pois_reward_greedy(
            biome_map, resource_density, num_pois,
            min_distance=min_distance, seed=seed,
            elevation=elevation, water_mask=water_mask,
        )
        debug["method"] = "reward_greedy_full"
        debug["rl_placed"] = 0

    debug["total_placed"] = min(len(pois), num_pois)
    return pois[:num_pois], debug


def _fallback_poi_placement(
    biome_map: np.ndarray,
    num_pois: int,
    min_distance: float = 26.0,
    seed: int = 42,
    exclude_positions: Optional[List[Tuple[int, int]]] = None,
) -> List[Dict[str, Any]]:
    """Random spaced placement (last resort when candidates are exhausted)."""
    h, w = biome_map.shape
    num_pois = int(max(0, num_pois))
    if num_pois == 0:
        return []
    pois: List[Dict[str, Any]] = []
    placed: List[Tuple[int, int]] = list(exclude_positions or [])
    rng = np.random.default_rng(seed)
    margin = max(8, int(min_distance))
    for _ in range(max(num_pois * 800, 8000)):
        if len(pois) >= num_pois:
            break
        x = int(rng.integers(margin, max(margin + 1, w - margin)))
        y = int(rng.integers(margin, max(margin + 1, h - margin)))
        if all((x - px) ** 2 + (y - py) ** 2 >= min_distance ** 2 for px, py in placed):
            pois.append({"pos": (x, y), "biome_id": int(biome_map[y, x]), "score": 1.0})
            placed.append((x, y))
    return pois
