"""
RL Training Script — POI Placement Agent v3

v3 changes over v2:
  - 6-channel spatial observations (adds elevation + water proximity)
  - MapFeaturesExtractorV3 with Squeeze-and-Excitation channel attention
  - Multi-objective reward: spacing · biome fit · diversity · accessibility
  - Larger network (features_dim=384, pi/vf=[256,128])
  - More steps per update (n_steps=512, batch_size=256)

Usage:
    pip install gymnasium stable-baselines3 torch scipy
    python train_rl_agent.py
    python train_rl_agent.py --timesteps 300000 --envs 8

NOTE: v3 models are INCOMPATIBLE with v2 env (different obs channels).
Delete models/poi_placer_ppo.zip before retraining.
"""

from __future__ import annotations

import argparse

from src.rl_poi_placer import (
    N_CANDIDATES,
    N_OBS_CHANNELS,
    RL_TRAIN_SIZE,
    train_poi_agent,
)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train PPO POI placer v3")
    parser.add_argument("--timesteps", type=int, default=300_000,
                        help="Total environment steps (default 300k)")
    parser.add_argument("--envs",      type=int, default=8,
                        help="Parallel environments (default 8)")
    parser.add_argument("--output",    type=str, default="models/poi_placer_ppo.zip")
    args = parser.parse_args()

    print("=" * 64)
    print("TRAINING RL POI PLACEMENT AGENT v3 — SE-CNN + 6-channel obs")
    print("=" * 64)
    print(f"  Map size:      {RL_TRAIN_SIZE}×{RL_TRAIN_SIZE}")
    print(f"  Candidates:    {N_CANDIDATES} per episode")
    print(f"  Obs channels:  {N_OBS_CHANNELS}  (poi·biome·resource·dist·elev·water)")
    print(f"  Timesteps:     {args.timesteps:,}")
    print(f"  Parallel envs: {args.envs}")
    print("  Backbone:      Conv→SE→Conv→SE→Conv + Linear(384)")
    print("  Reward:        spacing · biome-fit · diversity · accessibility · coverage")
    print("  TensorBoard:   ./logs/ppo_poi_v3/")
    print()

    train_poi_agent(
        total_timesteps=args.timesteps,
        save_path=args.output,
        n_envs=args.envs,
    )

    print("\n✅ Training complete!")
    print(f"   Model saved → {args.output}")
    print("   Use in world_generator.py with use_rl_pois=True")
    print("   Monitor training: tensorboard --logdir ./logs/ppo_poi_v3/")
