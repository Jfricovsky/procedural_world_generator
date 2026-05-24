"""
RL Headwater Selector Training Script

Trains a PPO agent to choose river source cells that maximise spatial
coverage and biome diversity of the generated river network.

The physics (D8 flow, priority-flood, accumulation tracing) is unchanged.
Only the seed-selection decision is learned — the agent sees the full
flow-accumulation map and picks which high-accumulation cells to start
rivers from.

Architecture
------------
  Observation: (3, 64, 64) — log-acc · elevation · selection mask
  Action:      Discrete(64) — pick from top-K headwater candidates
  Backbone:    3-layer CNN → Linear(128)
  Reward:      incremental coverage/spacing/elevation/biome-diversity gain
  Training:    PPO on fresh procedural maps (new terrain each episode)

Usage
-----
    python train_headwater_agent.py
    python train_headwater_agent.py --timesteps 150000 --envs 8

After training, set `rl_headwater_model_path` in `load_default_params()` or
pass `rl_headwater_path` to `generate_rivers()` to activate.

TensorBoard: tensorboard --logdir ./logs/ppo_headwater/
"""

from __future__ import annotations

import argparse

from src.rl_river_headwater import (
    N_HW_CANDIDATES,
    HW_TRAIN_SIZE,
    train_headwater_agent,
)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train RL headwater selector")
    parser.add_argument("--timesteps", type=int, default=100_000,
                        help="Total env steps (default 100k — trains in ~10 min CPU)")
    parser.add_argument("--envs",      type=int, default=8,
                        help="Parallel environments")
    parser.add_argument("--output",    type=str,
                        default="models/headwater_selector_ppo.zip")
    args = parser.parse_args()

    print("=" * 64)
    print("TRAINING RL RIVER HEADWATER SELECTOR")
    print("=" * 64)
    print(f"  Map size:       {HW_TRAIN_SIZE}×{HW_TRAIN_SIZE}")
    print(f"  Candidates:     {N_HW_CANDIDATES} per episode")
    print(f"  Obs:            (3, 64, 64) — log-acc · elev · selection")
    print(f"  Timesteps:      {args.timesteps:,}")
    print(f"  Parallel envs:  {args.envs}")
    print("  Physics:        D8 + priority-flood (unchanged)")
    print("  Learned:        which headwaters to start rivers from")
    print("  Reward:         quadrant coverage · spacing · elev · biome-div")
    print("  TensorBoard:    ./logs/ppo_headwater/")
    print()

    train_headwater_agent(
        total_timesteps=args.timesteps,
        save_path=args.output,
        n_envs=args.envs,
    )

    print("\n✅ Training complete!")
    print(f"   Model saved → {args.output}")
    print("   Activate: set rl_headwater_model_path in world_generator params")
    print("   Or run:   python -m src.world_generator --seed 42")
