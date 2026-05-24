# Pre-trained RL models

| File | Used by |
|------|---------|
| `poi_placer_ppo.zip` | PPO POI placement (`use_rl_pois`) |
| `headwater_selector_ppo.zip` | River headwater selection (if present) |

If a file is missing, `generate_world()` falls back to greedy / heuristic logic automatically.

**Do not** commit duplicate checkpoints from training runs. Keep only the weights referenced in `load_default_params()`.

Retrain with project training scripts (e.g. `train_headwater_agent.py`) when experimenting.
