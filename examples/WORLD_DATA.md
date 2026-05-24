# Example world data

Large `world_data.json` files are **not** stored in git (512×512 ≈ 2–5 MB).

## Generate an example

```bash
python export_for_godot.py --seed 42
# → output/world_data.json

# Copy to Godot:
python export_for_godot.py --seed 42 --godot-dir "../../Godot/WorldViewer/data"
```

## Minimal Python snippet

```python
from src.world_generator import generate_world, load_default_params
from src.exporters import export_to_godot_json

world = generate_world(seed=42, params=load_default_params())
export_to_godot_json(world, "output/world_data.json")
```

Use `examples/default_params.json` as a starting point for custom `params`.
