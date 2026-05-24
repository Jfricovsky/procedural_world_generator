# Procedural 2D World Generator

Clean, modular Python framework for generating large 2D fantasy worlds with biomes, rivers, caves, resources, and Points of Interest.

Part of the AI Portfolio for a persistent sandbox MMO (Georgia Tech OMSCS).

## Quick Start

```bash
git clone https://github.com/yourusername/procedural-world-generator.git
cd procedural-world-generator

python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### Generate a World

```python
from src.world_generator import generate_world, load_default_params
from src.exporters import export_to_godot_json

params = load_default_params()
world = generate_world(seed=42, params=params)

export_to_godot_json(world, "output/world_data.json")
print("World generated!")
```

### Run the Interactive Demo

```bash
python -m streamlit run demos/interactive_demo.py
```

## Godot Integration

Export produces a clean JSON. See the included `demos/godot_import_example.gd` for a ready-to-use loader.

Full details, architecture, results, and future work (RL POI agent, diffusion refinement) are in the **Technical Write-Up**.

## Documentation

- **[Technical Write-Up (PDF)](TECHNICAL_WRITEUP.pdf)** — Full architecture, metrics, lessons, and portfolio narrative
- `TECHNICAL_WRITEUP.md` — Source version of the above

## License

MIT

---

**Project #3** in the AI Portfolio Strategy. Focused on clean, reusable PCG with room for future AI extensions (RL + Diffusion).