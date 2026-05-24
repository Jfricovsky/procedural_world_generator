"""
Enhanced Interactive Streamlit Demo for Procedural 2D World Generator
Run with: python -m streamlit run demos/interactive_demo.py

Features for normal users + comprehensive portfolio showcase:
- "Surprise Me" random worlds (in sidebar)
- "How it Works" explanations
- Statistics dashboard (pie charts, insights)
- 3D terrain preview (Plotly)
- Dynamic help text
- Better onboarding
"""

import streamlit as st
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import json
import pandas as pd
from src.world_generator import generate_world, load_default_params
from src.visualizer import visualize_world
from src.exporters import export_to_godot_json
import matplotlib.pyplot as plt
import plotly.graph_objects as go
from plotly.subplots import make_subplots

import importlib
import src.world_generator as wg
import src.biome_generator as bg

st.set_page_config(
    page_title="Procedural World Generator",
    page_icon="🌍",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ====================== HEADER ======================
st.title("🌍 Procedural 2D World Generator")
st.markdown("""
**Basic Framework v1.0** — Clean, modular, engine-agnostic procedural terrain generator.

*Designed as a reusable foundation. Game-specific features will be added privately later.*
""")

# ====================== ONBOARDING (when no world) ======================
if "world" not in st.session_state:
    with st.expander("👋 New here? What is this and how does it work? (Click to expand)", expanded=True):
        st.markdown("""
        ### What does this tool do?
        It generates **complete, playable 2D game worlds** from scratch using mathematical noise (like Perlin noise used in Minecraft, Valheim, etc.).

        **Key features it creates automatically:**
        - **Biomes** (ocean, forest, desert, mountains, snow) based on height + moisture
        - **Rivers** that realistically carve through the terrain
        - **Caves** with connected chambers
        - **Points of Interest** (generic landmarks) placed intelligently

        ### Why is this useful?
        - Game designers can rapidly prototype realms without manual level design
        - Private server owners get unique starting worlds
        - AI engineers can see a full PCG pipeline (noise → features → optimization → export)
        - Everything exports directly to **Godot 4**, Unity, or custom engines

        Click **"Surprise Me"** or adjust the sliders and hit **Generate World** to start exploring!
        """)

# ====================== SIDEBAR ======================
with st.sidebar:
    st.header("🎛️ Generation Controls")
    
    # Surprise Me button — NOW IN SIDEBAR and properly updates controls
    if st.button("🎲 Surprise Me! (Random Interesting World)", use_container_width=True, type="secondary"):
        import random
        st.session_state["seed"] = random.randint(1, 999999)
        st.session_state["width"] = random.choice([384, 512, 640])
        st.session_state["height"] = st.session_state["width"]
        st.session_state["num_rivers"] = random.randint(4, 12)
        st.session_state["num_pois"] = random.randint(10, 30)
        st.session_state["cave_density"] = round(random.uniform(0.20, 0.50), 2)
        st.session_state["min_poi_dist"] = round(random.uniform(18.0, 38.0), 1)
        st.session_state["moisture_bias"] = round(random.uniform(-0.12, 0.18), 2)
        st.rerun()
    
    st.divider()
    
    # --- INITIALIZE DEFAULTS (must be done BEFORE creating keyed widgets) ---
    if "seed" not in st.session_state:
        st.session_state["seed"] = 42
    if "width" not in st.session_state:
        st.session_state["width"] = 512
    if "height" not in st.session_state:
        st.session_state["height"] = 512
    if "num_rivers" not in st.session_state:
        st.session_state["num_rivers"] = 12
    if "cave_density" not in st.session_state:
        st.session_state["cave_density"] = 0.335
    if "num_pois" not in st.session_state:
        st.session_state["num_pois"] = 22
    if "min_poi_dist" not in st.session_state:
        st.session_state["min_poi_dist"] = 27.0
    if "moisture_bias" not in st.session_state:
        st.session_state["moisture_bias"] = 0.28
    
    # --- MANUAL CONTROLS (key= only — no value= to avoid double-initialization) ---
    seed = st.number_input("Master Seed", min_value=0, max_value=999999, 
                           step=1, key="seed",
                           help="Change this number to get completely different worlds. Same seed = same world every time.")
    
    col1, col2 = st.columns(2)
    with col1:
        width = st.slider("Width (tiles)", 128, 1024, step=32, key="width",
                          help="Larger = more detailed but slower to generate")
    with col2:
        height = st.slider("Height (tiles)", 128, 1024, step=32, key="height")
    
    st.subheader("🌫️ Noise Layers (Terrain Shape)")
    with st.expander("What do these do?"):
        st.caption("Height controls mountains vs valleys. Moisture controls forests vs deserts. Lower scale = bigger features.")
    
    height_scale = st.slider("Height Feature Size", 0.01, 0.15, 0.048, 0.005, format="%.3f",
                             key="height_scale",
                             help="Smaller = larger mountains and valleys")
    moisture_scale = st.slider("Moisture Feature Size", 0.01, 0.15, 0.071, 0.005, format="%.3f",
                               key="moisture_scale",
                               help="Controls how spread out forests and deserts are")
    
    moisture_bias = st.slider(
        "Overall wetness (rainfall bias)", -0.45, 0.45, 0.28, 0.01, format="%.2f",
        key="moisture_bias",
        help="Shifts the whole moisture field: positive = more forest / less desert, negative = drier.",
    )
    
    st.subheader("🌊 Features")
    num_rivers = st.slider("Number of Rivers", 
                           min_value=0, max_value=20, 
                           step=1, key="num_rivers",
                           help="More rivers = more water features and natural barriers")
    cave_density = st.slider("Cave Density", 
                             min_value=0.10, max_value=0.55, 
                             step=0.01, key="cave_density",
                             help="Higher = more underground areas")
    num_pois = st.slider("Points of Interest", 
                         min_value=5, max_value=60, 
                         step=1, key="num_pois",
                         help="Villages, ruins, dungeons, etc.")
    
    st.subheader("📏 Spacing Rules")
    min_poi_dist = st.slider("Min Distance Between POIs", 
                             min_value=15.0, max_value=45.0, 
                             step=0.5, key="min_poi_dist",
                             help="Makes sure landmarks aren't too close together")
    
    st.divider()
    
    if st.button("🔄 Reset to Defaults", use_container_width=True):
        for key in ["seed", "width", "height", "num_rivers", "cave_density", "num_pois", "min_poi_dist", 
                    "height_scale", "moisture_scale", "world"]:
            if key in st.session_state:
                del st.session_state[key]
        st.rerun()

# ====================== GENERATE BUTTON ======================
col_gen1, col_gen2 = st.columns([3, 1])
with col_gen1:
    generate_clicked = st.button("🚀 Generate World", type="primary", use_container_width=True)
with col_gen2:
    if st.button("📖 How it Works", use_container_width=True):
        st.session_state["show_how"] = True

# Show How it Works content if button was clicked
if st.session_state.get("show_how"):
    with st.expander("📖 How the Procedural World Generator Works", expanded=True):
        st.markdown("""
        **Core Pipeline:**
        1. **Noise Generation** — Multiple layers of Fractional Brownian Motion (FBM) create height, moisture, and cave maps.
        2. **Biome Assignment** — Height + moisture values are mapped to biomes using threshold rules (ocean, beach, plains, forest, desert, mountains, snow).
        3. **Feature Placement** — Rivers are carved downhill from high points; caves are refined with cellular automata; POIs are placed intelligently near resources/landmarks with minimum spacing.
        4. **Export** — Clean JSON + PNG outputs that work with Godot, Unity, custom engines, or Blender.

        **Reproducibility:** Every world is 100% determined by the seed + parameters. Change the seed for completely new continents.

        **Framework Philosophy:** This is a clean, generic foundation. Game-specific tuning (exact resource densities, custom biome rules, advanced agents) lives in your private repo.
        """)
        if st.button("Close How it Works"):
            del st.session_state["show_how"]
            st.rerun()

if generate_clicked:    
    importlib.reload(wg)
    importlib.reload(bg)
    try:
        st.cache_data.clear()
    except:
        pass

    params = wg.load_default_params()
    world = wg.generate_world(seed=seed, params=params)
        
    with st.spinner("🗺️ Generating beautiful world... (1-3 seconds)"):
        # FIXED: Always use the CURRENT values from the sliders (no session_state override)
        params = load_default_params()
        params.update({
            "width": width,
            "height": height,
            "height_noise": {**params["height_noise"], "scale": height_scale},
            "moisture_noise": {**params["moisture_noise"], "scale": moisture_scale},
            "moisture_bias": moisture_bias,
            "num_rivers": num_rivers,
            "cave_params": {**params["cave_params"], "density": cave_density},
            "num_pois": num_pois,
            "min_poi_distance": min_poi_dist,
        })
        # ── DEBUG: remove once bug is confirmed ──
        st.write("**DEBUG — params reaching generate_world:**")
        st.json({
            "moisture_bias": params.get("moisture_bias"),
            "moisture_gamma": params.get("moisture_gamma"),
            "width": params.get("width"),
            "height": params.get("height"),
            "num_rivers": params.get("num_rivers"),
            "biome_rules_count": len(params.get("biome_rules", [])),
            "moisture_noise_scale": params.get("moisture_noise", {}).get("scale"),
        })
        # ── END DEBUG ──

        world = generate_world(seed=seed, params=params)
        st.session_state["world"] = world
        st.session_state["last_params"] = {
            "seed": seed, "width": width, "height": height,
            "height_scale": height_scale, "moisture_scale": moisture_scale,
            "moisture_bias": moisture_bias
        }
        st.success(f"✅ World generated! Seed **{seed}** • {width}×{height} tiles • {len(world.get('rivers', []))} rivers • {len(world.get('pois', []))} POIs")

# ====================== MAIN DISPLAY ======================
if "world" in st.session_state:
    world = st.session_state["world"]
    
    # === METRICS + INSIGHTS ===
    st.subheader("📊 World at a Glance")
    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Biomes", world["metadata"]["num_biomes"], help="Different terrain types")
    m2.metric("Rivers", world["metadata"]["num_rivers"], help="Natural waterways")
    m3.metric("Caves", "Yes" if np.any(world.get("cave_map", [])) else "No", help="Underground systems")
    m4.metric("POIs", world["metadata"]["num_pois"], help="Generic landmarks")
    m5.metric("Gen Time", "< 3s", help="On modern laptop (512×512)")
    
    # === TABS ===
    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "🗺️ Composite Map", 
        "📈 Stats & Insights", 
        "🗻 3D Terrain", 
        "📤 Export & Download", 
        "🔌 Engine Integration"
    ])
    
    # --- TAB 1: Composite Map ---
    with tab1:
        fig = visualize_world(world, figsize=(14, 10))
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)
        st.caption("🖱️ Hover over the legend for details. Rivers carve valleys. POIs are placed near resources for natural gameplay loops.")
    
    # --- TAB 2: Stats & Insights (NEW - for normal users) ---
    with tab2:
        st.markdown("### 📈 What makes this world unique?")
        
        # Biome distribution pie chart
        tilemap = np.array(world["tilemap"])
        biome_counts = pd.Series(tilemap.flatten()).value_counts().sort_index()
        biome_names = ["Ocean", "Beach", "Plains", "Forest", "Desert", "Mountains", "Snow"]
        biome_colors = ["#1a5276", "#f4d03f", "#7dcea0", "#196f3d", "#f5b041", "#5d6d7e", "#eaf2f8"]
        
        fig_pie = go.Figure(data=[go.Pie(
            labels=[biome_names[i] for i in biome_counts.index],
            values=biome_counts.values,
            hole=0.4,
            marker=dict(colors=[biome_colors[i] for i in biome_counts.index])
        )])
        fig_pie.update_layout(title="Biome Distribution", height=380, showlegend=True)
        st.plotly_chart(fig_pie, use_container_width=True)
        
        # Simple insights (framework version)
        st.markdown("#### 💡 Quick Insights")
        insights = []
        if world["metadata"]["num_rivers"] > 8:
            insights.append("🌊 **High river count** → Creates natural chokepoints and travel routes.")
        if world["metadata"]["num_pois"] > 20:
            insights.append("📍 **Many POIs** → Good landmark density for exploration.")
        if np.any(world["cave_map"]):
            insights.append("🕳️ **Caves present** → Adds verticality and underground gameplay potential.")
        
        for insight in insights:
            st.markdown(insight)
    
    # --- TAB 3: 3D Terrain Preview (Improved) ---
    with tab3:
        st.markdown("### 🗻 3D Terrain Preview")
        st.caption("Rotate, zoom, and pan. Clean view for understanding elevation and planning.")
        
        height_map = np.array(world["height_map"])
        
        # Strong downsampling + smoothing to remove spikes
        from scipy.ndimage import gaussian_filter
        if height_map.shape[0] > 180:
            step = height_map.shape[0] // 160
            height_map = height_map[::step, ::step]
        height_map = gaussian_filter(height_map, sigma=2.2)
        
        fig_3d = go.Figure(data=[go.Surface(
            z=height_map,
            colorscale="Earth",
            showscale=False,
            contours_z=dict(show=True, usecolormap=True, project_z=True)
        )])
        fig_3d.update_layout(
            height=520,
            scene=dict(
                aspectmode="cube",
                camera=dict(eye=dict(x=1.3, y=1.3, z=0.95))
            ),
            margin=dict(l=0, r=0, b=0, t=30)
        )
        st.plotly_chart(fig_3d, use_container_width=True)
        
        st.caption("This view clearly shows how rivers follow valleys and mountains create natural barriers.")
    
    # --- TAB 4: Export ---
    with tab4:
        st.subheader("📥 Download Everything You Need")
        
        col_a, col_b, col_c = st.columns(3)
        
        with col_a:
            if st.button("📄 world_data.json\n(Godot / Unity / Custom)", use_container_width=True, type="primary"):
                json_str = json.dumps(world, indent=2)
                st.download_button(
                    "⬇️ world_data.json",
                    json_str,
                    file_name="world_data.json",
                    mime="application/json",
                    use_container_width=True
                )
        
        with col_b:
            if st.button("🖼️ High-Res PNG Preview", use_container_width=True):
                from src.visualizer import save_preview
                import tempfile
                with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tmp:
                    save_preview(world, tmp.name, figsize=(18, 13))
                    with open(tmp.name, "rb") as f:
                        st.download_button(
                            "⬇️ preview.png",
                            f.read(),
                            file_name=f"world_preview_seed{world['metadata']['seed']}.png",
                            mime="image/png",
                            use_container_width=True
                        )
        
        with col_c:
            if st.button("📦 Full Package (ZIP)", use_container_width=True):
                st.info("In a real deployment this would create a ZIP with JSON + PNG + CSVs. For now, download the two files above.")
        
        st.caption("The same `world_data.json` works with **Godot**, **Unity**, custom engines, or even Blender. Ready for instant import.")
    
    # --- TAB 5: Engine Integration (Godot & Unity) ---
    with tab5:
        st.markdown("""
        ### 🚀 Godot Integration (2 minutes)
        
        **Step 1:** Download `world_data.json` from the Export tab.
        
        **Step 2:** Place it at `res://data/world_data.json`
        
        **Step 3:** Use this script on a `TileMap` node:
        """)
        
        st.code("""
extends TileMap

func _ready():
    var file = FileAccess.open("res://data/world_data.json", FileAccess.READ)
    var data = JSON.parse_string(file.get_as_text())
    
    clear()
    for y in range(data.height):
        for x in range(data.width):
            var biome = data.tilemap[y][x]
            set_cell(0, Vector2i(x, y), 0, Vector2i(biome, 0))
    
    # Spawn resources and POIs as separate scenes
    print("✅ World loaded successfully!")
        """, language="gdscript")
        
        st.markdown("""
        **Step 4:** Create simple scenes for `ResourceNode.tscn` and `POINode.tscn` and instance them at the positions in `data.resources` and `data.pois`.
        
        Full working example: `demos/godot_import_example.gd`

        ---
        
        ### 🎮 Unity Integration (also ~2 minutes)
        
        **Step 1:** Download `world_data.json`.
        
        **Step 2:** Create a C# script `WorldLoader.cs`:
        
        ```csharp
        using UnityEngine;
        using UnityEngine.Tilemaps;
        using System.IO;
        
        public class WorldLoader : MonoBehaviour {
            public Tilemap tilemap;
            public TextAsset worldJson;
            
            void Start() {
                var data = JsonUtility.FromJson<WorldData>(worldJson.text);
                // Load tilemap and spawn POIs here
                Debug.Log("World loaded: " + data.metadata.seed);
            }
        }
        
        [System.Serializable]
        public class WorldData {
            public int width, height;
            public int[][] tilemap;
            public object[] rivers;
            public object[] pois;
            public Metadata metadata;
        }
        ```
        
        The same JSON works for **Godot, Unity, custom engines, or even Blender**.
        """)

else:
    # Default state
    st.info("👈 Click **Surprise Me** in the left sidebar or adjust sliders and hit **Generate World** to begin exploring!")
    st.markdown("---")
    st.caption("💡 Tip: Seed 42 gives the reference world from the technical documentation. Different seeds create entirely new continents.")

# ====================== FOOTER ======================
st.markdown("---")
st.caption("Basic Framework v1.0 • Clean, modular, engine-agnostic procedural terrain generator • MIT License • May 2026")