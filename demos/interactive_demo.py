"""
Interactive Streamlit Demo — Procedural 2D World Generator v3.3
Run with: python -m streamlit run demos/interactive_demo.py

Portfolio showcase features:
  - 7-tab layout: Map · Stats · 3D · Analysis · AI Pipeline · Export · Engine
  - Generation timing breakdown (per-step bar chart)
  - Before / after diffusion comparison
  - Resource density heatmap
  - Road network connectivity analysis
  - RL v3 live stats (SE-CNN, 6-ch obs, rollout scores)
  - Biome adjacency matrix
"""

from __future__ import annotations

import io
import json
import os
import shutil
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import streamlit as st
from src.exporters import export_to_godot_json
from src.visualizer import visualize_world
from src.world_generator import generate_world, load_default_params
from src.world_quality_scorer import build_scorer, score_world, DIMENSION_LABELS

# ── Godot export (optional — user-controlled) ─────────────────────────────────
_LOCAL_OUTPUT = Path("output/world_data.json")


def _pick_folder_dialog() -> str | None:
    """Desktop folder picker (Windows/macOS/Linux). Returns None if cancelled."""
    try:
        import tkinter as tk
        from tkinter import filedialog

        root = tk.Tk()
        root.withdraw()
        root.attributes("-topmost", True)
        chosen = filedialog.askdirectory(title="Select Godot WorldViewer data folder")
        root.destroy()
        return chosen if chosen else None
    except Exception as exc:
        print(f"[Godot Export] Folder picker unavailable: {exc}")
        return None


def export_world_to_godot(world: dict, dest_dir: Path) -> tuple[bool, str]:
    """
    Write world_data.json to dest_dir (typically .../WorldViewer/data).

    Returns:
        (success, message) for UI display; also prints to console.
    """
    try:
        dest_dir = Path(dest_dir).expanduser().resolve()
        dest_dir.mkdir(parents=True, exist_ok=True)
        _LOCAL_OUTPUT.parent.mkdir(parents=True, exist_ok=True)
        export_to_godot_json(world, str(_LOCAL_OUTPUT))
        dest = dest_dir / "world_data.json"
        shutil.copy2(_LOCAL_OUTPUT, dest)
        size_kb = dest.stat().st_size // 1024
        msg = f"Exported to Godot: {dest} ({size_kb} KB)"
        print(f"[Godot Export] {msg}")
        return True, f"✅ {msg} — press F5 in Godot to reload"
    except Exception as exc:
        msg = f"Godot export failed: {exc}"
        print(f"[Godot Export] ERROR: {msg}")
        return False, f"⚠️ {msg}"

# Build the GBT quality scorer once at startup (cached per process)
@st.cache_resource
def _get_scorer():
    return build_scorer()

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Procedural World Generator v3.1",
    page_icon="🌍",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Header ────────────────────────────────────────────────────────────────────
st.title("🌍 Procedural 2D World Generator")
st.markdown(
    "**AI/ML Portfolio v3.2** — Five AI components: "
    "U-Net terrain refinement · RL climate curation (+ river potential) · "
    "RL river headwater selection · PPO v3 SE-CNN POI placement · MST+A\\* road network"
)

# ── Onboarding ────────────────────────────────────────────────────────────────
if "world" not in st.session_state:
    with st.expander("👋 New here? What is this? (click to expand)", expanded=True):
        st.markdown("""
        ### What does this tool do?
        Generates **complete, playable 2D game worlds** from scratch in ~3s using:

        | Component | Tech |
        |-----------|------|
        | Terrain elevation | Fractional Brownian Motion (FBM noise) |
        | Terrain detail | Lightweight **U-Net** diffusion refinement |
        | Climate optimisation | **RL World Curator** (grid search on 25-point climate space) |
        | Biome assignment | Score-based 8-biome system |
        | Point-of-Interest placement | **PPO v3** with Squeeze-and-Excitation CNN, 6-channel observations |
        | River / lake carving | Watershed hydrology + priority-flood pit filling |
        | Road network | **Prim's MST** + terrain-aware **A\\* pathfinding** |

        Click **Surprise Me** or adjust the sliders and hit **Generate World** to start!
        """)

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.header("🎛️ Generation Controls")

    if st.button("🎲 Surprise Me!", use_container_width=True, type="secondary"):
        import random
        st.session_state.update({
            "seed":                random.randint(1, 999999),
            "width":               random.choice([384, 512, 640]),
            "num_rivers":          random.randint(4, 14),
            "cave_density":        round(random.uniform(0.20, 0.50), 2),
            "min_poi_dist":        round(random.uniform(18.0, 38.0), 1),
            "moisture_bias":       round(random.uniform(-0.10, 0.12), 2),
            "temperature_bias":    round(random.uniform(-0.08, 0.08), 2),
            "moisture_scale":      round(random.uniform(0.018, 0.032), 3),
            "temperature_scale":   round(random.uniform(0.016, 0.028), 3),
            "biome_input_sigma":   round(random.uniform(0.8, 1.5), 2),
            "biome_region_sigma":  round(random.uniform(1.0, 2.0), 2),
            "biome_min_frac":      round(random.uniform(0.02, 0.04), 3),
        })
        st.session_state["height"] = st.session_state["width"]
        st.rerun()

    st.divider()

    # Seed defaults into session state before any widgets render
    _defaults = {
        "seed": 42, "width": 512, "height": 512,
        "num_rivers": 12, "cave_density": 0.335, "num_pois": 22,
        "min_poi_dist": 27.0,
        "moisture_bias": 0.05, "temperature_bias": 0.0,
        "moisture_scale": 0.024, "temperature_scale": 0.020,
        "biome_input_sigma": 1.2, "biome_region_sigma": 1.5,
        "biome_min_patch": 20, "biome_min_frac": 0.030,
        "use_rl_curator": True, "use_rl_pois": True, "generate_roads": True,
    }
    for k, v in _defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v

    # ── 1. Basic settings ─────────────────────────────────────────────────────
    seed = st.number_input("Master Seed", 0, 999999, step=1, key="seed")
    col1, col2 = st.columns(2)
    with col1:
        width  = st.slider("Width",  128, 1024, step=32, key="width")
    with col2:
        height = st.slider("Height", 128, 1024, step=32, key="height")

    # ── 2. AI Components — placed first so curator toggle gates climate sliders
    st.subheader("🤖 AI Components")
    use_rl_curator = st.checkbox(
        "★ RL World Curator v2",
        key="use_rl_curator",
        help="5×5 grid search over 25 climate configurations; picks the layout "
             "that maximises biome diversity + river potential. "
             "When ON it auto-tunes Wetness/Temperature Bias — no manual sliders needed.",
    )
    use_rl_pois = st.checkbox(
        "★ RL POI Placement v3",
        key="use_rl_pois",
        help="PPO agent with Squeeze-and-Excitation CNN, 6-channel spatial "
             "observations, multi-rollout inference.",
    )
    generate_roads = st.checkbox(
        "★ Road Network (MST + A*)",
        key="generate_roads",
        help="Prim's Minimum Spanning Tree connects POIs; each edge is routed "
             "with terrain-aware A* pathfinding.",
    )

    # ── 3. Terrain noise ──────────────────────────────────────────────────────
    st.subheader("🌫️ Terrain")
    height_scale = st.slider(
        "Height Scale", 0.01, 0.15, 0.048, 0.005, format="%.3f", key="height_scale",
    )

    with st.expander("🌡️ Climate Scales", expanded=False):
        st.caption(
            "Controls how large climate zones are. "
            "Low (0.02) → continent-scale biome bands. "
            "High (0.07) → rapid switching / camo look."
        )
        temperature_scale = st.slider(
            "Temperature Scale", 0.005, 0.08, 0.020, 0.002,
            format="%.3f", key="temperature_scale",
        )
        moisture_scale = st.slider(
            "Moisture Scale", 0.005, 0.08, 0.024, 0.002,
            format="%.3f", key="moisture_scale",
        )

    # Manual climate bias — only shown when the curator is OFF
    if use_rl_curator:
        # Curator auto-tunes these; read from session state for params dict
        moisture_bias    = st.session_state.get("moisture_bias",    0.05)
        temperature_bias = st.session_state.get("temperature_bias", 0.00)
        st.info(
            "🤖 **Curator active** — climate bias auto-tuned.\n\n"
            "Disable *RL World Curator* above to set Wetness / Temperature manually.",
            icon="ℹ️",
        )
    else:
        st.caption("Curator OFF — tune climate manually:")
        moisture_bias    = st.slider(
            "Wetness Bias", -0.30, 0.30, 0.05, 0.01,
            format="%.2f", key="moisture_bias",
            help="Positive = wetter map. Negative = drier (helps Desert spawn).",
        )
        temperature_bias = st.slider(
            "Temperature Bias", -0.25, 0.25, 0.00, 0.01,
            format="%.2f", key="temperature_bias",
            help="Positive = warmer. Negative = colder (helps Snow/Tundra).",
        )

    # ── 4. Features ───────────────────────────────────────────────────────────
    st.subheader("🌊 Features")
    num_rivers   = st.slider("Rivers",       0,  20, step=1,   key="num_rivers")
    cave_density = st.slider("Cave Density", 0.10, 0.55, step=0.01, key="cave_density")

    # ── 5. Biome system ───────────────────────────────────────────────────────
    with st.expander("🌿 Biome System", expanded=False):
        st.caption(
            "Five-stage smoothing pipeline: input blur → score blur → "
            "minimum coverage → GBI coherence → patch merger."
        )
        biome_input_sigma = st.slider(
            "Climate Input Blur (σ)", 0.0, 2.5, 1.2, 0.1,
            key="biome_input_sigma",
            help="Gaussian blur on temperature + moisture before scoring. "
                 "Keep < 2.0 to preserve biome diversity.",
        )
        biome_region_sigma = st.slider(
            "GBI Coherence (σ)", 0.0, 3.0, 1.5, 0.25,
            key="biome_region_sigma",
            help="GBI pass that creates organic biome borders. "
                 "Keep < 2.5 — higher values cause dominant biomes to absorb rarer ones.",
        )
        biome_min_frac = st.slider(
            "Min Biome Coverage (%)", 0.0, 6.0, 3.0, 0.5,
            key="biome_min_frac",
            help="Each biome is guaranteed at least this % of the map. "
                 "3 % = ~7,864 tiles on a 512×512 map.",
        )
        biome_min_patch = st.slider(
            "Min Patch Size (tiles)", 0, 80, 20, 4,
            key="biome_min_patch",
            help="Disconnected regions smaller than this are merged into neighbours.",
        )

    # ── 6. POI settings ───────────────────────────────────────────────────────
    if use_rl_pois:
        num_pois = 18
        st.caption("★ RL POI v3 — SE-CNN · 6-ch obs · multi-rollout")
    else:
        num_pois = st.slider("POIs (greedy)", 5, 60, step=1, key="num_pois")

    min_poi_dist = st.slider("Min POI Spacing", 15.0, 45.0, step=0.5, key="min_poi_dist")

    # ── 7. Optional Godot export ────────────────────────────────────────────────
    st.subheader("🎮 Godot Export")
    if "export_godot_enabled" not in st.session_state:
        st.session_state["export_godot_enabled"] = False
    if "godot_export_dir" not in st.session_state:
        st.session_state["godot_export_dir"] = ""

    export_godot_enabled = st.checkbox(
        "Export to Godot WorldViewer",
        key="export_godot_enabled",
        help="When enabled, writes world_data.json to the folder below after Generate World.",
    )
    if export_godot_enabled:
        gcol1, gcol2 = st.columns([4, 1])
        with gcol1:
            st.text_input(
                "Godot data folder",
                key="godot_export_dir",
                placeholder="e.g. E:/MyGame/WorldViewer/data",
                help="Folder where world_data.json will be saved (Godot loads res://data/world_data.json).",
            )
        with gcol2:
            st.write("")
            st.write("")
            if st.button("Browse…", use_container_width=True, key="godot_browse"):
                picked = _pick_folder_dialog()
                if picked:
                    st.session_state["godot_export_dir"] = picked
                    st.rerun()
        if not st.session_state.get("godot_export_dir", "").strip():
            st.caption("Choose a folder — typically your WorldViewer `data` directory.")

    st.divider()
    if st.button("🔄 Reset Defaults", use_container_width=True):
        for k in list(st.session_state.keys()):
            del st.session_state[k]
        st.rerun()

# ── Generate button ───────────────────────────────────────────────────────────
col_gen1, col_gen2 = st.columns([3, 1])
with col_gen1:
    generate_clicked = st.button("🚀 Generate World", type="primary", use_container_width=True)
with col_gen2:
    show_how = st.button("📖 How it Works", use_container_width=True)

if show_how:
    with st.expander("📖 Pipeline Overview", expanded=True):
        st.markdown("""
        **7-step pipeline — all deterministic from seed + params:**

        1. **FBM Noise** — three independent noise fields (elevation, temperature, moisture)
        2. **U-Net Diffusion** — lightweight 3-block U-Net adds high-frequency terrain detail
        3. **RL World Curator** — 5×5 grid search over climate biases; picks highest-scoring layout
        4. **Biome Assignment** — 8-biome score system (meadow, forest, hills, swamp, tundra, desert, mountains, snow)
        5. **Watershed Rivers** — D8 flow, priority-flood pit filling, accumulation-based channels, lakes at confluences
        6. **RL POI v3** — PPO with SE-CNN (channel attention), 6-channel spatial observations, multi-rollout inference
        7. **Road Network** — Prim's MST to find minimal POI connections; each edge routed with terrain-aware A\\*
        """)

if generate_clicked:
    params = load_default_params()
    elev_key = "elevation_noise" if "elevation_noise" in params else "height_noise"
    params.update({
        "width":  width,
        "height": height,
        elev_key: {**params.get(elev_key, params.get("height_noise", {})), "scale": height_scale},
        "moisture_noise":    {**params["moisture_noise"],    "scale": moisture_scale},
        "temperature_noise": {**params["temperature_noise"], "scale": temperature_scale},
        "moisture_bias":     moisture_bias,
        "temperature_bias":  temperature_bias,
        "num_rivers":        num_rivers,
        "num_pois":          num_pois,
        "use_rl_pois":       use_rl_pois,
        "use_rl_curator":    use_rl_curator,
        "generate_roads":    generate_roads,
        "diffusion_strength": 0.65,
        "cave_params": {**params["cave_params"], "density": cave_density},
        "min_poi_distance":  min_poi_dist,
        # Biome smoothing
        "biome_input_sigma":  biome_input_sigma,
        "biome_region_sigma": biome_region_sigma,
        "biome_min_patch":    biome_min_patch,
        "biome_min_frac":     biome_min_frac / 100.0,  # slider is %, code wants fraction
    })

    with st.spinner("🗺️ Generating world …"):
        world = generate_world(seed=int(seed), params=params)
    st.session_state["world"] = world

    md = world.get("metadata", {})
    st.success(
        f"✅ Seed **{seed}** · {width}×{height} · "
        f"**{md.get('num_rivers', '?')}/{md.get('num_rivers_requested', num_rivers)}** rivers · "
        f"**{md.get('num_pois', '?')}/{md.get('num_pois_requested', num_pois)}** POIs · "
        f"**{md.get('road_segments', 0)}** road segments · "
        f"{md.get('generation_time_s', 0):.1f}s"
    )

    # ── Optional Godot export ─────────────────────────────────────────────────
    if st.session_state.get("export_godot_enabled", False):
        gdir = st.session_state.get("godot_export_dir", "").strip()
        if not gdir:
            st.session_state["godot_export_status"] = "⚠️ Godot export enabled but no folder set."
            st.warning(st.session_state["godot_export_status"])
        else:
            ok, godot_status = export_world_to_godot(world, Path(gdir))
            st.session_state["godot_export_status"] = godot_status
            if ok:
                st.info(godot_status, icon="🎮")
            else:
                st.warning(godot_status)
    else:
        st.session_state.pop("godot_export_status", None)

# ── Main display ──────────────────────────────────────────────────────────────
if "world" in st.session_state:
    world = st.session_state["world"]
    md    = world.get("metadata", {})

    # ── Top metrics strip ─────────────────────────────────────────────────────
    st.subheader("📊 World at a Glance")
    cols = st.columns(7)
    metrics = [
        ("Biomes",     md.get("num_biomes", 8),                          "distinct environments"),
        ("Rivers",     md.get("num_rivers", len(world.get("rivers",[]))),"waterways"),
        ("Lake tiles", f"{md.get('lake_tiles', 0):,}",                   "still water"),
        ("POIs",       f"{md.get('num_pois',0)}/{md.get('num_pois_requested',0)}", "landmarks"),
        ("Roads",      md.get("road_segments", 0),                       "MST+A* segments"),
        ("Caves",      "Yes" if np.any(world.get("cave_map", [])) else "No", "underground"),
        ("Gen time",   f"{md.get('generation_time_s', 0):.1f}s",         "total"),
    ]
    for col, (label, val, help_txt) in zip(cols, metrics):
        col.metric(label, val, help=help_txt)

    # Sub-caption: AI method summary
    poi_dbg = md.get("poi_placement", {})
    curator = md.get("curator", {})
    ai_parts = []
    if curator.get("enabled"):
        ai_parts.append(
            f"Curator Δm={curator.get('moisture_delta',0):+.3f} "
            f"Δt={curator.get('temperature_delta',0):+.3f} "
            f"(score {curator.get('layout_score',0):.2f})"
        )
    ai_parts.append(
        f"POI engine: **{poi_dbg.get('method', md.get('poi_method','?'))}** — "
        f"RL placed {poi_dbg.get('rl_placed',0)} "
        f"({poi_dbg.get('rollouts',0)} rollouts)"
    )
    st.caption("  ·  ".join(ai_parts))

    # ── Tabs ──────────────────────────────────────────────────────────────────
    tab_map, tab_stats, tab_3d, tab_analysis, tab_ai, tab_export, tab_engine = st.tabs([
        "🗺️ World Map",
        "📈 Stats",
        "🗻 3D Terrain",
        "🔬 Deep Analysis",
        "🤖 AI Pipeline",
        "📤 Export",
        "🔌 Engine",
    ])

    # ── TAB 1: Composite Map ──────────────────────────────────────────────────
    with tab_map:
        fig = visualize_world(world, figsize=(16, 12))
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)
        st.caption(
            "Rivers (blue) carved via watershed hydrology · "
            "Lakes (dark blue) at natural confluences · "
            "Roads (terracotta) via Prim's MST + terrain A\\* · "
            "POIs placed by RL v3 PPO agent"
        )

    # ── TAB 2: Stats ──────────────────────────────────────────────────────────
    with tab_stats:

        # ── World Quality Score (GBT classifier) ──────────────────────────────
        st.markdown("#### 🎯 AI World Quality Assessment")
        st.caption(
            "GradientBoostingClassifier (sklearn) · 10 domain-engineered features · "
            "trained on 400 synthetically-labelled worlds"
        )
        try:
            _scorer  = _get_scorer()
            _quality = score_world(world, _scorer)

            qc1, qc2, qc3 = st.columns([1, 1, 3])
            qc1.metric(
                "Quality Tier",
                _quality["tier"],
                help="Poor / Fair / Good / Excellent",
            )
            qc2.metric(
                "Composite Score",
                f"{_quality['score_pct']} / 100",
            )
            with qc3:
                # Probability bar for each tier
                proba = _quality["proba"]
                tier_names = ["Poor", "Fair", "Good", "Excellent"]
                tier_cols  = ["#e74c3c", "#e67e22", "#2ecc71", "#27ae60"]
                fig_prob = go.Figure()
                for i, (t, p, c) in enumerate(zip(tier_names, proba, tier_cols)):
                    fig_prob.add_bar(
                        x=[p], y=["Confidence"], orientation="h",
                        marker_color=c, name=t, showlegend=(i == 0),
                        text=[f"{p:.0%}"] if p > 0.05 else [""],
                        textposition="inside",
                    )
                fig_prob.update_layout(
                    barmode="stack", height=60,
                    margin=dict(l=0, r=0, t=0, b=0),
                    xaxis=dict(range=[0, 1], visible=False),
                    yaxis=dict(visible=False),
                    showlegend=False,
                    paper_bgcolor="rgba(0,0,0,0)",
                    plot_bgcolor="rgba(0,0,0,0)",
                )
                st.plotly_chart(fig_prob, use_container_width=True)

            # Radar chart of 10 quality features
            feat_vals = _quality["features"] + [_quality["features"][0]]  # close loop
            theta     = DIMENSION_LABELS + [DIMENSION_LABELS[0]]
            fig_radar = go.Figure(go.Scatterpolar(
                r=feat_vals, theta=theta,
                fill="toself",
                fillcolor=f"rgba(39,174,96,0.20)",
                line=dict(color=_quality["tier_color"], width=2),
                marker=dict(size=5, color=_quality["tier_color"]),
            ))
            fig_radar.update_layout(
                polar=dict(
                    radialaxis=dict(visible=True, range=[0, 1], tickfont_size=8),
                    angularaxis=dict(tickfont_size=9),
                    bgcolor="rgba(0,0,0,0)",
                ),
                showlegend=False,
                height=360,
                margin=dict(l=40, r=40, t=20, b=20),
                paper_bgcolor="rgba(0,0,0,0)",
            )
            st.plotly_chart(fig_radar, use_container_width=True)
        except Exception as _e:
            st.warning(f"Quality scorer unavailable: {_e}")

        st.divider()
        col_left, col_right = st.columns(2)

        with col_left:
            st.markdown("#### Biome Distribution")
            tilemap = np.array(world["tilemap"])
            biome_counts = pd.Series(tilemap.flatten()).value_counts().sort_index()
            biome_names  = ["Meadow", "Forest", "Hills", "Swamp", "Tundra", "Desert", "Mountains", "Snow"]
            biome_colors = ["#90cc48","#1e7018","#c09850","#4a6428","#5878a2","#e8c038","#4c5864","#c8e0f4"]
            fig_pie = go.Figure(data=[go.Pie(
                labels=[biome_names[i] for i in biome_counts.index],
                values=biome_counts.values,
                hole=0.42,
                marker=dict(colors=[biome_colors[i] for i in biome_counts.index]),
            )])
            fig_pie.update_layout(title="Biome Distribution", height=340, showlegend=True,
                                  margin=dict(l=0, r=0, t=40, b=0))
            st.plotly_chart(fig_pie, use_container_width=True)

        with col_right:
            st.markdown("#### Generation Timing Breakdown")
            step_times = md.get("step_times_s", {})
            if step_times:
                labels = {
                    "noise": "FBM Noise", "diffusion": "U-Net Diffusion",
                    "curator": "RL Curator", "biomes": "Biome Assignment",
                    "rivers": "Rivers & Lakes", "poi": "RL POI v3", "roads": "Road Network",
                }
                df_t = pd.DataFrame([
                    {"Step": labels.get(k, k), "Time (s)": v}
                    for k, v in step_times.items()
                ])
                fig_bar = px.bar(
                    df_t, x="Time (s)", y="Step", orientation="h",
                    color="Time (s)", color_continuous_scale="Blues",
                    title="Time per Pipeline Step",
                )
                fig_bar.update_layout(height=340, showlegend=False,
                                      margin=dict(l=0, r=0, t=40, b=0),
                                      coloraxis_showscale=False)
                st.plotly_chart(fig_bar, use_container_width=True)
            else:
                st.info("Regenerate world to see per-step timing breakdown.")

        # Quick insights
        st.markdown("#### 💡 Insights")
        insights = []
        if md.get("num_rivers", 0) >= 8:
            insights.append("🌊 **High river count** → natural chokepoints and travel routes.")
        if md.get("num_pois", 0) >= 18:
            insights.append("📍 **Dense POIs** → good exploration density for open-world gameplay.")
        if md.get("road_segments", 0) > 0:
            insights.append(f"🛣️ **{md['road_segments']} road segments** — MST ensures minimal total travel distance.")
        if curator.get("enabled"):
            score = curator.get("layout_score", 0)
            insights.append(f"🧠 **Curator active** — layout score **{score:.2f}** (higher = better biome diversity).")
        if np.any(world.get("cave_map", [])):
            insights.append("🕳️ **Caves present** → underground gameplay potential.")
        for ins in insights:
            st.markdown(ins)

    # ── TAB 3: 3D Terrain ─────────────────────────────────────────────────────
    with tab_3d:
        st.markdown("### 🗻 3D Terrain Preview")
        if "height_map" not in world:
            st.warning("No elevation data — regenerate to enable 3D view.")
        else:
            from scipy.ndimage import gaussian_filter
            hm = np.array(world["height_map"], dtype=np.float32)
            if hm.shape[0] > 180:
                step = hm.shape[0] // 160
                hm = hm[::step, ::step]
            hm = gaussian_filter(hm, sigma=2.2)
            fig_3d = go.Figure(data=[go.Surface(
                z=hm, colorscale="Earth", showscale=False,
                contours_z=dict(show=True, usecolormap=True, project_z=True),
            )])
            fig_3d.update_layout(
                height=520,
                scene=dict(aspectmode="cube", camera=dict(eye=dict(x=1.3, y=1.3, z=0.95))),
                margin=dict(l=0, r=0, b=0, t=30),
            )
            st.plotly_chart(fig_3d, use_container_width=True)
            st.caption("Rivers follow valleys; mountains create natural barriers. Roads hug valley floors.")

    # ── TAB 4: Deep Analysis ──────────────────────────────────────────────────
    with tab_analysis:
        st.markdown("### 🔬 Deep World Analysis")

        analysis_tabs = st.tabs(["Resource Heatmap", "Biome Smoothing", "Biome Adjacency", "POI Scatter", "Road Graph"])

        with analysis_tabs[0]:
            st.markdown("#### Resource Density Heatmap")
            rd = world.get("resource_density")
            if rd is not None:
                rd_arr = np.array(rd, dtype=np.float32)
                step = max(1, rd_arr.shape[0] // 256)
                rd_small = rd_arr[::step, ::step]
                fig_heat = px.imshow(
                    rd_small,
                    color_continuous_scale="YlOrRd",
                    title="Resource Density (yellow=low, red=high)",
                    labels={"color": "Density"},
                )
                fig_heat.update_layout(height=400, margin=dict(l=0, r=0, t=40, b=0))
                st.plotly_chart(fig_heat, use_container_width=True)
                st.caption(
                    f"Mean: {rd_arr.mean():.3f} · Std: {rd_arr.std():.3f} · "
                    f"Max cell: {rd_arr.max():.3f}"
                )
            else:
                st.info("Resource data not found — regenerate the world.")

        with analysis_tabs[1]:
            st.markdown("#### Biome Smoothing — Three-Stage Pipeline")
            st.markdown("""
            | Stage | Parameter | Default | Safe Max | Effect |
            |-------|-----------|---------|----------|--------|
            | **1 — Input** | `biome_input_sigma` | 1.2 | ~2.0 | Blur temp+moisture before scoring → fewer scattered specks |
            | **2 — Score** | `biome_score_sigma` | 0.8 | ~1.5 | Blur per-biome scores → softer boundaries |
            | **3 — GBI** | `biome_region_sigma` | 1.5 | **2.5** | Gaussian-Blurred Indicator → absorbs isolated patches. **>2.5 kills diversity** |
            | **4 — Patch** | `biome_min_patch` | 20 cells | ~60 | Hard-remove micro-regions below threshold |
            """)
            st.caption(
                "⚠️ GBI sigma > 2.5 causes dominant biomes (Forest/Meadow) to absorb rarer ones — "
                "diversity collapses. Keep region sigma conservative. "
                "Sigmas auto-scale with map size."
            )

            # Show biome count per region (proxy for smoothness)
            tilemap_arr = np.array(world["tilemap"])
            from scipy.ndimage import label
            struct_8 = np.ones((3, 3), dtype=bool)
            bnames = ["Meadow","Forest","Hills","Swamp","Tundra","Desert","Mountains","Snow"]
            rows = []
            for b in range(8):
                mask = tilemap_arr == b
                if not mask.any():
                    continue
                labeled_b, n_comp = label(mask, structure=struct_8)
                total_cells = int(mask.sum())
                rows.append({
                    "Biome":          bnames[b],
                    "Tiles":          total_cells,
                    "Coverage %":     round(100 * total_cells / tilemap_arr.size, 1),
                    "Distinct Regions": n_comp,
                    "Avg Region Size": round(total_cells / max(n_comp, 1)),
                })
            if rows:
                df_smooth = pd.DataFrame(rows)
                st.dataframe(df_smooth, use_container_width=True, hide_index=True)
                st.caption(
                    "Fewer, larger regions = more coherent biomes. "
                    "Desert with 'Avg Region Size' < 100 indicates residual patchiness — "
                    "increase Region Coherence slider to fix."
                )

        with analysis_tabs[2]:  # was [1]
            st.markdown("#### Biome Adjacency Matrix")
            st.caption("How often does each biome border another? Reveals natural transition patterns.")
            tilemap_arr = np.array(world["tilemap"])
            n_biomes = 8
            adj = np.zeros((n_biomes, n_biomes), dtype=np.int64)
            # Count horizontal and vertical neighbours
            for axis in [0, 1]:
                a = tilemap_arr if axis == 1 else tilemap_arr
                left = a[:, :-1] if axis == 1 else a[:-1, :]
                right = a[:, 1:]  if axis == 1 else a[1:, :]
                mask = (left != right)
                np.add.at(adj, (left[mask].ravel(), right[mask].ravel()), 1)
                np.add.at(adj, (right[mask].ravel(), left[mask].ravel()), 1)
            bnames = ["Meadow","Forest","Hills","Swamp","Tundra","Desert","Mountains","Snow"]
            # Filter to present biomes
            present = [i for i in range(n_biomes) if np.any(tilemap_arr == i)]
            adj_sub = adj[np.ix_(present, present)]
            fig_adj = px.imshow(
                adj_sub, x=[bnames[i] for i in present], y=[bnames[i] for i in present],
                color_continuous_scale="Blues",
                title="Biome Adjacency (border count)",
                text_auto=True,
            )
            fig_adj.update_layout(height=420, margin=dict(l=0, r=0, t=40, b=0))
            st.plotly_chart(fig_adj, use_container_width=True)

        with analysis_tabs[3]:
            st.markdown("#### POI Placement Scatter")
            pois = world.get("pois", [])
            if pois:
                poi_df = pd.DataFrame([
                    {
                        "x": p["pos"][0], "y": p["pos"][1],
                        "type": p.get("type", "unknown"),
                        "biome": ["Meadow","Forest","Hills","Swamp","Tundra","Desert","Mountains","Snow"][
                            min(p.get("biome_id", 0), 7)
                        ],
                        "score": p.get("score", 1.0),
                    }
                    for p in pois
                ])
                h_map = world.get("height", 512)
                fig_scatter = px.scatter(
                    poi_df, x="x", y="y", color="type", symbol="biome",
                    size="score", size_max=22,
                    title=f"POI Placement — {len(pois)} landmarks",
                    hover_data=["biome", "score"],
                )
                fig_scatter.update_yaxes(autorange="reversed")
                fig_scatter.update_layout(height=420, margin=dict(l=0, r=0, t=40, b=0))
                st.plotly_chart(fig_scatter, use_container_width=True)

                # Biome diversity of placed POIs
                biome_div = poi_df["biome"].nunique()
                type_div  = poi_df["type"].nunique()
                c1, c2, c3 = st.columns(3)
                c1.metric("POI biome diversity", f"{biome_div}/8 biomes")
                c2.metric("POI type diversity",  f"{type_div}/{len(set(['dungeon','shrine','ruin','village','ancient_tree']))} types")
                c3.metric("Avg POI score",       f"{poi_df['score'].mean():.3f}")
            else:
                st.info("No POIs in world.")

        with analysis_tabs[4]:
            st.markdown("#### Road Connectivity Graph")
            road_paths = world.get("road_paths", [])
            pois = world.get("pois", [])
            if road_paths and pois:
                st.caption(f"{len(road_paths)} MST edges — each routed with terrain-aware A\\*")
                # Draw road graph overlay on mini tilemap
                fig_g, ax_g = plt.subplots(figsize=(8, 6), facecolor="#1a1a2e")
                tilemap_arr = np.array(world["tilemap"])
                from src.visualizer import create_biome_colormap
                cmap = create_biome_colormap()
                ax_g.imshow(tilemap_arr, cmap=cmap, interpolation="nearest", origin="upper", alpha=0.65)
                road_mask_arr = np.array(world.get("road_mask", [[]]), dtype=bool)
                if np.any(road_mask_arr):
                    road_rgba = np.zeros((*road_mask_arr.shape, 4), dtype=np.float32)
                    road_rgba[..., 0] = 0.72; road_rgba[..., 1] = 0.49
                    road_rgba[..., 2] = 0.24; road_rgba[..., 3] = road_mask_arr.astype(float) * 0.9
                    ax_g.imshow(road_rgba, interpolation="nearest", origin="upper")
                for p in pois:
                    ax_g.scatter(p["pos"][0], p["pos"][1], c="#f39c12", s=60, zorder=5)
                ax_g.axis("off")
                ax_g.set_title(f"Road Graph — {len(road_paths)} edges (MST)", color="white")
                st.pyplot(fig_g, use_container_width=True)
                plt.close(fig_g)
            else:
                st.info("Enable Road Network in sidebar and regenerate.")

    # ── TAB 5: AI Pipeline ────────────────────────────────────────────────────
    with tab_ai:
        st.markdown("### 🤖 AI/ML Pipeline — Portfolio Showcase")

        ai_tabs = st.tabs(["RL POI v3", "World Curator v2", "River Headwaters", "Diffusion Refiner", "Road AI"])

        with ai_tabs[0]:
            st.markdown("#### RL POI Placement v3 — PPO + Squeeze-and-Excitation CNN")
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("POIs placed",       md.get("num_pois", 0))
            c2.metric("RL core",           poi_dbg.get("rl_placed", 0))
            c3.metric("Inference rollouts",poi_dbg.get("rollouts",  0))
            c4.metric("Rollout score",     poi_dbg.get("rl_rollout_score", "n/a"))

            st.info(f"**Method:** `{poi_dbg.get('method', md.get('poi_method', 'n/a'))}`  |  "
                    f"**Obs channels:** {poi_dbg.get('obs_channels', 6)}  |  "
                    f"**Candidates:** 256")

            col_a, col_b = st.columns(2)
            with col_a:
                st.markdown("""
                **v3 Architecture upgrades:**
                - **6-channel observations** (+ elevation + water proximity)
                - **Squeeze-and-Excitation block** after each conv layer
                - Multi-objective reward: spacing · biome fit · diversity · accessibility
                - `features_dim=384` (was 256 in v2)
                - `n_steps=512`, `batch_size=256`, `n_epochs=10`
                """)
            with col_b:
                st.markdown("""
                **Observation channels:**
                | Ch | Description |
                |----|-------------|
                | 0  | POI mask (placed so far) |
                | 1  | Biome map (normalised) |
                | 2  | Resource density |
                | 3  | Distance to nearest POI |
                | 4  | Elevation map *(new v3)* |
                | 5  | Water proximity *(new v3)* |
                """)

            if st.button("🔄 Retrain RL Agent v3 (~20–30 min CPU)", type="secondary", key="retrain_btn"):
                st.code("python train_rl_agent.py --timesteps 300000", language="bash")

        with ai_tabs[1]:
            st.markdown("#### RL World Curator v2 — Climate Layout Optimisation + River Potential")
            if curator.get("enabled"):
                rp = curator.get("river_potential", None)
                rp_str = f"  |  River potential: **{rp:.3f}**" if rp is not None else ""
                st.success(
                    f"Active — searched 25 climate configs on 128×128 proxy  |  "
                    f"Best: Δmoist={curator.get('moisture_delta',0):+.3f} "
                    f"Δtemp={curator.get('temperature_delta',0):+.3f}  |  "
                    f"Layout score: **{curator.get('layout_score',0):.3f}**{rp_str}"
                )
                fracs = curator.get("proxy_biome_fracs", {})
                if fracs:
                    df_fracs = pd.DataFrame(
                        [{"Biome": k.capitalize(), "Fraction": v} for k, v in fracs.items()]
                    )
                    fig_fracs = px.bar(df_fracs, x="Biome", y="Fraction",
                                       title="Proxy biome fractions at chosen climate point",
                                       color="Fraction", color_continuous_scale="Greens")
                    fig_fracs.update_layout(height=260, margin=dict(l=0, r=0, t=40, b=0),
                                            coloraxis_showscale=False)
                    st.plotly_chart(fig_fracs, use_container_width=True)
            else:
                st.warning("Curator disabled — enable in sidebar.")

            st.markdown("""
            **v2 upgrade: River Potential scoring**

            Each of the 25 climate search points is now evaluated for how well its
            elevation + moisture combination will support a varied river network:

            | Sub-score | What it measures |
            |-----------|-----------------|
            | `elevation_relief × moisture` | Mountain runoff potential |
            | `quadrant_coverage` | Do all 4 map corners have potential headwaters? |
            | `moisture_gradient` | Spatial variability → branching tributaries |
            | `moisture_floor` | Enough rainfall for visible channels |

            This means the curator now picks climate configurations that are simultaneously
            good for biome diversity **and** good for the downstream physics engine (watershed
            hydrology). This is *physics-informed ML boundary conditions* — a defensible,
            novel architecture pattern.
            """)

        with ai_tabs[2]:
            st.markdown("#### RL River Headwater Selector — PPO Seed Selection")
            hw_active = md.get("rl_headwater_active", False)
            ai_comps  = md.get("ai_components", [])
            if hw_active:
                st.success("Active — PPO agent selected river source cells")
            else:
                st.info(
                    "No trained headwater model found — using percentile fallback.  "
                    "Train with: `python train_headwater_agent.py`"
                )

            col_a, col_b = st.columns(2)
            with col_a:
                st.markdown("""
                **What it does:**

                The watershed physics (D8 flow, priority-flood, accumulation)
                runs unchanged. The RL agent decides **which** high-accumulation
                cells to use as river *starting points*.

                Without RL: percentile threshold picks the top-N cells by
                accumulation score only.

                With RL: agent selects for:
                - **Quadrant coverage** — rivers in every corner of the map
                - **Biome diversity** — rivers start in varied terrain types
                - **Elevation quality** — sources in genuine mountain areas
                - **Spacing** — sources spread far apart → distinct watersheds
                """)
            with col_b:
                st.markdown("""
                **Architecture:**

                | | |
                |-|-|
                | Observation | (3, 64, 64) — log-acc · elev · selection mask |
                | Action | Discrete(64) — pick headwater candidate |
                | Backbone | 3-layer CNN → Linear(128) |
                | Episode | `num_rivers` steps (one pick per step) |
                | Reward | Incremental coverage + spacing gain + terminal bonus |

                **Interview answer:** "I used RL to optimise the boundary
                conditions of a physics simulation. The physics is correct
                by construction; ML improves the *inputs* to get better
                *outputs* (spatial coverage)."
                """)

            if st.button("🔄 Train Headwater Agent (~10 min CPU)", key="train_hw"):
                st.code("python train_headwater_agent.py --timesteps 100000", language="bash")

        with ai_tabs[3]:
            st.markdown("#### U-Net Terrain Diffusion Refinement")
            st.success("Active — adds high-frequency elevation detail via a 3-block U-Net")
            col_a, col_b = st.columns(2)
            with col_a:
                st.markdown("""
                **Architecture:**
                - 3 encoder blocks: Conv2d(1→16→32→64)
                - 3 decoder blocks with skip connections
                - Output blended with input via `strength` parameter (default 0.65)
                - Runs on CPU in ~0.1s for 512×512
                """)
            with col_b:
                if "height_map_raw" in world and "height_map" in world:
                    st.markdown("**Before / After Diffusion comparison:**")
                    raw = np.array(world["height_map_raw"], dtype=np.float32)
                    refined = np.array(world["height_map"], dtype=np.float32)
                    diff = refined - raw
                    step = max(1, raw.shape[0] // 128)
                    fig_diff = make_subplots(rows=1, cols=3,
                        subplot_titles=("Raw FBM", "After U-Net", "Δ (added detail)"))
                    for i, (arr, cs) in enumerate(
                        [(raw[::step, ::step], "earth"),
                         (refined[::step, ::step], "earth"),
                         (diff[::step, ::step], "RdBu")]
                    ):
                        fig_diff.add_trace(
                            go.Heatmap(z=arr, colorscale=cs, showscale=False),
                            row=1, col=i+1,
                        )
                    fig_diff.update_layout(height=260, margin=dict(l=0, r=0, t=30, b=0))
                    fig_diff.update_xaxes(showticklabels=False)
                    fig_diff.update_yaxes(showticklabels=False)
                    st.plotly_chart(fig_diff, use_container_width=True)
                else:
                    st.caption("Before/after comparison: regenerate world to populate.")

        with ai_tabs[4]:
            st.markdown("#### Road Network — Prim's MST + Terrain-Aware A\\*")
            road_paths = world.get("road_paths", [])
            road_mask_arr = np.array(world.get("road_mask", [[]]), dtype=bool)
            road_tiles = int(np.sum(road_mask_arr))
            c1, c2, c3 = st.columns(3)
            c1.metric("MST edges (road segments)", len(road_paths))
            c2.metric("Road tiles", f"{road_tiles:,}")
            c3.metric("Road coverage %", f"{100*road_tiles/max(road_mask_arr.size,1):.1f}%")
            st.markdown("""
            **Algorithm:**
            1. **Prim's MST** builds the minimum spanning tree over all POI positions using Euclidean distance — guarantees full connectivity with fewest segments
            2. **Terrain A\\*** routes each MST edge through a cost map:
               - `base_cost=1` (always traversable)
               - `slope_cost = gradient_magnitude × 12` (avoids cliffs)
               - `elevation_cost = max(0, (elev−0.65) × 6)` (avoids peaks)
               - `water_cost = 15 per tile` (rivers are crossable but expensive)
            3. Roads are stripped of water-overlap after routing (rivers cut roads)

            Result: roads naturally hug valley floors, avoid mountains, and end at river banks.
            """)
            if md.get("step_times_s", {}).get("roads"):
                st.caption(f"Generated in {md['step_times_s']['roads']:.3f}s")

    # ── TAB 6: Export ─────────────────────────────────────────────────────────
    with tab_export:
        st.subheader("📥 Export")

        # Show last auto-export status if available
        last_status = st.session_state.get("godot_export_status", "")
        if last_status:
            if last_status.startswith("✅"):
                st.success(last_status)
            else:
                st.warning(last_status)

        st.markdown("#### 🎮 Godot WorldViewer")
        st.markdown(
            "Enable **Export to Godot WorldViewer** in the sidebar to export automatically "
            "after each generation, or push manually below."
        )
        export_on = st.session_state.get("export_godot_enabled", False)
        gdir_saved = st.session_state.get("godot_export_dir", "").strip()
        if export_on and gdir_saved:
            st.caption(f"Sidebar export folder: `{gdir_saved}`")
        elif export_on:
            st.caption("Sidebar export is ON — set a folder in the sidebar.")
        else:
            st.caption("Sidebar export is OFF — generation does not write to Godot.")

        gcol_a, gcol_b = st.columns([4, 1])
        with gcol_a:
            manual_godot_dir = st.text_input(
                "Godot data folder (manual push)",
                value=gdir_saved,
                key="godot_manual_export_dir",
                help="Folder receiving world_data.json",
            )
        with gcol_b:
            st.write("")
            st.write("")
            if st.button("Browse…", key="godot_manual_browse"):
                picked = _pick_folder_dialog()
                if picked:
                    st.session_state["godot_export_dir"] = picked
                    st.session_state["godot_manual_export_dir"] = picked
                    st.rerun()

        if st.button("🔄 Push to Godot now", use_container_width=True, type="primary"):
            target = manual_godot_dir.strip()
            if not target:
                st.error("Set a Godot data folder first.")
            else:
                ok, status = export_world_to_godot(world, Path(target))
                st.session_state["godot_export_status"] = status
                if ok:
                    st.success(status)
                else:
                    st.error(status)

        st.divider()
        st.markdown("#### 📥 Download")
        col_a, col_b, col_c = st.columns(3)
        with col_a:
            # Build the full v4 export in memory so the download has all fields
            buf = io.BytesIO()
            tmp_path = _LOCAL_OUTPUT
            try:
                tmp_path.parent.mkdir(parents=True, exist_ok=True)
                export_to_godot_json(world, str(tmp_path))
                json_bytes = tmp_path.read_bytes()
            except Exception:
                # Fallback to basic JSON if exporter has issues
                json_bytes = json.dumps(world, default=str).encode()
            st.download_button(
                "⬇️ world_data.json (full v4 — all masks)",
                json_bytes,
                f"world_seed{world['seed']}.json",
                "application/json",
                use_container_width=True,
                type="primary",
            )
        with col_b:
            if st.button("🖼️ High-Res PNG", use_container_width=True):
                from src.visualizer import save_preview
                import tempfile
                with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tmp:
                    save_preview(world, tmp.name, figsize=(18, 13))
                    with open(tmp.name, "rb") as f:
                        st.download_button(
                            "⬇️ preview.png", f.read(),
                            f"world_seed{world['seed']}.png", "image/png",
                            use_container_width=True,
                        )
        with col_c:
            st.markdown("""
            **Exported fields (v4):**
            - `tilemap` — biome IDs
            - `shade_flat` — NW hillshade (0-255)
            - `river_mask_flat` — all river pixels
            - `lake_mask_flat` — all lake pixels
            - `road_mask_flat` — road pixels
            - `road_polylines` — A* path segments
            - `rivers` + `river_widths` — centrelines
            - `biome_colors` — exact hex palette
            - `pois` — placed landmarks
            """)

        st.caption(
            "The v4 JSON is directly loadable by the Godot WorldViewer scene "
            "(`res://scripts/world_controller.gd`) — no conversion needed."
        )

    # ── TAB 7: Engine Integration ─────────────────────────────────────────────
    with tab_engine:
        st.markdown("### 🔌 Engine Integration")
        eng_tab1, eng_tab2 = st.tabs(["Godot 4", "Unity"])
        with eng_tab1:
            st.code("""
extends TileMap

func _ready():
    var file = FileAccess.open("res://data/world_data.json", FileAccess.READ)
    var data = JSON.parse_string(file.get_as_text())

    for y in range(data.height):
        for x in range(data.width):
            set_cell(0, Vector2i(x, y), 0, Vector2i(data.tilemap[y][x], 0))

    for poi in data.pois:
        spawn_scene(poi.type + ".tscn", Vector2i(poi.pos[0], poi.pos[1]))

    for road_pt in data.road_paths:
        draw_road_segment(road_pt)

    print("World loaded! Seed: ", data.metadata.seed)
            """, language="gdscript")
        with eng_tab2:
            st.markdown("""
            ```csharp
            var data = JsonUtility.FromJson<WorldData>(worldJson.text);
            // road_paths: List<List<int[]>> — each entry is a polyline of [x,y] points
            foreach (var segment in data.road_paths) {
                DrawRoadSegment(segment);
            }
            ```
            """)

else:
    st.info("👈 Click **Surprise Me** or adjust sliders and hit **Generate World** to begin!")
    st.caption("💡 Seed 42 reproduces the reference world from the technical writeup.")

# ── Footer ────────────────────────────────────────────────────────────────────
st.markdown("---")
st.caption(
    "AI/ML Portfolio v3.2 · "
    "FBM noise · U-Net diffusion · RL curator v2 (river potential) · "
    "RL headwater selector · PPO v3 SE-CNN POI · MST+A\\* roads · "
    "MIT License · May 2026"
)
