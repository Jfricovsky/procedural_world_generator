## world_controller.gd — Procedural World Viewer (stable)
##
## MapBaker.build_map() bakes one HD texture (terrain + water + roads) for reliable
## rendering without per-layer shaders. Re-export world_data.json from Python when updating.

extends Node2D

# ── Constants ──────────────────────────────────────────────────────────────────
const TILE_SIZE         : int    = 1
const DATA_PATH         : String = "res://data/world_data.json"
## Dev-only fallback (absolute path). Leave empty for release builds.
const PYTHON_OUTPUT_FALLBACK: String = ""
const ZOOM_MIN         : float  = 0.05
const ZOOM_MAX         : float  = 10.0
const ZOOM_STEP        : float  = 1.18
# Line2D fallback widths (polyline-only JSON without raster river masks).
const RIVER_BANK_W     : float  = 16.0
const RIVER_OUTLINE_W  : float  = 10.0
const RIVER_FILL_W     : float  = 6.5
const RIVER_WIDTH_MIN  : float  = 0.35
const RIVER_WIDTH_MAX  : float  = 1.0

# Fallback biome palette (matches biome_generator.DEFAULT_BIOME_PALETTE)
const FALLBACK_COLORS : Array[String] = [
	"#90cc48", "#1e7018", "#c09850", "#4a6428",
	"#5878a2", "#e8c038", "#4c5864", "#c8e0f4",
]
const FALLBACK_NAMES : Array[String] = [
	"Meadow", "Forest", "Hills", "Swamp",
	"Tundra", "Desert", "Mountains", "Snow",
]

# ── Node references ────────────────────────────────────────────────────────────
@onready var terrain_sprite : Sprite2D      = $TerrainSprite
@onready var water_sprite   : Sprite2D      = $WaterSprite
@onready var roads_sprite   : Sprite2D      = $RoadsSprite
@onready var rivers_layer   : Node2D        = $RiversLayer
@onready var pois_layer     : Node2D        = $POIsLayer
@onready var camera         : Camera2D      = $MainCamera
@onready var loading_bg     : ColorRect     = $UI/LoadingBG
@onready var loading_label  : Label         = $UI/LoadingLabel
@onready var hud_panel      : Panel         = $UI/HUDPanel
@onready var hud_label      : Label         = $UI/HUDPanel/HUDLabel
@onready var legend_box     : VBoxContainer = $UI/LegendPanel/LegendScroll/LegendBox
@onready var title_label    : Label         = $UI/TitleLabel

# ── State ──────────────────────────────────────────────────────────────────────
var _world_w       : int  = 512
var _world_h       : int  = 512
var _world_seed    : int  = 0
var _display_scale : int  = 2
var _biome_flat    : PackedInt32Array
var _dragging   : bool = false
var _ui_visible : bool = true


# ─────────────────────────────────────────────────────────────────────────────
# Mask utilities — dilation + flat mask conversion
# ─────────────────────────────────────────────────────────────────────────────


func _flat_json_mask_to_u8(raw: Array, W: int, H: int) -> PackedByteArray:
	var out := PackedByteArray()
	out.resize(W * H)
	var n : int = mini(raw.size(), W * H)
	for i in range(n):
		out[i] = 1 if int(raw[i]) > 0 else 0
	for i in range(n, W * H):
		out[i] = 0
	return out


func _dilate_mask_u8(mask: PackedByteArray, W: int, H: int, passes: int) -> PackedByteArray:
	var cur := mask
	for _p in passes:
		var nxt := cur.duplicate()
		for y in range(H):
			for x in range(W):
				var i : int = y * W + x
				if cur[i] != 0:
					continue
				var touch : bool = false
				for dy in range(-1, 2):
					for dx in range(-1, 2):
						if dx == 0 and dy == 0:
							continue
						var nx : int = x + dx
						var ny : int = y + dy
						if nx < 0 or nx >= W or ny < 0 or ny >= H:
							continue
						if cur[ny * W + nx] != 0:
							touch = true
							break
					if touch:
						break
				if touch:
					nxt[i] = 1
		cur = nxt
	return cur


func _erode_mask_u8(mask: PackedByteArray, W: int, H: int, passes: int) -> PackedByteArray:
	var cur := mask
	for _p in passes:
		var nxt := PackedByteArray()
		nxt.resize(W * H)
		for i in range(W * H):
			nxt[i] = 0
		for y in range(H):
			for x in range(W):
				var i : int = y * W + x
				if cur[i] == 0:
					continue
				var keep : bool = true
				for dy in range(-1, 2):
					for dx in range(-1, 2):
						var nx : int = x + dx
						var ny : int = y + dy
						if nx < 0 or nx >= W or ny < 0 or ny >= H:
							keep = false
							break
						if cur[ny * W + nx] == 0:
							keep = false
							break
					if not keep:
						break
				if keep:
					nxt[i] = 1
		cur = nxt
	return cur


func _opening_mask_u8(mask: PackedByteArray, W: int, H: int, erode: int, dilate: int) -> PackedByteArray:
	var opened := _erode_mask_u8(mask, W, H, erode)
	return _dilate_mask_u8(opened, W, H, dilate)


func _box_blur_rgb(px: PackedByteArray, W: int, H: int, radius: int, passes: int) -> PackedByteArray:
	var cur := px
	for _pass in passes:
		var nxt := PackedByteArray()
		nxt.resize(W * H * 3)
		for y in range(H):
			for x in range(W):
				var r_sum : int = 0
				var g_sum : int = 0
				var b_sum : int = 0
				var cnt : int = 0
				for dy in range(-radius, radius + 1):
					for dx in range(-radius, radius + 1):
						var nx : int = clampi(x + dx, 0, W - 1)
						var ny : int = clampi(y + dy, 0, H - 1)
						var bi : int = (ny * W + nx) * 3
						r_sum += cur[bi]
						g_sum += cur[bi + 1]
						b_sum += cur[bi + 2]
						cnt += 1
				var oi : int = (y * W + x) * 3
				nxt[oi]     = r_sum / cnt
				nxt[oi + 1] = g_sum / cnt
				nxt[oi + 2] = b_sum / cnt
		cur = nxt
	return cur


func _mask_set_pixel(mask: PackedByteArray, W: int, H: int, x: int, y: int) -> void:
	if x >= 0 and x < W and y >= 0 and y < H:
		mask[y * W + x] = 1


func _cull_isolated_mask(mask: PackedByteArray, W: int, H: int) -> PackedByteArray:
	"""Remove single-pixel and spur noise from a binary mask."""
	var cur := mask.duplicate()
	for _iter in range(4):
		var nxt := cur.duplicate()
		var changed : bool = false
		for y in range(H):
			for x in range(W):
				var i : int = y * W + x
				if cur[i] == 0:
					continue
				var nbs : int = 0
				for dy in range(-1, 2):
					for dx in range(-1, 2):
						if dx == 0 and dy == 0:
							continue
						var nx : int = x + dx
						var ny : int = y + dy
						if nx < 0 or nx >= W or ny < 0 or ny >= H:
							continue
						if cur[ny * W + nx] != 0:
							nbs += 1
				if nbs < 2:
					nxt[i] = 0
					changed = true
		cur = nxt
		if not changed:
			break
	return cur


func _remove_overlay_sprite(sprite_name: String) -> void:
	var node := get_node_or_null(sprite_name)
	if node != null:
		node.queue_free()


func _box_blur_u8(px: PackedByteArray, W: int, H: int, radius: int) -> PackedByteArray:
	var cur := px
	var nxt := PackedByteArray()
	nxt.resize(W * H)
	for y in range(H):
		for x in range(W):
			var s : int = 0
			var cnt : int = 0
			for dy in range(-radius, radius + 1):
				for dx in range(-radius, radius + 1):
					var nx : int = clampi(x + dx, 0, W - 1)
					var ny : int = clampi(y + dy, 0, H - 1)
					s += cur[ny * W + nx]
					cnt += 1
			nxt[y * W + x] = s / cnt
	return nxt


func _channel_interior_depth(channel: PackedByteArray, W: int, H: int, i: int) -> float:
	"""0–1 depth inside a water channel mask (centre = 1)."""
	var x : int = i % W
	var y : int = i / W
	var nbs : int = 0
	for dy in [-1, 0, 1]:
		for dx in [-1, 0, 1]:
			if dx == 0 and dy == 0:
				continue
			var nx : int = x + dx
			var ny : int = y + dy
			if nx < 0 or nx >= W or ny < 0 or ny >= H:
				continue
			if channel[ny * W + nx] != 0:
				nbs += 1
	return clampf(0.40 + float(nbs) / 8.0 * 0.60, 0.0, 1.0)


func _mask_stamp_segment_bresenham(mask: PackedByteArray, W: int, H: int, x0: int, y0: int, x1: int, y1: int) -> void:
	"""Stamp a 1-tile-thick polyline segment (tile coords) into a flat W×H mask."""
	x0 = clampi(x0, 0, W - 1)
	y0 = clampi(y0, 0, H - 1)
	x1 = clampi(x1, 0, W - 1)
	y1 = clampi(y1, 0, H - 1)
	var dx : int = absi(x1 - x0)
	var dy : int = -absi(y1 - y0)
	var sx : int = 1 if x0 < x1 else -1
	var sy : int = 1 if y0 < y1 else -1
	var err : int = dx + dy
	var x : int = x0
	var y : int = y0
	while true:
		if x >= 0 and x < W and y >= 0 and y < H:
			_mask_set_pixel(mask, W, H, x, y)
		if x == x1 and y == y1:
			break
		var e2 : int = 2 * err
		if e2 >= dy:
			err += dy
			x += sx
		if e2 <= dx:
			err += dx
			y += sy


func _river_polyline_raster_mask(rivers: Array, W: int, H: int) -> PackedByteArray:
	"""
	Rasterise every `rivers` centreline into a binary mask.
	The exporter's `river_mask_flat` often omits fine tributary pixels that the
	polylines still trace — unioning this mask fixes thin / half-missing rivers.
	"""
	var m := PackedByteArray()
	m.resize(W * H)
	for i in range(W * H):
		m[i] = 0
	for riv in rivers:
		var pts_raw : Array = riv
		if pts_raw.size() < 2:
			continue
		for pi in range(pts_raw.size() - 1):
			var a : Array = pts_raw[pi]
			var b : Array = pts_raw[pi + 1]
			if a.size() < 2 or b.size() < 2:
				continue
			var x0 : int = int(a[0])
			var y0 : int = int(a[1])
			var x1 : int = int(b[0])
			var y1 : int = int(b[1])
			_mask_stamp_segment_bresenham(m, W, H, x0, y0, x1, y1)
	return m


func _mask_union_inplace(a: PackedByteArray, b: PackedByteArray) -> void:
	var n : int = mini(a.size(), b.size())
	for i in range(n):
		if b[i] != 0:
			a[i] = 1


# ─────────────────────────────────────────────────────────────────────────────
# Lifecycle
# ─────────────────────────────────────────────────────────────────────────────

func _ready() -> void:
	_show_loading("Loading world data…")
	await get_tree().process_frame
	await _load_and_render()


func _unhandled_input(event: InputEvent) -> void:
	if event is InputEventMouseButton:
		_on_mouse_button(event as InputEventMouseButton)
	elif event is InputEventMouseMotion and _dragging:
		camera.position -= (event as InputEventMouseMotion).relative / camera.zoom
	elif event is InputEventKey and (event as InputEventKey).pressed:
		_on_key(event as InputEventKey)


# ─────────────────────────────────────────────────────────────────────────────
# Top-level pipeline
# ─────────────────────────────────────────────────────────────────────────────

func _load_and_render() -> void:
	var data := _parse_json(DATA_PATH)
	if data.is_empty():
		return

	_world_w    = data.get("width",  512)
	_world_h    = data.get("height", 512)
	_world_seed = data.get("seed",   0)

	_show_loading("Baking map…  0%%")
	await get_tree().process_frame

	await _render_map(data)
	_clear_legacy_overlays()
	if not _json_has_river_masks(data):
		_render_rivers_polyline_fallback(data)

	_show_loading("Placing POIs…")
	await get_tree().process_frame
	pois_layer.z_index = 10
	_render_pois(data)

	_build_legend(data)
	_update_hud(data)

	# Build title showing which data layers are live
	var meta   : Dictionary = data.get("metadata", {})
	var layers : Array[String] = []
	layers.append("HD baked")
	if data.get("shade_flat")      != null: layers.append("hillshade")
	if data.get("height_flat")     != null: layers.append("elevation")
	if data.get("river_mask_flat") != null: layers.append("rivers")
	if data.get("road_mask_flat")  != null: layers.append("roads")
	title_label.text = "Procedural World Map — Seed %d   |   %s" % [
		_world_seed, "  ".join(layers)
	]

	_fit_camera()
	_hide_loading()
	print("✓ World rendered (stable HD bake).")


func _parse_json(res_path: String) -> Dictionary:
	# Try canonical Godot data path first, then the Python output folder.
	var candidates : Array[String] = [res_path]
	if not PYTHON_OUTPUT_FALLBACK.is_empty():
		candidates.append(PYTHON_OUTPUT_FALLBACK)
	var chosen_path : String = ""

	for candidate in candidates:
		if FileAccess.file_exists(candidate):
			chosen_path = candidate
			break

	if chosen_path.is_empty():
		_show_loading(
			"ERROR: world_data.json not found.\n\n"
			+ "In the Python generator, enable\n"
			+ "\"Export to Godot WorldViewer\" and choose your\n"
			+ "WorldViewer/data folder, then Generate World.\n\n"
			+ "Or run:  python export_for_godot.py --godot-dir <path>\n\n"
			+ "Tried:\n  " + "\n  ".join(candidates)
		)
		return {}

	var file := FileAccess.open(chosen_path, FileAccess.READ)
	if file == null:
		_show_loading("ERROR: Cannot open %s (error %d)" % [chosen_path, FileAccess.get_open_error()])
		return {}

	var raw := file.get_as_text()
	file.close()

	var json_obj := JSON.new()
	if json_obj.parse(raw) != OK:
		_show_loading("ERROR: JSON parse failed — " + json_obj.get_error_message())
		return {}

	var data := json_obj.get_data() as Dictionary
	_print_json_diagnostics(data, chosen_path)
	return data


func _print_json_diagnostics(data: Dictionary, path: String) -> void:
	"""Prints a clear field-presence table so missing data is obvious."""
	var W : int = data.get("width",  512)
	var H : int = data.get("height", 512)
	var expected : int = W * H
	print("\n=== World JSON loaded: %s ===" % path)
	print("  Seed %d  |  %d×%d  |  exporter=%s" % [
		int(data.get("seed", 0)), W, H,
		str(data.get("metadata", {}).get("exporter", "unknown"))
	])

	var _check := func(key: String, label: String) -> void:
		var v = data.get(key)
		if v == null:
			print("  ✗ MISSING  %s" % label)
		elif v is Array:
			var sz : int = (v as Array).size()
			var note : String = " (OK)" if sz == expected or sz > 0 else " ← WRONG SIZE, expected %d" % expected
			print("  ✓ %-20s  %d entries%s" % [label, sz, note])
		else:
			print("  ✓ %-20s  (present)" % label)

	_check.call("tilemap",         "tilemap")
	_check.call("biome_colors",    "biome_colors")
	_check.call("shade_flat",      "shade_flat")
	_check.call("river_mask_flat", "river_mask_flat  ← rivers")
	_check.call("rivers",          "rivers (polylines)")
	_check.call("lake_mask_flat",  "lake_mask_flat   ← lakes")
	_check.call("road_mask_flat",  "road_mask_flat   ← roads img")
	_check.call("road_polylines",  "road_polylines   ← roads fallback")
	_check.call("pois",            "pois")
	_check.call("height_flat",     "height_flat      ← elevation (v5)")
	print("")


# ─────────────────────────────────────────────────────────────────────────────
# Stable rendering — single HD baked texture (terrain + water + roads)
# ─────────────────────────────────────────────────────────────────────────────

func _json_has_river_masks(data: Dictionary) -> bool:
	var raw: Variant = data.get("river_mask_flat")
	if raw == null or not raw is Array:
		return false
	return (raw as Array).size() == _world_w * _world_h


func _render_map(data: Dictionary) -> void:
	"""Bake full map into one texture; hide overlay sprites used by experimental V6 path."""
	var W := _world_w
	var H := _world_h

	var tilemap: Array = data.get("tilemap", [])
	_biome_flat = PackedInt32Array()
	_biome_flat.resize(W * H)
	for y in range(mini(tilemap.size(), H)):
		var row: Array = tilemap[y]
		for x in range(mini(row.size(), W)):
			_biome_flat[y * W + x] = clampi(int(row[x]), 0, 7)

	_show_loading("Baking map…  40%%")
	await get_tree().process_frame

	var baker := MapBaker.new()
	var tex: ImageTexture = baker.build_map(data, W, H, _world_seed)
	_display_scale = MapBaker.DISPLAY_SCALE

	_show_loading("Baking map…  90%%")
	await get_tree().process_frame

	var scale_v := Vector2(TILE_SIZE, TILE_SIZE)
	terrain_sprite.texture = tex
	terrain_sprite.material = null
	terrain_sprite.scale = scale_v
	terrain_sprite.position = Vector2.ZERO
	terrain_sprite.texture_filter = CanvasItem.TEXTURE_FILTER_LINEAR
	terrain_sprite.self_modulate = Color.WHITE
	terrain_sprite.z_index = 0

	# Overlay layers disabled — water and roads are composited into terrain_tex.
	water_sprite.visible = false
	water_sprite.material = null
	roads_sprite.visible = false
	roads_sprite.material = null

	if data.get("height_flat") == null:
		print("MapBaker: height_flat missing — elevation tint uses hillshade proxy")


func _clear_legacy_overlays() -> void:
	_remove_overlay_sprite("RiversMaskSprite")
	_remove_overlay_sprite("LakesSprite")
	for c in rivers_layer.get_children():
		c.queue_free()


# ─────────────────────────────────────────────────────────────────────────────
# Polyline fallback (only when raster masks are missing from JSON)
# ─────────────────────────────────────────────────────────────────────────────

func _render_rivers_polyline_fallback(data: Dictionary) -> void:
	"""Line2D rivers when JSON has no raster river_mask (re-export recommended)."""
	var rivers: Array = data.get("rivers", [])
	var widths: Array = data.get("river_widths", [])
	if rivers.is_empty():
		return

	rivers_layer.z_index = 8
	var scale_px: float = float(_display_scale * TILE_SIZE)

	for ri in range(rivers.size()):
		var pts_raw: Array = rivers[ri]
		if pts_raw.size() < 2:
			continue

		var pts := PackedVector2Array()
		pts.resize(pts_raw.size())
		for i in range(pts_raw.size()):
			var p: Array = pts_raw[i]
			pts[i] = Vector2(
				(float(p[0]) + 0.5) * scale_px,
				(float(p[1]) + 0.5) * scale_px,
			)

		var width_vals: Array = (widths[ri] as Array) if ri < widths.size() else []
		var fill_curve := _make_width_curve(width_vals, RIVER_FILL_W, pts.size())

		_add_river_line(pts, RIVER_BANK_W * 1.4, Color(0.78, 0.64, 0.35, 0.9), null)
		_add_river_line(pts, RIVER_OUTLINE_W, Color(0.02, 0.20, 0.32, 1.0), null)
		_add_river_line(pts, RIVER_FILL_W * 1.2, Color(0.18, 0.74, 0.88, 1.0), fill_curve)

	print("Rivers: polyline fallback (%d channels) — re-export for HD baked water" % rivers.size())


func _make_width_curve(widths_01: Array, max_px: float, n_pts: int) -> Curve:
	"""Build a Curve that maps [0,1] position → pixel width for Line2D."""
	var curve := Curve.new()
	curve.bake_resolution = maxi(n_pts, 8)

	if widths_01.size() >= 2:
		# Sample a handful of control points from the width array
		var steps : int = mini(widths_01.size(), 8)
		for s in range(steps):
			var t  : float = float(s) / (steps - 1)
			var wi : int   = int(t * (widths_01.size() - 1))
			var w  : float = lerp(RIVER_WIDTH_MIN, RIVER_WIDTH_MAX, float(widths_01[wi]))
			curve.add_point(Vector2(t, w * max_px))
	else:
		# Fallback: simple linear source→mouth taper
		curve.add_point(Vector2(0.0, RIVER_WIDTH_MIN * max_px))
		curve.add_point(Vector2(1.0, RIVER_WIDTH_MAX * max_px))

	return curve


func _add_river_line(
	pts        : PackedVector2Array,
	width      : float,
	color      : Color,
	w_curve    : Curve,
	begin_cap  : Line2D.LineCapMode = Line2D.LINE_CAP_ROUND,
	end_cap    : Line2D.LineCapMode = Line2D.LINE_CAP_ROUND,
) -> void:
	var line := Line2D.new()
	line.points          = pts
	line.default_color   = color
	line.antialiased     = true
	line.begin_cap_mode  = begin_cap
	line.end_cap_mode    = end_cap
	line.joint_mode      = Line2D.LINE_JOINT_ROUND
	if w_curve != null:
		line.width_curve = w_curve
	else:
		line.width = width
	rivers_layer.add_child(line)


# ─────────────────────────────────────────────────────────────────────────────
# POIs — type-specific drawn shapes
# ─────────────────────────────────────────────────────────────────────────────

# Visual spec per type: color, outline, shape enum, base radius
enum _Shape { CIRCLE, STAR, DIAMOND, SQUARE, PENTAGON }

const _POI_SPEC : Dictionary = {
	"village":      [Color(1.00, 0.80, 0.12), Color(0.28, 0.20, 0.02), _Shape.SQUARE,   9.0],
	"dungeon":      [Color(0.90, 0.18, 0.18), Color(0.20, 0.02, 0.02), _Shape.DIAMOND,  9.0],
	"shrine":       [Color(0.30, 0.88, 0.70), Color(0.02, 0.18, 0.12), _Shape.STAR,     9.5],
	"ruin":         [Color(0.70, 0.50, 0.88), Color(0.12, 0.04, 0.18), _Shape.PENTAGON, 8.5],
	"ancient_tree": [Color(0.24, 0.92, 0.32), Color(0.02, 0.18, 0.04), _Shape.CIRCLE,   9.0],
	"cave":         [Color(0.72, 0.60, 0.50), Color(0.16, 0.10, 0.06), _Shape.DIAMOND,  8.0],
}
const _POI_DEFAULT : Array = [Color(0.92, 0.92, 0.90), Color(0.22, 0.22, 0.20), _Shape.CIRCLE, 8.0]


func _render_pois(data: Dictionary) -> void:
	var pois : Array = data.get("pois", [])
	for poi : Dictionary in pois:
		var ptype : String = poi.get("type", "unknown")
		var spec  : Array  = _POI_SPEC.get(ptype, _POI_DEFAULT)
		var pos_a : Array  = poi.get("pos", [0, 0])
		var score : float  = poi.get("score", 0.0)

		var base_r : float = float(spec[3])
		var imp : float = clampf(score, 0.0, 1.0)

		var px : float = (float(pos_a[0]) + 0.5) * float(_display_scale) * float(TILE_SIZE)
		var py : float = (float(pos_a[1]) + 0.5) * float(_display_scale) * float(TILE_SIZE)

		var marker := _POIMarker.new()
		marker.position    = Vector2(px, py)
		marker.poi_color   = spec[0] as Color
		marker.poi_outline = spec[1] as Color
		marker.poi_shape   = int(spec[2])
		marker.poi_radius  = base_r * (0.88 + imp * 0.28)
		marker.poi_type    = ptype
		marker.poi_score   = score
		pois_layer.add_child(marker)


# ─────────────────────────────────────────────────────────────────────────────
# Legend
# ─────────────────────────────────────────────────────────────────────────────

func _build_legend(data: Dictionary) -> void:
	for child in legend_box.get_children():
		child.queue_free()

	var names  : Dictionary = data.get("biome_legend", {})
	var colors : Dictionary = data.get("biome_colors", {})

	# Biome rows
	for i in range(8):
		var sid    : String = str(i)
		var name   : String = names.get(sid,  FALLBACK_NAMES[i])
		var color  : Color  = Color(colors.get(sid, FALLBACK_COLORS[i]))
		_legend_row(color, name)

	# Separator
	var sep := HSeparator.new()
	sep.add_theme_constant_override("separation", 4)
	legend_box.add_child(sep)

	# Feature rows
	_legend_row(Color(0.18, 0.74, 0.88), "River")
	if data.get("metadata", {}).get("has_roads", false):
		_legend_row(Color(0.82, 0.60, 0.28), "Road")

	var sep2 := HSeparator.new()
	sep2.add_theme_constant_override("separation", 4)
	legend_box.add_child(sep2)

	# POI type rows
	for ptype in _POI_SPEC.keys():
		var spec  : Array  = _POI_SPEC[ptype] as Array
		var label : String = ptype.capitalize().replace("_", " ")
		_legend_row(spec[0] as Color, label)


func _legend_row(color: Color, label: String) -> void:
	var row := HBoxContainer.new()
	row.add_theme_constant_override("separation", 8)

	var sw := ColorRect.new()
	sw.custom_minimum_size = Vector2(14, 14)
	sw.color = color
	row.add_child(sw)

	var lbl := Label.new()
	lbl.text = label
	lbl.add_theme_font_size_override("font_size", 12)
	row.add_child(lbl)

	legend_box.add_child(row)


# ─────────────────────────────────────────────────────────────────────────────
# HUD
# ─────────────────────────────────────────────────────────────────────────────

func _update_hud(data: Dictionary) -> void:
	var meta  : Dictionary = data.get("metadata", {})
	var W     : int    = data.get("width",  _world_w)
	var H     : int    = data.get("height", _world_h)
	var n_riv : int    = meta.get("num_rivers", data.get("rivers", []).size())
	var n_poi : int    = meta.get("num_pois",   data.get("pois",   []).size())
	var gen_t : float  = float(meta.get("generation_time_s", 0.0))
	var method  : String = meta.get("poi_method", "ppo")
	var exp_v   : String = meta.get("exporter", "v4")
	var shade   : bool   = meta.get("has_shade", false)
	var roads   : bool   = meta.get("has_roads", false)
	var hmap    : bool   = meta.get("has_height", false)
	if not hmap and data.get("height_flat") != null:
		var hf : Array = data.get("height_flat", []) as Array
		hmap = hf.size() == W * H
	var ai_list : Array  = meta.get("ai_components", [])

	var ai_str : String = ""
	for comp in ai_list:
		ai_str += "  • %s\n" % str(comp)

	hud_label.text = (
		"Seed %d   (%d × %d tiles)\n" % [_world_seed, W, H]
		+ "Rivers: %d   POIs: %d\n" % [n_riv, n_poi]
		+ "POI method: %s\n" % method
		+ "Export: %s | shade: %s | height: %s | roads: %s\n"
			% [exp_v, "✓" if shade else "✗", "✓" if hmap else "✗", "✓" if roads else "✗"]
		+ ("Gen: %.1f s\n" % gen_t if gen_t > 0 else "")
		+ "\nAI components:\n" + (ai_str if ai_str else "  (none listed)\n")
		+ "\n[Drag] pan  [Scroll] zoom\n[R] re-centre  [F] fit  [H] toggle UI"
	)


# ─────────────────────────────────────────────────────────────────────────────
# Camera
# ─────────────────────────────────────────────────────────────────────────────

func _fit_camera() -> void:
	var W   := float(_world_w * _display_scale * TILE_SIZE)
	var H   := float(_world_h * _display_scale * TILE_SIZE)
	var vp  := get_viewport().get_visible_rect().size
	camera.position = Vector2(W * 0.5, H * 0.5)
	camera.zoom     = Vector2.ONE * minf(vp.x / W, vp.y / H) * 0.92


func _centre_camera() -> void:
	camera.position = Vector2(
		float(_world_w * _display_scale * TILE_SIZE) * 0.5,
		float(_world_h * _display_scale * TILE_SIZE) * 0.5,
	)


# ─────────────────────────────────────────────────────────────────────────────
# Input
# ─────────────────────────────────────────────────────────────────────────────

func _on_mouse_button(ev: InputEventMouseButton) -> void:
	var fine_zoom := ev.ctrl_pressed   # Ctrl = finer zoom steps
	var step      := ZOOM_STEP if not fine_zoom else sqrt(ZOOM_STEP)

	match ev.button_index:
		MOUSE_BUTTON_LEFT:
			_dragging = ev.pressed
		MOUSE_BUTTON_WHEEL_UP:
			camera.zoom = (camera.zoom * step).clamp(
				Vector2(ZOOM_MIN, ZOOM_MIN), Vector2(ZOOM_MAX, ZOOM_MAX))
		MOUSE_BUTTON_WHEEL_DOWN:
			camera.zoom = (camera.zoom / step).clamp(
				Vector2(ZOOM_MIN, ZOOM_MIN), Vector2(ZOOM_MAX, ZOOM_MAX))


func _on_key(ev: InputEventKey) -> void:
	match ev.keycode:
		KEY_R:
			_centre_camera()
		KEY_F:
			_fit_camera()
		KEY_H:
			_ui_visible = not _ui_visible
			hud_panel.visible            = _ui_visible
			$UI/LegendPanel.visible      = _ui_visible
			title_label.visible          = _ui_visible


# ─────────────────────────────────────────────────────────────────────────────
# Utility
# ─────────────────────────────────────────────────────────────────────────────

func get_biome_at(tile_x: int, tile_y: int) -> int:
	"""Return biome ID for a world tile coordinate (used by player.gd)."""
	if tile_x < 0 or tile_y < 0 or tile_x >= _world_w or tile_y >= _world_h:
		return -1
	return _biome_flat[tile_y * _world_w + tile_x]


func _show_loading(msg: String) -> void:
	loading_label.text    = msg
	loading_label.visible = true
	loading_bg.visible    = true


func _hide_loading() -> void:
	loading_label.visible = false
	loading_bg.visible    = false


# ─────────────────────────────────────────────────────────────────────────────
# _POIMarker — inner class; draws type-specific icon via _draw()
# ─────────────────────────────────────────────────────────────────────────────

class _POIMarker extends Area2D:
	var poi_color   : Color  = Color.WHITE
	var poi_outline : Color  = Color.BLACK
	var poi_shape   : int    = 0          # uses parent's _Shape enum values
	var poi_radius  : float  = 7.0
	var poi_type    : String = "unknown"
	var poi_score   : float  = 0.0
	var _hovered    : bool   = false

	func _ready() -> void:
		input_pickable = true
		monitoring = true
		monitorable = true
		var cs := CollisionShape2D.new()
		var circle := CircleShape2D.new()
		circle.radius = poi_radius * 2.85
		cs.shape = circle
		add_child(cs)
		mouse_entered.connect(_on_mouse_entered)
		mouse_exited.connect(_on_mouse_exited)

	func _on_mouse_entered() -> void:
		_hovered = true
		queue_redraw()

	func _on_mouse_exited() -> void:
		_hovered = false
		queue_redraw()

	func _draw() -> void:
		if _hovered:
			draw_arc(
				Vector2.ZERO,
				poi_radius + 11.0,
				0.0,
				TAU,
				36,
				Color(1.0, 0.94, 0.70, 0.65),
				2.0,
				true,
			)

		draw_circle(Vector2(1.2, 1.8), poi_radius + 2.0, Color(0, 0, 0, 0.35))

		match poi_shape:
			0:  # CIRCLE
				_draw_circle_icon()
			1:  # STAR (shrine)
				_draw_polygon_icon(_star_points(poi_radius + 2.5), poi_outline)
				_draw_polygon_icon(_star_points(poi_radius), poi_color)
			2:  # DIAMOND (dungeon)
				_draw_polygon_icon(_diamond_points(poi_radius + 2.0), poi_outline)
				_draw_polygon_icon(_diamond_points(poi_radius), poi_color)
			3:  # SQUARE (village)
				_draw_polygon_icon(_square_points(poi_radius + 2.0), poi_outline)
				_draw_polygon_icon(_square_points(poi_radius), poi_color)
			4:  # PENTAGON (ruin)
				_draw_polygon_icon(_ngon_points(5, poi_radius + 2.0), poi_outline)
				_draw_polygon_icon(_ngon_points(5, poi_radius), poi_color)
			_:
				_draw_circle_icon()

		draw_circle(
			Vector2(-poi_radius * 0.20, -poi_radius * 0.24),
			poi_radius * 0.22,
			Color(poi_color.lightened(0.35), 0.38),
		)

		if _hovered:
			var f: Font = ThemeDB.fallback_font
			if f != null:
				var cap : String = poi_type.capitalize().replace("_", " ")
				var cap_sz := 11
				var tw : float = f.get_string_size(cap, HORIZONTAL_ALIGNMENT_LEFT, -1, cap_sz).x
				var tp := Vector2(-tw * 0.5, -poi_radius - 16.0)
				draw_string_outline(
					f,
					tp,
					cap,
					HORIZONTAL_ALIGNMENT_LEFT,
					-1,
					cap_sz,
					4,
					Color(0.0, 0.0, 0.0, 0.72),
				)
				draw_string(
					f,
					tp,
					cap,
					HORIZONTAL_ALIGNMENT_LEFT,
					-1,
					cap_sz,
					Color(1.0, 0.98, 0.88, 0.98),
				)

	# ── Shape helpers ────────────────────────────────────────────────────────

	func _draw_circle_icon() -> void:
		draw_circle(Vector2.ZERO, poi_radius + 2.0, poi_outline)
		draw_circle(Vector2.ZERO, poi_radius,        poi_color)

	func _draw_polygon_icon(pts: PackedVector2Array, color: Color) -> void:
		draw_polygon(pts, PackedColorArray([color]))

	func _star_points(r: float) -> PackedVector2Array:
		var pts := PackedVector2Array()
		for i in range(10):
			var angle  : float = PI * 2.0 * float(i) / 10.0 - PI / 2.0
			var radius : float = r if i % 2 == 0 else r * 0.42
			pts.append(Vector2(cos(angle) * radius, sin(angle) * radius))
		return pts

	func _diamond_points(r: float) -> PackedVector2Array:
		return PackedVector2Array([
			Vector2(0,       -r),
			Vector2(r * 0.65, 0),
			Vector2(0,        r),
			Vector2(-r * 0.65, 0),
		])

	func _square_points(r: float) -> PackedVector2Array:
		var h : float = r * 0.80
		return PackedVector2Array([
			Vector2(-h, -h), Vector2(h, -h),
			Vector2(h,   h), Vector2(-h, h),
		])

	func _ngon_points(sides: int, r: float) -> PackedVector2Array:
		var pts := PackedVector2Array()
		for i in range(sides):
			var angle : float = PI * 2.0 * float(i) / float(sides) - PI / 2.0
			pts.append(Vector2(cos(angle) * r, sin(angle) * r))
		return pts
