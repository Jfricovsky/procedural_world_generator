## map_baker.gd — Fantasy map baker (ports Python visualizer.py pipeline to Godot).
class_name MapBaker
extends RefCounted

const BIOME_TEX_AMP: Array[float] = [
	0.022, 0.040, 0.030, 0.018, 0.012, 0.044, 0.036, 0.007,
]

const DISPLAY_SCALE: int = 2

# Fantasy water palette (matches visualizer.py)
const COL_BANK     := Color(0.68, 0.52, 0.28)
const COL_OUTLINE  := Color(0.02, 0.22, 0.36)
const COL_RIVER    := Color(0.18, 0.74, 0.88)
const COL_SHIMMER  := Color(0.78, 0.96, 1.00)
const COL_LAKE     := Color(0.10, 0.60, 0.80)
const COL_L_DEEP   := Color(0.02, 0.30, 0.55)
const COL_ROAD     := Color(0.82, 0.60, 0.28)
const COL_R_OUT    := Color(0.22, 0.14, 0.05)
const COL_R_DUST   := Color(0.97, 0.88, 0.65)


func build_map(data: Dictionary, W: int, H: int, seed: int) -> ImageTexture:
	var tilemap := _build_tilemap(data, W, H)
	var biome_colors := _parse_biome_colors(data)
	var shade := _load_shade(data, W, H)
	var height := _load_height(data, W, H, shade)

	var rgb := _bake_base_rgb(tilemap, shade, height, biome_colors, seed, W, H)
	_composite_water(rgb, data, tilemap, W, H)
	_composite_roads(rgb, data, W, H)

	var rgb_hd := _upscale_cripp(rgb, tilemap, W, H, DISPLAY_SCALE)
	var img := Image.create_from_data(W * DISPLAY_SCALE, H * DISPLAY_SCALE, false, Image.FORMAT_RGB8, rgb_hd)
	img.generate_mipmaps()
	return ImageTexture.create_from_image(img)


func _build_tilemap(data: Dictionary, W: int, H: int) -> PackedInt32Array:
	var flat := PackedInt32Array()
	flat.resize(W * H)
	var tilemap: Array = data.get("tilemap", [])
	for y in range(mini(tilemap.size(), H)):
		var row: Array = tilemap[y]
		for x in range(mini(row.size(), W)):
			flat[y * W + x] = clampi(int(row[x]), 0, 7)
	return flat


func _parse_biome_colors(data: Dictionary) -> PackedColorArray:
	var cmap: Dictionary = data.get("biome_colors", {})
	var out := PackedColorArray()
	var fallback := [
		"#90cc48", "#1e7018", "#c09850", "#4a6428",
		"#5878a2", "#e8c038", "#4c5864", "#c8e0f4",
	]
	for i in range(8):
		out.append(Color(cmap.get(str(i), fallback[i])))
	return out


func _load_shade(data: Dictionary, W: int, H: int) -> PackedFloat32Array:
	var raw: Array = data.get("shade_flat", [])
	var out := PackedFloat32Array()
	out.resize(W * H)
	if raw.size() == W * H:
		for i in range(W * H):
			out[i] = float(raw[i]) / 255.0
	else:
		for i in range(W * H):
			out[i] = 0.75
	return out


func _load_height(data: Dictionary, W: int, H: int, shade: PackedFloat32Array) -> PackedFloat32Array:
	var raw: Array = data.get("height_flat", [])
	var out := PackedFloat32Array()
	out.resize(W * H)
	if raw.size() == W * H:
		for i in range(W * H):
			out[i] = float(raw[i]) / 255.0
	else:
		for i in range(W * H):
			out[i] = shade[i]
	return out


func _bake_base_rgb(
	tilemap: PackedInt32Array,
	shade: PackedFloat32Array,
	height: PackedFloat32Array,
	biome_colors: PackedColorArray,
	seed: int,
	W: int,
	H: int,
) -> PackedByteArray:
	var n := W * H
	var rgb := PackedByteArray()
	rgb.resize(n * 3)

	# 1. Base biome colours
	for i in range(n):
		var bid: int = clampi(tilemap[i], 0, 7)
		var c: Color = biome_colors[bid]
		rgb[i * 3]     = int(c.r * 255.0)
		rgb[i * 3 + 1] = int(c.g * 255.0)
		rgb[i * 3 + 2] = int(c.b * 255.0)

	# 2. Hillshade + warm/cool elevation tint
	var h_min: float = 1.0
	var h_max: float = 0.0
	for i in range(n):
		h_min = minf(h_min, height[i])
		h_max = maxf(h_max, height[i])
	var h_span: float = maxf(h_max - h_min, 1e-6)

	for y in range(H):
		for x in range(W):
			var i: int = y * W + x
			var bi: int = i * 3
			var r: float = float(rgb[bi]) / 255.0
			var g: float = float(rgb[bi + 1]) / 255.0
			var b: float = float(rgb[bi + 2]) / 255.0
			r *= shade[i]
			g *= shade[i]
			b *= shade[i]
			var elev_n: float = (height[i] - h_min) / h_span
			var warm: float = (0.5 - elev_n) * 0.03
			r = clampf(r + warm, 0.0, 1.0)
			b = clampf(b - warm * 0.5, 0.0, 1.0)
			rgb[bi]     = int(r * 255.0)
			rgb[bi + 1] = int(g * 255.0)
			rgb[bi + 2] = int(b * 255.0)

	# 3. Biome-specific micro-texture
	var fnl := FastNoiseLite.new()
	fnl.seed = seed
	fnl.noise_type = FastNoiseLite.TYPE_SIMPLEX_SMOOTH
	fnl.frequency = 0.08
	fnl.fractal_octaves = 3
	for y in range(H):
		for x in range(W):
			var i: int = y * W + x
			var bid: int = clampi(tilemap[i], 0, 7)
			var amp: float = BIOME_TEX_AMP[bid]
			var nz: float = fnl.get_noise_2d(float(x), float(y))
			var bi: int = i * 3
			for c in range(3):
				var v: float = float(rgb[bi + c]) / 255.0
				v = clampf(v + nz * amp, 0.0, 1.0)
				rgb[bi + c] = int(v * 255.0)

	# 4. Saturation boost (+45 %)
	for i in range(n):
		var bi: int = i * 3
		var r: float = float(rgb[bi]) / 255.0
		var g: float = float(rgb[bi + 1]) / 255.0
		var b: float = float(rgb[bi + 2]) / 255.0
		var gray: float = (r + g + b) / 3.0
		r = clampf(gray + (r - gray) * 1.45, 0.0, 1.0)
		g = clampf(gray + (g - gray) * 1.45, 0.0, 1.0)
		b = clampf(gray + (b - gray) * 1.45, 0.0, 1.0)
		rgb[bi]     = int(r * 255.0)
		rgb[bi + 1] = int(g * 255.0)
		rgb[bi + 2] = int(b * 255.0)

	# 5. Biome-edge darkening halo
	var edge := PackedFloat32Array()
	edge.resize(n)
	for y in range(H):
		for x in range(W):
			var i: int = y * W + x
			var b0: int = tilemap[i]
			var e: float = 0.0
			if x > 0 and tilemap[i - 1] != b0: e = 1.0
			if x < W - 1 and tilemap[i + 1] != b0: e = 1.0
			if y > 0 and tilemap[i - W] != b0: e = 1.0
			if y < H - 1 and tilemap[i + W] != b0: e = 1.0
			edge[i] = e
	edge = _blur_f32(edge, W, H, 2, 3)
	for i in range(n):
		var f: float = 1.0 - edge[i] * 0.45
		rgb[i * 3]     = int(clampf(float(rgb[i * 3]) * f, 0.0, 255.0))
		rgb[i * 3 + 1] = int(clampf(float(rgb[i * 3 + 1]) * f, 0.0, 255.0))
		rgb[i * 3 + 2] = int(clampf(float(rgb[i * 3 + 2]) * f, 0.0, 255.0))

	# 6. Vignette
	var cx: float = W * 0.5
	var cy: float = H * 0.5
	var max_d: float = sqrt(cx * cx + cy * cy)
	for y in range(H):
		for x in range(W):
			var i: int = y * W + x
			var d: float = sqrt((x - cx) * (x - cx) + (y - cy) * (y - cy)) / max_d
			var vig: float = clampf(0.90 + 0.10 * (1.0 - d), 0.90, 1.0)
			rgb[i * 3]     = int(float(rgb[i * 3]) * vig)
			rgb[i * 3 + 1] = int(float(rgb[i * 3 + 1]) * vig)
			rgb[i * 3 + 2] = int(float(rgb[i * 3 + 2]) * vig)

	return rgb


func _composite_water(rgb: PackedByteArray, data: Dictionary, tilemap: PackedInt32Array, W: int, H: int) -> void:
	var riv := _mask_from_json(data.get("river_mask_flat", []), W, H)
	var lake := _mask_from_json(data.get("lake_mask_flat", []), W, H)
	if _mask_empty(riv) and _mask_empty(lake):
		return

	var river_only := _mask_and_not(riv, lake)
	if not _mask_empty(river_only):
		var river_r := _dilate(river_only, W, H, 1)
		_blend_layer(rgb, W, H, _blur_mask(river_r, W, H, 5, 4), COL_BANK, 0.10, 0.55, 0.80, 0.22)
		_blend_layer(rgb, W, H, _blur_mask(_dilate(river_r, W, H, 2), W, H, 2, 3), COL_BANK, 0.68, 0.52, 0.28, 0.65)
		_blend_layer(rgb, W, H, _blur_mask(_dilate(river_r, W, H, 1), W, H, 1, 2), COL_OUTLINE, 0.02, 0.22, 0.36, 0.88)
		_blend_layer(rgb, W, H, _blur_mask(river_r, W, H, 1, 2), COL_RIVER, 0.18, 0.74, 0.88, 0.97)
		_blend_layer(rgb, W, H, _blur_mask(river_r, W, H, 1, 1), COL_SHIMMER, 0.78, 0.96, 1.00, 0.42)

	if not _mask_empty(lake):
		var lake_f := _fill_holes(lake, W, H)
		_blend_layer(rgb, W, H, _blur_mask(_dilate(lake_f, W, H, 3), W, H, 2, 3), COL_BANK, 0.68, 0.52, 0.28, 0.60)
		_blend_layer(rgb, W, H, _blur_mask(_dilate(lake_f, W, H, 2), W, H, 2, 2), COL_OUTLINE, 0.02, 0.22, 0.36, 0.92)
		var l_fill := _blur_mask(lake_f, W, H, 1, 2)
		_blend_layer(rgb, W, H, l_fill, COL_LAKE, 0.10, 0.60, 0.80, 0.97)
		var depth := _lake_depth(lake_f, W, H)
		depth = _blur_f32(depth, W, H, 4, 3)
		_blend_layer_f(rgb, W, H, depth, COL_L_DEEP, 0.45)
		var shimmer := _blur_mask(lake_f, W, H, 3, 2)
		for i in range(W * H):
			shimmer[i] = clampf(l_fill[i] - shimmer[i] * 0.8, 0.0, 1.0)
		_blend_layer(rgb, W, H, shimmer, COL_SHIMMER, 0.80, 0.96, 1.00, 0.55)


func _composite_roads(rgb: PackedByteArray, data: Dictionary, W: int, H: int) -> void:
	var road := _mask_from_json(data.get("road_mask_flat", []), W, H)
	if _mask_empty(road):
		return
	_blend_layer(rgb, W, H, _blur_mask(_dilate(road, W, H, 1), W, H, 1, 2), COL_R_OUT, 0.22, 0.14, 0.05, 0.50)
	_blend_layer(rgb, W, H, _blur_mask(road, W, H, 1, 2), COL_ROAD, 0.82, 0.60, 0.28, 0.52)
	_blend_layer(rgb, W, H, _blur_mask(road, W, H, 1, 1), COL_R_DUST, 0.97, 0.88, 0.65, 0.18)


func _upscale_cripp(rgb: PackedByteArray, tilemap: PackedInt32Array, W: int, H: int, scale: int) -> PackedByteArray:
	var W2: int = W * scale
	var H2: int = H * scale
	var n2: int = W2 * H2
	var out := PackedByteArray()
	out.resize(n2 * 3)

	# Nearest 2× upscale
	for y in range(H):
		for x in range(W):
			var si: int = (y * W + x) * 3
			for dy in range(scale):
				for dx in range(scale):
					var oy: int = y * scale + dy
					var ox: int = x * scale + dx
					var di: int = (oy * W2 + ox) * 3
					out[di]     = rgb[si]
					out[di + 1] = rgb[si + 1]
					out[di + 2] = rgb[si + 2]

	# Tilemap upscale for boundary detection
	var tm2 := PackedInt32Array()
	tm2.resize(n2)
	for y in range(H):
		for x in range(W):
			var v: int = tilemap[y * W + x]
			for dy in range(scale):
				for dx in range(scale):
					tm2[(y * scale + dy) * W2 + x * scale + dx] = v

	# Boundary-only AA (σ≈0.7 → radius 1, 2 passes)
	var bnd := PackedFloat32Array()
	bnd.resize(n2)
	for y in range(H2):
		for x in range(W2):
			var i: int = y * W2 + x
			var b0: int = tm2[i]
			var e: float = 0.0
			if x > 0 and tm2[i - 1] != b0: e = 1.0
			if x < W2 - 1 and tm2[i + 1] != b0: e = 1.0
			if y > 0 and tm2[i - W2] != b0: e = 1.0
			if y < H2 - 1 and tm2[i + W2] != b0: e = 1.0
			bnd[i] = e

	for c in range(3):
		var plane := PackedFloat32Array()
		plane.resize(n2)
		for i in range(n2):
			plane[i] = float(out[i * 3 + c]) / 255.0
		var blur := _blur_f32(plane, W2, H2, 1, 2)
		for i in range(n2):
			if bnd[i] > 0.1:
				out[i * 3 + c] = int(clampf(blur[i], 0.0, 1.0) * 255.0)

	return out


# ── Mask utilities ─────────────────────────────────────────────────────────────

func _mask_from_json(raw: Array, W: int, H: int) -> PackedByteArray:
	var m := PackedByteArray()
	m.resize(W * H)
	for i in range(W * H):
		m[i] = 0
	var n: int = mini(raw.size(), W * H)
	for i in range(n):
		m[i] = 1 if int(raw[i]) > 0 else 0
	return m


func _mask_empty(m: PackedByteArray) -> bool:
	for i in range(m.size()):
		if m[i] != 0:
			return false
	return true


func _mask_and_not(a: PackedByteArray, b: PackedByteArray) -> PackedByteArray:
	var o := a.duplicate()
	for i in range(mini(o.size(), b.size())):
		if b[i] != 0:
			o[i] = 0
	return o


func _dilate(mask: PackedByteArray, W: int, H: int, passes: int) -> PackedByteArray:
	var cur := mask.duplicate()
	for _p in passes:
		var nxt := cur.duplicate()
		for y in range(H):
			for x in range(W):
				var i: int = y * W + x
				if cur[i] != 0:
					continue
				var touch: bool = false
				for dy in range(-1, 2):
					for dx in range(-1, 2):
						if dx == 0 and dy == 0:
							continue
						var nx: int = x + dx
						var ny: int = y + dy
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


func _fill_holes(mask: PackedByteArray, W: int, H: int) -> PackedByteArray:
	# Flood-fill exterior from borders, then invert.
	var outside := PackedByteArray()
	outside.resize(W * H)
	for i in range(W * H):
		outside[i] = 0
	var stack: Array[int] = []
	for x in range(W):
		if mask[x] == 0:
			stack.append(x)
		var bi: int = (H - 1) * W + x
		if mask[bi] == 0:
			stack.append(bi)
	for y in range(H):
		var li: int = y * W
		var ri: int = y * W + W - 1
		if mask[li] == 0:
			stack.append(li)
		if mask[ri] == 0:
			stack.append(ri)
	while stack.size() > 0:
		var i: int = stack.pop_back()
		if outside[i] != 0:
			continue
		if mask[i] != 0:
			continue
		outside[i] = 1
		var x: int = i % W
		var y: int = i / W
		if x > 0:
			stack.append(i - 1)
		if x < W - 1:
			stack.append(i + 1)
		if y > 0:
			stack.append(i - W)
		if y < H - 1:
			stack.append(i + W)
	var filled := mask.duplicate()
	for i in range(W * H):
		if mask[i] == 0 and outside[i] == 0:
			filled[i] = 1
	return filled


func _lake_depth(lake: PackedByteArray, W: int, H: int) -> PackedFloat32Array:
	var dist := PackedFloat32Array()
	dist.resize(W * H)
	const INF: float = 1e6
	for i in range(W * H):
		dist[i] = INF if lake[i] != 0 else 0.0
	# Chamfer forward/backward (approx EDT)
	for y in range(H):
		for x in range(W):
			var i: int = y * W + x
			if lake[i] == 0:
				continue
			var best: float = dist[i]
			if x > 0:
				best = minf(best, dist[i - 1] + 1.0)
			if y > 0:
				best = minf(best, dist[i - W] + 1.0)
			if x > 0 and y > 0:
				best = minf(best, dist[i - W - 1] + 1.414)
			dist[i] = best
	for y in range(H - 1, -1, -1):
		for x in range(W - 1, -1, -1):
			var i: int = y * W + x
			if lake[i] == 0:
				continue
			var best: float = dist[i]
			if x < W - 1:
				best = minf(best, dist[i + 1] + 1.0)
			if y < H - 1:
				best = minf(best, dist[i + W] + 1.0)
			if x < W - 1 and y < H - 1:
				best = minf(best, dist[i + W + 1] + 1.414)
			dist[i] = best
	var d_max: float = 1.0
	for i in range(W * H):
		if lake[i] != 0 and dist[i] < INF:
			d_max = maxf(d_max, dist[i])
	for i in range(W * H):
		if lake[i] == 0:
			dist[i] = 0.0
		else:
			dist[i] = clampf(dist[i] / d_max, 0.0, 1.0)
	return dist


func _blur_mask(mask: PackedByteArray, W: int, H: int, radius: int, passes: int) -> PackedFloat32Array:
	var f := PackedFloat32Array()
	f.resize(W * H)
	for i in range(W * H):
		f[i] = 1.0 if mask[i] != 0 else 0.0
	return _blur_f32(f, W, H, radius, passes)


func _blur_f32(src: PackedFloat32Array, W: int, H: int, radius: int, passes: int) -> PackedFloat32Array:
	var cur := src
	for _p in passes:
		cur = _box_blur_pass(cur, W, H, radius)
	return cur


func _box_blur_pass(src: PackedFloat32Array, W: int, H: int, radius: int) -> PackedFloat32Array:
	var tmp := PackedFloat32Array()
	tmp.resize(W * H)
	var out := PackedFloat32Array()
	out.resize(W * H)
	# Horizontal
	for y in range(H):
		for x in range(W):
			var s: float = 0.0
			var cnt: int = 0
			for dx in range(-radius, radius + 1):
				var nx: int = clampi(x + dx, 0, W - 1)
				s += src[y * W + nx]
				cnt += 1
			tmp[y * W + x] = s / float(cnt)
	# Vertical
	for y in range(H):
		for x in range(W):
			var s: float = 0.0
			var cnt: int = 0
			for dy in range(-radius, radius + 1):
				var ny: int = clampi(y + dy, 0, H - 1)
				s += tmp[ny * W + x]
				cnt += 1
			out[y * W + x] = s / float(cnt)
	return out


func _blend_layer(
	rgb: PackedByteArray,
	W: int,
	H: int,
	alpha: PackedFloat32Array,
	_c: Color,
	r: float,
	g: float,
	b: float,
	peak: float,
) -> void:
	for i in range(W * H):
		var a: float = clampf(alpha[i] * peak, 0.0, 1.0)
		if a < 0.001:
			continue
		var bi: int = i * 3
		var dr: float = float(rgb[bi]) / 255.0
		var dg: float = float(rgb[bi + 1]) / 255.0
		var db: float = float(rgb[bi + 2]) / 255.0
		rgb[bi]     = int(lerpf(dr, r, a) * 255.0)
		rgb[bi + 1] = int(lerpf(dg, g, a) * 255.0)
		rgb[bi + 2] = int(lerpf(db, b, a) * 255.0)


func _blend_layer_f(rgb: PackedByteArray, W: int, H: int, factor: PackedFloat32Array, col: Color, peak: float) -> void:
	_blend_layer(rgb, W, H, factor, col, col.r, col.g, col.b, peak)


# ── Layered export (experimental — not used by stable world_controller) ───────

func build_layer_pack(data: Dictionary, W: int, H: int, seed: int) -> Dictionary:
	"""
	Returns Dictionary with ImageTextures for optional multi-layer rendering:
	  terrain, height, biome_id, noise, water_fill, water_depth, water_bank,
	  water_glow, roads
	"""
	var tilemap := _build_tilemap(data, W, H)
	var biome_colors := _parse_biome_colors(data)
	var shade := _load_shade(data, W, H)
	var height := _load_height(data, W, H, shade)

	var rgb := _bake_base_rgb(tilemap, shade, height, biome_colors, seed, W, H)
	var rgb_hd := _upscale_cripp(rgb, tilemap, W, H, DISPLAY_SCALE)

	var W2: int = W * DISPLAY_SCALE
	var H2: int = H * DISPLAY_SCALE

	# Height + biome id at HD resolution
	var height_hd := _upscale_f32_bilinear(height, W, H, DISPLAY_SCALE)
	var biome_id := PackedByteArray()
	biome_id.resize(W * H)
	for i in range(W * H):
		biome_id[i] = clampi(tilemap[i], 0, 7)
	var biome_hd := _upscale_u8_nearest(biome_id, W, H, DISPLAY_SCALE)

	var fnl := FastNoiseLite.new()
	fnl.seed = seed
	fnl.noise_type = FastNoiseLite.TYPE_SIMPLEX_SMOOTH
	fnl.frequency = 0.07
	fnl.fractal_octaves = 3
	var noise_img := Image.create(256, 256, false, Image.FORMAT_R8)
	for j in range(256):
		for i in range(256):
			var nv: float = fnl.get_noise_2d(float(i), float(j)) * 0.5 + 0.5
			noise_img.set_pixel(i, j, Color(nv, nv, nv, 1.0))
	noise_img.generate_mipmaps()

	var water := _build_water_mask_pack(data, W, H)
	var roads := _build_road_mask_pack(data, W, H)

	return {
		"display_scale": DISPLAY_SCALE,
		"terrain_tex": _tex_rgb8(rgb_hd, W2, H2),
		"height_tex": _tex_r8(height_hd, W2, H2),
		"biome_id_tex": _tex_u8(biome_hd, W2, H2),
		"noise_tex": ImageTexture.create_from_image(noise_img),
		"water_fill_tex": _tex_r8(water["fill"], W2, H2),
		"water_depth_tex": _tex_r8(water["depth"], W2, H2),
		"water_bank_tex": _tex_r8(water["bank"], W2, H2),
		"water_glow_tex": _tex_r8(water["glow"], W2, H2),
		"roads_tex": _tex_rgba_pixels(roads["pixels"], W2, H2) if roads["has"] else null,
		"has_water": water["has"],
		"has_roads": roads["has"],
	}


func _build_water_mask_pack(data: Dictionary, W: int, H: int) -> Dictionary:
	"""Multi-pass water masks (glow / bank / fill / depth) matching _composite_water."""
	var riv := _mask_from_json(data.get("river_mask_flat", []), W, H)
	var lake := _mask_from_json(data.get("lake_mask_flat", []), W, H)
	var n: int = W * H
	var empty := {
		"has": false,
		"fill": _zeros_f32(n),
		"depth": _zeros_f32(n),
		"bank": _zeros_f32(n),
		"glow": _zeros_f32(n),
	}
	if _mask_empty(riv) and _mask_empty(lake):
		return empty

	var fill_f := _zeros_f32(n)
	var bank_f := _zeros_f32(n)
	var glow_f := _zeros_f32(n)
	var depth_f := _zeros_f32(n)

	var river_only := _mask_and_not(riv, lake)
	if not _mask_empty(river_only):
		var river_r := _dilate(river_only, W, H, 1)
		_merge_max_f32(glow_f, _blur_mask(_dilate(river_r, W, H, 5), W, H, 5, 4), n)
		_merge_max_f32(bank_f, _blur_mask(_dilate(river_r, W, H, 2), W, H, 2, 3), n)
		_merge_max_f32(fill_f, _blur_mask(river_r, W, H, 1, 2), n)
		_merge_max_f32(depth_f, _blur_mask(river_r, W, H, 1, 1), n)

	if not _mask_empty(lake):
		var lake_f := _fill_holes(lake, W, H)
		_merge_max_f32(bank_f, _blur_mask(_dilate(lake_f, W, H, 3), W, H, 2, 3), n)
		var l_fill := _blur_mask(lake_f, W, H, 1, 2)
		_merge_max_f32(fill_f, l_fill, n)
		var l_depth := _lake_depth(lake_f, W, H)
		l_depth = _blur_f32(l_depth, W, H, 4, 3)
		_merge_max_f32(depth_f, l_depth, n)
		var shimmer := _blur_mask(lake_f, W, H, 3, 2)
		for i in range(n):
			var s: float = clampf(l_fill[i] - shimmer[i] * 0.8, 0.0, 1.0)
			glow_f[i] = maxf(glow_f[i], s)

	depth_f = _blur_f32(depth_f, W, H, 2, 2)

	var sc: int = DISPLAY_SCALE
	return {
		"has": true,
		"fill": _upscale_f32_bilinear(fill_f, W, H, sc),
		"depth": _upscale_f32_bilinear(depth_f, W, H, sc),
		"bank": _upscale_f32_bilinear(bank_f, W, H, sc),
		"glow": _upscale_f32_bilinear(glow_f, W, H, sc),
	}


func _merge_max_f32(dst: PackedFloat32Array, src: PackedFloat32Array, n: int) -> void:
	for i in range(n):
		dst[i] = maxf(dst[i], src[i])


func _water_depth_from_fill(fill: PackedByteArray, W: int, H: int) -> PackedFloat32Array:
	return _lake_depth(fill, W, H)


func _build_road_mask_pack(data: Dictionary, W: int, H: int) -> Dictionary:
	var road := _mask_from_json(data.get("road_mask_flat", []), W, H)
	var W2: int = W * DISPLAY_SCALE
	var H2: int = H * DISPLAY_SCALE
	var n2: int = W2 * H2
	var px := PackedByteArray()
	px.resize(n2 * 4)
	if _mask_empty(road):
		return {"has": false, "pixels": px}

	var outline := _blur_mask(_dilate(road, W, H, 1), W, H, 1, 2)
	var fill := _blur_mask(road, W, H, 1, 2)
	var dust := _blur_mask(road, W, H, 1, 1)
	outline = _upscale_f32_bilinear(outline, W, H, DISPLAY_SCALE)
	fill = _upscale_f32_bilinear(fill, W, H, DISPLAY_SCALE)
	dust = _upscale_f32_bilinear(dust, W, H, DISPLAY_SCALE)
	for i in range(n2):
		var ao: float = clampf(outline[i] * 0.50, 0.0, 1.0)
		var af: float = clampf(fill[i] * 0.52, 0.0, 1.0)
		var ad: float = clampf(dust[i] * 0.18, 0.0, 1.0)
		var r: float = lerpf(lerpf(0.22, 0.82, af), 0.97, ad)
		var g: float = lerpf(lerpf(0.14, 0.60, af), 0.88, ad)
		var b: float = lerpf(lerpf(0.05, 0.28, af), 0.65, ad)
		var a: float = clampf(maxf(ao, maxf(af, ad)), 0.0, 1.0)
		var idx: int = i * 4
		px[idx]     = int(r * a * 255.0)
		px[idx + 1] = int(g * a * 255.0)
		px[idx + 2] = int(b * a * 255.0)
		px[idx + 3] = int(a * 255.0)
	return {"has": true, "pixels": px}


func _zeros_f32(n: int) -> PackedFloat32Array:
	var z := PackedFloat32Array()
	z.resize(n)
	return z


func _upscale_f32_bilinear(src: PackedFloat32Array, W: int, H: int, scale: int) -> PackedFloat32Array:
	var W2: int = W * scale
	var H2: int = H * scale
	var out := PackedFloat32Array()
	out.resize(W2 * H2)
	for y2 in range(H2):
		var fy: float = (float(y2) + 0.5) / float(scale) - 0.5
		var y0: int = clampi(int(floor(fy)), 0, H - 1)
		var y1: int = clampi(y0 + 1, 0, H - 1)
		var ty: float = fy - float(y0)
		for x2 in range(W2):
			var fx: float = (float(x2) + 0.5) / float(scale) - 0.5
			var x0: int = clampi(int(floor(fx)), 0, W - 1)
			var x1: int = clampi(x0 + 1, 0, W - 1)
			var tx: float = fx - float(x0)
			var v00: float = src[y0 * W + x0]
			var v10: float = src[y0 * W + x1]
			var v01: float = src[y1 * W + x0]
			var v11: float = src[y1 * W + x1]
			var v0: float = lerpf(v00, v10, tx)
			var v1: float = lerpf(v01, v11, tx)
			out[y2 * W2 + x2] = lerpf(v0, v1, ty)
	return out


func _upscale_u8_nearest(src: PackedByteArray, W: int, H: int, scale: int) -> PackedByteArray:
	var W2: int = W * scale
	var H2: int = H * scale
	var out := PackedByteArray()
	out.resize(W2 * H2)
	for y in range(H):
		for x in range(W):
			var v: int = src[y * W + x]
			for dy in range(scale):
				for dx in range(scale):
					out[(y * scale + dy) * W2 + x * scale + dx] = v
	return out


func _tex_rgb8(px: PackedByteArray, W: int, H: int) -> ImageTexture:
	var img := Image.create_from_data(W, H, false, Image.FORMAT_RGB8, px)
	img.generate_mipmaps()
	return ImageTexture.create_from_image(img)


func _tex_r8(data: PackedFloat32Array, W: int, H: int) -> ImageTexture:
	var px := PackedByteArray()
	px.resize(W * H)
	for i in range(W * H):
		px[i] = int(clampf(data[i], 0.0, 1.0) * 255.0)
	return _tex_u8(px, W, H)


func _tex_u8(px: PackedByteArray, W: int, H: int) -> ImageTexture:
	var img := Image.create_from_data(W, H, false, Image.FORMAT_R8, px)
	return ImageTexture.create_from_image(img)


func _tex_rgba_pixels(px: PackedByteArray, W: int, H: int) -> ImageTexture:
	var img := Image.create_from_data(W, H, false, Image.FORMAT_RGBA8, px)
	return ImageTexture.create_from_image(img)
