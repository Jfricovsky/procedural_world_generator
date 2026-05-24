// water.gdshader — V4 premium fantasy water (nearest sprite + shader depth/flow).
shader_type canvas_item;
render_mode blend_mix;

uniform float flow_speed    : hint_range(0.0, 0.12) = 0.032;
uniform float wave_strength : hint_range(0.0, 0.15) = 0.030;
uniform float highlight     : hint_range(0.0, 0.35) = 0.14;
uniform float foam_strength : hint_range(0.0, 0.5)  = 0.12;

bool is_sand(vec3 c) {
	return c.r > 0.68 && c.g > 0.55 && c.b < 0.50;
}

bool is_rim(vec3 c) {
	return c.r < 0.14 && c.g < 0.42 && c.b > 0.38;
}

bool is_water(vec3 c) {
	return c.b > 0.62 && c.g > 0.40 && !is_sand(c) && !is_rim(c);
}

float water_depth(vec2 uv, vec2 px) {
	float d = 0.0;
	if (is_water(texture(TEXTURE, uv + vec2( px.x, 0.0)).rgb)) d += 1.0;
	if (is_water(texture(TEXTURE, uv - vec2( px.x, 0.0)).rgb)) d += 1.0;
	if (is_water(texture(TEXTURE, uv + vec2(0.0,  px.y)).rgb)) d += 1.0;
	if (is_water(texture(TEXTURE, uv - vec2(0.0,  px.y)).rgb)) d += 1.0;
	return clamp(d / 4.0, 0.0, 1.0);
}

void fragment() {
	vec4 tex = texture(TEXTURE, UV);
	if (tex.a < 0.5) {
		COLOR = vec4(0.0);
		return;
	}

	vec3 col = tex.rgb;
	vec2 px = TEXTURE_PIXEL_SIZE;

	if (is_sand(col)) {
		// Warm bank with subtle light from water side.
		float wet = 0.0;
		if (is_water(texture(TEXTURE, UV + vec2( px.x, 0.0)).rgb)) wet += 0.25;
		if (is_water(texture(TEXTURE, UV - vec2( px.x, 0.0)).rgb)) wet += 0.25;
		if (is_water(texture(TEXTURE, UV + vec2(0.0,  px.y)).rgb)) wet += 0.25;
		if (is_water(texture(TEXTURE, UV - vec2(0.0,  px.y)).rgb)) wet += 0.25;
		col = mix(col, vec3(0.78, 0.70, 0.48), wet * 0.35);
		COLOR = vec4(col, tex.a);
		return;
	}

	if (is_rim(col)) {
		COLOR = vec4(col * 0.92, tex.a);
		return;
	}

	if (!is_water(col)) {
		COLOR = tex;
		return;
	}

	float depth = water_depth(UV, px);
	vec3 deep = vec3(0.04, 0.38, 0.58);
	vec3 mid = vec3(0.12, 0.62, 0.82);
	vec3 bright = vec3(0.28, 0.82, 0.96);
	col = mix(deep, mid, smoothstep(0.0, 0.55, depth));
	col = mix(col, bright, smoothstep(0.55, 1.0, depth) * 0.65);

	vec2 flow = vec2(TIME * flow_speed, TIME * flow_speed * 0.68);
	float wave = sin((UV.x + UV.y) * 16.0 + flow.x * 28.0)
			   * cos((UV.x - UV.y) * 12.0 - flow.y * 20.0 + TIME * 0.85);
	col += vec3(0.02, 0.07, 0.09) * wave * wave_strength;
	col += vec3(0.12, 0.18, 0.14) * depth * highlight;

	// Foam where open water meets rim or sand (opaque neighbours only).
	float foam = 0.0;
	vec3 n;
	n = texture(TEXTURE, UV + vec2(px.x, 0.0)).rgb;
	if (is_sand(n) || is_rim(n)) foam = 1.0;
	n = texture(TEXTURE, UV - vec2(px.x, 0.0)).rgb;
	if (is_sand(n) || is_rim(n)) foam = 1.0;
	n = texture(TEXTURE, UV + vec2(0.0, px.y)).rgb;
	if (is_sand(n) || is_rim(n)) foam = 1.0;
	n = texture(TEXTURE, UV - vec2(0.0, px.y)).rgb;
	if (is_sand(n) || is_rim(n)) foam = 1.0;
	col = mix(col, vec3(0.90, 0.97, 1.0), foam * foam_strength * (1.0 - depth * 0.5));

	COLOR = vec4(clamp(col, vec3(0.0), vec3(1.0)), tex.a);
}
