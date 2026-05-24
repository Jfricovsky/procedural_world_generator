// terrain.gdshader — V4 artistic fantasy map: painted biomes, height drama, cohesive tone.
shader_type canvas_item;
render_mode blend_mix;

uniform sampler2D shade_tex    : hint_default_white, filter_nearest, repeat_disable;
uniform sampler2D height_tex   : hint_default_white, filter_nearest, repeat_disable;
uniform sampler2D biome_id_tex : hint_default_white, filter_nearest, repeat_disable;
uniform sampler2D noise_tex    : hint_default_white, filter_linear_mipmap, repeat_enable;

uniform float shade_floor      : hint_range(0.0, 1.0) = 0.20;
uniform float shade_strength   : hint_range(0.0, 1.5) = 0.62;
uniform float height_influence : hint_range(0.0, 1.0) = 0.55;
uniform float noise_strength   : hint_range(0.0, 0.15) = 0.028;
uniform float noise_scale      : hint_range(0.5, 32.0) = 3.2;
uniform float biome_soft       : hint_range(0.0, 1.0) = 0.58;
uniform float edge_strength    : hint_range(0.0, 0.5) = 0.16;
uniform float peak_boost       : hint_range(0.0, 0.4)  = 0.14;
uniform float valley_dim       : hint_range(0.0, 0.35) = 0.09;
uniform float cliff_strength   : hint_range(0.0, 0.4)  = 0.12;
uniform float snow_blend       : hint_range(0.0, 0.85) = 0.40;
uniform float snow_height      : hint_range(0.0, 1.0)  = 0.76;
uniform float warmth           : hint_range(0.0, 0.2)  = 0.05;
uniform float saturation       : hint_range(0.5, 1.5) = 0.94;

vec3 sample_c(vec2 uv) {
	return texture(TEXTURE, uv).rgb;
}

vec3 paint_blend(vec2 uv, vec2 px) {
	vec3 c0 = sample_c(uv);
	vec3 c1 = sample_c(uv + vec2( px.x * 2.2, 0.0));
	vec3 c2 = sample_c(uv - vec2( px.x * 2.2, 0.0));
	vec3 c3 = sample_c(uv + vec2(0.0,  px.y * 2.2));
	vec3 c4 = sample_c(uv - vec2(0.0,  px.y * 2.2));
	vec3 c5 = sample_c(uv + vec2( px.x,  px.y));
	vec3 c6 = sample_c(uv + vec2(-px.x,  px.y));
	vec3 c7 = sample_c(uv + vec2( px.x, -px.y));
	vec3 c8 = sample_c(uv + vec2(-px.x, -px.y));

	float grad = length(c1 - c2) + length(c3 - c4);
	float edge = smoothstep(0.03, 0.20, grad);
	vec3 wide = (c0 * 2.0 + c1 + c2 + c3 + c4 + c5 + c6 + c7 + c8) / 10.0;
	return mix(c0, wide, biome_soft * (0.45 + edge * 0.55));
}

vec3 tone_map(vec3 col) {
	float l = dot(col, vec3(0.299, 0.587, 0.114));
	col = mix(vec3(l), col, saturation);
	return mix(col, col * vec3(1.03, 1.01, 0.97), warmth);
}

void fragment() {
	vec2 px = TEXTURE_PIXEL_SIZE;
	vec3 base = paint_blend(UV, px);

	float hill = texture(shade_tex, UV).r;
	float h = texture(height_tex, UV).r;
	float elev = mix(hill, h, height_influence);
	float shade = shade_floor + elev * shade_strength;

	float peaks = smoothstep(0.55, 0.90, h);
	float valleys = 1.0 - smoothstep(0.22, 0.48, h);
	shade *= 1.0 + peaks * peak_boost;
	shade *= 1.0 - valleys * valley_dim;

	// Cliff feel — darken where height changes sharply.
	float h_l = texture(height_tex, UV - vec2(px.x, 0.0)).r;
	float h_r = texture(height_tex, UV + vec2(px.x, 0.0)).r;
	float h_u = texture(height_tex, UV - vec2(0.0, px.y)).r;
	float h_d = texture(height_tex, UV + vec2(0.0, px.y)).r;
	float slope = abs(h - h_l) + abs(h - h_r) + abs(h - h_u) + abs(h - h_d);
	shade *= 1.0 - clamp(slope * 3.5, 0.0, 1.0) * cliff_strength;

	// Gentle within-biome luminance variation (large scale, not speckle).
	float nz = texture(noise_tex, UV * noise_scale).r;
	base *= 1.0 + (nz - 0.5) * noise_strength;

	float bid = floor(texture(biome_id_tex, UV).r * 255.0 + 0.5);
	vec3 snow_col = vec3(0.96, 0.98, 1.02);
	float high_snow = smoothstep(snow_height, 0.94, h) * peaks;
	float biome_snow = step(5.9, bid);
	float snow_mask = clamp(high_snow * 0.82 + biome_snow * 0.48, 0.0, 1.0);
	base = mix(base, snow_col, snow_blend * snow_mask);

	float grad_h = length(sample_c(UV + vec2(px.x, 0.0)) - sample_c(UV - vec2(px.x, 0.0)));
	float grad_v = length(sample_c(UV + vec2(0.0, px.y)) - sample_c(UV - vec2(0.0, px.y)));
	float edge_dark = 1.0 - clamp((grad_h + grad_v) * 0.85, 0.0, 1.0) * edge_strength;

	COLOR = vec4(tone_map(clamp(base * shade * edge_dark, vec3(0.0), vec3(1.0))), 1.0);
}
