// terrain_art.gdshader — V6 layered map: painted detail + height atmosphere on HD terrain.
shader_type canvas_item;
render_mode blend_mix;

uniform sampler2D height_tex   : hint_default_white, filter_linear, repeat_disable;
uniform sampler2D biome_id_tex : hint_default_white, filter_nearest, repeat_disable;
uniform sampler2D noise_tex    : hint_default_white, filter_linear_mipmap, repeat_enable;

uniform float detail_strength : hint_range(0.0, 0.2)  = 0.055;
uniform float detail_scale    : hint_range(1.0, 24.0) = 8.0;
uniform float valley_haze     : hint_range(0.0, 0.35) = 0.14;
uniform float peak_glow       : hint_range(0.0, 0.35) = 0.12;
uniform float edge_soft       : hint_range(0.0, 0.5)  = 0.18;
uniform float warmth          : hint_range(0.0, 0.15) = 0.04;

void fragment() {
	vec3 base = texture(TEXTURE, UV).rgb;
	vec2 px = TEXTURE_PIXEL_SIZE;

	// Extra softening at biome boundaries (shader-domain, not tile cracks).
	vec3 c0 = texture(TEXTURE, UV).rgb;
	vec3 c1 = texture(TEXTURE, UV + vec2(px.x * 1.5, 0.0)).rgb;
	vec3 c2 = texture(TEXTURE, UV - vec2(px.x * 1.5, 0.0)).rgb;
	vec3 c3 = texture(TEXTURE, UV + vec2(0.0, px.y * 1.5)).rgb;
	vec3 c4 = texture(TEXTURE, UV - vec2(0.0, px.y * 1.5)).rgb;
	float edge = length(c1 - c2) + length(c3 - c4);
	float soft = smoothstep(0.02, 0.18, edge);
	vec3 avg = (c1 + c2 + c3 + c4) * 0.25;
	base = mix(base, avg, soft * edge_soft);

	// Biome-tuned organic detail (meadow/forest/hills — not snow/water).
	float bid = floor(texture(biome_id_tex, UV).r * 255.0 + 0.5);
	float nz1 = texture(noise_tex, UV * detail_scale).r;
	float nz2 = texture(noise_tex, UV * detail_scale * 1.7 + 0.3).r;
	float detail = (nz1 + nz2) * 0.5 - 0.5;
	float meadow = 1.0 - smoothstep(0.2, 0.8, abs(bid - 0.0));
	float forest = 1.0 - smoothstep(0.2, 0.8, abs(bid - 1.0));
	float hills  = 1.0 - smoothstep(0.2, 0.8, abs(bid - 2.0));
	float desert = 1.0 - smoothstep(0.2, 0.8, abs(bid - 5.0));
	float mask = clamp(meadow * 1.0 + forest * 0.9 + hills * 0.5 + desert * 0.7, 0.0, 1.0);
	base *= 1.0 + detail * detail_strength * mask;

	// Height atmosphere — valley haze, peak sunlight.
	float h = texture(height_tex, UV).r;
	float valleys = 1.0 - smoothstep(0.22, 0.48, h);
	float peaks = smoothstep(0.62, 0.92, h);
	vec3 haze_col = vec3(0.72, 0.80, 0.92);
	vec3 peak_col = vec3(1.08, 1.04, 0.98);
	base = mix(base, haze_col, valleys * valley_haze);
	base = mix(base, peak_col, peaks * peak_glow);

	base = mix(base, base * vec3(1.03, 1.01, 0.97), warmth);
	COLOR = vec4(clamp(base, vec3(0.0), vec3(1.2)), 1.0);
}
