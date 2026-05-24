// water_art.gdshader — V6 fantasy water: glow, banks, depth, flow (mask-driven layers).
shader_type canvas_item;
render_mode blend_mix;

uniform sampler2D fill_tex  : hint_default_white, filter_linear, repeat_disable;
uniform sampler2D depth_tex : hint_default_white, filter_linear, repeat_disable;
uniform sampler2D bank_tex  : hint_default_white, filter_linear, repeat_disable;
uniform sampler2D glow_tex  : hint_default_white, filter_linear, repeat_disable;

uniform float flow_speed    : hint_range(0.0, 0.15) = 0.035;
uniform float shimmer       : hint_range(0.0, 0.3)  = 0.14;
uniform float bank_strength : hint_range(0.0, 1.0)  = 0.78;
uniform float glow_strength : hint_range(0.0, 1.0)  = 0.42;
uniform vec4 deep_color     : source_color;
uniform vec4 shallow_color  : source_color;
uniform vec4 bank_color     : source_color;
uniform vec4 glow_color     : source_color;

void fragment() {
	float fill = texture(fill_tex, UV).r;
	float depth = texture(depth_tex, UV).r;
	float bank = texture(bank_tex, UV).r;
	float glow = texture(glow_tex, UV).r;

	float alpha = clamp(fill * 0.98 + bank * 0.55 + glow * 0.25, 0.0, 1.0);
	if (alpha < 0.02) {
		COLOR = vec4(0.0);
		return;
	}

	vec3 deep = deep_color.rgb;
	vec3 shallow = shallow_color.rgb;
	vec3 col = mix(deep, shallow, smoothstep(0.0, 1.0, depth));

	vec2 flow = vec2(TIME * flow_speed, TIME * flow_speed * 0.72);
	float wave = sin((UV.x + UV.y) * 22.0 + flow.x * 40.0)
			   * cos((UV.x - UV.y) * 17.0 - flow.y * 28.0 + TIME);
	wave *= 0.035;
	col += vec3(0.02, 0.09, 0.11) * wave;

	float glint = fract(sin(dot(UV * 120.0 + TIME * 0.06, vec2(12.9898, 78.233))) * 43758.5453);
	col += vec3(glint * shimmer * depth * 0.12);

	col = mix(col, bank_color.rgb, bank * bank_strength);
	col = mix(col, glow_color.rgb, glow * glow_strength);

	// Bright centre line on deep channels (hero rivers).
	col += vec3(0.18, 0.26, 0.22) * depth * fill * 0.42;
	col += vec3(0.06, 0.12, 0.10) * glow * fill * 0.25;

	COLOR = vec4(clamp(col, vec3(0.0), vec3(1.0)), alpha);
}
