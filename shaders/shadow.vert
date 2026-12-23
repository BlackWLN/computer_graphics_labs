#version 450

layout(set = 0, binding = 0) uniform SceneUniforms {
	mat4 view;
	mat4 projection;
	mat4 sun_view_projection;
	mat4 spot_view_projection;
	vec4 camera_pos;
	vec4 dir_light;
	vec4 dir_color;
	vec4 ambient;
	vec4 counts;
	vec4 shadow;
} scene;

layout(set = 1, binding = 0) uniform ObjectUniforms {
	mat4 model;
	vec4 color;
	vec4 specular;
	vec4 params;
} object;

layout(location = 0) in vec3 in_position;

layout(push_constant) uniform ShadowPass {
	uint light_index;
} pass;

void main() {
	mat4 view_projection = pass.light_index == 0 ? scene.sun_view_projection : scene.spot_view_projection;
	gl_Position = view_projection * object.model * vec4(in_position, 1.0);
}
