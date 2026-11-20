#version 450

// вершинный шейдер: запускается для каждой вершины и считает, где она окажется на экране

// данные сцены - общие для всех объектов (набор дескрипторов 0).
// тут же в наборе лежат два storage-буфера с источниками света, но вершинному шейдеру они не нужны
layout(set = 0, binding = 0) uniform SceneUniforms {
	mat4 view;
	mat4 projection;
	vec4 camera_pos;  // xyz - где стоит камера
	vec4 dir_light;   // xyz - направление НА направленный свет, w - включен ли он
	vec4 dir_color;   // rgb - цвет, a - яркость
	vec4 ambient;     // rgb - цвет рассеянного света, a - яркость
	vec4 counts;      // x - сколько точечных, y - сколько прожекторов, z - освещение вкл/выкл
} scene;

// данные объекта (набор 1). это динамический uniform буфер: в нем лежит массив структур,
// по одной на объект, а какую из них читать - решает смещение в vkCmdBindDescriptorSets.
// в самом шейдере это видно как обычный uniform
layout(set = 1, binding = 0) uniform ObjectUniforms {
	mat4 model;
	vec4 color;       // альбедо - цвет объекта
	vec4 specular;    // rgb - цвет блика, a - коэффициент блика (shininess)
	vec4 params;      // x - умножать ли на цвета вершин, y - яркость свечения, z - пульсация свечения (0/1),
	                  // w - 1: это фон-картинка на весь экран
} object;

// то, что лежит в вершинном буфере (см. Vertex в geometry.hpp)
layout(location = 0) in vec3 in_position;
layout(location = 1) in vec3 in_normal;
layout(location = 2) in vec3 in_color;
layout(location = 3) in vec2 in_uv;

// это передаем дальше во фрагментный шейдер (gpu сам интерполирует между вершинами)
layout(location = 0) out vec3 v_color;
layout(location = 1) out vec3 v_normal;
layout(location = 2) out vec3 v_world;
layout(location = 3) out vec2 v_uv;

void main() {
	// фон-картинка: четырехугольник сразу в координатах экрана, без матриц. глубина почти 1 - он
	// всегда позади всего остального
	if (object.params.w > 0.5) {
		gl_Position = vec4(in_position.xy, 0.99999, 1.0);
		v_world = vec3(0.0);
		v_normal = vec3(0.0, 0.0, 1.0);
		v_color = vec3(1.0);
		v_uv = in_uv;
		return;
	}

	// локальные координаты -> мир (model) -> камера (view) -> экран (projection)
	vec4 world = object.model * vec4(in_position, 1.0);
	gl_Position = scene.projection * scene.view * world;

	// для освещения нужна позиция точки в мире: по ней считаем направление на свет и на камеру
	v_world = world.xyz;

	// нормаль умножаем не на model, а на обратную транспонированную к ней.
	// иначе при неравномерном растяжении нормаль перестанет быть перпендикулярна грани
	v_normal = mat3(transpose(inverse(object.model))) * in_normal;
	v_color = in_color;
	v_uv = in_uv;
}
