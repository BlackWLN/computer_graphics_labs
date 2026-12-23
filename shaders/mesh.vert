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

// данные объекта - у каждого объекта свой буфер и свой набор дескрипторов (набор 1)
layout(set = 1, binding = 0) uniform ObjectUniforms {
	mat4 model;
	vec4 color;       // альбедо - цвет объекта
	vec4 specular;    // rgb - цвет блика, a - коэффициент блика (shininess)
	vec4 params;      // x - умножать ли на цвета вершин
} object;

// то, что лежит в вершинном буфере (см. Vertex в geometry.hpp)
layout(location = 0) in vec3 in_position;
layout(location = 1) in vec3 in_normal;
layout(location = 2) in vec3 in_color;

// это передаем дальше во фрагментный шейдер (gpu сам интерполирует между вершинами)
layout(location = 0) out vec3 v_color;
layout(location = 1) out vec3 v_normal;
layout(location = 2) out vec3 v_world;

void main() {
	// локальные координаты -> мир (model) -> камера (view) -> экран (projection)
	vec4 world = object.model * vec4(in_position, 1.0);
	gl_Position = scene.projection * scene.view * world;

	// для освещения нужна позиция точки в мире: по ней считаем направление на свет и на камеру
	v_world = world.xyz;

	// нормаль умножаем не на model, а на обратную транспонированную к ней.
	// иначе при неравномерном растяжении нормаль перестанет быть перпендикулярна грани
	v_normal = mat3(transpose(inverse(object.model))) * in_normal;
	v_color = in_color;
}
