#version 450

// фрагментный шейдер: запускается для каждого пикселя фигуры и решает, какого он цвета.
// тут считается освещение по модели блинна-фонга

layout(set = 0, binding = 0) uniform SceneUniforms {
	mat4 view;
	mat4 projection;
	vec4 camera_pos;
	vec4 dir_light;
	vec4 dir_color;
	vec4 ambient;
	vec4 counts;
} scene;

// точечный источник. в массиве у каждого элемента 2 vec4, по 16 байт (std430)
struct PointLight {
	vec4 position;    // xyz - где стоит
	vec4 color;       // rgb - цвет, a - яркость
};

// прожектор
struct SpotLight {
	vec4 position;    // xyz - где стоит
	vec4 direction;   // xyz - куда светит (единичный вектор)
	vec4 color;       // rgb - цвет, a - яркость
	vec4 cone;        // x - косинус внутреннего угла, y - косинус внешнего угла
};

// массивы без размера: сколько элементов - решает c++ (counts.x и counts.y), в шейдере максимум не зашит.
// это и есть storage-буферы, которые нужны по условию
layout(std430, set = 0, binding = 1) readonly buffer PointLights {
	PointLight data[];
} point_lights;

layout(std430, set = 0, binding = 2) readonly buffer SpotLights {
	SpotLight data[];
} spot_lights;

layout(set = 1, binding = 0) uniform ObjectUniforms {
	mat4 model;
	vec4 color;
	vec4 specular;
	vec4 params;
} object;

// push-константа: x - что рисуем (0 - грани с освещением, 1 - линии, 2 - просто цветом без освещения)
layout(push_constant) uniform DrawConstants {
	vec4 params;
} draw;

layout(location = 0) in vec3 v_color;
layout(location = 1) in vec3 v_normal;
layout(location = 2) in vec3 v_world;

layout(location = 0) out vec4 out_color;

// свет от одного источника по блинну-фонгу.
//   to_light - единичный вектор от точки к источнику
//   light_color - цвет источника, уже умноженный на яркость и затухание
vec3 blinnPhong(vec3 n, vec3 to_light, vec3 to_camera, vec3 light_color, vec3 albedo) {
	// диффузная часть: чем прямее свет падает на поверхность, тем она ярче
	float diff = max(dot(n, to_light), 0.0);

	// блик: вектор h посередине между направлением на свет и на камеру.
	// чем ближе нормаль к h, тем ярче блик (в фонге вместо этого было бы dot(отраженный луч, камера))
	vec3 h = normalize(to_light + to_camera);
	float spec = 0.0;
	if (diff > 0.0) {
		// условие diff > 0 нужно, чтобы блик не светился на стороне, которая смотрит от света
		spec = pow(max(dot(n, h), 0.0), object.specular.a);
	}

	return light_color * (albedo * diff + object.specular.rgb * spec);
}

void main() {
	// линии (ребра, траектория, нити, конус прожектора) красим цветом вершин, без освещения
	if (draw.params.x > 0.5 && draw.params.x < 1.5) {
		out_color = vec4(v_color, 1.0);
		return;
	}

	// лампочки-маркеры: постоянный цвет объекта, освещение не применяем
	if (draw.params.x > 1.5) {
		out_color = vec4(object.color.rgb, 1.0);
		return;
	}

	// цвет из интерфейса умножаем на процедурный цвет вершины (с прошлой лабораторной).
	// mix(1, цвет, 0) = 1, то есть если умножать не надо - умножаем на белый
	vec3 vertex_color = mix(vec3(1.0), v_color, object.params.x);
	vec3 albedo = object.color.rgb * vertex_color;

	// освещение выключено - показываем просто цвет
	if (scene.counts.z < 0.5) {
		out_color = vec4(albedo, 1.0);
		return;
	}

	vec3 n = normalize(v_normal);
	vec3 to_camera = normalize(scene.camera_pos.xyz - v_world);

	// рассеянный свет: одинаковый со всех сторон, чтобы теневые места не были совсем черными
	vec3 result = scene.ambient.rgb * scene.ambient.a * albedo;

	// 1. направленный свет (как солнце): направление везде одно и то же, затухания нет
	if (scene.dir_light.w > 0.5) {
		vec3 to_light = normalize(scene.dir_light.xyz);
		result += blinnPhong(n, to_light, to_camera, scene.dir_color.rgb * scene.dir_color.a, albedo);
	}

	// 2. точечные источники
	int point_count = int(scene.counts.x);
	for (int i = 0; i < point_count; ++i) {
		PointLight light = point_lights.data[i];

		vec3 to_light = light.position.xyz - v_world;
		float dist2 = max(dot(to_light, to_light), 0.01); // не даем делить на ноль рядом с лампой
		to_light = normalize(to_light);

		// закон обратных квадратов: свет слабеет как 1 / r^2
		float attenuation = 1.0 / dist2;
		result += blinnPhong(n, to_light, to_camera, light.color.rgb * light.color.a * attenuation, albedo);
	}

	// 3. прожекторы: как точечные, но светят только внутри конуса
	int spot_count = int(scene.counts.y);
	for (int i = 0; i < spot_count; ++i) {
		SpotLight light = spot_lights.data[i];

		vec3 to_light = light.position.xyz - v_world;
		float dist2 = max(dot(to_light, to_light), 0.01);
		to_light = normalize(to_light);

		// угол между осью прожектора и лучом к точке: считаем через косинус.
		// -to_light - это направление от лампы к точке
		float cos_angle = dot(normalize(light.direction.xyz), -to_light);

		// мягкий край: внутри внутреннего угла (cos больше cone.x) яркость 1,
		// за внешним углом (cos меньше cone.y) 0, а между ними плавный переход
		float edge = clamp((cos_angle - light.cone.y) / max(light.cone.x - light.cone.y, 0.0001), 0.0, 1.0);
		float soft = smoothstep(0.0, 1.0, edge);

		float attenuation = soft / dist2;
		result += blinnPhong(n, to_light, to_camera, light.color.rgb * light.color.a * attenuation, albedo);
	}

	out_color = vec4(result, 1.0);
}
