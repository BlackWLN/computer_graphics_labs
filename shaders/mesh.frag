#version 450

// фрагментный шейдер: запускается для каждого пикселя фигуры и решает, какого он цвета.
// тут считается освещение по модели блинна-фонга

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

layout(set = 0, binding = 3) uniform sampler2D sun_shadow_map;
layout(set = 0, binding = 4) uniform sampler2D spot_shadow_map;

layout(set = 1, binding = 0) uniform ObjectUniforms {
	mat4 model;
	vec4 color;
	vec4 specular;
	vec4 params;
} object;

// текстура (albedo - основной цвет поверхности) и сэмплер, которые вместе лежат в одном дескрипторе.
// у каждого материала свой набор дескрипторов, поэтому у объектов может быть разная текстура
layout(set = 1, binding = 1) uniform sampler2D albedo_texture;

// доп. задание 3: еще две карты на тех же текстурных координатах.
// specular_map - сила блика в каждой точке (белый - блестит, черный - матово),
// emissive_map - цвет собственного свечения, оно не зависит от света. если у материала карты нет,
// подставляется служебная текстура с одним черным пикселем: блика и свечения у такого материала не видно
layout(set = 1, binding = 2) uniform sampler2D specular_map;
layout(set = 1, binding = 3) uniform sampler2D emissive_map;

// push-константы - маленький кусочек данных прямо в команде отрисовки.
// params.x - что рисуем (0 - грани с освещением, 1 - линии, 2 - лампочки-маркеры без освещения),
// остальное - нетривиальное сэмплирование (доп. задание 2 из лр3), в uniform буфер объекта его не добавляли
layout(push_constant) uniform DrawConstants {
	vec4 params;   // x - что рисуем, y - нетривиальное сэмплирование (0/1), z - время в секундах
	vec4 sampling; // x - скорость течения, y - сила волны, z - масштаб второго слоя, w - сила пульсации цвета
	vec4 bubble;   // пузырь: x - скорость роста (циклов в секунду), y - максимальный радиус, z - сила надувания
} draw;

layout(location = 0) in vec3 v_color;
layout(location = 1) in vec3 v_normal;
layout(location = 2) in vec3 v_world;
layout(location = 3) in vec2 v_uv;

layout(location = 0) out vec4 out_color;

// свет от одного источника по блинну-фонгу.
//   to_light - единичный вектор от точки к источнику
//   light_color - цвет источника, уже умноженный на яркость и затухание
//   specular_color - цвет блика в этой точке: из интерфейса, умноженный на specular-карту
vec3 blinnPhong(vec3 n, vec3 to_light, vec3 to_camera, vec3 light_color, vec3 albedo, vec3 specular_color) {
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

	return light_color * (albedo * diff + specular_color * spec);
}

float linearShadowDepth(float z, bool spot) {
    return spot
        ? (0.15 * 80.0) / (80.0 - z * (80.0 - 0.15))
        : mix(0.1, 70.0, z);
}

float shadowVisibility(
    sampler2D shadow_map,
    mat4 view_projection,
    float bias,
    bool spot,
    float coneCos
) {
    vec4 clip = view_projection * vec4(v_world, 1.0);

    if (clip.w <= 0.0)
        return 1.0;

    vec3 c = clip.xyz / clip.w;
    c.xy = c.xy * 0.5 + 0.5;

    if (any(lessThan(c, vec3(0.0))) ||
        any(greaterThanEqual(c, vec3(1.0))))
        return 1.0;

    float receiver = linearShadowDepth(c.z, spot);
    vec2 texel = 1.0 / vec2(textureSize(shadow_map, 0));

    float radius = scene.counts.w;

    float tanCone =
        sqrt(max(1.0 - coneCos * coneCos, 0.0))
        / max(coneCos, 0.01);

    float projectionWidth =
        max(2.0 * receiver * tanCone, 0.01);

    float searchRadius = spot
        ? clamp(radius / projectionWidth / texel.x, 2.0, 40.0)
        : clamp(radius * 40.0, 2.0, 24.0);

    float blockers = 0.0;
    float depthSum = 0.0;

    for (int i = 0; i < 32; ++i) {
        float angle = float(i) * 2.39996323;

        vec2 offset = vec2(cos(angle), sin(angle))
            * sqrt((float(i) + 0.5) / 32.0);

        float z = texture(
            shadow_map,
            c.xy + offset * texel * searchRadius
        ).r;

        if (z < c.z - bias) {
            depthSum += linearShadowDepth(z, spot);
            blockers += 1.0;
        }
    }

    if (blockers == 0.0)
        return 1.0;

    float blocker = depthSum / blockers;
    float gap = max(receiver - blocker, 0.0);

    float penumbra = spot
        ? radius * gap / max(blocker, 0.15)
            / projectionWidth / texel.x
        : radius * gap * 12.0;

    float filterRadius = clamp(penumbra, 1.0, 48.0);

    float visible = 0.0;

    for (int i = 0; i < 64; ++i) {
        float angle = float(i) * 2.39996323;

        vec2 offset = vec2(cos(angle), sin(angle))
            * sqrt((float(i) + 0.5) / 64.0);

        float z = texture(
            shadow_map,
            c.xy + offset * texel * filterRadius
        ).r;

        visible += c.z - bias <= z ? 1.0 : 0.0;
    }

    return visible / 64.0;
}

// нетривиальное сэмплирование: одну и ту же картинку читаем три раза по разным текстурным
// координатам, смешиваем и красим. все зависит от времени, поэтому картинка живая
vec3 sampleAnimated(vec2 uv) {
	float t = draw.params.z;
	float speed = draw.sampling.x;
	float wave = draw.sampling.y;
	float scale2 = draw.sampling.z;
	float pulse = draw.sampling.w;

	// 1) сдвигаем координаты волной, которая бежит по поверхности - картинка будто плывет
	vec2 warped = uv + wave * vec2(sin(uv.y * 6.0 + t * speed * 3.0),
	                               cos(uv.x * 6.0 + t * speed * 2.0));

	// 2) первое чтение: изображение медленно едет вдоль u
	vec3 a = texture(albedo_texture, warped + vec2(t * speed * 0.1, 0.0)).rgb;

	// 3) второе чтение: та же картинка, но повернута, другого масштаба и едет в другую сторону
	const float angle = 0.6;
	mat2 rotation = mat2(cos(angle), sin(angle), -sin(angle), cos(angle));
	vec3 b = texture(albedo_texture, rotation * warped * scale2 - vec2(0.0, t * speed * 0.07)).rgb;

	// 4) третье чтение: зеркальные координаты. по нему меняем яркость - на трещинах и узорах будут пятна
	vec3 c = texture(albedo_texture, vec2(1.0) - uv).rgb;

	// два слоя объединяем по максимуму: светлые места (на лаве - трещины) видны от обоих слоев,
	// и когда слои разъезжаются, получается живой узор. третье чтение меняет яркость
	vec3 mixed = max(a, b * 0.9) * (0.8 + 0.6 * c);

	// модуляция цвета: каждый канал пульсирует со своим сдвигом по фазе, получается плавная смена оттенка
	vec3 tint = vec3(1.0) + pulse * vec3(sin(t * 2.0), sin(t * 2.0 + 2.094), sin(t * 2.0 + 4.188));
	return mixed * tint;
}

vec2 bubbleUV(vec2 uv, out float rim) {
	rim = 0.0;
	if (draw.params.w < 0.5) {
		return uv;
	}

	vec2 d = uv - vec2(0.5);
	float radius = fract(draw.params.z * draw.bubble.x) * draw.bubble.y;
	float k = length(d) / max(radius, 0.0001);

	rim = exp(-pow((k - 1.0) * 14.0, 2.0));
	if (k >= 1.0) {
		return uv;
	}

	float scale = mix(1.0 - draw.bubble.z, 1.0, k * k);
	return vec2(0.5) + d * scale;
}

void main() {
	// Солнце — диск с двенадцатью лучами на плоскости, обращённой к камере.
	if (draw.params.x > 3.5) {
		vec2 p = 2.0 * v_uv - 1.0;
		float r = length(p);
		float angle = atan(p.y, p.x);
		float ray = abs(fract(angle * 6.0 / 3.14159265 + 0.5) - 0.5);
		if (r > 0.59 && (r < 0.67 || r + ray * 1.04 > 0.98)) discard;
		vec3 gold = object.color.rgb * vec3(1.0, 0.74, 0.25);
		vec3 core = object.color.rgb * vec3(1.18, 1.22, 1.03);
		vec3 color = mix(core, gold, smoothstep(0.18, 0.62, length(p + vec2(0.08, 0.12))));
		out_color = vec4(color * min(1.3, sqrt(scene.dir_color.a * 1.6)), 1.0);
		return;
	}

	// линии (ребра, траектория, нити, конус прожектора) красим цветом вершин, без освещения
	if (draw.params.x > 0.5 && draw.params.x < 1.5) {
		out_color = vec4(v_color, 1.0);
		return;
	}

	// Низ и торцы плиты используют материал пола без теней сцены.
	if (draw.params.x > 2.5) {
		out_color = vec4(texture(albedo_texture, v_uv).rgb * object.color.rgb, 1.0);
		return;
	}

	// лампочки-маркеры: постоянный цвет объекта, освещение не применяем
	if (draw.params.x > 1.5) {
		out_color = vec4(object.color.rgb, 1.0);
		return;
	}

	// основной цвет (альбедо) берем из текстуры. раньше тут был сплошной цвет объекта
	// uv сначала проходят через пузырь (если он выключен - остаются как есть), дальше все читают по ним:
	// и альбедо, и блик, и свечение, поэтому раздувается вся картинка вместе
	float rim;
	vec2 uv = bubbleUV(v_uv, rim);
	vec3 tex = draw.params.y > 0.5 ? sampleAnimated(uv)
	                               : texture(albedo_texture, uv).rgb;
	tex *= 1.0 + 0.4 * rim;

	// цвет из интерфейса теперь работает как оттенок: умножаем на него текстуру (белый - без изменений).
	// цвета вершин (с лр1) тоже умножаем: mix(1, цвет, 0) = 1, то есть если не надо - умножаем на белый
	vec3 vertex_color = mix(vec3(1.0), v_color, object.params.x);
	vec3 albedo = tex * object.color.rgb * vertex_color;

	// свечение из emissive-карты: добавляется к итоговому цвету, поэтому видно даже в темноте.
	// пульсация нужна для красоты: яркость качается со временем
	vec3 emissive = texture(emissive_map, uv).rgb * object.params.y;
	if (object.params.z > 0.5) {
		emissive *= 0.65 + 0.35 * sin(draw.params.z * 3.0);
	}

	// освещение выключено - показываем просто цвет
	if (scene.counts.z < 0.5) {
		out_color = vec4(albedo + emissive, 1.0);
		return;
	}

	// цвет блика берем из specular-карты
	vec3 spec_color = object.specular.rgb * texture(specular_map, uv).rgb;

	vec3 n = normalize(v_normal);
	vec3 to_camera = normalize(scene.camera_pos.xyz - v_world);

	// рассеянный свет: одинаковый со всех сторон, чтобы теневые места не были совсем черными
	vec3 ambientLight =
    	(scene.ambient.rgb * scene.ambient.a + object.params.w) * albedo;

	vec3 result = ambientLight;

	// 1. направленный свет (как солнце): направление везде одно и то же, затухания нет
	if (scene.dir_light.w > 0.5) {
		vec3 to_light = normalize(scene.dir_light.xyz);
		float visibility = scene.shadow.z > 0.5 && dot(n, to_light) > 0.0
		    ? shadowVisibility(
    			sun_shadow_map,
    			scene.sun_view_projection,
    			scene.shadow.x,
    			false,
    			1.0
			) : 1.0;
		result += visibility * blinnPhong(n, to_light, to_camera, scene.dir_color.rgb * scene.dir_color.a, albedo, spec_color);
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
		result += blinnPhong(n, to_light, to_camera, light.color.rgb * light.color.a * attenuation, albedo, spec_color);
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

		if (soft <= 0.0) continue;
		float visibility = i == int(scene.shadow.w) && dot(n, to_light) > 0.0
    		? shadowVisibility(
        		spot_shadow_map,
        		scene.spot_view_projection,
        		scene.shadow.y,
        		true,
        		light.cone.y
    		) : 1.0;

		// Расстояние до источника света
		float distanceToLight = sqrt(dist2);
		
		// Интенсивность затемнения в зависимости от расстояния
		float shadowStrength = mix(
		    0.85,
		    0.10,
		    smoothstep(1.0, 12.0, distanceToLight)
		);
		
		// Дополнительное затемнение внутри тени
		float darkness = (1.0 - visibility) * shadowStrength * soft;
		
		result -= ambientLight * darkness;
		
		// Прямое освещение
		float attenuation = visibility * soft / dist2;
		
		result += blinnPhong(
		    n,
		    to_light,
		    to_camera,
		    light.color.rgb * light.color.a * attenuation,
		    albedo,
		    spec_color
		);
	}

	vec3 hdr = max(result + emissive, vec3(0.0));
	out_color = vec4(vec3(1.0) - exp(-hdr), 1.0);
}
