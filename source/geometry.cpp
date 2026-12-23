// geometry.cpp - тут вся "чистая" геометрия без vulkan: строим вершины параллелепипеда, красим их и считаем точки траекторий.

#include "geometry.hpp"

#include <algorithm>
#include <cmath>

namespace geometry {

using math::Vec3;

// hsv -> rgb (h, s, v от 0 до 1). нужен для радуги
Vec3 hsv(float h, float s, float v) {
	const float r = std::clamp(std::fabs(h * 6.0f - 3.0f) - 1.0f, 0.0f, 1.0f);
	const float g = std::clamp(2.0f - std::fabs(h * 6.0f - 2.0f), 0.0f, 1.0f);
	const float b = std::clamp(2.0f - std::fabs(h * 6.0f - 4.0f), 0.0f, 1.0f);
	const Vec3 rgb{r, g, b};
	return (Vec3{1, 1, 1} * (1.0f - s) + rgb * s) * v;
}

namespace {
// линейная ~интерполяция~ между двумя цветами
Vec3 lerp(Vec3 a, Vec3 b, float t) { return a * (1.0f - t) + b * t; }

} // namespace

// то, что стоит под корнем в формуле объема параллелепипеда:
// V = a*b*c*sqrt(1 - cos^2(alpha) - cos^2(beta) - cos^2(gamma) + 2*cos(alpha)*cos(beta)*cos(gamma))
float volumeFactor(const ParallelepipedParams& p) {
	const float ca = std::cos(math::radians(p.alpha));
	const float cb = std::cos(math::radians(p.beta));
	const float cg = std::cos(math::radians(p.gamma));
	return 1.0f - ca * ca - cb * cb - cg * cg + 2.0f * ca * cb * cg;
}

// строим три вектора-ребра по длинам a, b, c и углам между ними
void edgeVectors(const ParallelepipedParams& p, Vec3& ea, Vec3& eb, Vec3& ec) {
	const float ca = std::cos(math::radians(p.alpha));
	const float cb = std::cos(math::radians(p.beta));
	const float cg = std::cos(math::radians(p.gamma));
	const float sg = std::sin(math::radians(p.gamma));

	// сначала единичные направления: a кладем вдоль x, b - в плоскость xy под углом gamma к a,
	// а c находим из двух условий: dot(c, a) = cos(beta) и dot(c, b) = cos(alpha).
	// третья координата c - из того, что вектор единичный (cx^2 + cy^2 + cz^2 = 1)
	const Vec3 a{1.0f, 0.0f, 0.0f};
	const Vec3 b{cg, sg, 0.0f};
	const float cy = (ca - cb * cg) / sg;
	const float cz = std::sqrt(std::max(0.0f, 1.0f - cb * cb - cy * cy));
	const Vec3 c{cb, cy, cz};

	// в сцене ось y смотрит вверх, поэтому поворачиваем все: (x, y, z) -> (x, z, -y).
	// тогда ребро c стоит "вертикально", а основание (a и b) лежит на полу
	auto toScene = [](Vec3 v) { return Vec3{v.x, v.z, -v.y}; };

	ea = toScene(a) * p.a;
	eb = toScene(b) * p.b;
	ec = toScene(c) * p.c;
}

// главная функция: вершины граней (для заливки) и ребер (для линий)
Mesh buildParallelepiped(const ParallelepipedParams& p, ColorMode mode, bool fit_uv) {
	Vec3 ea, eb, ec;
	edgeVectors(p, ea, eb, ec);

	// 8 углов: P(i, j, k) = i*a + j*b + k*c - центр, где i, j, k - это 0 или 1.
	// номер угла = i + 2j + 4k, то есть каждый бит номера отвечает за свое ребро
	const Vec3 center = (ea + eb + ec) * 0.5f;
	Vec3 corners[8];
	for (int i = 0; i < 8; ++i) {
		const float x = float(i & 1), y = float((i >> 1) & 1), z = float((i >> 2) & 1);
		corners[i] = ea * x + eb * y + ec * z - center;
	}

	// габариты фигуры - нужны, чтобы перевести координаты в цвета от 0 до 1
	Vec3 lo = corners[0], hi = corners[0];
	for (const Vec3& v : corners) {
		lo = {std::min(lo.x, v.x), std::min(lo.y, v.y), std::min(lo.z, v.z)};
		hi = {std::max(hi.x, v.x), std::max(hi.y, v.y), std::max(hi.z, v.z)};
	}
	const Vec3 size = hi - lo;

	// доп. задание 5: процедурный цвет угла в зависимости от выбранного режима
	auto colorOf = [&](int index) -> Vec3 {
		const Vec3 v = corners[index];
		switch (mode) {
		case ColorMode::PositionRGB:
			// координаты -> [0, 1] -> [0.2, 1], чтобы не было совсем черного угла
			return Vec3{(v.x - lo.x) / size.x, (v.y - lo.y) / size.y, (v.z - lo.z) / size.z} * 0.8f +
			       Vec3{0.2f, 0.2f, 0.2f};
		case ColorMode::Height:
			// от синего снизу к оранжевому сверху
			return lerp(Vec3{0.15f, 0.35f, 1.0f}, Vec3{1.0f, 0.75f, 0.2f}, (v.y - lo.y) / size.y);
		case ColorMode::CornerHue:
			// каждому из 8 углов свой оттенок
			return hsv(float(index) / 8.0f, 0.75f, 1.0f);
		case ColorMode::White:
		default:
			return {1.0f, 1.0f, 1.0f};
		}
	};

	// каждая грань - 4 угла по кругу (номера углов см. выше)
	const int faces[6][4] = {
		{0, 2, 3, 1}, // k = 0
		{4, 5, 7, 6}, // k = 1
		{0, 1, 5, 4}, // j = 0
		{2, 6, 7, 3}, // j = 1
		{0, 4, 6, 2}, // i = 0
		{1, 3, 7, 5}, // i = 1
	};

	Mesh mesh;
	mesh.vertices.reserve(24);
	mesh.indices.reserve(36);

	for (const auto& face : faces) {
		int q[4] = {face[0], face[1], face[2], face[3]};

		// нормаль грани - через векторное произведение двух ее сторон.
		// фигура выпуклая и стоит центром в нуле, так что внешняя нормаль должна смотреть от центра.
		// если смотрит внутрь - переставляем углы. так все грани снаружи обходятся
		// против часовой стрелки, а это нужно для отсечения задних граней
		Vec3 n = math::cross(corners[q[1]] - corners[q[0]], corners[q[2]] - corners[q[0]]);
		const Vec3 face_center = (corners[q[0]] + corners[q[1]] + corners[q[2]] + corners[q[3]]) * 0.25f;
		if (math::dot(n, face_center) < 0.0f) {
			std::swap(q[1], q[3]);
			n = n * -1.0f;
		}
		n = math::normalize(n);

		// текстурные координаты: раскладываем грань на плоскости.
		// берем в плоскости грани две перпендикулярные оси: u вдоль первой стороны, v поперек.
		// u и v считаем как скалярное произведение (расстояние от угла q0 вдоль оси),
		// поэтому на косой грани картинка не перекашивается. v берем с минусом: в картинке
		// строки идут сверху вниз, а наша ось "вверх по грани" смотрит в другую сторону
		// у грани два ребра из угла q0. вдоль u берем то, которое лежит ближе к горизонтали (меньше смотрит вверх),
		// иначе на боковых гранях кирпичи и доски лягут набок
		const Vec3 side_a = math::normalize(corners[q[1]] - corners[q[0]]);
		const Vec3 side_b = math::normalize(corners[q[3]] - corners[q[0]]);
		Vec3 axis_u = std::fabs(side_b.y) < std::fabs(side_a.y) ? side_b : side_a;
		Vec3 axis_v = math::cross(n, axis_u);
		// если ось v смотрит вниз, картинка получится вверх ногами - разворачиваем обе оси на 180 градусов
		if (axis_v.y < -1e-4f) {
			axis_u = axis_u * -1.0f;
			axis_v = axis_v * -1.0f;
		}

		// грань = 4 вершины и 2 треугольника: (0,1,2) и (0,2,3).
		// вершины не общие между гранями, потому что у каждой грани своя нормаль и свои uv
		// (поэтому вершин 6 * 4 = 24, а не 8)
		math::Vec2 uvs[4];
		for (int k = 0; k < 4; ++k) {
			const Vec3 from_corner = corners[q[k]] - corners[q[0]];
			uvs[k] = {
				math::dot(from_corner, axis_u) * texture_repeat_per_unit,
				-math::dot(from_corner, axis_v) * texture_repeat_per_unit,
			};
		}

		// режим "растянуть": вместо повтора картинки укладываем всю ее на грань целиком.
		// для этого находим, в какие границы попали uv четырех углов, и растягиваем их на [0, 1]
		if (fit_uv) {
			float min_u = uvs[0].x, max_u = uvs[0].x, min_v = uvs[0].y, max_v = uvs[0].y;
			for (const math::Vec2& uv : uvs) {
				min_u = std::min(min_u, uv.x); max_u = std::max(max_u, uv.x);
				min_v = std::min(min_v, uv.y); max_v = std::max(max_v, uv.y);
			}
			for (math::Vec2& uv : uvs) {
				uv.x = (uv.x - min_u) / std::max(max_u - min_u, 1e-5f);
				uv.y = (uv.y - min_v) / std::max(max_v - min_v, 1e-5f);
			}
		}

		const uint32_t first = uint32_t(mesh.vertices.size());
		for (int k = 0; k < 4; ++k) {
			mesh.vertices.push_back({corners[q[k]], n, colorOf(q[k]), uvs[k]});
		}
		const uint32_t order[6] = {0, 1, 2, 0, 2, 3};
		for (uint32_t k : order) {
			mesh.indices.push_back(first + k);
		}
	}

	// 12 ребер: соединяем углы, у которых номера отличаются ровно одним битом.
	// теперь ребра тоже с индексами: 8 углов в вершинах и 24 номера в индексах
	const Vec3 edge_color{0.05f, 0.05f, 0.07f};
	for (int i = 0; i < 8; ++i) {
		mesh.edge_vertices.push_back({corners[i], {}, edge_color});
	}
	for (int i = 0; i < 8; ++i) {
		for (int bit = 1; bit < 8; bit <<= 1) {
			const int j = i | bit;
			if (j != i) {
				mesh.edge_indices.push_back(uint32_t(i));
				mesh.edge_indices.push_back(uint32_t(j));
			}
		}
	}

	return mesh;
}

// пол: один большой квадрат, смотрит вверх (нормаль +y).
// порядок вершин такой, чтобы сверху они шли против часовой стрелки, иначе пол отсечется как задняя грань
Mesh buildFloor(float half_width, float back, float front) {
	const Vec3 up{0.0f, 1.0f, 0.0f};
	const Vec3 white{1.0f, 1.0f, 1.0f};
	const float s = half_width;

	// uv считаем так же, как у параллелепипеда: одна текстура на 1 / texture_repeat_per_unit единиц
	auto corner = [&](float x, float z) {
		const math::Vec2 uv{x * texture_repeat_per_unit, z * texture_repeat_per_unit};
		return Vertex{{x, 0.0f, z}, up, white, uv};
	};

	Mesh mesh;
	mesh.vertices = {corner(-s, back), corner(-s, front), corner(s, front), corner(s, back)};
	// Сверху и снизу одни и те же UV. На нижней грани меняется порядок обхода.
	constexpr float thickness = 0.2f;
	for (uint32_t i = 0; i < 4; ++i) {
		Vertex bottom = mesh.vertices[i];
		bottom.position.y = -thickness;
		bottom.normal = {0, -1, 0};
		mesh.vertices.push_back(bottom);
	}
	mesh.indices = {0, 1, 2, 0, 2, 3,  4, 6, 5, 4, 7, 6};
	for (uint32_t i = 0; i < 4; ++i) {
		const uint32_t j = (i + 1) % 4;
		const Vec3 a = mesh.vertices[i].position;
		const Vec3 b = mesh.vertices[j].position;
		const Vec3 down{0, -thickness, 0};
		const Vec3 normal = math::normalize(math::cross(down, b - a));
		const uint32_t first = uint32_t(mesh.vertices.size());
		const float u = math::length(b - a) * texture_repeat_per_unit;
		const float v = thickness * texture_repeat_per_unit;
		mesh.vertices.push_back({a, normal, white, {0, 0}});
		mesh.vertices.push_back({a + down, normal, white, {0, v}});
		mesh.vertices.push_back({b + down, normal, white, {u, v}});
		mesh.vertices.push_back({b, normal, white, {u, 0}});
		mesh.indices.insert(mesh.indices.end(), {first, first+1, first+2, first, first+2, first+3});
	}
	return mesh;
}

// доп. задание 3: точка траектории в момент t (у всех траекторий период 2*pi)
Vec3 trajectoryPoint(const TrajectoryParams& p, float t) {
	const float R = p.radius, H = p.height;

	switch (p.type) {
	case Trajectory::Circle:
		return {R * std::cos(t), 0.0f, R * std::sin(t)};

	case Trajectory::Lissajous: {
		// фигура лиссажу - как на осциллографе, при частотах 1:2 получается восьмерка
		const float phi = math::radians(p.phase);
		return {
			R * std::sin(float(p.freq_a) * t + phi),
			H * std::sin(t),
			R * std::sin(float(p.freq_b) * t),
		};
	}

	case Trajectory::Trefoil: {
		// узел-трилистник: x = sin t + 2 sin 2t, y = cos t - 2 cos 2t, z = -sin 3t.
		// без масштаба он размером примерно 3, поэтому делим на 3 и умножаем на радиус
		const float k = R / 3.0f;
		return {
			k * (std::sin(t) + 2.0f * std::sin(2.0f * t)),
			-H * std::sin(3.0f * t),
			k * (std::cos(t) - 2.0f * std::cos(2.0f * t)),
		};
	}

	case Trajectory::Rose: {
		// полярная роза r = R*cos(k*t): при нечетном k будет k лепестков, при четном - 2k
		const float r = R * std::cos(float(p.freq_a) * t);
		return {r * std::cos(t), H * std::sin(2.0f * t), r * std::sin(t)};
	}
	}

	return {};
}

// направление движения: берем две соседние точки и вычитаем (центральная разность)
Vec3 trajectoryTangent(const TrajectoryParams& p, float t) {
	const float h = 1e-3f;
	return math::normalize(trajectoryPoint(p, t + h) - trajectoryPoint(p, t - h));
}

// разбиваем траекторию на много маленьких отрезков, чтобы нарисовать ее линией
std::vector<Vertex> trajectoryLines(const TrajectoryParams& p, Vec3 color, int segments) {
	std::vector<Vertex> lines;
	lines.reserve(size_t(segments) * 2);

	const float period = 2.0f * math::pi;
	Vec3 prev = trajectoryPoint(p, 0.0f);
	for (int i = 1; i <= segments; ++i) {
		const Vec3 cur = trajectoryPoint(p, period * float(i) / float(segments));
		lines.push_back({prev, {}, color});
		lines.push_back({cur, {}, color});
		prev = cur;
	}
	return lines;
}

// лабораторная 2

std::vector<Vertex> buildCube() {
	// 6 граней: нормаль и два вектора вдоль грани (u, v). u x v должно совпадать с нормалью,
	// тогда обход вершин идет против часовой стрелки, если смотреть снаружи
	struct Face { Vec3 n, u, v; };
	const Face faces[6] = {
		{{1, 0, 0},  {0, 1, 0},  {0, 0, 1}},
		{{-1, 0, 0}, {0, 0, 1},  {0, 1, 0}},
		{{0, 1, 0},  {0, 0, 1},  {1, 0, 0}},
		{{0, -1, 0}, {1, 0, 0},  {0, 0, 1}},
		{{0, 0, 1},  {1, 0, 0},  {0, 1, 0}},
		{{0, 0, -1}, {0, 1, 0},  {1, 0, 0}},
	};

	std::vector<Vertex> out;
	out.reserve(36);
	const Vec3 white{1.0f, 1.0f, 1.0f};
	for (const Face& f : faces) {
		// 4 угла грани, потом два треугольника (0,1,2) и (0,2,3)
		const Vec3 c[4] = {
			f.n * 0.5f - f.u * 0.5f - f.v * 0.5f,
			f.n * 0.5f + f.u * 0.5f - f.v * 0.5f,
			f.n * 0.5f + f.u * 0.5f + f.v * 0.5f,
			f.n * 0.5f - f.u * 0.5f + f.v * 0.5f,
		};
		const int order[6] = {0, 1, 2, 0, 2, 3};
		for (int k : order) {
			const Vec3 horizontal = std::fabs(f.u.y) < 0.5f ? f.u : f.v * -1.0f;
			const Vec3 vertical = math::cross(f.n, horizontal);
			const math::Vec2 uv{math::dot(c[k], horizontal) + 0.5f,
			                    0.5f - math::dot(c[k], vertical)};
			out.push_back({c[k], f.n, white, uv});
		}
	}
	return out;
}

std::vector<Vertex> coneLines(Vec3 position, Vec3 direction, float angle_deg, float length, Vec3 color) {
	const Vec3 dir = math::normalize(direction);

	// два вектора, перпендикулярные направлению: они задают плоскость основания конуса
	Vec3 helper{0.0f, 1.0f, 0.0f};
	if (std::fabs(dir.y) > 0.99f) {
		helper = {1.0f, 0.0f, 0.0f};
	}
	const Vec3 side = math::normalize(math::cross(dir, helper));
	const Vec3 up = math::cross(side, dir);

	// радиус основания: tg(угла) * длина
	const float radius = std::tan(math::radians(angle_deg)) * length;
	const Vec3 base_center = position + dir * length;

	std::vector<Vertex> out;
	const int segments = 24;
	Vec3 prev = base_center + side * radius;
	for (int i = 1; i <= segments; ++i) {
		const float a = 2.0f * math::pi * float(i) / float(segments);
		const Vec3 cur = base_center + (side * std::cos(a) + up * std::sin(a)) * radius;
		// кусочек окружности основания
		out.push_back({prev, {}, color});
		out.push_back({cur, {}, color});
		// каждый 3-й раз - образующая от вершины конуса до основания
		if (i % 3 == 0) {
			out.push_back({position, {}, color});
			out.push_back({cur, {}, color});
		}
		prev = cur;
	}
	// ось конуса
	out.push_back({position, {}, color});
	out.push_back({base_center, {}, color});
	return out;
}

} // namespace geometry
