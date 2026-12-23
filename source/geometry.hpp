#pragma once

// geometry.hpp - объявления всего, что связано с формой фигуры и траекториями. тут нет ничего про vulkan, только математика и массивы вершин

#include <cstdint>
#include <vector>

#include "math.hpp"

namespace geometry {

// одна вершина. порядок полей совпадает с входами вершинного шейдера (location 0, 1, 2, 3)
struct Vertex {
	math::Vec3 position; // координаты в локальной системе фигуры
	math::Vec3 normal;   // нормаль грани, нужна для освещения
	math::Vec3 color;    // процедурный цвет вершины
	math::Vec2 uv;       // текстурные координаты (лр3): куда в картинке попадает эта вершина
};

// параллелепипед задаем длинами ребер a, b, c и углами между ними
// (как ячейку кристаллической решетки):
//   alpha - угол между ребрами b и c
//   beta  - угол между ребрами a и c
//   gamma - угол между ребрами a и b
// если все углы по 90 градусов - получится обычный прямоугольный параллелепипед
struct ParallelepipedParams {
	float a = 1.3f;
	float b = 1.3f;
	float c = 2.0f;      // ребро c стоит вертикально: высокая фигура, чтобы портретная картинка не растягивалась
	float alpha = 90.0f; // градусы
	float beta = 90.0f;
	float gamma = 70.0f; // косое только основание, поэтому это все еще не прямоугольный параллелепипед
};

// как красить вершины (доп. задание 5)
enum class ColorMode : int {
	PositionRGB = 0, // координаты (x, y, z) -> цвет (r, g, b)
	Height = 1,      // градиент по высоте
	CornerHue = 2,   // у каждого из 8 углов свой оттенок
	White = 3,       // без окраски
};

// сетка с индексами (лр3): вершины лежат отдельно, а треугольники и отрезки собираются из них по номерам.
// так общие вершины не дублируются, а буферы можно целиком положить в видеопамять
struct Mesh {
	std::vector<Vertex> vertices;          // вершины граней: у каждой грани свои 4 (у граней разные нормали и uv)
	std::vector<uint32_t> indices;         // по 3 номера на треугольник
	std::vector<Vertex> edge_vertices;     // 8 углов для ребер
	std::vector<uint32_t> edge_indices;    // по 2 номера на отрезок
};

// объем = a*b*c*sqrt(volumeFactor). если volumeFactor <= 0, таких углов не бывает
float volumeFactor(const ParallelepipedParams& p);

// три вектора-ребра, которые выходят из одного угла
void edgeVectors(const ParallelepipedParams& p, math::Vec3& ea, math::Vec3& eb, math::Vec3& ec);

// вершины граней и ребер параллелепипеда.
// fit_uv = true: картинка растягивается на каждую грань целиком (одна копия на грань),
// false: картинка повторяется с постоянным размером, см. texture_repeat_per_unit
Mesh buildParallelepiped(const ParallelepipedParams& p, ColorMode mode, bool fit_uv = false);

// сколько раз текстура повторяется на одну единицу длины.
// 0.5 - значит одна картинка занимает два юнита, на грани параллелепипеда выходит примерно один-два повтора
constexpr float texture_repeat_per_unit = 0.5f;

// пол для лр3: квадрат со стороной 2*half_size в плоскости y = 0, смотрит вверх
Mesh buildFloor(float half_width, float back, float front);

// цвет из hsv (оттенок, насыщенность, яркость от 0 до 1) в rgb
math::Vec3 hsv(float h, float s, float v);

//траектории (доп. задание 3)
// все траектории замкнутые и повторяются через t = 2*pi

enum class Trajectory : int {
	Circle = 0,     // окружность
	Lissajous = 1,  // фигура лиссажу (восьмерка и т.п.) + покачивание вверх-вниз
	Trefoil = 2,    // узел-трилистник
	Rose = 3,       // роза r = R*cos(k*t) + покачивание вверх-вниз
};

struct TrajectoryParams {
	Trajectory type = Trajectory::Lissajous;
	float radius = 2.5f;     // размер траектории
	float height = 0.8f;     // насколько качается по высоте
	int freq_a = 1;          // частоты лиссажу (целые, чтобы кривая замыкалась); для розы freq_a - это k
	int freq_b = 2;
	float phase = 90.0f;     // сдвиг фаз лиссажу, градусы
};

// точка траектории в момент t
math::Vec3 trajectoryPoint(const TrajectoryParams& p, float t);

// куда летим в момент t (единичный вектор по касательной)
math::Vec3 trajectoryTangent(const TrajectoryParams& p, float t);

// вся траектория в виде отрезков, чтобы нарисовать ее линией
std::vector<Vertex> trajectoryLines(const TrajectoryParams& p, math::Vec3 color, int segments = 400);

// лабораторная 2: фигуры для сцены с освещением

// единичный куб с центром в нуле (от -0.5 до 0.5), 36 вершин. им рисуем лампочки-маркеры
std::vector<Vertex> buildCube();

// конус прожектора линиями: из точки position по направлению direction, угол при вершине
// (половина раствора) angle_deg, длина length. нужен, чтобы увидеть, куда светит прожектор
std::vector<Vertex> coneLines(math::Vec3 position, math::Vec3 direction, float angle_deg,
                              float length, math::Vec3 color);

} // namespace geometry
