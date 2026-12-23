// application.cpp - тут живет вся лабораторная.
//
// стартовый код (main.cpp и graphics_internal.cpp) поднимает окно, vulkan и imgui,
// а дальше сам дергает наши функции (они в самом низу файла):
//   initialize() - один раз при старте: создаем буферы, дескрипторы и пайплайны
//   update()     - каждый кадр перед отрисовкой: двигаем анимацию и рисуем окно настроек
//   render()     - каждый кадр: заливаем данные в буферы и записываем команды отрисовки
//   shutdown()   - при выходе: все удаляем
// все, что выше этих функций, - помощники для них.

#include "application.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

#include <imgui.h>

// stb_image - читает png/jpg/bmp/tga в массив пикселей.
// define нужен ровно в одном .cpp файле, тут лежит сама реализация библиотеки
#define STB_IMAGE_IMPLEMENTATION
#include <stb_image.h>

#include "geometry.hpp"
#include "math.hpp"

#ifndef SHADER_DIR
#define SHADER_DIR "shaders"
#endif

#ifndef ASSETS_DIR
#define ASSETS_DIR "assets"
#endif

namespace application {

namespace {

using math::Mat4;
using math::Vec3;

//  данные, которые улетают в шейдеры

// uniform-буфер сцены (set = 0, binding = 0) - общий для всех объектов: камера, проекция и общий свет
// (рассеянный и направленный). поля идут кусками по 16 байт (mat4 и vec4),
// поэтому раскладка в c++ совпадает с std140 в glsl
struct SceneUniforms {
	Mat4 view;
	Mat4 projection;
	Mat4 sun_view_projection;
	Mat4 spot_view_projection;
	float camera_pos[4];  // xyz - где стоит камера
	float dir_light[4];   // xyz - направление НА свет, w - 1: направленный свет включен
	float dir_color[4];   // rgb - цвет, a - яркость
	float ambient[4];     // rgb - цвет рассеянного света, a - яркость
	float counts[4];      // x - сколько точечных, y - сколько прожекторов, z - освещение вкл/выкл
	float shadow[4];      // x/y - сдвиг глубины солнца/прожектора, z - тени солнца, w - индекс прожектора (-1: выкл.)
};

// один точечный источник в storage-буфере (set = 0, binding = 1).
// раскладка std430: два vec4 подряд, как struct PointLight в шейдере
struct PointLightGpu {
	float position[4];  // xyz - где стоит
	float color[4];     // rgb - цвет, a - яркость
};

// один прожектор в storage-буфере (set = 0, binding = 2)
struct SpotLightGpu {
	float position[4];   // xyz - где стоит
	float direction[4];  // xyz - куда светит
	float color[4];      // rgb - цвет, a - яркость
	float cone[4];       // x - косинус внутреннего угла, y - косинус внешнего угла
};

// uniform-буфер объекта (set = 1, binding = 0). это один динамический буфер на все объекты (лр3):
// в нем лежит массив таких структур, по одной на объект, а какую читать - говорит смещение
// в vkCmdBindDescriptorSets. раньше у каждого объекта был свой буфер и свой набор
struct ObjectUniforms {
	Mat4 model;
	float color[4];     // оттенок (альбедо): текстура умножается на него
	float specular[4];  // rgb - цвет блика, a - коэффициент блика (shininess)
	float params[4];    // x - 1: умножать на цвета вершин, y - яркость свечения, z - 1: пульсация свечения, w - подсветка декора
};

// push-константа - маленький кусочек данных, который едет прямо в команде отрисовки.
// кроме выбора "грани или линии" тут же лежат параметры нетривиального сэмплирования.
// размер 32 байта, а гарантированно доступно минимум 128
struct DrawConstants {
	float params[4];   // x - 0: грани с освещением, 1: линии, 2: просто цветом без освещения (лампочки); y - 1: нетривиальное сэмплирование; z - время, секунды
	float sampling[4]; // x - скорость, y - сила волны, z - масштаб второго слоя, w - сила пульсации цвета
	float bubble[4];
};

//  состояние сцены - все, что крутится ползунками в интерфейсе

enum class Projection : int { Perspective = 0, Orthographic = 1 };
enum class Scene : int { Single = 0, PendulumWave = 1 };

// источники света, как их видит интерфейс (в шейдер они уезжают в упакованном виде, см. выше)
struct PointLight {
	Vec3 position{0.0f, 2.0f, 0.0f};
	float color[3] = {1.0f, 1.0f, 1.0f};
	float intensity = 8.0f;
};

struct SpotLight {
	Vec3 position{0.0f, 4.0f, 0.0f};
	Vec3 direction{0.0f, -1.0f, 0.0f};
	float color[3] = {1.0f, 1.0f, 1.0f};
	float intensity = 40.0f;
	float inner_angle = 15.0f;  // градусы: внутри этого угла свет в полную силу
	float outer_angle = 25.0f;  // за этим углом света нет, между ними - плавный край
};

// дополнительный объект: еще один параллелепипед со своей текстурой. форму берет у основного
struct ExtraObject {
	int texture = 0;
	float x = 0.0f;
	float z = -3.0f;
	float height = 0.0f;       // высота центра, если не стоит на полу
	bool on_floor = true;      // true - стоит на полу, высота считается сама
	float size = 1.0f;         // масштаб
	float yaw = 0.0f;          // поворот вокруг вертикали, градусы
	float spin_speed = 25.0f;  // градусов в секунду
};

constexpr Vec3 stage_camera_position{2.8f, 4.1f, 10.5f};
constexpr Vec3 stage_camera_target{-2.15f, -0.75f, -1.2f};
constexpr float stage_fov = 46.0f;

struct State {
	// доп. задание 1: проекция
	Projection projection = Projection::Perspective;
	float fov = stage_fov;             // градусы
	float near_plane = 0.1f;
	float far_plane = 100.0f;

	// свободная камера: стоит в точке и смотрит в сторону (yaw, pitch)
	Vec3 camera_position = stage_camera_position;
	float camera_yaw = -30.0f;    // градусы, 0 - смотрим вдоль -z, плюс - поворот вправо
	float camera_pitch = -22.0f;  // градусы, плюс - смотрим вверх
	float camera_speed = 4.0f;    // единиц в секунду при ходьбе на wasd

	// форма параллелепипеда
	geometry::ParallelepipedParams shape;
	bool mesh_dirty = true;  // true -> надо пересобрать вершины

	// доп. задание 2: положение, поворот, масштаб
	Vec3 position{0.3f, -0.48f, 0.9f};
	Vec3 rotation{0.0f, 12.0f, 0.0f};   // углы эйлера в градусах
	Vec3 scale{1.18f, 1.18f, 1.18f};
	bool uniform_scale = false;

	// доп. задание 3: анимация
	bool move_along_path = false;
	bool playing = true;
	float speed = 0.6f;
	float anim_time = 0.0f;            // свое время анимации, тикает только когда не на паузе
	geometry::TrajectoryParams trajectory;
	bool show_path = false;
	bool follow_tangent = true;
	float spin_speed = 19.0f;         // градусов в секунду
	int spin_axis = 1;                 // 0 - x, 1 - y, 2 - z
	float spin_angle = 0.0f;

	// доп. задания 4 и 5: цвет
	float color[3] = {1.0f, 1.0f, 1.0f};
	// по умолчанию цвета вершин белые, иначе они закрашивают текстуру
	geometry::ColorMode color_mode = geometry::ColorMode::White;
	bool show_edges = false;
	float background[3] = {0.11f, 0.12f, 0.15f};

	// текстуры. номера - это позиции в списке texture_files ниже
	int box_texture = 0;              // материал фигуры (и всех маятников): по умолчанию помни
	int floor_texture = 6;            // материал пола: черно-белая клетка
	bool show_floor = true;
	bool show_stage = true;           // стены и постеры
	bool fit_uv = true;               // растянуть картинку на каждую грань целиком (иначе она повторяется)

	std::vector<ExtraObject> extras;  // дополнительные объекты, их можно добавлять и удалять в интерфейсе

	// доп. задание 3 из лр3: свечение из emissive-карты
	float emissive_intensity = 1.0f;
	bool emissive_pulse = true;

	// доп. задание 2 из лр3: нетривиальное сэмплирование у параллелепипеда
	bool animated_sampling = false;
	float sampling_speed = 1.0f;      // скорость течения картинки
	float sampling_wave = 0.03f;      // насколько сильно волна гнет координаты
	float sampling_scale = 1.5f;      // во сколько раз второй слой мельче первого
	float sampling_pulse = 0.15f;     // сила пульсации цвета

	// доп. эффект: пузырь растет из центра картинки и раздувает ее
	bool bubble = false;
	float bubble_speed = 0.15f;
	float bubble_radius = 0.7f;
	float bubble_strength = 0.6f;
	float shader_time = 0.0f;

	// доп. задание 6: вторая сцена - маятниковая волна
	Scene scene = Scene::Single;
	int pendulum_count = 15;
	float pendulum_cycle = 30.0f;      // через столько секунд маятники снова встают в линию
	int pendulum_swings = 20;          // сколько раз качнется самый длинный маятник за цикл
	float pendulum_amplitude = 25.0f;  // градусы
	float pendulum_length = 3.5f;      // длина самого длинного маятника
	bool pendulum_playing = true;
	float pendulum_speed = 1.0f;
	float pendulum_time = 0.0f;

	// лабораторная 2: освещение
	bool lighting = true;
	float ambient_color[3] = {0.72f, 0.81f, 1.0f};
	float ambient_intensity = 0.15f;

	bool dir_enabled = true;
	bool show_sun = true;
	float dir_azimuth = -48.0f;    // откуда светит (градусы вокруг оси y)
	float dir_elevation = 38.0f;  // высота над горизонтом
	float dir_color[3] = {1.0f, 0.87f, 0.73f};
	float dir_intensity = 0.78f;

	std::vector<PointLight> point_lights;
	std::vector<SpotLight> spot_lights;
	bool orbit_lights = false;        // крутить точечные источники вокруг оси y
	float light_orbit_angle = 0.0f;   // радианы

	bool show_light_markers = false;   // яркие кубики на месте источников
	bool show_cones = false;           // конусы прожекторов линиями

	// материал по блинну-фонгу (альбедо - это "Цвет фигуры")
	float specular_color[3] = {1.0f, 1.0f, 1.0f};
	float shininess = 48.0f;

	// пол: включается и красится текстурой в разделе "Текстуры", тут только оттенок и высота
	float floor_color[3] = {0.76f, 0.72f, 0.90f};
	float floor_y = -2.0f;

	// лабораторная 4: карта теней от направленного источника (солнца)
	bool shadows = true;
	float shadow_ortho_size = 16.0f;
	float light_radius = 0.18f;
	float shadow_depth_bias = 0.00055f;
	bool spot_shadows = true;
	int shadow_spot_index = 0;
	float spot_shadow_depth_bias = 0.00035f;

	double last_time = -1.0;
};

State state;

//  vulkan-ресурсы

// буфер в памяти, которую видит процессор: пишем в него обычным memcpy по готовому указателю
struct HostBuffer {
	VkBuffer buffer = VK_NULL_HANDLE;
	VmaAllocation allocation = VK_NULL_HANDLE;
	void* mapped = nullptr;
	VkDeviceSize capacity = 0;
};

// буфер в видеопамяти (VRAM). процессор в нее напрямую не пишет: данные сначала
// кладем в промежуточный staging-буфер, а потом видеокарта сама копирует их командой vkCmdCopyBuffer
struct DeviceBuffer {
	VkBuffer buffer = VK_NULL_HANDLE;
	VmaAllocation allocation = VK_NULL_HANDLE;
	VkDeviceSize capacity = 0;
};

// текстура = картинка в видеопамяти + view (как на нее смотреть) + свой набор дескрипторов.
// набор дескрипторов у каждого материала свой (доп. задание 1): в нем динамический uniform-буфер
// со свойствами объектов (он у всех один и тот же) и сама эта текстура вместе с сэмплером
struct Texture {
	VkImage image = VK_NULL_HANDLE;
	VmaAllocation allocation = VK_NULL_HANDLE;
	VkImageView view = VK_NULL_HANDLE;
	uint32_t mip_levels = 1;
	float aspect = 1.0f;  // ширина / высота картинки, нужна, чтобы подогнать пропорции объекта под картинку
	VkDescriptorSet descriptor_set = VK_NULL_HANDLE;
};

struct TextureFile {
	const char* title;     // как называется в интерфейсе
	const char* file;      // имя файла в assets/textures
	const char* specular;  // карта блика (доп. задание 3), nullptr - блик как у обычного материала
	const char* emissive;  // карта свечения, nullptr - не светится
	bool picture;          // true - это одна картинка (персонаж), ее растягивают на грань и подгоняют пропорции;
	                       // false - узор, который повторяется
};

// картинки лежат в assets/textures. часть сгенерирована скриптом tools/generate_textures.py,
// остальные (помни, фон, клетка) и карты блика и свечения - tools/prepare_pomni_textures.py
constexpr TextureFile texture_files[] = {
	{"Помни", "pomni.png", "pomni_spec.png", "pomni_emissive.png", true},
	{"Кирпич", "brick.png", nullptr, nullptr, false},
	{"Дерево", "wood.png", nullptr, nullptr, false},
	{"Мрамор", "marble.png", "marble_spec.png", nullptr, false},
	{"Плитка", "tiles.png", nullptr, nullptr, false},
	{"Лава", "lava.png", "lava_spec.png", "lava_emissive.png", false},
	{"Чёрно-белая клетка", "checker.png", "checker_spec.png", nullptr, false},
	{"Джекс", "jax.png", nullptr, nullptr, true},
	{"Зубл", "zooble.png", nullptr, nullptr, true},
	{"Рибон", "ribbon.png", nullptr, nullptr, true},
	{"Кейн", "caine.png", nullptr, nullptr, true},
	{"Цирк (стена)", "circus.png", nullptr, nullptr, false},
	{"Помни в портале", "circus-poster-portal.png", nullptr, nullptr, false},
	{"Помни в темноте", "circus-poster-dark.png", nullptr, nullptr, false},
	{"Сплошной цвет", nullptr, nullptr, nullptr, false},
};
constexpr int texture_count = int(sizeof(texture_files) / sizeof(texture_files[0]));
constexpr int mural_texture = texture_count - 4;
constexpr int poster_portal_texture = mural_texture + 1;
constexpr int poster_dark_texture = mural_texture + 2;
constexpr int solid_texture = mural_texture + 3;
constexpr int selectable_texture_count = mural_texture;

constexpr int max_pendulums = 24;
constexpr int max_point_lights = 16;
constexpr int max_spot_lights = 16;

constexpr float cone_length = 2.5f;        // длина конуса прожектора на экране

constexpr int object_main = 0;             // параллелепипед из основной сцены
constexpr int object_world = 1;            // линии в мировых координатах: траектория, нити, перекладина, конусы
constexpr int object_floor = 2;            // пол
constexpr int object_first_pendulum = 3;   // дальше идут маятники
constexpr int object_first_point_marker = object_first_pendulum + max_pendulums;     // кубики точечных источников
constexpr int object_first_spot_marker = object_first_point_marker + max_point_lights; // кубики прожекторов
constexpr int max_extra_objects = 16;
constexpr int object_first_extra = object_first_spot_marker + max_spot_lights; // дополнительные объекты
constexpr int object_first_stage = object_first_extra + max_extra_objects;

struct StagePiece {
	Vec3 position; // высота считается от пола
	Vec3 size;
	int texture;
	float tint[3];
	float fill = 0.0f;
};

constexpr StagePiece stage_pieces[] = {
	{{ 0.0f, 4.77f, -6.00f}, {12.4f, 4.46f, 0.22f}, mural_texture,         {0.72f, 0.68f, 0.74f}, 0.34f},
	{{ 0.0f, 1.27f, -6.00f}, {12.4f, 2.54f, 0.22f}, solid_texture,         {0.42f, 0.20f, 0.36f}},
	{{ 0.0f, 2.54f, -5.84f}, {12.4f, 0.09f, 0.12f}, solid_texture,         {0.93f, 0.63f, 0.30f}, 0.28f},
	{{-6.2f, 3.50f, -1.40f}, {0.22f, 7.00f, 9.40f}, solid_texture,         {0.45f, 0.18f, 0.36f}},
	{{ 6.2f, 3.50f, -1.40f}, {0.22f, 7.00f, 9.40f}, solid_texture,         {0.29f, 0.28f, 0.52f}},
	{{ 0.0f, 0.13f, -5.85f}, {12.4f, 0.26f, 0.16f}, solid_texture,         {0.37f, 0.18f, 0.25f}},
	{{-6.0f, 0.13f, -1.40f}, {0.18f, 0.26f, 9.40f}, solid_texture,         {0.37f, 0.18f, 0.25f}},
	{{ 6.0f, 0.13f, -1.40f}, {0.18f, 0.26f, 9.40f}, solid_texture,         {0.28f, 0.19f, 0.37f}},
	{{-6.0f, 1.35f, -1.40f}, {0.12f, 0.07f, 9.40f}, solid_texture,         {0.93f, 0.63f, 0.30f}, 0.28f},
	{{ 6.0f, 1.35f, -1.40f}, {0.12f, 0.07f, 9.40f}, solid_texture,         {0.93f, 0.63f, 0.30f}, 0.28f},
	{{-3.85f, 4.60f, -5.81f}, {3.04f, 1.79f, 0.20f}, solid_texture,         {0.94f, 0.65f, 0.32f}, 0.32f},
	{{ 3.85f, 4.60f, -5.81f}, {3.04f, 1.79f, 0.20f}, solid_texture,         {0.94f, 0.65f, 0.32f}, 0.32f},
	{{-3.85f, 4.60f, -5.69f}, {2.76f, 1.55f, 0.05f}, poster_portal_texture, {1.00f, 1.00f, 1.00f}, 0.56f},
	{{ 3.85f, 4.60f, -5.69f}, {2.76f, 1.55f, 0.05f}, poster_dark_texture,   {1.00f, 1.00f, 1.00f}, 0.78f},
};
constexpr int stage_piece_count = int(sizeof(stage_pieces) / sizeof(stage_pieces[0]));
constexpr int object_sun = object_first_stage + stage_piece_count;
constexpr int object_count = object_sun + 1;

// два набора дескрипторов с разными layout (доп. задание 1 из лр2)
VkDescriptorSetLayout scene_set_layout;     // набор 0 - сцена: uniform с камерой + два storage-буфера с источниками
VkDescriptorSetLayout material_set_layout;  // набор 1 - динамический буфер объектов + текстура с сэмплером (лр3)
VkDescriptorPool descriptor_pool;
VkDescriptorSet scene_descriptor_set;
VkPipelineLayout pipeline_layout;
VkPipelineLayout shadow_pipeline_layout;
VkPipeline pipeline_triangles;
VkPipeline pipeline_lines;
VkPipeline shadow_pipeline;

VkSampler sampler;                  // один сэмплер на все текстуры: линейная фильтрация, повтор, мипмапы
VkSampler shadow_sampler;
struct ShadowMap {
	uint32_t resolution;
	VkImage image = VK_NULL_HANDLE;
	VmaAllocation allocation = VK_NULL_HANDLE;
	VkImageView view = VK_NULL_HANDLE;
	bool initialized = false;
};

ShadowMap sun_shadow{2048};
ShadowMap spot_shadow{1024};
VkFormat shadow_format = VK_FORMAT_UNDEFINED;
VkCommandPool upload_command_pool;  // из него берем командные буферы для разовых копирований
Texture textures[texture_count];           // альбедо
Texture specular_maps[texture_count];      // карты блика (у кого есть)
Texture emissive_maps[texture_count];      // карты свечения (у кого есть)
Texture default_specular;                  // заглушка 1x1 с одним черным пикселем: блика нет
Texture default_emissive;                  // такая же заглушка: свечения нет

HostBuffer scene_uniforms;
HostBuffer point_lights_buffer;     // storage-буфер: массив точечных источников
HostBuffer spot_lights_buffer;      // storage-буфер: массив прожекторов
HostBuffer object_uniforms;         // один динамический uniform-буфер: массив ObjectUniforms
VkDeviceSize object_stride = 0;     // шаг между соседними структурами в нем (с выравниванием)

// модели лежат в видеопамяти. параллелепипед пересобирается, когда меняют форму
DeviceBuffer box_vertices;
DeviceBuffer box_indices;
DeviceBuffer edge_vertices;
DeviceBuffer edge_indices;
DeviceBuffer floor_vertices;
DeviceBuffer floor_indices;
DeviceBuffer cube_vertices;         // кубик для лампочек-маркеров (без индексов, 36 вершин)

// траектория, нити маятников и конусы прожекторов меняются каждый кадр, поэтому это обычный буфер в памяти,
// которую видит процессор. отправлять каждый кадр через staging в видеопамять смысла нет
HostBuffer lines_buffer;

constexpr uint32_t box_vertex_count = 24;
constexpr uint32_t box_index_count = 36;
constexpr uint32_t edge_vertex_count = 8;
constexpr uint32_t edge_index_count = 24;
constexpr uint32_t floor_top_indices = 6;
uint32_t floor_index_count = 0;
constexpr uint32_t cube_vertex_count = 36;
uint32_t lines_vertex_count = 0;

constexpr int path_segments = 400;
constexpr int cone_vertex_count = 70; // сколько вершин-отрезков уходит на один конус (см. coneLines)
constexpr int lines_capacity = 2 * path_segments + 2 * (max_pendulums + 1) + max_spot_lights * cone_vertex_count;

// создает буфер через vma в памяти, которую видит процессор, и сразу дает на нее указатель.
// так делаем с тем, что меняется каждый кадр (uniform-буферы, линии), и со staging-буферами
bool createHostBuffer(VkDeviceSize size, VkBufferUsageFlags usage, HostBuffer& out) {
	auto& context = graphics::internal::context;

	const VkBufferCreateInfo buffer_info = {
		.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
		.size = size,
		.usage = usage,
		.sharingMode = VK_SHARING_MODE_EXCLUSIVE,
	};

	const VmaAllocationCreateInfo allocation_info = {
		.flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT |
		         VMA_ALLOCATION_CREATE_MAPPED_BIT,
		.usage = VMA_MEMORY_USAGE_AUTO,
	};

	VmaAllocationInfo info{};
	if (vmaCreateBuffer(context.allocator, &buffer_info, &allocation_info,
	                    &out.buffer, &out.allocation, &info) != VK_SUCCESS) {
		std::cerr << "Failed to create Vulkan buffer\n";
		return false;
	}

	out.mapped = info.pMappedData;
	out.capacity = size;
	return true;
}

void destroyHostBuffer(HostBuffer& b) {
	if (b.buffer != VK_NULL_HANDLE) {
		vmaDestroyBuffer(graphics::internal::context.allocator, b.buffer, b.allocation);
	}
	b = {};
}

// копирует данные в буфер (offset - с какого байта писать, нужен для динамического буфера объектов)
void uploadToBuffer(HostBuffer& b, const void* data, VkDeviceSize size, VkDeviceSize offset = 0) {
	if (offset >= b.capacity) {
		return;
	}
	size = std::min(size, b.capacity - offset);
	if (size == 0) {
		return; // например, нет ни одного источника света
	}
	std::memcpy(static_cast<char*>(b.mapped) + offset, data, size_t(size));
	// если память не host_coherent, надо сказать gpu, что мы ее поменяли
	vmaFlushAllocation(graphics::internal::context.allocator, b.allocation, offset, size);
}

// буфер в видеопамяти. VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE - просим vma выбрать память самой видеокарты.
// к usage добавляем TRANSFER_DST, потому что писать в него будет команда копирования
bool createDeviceBuffer(VkDeviceSize size, VkBufferUsageFlags usage, DeviceBuffer& out) {
	auto& context = graphics::internal::context;

	const VkBufferCreateInfo buffer_info = {
		.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
		.size = size,
		.usage = usage | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
		.sharingMode = VK_SHARING_MODE_EXCLUSIVE,
	};

	const VmaAllocationCreateInfo allocation_info = {
		.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE,
	};

	if (vmaCreateBuffer(context.allocator, &buffer_info, &allocation_info,
	                    &out.buffer, &out.allocation, nullptr) != VK_SUCCESS) {
		std::cerr << "Failed to create Vulkan device buffer\n";
		return false;
	}

	out.capacity = size;
	return true;
}

void destroyDeviceBuffer(DeviceBuffer& b) {
	if (b.buffer != VK_NULL_HANDLE) {
		vmaDestroyBuffer(graphics::internal::context.allocator, b.buffer, b.allocation);
	}
	b = {};
}

// разовые команды для gpu (копирование буфера, загрузка текстуры): берем командный буфер,
// записываем в него команды, отправляем и ждем, пока видеокарта закончит.
// ждать приходится только при старте и когда меняют форму фигуры, так что это не страшно
VkCommandBuffer beginSingleTimeCommands() {
	const VkCommandBufferAllocateInfo alloc_info = {
		.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
		.commandPool = upload_command_pool,
		.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
		.commandBufferCount = 1,
	};

	VkCommandBuffer cmd = VK_NULL_HANDLE;
	vkAllocateCommandBuffers(graphics::internal::context.device, &alloc_info, &cmd);

	const VkCommandBufferBeginInfo begin = {
		.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
		.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
	};
	vkBeginCommandBuffer(cmd, &begin);
	return cmd;
}

void endSingleTimeCommands(VkCommandBuffer cmd) {
	auto& context = graphics::internal::context;

	vkEndCommandBuffer(cmd);

	const VkSubmitInfo submit = {
		.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
		.commandBufferCount = 1,
		.pCommandBuffers = &cmd,
	};
	vkQueueSubmit(context.graphics_queue, 1, &submit, VK_NULL_HANDLE);
	vkQueueWaitIdle(context.graphics_queue);

	vkFreeCommandBuffers(context.device, upload_command_pool, 1, &cmd);
}

// кладет данные в буфер в видеопамяти. путь такой: данные -> staging-буфер (память процессора) ->
// команда vkCmdCopyBuffer -> буфер в видеопамяти. staging после копирования больше не нужен
bool uploadToDeviceBuffer(DeviceBuffer& dst, const void* data, VkDeviceSize size) {
	if (size > dst.capacity) {
		std::cerr << "Data does not fit into the device buffer\n";
		return false;
	}

	HostBuffer staging;
	if (!createHostBuffer(size, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, staging)) {
		return false;
	}
	uploadToBuffer(staging, data, size);

	VkCommandBuffer cmd = beginSingleTimeCommands();
	const VkBufferCopy region = {.srcOffset = 0, .dstOffset = 0, .size = size};
	vkCmdCopyBuffer(cmd, staging.buffer, dst.buffer, 1, &region);
	endSingleTimeCommands(cmd);

	destroyHostBuffer(staging);
	return true;
}

// картинка в видеопамяти устроена сложнее буфера: у нее есть раскладка (layout) -
// как данные лежат в памяти. для копирования она одна, для чтения в шейдере другая,
// и переключать ее надо барьером. эта функция переключает один уровень мипмапов
void transitionImageLevel(VkCommandBuffer cmd, VkImage image, uint32_t level,
                          VkImageLayout old_layout, VkImageLayout new_layout,
                          VkAccessFlags src_access, VkAccessFlags dst_access,
                          VkPipelineStageFlags src_stage, VkPipelineStageFlags dst_stage) {
	const VkImageMemoryBarrier barrier = {
		.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
		.srcAccessMask = src_access,
		.dstAccessMask = dst_access,
		.oldLayout = old_layout,
		.newLayout = new_layout,
		.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
		.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
		.image = image,
		.subresourceRange = {
			.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
			.baseMipLevel = level,
			.levelCount = 1,
			.baseArrayLayer = 0,
			.layerCount = 1,
		},
	};
	vkCmdPipelineBarrier(cmd, src_stage, dst_stage, 0, 0, nullptr, 0, nullptr, 1, &barrier);
}

// грузим картинку с диска и делаем из нее текстуру в видеопамяти:
//   1. stb_image читает файл в массив пикселей rgba (по 4 байта на пиксель)
//   2. пиксели кладем в staging-буфер
//   3. создаем VkImage в видеопамяти и копируем в него из staging
//   4. строим цепочку мипмапов - уменьшенные копии картинки (в 2, 4, 8... раз).
//      вдалеке или под острым углом на пиксель экрана попадает много текселей, и без мипмапов
//      картинка рябит. видеокарта сама берет подходящий уровень
//   5. делаем image view - то, через что шейдер смотрит на картинку
bool makeTexture(const unsigned char* pixels, int width, int height, const char* path, Texture& out) {
	auto& context = graphics::internal::context;

	const VkFormat format = VK_FORMAT_R8G8B8A8_UNORM;

	// мипмапы строим блитом (копирование с уменьшением), для него формат должен это уметь
	VkFormatProperties format_properties{};
	vkGetPhysicalDeviceFormatProperties(context.physical_device, format, &format_properties);
	const VkFormatFeatureFlags blit_features = VK_FORMAT_FEATURE_BLIT_SRC_BIT |
	                                           VK_FORMAT_FEATURE_BLIT_DST_BIT |
	                                           VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_LINEAR_BIT;
	const bool can_blit = (format_properties.optimalTilingFeatures & blit_features) == blit_features;

	// уровней столько, сколько раз можно поделить большую сторону пополам: для 512 - это 10 (512, 256, ... 1)
	out.aspect = float(width) / float(std::max(height, 1));
	out.mip_levels = can_blit ? uint32_t(std::floor(std::log2(float(std::max(width, height))))) + 1 : 1;

	// пиксели -> staging
	const VkDeviceSize image_size = VkDeviceSize(width) * VkDeviceSize(height) * 4;
	HostBuffer staging;
	if (!createHostBuffer(image_size, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, staging)) {
		return false;
	}
	uploadToBuffer(staging, pixels, image_size);

	// сама картинка. usage: TRANSFER_DST - в нее копируем, TRANSFER_SRC - из нее же делаем мипмапы,
	// SAMPLED - из нее читает шейдер
	const VkImageCreateInfo image_info = {
		.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
		.imageType = VK_IMAGE_TYPE_2D,
		.format = format,
		.extent = {uint32_t(width), uint32_t(height), 1},
		.mipLevels = out.mip_levels,
		.arrayLayers = 1,
		.samples = VK_SAMPLE_COUNT_1_BIT,
		.tiling = VK_IMAGE_TILING_OPTIMAL,
		.usage = VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
		.sharingMode = VK_SHARING_MODE_EXCLUSIVE,
		.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
	};

	const VmaAllocationCreateInfo allocation_info = {
		.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE,
	};

	if (vmaCreateImage(context.allocator, &image_info, &allocation_info,
	                   &out.image, &out.allocation, nullptr) != VK_SUCCESS) {
		std::cerr << "Failed to create Vulkan image for texture " << path << '\n';
		destroyHostBuffer(staging);
		return false;
	}

	VkCommandBuffer cmd = beginSingleTimeCommands();

	// все уровни: раскладка "неизвестно" -> "приемник копирования"
	for (uint32_t level = 0; level < out.mip_levels; ++level) {
		transitionImageLevel(cmd, out.image, level,
		                     VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
		                     0, VK_ACCESS_TRANSFER_WRITE_BIT,
		                     VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT);
	}

	// staging -> нулевой уровень (полный размер)
	const VkBufferImageCopy copy = {
		.bufferOffset = 0,
		.imageSubresource = {
			.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
			.mipLevel = 0,
			.baseArrayLayer = 0,
			.layerCount = 1,
		},
		.imageExtent = {uint32_t(width), uint32_t(height), 1},
	};
	vkCmdCopyBufferToImage(cmd, staging.buffer, out.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &copy);

	// мипмапы: каждый следующий уровень получаем из предыдущего уменьшением вдвое.
	// когда предыдущий уровень отдал данные, переводим его в раскладку для чтения шейдером
	int32_t level_width = width, level_height = height;
	for (uint32_t level = 1; level < out.mip_levels; ++level) {
		transitionImageLevel(cmd, out.image, level - 1,
		                     VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
		                     VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT,
		                     VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT);

		const int32_t next_width = std::max(level_width / 2, 1);
		const int32_t next_height = std::max(level_height / 2, 1);

		const VkImageBlit blit = {
			.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, level - 1, 0, 1},
			.srcOffsets = {{0, 0, 0}, {level_width, level_height, 1}},
			.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, level, 0, 1},
			.dstOffsets = {{0, 0, 0}, {next_width, next_height, 1}},
		};
		vkCmdBlitImage(cmd, out.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
		               out.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &blit, VK_FILTER_LINEAR);

		transitionImageLevel(cmd, out.image, level - 1,
		                     VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
		                     VK_ACCESS_TRANSFER_READ_BIT, VK_ACCESS_SHADER_READ_BIT,
		                     VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT);

		level_width = next_width;
		level_height = next_height;
	}

	// последний уровень сам никому не отдавал данные, его переводим отдельно
	transitionImageLevel(cmd, out.image, out.mip_levels - 1,
	                     VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
	                     VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT,
	                     VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT);

	endSingleTimeCommands(cmd);
	destroyHostBuffer(staging);

	const VkImageViewCreateInfo view_info = {
		.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
		.image = out.image,
		.viewType = VK_IMAGE_VIEW_TYPE_2D,
		.format = format,
		.subresourceRange = {
			.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
			.baseMipLevel = 0,
			.levelCount = out.mip_levels,
			.baseArrayLayer = 0,
			.layerCount = 1,
		},
	};
	if (vkCreateImageView(context.device, &view_info, nullptr, &out.view) != VK_SUCCESS) {
		std::cerr << "Failed to create image view for texture " << path << '\n';
		return false;
	}

	return true;
}

// читает картинку с диска (stb_image отдает массив rgba) и делает из нее текстуру
bool loadTexture(const char* path, Texture& out) {
	int width = 0, height = 0, channels = 0;
	stbi_uc* pixels = stbi_load(path, &width, &height, &channels, STBI_rgb_alpha);
	if (pixels == nullptr) {
		std::cerr << "Failed to load texture " << path << ": " << stbi_failure_reason() << '\n';
		return false;
	}
	const bool ok = makeTexture(pixels, width, height, path, out);
	stbi_image_free(pixels); // в видеопамяти копия уже есть, исходный массив не нужен
	return ok;
}

// текстура 1x1 из одного цвета - заглушка для материалов без карты блика или свечения
bool makeSolidTexture(unsigned char value, Texture& out) {
	const unsigned char pixel[4] = {value, value, value, 255};
	return makeTexture(pixel, 1, 1, "solid", out);
}

void destroyTexture(Texture& t) {
	auto& context = graphics::internal::context;
	if (t.view != VK_NULL_HANDLE) {
		vkDestroyImageView(context.device, t.view, nullptr);
	}
	if (t.image != VK_NULL_HANDLE) {
		vmaDestroyImage(context.allocator, t.image, t.allocation);
	}
	t = {};
}

// сэмплер - настройки того, как читать текстуру: фильтрация, что делать за краем картинки.
// один сэмплер на все текстуры. REPEAT - за краем картинка повторяется (нужно полу),
// LINEAR - плавное смешивание соседних текселей и соседних уровней мипмапов
bool createSampler() {
	const VkSamplerCreateInfo sampler_info = {
		.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO,
		.magFilter = VK_FILTER_LINEAR,
		.minFilter = VK_FILTER_LINEAR,
		.mipmapMode = VK_SAMPLER_MIPMAP_MODE_LINEAR,
		.addressModeU = VK_SAMPLER_ADDRESS_MODE_REPEAT,
		.addressModeV = VK_SAMPLER_ADDRESS_MODE_REPEAT,
		.addressModeW = VK_SAMPLER_ADDRESS_MODE_REPEAT,
		.anisotropyEnable = VK_FALSE,
		.maxAnisotropy = 1.0f,
		.minLod = 0.0f,
		.maxLod = VK_LOD_CLAMP_NONE,
		.borderColor = VK_BORDER_COLOR_INT_OPAQUE_BLACK,
	};

	if (vkCreateSampler(graphics::internal::context.device, &sampler_info, nullptr, &sampler) != VK_SUCCESS) {
		std::cerr << "Failed to create sampler\n";
		return false;
	}
	return true;
}

bool createShadowMap(ShadowMap& map) {
	auto& context = graphics::internal::context;
	const VkImageCreateInfo image_info = {
		.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
		.imageType = VK_IMAGE_TYPE_2D,
		.format = shadow_format,
		.extent = {map.resolution, map.resolution, 1},
		.mipLevels = 1,
		.arrayLayers = 1,
		.samples = VK_SAMPLE_COUNT_1_BIT,
		.tiling = VK_IMAGE_TILING_OPTIMAL,
		.usage = VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
		.sharingMode = VK_SHARING_MODE_EXCLUSIVE,
		.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
	};
	const VmaAllocationCreateInfo allocation_info = {.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE};
	if (vmaCreateImage(context.allocator, &image_info, &allocation_info,
	                   &map.image, &map.allocation, nullptr) != VK_SUCCESS) {
		std::cerr << "Failed to create shadow image\n";
		return false;
	}
	const VkImageViewCreateInfo view_info = {
		.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
		.image = map.image,
		.viewType = VK_IMAGE_VIEW_TYPE_2D,
		.format = shadow_format,
		.subresourceRange = {VK_IMAGE_ASPECT_DEPTH_BIT, 0, 1, 0, 1},
	};
	if (vkCreateImageView(context.device, &view_info, nullptr, &map.view) != VK_SUCCESS) {
		std::cerr << "Failed to create shadow image view\n";
		return false;
	}
	return true;
}

bool createShadowResources() {
	auto& context = graphics::internal::context;
	const VkFormat candidates[] = {
		VK_FORMAT_D32_SFLOAT,
		VK_FORMAT_D16_UNORM,
	};
	for (VkFormat candidate : candidates) {
		VkFormatProperties3 features = {.sType = VK_STRUCTURE_TYPE_FORMAT_PROPERTIES_3};
		VkFormatProperties2 properties = {
			.sType = VK_STRUCTURE_TYPE_FORMAT_PROPERTIES_2, .pNext = &features,
		};
		vkGetPhysicalDeviceFormatProperties2(context.physical_device, candidate, &properties);
		constexpr VkFormatFeatureFlags2 required = VK_FORMAT_FEATURE_2_DEPTH_STENCIL_ATTACHMENT_BIT |
		                                          VK_FORMAT_FEATURE_2_SAMPLED_IMAGE_BIT |
		                                          VK_FORMAT_FEATURE_2_SAMPLED_IMAGE_DEPTH_COMPARISON_BIT;
		if ((features.optimalTilingFeatures & required) == required) {
			shadow_format = candidate;
			break;
		}
	}
	if (shadow_format == VK_FORMAT_UNDEFINED) {
		std::cerr << "No depth format suitable for shadow sampling\n";
		return false;
	}

	const VkSamplerCreateInfo sampler_info = {
		.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO,
		.magFilter = VK_FILTER_NEAREST,
		.minFilter = VK_FILTER_NEAREST,
		.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST,
		.addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER,
		.addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER,
		.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER,
		.compareEnable = VK_FALSE,
		.compareOp = VK_COMPARE_OP_LESS,
		.minLod = 0.0f,
		.maxLod = 0.0f,
		.borderColor = VK_BORDER_COLOR_FLOAT_OPAQUE_WHITE,
	};
	if (!createShadowMap(sun_shadow) || !createShadowMap(spot_shadow)) {
		return false;
	}
	if (vkCreateSampler(context.device, &sampler_info, nullptr, &shadow_sampler) != VK_SUCCESS) {
		std::cerr << "Failed to create shadow sampler\n";
		return false;
	}
	return true;
}

void destroyShadowResources() {
	auto& context = graphics::internal::context;
	vkDestroySampler(context.device, shadow_sampler, nullptr);
	for (ShadowMap* map : {&sun_shadow, &spot_shadow}) {
		vkDestroyImageView(context.device, map->view, nullptr);
		if (map->image) vmaDestroyImage(context.allocator, map->image, map->allocation);
	}
}

bool createUploadCommandPool() {
	const VkCommandPoolCreateInfo pool_info = {
		.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
		.flags = VK_COMMAND_POOL_CREATE_TRANSIENT_BIT, // командные буферы живут недолго
		.queueFamilyIndex = graphics::internal::context.graphics_queue_index,
	};

	if (vkCreateCommandPool(graphics::internal::context.device, &pool_info, nullptr,
	                        &upload_command_pool) != VK_SUCCESS) {
		std::cerr << "Failed to create command pool for uploads\n";
		return false;
	}
	return true;
}

std::vector<char> readFile(const char* path) {
	std::ifstream file(path, std::ios::binary | std::ios::ate);
	if (!file) {
		return {};
	}
	std::vector<char> data(size_t(file.tellg()));
	file.seekg(0);
	file.read(data.data(), std::streamsize(data.size()));
	return data;
}

// читает скомпилированный шейдер (.spv) и делает из него VkShaderModule
VkShaderModule loadShader(const char* path) {
	const std::vector<char> code = readFile(path);
	if (code.empty()) {
		std::cerr << "Failed to read shader " << path << '\n';
		return VK_NULL_HANDLE;
	}

	const VkShaderModuleCreateInfo info = {
		.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
		.codeSize = code.size(),
		.pCode = reinterpret_cast<const uint32_t*>(code.data()),
	};

	VkShaderModule module = VK_NULL_HANDLE;
	if (vkCreateShaderModule(graphics::internal::context.device, &info, nullptr, &module) != VK_SUCCESS) {
		std::cerr << "Failed to create shader module " << path << '\n';
	}
	return module;
}

// берет набор дескрипторов с нужным layout из пула
VkDescriptorSet allocateDescriptorSet(VkDescriptorSetLayout layout) {
	const VkDescriptorSetAllocateInfo alloc_info = {
		.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
		.descriptorPool = descriptor_pool,
		.descriptorSetCount = 1,
		.pSetLayouts = &layout,
	};

	VkDescriptorSet set = VK_NULL_HANDLE;
	if (vkAllocateDescriptorSets(graphics::internal::context.device, &alloc_info, &set) != VK_SUCCESS) {
		std::cerr << "Failed to allocate descriptor set\n";
	}
	return set;
}

// направляет одну привязку набора (binding) на буфер. type - uniform или storage
void writeBufferDescriptor(VkDescriptorSet set, uint32_t binding, VkDescriptorType type,
						   const HostBuffer& buffer, VkDeviceSize size) {
	const VkDescriptorBufferInfo buffer_info = {
		.buffer = buffer.buffer,
		.offset = 0,
		.range = size,
	};

	const VkWriteDescriptorSet write = {
		.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
		.dstSet = set,
		.dstBinding = binding,
		.descriptorCount = 1,
		.descriptorType = type,
		.pBufferInfo = &buffer_info,
	};

	vkUpdateDescriptorSets(graphics::internal::context.device, 1, &write, 0, nullptr);
}

// создаем два layout, пул и сами наборы дескрипторов: один на сцену и по одному на каждую текстуру (материал)
bool createDescriptors() {
	auto& context = graphics::internal::context;

	// набор 0 (сцена): 0 - uniform (его видят оба шейдера), 1 и 2 - storage-буферы с источниками
	// (их читает только фрагментный шейдер, потому что свет считаем там)
	const VkDescriptorSetLayoutBinding scene_bindings[] = {
		{
			.binding = 0,
			.descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
			.descriptorCount = 1,
			.stageFlags = VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT,
		},
		{
			.binding = 1,
			.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
			.descriptorCount = 1,
			.stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT,
		},
		{
			.binding = 2,
			.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
			.descriptorCount = 1,
			.stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT,
		},
		{
			.binding = 3,
			.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
			.descriptorCount = 1,
			.stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT,
			.pImmutableSamplers = &shadow_sampler,
		},
		{
			.binding = 4,
			.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
			.descriptorCount = 1,
			.stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT,
			.pImmutableSamplers = &shadow_sampler,
		},
	};

	const VkDescriptorSetLayoutCreateInfo scene_layout_info = {
		.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
		.bindingCount = 5,
		.pBindings = scene_bindings,
	};

	if (vkCreateDescriptorSetLayout(context.device, &scene_layout_info, nullptr,
	                                &scene_set_layout) != VK_SUCCESS) {
		std::cerr << "Failed to create descriptor set layout for scene\n";
		return false;
	}

	// набор 1 (материал и объект): две привязки.
	//   0 - динамический uniform-буфер (UNIFORM_BUFFER_DYNAMIC): к смещению в наборе добавляется
	//       смещение из vkCmdBindDescriptorSets, так один набор читает свойства разных объектов
	//   1 - текстура вместе с сэмплером (COMBINED_IMAGE_SAMPLER), ее читает только фрагментный шейдер
	const VkDescriptorSetLayoutBinding material_bindings[] = {
		{
			.binding = 0,
			.descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC,
			.descriptorCount = 1,
			.stageFlags = VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT,
		},
		{
			.binding = 1,
			.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
			.descriptorCount = 1,
			.stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT,
		},
		{
			.binding = 2, // карта блика (доп. задание 3)
			.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
			.descriptorCount = 1,
			.stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT,
		},
		{
			.binding = 3, // карта свечения (доп. задание 3)
			.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
			.descriptorCount = 1,
			.stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT,
		},
	};

	const VkDescriptorSetLayoutCreateInfo material_layout_info = {
		.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
		.bindingCount = 4,
		.pBindings = material_bindings,
	};

	if (vkCreateDescriptorSetLayout(context.device, &material_layout_info, nullptr,
	                                &material_set_layout) != VK_SUCCESS) {
		std::cerr << "Failed to create descriptor set layout for materials\n";
		return false;
	}

	// пул: 1 набор на сцену + по набору на каждую текстуру. в размерах пула считаем дескрипторы каждого типа
	const uint32_t set_count = 1 + texture_count;

	const VkDescriptorPoolSize pool_sizes[] = {
		{VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1},
		{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 2},
		{VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC, texture_count},
		{VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 2 + 3 * texture_count}, // карта теней + материалы
	};

	const VkDescriptorPoolCreateInfo pool_info = {
		.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
		.maxSets = set_count,
		.poolSizeCount = 4,
		.pPoolSizes = pool_sizes,
	};

	if (vkCreateDescriptorPool(context.device, &pool_info, nullptr, &descriptor_pool) != VK_SUCCESS) {
		std::cerr << "Failed to create descriptor pool\n";
		return false;
	}

	scene_descriptor_set = allocateDescriptorSet(scene_set_layout);
	if (scene_descriptor_set == VK_NULL_HANDLE) {
		return false;
	}
	writeBufferDescriptor(scene_descriptor_set, 0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
						  scene_uniforms, sizeof(SceneUniforms));
	// storage-буферы привязываем целиком (VK_WHOLE_SIZE): сколько источников реально лежит - скажет counts
	writeBufferDescriptor(scene_descriptor_set, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
						  point_lights_buffer, VK_WHOLE_SIZE);
	writeBufferDescriptor(scene_descriptor_set, 2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
						  spot_lights_buffer, VK_WHOLE_SIZE);
	const ShadowMap* maps[] = {&sun_shadow, &spot_shadow};
	for (uint32_t i = 0; i < 2; ++i) {
		const VkDescriptorImageInfo image = {
			VK_NULL_HANDLE, maps[i]->view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
		};
		const VkWriteDescriptorSet write = {
			.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
			.dstSet = scene_descriptor_set,
			.dstBinding = 3 + i,
			.descriptorCount = 1,
			.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
			.pImageInfo = &image,
		};
		vkUpdateDescriptorSets(context.device, 1, &write, 0, nullptr);
	}

	// у каждой текстуры свой набор. буфер объектов во всех один и тот же, отличается только картинка.
	// range - размер ОДНОЙ структуры ObjectUniforms: шейдер видит окно такого размера, а динамическое
	// смещение двигает это окно по большому буферу
	const VkDescriptorBufferInfo object_buffer_info = {
		.buffer = object_uniforms.buffer,
		.offset = 0,
		.range = sizeof(ObjectUniforms),
	};

	for (int i = 0; i < texture_count; ++i) {
		Texture& texture = textures[i];
		texture.descriptor_set = allocateDescriptorSet(material_set_layout);
		if (texture.descriptor_set == VK_NULL_HANDLE) {
			return false;
		}

		// у материала есть своя карта блика или свечения - берем ее, иначе служебную текстуру с одним черным пикселем
		const VkImageView specular_view = texture_files[i].specular ? specular_maps[i].view : default_specular.view;
		const VkImageView emissive_view = texture_files[i].emissive ? emissive_maps[i].view : default_emissive.view;

		const VkDescriptorImageInfo image_infos[3] = {
			{sampler, texture.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL},
			{sampler, specular_view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL},
			{sampler, emissive_view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL},
		};

		const VkWriteDescriptorSet writes[] = {
			{
				.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
				.dstSet = texture.descriptor_set,
				.dstBinding = 0,
				.descriptorCount = 1,
				.descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC,
				.pBufferInfo = &object_buffer_info,
			},
			{
				.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
				.dstSet = texture.descriptor_set,
				.dstBinding = 1,
				.descriptorCount = 1,
				.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
				.pImageInfo = &image_infos[0],
			},
			{
				.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
				.dstSet = texture.descriptor_set,
				.dstBinding = 2,
				.descriptorCount = 1,
				.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
				.pImageInfo = &image_infos[1],
			},
			{
				.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
				.dstSet = texture.descriptor_set,
				.dstBinding = 3,
				.descriptorCount = 1,
				.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
				.pImageInfo = &image_infos[2],
			},
		};
		vkUpdateDescriptorSets(context.device, 4, writes, 0, nullptr);
	}

	return true;
}

// собирает графический пайплайн. шейдеры у граней и линий одни и те же,
// отличаются топология (треугольники или отрезки) и настройки растеризации
VkPipeline createPipeline(VkShaderModule vert, VkShaderModule frag,
                          VkPrimitiveTopology topology, bool is_lines) {
	auto& context = graphics::internal::context;

	const VkPipelineShaderStageCreateInfo stages[] = {
		{
			.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
			.stage = VK_SHADER_STAGE_VERTEX_BIT,
			.module = vert,
			.pName = "main",
		},
		{
			.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
			.stage = VK_SHADER_STAGE_FRAGMENT_BIT,
			.module = frag,
			.pName = "main",
		},
	};

	// формат вершины: один буфер, четыре атрибута (позиция, нормаль, цвет и текстурные координаты)
	const VkVertexInputBindingDescription binding = {
		.binding = 0,
		.stride = sizeof(geometry::Vertex),
		.inputRate = VK_VERTEX_INPUT_RATE_VERTEX,
	};

	const VkVertexInputAttributeDescription attributes[] = {
		{.location = 0, .binding = 0, .format = VK_FORMAT_R32G32B32_SFLOAT,
		 .offset = offsetof(geometry::Vertex, position)},
		{.location = 1, .binding = 0, .format = VK_FORMAT_R32G32B32_SFLOAT,
		 .offset = offsetof(geometry::Vertex, normal)},
		{.location = 2, .binding = 0, .format = VK_FORMAT_R32G32B32_SFLOAT,
		 .offset = offsetof(geometry::Vertex, color)},
		{.location = 3, .binding = 0, .format = VK_FORMAT_R32G32_SFLOAT,
		 .offset = offsetof(geometry::Vertex, uv)},
	};

	const VkPipelineVertexInputStateCreateInfo vertex_input = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO,
		.vertexBindingDescriptionCount = 1,
		.pVertexBindingDescriptions = &binding,
		.vertexAttributeDescriptionCount = 4,
		.pVertexAttributeDescriptions = attributes,
	};

	const VkPipelineInputAssemblyStateCreateInfo input_assembly = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO,
		.topology = topology,
	};

	// viewport и scissor задаем динамически, чтобы не пересоздавать
	// пайплайн каждый раз, когда меняется размер окна
	const VkPipelineViewportStateCreateInfo viewport = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO,
		.viewportCount = 1,
		.scissorCount = 1,
	};

	// для граней включаем отсечение задних граней и чуть-чуть сдвигаем глубину назад (depth bias), чтобы ребра поверх граней не мерцали (z-fighting)
	const VkPipelineRasterizationStateCreateInfo rasterization = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO,
		.polygonMode = VK_POLYGON_MODE_FILL,
		.cullMode = VkCullModeFlags(is_lines ? VK_CULL_MODE_NONE : VK_CULL_MODE_BACK_BIT),
		.frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE,
		.depthBiasEnable = is_lines ? VK_FALSE : VK_TRUE,
		.depthBiasConstantFactor = 1.0f,
		.depthBiasSlopeFactor = 1.0f,
		.lineWidth = 1.0f,
	};

	const VkPipelineMultisampleStateCreateInfo multisample = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO,
		.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT,
	};

	const VkPipelineDepthStencilStateCreateInfo depth_stencil = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO,
		.depthTestEnable = VK_TRUE,
		.depthWriteEnable = VK_TRUE,
		.depthCompareOp = VK_COMPARE_OP_LESS_OR_EQUAL,
	};

	const VkPipelineColorBlendAttachmentState blend_attachment = {
		.blendEnable = VK_FALSE,
		.colorWriteMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT |
		                  VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT,
	};

	const VkPipelineColorBlendStateCreateInfo color_blend = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO,
		.attachmentCount = 1,
		.pAttachments = &blend_attachment,
	};

	const VkDynamicState dynamic_states[] = {
		VK_DYNAMIC_STATE_VIEWPORT,
		VK_DYNAMIC_STATE_SCISSOR,
	};

	const VkPipelineDynamicStateCreateInfo dynamic = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO,
		.dynamicStateCount = 2,
		.pDynamicStates = dynamic_states,
	};

	const VkGraphicsPipelineCreateInfo info = {
		.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
		.stageCount = 2,
		.pStages = stages,
		.pVertexInputState = &vertex_input,
		.pInputAssemblyState = &input_assembly,
		.pViewportState = &viewport,
		.pRasterizationState = &rasterization,
		.pMultisampleState = &multisample,
		.pDepthStencilState = &depth_stencil,
		.pColorBlendState = &color_blend,
		.pDynamicState = &dynamic,
		.layout = pipeline_layout,
		.renderPass = context.render_pass,
		.subpass = 0,
	};

	VkPipeline pipeline = VK_NULL_HANDLE;
	if (vkCreateGraphicsPipelines(context.device, VK_NULL_HANDLE, 1, &info, nullptr,
	                              &pipeline) != VK_SUCCESS) {
		std::cerr << "Failed to create graphics pipeline\n";
	}
	return pipeline;
}

VkPipeline createShadowPipeline(VkShaderModule vert) {
	auto& context = graphics::internal::context;
	const VkPipelineShaderStageCreateInfo stage = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
		.stage = VK_SHADER_STAGE_VERTEX_BIT,
		.module = vert,
		.pName = "main",
	};
	const VkVertexInputBindingDescription binding = {
		.binding = 0, .stride = sizeof(geometry::Vertex), .inputRate = VK_VERTEX_INPUT_RATE_VERTEX,
	};
	const VkVertexInputAttributeDescription position = {
		0, 0, VK_FORMAT_R32G32B32_SFLOAT, offsetof(geometry::Vertex, position),
	};
	const VkPipelineVertexInputStateCreateInfo vertex_input = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO,
		.vertexBindingDescriptionCount = 1, .pVertexBindingDescriptions = &binding,
		.vertexAttributeDescriptionCount = 1, .pVertexAttributeDescriptions = &position,
	};
	const VkPipelineInputAssemblyStateCreateInfo input_assembly = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO,
		.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST,
	};
	const VkPipelineViewportStateCreateInfo viewport = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO,
		.viewportCount = 1, .scissorCount = 1,
	};
	const VkPipelineRasterizationStateCreateInfo rasterization = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO,
		.depthClampEnable = VK_FALSE,
		.rasterizerDiscardEnable = VK_FALSE,
		.polygonMode = VK_POLYGON_MODE_FILL,
		.cullMode = VK_CULL_MODE_NONE,
		.frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE,
		.depthBiasEnable = VK_TRUE,
		.lineWidth = 1.0f,
	};
	const VkPipelineMultisampleStateCreateInfo multisample = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO,
		.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT,
	};
	const VkPipelineDepthStencilStateCreateInfo depth = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO,
		.depthTestEnable = VK_TRUE, .depthWriteEnable = VK_TRUE,
		.depthCompareOp = VK_COMPARE_OP_LESS_OR_EQUAL,
	};
	const VkDynamicState dynamic_states[] = {
		VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR, VK_DYNAMIC_STATE_DEPTH_BIAS,
	};
	const VkPipelineDynamicStateCreateInfo dynamic = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO,
		.dynamicStateCount = 3,
		.pDynamicStates = dynamic_states,
	};
	const VkPipelineRenderingCreateInfo rendering = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO,
		.colorAttachmentCount = 0,
		.depthAttachmentFormat = shadow_format,
	};
	const VkGraphicsPipelineCreateInfo info = {
		.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
		.pNext = &rendering,
		.stageCount = 1, .pStages = &stage,
		.pVertexInputState = &vertex_input, .pInputAssemblyState = &input_assembly,
		.pViewportState = &viewport, .pRasterizationState = &rasterization,
		.pMultisampleState = &multisample, .pDepthStencilState = &depth,
		.pDynamicState = &dynamic, .layout = shadow_pipeline_layout,
		.renderPass = VK_NULL_HANDLE,
	};
	VkPipeline result = VK_NULL_HANDLE;
	if (vkCreateGraphicsPipelines(context.device, VK_NULL_HANDLE, 1, &info, nullptr, &result) != VK_SUCCESS) {
		std::cerr << "Failed to create shadow graphics pipeline\n";
	}
	return result;
}

// pipeline layout (какие наборы и push-константы ждут шейдеры) + два пайплайна
bool createPipelines() {
	auto& context = graphics::internal::context;

	// push-константы читает только фрагментный шейдер (раньше было еще и вершинным)
	const VkPushConstantRange push_range = {
		.stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT,
		.offset = 0,
		.size = sizeof(DrawConstants),
	};

	// set = 0 - данные сцены, set = 1 - динамический буфер объектов + текстура
	const VkDescriptorSetLayout set_layouts[] = {scene_set_layout, material_set_layout};

	const VkPipelineLayoutCreateInfo layout_info = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
		.setLayoutCount = 2,
		.pSetLayouts = set_layouts,
		.pushConstantRangeCount = 1,
		.pPushConstantRanges = &push_range,
	};

	if (vkCreatePipelineLayout(context.device, &layout_info, nullptr, &pipeline_layout) != VK_SUCCESS) {
		std::cerr << "Failed to create pipeline layout\n";
		return false;
	}
	const VkPushConstantRange shadow_push = {
		.stageFlags = VK_SHADER_STAGE_VERTEX_BIT, .size = sizeof(uint32_t),
	};
	const VkPipelineLayoutCreateInfo shadow_layout_info = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
		.setLayoutCount = 2, .pSetLayouts = set_layouts,
		.pushConstantRangeCount = 1, .pPushConstantRanges = &shadow_push,
	};
	if (vkCreatePipelineLayout(context.device, &shadow_layout_info, nullptr, &shadow_pipeline_layout) != VK_SUCCESS) {
		std::cerr << "Failed to create shadow pipeline layout\n";
		return false;
	}

	VkShaderModule vert = loadShader(SHADER_DIR "/mesh.vert.spv");
	VkShaderModule frag = loadShader(SHADER_DIR "/mesh.frag.spv");
	VkShaderModule shadow_vert = loadShader(SHADER_DIR "/shadow.vert.spv");
	if (vert == VK_NULL_HANDLE || frag == VK_NULL_HANDLE || shadow_vert == VK_NULL_HANDLE) {
		return false;
	}

	pipeline_triangles = createPipeline(vert, frag, VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST, false);
	pipeline_lines = createPipeline(vert, frag, VK_PRIMITIVE_TOPOLOGY_LINE_LIST, true);
	shadow_pipeline = createShadowPipeline(shadow_vert);

	// шейдерные модули нужны только пока создаем пайплайн, потом их можно удалить
	vkDestroyShaderModule(context.device, vert, nullptr);
	vkDestroyShaderModule(context.device, frag, nullptr);
	vkDestroyShaderModule(context.device, shadow_vert, nullptr);

	return pipeline_triangles != VK_NULL_HANDLE && pipeline_lines != VK_NULL_HANDLE && shadow_pipeline != VK_NULL_HANDLE;
}

// пересобирает вершины параллелепипеда (поменяли форму или раскраску) и заливает их в видеопамять.
// раньше писали прямо в буферы процессором, теперь каждый раз идем через staging.
// форма меняется только когда двигают ползунок, поэтому это не тормозит
void rebuildMesh() {
	const geometry::Mesh mesh = geometry::buildParallelepiped(state.shape, state.color_mode, state.fit_uv);

	uploadToDeviceBuffer(box_vertices, mesh.vertices.data(), mesh.vertices.size() * sizeof(geometry::Vertex));
	uploadToDeviceBuffer(box_indices, mesh.indices.data(), mesh.indices.size() * sizeof(uint32_t));
	uploadToDeviceBuffer(edge_vertices, mesh.edge_vertices.data(), mesh.edge_vertices.size() * sizeof(geometry::Vertex));
	uploadToDeviceBuffer(edge_indices, mesh.edge_indices.data(), mesh.edge_indices.size() * sizeof(uint32_t));

	state.mesh_dirty = false;
}

// кубик для лампочек не меняется, поэтому заливаем его в видеопамять один раз при старте
bool uploadCube() {
	const auto cube = geometry::buildCube();
	auto meshes = cube;
	meshes.reserve(2 * cube.size());
	for (auto vertex : cube) {
		// В нижней части circus.png нарисован пол. Для стены используем только верхние 64%.
		vertex.uv.y *= 0.64f;
		meshes.push_back(vertex);
	}
	return uploadToDeviceBuffer(cube_vertices, meshes.data(), meshes.size() * sizeof(geometry::Vertex));
}

//  матрицы

// камера: куда она смотрит. yaw - поворот вокруг вертикали (0 - смотрим вдоль -z),
// pitch - наклон вверх/вниз. единичный вектор из сферических координат
Vec3 cameraForward() {
	const float yaw = math::radians(state.camera_yaw);
	const float pitch = math::radians(state.camera_pitch);
	return Vec3{
		std::sin(yaw) * std::cos(pitch),
		std::sin(pitch),
		-std::cos(yaw) * std::cos(pitch),
	};
}

// вправо от камеры (горизонтально, потому что наклона вбок у нас нет)
Vec3 cameraRight() {
	return math::normalize(math::cross(cameraForward(), Vec3{0.0f, 1.0f, 0.0f}));
}

// матрица вида: камера стоит в camera_position и смотрит вперед
Mat4 viewMatrix() {
	return math::lookAt(state.camera_position, state.camera_position + cameraForward(), Vec3{0.0f, 1.0f, 0.0f});
}

// разворачивает камеру так, чтобы центр сцены был ровно по центру кадра.
// обратная задача к cameraForward: по направлению находим yaw и pitch
void aimCamera(Vec3 target = {}) {
	const Vec3 d = math::normalize(target - state.camera_position);
	state.camera_yaw = std::atan2(d.x, -d.z) * 180.0f / math::pi;
	state.camera_pitch = std::clamp(std::asin(d.y) * 180.0f / math::pi, -89.0f, 89.0f);
}

// ставит камеру в точку и сразу смотрит на центр сцены
void placeCamera(Vec3 position, Vec3 target = {}) {
	state.camera_position = position;
	aimCamera(target);
}

// доп. задание 1: перспективная или ортографическая матрица
Mat4 projectionMatrix(float aspect) {
	if (state.projection == Projection::Perspective) {
		return math::perspective(math::radians(state.fov), aspect, state.near_plane, state.far_plane);
	}

	// размер ортографического окна подбираем так, чтобы в центре сцены масштаб
	// совпадал с перспективой - тогда при переключении картинка не прыгает.
	// высота окна = 2 * d * tan(fov / 2)
	const float distance = std::max(math::length(state.camera_position), 1.0f);
	const float half_h = distance * std::tan(math::radians(state.fov) * 0.5f);
	const float half_w = half_h * aspect;
	return math::orthographic(-half_w, half_w, -half_h, half_h, state.near_plane, state.far_plane);
}

// доп. задания 2 и 3: собираем матрицу модели параллелепипеда
Mat4 modelMatrix() {
	Vec3 translation = state.position;
	Mat4 orientation = Mat4::identity();

	if (state.move_along_path) {
		translation = translation + geometry::trajectoryPoint(state.trajectory, state.anim_time);

		if (state.follow_tangent) {
			// разворачиваем фигуру, чтобы ее локальная ось x смотрела туда, куда она летит (по касательной к траектории)
			const Vec3 forward = geometry::trajectoryTangent(state.trajectory, state.anim_time);
			Vec3 up{0.0f, 1.0f, 0.0f};
			if (std::fabs(math::dot(forward, up)) > 0.99f) {
				up = {1.0f, 0.0f, 0.0f};
			}
			const Vec3 side = math::normalize(math::cross(forward, up));
			const Vec3 true_up = math::cross(side, forward);
			orientation = math::basis(forward, true_up, math::cross(forward, true_up));
		}
	}

	const float spin = math::radians(state.spin_angle);
	const Mat4 spin_matrix = state.spin_axis == 0 ? math::rotateX(spin)
	                       : state.spin_axis == 1 ? math::rotateY(spin)
	                                              : math::rotateZ(spin);

	const Vec3 euler{
		math::radians(state.rotation.x),
		math::radians(state.rotation.y),
		math::radians(state.rotation.z),
	};

	// M = T * R_траектории * R_вращения * R_пользователя * S
	// читаем справа налево: сначала масштаб, потом повороты, в конце перенос
	return math::translate(translation) * orientation * spin_matrix *
	       math::rotateEuler(euler) * math::scale(state.scale);
}

// маятниковая волна (доп. задание 6) - прикол с несколькими объектами 
// идея: за цикл T самый длинный маятник качается n раз, следующий n+1, n+2 и т.д.
// через T секунд все снова в одной фазе и встают в линию, а между этим рисуют змейку.
// частота i-го: w_i = 2*pi*(n + i) / T. длину берем из формулы периода маятника
// T = 2*pi*sqrt(L/g): L ~ 1/w^2, значит L_i = L_max * (n / (n + i))^2
constexpr float pendulum_top = 2.0f;      // высота перекладины
constexpr float pendulum_spacing = 0.55f; // расстояние между маятниками

// точка подвеса i-го маятника - маятники стоят в ряд вдоль оси x
Vec3 pendulumPivot(int i) {
	const float x = (float(i) - float(state.pendulum_count - 1) * 0.5f) * pendulum_spacing;
	return {x, pendulum_top, 0.0f};
}

// матрица i-го грузика, а заодно его центр. он нужен, чтобы нарисовать нить)
Mat4 pendulumMatrix(int i, Vec3& bob_center) {
	const float n = float(state.pendulum_swings);
	const float omega = 2.0f * math::pi * (n + float(i)) / state.pendulum_cycle;
	const float length = state.pendulum_length * (n / (n + float(i))) * (n / (n + float(i)));
	const float angle = math::radians(state.pendulum_amplitude) * std::cos(omega * state.pendulum_time);

	const Vec3 pivot = pendulumPivot(i);
	// поворот вокруг оси x переводит точку (0, -L, 0) в (0, -L*cos(a), -L*sin(a))
	bob_center = pivot + Vec3{0.0f, -length * std::cos(angle), -length * std::sin(angle)};

	// цепочка преобразований: перенос в точку подвеса -> поворот на угол -> сдвиг вниз на длину нити -> уменьшаем параллелепипед до размера грузика
	return math::translate(pivot) * math::rotateX(angle) *
	       math::translate({0.0f, -length, 0.0f}) * math::scale({0.2f, 0.2f, 0.2f});
}

// записывает матрицу и материал объекта в его ячейку динамического uniform-буфера.
// ячейка номер index начинается с байта index * object_stride
void writeObject(int index, const Mat4& model, const float color[3], bool use_vertex_colors,
				 const float specular[3], float shininess, float emissive = 0.0f, float fill = 0.0f) {
	ObjectUniforms data{};
	data.model = model;
	data.color[0] = color[0];
	data.color[1] = color[1];
	data.color[2] = color[2];
	data.color[3] = 1.0f;
	data.specular[0] = specular[0];
	data.specular[1] = specular[1];
	data.specular[2] = specular[2];
	data.specular[3] = shininess;
	data.params[0] = use_vertex_colors ? 1.0f : 0.0f;
	data.params[1] = emissive;
	data.params[2] = state.emissive_pulse ? 1.0f : 0.0f;
	data.params[3] = fill;
	uploadToBuffer(object_uniforms, &data, sizeof(data), VkDeviceSize(index) * object_stride);
}

// направление НА направленный свет из двух углов: азимут (вокруг оси y) и высота над горизонтом
Vec3 directionToLight() {
	const float az = math::radians(state.dir_azimuth);
	const float el = math::radians(state.dir_elevation);
	return Vec3{std::cos(el) * std::sin(az), std::sin(el), std::cos(el) * std::cos(az)};
}

Mat4 sunShadowMatrix() {
	const Vec3 center{0.0f, state.floor_y, 0.0f};
	const Vec3 to_light = directionToLight();
	const Vec3 eye = center + to_light * 30.0f;
	const Vec3 up = std::fabs(to_light.y) > 0.99f ? Vec3{0.0f, 0.0f, 1.0f} : Vec3{0.0f, 1.0f, 0.0f};
	const Mat4 view = math::lookAt(eye, center, up);
	const float half = std::max(state.shadow_ortho_size, 2.0f) * 0.5f;
	const Mat4 projection = math::orthographic(-half, half, -half, half, 0.1f, 70.0f);
	return projection * view;
}

// где точечный источник на самом деле: если включено вращение, поворачиваем его вокруг оси y
Vec3 pointLightPosition(const PointLight& light) {
	if (!state.orbit_lights) {
		return light.position;
	}
	const float c = std::cos(state.light_orbit_angle);
	const float s = std::sin(state.light_orbit_angle);
	return Vec3{light.position.x * c + light.position.z * s, light.position.y,
				-light.position.x * s + light.position.z * c};
}

// направление прожектора с защитой: нулевой вектор нормализовать нельзя, тогда светим вниз
Vec3 spotLightDirection(const SpotLight& light) {
	const Vec3 d = math::normalize(light.direction);
	return math::length(d) < 0.5f ? Vec3{0.0f, -1.0f, 0.0f} : d;
}

Mat4 spotShadowMatrix(const SpotLight& light) {
	const Vec3 direction = spotLightDirection(light);
	const Vec3 up = std::fabs(direction.y) > 0.99f ? Vec3{0.0f, 0.0f, 1.0f} : Vec3{0.0f, 1.0f, 0.0f};
	const Mat4 view = math::lookAt(light.position, light.position + direction, up);
	const Mat4 projection = math::perspective(math::radians(2.0f * light.outer_angle), 1.0f, 0.15f, 80.0f);
	return projection * view;
}

// новый источник получает свой оттенок, чтобы их было легко различать
void pickLightColor(float color[3], size_t index) {
	const math::Vec3 c = geometry::hsv(std::fmod(float(index) * 0.21f, 1.0f), 0.5f, 1.0f);
	color[0] = c.x;
	color[1] = c.y;
	color[2] = c.z;
}

// Помни на переднем плане, остальные персонажи полукругом за ней.
void addDefaultExtras() {
	const int characters[] = {7, 8, 9, 10}; // Джекс, Зубл, Рибон, Кейн
	const Vec3 positions[] = {{-3.8f, 0.0f, -1.0f}, {-2.28f, 0.0f, -3.3f},
	                          {1.25f, 0.0f, -3.6f}, {3.8f, 0.0f, -1.45f}};
	const float sizes[] = {1.16f, 1.13f, 1.09f, 1.12f};
	const float yaws[] = {24.0f, 17.0f, 4.0f, 350.0f};
	for (int i = 0; i < 4; ++i) {
		ExtraObject extra;
		extra.texture = characters[i];
		extra.x = positions[i].x;
		extra.z = positions[i].z;
		extra.size = sizes[i];
		extra.yaw = yaws[i];
		extra.spin_speed = 0.0f;
		state.extras.push_back(extra);
	}
}

void addDefaultLights() {
	PointLight pink;
	pink.position = {-4.0f, 1.6f, -2.5f};
	pink.color[0] = 1.0f; pink.color[1] = 0.32f; pink.color[2] = 0.50f;
	pink.intensity = 4.0f;

	PointLight blue;
	blue.position = {4.0f, 2.1f, -1.8f};
	blue.color[0] = 0.35f; blue.color[1] = 0.59f; blue.color[2] = 1.0f;
	blue.intensity = 5.0f;

	SpotLight key;
	key.position = {2.7f, 5.2f, 3.6f};
	key.direction = math::normalize(Vec3{-0.4f, -1.3f, -0.75f} - key.position);
	key.color[0] = 0.62f; key.color[1] = 0.76f; key.color[2] = 1.0f;
	key.intensity = 45.0f;
	key.inner_angle = 19.0f;
	key.outer_angle = 32.0f;
	state.point_lights = {pink, blue};
	state.spot_lights = {key};
}

//  интерфейс (imgui)

// управление камерой. wasd - ходим, q/e - вниз/вверх, shift - быстрее.
// мышка и тачпад!! тянем левой кнопкой (одним тапом) - поворачиваем голову, колесо (или двумя пальцами водим) - вперед/назад
void handleInput(float dt) {
	ImGuiIO& io = ImGui::GetIO();

	// пока печатаем что-то в окне imgui, клавиши камеру не двигают
	if (!io.WantCaptureKeyboard) {
		const Vec3 forward = cameraForward();
		const Vec3 right = cameraRight();
		const float step = state.camera_speed * dt * (io.KeyShift ? 3.0f : 1.0f);

		if (ImGui::IsKeyDown(ImGuiKey_W)) state.camera_position = state.camera_position + forward * step;
		if (ImGui::IsKeyDown(ImGuiKey_S)) state.camera_position = state.camera_position - forward * step;
		if (ImGui::IsKeyDown(ImGuiKey_D)) state.camera_position = state.camera_position + right * step;
		if (ImGui::IsKeyDown(ImGuiKey_A)) state.camera_position = state.camera_position - right * step;
		if (ImGui::IsKeyDown(ImGuiKey_E)) state.camera_position.y += step;
		if (ImGui::IsKeyDown(ImGuiKey_Q)) state.camera_position.y -= step;
	}

	if (io.WantCaptureMouse) {
		return; // мышь над окном imgui - камеру не трогаем
	}

	if (ImGui::IsMouseDragging(ImGuiMouseButton_Left, 0.0f)) {
		state.camera_yaw += io.MouseDelta.x * 0.25f;
		if (state.camera_yaw > 180.0f) state.camera_yaw -= 360.0f;
		if (state.camera_yaw < -180.0f) state.camera_yaw += 360.0f;
		// мышь вниз - смотрим вниз
		state.camera_pitch = std::clamp(state.camera_pitch - io.MouseDelta.y * 0.25f, -89.0f, 89.0f);
	}

	if (io.MouseWheel != 0.0f) {
		state.camera_position = state.camera_position + cameraForward() * (io.MouseWheel * 0.5f);
	}
}

// выпадающий список текстур. возвращает true, если выбрали другую
bool textureCombo(const char* label, int& current) {
	bool changed = false;
	if (ImGui::BeginCombo(label, texture_files[current].title)) {
		for (int i = 0; i < selectable_texture_count; ++i) {
			const bool selected = (i == current);
			if (ImGui::Selectable(texture_files[i].title, selected)) {
				current = i;
				changed = true;
			}
			if (selected) {
				ImGui::SetItemDefaultFocus();
			}
		}
		ImGui::EndCombo();
	}
	return changed;
}

// окно с настройками. imgui работает так: каждый кадр мы заново описываем все элементы,
// а он сам их рисует и меняет наши переменные, когда двигаешь ползунок
void drawInterface() {
	ImGui::SetNextWindowPos(ImVec2(10, 10), ImGuiCond_FirstUseEver);
	ImGui::SetNextWindowSize(ImVec2(400, ImGui::GetIO().DisplaySize.y - 20.0f), ImGuiCond_FirstUseEver);
	ImGui::Begin("Параметры");

	ImGui::TextWrapped("ЛКМ — поворот камеры · WASD — ходьба · Q/E — высота · Shift — быстрее");

	int scene = int(state.scene);
	ImGui::RadioButton("Сцена цирка", &scene, int(Scene::Single));
	ImGui::SameLine();
	ImGui::RadioButton("Маятники##scene", &scene, int(Scene::PendulumWave));
	if (scene != int(state.scene)) {
		state.scene = Scene(scene);
		if (state.scene == Scene::PendulumWave) {
			state.pendulum_time = 0.0f; // начинаем с ровной линии
			placeCamera({4.0f, 3.4f, 8.5f});
		}
	}
	const bool pendulums = state.scene == Scene::PendulumWave;

	if (ImGui::CollapsingHeader("Карта теней (ЛР4)", ImGuiTreeNodeFlags_DefaultOpen)) {
		ImGui::PushItemWidth(132.0f);
		ImGui::Checkbox("Тени от солнца", &state.shadows);
		ImGui::SameLine();
		ImGui::Checkbox("Показать солнце", &state.show_sun);
		ImGui::SliderFloat("Сторона области", &state.shadow_ortho_size, 6.0f, 40.0f, "%.1f");
		ImGui::Text("Площадь ортопроекции: %.1f ед.²", state.shadow_ortho_size * state.shadow_ortho_size);
		ImGui::SliderFloat("Сдвиг глубины солнца", &state.shadow_depth_bias, 0.0f, 0.005f, "%.5f");
		ImGui::SliderFloat(
    		"Радиус источника (полутень)",
    		&state.light_radius,
    		0.01f,
    		0.8f,
    		"%.2f"
		);
		ImGui::Checkbox("Тени от прожектора", &state.spot_shadows);
		if (!state.spot_lights.empty()) {
			char label[32];
			std::snprintf(label, sizeof(label), "Прожектор %d", state.shadow_spot_index + 1);
			if (ImGui::BeginCombo("Источник тени", label)) {
				for (int i = 0; i < int(state.spot_lights.size()); ++i) {
					std::snprintf(label, sizeof(label), "Прожектор %d", i + 1);
					if (ImGui::Selectable(label, i == state.shadow_spot_index)) {
						state.shadow_spot_index = i;
					}
				}
				ImGui::EndCombo();
			}
			ImGui::SliderFloat("Сдвиг глубины прожектора", &state.spot_shadow_depth_bias,
			                   0.0f, 0.005f, "%.5f");
		} else {
			ImGui::TextDisabled("Добавь источник в разделе «Прожекторы»");
		}
		ImGui::PopItemWidth();
	}

	// камера: позиция, поворот, угол обзора
	if (ImGui::CollapsingHeader("Камера", ImGuiTreeNodeFlags_DefaultOpen)) {
		int p = int(state.projection);
		ImGui::RadioButton("Перспективная", &p, int(Projection::Perspective));
		ImGui::SameLine();
		ImGui::RadioButton("Ортографическая", &p, int(Projection::Orthographic));
		state.projection = Projection(p);

		ImGui::DragFloat3("Позиция##camera", &state.camera_position.x, 0.05f, -50.0f, 50.0f, "%.2f");
		ImGui::SliderFloat("Рысканье (yaw)", &state.camera_yaw, -180.0f, 180.0f, "%.0f°");
		ImGui::SliderFloat("Тангаж (pitch)", &state.camera_pitch, -89.0f, 89.0f, "%.0f°");
		ImGui::SliderFloat("Угол обзора", &state.fov, 20.0f, 120.0f, "%.0f°");
		ImGui::SliderFloat("Скорость ходьбы", &state.camera_speed, 0.5f, 15.0f, "%.1f");

		if (ImGui::Button("Смотреть на центр")) {
			aimCamera();
		}
		ImGui::SameLine();
		if (ImGui::Button("Сбросить камеру")) {
			state.fov = stage_fov;
			placeCamera(stage_camera_position, stage_camera_target);
		}
	}

	// форма параллелепипеда
	if (ImGui::CollapsingHeader("Параллелепипед")) {
		geometry::ParallelepipedParams edited = state.shape;
		bool changed = false;
		changed |= ImGui::SliderFloat("Ребро a", &edited.a, 0.2f, 4.0f, "%.2f");
		changed |= ImGui::SliderFloat("Ребро b", &edited.b, 0.2f, 4.0f, "%.2f");
		changed |= ImGui::SliderFloat("Ребро c", &edited.c, 0.2f, 4.0f, "%.2f");
		changed |= ImGui::SliderFloat("α (b, c)", &edited.alpha, 20.0f, 160.0f, "%.0f°");
		changed |= ImGui::SliderFloat("β (a, c)", &edited.beta, 20.0f, 160.0f, "%.0f°");
		changed |= ImGui::SliderFloat("γ (a, b)", &edited.gamma, 20.0f, 160.0f, "%.0f°");

		if (ImGui::Button("Прямоугольный")) {
			edited.alpha = edited.beta = edited.gamma = 90.0f;
			changed = true;
		}
		ImGui::SameLine();
		if (ImGui::Button("По умолчанию")) {
			edited = {};
			changed = true;
		}

		// вообще не любые три угла дают параллелепипед - объем должен быть больше нуля
		if (changed) {
			if (geometry::volumeFactor(edited) > 1e-3f) {
				state.shape = edited;
				state.mesh_dirty = true;
			}
		}

		const float volume = state.shape.a * state.shape.b * state.shape.c *
		                     std::sqrt(std::max(0.0f, geometry::volumeFactor(state.shape)));
		ImGui::Text("Объём V = %.3f", volume);
	}

	// доп. задание 6: маятники
	if (pendulums && ImGui::CollapsingHeader("Маятниковая волна", ImGuiTreeNodeFlags_DefaultOpen)) {
		if (ImGui::Button(state.pendulum_playing ? "Пауза##p" : "Воспроизвести##p", ImVec2(130, 0))) {
			state.pendulum_playing = !state.pendulum_playing;
		}
		ImGui::SameLine();
		if (ImGui::Button("Запустить заново")) {
			state.pendulum_time = 0.0f;
		}

		ImGui::SliderFloat("Скорость##p", &state.pendulum_speed, 0.0f, 3.0f, "%.2f");
		ImGui::SliderInt("Количество", &state.pendulum_count, 3, max_pendulums);
		ImGui::SliderFloat("Амплитуда", &state.pendulum_amplitude, 5.0f, 45.0f, "%.0f°");
		ImGui::SliderFloat("Длина цикла", &state.pendulum_cycle, 10.0f, 90.0f, "%.0f с");
		ImGui::SliderInt("Колебаний за цикл", &state.pendulum_swings, 5, 40);

		char progress[32];
		std::snprintf(progress, sizeof(progress), "%.1f / %.0f с", state.pendulum_time, state.pendulum_cycle);
		ImGui::ProgressBar(state.pendulum_time / state.pendulum_cycle, ImVec2(-1, 0), progress);

		if (ImGui::Button("Вид сверху")) {
			placeCamera({0.0f, 12.0f, 0.5f});
		}
		ImGui::SameLine();
		if (ImGui::Button("Вид сбоку")) {
			placeCamera({12.0f, 0.5f, 0.0f});
		}
		ImGui::SameLine();
		if (ImGui::Button("Вид 3/4")) {
			placeCamera({4.0f, 3.4f, 8.5f});
		}
	}

	//доп. задание 2: положение, поворот, масштаб
	if (!pendulums && ImGui::CollapsingHeader("Положение, поворот, масштаб", ImGuiTreeNodeFlags_DefaultOpen)) {
		ImGui::DragFloat3("Позиция", &state.position.x, 0.02f, -10.0f, 10.0f, "%.2f");
		ImGui::SliderFloat3("Поворот XYZ", &state.rotation.x, -180.0f, 180.0f, "%.0f°");

		ImGui::Checkbox("Равномерный масштаб", &state.uniform_scale);
		if (state.uniform_scale) {
			if (ImGui::SliderFloat("Масштаб", &state.scale.x, 0.1f, 3.0f, "%.2f")) {
				state.scale.y = state.scale.z = state.scale.x;
			}
		} else {
			ImGui::SliderFloat3("Масштаб XYZ", &state.scale.x, 0.1f, 3.0f, "%.2f");
		}

		if (ImGui::Button("Сбросить преобразования")) {
			state.position = {};
			state.rotation = {};
			state.scale = {1.0f, 1.0f, 1.0f};
		}
	}

	// ---------- доп. задание 3: анимация ----------
	if (!pendulums && ImGui::CollapsingHeader("Анимация", ImGuiTreeNodeFlags_DefaultOpen)) {
		if (ImGui::Button(state.playing ? "Пауза" : "Воспроизвести", ImVec2(130, 0))) {
			state.playing = !state.playing;
		}
		ImGui::SameLine();
		if (ImGui::Button("В начало")) {
			state.anim_time = 0.0f;
			state.spin_angle = 0.0f;
		}

		ImGui::SliderFloat("Скорость", &state.speed, 0.0f, 3.0f, "%.2f");

		ImGui::SeparatorText("Траектория");
		ImGui::Checkbox("Двигаться по траектории", &state.move_along_path);

		const char* names[] = {"Окружность", "Фигура Лиссажу", "Узел-трилистник", "Роза"};
		int type = int(state.trajectory.type);
		ImGui::Combo("Тип", &type, names, IM_ARRAYSIZE(names));
		state.trajectory.type = geometry::Trajectory(type);

		ImGui::SliderFloat("Радиус", &state.trajectory.radius, 0.5f, 6.0f, "%.2f");
		if (state.trajectory.type != geometry::Trajectory::Circle) {
			ImGui::SliderFloat("Амплитуда по высоте", &state.trajectory.height, 0.0f, 3.0f, "%.2f");
		}
		if (state.trajectory.type == geometry::Trajectory::Lissajous) {
			ImGui::SliderInt("Частота X", &state.trajectory.freq_a, 1, 5);
			ImGui::SliderInt("Частота Z", &state.trajectory.freq_b, 1, 5);
			ImGui::SliderFloat("Сдвиг фаз", &state.trajectory.phase, 0.0f, 180.0f, "%.0f°");
		}
		if (state.trajectory.type == geometry::Trajectory::Rose) {
			ImGui::SliderInt("Лепестки k", &state.trajectory.freq_a, 1, 7);
		}

		ImGui::Checkbox("Показывать траекторию", &state.show_path);
		ImGui::Checkbox("Разворачивать по направлению движения", &state.follow_tangent);

		ImGui::SeparatorText("Вращение вокруг своей оси");
		ImGui::SliderFloat("Угловая скорость", &state.spin_speed, -360.0f, 360.0f, "%.0f°/с");
		ImGui::Combo("Ось", &state.spin_axis, "X\0Y\0Z\0");
	}

	//доп. задания 4 и 5: цвет
	if (ImGui::CollapsingHeader("Цвет", ImGuiTreeNodeFlags_DefaultOpen)) {
		ImGui::ColorEdit3("Цвет фигуры (альбедо)", state.color);

		const char* modes[] = {"Координаты XYZ → RGB", "Градиент по высоте", "Оттенок вершины", "Без окраски (белый)"};
		int mode = int(state.color_mode);
		if (ImGui::Combo("Цвета вершин", &mode, modes, IM_ARRAYSIZE(modes))) {
			state.color_mode = geometry::ColorMode(mode);
			state.mesh_dirty = true;
		}
		ImGui::TextDisabled("Итоговый цвет = текстура × цвет фигуры × цвет вершины");

		ImGui::Checkbox("Рёбра", &state.show_edges);
		ImGui::ColorEdit3("Фон", state.background);
	}

	// лр3: текстуры
	if (ImGui::CollapsingHeader("Текстуры", ImGuiTreeNodeFlags_DefaultOpen)) {
		textureCombo(pendulums ? "Текстура грузиков" : "Текстура фигуры", state.box_texture);

		ImGui::Checkbox("Стены и постеры", &state.show_stage);
		if (ImGui::Checkbox("Растянуть картинку на каждую грань", &state.fit_uv)) {
			state.mesh_dirty = true;
		}

		ImGui::Checkbox("Пол", &state.show_floor);
		if (state.show_floor) {
			ImGui::SameLine();
			ImGui::SetNextItemWidth(160.0f);
			textureCombo("##floor_texture", state.floor_texture);
		}
		ImGui::TextDisabled("Цвет фигуры работает как оттенок: текстура × цвет");

		// доп. задание 3: карты блика и свечения. у Помни, Мрамора, Лавы и Клетки они есть
		ImGui::SeparatorText("Карты блика и свечения");
		ImGui::SliderFloat("Яркость свечения", &state.emissive_intensity, 0.0f, 3.0f, "%.2f");
		ImGui::Checkbox("Пульсация свечения", &state.emissive_pulse);
		ImGui::TextDisabled("Блик берется из specular-карты, свечение из emissive-карты");

		// доп. задание 2: нетривиальное сэмплирование. только для одной фигуры, поэтому в сцене с маятниками его нет
		if (!pendulums) {
			ImGui::SeparatorText("Нетривиальное сэмплирование");
			ImGui::Checkbox("Включить для фигуры", &state.animated_sampling);
			ImGui::TextDisabled("Лучше всего видно на текстуре «Лава»");
			if (state.animated_sampling) {
				ImGui::SliderFloat("Скорость течения", &state.sampling_speed, 0.0f, 4.0f, "%.2f");
				ImGui::SliderFloat("Сила волны", &state.sampling_wave, 0.0f, 0.15f, "%.3f");
				ImGui::SliderFloat("Масштаб второго слоя", &state.sampling_scale, 0.5f, 4.0f, "%.2f");
				ImGui::SliderFloat("Пульсация цвета", &state.sampling_pulse, 0.0f, 0.5f, "%.2f");
			}

			ImGui::SeparatorText("Пузырь");
			ImGui::Checkbox("Пузырь", &state.bubble);
			ImGui::TextDisabled("");
			if (state.bubble) {
				ImGui::SliderFloat("Скорость роста", &state.bubble_speed, 0.02f, 1.0f, "%.2f");
				ImGui::SliderFloat("Максимальный радиус", &state.bubble_radius, 0.2f, 1.0f, "%.2f");
				ImGui::SliderFloat("Сила надувания", &state.bubble_strength, 0.0f, 0.9f, "%.2f");
			}
		}
	}

	// дополнительные объекты: еще параллелепипеды с выбранными текстурами
	if (ImGui::CollapsingHeader("Дополнительные объекты", ImGuiTreeNodeFlags_DefaultOpen)) {
		ImGui::Text("Объектов: %d из %d", int(state.extras.size()), max_extra_objects);
		if (int(state.extras.size()) < max_extra_objects) {
			ImGui::SameLine();
			if (ImGui::Button("Добавить##extra")) {
				ExtraObject extra;
				// каждая новая текстура по кругу, чтобы объекты отличались, и ставим по сетке
				const int n = int(state.extras.size());
				extra.texture = (n % 4) + 7;
				extra.x = -4.5f + 1.5f * float(n % 7);
				extra.z = -1.0f - 2.5f * float(n / 7);
				state.extras.push_back(extra);
			}
		}

		int to_remove = -1;
		for (int i = 0; i < int(state.extras.size()); ++i) {
			ExtraObject& extra = state.extras[i];
			ImGui::PushID(2000 + i);
			if (ImGui::TreeNode("extra", "Объект %d: %s", i + 1, texture_files[extra.texture].title)) {
				textureCombo("Текстура", extra.texture);
				ImGui::DragFloat("x", &extra.x, 0.05f, -20.0f, 20.0f, "%.2f");
				ImGui::DragFloat("z", &extra.z, 0.05f, -20.0f, 20.0f, "%.2f");
				ImGui::Checkbox("Стоит на полу", &extra.on_floor);
				if (!extra.on_floor) {
					ImGui::DragFloat("Высота", &extra.height, 0.05f, -10.0f, 10.0f, "%.2f");
				}
				ImGui::SliderFloat("Масштаб", &extra.size, 0.2f, 3.0f, "%.2f");
				ImGui::SliderFloat("Поворот", &extra.yaw, 0.0f, 360.0f, "%.0f°");
				ImGui::SliderFloat("Вращение", &extra.spin_speed, -180.0f, 180.0f, "%.0f°/с");
				if (ImGui::Button("Удалить")) {
					to_remove = i;
				}
				ImGui::TreePop();
			}
			ImGui::PopID();
		}
		if (to_remove >= 0) {
			state.extras.erase(state.extras.begin() + to_remove);
		}
	}

	// лабораторная 2: свет
	if (ImGui::CollapsingHeader("Свет", ImGuiTreeNodeFlags_DefaultOpen)) {
		ImGui::Checkbox("Освещение", &state.lighting);

		ImGui::SeparatorText("Рассеянный свет (ambient)");
		ImGui::ColorEdit3("Цвет##ambient", state.ambient_color);
		ImGui::SliderFloat("Яркость##ambient", &state.ambient_intensity, 0.0f, 1.0f, "%.2f");

		ImGui::SeparatorText("Направленный свет");
		ImGui::Checkbox("Включен##dir", &state.dir_enabled);
		ImGui::SliderFloat("Азимут##dir", &state.dir_azimuth, -180.0f, 180.0f, "%.0f°");
		ImGui::SliderFloat("Высота##dir", &state.dir_elevation, -90.0f, 90.0f, "%.0f°");
		ImGui::ColorEdit3("Цвет##dir", state.dir_color);
		ImGui::SliderFloat("Яркость##dir", &state.dir_intensity, 0.0f, 3.0f, "%.2f");

		ImGui::SeparatorText("Показ источников");
		ImGui::Checkbox("Лампочки", &state.show_light_markers);
		ImGui::SameLine();
		ImGui::Checkbox("Конусы прожекторов", &state.show_cones);
		ImGui::Checkbox("Вращать точечные источники вокруг центра", &state.orbit_lights);
	}

	// точечные источники: добавление, удаление и параметры каждого
	if (ImGui::CollapsingHeader("Точечные источники")) {
		ImGui::Text("Источников: %d из %d", int(state.point_lights.size()), max_point_lights);
		if (int(state.point_lights.size()) < max_point_lights) {
			ImGui::SameLine();
			if (ImGui::Button("Добавить##point")) {
				PointLight light;
				pickLightColor(light.color, state.point_lights.size());
				state.point_lights.push_back(light);
			}
		}

		int to_remove = -1;
		for (int i = 0; i < int(state.point_lights.size()); ++i) {
			PointLight& light = state.point_lights[i];
			ImGui::PushID(i); // одинаковые подписи у разных источников не конфликтуют
			if (ImGui::TreeNodeEx("point", ImGuiTreeNodeFlags_DefaultOpen, "Источник %d", i + 1)) {
				ImGui::DragFloat3("Позиция", &light.position.x, 0.05f, -20.0f, 20.0f, "%.2f");
				ImGui::ColorEdit3("Цвет", light.color);
				ImGui::DragFloat("Яркость", &light.intensity, 0.1f, 0.0f, 500.0f, "%.1f");
				if (ImGui::Button("Удалить")) {
					to_remove = i;
				}
				ImGui::TreePop();
			}
			ImGui::PopID();
		}
		if (to_remove >= 0) {
			state.point_lights.erase(state.point_lights.begin() + to_remove);
		}
	}

	// прожекторы
	if (ImGui::CollapsingHeader("Прожекторы")) {
		ImGui::Text("Прожекторов: %d из %d", int(state.spot_lights.size()), max_spot_lights);
		if (int(state.spot_lights.size()) < max_spot_lights) {
			ImGui::SameLine();
			if (ImGui::Button("Добавить##spot")) {
				SpotLight light;
				pickLightColor(light.color, state.spot_lights.size() + 3);
				state.spot_lights.push_back(light);
			}
		}

		int to_remove = -1;
		for (int i = 0; i < int(state.spot_lights.size()); ++i) {
			SpotLight& light = state.spot_lights[i];
			ImGui::PushID(1000 + i);
			if (ImGui::TreeNodeEx("spot", ImGuiTreeNodeFlags_DefaultOpen, "Прожектор %d", i + 1)) {
				ImGui::DragFloat3("Позиция", &light.position.x, 0.05f, -20.0f, 20.0f, "%.2f");
				ImGui::DragFloat3("Направление", &light.direction.x, 0.01f, -1.0f, 1.0f, "%.2f");
				if (ImGui::Button("Навести на центр")) {
					light.direction = Vec3{0.0f, 0.0f, 0.0f} - light.position;
				}
				ImGui::ColorEdit3("Цвет", light.color);
				ImGui::DragFloat("Яркость", &light.intensity, 0.2f, 0.0f, 1000.0f, "%.1f");

				// внутренний угол не может быть больше внешнего
				ImGui::SliderFloat("Внешний угол", &light.outer_angle, 1.0f, 80.0f, "%.0f°");
				ImGui::SliderFloat("Внутренний угол", &light.inner_angle, 0.0f, light.outer_angle, "%.0f°");
				light.inner_angle = std::min(light.inner_angle, light.outer_angle);

				if (ImGui::Button("Удалить")) {
					to_remove = i;
				}
				ImGui::TreePop();
			}
			ImGui::PopID();
		}
		if (to_remove >= 0) {
			state.spot_lights.erase(state.spot_lights.begin() + to_remove);
			if (to_remove < state.shadow_spot_index) --state.shadow_spot_index;
			state.shadow_spot_index = std::min(state.shadow_spot_index,
			                                  std::max(0, int(state.spot_lights.size()) - 1));
		}
	}

	// материал по блинну-фонгу: альбедо задается в разделе "Цвет" (цвет фигуры)
	if (ImGui::CollapsingHeader("Материал и пол")) {
		ImGui::ColorEdit3("Цвет блика", state.specular_color);
		ImGui::SliderFloat("Коэффициент блика", &state.shininess, 1.0f, 256.0f, "%.0f");

		ImGui::SeparatorText("Пол");
		ImGui::TextDisabled("Включение пола и его текстура - в разделе «Текстуры»");
		ImGui::ColorEdit3("Цвет пола (оттенок)", state.floor_color);
		ImGui::SliderFloat("Высота пола", &state.floor_y, -6.0f, 0.0f, "%.1f");
	}

	ImGui::Separator();
	ImGui::Text("%.0f кадров/с", ImGui::GetIO().Framerate);

	ImGui::End();
}

}

//  функции, которые дергает main.cpp один раз при старте

bool initialize() {
	// шрифт с кириллицей - стандартный шрифт imgui умеет только латиницу
	ImGuiIO& io = ImGui::GetIO();
	if (io.Fonts->AddFontFromFileTTF(ASSETS_DIR "/fonts/DejaVuSans.ttf", 16.0f) == nullptr) {
		std::cerr << "Failed to load font, Cyrillic text will not be displayed\n";
	}
	ImGui::GetStyle().FrameRounding = 3.0f;
	ImGui::GetStyle().WindowRounding = 5.0f;

	// структуры в динамическом буфере должны начинаться с адресов, кратных minUniformBufferOffsetAlignment
	// (видеокарта разрешает смещать uniform-буфер только на такой шаг), поэтому между ними бывают пустые байты.
	// формула округления вверх: (размер + шаг - 1) / шаг * шаг
	VkPhysicalDeviceProperties properties{};
	vkGetPhysicalDeviceProperties(graphics::internal::context.physical_device, &properties);
	const VkDeviceSize alignment = std::max<VkDeviceSize>(properties.limits.minUniformBufferOffsetAlignment, 1);
	object_stride = (sizeof(ObjectUniforms) + alignment - 1) / alignment * alignment;

	if (!createUploadCommandPool() ||
	    !createHostBuffer(sizeof(SceneUniforms), VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT, scene_uniforms) ||
	    !createHostBuffer(max_point_lights * sizeof(PointLightGpu), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, point_lights_buffer) ||
	    !createHostBuffer(max_spot_lights * sizeof(SpotLightGpu), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, spot_lights_buffer) ||
	    !createHostBuffer(object_count * object_stride, VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT, object_uniforms) ||
	    !createHostBuffer(lines_capacity * sizeof(geometry::Vertex), VK_BUFFER_USAGE_VERTEX_BUFFER_BIT, lines_buffer)) {
		return false;
	}

	// Плита заходит до середины стен, передняя кромка совпадает с их торцами.
	const StagePiece& rear = stage_pieces[0];
	const StagePiece& side = stage_pieces[3];
	const geometry::Mesh floor_mesh = geometry::buildFloor(rear.size.x * 0.5f, rear.position.z,
	                                                      side.position.z + side.size.z * 0.5f);
	floor_index_count = uint32_t(floor_mesh.indices.size());
	// модели в видеопамяти. размеры известны заранее: форма меняется, а число вершин остается тем же
	if (!createDeviceBuffer(box_vertex_count * sizeof(geometry::Vertex), VK_BUFFER_USAGE_VERTEX_BUFFER_BIT, box_vertices) ||
	    !createDeviceBuffer(box_index_count * sizeof(uint32_t), VK_BUFFER_USAGE_INDEX_BUFFER_BIT, box_indices) ||
	    !createDeviceBuffer(edge_vertex_count * sizeof(geometry::Vertex), VK_BUFFER_USAGE_VERTEX_BUFFER_BIT, edge_vertices) ||
	    !createDeviceBuffer(edge_index_count * sizeof(uint32_t), VK_BUFFER_USAGE_INDEX_BUFFER_BIT, edge_indices) ||
	    !createDeviceBuffer(floor_mesh.vertices.size() * sizeof(geometry::Vertex), VK_BUFFER_USAGE_VERTEX_BUFFER_BIT, floor_vertices) ||
	    !createDeviceBuffer(floor_index_count * sizeof(uint32_t), VK_BUFFER_USAGE_INDEX_BUFFER_BIT, floor_indices) ||
	    !createDeviceBuffer(2 * cube_vertex_count * sizeof(geometry::Vertex), VK_BUFFER_USAGE_VERTEX_BUFFER_BIT, cube_vertices)) {
		return false;
	}

	// пол не меняется, заливаем один раз
	if (!uploadToDeviceBuffer(floor_vertices, floor_mesh.vertices.data(), floor_mesh.vertices.size() * sizeof(geometry::Vertex)) ||
	    !uploadToDeviceBuffer(floor_indices, floor_mesh.indices.data(), floor_mesh.indices.size() * sizeof(uint32_t))) {
		return false;
	}

	// текстуры с диска и сэмплер. наборы дескрипторов собираем после них, им нужны готовые image view
	for (int i = 0; i < texture_count; ++i) {
		const std::string dir = ASSETS_DIR "/textures/";
		if (i == solid_texture) {
			if (!makeSolidTexture(255, textures[i])) return false;
		} else if (!loadTexture((dir + texture_files[i].file).c_str(), textures[i])) {
			return false;
		}
		// доп. задание 3: карты блика и свечения, если они есть у этого материала
		if (texture_files[i].specular && !loadTexture((dir + texture_files[i].specular).c_str(), specular_maps[i])) {
			return false;
		}
		if (texture_files[i].emissive && !loadTexture((dir + texture_files[i].emissive).c_str(), emissive_maps[i])) {
			return false;
		}
	}
	if (!makeSolidTexture(0, default_specular) || !makeSolidTexture(0, default_emissive)) {
		return false;
	}

	if (!createSampler() || !createShadowResources() || !createDescriptors() || !createPipelines()) {
		return false;
	}

	placeCamera(stage_camera_position, stage_camera_target);
	addDefaultLights();
	addDefaultExtras();
	rebuildMesh();
	return uploadCube();
}

// при выходе удаляем все, что создали
void shutdown() {
	auto& context = graphics::internal::context;
	vkQueueWaitIdle(context.graphics_queue);

	vkDestroyPipeline(context.device, pipeline_lines, nullptr);
	vkDestroyPipeline(context.device, pipeline_triangles, nullptr);
	vkDestroyPipeline(context.device, shadow_pipeline, nullptr);
	vkDestroyPipelineLayout(context.device, pipeline_layout, nullptr);
	vkDestroyPipelineLayout(context.device, shadow_pipeline_layout, nullptr);
	vkDestroyDescriptorPool(context.device, descriptor_pool, nullptr); // наборы удаляются вместе с пулом
	vkDestroyDescriptorSetLayout(context.device, material_set_layout, nullptr);
	vkDestroyDescriptorSetLayout(context.device, scene_set_layout, nullptr);

	vkDestroySampler(context.device, sampler, nullptr);
	destroyShadowResources();
	for (Texture& texture : textures) {
		destroyTexture(texture);
	}
	for (Texture& texture : specular_maps) {
		destroyTexture(texture);
	}
	for (Texture& texture : emissive_maps) {
		destroyTexture(texture);
	}
	destroyTexture(default_specular);
	destroyTexture(default_emissive);

	destroyDeviceBuffer(cube_vertices);
	destroyDeviceBuffer(floor_indices);
	destroyDeviceBuffer(floor_vertices);
	destroyDeviceBuffer(edge_indices);
	destroyDeviceBuffer(edge_vertices);
	destroyDeviceBuffer(box_indices);
	destroyDeviceBuffer(box_vertices);

	destroyHostBuffer(lines_buffer);
	destroyHostBuffer(object_uniforms);
	destroyHostBuffer(spot_lights_buffer);
	destroyHostBuffer(point_lights_buffer);
	destroyHostBuffer(scene_uniforms);

	vkDestroyCommandPool(context.device, upload_command_pool, nullptr);
}

// каждый кадр перед отрисовкой: двигаем время и рисуем интерфейс
void update(double time) {
	const float dt = state.last_time < 0.0 ? 0.0f : float(time - state.last_time);
	state.last_time = time;

	// время анимации копится только когда она играет, поэтому пауза и смена скорости не дают рывков
	if (state.playing) {
		state.anim_time = std::fmod(state.anim_time + dt * state.speed, 2.0f * math::pi);
		state.spin_angle = std::fmod(state.spin_angle + dt * state.speed * state.spin_speed, 360.0f);
	}

	for (ExtraObject& extra : state.extras) {
		extra.yaw = std::fmod(extra.yaw + dt * extra.spin_speed, 360.0f);
	}

	if (state.pendulum_playing) {
		state.pendulum_time = std::fmod(state.pendulum_time + dt * state.pendulum_speed, state.pendulum_cycle);
	}

	// время для шейдера. fmod, чтобы число не росло бесконечно и sin не терял точность за долгую работу
	state.shader_time = std::fmod(state.shader_time + dt, 1000.0f);

	// источники, которые крутятся вокруг центра, делают оборот примерно за 12 секунд
	if (state.orbit_lights) {
		state.light_orbit_angle = std::fmod(state.light_orbit_angle + dt * 0.5f, 2.0f * math::pi);
	}

	handleInput(dt);
	drawInterface();
}

// каждый кадр: заливаем данные в буферы и записываем команды отрисовки
void render(const graphics::internal::FrameData& fd) {
	auto& context = graphics::internal::context;
	if (fd.command_buffer == VK_NULL_HANDLE) {
		return;
	}

	// prepare() уже дождался fence прошлого кадра, значит gpu
	// больше не читает наши буферы и их можно спокойно перезаписывать
	if (state.mesh_dirty) {
		rebuildMesh();
	}

	const bool pendulums = state.scene == Scene::PendulumWave;
	const float white[3] = {1.0f, 1.0f, 1.0f};
	const float no_specular[3] = {0.0f, 0.0f, 0.0f};
	const float floor_specular[3] = {0.6f, 0.6f, 0.6f}; // блик дальше умножается на specular-карту пола

	//1. данные объектов
	std::vector<geometry::Vertex> lines; // линии в мировых координатах

	if (!pendulums) {
		writeObject(object_main, modelMatrix(), state.color, true, state.specular_color, state.shininess,
				    state.emissive_intensity);

		if (state.show_path && state.move_along_path) {
			lines = geometry::trajectoryLines(state.trajectory, Vec3{0.95f, 0.85f, 0.35f}, path_segments);
			for (geometry::Vertex& v : lines) {
				v.position = v.position + state.position; // траектория крутится вокруг позиции фигуры
			}
		}
	} else {
		const Vec3 string_color{0.7f, 0.7f, 0.75f};

		// перекладина
		lines.push_back({pendulumPivot(0) - Vec3{0.3f, 0.0f, 0.0f}, {}, string_color});
		lines.push_back({pendulumPivot(state.pendulum_count - 1) + Vec3{0.3f, 0.0f, 0.0f}, {}, string_color});

		for (int i = 0; i < state.pendulum_count; ++i) {
			Vec3 bob;
			const Mat4 model = pendulumMatrix(i, bob);

			// радуга, умноженная на цвет из интерфейса
			const Vec3 rainbow = geometry::hsv(float(i) / float(state.pendulum_count), 0.7f, 1.0f);
			const float color[3] = {rainbow.x * state.color[0], rainbow.y * state.color[1], rainbow.z * state.color[2]};
			writeObject(object_first_pendulum + i, model, color, false, state.specular_color, state.shininess,
			            state.emissive_intensity);

			// нить от точки подвеса до грузика
			lines.push_back({pendulumPivot(i), {}, string_color});
			lines.push_back({bob, {}, string_color});
		}
	}

	// пол
	writeObject(object_floor, math::translate({0.0f, state.floor_y, 0.0f}), state.floor_color, false,
				floor_specular, 64.0f);


	//2. источники света -> storage-буферы
	std::vector<PointLightGpu> points;
	for (int i = 0; i < int(state.point_lights.size()); ++i) {
		const PointLight& light = state.point_lights[i];
		const Vec3 pos = pointLightPosition(light);

		PointLightGpu gpu{};
		gpu.position[0] = pos.x;
		gpu.position[1] = pos.y;
		gpu.position[2] = pos.z;
		gpu.color[0] = light.color[0];
		gpu.color[1] = light.color[1];
		gpu.color[2] = light.color[2];
		gpu.color[3] = light.intensity;
		points.push_back(gpu);

		// лампочка: кубик цвета источника (в шейдере рисуется без освещения)
		writeObject(object_first_point_marker + i, math::translate(pos) * math::scale({0.18f, 0.18f, 0.18f}),
					light.color, false, no_specular, 1.0f);
	}

	std::vector<SpotLightGpu> spots;
	for (int i = 0; i < int(state.spot_lights.size()); ++i) {
		const SpotLight& light = state.spot_lights[i];
		const Vec3 dir = spotLightDirection(light);

		SpotLightGpu gpu{};
		gpu.position[0] = light.position.x;
		gpu.position[1] = light.position.y;
		gpu.position[2] = light.position.z;
		gpu.direction[0] = dir.x;
		gpu.direction[1] = dir.y;
		gpu.direction[2] = dir.z;
		gpu.color[0] = light.color[0];
		gpu.color[1] = light.color[1];
		gpu.color[2] = light.color[2];
		gpu.color[3] = light.intensity;
		// в шейдере сравниваем не углы, а их косинусы - так не нужен acos для каждого пикселя
		gpu.cone[0] = std::cos(math::radians(light.inner_angle));
		gpu.cone[1] = std::cos(math::radians(light.outer_angle));
		spots.push_back(gpu);

		writeObject(object_first_spot_marker + i, math::translate(light.position) * math::scale({0.24f, 0.24f, 0.24f}),
					light.color, false, no_specular, 1.0f);

		// конус белыми линиями: вершина в прожекторе, угол при вершине = внешний угол
		if (state.show_cones) {
			const std::vector<geometry::Vertex> cone =
				geometry::coneLines(light.position, dir, light.outer_angle, cone_length, Vec3{1.0f, 1.0f, 1.0f});
			lines.insert(lines.end(), cone.begin(), cone.end());
		}
	}

	uploadToBuffer(point_lights_buffer, points.data(), points.size() * sizeof(PointLightGpu));
	uploadToBuffer(spot_lights_buffer, spots.data(), spots.size() * sizeof(SpotLightGpu));

	// дополнительные объекты: тот же параллелепипед, но своя текстура, положение и масштаб.
	// у картинок-персонажей подгоняем ширину под пропорции картинки: чтобы не растягивались
	for (int i = 0; i < int(state.extras.size()); ++i) {
		const ExtraObject& extra = state.extras[i];
		float width_factor = 1.0f;
		if (texture_files[extra.texture].picture) {
			width_factor = textures[extra.texture].aspect / (state.shape.a / state.shape.c);
		}
		const float y = extra.on_floor ? state.floor_y + state.shape.c * 0.5f * extra.size : extra.height;
		const Mat4 model = math::translate({extra.x, y, extra.z}) * math::rotateY(math::radians(extra.yaw)) *
		                   math::scale({width_factor * extra.size, extra.size, width_factor * extra.size});
		writeObject(object_first_extra + i, model, white, false, state.specular_color, state.shininess,
		            state.emissive_intensity);
	}

	writeObject(object_world, Mat4::identity(), white, true, no_specular, 1.0f);
	if (state.show_stage) {
		for (int i = 0; i < stage_piece_count; ++i) {
			const StagePiece& piece = stage_pieces[i];
			const Mat4 model = math::translate(piece.position + Vec3{0.0f, state.floor_y, 0.0f}) *
			                   math::scale(piece.size);
			writeObject(object_first_stage + i, model, piece.tint, false, no_specular, 1.0f, 0.0f, piece.fill);
		}
	}
	uploadToBuffer(lines_buffer, lines.data(), lines.size() * sizeof(geometry::Vertex));
	lines_vertex_count = uint32_t(lines.size());

	//3. данные сцены (камера, проекция, общий свет)
	const VkExtent2D extent = context.swapchain_extent;
	const float aspect = float(extent.width) / float(std::max(extent.height, 1u));

	SceneUniforms scene{};
	scene.view = viewMatrix();
	scene.projection = projectionMatrix(aspect);
	scene.sun_view_projection = sunShadowMatrix();
	const int shadow_spot = state.spot_shadows && !state.spot_lights.empty() ? state.shadow_spot_index : -1;
	if (shadow_spot >= 0) {
		scene.spot_view_projection = spotShadowMatrix(state.spot_lights[shadow_spot]);
	}
	scene.camera_pos[0] = state.camera_position.x;
	scene.camera_pos[1] = state.camera_position.y;
	scene.camera_pos[2] = state.camera_position.z;
	const Vec3 to_light = directionToLight();
	// У направленного света нет позиции. Показываем его направление от центра сцены.
	const bool sun_visible = state.show_sun && state.dir_enabled && state.lighting && state.dir_intensity > 0.0f;
	if (sun_visible) {
		const Vec3 center{0.0f, state.floor_y + 1.4f, -1.5f};
		const Vec3 right = cameraRight();
		const Vec3 back = cameraForward() * -1.0f;
		const Mat4 facing = math::basis(right, math::cross(back, right), back);
		// Передняя грань единичного куба лежит на z = 0.5.
		const Mat4 model = math::translate(center + to_light * 5.2f) * facing *
		                   math::scale({1.55f, 1.55f, 1.0f}) * math::translate({0, 0, -0.5f});
		writeObject(object_sun, model, state.dir_color, false, no_specular, 1.0f);
	}
	scene.dir_light[0] = to_light.x;
	scene.dir_light[1] = to_light.y;
	scene.dir_light[2] = to_light.z;
	scene.dir_light[3] = state.dir_enabled ? 1.0f : 0.0f;
	for (int k = 0; k < 3; ++k) {
		scene.dir_color[k] = state.dir_color[k];
		scene.ambient[k] = state.ambient_color[k];
	}
	scene.dir_color[3] = state.dir_intensity;
	scene.ambient[3] = state.ambient_intensity;
	scene.counts[0] = float(points.size());
	scene.counts[1] = float(spots.size());
	scene.counts[2] = state.lighting ? 1.0f : 0.0f;
	scene.counts[3] = state.light_radius;
	scene.shadow[0] = state.shadow_depth_bias;
	scene.shadow[1] = state.spot_shadow_depth_bias;
	scene.shadow[2] = state.shadows ? 1.0f : 0.0f;
	scene.shadow[3] = float(shadow_spot);
	uploadToBuffer(scene_uniforms, &scene, sizeof(scene));

	//4. записываем команды в командный буфер
	const VkCommandBuffer cmd = fd.command_buffer;

	const VkCommandBufferBeginInfo begin = {
		.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
		.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
	};
	vkBeginCommandBuffer(cmd, &begin);

	const VkDeviceSize offset = 0;
	const VkShaderStageFlags stages = VK_SHADER_STAGE_FRAGMENT_BIT;

	// привязывает набор дескрипторов материала (текстуры) для объекта с номером object.
	// набор у всех объектов с одной текстурой один и тот же, а свойства своего объекта шейдер
	// берет из динамического буфера по смещению object * object_stride
	auto bindMaterial = [&](int texture, int object) {
		const uint32_t dynamic_offset = uint32_t(VkDeviceSize(object) * object_stride);
		vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline_layout,
		                        1, 1, &textures[texture].descriptor_set, 1, &dynamic_offset);
	};

	// какие объекты рисуем параллелепипедом
	struct Drawn {
		int object;   // номер ячейки в динамическом буфере
		int texture;  // какая текстура
	};
	std::vector<Drawn> drawn;
	if (pendulums) {
		for (int i = 0; i < state.pendulum_count; ++i) {
			drawn.push_back({object_first_pendulum + i, state.box_texture});
		}
	} else {
		drawn.push_back({object_main, state.box_texture});
	}
	for (int i = 0; i < int(state.extras.size()); ++i) {
		drawn.push_back({object_first_extra + i, state.extras[i].texture});
	}

	// Каждый источник записывает глубину через один и тот же конвейер Dynamic Rendering.
	auto drawShadowMap = [&](ShadowMap& map, uint32_t light_index, bool draw_geometry) {
		constexpr VkPipelineStageFlags depth_tests = VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT |
		                                            VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT;
		const VkImageMemoryBarrier to_depth = {
			.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
			.srcAccessMask = map.initialized ? VK_ACCESS_SHADER_READ_BIT : VkAccessFlags(0),
			.dstAccessMask = VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT | VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
			.oldLayout = map.initialized ? VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL : VK_IMAGE_LAYOUT_UNDEFINED,
			.newLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
			.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
			.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
			.image = map.image,
			.subresourceRange = {VK_IMAGE_ASPECT_DEPTH_BIT, 0, 1, 0, 1},
		};
		vkCmdPipelineBarrier(cmd,
			map.initialized ? VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT : VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
			depth_tests, 0, 0, nullptr, 0, nullptr, 1, &to_depth);

		const VkRenderingAttachmentInfo depth_attachment = {
			.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
			.imageView = map.view,
			.imageLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
			.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
			.storeOp = VK_ATTACHMENT_STORE_OP_STORE,
			.clearValue = {.depthStencil = {1.0f, 0}},
		};
		const VkRenderingInfo rendering = {
			.sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
			.renderArea = {{0, 0}, {map.resolution, map.resolution}},
			.layerCount = 1,
			.colorAttachmentCount = 0,
			.pDepthAttachment = &depth_attachment,
		};
		vkCmdBeginRendering(cmd, &rendering);
		const VkViewport shadow_viewport = {0.0f, 0.0f, float(map.resolution), float(map.resolution), 0.0f, 1.0f};
		const VkRect2D shadow_scissor = {{0, 0}, {map.resolution, map.resolution}};
		vkCmdSetViewport(cmd, 0, 1, &shadow_viewport);
		vkCmdSetScissor(cmd, 0, 1, &shadow_scissor);
		vkCmdSetDepthBias(cmd, 0.0f, 0.0f, 1.0f);
		if (draw_geometry) {
			vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, shadow_pipeline);
			vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, shadow_pipeline_layout,
								0, 1, &scene_descriptor_set, 0, nullptr);
			vkCmdPushConstants(cmd, shadow_pipeline_layout, VK_SHADER_STAGE_VERTEX_BIT,
			                   0, sizeof(light_index), &light_index);
			auto bindShadowObject = [&](int object) {
				const uint32_t dynamic_offset = uint32_t(VkDeviceSize(object) * object_stride);
				vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, shadow_pipeline_layout,
									1, 1, &textures[state.box_texture].descriptor_set, 1, &dynamic_offset);
			};
			const VkDeviceSize shadow_offset = 0;
			if (state.show_floor) {
				bindShadowObject(object_floor);
				vkCmdBindVertexBuffers(cmd, 0, 1, &floor_vertices.buffer, &shadow_offset);
				vkCmdBindIndexBuffer(cmd, floor_indices.buffer, 0, VK_INDEX_TYPE_UINT32);
				vkCmdDrawIndexed(cmd, floor_index_count, 1, 0, 0, 0);
			}
			vkCmdBindVertexBuffers(cmd, 0, 1, &box_vertices.buffer, &shadow_offset);
			vkCmdBindIndexBuffer(cmd, box_indices.buffer, 0, VK_INDEX_TYPE_UINT32);
			for (const Drawn& item : drawn) {
				bindShadowObject(item.object);
				vkCmdDrawIndexed(cmd, box_index_count, 1, 0, 0, 0);
			}
			if (state.show_stage) {
				vkCmdBindVertexBuffers(cmd, 0, 1, &cube_vertices.buffer, &shadow_offset);
				for (int i = 0; i < stage_piece_count; ++i) {
					bindShadowObject(object_first_stage + i);
					vkCmdDraw(cmd, cube_vertex_count, 1, 0, 0);
				}
			}
		}
		vkCmdEndRendering(cmd);

		const VkImageMemoryBarrier to_shader = {
			.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
			.srcAccessMask = VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
			.dstAccessMask = VK_ACCESS_SHADER_READ_BIT,
			.oldLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
			.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
			.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
			.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
			.image = map.image,
			.subresourceRange = {VK_IMAGE_ASPECT_DEPTH_BIT, 0, 1, 0, 1},
		};
		vkCmdPipelineBarrier(cmd, depth_tests,
			VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, 0, 0, nullptr, 0, nullptr, 1, &to_shader);
		map.initialized = true;
	};
	drawShadowMap(sun_shadow, 0, true);
	// Даже без выбранного прожектора дескриптор должен указывать на текстуру в layout для чтения.
	if (shadow_spot >= 0 || !spot_shadow.initialized) {
		drawShadowMap(spot_shadow, 1, shadow_spot >= 0);
	}

	VkClearValue clear[2] = {};
	clear[0].color = {{state.background[0], state.background[1], state.background[2], 1.0f}};
	clear[1].depthStencil = {1.0f, 0};

	const VkRenderPassBeginInfo pass = {
		.sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO,
		.renderPass = context.render_pass,
		.framebuffer = fd.framebuffer,
		.renderArea = {.offset = {0, 0}, .extent = extent},
		.clearValueCount = 2,
		.pClearValues = clear,
	};
	// начинаем render pass: экран заливается цветом фона, глубина сбрасывается в 1
	vkCmdBeginRenderPass(cmd, &pass, VK_SUBPASS_CONTENTS_INLINE);

	const VkViewport viewport = {
		.x = 0.0f, .y = 0.0f,
		.width = float(extent.width), .height = float(extent.height),
		.minDepth = 0.0f, .maxDepth = 1.0f,
	};
	const VkRect2D scissor = {.offset = {0, 0}, .extent = extent};
	vkCmdSetViewport(cmd, 0, 1, &viewport);
	vkCmdSetScissor(cmd, 0, 1, &scissor);

	// набор 0 (данные сцены и источники света) привязываем один раз - он общий для всех
	vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline_triangles);
	vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline_layout,
							0, 1, &scene_descriptor_set, 0, nullptr);

	// параметры нетривиального сэмплирования едут в push-константах вместе с временем.
	// y = 1 только у основной фигуры в первой сцене, у остальных объектов обычное чтение текстуры
	DrawConstants dc{};
	dc.params[0] = 0.0f;
	dc.params[2] = state.shader_time;
	dc.sampling[0] = state.sampling_speed;
	dc.sampling[1] = state.sampling_wave;
	dc.sampling[2] = state.sampling_scale;
	dc.sampling[3] = state.sampling_pulse;
	dc.bubble[0] = state.bubble_speed;
	dc.bubble[1] = state.bubble_radius;
	dc.bubble[2] = state.bubble_strength;

	if (state.show_stage) {
		vkCmdPushConstants(cmd, pipeline_layout, stages, 0, sizeof(dc), &dc);
		vkCmdBindVertexBuffers(cmd, 0, 1, &cube_vertices.buffer, &offset);
		for (int i = 0; i < stage_piece_count; ++i) {
			const int texture = stage_pieces[i].texture;
			bindMaterial(texture, object_first_stage + i);
			const uint32_t first_vertex = texture == mural_texture ? cube_vertex_count : 0;
			vkCmdDraw(cmd, cube_vertex_count, 1, first_vertex, 0);
		}
	}

	// пол: вершины и индексы лежат в видеопамяти, рисуем по индексам
	if (state.show_floor) {
		dc.params[1] = 0.0f;
		vkCmdPushConstants(cmd, pipeline_layout, stages, 0, sizeof(dc), &dc);
		bindMaterial(state.floor_texture, object_floor);
		vkCmdBindVertexBuffers(cmd, 0, 1, &floor_vertices.buffer, &offset);
		vkCmdBindIndexBuffer(cmd, floor_indices.buffer, 0, VK_INDEX_TYPE_UINT32);
		vkCmdDrawIndexed(cmd, floor_top_indices, 1, 0, 0, 0);

		// Нижняя сторона непрозрачна и не получает освещение с верхней стороны.
		dc.params[0] = 3.0f;
		vkCmdPushConstants(cmd, pipeline_layout, stages, 0, sizeof(dc), &dc);
		vkCmdDrawIndexed(cmd, floor_index_count - floor_top_indices, 1, floor_top_indices, 0, 0);
		dc.params[0] = 0.0f;
	}

	// грани: сетка одна и та же, но перед каждым объектом привязываем материал и смещение его свойств
	vkCmdBindVertexBuffers(cmd, 0, 1, &box_vertices.buffer, &offset);
	vkCmdBindIndexBuffer(cmd, box_indices.buffer, 0, VK_INDEX_TYPE_UINT32);
	for (const Drawn& item : drawn) {
		// нетривиальное сэмплирование включено только у основной фигуры, остальным нужно обычное чтение
		dc.params[1] = (item.object == object_main && state.animated_sampling) ? 1.0f : 0.0f;
		dc.params[3] = (item.object == object_main && state.bubble) ? 1.0f : 0.0f; // пузырь тоже только у основной
		vkCmdPushConstants(cmd, pipeline_layout, stages, 0, sizeof(dc), &dc);
		bindMaterial(item.texture, item.object);
		vkCmdDrawIndexed(cmd, box_index_count, 1, 0, 0, 0);
	}
	dc.params[3] = 0.0f;

	if (sun_visible) {
		dc.params[0] = 4.0f;
		vkCmdPushConstants(cmd, pipeline_layout, stages, 0, sizeof(dc), &dc);
		bindMaterial(solid_texture, object_sun);
		vkCmdBindVertexBuffers(cmd, 0, 1, &cube_vertices.buffer, &offset);
		vkCmdDraw(cmd, 6, 1, 24, 0); // грань +Z из geometry::buildCube
	}

	// лампочки: тот же пайплайн, но режим 2 - красим постоянным цветом, без блинна-фонга и без текстуры
	// (набор материала все равно привязываем: нужен динамический буфер, а какая текстура - неважно)
	if (state.show_light_markers) {
		dc.params[0] = 2.0f;
		dc.params[1] = 0.0f;
		vkCmdPushConstants(cmd, pipeline_layout, stages, 0, sizeof(dc), &dc);
		vkCmdBindVertexBuffers(cmd, 0, 1, &cube_vertices.buffer, &offset);

		for (int i = 0; i < int(points.size()); ++i) {
			bindMaterial(state.box_texture, object_first_point_marker + i);
			vkCmdDraw(cmd, cube_vertex_count, 1, 0, 0);
		}
		for (int i = 0; i < int(spots.size()); ++i) {
			bindMaterial(state.box_texture, object_first_spot_marker + i);
			vkCmdDraw(cmd, cube_vertex_count, 1, 0, 0);
		}
	}

	// линии (layout тот же, набор 1 все равно привязываем: шейдер у них общий, текстуру он для линий не читает)
	vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline_lines);
	dc.params[0] = 1.0f;
	dc.params[1] = 0.0f;
	vkCmdPushConstants(cmd, pipeline_layout, stages, 0, sizeof(dc), &dc);

	if (state.show_edges) {
		vkCmdBindVertexBuffers(cmd, 0, 1, &edge_vertices.buffer, &offset);
		vkCmdBindIndexBuffer(cmd, edge_indices.buffer, 0, VK_INDEX_TYPE_UINT32);
		for (const Drawn& item : drawn) {
			bindMaterial(item.texture, item.object);
			vkCmdDrawIndexed(cmd, edge_index_count, 1, 0, 0, 0);
		}
	}

	if (lines_vertex_count > 0) {
		bindMaterial(state.box_texture, object_world);
		vkCmdBindVertexBuffers(cmd, 0, 1, &lines_buffer.buffer, &offset);
		vkCmdDraw(cmd, lines_vertex_count, 1, 0, 0);
	}

	vkCmdEndRenderPass(cmd);
	vkEndCommandBuffer(cmd);
}

}
