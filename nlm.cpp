#include <algorithm>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#include <omp.h>

// Полутоновое изображение: пиксели хранятся по строкам в одном массиве.
struct Image {
    int width = 0;
    int height = 0;
    std::vector<uint8_t> data;
};

// Пропускаем комментарии и пробельные символы в заголовке PGM.
static void skip_comments(std::istream& in) {
    while (true) {
        in >> std::ws;
        if (in.peek() == '#') {
            std::string line;
            std::getline(in, line);
        } else {
            break;
        }
    }
}

// Читаем двоичное изображение PGM P5 с 8-битными значениями яркости.
Image read_pgm(const std::string& filename) {
    std::ifstream in(filename, std::ios::binary);
    if (!in) {
        throw std::runtime_error("Cannot open input file: " + filename);
    }

    std::string magic;
    in >> magic;

    if (magic != "P5") {
        throw std::runtime_error("Only binary PGM (P5) format is supported");
    }

    skip_comments(in);

    int width, height, maxValue;

    in >> width;
    skip_comments(in);

    in >> height;
    skip_comments(in);

    in >> maxValue;

    if (maxValue != 255) {
        throw std::runtime_error("Only PGM with max value 255 is supported");
    }

    in.get();  // Пропускаем разделительный символ после максимального значения яркости.

    Image img;
    img.width = width;
    img.height = height;
    img.data.resize(static_cast<size_t>(width) * height);

    in.read(reinterpret_cast<char*>(img.data.data()),
            static_cast<std::streamsize>(img.data.size()));

    if (!in) {
        throw std::runtime_error("Error while reading image data");
    }

    return img;
}

// Записываем заголовок PGM и массив выходных пикселей.
void write_pgm(const std::string& filename, const Image& img) {
    std::ofstream out(filename, std::ios::binary);
    if (!out) {
        throw std::runtime_error("Cannot open output file: " + filename);
    }

    out << "P5\n";
    out << img.width << " " << img.height << "\n";
    out << "255\n";

    out.write(reinterpret_cast<const char*>(img.data.data()),
              static_cast<std::streamsize>(img.data.size()));
}

// Зеркальное отражение индекса с повторением крайнего пикселя.
inline int mirror_index(int x, int n) {
    while (x < 0 || x >= n) {
        if (x < 0) {
            x = -x - 1;
        } else {
            x = 2 * n - x - 1;
        }
    }
    return x;
}

// Один раз подготавливаем и нормируем гауссовы коэффициенты патча.
std::vector<double> build_gaussian_weights(int r, double a) {
    const int size = 2 * r + 1;
    std::vector<double> weights(size * size);

    double sum = 0.0;

    for (int dy = -r; dy <= r; ++dy) {
        for (int dx = -r; dx <= r; ++dx) {
            const double dist2 =
                static_cast<double>(dx * dx + dy * dy);

            const double w =
                std::exp(-dist2 / (2.0 * a * a));

            const int id =
                (dy + r) * size + (dx + r);

            weights[id] = w;
            sum += w;
        }
    }

    for (double& w : weights) {
        w /= sum;
    }

    return weights;
}

// Взвешенный квадрат расстояния между двумя патчами.
inline double patch_distance(
    const Image& img,
    int y1,
    int x1,
    int y2,
    int x2,
    int r,
    const std::vector<double>& gaussian)
{
    const int patchSize = 2 * r + 1;

    double distance = 0.0;

    for (int dy = -r; dy <= r; ++dy) {
        const int yy1 = mirror_index(y1 + dy, img.height);
        const int yy2 = mirror_index(y2 + dy, img.height);

        for (int dx = -r; dx <= r; ++dx) {
            const int xx1 = mirror_index(x1 + dx, img.width);
            const int xx2 = mirror_index(x2 + dx, img.width);

            const double p1 =
                static_cast<double>(
                    img.data[yy1 * img.width + xx1]);

            const double p2 =
                static_cast<double>(
                    img.data[yy2 * img.width + xx2]);

            const double diff = p1 - p2;

            const int g =
                (dy + r) * patchSize + (dx + r);

            distance += gaussian[g] * diff * diff;
        }
    }

    return distance;
}

// Последовательная реализация: каждый выходной пиксель вычисляется отдельно.
Image nlm_sequential(
    const Image& input,
    int patchRadius,
    int searchRadius,
    double h,
    double a)
{
    Image output;
    output.width = input.width;
    output.height = input.height;
    output.data.resize(input.data.size());

    const std::vector<double> gaussian =
        build_gaussian_weights(patchRadius, a);

    // Квадрат параметра фильтрации используется при вычислении весов.
    const double h2 = h * h;

    for (int y = 0; y < input.height; ++y) {
        for (int x = 0; x < input.width; ++x) {

            // A — взвешенная сумма яркостей, Z — сумма весов (локальные переменные).
            double A = 0.0;
            double Z = 0.0;

            // Перебираем все смещения окна поиска, включая нулевое.
            for (int sy = -searchRadius;
                 sy <= searchRadius;
                 ++sy)
            {
                for (int sx = -searchRadius;
                     sx <= searchRadius;
                     ++sx)
                {
                    // Отражаем центр кандидата; повторные центры учитываются отдельно.
                    const int y2 =
                        mirror_index(y + sy, input.height);

                    const int x2 =
                        mirror_index(x + sx, input.width);

                    // Сравниваем патчи и вычисляем коэффициент сходства.
                    const double d =
                        patch_distance(
                            input,
                            y, x,
                            y2, x2,
                            patchRadius,
                            gaussian);

                    const double weight =
                        std::exp(-d / h2);

                    const double value =
                        static_cast<double>(
                            input.data[y2 * input.width + x2]);

                    // Накапливаем числитель и знаменатель взвешенного среднего.
                    A += weight * value;
                    Z += weight;
                }
            }

            // Нормируем сумму, ограничиваем яркость и округляем до целого.
            double result = A / Z;

            result = std::max(0.0, std::min(255.0, result));

            output.data[y * input.width + x] =
                static_cast<uint8_t>(std::lround(result));
        }
    }

    return output;
}

// OpenMP-реализация того же ядра с распараллеливанием по пикселям.
Image nlm_openmp(
    const Image& input,
    int patchRadius,
    int searchRadius,
    double h,
    double a,
    int threads)
{
    Image output;
    output.width = input.width;
    output.height = input.height;
    output.data.resize(input.data.size());

    const std::vector<double> gaussian =
        build_gaussian_weights(patchRadius, a);

    // Квадрат параметра фильтрации используется при вычислении весов.
    const double h2 = h * h;

    // Задаём требуемое число потоков.
    omp_set_num_threads(threads);

// Объединяем циклы по строкам и столбцам; статически делим пиксели между потоками.
// Вход и коэффициенты только читаются, каждый поток пишет в свой элемент output.
#pragma omp parallel for collapse(2) schedule(static)
    for (int y = 0; y < input.height; ++y) {
        for (int x = 0; x < input.width; ++x) {

            // A — взвешенная сумма яркостей, Z — сумма весов (локальные переменные).
            double A = 0.0;
            double Z = 0.0;

            // Перебираем все смещения окна поиска, включая нулевое.
            for (int sy = -searchRadius;
                 sy <= searchRadius;
                 ++sy)
            {
                for (int sx = -searchRadius;
                     sx <= searchRadius;
                     ++sx)
                {
                    // Отражаем центр кандидата; повторные центры учитываются отдельно.
                    const int y2 =
                        mirror_index(y + sy, input.height);

                    const int x2 =
                        mirror_index(x + sx, input.width);

                    // Сравниваем патчи и вычисляем коэффициент сходства.
                    const double d =
                        patch_distance(
                            input,
                            y, x,
                            y2, x2,
                            patchRadius,
                            gaussian);

                    const double weight =
                        std::exp(-d / h2);

                    const double value =
                        static_cast<double>(
                            input.data[y2 * input.width + x2]);

                    // Накапливаем числитель и знаменатель взвешенного среднего.
                    A += weight * value;
                    Z += weight;
                }
            }

            // Нормируем сумму, ограничиваем яркость и округляем до целого.
            double result = A / Z;

            result = std::max(0.0, std::min(255.0, result));

            output.data[y * input.width + x] =
                static_cast<uint8_t>(std::lround(result));
        }
    }

    return output;
}

// Разбор параметров, вызов выбранного режима, измерение времени и запись результата.
int main(int argc, char** argv) {
    if (argc != 9) {
        std::cerr
            << "Usage:\n"
            << argv[0]
            << " input.pgm output.pgm "
            << "mode r R h a threads\n\n"
            << "mode: seq or omp\n"
            << "r: patch radius\n"
            << "R: search window radius\n"
            << "h: filtering parameter\n"
            << "a: Gaussian patch parameter\n"
            << "threads: number of OpenMP threads\n\n"
            << "Example:\n"
            << argv[0]
            << " input.pgm output.pgm "
            << "omp 3 10 20 2.0 8\n";

        return 1;
    }

    try {
        const std::string inputFile = argv[1];
        const std::string outputFile = argv[2];
        const std::string mode = argv[3];

        const int r = std::stoi(argv[4]);
        const int R = std::stoi(argv[5]);
        const double h = std::stod(argv[6]);
        const double a = std::stod(argv[7]);
        const int threads = std::stoi(argv[8]);

        if (r < 0 || R < 0 || h <= 0.0 ||
            a <= 0.0 || threads <= 0)
        {
            throw std::runtime_error(
                "Invalid algorithm parameters");
        }

        const Image input = read_pgm(inputFile);

        std::cout
            << "Image: "
            << input.width << " x "
            << input.height << "\n";

        std::cout
            << "patch radius r = " << r << "\n"
            << "search radius R = " << R << "\n"
            << "h = " << h << "\n"
            << "a = " << a << "\n";

        Image output;

        // Измеряем только фильтрацию, включая подготовку коэффициентов и выходного массива.
        const double start = omp_get_wtime();

        if (mode == "seq") {
            output =
                nlm_sequential(
                    input, r, R, h, a);
        }
        else if (mode == "omp") {
            output =
                nlm_openmp(
                    input, r, R, h, a, threads);
        }
        else {
            throw std::runtime_error(
                "Mode must be seq or omp");
        }

        // Запись выходного файла выполняется после окончания измерения.
        const double finish = omp_get_wtime();

        write_pgm(outputFile, output);

        std::cout
            << "mode = " << mode << "\n"
            << "threads = "
            << (mode == "seq" ? 1 : threads)
            << "\n";

        std::cout
            << "NLM_TIME = "
            << (finish - start)
            << " seconds\n";
    }
    catch (const std::exception& e) {
        std::cerr
            << "Error: "
            << e.what()
            << "\n";

        return 1;
    }

    return 0;
}
