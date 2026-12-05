#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {
constexpr unsigned block_x = 32;
constexpr unsigned block_y = 8;
constexpr double tolerance = 1.0e-12;

void check_cuda(cudaError_t status, const char* operation) {
    if (status != cudaSuccess) {
        throw std::runtime_error(std::string(operation) + ": " +
                                 cudaGetErrorString(status));
    }
}

class DeviceBuffer {
public:
    explicit DeviceBuffer(std::size_t bytes) {
        check_cuda(cudaMalloc(reinterpret_cast<void**>(&data_), bytes),
                   "cudaMalloc");
    }
    ~DeviceBuffer() { if (data_) cudaFree(data_); }
    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;
    double* get() const { return data_; }
    void release() {
        if (data_) {
            check_cuda(cudaFree(data_), "cudaFree");
            data_ = nullptr;
        }
    }
private:
    double* data_ = nullptr;
};

class Event {
public:
    Event() { check_cuda(cudaEventCreate(&event_), "cudaEventCreate"); }
    ~Event() { cudaEventDestroy(event_); }
    Event(const Event&) = delete;
    Event& operator=(const Event&) = delete;
    cudaEvent_t get() const { return event_; }
private:
    cudaEvent_t event_ = nullptr;
};

struct Options {
    int grid_size = 1000;
    int steps = 100;
    bool verify = false;
    bool self_test = false;
    bool help = false;
    std::string output;
};

void print_usage(const char* executable) {
    std::cout << "Usage: " << executable
              << " [grid_size] [time_steps] [--verify] [--output path]\n"
              << "       " << executable << " --self-test\n"
              << "Defaults: grid_size=1000, time_steps=100. "
                 "grid_size must be >=3; time_steps must be >=0.\n";
}

int parse_integer(const std::string& value) {
    if (value.empty() || value.find_first_not_of("0123456789") != std::string::npos) {
        throw std::invalid_argument("Expected a nonnegative integer: " + value);
    }
    std::size_t consumed = 0;
    const unsigned long long parsed = std::stoull(value, &consumed);
    if (consumed != value.size() || parsed > std::numeric_limits<int>::max()) {
        throw std::invalid_argument("Integer is out of range: " + value);
    }
    return static_cast<int>(parsed);
}

Options parse_options(int argc, char** argv) {
    Options options;
    int positional = 0;
    for (int index = 1; index < argc; ++index) {
        const std::string argument = argv[index];
        if (argument == "--verify") {
            if (options.verify) throw std::invalid_argument("Duplicate --verify");
            options.verify = true;
        } else if (argument == "--self-test") {
            if (options.self_test) throw std::invalid_argument("Duplicate --self-test");
            options.self_test = true;
        } else if (argument == "--help" || argument == "-h") {
            options.help = true;
        } else if (argument == "--output") {
            if (!options.output.empty() || index + 1 >= argc) {
                throw std::invalid_argument("--output requires one path");
            }
            options.output = argv[++index];
            if (options.output.empty() || options.output.rfind("--", 0) == 0) {
                throw std::invalid_argument("--output requires a nonempty path");
            }
        } else if (argument.rfind("-", 0) == 0) {
            throw std::invalid_argument("Unknown option: " + argument);
        } else {
            if (positional == 0) options.grid_size = parse_integer(argument);
            else if (positional == 1) options.steps = parse_integer(argument);
            else throw std::invalid_argument("Too many positional arguments");
            ++positional;
        }
    }
    if (options.grid_size < 3) throw std::invalid_argument("grid_size must be at least 3");
    if (options.self_test && (positional != 0 || options.verify || !options.output.empty())) {
        throw std::invalid_argument("--self-test must be used without simulation arguments");
    }
    return options;
}

std::size_t checked_cells(int grid_size) {
    const std::size_t n = static_cast<std::size_t>(grid_size);
    if (n > std::numeric_limits<std::size_t>::max() / n ||
        n * n > std::numeric_limits<std::size_t>::max() / sizeof(double) ||
        n * n > std::vector<double>().max_size()) {
        throw std::invalid_argument("Grid allocation size overflows this platform");
    }
    return n * n;
}

void check_capacity(int n, const cudaDeviceProp& properties) {
    const std::size_t bytes = checked_cells(n) * sizeof(double);
    std::size_t free_bytes = 0;
    std::size_t total_bytes = 0;
    check_cuda(cudaMemGetInfo(&free_bytes, &total_bytes), "cudaMemGetInfo");
    if (bytes > free_bytes / 2) {
        throw std::invalid_argument("Two device grids exceed currently available GPU memory");
    }
    const std::size_t columns = (static_cast<std::size_t>(n) + block_x - 1) / block_x;
    const std::size_t rows = (static_cast<std::size_t>(n) + block_y - 1) / block_y;
    if (columns > static_cast<std::size_t>(properties.maxGridSize[0]) ||
        rows > static_cast<std::size_t>(properties.maxGridSize[1])) {
        throw std::invalid_argument("Grid dimensions exceed CUDA launch limits");
    }
}

std::vector<double> initial_grid(int n) {
    std::vector<double> grid(checked_cells(n), 20.0);
    grid[static_cast<std::size_t>(n / 2) * n + n / 2] = 100.0;
    return grid;
}

__global__ void diffuse(const double* current, double* next, int n) {
    const unsigned col = blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned row = blockIdx.y * blockDim.y + threadIdx.y;
    if (row > 0 && row < static_cast<unsigned>(n - 1) &&
        col > 0 && col < static_cast<unsigned>(n - 1)) {
        const std::size_t cell = static_cast<std::size_t>(row) * n + col;
        // Keep the same left-to-right addition order as all four CPU solvers.
        next[cell] = 0.25 * (current[cell - n] + current[cell + n] +
                             current[cell - 1] + current[cell + 1]);
    }
}

struct Solution {
    std::vector<double> grid;
    double simulation_ms = 0.0;
    float kernel_ms = 0.0f;
    double solve_ms = 0.0;
};

Solution solve_gpu(const std::vector<double>& initial, int n, int steps) {
    const std::size_t bytes = initial.size() * sizeof(double);
    // Host grid preparation, event setup and context initialization are outside
    // the solve timer. Both device allocations, copies and frees are inside it.
    Solution solution;
    solution.grid.resize(initial.size());
    Event start_event;
    Event stop_event;
    const dim3 block(block_x, block_y);
    const dim3 blocks(static_cast<unsigned>((static_cast<std::size_t>(n) + block_x - 1) / block_x),
                      static_cast<unsigned>((static_cast<std::size_t>(n) + block_y - 1) / block_y));
    const auto solve_start = std::chrono::steady_clock::now();
    DeviceBuffer first_buffer(bytes);
    DeviceBuffer second_buffer(bytes);
    check_cuda(cudaMemcpy(first_buffer.get(), initial.data(), bytes,
                          cudaMemcpyHostToDevice), "initial grid H2D copy");
    check_cuda(cudaMemcpy(second_buffer.get(), first_buffer.get(), bytes,
                          cudaMemcpyDeviceToDevice), "second grid D2D copy");
    // Pageable H2D copies can return before DMA finishes. Keep all transfer
    // completion outside the simulation interval, but inside the solve timer.
    check_cuda(cudaDeviceSynchronize(), "input transfer synchronization");
    double* current = first_buffer.get();
    double* next = second_buffer.get();
    const auto simulation_start = std::chrono::steady_clock::now();
    check_cuda(cudaEventRecord(start_event.get()), "start event record");
    for (int step = 0; step < steps; ++step) {
        diffuse<<<blocks, block>>>(current, next, n);
        check_cuda(cudaGetLastError(), "diffuse kernel launch");
        std::swap(current, next);
    }
    check_cuda(cudaEventRecord(stop_event.get()), "stop event record");
    check_cuda(cudaEventSynchronize(stop_event.get()), "kernel synchronization");
    const auto simulation_end = std::chrono::steady_clock::now();
    check_cuda(cudaEventElapsedTime(&solution.kernel_ms, start_event.get(), stop_event.get()),
               "CUDA event elapsed time");
    check_cuda(cudaMemcpy(solution.grid.data(), current, bytes,
                          cudaMemcpyDeviceToHost), "result D2H copy");
    first_buffer.release();
    second_buffer.release();
    const auto solve_end = std::chrono::steady_clock::now();
    solution.simulation_ms = std::chrono::duration<double, std::milli>(
        simulation_end - simulation_start).count();
    solution.solve_ms = std::chrono::duration<double, std::milli>(
        solve_end - solve_start).count();
    return solution;
}

// Independent scalar reference with a row/column traversal; never runs inside
// either GPU timer. Every interior cell is computed from the preceding grid.
std::vector<double> solve_reference(std::vector<double> current, int n, int steps) {
    std::vector<double> next(current.size(), 20.0);
    for (int step = 0; step < steps; ++step) {
        for (int row = 1; row + 1 < n; ++row) {
            for (int col = 1; col + 1 < n; ++col) {
                const std::size_t p = static_cast<std::size_t>(row) * n + col;
                const double above = current[static_cast<std::size_t>(row - 1) * n + col];
                const double below = current[static_cast<std::size_t>(row + 1) * n + col];
                const double left = current[static_cast<std::size_t>(row) * n + col - 1];
                const double right = current[static_cast<std::size_t>(row) * n + col + 1];
                next[p] = 0.25 * (above + below + left + right);
            }
        }
        current.swap(next);
    }
    return current;
}

struct Comparison {
    double max_absolute = 0.0;
    double rms = 0.0;
    bool boundaries = true;
    bool range = true;
    bool finite = true;
    bool passed() const {
        return finite && boundaries && range && max_absolute <= tolerance;
    }
};

Comparison compare(const std::vector<double>& actual,
                   const std::vector<double>& expected, int n) {
    Comparison result;
    long double square_sum = 0.0L;
    for (int row = 0; row < n; ++row) {
        for (int col = 0; col < n; ++col) {
            const std::size_t p = static_cast<std::size_t>(row) * n + col;
            const double value = actual[p];
            if (!std::isfinite(value) || !std::isfinite(expected[p])) result.finite = false;
            const double error = std::abs(value - expected[p]);
            result.max_absolute = std::max(result.max_absolute, error);
            square_sum += static_cast<long double>(error) * error;
            if (row == 0 || col == 0 || row == n - 1 || col == n - 1) {
                if (value != 20.0) result.boundaries = false;
            }
            if (value < 20.0 || value > 100.0) result.range = false;
        }
    }
    result.rms = std::sqrt(static_cast<double>(square_sum / actual.size()));
    return result;
}

void print_comparison(const Comparison& result) {
    std::cout << "Verification: " << (result.passed() ? "PASS" : "FAIL") << '\n'
              << std::scientific << std::setprecision(17)
              << "Max absolute error: " << result.max_absolute << '\n'
              << "RMS error: " << result.rms << '\n'
              << "Fixed boundaries: " << (result.boundaries ? "PASS" : "FAIL") << '\n'
              << "Temperature range: " << (result.range ? "PASS" : "FAIL") << '\n'
              << "Finite values: " << (result.finite ? "PASS" : "FAIL") << '\n';
}

bool run_self_test(const cudaDeviceProp& properties) {
    int cases = 0;
    double largest_error = 0.0;
    for (int n : {3, 4, 5, 17, 31, 32, 33, 65, 257}) {
        check_capacity(n, properties);
        for (int steps : {0, 1, 2, 3, 100}) {
            const auto initial = initial_grid(n);
            const auto actual = solve_gpu(initial, n, steps);
            const auto expected = solve_reference(initial, n, steps);
            const auto comparison = compare(actual.grid, expected, n);
            ++cases;
            largest_error = std::max(largest_error, comparison.max_absolute);
            if (!comparison.passed()) {
                std::cerr << "Self-test failed: grid=" << n << ", steps=" << steps << '\n';
                print_comparison(comparison);
                return false;
            }
            // Independently specified answers catch shared stencil/reference mistakes.
            if (n == 3 && steps > 0 &&
                !std::all_of(actual.grid.begin(), actual.grid.end(),
                             [](double value) { return value == 20.0; })) {
                throw std::runtime_error("3x3 analytic self-test failed");
            }
            if (n == 5 && steps == 1) {
                for (int row = 0; row < 5; ++row) {
                    for (int col = 0; col < 5; ++col) {
                        const double analytic = (std::abs(row - 2) + std::abs(col - 2) == 1)
                            ? 40.0 : 20.0;
                        if (actual.grid[static_cast<std::size_t>(row) * 5 + col] != analytic) {
                            throw std::runtime_error("5x5 one-step analytic self-test failed");
                        }
                    }
                }
            }
        }
    }
    // The center-hot initial condition is symmetric. An asymmetric field also
    // checks indexing errors that symmetry could otherwise conceal.
    for (int n : {17, 33, 65}) {
        auto initial = initial_grid(n);
        for (int row = 1; row + 1 < n; ++row) {
            for (int col = 1; col + 1 < n; ++col) {
                initial[static_cast<std::size_t>(row) * n + col] =
                    20.0 + static_cast<double>((row * 19 + col * 7) % 81);
            }
        }
        const auto actual = solve_gpu(initial, n, 7);
        const auto expected = solve_reference(initial, n, 7);
        const auto comparison = compare(actual.grid, expected, n);
        ++cases;
        largest_error = std::max(largest_error, comparison.max_absolute);
        if (!comparison.passed()) {
            std::cerr << "Asymmetric-field self-test failed: grid=" << n << '\n';
            print_comparison(comparison);
            return false;
        }
    }
    std::cout << "Self-test: PASS (" << cases
              << " full-grid comparisons including asymmetric fields, "
                 "analytic 3x3 and 5x5 checks)\n"
              << std::scientific << std::setprecision(17)
              << "Max absolute error: " << largest_error << '\n'
              << "Absolute tolerance: " << tolerance << '\n';
    return true;
}

void write_grid(const std::string& path, const std::vector<double>& grid, int n) {
    std::ofstream output(path);
    if (!output) throw std::runtime_error("Cannot open output file: " + path);
    output << std::setprecision(17);
    for (int row = 0; row < n; ++row) {
        for (int col = 0; col < n; ++col) {
            if (col) output << ',';
            output << grid[static_cast<std::size_t>(row) * n + col];
        }
        output << '\n';
    }
    output.close();
    if (!output) throw std::runtime_error("Could not finish writing output file: " + path);
}
} // namespace

int main(int argc, char** argv) {
    try {
        const auto options = parse_options(argc, argv);
        if (options.help) { print_usage(argv[0]); return 0; }
        int device_count = 0;
        check_cuda(cudaGetDeviceCount(&device_count), "cudaGetDeviceCount");
        if (device_count < 1) throw std::runtime_error("No CUDA-capable GPU is available");
        constexpr int device = 0;
        check_cuda(cudaSetDevice(device), "cudaSetDevice");
        // Force context initialization outside all measured intervals.
        check_cuda(cudaFree(nullptr), "CUDA context initialization");
        cudaDeviceProp properties{};
        check_cuda(cudaGetDeviceProperties(&properties, device), "cudaGetDeviceProperties");
        // Load the kernel before timing even when CUDA lazy loading is enabled.
        cudaFuncAttributes attributes{};
        check_cuda(cudaFuncGetAttributes(&attributes, diffuse), "diffuse kernel preload");
        std::cout << "GPU: " << properties.name << '\n'
                  << "CUDA device: " << device << '\n'
                  << "CUDA block: " << block_x << " x " << block_y << '\n';
        if (options.self_test) return run_self_test(properties) ? 0 : 1;
        check_capacity(options.grid_size, properties);
        const auto initial = initial_grid(options.grid_size);
        const auto solution = solve_gpu(initial, options.grid_size, options.steps);
        double checksum = 0.0;
        for (double value : solution.grid) checksum += value;
        const std::size_t center = static_cast<std::size_t>(options.grid_size / 2) *
                                   options.grid_size + options.grid_size / 2;
        std::cout << "Grid: " << options.grid_size << " x " << options.grid_size
                  << ", steps: " << options.steps << '\n'
                  << std::setprecision(17)
                  << "Center temperature after " << options.steps << " steps: "
                  << solution.grid[center] << " degrees\n"
                  << "Grid checksum: " << checksum << '\n'
                  << std::fixed << std::setprecision(6)
                  << "Simulation time: " << solution.simulation_ms << " ms\n"
                  << "GPU kernel time: " << solution.kernel_ms << " ms\n"
                  << "GPU solve time: " << solution.solve_ms << " ms\n";
        if (options.verify) {
            const auto expected = solve_reference(initial, options.grid_size, options.steps);
            const auto comparison = compare(solution.grid, expected, options.grid_size);
            print_comparison(comparison);
            if (!comparison.passed()) return 1;
        }
        if (!options.output.empty()) write_grid(options.output, solution.grid, options.grid_size);
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "Error: " << error.what() << '\n';
        return 1;
    }
}
