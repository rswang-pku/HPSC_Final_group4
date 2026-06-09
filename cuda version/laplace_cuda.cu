#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <future>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

constexpr double kPi = 3.141592653589793238462643383279502884;

enum class Method {
    Jacobi,
    JacobiShared,
    RedBlackGS,
    SOR,
};

struct Options {
    int nx = 1024;
    int ny = 1024;
    int max_iters = 5000;
    int check_every = 100;
    int block_x = 16;
    int block_y = 16;
    double tol = 1.0e-8;
    double omega = 1.85;
    Method method = Method::JacobiShared;
    bool verify = true;
    std::string output_path;
    int output_every = 0;
    int io_threads = 4;
};

std::string method_name(Method method) {
    switch (method) {
        case Method::Jacobi:
            return "jacobi";
        case Method::JacobiShared:
            return "jacobi-shared";
        case Method::RedBlackGS:
            return "rbgs";
        case Method::SOR:
            return "sor";
    }
    return "unknown";
}

[[noreturn]] void usage_and_exit(const std::string& message) {
    if (!message.empty()) {
        std::cerr << "Error: " << message << "\n";
    }
    std::cerr
        << "Usage: laplace_cuda [--nx N] [--ny N] [--method jacobi|jacobi-shared|rbgs|sor]\n"
        << "                    [--omega W] [--max-iters K] [--tol EPS]\n"
        << "                    [--check-every K] [--block-x N] [--block-y N]\n"
        << "                    [--output FILE] [--output-every K] [--io-threads N]\n"
        << "                    [--no-verify]\n\n"
        << "Solves Laplace equation on [0,1]x[0,1] with Dirichlet BC:\n"
        << "  u(x,0)=0, u(0,y)=0, u(1,y)=0, u(x,1)=sin(pi*x)\n"
        << "Optional field output is a binary file with a 4096-byte text header followed by\n"
        << "row-major float64 snapshots in global-grid order and without ghost cells.\n";
    std::exit(1);
}

int parse_int(const char* value, const std::string& name) {
    char* end = nullptr;
    const long parsed = std::strtol(value, &end, 10);
    if (*value == '\0' || *end != '\0' || parsed < 0 ||
        parsed > std::numeric_limits<int>::max()) {
        usage_and_exit("invalid integer for " + name);
    }
    return static_cast<int>(parsed);
}

double parse_double(const char* value, const std::string& name) {
    char* end = nullptr;
    const double parsed = std::strtod(value, &end);
    if (*value == '\0' || *end != '\0' || !std::isfinite(parsed)) {
        usage_and_exit("invalid floating point value for " + name);
    }
    return parsed;
}

Method parse_method(const std::string& value) {
    if (value == "jacobi") {
        return Method::Jacobi;
    }
    if (value == "jacobi-shared") {
        return Method::JacobiShared;
    }
    if (value == "rbgs") {
        return Method::RedBlackGS;
    }
    if (value == "sor") {
        return Method::SOR;
    }
    usage_and_exit("unknown method " + value);
}

Options parse_options(int argc, char** argv) {
    Options opt;
    for (int arg = 1; arg < argc; ++arg) {
        const std::string key = argv[arg];
        if (key == "--help" || key == "-h") {
            usage_and_exit("");
        }
        if (key == "--no-verify") {
            opt.verify = false;
            continue;
        }
        if (arg + 1 >= argc) {
            usage_and_exit("missing value for " + key);
        }
        const char* value = argv[++arg];
        if (key == "--nx") {
            opt.nx = parse_int(value, key);
        } else if (key == "--ny") {
            opt.ny = parse_int(value, key);
        } else if (key == "--max-iters") {
            opt.max_iters = parse_int(value, key);
        } else if (key == "--check-every") {
            opt.check_every = parse_int(value, key);
        } else if (key == "--block-x") {
            opt.block_x = parse_int(value, key);
        } else if (key == "--block-y") {
            opt.block_y = parse_int(value, key);
        } else if (key == "--tol") {
            opt.tol = parse_double(value, key);
        } else if (key == "--omega") {
            opt.omega = parse_double(value, key);
        } else if (key == "--method") {
            opt.method = parse_method(value);
        } else if (key == "--output") {
            opt.output_path = value;
        } else if (key == "--output-every") {
            opt.output_every = parse_int(value, key);
        } else if (key == "--io-threads") {
            opt.io_threads = parse_int(value, key);
        } else {
            usage_and_exit("unknown option " + key);
        }
    }

    if (opt.nx < 3 || opt.ny < 3) {
        usage_and_exit("--nx and --ny must be at least 3");
    }
    if (opt.max_iters < 1) {
        usage_and_exit("--max-iters must be at least 1");
    }
    if (opt.check_every < 1) {
        usage_and_exit("--check-every must be at least 1");
    }
    const int threads_per_block = opt.block_x * opt.block_y;
    if (opt.block_x < 1 || opt.block_y < 1 || threads_per_block > 1024 ||
        (threads_per_block & (threads_per_block - 1)) != 0) {
        usage_and_exit("CUDA block dimensions must be positive, contain at most 1024 threads, "
                       "and have a power-of-two thread count");
    }
    if (opt.tol < 0.0) {
        usage_and_exit("--tol must be non-negative");
    }
    if (opt.omega <= 0.0 || opt.omega >= 2.0) {
        usage_and_exit("--omega must satisfy 0 < omega < 2");
    }
    if (opt.io_threads < 1) {
        usage_and_exit("--io-threads must be at least 1");
    }
    if (opt.method == Method::RedBlackGS) {
        opt.omega = 1.0;
    }
    return opt;
}

void check_cuda(cudaError_t status, const char* where) {
    if (status != cudaSuccess) {
        std::ostringstream oss;
        oss << where << ": " << cudaGetErrorString(status);
        throw std::runtime_error(oss.str());
    }
}

double exact_solution(int i, int j, int nx, int ny) {
    const double x = static_cast<double>(i) / static_cast<double>(nx - 1);
    const double y = static_cast<double>(j) / static_cast<double>(ny - 1);
    return std::sin(kPi * x) * std::sinh(kPi * y) / std::sinh(kPi);
}

double max_error_against_exact(const std::vector<double>& u, int nx, int ny) {
    double err = 0.0;
    for (int j = 0; j < ny; ++j) {
        for (int i = 0; i < nx; ++i) {
            err = std::max(err, std::abs(u[j * nx + i] - exact_solution(i, j, nx, ny)));
        }
    }
    return err;
}

double max_block_delta(const std::vector<double>& deltas) {
    double result = 0.0;
    for (double value : deltas) {
        result = std::max(result, value);
    }
    return result;
}

class AsyncFieldWriter {
   public:
    static constexpr std::size_t kHeaderBytes = 4096;

    AsyncFieldWriter(std::string path, int nx, int ny, int io_threads)
        : path_(std::move(path)),
          nx_(nx),
          ny_(ny),
          io_threads_(std::max(1, io_threads)),
          snapshot_bytes_(static_cast<std::size_t>(nx) * ny * sizeof(double)) {
        for (double*& buffer : buffers_) {
            check_cuda(cudaHostAlloc(reinterpret_cast<void**>(&buffer), snapshot_bytes_,
                                    cudaHostAllocDefault),
                       "cudaHostAlloc output buffer");
        }
        check_cuda(cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking),
                   "cudaStreamCreateWithFlags output");
        for (cudaEvent_t& event : events_) {
            check_cuda(cudaEventCreateWithFlags(&event, cudaEventDisableTiming),
                       "cudaEventCreateWithFlags output");
        }
        for (cudaEvent_t& event : ready_events_) {
            check_cuda(cudaEventCreateWithFlags(&event, cudaEventDisableTiming),
                       "cudaEventCreateWithFlags field ready");
        }

        std::ofstream file(path_, std::ios::binary | std::ios::trunc);
        if (!file) {
            throw std::runtime_error("failed to create output file " + path_);
        }
        std::array<char, kHeaderBytes> header{};
        file.write(header.data(), static_cast<std::streamsize>(header.size()));
    }

    ~AsyncFieldWriter() {
        try {
            finalize();
        } catch (...) {
        }
        for (auto& future : futures_) {
            if (future.valid()) {
                try {
                    future.get();
                } catch (...) {
                }
            }
        }
        for (cudaEvent_t event : events_) {
            if (event != nullptr) {
                cudaEventDestroy(event);
            }
        }
        for (cudaEvent_t event : ready_events_) {
            if (event != nullptr) {
                cudaEventDestroy(event);
            }
        }
        if (stream_ != nullptr) {
            cudaStreamDestroy(stream_);
        }
        for (double* buffer : buffers_) {
            if (buffer != nullptr) {
                cudaFreeHost(buffer);
            }
        }
    }

    AsyncFieldWriter(const AsyncFieldWriter&) = delete;
    AsyncFieldWriter& operator=(const AsyncFieldWriter&) = delete;

    void start_snapshot(const double* d_field, int iteration, cudaStream_t compute_stream) {
        wait_slot(next_slot_);
        const int slot = next_slot_;
        const int snapshot = snapshots_started_++;

        const auto enqueue_start = Clock::now();
        check_cuda(cudaEventRecord(ready_events_[slot], compute_stream),
                   "cudaEventRecord field ready");
        check_cuda(cudaStreamWaitEvent(stream_, ready_events_[slot], 0),
                   "cudaStreamWaitEvent field ready");
        check_cuda(cudaMemcpyAsync(buffers_[slot], d_field, snapshot_bytes_,
                                  cudaMemcpyDeviceToHost, stream_),
                   "cudaMemcpyAsync field output");
        check_cuda(cudaEventRecord(events_[slot], stream_), "cudaEventRecord field output");
        enqueue_sec_ += elapsed(enqueue_start);

        pending_ptrs_[slot] = d_field;
        snapshot_iterations_.push_back(iteration);
        futures_[slot] = std::async(std::launch::async, [this, slot, snapshot]() {
            const auto start = Clock::now();
            check_cuda(cudaEventSynchronize(events_[slot]),
                       "cudaEventSynchronize field output");
            parallel_write_snapshot(buffers_[slot], snapshot);
            return elapsed(start);
        });
        next_slot_ = 1 - next_slot_;
    }

    void wait_if_reads(const double* d_field) {
        for (int slot = 0; slot < 2; ++slot) {
            if (pending_ptrs_[slot] == d_field) {
                wait_slot(slot);
            }
        }
    }

    void finalize() {
        if (finalized_) {
            return;
        }
        wait_slot(0);
        wait_slot(1);
        write_header();
        finalized_ = true;
    }

    int snapshots() const { return snapshots_started_; }
    double enqueue_sec() const { return enqueue_sec_; }
    double wait_sec() const { return wait_sec_; }
    double background_sec() const { return background_sec_; }
    std::size_t bytes_written() const {
        return static_cast<std::size_t>(snapshots_started_) * snapshot_bytes_;
    }

   private:
    using Clock = std::chrono::high_resolution_clock;

    static double elapsed(Clock::time_point start) {
        return std::chrono::duration<double>(Clock::now() - start).count();
    }

    void wait_slot(int slot) {
        if (!futures_[slot].valid()) {
            return;
        }
        const auto wait_start = Clock::now();
        const double background = futures_[slot].get();
        wait_sec_ += elapsed(wait_start);
        background_sec_ += background;
        pending_ptrs_[slot] = nullptr;
    }

    void parallel_write_snapshot(const double* buffer, int snapshot) const {
        const std::streamoff base =
            static_cast<std::streamoff>(kHeaderBytes) +
            static_cast<std::streamoff>(snapshot) *
                static_cast<std::streamoff>(snapshot_bytes_);
        const int workers = std::min(io_threads_, ny_);
        std::vector<std::future<void>> writes;
        writes.reserve(workers);

        for (int worker = 0; worker < workers; ++worker) {
            const int row_begin = worker * ny_ / workers;
            const int row_end = (worker + 1) * ny_ / workers;
            writes.push_back(std::async(std::launch::async,
                                        [this, buffer, base, row_begin, row_end]() {
                                            std::fstream file(
                                                path_,
                                                std::ios::binary | std::ios::in |
                                                    std::ios::out);
                                            if (!file) {
                                                throw std::runtime_error(
                                                    "failed to open output file " + path_);
                                            }
                                            const std::size_t row_values =
                                                static_cast<std::size_t>(nx_);
                                            const std::size_t row_bytes =
                                                row_values * sizeof(double);
                                            const std::streamoff offset =
                                                base +
                                                static_cast<std::streamoff>(row_begin) *
                                                    static_cast<std::streamoff>(row_bytes);
                                            const std::size_t bytes =
                                                static_cast<std::size_t>(row_end - row_begin) *
                                                row_bytes;
                                            file.seekp(offset);
                                            file.write(
                                                reinterpret_cast<const char*>(
                                                    buffer +
                                                    static_cast<std::size_t>(row_begin) * nx_),
                                                static_cast<std::streamsize>(bytes));
                                            if (!file) {
                                                throw std::runtime_error(
                                                    "failed to write output file " + path_);
                                            }
                                        }));
        }
        for (auto& write : writes) {
            write.get();
        }
    }

    void write_header() const {
        std::ostringstream oss;
        oss << "LAPLACE_CUDA_FIELD_V1\n"
            << "nx=" << nx_ << "\n"
            << "ny=" << ny_ << "\n"
            << "snapshots=" << snapshots_started_ << "\n"
            << "value_type=float64\n"
            << "layout=row-major\n"
            << "contains_ghost_cells=false\n"
            << "header_bytes=" << kHeaderBytes << "\n"
            << "snapshot_bytes=" << snapshot_bytes_ << "\n"
            << "snapshot_iterations=";
        for (std::size_t i = 0; i < snapshot_iterations_.size(); ++i) {
            if (i != 0) {
                oss << ",";
            }
            oss << snapshot_iterations_[i];
        }
        oss << "\n";

        std::array<char, kHeaderBytes> header{};
        const std::string text = oss.str();
        std::memcpy(header.data(), text.data(), std::min(header.size(), text.size()));

        std::fstream file(path_, std::ios::binary | std::ios::in | std::ios::out);
        if (!file) {
            throw std::runtime_error("failed to reopen output file " + path_);
        }
        file.seekp(0);
        file.write(header.data(), static_cast<std::streamsize>(header.size()));
        if (!file) {
            throw std::runtime_error("failed to write output header " + path_);
        }
    }

    std::string path_;
    int nx_;
    int ny_;
    int io_threads_;
    std::size_t snapshot_bytes_;
    std::array<double*, 2> buffers_{nullptr, nullptr};
    std::array<cudaEvent_t, 2> events_{nullptr, nullptr};
    std::array<cudaEvent_t, 2> ready_events_{nullptr, nullptr};
    std::array<std::future<double>, 2> futures_;
    std::array<const double*, 2> pending_ptrs_{nullptr, nullptr};
    cudaStream_t stream_ = nullptr;
    int next_slot_ = 0;
    int snapshots_started_ = 0;
    bool finalized_ = false;
    double enqueue_sec_ = 0.0;
    double wait_sec_ = 0.0;
    double background_sec_ = 0.0;
    std::vector<int> snapshot_iterations_;
};

__device__ __forceinline__ int clamp_int(int value, int lo, int hi) {
    return max(lo, min(value, hi));
}

__global__ void set_boundaries_kernel(double* u, int nx, int ny) {
    const int id = blockIdx.x * blockDim.x + threadIdx.x;
    if (id < nx) {
        const double x = static_cast<double>(id) / static_cast<double>(nx - 1);
        u[id] = 0.0;
        u[(ny - 1) * nx + id] = sin(kPi * x);
    }
    if (id < ny) {
        u[id * nx] = 0.0;
        u[id * nx + nx - 1] = 0.0;
    }
}

__global__ void jacobi_global_kernel(const double* u, double* unew, double* block_delta,
                                     int nx, int ny) {
    extern __shared__ double reduce[];
    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const int tid = ty * blockDim.x + tx;
    const int i = blockIdx.x * blockDim.x + tx + 1;
    const int j = blockIdx.y * blockDim.y + ty + 1;

    double diff = 0.0;
    if (i < nx - 1 && j < ny - 1) {
        const int p = j * nx + i;
        const double updated =
            0.25 * (u[p - 1] + u[p + 1] + u[p - nx] + u[p + nx]);
        diff = fabs(updated - u[p]);
        unew[p] = updated;
    }

    reduce[tid] = diff;
    __syncthreads();

    for (int stride = blockDim.x * blockDim.y / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            reduce[tid] = fmax(reduce[tid], reduce[tid + stride]);
        }
        __syncthreads();
    }
    if (tid == 0) {
        block_delta[blockIdx.y * gridDim.x + blockIdx.x] = reduce[0];
    }
}

__global__ void jacobi_shared_kernel(const double* u, double* unew, double* block_delta,
                                     int nx, int ny) {
    extern __shared__ double shared[];
    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const int bdx = blockDim.x;
    const int bdy = blockDim.y;
    const int sx = tx + 1;
    const int sy = ty + 1;
    const int spitch = bdx + 2;
    const int tile_count = (bdx + 2) * (bdy + 2);
    double* tile = shared;
    double* reduce = shared + tile_count;

    const int i = blockIdx.x * bdx + tx + 1;
    const int j = blockIdx.y * bdy + ty + 1;
    const int ci = clamp_int(i, 0, nx - 1);
    const int cj = clamp_int(j, 0, ny - 1);

    tile[sy * spitch + sx] = u[cj * nx + ci];
    if (tx == 0) {
        const int li = clamp_int(i - 1, 0, nx - 1);
        tile[sy * spitch] = u[cj * nx + li];
    }
    if (tx == bdx - 1) {
        const int ri = clamp_int(i + 1, 0, nx - 1);
        tile[sy * spitch + sx + 1] = u[cj * nx + ri];
    }
    if (ty == 0) {
        const int dj = clamp_int(j - 1, 0, ny - 1);
        tile[sx] = u[dj * nx + ci];
    }
    if (ty == bdy - 1) {
        const int uj = clamp_int(j + 1, 0, ny - 1);
        tile[(sy + 1) * spitch + sx] = u[uj * nx + ci];
    }
    __syncthreads();

    double diff = 0.0;
    if (i < nx - 1 && j < ny - 1) {
        const double old_value = tile[sy * spitch + sx];
        const double updated =
            0.25 * (tile[sy * spitch + sx - 1] + tile[sy * spitch + sx + 1] +
                    tile[(sy - 1) * spitch + sx] + tile[(sy + 1) * spitch + sx]);
        diff = fabs(updated - old_value);
        unew[j * nx + i] = updated;
    }

    const int tid = ty * bdx + tx;
    reduce[tid] = diff;
    __syncthreads();

    for (int stride = bdx * bdy / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            reduce[tid] = fmax(reduce[tid], reduce[tid + stride]);
        }
        __syncthreads();
    }
    if (tid == 0) {
        block_delta[blockIdx.y * gridDim.x + blockIdx.x] = reduce[0];
    }
}

__global__ void red_black_kernel(double* u, double* block_delta, int nx, int ny,
                                 int color, double omega) {
    extern __shared__ double reduce[];
    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const int tid = ty * blockDim.x + tx;
    const int i = blockIdx.x * blockDim.x + tx + 1;
    const int j = blockIdx.y * blockDim.y + ty + 1;

    double diff = 0.0;
    if (i < nx - 1 && j < ny - 1 && ((i + j) & 1) == color) {
        const int p = j * nx + i;
        const double old_value = u[p];
        const double relaxed =
            (1.0 - omega) * old_value +
            0.25 * omega * (u[p - 1] + u[p + 1] + u[p - nx] + u[p + nx]);
        diff = fabs(relaxed - old_value);
        u[p] = relaxed;
    }

    reduce[tid] = diff;
    __syncthreads();

    for (int stride = blockDim.x * blockDim.y / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            reduce[tid] = fmax(reduce[tid], reduce[tid + stride]);
        }
        __syncthreads();
    }
    if (tid == 0) {
        block_delta[blockIdx.y * gridDim.x + blockIdx.x] = reduce[0];
    }
}

}  // namespace

int main(int argc, char** argv) {
    try {
        const Options opt = parse_options(argc, argv);

        int device = 0;
        cudaDeviceProp prop{};
        check_cuda(cudaGetDevice(&device), "cudaGetDevice");
        check_cuda(cudaGetDeviceProperties(&prop, device), "cudaGetDeviceProperties");

        const std::size_t total = static_cast<std::size_t>(opt.nx) * opt.ny;
        double* d_u = nullptr;
        double* d_next = nullptr;
        double* d_delta = nullptr;
        double* d_delta_black = nullptr;

        check_cuda(cudaMalloc(&d_u, total * sizeof(double)), "cudaMalloc d_u");
        check_cuda(cudaMalloc(&d_next, total * sizeof(double)), "cudaMalloc d_next");
        check_cuda(cudaMemset(d_u, 0, total * sizeof(double)), "cudaMemset d_u");
        check_cuda(cudaMemset(d_next, 0, total * sizeof(double)), "cudaMemset d_next");

        const int max_edge = std::max(opt.nx, opt.ny);
        set_boundaries_kernel<<<(max_edge + 255) / 256, 256>>>(d_u, opt.nx, opt.ny);
        set_boundaries_kernel<<<(max_edge + 255) / 256, 256>>>(d_next, opt.nx, opt.ny);
        check_cuda(cudaGetLastError(), "set_boundaries_kernel launch");

        const dim3 block(opt.block_x, opt.block_y);
        const dim3 grid((opt.nx - 2 + opt.block_x - 1) / opt.block_x,
                        (opt.ny - 2 + opt.block_y - 1) / opt.block_y);
        const int block_count = static_cast<int>(grid.x * grid.y);
        std::vector<double> h_delta(block_count, 0.0);
        std::vector<double> h_delta_black(block_count, 0.0);
        check_cuda(cudaMalloc(&d_delta, block_count * sizeof(double)), "cudaMalloc d_delta");
        if (opt.method == Method::RedBlackGS || opt.method == Method::SOR) {
            check_cuda(cudaMalloc(&d_delta_black, block_count * sizeof(double)),
                       "cudaMalloc d_delta_black");
        }

        std::unique_ptr<AsyncFieldWriter> field_writer;
        if (!opt.output_path.empty()) {
            field_writer = std::make_unique<AsyncFieldWriter>(opt.output_path, opt.nx,
                                                              opt.ny, opt.io_threads);
        }
        int last_output_iter = 0;

        cudaStream_t compute_stream = nullptr;
        check_cuda(cudaStreamCreateWithFlags(&compute_stream, cudaStreamNonBlocking),
                   "cudaStreamCreateWithFlags compute");
        cudaEvent_t start{};
        cudaEvent_t stop{};
        check_cuda(cudaEventCreate(&start), "cudaEventCreate start");
        check_cuda(cudaEventCreate(&stop), "cudaEventCreate stop");
        check_cuda(cudaDeviceSynchronize(), "cudaDeviceSynchronize before timing");
        const auto total_wall_start = std::chrono::high_resolution_clock::now();
        check_cuda(cudaEventRecord(start, compute_stream), "cudaEventRecord start");

        int completed_iters = 0;
        double final_delta = std::numeric_limits<double>::infinity();

        const std::size_t reduce_bytes =
            static_cast<std::size_t>(opt.block_x) * opt.block_y * sizeof(double);
        const std::size_t shared_jacobi_bytes =
            (static_cast<std::size_t>(opt.block_x + 2) * (opt.block_y + 2) +
             static_cast<std::size_t>(opt.block_x) * opt.block_y) *
            sizeof(double);

        for (int iter = 1; iter <= opt.max_iters; ++iter) {
            if (opt.method == Method::Jacobi) {
                if (field_writer) {
                    field_writer->wait_if_reads(d_next);
                }
                jacobi_global_kernel<<<grid, block, reduce_bytes, compute_stream>>>(
                    d_u, d_next, d_delta, opt.nx, opt.ny);
                std::swap(d_u, d_next);
            } else if (opt.method == Method::JacobiShared) {
                if (field_writer) {
                    field_writer->wait_if_reads(d_next);
                }
                jacobi_shared_kernel<<<grid, block, shared_jacobi_bytes, compute_stream>>>(
                    d_u, d_next, d_delta, opt.nx, opt.ny);
                std::swap(d_u, d_next);
            } else {
                if (field_writer) {
                    field_writer->wait_if_reads(d_u);
                }
                red_black_kernel<<<grid, block, reduce_bytes, compute_stream>>>(
                    d_u, d_delta, opt.nx, opt.ny, 0, opt.omega);
                red_black_kernel<<<grid, block, reduce_bytes, compute_stream>>>(
                    d_u, d_delta_black, opt.nx, opt.ny, 1, opt.omega);
            }
            check_cuda(cudaGetLastError(), "iteration kernel launch");
            completed_iters = iter;

            const bool should_check =
                (iter % opt.check_every == 0) || (iter == opt.max_iters);
            if (should_check) {
                check_cuda(cudaStreamSynchronize(compute_stream),
                           "cudaStreamSynchronize before convergence check");
                check_cuda(cudaMemcpy(h_delta.data(), d_delta,
                                      block_count * sizeof(double),
                                      cudaMemcpyDeviceToHost),
                           "cudaMemcpy d_delta");
                final_delta = max_block_delta(h_delta);
                if (d_delta_black != nullptr) {
                    check_cuda(cudaMemcpy(h_delta_black.data(), d_delta_black,
                                          block_count * sizeof(double),
                                          cudaMemcpyDeviceToHost),
                               "cudaMemcpy d_delta_black");
                    final_delta = std::max(final_delta, max_block_delta(h_delta_black));
                }
                if (opt.tol > 0.0 && final_delta < opt.tol) {
                    break;
                }
            }

            if (field_writer && opt.output_every > 0 && iter % opt.output_every == 0) {
                field_writer->start_snapshot(d_u, iter, compute_stream);
                last_output_iter = iter;
            }
        }

        check_cuda(cudaEventRecord(stop, compute_stream), "cudaEventRecord stop");
        check_cuda(cudaEventSynchronize(stop), "cudaEventSynchronize stop");
        float elapsed_ms = 0.0f;
        check_cuda(cudaEventElapsedTime(&elapsed_ms, start, stop),
                   "cudaEventElapsedTime");

        if (field_writer && last_output_iter != completed_iters) {
            field_writer->start_snapshot(d_u, completed_iters, compute_stream);
            last_output_iter = completed_iters;
        }
        if (field_writer) {
            field_writer->finalize();
        }
        const double total_wall_sec =
            std::chrono::duration<double>(std::chrono::high_resolution_clock::now() -
                                          total_wall_start)
                .count();

        double max_error = std::numeric_limits<double>::quiet_NaN();
        if (opt.verify) {
            std::vector<double> h_u(total);
            check_cuda(cudaMemcpy(h_u.data(), d_u, total * sizeof(double),
                                  cudaMemcpyDeviceToHost),
                       "cudaMemcpy solution");
            max_error = max_error_against_exact(h_u, opt.nx, opt.ny);
        }

        const double elapsed_sec = static_cast<double>(elapsed_ms) * 1.0e-3;
        const double point_updates =
            static_cast<double>(completed_iters) * (opt.nx - 2) * (opt.ny - 2);
        const double mega_updates_per_sec = point_updates / elapsed_sec / 1.0e6;

        std::cout << std::fixed << std::setprecision(6)
                  << "device=\"" << prop.name << "\""
                  << ",method=" << method_name(opt.method)
                  << ",nx=" << opt.nx
                  << ",ny=" << opt.ny
                  << ",block=" << opt.block_x << "x" << opt.block_y
                  << ",omega=" << opt.omega
                  << ",iterations=" << completed_iters
                  << ",time_sec=" << elapsed_sec
                  << ",mupdates_per_sec=" << mega_updates_per_sec
                  << std::scientific
                  << ",final_delta=" << final_delta
                  << ",max_error=" << max_error;
        if (field_writer) {
            std::cout << std::fixed << std::setprecision(6)
                      << ",io_snapshots=" << field_writer->snapshots()
                      << ",io_bytes=" << field_writer->bytes_written()
                      << ",total_wall_sec=" << total_wall_sec
                      << ",io_enqueue_sec=" << field_writer->enqueue_sec()
                      << ",io_wait_sec=" << field_writer->wait_sec()
                      << ",io_background_sec=" << field_writer->background_sec();
        }
        std::cout << "\n";

        cudaEventDestroy(start);
        cudaEventDestroy(stop);
        cudaStreamDestroy(compute_stream);
        cudaFree(d_delta_black);
        cudaFree(d_delta);
        cudaFree(d_next);
        cudaFree(d_u);
    } catch (const std::exception& ex) {
        std::cerr << "Fatal: " << ex.what() << "\n";
        return 1;
    }
    return 0;
}
