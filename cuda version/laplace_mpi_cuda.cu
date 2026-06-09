#include <cuda_runtime.h>
#include <mpi.h>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

constexpr double kPi = 3.141592653589793238462643383279502884;

struct Options {
    int nx = 4096;
    int ny = 4096;
    int max_iters = 500;
    int check_every = 500;
    int block_x = 16;
    int block_y = 16;
    double tol = 0.0;
    bool verify = false;
};

struct Block1D {
    int size = 0;
    int start = 1;
};

[[noreturn]] void usage_and_abort(int rank, const std::string& message) {
    if (rank == 0) {
        if (!message.empty()) {
            std::cerr << "Error: " << message << "\n";
        }
        std::cerr
            << "Usage: mpirun -np P ./laplace_mpi_cuda [--nx N] [--ny N]\n"
            << "                                      [--max-iters K] [--check-every K]\n"
            << "                                      [--tol EPS] [--block-x N] [--block-y N]\n"
            << "                                      [--no-verify]\n";
    }
    MPI_Abort(MPI_COMM_WORLD, 1);
    std::exit(1);
}

int parse_int(const char* value, const std::string& name, int rank) {
    char* end = nullptr;
    const long parsed = std::strtol(value, &end, 10);
    if (*value == '\0' || *end != '\0' || parsed < 0 ||
        parsed > std::numeric_limits<int>::max()) {
        usage_and_abort(rank, "invalid integer for " + name);
    }
    return static_cast<int>(parsed);
}

double parse_double(const char* value, const std::string& name, int rank) {
    char* end = nullptr;
    const double parsed = std::strtod(value, &end);
    if (*value == '\0' || *end != '\0' || !std::isfinite(parsed) || parsed < 0.0) {
        usage_and_abort(rank, "invalid non-negative floating point value for " + name);
    }
    return parsed;
}

Options parse_options(int argc, char** argv, int rank) {
    Options opt;
    for (int arg = 1; arg < argc; ++arg) {
        const std::string key = argv[arg];
        if (key == "--help" || key == "-h") {
            usage_and_abort(rank, "");
        }
        if (key == "--no-verify") {
            opt.verify = false;
            continue;
        }
        if (key == "--verify") {
            opt.verify = true;
            continue;
        }
        if (arg + 1 >= argc) {
            usage_and_abort(rank, "missing value for " + key);
        }
        const char* value = argv[++arg];
        if (key == "--nx") {
            opt.nx = parse_int(value, key, rank);
        } else if (key == "--ny") {
            opt.ny = parse_int(value, key, rank);
        } else if (key == "--max-iters") {
            opt.max_iters = parse_int(value, key, rank);
        } else if (key == "--check-every") {
            opt.check_every = parse_int(value, key, rank);
        } else if (key == "--block-x") {
            opt.block_x = parse_int(value, key, rank);
        } else if (key == "--block-y") {
            opt.block_y = parse_int(value, key, rank);
        } else if (key == "--tol") {
            opt.tol = parse_double(value, key, rank);
        } else {
            usage_and_abort(rank, "unknown option " + key);
        }
    }

    if (opt.nx < 3 || opt.ny < 3) {
        usage_and_abort(rank, "--nx and --ny must be at least 3");
    }
    if (opt.max_iters < 1) {
        usage_and_abort(rank, "--max-iters must be at least 1");
    }
    if (opt.check_every < 1) {
        usage_and_abort(rank, "--check-every must be at least 1");
    }
    const int threads_per_block = opt.block_x * opt.block_y;
    if (opt.block_x < 1 || opt.block_y < 1 || threads_per_block > 1024 ||
        (threads_per_block & (threads_per_block - 1)) != 0) {
        usage_and_abort(rank, "CUDA block dimensions must contain a power-of-two number of "
                              "threads and no more than 1024 threads");
    }
    return opt;
}

Block1D split_interior_rows(int global_interior_rows, int parts, int rank) {
    const int base = global_interior_rows / parts;
    const int rem = global_interior_rows % parts;
    Block1D block;
    block.size = base + (rank < rem ? 1 : 0);
    block.start = 1 + rank * base + std::min(rank, rem);
    return block;
}

void check_cuda(cudaError_t status, const char* where) {
    if (status != cudaSuccess) {
        std::ostringstream oss;
        oss << where << ": " << cudaGetErrorString(status);
        throw std::runtime_error(oss.str());
    }
}

int local_rank_from_env(int world_rank) {
    const char* names[] = {
        "OMPI_COMM_WORLD_LOCAL_RANK",
        "MV2_COMM_WORLD_LOCAL_RANK",
        "SLURM_LOCALID",
        "MPI_LOCALRANKID",
    };
    for (const char* name : names) {
        const char* value = std::getenv(name);
        if (value != nullptr && *value != '\0') {
            return std::atoi(value);
        }
    }
    return world_rank;
}

double exact_solution(int i, int j, int nx, int ny) {
    const double x = static_cast<double>(i) / static_cast<double>(nx - 1);
    const double y = static_cast<double>(j) / static_cast<double>(ny - 1);
    return std::sin(kPi * x) * std::sinh(kPi * y) / std::sinh(kPi);
}

__global__ void apply_boundary_kernel(double* u, int nx, int local_ny, int global_start_j,
                                      int global_ny) {
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const int total_rows = local_ny + 2;
    const int total_cells = total_rows * nx;
    for (int p = tid; p < total_cells; p += blockDim.x * gridDim.x) {
        const int i = p % nx;
        const int local_j = p / nx;
        const int global_j = global_start_j + local_j - 1;
        if (i == 0 || i == nx - 1 || global_j == 0) {
            u[p] = 0.0;
        } else if (global_j == global_ny - 1) {
            const double x = static_cast<double>(i) / static_cast<double>(nx - 1);
            u[p] = sin(kPi * x);
        }
    }
}

__global__ void jacobi_kernel(const double* u, double* unew, double* block_delta, int nx,
                              int local_ny) {
    extern __shared__ double scratch[];
    const int i = blockIdx.x * blockDim.x + threadIdx.x + 1;
    const int j = blockIdx.y * blockDim.y + threadIdx.y + 1;
    const int local_tid = threadIdx.y * blockDim.x + threadIdx.x;
    const int block_tid = blockIdx.y * gridDim.x + blockIdx.x;

    double delta = 0.0;
    if (i < nx - 1 && j <= local_ny) {
        const int p = j * nx + i;
        const double updated = 0.25 * (u[p - 1] + u[p + 1] + u[p - nx] + u[p + nx]);
        unew[p] = updated;
        delta = fabs(updated - u[p]);
    }

    scratch[local_tid] = delta;
    __syncthreads();

    const int block_size = blockDim.x * blockDim.y;
    for (int stride = block_size / 2; stride > 0; stride >>= 1) {
        if (local_tid < stride) {
            scratch[local_tid] = fmax(scratch[local_tid], scratch[local_tid + stride]);
        }
        __syncthreads();
    }
    if (local_tid == 0) {
        block_delta[block_tid] = scratch[0];
    }
}

void exchange_halos(double* d_u, int nx, int local_ny, int down, int up, MPI_Comm comm,
                    std::vector<double>& send_down, std::vector<double>& recv_down,
                    std::vector<double>& send_up, std::vector<double>& recv_up) {
    if (down != MPI_PROC_NULL) {
        check_cuda(cudaMemcpy(send_down.data(), d_u + nx, nx * sizeof(double),
                              cudaMemcpyDeviceToHost),
                   "cudaMemcpy send_down");
    }
    if (up != MPI_PROC_NULL) {
        check_cuda(cudaMemcpy(send_up.data(), d_u + static_cast<std::size_t>(local_ny) * nx,
                              nx * sizeof(double), cudaMemcpyDeviceToHost),
                   "cudaMemcpy send_up");
    }

    MPI_Sendrecv(send_down.data(), nx, MPI_DOUBLE, down, 10, recv_up.data(), nx, MPI_DOUBLE,
                 up, 10, comm, MPI_STATUS_IGNORE);
    MPI_Sendrecv(send_up.data(), nx, MPI_DOUBLE, up, 11, recv_down.data(), nx, MPI_DOUBLE,
                 down, 11, comm, MPI_STATUS_IGNORE);

    if (down != MPI_PROC_NULL) {
        check_cuda(cudaMemcpy(d_u, recv_down.data(), nx * sizeof(double),
                              cudaMemcpyHostToDevice),
                   "cudaMemcpy recv_down");
    }
    if (up != MPI_PROC_NULL) {
        check_cuda(cudaMemcpy(d_u + static_cast<std::size_t>(local_ny + 1) * nx,
                              recv_up.data(), nx * sizeof(double), cudaMemcpyHostToDevice),
                   "cudaMemcpy recv_up");
    }
}

double max_block_delta(const std::vector<double>& deltas) {
    double result = 0.0;
    for (double value : deltas) {
        result = std::max(result, value);
    }
    return result;
}

double verify_error(const std::vector<double>& h_u, int nx, int local_ny, int global_start_j,
                    int global_ny) {
    double err = 0.0;
    for (int lj = 1; lj <= local_ny; ++lj) {
        const int gj = global_start_j + lj - 1;
        for (int i = 1; i < nx - 1; ++i) {
            const double diff = std::abs(h_u[static_cast<std::size_t>(lj) * nx + i] -
                                         exact_solution(i, gj, nx, global_ny));
            err = std::max(err, diff);
        }
    }
    return err;
}

void run(int argc, char** argv) {
    int world_rank = 0;
    int world_size = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &world_rank);
    MPI_Comm_size(MPI_COMM_WORLD, &world_size);

    const Options opt = parse_options(argc, argv, world_rank);
    if (world_size > opt.ny - 2) {
        usage_and_abort(world_rank, "more ranks than interior rows");
    }

    int device_count = 0;
    check_cuda(cudaGetDeviceCount(&device_count), "cudaGetDeviceCount");
    if (device_count < 1) {
        throw std::runtime_error("no CUDA devices visible");
    }
    const int local_rank = local_rank_from_env(world_rank);
    const int device = local_rank % device_count;
    check_cuda(cudaSetDevice(device), "cudaSetDevice");
    cudaDeviceProp prop{};
    check_cuda(cudaGetDeviceProperties(&prop, device), "cudaGetDeviceProperties");

    const Block1D block = split_interior_rows(opt.ny - 2, world_size, world_rank);
    const int local_ny = block.size;
    const std::size_t cells = static_cast<std::size_t>(local_ny + 2) * opt.nx;

    double* d_u = nullptr;
    double* d_next = nullptr;
    double* d_delta = nullptr;
    check_cuda(cudaMalloc(&d_u, cells * sizeof(double)), "cudaMalloc d_u");
    check_cuda(cudaMalloc(&d_next, cells * sizeof(double)), "cudaMalloc d_next");
    check_cuda(cudaMemset(d_u, 0, cells * sizeof(double)), "cudaMemset d_u");
    check_cuda(cudaMemset(d_next, 0, cells * sizeof(double)), "cudaMemset d_next");

    const dim3 block_dim(opt.block_x, opt.block_y);
    const dim3 grid_dim((opt.nx - 2 + opt.block_x - 1) / opt.block_x,
                        (local_ny + opt.block_y - 1) / opt.block_y);
    const int reduction_blocks = grid_dim.x * grid_dim.y;
    check_cuda(cudaMalloc(&d_delta, static_cast<std::size_t>(reduction_blocks) *
                                       sizeof(double)),
               "cudaMalloc d_delta");

    std::vector<double> h_delta(reduction_blocks);
    std::vector<double> send_down(opt.nx), recv_down(opt.nx), send_up(opt.nx), recv_up(opt.nx);

    const int down = (world_rank == 0) ? MPI_PROC_NULL : world_rank - 1;
    const int up = (world_rank == world_size - 1) ? MPI_PROC_NULL : world_rank + 1;

    apply_boundary_kernel<<<256, 256>>>(d_u, opt.nx, local_ny, block.start, opt.ny);
    apply_boundary_kernel<<<256, 256>>>(d_next, opt.nx, local_ny, block.start, opt.ny);
    check_cuda(cudaGetLastError(), "apply_boundary_kernel");
    check_cuda(cudaDeviceSynchronize(), "cudaDeviceSynchronize init");

    MPI_Barrier(MPI_COMM_WORLD);
    const double t0 = MPI_Wtime();

    int completed_iters = 0;
    bool converged = false;
    double global_delta = 0.0;
    for (int iter = 1; iter <= opt.max_iters; ++iter) {
        apply_boundary_kernel<<<256, 256>>>(d_u, opt.nx, local_ny, block.start, opt.ny);
        exchange_halos(d_u, opt.nx, local_ny, down, up, MPI_COMM_WORLD, send_down,
                       recv_down, send_up, recv_up);

        jacobi_kernel<<<grid_dim, block_dim, opt.block_x * opt.block_y * sizeof(double)>>>(
            d_u, d_next, d_delta, opt.nx, local_ny);
        check_cuda(cudaGetLastError(), "jacobi_kernel");

        completed_iters = iter;
        if (iter % opt.check_every == 0 || iter == opt.max_iters) {
            check_cuda(cudaMemcpy(h_delta.data(), d_delta,
                                  static_cast<std::size_t>(reduction_blocks) *
                                      sizeof(double),
                                  cudaMemcpyDeviceToHost),
                       "cudaMemcpy d_delta");
            const double local_delta = max_block_delta(h_delta);
            MPI_Allreduce(&local_delta, &global_delta, 1, MPI_DOUBLE, MPI_MAX,
                          MPI_COMM_WORLD);
            if (opt.tol > 0.0 && global_delta < opt.tol) {
                converged = true;
                std::swap(d_u, d_next);
                break;
            }
        }
        std::swap(d_u, d_next);
    }

    check_cuda(cudaDeviceSynchronize(), "cudaDeviceSynchronize final");
    MPI_Barrier(MPI_COMM_WORLD);
    const double t1 = MPI_Wtime();

    double global_error = std::numeric_limits<double>::quiet_NaN();
    if (opt.verify) {
        apply_boundary_kernel<<<256, 256>>>(d_u, opt.nx, local_ny, block.start, opt.ny);
        exchange_halos(d_u, opt.nx, local_ny, down, up, MPI_COMM_WORLD, send_down,
                       recv_down, send_up, recv_up);
        std::vector<double> h_u(cells);
        check_cuda(cudaMemcpy(h_u.data(), d_u, cells * sizeof(double), cudaMemcpyDeviceToHost),
                   "cudaMemcpy verify");
        const double local_error = verify_error(h_u, opt.nx, local_ny, block.start, opt.ny);
        MPI_Allreduce(&local_error, &global_error, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
    }

    int min_local_ny = 0;
    int max_local_ny = 0;
    MPI_Allreduce(&local_ny, &min_local_ny, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
    MPI_Allreduce(&local_ny, &max_local_ny, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);

    const double elapsed = t1 - t0;
    const double updates = static_cast<double>(completed_iters) * (opt.nx - 2) *
                           static_cast<double>(opt.ny - 2);
    const double mupdates_per_sec = updates / elapsed / 1.0e6;

    if (world_rank == 0) {
        std::cout << std::setprecision(8) << std::fixed
                  << "backend=mpi_cuda"
                  << ",ranks=" << world_size
                  << ",device_count_per_node=" << device_count
                  << ",rank0_device=\"" << prop.name << "\""
                  << ",nx=" << opt.nx
                  << ",ny=" << opt.ny
                  << ",local_ny_min=" << min_local_ny
                  << ",local_ny_max=" << max_local_ny
                  << ",iterations=" << completed_iters
                  << ",converged=" << (converged ? 1 : 0)
                  << ",time_sec=" << elapsed
                  << ",mupdates_per_sec=" << mupdates_per_sec
                  << ",max_delta=" << std::scientific << global_delta
                  << ",max_error=" << global_error << std::defaultfloat << "\n";
    }

    cudaFree(d_delta);
    cudaFree(d_next);
    cudaFree(d_u);
}

}  // namespace

int main(int argc, char** argv) {
    MPI_Init(&argc, &argv);
    try {
        run(argc, argv);
    } catch (const std::exception& ex) {
        int rank = 0;
        MPI_Comm_rank(MPI_COMM_WORLD, &rank);
        std::cerr << "rank " << rank << ": " << ex.what() << "\n";
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
    MPI_Finalize();
    return 0;
}
