#include <mpi.h>

#include <algorithm>
#include <cmath>
#include <cstdlib>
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
    int nx = 128;
    int ny = 128;
    int max_iters = 1000;
    int check_every = 50;
    double tol = 1.0e-8;
};

struct Block1D {
    int size = 0;
    int start = 1;
};

[[noreturn]] void usage_and_exit(int rank, const std::string& message) {
    if (rank == 0) {
        if (!message.empty()) {
            std::cerr << "Error: " << message << "\n";
        }
        std::cerr
            << "Usage: ./laplace_mpi [--nx N] [--ny N] [--max-iters K]\n"
            << "                     [--tol EPS] [--check-every K]\n"
            << "\n"
            << "Solves Laplace equation on [0,1]x[0,1] with Dirichlet BC:\n"
            << "  u(x,0)=0, u(0,y)=0, u(1,y)=0, u(x,1)=sin(pi*x)\n";
    }
    MPI_Abort(MPI_COMM_WORLD, 1);
    std::exit(1);
}

int parse_int(const char* value, const std::string& name, int rank) {
    char* end = nullptr;
    const long parsed = std::strtol(value, &end, 10);
    if (*value == '\0' || *end != '\0' || parsed < 0 ||
        parsed > std::numeric_limits<int>::max()) {
        usage_and_exit(rank, "invalid integer for " + name);
    }
    return static_cast<int>(parsed);
}

double parse_double(const char* value, const std::string& name, int rank) {
    char* end = nullptr;
    const double parsed = std::strtod(value, &end);
    if (*value == '\0' || *end != '\0' || parsed < 0.0) {
        usage_and_exit(rank, "invalid non-negative floating point value for " + name);
    }
    return parsed;
}

Options parse_options(int argc, char** argv, int rank) {
    Options opt;
    for (int arg = 1; arg < argc; ++arg) {
        const std::string key = argv[arg];
        if (key == "--help" || key == "-h") {
            usage_and_exit(rank, "");
        }
        if (arg + 1 >= argc) {
            usage_and_exit(rank, "missing value for " + key);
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
        } else if (key == "--tol") {
            opt.tol = parse_double(value, key, rank);
        } else {
            usage_and_exit(rank, "unknown option " + key);
        }
    }
    if (opt.nx < 3 || opt.ny < 3) {
        usage_and_exit(rank, "--nx and --ny must be at least 3");
    }
    if (opt.max_iters < 1) {
        usage_and_exit(rank, "--max-iters must be at least 1");
    }
    if (opt.check_every < 1) {
        usage_and_exit(rank, "--check-every must be at least 1");
    }
    return opt;
}

Block1D split_interior(int global_interior, int parts, int coord) {
    const int base = global_interior / parts;
    const int rem = global_interior % parts;
    Block1D block;
    block.size = base + (coord < rem ? 1 : 0);
    block.start = 1 + coord * base + std::min(coord, rem);
    return block;
}

double boundary_value(int global_i, int global_j, int nx, int ny) {
    if (global_j == ny - 1) {
        const double x = static_cast<double>(global_i) / static_cast<double>(nx - 1);
        return std::sin(kPi * x);
    }
    return 0.0;
}

double exact_solution(int global_i, int global_j, int nx, int ny) {
    const double x = static_cast<double>(global_i) / static_cast<double>(nx - 1);
    const double y = static_cast<double>(global_j) / static_cast<double>(ny - 1);
    return std::sin(kPi * x) * std::sinh(kPi * y) / std::sinh(kPi);
}

class LocalGrid {
   public:
    LocalGrid(int local_nx, int local_ny)
        : nx_(local_nx),
          ny_(local_ny),
          ld_(local_ny + 2),
          values_((local_nx + 2) * (local_ny + 2), 0.0),
          next_((local_nx + 2) * (local_ny + 2), 0.0) {}

    double& u(int i, int j) { return values_[idx(i, j)]; }
    const double& u(int i, int j) const { return values_[idx(i, j)]; }
    double& unew(int i, int j) { return next_[idx(i, j)]; }

    int nx() const { return nx_; }
    int ny() const { return ny_; }
    int ld() const { return ld_; }
    double* data() { return values_.data(); }
    void swap() { values_.swap(next_); }

   private:
    int idx(int i, int j) const { return i * ld_ + j; }

    int nx_;
    int ny_;
    int ld_;
    std::vector<double> values_;
    std::vector<double> next_;
};

void apply_physical_boundaries(LocalGrid& grid, const Block1D& bx, const Block1D& by,
                               const int coords[2], const int dims[2], int nx, int ny) {
    if (coords[0] == 0) {
        for (int j = 1; j <= grid.ny(); ++j) {
            const int gj = by.start + j - 1;
            grid.u(0, j) = boundary_value(0, gj, nx, ny);
        }
    }
    if (coords[0] == dims[0] - 1) {
        for (int j = 1; j <= grid.ny(); ++j) {
            const int gj = by.start + j - 1;
            grid.u(grid.nx() + 1, j) = boundary_value(nx - 1, gj, nx, ny);
        }
    }
    if (coords[1] == 0) {
        for (int i = 1; i <= grid.nx(); ++i) {
            const int gi = bx.start + i - 1;
            grid.u(i, 0) = boundary_value(gi, 0, nx, ny);
        }
    }
    if (coords[1] == dims[1] - 1) {
        for (int i = 1; i <= grid.nx(); ++i) {
            const int gi = bx.start + i - 1;
            grid.u(i, grid.ny() + 1) = boundary_value(gi, ny - 1, nx, ny);
        }
    }
}

void exchange_halos(LocalGrid& grid, MPI_Comm cart_comm, int left, int right, int down,
                    int up, MPI_Datatype row_type) {
    MPI_Status status;

    MPI_Sendrecv(&grid.u(1, 1), grid.ny(), MPI_DOUBLE, left, 10,
                 &grid.u(grid.nx() + 1, 1), grid.ny(), MPI_DOUBLE, right, 10,
                 cart_comm, &status);

    MPI_Sendrecv(&grid.u(grid.nx(), 1), grid.ny(), MPI_DOUBLE, right, 11,
                 &grid.u(0, 1), grid.ny(), MPI_DOUBLE, left, 11,
                 cart_comm, &status);

    MPI_Sendrecv(&grid.u(1, 1), 1, row_type, down, 20,
                 &grid.u(1, grid.ny() + 1), 1, row_type, up, 20,
                 cart_comm, &status);

    MPI_Sendrecv(&grid.u(1, grid.ny()), 1, row_type, up, 21,
                 &grid.u(1, 0), 1, row_type, down, 21,
                 cart_comm, &status);
}

double jacobi_step(LocalGrid& grid) {
    double local_delta = 0.0;
    for (int i = 1; i <= grid.nx(); ++i) {
        for (int j = 1; j <= grid.ny(); ++j) {
            const double updated =
                0.25 * (grid.u(i - 1, j) + grid.u(i + 1, j) + grid.u(i, j - 1) +
                        grid.u(i, j + 1));
            local_delta = std::max(local_delta, std::abs(updated - grid.u(i, j)));
            grid.unew(i, j) = updated;
        }
    }
    grid.swap();
    return local_delta;
}

double local_max_error(const LocalGrid& grid, const Block1D& bx, const Block1D& by, int nx,
                       int ny) {
    double err = 0.0;
    for (int i = 1; i <= grid.nx(); ++i) {
        const int gi = bx.start + i - 1;
        for (int j = 1; j <= grid.ny(); ++j) {
            const int gj = by.start + j - 1;
            err = std::max(err, std::abs(grid.u(i, j) - exact_solution(gi, gj, nx, ny)));
        }
    }
    return err;
}

}  // namespace

int main(int argc, char** argv) {
    MPI_Init(&argc, &argv);

    int world_rank = 0;
    int world_size = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &world_rank);
    MPI_Comm_size(MPI_COMM_WORLD, &world_size);

    const Options opt = parse_options(argc, argv, world_rank);
    if (world_size > (opt.nx - 2) * (opt.ny - 2)) {
        usage_and_exit(world_rank, "more MPI processes than interior grid points");
    }

    int dims[2] = {0, 0};
    MPI_Dims_create(world_size, 2, dims);
    const int periods[2] = {0, 0};
    MPI_Comm cart_comm = MPI_COMM_NULL;
    MPI_Cart_create(MPI_COMM_WORLD, 2, dims, periods, 1, &cart_comm);

    int rank = 0;
    int coords[2] = {0, 0};
    MPI_Comm_rank(cart_comm, &rank);
    MPI_Cart_coords(cart_comm, rank, 2, coords);

    int left = MPI_PROC_NULL;
    int right = MPI_PROC_NULL;
    int down = MPI_PROC_NULL;
    int up = MPI_PROC_NULL;
    MPI_Cart_shift(cart_comm, 0, 1, &left, &right);
    MPI_Cart_shift(cart_comm, 1, 1, &down, &up);

    const Block1D bx = split_interior(opt.nx - 2, dims[0], coords[0]);
    const Block1D by = split_interior(opt.ny - 2, dims[1], coords[1]);
    LocalGrid grid(bx.size, by.size);

    MPI_Datatype row_type;
    MPI_Type_vector(grid.nx(), 1, grid.ld(), MPI_DOUBLE, &row_type);
    MPI_Type_commit(&row_type);

    MPI_Barrier(cart_comm);
    const double t0 = MPI_Wtime();

    int iter = 0;
    int completed_iters = 0;
    double global_delta = std::numeric_limits<double>::infinity();
    for (iter = 1; iter <= opt.max_iters; ++iter) {
        apply_physical_boundaries(grid, bx, by, coords, dims, opt.nx, opt.ny);
        exchange_halos(grid, cart_comm, left, right, down, up, row_type);
        const double local_delta = jacobi_step(grid);
        completed_iters = iter;

        if (opt.tol > 0.0 && (iter % opt.check_every == 0 || iter == opt.max_iters)) {
            MPI_Allreduce(&local_delta, &global_delta, 1, MPI_DOUBLE, MPI_MAX, cart_comm);
            if (global_delta < opt.tol) {
                break;
            }
        } else if (opt.tol == 0.0 && iter == opt.max_iters) {
            MPI_Allreduce(&local_delta, &global_delta, 1, MPI_DOUBLE, MPI_MAX, cart_comm);
        }
    }

    apply_physical_boundaries(grid, bx, by, coords, dims, opt.nx, opt.ny);
    exchange_halos(grid, cart_comm, left, right, down, up, row_type);

    MPI_Barrier(cart_comm);
    const double t1 = MPI_Wtime();

    const double local_err = local_max_error(grid, bx, by, opt.nx, opt.ny);
    double global_err = 0.0;
    MPI_Allreduce(&local_err, &global_err, 1, MPI_DOUBLE, MPI_MAX, cart_comm);

    if (rank == 0) {
        std::cout << std::fixed << std::setprecision(6)
                  << "processes=" << world_size << ",px=" << dims[0] << ",py=" << dims[1]
                  << ",nx=" << opt.nx << ",ny=" << opt.ny << ",iterations=" << completed_iters
                  << ",time_sec=" << (t1 - t0) << std::scientific
                  << ",final_delta=" << global_delta << ",max_error=" << global_err
                  << "\n";
    }

    MPI_Type_free(&row_type);
    MPI_Comm_free(&cart_comm);
    MPI_Finalize();
    return 0;
}