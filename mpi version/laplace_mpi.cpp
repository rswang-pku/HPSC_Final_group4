#include <mpi.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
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

// =====================================================================
// Enums & Options
// =====================================================================

enum class Method { Jacobi, GaussSeidel, SOR };

struct Options {
    int nx = 128;
    int ny = 128;
    int max_iters = 1000;
    int check_every = 50;
    double tol = 1.0e-8;
    Method method = Method::Jacobi;
    double omega = 0.0;           // 0 = auto-compute optimal
    std::string output_file;
    bool async_io = false;
};

struct Block1D {
    int size = 0;
    int start = 1;
};

// =====================================================================
// Utility helpers
// =====================================================================

[[noreturn]] void usage_and_exit(int rank, const std::string& message) {
    if (rank == 0) {
        if (!message.empty()) {
            std::cerr << "Error: " << message << "\n\n";
        }
        std::cerr
            << "Usage: ./laplace_mpi [--nx N] [--ny N] [--max-iters K]\n"
            << "                     [--tol EPS] [--check-every K]\n"
            << "                     [--method {jacobi|gs|sor}] [--omega VAL]\n"
            << "                     [--output PATH] [--async-io]\n"
            << "\n"
            << "Solves Laplace equation on [0,1]x[0,1] with Dirichlet BC:\n"
            << "  u(x,0)=0, u(0,y)=0, u(1,y)=0, u(x,1)=sin(pi*x)\n"
            << "\n"
            << "Methods:\n"
            << "  jacobi   Jacobi iteration (default)\n"
            << "  gs       Gauss-Seidel with red-black ordering\n"
            << "  sor      SOR with red-black ordering\n"
            << "\n"
            << "Options:\n"
            << "  --omega VAL   SOR relaxation factor (default: auto-optimal)\n"
            << "  --output PATH Write solution to binary file via MPI-IO\n"
            << "  --async-io    Overlap I/O with computation\n";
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
        usage_and_exit(rank,
                        "invalid non-negative floating point value for " + name);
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
        if (arg + 1 >= argc &&
            key != "--async-io") {
            usage_and_exit(rank, "missing value for " + key);
        }
        if (key == "--nx") {
            opt.nx = parse_int(argv[++arg], key, rank);
        } else if (key == "--ny") {
            opt.ny = parse_int(argv[++arg], key, rank);
        } else if (key == "--max-iters") {
            opt.max_iters = parse_int(argv[++arg], key, rank);
        } else if (key == "--check-every") {
            opt.check_every = parse_int(argv[++arg], key, rank);
        } else if (key == "--tol") {
            opt.tol = parse_double(argv[++arg], key, rank);
        } else if (key == "--method") {
            const std::string m = argv[++arg];
            if (m == "jacobi")      opt.method = Method::Jacobi;
            else if (m == "gs" || m == "gauss-seidel")
                                     opt.method = Method::GaussSeidel;
            else if (m == "sor")    opt.method = Method::SOR;
            else usage_and_exit(rank, "unknown method: " + m);
        } else if (key == "--omega") {
            opt.omega = parse_double(argv[++arg], key, rank);
        } else if (key == "--output") {
            opt.output_file = argv[++arg];
        } else if (key == "--async-io") {
            opt.async_io = true;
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
    if (opt.omega != 0.0 && opt.method != Method::SOR) {
        if (rank == 0) std::cerr << "Warning: --omega ignored (not SOR)\n";
    }
    if (opt.async_io && opt.output_file.empty()) {
        if (rank == 0)
            std::cerr << "Warning: --async-io has no effect without --output\n";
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
        const double x =
            static_cast<double>(global_i) / static_cast<double>(nx - 1);
        return std::sin(kPi * x);
    }
    return 0.0;
}

double exact_solution(int global_i, int global_j, int nx, int ny) {
    const double x =
        static_cast<double>(global_i) / static_cast<double>(nx - 1);
    const double y =
        static_cast<double>(global_j) / static_cast<double>(ny - 1);
    return std::sin(kPi * x) * std::sinh(kPi * y) / std::sinh(kPi);
}

double compute_optimal_omega(int nx, int ny) {
    const double rho =
        0.5 * (std::cos(kPi / static_cast<double>(nx)) +
               std::cos(kPi / static_cast<double>(ny)));
    return 2.0 / (1.0 + std::sqrt(1.0 - rho * rho));
}

const char* method_name(Method m) {
    switch (m) {
        case Method::Jacobi:      return "Jacobi";
        case Method::GaussSeidel: return "Gauss-Seidel (red-black)";
        case Method::SOR:         return "SOR (red-black)";
    }
    return "unknown";
}

// =====================================================================
// LocalGrid — data storage for one subdomain
// =====================================================================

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
    int interior_size() const { return nx_ * ny_; }

    void swap() { values_.swap(next_); }

    // Pack interior points (no ghost cells) into contiguous row-major buffer
    void pack_interior(std::vector<double>& buf) const {
        buf.resize(static_cast<std::size_t>(nx_ * ny_));
        for (int i = 1; i <= nx_; ++i) {
            const int row_offset = (i - 1) * ny_;
            for (int j = 1; j <= ny_; ++j) {
                buf[static_cast<std::size_t>(row_offset + j - 1)] =
                    values_[idx(i, j)];
            }
        }
    }

   private:
    int idx(int i, int j) const { return i * ld_ + j; }

    int nx_;
    int ny_;
    int ld_;
    std::vector<double> values_;
    std::vector<double> next_;
};

// =====================================================================
// IOWriter — MPI-IO with optional async (stream) support
// =====================================================================

struct IOWriter {
    MPI_File fh = MPI_FILE_NULL;
    std::vector<double> write_buf;
    std::vector<MPIO_Request> io_requests;  // one per row for async writes
    bool io_pending = false;

    int nx_ = 0;
    int ny_ = 0;
    Block1D bx_;
    Block1D by_;

    // Open file (collective). Uses explicit-offset writes so no subarray
    // view is needed — each checkpoint naturally overwrites the same region.
    void open_io(MPI_Comm comm, const std::string& path, int nx, int ny,
                 const Block1D& bx, const Block1D& by) {
        nx_ = nx;
        ny_ = ny;
        bx_ = bx;
        by_ = by;

        int rc = MPI_File_open(comm, path.c_str(),
                               MPI_MODE_CREATE | MPI_MODE_WRONLY,
                               MPI_INFO_NULL, &fh);
        if (rc != MPI_SUCCESS && fh == MPI_FILE_NULL) {
            int rank;
            MPI_Comm_rank(comm, &rank);
            if (rank == 0)
                std::cerr << "Error: cannot open output file " << path << "\n";
            MPI_Abort(comm, 1);
        }

        write_buf.resize(static_cast<std::size_t>(bx.size * by.size));
    }

    // Pack interior and write each local row at its global file position
    // using MPI_File_write_at with explicit byte offsets.
    void write_checkpoint(const LocalGrid& grid, bool async) {
        grid.pack_interior(write_buf);

        // Wait for all previous async row-writes to complete
        if (async && io_pending) {
            for (auto& req : io_requests) {
                MPIO_Wait(&req, MPI_STATUS_IGNORE);
            }
            io_pending = false;
        }

        if (async) {
            io_requests.resize(static_cast<std::size_t>(bx_.size));
        }

        for (int ii = 0; ii < bx_.size; ++ii) {
            const int gi = bx_.start + ii;
            const MPI_Offset offset =
                static_cast<MPI_Offset>(gi * ny_ + by_.start) * sizeof(double);

            if (async) {
                MPI_File_iwrite_at(
                    fh, offset,
                    &write_buf[static_cast<std::size_t>(ii * by_.size)],
                    by_.size, MPI_DOUBLE,
                    &io_requests[static_cast<std::size_t>(ii)]);
                io_pending = true;
            } else {
                MPI_File_write_at(
                    fh, offset,
                    &write_buf[static_cast<std::size_t>(ii * by_.size)],
                    by_.size, MPI_DOUBLE, MPI_STATUS_IGNORE);
            }
        }
    }

    // Complete any pending async I/O
    void sync_io() {
        if (io_pending) {
            for (auto& req : io_requests) {
                MPIO_Wait(&req, MPI_STATUS_IGNORE);
            }
            io_pending = false;
        }
    }

    // Rank 0 writes physical boundary rows/cols using absolute offsets
    void write_boundaries(int nx, int ny) {
        sync_io();  // ensure all interior writes are done first

        // Helper buffer for one row/column of doubles
        std::vector<double> row(static_cast<std::size_t>(ny));
        std::vector<double> col(static_cast<std::size_t>(nx));

        // Bottom edge: j=0, all i
        for (int i = 0; i < nx; ++i) {
            col[static_cast<std::size_t>(i)] = boundary_value(i, 0, nx, ny);
        }
        // Write column j=0: file positions i*ny+0 for i=0..nx-1
        for (int i = 0; i < nx; ++i) {
            MPI_Offset off =
                static_cast<MPI_Offset>(i * ny) * sizeof(double);
            MPI_File_write_at(fh, off, &col[static_cast<std::size_t>(i)], 1,
                              MPI_DOUBLE, MPI_STATUS_IGNORE);
        }

        // Top edge: j=ny-1, all i
        for (int i = 0; i < nx; ++i) {
            col[static_cast<std::size_t>(i)] =
                boundary_value(i, ny - 1, nx, ny);
        }
        for (int i = 0; i < nx; ++i) {
            MPI_Offset off =
                static_cast<MPI_Offset>(i * ny + ny - 1) * sizeof(double);
            MPI_File_write_at(fh, off, &col[static_cast<std::size_t>(i)], 1,
                              MPI_DOUBLE, MPI_STATUS_IGNORE);
        }

        // Left edge: i=0, j=1..ny-2 (corners already done)
        for (int j = 1; j < ny - 1; ++j) {
            row[static_cast<std::size_t>(j)] = boundary_value(0, j, nx, ny);
        }
        if (ny > 2) {
            MPI_Offset off = static_cast<MPI_Offset>(1) * sizeof(double);
            MPI_File_write_at(fh, off, &row[1], ny - 2, MPI_DOUBLE,
                              MPI_STATUS_IGNORE);
        }

        // Right edge: i=nx-1, j=1..ny-2
        for (int j = 1; j < ny - 1; ++j) {
            row[static_cast<std::size_t>(j)] =
                boundary_value(nx - 1, j, nx, ny);
        }
        if (ny > 2) {
            MPI_Offset off =
                static_cast<MPI_Offset>((nx - 1) * ny + 1) * sizeof(double);
            MPI_File_write_at(fh, off, &row[1], ny - 2, MPI_DOUBLE,
                              MPI_STATUS_IGNORE);
        }
    }

    void close_io() {
        sync_io();
        if (fh != MPI_FILE_NULL) {
            MPI_File_close(&fh);
            fh = MPI_FILE_NULL;
        }
    }
};

// =====================================================================
// Timers
// =====================================================================

struct Timers {
    double compute  = 0.0;
    double halo     = 0.0;
    double converge = 0.0;
    double io       = 0.0;
    double total    = 0.0;
};

void print_timing_report(const Timers& t, int world_size, const Options& opt,
                         int completed_iters, double global_delta,
                         double global_err, double omega_used) {
    std::cout << std::fixed << std::setprecision(6)
              << "\n"
              << "# ========== Timing Report ==========\n"
              << "# Processes : " << world_size << "\n"
              << "# Grid      : " << opt.nx << " x " << opt.ny << "\n"
              << "# Method    : " << method_name(opt.method) << "\n";
    if (opt.method == Method::SOR) {
        std::cout << "# Omega     : " << omega_used << "\n";
    }
    std::cout << "# Iterations: " << completed_iters << "\n"
              << "# Final delta: " << global_delta << "\n"
              << "# Max error : " << global_err << "\n"
              << "#\n"
              << "# Total time : " << std::setw(10) << t.total << " sec\n"
              << "#   Compute  : " << std::setw(10) << t.compute << " sec ("
              << std::setw(5) << std::setprecision(1)
              << (100.0 * t.compute / t.total) << "%)\n"
              << "#   Halo exch: " << std::setw(10) << t.halo << " sec ("
              << std::setw(5) << std::setprecision(1)
              << (100.0 * t.halo / t.total) << "%)\n"
              << "#   Converge : " << std::setw(10) << t.converge << " sec ("
              << std::setw(5) << std::setprecision(1)
              << (100.0 * t.converge / t.total) << "%)\n"
              << "#   I/O      : " << std::setw(10) << t.io << " sec ("
              << std::setw(5) << std::setprecision(1)
              << (100.0 * t.io / t.total) << "%)\n"
              << "# ===================================\n"
              << std::scientific << std::setprecision(6);
}

// =====================================================================
// Boundary & halo exchange
// =====================================================================

void apply_physical_boundaries(LocalGrid& grid, const Block1D& bx,
                               const Block1D& by, const int coords[2],
                               const int dims[2], int nx, int ny) {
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

void exchange_halos(LocalGrid& grid, MPI_Comm cart_comm, int left, int right,
                    int down, int up, MPI_Datatype row_type) {
    MPI_Status status;

    // X-direction: left <-> right
    MPI_Sendrecv(&grid.u(1, 1), grid.ny(), MPI_DOUBLE, left, 10,
                 &grid.u(grid.nx() + 1, 1), grid.ny(), MPI_DOUBLE, right, 10,
                 cart_comm, &status);

    MPI_Sendrecv(&grid.u(grid.nx(), 1), grid.ny(), MPI_DOUBLE, right, 11,
                 &grid.u(0, 1), grid.ny(), MPI_DOUBLE, left, 11,
                 cart_comm, &status);

    // Y-direction: down <-> up
    MPI_Sendrecv(&grid.u(1, 1), 1, row_type, down, 20,
                 &grid.u(1, grid.ny() + 1), 1, row_type, up, 20,
                 cart_comm, &status);

    MPI_Sendrecv(&grid.u(1, grid.ny()), 1, row_type, up, 21,
                 &grid.u(1, 0), 1, row_type, down, 21,
                 cart_comm, &status);
}

// =====================================================================
// Solver kernels
// =====================================================================

double jacobi_step(LocalGrid& grid) {
    double local_delta = 0.0;
    for (int i = 1; i <= grid.nx(); ++i) {
        for (int j = 1; j <= grid.ny(); ++j) {
            const double updated =
                0.25 * (grid.u(i - 1, j) + grid.u(i + 1, j) +
                        grid.u(i, j - 1) + grid.u(i, j + 1));
            local_delta =
                std::max(local_delta, std::abs(updated - grid.u(i, j)));
            grid.unew(i, j) = updated;
        }
    }
    grid.swap();
    return local_delta;
}

// One red-black half-pass. Updates in-place on values_.
// `red`=true does (i+j)%2==0, `red`=false does (i+j)%2==1.
double red_black_pass(LocalGrid& grid, double omega, bool red) {
    double local_delta = 0.0;
    for (int i = 1; i <= grid.nx(); ++i) {
        // red: (i+j) even. i even -> j even(start=2), i odd -> j odd(start=1)
        // black: (i+j) odd. i even -> j odd(start=1), i odd -> j even(start=2)
        const bool i_even = (i % 2 == 0);
        const int j_start = (i_even == red) ? 2 : 1;
        for (int j = j_start; j <= grid.ny(); j += 2) {
            const double neighbor_sum =
                grid.u(i - 1, j) + grid.u(i + 1, j) +
                grid.u(i, j - 1) + grid.u(i, j + 1);
            const double updated =
                (1.0 - omega) * grid.u(i, j) + omega * 0.25 * neighbor_sum;
            local_delta =
                std::max(local_delta, std::abs(updated - grid.u(i, j)));
            grid.u(i, j) = updated;
        }
    }
    return local_delta;
}

double local_max_error(const LocalGrid& grid, const Block1D& bx,
                       const Block1D& by, int nx, int ny) {
    double err = 0.0;
    for (int i = 1; i <= grid.nx(); ++i) {
        const int gi = bx.start + i - 1;
        for (int j = 1; j <= grid.ny(); ++j) {
            const int gj = by.start + j - 1;
            err = std::max(err,
                           std::abs(grid.u(i, j) - exact_solution(gi, gj, nx, ny)));
        }
    }
    return err;
}

// =====================================================================
// Print problem specification header
// =====================================================================

void print_header(const Options& opt, int world_size, const int dims[2],
                  double omega_used) {
    std::cout << std::fixed << std::setprecision(8)
              << "# ==============================================\n"
              << "#  2D Laplace Equation MPI Solver\n"
              << "# ==============================================\n"
              << "# Domain       : [0,1] x [0,1]\n"
              << "# BC           : u(x,0)=0, u(0,y)=0, u(1,y)=0,\n"
              << "#                u(x,1)=sin(pi*x)\n"
              << "# IC           : u(x,y)=0 (zero initial guess)\n"
              << "# Grid         : nx=" << opt.nx << ", ny=" << opt.ny << "\n"
              << "# Method       : " << method_name(opt.method) << "\n";
    if (opt.method == Method::SOR) {
        std::cout << "# Omega        : " << omega_used
                  << (opt.omega == 0.0 ? " (auto-optimal)" : " (user)") << "\n";
    }
    std::cout << "# Max iters    : " << opt.max_iters << "\n"
              << "# Tolerance    : " << std::scientific << opt.tol << "\n"
              << "# Check every  : " << opt.check_every << "\n"
              << "# Processes    : " << world_size
              << " (px=" << dims[0] << ", py=" << dims[1] << ")\n";
    if (!opt.output_file.empty()) {
        std::cout << "# Output       : " << opt.output_file
                  << " (async=" << (opt.async_io ? "yes" : "no") << ")\n";
    }
    std::cout << "# ==============================================\n"
              << std::scientific << std::setprecision(6);
}

}  // namespace

// =====================================================================
// Main
// =====================================================================

int main(int argc, char** argv) {
    MPI_Init(&argc, &argv);

    int world_rank = 0;
    int world_size = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &world_rank);
    MPI_Comm_size(MPI_COMM_WORLD, &world_size);

    const Options opt = parse_options(argc, argv, world_rank);
    if (world_size > (opt.nx - 2) * (opt.ny - 2)) {
        usage_and_exit(world_rank,
                       "more MPI processes than interior grid points");
    }

    // Resolve omega before printing header
    double omega_used = opt.omega;
    if (omega_used == 0.0) {
        if (opt.method == Method::SOR)
            omega_used = compute_optimal_omega(opt.nx, opt.ny);
        else if (opt.method == Method::GaussSeidel)
            omega_used = 1.0;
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

    // Print problem specification
    if (rank == 0) {
        print_header(opt, world_size, dims, omega_used);
    }

    // Open output file if requested
    IOWriter io;
    if (!opt.output_file.empty()) {
        io.open_io(cart_comm, opt.output_file, opt.nx, opt.ny, bx, by);
    }

    Timers timers;
    MPI_Barrier(cart_comm);
    const double t0 = MPI_Wtime();

    // ---- Main iteration loop ----
    int iter = 0;
    int completed_iters = 0;
    double global_delta = std::numeric_limits<double>::infinity();

    for (iter = 1; iter <= opt.max_iters; ++iter) {
        double t_phase;

        // Physical boundaries + halo exchange
        t_phase = MPI_Wtime();
        apply_physical_boundaries(grid, bx, by, coords, dims, opt.nx, opt.ny);
        exchange_halos(grid, cart_comm, left, right, down, up, row_type);
        timers.halo += MPI_Wtime() - t_phase;

        // Solver kernel
        t_phase = MPI_Wtime();
        double local_delta = 0.0;

        if (opt.method == Method::Jacobi) {
            local_delta = jacobi_step(grid);
        } else {
            // Red-black: red pass, then halo exchange, then black pass
            local_delta = red_black_pass(grid, omega_used, /*red=*/true);
            exchange_halos(grid, cart_comm, left, right, down, up, row_type);
            double d2 = red_black_pass(grid, omega_used, /*red=*/false);
            local_delta = std::max(local_delta, d2);
        }
        timers.compute += MPI_Wtime() - t_phase;
        completed_iters = iter;

        // Convergence check + I/O checkpoint
        if (opt.tol > 0.0 &&
            (iter % opt.check_every == 0 || iter == opt.max_iters)) {
            t_phase = MPI_Wtime();
            MPI_Allreduce(&local_delta, &global_delta, 1, MPI_DOUBLE, MPI_MAX,
                          cart_comm);
            timers.converge += MPI_Wtime() - t_phase;

            // I/O checkpoint
            if (!opt.output_file.empty()) {
                t_phase = MPI_Wtime();
                io.write_checkpoint(grid, opt.async_io);
                timers.io += MPI_Wtime() - t_phase;
            }

            if (global_delta < opt.tol) {
                break;
            }
        } else if (opt.tol == 0.0 && iter == opt.max_iters) {
            t_phase = MPI_Wtime();
            MPI_Allreduce(&local_delta, &global_delta, 1, MPI_DOUBLE, MPI_MAX,
                          cart_comm);
            timers.converge += MPI_Wtime() - t_phase;
        }

        // For tol==0, still do I/O at check_every intervals
        if (opt.tol == 0.0 && iter % opt.check_every == 0 &&
            !opt.output_file.empty() && iter != opt.max_iters) {
            t_phase = MPI_Wtime();
            io.write_checkpoint(grid, opt.async_io);
            timers.io += MPI_Wtime() - t_phase;
        }
    }

    // Finalize: one more boundary + halo for error computation
    apply_physical_boundaries(grid, bx, by, coords, dims, opt.nx, opt.ny);
    exchange_halos(grid, cart_comm, left, right, down, up, row_type);

    // Final I/O sync: write last checkpoint + boundaries
    if (!opt.output_file.empty()) {
        double t_io = MPI_Wtime();
        io.sync_io();
        io.write_checkpoint(grid, /*async=*/false);  // final sync write
        if (rank == 0) {
            io.write_boundaries(opt.nx, opt.ny);
        }
        io.close_io();
        timers.io += MPI_Wtime() - t_io;
    }

    MPI_Barrier(cart_comm);
    timers.total = MPI_Wtime() - t0;

    double local_err =
        local_max_error(grid, bx, by, opt.nx, opt.ny);
    double global_err = 0.0;
    MPI_Allreduce(&local_err, &global_err, 1, MPI_DOUBLE, MPI_MAX, cart_comm);

    // Print results
    if (rank == 0) {
        // Compact one-line summary
        std::cout << std::fixed << std::setprecision(6)
                  << "processes=" << world_size << ",px=" << dims[0]
                  << ",py=" << dims[1] << ",nx=" << opt.nx << ",ny=" << opt.ny
                  << ",iterations=" << completed_iters
                  << ",time_sec=" << timers.total << std::scientific
                  << ",final_delta=" << global_delta
                  << ",max_error=" << global_err << "\n";

        // Detailed timing report
        print_timing_report(timers, world_size, opt, completed_iters,
                            global_delta, global_err, omega_used);
    }

    MPI_Type_free(&row_type);
    MPI_Comm_free(&cart_comm);
    MPI_Finalize();
    return 0;
}
