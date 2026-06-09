import argparse
import ctypes
import glob
import math
import os
import sys
import time


KERNEL_SOURCE = r'''
extern "C" {

__device__ __forceinline__ int clamp_int(int value, int lo, int hi) {
    return max(lo, min(value, hi));
}

__global__ void set_boundaries(double* u, int nx, int ny) {
    const double pi = 3.141592653589793238462643383279502884;
    const int id = blockIdx.x * blockDim.x + threadIdx.x;
    if (id < nx) {
        const double x = (double)id / (double)(nx - 1);
        u[id] = 0.0;
        u[(ny - 1) * nx + id] = sin(pi * x);
    }
    if (id < ny) {
        u[id * nx] = 0.0;
        u[id * nx + nx - 1] = 0.0;
    }
}

__global__ void jacobi_global(const double* u, double* unew, double* block_delta,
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

__global__ void jacobi_shared(const double* u, double* unew, double* block_delta,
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
        tile[sy * spitch] = u[cj * nx + clamp_int(i - 1, 0, nx - 1)];
    }
    if (tx == bdx - 1) {
        tile[sy * spitch + sx + 1] = u[cj * nx + clamp_int(i + 1, 0, nx - 1)];
    }
    if (ty == 0) {
        tile[sx] = u[clamp_int(j - 1, 0, ny - 1) * nx + ci];
    }
    if (ty == bdy - 1) {
        tile[(sy + 1) * spitch + sx] = u[clamp_int(j + 1, 0, ny - 1) * nx + ci];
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

__global__ void red_black(double* u, double* block_delta, int nx, int ny,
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

}
'''


def load_nvrtc():
    candidates = glob.glob(r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v*\bin\nvrtc64_*.dll")
    for name in candidates + ["nvrtc64_112_0.dll", "nvrtc64_120_0.dll"]:
        try:
            return ctypes.WinDLL(name)
        except OSError:
            pass
    raise RuntimeError("nvrtc64_*.dll not found")


nvrtc = load_nvrtc()
cuda = ctypes.WinDLL("nvcuda.dll")


def check_nvrtc(code, where):
    if code != 0:
        raise RuntimeError(f"{where} failed with nvrtc code {code}")


def check_cuda(code, where):
    if code != 0:
        raise RuntimeError(f"{where} failed with CUDA driver code {code}")


nvrtc.nvrtcCreateProgram.argtypes = [
    ctypes.POINTER(ctypes.c_void_p), ctypes.c_char_p, ctypes.c_char_p,
    ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p
]
nvrtc.nvrtcCompileProgram.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.POINTER(ctypes.c_char_p)]
nvrtc.nvrtcGetProgramLogSize.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_size_t)]
nvrtc.nvrtcGetProgramLog.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
nvrtc.nvrtcGetPTXSize.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_size_t)]
nvrtc.nvrtcGetPTX.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
nvrtc.nvrtcDestroyProgram.argtypes = [ctypes.POINTER(ctypes.c_void_p)]

cuda.cuInit.argtypes = [ctypes.c_uint]
cuda.cuDeviceGet.argtypes = [ctypes.POINTER(ctypes.c_int), ctypes.c_int]
cuda.cuDeviceGetName.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.c_int]
cuda.cuCtxCreate_v2.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_uint, ctypes.c_int]
cuda.cuCtxDestroy_v2.argtypes = [ctypes.c_void_p]
cuda.cuMemAlloc_v2.argtypes = [ctypes.POINTER(ctypes.c_uint64), ctypes.c_size_t]
cuda.cuMemFree_v2.argtypes = [ctypes.c_uint64]
cuda.cuMemsetD8_v2.argtypes = [ctypes.c_uint64, ctypes.c_ubyte, ctypes.c_size_t]
cuda.cuMemcpyDtoH_v2.argtypes = [ctypes.c_void_p, ctypes.c_uint64, ctypes.c_size_t]
cuda.cuModuleLoadDataEx.argtypes = [
    ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p, ctypes.c_uint,
    ctypes.c_void_p, ctypes.c_void_p
]
cuda.cuModuleUnload.argtypes = [ctypes.c_void_p]
cuda.cuModuleGetFunction.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p, ctypes.c_char_p]
cuda.cuLaunchKernel.argtypes = [
    ctypes.c_void_p, ctypes.c_uint, ctypes.c_uint, ctypes.c_uint,
    ctypes.c_uint, ctypes.c_uint, ctypes.c_uint, ctypes.c_uint,
    ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p
]
cuda.cuCtxSynchronize.argtypes = []
cuda.cuEventCreate.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_uint]
cuda.cuEventRecord.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
cuda.cuEventSynchronize.argtypes = [ctypes.c_void_p]
cuda.cuEventElapsedTime.argtypes = [ctypes.POINTER(ctypes.c_float), ctypes.c_void_p, ctypes.c_void_p]
cuda.cuEventDestroy_v2.argtypes = [ctypes.c_void_p]


def compile_ptx(arch):
    program = ctypes.c_void_p()
    check_nvrtc(nvrtc.nvrtcCreateProgram(
        ctypes.byref(program), KERNEL_SOURCE.encode(), b"laplace.cu", 0, None, None
    ), "nvrtcCreateProgram")
    options = (ctypes.c_char_p * 2)(f"--gpu-architecture=compute_{arch}".encode(), b"--std=c++11")
    result = nvrtc.nvrtcCompileProgram(program, 2, options)
    log_size = ctypes.c_size_t()
    check_nvrtc(nvrtc.nvrtcGetProgramLogSize(program, ctypes.byref(log_size)), "nvrtcGetProgramLogSize")
    if log_size.value > 1:
        log = ctypes.create_string_buffer(log_size.value)
        check_nvrtc(nvrtc.nvrtcGetProgramLog(program, log), "nvrtcGetProgramLog")
        sys.stderr.write(log.value.decode(errors="replace"))
    if result != 0:
        raise RuntimeError(f"nvrtcCompileProgram failed with code {result}")
    ptx_size = ctypes.c_size_t()
    check_nvrtc(nvrtc.nvrtcGetPTXSize(program, ctypes.byref(ptx_size)), "nvrtcGetPTXSize")
    ptx = ctypes.create_string_buffer(ptx_size.value)
    check_nvrtc(nvrtc.nvrtcGetPTX(program, ptx), "nvrtcGetPTX")
    check_nvrtc(nvrtc.nvrtcDestroyProgram(ctypes.byref(program)), "nvrtcDestroyProgram")
    return ptx


def arg_value(value):
    if isinstance(value, int):
        return ctypes.c_int(value)
    if isinstance(value, float):
        return ctypes.c_double(value)
    if isinstance(value, ctypes.c_uint64):
        return ctypes.c_uint64(value.value)
    raise TypeError(type(value))


def launch(func, grid, block, shared_bytes, args):
    values = [arg_value(v) for v in args]
    ptrs = (ctypes.c_void_p * len(values))(
        *[ctypes.cast(ctypes.byref(v), ctypes.c_void_p) for v in values]
    )
    check_cuda(cuda.cuLaunchKernel(
        func, grid[0], grid[1], grid[2], block[0], block[1], block[2],
        shared_bytes, None, ptrs, None
    ), "cuLaunchKernel")


def max_delta(device_ptr, block_count):
    host = (ctypes.c_double * block_count)()
    check_cuda(cuda.cuMemcpyDtoH_v2(host, device_ptr, block_count * ctypes.sizeof(ctypes.c_double)),
               "cuMemcpyDtoH delta")
    return max(host)


def exact_solution(i, j, nx, ny):
    x = i / (nx - 1)
    y = j / (ny - 1)
    return math.sin(math.pi * x) * math.sinh(math.pi * y) / math.sinh(math.pi)


def max_error(device_ptr, nx, ny):
    total = nx * ny
    host = (ctypes.c_double * total)()
    check_cuda(cuda.cuMemcpyDtoH_v2(host, device_ptr, total * ctypes.sizeof(ctypes.c_double)),
               "cuMemcpyDtoH solution")
    err = 0.0
    for j in range(ny):
        row = j * nx
        for i in range(nx):
            err = max(err, abs(host[row + i] - exact_solution(i, j, nx, ny)))
    return err


def run(args):
    if args.block_x * args.block_y > 1024 or (args.block_x * args.block_y) & (args.block_x * args.block_y - 1):
        raise ValueError("block thread count must be a power of two and at most 1024")
    if args.method == "rbgs":
        args.omega = 1.0

    check_cuda(cuda.cuInit(0), "cuInit")
    device = ctypes.c_int()
    check_cuda(cuda.cuDeviceGet(ctypes.byref(device), 0), "cuDeviceGet")
    name_buf = ctypes.create_string_buffer(128)
    check_cuda(cuda.cuDeviceGetName(name_buf, 128, device.value), "cuDeviceGetName")
    ctx = ctypes.c_void_p()
    check_cuda(cuda.cuCtxCreate_v2(ctypes.byref(ctx), 0, device.value), "cuCtxCreate")

    module = ctypes.c_void_p()
    ptx = compile_ptx(args.arch)
    check_cuda(cuda.cuModuleLoadDataEx(ctypes.byref(module), ptx, 0, None, None), "cuModuleLoadDataEx")

    funcs = {}
    for name in ["set_boundaries", "jacobi_global", "jacobi_shared", "red_black"]:
        fn = ctypes.c_void_p()
        check_cuda(cuda.cuModuleGetFunction(ctypes.byref(fn), module, name.encode()),
                   f"cuModuleGetFunction {name}")
        funcs[name] = fn

    total = args.nx * args.ny
    bytes_total = total * ctypes.sizeof(ctypes.c_double)
    d_u = ctypes.c_uint64()
    d_next = ctypes.c_uint64()
    d_delta = ctypes.c_uint64()
    d_delta_black = ctypes.c_uint64()
    check_cuda(cuda.cuMemAlloc_v2(ctypes.byref(d_u), bytes_total), "cuMemAlloc d_u")
    check_cuda(cuda.cuMemAlloc_v2(ctypes.byref(d_next), bytes_total), "cuMemAlloc d_next")
    check_cuda(cuda.cuMemsetD8_v2(d_u, 0, bytes_total), "cuMemset d_u")
    check_cuda(cuda.cuMemsetD8_v2(d_next, 0, bytes_total), "cuMemset d_next")

    grid_x = (args.nx - 2 + args.block_x - 1) // args.block_x
    grid_y = (args.ny - 2 + args.block_y - 1) // args.block_y
    block_count = grid_x * grid_y
    delta_bytes = block_count * ctypes.sizeof(ctypes.c_double)
    check_cuda(cuda.cuMemAlloc_v2(ctypes.byref(d_delta), delta_bytes), "cuMemAlloc d_delta")
    if args.method in ("rbgs", "sor"):
        check_cuda(cuda.cuMemAlloc_v2(ctypes.byref(d_delta_black), delta_bytes),
                   "cuMemAlloc d_delta_black")

    edge_grid = ((max(args.nx, args.ny) + 255) // 256, 1, 1)
    launch(funcs["set_boundaries"], edge_grid, (256, 1, 1), 0, [d_u, args.nx, args.ny])
    launch(funcs["set_boundaries"], edge_grid, (256, 1, 1), 0, [d_next, args.nx, args.ny])
    check_cuda(cuda.cuCtxSynchronize(), "cuCtxSynchronize setup")

    start = ctypes.c_void_p()
    stop = ctypes.c_void_p()
    check_cuda(cuda.cuEventCreate(ctypes.byref(start), 0), "cuEventCreate start")
    check_cuda(cuda.cuEventCreate(ctypes.byref(stop), 0), "cuEventCreate stop")
    check_cuda(cuda.cuEventRecord(start, None), "cuEventRecord start")

    reduce_bytes = args.block_x * args.block_y * ctypes.sizeof(ctypes.c_double)
    shared_jacobi_bytes = ((args.block_x + 2) * (args.block_y + 2) + args.block_x * args.block_y) * ctypes.sizeof(ctypes.c_double)
    final_delta = float("inf")
    completed = 0
    for iteration in range(1, args.max_iters + 1):
        if args.method == "jacobi":
            launch(funcs["jacobi_global"], (grid_x, grid_y, 1), (args.block_x, args.block_y, 1),
                   reduce_bytes, [d_u, d_next, d_delta, args.nx, args.ny])
            d_u, d_next = d_next, d_u
        elif args.method == "jacobi-shared":
            launch(funcs["jacobi_shared"], (grid_x, grid_y, 1), (args.block_x, args.block_y, 1),
                   shared_jacobi_bytes, [d_u, d_next, d_delta, args.nx, args.ny])
            d_u, d_next = d_next, d_u
        else:
            launch(funcs["red_black"], (grid_x, grid_y, 1), (args.block_x, args.block_y, 1),
                   reduce_bytes, [d_u, d_delta, args.nx, args.ny, 0, args.omega])
            launch(funcs["red_black"], (grid_x, grid_y, 1), (args.block_x, args.block_y, 1),
                   reduce_bytes, [d_u, d_delta_black, args.nx, args.ny, 1, args.omega])
        completed = iteration

        if iteration % args.check_every == 0 or iteration == args.max_iters:
            final_delta = max_delta(d_delta, block_count)
            if args.method in ("rbgs", "sor"):
                final_delta = max(final_delta, max_delta(d_delta_black, block_count))
            if args.tol > 0 and final_delta < args.tol:
                break

    check_cuda(cuda.cuEventRecord(stop, None), "cuEventRecord stop")
    check_cuda(cuda.cuEventSynchronize(stop), "cuEventSynchronize stop")
    ms = ctypes.c_float()
    check_cuda(cuda.cuEventElapsedTime(ctypes.byref(ms), start, stop), "cuEventElapsedTime")

    err = float("nan") if args.no_verify else max_error(d_u, args.nx, args.ny)
    seconds = ms.value / 1000.0
    mupdates = completed * (args.nx - 2) * (args.ny - 2) / seconds / 1.0e6
    print(
        f'device="{name_buf.value.decode(errors="replace")}",'
        f'method={args.method},nx={args.nx},ny={args.ny},block={args.block_x}x{args.block_y},'
        f'omega={args.omega:.6f},iterations={completed},time_sec={seconds:.6f},'
        f'mupdates_per_sec={mupdates:.6f},final_delta={final_delta:.6e},max_error={err:.6e}'
    )

    for ptr in [d_delta_black, d_delta, d_next, d_u]:
        if ptr.value:
            cuda.cuMemFree_v2(ptr)
    cuda.cuEventDestroy_v2(start)
    cuda.cuEventDestroy_v2(stop)
    cuda.cuModuleUnload(module)
    cuda.cuCtxDestroy_v2(ctx)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--nx", type=int, default=1024)
    parser.add_argument("--ny", type=int, default=1024)
    parser.add_argument("--method", choices=["jacobi", "jacobi-shared", "rbgs", "sor"],
                        default="jacobi-shared")
    parser.add_argument("--omega", type=float, default=1.85)
    parser.add_argument("--max-iters", type=int, default=5000)
    parser.add_argument("--tol", type=float, default=1.0e-8)
    parser.add_argument("--check-every", type=int, default=100)
    parser.add_argument("--block-x", type=int, default=16)
    parser.add_argument("--block-y", type=int, default=16)
    parser.add_argument("--arch", default="86")
    parser.add_argument("--no-verify", action="store_true")
    args = parser.parse_args()
    run(args)


if __name__ == "__main__":
    main()
