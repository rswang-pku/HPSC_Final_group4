# 二维 Laplace 方程 CUDA / MPI+CUDA 实验说明

本项目求解单位正方形区域上的二维 Laplace 方程，并完成单 GPU CUDA、CPU MPI 对照、多 GPU MPI+CUDA strong scaling / weak scaling、异步 IO、云图输出和最终报告整理。

## 1. 目录结构

| 路径 | 说明 |
|---|---|
| `laplace_cuda.cu` | 单 GPU CUDA 主程序，支持 Jacobi、shared Jacobi、RBGS、SOR 和异步场输出 |
| `laplace_cuda.exe` | 已编译好的 Windows CUDA 可执行文件 |
| `laplace_cuda_nvrtc.py` | Python/NVRTC 版本，用于没有本地 exe 时的备选运行 |
| `laplace_mpi.cpp` | CPU MPI 对照版本 |
| `laplace_mpi_cuda.cu` | 多 GPU MPI+CUDA 版本，每个 MPI rank 绑定一张 GPU |
| `build_cuda.ps1` | Windows 下编译 `laplace_cuda.cu` |
| `benchmark_cuda.ps1` | 单 GPU 正确性、性能和 IO 快速测试 |
| `Makefile` | Linux/服务器端编译入口 |
| `scripts/run_experiments.py` | 生成单 GPU profiler、IO、工作负载分布等 CSV 和图 |
| `scripts/run_multigpu_on_server.sh` | 在 4 GPU 服务器上运行 1/2/4 GPU strong/weak scaling |
| `scripts/sync_multigpu_results.py` | 将 `multiGPU/` 中真实多 GPU 结果同步到 `results/` 和 `figures/` |
| `scripts/plot_field_cloud.py` | 将二进制场输出转换为计算云图 |
| `scripts/profile_cuda.ps1` | 尝试调用 Nsight；没有 Nsight 时回退到程序内置计时 |
| `results/` | 实验 CSV 数据 |
| `figures/` | 报告图表和云图 |
| `outputs/` | 运行时输出的二进制场文件 |
| `multiGPU/` | 4 GPU 服务器真实运行结果、日志和服务器信息 |

## 2. 环境要求

### Windows 单 GPU 环境

用于运行 `laplace_cuda.exe`、生成单 GPU 图表和云图。

- NVIDIA GPU 和 CUDA runtime
- PowerShell
- Python 3
- Pillow：`scripts/plot_field_cloud.py` 和部分图表脚本需要

已有可执行文件时可直接运行，不一定需要重新编译。

### Linux 多 GPU 服务器环境

用于运行 `laplace_mpi_cuda.cu`。

- CUDA Toolkit，A800 使用 `sm_80`
- Open MPI 或其他 MPI 实现
- `nvcc`
- `mpicxx`
- `mpirun`
- 4 张 NVIDIA A800 80GB PCIe GPU

## 3. 单 GPU 快速运行

在本地 Windows PowerShell 中运行：

```powershell
.\laplace_cuda.exe --nx 128 --ny 128 --method jacobi --max-iters 40000 --tol 1e-8 --check-every 200
.\laplace_cuda.exe --nx 128 --ny 128 --method rbgs --max-iters 40000 --tol 1e-8 --check-every 200
.\laplace_cuda.exe --nx 128 --ny 128 --method sor --omega 1.85 --max-iters 40000 --tol 1e-8 --check-every 200
```

可选方法：

| 参数 | 说明 |
|---|---|
| `--method jacobi` | 普通 Jacobi |
| `--method jacobi-shared` | shared memory Jacobi |
| `--method rbgs` | Red-Black Gauss-Seidel |
| `--method sor --omega 1.85` | SOR，默认松弛因子 1.85 |

常用控制参数：

| 参数 | 说明 |
|---|---|
| `--nx N --ny N` | 网格规模 |
| `--max-iters K` | 最大迭代步数 |
| `--tol EPS` | 收敛阈值；性能测试可设为 `0` 固定迭代 |
| `--check-every K` | 每隔多少步检查一次最大更新量 |
| `--block-x N --block-y N` | CUDA block 形状 |
| `--no-verify` | 不回拷全场做解析误差检查，适合性能测试 |

## 4. 重新编译单 GPU 程序

Windows 下运行：

```powershell
powershell -ExecutionPolicy Bypass -File .\build_cuda.ps1
```

Linux / Makefile 环境下：

```bash
make
```

## 5. 生成单 GPU 实验数据和图表

运行：

```powershell
python scripts\run_experiments.py
```

会生成或更新：

| 文件 | 说明 |
|---|---|
| `results/profiler_summary.csv` | 单 GPU 方法性能摘要 |
| `results/io_overlap.csv` | 异步 IO 结果 |
| `results/workload_distribution.csv` | CUDA block 工作负载分布统计 |
| `figures/profiler_kernel_time.svg` | profiler 摘要图 |
| `figures/io_overlap.svg` | IO 时间对比图 |
| `figures/workload_distribution.svg` | 工作负载分布图 |

注意：`results/strong_scaling.csv` 和 `results/weak_scaling.csv` 当前已经覆盖为真实多 GPU 数据，不再使用单 GPU 近似 scaling 结果。

## 6. 场输出与计算云图

单 GPU 程序支持输出二进制场文件：

```powershell
.\laplace_cuda.exe --nx 256 --ny 256 --method sor --omega 1.85 --max-iters 40000 --tol 1e-8 --check-every 200 --output outputs\laplace_case_256_sor.bin --io-threads 1
```

本项目报告中的实际算例输出为：

```text
device="NVIDIA GeForce RTX 3050 Ti Laptop GPU",method=sor,nx=256,ny=256,block=16x16,omega=1.850000,iterations=6000,time_sec=0.353133,mupdates_per_sec=1096.177663,final_delta=7.489586e-09,max_error=1.803961e-06,io_snapshots=1,io_bytes=524288,total_wall_sec=0.364558,io_enqueue_sec=0.000049,io_wait_sec=0.001375,io_background_sec=0.001127
```

输出文件格式：

- 前 4096 字节为文本 header
- 后续为 row-major 顺序的 `float64` 网格快照
- 不包含 ghost cells
- `contains_ghost_cells=false`

查看文件头：

```powershell
python -c "from pathlib import Path; p=Path('outputs/laplace_case_256_sor.bin'); print(p.read_bytes()[:4096].split(b'\0',1)[0].decode('utf-8'))"
```

生成云图：

```powershell
python scripts\plot_field_cloud.py outputs\laplace_case_256_sor.bin --output figures\laplace_case_256_sor_cloud.png --title "Laplace SOR solution cloud map (256x256)"
```

报告中的云图文件：

- `figures/laplace_case_256_sor_cloud.png`

## 7. 多 GPU strong / weak scaling

### 7.1 服务器端手动运行

将以下两个文件放到服务器同一目录：

- `laplace_mpi_cuda.cu`
- `scripts/run_multigpu_on_server.sh`

在服务器上运行：

```bash
chmod +x run_multigpu_on_server.sh
CUDA_ARCH=sm_80 ./run_multigpu_on_server.sh
```

默认参数：

```text
RANKS="1 2 4"
STRONG_N=4096
WEAK_NX=4096
WEAK_LOCAL_Y=4094
ITERS=500
BLOCK_X=16
BLOCK_Y=16
CUDA_ARCH=sm_80
```

服务器端脚本会生成：

| 文件 | 说明 |
|---|---|
| `results/multigpu_strong_scaling.csv` | strong scaling CSV |
| `results/multigpu_weak_scaling.csv` | weak scaling CSV |
| `results/multigpu_raw_*.log` | 编译和运行完整日志 |

### 7.2 已获取的真实多 GPU 结果

真实结果已经保存在 `multiGPU/`：

| 文件 | 说明 |
|---|---|
| `multiGPU/multigpu_strong_scaling.csv` | 1/2/4 GPU strong scaling |
| `multiGPU/multigpu_weak_scaling.csv` | 1/2/4 GPU weak scaling |
| `multiGPU/multigpu_raw_20260608_214134.log` | 完整服务器日志 |
| `multiGPU/README.md` | 多 GPU 数据说明 |

实验平台：

| 项目 | 配置 |
|---|---|
| GPU | 4 × NVIDIA A800 80GB PCIe |
| CUDA | 12.2 |
| MPI | Open MPI 2.1.1 |
| 编译架构 | `sm_80` |
| 迭代步数 | 500 |

核心结果：

| 测试 | 4 GPU 结果 |
|---|---:|
| Strong scaling 加速比 | 1.8195 |
| Strong scaling 并行效率 | 0.4549 |
| Weak scaling 总吞吐 | 177437.09 M updates/s |
| Weak scaling 吞吐效率 | 0.7850 |

### 7.3 同步服务器结果到主结果目录

如果重新从服务器取回 CSV 和 log，放入 `multiGPU/` 后运行：

```powershell
python scripts\sync_multigpu_results.py
```

该脚本会更新：

| 文件 | 说明 |
|---|---|
| `results/strong_scaling.csv` | 真实 strong scaling |
| `results/weak_scaling.csv` | 真实 weak scaling |
| `results/multigpu_strong_scaling.csv` | 可追溯副本 |
| `results/multigpu_weak_scaling.csv` | 可追溯副本 |
| `figures/strong_scaling.png/.svg` | strong scaling 图 |
| `figures/weak_scaling.png/.svg` | weak scaling 图 |
| `figures/multigpu_strong_scaling.*` | strong scaling 图副本 |
| `figures/multigpu_weak_scaling.*` | weak scaling 图副本 |

## 8. Profiler

可以运行：

```powershell
powershell -ExecutionPolicy Bypass -File scripts\profile_cuda.ps1
```

脚本会优先尝试调用 Nsight Systems / Nsight Compute；如果本机没有 Nsight，则回退到程序内置 CUDA event 计时。

## 9. 清理运行输出

清理运行时输出文件：

```powershell
powershell -ExecutionPolicy Bypass -File scripts\clean_outputs.ps1
```

该脚本主要清理 `outputs/` 下的运行时大文件，不会删除源码、报告、CSV 和图表。

## 10. 最终报告与图表

最终报告：

- `REPORTcuda.md`
- `REPORTcuda.pdf`

报告引用的主要图表：

| 文件 | 说明 |
|---|---|
| `figures/profiler_kernel_time.svg` | 单 GPU 方法性能 |
| `figures/strong_scaling.png` | 真实多 GPU strong scaling |
| `figures/weak_scaling.png` | 真实多 GPU weak scaling |
| `figures/efficiency_summary.png` | strong/weak efficiency 汇总 |
| `figures/workload_distribution.svg` | CUDA block 工作负载分布 |
| `figures/io_overlap.svg` | 异步 IO 时间对比 |
| `figures/laplace_case_256_sor_cloud.png` | 256x256 SOR 算例计算云图 |
| `figures/multigpu.png` | 多 GPU 服务器运行输出截图 |

## 11. 推荐复现顺序

如果从头复现实验，建议按以下顺序：

1. 本地运行 `laplace_cuda.exe`，确认 CUDA 程序可用。
2. 运行 `python scripts\run_experiments.py`，生成单 GPU profiler、IO 和工作负载图。
3. 运行 SOR 算例，生成 `outputs/laplace_case_256_sor.bin`。
4. 运行 `python scripts\plot_field_cloud.py ...`，生成云图。
5. 在 4 GPU 服务器运行 `scripts/run_multigpu_on_server.sh`。
6. 将服务器 CSV/log 拷回 `multiGPU/`。
7. 运行 `python scripts\sync_multigpu_results.py`，同步真实 strong/weak scaling。
8. 查看 `REPORTcuda.md` 或 `REPORTcuda.pdf`。

## 12. 常见问题

### A800 上出现 `no kernel image is available for execution on the device`

说明 CUDA 架构编译错了。A800 应使用：

```bash
CUDA_ARCH=sm_80 ./run_multigpu_on_server.sh
```

### `nvcc fatal: Unknown option '-pthread'`

旧版本脚本可能把 MPI 的 `-pthread` 直接传给了 `nvcc`。当前 `run_multigpu_on_server.sh` 已将其转换为：

```text
-Xcompiler -pthread
```

请使用当前版本脚本。

### Open MPI 输出 OpenFabrics / openib 警告

日志中可能出现 OpenFabrics `openib` 没有可用网络接口的警告。该警告不影响程序完成，但可能使 MPI 通信性能低于启用高性能互连时的情况。

### README 或报告在 PowerShell 中显示乱码

文件本身使用 UTF-8 编码。若 PowerShell 显示乱码，可以切换 UTF-8：

```powershell
chcp 65001
```
