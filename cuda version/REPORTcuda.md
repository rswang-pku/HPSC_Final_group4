# 二维 Laplace 方程 CUDA 和 MPI+CUDA 并行求解与性能分析报告

## 1. 问题设置与报告范围

本实验求解单位正方形区域上的二维 Laplace 方程：

$
∂²u/∂x² + ∂²u/∂y² = 0,  (x,y) ∈ [0,1] × [0,1]
$

边界条件为：

$
u(x,0) = 0，
u(0,y) = 0，
u(1,y) = 0，
u(x,1) = sin(pi*x)
$

内部点初值设为 0。
方程解析解为：

$
u(x,y) = sin(pi*x) * sinh(pi*y) / sinh(pi)
$


## 2. 迭代算法原理

### 2.1 有限差分离散

将区域离散为 $nx × ny$ 的结构化网格，网格点编号为 $(i,j)$，程序中采用 row-major 一维数组存储：

$
p = j * nx + i
$

对内部点应用五点差分格式：

$
u(i,j) = 1/4 * [u(i-1,j) + u(i+1,j) + u(i,j-1) + u(i,j+1)]
$

该格式对应 Laplace 方程的二阶中心差分离散。边界点按照 Dirichlet 条件固定，其中顶部边界 $u(x,1)=sin(pi*x)$，其余三条边界为 0。

### 2.2 Jacobi 迭代

Jacobi 方法使用两个数组 $u$ 与 $unew$：每一步从旧数组读取四邻点并写入新数组，然后交换指针。其优点是每个内部点只依赖上一轮数据，天然适合 GPU 并行；缺点是收敛速度较慢，需要较多迭代次数。

程序的性能测试主要使用固定迭代步数方式：

--tol 0 --max-iters K --check-every K

这样可以避免不同方法因收敛步数不同而影响 kernel 吞吐比较。正确性测试则使用非零容差，并与解析解比较最大误差。

### 2.3 Shared-memory Jacobi

jacobi-shared 版本把每个 CUDA block 对应的局部 tile 载入 shared memory，并额外加载 halo 数据。这样同一个 block 内相邻线程访问的邻点可以从 shared memory 读取，减少 global memory 重复访存。该优化对 stencil 类 kernel 常见，但收益取决于网格规模、block 形状、寄存器压力、shared memory 使用量和 GPU cache 行为。

### 2.4 Red-Black Gauss-Seidel 与 SOR

Red-Black Gauss-Seidel 将网格按 (i+j)&1 分成红黑两色，每轮先更新红点，再更新黑点。SOR 在 Gauss-Seidel 更新基础上加入松弛因子：

$
u_{new} = (1 - omega) * u_{old} + omega * average(neighbors)
$

本实验中 rbgs 等价于 $omega=1.0$，sor 默认使用 $omega=1.85$。RBGS/SOR 每轮需要红、黑两次 kernel，因此固定迭代步吞吐通常低于 Jacobi；但 SOR 往往能减少达到同一误差所需的迭代次数。

## 3. 程序结构与实现阅读

### 3.1 文件结构

本目录中的核心文件如下。

| 文件 | 作用 |
|---|---|
| laplace_mpi.cpp | CPU MPI 版本，按二维 Cartesian 拓扑做区域分解与 halo 交换 |
| laplace_cuda.cu | 单 GPU CUDA 版本，包含 Jacobi、shared Jacobi、RBGS、SOR 和异步 IO |
| laplace_mpi_cuda.cu | MPI+CUDA 多 GPU 版本，每个 MPI rank 绑定一张 GPU |
| scripts/run_experiments.py | 单 GPU profiler、IO、工作负载分布等实验数据生成脚本 |
| scripts/run_multigpu_on_server.sh | 服务器端 1/2/4 GPU strong/weak scaling 运行脚本 |
| scripts/sync_multigpu_results.py | 将 multiGPU 真实结果同步到 results/ 和 figures/ |

### 3.2 单 GPU CUDA 数据结构

$laplace_cuda.cu$ 的主要数组如下。

| 数组 | 位置 | 用途 |
|---|---|---|
| d_u | GPU global memory | 当前迭代层 |
| d_next | GPU global memory | Jacobi 下一迭代层 |
| d_delta | GPU global memory | 每个 block 的最大更新量 |
| d_delta_black | GPU global memory | RBGS/SOR 黑色阶段最大更新量 |
| tile | shared memory | shared Jacobi 的 tile 与 halo |
| pinned host buffers | CPU pinned memory | 异步输出时的 D2H 快照缓冲 |

程序通过 cudaEventRecord 与 cudaEventElapsedTime 做 kernel 计时。每次收敛检查时，将 d_delta 拷回 host 并做最大值归约。

### 3.3 多 GPU MPI+CUDA 版本

laplace_mpi_cuda.cu 是本次多 GPU scaling 的核心。实现方式如下。

1. MPI 启动 $P$ 个 rank。
2. 每个 rank 通过本地 rank 环境变量选择 GPU：

OMPI_COMM_WORLD_LOCAL_RANK / MV2_COMM_WORLD_LOCAL_RANK / SLURM_LOCALID / MPI_LOCALRANKID

3. 全局网格按 y 方向切分，每个 rank 持有连续的 interior rows。
4. 每个 rank 在自己的 GPU 上分配 d_u、d_next、d_delta。
5. 每轮迭代前交换上下 halo row：

cudaMemcpy(DeviceToHost) -> MPI_Sendrecv -> cudaMemcpy(HostToDevice)

6. 每个 rank 在本地 GPU 上执行 Jacobi kernel。
7. 收敛检查时用 MPI_Allreduce 汇总全局最大更新量。
8. 最终由 rank 0 输出统一的 CSV 风格结果行。

当前实现未使用 CUDA-aware MPI，也未使用 GPUDirect RDMA；halo 交换通过 host buffer 中转。因此 strong scaling 的上限会受到 GPU 同步、D2H/H2D 拷贝、MPI 调用延迟和每 rank 局部网格规模变小的共同影响。

## 4. Profiler 与单 GPU 性能分析

### 4.1 Profiler 方法

本实验为了简洁， profiler 摘要使用程序内置 CUDA event 计时。运行命令为：

powershell
python scripts\run_experiments.py

输出文件：

- results/profiler_summary.csv
- figures/profiler_kernel_time.svg

### 4.2 固定 1000 步 kernel 时间

| 方法 | 网格 | 迭代 | 时间/s | M updates/s | 说明 |
|---|---:|---:|---:|---:|---|
| Jacobi | 1024x1024 | 1000 | 0.312777 | 3339.39 | global memory baseline |
| Jacobi shared | 1024x1024 | 1000 | 0.244477 | 4272.32 | shared tile 优化后最快 |
| Red-Black GS | 1024x1024 | 1000 | 0.590654 | 1768.35 | 每轮红黑两次 kernel |
| SOR | 1024x1024 | 1000 | 0.593216 | 1760.71 | 固定迭代吞吐低，但可减少收敛步数 |

![Profiler kernel time](figures/profiler_kernel_time.svg)

从固定迭代吞吐看，shared-memory Jacobi 的速度最好，比普通 Jacobi 快约 1.28 倍。RBGS 和 SOR 每轮包含两次颜色 kernel，固定步数下吞吐约为 Jacobi 的一半。若以达到指定误差为目标，SOR 的较快收敛可能抵消单步吞吐劣势。

## 5. 正确性检验

正确性检验基于两类依据。

第一，边界条件与解析解已知。程序提供 $max_error_against_exact$，在收敛测试中可将数值解与：

$
sin(pi*x) * sinh(pi*y) / sinh(pi)
$

进行最大误差比较。

第二，Jacobi、RBGS、SOR 三种方法在相同边界条件下应收敛到同一离散解。固定容差测试中，若 $max|u_{new}-u_{old}|$ 降至阈值以下，且最大解析误差随网格细化保持合理水平，则说明离散格式和边界处理正确。

多 GPU scaling 实验为性能测试，运行参数为 --no-verify，因此日志中的 max_error=nan 是预期结果，并不表示计算失败。性能测试中仍记录了 max_delta=4.83921668e-04，且 1/2/4 GPU strong scaling 与 weak scaling 的最终 max_delta 一致，说明各 rank 在固定 500 步 Jacobi 下完成了相同迭代阶段。若需要单独验证多 GPU 计算的正确性，可在服务器上运行：

bash
mpirun -np 4 --bind-to none ./laplace_mpi_cuda \
  --nx 512 --ny 512 --max-iters 40000 --tol 1e-8 \
  --check-every 200 --verify


## 6. 算例实际输出与计算云图

### 6.1 算例设置

为展示程序实际输出和数值解空间分布，补充运行一个单 GPU SOR 收敛算例。该算例使用 $256 \times 256$ 网格、SOR 方法、松弛因子 $\omega=1.85$，收敛阈值为 $10^{-8}$，并把最终场输出为二进制快照文件：

```powershell
.\laplace_cuda.exe --nx 256 --ny 256 --method sor --omega 1.85 --max-iters 40000 --tol 1e-8 --check-every 200 --output outputs\laplace_case_256_sor.bin --io-threads 1
```

终端实际输出如下：

```text
device="NVIDIA GeForce RTX 3050 Ti Laptop GPU",method=sor,nx=256,ny=256,block=16x16,omega=1.850000,iterations=6000,time_sec=0.353133,mupdates_per_sec=1096.177663,final_delta=7.489586e-09,max_error=1.803961e-06,io_snapshots=1,io_bytes=524288,total_wall_sec=0.364558,io_enqueue_sec=0.000049,io_wait_sec=0.001375,io_background_sec=0.001127
```

![单gpu算例](figures/单gpu算例.png)

该输出说明程序在 6000 步时达到收敛条件，最终最大更新量为 $7.489586 \times 10^{-9}$，小于设定阈值 $10^{-8}$；与解析解比较得到的最大误差为 $1.803961 \times 10^{-6}$。该算例既验证了边界处理和迭代收敛，也生成了可用于绘制云图的最终数值场。

### 6.2 输出文件头与快照信息

场输出文件为 `outputs/laplace_case_256_sor.bin`，文件头为 4096 字节文本 header，随后是 row-major 顺序的 `float64` 网格数据。该算例的文件头内容如下：

```text
LAPLACE_CUDA_FIELD_V1
nx=256
ny=256
snapshots=1
value_type=float64
layout=row-major
contains_ghost_cells=false
header_bytes=4096
snapshot_bytes=524288
snapshot_iterations=6000
```

其中 `contains_ghost_cells=false` 表明输出只包含真实全局网格点，不包含 ghost cells；`snapshot_iterations=6000` 表明该快照对应最终收敛步。

### 6.3 计算云图

根据最终快照生成的数值解云图保存为：

```text
figures/laplace_case_256_sor_cloud.png
```

![Laplace SOR 256x256 solution cloud map](figures/laplace_case_256_sor_cloud.png)

从云图可以看到，底边、左边和右边维持零边界，顶边呈 $sin(\pi x)$ 分布，最大值位于顶边中点附近。内部解从顶部向下平滑衰减，并保持关于 $x=0.5$ 的对称性，符合二维 Laplace 方程在该 Dirichlet 边界条件下的调和解特征。

## 7. Multi-GPU Strong Scaling

### 7.1 实验设置

实验平台：

| 项目 | 配置 |
|---|---|
| 主机 | user-4U-GPU-Server |
| GPU | 4 × NVIDIA A800 80GB PCIe |
| CUDA | 12.2 |
| MPI | Open MPI 2.1.1 |
| 编译参数 | nvcc -O3 -std=c++17 -arch=sm_80 |
| 网格 | 固定 4096 × 4096 |
| 迭代 | 固定 500 步 |
| 并行方式 | MPI ranks = 1, 2, 4；每 rank 绑定 1 GPU |

Strong scaling 固定全局问题规模，增加 GPU 数。加速比与效率定义为：

$
S_p = T_1 / T_p，
E_p = S_p / p
$

### 7.2 结果表

| GPU 数 | 全局网格 | local_ny 范围 | 时间/s | M updates/s | 加速比 | 并行效率 |
|---:|---|---|---:|---:|---:|---:|
| 1 | 4096x4096 | 4094-4094 | 0.14821819 | 56541.09 | 1.0000 | 1.0000 |
| 2 | 4096x4096 | 2047-2047 | 0.09580085 | 87477.49 | 1.5471 | 0.7736 |
| 4 | 4096x4096 | 1023-1024 | 0.08146129 | 102876.08 | 1.8195 | 0.4549 |

![Multi-GPU strong scaling](figures/strong_scaling.png)

### 7.3 分析

从 1 GPU 到 2 GPU，时间从 0.14821819 s 降至 0.09580085 s，加速比 1.547，并行效率 0.774。这说明问题规模足以让 2 张 A800 同时工作，但 halo 交换、同步和 MPI 启动开销已经开始显现。

从 2 GPU 到 4 GPU，时间进一步降至 0.08146129 s，但加速比只达到 1.819，4 GPU 并行效率为 0.455。造成效率下降的主要原因包括：

- 固定全局网格下，每张 GPU 的局部行数从 4094 降到约 1024，单卡可并行工作量减少；
- 每轮都需要交换上下 halo row，且当前实现通过 host staging 完成 D2H/H2D 拷贝；
- MPI 版本较旧，日志中出现 OpenFabrics openib 未找到可用网络接口的警告，最终回退到其他传输层；
- 每轮迭代包含边界 kernel、halo 交换、Jacobi kernel 和同步，局部网格变小时固定开销占比上升；
- 4 GPU 时 y 方向切分产生 1023/1024 行的轻微不均衡，但该因素很小，不是主要瓶颈。

因此，真实 strong scaling 结论是：该 MPI+CUDA Jacobi 实现在 4096x4096、500 步下可以随 GPU 数增加而加速，但 4 GPU 时已经明显受通信与同步开销限制，不能线性扩展。

## 8. Multi-GPU Weak Scaling

### 8.1 实验设置

Weak scaling 固定每张 GPU 负责的局部 interior 行数为 4094，随着 GPU 数增加扩大全局 $ny$。本实验固定 nx=4096，因此全局网格为：

| GPU 数 | 全局网格 | 每 GPU interior rows |
|---:|---|---:|
| 1 | 4096x4096 | 4094 |
| 2 | 4096x8190 | 4094 |
| 4 | 4096x16378 | 4094 |

理想 weak scaling 中，每张 GPU 的工作量不变，运行时间应基本保持不变，总吞吐应随 GPU 数线性增长。吞吐效率定义为：

$
E_{weak(p)} = throughput_p / (p * throughput_1)
$

### 8.2 结果表

| GPU 数 | 全局网格 | 时间/s | M updates/s | 相对时间效率 | 吞吐效率 |
|---:|---|---:|---:|---:|---:|
| 1 | 4096x4096 | 0.14830906 | 56506.45 | 1.0000 | 1.0000 |
| 2 | 4096x8190 | 0.16885700 | 99260.54 | 0.8783 | 0.8783 |
| 4 | 4096x16378 | 0.18892145 | 177437.09 | 0.7850 | 0.7850 |

![Multi-GPU weak scaling](figures/weak_scaling.png)

### 8.3 分析

Weak scaling 比 strong scaling 更能反映多 GPU 程序在每卡工作量保持不变时的扩展能力。结果显示：

- 1 GPU 时间为 0.14830906 s；
- 2 GPU 时间增加到 0.16885700 s，约增加 13.85%，吞吐效率 0.878；
- 4 GPU 时间增加到 0.18892145 s，约增加 27.38%，吞吐效率 0.785。

总吞吐从 56.51 G updates/s 增加到 177.44 G updates/s，约为 1 GPU 的 3.14 倍。由于理想 4 GPU 应达到约 226.03 G updates/s，因此实际效率为 0.785。

弱扩展效率下降主要来自每轮 halo 交换和全局同步。虽然每张 GPU 的局部计算量保持不变，但 rank 数增加后，MPI 通信参与者增多，MPI_Allreduce 和 halo exchange 的同步成本也随之增加。当前实现的 halo 交换需要显式 D2H/H2D 拷贝，进一步增加了每轮固定开销。


## 9. 工作负载分布分析

工作负载分布图使用 $nx=1031, ny=779, block=16x16$ 生成，用于展示 CUDA block 与不整除边界之间的关系。

| grid blocks | min points/block | max points/block | avg points/block |
|---:|---:|---:|---:|
| 65 x 49 = 3185 | 45 | 256 | 251.03 |

![Workload distribution](figures/workload_distribution.svg)

绝大多数 block 处理完整的 $16x16=256$ 个 interior points；右边界和上边界附近由于网格尺寸不能被 block 形状整除，会出现较少有效点。kernel 中通过：

if (i < nx-1 && j < ny-1)

屏蔽越界线程。该分布说明单 GPU 内部负载不均主要发生在边界 block，比例很小。多 GPU strong scaling 中 4 rank 的 local_ny_min=1023、local_ny_max=1024 也说明 MPI y 方向切分的负载不均衡很小。

## 10. 异步 IO 与计算重叠

单 GPU CUDA 程序支持：

powershell
--output FILE --output-every K --io-threads N


输出格式为 4096 字节文本 header 加 row-major float64 快照，不包含 ghost cells。异步 IO 设计如下：

1. compute stream 执行迭代 kernel；
2. 输出时记录 compute event；
3. IO stream 等待对应 event；
4. 使用 pinned host buffer 和 cudaMemcpyAsync 做 D2H；
5. CPU 后台线程将不同 row band 写入同一文件不同 offset。


| 场景 | 快照数 | 输出字节 | compute time/s | total wall/s |
|---|---:|---:|---:|---:|
| 无输出 | 0 | 0 | 0.246511 | - |
| 最终输出，4 IO 线程 | 1 | 8388608 | 0.246609 | 0.266888 |
| 每 250 步输出，4 IO 线程 | 4 | 33554432 | 0.283260 | 0.300121 |
| 每 250 步输出，1 IO 线程 | 4 | 33554432 | 0.263736 | 0.279723 |

![IO overlap](figures/io_overlap.svg)

最终只输出一次时，compute time 基本不变，额外 wall time 主要来自最后等待 IO 完成。周期输出 4 次时，IO 与计算存在重叠，但 D2H 拷贝和文件系统写入仍会争用资源。本次 Windows 本地测试中 1 个后台写线程反而快于 4 个写线程，说明同一文件多线程写入是否加速取决于操作系统文件缓存和磁盘状态。

## 11. 服务器运行脚本与复现实验

手动连接到服务器后，将 laplace_mpi_cuda.cu 和 scripts/run_multigpu_on_server.sh 放在同一目录，在该目录下运行：

bash
chmod +x run_multigpu_on_server.sh
CUDA_ARCH=sm_80 ./run_multigpu_on_server.sh

脚本默认参数：

RANKS="1 2 4"
STRONG_N=4096
WEAK_NX=4096
WEAK_LOCAL_Y=4094
ITERS=500
BLOCK_X=16
BLOCK_Y=16
CUDA_ARCH=sm_80

服务器多GPU并行计算算例结果输出：
![服务器结果截图](figures/multigpu.png)

生成文件：

| 文件 | 说明 |
|---|---|
| results/multigpu_strong_scaling.csv | 服务器端 strong scaling CSV |
| results/multigpu_weak_scaling.csv | 服务器端 weak scaling CSV |
| results/multigpu_raw_*.log | 编译、环境和运行完整日志 |

拿回本地后执行：

powershell
python scripts\sync_multigpu_results.py

即可同步并覆盖本地 results/strong_scaling.csv、results/weak_scaling.csv 和对应图表。

## 12. 环境与版本

### 12.1 单 GPU 本地实验环境

| 项目 | 版本 |
|---|---|
| GPU | NVIDIA GeForce RTX 3050 Ti Laptop GPU |
| GPU memory | 4096 MiB |
| NVIDIA driver | 610.47 |
| CUDA/nvcc | CUDA Toolkit 12.8, nvcc V12.8.93 |
| Host compiler | MSVC Build Tools |
| C++ 标准 | C++17 |

### 12.2 多 GPU 服务器环境

| 项目 | 版本 |
|---|---|
| 主机 | user-4U-GPU-Server |
| GPU | 4 × NVIDIA A800 80GB PCIe |
| GPU memory | 81920 MiB per GPU |
| CUDA/nvcc | CUDA 12.2 |
| MPI | Open MPI 2.1.1 |
| 编译架构 | sm_80 |
| 编译方式 | nvcc 编译 CUDA object，mpicxx 链接 MPI 与 CUDA runtime |

注意，服务器日志中 Open MPI 报告 OpenFabrics openib 没有可用网络接口，并回退到其他 transport。该警告不会导致运行失败，但可能使 MPI 通信性能低于启用高性能互连时的情况。这一点我们之前也提到过。

## 13. 总结

1. 本实验实现并分析了二维 Laplace 方程的 CPU MPI、单 GPU CUDA 和多 GPU MPI+CUDA 求解程序。
2. 单 GPU profiler 显示，固定 1000 步下 shared-memory Jacobi 吞吐最高，普通 Jacobi 次之，RBGS/SOR 因每轮两次颜色 kernel 固定步吞吐较低。
3. 异步 IO 已实现 global-grid 顺序、无 ghost cells 的二进制快照输出，计算与 IO 可以部分重叠，但多线程写同一文件不一定带来稳定加速。
4. strong scaling 结果显示，固定 $4096x4096$ 网格下 4 GPU 加速比为 1.8195，并行效率为 0.4549，说明通信、同步和 host staging halo exchange 已成为主要限制。
5. weak scaling 结果显示，每 GPU 固定 4094 个 interior rows 时，4 GPU 总吞吐达到 177.44 G updates/s，吞吐效率为 0.7850，整体扩展性好于 strong scaling。
6. 当前 MPI+CUDA 版本的主要优化方向是应该使用 CUDA-aware MPI 或 GPUDirect 减少 halo 交换中的 host staging，合并边界处理与计算步骤，减少每轮同步，并在更大网格上继续测试 strong scaling。


## 附录 A. Multi-GPU 数据文件说明

multiGPU 文件夹下保存服务器端真实结果：

| 文件 | 说明 |
|---|---|
| multiGPU/multigpu_strong_scaling.csv | 服务器真实 strong scaling 数据 |
| multiGPU/multigpu_weak_scaling.csv | 服务器真实 weak scaling 数据 |
| multiGPU/multigpu_raw_20260608_214134.log | 编译、环境、MPI 警告和运行输出完整日志 |
| multiGPU/README.md | multi-GPU 数据的简要说明 |

同步到主结果目录后的文件：

| 文件 | 当前内容 |
|---|---|
| results/strong_scaling.csv | 已覆盖为真实 multi-GPU strong scaling |
| results/weak_scaling.csv | 已覆盖为真实 multi-GPU weak scaling |
| results/multigpu_strong_scaling.csv | 与 strong scaling 相同的可追溯副本 |
| results/multigpu_weak_scaling.csv | 与 weak scaling 相同的可追溯副本 |
| results/multigpu_raw_20260608_214134.log | 从 multiGPU 复制的完整日志 |

图表文件：

| 文件 | 说明 |
|---|---|
| figures/strong_scaling.svg / figures/strong_scaling.png | 真实 strong scaling 图 |
| figures/weak_scaling.svg / figures/weak_scaling.png | 真实 weak scaling 图 |
| figures/efficiency_summary.svg / figures/efficiency_summary.png | strong/weak efficiency 汇总图 |
| figures/multigpu_strong_scaling.* | strong scaling 图的可追溯别名 |
| figures/multigpu_weak_scaling.* | weak scaling 图的可追溯别名 |

## 附录 B. 结果同步与复现实验命令

服务器端运行命令如下：
bash
cd /data03/Data/HpscFinal4/q2
chmod +x run_multigpu_on_server.sh
CUDA_ARCH=sm_80 ./run_multigpu_on_server.sh


服务器端默认实验参数：

RANKS="1 2 4"
STRONG_N=4096
WEAK_NX=4096
WEAK_LOCAL_Y=4094
ITERS=500
BLOCK_X=16
BLOCK_Y=16
CUDA_ARCH=sm_80



