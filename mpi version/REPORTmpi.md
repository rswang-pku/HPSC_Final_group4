# 二维 Laplace 方程 MPI 并行求解器设计与性能分析报告

---

## 1. 问题描述

### 1.1 控制方程

求解二维 Laplace 方程：

$$\frac{\partial^2 u}{\partial x^2} + \frac{\partial^2 u}{\partial y^2} = 0, \quad (x,y) \in [0,1] \times [0,1]$$

### 1.2 边界条件（Dirichlet）

- 底边 $y=0$：$u(x, 0) = 0$
- 左边 $x=0$：$u(0, y) = 0$
- 右边 $x=1$：$u(1, y) = 0$
- 顶边 $y=1$：$u(x, 1) = \sin(\pi x)$

### 1.3 初始条件

全场初始猜测：$u(x,y) = 0$。

### 1.4 收敛准则

采用相邻两次迭代中全场所有点的最大绝对变化量（delta）作为收敛判据：

$$\max_{i,j} \left| u_{i,j}^{k+1} - u_{i,j}^k \right| < \text{tol}$$

默认容差 $\text{tol} = 10^{-8}$，每 `--check-every` 步通过 `MPI_Allreduce(MPI_MAX)` 收集全局最大值进行判断。

### 1.5 最大迭代步数

由 `--max-iters` 指定（默认 1000）。当达到最大迭代步数仍未满足收敛判据时，程序仍会输出当前解及误差。

### 1.6 精确解析解

我们构建的Laplace方程有精确解析解：

$$u_{exact}(x,y) = \frac{\sin(\pi x) \sinh(\pi y)}{\sinh(\pi)}$$

最终输出中 `max_error` = $\max_{i,j} |u_{i,j} - u_{exact}(x_i, y_j)|$，用于验证结果正确性。

---

## 2. 程序流程图

### 2.1 总流程图

```
                          ┌─────────────────────────┐
                          │     MPI_Init            │
                          └───────────┬─────────────┘
                                      │
                          ┌───────────▼─────────────┐
                          │  解析命令行参数          │
                          │  (parse_options)        │
                          └───────────┬─────────────┘
                                      │
                          ┌───────────▼─────────────┐
                          │  创建 2D 笛卡尔进程网格   │
                          │  MPI_Dims_create        │
                          │  MPI_Cart_create        │
                          │  MPI_Cart_shift × 2     │
                          └───────────┬─────────────┘
                                      │
                          ┌───────────▼─────────────┐
                          │  划分局部网格            │
                          │  split_interior (2次)   │
                          │  分配 LocalGrid         │
                          │  创建 row_type 派生类型  │
                          └───────────┬─────────────┘
                                      │
                          ┌───────────▼─────────────┐
                          │  rank 0: 打印问题描述头  │
                          │  打开 MPI-IO 输出文件    │
                          │  (MPI_File_open)        │
                          └───────────┬─────────────┘
                                      │
                          ┌───────────▼─────────────┐
                          │  MPI_Barrier + Wtime    │
                          │  记录起始时间 t0         │
                          └───────────┬─────────────┘
                                      │
              ╔═══════════════════════╧═══════════════════════╗
              ║                                               ║
              ║          ┌─────────────────────┐              ║
              ║          │  for iter=1..max    │              ║
              ║          └─────────┬───────────┘              ║
              ║                    │                          ║
              ║      ┌─────────────▼─────────────┐            ║
              ║      │ apply_physical_boundaries │            ║
              ║      │ (填充 Dirichlet 边界)      │           ║
              ║      └─────────────┬─────────────┘            ║
              ║                    │                          ║
              ║      ┌─────────────▼─────────────┐            ║
              ║      │ exchange_halos (1次)      │            ║
              ║      │ MPI_Sendrecv × 4          │            ║
              ║      └─────────────┬─────────────┘            ║
              ║                    │                          ║
              ║      ┌─────────────▼──────────────────────┐   ║
              ║      │     方法分发                       │  ║
              ║      │                                    │  ║
              ║      │  Jacobi ──► jacobi_step()          │  ║
              ║      │             1次计算 + swap 缓冲区   │ ║
              ║      │                                    │  ║
              ║      │  GS/SOR ──► red_black_pass(red)     │  ║
              ║      │             exchange_halos (第2次)   │ ║
              ║      │             red_black_pass(black)   │  ║
              ║      └─────────────┬──────────────────────┘   ║
              ║                    │                          ║
              ║      ┌─────────────▼──────────────────────┐   ║
              ║      │ if iter % check_every == 0         │   ║
              ║      │   MPI_Allreduce(local_delta, MAX)  │   ║
              ║      │   IOWriter.write_checkpoint()      │   ║
              ║      │   if global_delta < tol → break    │   ║
              ║      └─────────────┬──────────────────────┘   ║
              ║                    │                          ║
              ╚════════════════════╧══════════════════════════╝
                                      │
                          ┌───────────▼─────────────┐
                          │  最终边界 + halo         │
                          │  IOWriter.sync_io()     │
                          │  写最终检查点 + 边界      │
                          │  关闭 MPI 文件           │
                          └───────────┬─────────────┘
                                      │
                          ┌───────────▼─────────────┐
                          │  MPI_Allreduce(err, MAX) │
                          │  rank 0: 打印结果/计时    │
                          └───────────┬─────────────┘
                                      │
                          ┌───────────▼─────────────┐
                          │  MPI_Type_free           │
                          │  MPI_Comm_free           │
                          │  MPI_Finalize            │
                          └─────────────────────────┘
```

### 2.2 红黑 Gauss-Seidel / SOR 迭代子流程

```
   ┌──────────────────────────────────┐
   │  exchange_halos (第1次)          │
   │  确保 ghost cells 为最新邻居值    │
   └────────────────┬─────────────────┘
                    │
   ┌────────────────▼─────────────────┐
   │  red_black_pass(red=true)        │
   │  遍历所有 (i+j) 为偶的内点:       │
   │    updated = (1-ω)*u_old         │
   │            + ω*0.25*Σ_neighbors  │
   │    u[i][j] = updated  (原地更新)  │
   │    delta = max(delta,|update-old|)│
   └────────────────┬──────────────────┘
                    │
   ┌────────────────▼──────────────────┐
   │  exchange_halos (第2次)           │
   │  传播刚更新的红点到邻居 ghost       │
   │  黑点扫描依赖这些 ghost 值          │
   └────────────────┬──────────────────┘
                    │
   ┌────────────────▼───────────────────┐
   │  red_black_pass(red=false)         │
   │  遍历所有 (i+j) 为奇的内点:          │
   │    同上更新公式                     │
   │    delta = max(delta,|update-old|) │
   └────────────────────────────────────┘
```

### 2.3 异步 I/O 流（Stream）时序图

```
时间轴 ─────────────────────────────────────────────────────►

  Iter:    1...99    100        101...199    200        201...299    300
  ────────┬────────┬──────────┬───────────┬──────────┬───────────┬─────
  Compute │████████│ ████████ │███████████│ ████████ │███████████│ ...
  ────────┤        ├──────────┤           ├──────────┤           ├─────
  Halo    │▓▓▓▓▓▓▓▓│ ▓▓▓▓▓▓▓▓│▓▓▓▓▓▓▓▓▓▓▓│ ▓▓▓▓▓▓▓▓│▓▓▓▓▓▓▓▓▓▓▓│ ...
  ────────┤        ├──────────┤           ├──────────┤           ├─────
  I/O     │        │ iwrite ──┼──────►    │ Wait     │ iwrite ── ┼──►
          │        │ (启动)   │ I/O 后台   │ (完成)   │ （启动）   │ ...
  ────────┴────────┴──────────┴───────────┴──────────┴───────────┴─────
  检查点 #:               1                         2
  write_buf 状态:    [打包]────────────────[不可修改]────────────────[打包]
```

异步 I/O 的核心思想：在第 N 个检查点启动非阻塞 I/O 后，write_buf 进入"不可修改"状态；第 N+1 到 N+K-1 次迭代的计算与 I/O 并发进行；在第 N+1 个检查点先 Wait 完成上一批 I/O，再启动新的一批。

---

## 3. MPI 并行实现细节

### 3.1 程序结构与函数调用一览

程序文件：`laplace_mpi.cpp`（单文件）。

#### 3.1.1 所有 MPI 函数调用汇总

下表按**调用顺序**列出程序中每一项 MPI 函数，包括行号、所在函数、功能描述：

| 序号 | 行号 | MPI 函数 | 所在位置 | 功能 |
|------|------|---------|---------|------|
| 1 | 70 | `MPI_Abort` | `usage_and_exit()` | rank 0 打印错误信息后，集体终止所有进程 |
| 2 | 587 | `MPI_Init` | `main()` 开头 | 初始化 MPI 执行环境 |
| 3 | 591 | `MPI_Comm_rank` | `main()` | 获取当前进程在 `MPI_COMM_WORLD` 中的 rank |
| 4 | 592 | `MPI_Comm_size` | `main()` | 获取 `MPI_COMM_WORLD` 的总进程数 |
| 5 | 610 | `MPI_Dims_create` | `main()` | 根据总进程数自动确定最优 2D 进程网格 $(p_x, p_y)$ |
| 6 | 613 | `MPI_Cart_create` | `main()` | 创建 2D 笛卡尔拓扑通信器 `cart_comm`，关闭周期边界 |
| 7 | 617 | `MPI_Comm_rank` | `main()` | 获取在 `cart_comm` 中的 rank |
| 8 | 618 | `MPI_Cart_coords` | `main()` | 获取当前进程在 2D 网格中的坐标 $(cx, cy)$ |
| 9 | 624 | `MPI_Cart_shift` | `main()` | 获取 X 方向的左右邻居 rank（`left`, `right`） |
| 10 | 625 | `MPI_Cart_shift` | `main()` | 获取 Y 方向的上下邻居 rank（`down`, `up`） |
| 11 | 632 | `MPI_Type_vector` | `main()` | 创建派生数据类型 `row_type`：描述 Y 方向不连续的一整行 |
| 12 | 633 | `MPI_Type_commit` | `main()` | 提交 `row_type` 派生类型 |
| 13 | 266 | `MPI_Comm_rank` | `IOWriter::open_io()` | 获取 rank 用于错误信息输出 |
| 14 | 271 | `MPI_Abort` | `IOWriter::open_io()` | 文件打开失败时集体终止 |
| 15 | 263 | `MPI_File_open` | `IOWriter::open_io()` | 所有进程集体打开同一文件（`MPI_MODE_CREATE\|MPI_MODE_WRONLY`） |
| 16 | 647 | `MPI_Barrier` | `main()` | 迭代循环前的全局同步，保证计时起点一致 |
| 17 | 648 | `MPI_Wtime` | `main()` | 记录迭代开始时间 t0 |
| — | — | **迭代循环内部** | **（每迭代多次调用）** | |
| 18a | 472–473 | `MPI_Sendrecv` | `exchange_halos()` | X 方向：发左收右（tag=10），发右收左（tag=11） |
| 18b | 481–485 | `MPI_Sendrecv` | `exchange_halos()` | Y 方向：发下收上（tag=20），发上收下（tag=21），使用 `row_type` |
| 19 | 684 | `MPI_Allreduce` | `main()` 迭代循环 | 收集各进程的 `local_delta` 最大值到 `global_delta` |
| — | — | **I/O 检查点** | **（`check_every` 步一次）** | |
| 20a | 285 | `MPIO_Wait` | `IOWriter::write_checkpoint()` | 等待上一个检查点的所有非阻塞行写入完成 |
| 20b | 300 | `MPI_File_iwrite_at` | `IOWriter::write_checkpoint()` | 非阻塞行写入（async 模式），指定全局文件偏移量 |
| 20c | 307 | `MPI_File_write_at` | `IOWriter::write_checkpoint()` | 阻塞行写入（sync 模式），指定全局文件偏移量 |
| — | — | **后处理** | | |
| 21 | 319 | `MPIO_Wait` | `IOWriter::sync_io()` | 等待最后一批非阻塞 I/O 完成 |
| 22 | 341–376 | `MPI_File_write_at` | `IOWriter::write_boundaries()` | rank 0 写四条物理边界（`MPI_Offset` 独立寻址） |
| 23 | 383 | `MPI_File_close` | `IOWriter::close_io()` | 关闭 MPI-IO 文件 |
| 24 | 730 | `MPI_Barrier` | `main()` | 迭代结束后全局同步，保证计时终点一致 |
| 25 | 731 | `MPI_Wtime` | `main()` | 记录结束时间，计算 total = t1 - t0 |
| 26 | 736 | `MPI_Allreduce` | `main()` | 收集各进程局部误差的最大值 |
| 27 | 754 | `MPI_Type_free` | `main()` | 释放 `row_type` 派生类型 |
| 28 | 755 | `MPI_Comm_free` | `main()` | 释放笛卡尔通信器 |
| 29 | 756 | `MPI_Finalize` | `main()` | 终止 MPI 执行环境 |

#### 3.1.2 关键函数的程序位置与调用关系

```
main() [line 586]
 ├── parse_options() [line 94]              // 解析 --nx --ny --method 等
 ├── MPI_Dims_create / MPI_Cart_create      // 2D 进程拓扑 [line 610-613]
 ├── split_interior() [line 151] ×2         // 计算 x,y 方向的子块划分
 ├── LocalGrid 构造函数 [line 199]          // 分配 values_ + next_ 双缓冲区
 ├── print_header() [line 551]              // rank 0 打印问题描述
 ├── IOWriter::open_io() [line 256]         // 打开文件（如 --output 指定）
 ├── 主迭代循环 [line 655-712]
 │    ├── apply_physical_boundaries() [line 438]  // 填充物理边界
 │    ├── exchange_halos() [line 467]             // 4× MPI_Sendrecv
 │    ├── jacobi_step() [line 494]                // Jacobi 5-点模板
 │    │   或 red_black_pass() [line 512] ×2       // GS/SOR 红黑扫描
 │    ├── MPI_Allreduce                           // 收敛检查
 │    └── IOWriter::write_checkpoint() [line 279] // 检查点写入
 ├── IOWriter::sync_io() [line 316]       // 异步 I/O 最终同步
 ├── IOWriter::write_boundaries() [line 326] // rank 0 写边界
 ├── local_max_error() [line 533]          // 局部误差计算
 ├── MPI_Allreduce (error)                 // 全局误差收集
 └── print_timing_report() [line 401]      // rank 0 打印计时报告
```

### 3.2 二维域分解

使用 `MPI_Dims_create(world_size, 2, dims)` 自动确定最优二维进程网格 $(p_x, p_y)$。`split_interior(global_interior, parts, coord)` 函数将 $n_x-2$（或 $n_y-2$）个内点均分到各进程：

$$
\text{local\_size} = \left\lfloor \frac{\text{global\_interior}}{\text{parts}} \right\rfloor + \begin{cases} 1 & \text{coord} < \text{remainder} \\ 0 & \text{otherwise} \end{cases}
$$

$$
\text{start} = 1 + \text{coord} \times \text{base} + \min(\text{coord}, \text{remainder})
$$

每个进程在其局部网格外侧保留 **1 层 ghost cell**（共 `(local_nx+2) × (local_ny+2)` 个元素）。

### 3.3 数据存储方式分析

#### 3.3.1 LocalGrid 内存布局

```
ld_ = local_ny + 2     （leading dimension，含上下两 ghost 行）

逻辑索引:  u(i, j)  其中 i∈[0, nx+1], j∈[0, ny+1]
物理偏移:  idx(i, j) = i * ld_ + j

存储类型:  std::vector<double> values_;    // 当前解
           std::vector<double> next_;      // Jacobi 专用：下一层解

内存示意图（假设 local_nx=3, local_ny=4, ld_=6）:

   j=0  1  2  3  4  5
i=0 [G] [G] [G] [G] [G] [G]   ← Ghost row (上物理边界)
  1 [G] [●] [●] [●] [●] [G]   ← 内点行 1
  2 [G] [●] [●] [●] [●] [G]   ← 内点行 2
  3 [G] [●] [●] [●] [●] [G]   ← 内点行 3
  4 [G] [G] [G] [G] [G] [G]   ← Ghost row (下物理边界)

  G = Ghost cell（用于 halo 交换或物理边界值）
  ● = Interior point（1 ≤ i ≤ nx_, 1 ≤ j ≤ ny_）
```

**关键存储特性：**
- **行优先（C order）**：连续的内存访问沿着 Y 方向（`j`），有利于 CPU cache
- **Leading dimension `ld_ = ny_ + 2`**：包含 ghost cell 的间距，使得索引计算一致且简洁
- **双缓冲区**：`values_` 和 `next_` 各占 `(nx_+2) × (ny_+2) × 8` 字节。Jacobi 方法需要双缓冲区（读旧写新）；GS/SOR 仅使用 `values_` 原地更新，`next_` 闲置
- **无 GPU 内存**：所有数据存储在主机内存（`std::vector<double>`）

#### 3.3.2 I/O 写缓冲区的内存布局

`IOWriter::write_buf` 是**紧凑行优先**存储（**无 ghost cell**），大小 = `local_nx × local_ny`：

```
pack_interior 映射:
  write_buf[(i-1)*local_ny + (j-1)]  ←  values_[i * ld_ + j]

ld_ > local_ny → ghost cell 被跳过，输出仅含内点
```

### 3.4 Halo 交换实现细节

`exchange_halos()` 函数（line 467）使用 4 次 `MPI_Sendrecv` 完成双向邻居通信：

| 调用 | 发送源 | 发送量 | 目标 | 接收区 | Tag |
|------|--------|--------|------|--------|-----|
| 第1次 | `u(1,1)` 首内行 | `ny` 个 double | left → right | `u(nx+1,1)` 右 ghost 列 | 10 |
| 第2次 | `u(nx,1)` 末内行 | `ny` 个 double | right → left | `u(0,1)` 左 ghost 列 | 11 |
| 第3次 | `u(1,1)` 首内列 | 1 个 `row_type` | down → up | `u(1,ny+1)` 上 ghost 行 | 20 |
| 第4次 | `u(1,ny)` 末内列 | 1 个 `row_type` | up → down | `u(1,0)` 下 ghost 行 | 21 |

其中 `row_type`（`MPI_Type_vector(nx, 1, ld, MPI_DOUBLE)`）描述 Y 方向 stride = `ld_` 的列数据，使得无需显式打包即可直接发送非连续内存。

---

## 4. 数值方法

### 4.1 五点差分格式

在均匀网格上，Laplace 算子的二阶中心差分离散化为：

$$u_{i,j}^{new} = \frac{1}{4}(u_{i-1,j} + u_{i+1,j} + u_{i,j-1} + u_{i,j+1})$$

### 4.2 Jacobi 迭代

```cpp
// jacobi_step() — line 494
for (int i = 1; i <= nx_; ++i)
    for (int j = 1; j <= ny_; ++j) {
        updated = 0.25 * (u(i-1,j) + u(i+1,j) + u(i,j-1) + u(i,j+1));
        delta = max(delta, abs(updated - u(i,j)));
        unew(i,j) = updated;  // 写入 next_ 缓冲区
    }
grid.swap();  // 交换 values_ 和 next_
```

- 所有内点完全并行（无数据依赖）
- 需要双缓冲区（`values_` 读，`next_` 写）
- 每迭代 **1 次** halo 交换

### 4.3 红黑 Gauss-Seidel

```cpp
// red_black_pass() — line 512
for (int i = 1; i <= nx_; ++i) {
    int j_start = ((i%2==0) == red) ? 2 : 1;
    for (int j = j_start; j <= ny_; j += 2) {
        updated = (1-1.0)*u(i,j) + 1.0*0.25*sum_neighbors;
        // 使用最新邻居值（原地更新）
        delta = max(delta, abs(updated - u(i,j)));
        u(i,j) = updated;  // 直接写入 values_
    }
}
```

- 红点（`(i+j)%2 == 0`）：仅依赖黑点邻居 → 完全可并行
- 黑点（`(i+j)%2 == 1`）：仅依赖红点邻居 → 完全可并行
- 每完整迭代 = 红扫描 + halo 交换 + 黑扫描
- 每迭代 **2 次** halo 交换

**GS 的 omega = 1.0**（纯 Gauss-Seidel，无松弛）。

### 4.4 逐次超松弛（SOR）

与红黑 GS 使用相同的 `red_black_pass()` 函数，区别在于 $\omega > 1.0$：

$$u_{i,j}^{new} = (1-\omega)u_{i,j}^{old} + \omega \cdot \frac{1}{4}\sum u_{neighbors}$$

**最优 $\omega$ 的自动估计**（基于 Jacobi 迭代矩阵谱半径 $\rho_J$）：

$$\omega_{opt} = \frac{2}{1 + \sqrt{1 - \rho_J^2}}, \quad \rho_J = \frac{1}{2}\left(\cos\frac{\pi}{n_x} + \cos\frac{\pi}{n_y}\right)$$

对于 128×128 网格，自动计算得 $\omega_{opt} \approx 1.906$。

---

## 5. 计算 Kernel 并行优化分析

### 5.1 Kernel 的并行模式

| Kernel | 并行粒度 | 数据依赖 | 缓冲区策略 | 向量化潜力 |
|--------|---------|---------|----------|----------|
| `jacobi_step` | 所有内点独立 | 无（读 `values_` 旧值，写 `next_`） | 双缓冲区 swap | 内层循环连续访问，利于 SIMD |
| `red_black_pass` (red) | 同色内点独立 | 仅依赖异色邻居 | 原地更新 | 步长=2 的跨步访问，SIMD 效率降低 |
| `red_black_pass` (black) | 同色内点独立 | 仅依赖异色邻居 | 原地更新 | 同上 |
| `apply_physical_boundaries` | 边界行/列独立 | 无 | 原地填充 | 小数据量，不值得向量化 |
| `pack_interior` | 所有内点独立 | 无 | 写入紧凑缓冲区 | 连续读取（stride=1），完美 SIMD |

### 5.2 主要数组类型与存储方式

| 数组 | 类型 | 存储位置 | 元素类型 | 维度 | 内存布局 |
|------|------|---------|---------|------|---------|
| `LocalGrid::values_` | `std::vector<double>` | 主存（host RAM） | `double` (8B) | `(nx+2) × (ny+2)` | 行优先 (C-order)，leading dim = `ny+2` |
| `LocalGrid::next_` | `std::vector<double>` | 主存（host RAM） | `double` (8B) | `(nx+2) × (ny+2)` | 同 `values_` 布局 |
| `IOWriter::write_buf` | `std::vector<double>` | 主存（host RAM） | `double` (8B) | `local_nx × local_ny` | 紧凑行优先（无 ghost） |

**访存分析：**

1. **Jacobi kernel**：内层循环遍历 `j=1..ny_`，连续访问 `values_[i*ld_ + j]`（stride = 1），cache 友好。5 个数组元素被读取（上下左右中），每点 5 次读 + 1 次写，**算术强度 ~0.033 FLOP/byte**（极低），属于典型的**内存带宽瓶颈**型计算。

2. **红黑 kernel**：内层循环步长 = 2（跳过一个同色点访问一个异色邻居的邻居），有效利用了一半的 cache line。虽然是跨步访问，但由于红/黑两遍交替遍历，整体仍覆盖所有点。

3. **无 GPU 加速**：当前实现中所有计算均在 CPU 上完成。如需 GPU 加速，可将 `jacobi_step` 和 `red_black_pass` 的内层循环映射到 CUDA kernel，每线程处理一个网格点。数据需要从 host 传输到 device（`cudaMemcpy`），halo 交换需用 device-to-device MPI 或手动拷贝回 host。

### 5.3 编译器优化选项

编译命令：`mpicxx -O3 -std=c++17 -Wall -Wextra`

- **-O3**：启用高级自动向量化（auto-vectorization），编译器将内层循环尽可能转换为 SIMD 指令（SSE/AVX）
- **-std=c++17**：使用 C++17 标准，constexpr、结构化绑定等特性
- 内层循环的 `std::max` 和简单算术在 -O3 下被内联并向量化

---

## 6. MPI 并行 I/O 设计

### 6.1 设计思路

文件格式为原始二进制（raw binary），按行优先（C order）存储 $n_x \times n_y$ 个双精度浮点数，无文件头。总文件大小 = $n_x \times n_y \times 8$ 字节。

### 6.2 输出策略

采用**显式偏移量写入**（explicit-offset write）：

- 每进程将其内点数据打包到连续缓冲区（`pack_interior`，不包含 ghost cell）
- 使用 `MPI_File_write_at` 按行写入，偏移量基于全局网格坐标计算：
  $$\text{offset} = (i_{global} \times n_y + j_{global}) \times 8 \text{ bytes}$$
- 物理边界（四条边）由 rank 0 单独写入，确保输出文件包含完整的 $n_x \times n_y$ 场

此方法保证：
1. **不输出 ghost cell**（`pack_interior` 仅遍历 `i=1..nx_, j=1..ny_`）
2. **输出顺序对应全局网格**（每行写入其正确的全局位置，文件布局 = global row-major）

### 6.3 与子数组视图方案的对比

| 方案 | 单次写入 | 2 次写入 | 10 次写入 |
|------|---------|---------|----------|
| `write_all`（无 seek）| 32,248 B | 65,016 B | 持续增长 |
| `write_all + seek(0)` | 32,248 B | 32,248 B | 32,248 B |
| **`write_at`（显式偏移）** | **32,248 B** | **32,248 B** | **32,248 B** |

最终采用显式偏移量方案，**天然保证每次检查点覆盖相同文件区域**，无需管理文件指针。

---

## 7. 异步 I/O（Stream）设计

### 7.1 设计思路

利用非阻塞 MPI I/O（`MPI_File_iwrite_at`）将数据写出与计算重叠，在检查点之间让 I/O 在后台完成。

### 7.2 实现流程

```
迭代 1..check_every-1:  纯计算（无 I/O）

迭代 check_every:       ① pack_interior() → write_buf
                         ② for each row: MPI_File_iwrite_at(offset, ...)
                         ③ io_pending = true

迭代 check_every+1..2*check_every-1:
                         计算继续 — I/O 在后台进行
                         （write_buf 在此期间不可修改）

迭代 2*check_every:      ① MPIO_Wait（等待上一批所有行完成）
                         ② pack_interior() → write_buf
                         ③ for each row: MPI_File_iwrite_at(...)  // 新一批

程序结束:
                         ① MPIO_Wait（等待最后一批）
                         ② 同步写最终检查点 + 边界值
                         ③ MPI_File_close
```

### 7.3 异步效果的理论分析

异步 I/O 的收益取决于**计算与 I/O 的重叠比例**：

$$\text{收益} = \frac{\min(T_{compute\_between\_checkpoints}, T_{io\_write})}{T_{total}}$$

- **小网格**（128², 256²）：$T_{io\_write}$ 很小（~1-5 ms），异步请求的启动开销（每个 `MPI_File_iwrite_at` 调用）和 `MPIO_Wait` 轮询开销超过了 I/O 时间本身
- **大网格**（512²+）：$T_{io\_write}$ 增大（~10-50 ms），与计算时间可比，异步重叠带来真正的加速
- 实验验证见 §8.9

---

## 8. 性能分析与 Profiler 分析

我们将性能分析分成三个层次：第一，profiler 工具和测试设置；第二，使用函数级 profiler 判断计算热点；第三，结合程序内部 `MPI_Wtime` 分项计时分析 MPI 通信、同步和 I/O 的影响。这样可以更好地解释“时间花在哪里”。

### 8.1 测试环境与工具

| 项目 | 规格 |
|------|------|
| CPU | AMD Ryzen 5 5600H with Radeon Graphics，当前 VM 可用 4 个 vCPU |
| 内存 | 16 GB DDR4 |
| OS | Ubuntu 22.04.5 LTS |
| 内核 | Linux 6.8.0-124-generic |
| 编译器 | g++ 11.4.0 |
| MPI 实现 | MPICH/HYDRA 3.0 |
| 正式编译选项 | `-O3 -std=c++17 -Wall -Wextra` |
| profiling 编译选项 | `-pg -O2 -std=c++17`，仅用于 gprof 采样 |

使用的 profiler 和计时工具如下：

| 工具 | 用途 | 本项目中的作用 |
|------|------|---------------|
| 程序内置 `MPI_Wtime` | 低开销分项计时 | 统计 total、compute、halo、converge、I/O 时间 |
| `gprof` | 函数级采样 profiler | 分析单进程时主要热点是否集中在 stencil 计算 |
| `/usr/bin/time -v` | 进程资源统计 | 记录 CPU 利用率、内存占用、缺页和上下文切换 |
| `mpiP` | MPI 通信 profiler | 当前环境未安装，因此用内置 halo/converge 计时代替 |

`mpiP` 更适合直接统计 `MPI_Sendrecv`、`MPI_Allreduce` 等调用点的 MPI 时间，但当前系统中未检测到该工具。因此，我们采用程序内部的精确分段计时代替 mpiP：`exchange_halos()` 的耗时归入 halo，`MPI_Allreduce()` 的耗时归入 converge，MPI-IO 的耗时归入 I/O。该方法不能给出 MPI 库内部更细的调用栈，但足以回答我们关心的通信/计算比例、strong scaling 和 weak scaling 问题。

### 8.2 Profiler 测试设置

为了避免收敛步数差异影响性能比较，scaling 测试统一设置 `--tol 0`，即禁用提前收敛，执行固定迭代次数。正确性验证则单独使用 `tol=1e-8`。

主要测试命令如下：

```bash
# 函数级 gprof 采样，单进程、大网格，避免采样时间过短
mpicxx -pg -O2 -std=c++17 -I/home/shliu/mpich3/include \
  -o /tmp/laplace_mpi_gprof laplace_mpi.cpp \
  -L/home/shliu/mpich3/lib -Wl,-rpath,/home/shliu/mpich3/lib

env GMON_OUT_PREFIX=/tmp/laplace_gmon \
  mpirun -np 1 /tmp/laplace_mpi_gprof \
  --nx 1200 --ny 1200 --max-iters 1500 --tol 0 \
  --check-every 1500 --method jacobi

gprof /tmp/laplace_mpi_gprof /tmp/laplace_gmon.* > gprof_report.txt

# MPI 分项计时与资源统计
/usr/bin/time -v mpirun -np 4 ./laplace_mpi \
  --nx 800 --ny 800 --max-iters 500 --tol 0 \
  --check-every 500 --method jacobi
```

注意：`gprof` 的结果用于说明函数热点，正式时间表仍采用 `-O3` 编译的 `laplace_mpi`。这是因为 `-pg` 会插入采样和函数入口统计代码，运行时间会比正式程序略慢。

### 8.3 gprof 函数级热点分析

gprof 使用 `1200 x 1200` 网格、Jacobi 方法、1500 次固定迭代。程序输出的内置计时为：

| 进程数 | 网格 | 迭代数 | 总时间 / s | Compute / s | Halo / s | Compute 占比 |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1200 x 1200 | 1500 | 3.482080 | 3.429366 | 约 0.0527 | 98.5% |

gprof 的 flat profile 中主要条目如下：

| 排名 | 函数或符号 | 时间占比 | self time / s | 调用次数 | 说明 |
|---:|---|---:|---:|---:|---|
| 1 | `main` | 99.13% | 3.40 | — | 优化后 `jacobi_step()` 内联到主循环，主要代表 stencil 计算 |
| 2 | `exchange_halos` | 0.29% | 0.01 | 1501 | 单进程时邻居均为 `MPI_PROC_NULL`，仅保留调用框架开销 |
| 3 | `std::vector<double>::vector` | 0.29% | 0.01 | 2 | 初始化两个网格缓冲区 |
| 4 | `PMPI_Wtime` | 0.29% | 0.01 | — | 计时函数调用开销 |
| 5 | `apply_physical_boundaries` | 0.00% | 0.00 | 1501 | 边界赋值数据量很小 |

这个结果说明单进程情况下，程序几乎全部时间都花在二维网格上的 Jacobi stencil 计算中。由于正式 profiling 版本使用 `-O2`，编译器会把 `jacobi_step()`、`LocalGrid::u()` 等短函数内联进 `main`，因此 gprof 没有把 stencil 循环单独列成一个函数热点。结合程序结构可知，`main` 中占 99% 的时间主要来自每轮迭代内部的五点差分循环，而不是参数解析、内存分配或边界处理。

### 8.4 MPI 分项计时分析

程序内部将每轮迭代分成 compute、halo、converge 和 I/O 四类时间：

- `compute`：Jacobi 或 red-black GS/SOR 的内点更新。
- `halo`：`apply_physical_boundaries()` 与 `exchange_halos()`，其中主要是 4 次 `MPI_Sendrecv`。
- `converge`：收敛检查中的 `MPI_Allreduce`。
- `I/O`：检查点输出，包括同步或异步 MPI-IO。

Jacobi strong-scaling profiling 用例为 `800 x 800` 网格、固定 500 次迭代、无 I/O、`tol=0`：

| 进程数 | 进程拓扑 | 总时间 / s | Compute / s | Halo / s | Compute 占比 | Halo 占比 | 加速比 | 并行效率 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1 x 1 | 0.391305 | 0.384264 | 0.007041 | 98.2% | 1.8% | 1.000 | 1.000 |
| 2 | 2 x 1 | 0.255378 | 0.229964 | 约 0.025 | 90.0% | 9.8% | 1.533 | 0.766 |
| 4 | 2 x 2 | 0.265987 | 0.183700 | 约 0.082 | 69.1% | 30.9% | 1.471 | 0.368 |

可以看到，进程数增加后 compute 时间确实下降：从 1 进程的 0.384s 降到 4 进程的 0.184s，说明域分解确实减少了每个进程的计算量。但是 halo 占比从 1.8% 增加到 30.9%，导致 4 进程总时间没有继续下降。

造成 4 进程效率下降的原因主要有三点：

1. **表面积/体积比增加**：每个子块变小后，边界长度相对内部面积更大，ghost cell 通信相对于计算的占比上升。
2. **二维拓扑引入双方向通信**：2 进程时拓扑为 `2 x 1`，主要沿一个方向分割；4 进程时为 `2 x 2`，上下左右通信都存在。
3. **当前 VM 只有 4 个 vCPU**：4 个 MPI 进程已经占满可用 CPU，调度和内存带宽竞争更明显。

### 8.5 `/usr/bin/time -v` 资源利用分析

对 4 进程 Jacobi strong-scaling 用例使用 `/usr/bin/time -v` 得到：

| 指标 | 数值 | 含义 |
|------|------|------|
| Wall time | 0.29 s | 外部观察到的总运行时间，含 mpirun 启动/退出开销 |
| User time | 1.02 s | 4 个进程累计用户态 CPU 时间 |
| System time | 0.04 s | 内核态时间较小，说明不是系统调用密集型程序 |
| CPU 利用率 | 363% | 接近 4 核满载，说明计算阶段能并行使用多个 vCPU |
| 最大常驻内存 | 8192 KB | 单次测试规模下内存占用很低 |
| Major page faults | 0 | 没有磁盘换页 |
| Minor page faults | 4106 | 主要来自进程启动和数组分配 |
| Voluntary context switches | 113 | MPI 运行时和进程等待造成 |
| Involuntary context switches | 225 | VM 调度和 CPU 抢占造成 |

资源统计说明，本程序在该规模下不是内存容量瓶颈，也没有明显磁盘换页问题。性能下降主要来自通信同步和共享 CPU/内存带宽竞争，而不是内存不足或 I/O 阻塞。

### 8.6 方法收敛性对比

**128×128 网格，tol=1e-8，4 进程（2×2）：**

| 方法 | 迭代次数 | 总时间 (s) | 最终 delta | 最大误差 | 计算占比 | 通信占比 |
|------|---------|-----------|-----------|---------|---------|---------|
| Jacobi | 30,000 | 1.642 | 1.00e-8 | 1.93e-5 | 31.2% | 68.1% |
| Gauss-Seidel | 16,500 | 0.872 | 9.28e-9 | 7.63e-6 | 60.9% | 38.8% |
| **SOR** ($\omega$=1.952) | **1,000** | **0.051** | 5.97e-9 | 1.77e-5 | 62.0% | 37.7% |

GS 收敛速度约为 Jacobi 的 1.8 倍。SOR 收敛速度约为 Jacobi 的 30 倍，这是最优松弛因子带来的主要收益。虽然 red-black GS/SOR 每轮需要两次 halo 交换，但在达到相同收敛精度时，总迭代次数大幅减少，因此整体时间更短。

### 8.7 强可扩展性（Strong Scaling）

Strong scaling 固定总问题规模，只增加进程数。定义：

$$S_p = \frac{T_1}{T_p}, \quad E_p = \frac{S_p}{p} = \frac{T_1}{pT_p}$$

**800×800 网格，500 次迭代（固定迭代数），无收敛判据：**

| 方法 | np=1 | np=2 | np=4 | 加速比(2p) | 加速比(4p) |
|------|------|------|------|-----------|-----------|
| Jacobi | 0.391s | 0.255s | 0.266s | 1.53 | 1.47 |
| GS | 1.23s | 1.30s | 1.25s | 0.94 | 0.98 |
| SOR | 1.51s | 0.75s | 0.84s | **2.02** | 1.80 |

Jacobi 的 2 进程加速比较好，但 4 进程没有继续提升；原因已在 §8.4 中由 halo 占比解释。GS 的 strong scaling 不理想，因为每个完整迭代包含红、黑两次扫描和额外 halo 交换，单轮通信成本高于 Jacobi。SOR 虽然通信结构与 GS 相同，但计算密度和收敛收益更好，因此在该测试中表现最好。

### 8.8 弱可扩展性（Weak Scaling）

Weak scaling 固定每个进程的本地问题规模，随进程数增加扩大总网格。定义：

$$E_p^{weak} = \frac{T_1}{T_p}$$

**Jacobi，每进程约 600² 内点，1000 次迭代：**

| np | 网格 | 每进程内点 | 总时间 (s) | 通信占比 | 相对效率 |
|----|------|-----------|-----------|---------|---------|
| 1 | 602² | 360,000 | 1.21 | 2.2% | 1.000 |
| 2 (2×1) | 850² | ~360,000 | 1.39 | 10.0% | 0.858 |
| 4 (2×2) | 1202² | ~360,000 | 3.06 | 44.0% | 0.390 |

理想情况下，每个进程承担的计算点数不变，总时间应基本不变。实测 4 进程效率仅 39.0%，说明弱扩展受到了通信和共享资源限制。2D 分解虽然比 1D 分解更平衡，但在当前小型 VM 上，4 个 MPI 进程同时通信和访问内存时，收益被同步和内存带宽竞争抵消。

### 8.9 同步 vs 异步 I/O 对比

**SOR，4 进程，500 迭代，每 100 步检查点：**

| 网格 | 模式 | 总时间 (s) | I/O 时间 (s) | I/O 占比 | 异步加速比 |
|------|------|-----------|-------------|---------|----------|
| 128² | sync | 0.049 | 0.007 | 13.9% | — |
| 128² | async | 0.090 | 0.018 | 19.6% | 0.54x |
| 256² | sync | 0.150 | 0.018 | 11.8% | — |
| 256² | async | 0.265 | 0.019 | 7.2% | 0.57x |
| **512²** | **sync** | **0.620** | **0.053** | **8.6%** | — |
| **512²** | **async** | **0.405** | **0.025** | **6.2%** | **1.53x** |

小网格下异步 I/O 反而更慢，因为非阻塞请求的逐行启动开销、`MPIO_Wait` 轮询开销和请求数组管理成本超过了被隐藏的 I/O 时间。512² 网格时，每次检查点写入的数据量更大，I/O 等待时间与计算时间更接近，异步写入才能有效与计算重叠。

### 8.10 检查点频率对异步 I/O 的影响

**512×512 网格，SOR，异步 I/O：**

| 检查点间隔 | 检查点数量 | 总时间 (s) | I/O 时间 (s) | I/O 占比 |
|-----------|-----------|-----------|-------------|---------|
| 50 iter | 10 | 0.486 | 0.044 | 9.1% |
| 100 iter | 5 | 0.405 | 0.025 | 6.2% |
| 250 iter | 2 | 0.403 | 0.035 | 8.6% |

高频检查点会放大每次 `iwrite_at` 和 `Wait` 的固定开销。100 步和 250 步间隔总时间接近，说明当检查点次数较少后，异步重叠收益趋于饱和。

### 8.11 具体算例输出与计算结果云图

该算例使用 4 个 MPI 进程、`2 x 2` 笛卡尔拓扑、`128 x 128` 网格，迭代方法为 red-black SOR，手动设置松弛因子 $\omega=1.9$。

运行命令为：

```bash
mpirun -np 4 ./laplace_mpi \
  --nx 128 --ny 128 \
  --max-iters 10000 \
  --tol 1e-8 \
  --check-every 50 \
  --method sor \
  --omega 1.9 \
  --output solution_128_sor.bin
```

终端输出如图所示：
![算例输出](figures/example.png)

程序输出摘要如下：

| 项目 | 数值 |
|------|------|
| 进程数 | 4 |
| 进程拓扑 | 2 x 2 |
| 网格规模 | 128 x 128 |
| 迭代方法 | SOR (red-black) |
| 松弛因子 | 1.9 |
| 迭代次数 | 1400 |
| 总时间 | 0.052922 s |
| 最终 delta | 8.880346e-09 |
| 最大绝对误差 | 1.697191e-05 |
| 输出文件 | `solution_128_sor.bin` |

由输出可知，该算例在 1400 次迭代后达到 `1e-8` 收敛容差，最大绝对误差约为 `1.70e-05`，说明 MPI 并行求解结果与解析解一致性较好。

下图为根据 `solution_128_sor.bin` 绘制的数值解云图：

![Laplace 方程数值解云图](figures/laplace_solution_128_sor_cloud.png)

从云图可以看到，解在顶边 $y=1$ 处满足 $u(x,1)=\sin(\pi x)$，因此顶部中央接近 1，左右两端接近 0；底边和左右边界均为 0。区域内部的数值从上边界向下平滑衰减，没有出现非物理振荡或分块拼接痕迹。这说明二维 MPI 分块、ghost cell 交换和 MPI-IO 输出后的全局场重组是正确的。

### 8.12 Profiler 结论

综合 gprof、内置 MPI 分项计时和 `/usr/bin/time -v` 的结果，可以得到以下结论：

1. **单进程热点是 stencil 计算**：gprof 显示 99% 以上时间落在优化后的主循环中，结合代码结构可知主要是 Jacobi 五点差分循环。
2. **MPI 后瓶颈从计算转向通信**：1 进程 halo 约 1.8%，4 进程上升到约 30.9%，这是 strong scaling 下降的直接原因。
3. **`MPI_Allreduce` 不是主要瓶颈**：固定迭代测试中只在最后做一次全局规约，converge 时间接近 0；真正频繁发生的是 halo exchange。
4. **资源瓶颈不是内存容量**：`/usr/bin/time -v` 显示最大常驻内存很小且无 major page fault，主要问题是通信同步、虚拟机调度和内存带宽竞争。
5. **异步 I/O 有规模门槛**：小网格下请求管理开销大于收益；较大网格时，计算和 I/O 有足够重叠空间，才能看到加速。

---

## 9. 迭代优化过程

### 优化总结

| 阶段 | 手段 | 问题 | 解决方案 | 效果 |
|------|------|------|---------|------|
| 1 | 方法选择 | 仅 Jacobi，收敛慢 | 添加 GS/SOR + 红黑并行化 | SOR 收敛加速 **30×** |
| 2 | I/O 方案 | 子数组视图导致文件膨胀 | 显式偏移量 `write_at` | 文件大小正确，I/O 占比降至 5-10% |
| 3 | I/O 模式 | 同步 I/O 阻塞计算 | 非阻塞 `iwrite_at` + `MPIO_Wait` | 512² 总时间减 **35%** |
| 4 | 请求管理 | 单请求覆盖导致数据竞争 | `vector<MPIO_Request>` 逐行跟踪 | 消除 race condition |


---

## 10. 结论

1. **数值方法选择是最关键的优化**：SOR（超松弛，$\omega_{opt} \approx 1.95$）比 Jacobi 收敛快 30 倍，在保持简单性的前提下实现了最优收敛速度

2. **红黑并行化的两面性**：GS/SOR 的并行化需要 2 次 halo 交换/迭代（vs Jacobi 的 1 次），在进程数增加时通信开销更突出，但在收敛速度上的收益远大于通信代价

3. **MPI 并行 I/O 中的文件指针陷阱**：显式偏移量方案（`MPI_File_write_at`）虽然代码量更大，但消除了子数组视图与文件指针交互的不确定性

4. **异步 I/O 有尺寸门槛**：512×512 以上网格的异步 I/O 有明显收益（1.53×）；小网格下异步机制的开销超过收益（~0.5× 反降速），这是异步编程的固有特征

5. **强扩展瓶颈在通信**：800×800 网格在 4 进程（2×2）时 halo 占比约 30.9%，二维五点差分在中等规模上有固有的通信/计算比限制

---

## 附录 A：环境版本信息

| 软件/组件 | 版本 |
|-----------|------|
| 操作系统 | Ubuntu 22.04.5 LTS |
| 内核 | Linux 6.8.0-124-generic |
| 编译器 (g++) | 11.4.0 (Ubuntu 11.4.0-1ubuntu1~22.04.3) |
| C++ 标准 | C++17 (`-std=c++17`) |
| MPI 实现 | MPICH 3.0 |
| MPI C++ 编译器 | mpicxx (基于 g++ 11.4.0) |
| MPI 运行时 | Hydra 3.0 (mpirun) |
| CPU | AMD Ryzen 5 5600H with Radeon Graphics |
| 编译优化级别 | `-O3 -Wall -Wextra` |
| 程序文件 | `laplace_mpi.cpp`（758 行） |
| 编译方式 | Makefile（`mpicxx -O3 -std=c++17 ...`） |

## 附录 B：程序使用说明

```
用法:
  mpirun -np <N> ./laplace_mpi [选项]

选项:
  --nx N           X 方向网格点数（含边界，默认 128）
  --ny N           Y 方向网格点数（含边界，默认 128）
  --max-iters K    最大迭代步数（默认 1000）
  --tol EPS        收敛容差（默认 1e-8，设为 0 禁用收敛检查；在误差检验时设为1e-8）
  --check-every K  收敛检查和 I/O 间隔（默认 50）
  --method NAME    迭代方法：jacobi / gs / sor（默认 jacobi）
  --omega VAL      SOR 松弛因子（默认：自动计算最优值）
  --output PATH    输出文件路径（二进制，nx×ny 个 double）
  --async-io       启用异步 I/O（需同时指定 --output）

示例:
  # 基本求解
  mpirun -np 4 ./laplace_mpi --nx 128 --ny 128 --method sor --tol 1e-8

  # 带 I/O 输出（同步）
  mpirun -np 4 ./laplace_mpi --nx 256 --ny 256 --method sor --output sol.bin

  # 带异步 I/O 输出
  mpirun -np 4 ./laplace_mpi --nx 512 --ny 512 --output sol.bin --async-io

  # 性能测试（无收敛判据，设为 --tol 0）
  mpirun -np 4 ./laplace_mpi --nx 800 --ny 800 --max-iters 1000 --tol 0
```
