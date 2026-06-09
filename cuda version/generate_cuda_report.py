from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_CELL_VERTICAL_ALIGNMENT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor


OUTPUT = "第三次作业总结_CUDA.docx"


def set_cell_shading(cell, fill):
    tc_pr = cell._tc.get_or_add_tcPr()
    shd = tc_pr.find(qn("w:shd"))
    if shd is None:
        shd = OxmlElement("w:shd")
        tc_pr.append(shd)
    shd.set(qn("w:fill"), fill)


def set_cell_width(cell, width):
    tc_pr = cell._tc.get_or_add_tcPr()
    tc_w = tc_pr.find(qn("w:tcW"))
    if tc_w is None:
        tc_w = OxmlElement("w:tcW")
        tc_pr.append(tc_w)
    tc_w.set(qn("w:w"), str(width))
    tc_w.set(qn("w:type"), "dxa")


def set_table_width(table, widths):
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = False
    tbl_pr = table._tbl.tblPr
    tbl_w = tbl_pr.find(qn("w:tblW"))
    if tbl_w is None:
        tbl_w = OxmlElement("w:tblW")
        tbl_pr.append(tbl_w)
    tbl_w.set(qn("w:w"), str(sum(widths)))
    tbl_w.set(qn("w:type"), "dxa")

    tbl_grid = table._tbl.tblGrid
    if tbl_grid is None:
        tbl_grid = OxmlElement("w:tblGrid")
        table._tbl.append(tbl_grid)
    for child in list(tbl_grid):
        tbl_grid.remove(child)
    for width in widths:
        grid_col = OxmlElement("w:gridCol")
        grid_col.set(qn("w:w"), str(width))
        tbl_grid.append(grid_col)

    for row in table.rows:
        for idx, cell in enumerate(row.cells):
            set_cell_width(cell, widths[idx])
            cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER


def table(doc, headers, rows, widths):
    t = doc.add_table(rows=1, cols=len(headers))
    t.style = "Table Grid"
    set_table_width(t, widths)
    for i, header in enumerate(headers):
        cell = t.rows[0].cells[i]
        cell.text = header
        set_cell_shading(cell, "F2F4F7")
        for p in cell.paragraphs:
            for r in p.runs:
                r.bold = True
    for row in rows:
        cells = t.add_row().cells
        for i, value in enumerate(row):
            cells[i].text = str(value)
    doc.add_paragraph()
    return t


def code_para(doc, text):
    p = doc.add_paragraph()
    run = p.add_run(text)
    run.font.name = "Consolas"
    run._element.rPr.rFonts.set(qn("w:eastAsia"), "Consolas")
    run.font.size = Pt(9)
    return p


def add_bullet(doc, text):
    p = doc.add_paragraph(style="List Bullet")
    p.add_run(text)
    return p


def add_number(doc, text):
    p = doc.add_paragraph(style="List Number")
    p.add_run(text)
    return p


def add_figure_commands(doc, title, description, commands):
    doc.add_heading(title, level=3)
    doc.add_paragraph(description)
    for command in commands:
        code_para(doc, command)


doc = Document()
section = doc.sections[0]
section.top_margin = Inches(1)
section.bottom_margin = Inches(1)
section.left_margin = Inches(1)
section.right_margin = Inches(1)
section.header_distance = Inches(0.492)
section.footer_distance = Inches(0.492)

styles = doc.styles
normal = styles["Normal"]
normal.font.name = "Calibri"
normal._element.rPr.rFonts.set(qn("w:eastAsia"), "宋体")
normal.font.size = Pt(11)
normal.paragraph_format.space_after = Pt(6)
normal.paragraph_format.line_spacing = 1.10

title = styles["Title"]
title.font.name = "Calibri"
title._element.rPr.rFonts.set(qn("w:eastAsia"), "黑体")
title.font.size = Pt(22)
title.font.color.rgb = RGBColor(0x0B, 0x25, 0x45)
title.paragraph_format.space_after = Pt(3)

for name, size, color, before, after in [
    ("Heading 1", 16, RGBColor(0x2E, 0x74, 0xB5), 16, 8),
    ("Heading 2", 13, RGBColor(0x2E, 0x74, 0xB5), 12, 6),
    ("Heading 3", 12, RGBColor(0x1F, 0x4D, 0x78), 8, 4),
]:
    style = styles[name]
    style.font.name = "Calibri"
    style._element.rPr.rFonts.set(qn("w:eastAsia"), "黑体")
    style.font.size = Pt(size)
    style.font.color.rgb = color
    style.paragraph_format.space_before = Pt(before)
    style.paragraph_format.space_after = Pt(after)

p = doc.add_paragraph(style="Title")
p.alignment = WD_ALIGN_PARAGRAPH.CENTER
p.add_run("二维 Laplace 方程 CUDA 并行求解报告")
p = doc.add_paragraph()
p.alignment = WD_ALIGN_PARAGRAPH.CENTER
p.add_run("在原 MPI 二维划分程序基础上的 CUDA 双方向并行扩展").italic = True
p = doc.add_paragraph()
p.alignment = WD_ALIGN_PARAGRAPH.CENTER
p.add_run("蒋鼎言 2501210120")

doc.add_heading("1. 问题描述与求解设置", level=1)
doc.add_paragraph(
    "本次扩展继续求解单位正方形区域上的二维 Laplace 方程。离散网格包含边界点，"
    "内部点使用五点差分格式迭代更新。"
)
code_para(doc, "∂²u/∂x² + ∂²u/∂y² = 0,  (x,y) ∈ [0,1] × [0,1]")
doc.add_paragraph("求解区域、边界条件、初始条件和停止条件如下。")
table(
    doc,
    ["项目", "设置"],
    [
        ("求解区域", "[0,1] × [0,1]，网格大小由 --nx 与 --ny 指定，默认 1024 × 1024"),
        ("边界条件", "Dirichlet：u(x,0)=0，u(0,y)=0，u(1,y)=0，u(x,1)=sin(pi*x)"),
        ("初始条件", "所有内部点初始化为 0；边界点在迭代前写入并保持固定"),
        ("收敛准则", "每 --check-every 步统计全局最大更新量 max|u_new-u_old|；小于 --tol 时停止"),
        ("最大迭代步数", "默认 5000；收敛实验中设置为 40000"),
        ("误差验证", "与解析解 u(x,y)=sin(pi*x)*sinh(pi*y)/sinh(pi) 比较最大绝对误差"),
    ],
    [1800, 7560],
)

doc.add_heading("2. CUDA 二维并行实现", level=1)
doc.add_paragraph(
    "原 MPI 程序把内部网格按二维笛卡尔拓扑分到多个进程，并通过 ghost cells 交换上下左右边界。"
    "CUDA 版本把这种二维划分改写为 GPU 线程块和线程的二维映射：一个 CUDA thread 负责一个内部网格点，"
    "grid.x 覆盖 x 方向，grid.y 覆盖 y 方向，因此两个方向都并行。"
)
code_para(doc, "i = blockIdx.x * blockDim.x + threadIdx.x + 1")
code_para(doc, "j = blockIdx.y * blockDim.y + threadIdx.y + 1")
code_para(doc, "u_new[j*nx+i] = 0.25*(u[j*nx+i-1] + u[j*nx+i+1] + u[(j-1)*nx+i] + u[(j+1)*nx+i])")
doc.add_paragraph(
    "程序保留了原问题的边界和解析解，便于把 CUDA 结果与 MPI 版本的数值结果直接对比。"
)

doc.add_heading("3. 程序流程图与并行实现细节", level=1)
doc.add_paragraph("程序整体流程可以概括为下面的计算流水线。")
code_para(doc, "开始")
code_para(doc, "  -> parse_options(argc, argv)：读取 nx、ny、method、omega、tol、block 大小等参数")
code_para(doc, "  -> cudaGetDeviceProperties：读取 GPU 信息")
code_para(doc, "  -> cudaMalloc / cudaMemset：分配并初始化 d_u、d_next、d_delta 等主要数组")
code_para(doc, "  -> set_boundaries_kernel：写入上下左右 Dirichlet 边界")
code_para(doc, "  -> 若设置 --output：创建 AsyncFieldWriter、pinned host buffer、IO stream 和输出文件")
code_para(doc, "  -> 创建 CUDA event 并开始计时")
code_para(doc, "  -> for iter = 1 ... max_iters")
code_para(doc, "       -> Jacobi：jacobi_global_kernel 或 jacobi_shared_kernel，随后交换 d_u 与 d_next")
code_para(doc, "       -> RBGS/SOR：red_black_kernel(color=0)，再 red_black_kernel(color=1)")
code_para(doc, "       -> 每 check_every 步 cudaMemcpy d_delta 到 CPU，判断 max update 是否小于 tol")
code_para(doc, "       -> 每 output_every 步：IO stream 异步复制当前全局场，后台线程按 offset 写入同一个文件")
code_para(doc, "  -> 结束计时")
code_para(doc, "  -> 若设置 --output：输出最终场并重写文件头")
code_para(doc, "  -> 可选 cudaMemcpy d_u 到 CPU，与解析解比较 max_error")
code_para(doc, "  -> 输出 method、iterations、time_sec、mupdates_per_sec、final_delta、max_error")
code_para(doc, "结束")

doc.add_paragraph(
    "下面列出 CUDA 程序中主要函数或 kernel 的位置、调用点和功能。行号对应 laplace_cuda.cu 当前版本。"
)
table(
    doc,
    ["函数 / kernel", "定义位置", "调用位置", "功能"],
    [
        ("parse_options", "约第 114 行", "main 开始处，约第 617 行", "解析命令行参数并检查网格、迭代步数、线程块、omega 和 IO 参数的合法性"),
        ("AsyncFieldWriter", "约第 220 行", "main 中设置 --output 后创建；约第 730/742 行调用 start_snapshot", "负责 pinned host buffer、IO stream、cudaMemcpyAsync、后台多线程写同一个二进制场文件"),
        ("set_boundaries_kernel", "约第 471 行", "main 中边界初始化处", "并行写入四条 Dirichlet 边界；上下边界按 x 方向线程写入，左右边界按 y 方向线程写入"),
        ("jacobi_global_kernel", "约第 484 行", "迭代循环中的 Jacobi 分支", "基础 Jacobi kernel；每个线程更新一个内部点，从全局内存读取四邻点并写入 d_next"),
        ("jacobi_shared_kernel", "约第 516 行", "迭代循环中的 jacobi-shared 分支", "共享内存版本 Jacobi；每个 block 先加载 tile 和 halo，再从 shared memory 完成五点 stencil"),
        ("red_black_kernel", "约第 579 行", "迭代循环中的 RBGS/SOR 分支", "红黑 Gauss-Seidel 与 SOR 共用 kernel；按 color 分两次原地更新，omega=1 为 RBGS，omega>1 为 SOR"),
        ("cudaMemcpy d_delta", "CUDA API", "约第 712-718 行", "把每个线程块的局部最大更新量复制到 CPU，做全局 max 和收敛判断"),
        ("cudaEventRecord / cudaEventElapsedTime", "CUDA API", "约第 668-738 行", "统计 compute stream 上的 GPU 迭代耗时；IO 另用 total_wall_sec 和 io_* 字段分析"),
    ],
    [1800, 1300, 1700, 4560],
)

doc.add_heading("4. 迭代方法", level=1)
table(
    doc,
    ["方法", "实现方式", "特点"],
    [
        ("Jacobi", "每步从 u 读邻点，写入 u_new，然后交换指针", "最适合并行，作为基础版本和正确性基准"),
        ("Jacobi-shared", "每个线程块把局部 tile 和 halo 读入 shared memory 后更新", "减少重复全局内存读取，检验内存访问优化收益"),
        ("Red-Black Gauss-Seidel", "按红黑棋盘分两次 kernel 原地更新，omega=1", "允许同一轮利用部分新值，但每步需要两个 kernel"),
        ("SOR", "红黑 Gauss-Seidel 加松弛因子 omega，报告中 omega=1.85", "单步开销更高，但显著减少达到收敛所需迭代数"),
    ],
    [1600, 3900, 3860],
)

doc.add_heading("5. 编译与运行", level=1)
doc.add_paragraph(
    "标准 CUDA C++ 源文件为 laplace_cuda.cu。Windows 上 nvcc 需要 MSVC 的 cl.exe 作为主机编译器；"
    "安装 Visual Studio C++ Build Tools 工作负载后，build_cuda.ps1 可以自动通过 vswhere 定位 vcvars64.bat，"
    "加载编译环境并生成 laplace_cuda.exe。另提供 laplace_cuda_nvrtc.py 作为备用运行方式，"
    "可使用 NVRTC 与 CUDA Driver API 运行相同类型的 CUDA kernel。"
)
code_para(doc, "powershell -ExecutionPolicy Bypass -File .\\build_cuda.ps1")
code_para(doc, ".\\laplace_cuda.exe --nx 512 --ny 512 --method sor --omega 1.85 --max-iters 40000 --tol 1e-8")
code_para(doc, ".\\laplace_cuda.exe --nx 512 --ny 512 --method jacobi --max-iters 1000 --tol 0 --output field_512.bin --output-every 250 --io-threads 4 --no-verify")
code_para(doc, "powershell -ExecutionPolicy Bypass -File .\\benchmark_cuda.ps1")
code_para(doc, "python .\\laplace_cuda_nvrtc.py --nx 128 --ny 128 --method jacobi --max-iters 40000 --tol 1e-8")

doc.add_heading("6. 正确性与收敛结果", level=1)
doc.add_paragraph(
    "以下结果在 NVIDIA GeForce RTX 3050 Ti Laptop GPU 上使用原生 laplace_cuda.exe 顺序运行 benchmark_cuda.ps1 得到。"
    "网格为 128 × 128，tol=1e-8，check_every=200，最大迭代步数 40000。"
)
table(
    doc,
    ["方法", "迭代步数", "时间 / s", "最终最大更新量", "最大绝对误差"],
    [
        ("Jacobi", "30200", "0.549968", "9.446467e-09", "1.741997e-05"),
        ("Red-Black GS", "16200", "0.690459", "9.641435e-09", "7.398355e-06"),
        ("SOR, omega=1.85", "1800", "0.067946", "2.295124e-09", "1.744572e-05"),
    ],
    [1900, 1400, 1450, 2300, 2310],
)
doc.add_paragraph(
    "三种方法都满足收敛准则，并与解析解保持 1e-5 量级的最大误差。"
    "SOR 的单步吞吐不如 Jacobi，但迭代步数从 30200 降到 1800，端到端时间约为 Jacobi 的 12.4%。"
)
add_figure_commands(
    doc,
    "建议插图 1：不同迭代方法的收敛性对比",
    "建议将以下三条命令输出中的 iterations、time_sec、final_delta、max_error 整理为柱状图或对比表截图，放在本段之后。",
    [
        ".\\laplace_cuda.exe --nx 128 --ny 128 --method jacobi --max-iters 40000 --tol 1e-8 --check-every 200",
        ".\\laplace_cuda.exe --nx 128 --ny 128 --method rbgs --max-iters 40000 --tol 1e-8 --check-every 200",
        ".\\laplace_cuda.exe --nx 128 --ny 128 --method sor --omega 1.85 --max-iters 40000 --tol 1e-8 --check-every 200",
    ],
)

doc.add_heading("7. 性能分析、优化与再次分析", level=1)
doc.add_heading("7.1 基础程序性能分析", level=2)
doc.add_paragraph(
    "基础版本选择 global-memory Jacobi，线程块为 16 × 16。固定 1024 × 1024 网格和 1000 次迭代，"
    "tol=0，使所有版本执行相同工作量。该版本每个内部点每步大约读取四个邻点、读取自身用于差值统计，"
    "再写入一个新值，主要受全局内存带宽和 kernel 启动/访存模式影响。"
)

doc.add_heading("7.2 优化策略", level=2)
add_number(doc, "共享内存 tile：把一个线程块负责的局部区域及其 halo 缓存在 shared memory 中，减少相邻线程重复读取全局内存。")
add_number(doc, "线程块形状调优：把 16 × 16 改为 32 × 8，使 x 方向连续线程更多，有利于行主序数组的合并访存。")
add_number(doc, "算法级优化：引入红黑 Gauss-Seidel 与 SOR，牺牲单步并行规则的简单性，换取更少的收敛迭代步数。")

doc.add_heading("7.3 主要 kernel 的并行优化分析", level=2)
table(
    doc,
    ["kernel", "并行粒度", "访存特点", "优化点与观察"],
    [
        ("jacobi_global_kernel", "一个 thread 对应一个内部网格点", "每点读取 left/right/down/up 四个 double，写一个 double；d_u 与 d_next 分离，避免同轮读写冲突", "Jacobi 天然并行，kernel 简单，硬件 L1/L2 cache 对相邻线程复用已有较好支持，因此成为本机固定迭代最快基线"),
        ("jacobi_shared_kernel", "一个 block 对应一个二维 tile", "先把 tile 与 halo 加载到 shared memory，再从 shared memory 读四邻点", "理论上减少全局内存重复读取；但需要额外 shared memory、同步和 halo 加载。本机实测略慢，说明显式缓存开销抵消了收益"),
        ("red_black_kernel", "一个 thread 仍对应一个内部点，但只更新指定颜色", "原地更新 d_u；红点依赖黑点、黑点依赖红点，因此每轮需要两个 kernel", "可以实现 Gauss-Seidel/SOR 的数据依赖顺序；单次迭代吞吐低于 Jacobi，但 SOR 显著减少收敛步数"),
        ("set_boundaries_kernel", "一维 thread 覆盖 max(nx,ny)", "只写边界行列，数据量远小于内部点更新", "边界初始化独立并行完成，迭代过程中边界值不参与更新，因此不需要每轮重写"),
    ],
    [1700, 1900, 3000, 2760],
)

doc.add_heading("7.4 主要数组类型与存储方式", level=2)
doc.add_paragraph(
    "CUDA 版本使用一维连续数组保存二维网格，索引公式为 p=j*nx+i。这样可以保证同一行相邻 x 坐标在内存中连续，"
    "有利于 warp 内线程进行合并访存。内部计算使用 double，与原 MPI C++ 程序保持一致。"
)
table(
    doc,
    ["数组", "类型与位置", "尺寸", "存储/访问方式", "用途"],
    [
        ("d_u", "double*，GPU global memory", "nx × ny", "行主序一维连续存储，索引 j*nx+i", "当前迭代解；Jacobi 中只读，RBGS/SOR 中原地读写"),
        ("d_next", "double*，GPU global memory", "nx × ny", "与 d_u 相同布局", "Jacobi 输出数组；每轮 kernel 后与 d_u 交换指针"),
        ("d_delta", "double*，GPU global memory", "grid.x × grid.y", "每个 CUDA block 写一个局部最大更新量", "收敛判断的中间结果，定期复制到 CPU 做 max"),
        ("d_delta_black", "double*，GPU global memory", "grid.x × grid.y", "仅 RBGS/SOR 使用", "保存黑色点更新阶段的局部最大更新量"),
        ("tile", "extern __shared__ double[]", "(block_x+2) × (block_y+2)", "每个 block 私有，含一层 halo", "jacobi_shared_kernel 中缓存局部 stencil 数据"),
        ("reduce", "extern __shared__ double[]", "block_x × block_y", "block 内规约", "把每个线程的 diff 规约成该 block 的最大 diff"),
        ("h_delta / h_delta_black", "std::vector<double>，CPU memory", "grid.x × grid.y", "从 GPU 复制回 CPU", "CPU 端统计全局最大更新量并决定是否停止"),
    ],
    [1500, 1800, 1300, 3100, 1660],
)

doc.add_heading("7.5 优化后性能分析", level=2)
table(
    doc,
    ["版本", "线程块", "迭代步数", "时间 / s", "吞吐 / M updates/s", "相对基础版本"],
    [
        ("基础 Jacobi global", "16 × 16", "1000", "0.220324", "4740.683223", "1.000×"),
        ("Jacobi shared tile", "16 × 16", "1000", "0.222415", "4696.112004", "0.991×"),
        ("Jacobi global 调块", "32 × 8", "1000", "0.221043", "4725.253221", "0.997×"),
        ("Red-Black GS", "16 × 16", "1000", "0.537130", "1944.564613", "0.410×"),
        ("SOR, omega=1.85", "16 × 16", "1000", "0.538247", "1940.528249", "0.409×"),
    ],
    [2000, 1100, 1200, 1200, 1900, 1960],
)
doc.add_paragraph(
    "从固定迭代吞吐看，原生 nvcc 编译后的基础 Jacobi 已经接近当前 GPU 的有效缓存/访存上限；"
    "shared-memory tile 和 32 × 8 块形状没有带来稳定加速，反而略低于基础版本。"
    "这说明本问题的简单五点 stencil 在该 GPU 和 CUDA 12.8 编译器下，显式 shared-memory 缓存未必优于硬件缓存路径。"
    "红黑 GS/SOR 每轮需要两个 kernel，固定迭代吞吐低于 Jacobi；但在收敛测试中 SOR 需要的迭代步数少得多，"
    "因此算法级优化后的端到端求解时间最短。"
)
add_figure_commands(
    doc,
    "建议插图 2：基础程序与优化版本的固定迭代性能对比",
    "建议将以下五条命令输出中的 time_sec 和 mupdates_per_sec 整理为性能柱状图，放在本段之后，用来体现“基础分析 -> 优化 -> 再分析”的过程。",
    [
        ".\\laplace_cuda.exe --nx 1024 --ny 1024 --method jacobi --max-iters 1000 --tol 0 --check-every 1000 --no-verify",
        ".\\laplace_cuda.exe --nx 1024 --ny 1024 --method jacobi-shared --max-iters 1000 --tol 0 --check-every 1000 --no-verify",
        ".\\laplace_cuda.exe --nx 1024 --ny 1024 --method jacobi --block-x 32 --block-y 8 --max-iters 1000 --tol 0 --check-every 1000 --no-verify",
        ".\\laplace_cuda.exe --nx 1024 --ny 1024 --method rbgs --max-iters 1000 --tol 0 --check-every 1000 --no-verify",
        ".\\laplace_cuda.exe --nx 1024 --ny 1024 --method sor --omega 1.85 --max-iters 1000 --tol 0 --check-every 1000 --no-verify",
    ],
)

doc.add_heading("8. 并行 IO 与 stream 异步设计", level=1)
doc.add_paragraph(
    "本机没有 MPI 运行环境，因此 CUDA 版本没有实际启动多个 MPI rank。为了满足“多个执行单元输出到同一个文件、"
    "不包含 ghost cells、顺序对应 global grid”的要求，程序实现了单进程 CUDA + 多后台写任务的并行 IO。"
    "每个后台写任务负责若干连续全局行，并用确定的文件偏移量写入同一个二进制文件。若迁移到 MPI，"
    "同样可以让每个 rank 按自己的 global row/column 偏移写到相同文件布局中。"
)
doc.add_heading("8.1 输出文件格式", level=2)
doc.add_paragraph(
    "输出文件前 4096 字节为文本头，后面是一个或多个快照。每个快照均为 row-major float64 数据，"
    "索引顺序是 j=0...ny-1、i=0...nx-1。CUDA 版本没有 ghost cells，因此写出的正好是全局物理网格；"
    "文件头中也写入 contains_ghost_cells=false。"
)
table(
    doc,
    ["字段", "含义"],
    [
        ("header_bytes=4096", "固定长度文本头，便于后续按固定偏移读取二进制数据"),
        ("nx, ny", "全局网格尺寸，包含物理边界点"),
        ("snapshots", "文件中包含的二维场快照数量"),
        ("snapshot_bytes", "单个快照字节数，等于 nx*ny*sizeof(double)"),
        ("snapshot_iterations", "每个快照对应的迭代步数"),
        ("layout=row-major", "全局顺序为 u[0,0], u[1,0], ..., u[nx-1,0], u[0,1], ..."),
        ("contains_ghost_cells=false", "输出不包含任何 halo/ghost cells"),
    ],
    [2300, 7060],
)
doc.add_heading("8.2 异步设计思路", level=2)
doc.add_paragraph(
    "程序把计算和 IO 分成两条路径：计算 kernel 在 compute_stream 上启动；输出时，AsyncFieldWriter 在 compute_stream "
    "上记录 ready event，IO stream 通过 cudaStreamWaitEvent 等待该快照对应的 kernel 完成，然后使用 cudaMemcpyAsync "
    "把 d_u 复制到页锁定 host buffer。拷贝完成后，后台 CPU 线程把不同 row band 写入同一个文件的不同 offset。"
)
add_bullet(doc, "双 pinned buffer：允许当前快照写文件时，下一次快照使用另一个 host buffer。")
add_bullet(doc, "文件内 offset 并行写：每个 IO 线程只写自己负责的全局行段，输出顺序由 seekp 偏移保证，而不是由线程完成顺序决定。")
add_bullet(doc, "读写冲突保护：Jacobi 采用 d_u/d_next 双缓冲；若后续 kernel 即将写入仍在异步输出读取的 device buffer，程序会等待该输出任务完成。")
add_bullet(doc, "RBGS/SOR 为原地更新，异步输出与后续计算的重叠空间较小；因此 IO overlap 更适合 Jacobi 这类双缓冲方法。")
doc.add_heading("8.3 IO 计时结果", level=2)
doc.add_paragraph(
    "以下测试均使用 1024 × 1024 网格、Jacobi、1000 次固定迭代、tol=0、check_every=1000。"
    "time_sec 是 compute stream 上的 kernel 计时；total_wall_sec 是包含输出等待的总 wall time。"
)
table(
    doc,
    ["场景", "快照数", "输出字节", "time_sec", "total_wall_sec", "io_wait_sec", "io_background_sec"],
    [
        ("无输出", "0", "0", "0.262284", "-", "-", "-"),
        ("最终场输出，4 IO 线程", "1", "8388608", "0.252502", "0.299881", "0.028243", "0.027921"),
        ("每 250 步输出，4 IO 线程", "4", "33554432", "0.315531", "0.343388", "0.254591", "0.254359"),
        ("每 250 步输出，1 IO 线程", "4", "33554432", "0.345139", "0.372901", "0.267283", "0.266765"),
    ],
    [2300, 900, 1400, 1100, 1300, 1200, 1160],
)
doc.add_paragraph(
    "最终场只输出 8 MB，kernel 计时基本保持在无输出同一量级，总 wall time 增加主要来自最后等待后台写文件。"
    "周期输出 4 个快照时，总输出量为 32 MB，compute time 和 wall time 都上升，说明频繁快照会与后续 kernel 争用设备到主机拷贝带宽和 host IO 资源。"
    "同样输出 4 个快照时，4 个 IO 线程的 wall time 为 0.343388 s，1 个 IO 线程为 0.372901 s，说明按全局行段并行写同一文件有一定收益。"
)
add_figure_commands(
    doc,
    "建议插图 3：异步 IO 与计算重叠效果",
    "建议将以下命令输出中的 time_sec、total_wall_sec、io_wait_sec、io_background_sec 整理为对比图，放在本节之后。",
    [
        ".\\laplace_cuda.exe --nx 1024 --ny 1024 --method jacobi --max-iters 1000 --tol 0 --check-every 1000 --no-verify",
        ".\\laplace_cuda.exe --nx 1024 --ny 1024 --method jacobi --max-iters 1000 --tol 0 --check-every 1000 --output field_final_1024.bin --io-threads 4 --no-verify",
        ".\\laplace_cuda.exe --nx 1024 --ny 1024 --method jacobi --max-iters 1000 --tol 0 --check-every 1000 --output field_every250_1024.bin --output-every 250 --io-threads 4 --no-verify",
        ".\\laplace_cuda.exe --nx 1024 --ny 1024 --method jacobi --max-iters 1000 --tol 0 --check-every 1000 --output field_every250_1thread.bin --output-every 250 --io-threads 1 --no-verify",
    ],
)
add_figure_commands(
    doc,
    "建议插图 4：输出文件 header 与 global grid 顺序检查",
    "建议运行以下命令截图，证明输出文件声明不包含 ghost cells，并且文件大小与 nx*ny*sizeof(double) 匹配。",
    [
        ".\\laplace_cuda.exe --nx 32 --ny 24 --method jacobi --max-iters 20 --tol 0 --check-every 20 --output field_test.bin --io-threads 4 --no-verify",
        "python -c \"from pathlib import Path; p=Path('field_test.bin'); print(p.stat().st_size); print(p.read_bytes()[:300].split(b'\\0',1)[0].decode())\"",
    ],
)

doc.add_heading("9. 与原 MPI 程序的关系", level=1)
doc.add_paragraph(
    "原 laplace_mpi.cpp 已实现二维进程拓扑和 ghost cell 通信。CUDA 版本不再显式通信，"
    "而是在同一 GPU 全局内存上由二维 thread grid 同时覆盖 x、y 两个方向。边界处理、解析解、"
    "收敛准则和输出格式保持一致，因此可以把 CUDA 输出与原 MPI 报告中的 128 × 128 Jacobi 结果直接核对。"
)

doc.add_heading("10. 实验环境与版本信息", level=1)
table(
    doc,
    ["项目", "配置"],
    [
        ("GPU", "NVIDIA GeForce RTX 3050 Ti Laptop GPU"),
        ("NVIDIA 驱动", "546.30，nvidia-smi 显示驱动支持 CUDA 12.3"),
        ("CUDA / nvcc", "CUDA Toolkit 12.8，nvcc release 12.8，V12.8.93"),
        ("MSVC C++ 编译器", "Microsoft C/C++ Optimizing Compiler 19.44.35227；cl.exe 位于 MSVC 14.44.35207 工具目录"),
        ("运行方式", "laplace_cuda.exe 由 nvcc 编译；laplace_cuda_nvrtc.py 作为备用 NVRTC 运行脚本"),
        ("nvcc 编译说明", "build_cuda.ps1 自动定位 Visual Studio Build Tools 并加载 cl.exe 编译环境"),
        ("语言标准", "CUDA C++，主机代码使用 C++17；nvcc 编译参数包含 -O3 -std=c++17 -arch=sm_86"),
        ("MPI 说明", "本机没有 MPI 运行环境，本次 CUDA 版本不依赖 MPI"),
    ],
    [2000, 7360],
)
add_figure_commands(
    doc,
    "建议插图 5：GPU 与 CUDA 编译环境截图",
    "建议将以下命令的终端输出截图放在实验环境表之后，用于说明本机确实使用 GPU 和 nvcc 原生 CUDA 编译。",
    [
        "nvidia-smi",
        "nvcc --version",
        "powershell -ExecutionPolicy Bypass -File .\\build_cuda.ps1",
    ],
)

doc.add_heading("11. 结论", level=1)
add_bullet(doc, "CUDA 版本已经把原程序的二维区域分解改写为二维 grid/block 并行，x、y 两个方向同时展开。")
add_bullet(doc, "Jacobi、红黑 Gauss-Seidel 和 SOR 均实现并通过解析解误差验证。")
add_bullet(doc, "性能优化遵循“基础分析 -> 优化 -> 再分析”：固定迭代测试显示 shared memory 和块形状调优在本机原生编译下收益有限。")
add_bullet(doc, "新增并行 IO 将二维场按 global grid 行主序写入同一文件，不含 ghost cells，并使用 stream、event、pinned buffer 和后台多线程尝试重叠计算与 IO。")
add_bullet(doc, "算法级 SOR 虽然单步吞吐较低，但收敛步数大幅减少，是本问题端到端求解最快的方法。")

doc.save(OUTPUT)
print(OUTPUT)
