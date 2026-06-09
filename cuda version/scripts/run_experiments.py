import csv
import math
import os
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
EXE = ROOT / "laplace_cuda.exe"
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"
OUTPUTS = ROOT / "outputs"


def run_case(name, args):
    cmd = [str(EXE)] + args
    proc = subprocess.run(cmd, cwd=ROOT, text=True, capture_output=True)
    if proc.returncode != 0:
        raise RuntimeError(f"{name} failed\nCMD: {' '.join(cmd)}\n{proc.stderr}")
    row = parse_output(proc.stdout.strip())
    row["case"] = name
    row["cmd"] = " ".join([".\\laplace_cuda.exe"] + args)
    return row


def parse_output(text):
    row = {}
    for part in text.split(","):
        if "=" not in part:
            continue
        key, value = part.split("=", 1)
        value = value.strip().strip('"')
        try:
            if value.lower() == "nan":
                row[key] = math.nan
            elif any(ch in value for ch in ".eE"):
                row[key] = float(value)
            else:
                row[key] = int(value)
        except ValueError:
            row[key] = value
    return row


def write_csv(path, rows):
    if not rows:
        return
    fields = []
    for row in rows:
        for key in row.keys():
            if key not in fields:
                fields.append(key)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def svg_header(width, height):
    return [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<style>text{font-family:Arial,SimSun,sans-serif;font-size:13px;fill:#172033}.title{font-size:18px;font-weight:700}.axis{stroke:#5B677A;stroke-width:1}.grid{stroke:#D8DEE8;stroke-width:1}.bar{fill:#2E74B5}.bar2{fill:#70AD47}.line{fill:none;stroke:#C0504D;stroke-width:2.5}.dot{fill:#C0504D}.muted{fill:#5B677A;font-size:12px}</style>',
    ]


def save_svg(path, lines):
    path.write_text("\n".join(lines + ["</svg>\n"]), encoding="utf-8")


def bar_line_chart(path, title, labels, bars, line, y1_label, y2_label):
    width, height = 860, 460
    left, right, top, bottom = 70, 70, 55, 80
    plot_w = width - left - right
    plot_h = height - top - bottom
    max_bar = max(bars) * 1.15 if bars else 1
    max_line = max(line) * 1.15 if line else 1
    n = len(labels)
    step = plot_w / max(n, 1)
    bar_w = step * 0.5
    lines = svg_header(width, height)
    lines.append(f'<text x="{width/2}" y="28" text-anchor="middle" class="title">{title}</text>')
    for k in range(6):
        y = top + plot_h * k / 5
        val = max_bar * (1 - k / 5)
        lines.append(f'<line x1="{left}" y1="{y:.1f}" x2="{width-right}" y2="{y:.1f}" class="grid"/>')
        lines.append(f'<text x="{left-8}" y="{y+4:.1f}" text-anchor="end" class="muted">{val:.2f}</text>')
    lines.append(f'<line x1="{left}" y1="{top}" x2="{left}" y2="{top+plot_h}" class="axis"/>')
    lines.append(f'<line x1="{left}" y1="{top+plot_h}" x2="{width-right}" y2="{top+plot_h}" class="axis"/>')
    pts = []
    for i, (label, bar, ln) in enumerate(zip(labels, bars, line)):
        x = left + step * i + step / 2
        h = plot_h * bar / max_bar
        y = top + plot_h - h
        lines.append(f'<rect x="{x-bar_w/2:.1f}" y="{y:.1f}" width="{bar_w:.1f}" height="{h:.1f}" class="bar"/>')
        lines.append(f'<text x="{x:.1f}" y="{top+plot_h+24}" text-anchor="middle" class="muted">{label}</text>')
        lines.append(f'<text x="{x:.1f}" y="{y-6:.1f}" text-anchor="middle" class="muted">{bar:.2f}</text>')
        ly = top + plot_h - plot_h * ln / max_line
        pts.append((x, ly, ln))
    if pts:
        lines.append('<polyline class="line" points="' + " ".join(f"{x:.1f},{y:.1f}" for x, y, _ in pts) + '"/>')
        for x, y, ln in pts:
            lines.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="4" class="dot"/>')
            lines.append(f'<text x="{x:.1f}" y="{y-10:.1f}" text-anchor="middle" class="muted">{ln:.2f}</text>')
    lines.append(f'<text x="{left}" y="{height-20}" class="muted">{y1_label}; red line: {y2_label}</text>')
    save_svg(path, lines)


def simple_bar_chart(path, title, labels, values, ylabel):
    width, height = 820, 420
    left, right, top, bottom = 70, 30, 55, 85
    plot_w = width - left - right
    plot_h = height - top - bottom
    max_val = max(values) * 1.18 if values else 1
    step = plot_w / max(len(labels), 1)
    bar_w = step * 0.55
    lines = svg_header(width, height)
    lines.append(f'<text x="{width/2}" y="28" text-anchor="middle" class="title">{title}</text>')
    for k in range(6):
        y = top + plot_h * k / 5
        val = max_val * (1 - k / 5)
        lines.append(f'<line x1="{left}" y1="{y:.1f}" x2="{width-right}" y2="{y:.1f}" class="grid"/>')
        lines.append(f'<text x="{left-8}" y="{y+4:.1f}" text-anchor="end" class="muted">{val:.3f}</text>')
    lines.append(f'<line x1="{left}" y1="{top}" x2="{left}" y2="{top+plot_h}" class="axis"/>')
    lines.append(f'<line x1="{left}" y1="{top+plot_h}" x2="{width-right}" y2="{top+plot_h}" class="axis"/>')
    for i, (label, value) in enumerate(zip(labels, values)):
        x = left + step * i + step / 2
        h = plot_h * value / max_val
        y = top + plot_h - h
        lines.append(f'<rect x="{x-bar_w/2:.1f}" y="{y:.1f}" width="{bar_w:.1f}" height="{h:.1f}" class="bar2"/>')
        lines.append(f'<text x="{x:.1f}" y="{top+plot_h+22}" text-anchor="middle" class="muted">{label}</text>')
        lines.append(f'<text x="{x:.1f}" y="{y-6:.1f}" text-anchor="middle" class="muted">{value:.3f}</text>')
    lines.append(f'<text x="{left}" y="{height-20}" class="muted">{ylabel}</text>')
    save_svg(path, lines)


def heatmap_workload(path, nx=1031, ny=779, bx=16, by=16):
    interior_x, interior_y = nx - 2, ny - 2
    gx = math.ceil(interior_x / bx)
    gy = math.ceil(interior_y / by)
    values = []
    for j in range(gy):
        row = []
        for i in range(gx):
            w = min(bx, interior_x - i * bx)
            h = min(by, interior_y - j * by)
            row.append(max(0, w) * max(0, h))
        values.append(row)
    max_v = bx * by
    width, height = 900, 620
    left, top = 70, 60
    cell = min((width - 120) / gx, (height - 130) / gy)
    lines = svg_header(width, height)
    lines.append(f'<text x="{width/2}" y="28" text-anchor="middle" class="title">工作负载分布图：nx={nx}, ny={ny}, block={bx}x{by}</text>')
    for j, row in enumerate(values):
        for i, val in enumerate(row):
            ratio = val / max_v
            r = int(240 - 120 * ratio)
            g = int(246 - 90 * ratio)
            b = int(255 - 190 * ratio)
            x = left + i * cell
            y = top + j * cell
            lines.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{cell+0.2:.1f}" height="{cell+0.2:.1f}" fill="rgb({r},{g},{b})"/>')
    lines.append(f'<text x="{left}" y="{height-45}" class="muted">每个小格代表一个 CUDA block，颜色越深表示负责的 interior grid points 越多。</text>')
    lines.append(f'<text x="{left}" y="{height-25}" class="muted">满载 block={max_v} 点；边缘 block 由于全局网格不能整除 block 形状而工作量较少。</text>')
    save_svg(path, lines)
    return {
        "nx": nx,
        "ny": ny,
        "block_x": bx,
        "block_y": by,
        "grid_x": gx,
        "grid_y": gy,
        "blocks": gx * gy,
        "min_points": min(min(row) for row in values),
        "max_points": max_v,
        "avg_points": sum(sum(row) for row in values) / (gx * gy),
    }


def main():
    if not EXE.exists():
        raise SystemExit(f"{EXE} not found. Run build_cuda.ps1 first.")
    RESULTS.mkdir(exist_ok=True)
    FIGURES.mkdir(exist_ok=True)
    OUTPUTS.mkdir(exist_ok=True)

    profile = [
        run_case("prof_jacobi", ["--nx", "1024", "--ny", "1024", "--method", "jacobi", "--max-iters", "1000", "--tol", "0", "--check-every", "1000", "--no-verify"]),
        run_case("prof_jacobi_shared", ["--nx", "1024", "--ny", "1024", "--method", "jacobi-shared", "--max-iters", "1000", "--tol", "0", "--check-every", "1000", "--no-verify"]),
        run_case("prof_rbgs", ["--nx", "1024", "--ny", "1024", "--method", "rbgs", "--max-iters", "1000", "--tol", "0", "--check-every", "1000", "--no-verify"]),
        run_case("prof_sor", ["--nx", "1024", "--ny", "1024", "--method", "sor", "--omega", "1.85", "--max-iters", "1000", "--tol", "0", "--check-every", "1000", "--no-verify"]),
    ]
    write_csv(RESULTS / "profiler_summary.csv", profile)
    simple_bar_chart(FIGURES / "profiler_kernel_time.svg", "Profiler 摘要：固定 1000 步 kernel 时间", [r["method"] for r in profile], [r["time_sec"] for r in profile], "time_sec, lower is better")

    strong_configs = [("8x8", "8", "8"), ("16x8", "16", "8"), ("16x16", "16", "16"), ("32x8", "32", "8"), ("32x16", "32", "16")]
    strong = []
    for label, bx, by in strong_configs:
        row = run_case(f"strong_{label}", ["--nx", "1024", "--ny", "1024", "--method", "jacobi", "--block-x", bx, "--block-y", by, "--max-iters", "1000", "--tol", "0", "--check-every", "1000", "--no-verify"])
        row["config"] = label
        row["threads_per_block"] = int(bx) * int(by)
        strong.append(row)
    base_time = strong[0]["time_sec"]
    base_threads = strong[0]["threads_per_block"]
    for row in strong:
        row["speedup"] = base_time / row["time_sec"]
        row["efficiency"] = row["speedup"] / (row["threads_per_block"] / base_threads)
    write_csv(RESULTS / "strong_scaling.csv", strong)
    bar_line_chart(FIGURES / "strong_scaling.svg", "Strong scaling：固定 1024x1024，改变 CUDA block 并行粒度", [r["config"] for r in strong], [r["speedup"] for r in strong], [r["efficiency"] for r in strong], "blue bars: speedup vs 8x8", "efficiency")

    weak_sizes = [512, 724, 1024, 1448, 2048]
    weak = []
    for n in weak_sizes:
        row = run_case(f"weak_{n}", ["--nx", str(n), "--ny", str(n), "--method", "jacobi", "--max-iters", "500", "--tol", "0", "--check-every", "500", "--no-verify"])
        row["grid"] = f"{n}x{n}"
        row["interior_points"] = (n - 2) * (n - 2)
        weak.append(row)
    base_throughput = weak[0]["mupdates_per_sec"]
    for row in weak:
        row["throughput_efficiency"] = row["mupdates_per_sec"] / base_throughput
    write_csv(RESULTS / "weak_scaling.csv", weak)
    bar_line_chart(FIGURES / "weak_scaling.svg", "Weak scaling：增大全局网格，观察吞吐保持能力", [r["grid"] for r in weak], [r["mupdates_per_sec"] for r in weak], [r["throughput_efficiency"] for r in weak], "blue bars: M updates/s", "throughput efficiency")
    simple_bar_chart(
        FIGURES / "efficiency_summary.svg",
        "效率图：strong efficiency 与 weak throughput efficiency",
        [f"S {r['config']}" for r in strong] + [f"W {r['grid']}" for r in weak],
        [r["efficiency"] for r in strong] + [r["throughput_efficiency"] for r in weak],
        "efficiency, baseline=1.0",
    )

    io_rows = [
        run_case("io_none", ["--nx", "1024", "--ny", "1024", "--method", "jacobi", "--max-iters", "1000", "--tol", "0", "--check-every", "1000", "--no-verify"]),
        run_case("io_final_4threads", ["--nx", "1024", "--ny", "1024", "--method", "jacobi", "--max-iters", "1000", "--tol", "0", "--check-every", "1000", "--output", "outputs\\field_final_1024.bin", "--io-threads", "4", "--no-verify"]),
        run_case("io_every250_4threads", ["--nx", "1024", "--ny", "1024", "--method", "jacobi", "--max-iters", "1000", "--tol", "0", "--check-every", "1000", "--output", "outputs\\field_every250_1024.bin", "--output-every", "250", "--io-threads", "4", "--no-verify"]),
        run_case("io_every250_1thread", ["--nx", "1024", "--ny", "1024", "--method", "jacobi", "--max-iters", "1000", "--tol", "0", "--check-every", "1000", "--output", "outputs\\field_every250_1thread.bin", "--output-every", "250", "--io-threads", "1", "--no-verify"]),
    ]
    write_csv(RESULTS / "io_overlap.csv", io_rows)
    simple_bar_chart(FIGURES / "io_overlap.svg", "异步 IO：total wall time 对比", [r["case"].replace("io_", "") for r in io_rows], [r.get("total_wall_sec", r["time_sec"]) for r in io_rows], "seconds, lower is better")

    workload = heatmap_workload(FIGURES / "workload_distribution.svg")
    write_csv(RESULTS / "workload_distribution.csv", [workload])

    summary = {
        "profile_rows": len(profile),
        "strong_rows": len(strong),
        "weak_rows": len(weak),
        "io_rows": len(io_rows),
        "figures_dir": str(FIGURES),
        "results_dir": str(RESULTS),
    }
    write_csv(RESULTS / "experiment_manifest.csv", [summary])
    print("Generated experiment CSVs in", RESULTS)
    print("Generated SVG figures in", FIGURES)


if __name__ == "__main__":
    main()
