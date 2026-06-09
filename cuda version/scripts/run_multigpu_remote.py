import csv
import math
import posixpath
import shlex
import time
from pathlib import Path

import paramiko


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"
SERVER_INFO = ROOT / "multiGPU" / "服务器信息.txt"


def read_server_info():
    text = SERVER_INFO.read_text(encoding="utf-8")
    info = {}
    for line in text.splitlines():
        if "：" in line:
            key, value = line.split("：", 1)
            info[key.strip()] = value.strip()
    return info


def connect():
    info = read_server_info()
    client = paramiko.SSHClient()
    client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    client.connect(
        hostname=info["ip地址"],
        port=int(info["端口"]),
        username=info["用户名"],
        password=info["密码"],
        timeout=20,
        banner_timeout=20,
        auth_timeout=20,
    )
    return client, info


def run_ssh(client, cmd, timeout=3600):
    stdin, stdout, stderr = client.exec_command(cmd, timeout=timeout)
    out = stdout.read().decode("utf-8", errors="replace")
    err = stderr.read().decode("utf-8", errors="replace")
    rc = stdout.channel.recv_exit_status()
    if rc != 0:
        raise RuntimeError(f"remote command failed with rc={rc}\nCMD:\n{cmd}\nSTDOUT:\n{out}\nSTDERR:\n{err}")
    return out, err


def parse_value(value):
    value = value.strip().strip('"')
    try:
        if value.lower() == "nan":
            return math.nan
        if any(ch in value for ch in ".eE"):
            return float(value)
        return int(value)
    except ValueError:
        return value


def parse_output_line(line):
    row = {}
    for part in line.strip().split(","):
        if "=" not in part:
            continue
        key, value = part.split("=", 1)
        row[key] = parse_value(value)
    return row


def write_csv(path, rows):
    if not rows:
        return
    fields = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def svg_header(width, height):
    return [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<style>text{font-family:Arial,SimSun,sans-serif;font-size:13px;fill:#172033}.title{font-size:18px;font-weight:700}.axis{stroke:#5B677A;stroke-width:1}.grid{stroke:#D8DEE8;stroke-width:1}.bar{fill:#2E74B5}.line{fill:none;stroke:#C0504D;stroke-width:2.5}.dot{fill:#C0504D}.muted{fill:#5B677A;font-size:12px}</style>',
    ]


def save_bar_line_svg(path, title, labels, bars, line, note):
    width, height = 860, 460
    left, right, top, bottom = 70, 70, 55, 80
    plot_w = width - left - right
    plot_h = height - top - bottom
    max_bar = max(bars) * 1.15 if bars else 1.0
    max_line = max(line) * 1.15 if line else 1.0
    step = plot_w / max(len(labels), 1)
    bar_w = step * 0.5
    lines = svg_header(width, height)
    lines.append(f'<text x="{width / 2}" y="28" text-anchor="middle" class="title">{title}</text>')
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
    lines.append(f'<text x="{left}" y="{height-20}" class="muted">{note}</text>')
    lines.append("</svg>\n")
    path.write_text("\n".join(lines), encoding="utf-8")


def make_remote_script(strong_n, weak_nx, weak_local_y, iters):
    ranks = "1 2 4"
    return f"""#!/usr/bin/env bash
set -euo pipefail

echo "== environment =="
hostname
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader
nvcc --version | tail -n 1
mpirun --version | head -n 1

echo "== compile =="
if nvcc -O3 -std=c++17 -ccbin mpicxx -o laplace_mpi_cuda laplace_mpi_cuda.cu; then
  echo "compile_method=nvcc_ccbin_mpicxx"
else
  MPI_COMPILE="$(mpicxx --showme:compile 2>/dev/null || true)"
  MPI_LINK="$(mpicxx --showme:link 2>/dev/null || true)"
  nvcc -O3 -std=c++17 $MPI_COMPILE -o laplace_mpi_cuda laplace_mpi_cuda.cu $MPI_LINK
  echo "compile_method=nvcc_mpi_flags"
fi

echo "== strong scaling =="
for p in {ranks}; do
  out=$(mpirun -np "$p" --bind-to none ./laplace_mpi_cuda --nx {strong_n} --ny {strong_n} --max-iters {iters} --tol 0 --check-every {iters} --no-verify)
  echo "scaling=strong,$out"
done

echo "== weak scaling =="
for p in {ranks}; do
  ny=$(( {weak_local_y} * p + 2 ))
  out=$(mpirun -np "$p" --bind-to none ./laplace_mpi_cuda --nx {weak_nx} --ny "$ny" --max-iters {iters} --tol 0 --check-every {iters} --no-verify)
  echo "scaling=weak,weak_local_y={weak_local_y},$out"
done
"""


def enrich_rows(rows):
    strong = [row for row in rows if row.get("scaling") == "strong"]
    weak = [row for row in rows if row.get("scaling") == "weak"]
    strong.sort(key=lambda row: int(row["ranks"]))
    weak.sort(key=lambda row: int(row["ranks"]))

    if strong:
        base_time = float(strong[0]["time_sec"])
        for row in strong:
            ranks = int(row["ranks"])
            row["speedup"] = base_time / float(row["time_sec"])
            row["parallel_efficiency"] = row["speedup"] / ranks

    if weak:
        base_time = float(weak[0]["time_sec"])
        base_throughput = float(weak[0]["mupdates_per_sec"])
        for row in weak:
            ranks = int(row["ranks"])
            row["time_efficiency"] = base_time / float(row["time_sec"])
            row["throughput_efficiency"] = float(row["mupdates_per_sec"]) / (base_throughput * ranks)

    return strong, weak


def write_outputs(strong, weak, raw):
    RESULTS.mkdir(exist_ok=True)
    FIGURES.mkdir(exist_ok=True)
    (RESULTS / "multigpu_remote_raw.log").write_text(raw, encoding="utf-8")
    write_csv(RESULTS / "multigpu_strong_scaling.csv", strong)
    write_csv(RESULTS / "multigpu_weak_scaling.csv", weak)

    if strong:
        save_bar_line_svg(
            FIGURES / "multigpu_strong_scaling.svg",
            "Multi-GPU strong scaling: fixed global grid",
            [f"{row['ranks']} GPU" for row in strong],
            [row["speedup"] for row in strong],
            [row["parallel_efficiency"] for row in strong],
            "blue bars: speedup vs 1 GPU; red line: parallel efficiency",
        )
    if weak:
        save_bar_line_svg(
            FIGURES / "multigpu_weak_scaling.svg",
            "Multi-GPU weak scaling: fixed rows per GPU",
            [f"{row['ranks']} GPU" for row in weak],
            [row["mupdates_per_sec"] for row in weak],
            [row["throughput_efficiency"] for row in weak],
            "blue bars: total M updates/s; red line: throughput efficiency",
        )


def main():
    strong_n = 4096
    weak_nx = 4096
    weak_local_y = 4094
    iters = 500

    client, info = connect()
    stamp = time.strftime("%Y%m%d_%H%M%S")
    remote_dir = posixpath.join(info["数据盘路径"], f"hm3_multigpu_{stamp}")
    run_ssh(client, f"mkdir -p {shlex.quote(remote_dir)}", timeout=60)

    sftp = client.open_sftp()
    sftp.put(str(ROOT / "laplace_mpi_cuda.cu"), posixpath.join(remote_dir, "laplace_mpi_cuda.cu"))
    remote_script = posixpath.join(remote_dir, "run_multigpu.sh")
    with sftp.file(remote_script, "w") as f:
        f.write(make_remote_script(strong_n, weak_nx, weak_local_y, iters))
    sftp.chmod(remote_script, 0o755)
    sftp.close()

    out, err = run_ssh(client, f"cd {shlex.quote(remote_dir)} && ./run_multigpu.sh", timeout=7200)
    client.close()

    raw = out + ("\nSTDERR:\n" + err if err else "")
    rows = [parse_output_line(line) for line in out.splitlines() if line.startswith("scaling=")]
    strong, weak = enrich_rows(rows)
    write_outputs(strong, weak, raw)

    print(f"remote_dir={remote_dir}")
    print(f"strong_rows={len(strong)} weak_rows={len(weak)}")
    print(f"wrote={RESULTS / 'multigpu_strong_scaling.csv'}")
    print(f"wrote={RESULTS / 'multigpu_weak_scaling.csv'}")
    if err:
        print("remote_stderr:")
        print(err)


if __name__ == "__main__":
    main()
