import csv
import shutil
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


ROOT = Path(__file__).resolve().parents[1]
MULTIGPU = ROOT / "multiGPU"
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"


def read_rows(path):
    with path.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    for row in rows:
        for key, value in list(row.items()):
            try:
                row[key] = float(value) if any(ch in value for ch in ".eE") else int(value)
            except (TypeError, ValueError):
                pass
    return rows


def write_csv(path, rows):
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def font(size, bold=False):
    candidates = [
        "C:/Windows/Fonts/msyhbd.ttc" if bold else "C:/Windows/Fonts/msyh.ttc",
        "C:/Windows/Fonts/arialbd.ttf" if bold else "C:/Windows/Fonts/arial.ttf",
    ]
    for candidate in candidates:
        if candidate and Path(candidate).exists():
            return ImageFont.truetype(candidate, size)
    return ImageFont.load_default()


def draw_png(path, title, labels, bars, line, note, bar_fmt="{:.2f}"):
    width, height = 1290, 690
    left, right, top, bottom = 108, 105, 82, 123
    plot_w = width - left - right
    plot_h = height - top - bottom
    max_bar = max(max(bars) * 1.18, 1.0)
    max_line = max(max(line) * 1.18, 1.0)
    step = plot_w / max(len(labels), 1)
    bar_w = min(180, step * 0.48)
    img = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(img)
    title_font = font(27, True)
    text_font = font(18)
    small = font(17)
    draw.text(((width - draw.textlength(title, font=title_font)) / 2, 24), title, fill="#172033", font=title_font)
    for k in range(6):
        y = top + plot_h * k / 5
        value = max_bar * (1 - k / 5)
        draw.line((left, y, width - right, y), fill="#D8DEE8")
        draw.text((left - 58, y - 10), f"{value:.2f}", fill="#5B677A", font=small)
    draw.line((left, top, left, top + plot_h), fill="#5B677A", width=2)
    draw.line((left, top + plot_h, width - right, top + plot_h), fill="#5B677A", width=2)
    pts = []
    for i, (label, bar, ln) in enumerate(zip(labels, bars, line)):
        x = left + step * i + step / 2
        h = plot_h * bar / max_bar
        y = top + plot_h - h
        draw.rectangle((x - bar_w / 2, y, x + bar_w / 2, top + plot_h), fill="#2E74B5")
        btxt = bar_fmt.format(bar)
        draw.text((x - draw.textlength(btxt, font=small) / 2, y - 26), btxt, fill="#5B677A", font=small)
        draw.text((x - draw.textlength(label, font=text_font) / 2, top + plot_h + 22), label, fill="#5B677A", font=text_font)
        pts.append((x, top + plot_h - plot_h * ln / max_line, ln))
    for a, b in zip(pts, pts[1:]):
        draw.line((a[0], a[1], b[0], b[1]), fill="#C0504D", width=4)
    for x, y, ln in pts:
        draw.ellipse((x - 6, y - 6, x + 6, y + 6), fill="#C0504D")
        txt = f"{ln:.2f}"
        draw.text((x - draw.textlength(txt, font=small) / 2, y - 33), txt, fill="#5B677A", font=small)
    draw.text((left, height - 45), note, fill="#5B677A", font=small)
    img.save(path)


def draw_svg(path, title, labels, bars, line, note, bar_fmt="{:.2f}"):
    width, height = 860, 460
    left, right, top, bottom = 72, 70, 55, 82
    plot_w = width - left - right
    plot_h = height - top - bottom
    max_bar = max(max(bars) * 1.18, 1.0)
    max_line = max(max(line) * 1.18, 1.0)
    step = plot_w / max(len(labels), 1)
    bar_w = min(120, step * 0.48)
    out = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<style>text{font-family:Arial,SimSun,sans-serif;font-size:13px;fill:#172033}.title{font-size:18px;font-weight:700}.axis{stroke:#5B677A;stroke-width:1}.grid{stroke:#D8DEE8;stroke-width:1}.bar{fill:#2E74B5}.line{fill:none;stroke:#C0504D;stroke-width:2.5}.dot{fill:#C0504D}.muted{fill:#5B677A;font-size:12px}</style>',
        f'<text x="{width/2}" y="28" text-anchor="middle" class="title">{title}</text>',
    ]
    for k in range(6):
        y = top + plot_h * k / 5
        value = max_bar * (1 - k / 5)
        out.append(f'<line x1="{left}" y1="{y:.1f}" x2="{width-right}" y2="{y:.1f}" class="grid"/>')
        out.append(f'<text x="{left-8}" y="{y+4:.1f}" text-anchor="end" class="muted">{value:.2f}</text>')
    out.append(f'<line x1="{left}" y1="{top}" x2="{left}" y2="{top+plot_h}" class="axis"/>')
    out.append(f'<line x1="{left}" y1="{top+plot_h}" x2="{width-right}" y2="{top+plot_h}" class="axis"/>')
    pts = []
    for i, (label, bar, ln) in enumerate(zip(labels, bars, line)):
        x = left + step * i + step / 2
        h = plot_h * bar / max_bar
        y = top + plot_h - h
        out.append(f'<rect x="{x-bar_w/2:.1f}" y="{y:.1f}" width="{bar_w:.1f}" height="{h:.1f}" class="bar"/>')
        out.append(f'<text x="{x:.1f}" y="{top+plot_h+24}" text-anchor="middle" class="muted">{label}</text>')
        out.append(f'<text x="{x:.1f}" y="{y-7:.1f}" text-anchor="middle" class="muted">{bar_fmt.format(bar)}</text>')
        pts.append((x, top + plot_h - plot_h * ln / max_line, ln))
    out.append('<polyline class="line" points="' + " ".join(f"{x:.1f},{y:.1f}" for x, y, _ in pts) + '"/>')
    for x, y, ln in pts:
        out.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="4" class="dot"/>')
        out.append(f'<text x="{x:.1f}" y="{y-11:.1f}" text-anchor="middle" class="muted">{ln:.2f}</text>')
    out.append(f'<text x="{left}" y="{height-22}" class="muted">{note}</text>')
    out.append("</svg>\n")
    path.write_text("\n".join(out), encoding="utf-8")


def main():
    RESULTS.mkdir(exist_ok=True)
    FIGURES.mkdir(exist_ok=True)
    strong = read_rows(MULTIGPU / "multigpu_strong_scaling.csv")
    weak = read_rows(MULTIGPU / "multigpu_weak_scaling.csv")
    for name, rows in [("strong_scaling.csv", strong), ("weak_scaling.csv", weak),
                       ("multigpu_strong_scaling.csv", strong), ("multigpu_weak_scaling.csv", weak)]:
        write_csv(RESULTS / name, rows)
    logs = sorted(MULTIGPU.glob("multigpu_raw_*.log"))
    if logs:
        shutil.copyfile(logs[-1], RESULTS / logs[-1].name)

    labels = [f"{r['ranks']} GPU" for r in strong]
    draw_png(FIGURES / "strong_scaling.png", "Strong scaling: fixed 4096x4096 grid on A800",
             labels, [r["speedup"] for r in strong], [r["parallel_efficiency"] for r in strong],
             "blue bars: speedup vs 1 GPU; red line: parallel efficiency")
    draw_svg(FIGURES / "strong_scaling.svg", "Strong scaling: fixed 4096x4096 grid on A800",
             labels, [r["speedup"] for r in strong], [r["parallel_efficiency"] for r in strong],
             "blue bars: speedup vs 1 GPU; red line: parallel efficiency")

    labels = [f"{r['ranks']} GPU" for r in weak]
    draw_png(FIGURES / "weak_scaling.png", "Weak scaling: fixed 4094 interior rows per GPU",
             labels, [r["mupdates_per_sec"] / 1000 for r in weak], [r["throughput_efficiency"] for r in weak],
             "blue bars: G updates/s; red line: throughput efficiency", "{:.1f}")
    draw_svg(FIGURES / "weak_scaling.svg", "Weak scaling: fixed 4094 interior rows per GPU",
             labels, [r["mupdates_per_sec"] / 1000 for r in weak], [r["throughput_efficiency"] for r in weak],
             "blue bars: G updates/s; red line: throughput efficiency", "{:.1f}")

    shutil.copyfile(FIGURES / "strong_scaling.png", FIGURES / "multigpu_strong_scaling.png")
    shutil.copyfile(FIGURES / "strong_scaling.svg", FIGURES / "multigpu_strong_scaling.svg")
    shutil.copyfile(FIGURES / "weak_scaling.png", FIGURES / "multigpu_weak_scaling.png")
    shutil.copyfile(FIGURES / "weak_scaling.svg", FIGURES / "multigpu_weak_scaling.svg")
    print("synced multiGPU results")


if __name__ == "__main__":
    main()
