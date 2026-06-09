import argparse
import math
import struct
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


HEADER_BYTES = 4096


def parse_header(raw):
    text = raw[:HEADER_BYTES].split(b"\0", 1)[0].decode("utf-8")
    meta = {}
    for line in text.splitlines():
        if "=" in line:
            key, value = line.split("=", 1)
            meta[key.strip()] = value.strip()
    return text, meta


def read_field(path, snapshot=-1):
    data = path.read_bytes()
    header, meta = parse_header(data)
    nx = int(meta["nx"])
    ny = int(meta["ny"])
    snapshots = int(meta["snapshots"])
    snapshot_bytes = int(meta["snapshot_bytes"])
    if snapshot < 0:
        snapshot = snapshots + snapshot
    if snapshot < 0 or snapshot >= snapshots:
        raise ValueError(f"snapshot index {snapshot} out of range for {snapshots} snapshots")
    start = HEADER_BYTES + snapshot * snapshot_bytes
    count = nx * ny
    values = struct.unpack_from(f"<{count}d", data, start)
    return header, meta, nx, ny, values


def lerp(a, b, t):
    return a + (b - a) * t


def colormap(value, lo, hi):
    if hi <= lo:
        t = 0.0
    else:
        t = max(0.0, min(1.0, (value - lo) / (hi - lo)))
    stops = [
        (0.00, (43, 55, 136)),
        (0.25, (40, 125, 184)),
        (0.50, (70, 190, 176)),
        (0.75, (245, 210, 80)),
        (1.00, (165, 40, 40)),
    ]
    for (a_t, a_rgb), (b_t, b_rgb) in zip(stops, stops[1:]):
        if t <= b_t:
            local = (t - a_t) / (b_t - a_t)
            return tuple(int(lerp(a_rgb[i], b_rgb[i], local)) for i in range(3))
    return stops[-1][1]


def load_font(size, bold=False):
    candidates = [
        "C:/Windows/Fonts/msyhbd.ttc" if bold else "C:/Windows/Fonts/msyh.ttc",
        "C:/Windows/Fonts/arialbd.ttf" if bold else "C:/Windows/Fonts/arial.ttf",
    ]
    for candidate in candidates:
        if candidate and Path(candidate).exists():
            return ImageFont.truetype(candidate, size)
    return ImageFont.load_default()


def make_heat_image(nx, ny, values, lo, hi):
    image = Image.new("RGB", (nx, ny))
    pixels = []
    for out_j in range(ny):
        src_j = ny - 1 - out_j
        row = values[src_j * nx : (src_j + 1) * nx]
        pixels.extend(colormap(v, lo, hi) for v in row)
    image.putdata(pixels)
    return image


def draw_colorbar(draw, x0, y0, width, height, lo, hi, font):
    for y in range(height):
        t = 1.0 - y / max(1, height - 1)
        color = colormap(lo + t * (hi - lo), lo, hi)
        draw.rectangle((x0, y0 + y, x0 + width, y0 + y), fill=color)
    draw.rectangle((x0, y0, x0 + width, y0 + height), outline="#36445A", width=1)
    for k in range(6):
        t = k / 5
        y = y0 + height - t * height
        value = lo + t * (hi - lo)
        draw.line((x0 + width, y, x0 + width + 6, y), fill="#36445A", width=1)
        draw.text((x0 + width + 10, y - 9), f"{value:.2f}", fill="#172033", font=font)


def add_contours(draw, plot_x, plot_y, plot_w, plot_h, nx, ny, values, levels):
    def point(i, j):
        return plot_x + i * plot_w / (nx - 1), plot_y + (ny - 1 - j) * plot_h / (ny - 1)

    for level in levels:
        for j in range(ny - 1):
            for i in range(nx - 1):
                corners = [
                    values[j * nx + i],
                    values[j * nx + i + 1],
                    values[(j + 1) * nx + i + 1],
                    values[(j + 1) * nx + i],
                ]
                pts = []
                edges = [
                    ((i, j), (i + 1, j), corners[0], corners[1]),
                    ((i + 1, j), (i + 1, j + 1), corners[1], corners[2]),
                    ((i + 1, j + 1), (i, j + 1), corners[2], corners[3]),
                    ((i, j + 1), (i, j), corners[3], corners[0]),
                ]
                for a, b, va, vb in edges:
                    if (va - level) * (vb - level) <= 0 and va != vb:
                        t = (level - va) / (vb - va)
                        gx = a[0] + t * (b[0] - a[0])
                        gy = a[1] + t * (b[1] - a[1])
                        pts.append(point(gx, gy))
                if len(pts) == 2:
                    draw.line((pts[0], pts[1]), fill=(255, 255, 255, 150), width=1)
                elif len(pts) == 4:
                    draw.line((pts[0], pts[1]), fill=(255, 255, 255, 150), width=1)
                    draw.line((pts[2], pts[3]), fill=(255, 255, 255, 150), width=1)


def render(path, output, title):
    header, meta, nx, ny, values = read_field(path)
    lo = min(values)
    hi = max(values)
    width, height = 1040, 860
    plot_x, plot_y, plot_w, plot_h = 95, 105, 650, 650
    img = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(img, "RGBA")
    title_font = load_font(28, bold=True)
    font = load_font(18)
    small = load_font(16)

    draw.text((plot_x, 34), title, fill="#172033", font=title_font)
    subtitle = f"nx={nx}, ny={ny}, snapshot_iterations={meta.get('snapshot_iterations', '-')}, min={lo:.4e}, max={hi:.4e}"
    draw.text((plot_x, 72), subtitle, fill="#5B677A", font=small)

    heat = make_heat_image(nx, ny, values, lo, hi).resize((plot_w, plot_h), Image.Resampling.BICUBIC)
    img.paste(heat, (plot_x, plot_y))
    draw = ImageDraw.Draw(img, "RGBA")
    levels = [lo + (hi - lo) * k / 10 for k in range(1, 10)]
    add_contours(draw, plot_x, plot_y, plot_w, plot_h, nx, ny, values, levels)
    draw.rectangle((plot_x, plot_y, plot_x + plot_w, plot_y + plot_h), outline="#36445A", width=2)

    # Axes and labels.
    for k in range(6):
        x = plot_x + plot_w * k / 5
        y = plot_y + plot_h * k / 5
        draw.line((x, plot_y + plot_h, x, plot_y + plot_h + 7), fill="#36445A", width=1)
        draw.line((plot_x - 7, y, plot_x, y), fill="#36445A", width=1)
        draw.text((x - 12, plot_y + plot_h + 12), f"{k/5:.1f}", fill="#172033", font=small)
        draw.text((plot_x - 47, plot_y + plot_h - plot_h * k / 5 - 9), f"{k/5:.1f}", fill="#172033", font=small)
    draw.text((plot_x + plot_w / 2 - 8, plot_y + plot_h + 44), "x", fill="#172033", font=font)
    draw.text((plot_x - 60, plot_y + plot_h / 2 - 10), "y", fill="#172033", font=font)

    draw_colorbar(draw, 800, plot_y, 34, plot_h, lo, hi, small)
    draw.text((792, plot_y + plot_h + 18), "u(x,y)", fill="#172033", font=font)
    output.parent.mkdir(parents=True, exist_ok=True)
    img.save(output)
    print(f"wrote {output}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("field", type=Path)
    parser.add_argument("--output", type=Path, default=Path("figures/laplace_case_cloud.png"))
    parser.add_argument("--title", default="Laplace equation numerical solution cloud map")
    args = parser.parse_args()
    render(args.field, args.output, args.title)


if __name__ == "__main__":
    main()
