"""docs/diagrams/*.excalidraw → 同名 .svg：架构图的唯一渲染脚本。

.excalidraw 是唯一事实源；SVG（和 PNG）都是本脚本的可再生派生物，可随时删除重建。
渲染规则是本组图的固定风格：直角几何（忽略 roughness 手绘抖动）、Noto Sans CJK 字体栈、
圆角矩形 rx 按短边分档、箭头头部是固定 9×4 的 V 形折线。

    python docs/diagrams/render.py           # 重渲全部图的 SVG
    python docs/diagrams/render.py fp8-gemm-pipeline  # 只渲指定图
    python docs/diagrams/render.py --png     # 额外用 rsvg-convert 导出 PNG（不入库）

只用标准库；--png 需要系统安装 rsvg-convert（字体取 Noto Sans CJK SC）。
"""

import argparse
import json
import math
import subprocess
from pathlib import Path
from xml.sax.saxutils import escape

DOCS = Path(__file__).resolve().parent
FONT = "Noto Sans CJK SC,PingFang SC,Arial,sans-serif"
# 文本基线 = y + fontSize*BASELINE；多行间距 = fontSize*LINE_HEIGHT
BASELINE = 1.06
LINE_HEIGHT = 1.38
# 画布：右缘 = 内容最右 + 48，底缘 = 内容最底 + BOTTOM_PAD
RIGHT_PAD = 48
BOTTOM_PAD = 14.06
DASH = "6 5"
ARROW_BACK, ARROW_HALF = 9, 4  # 箭头 V：沿来向后退 9，半宽 4

ANCHOR = {"left": "start", "center": "middle", "right": "end"}


def num(v):
    return f"{v:.2f}"


def stroke(e):
    return f' stroke="{e["strokeColor"]}" stroke-width="{e["strokeWidth"]:g}"'


def dash(e):
    return f' stroke-dasharray="{DASH}"' if e.get("strokeStyle") == "dashed" else ""


def fill(e):
    bg = e.get("backgroundColor", "transparent")
    return f' fill="{bg}"' if bg != "transparent" else ' fill="none"'


def bounds(e):
    if e["type"] in ("line", "arrow"):
        xs = [e["x"] + p[0] for p in e["points"]]
        ys = [e["y"] + p[1] for p in e["points"]]
        return min(xs), min(ys), max(xs), max(ys)
    return e["x"], e["y"], e["x"] + e.get("width", 0), e["y"] + e.get("height", 0)


def arrowhead(tip, prev, color, sw):
    """顶点在 tip、沿 prev→tip 方向的 V 形折线。"""
    dx, dy = tip[0] - prev[0], tip[1] - prev[1]
    L = math.hypot(dx, dy)
    ux, uy = dx / L, dy / L
    px, py = uy, -ux  # 法向
    x1 = tip[0] - ARROW_BACK * ux - ARROW_HALF * px
    y1 = tip[1] - ARROW_BACK * uy - ARROW_HALF * py
    x2 = tip[0] - ARROW_BACK * ux + ARROW_HALF * px
    y2 = tip[1] - ARROW_BACK * uy + ARROW_HALF * py
    pts = f"{num(x1)},{num(y1)} {num(tip[0])},{num(tip[1])} {num(x2)},{num(y2)}"
    return (f'<polyline points="{pts}" fill="none" stroke="{color}" stroke-width="{sw:g}"'
            f' stroke-linejoin="round" stroke-linecap="round"/>')


def render(e, files):
    t = e["type"]
    if t == "rectangle":
        rx = ""
        if e.get("roundness"):
            # 本组图约定：行高 30 的盒子和 h≥40 的大盒用 rx=10，小方块（20~36）用 rx=6
            h = round(e["height"])
            rx = f' rx="{10 if h == 30 or h >= 40 else 6}"'
        return (f'<rect x="{num(e["x"])}" y="{num(e["y"])}" width="{num(e["width"])}"'
                f' height="{num(e["height"])}"{rx}{fill(e)}{stroke(e)}{dash(e)}/>')
    if t == "ellipse":
        cx, cy = e["x"] + e["width"] / 2, e["y"] + e["height"] / 2
        return (f'<ellipse cx="{num(cx)}" cy="{num(cy)}" rx="{num(e["width"] / 2)}"'
                f' ry="{num(e["height"] / 2)}"{fill(e)}{stroke(e)}{dash(e)}/>')
    if t == "diamond":
        cx, cy = e["x"] + e["width"] / 2, e["y"] + e["height"] / 2
        pts = (f'{num(cx)},{num(e["y"])} {num(e["x"] + e["width"])},{num(cy)}'
               f' {num(cx)},{num(e["y"] + e["height"])} {num(e["x"])},{num(cy)}')
        return (f'<polygon points="{pts}"{fill(e)}{stroke(e)} stroke-linejoin="round"{dash(e)}/>')
    if t in ("line", "arrow"):
        pts_abs = [(e["x"] + p[0], e["y"] + p[1]) for p in e["points"]]
        pts = " ".join(f"{num(x)},{num(y)}" for x, y in pts_abs)
        out = [(f'<polyline points="{pts}" fill="none"{stroke(e)}'
                f' stroke-linejoin="round"{dash(e)}/>')]
        if t == "arrow":
            if e.get("endArrowhead"):
                out.append(arrowhead(pts_abs[-1], pts_abs[-2], e["strokeColor"], e["strokeWidth"]))
            if e.get("startArrowhead"):
                out.append(arrowhead(pts_abs[0], pts_abs[1], e["strokeColor"], e["strokeWidth"]))
        return "\n".join(out)
    if t == "text":
        fs = e["fontSize"]
        align = e.get("textAlign", "left")
        if align == "center":
            x = e["x"] + e.get("width", 0) / 2
        elif align == "right":
            x = e["x"] + e.get("width", 0)
        else:
            x = e["x"]
        lines = []
        for i, line in enumerate(e["text"].split("\n")):
            y = e["y"] + fs * BASELINE + i * fs * LINE_HEIGHT
            lines.append(
                f'<text x="{num(x)}" y="{num(y)}" font-family="{FONT}" font-size="{fs:g}"'
                f' fill="{e["strokeColor"]}" text-anchor="{ANCHOR[align]}">{escape(line)}</text>')
        return "\n".join(lines)
    if t == "image":
        href = files[e["fileId"]]["dataURL"]
        return (f'<image x="{num(e["x"])}" y="{num(e["y"])}" width="{num(e["width"])}"'
                f' height="{num(e["height"])}" preserveAspectRatio="none" href="{href}"/>')
    raise ValueError(f"未支持的元素类型: {t}")


def export(path):
    d = json.loads(path.read_text(encoding="utf-8"))
    els = [e for e in d["elements"] if not e.get("isDeleted")]
    files = d.get("files", {})
    maxx = max(bounds(e)[2] for e in els)
    maxy = max(bounds(e)[3] for e in els)
    w, h = round(maxx + RIGHT_PAD), round(maxy + BOTTOM_PAD)
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink"'
        f' width="{w}" height="{h}" viewBox="0 0 {w} {h}">',
        f"<title>{path.stem}</title>",
        '<rect width="100%" height="100%" fill="white"/>',
    ]
    parts += [render(e, files) for e in els]
    parts.append("</svg>")
    out = path.with_suffix(".svg")
    out.write_text("\n".join(parts), encoding="utf-8", newline="\n")
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("figures", nargs="*", help="图名（如 fp8-gemm-pipeline），缺省为全部")
    ap.add_argument("--png", action="store_true", help="同时用 rsvg-convert 导出 PNG")
    args = ap.parse_args()
    paths = sorted(DOCS.glob("*.excalidraw"))
    if args.figures:
        wanted = set(args.figures)
        unknown = wanted - {p.stem for p in paths}
        if unknown:
            ap.error(f"未知图名：{', '.join(sorted(unknown))}")
        paths = [p for p in paths if p.stem in wanted]
    for p in paths:
        out = export(p)
        print(out.name)
        if args.png:
            png = out.with_suffix(".png")
            subprocess.run(["rsvg-convert", str(out), "-o", str(png)], check=True)
            print(png.name)


if __name__ == "__main__":
    main()
