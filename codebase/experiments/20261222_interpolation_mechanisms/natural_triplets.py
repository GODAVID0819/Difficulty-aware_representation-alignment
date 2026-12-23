"""Illustrate the exact geometry of three original validation images using saved distances."""
import os
from io import BytesIO
from math import dist, isclose, sqrt

import ledger
import pymupdf
from PIL import Image


def read_pair(cfg, space, a, c):
    pair = next(i for i, case in enumerate(cfg["cases"])
                if case["classes"] == [a, c] and not case.get("shift"))
    job = space, "direct", pair, None, 0.0
    data = ledger.read(cfg, job)
    if data is None:
        raise ValueError(f"Missing or invalid direct results for {job}")
    panels = {(row["path"], row["alpha"]): (i, row) for i, row in enumerate(data["rows"])}
    length = panels["linear", 1][1]["input_shift"]
    assert isclose(length / 2, panels["linear", .5][1]["input_shift"], rel_tol=1e-5)
    with Image.open(ledger.path(cfg, job).with_suffix(".png")) as strip:
        def get_panel(kind, alpha):
            i, _ = panels[kind, alpha]
            return strip.crop((i*256, 0, (i+1)*256, 256))

        return length, get_panel("pixels", 0), get_panel("pixels", 1), get_panel("linear", .5)


def triangle(ab, bc, ac):
    # Place A at (0, 0) and C at (1, 0), preserving all three distances up to scale.
    x = .5 + (ab**2 - bc**2) / (2 * ac**2)
    y = sqrt((ab / ac)**2 - x**2)
    assert isclose(dist((x, y), (1, 0)), bc / ac)
    return x, y, dist((x, y), (.5, 0))


def main():
    cfg = ledger.config()
    os.environ.setdefault("MPLCONFIGDIR", str(ledger.ROOT / "cache" / "mpl"))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.font_manager import FontProperties

    fontfile = ledger.ROOT / "cache" / "triplet-cjk.ttf"
    if not fontfile.exists():
        ledger.write(fontfile, pymupdf.Font("cjk").buffer)
    font = FontProperties(fname=fontfile)
    ink, teal, red, grey = "#163449", "#00786D", "#BC4926", "#516978"
    fig, axes = plt.subplots(3, 3, figsize=(10, 10.3), height_ratios=[.9, 1.04, .82])
    fig.subplots_adjust(left=.056, right=.944, top=.89, bottom=.102, hspace=.46, wspace=.22)
    def text(x, y, value, size=11, color=ink, align="left"):
        fig.text(x, y, value, fontproperties=font, fontsize=size, color=color, ha=align)

    text(.055, .957, "三张真实照片中，B 离 A、C 的特征中点有多远？", 19)
    text(.055, .924, "A、C 是插值的两端。B 是独立拍摄的候选图，只用于比较。", 12, grey)
    for col, (space, name) in enumerate([("vae","VAE"), ("rae","RAE"), ("raev2","RAEv2")]):
        ab, a, b, _ = read_pair(cfg, space, 283, 207)
        cb, c, b2, _ = read_pair(cfg, space, 155, 207)
        ac, a2, c2, midpoint = read_pair(cfg, space, 283, 155)
        assert a == a2 and b == b2 and c == c2
        if col == 0:
            for ax, image, caption in zip(axes[0], (a, b, c), ("A   波斯猫", "B   金毛", "C   西施犬")):
                ax.imshow(image)
                ax.set_axis_off()
                ax.text(.5, -.12, caption, transform=ax.transAxes, ha="center",
                        fontproperties=font, fontsize=12, color=ink)
        x, y, residual = triangle(ab, cb, ac)
        print(f"{name}: x={x:.6f}   BM/AC={residual:.6f}")
        ax = axes[1, col]
        ax.set_title(name, size=13, color=ink, weight="bold", pad=5)
        ax.set_aspect("equal")
        ax.set_xlim(-.16, 1.16)
        ax.set_ylim(-.2, 1.28)
        ax.set_axis_off()
        ax.plot([0,x,1,0], [0,y,0,0], lw=1.3, color="#90A5B0")
        ax.plot([.5, x], [0,y], lw=1.6, linestyle="--", color=red)
        for key, px, py, color in [("A",0,0,ink),("C",1,0,ink),("M",.5,0,teal),("B",x,y,red)]:
            ax.scatter(px,py,s=47,color=color,zorder=4)
            ax.text(px,py+(.095 if key=="B" else -.12),key,color=color,ha="center",va="center",weight="bold")
        ax.text(.5,-.057,f"BM / AC = {residual:.3f}",color=red,ha="center",
                fontsize=11.4,transform=ax.transAxes)
        ax = axes[2, col]
        ax.imshow(midpoint)
        ax.set_axis_off()
        ax.set_title(f"{name}   解码 M",fontproperties=font,size=11.5,color=teal,pad=6)
    text(.055, .051, "三角形按各模型的实际特征距离绘制，统一令 AC = 1。M 是 AC 的中点，虚线越短，真实 B 越接近 M。", 11, grey)
    text(.055, .024, "图像来自 ImageNet 验证集。使用 P0、P5、P8 的已保存结果，底行直接解码两端特征的均值。", 10, grey)
    output = BytesIO()
    fig.savefig(output, format="png", dpi=145, facecolor="white")
    plt.close(fig)
    ledger.write(ledger.ROOT / "private/natural_triplet.png", output.getvalue())


if __name__ == "__main__":
    main()
