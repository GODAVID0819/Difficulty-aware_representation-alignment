"""Display the known translation midpoints using only validated direct-decoding shards."""
import csv
from io import BytesIO, StringIO
from functools import lru_cache
from pathlib import Path
import os

import numpy as np
from PIL import Image
import pymupdf

import ledger


def main():
    cfg = ledger.config()
    os.environ.setdefault("MPLCONFIGDIR", str(ledger.ROOT / "cache" / "mpl"))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.font_manager import FontProperties

    fontfile = Path(os.environ["MPLCONFIGDIR"]) / "shift-triplets-cjk.ttf"
    if not fontfile.exists():
        ledger.write(fontfile, pymupdf.Font("cjk").buffer)
    font = FontProperties(fname=fontfile)

    @lru_cache(maxsize=6)
    def panels(model, index):
        task = model, "direct", index, None, 0.
        data = ledger.read(cfg, task)
        if data is None:
            raise ValueError(f"Missing or invalid direct-decoding shard for {task}")
        with Image.open(ledger.path(cfg, task).with_suffix(".png")) as strip:
            return {(r["path"], r["alpha"]): (
                np.array(strip.crop((256*i, 0, 256*(i+1), 256))), r)
                for i, r in enumerate(data["rows"])
                if (r["path"], r["alpha"]) in {("pixels", 0), ("pixels", 1),
                                               ("linear", 0), ("linear", .5), ("linear", 1)}}

    def dist(first, second):
        return float(np.sqrt(np.mean(np.square((first.astype(np.float64) - second) / 255.))))

    cases = cfg["cases"]
    group = [p for p, case in enumerate(cases) if case.get("shift")]
    labels = {283: "猫", 207: "狗", 805: "足球", 950: "橙子"}
    assert len(group) == 4 and all(cases[p]["shift"] == 64 for p in group)
    rows = []
    fig, axes = plt.subplots(len(group), 9, figsize=(16, 8.85))
    fig.subplots_adjust(left=.056, right=.992, top=.806, bottom=.088, wspace=.045, hspace=.20)
    for axs, p in zip(axes, group):
        cls = cases[p]["classes"][0]
        # Find an independent, unshifted endpoint generated from the very same input file.
        other, side = next((j, a) for j, case in enumerate(cases) if not case.get("shift")
                           for a, key in enumerate(case["classes"]) if key == cls)
        ref = panels("vae", other)["pixels", side][0]
        a, c = (panels("vae", p)["pixels", k][0] for k in (0, 1))
        step = cases[p]["shift"] // 2
        assert np.array_equal(a[:, :-step], ref[:, step:])
        assert np.array_equal(c[:, step:], ref[:, :-step])
        cells = [a, ref, c]
        for model in ("vae", "rae", "raev2"):
            assert np.array_equal(panels(model, other)["pixels", side][0], ref)
            rec = panels(model, other)["linear", side][0]
            pred, metadata = panels(model, p)["linear", .5]
            assert abs(dist(pred, ref) - metadata["center_error"]) < 1 / 255
            rows.append(dict(pair=p, model=model, unshifted_pair=other, unshifted_endpoint=side,
                             reconstruction_to_B=dist(rec, ref), midpoint_to_B=dist(pred, ref),
                             midpoint_to_reconstruction=dist(pred, rec)))
            cells.extend((rec, pred))
        for col, (ax, pixels) in enumerate(zip(axs, cells)):
            ax.imshow(pixels, interpolation="nearest")
            ax.set_axis_off()
            if col in (4, 6, 8):
                val = rows[-3 + (col - 4)//2]["midpoint_to_reconstruction"]
                ax.text(.5, -.033, f"RMSE  {val:.3f}", transform=ax.transAxes, va="top",
                        ha="center", fontsize=8.8, color="#276459")
        axs[0].text(-.09, .50, f"P{p}\n{labels[cls]}", fontproperties=font, fontsize=12,
                    ha="right", va="center", color="#284451", transform=axs[0].transAxes)

    fig.text(.055, .955, "已知真实中点的插值实验", fontproperties=font, fontsize=22, color="#143042")
    fig.text(.055, .907, "同一张图分别左移和右移 32 像素。真实 B 是位移为零的原图。每种模型的预测只使用 A 和 C。",
             fontproperties=font, fontsize=12.5, color="#35505E")
    headings = ["A  左移", "B  原图", "C  右移"] + ["重建真实 B", "预测中点"] * 3
    for ax, title in zip(axes[0], headings):
        ax.set_title(title, fontproperties=font, fontsize=10.5, color="#304A5B", pad=5)
    for start, end, name in [(0, 2, "真实图像"), (3, 4, "VAE"), (5, 6, "RAE"), (7, 8, "RAEv2")]:
        x0, x1 = axes[0, start].get_position().x0, axes[0, end].get_position().x1
        fig.text((x0 + x1)/2, .852, name, ha="center", fontproperties=font, color="#007260", fontsize=14)
        fig.add_artist(plt.Line2D([x0, x1], [.842]*2, transform=fig.transFigure, lw=1.1, color="#99BFB9"))
    fig.text(.055, .029, "预测中点 = 解码两端特征的平均值。图下的 RGB 均方根误差将预测与同一模型的 B 重建比较，按保存的 8 位图像折算至 0–1。",
             fontproperties=font, fontsize=10.5, color="#35505E")
    image = BytesIO()
    fig.savefig(image, format="png", dpi=145, facecolor="white")
    plt.close(fig)
    ledger.write(ledger.ROOT / "private/shift_triplets.png", image.getvalue())
    table = StringIO()
    writer = csv.DictWriter(table, fieldnames=rows[0].keys())
    writer.writeheader()
    writer.writerows(rows)
    ledger.write(ledger.ROOT / "results/shift_triplets.csv", table.getvalue().encode())


if __name__ == "__main__":
    main()
