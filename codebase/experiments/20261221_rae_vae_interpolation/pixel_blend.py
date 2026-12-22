"""Post-hoc check of the saved cat/dog paths. No learned model is called."""
from collections import defaultdict
from csv import DictReader
from math import sqrt
from statistics import mean

from records import ROOT, plan, read_shard, target, tasks


NAMES = {"vae": "VAE", "vanilla": "VAE + SiT", "repa": "VAE + SiT REPA",
         "rae": "RAE", "raev2": "RAEv2", "raev2_ig": "RAEv2 + IG"}


def distance(row, endpoints):
    """RMS(x - ((1-a)u + av)) from the three recorded pairwise RGB distances."""
    a = float(row["alpha"])
    left, right = float(row["rgb_shift"]), float(row["rgb_to_dog"])
    return sqrt(max(0., (1-a)*left**2 + a*right**2 - a*(1-a)*endpoints**2))


def paths():
    data = defaultdict(list)
    with (ROOT / "results/paths.csv").open() as f:
        for row in DictReader(f):
            if row["path"] != "linear":
                continue
            model, t = row["model"], float(row["noise"])
            key = row["codec"] if model == "direct" else model
            p, s = int(row["pair"]), int(row["seed"])
            data[t, key, p, s].append(row)
    return data


def describe(data):
    # Use the same ImageNet class list and ranges as the independent classifier.
    from torchvision.models import ResNet50_Weights
    labels = ResNet50_Weights.IMAGENET1K_V2.meta["categories"]
    pets = set(labels[281:286] + labels[151:269])
    grouped = defaultdict(list)
    for (t, name, pair, seed), rows in data.items():
        assert [float(r["alpha"]) for r in rows] == [i/8 for i in range(9)]
        if not t and seed:
            # Decoder-only linear paths are repeated because the random edits use seeds.
            other = data[t, name, pair, 0]
            assert all(a["top1"] == b["top1"] and a["rgb_shift"] == b["rgb_shift"]
                       for a, b in zip(rows, other))
            continue
        endpoint = float(rows[0]["rgb_to_dog"])
        assert endpoint == float(rows[-1]["rgb_shift"]) > 0
        mid = distance(rows[4], endpoint)
        count = sum(r["top1"] in pets for r in rows[1:-1])
        grouped[t, name].append((mid, mid/endpoint, count, rows[4]["top1"] in pets))
    print("已有结果的事后核对    4 对图像，每对 2 个种子，直接解码去重")
    print("每条路径以自己的两端输出逐像素平均，和实际中点比较。")
    print("RGB 差为 0 到 1 像素上的均方根误差，越低越接近像素平均。")
    print("相对差先除以本路径端点距离，再取平均。它不代表重影百分比。")
    print("猫狗计数为分类第一名落在 5 种家猫或 118 种家犬内的图像数。")
    print("中间七点不含端点，同一条路径上的图像相互关联。")
    print("分类只描述类别，不能衡量轮廓完整性、重影或部件匹配。")
    for t in sorted({k[0] for k in grouped}):
        print("\n直接解码" if not t else f"加噪后去噪    t = {t}")
        print("模型               RGB 差    相对差    猫狗中点    猫狗中间七点")
        for (noise, name), values in grouped.items():
            if noise != t:
                continue
            mid, rel, count, center = zip(*values)
            n = len(values)
            print(f"{NAMES[name]:16}{mean(mid):9.4f}{mean(rel):10.1%}"
                  f"{sum(center):8}/{n:<3}{sum(count):10}/{7*n}")


def draw(data):
    """Plot the exact RGB control and observed output side by side for each pair."""
    import numpy as np
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages
    from PIL import Image
    cfg = plan()
    out = ROOT / "private"
    out.mkdir(exist_ok=True)
    panels = defaultdict(dict)
    for task in tasks(cfg):
        codec, net, p, s, t = task
        if not t and s:
            continue
        name = codec if net == "direct" else net
        assert read_shard(cfg, task)
        with Image.open(target(cfg, task).with_suffix(".png")) as image:
            a = np.asarray(image).astype(np.float64)/255
        n = a.shape[0]
        mix = (a[:, :n] + a[:, 8*n:9*n])/2
        mid = a[:, 4*n:5*n]
        rows = data[t, name, p, s]
        exact = distance(rows[4], float(rows[0]["rgb_to_dog"]))
        # Each saved 8-bit pixel can differ from the recorded float by 0.5/255.
        assert abs(np.sqrt(np.mean((mix-mid)**2)) - exact) <= 1/255
        panels[t, s][name, p] = mix, mid, exact
    with PdfPages(out / "pixel_blend.pdf") as pdf:
        for (t, s), panel in sorted(panels.items()):
            groups = [["vanilla", "rae", "raev2"], ["repa", "raev2", "raev2_ig"]] if t else [
                ["vae", "rae", "raev2"]]
            for index, names in enumerate(groups):
                fig, axes = plt.subplots(4, 6, figsize=(12,9.8))
                fig.subplots_adjust(left=.066, right=.98, top=.825, bottom=.065, wspace=.055, hspace=.10)
                title = "Direct decoding" if not t else f"Denoising from t = {t}     /     seed {s}"
                fig.text(.027,.95,"Equal mix of cat and dog features",fontsize=19,weight="bold",color="#132d42")
                fig.text(.027,.912,title,fontsize=12,color="#445f76")
                for j, name in enumerate(names):
                    x = (axes[0,j*2].get_position().x0 + axes[0,j*2+1].get_position().x1)/2
                    fig.text(x,.872,NAMES[name],ha="center",color="#007269",weight="bold",fontsize=14)
                    for p in range(4):
                        mix, mid, error = panel[name,p]
                        for offset, pixels in enumerate((mix,mid)):
                            ax = axes[p,j*2+offset]
                            ax.imshow(pixels)
                            ax.axis("off")
                            if not p:
                                ax.set_title(["RGB average","Actual output"][offset],fontsize=11,color="#233b53")
                            if j == 0 and offset == 0:
                                ax.text(-.10,.5,f"Pair {p}",ha="right",va="center",transform=ax.transAxes,fontsize=11)
                            if offset == 1:
                                ax.text(.97,.025,f"{error:.3f}",ha="right",va="bottom",transform=ax.transAxes,
                                        fontsize=10,color="white",bbox=dict(facecolor="#142b41",alpha=.85,edgecolor="none",pad=2))
                fig.text(.027,.024,"Left in each pair = average of that model's two endpoint images. "
                         "Right = actual midpoint. Lower RMS error means closer to the RGB average.",
                         color="#42576d",fontsize=10.5)
                pdf.savefig(fig, dpi=140)
                if t == .25 and not s and not index:
                    fig.savefig(out / "pixel_blend.png",dpi=135)
                plt.close(fig)


if __name__ == "__main__":
    import sys
    data = paths()
    describe(data)
    if "--plot" in sys.argv:
        draw(data)
