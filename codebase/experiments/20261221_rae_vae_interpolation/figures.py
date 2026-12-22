"""Render verified outputs without calling a model or changing the probe settings."""
from base64 import b64encode
from collections import defaultdict
from io import BytesIO
from statistics import mean

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties, findfont
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter
from PIL import Image, ImageDraw, ImageFont

from records import ROOT, plan, read_shard, save_bytes, target, tasks
from report import aggregate, paired_deltas


LABELS = {"vae": "SD-VAE", "rae": "RAE", "raev2": "RAEv2",
          "vanilla": "SiT", "repa": "SiT + REPA", "raev2_ig": "RAEv2 + IG"}
INK, MUTED, GRID = "#15263c", "#47627a", "#dde5ec"
COLORS = {"vae": "#36689f", "vanilla": "#36689f", "repa": "#af490f",
          "rae": "#088578", "raev2": "#7143b7", "raev2_ig": "#be275b"}
TO, RANDOM = "#007771", "#c3551a"


def group(item):
    codec, net, _, _, t = item["task"]
    return t, codec if net == "direct" else net


def save_fig(fig, name):
    buf = BytesIO()
    fig.savefig(buf, format="png", dpi=150, facecolor="white")
    plt.close(fig)
    save_bytes(ROOT / "results" / name, buf.getvalue())


def style(ax):
    ax.set_axisbelow(True)
    ax.grid(axis="y", color=GRID, linewidth=.85)
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, labelcolor=MUTED, pad=6)


def curves(cfg, items):
    # Collect both seeds within a pair first. Never count interpolation points as replicates.
    paths = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    for item in items:
        t, name = group(item)
        for row in item["rows"]:
            if row["path"] == "linear":
                paths[t, name][row["alpha"]][item["task"][2]].append(
                    (row["dog_minus_cat"], row["cat_mass"] + row["dog_mass"]))
    levels = sorted({t for t, _ in paths})
    fig, axes = plt.subplots(2, len(levels), figsize=(14, 8), squeeze=False, sharey="row")
    fig.subplots_adjust(left=.075, right=.975, top=.79, bottom=.15, wspace=.14, hspace=.22)
    fig.text(.037, .93, "From a cat to a dog", weight="bold", fontsize=21, color=INK)
    fig.text(.037, .88, f'Equal-weight means over {len(cfg["pairs"])} image pairs and '
             f'{len(cfg["seeds"])} seeds per pair. Each path shares its initial noise and Brownian increments.',
             color=MUTED, fontsize=11)
    for j, t in enumerate(levels):
        top, bottom = axes[:, j]
        top.set_title("Direct decoding" if not t else f"Denoising from t = {t:g}",
                      color=INK, weight="bold", fontsize=13, loc="left", pad=12)
        for ax in top, bottom:
            style(ax)
            ax.set_xlim(-.025, 1.025)
            ax.set_xticks([0, .25, .5, .75, 1], ["Cat", "0.25", "0.50", "0.75", "Dog"])
        top.tick_params(labelbottom=False)
        top.axhline(0, color="#688197", lw=1)
        bottom.set_ylim(-.02, 1.02)
        bottom.yaxis.set_major_formatter(PercentFormatter(1, 0))
        for (noise, name), path in paths.items():
            if t != noise:
                continue
            x = sorted(path)
            for metric, ax in enumerate((top, bottom)):
                y = [mean(mean(v[metric] for v in row) for row in path[a].values()) for a in x]
                ax.plot(x, y, marker="o", markersize=4, color=COLORS[name], lw=2,
                        ls="--" if name == "raev2_ig" else "-", label=LABELS[name])
        bottom.legend(loc="upper center", bbox_to_anchor=(.5, -.16), ncol=3, frameon=False,
                      fontsize=8.7, columnspacing=1, handlelength=1.8, handletextpad=.45)
    axes[0, 0].set_ylabel("Dog minus cat score", color=INK, labelpad=9, size=11)
    axes[1, 0].set_ylabel("Cat + dog probability", color=INK, labelpad=9, size=11)
    fig.text(.037, .024, "Scores use log-mean-exp over the two sets of ImageNet classes. "
             "Low probability in the bottom row makes the preference above less informative.",
             fontsize=10, color=MUTED)
    save_fig(fig, "trajectories.png")


def sensitivity(cfg, pairs):
    grouped = defaultdict(list)
    for row in pairs:
        key = row["codec"] if row["model"] == "direct" else row["model"]
        grouped[row["noise"], key].append(row)
    ordered = sorted(grouped, key=lambda item: item[0])
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 8))
    fig.subplots_adjust(left=.19, right=.975, top=.77, bottom=.12, wspace=.15)
    fig.text(.045, .93, f'Local response to an edit of {cfg["fraction"]:.0%} of the cat–dog distance',
             fontsize=19, weight="bold", color=INK)
    fig.text(.045, .885, "Each small mark is one image pair averaged over both endpoints and seeds. "
             "Large marks are means across pairs.", color=MUTED, fontsize=11)
    fig.legend(handles=[Line2D([], [], marker=mark, color=color, ls="none", markersize=7, label=label)
                        for mark, color, label in [("o", TO, "Toward the other image"),
                                                   ("s", RANDOM, "Random direction of equal length")]],
               loc="center left", bbox_to_anchor=(.035, .841), ncol=2, frameon=False, fontsize=11)
    y = list(range(len(ordered)))
    for col, (ax, title, metric) in enumerate(zip(axes,
            ["Output latent gain", "RGB change (RMS)", "Score change toward target"],
            ["latent_gain", "rgb", "margin"])):
        style(ax)
        ax.grid(False)
        ax.grid(axis="x", color=GRID)
        ax.set_title(title, loc="left", color=INK, fontsize=12, weight="bold", pad=12)
        ax.set_yticks(y, [("Direct" if not t else f"t = {t:g}") + "   " + LABELS[k] for t, k in ordered])
        ax.tick_params(axis="y", labelleft=col == 0)
        ax.set_ylim(len(ordered) - .5, -.5)
        if metric == "margin":
            ax.axvline(0, color="#8392a0", lw=1.1)
        for i, key in enumerate(ordered):
            if i and key[0] != ordered[i-1][0]:
                ax.axhline(i-.5, color="#99aabd", lw=1)
            if i % 2 == 0:
                ax.axhspan(i-.5, i+.5, color="#f3f6f9", zorder=-5)
            for kind, offset, color, marker in (("toward", -.135, TO, "o"), ("random", .135, RANDOM, "s")):
                values = [r[kind + "_" + metric] for r in grouped[key]]
                ax.scatter(values, [i+offset]*len(values), marker=marker, color=color, s=14, alpha=.36)
                ax.scatter(mean(values), i+offset, marker=marker, s=60, color=color,
                           edgecolors="white", linewidths=.75, zorder=3)
        if metric != "margin":
            ax.set_xlim(left=0)
    fig.text(.045, .028, "Gain = output latent distance / clean input distance. "
             "RGB is in [0, 1]. A positive score change means a shift toward the other class. IG = internal guidance.",
             color=MUTED, fontsize=10)
    save_fig(fig, "sensitivity.png")


def contrasts(cfg, pair_rows):
    """Show the individual paired differences behind the two within-codec comparisons."""
    groups = {}
    for space, a, b, label in (("vae", "vanilla", "repa", "SiT REPA − vanilla"),
                                ("raev2", "raev2", "raev2_ig", "RAEv2 IG − full")):
        rows = paired_deltas(cfg, pair_rows, space, a, b)
        for r in rows:
            groups.setdefault((label, r["noise"]), []).append(r)
    if not groups:
        return
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 5.6))
    fig.subplots_adjust(left=.18, right=.975, top=.695, bottom=.20, wspace=.15)
    fig.text(.04, .91, "Do the differences repeat across image pairs?", fontsize=19, weight="bold", color=INK)
    fig.text(.04, .845, "SiT checkpoints differ in training. For RAEv2, only the internal guidance switch changes.",
             fontsize=11, color=MUTED)
    palette = ["#20629f", "#cc5b13", "#01857b", "#9052a5"]
    count = len(cfg["pairs"])
    handles = [Line2D([], [], marker="o", color=palette[i%4], ls="none", markersize=7, label=f"Pair {i}")
               for i in range(count)]
    handles.append(Line2D([], [], marker="D", color=INK, ls="none", markersize=7, label="Mean"))
    fig.legend(handles=handles, loc="center left", bbox_to_anchor=(.03, .779), ncol=count+1,
               handletextpad=.25, columnspacing=1.4, frameon=False, fontsize=10)
    fields = [("Endpoint score gap", "endpoint_margin_gap", 1),
              ("Largest step share (pp)", "largest_step_share", 100),
              ("Edit score contrast", "excess_margin", 1)]
    for j, (ax, (title, key, factor)) in enumerate(zip(axes, fields)):
        style(ax)
        ax.grid(False)
        ax.grid(axis="x", color=GRID)
        ax.axvline(0, color=MUTED, lw=1.15)
        ax.set_title(title, fontsize=12, weight="bold", loc="left", color=INK, pad=10)
        ax.set_yticks(range(len(groups)), [f"{label}   t = {t:g}" for label, t in groups])
        ax.tick_params(axis="y", labelleft=j == 0)
        ax.set_ylim(len(groups)-.5, -.5)
        bound = max([abs(r[key]*factor) for rows in groups.values() for r in rows] + [.001])
        ax.set_xlim(-1.14*bound, 1.14*bound)
        ax.locator_params(axis="x", nbins=5)
        for i, rows in enumerate(groups.values()):
            if i % 2 == 0:
                ax.axhspan(i-.5, i+.5, color="#f3f6f9", zorder=-5)
            for r in rows:
                p = r["pair"]
                offset = .70*((p+.5)/count - .5)
                ax.scatter(r[key]*factor, i + offset, s=37, color=palette[p%4], zorder=3)
            ax.scatter(mean(r[key]*factor for r in rows), i, s=65, color=INK, marker="D",
                       edgecolors="white", linewidths=.7, zorder=4)
    fig.text(.04, .079, "Each dot contrasts the same pair and noise level after averaging over seeds. "
             "The largest step share is expressed in percentage points.", color=MUTED, fontsize=10)
    fig.text(.04, .034, "Edit score contrast = change toward the other class after a directed edit "
             "minus the change after a random edit of matching length.", color=MUTED, fontsize=10)
    save_fig(fig, "paired_effects.png")


def grid(cfg, items, edits=False):
    """Page of unretouched samples for one pair and seed. Original PNGs stay in shards/."""
    _, _, pair, seed, _ = items[0]["task"]
    items = sorted(items, key=lambda item: item["task"][-1])
    rows = items[0]["rows"]
    ticks = [(i, "Cat" if row["alpha"] == 0 else "Dog" if row["alpha"] == 1 else f'{row["alpha"]:g}')
             for i, row in enumerate(rows) if row["path"] == "linear"]
    if edits:
        keys = {row["path"]: i for i, row in enumerate(rows)}
        ticks = [ticks[0], (keys["cat_toward"], "Toward dog"), (keys["cat_random"], "Random"),
                 ticks[-1], (keys["dog_toward"], "Toward cat"), (keys["dog_random"], "Random")]
    tile, left, top = 166, 200, 120
    gap = 0
    layout = []
    for i, item in enumerate(items):
        if i and group(item)[0] != group(items[i-1])[0]:
            gap += 22
        layout.append((top + gap + i*tile, item))
    page = Image.new("RGB", (left + tile*len(ticks) + 28, layout[-1][0] + tile + 36), "white")
    pen = ImageDraw.Draw(page)
    def font(size, weight="normal"):
        return ImageFont.truetype(findfont(FontProperties(family="DejaVu Sans", weight=weight)), size)
    title = f'{cfg["fraction"]:.0%} edits' if edits else "Cat to dog"
    pen.text((28, 18), f"{title}   /   pair {pair}   /   seed {seed}", font=font(29, "bold"), fill=INK)
    for i, (_, text) in enumerate(ticks):
        pen.text((left + (i+.5)*tile, top-28), text, font=font(19), anchor="mm", fill=MUTED)
    for y, item in layout:
        t, name = group(item)
        pen.text((28, y+56), LABELS[name], font=font(20, "bold"), fill=COLORS[name])
        pen.text((28, y+90), f"t = {t:g}" if t else "Direct", font=font(18), fill=MUTED)
        with Image.open(target(cfg, item["task"]).with_suffix(".png")) as strip:
            size = strip.height
            assert strip.width == size * len(item["rows"])
            for i, (column, _) in enumerate(ticks):
                sample = strip.crop((column*size, 0, (column+1)*size, size))
                page.paste(sample.resize((tile-3, tile-3), Image.Resampling.LANCZOS), (left+i*tile, y))
    if not edits:
        buf = BytesIO()
        page.save(buf, format="PNG")
        save_bytes(ROOT / "private" / f"comparison-p{pair}-s{seed}.png", buf.getvalue())
    return page


def offline(cfg, by_pair):
    """One portable file with all pairs, both seeds, and no CDN or local server."""
    controls, rules, images = [], [], []
    def choices(key, values):
        for i, (value, label) in enumerate(values):
            ident = f"{key}{value}"
            controls.append(f'<input type="radio" id="{ident}" name="{key}" {"checked" if i==0 else ""}>'
                            f'<label for="{ident}">{label}</label>')
            rules.append(f'#{ident}:checked ~ .shots img:not(.{ident}){{display:none}}')
    choices("p", [(p, f"图像对 {p}") for p in range(len(cfg["pairs"]))])
    choices("s", [(s, f"种子 {s}") for s in cfg["seeds"]])
    choices("m", [(0, "线性插值"), (1, f'{cfg["fraction"]:.0%} 扰动')])
    for (pair, seed), items in by_pair.items():
        for mode in (0, 1):
            page = grid(cfg, items, bool(mode))
            buf = BytesIO()
            page.save(buf, "WEBP", quality=92, method=4)
            src = b64encode(buf.getvalue()).decode()
            images.append(f'<img class="p{pair} s{seed} m{mode}" alt="图像对 {pair}，种子 {seed}" '
                          f'src="data:image/webp;base64,{src}">')
    charts = []
    for filename, caption in [
            ("trajectories", "沿猫狗连线，分类分数与猫狗总概率如何变化"),
            ("sensitivity", "等长扰动在输出特征、像素和分类分数上的影响"),
            ("paired_effects", "同一对图像上，两份 SiT 权重的差异及 RAEv2 内部引导的影响")]:
        if filename == "paired_effects" and not ({"vanilla", "repa"} <= set(cfg["denoisers"])
                                                 or "raev2_ig" in cfg["denoisers"]):
            continue
        src = b64encode((ROOT / "results" / (filename + ".png")).read_bytes()).decode()
        charts.append(f'<h2>{caption}</h2><img alt="{caption}" src="data:image/png;base64,{src}">')
    html = """<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>猫狗插值与等长扰动</title>
<style>
body{max-width:1320px;margin:2rem auto;padding:0 3%;font:16px/1.65 system-ui;color:#14263d}
header{color:#086d67;font-weight:700} h1,h2{line-height:1.2} h2{margin-top:2em}
img{display:block;width:100%;height:auto} p{max-width:72em;color:#435b72}
input{position:absolute;opacity:0}label{display:inline-block;padding:.25em .7em;margin:.25em .2em .5em 0;
border:1px solid #b8cbd5;border-radius:.45em;cursor:pointer}input:checked+label{background:#066d69;color:white}
input:focus-visible+label{outline:3px solid #298ccc} .shots{overflow:auto}.shots img{min-width:860px}
#s0+label,#m0+label{margin-left:1em}
""" + "".join(rules) + """</style>
<header>ImageNet 256　/　SiT · RAE · RAEv2</header>
<h1>从猫到狗，哪些变化会被去噪保留？</h1>
<p>先看三种表示直接解码的结果，再看两档噪声下的续采样。同一表示内共享噪声。扰动页每组三列依次为原端点、朝对端移动、等长随机移动。RAEv2 + IG 与 RAEv2 使用相同权重，只改变推理时的内部引导。</p>
""" + "".join(controls) + '<div class="shots">' + "".join(images) + """</div>
<p>上方为压缩预览。下方按图像对等权汇总。狗减猫分类分数大于零时偏向狗，若猫狗概率总和低，应谨慎解读偏好。RAE 与 RAEv2 的编码器和骨干均有变化，差值不能单独归因于 REPA。</p>
""" + "".join(charts) + "</html>"
    save_bytes(ROOT / "private" / "overview.html", html.encode())


def main():
    cfg = plan()
    items, by_pair = [], defaultdict(list)
    for task in tasks(cfg):
        item = read_shard(cfg, task)
        if not item:
            raise ValueError(f"Missing or invalid shard {task}")
        items.append(item)
        by_pair[task[2:4]].append(item)
    _, pairs, _, _ = aggregate(cfg, items)
    curves(cfg, items)
    sensitivity(cfg, pairs)
    contrasts(cfg, pairs)
    offline(cfg, by_pair)
    print("Rendered", len(by_pair), "pairs of grids and summary figures")


if __name__ == "__main__":
    main()
