"""One-page cat–dog comparison from the completed Dec 21 run. No inference.

Run with Python 3.11+, PyMuPDF and Matplotlib (for the Latin fonts).
The PNGs and PDFs contain sample images and stay under private/.
"""
import csv
from importlib.util import find_spec
import math
from pathlib import Path
import re
from statistics import mean

import pymupdf as pdf

from records import ROOT, SPACES, plan, read_shard, target
from report import effects


MODELS = ("vanilla", "repa", "rae", "raev2")
NAMES = ("SiT Vanilla", "SiT + REPA", "RAE", "RAEv2")
GAP, SHARE = "endpoint_margin_gap", "largest_step_share"
INK, GRAY, BLUE = "182939", "516273", "075FBC"
RULE, PALE, WHITE = "CED9E1", "EAF4FF", "FFFFFF"
W, H = 1200, 964
LEFT, RIGHT = 32, W - 32
T = 0.25


def measurements():
    cfg = plan()
    if cfg["signature"] != "5e0f2c827b9db182988ca9f7a74950d9583701a23b90926e6924b358de9ccc49":
        raise ValueError("These annotations are specific to the original four pairs.")
    paths, pairs, stats, strips, scores = {}, {}, {}, {}, {}
    inputs = {}
    for name in (*MODELS, "direct"):
        codec, t = ("vae", 0.) if name == "direct" else (SPACES[name], T)
        for pair in range(len(cfg["pairs"])):
            for seed in cfg["seeds"]:
                task = codec, name, pair, seed, t
                item = read_shard(cfg, task)
                if not item or inputs.setdefault(pair, item["input_sha256"]) != item["input_sha256"]:
                    raise ValueError(f"Missing or mismatched record {task}")
                rows = item["rows"][:9]
                assert [row["alpha"] for row in rows] == [i/8 for i in range(9)]
                paths[name, pair, seed] = effects(item, 9)
                if (pair, seed) == (0, 0):
                    strips[name] = target(cfg, task).with_suffix(".png")
                    scores[name] = [row["dog_minus_cat"] for row in rows]
            pairs[name, pair] = mean(paths[name, pair, s][SHARE] for s in cfg["seeds"])
        stats[name] = {k: mean(paths[name, p, s][k] for p in range(4) for s in cfg["seeds"])
                       for k in (GAP, SHARE)}

    # The direct paths repeat the same images. Averaging within pairs gives them equal weight.
    with (ROOT / "results/summary.csv").open() as f:
        saved = {(r["codec"], r["model"], float(r["noise"])): r for r in csv.DictReader(f)}
    for name, values in stats.items():
        key = ("vae", "direct", 0.) if name == "direct" else (SPACES[name], name, T)
        assert all(math.isclose(v, float(saved[key][k])) for k, v in values.items())
    for name in MODELS[:2]:
        q = scores[name]
        assert max(range(8), key=lambda i: abs(q[i+1] - q[i])) == 3
    assert all(pairs["repa", p] > pairs["vanilla", p] for p in range(4))
    assert sum(paths["repa", p, s][SHARE] > paths["vanilla", p, s][SHARE]
               for p in range(4) for s in cfg["seeds"]) == 7
    return strips, scores, pairs, stats


def rgb(h):
    return tuple(v/255 for v in bytes.fromhex(h))


def draw(data, lang):
    strips, scores, pairs, stats = data
    zh = lang == "zh"

    def tr(cn, en):
        return cn if zh else en

    doc = pdf.open()
    page = doc.new_page(width=W, height=H)
    fontdir = Path(find_spec("matplotlib").origin).parent / "mpl-data/fonts/ttf"
    fonts = {"Reg": pdf.Font(fontfile=str(fontdir / "DejaVuSans.ttf")),
             "Bold": pdf.Font(fontfile=str(fontdir / "DejaVuSans-Bold.ttf"))}
    if zh:
        fonts["CJK"] = pdf.Font("cjk")
    for key, font in fonts.items():
        page.insert_font(fontname=key, fontbuffer=font.buffer)

    def text(x, y, label, size=16, color=INK, bold=False, align="left", limit=None):
        runs = []
        for part in re.findall(r"[\u3000-\u9fff\uff00-\uffef]+|[^\u3000-\u9fff\uff00-\uffef]+", label):
            key = "CJK" if ord(part[0]) >= 0x3000 else ("Bold" if bold else "Reg")
            assert all(fonts[key].has_glyph(ord(ch)) for ch in part), part
            runs.append((part, key, fonts[key].text_length(part, fontsize=size)))
        width = sum(w for _, _, w in runs)
        if limit and width > limit:
            raise ValueError(f"{label} needs {width:.1f} pt in {limit} pt")
        x -= width * {"left": 0, "mid": .5, "right": 1}[align]
        assert 0 <= x and x + width <= W and size < y < H, label
        for part, key, w in runs:
            page.insert_text((x, y), part, fontname=key, fontsize=size, color=rgb(color),
                             render_mode=2 if bold and key == "CJK" else 0, border_width=.018)
            x += w

    def line(x, y, xx, yy, color=RULE, width=1, dashes=None):
        page.draw_line((x, y), (xx, yy), color=rgb(color), width=width, dashes=dashes)

    def box(x, y, w, h, fill=None, border=None, width=1):
        page.draw_rect((x, y, x+w, y+h), fill=rgb(fill) if fill else None,
                       color=rgb(border) if border else None, width=width)

    def marker(x, y, name, radius=5):
        if name == "vanilla":
            page.draw_circle((x, y), radius, color=rgb(INK), fill=rgb(WHITE), width=2.3)
        else:
            box(x-radius, y-radius, 2*radius, 2*radius, BLUE)

    def heading(x, y, letter, label, limit):
        text(x, y, letter, 19, BLUE, True)
        text(x+28, y, label, 19, INK, True, limit=limit-28)

    title = tr("从猫到狗，REPA 的分类分数变化更集中",
               "Cat–dog interpolation shows a sharper score transition with REPA")
    text(LEFT, 44, title, 32 if zh else 28, INK, True, limit=1136)
    text(LEFT, 76, tr(
        "在各自的潜空间做线性插值，加噪至 t = 0.25 后用空类别去噪。两份 SiT 共用 SD-VAE 和相同噪声，均取第 100,000 步的 EMA 权重。",
        "Linear latent interpolation, then unconditional denoising from t = 0.25. Both 100k-step SiT EMAs share the SD-VAE and noise draws."),
        16.5, GRAY, limit=1136)
    line(LEFT, 95, RIGHT, 95, INK, 1.4)
    heading(LEFT, 126, "A", tr("波斯猫到金毛寻回犬", "Persian cat to golden retriever"), 550)
    text(902, 126, tr("图像对 0，种子 0", "Pair 0, seed 0"), 16, GRAY, align="right")
    heading(943, 126, "B", tr("4 对图像的均值", "Four-pair means"), 225)
    text(LEFT, 157, tr("狗端权重 α", "Dog weight α"), 15.5, GRAY)
    text(991, 157, tr("端点分差", "End gap"), 15.5, GRAY, align="mid")
    text(1110, 157, tr("最大单步占比", "Peak share"), 15.5, GRAY, align="mid")
    line(923, 111, 923, 520)
    # Place nine original tiles using PDF clipping. No pixels are retouched.
    x0, dx, tile = 151, 84, 79
    for i in range(9):
        text(x0+dx*i+tile/2, 157, f"{12.5*i:g}%", 16, BLUE if i in (3, 4) else GRAY,
             i in (3, 4), "mid")
    # See README for the published inference config used to identify the RAE model.
    epochs = ("≈20", "≈20", "≈800", "80")
    for j, name in enumerate(MODELS):
        y = 170 + 88*j + (9 if j >= 2 else 0)
        color = (INK, BLUE, GRAY, GRAY)[j]
        text(LEFT, y+33, NAMES[j], 16.8, color, True, limit=117)
        label = epochs[j] + tr(" 轮", " epochs") + ("*" if name == "rae" else "")
        text(LEFT, y+57, label, 14.8, GRAY, limit=116)
        with pdf.open(str(strips[name])) as source, pdf.open("pdf", source.convert_to_pdf()) as plate:
            edge = plate[0].rect.height
            assert plate[0].rect.width == 13*edge
            for i in range(9):
                x = x0+dx*i
                page.show_pdf_page(pdf.Rect(x, y, x+tile, y+tile), plate, 0,
                                   clip=pdf.Rect(edge*i, 0, edge*(i+1), edge))
        if j < 2:
            box(x0+3*dx-2, y-2, tile+dx+4, tile+4, border=color, width=2.5)
        text(991, y+47, f"{stats[name][GAP]:.3f}", 21, color, j < 2, "mid")
        text(1110, y+47, f"{stats[name][SHARE]:.2%}", 21, color, j < 2, "mid")
    line(LEFT, 346, 910, 346)
    line(939, 346, RIGHT, 346)
    text(LEFT, 551, tr(
        "轮数指扩散模型的 ImageNet 训练轮数。* 原版 RAE 的轮数根据发布配置推断。RAEv2 关闭内部引导。两种 RAE 的训练量和结构均与 SiT 不同。",
        "ImageNet diffusion epochs. *RAE estimate from the released configuration. RAEv2 uses no internal guidance. Training budgets differ across systems."),
        15, GRAY, limit=1136)
    line(LEFT, 569, RIGHT, 569)

    heading(LEFT, 604, "C", tr("例图中，最大变化都发生在 37.5% 到 50% 之间",
                                "Both scores jump most from 37.5% to 50%"), 535)
    text(LEFT, 632, tr("ResNet-50 的狗减猫分数，正值偏狗，负值偏猫。",
                        "ResNet-50 score, dog minus cat. Positive favors dog."), 15.5, GRAY)
    xs = [75 + i*58 for i in range(9)]

    def py(score):
        return 710 - score*15.5

    box(xs[3], 649, xs[4]-xs[3], 158, PALE)
    for q in (-6, -3, 0, 3):
        y = py(q)
        text(60, y+5, f"{q:+d}" if q else "0", 14, GRAY, align="right")
        line(xs[0], y, xs[-1], y, RULE if q else "96A5B4", 1, "[5 4] 0" if not q else None)
    for i in (0, 2, 3, 4, 6, 8):
        text(xs[i], 829, f"{12.5*i:g}%", 14, BLUE if i in (3, 4) else GRAY,
             i in (3, 4), "mid")
    for name, color in zip(MODELS[:2], (INK, BLUE)):
        q = scores[name]
        for i in range(8):
            line(xs[i], py(q[i]), xs[i+1], py(q[i+1]), color, 4 if i == 3 else 2.3,
                 "[7 4] 0" if name == "vanilla" else None)
        for x, v in zip(xs, q):
            marker(x, py(v), name, 4.3)
        label = f"{'Vanilla' if name == 'vanilla' else 'REPA'}   {q[4]-q[3]:+.2f}"
        if name == "vanilla":
            text(222, 690, label, 16.5, color, True, "right")
            line(230, 685, 272, py(q[3]+.4*(q[4]-q[3]))-4, color, 1.2)
        else:
            text(347, 745, label, 16.5, color, True)
            line(339, 740, 273, py(q[3]+.35*(q[4]-q[3]))+4, color, 1.2)
    text(307, 856, tr("狗端权重 α", "Dog weight α"), 15, GRAY, align="mid")

    line(582, 589, 582, 853)
    heading(610, 604, "D", tr("4 对图像的最大单步占比都升高",
                              "Peak share rises for all four pairs"), 558)
    text(610, 632, tr("每对先平均两个种子。逐种子比较，8 次中有 7 次升高。",
                      "Means over two seeds. Across seeds, 7 of 8 comparisons rise."), 15.5, GRAY)
    for x, name, label, color in [(727, "vanilla", "Vanilla", INK), (867, "repa", "REPA", BLUE)]:
        marker(x, 659, name)
        text(x+15, 664, label, 15, color, True)
    text(RIGHT, 664, tr("增幅（百分点）", "Change (pp)"), 14.5, GRAY, align="right")

    def px(share):
        return 710 + (share-.30)*1000

    for tick in (.3, .4, .5, .6):
        for mid in (712, 752, 792):
            line(px(tick), mid-10, px(tick), mid+10)
        text(px(tick), 851, f"{tick:.0%}", 14, GRAY, align="mid")
    for p in range(4):
        y = 692 + 40*p
        a, b = (pairs[name, p] for name in MODELS[:2])
        text(610, y+5, tr(f"图像对 {p}", f"Pair {p}"), 15, GRAY)
        line(px(a), y, px(b), y, "92ADC7", 2.5)
        marker(px(a), y, "vanilla")
        marker(px(b), y, "repa")
        text(px(a)-12, y+5, f"{a:.1%}", 15, INK, align="right")
        text(px(b)+12, y+5, f"{b:.1%}", 15, BLUE, True)
        text(RIGHT-13, y+6, f"{(b-a)*100:+.1f}", 17, BLUE, True, "right")

    line(LEFT, 875, RIGHT, 875, INK, 1.2)
    v, r, base = (stats[k][SHARE] for k in ("vanilla", "repa", "direct"))
    text(LEFT, 907, tr(
        f"两份 SiT 的平均端点分差都约为 7.96。REPA 的最大单步占比高出 {(r-v)*100:.2f} 个百分点，仍低于 SD-VAE 直接解码的 {base:.2%}。",
        f"Both SiT gaps are ≈7.96. REPA’s peak share is {(r-v)*100:.2f} percentage points higher. Direct SD-VAE decoding gives {base:.2%}."),
        18 if zh else 16, INK, True, limit=1136)
    text(LEFT, 937, tr(
        "端点分差 = 狗端分数 − 猫端分数。最大单步占比 = 最大一步的绝对分数变化 / 全部 8 步的绝对变化之和。占比高不能说明中间图更自然。",
        "Gap = score at dog − score at cat. Peak share = largest absolute change / sum of all 8 absolute changes. It does not measure image quality."),
        15, GRAY, limit=1136)
    doc.set_metadata({"title": title})
    doc.subset_fonts()
    out = ROOT / "private" / f"cat_dog_interpolation_{lang}.pdf"
    out.parent.mkdir(exist_ok=True)
    doc.save(out, garbage=4, deflate=True)
    doc.close()
    with pdf.open(out) as check:
        check[0].get_pixmap(dpi=144).save(out.with_suffix(".png"))
    print(out)


if __name__ == "__main__":
    data = measurements()
    for language in ("zh", "en"):
        draw(data, language)
