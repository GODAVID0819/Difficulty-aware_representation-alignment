"""Read the saved cat/dog study in a text terminal. Figure export is optional."""
import argparse
import csv
from collections import defaultdict

from records import ROOT, plan, read_shard, target, tasks


SYSTEMS = {
    "vanilla": ("VAE + SiT", "vae"),
    "repa": ("VAE + SiT REPA", "vae"),
    "rae": ("RAE", "rae"),
    "raev2": ("RAEv2", "raev2"),
    "raev2_ig": ("RAEv2 + IG", "raev2"),
}


def terminal(pair, seed):
    with (ROOT / "results/paths.csv").open() as f:
        paths = defaultdict(list)
        for row in csv.DictReader(f):
            if (int(row["pair"]), int(row["seed"])) == (pair, seed):
                name = row["codec"] if row["model"] == "direct" else row["model"]
                paths[name, float(row["noise"])].append(row)
    if not paths:
        raise SystemExit("查不到这一组，请选 --pair 0 到 3 和 --seed 0 或 1")

    print(f"猫狗插值实验    图像对 {pair}    随机种子 {seed}")
    print("先看一个输入。固定 75% 猫特征 + 25% 狗特征，改变加噪程度。")
    print("下表是独立分类器给输出图的第一名，可能落在猫狗以外。")
    print("模型            直接解码           较少噪声 t=0.25    较多噪声 t=0.55")
    for net, (label, codec) in SYSTEMS.items():
        subset = [paths[codec, 0], paths[net, .25], paths[net, .55]]
        top = [next(r["top1"] for r in rows if r["path"] == "linear" and float(r["alpha"]) == .25)
               for rows in subset]
        print(f"{label:15} " + " ".join(f"{name:18}" for name in top).rstrip())

    print("\n实验一    改变混入狗特征的比例，从左到右读每一行。")
    print("分数为狗减猫，负数偏猫，正数偏狗。它衡量相对偏好，不能评价画质。")
    print("狗特征占比     " + "".join(f"{i/8*100:5g}%" for i in range(9)))
    for t in (0., .25, .55):
        print("直接解码" if not t else f"加噪后去噪    t = {t:g}")
        names = {"vae": "VAE", "rae": "RAE", "raev2": "RAEv2"} if not t else {
            k: v[0] for k, v in SYSTEMS.items()}
        for name, label in names.items():
            line = [r for r in paths[name, t] if r["path"] == "linear"]
            assert [float(r["alpha"]) for r in line] == [i/8 for i in range(9)]
            print(f"{label:15}" + "".join(f"{float(r['dog_minus_cat']):+6.2f}" for r in line))

    print("\n实验二    只移动猫狗特征距离的 5%，随机方向走同样远。")
    print("这里固定 t = 0.55，比较扰动与未扰动的去噪输出。")
    print("数字是 RGB 像素均方根差，越小表示画面改变越少。")
    print("模型              猫往狗走    猫随机走    狗往猫走    狗随机走")
    for name, (label, _) in SYSTEMS.items():
        shifts = {r["path"]: float(r["rgb_shift"]) for r in paths[name, .55]}
        print(f"{label:15}" + "".join(f"{shifts[k]:12.4f}" for k in
                                     ("cat_toward", "cat_random", "dog_toward", "dog_random")))
    print("\nVAE 两行比较两份训练权重。RAEv2 两行只切换推理内部引导 IG。")
    print("RAE 和 RAEv2 的编码器也不同，两行之差无法单独归因于 REPA。")
    print("\n全部 4 对、每对 2 个种子的平均结果    t = 0.55")
    print("猫端和狗端是分类器分给原类别组的概率。随机增益越小，扰动越弱。")
    print("随机增益 = 去噪后的特征位移 / 加噪前施加的随机位移。")
    print("模型              猫端       狗端      随机增益")
    with (ROOT / "results/summary.csv").open() as f:
        for r in csv.DictReader(f):
            if float(r["noise"]) == .55:
                print(f"{SYSTEMS[r['model']][0]:15}{float(r['cat_endpoint_mass']):8.1%}"
                      f"{float(r['dog_endpoint_mass']):11.1%}{float(r['random_latent_gain']):13.3f}")


def export(pair, seed):
    from PIL import Image, ImageDraw, ImageFont
    from matplotlib.font_manager import FontProperties, findfont

    cfg = plan()
    cache = {}
    for task in tasks(cfg):
        codec, net, p, s, t = task
        if (p, s) != (pair, seed):
            continue
        item = read_shard(cfg, task)
        if item is None:
            raise ValueError(f"Invalid shard {task}")
        with Image.open(target(cfg, task).with_suffix(".png")) as strip:
            assert strip.width == strip.height * len(item["rows"])
            cache[codec if net == "direct" else net, t] = strip.convert("RGB"), item["rows"]

    ink, grey, teal = "#142b41", "#4a6278", "#006d66"
    def font(px, bold=False):
        family = FontProperties(family="DejaVu Sans", weight="bold" if bold else "normal")
        return ImageFont.truetype(findfont(family), px)

    def page(title, subtitle, heads, lines, width, note):
        cell = (width - 240) // len(heads)
        side = cell-8
        height = 154 + len(lines)*(cell+30) + 55
        image = Image.new("RGB", (width, height), "white")
        draw = ImageDraw.Draw(image)
        draw.text((26, 18), title, font=font(29, True), fill=ink)
        draw.text((28, 65), subtitle, font=font(18), fill=grey)
        for j, head in enumerate(heads):
            draw.text((212+cell*j+side//2, 123), head, font=font(18, True), fill=teal, anchor="mm")
        for i, (label, descriptor, slots) in enumerate(lines):
            y = 150 + i*(cell+30)
            draw.text((24, y+side//2-15), label, font=font(19, True), fill=ink, anchor="lm")
            draw.text((24, y+side//2+15), descriptor, font=font(16), fill=grey, anchor="lm")
            for j, (name, t, col, metric) in enumerate(slots):
                strip, rows = cache[name, t]
                n = strip.height
                crop = strip.crop((col*n,0,(col+1)*n,n))
                x = 212 + j*cell
                image.paste(crop.resize((side, side), Image.Resampling.LANCZOS), (x,y))
                row = rows[col]
                if metric == "score":
                    text = f"{row['dog_minus_cat']:+.2f}"
                elif metric == "shift":
                    text = f"RGB change {row['rgb_shift']:.4f}" if col else "Reference"
                else:
                    text = row["top1"]
                size = min(17, int(17 * (side-4) / max(1, font(17).getlength(text))))
                draw.text((x+side//2,y+side+15),text,font=font(size),fill=ink,anchor="mm")
        draw.line((25,height-56,width-25,height-56),fill="#cedbe1")
        draw.text((26,height-35),note,font=font(16),fill=grey,anchor="lm")
        return image

    key = f"Pair {pair}  /  seed {seed}"
    systems = ("vanilla", "rae", "raev2")
    first = page("01   Keep the mix fixed. Change the noise.",
                 f"{key}     75% cat features + 25% dog features in each space.",
                 ["VAE + SiT", "RAE", "RAEv2"],
                 [(label, detail, [(name if t else SYSTEMS[name][1], t, 2, "top") for name in systems])
                  for t, label, detail in [(0., "Direct", "Decoder only"), (.25,"Less noise","t = 0.25"),
                                           (.55,"More noise","t = 0.55")]], 950,
                 "Under each image is the top ImageNet label from an independent ResNet-50.")
    second = page("02   Walk from the cat to the dog.",
                  f"{key}     t = 0.25. Columns show the fraction of dog features.",
                  ["0%","25%","37.5%","50%","62.5%","75%","100%"],
                  [(label, "Denoised", [(net,.25,j,"score") for j in (0,2,3,4,5,6,8)])
                   for net,(label,_) in SYSTEMS.items()], 1325,
                  "Dog minus cat score. Negative favors cat, positive favors dog. Seven of the nine positions are shown.")
    third = page("03   Move only 5% of the distance.",
                 f"{key}     Start from the cat. All three columns are denoised from t = 0.55.",
                 ["No edit","Toward the dog","Random, same length"],
                 [(SYSTEMS[net][0], "t = 0.55", [(net,.55,j,"shift") for j in (0,9,10)]) for net in systems],
                 950, "RGB change is the pixel RMS difference from the first image in that row. Smaller means less change.")
    out = ROOT / "private"
    out.mkdir(exist_ok=True)
    prefix = f"example-p{pair}-s{seed}"
    for i, image in enumerate((first,second,third),1):
        image.save(out/f"{prefix}-{i}.png")
    first.save(out/f"{prefix}.pdf", save_all=True, append_images=[second,third], resolution=130, quality=96)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pair", type=int, default=0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--export", action="store_true", help="also save three PNGs and a PDF")
    args = parser.parse_args()
    terminal(args.pair, args.seed)
    if args.export:
        export(args.pair, args.seed)
