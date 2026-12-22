"""Aggregate each pair first, and render all paths without selecting the nicest seed."""
from collections import defaultdict
import csv
from html import escape
from io import StringIO
import json
import math
from statistics import mean

from records import ROOT, plan, tasks, read_shard, save_bytes, save_json, target

CODEC_LABELS = {"vae": "SD-VAE", "rae": "RAE · DINOv2-B", "raev2": "RAEv2 · DINOv3-L K7"}
NETWORK_LABELS = {"vanilla": "SiT · Vanilla", "repa": "SiT · REPA", "rae": "RAE · DiT-DH-XL",
                  "raev2": "RAEv2 · 完整网络", "raev2_ig": "RAEv2 · 内部引导"}


def model_label(codec, name):
    return CODEC_LABELS[codec] if name == "direct" else NETWORK_LABELS[name]


def effects(item, points):
    rows = item["rows"]
    line = rows[:points]
    source = [line[0], line[-1]]
    out = {}
    x = [r["dog_minus_cat"] for r in line]
    out["endpoint_margin_gap"] = x[-1] - x[0]
    out["cat_endpoint_mass"] = line[0]["cat_mass"]
    out["dog_endpoint_mass"] = line[-1]["dog_mass"]
    out["mid_pet_mass"] = line[points//2]["dog_mass"] + line[points//2]["cat_mass"]
    out["mid_latent_rms"] = line[points//2]["latent_in_rms"]
    variations = [abs(b - a) for a, b in zip(x, x[1:])]
    out["largest_step_share"] = max(variations) / sum(variations) if sum(variations) else 0
    out["monotone_fraction"] = mean(b >= a for a, b in zip(x, x[1:]))
    for kind in ("toward", "random"):
        edits = [next(r for r in rows if r["path"] == label + "_" + kind) for label in ("cat", "dog")]
        out[kind + "_margin"] = mean(sign * (r["dog_minus_cat"] - q["dog_minus_cat"])
                                     for sign, r, q in zip([1., -1.], edits, source))
        out[kind + "_rgb"] = mean(r["rgb_shift"] for r in edits)
        out[kind + "_latent_gain"] = mean(r["output_shift"] / r["input_shift"] for r in edits)
        # Both inputs see the same epsilon, so their separation at t is exactly
        # (1-t) times the clean separation in the linear forward process.
        out[kind + "_gain_from_noisy"] = out[kind + "_latent_gain"] / (1-item["task"][-1])
    out["excess_margin"] = out["toward_margin"] - out["random_margin"]
    return out


def columns(rows):
    return {k: mean(row[k] for row in rows) for k in rows[0]}


def write_csv(path, rows):
    buf = StringIO()
    table = csv.DictWriter(buf, fieldnames=list(rows[0]))
    table.writeheader()
    table.writerows(rows)
    save_bytes(path, buf.getvalue().encode("utf-8"))


def aggregate(cfg, items):
    all_rows, pair_rows, grouped = [], [], defaultdict(list)
    paired_inputs = {}
    for item in items:
        codec, name, pair, seed, t = item["task"]
        hashes = item["input_sha256"]
        if hashes != paired_inputs.setdefault(pair, hashes):
            raise ValueError(f"Different input images in pair {pair}, cannot compare outputs")
        meta = dict(codec=codec, model=name, pair=pair, seed=seed, noise=t)
        all_rows.extend(dict(**meta, **r) for r in item["rows"])
        grouped[codec, name, t, pair].append(effects(item, cfg["points"]))
    strata = defaultdict(list)
    for (codec, name, t, pair), replicate in grouped.items():
        assert len(replicate) == len(cfg["seeds"])
        data = columns(replicate)
        strata[codec, name, t].append(data)
        baseline = columns(grouped[codec, "direct", 0., pair])
        data["excess_margin_minus_direct"] = data["excess_margin"] - baseline["excess_margin"]
        pair_rows.append(dict(codec=codec, model=name, noise=t, pair=pair, **data))
    summary = []
    for (codec, name, t), pairs in strata.items():
        assert len(pairs) == len(cfg["pairs"])
        summary.append(dict(codec=codec, model=name, noise=t, pairs=len(pairs), **columns(pairs)))
    differences = paired_deltas(cfg, pair_rows, "vae", "vanilla", "repa")
    return all_rows, pair_rows, summary, differences


def paired_deltas(cfg, pair_rows, codec, first, second):
    """Compare seeds averaged within each pair at a fixed codec and noise level."""
    if not {first, second}.issubset(cfg["denoisers"]):
        return []
    table = {(r["model"], r["noise"], r["pair"]): r for r in pair_rows if r["codec"] == codec}
    differences = []
    for t in cfg["noise"]:
        for p in range(len(cfg["pairs"])):
            a, b = table[first, t, p], table[second, t, p]
            delta = {k: b[k] - a[k] for k in a if k not in ("codec", "model", "noise", "pair")}
            differences.append(dict(pair=p, noise=t, **delta))
    return differences


def trajectory_chart(series, maximum=None):
    """Plot scores at the actual interpolation coordinates on shared axes."""
    curves = []
    for item in series:
        codec, model, _, _, t = item["task"]
        label = model_label(codec, model)
        if t:
            label += f"  ·  t = {t:g}"
        points = [(r["alpha"], r["dog_minus_cat"]) for r in item["rows"] if r["path"] == "linear"]
        curves.append((escape(label), points))
    if maximum is None:
        maximum = max(1, math.ceil(max(abs(y) for _, ps in curves for _, y in ps)))
    height = max(288, 60 + len(curves) * 25)
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 880 {height}" '
             'role="img" aria-label="各组线性插值的狗减猫分数" font-size="13" fill="#304560">']
    for score in (-maximum, 0, maximum):
        y = 132 - 106 * score / maximum
        parts.append(f'<text x="43" y="{y+5}" text-anchor="end">{score}</text>'
                     f'<path stroke="#b9c5d4" d="M50 {y}H605"/>')
    for a in (0, 0.25, 0.5, 0.75, 1):
        x = 50 + 555 * a
        parts.append(f'<path stroke="#dbe2ea" d="M{x} 26V238"/>'
                     f'<text x="{x}" y="262" text-anchor="middle">{a:g}</text>')
    parts.append('<text x="328" y="282" text-anchor="middle">插值比例 α（猫 → 狗）</text>')
    palette = ("#147b76", "#894db4", "#c05316", "#205db2", "#b51557", "#5f701b", "#00759c", "#795139")
    for i, (name, points) in enumerate(curves):
        color = palette[i % len(palette)]
        locs = [(50 + 555*a, 132 - 106*s/maximum) for a, s in points]
        coords = " ".join(f"{x:.3f},{y:.3f}" for x, y in locs)
        y_key = 31 + i*25
        parts.append(f'<g><title>{name}</title>'
                     f'<polyline points="{coords}" fill="none" stroke="{color}" stroke-width="2.25"/>'
                     f'<path stroke="{color}" stroke-width="3" d="M630 {y_key}h20"/>'
                     f'<text x="657" y="{y_key+4}">{name}</text>')
        for (x, y), (a, val) in zip(locs, points):
            parts.append(f'<circle cx="{x:.3f}" cy="{y:.3f}" r="3" fill="{color}">'
                         f'<title>{name} · α={a:g} · {val:.3f}</title></circle>')
        parts.append('</g>')
    return "".join(parts) + "</svg>"


def gallery(cfg, items):
    # PNGs stay in the experiment directory. A relative image strip lets us inspect
    # the same-pair paths and the random controls at their original resolution.
    payload = []
    grouped = defaultdict(list)
    for item in items:
        codec, name, pair, seed, t = item["task"]
        grouped[f"{pair}/{seed}"].append(item)
        path = target(cfg, item["task"]).with_suffix(".png")
        payload.append(dict(name=model_label(codec, name), pair=pair, seed=seed, t=t,
                            img="../"+str(path.relative_to(ROOT)), rows=item["rows"],
                            sources=item["sources"]))
    page = """<!doctype html><html lang="zh"><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>猫狗插值与配对扰动</title>
<style>
body{max-width:1450px;margin:2em auto;padding:0 3%;color:#142239;background:#f6f7f9;font:16px/1.6 system-ui}
h1,h3,p{margin:.45em 0} select{font-size:1em;padding:.35em;margin-right:1em}
article{margin:1.2em 0;background:white;padding:1em;border:1px solid #d9dee7;border-radius:8px}
.grid{display:grid;gap:3px;font:13px/1.65 system-ui;text-align:center} canvas{display:block;width:100%}
small{color:#485772} b{font-variant-numeric:tabular-nums;color:#0d716b}
svg{display:block;width:100%;max-width:1060px;margin:1em auto} svg g:hover polyline{stroke-width:4}
</style><h1>从猫到狗</h1>
<p>同一表示内的插值点共用噪声。绿色数字是独立 ResNet-50 的狗减猫分类分数，正值偏狗，负值偏猫。下方百分数是猫与狗的概率总和，过低时应谨慎解读。</p>
<p>RAE 和 RAEv2 使用不同编码器和扩散模型。RAEv2 两种推理共用训练权重，切换内部引导只改变采样时两个预测头的组合。</p>
<label>图像对 <select id="pair"></select></label><label>随机种子 <select id="seed"></select></label>
<div id="panels"></div>
<script>
const data=__PAYLOAD__;
const charts=__CHARTS__;
const panels=document.getElementById("panels");
const ids=["pair","seed"];
for(const key of ids){
 const sel=document.getElementById(key);
 for(const k of new Set(data.map(d=>d[key]))) sel.add(new Option(String(k),k));
 sel.onchange=draw;
}
function draw(){
 panels.replaceChildren();
 const shown=data.filter(d=>ids.every(k=>d[k]===Number(document.getElementById(k).value)));
 const source=document.createElement("p");
 source.textContent="原图分类  "+shown[0].sources.map(s=>s.top1).join(" → ");
 panels.append(source);
 const plot=document.createElement("article");
 plot.innerHTML=charts[shown[0].pair+"/"+shown[0].seed];
 panels.append(plot);
 for(const d of shown){
  const block=document.createElement("article");
  const title=document.createElement("h3");
  title.textContent=d.name+(d.t?"   加噪比例 "+d.t:"   直接解码");
  block.append(title);panels.append(block);
  const img=new Image();
  img.onload=()=>{
   const names={linear:"线性插值",radial_control:"范数对照",cat_toward:"猫向狗",cat_random:"猫加随机扰动",dog_toward:"狗向猫",dog_random:"狗加随机扰动"};
   for(const type of ["linear","radial_control","edits"]){
    const rows=d.rows.map((r,i)=>({...r,i})).filter(r=>type==="edits"?r.path.includes("_")&&r.path!=="radial_control":r.path===type);
    if(!rows.length)continue;
    const label=document.createElement("p");label.textContent=names[type]||"等长扰动";block.append(label);
    const grid=document.createElement("div");grid.className="grid";
    grid.style.gridTemplateColumns="repeat("+rows.length+",minmax(0,1fr))";
    if(type==="edits")grid.style.maxWidth="760px";
    for (const r of rows){
     const box=document.createElement("div");const canvas=document.createElement("canvas");
     canvas.width=canvas.height=img.height;
     canvas.getContext("2d").drawImage(img,r.i*img.height,0,img.height,img.height,0,0,img.height,img.height);
     box.append(canvas);
     box.append(type==="edits"?names[r.path]:"α "+Number(r.alpha.toFixed(3)));
     const score=document.createElement("b");score.textContent="  "+r.dog_minus_cat.toFixed(2);
     const mass=document.createElement("small");mass.textContent=((r.dog_mass+r.cat_mass)*100).toFixed(1)+"% · "+r.top1;
     box.append(score,document.createElement("br"),mass);
     grid.append(box);
    }
    block.append(grid);
   }
  };
  img.src=d.img;
 }
}
draw();
</script></html>"""
    charts = {}
    for key, series in grouped.items():
        # Keep the vertical scale fixed for a given pair and seed across noise levels.
        bound = max(1, math.ceil(max(abs(r["dog_minus_cat"]) for item in series
                                    for r in item["rows"] if r["path"] == "linear")))
        by_noise = defaultdict(list)
        for item in series:
            by_noise[item["task"][-1]].append(item)
        charts[key] = "".join(
            ("<h3>直接解码</h3>" if t == 0 else f"<h3>加噪比例 {t:g}</h3>")
            + trajectory_chart(rows, bound) for t, rows in sorted(by_noise.items()))
    return (page.replace("__PAYLOAD__", json.dumps(payload, allow_nan=False))
            .replace("__CHARTS__", json.dumps(charts))).encode()


def main():
    cfg = plan()
    items = []
    for task in tasks(cfg):
        item = read_shard(cfg, task)
        if item is None:
            raise ValueError(f"Missing or invalid shard {task}")
        items.append(item)
    rows, pairs, summary, differences = aggregate(cfg, items)
    out = ROOT / "results"
    write_csv(out / "paths.csv", rows)
    write_csv(out / "by_pair.csv", pairs)
    write_csv(out / "summary.csv", summary)
    if differences:
        write_csv(out / "repa_minus_vanilla.csv", differences)
    guidance = paired_deltas(cfg, pairs, "raev2", "raev2", "raev2_ig")
    if guidance:
        write_csv(out / "raev2_ig_minus_unguided.csv", guidance)
    save_bytes(ROOT / "private" / "gallery.html", gallery(cfg, items))
    save_json(out / "done.json", dict(plan=cfg, shards=len(items), rows=len(rows), summary=summary))
    print("Verified", len(items), "shards and", len(rows), "rows")


if __name__ == "__main__":
    main()
