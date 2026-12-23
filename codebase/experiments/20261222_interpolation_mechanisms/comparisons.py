"""Summarize complete paired subsets only, including diagnostics for confounds."""
from collections import defaultdict
from statistics import mean
import ledger


def audit(cfg, tasks, paths, points, layers, patches):
    """All rows are typed, as emitted by summarize.py; no reclassification."""
    size=len(cfg["cases"])
    ref=[i for i,c in enumerate(cfg["cases"]) if c["controls"]]
    direct=["vae_direct","rae_direct","raev2_direct"]
    if size!=20 or len(ref)!=4 or cfg["layers"]!=list(range(1,29)):
        return ""
    txt=["# 插值实验对照结果","",f"已校验 {tasks} / {len(list(ledger.tasks(cfg)))} 个分片。下表只展示各自所需样本全部齐备的行。",""]
    def table(title,body,cols,rows):
        if not rows:
            return
        txt.extend(["## "+title,"",body,"","| "+" | ".join(cols)+" |","| "+" | ".join(["---"]*len(cols))+" |"])
        for r in rows:
            txt.append("| "+" | ".join(map(str,r))+" |")
        txt.append("")
    def avg(items,k):
        return mean(r[k] for r in items)
    def metric(items,k):
        return f"{avg(items,k):.4f}"
    by_path=defaultdict(dict)
    for r in paths:
        by_path[r["model"],r["t"],r["path"]][r["pair"],r["seed"]]=r
    names={"vae_direct":"VAE","rae_direct":"RAE","raev2_direct":"RAEv2",
           "vanilla":"VAE + SiT","repa":"VAE + SiT REPA","rae":"RAE","raev2":"RAEv2","raev2_ig":"RAEv2 + IG"}
    all_cases=set(range(size))
    def get(m,t,k,pairs=ref):
        group=by_path[m,t,k]
        keys=[(p,s) for p in pairs for s in (cfg["seeds"] if t else [None])]
        return [group[key] for key in keys] if all(key in group for key in keys) else []
    def peak_stats(items):
        valid=[r for r in items if r["peak_signed"] is not None]
        return f"{sum(r['peak_signed']<0 for r in valid)}/{len(valid)}"
    def parts(items):
        return f"{sum(r['hits_both'] for r in items)}/{len(items)}"
    rows=[]
    for m in direct:
        line=get(m,0,"linear",all_cases)
        if not line: continue
        encoded=get(m,0,"encode_blend")
        radial=get(m,0,"radial")
        pairs=[r for r in line if r["group"]=="shift"]
        assert len(pairs)==4
        rows.append([names[m],metric(line,"mid_rgb"),f"{sum(r['mid_fine_match'] for r in line)}/20",
                     metric(encoded,"mid_output_delta"),metric(radial,"mid_output_delta"),
                     f"{sum(r['mid_center']<r['mid_double'] for r in pairs)}/4"])
    table("直接解码","前两列数值覆盖 20 对输入。细类一致指中点的第一名与任一端输出相同。换顺序和恢复长度分别计算相对同一线性中点的 RGB 均方根差，覆盖原始 4 对猫狗。末列统计同图平移中，输出比起两端重建的均值更接近未平移原图的次数。",
          ["表示","离像素平均","细类一致","换顺序","恢复长度","更近原图"],rows)
    rows=[]
    for m in cfg["denoisers"]:
        for t in cfg["noise"]:
            line=get(m,t,"linear")
            if not line: continue
            snr=get(m,t,"snr")
            assert len(line)==len(snr)
            la=get(m,t,"label_a")
            lb=get(m,t,"label_b")
            rows.append([names[m],t,parts(line),parts(snr),f"{avg(line,'peak_share'):.1%}",peak_stats(line),
                         f"{avg(lb,'mid_margin')-avg(la,'mid_margin'):+.3f}"])
    table("原始猫狗的噪声与标签对照","每行是 4 对 × 2 种子。双端正确要求家猫和家犬分别为两端第一名所属大类。匹配信噪比时固定目标为单位 RMS 在该 t 下的期望信噪比，实际 t 逐点变化。负跳变表示绝对值最大的一步反向偏猫。末列固定中点，用狗标签减猫标签的狗减猫分数。",
          ["系统","t","空标签双端正确","匹配后双端正确","最大单步占比","负跳变","换标签分数差"],rows)
    rows=[]
    for a,b in [("vanilla","repa"),("raev2","raev2_ig")]:
        for t in cfg["noise"]:
            for mode in ["linear","radial","slerp","snr"]:
                x,y=get(a,t,mode),get(b,t,mode)
                if not x or not y: continue
                both=[(r,s) for r,s in zip(x,y,strict=True) if r["hits_both"] and s["hits_both"]]
                rows.append([names[b],t,mode,f"{(avg(y,'peak_share')-avg(x,'peak_share'))*100:+.2f}",
                             f"{sum(s['peak_share']>r['peak_share'] for r,s in zip(x,y))}/{len(x)}",
                             f"{len(both)}/{len(x)}",
                             f"{mean(s['peak_share']-r['peak_share'] for r,s in both)*100:+.2f}" if both else "—"])
    table("配对差值","SiT 比较两份训练权重，计算 REPA 减 Vanilla。RAEv2 比较同一份权重，计算开启 IG 减关闭 IG。最大单步占比是最大绝对分数变化与全程绝对变化总和的比值。差值以百分点计。最后一列只看两模型都能保住两个端点的样本，样本构成可随条件变化。",
          ["比较","t","路径","占比差","占比增加","均双端正确","条件占比差"],rows)
    rows=[]
    for m in cfg["denoisers"]:
        for t in cfg["noise"]:
            for group in dict.fromkeys(c["group"] for c in cfg["cases"]):
                ids=[i for i,c in enumerate(cfg["cases"]) if c["group"]==group]
                line=get(m,t,"linear",ids)
                if not line: continue
                rows.append([names[m],t,group,len(ids),metric(line,"mid_rgb"),f"{avg(line,'mid_fine_match'):.1%}",
                             metric(line,"mid_center") if group=="shift" else "—",
                             metric(line,"mid_double") if group=="shift" else "—"])
    table("按构图与类别分组","有些图像跨组复用。shift 的两端是同一张图，不能用标签区分位置。最后两列均为 RGB 均方根差，具体分组见运行计划。",["系统","t","组","对数","离像素平均","细类一致","离原图","离双影"],rows)
    by_layer=defaultdict(dict)
    for r in layers:
        if r["alpha"]==.5:
            by_layer[r["t"],r["layer"],r["model"]][r["pair"],r["seed"]]=r
    rows=[]
    for t in cfg["noise"]:
        for n in cfg["layers"]:
            a,b=[by_layer[t,n,m] for m in ("vanilla","repa")]
            if a.keys()!=b.keys() or len(a)!=len(ref)*len(cfg["seeds"]):continue
            rows.append([t,n,*[f"{mean(b[j][k]-a[j][k] for j in a):+.4f}" for k in ["lds","deviation","dino_cka","cos_a","cos_b"]]])
    table("SiT 的逐层比较","相同噪声下 50% 插值点，REPA 减 Vanilla。偏离按两端距离归一化。CKA 比较该层与干净像素混合图的 DINOv2 空间特征。这里没有沿反向采样时间追踪。",["t","层","LDS","偏离","CKA","余弦 A","余弦 B"],rows)
    by_region=defaultdict(list)
    for r in patches:by_region[r["model"],r["t"],r["path"]].append(r)
    rows=[]
    for (m,t,k),items in by_region.items():
        expected=sum(k[6:] in cfg["cases"][p]["masks"] for p in ref)*(len(cfg["seeds"]) if t else 1)
        if len(items)!=expected:continue
        rows.append([names[m],t,k[6:],len(items),metric(items,"input_shift"),metric(items,"rgb_inside"),
                     metric(items,"rgb_outside"),f"{avg(items,'margin_shift'):+.3f}"])
    table("局部替换","猫图局部混入相同位置的 50% 狗特征，输入长度依区域而变。内外为每个像素的均方根差。耳朵只有一对可见，不能以种子数代替独立图像数。",["模型","t","位置","次数","特征位移","框内","框外","狗减猫变化"],rows)
    edits={(r["model"],r["t"],r["pair"],r["seed"],r["path"]):r for r in points
           if r["path"].startswith(("a_","b_"))}
    rows=[]
    for m in cfg["denoisers"]:
        for t in cfg["noise"]:
            keys=[(m,t,p,s) for p in ref for s in cfg["seeds"]]
            pairs=[(edits.get((*key,k+"_toward")),edits.get((*key,k+"_random")))
                   for key in keys for k in ("a","b")]
            if not all(a and b and a["input_shift"] and b["input_shift"] for a,b in pairs):
                continue
            forward,random=zip(*pairs)
            def gain(items):
                return f"{mean(r['output_shift']/r['input_shift'] for r in items):.3f}"
            rows.append([names[m],t,len(pairs),gain(forward),gain(random),metric(forward,"rgb_shift"),
                         metric(random,"rgb_shift"),sum(a["rgb_shift"]>b["rgb_shift"] for a,b in pairs)])
    table("端点附近的等长扰动","沿两端差向量移动 5%，与等长的随机方向配对。增益等于去噪后的特征位移除以加噪前的输入位移。两端和两个种子复用同一图像对。末列统计朝另一端移动引起的 RGB 变化更大的次数。",
          ["系统","t","次数","朝对端增益","随机增益","朝对端 RGB","随机 RGB","朝对端更大"],rows)
    return "\n".join(txt)+"\n"

