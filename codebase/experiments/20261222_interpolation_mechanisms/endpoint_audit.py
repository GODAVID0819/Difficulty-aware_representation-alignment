"""Audit the completed cat/dog controls in the saved SiT outputs. No new inference."""
from functools import lru_cache
from statistics import mean
import ledger
from summarize import pet

cfg = ledger.config()
models = ["vanilla","repa"]
original = [p for p,c in enumerate(cfg["cases"]) if c["pet_contrast"] and c["controls"]]
added = [p for p,c in enumerate(cfg["cases"]) if c["pet_contrast"] and not c["controls"]]
assert original==[0,1,2,3] and added==[8,9,10,11]
t=.55


@lru_cache(None)
def samples(p,s,m,noise=t):
    job=("vae",m,p,s,noise)
    d=ledger.read(cfg,job)
    if d is None:
        raise RuntimeError(job)
    return {(r["path"],r["alpha"]):r for r in d["rows"]}


def compare(group,k,a,noise=t):
    rows=[]
    for p in group:
        for s in cfg["seeds"]:
            u,w=[samples(p,s,m,noise)[k,a] for m in models]
            assert all(u[f]==w[f]==1000 for f in ["label"])
            assert abs(u['time']-w['time'])<1e-4 and abs(u['latent_rms']-w['latent_rms'])<1e-4
            rows.append((p,s,u,w))
    return rows


def correct(r,a):
    label = pet(r["top1"])
    return label!="other" if a==.5 else label==("cat" if a==0 else "dog")


def hits(data,col,a):
    return {(p,s) for p,s,x,y in data if correct([x,y][col],a)}


if __name__=="__main__":
    lines=["# 去噪后，分类器还认得出输入吗？","",
           "两份 SiT 共用 VAE 和相同随机数，输入空类别。每格给出普通 SiT 和 REPA 权重的命中次数。纯猫、纯狗要求第一名属于对应大类。中点没有唯一正确答案，只检查第一名是否属于猫或狗，不代表画质。","",
           "| 输入 | 加噪系数 | 配对次数 | 纯猫 | 一半猫一半狗 | 纯狗 |",
           "| --- | --- | --- | --- | --- | --- |"]
    for title,group in [("最初四对", original),("新增四对",added),("八对合计", original+added)]:
        for noise in cfg["noise"]:
            cells=[]
            for a in [0.,.5,1.]:
                rows=compare(group,"linear",a,noise)
                cells.append(" → ".join(str(len(hits(rows,i,a))) for i in range(2)))
            lines.append(f"| {title} | {noise} | {len(rows)} | "+" | ".join(cells)+" |")
    lines+=["","八组配对只涉及四张猫照片。每对图复用两个种子，新增配对仍复用这些猫。两份检查点的来源和训练精度有区别。","",
            "## 原始四张猫的逐次核对","","每行都是纯猫输入。右边两列根据输入能量减少加噪量，让起始信噪比等于单位均方根特征在 0.55 下的期望值。两份权重使用相同的调整规则。加粗表示分类器第一名为家猫。","",
            "| 图与种子 | 普通 0.55 | REPA 0.55 | 调整后 t | 普通调整后 | REPA 调整后 |","| --- | --- | --- | --- | --- | --- |"]
    base,adjusted=[compare(original,k,0.) for k in ["linear","snr"]]
    def tag(r):
        return f"**{r['prediction']}**" if correct(r,0.) else r["prediction"]
    for (p,s,x,y),(p2,s2,z,w) in zip(base,adjusted,strict=True):
        assert (p,s)==(p2,s2)
        lines.append(f"| P{p} / {s} | {tag(x)} | {tag(y)} | {z['time']:.3f} | {tag(z)} | {tag(w)} |")
    gain=hits(base,1,0.)-hits(base,0,0.)
    assert hits(adjusted,0,0.)==hits(adjusted,1,0.) and gain<=hits(adjusted,0,0.)
    a,b=[mean(row[j]["cat_mass"] for row in adjusted) for j in (2,3)]
    lines+=["",f"固定 0.55 时，REPA 多命中的 {len(gain)} 次也都被调低噪声后的普通 SiT 命中。调整后，两份权重命中同样的 {len(hits(adjusted,0,0.))} 次，分类器分给家猫的平均概率仍有差异，分别为 {a:.1%} 和 {b:.1%}。","",
            "改变加噪起点也改变了去噪区间。这个对照只能表明分类结果对噪声敏感，不能用它解释训练机制。"]
    note="\n".join(lines)+"\n"
    ledger.write(ledger.ROOT/"results/endpoint_audit.md",note.encode())
    print(note)
