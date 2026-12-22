"""Build the offline visual report and compare both pressure proxies within identical R-Rs."""
from html import escape
import json
import xml.etree.ElementTree as ET

import numpy as np
import pandas as pd

from bench_pressure_score import OUT, align_rebounds, METHODS

COLORS = dict(legacy="#ad5323",analysis="#3263a6",wk3="#0c796e",fast="#813bae",aligned="#aa3561")
LABEL = dict(legacy="Legacy",analysis="Analysis",wk3="WK3",fast="回升＋快搏",aligned="再回标 21 ms")
EXAMPLES = [
    ("core","mgh017_409943",500,2400,"IABP 双峰",
     "同一 R–R 内，按显著峰找谷得到 757 ms，按 R 后首个上升支找谷得到 963 ms。Legacy 报在 752 ms，WK3 报在 969 ms。两条虚线都没有独立 DN 标签。"),
    ("pn","pn_hr80_0",200,2300,"80 次/分",
     "第一个模板谷在 525 ms。WK3 等到了 910 ms 的负流量谷。改进版在确认压力回升后使用 542 ms 的正流量谷，回标后显示在 521 ms。"),
    ("pn","pn_hr200_0",0,1300,"200 次/分",
     "300 ms 周期短于原来的最短起点间隔。允许充分回落后的快速上升支，才能保留连续快搏。回标只移动显示位置。"),
    ("extra","vital_fem_1083_1",300,2250,"股动脉压",
     "回升规则使候选靠近较早的局部压力谷。该谷与改进方法都依赖波形形态，不能独立验证真实 DN。"),
    ("extra","vital_art_2295_1",3500,5350,"改进后多报",
     "在 4141–4864 ms 的峰间，WK3 报一次。放开快搏条件后，在 4318 和 4563 ms 各报一次。"),
    ("extra","mimic4_80666640_1",0,2000,"Analysis 更近",
     "在 916 ms 的局部谷附近，Analysis 报在 912 ms，WK3 报在 850 ms。改进版未能消除本次偏差。"),
    ("pn","pn_hr20_0",1100,3300,"20 次/分",
     "极慢模板上，改进版仍取过早的负流量谷。该窗 Legacy 没有输出，Analysis 在一个周期内给了多个点。"),
]


def same_cycles(c):
    # Use exactly the same R-Rs AND the same detector output for both references.
    keep = c[(c.usable==1)&(c.grade=="clear")&c.group.isin(["mgh_iabp","mgh_general"])]
    x = keep[(keep.kind=="first")&(keep.method=="wk3")][["group","record","window_id","a","b","ref"]]
    y = keep[(keep.kind=="shape")&(keep.method=="wk3")][["window_id","ref"]]
    z = x.merge(y,on="window_id",suffixes=("_first","_peak"))
    z = z[(z.a<=z.ref_peak)&(z.ref_peak<z.b)]
    z = z[~z.duplicated(["window_id","a"],keep=False)].copy()
    z["gap_ms"] = abs(z.ref_peak-z.ref_first)
    points = keep[keep.kind=="first"].pivot(index=["window_id","a"],columns="method",values="pos")
    z = z.join(points,on=["window_id","a"],validate="one_to_one")
    z.to_csv(OUT/"same_rr.csv",index=False)
    rows = []
    for group,g in z.groupby("group"):
        for method in METHODS:
            for ref in ("ref_first","ref_peak"):
                delta = (g[method]-g[ref]).abs()
                rows.append(dict(group=group,method=method,reference=ref,records=g.record.nunique(),
                    cycles=len(g),gap_gt100=int((g.gap_ms>100).sum()),only20_pct=100*(delta<=20).mean(),
                    only50_pct=100*(delta<=50).mean()))
    df = pd.DataFrame(rows)
    df.to_csv(OUT/"same_rr_summary.csv",index=False,float_format="%.4f")
    return df


def chart(c,batch,key,left,right):
    data = next(json.loads(line) for line in (OUT/(batch+"_detections.jsonl")).open(encoding="utf8")
                if json.loads(line)["window_id"]==key)
    data["aligned"] = align_rebounds(data["fast"])
    with np.load(OUT/(batch+".npz")) as d:
        x = d[key]/128.
    rows = c[(c.window_id==key)&(c.method=="wk3")]
    scale = lambda t: 125+(t-left)*860/(right-left)
    low,high = np.floor(min(x[left:right])/5)*5,np.ceil(max(x[left:right])/5)*5
    y = lambda p: 203-163*(p-low)/(high-low)
    svg = ['<svg viewBox="0 0 1010 430" font-family="Microsoft YaHei" xmlns="http://www.w3.org/2000/svg" role="img">',
           f'<title>{escape(key)} 各算法的 DN 样本时间</title>']
    def line(x1,y1,x2,y2,color,dash="none",w=1):
        svg.append(f'<line x1="{x1:.1f}" y1="{y1}" x2="{x2:.1f}" y2="{y2}" stroke="{color}" stroke-dasharray="{dash}" stroke-width="{w}"/>')
    def label(x0,y0,t,color="#52697b",anchor="end"):
        svg.append(f'<text x="{x0:.1f}" y="{y0}" text-anchor="{anchor}" fill="{color}" font-size="14">{t}</text>')
    for v in np.linspace(low,high,5):
        label(110,y(v)+5,f"{v:g}")
        line(125,y(v),985,y(v),"#dce6ed")
    label(110,18,"mmHg")
    label(110,412,"窗内 ms")
    step=200 if right-left<=2000 else 250
    for t in range(((left+step-1)//step)*step,right+1,step):
        line(scale(t),26,scale(t),390,"#e5ecf0")
        label(scale(t),412,t,anchor="middle")
    for r in rows.itertuples():
        if r.kind=="rr" and left<=r.a<right:
            line(scale(r.a),30,scale(r.a),205,"#8594a3","2 3")
            label(scale(r.a),20,"R",anchor="middle")
        if not left<=r.ref<right:
            continue
        color = "#07695e" if r.kind=="first" else "#b06916"
        line(scale(r.ref),32,scale(r.ref),389,color,"5 4",1.5)
        label(scale(r.ref),227,int(r.ref),color,"middle")
    seq = " ".join(f"{scale(i):.1f},{y(x[i]):.1f}" for i in range(left,right))
    svg.append(f'<polyline fill="none" stroke="#172f48" stroke-width="2" points="{seq}"/>')
    for i,(method,color) in enumerate(COLORS.items()):
        v = 253+i*31
        label(110,v+5,LABEL[method],color)
        line(125,v,985,v,"#dbe5ec")
        for j,t in enumerate(data[method]["dn"]):
            if not left<=t<right:
                continue
            u = scale(t)
            svg.append(f'<circle cx="{u:.1f}" cy="{v}" r="5" fill="{color}"/>')
            label(u+8 if u<952 else u-8,v+5,t,color,"start" if u<952 else "end")
    svg.append('</svg>')
    raw = "".join(svg)
    ET.fromstring(raw)
    return raw


def table(df,entries,metric="only50_pct"):
    head = "<tr><th>分组</th><th>区间数</th>"+"".join(f"<th>{m}</th>" for m in LABEL.values())+"</tr>"
    body = []
    for k,g,title in entries:
        part = df[(df.kind==k)&(df.group==g)].set_index("method")
        vals = part.loc[list(LABEL),metric]
        cells = "".join(f'<td class="{"best" if v==vals.max() else ""}">{v:.2f}%</td>' for v in vals)
        body.append(f"<tr><td>{title}</td><td>{int(part.cycles.iloc[0]):,}</td>{cells}</tr>")
    return '<div class="scroll"><table><thead>'+head+'</thead><tbody>'+"".join(body)+'</tbody></table></div>'


def main():
    s = pd.read_csv(OUT/"scores.csv")
    c = pd.read_csv(OUT/"cycles.csv.gz",dtype={"record":str})
    same = same_cycles(c).rename(columns={"reference":"kind"})
    panels=[]
    choices=[]
    rules=[]
    for n,(batch,key,a,b,title,caption) in enumerate(EXAMPLES):
        choices.append(f'<input type="radio" name="case" id="case{n}" {"checked" if n==0 else ""}><label for="case{n}">{title}</label>')
        rules.append(f"#case{n}:checked ~ .plots #chart{n} {{display:block}}")
        panels.append(f'<article id="chart{n}"><small>{key}</small><div class="scroll">{chart(c,batch,key,a,b)}</div><p>{caption}</p></article>')
    rr = [("rr","mgh_iabp","IABP 相关 · 筛选后"),("rr_all","mgh_iabp","IABP 相关 · 全部"),
          ("rr","mgh_general","其余 MGH · 筛选后"),("rr_all","mgh_general","其余 MGH · 全部")]
    matched = [("ref_first","mgh_iabp","IABP · R 后首峰"),("ref_peak","mgh_iabp","IABP · 显著峰"),
               ("ref_first","mgh_general","其余 MGH · R 后首峰"),("ref_peak","mgh_general","其余 MGH · 显著峰")]
    real = [("shape",k,t) for k,t in [("mgh_general","其余 MGH"),("mimic2","MIMIC-II"),("mimic4","MIMIC-IV"),
            ("vital_art","VitalDB ART"),("vital_fem","VitalDB FEM"),("challenge","CinC 2015 · 追加复核")]]
    pn = [("pn",k,t) for k,t in [("hr20","20 次/分"),("hr80","80 次/分"),("hr200","200 次/分"),
                                  ("gradual","渐变"),("random","随机")]]
    css = """
*{box-sizing:border-box}body{background:#eef3f5;color:#192f43;margin:0;font:16px/1.7 'Microsoft YaHei',sans-serif}
main{max-width:1080px;margin:0 auto;padding:36px 14px 60px}section,header{background:white;border:1px solid #d7e4e8;border-radius:12px;padding:22px 28px;margin-bottom:18px}
header{background:#123049;color:#fff;padding:30px}h1,h2,h3{line-height:1.35;margin:0 0 12px}
h1{font-size:30px}h2{font-size:22px}h3{font-size:17px;margin-top:18px}p{margin:9px 0}
small,footer,summary{color:#415f72}header small{color:#91dfd0;letter-spacing:1px}a{color:#04695c}
.scroll{overflow-x:auto}table{width:100%;border-collapse:collapse;white-space:nowrap;font-size:14px;font-variant-numeric:tabular-nums}
th,td{text-align:right;padding:10px 9px;border-bottom:1px solid #e1ebee}th:first-child,td:first-child{text-align:left}
th{font-weight:500;background:#edf3f6}.best{background:#e1f5ee;color:#005d4e;font-weight:bold}
input{position:absolute;opacity:0}label{padding:6px 11px;border-radius:5px;margin:3px;display:inline-block;cursor:pointer;background:#ecf2f6;font-size:14px}
input:checked+label{background:#14405c;color:white}input:focus-visible+label{outline:2px solid #139998}article{display:none;padding-top:10px}
svg{display:block;width:100%;min-width:780px;margin:auto}summary{cursor:pointer}details{margin-top:14px}
footer{padding:8px 20px} @media(max-width:660px){section,header{padding:16px}h1{font-size:24px}main{padding:12px 6px}}
@media print{article{display:block!important;break-inside:avoid}label{display:none}svg{min-width:0}section{break-inside:auto}table{font-size:11px}}
"""
    html = f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>WK3 与 SO 双算法 · 压力切迹回放</title>
<style>{css}{''.join(rules)}</style><main>
<header><small>2026.12.12　/　SO 7.4.1　/　5,199 个 6.4 秒窗</small>
<h1>WK3 在双峰波形上更常一搏报一点，定位优势取决于选哪个谷</h1>
<p>保留 SO 两条检测路径。普通动脉压上 Analysis 更贴近清晰局部谷。WK3 的回升确认值得继续验证，快搏放宽会增加部分双报。</p></header>
<section><h2>同一时间轴上的压力与报点</h2>
<p>按下方标签切换样本。橙线为显著峰后的形态谷或模拟 PN 谷，绿线为 R 后首峰的形态谷。圆点和数字是各算法标记的位置，单位为窗内毫秒。</p>
{''.join(choices)}<div class="plots">{''.join(panels)}</div>
<small>示例按分歧和失败模式选取。回升＋快搏为本轮试验版。最后一行只对回升新增的正流量谷回标 21 ms，确认时刻保持不变。</small></section>
<section><h2>每个完整 R–R 内恰有一个 DN 候选</h2>{table(s,rr,"one_pct")}
<p>筛选保留压力第 5、95 百分位位于 20–250 mmHg、二者差至少 10 mmHg，且 R–R 为 300–2,000 ms 的区间。全部行保留弱波、异常值和极端间隔。两组都不含另外抽取的专题窗和停泵窗。</p>
<small>分组按记录病历是否提及 IABP。泵状态不一定在整段记录内相同。心搏标记仅用于评分。</small></section>
<section><h2>同一搏换一个参照谷，排名就会变化</h2>
<p>固定 R–R 和算法输出，只切换参照谷。下面是只报一个点且距参照不超过 50 ms 的占比。</p>{table(same,matched)}
<p>IABP 相关组两个谷相差超过 100 ms 的有 963/2,156 搏，其余 MGH 只有 35/4,288 搏。两种算法选谷规则都缺少独立逐搏 DN 证实。</p></section>
<section><h2>真实压力中可见的显著峰后谷</h2>{table(s,real)}
<p>仅比较形态规则清晰的峰间区间。每个区间须恰报一点，并落在参考谷 ±50 ms 内。形态谷无法确认真实瓣关闭时间，尤其是反搏双峰波形。</p>
<details><summary>查看收紧到 ±20 ms 的敏感性分析</summary>{table(s,real,"only20_pct")}</details></section>
<section><h2>模拟 PN 模板的定位结果</h2>{table(s,pn)}
<p>5 条模板共 5,030 个完整峰间区间。N 的含义由模板峰谷及 RT 顺序推断。每行要求恰报一点并在 ±50 ms 内，SO 的共享质量计算报错计为未输出。</p>
<details><summary>查看 ±20 ms 结果</summary>{table(s,pn,"only20_pct")}</details>
<details><summary>仅保留各路径调用均成功的区间，±50 ms</summary>{table(s,[("pn_common",g,t) for _,g,t in pn])}</details>
<p>200 次/分时模板峰与谷只隔 42 ms。回标前快搏版 ±20 ms 为 0%，回标后为 99.51%，实际确认仍比模板谷晚约 39 ms。20 次/分没有改善。另一组 500 个二元模拟流量负谷上，表中各方法 ±50 ms 均未命中。</p></section>
<section><h2>如何解读</h2>
<p>主比较中的 WK3 固定外周阻力，压力起点间隔至少 1/3 秒。Legacy 使用 SO 的 C++ IEM，Analysis 使用 SO 的输入处理、解码及 CPU PyTorch 原权重。未运行板端 RKNN，也未测试设备控制。</p>
<p>共 170 窗因 SO 共享质量计算异常而两路都无输出，其中 118 窗来自 PN。未把接口失败从主分母删除。完整口径、置信区间、复跑命令及数据来源见方法报告。</p>
<p><a href="../../WK3压力位点对照.md">方法报告</a>　<a href="scores.csv">分组结果</a>　<a href="same_rr.csv">同搏两谷</a>　<a href="paired.csv">按记录配对</a>　<a href="windows.csv">逐窗状态</a>　<a href="cycles.csv.gz">逐区间明细</a>　<a href="so_parity.csv">实现核对</a></p></section>
<footer>本机离线回放 · 只评价共同输出的 DN 候选。未测试完整压力位点集合、临床效果和泵控时机。</footer></main></html>"""
    (OUT/"index.html").write_text(html,encoding="utf8")


if __name__=="__main__":
    main()
