"""Reproduce native SQI failures on the frozen Windows 1 kHz pressure benchmark.

No edits to SO. Compile a temporary copy with a per-period observer. First call
the original logic, then record every period and simulate an invalid-period
score of zero. The latter is for diagnosis, not an approved quality policy.
"""
import ctypes as ct
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import pandas as pd

import bench_so_native as native

ROOT = Path(__file__).resolve().parent
DATA = ROOT/"validation/pressure_bench"
OUT = ROOT/"validation/pressure_sqi"
SOURCE = native.NATIVE/"abp_sqi.cpp"
COLUMNS = "start stop sis p1 p2 candidates c1 c2 c3 end70 site score initial_peak".split()
SITES = {242:"p1_before_sis",243:"p2_before_origin",245:"short_fallback"}
ARGMIN = "attempt to get argmin of an empty sequence"
CONVOLVE = "v cannot be empty"

# Insert before the first of the three vulnerable calls. A null observer
# leaves the original function intact, including its exception semantics.
OBSERVER = """
    if (observe) {
        observe[2] = sis; observe[3] = p1; observe[4] = p2; observe[12] = initial;
        observe[5] = static_cast<int>(peaks.size());
        for (int k=0; k<3; ++k)
            observe[6+k] = k < static_cast<int>(peaks.size()) ? peaks[k] : -1;
        const int end70 = static_cast<int>(0.7*n);
        observe[9] = end70;
        if (p1 > 0 && p1 < sis) observe[10] = 242;
        else if (p2 > 0 && p2 < (p1 > 0 ? p1 : sis)) observe[10] = 243;
        else if (!p1 && !p2 && end70 - sis < 2) observe[10] = 245;
        if (observe[10] && guard) return {};
    }
"""

WRAPPER = r"""
extern "C" __declspec(dllexport)
int trace_sqi(const double *raw, double *matrix, double *averages) {
    using namespace iabp::local_algorithm::native;
    try {
        const Signal x(raw, raw+6400);
        observe = nullptr;
        guard = false;
        int original = 0;
        try { averages[0] = assessAbpQuality(x,false).mean; }
        catch (const std::runtime_error &e) {
            std::string msg = e.what();
            if (msg == "attempt to get argmin of an empty sequence") original = 1;
            else if (msg == "v cannot be empty") original = 2;
            else return -1;
        }
        averages[1] = original;
        bool invalid = false;
        const auto bounds = pulseBoundaries(x,false,invalid);
        if (invalid) { averages[2] = 0; return 0; }
        if (bounds.size() < 2 || bounds.size() > 65) return -2;
        for (std::size_t i=1; i<bounds.size(); ++i) {
            observe = matrix + 13*(i-1);
            observe[0] = bounds[i-1]; observe[1] = bounds[i];
            const auto period = slice(x,bounds[i-1],bounds[i]);
            // Exercise the same throwing calls on each period in isolation.
            try {
                const double value = scorePeriod(period);
                if (observe[10]) return -3;
                observe[11] = value;
            } catch (const std::runtime_error &e) {
                if (!observe[10]) return -4;
                std::string expected = observe[10]==245 ? "v cannot be empty" :
                    "attempt to get argmin of an empty sequence";
                if (std::string(e.what()) != expected) return -5;
            }
        }
        // Offline what-if. Reject individual malformed periods before extrema.
        double scratch[13] = {};
        observe = scratch;
        guard = true;
        averages[2] = assessAbpQuality(x,false).mean;
        observe = nullptr;
        return static_cast<int>(bounds.size())-1;
    } catch (...) { observe = nullptr; return -6; }
}
"""


def build():
    src = SOURCE.read_text(encoding="utf8")
    anchors = {
        "Points periodLandmarks(const Signal& raw) {":
            "thread_local double* observe = nullptr;\nthread_local bool guard = false;\n",
        "    const int sis = peaks.empty() ?":
            "    const int initial = peaks.empty() ? -1 : peaks[0];\n",
        "    if (p1 > 0) o1 = extremum(x, sis, p1 + 1, false);":
            "    if (observe) observe[10] = 0;\n"+OBSERVER,
        "    if (failsQuickCheck(period, p)) return 1;":
            "    if (guard && observe && observe[10]) return 0;\n",
    }
    for anchor, insert in anchors.items():
        if src.count(anchor)!=1:
            raise ValueError("Unexpected SQI source layout")
        src = src.replace(anchor,insert+anchor)
    # Reuse the benchmark build flags and include paths only for this temporary DLL.
    OUT.mkdir(exist_ok=True,parents=True)
    with TemporaryDirectory(dir=OUT) as tmp:
        probe = Path(tmp)/"probe.cpp"
        probe.write_text("#include <string>\n"+src+WRAPPER,encoding="utf8")
        with patch.object(native,"SOURCES",[probe]):
            dll = ct.CDLL(str(native._build()))
    fn = dll.trace_sqi
    fn.argtypes = [np.ctypeslib.ndpointer(np.float64,shape=shape,flags="C_CONTIGUOUS")
                   for shape in ((6400,),(64,13),(3,))]
    return fn


def draw_examples(first):
    """Plot the measured SQI period next to the actual empty-interval endpoints."""
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    from matplotlib.font_manager import fontManager
    fontManager.addfont("C:/Windows/Fonts/msyh.ttc")
    plt.rcParams.update({"font.family":"Microsoft YaHei","axes.unicode_minus":False,
                         "font.size":10,"text.color":"#183149","axes.labelcolor":"#334b65"})
    cases = [
        ("pn","pn_hr200_132073","同一转折重复取峰",0,24,"主峰 sis","第一候选 p1"),
        ("pn","pn_hr80_264145","两个候选重定位后倒序",209,264,"第一候选 p1","第二候选 p2"),
        ("extra","vital_art_3519_2","主峰晚于备用搜索终点",220,358,"主峰 sis","70% 截止"),
    ]
    fig,axes=plt.subplots(3,2,figsize=(12,8.7),layout="constrained")
    fig.suptitle("SO 共享 SQI 的三类空区间    /    横轴为 SQI 分段内的毫秒数",fontsize=16)
    for i,(batch,key,title,lo,hi,left,right) in enumerate(cases):
        row = first.set_index("window_id").loc[key]
        with np.load(DATA/(batch+".npz")) as z:
            y=z[key][row.start:row.stop]/128.
        a,b=int(row.range_start),int(row.range_stop)-(row.site!=245)
        for j,ax in enumerate(axes[i]):
            ax.plot(y,color="#203952",lw=1.4)
            ax.grid(axis="y",color="#e0e9ef")
            ax.spines[["top","right"]].set_visible(False)
            ax.set_ylabel("mmHg")
            ax.set_xlabel("ms")
            if j==0:
                ax.set_title(f"{i+1}  {title}   ·   {key}",loc="left",fontsize=11)
                ax.set_xlim(0,len(y))
                ax.axvspan(lo,hi,color="#0a807e",alpha=.15)
                if i==0:
                    ax.axvline(row.initial_peak,color="#516d84",ls="--")
                    ax.text(row.initial_peak+4,max(y)-3,"原始转折 58",fontsize=9)
            else:
                ax.set_title(f"局部放大    {left} = {a}    >    {right} = {b}",loc="left",fontsize=11)
                low,high=min(y[lo:hi+1]),max(y[lo:hi+1])
                ax.set(xlim=(lo,hi),ylim=(low-.12*(high-low),high+.32*(high-low)))
                for x,caption,color,shift in [(a,left,"#ad4323",9),(b,right,"#06706b",-9)]:
                    ax.axvline(x,color=color,ls="--",lw=1)
                    ax.scatter(x,y[x],color=color,zorder=3)
                    ax.annotate(f"{caption}  {x}",(x,high+.11*(high-low)),xytext=(shift,0),
                                textcoords="offset points",ha="left" if shift>0 else "right",
                                color=color,fontsize=9)
    fig.savefig(OUT/"examples.png",dpi=130)
    plt.close(fig)


def diagnose():
    manifest = json.loads((DATA/"verified.json").read_text(encoding="utf8"))
    digest = lambda path: sha256(path.read_bytes()).hexdigest()
    for file in [SOURCE, SOURCE.with_suffix(".h"),native.NATIVE/"abp_sqi_coefficients.inc"]:
        assert digest(file)==manifest["source_sha256"][str(file)],file
    assert digest(DATA/"so_parity.csv")==manifest["output_sha256"]["so_parity.csv"]
    f = build()
    parity = pd.read_csv(DATA/"so_parity.csv",dtype=str,keep_default_na=False)
    base = parity[parity.route=="legacy"].set_index("window_id")
    other = parity[parity.route=="analysis"].set_index("window_id")
    assert base.native_error.equals(other.native_error) and base.native_sqi.equals(other.native_sqi)
    assert base.rejected_blocks.eq("0").all()
    rows,failures = [],[]
    for part,info in base.groupby("part"):
        filename = DATA/f"{part}.npz"
        assert digest(filename)==manifest["output_sha256"][filename.name]
        with np.load(filename) as archive:
            for key,r in info.iterrows():
                x = archive[key].astype(np.float64)
                matrix = np.zeros((64,13))
                averages = np.full(3,np.nan)
                count = f(x,matrix,averages)
                assert count>=0,(key,count)
                old,code,experiment = averages
                assert ("",ARGMIN,CONVOLVE)[int(code)]==r.native_error
                if not code:
                    assert old == float(r.native_sqi) == experiment,(key,old,r.native_sqi,experiment)
                assert np.isfinite(experiment)
                bad = []
                for i,period in enumerate(matrix[:count]):
                    if not period[10]:
                        continue
                    rec = {k:int(v) for k,v in zip(COLUMNS,period) if k!="score"}
                    a,b = rec["start"],rec["stop"]
                    origin = rec["p1"] or rec["sis"]
                    tag = SITES[rec["site"]]
                    rec.update(window_id=key,group=r.group,record=r.record,period=i+1,
                        first=int(not bad),cause=tag,n=b-a,
                        range_start=origin if rec["site"]==243 else rec["sis"],
                        range_stop={242:rec["p1"]+1,243:rec["p2"]+1,245:rec["end70"]}[rec["site"]],
                        excursion_mmHg=np.ptp(x[a:b])/128)
                    assert rec["range_stop"]-rec["range_start"] <= int(rec["site"]==245)
                    failures.append(rec)
                    bad.append(tag)
                assert bool(bad)==bool(code)
                if count:
                    assert abs(round(matrix[:count,11].mean(),4)-experiment)<0.00011
                rows.append(dict(window_id=key,group=r.group,record=r.record,
                    first_cause=bad[0] if bad else "",failed_periods=len(bad),periods=count,
                    native_error=r.native_error,python_error=r.web_error,original_mean=old,
                    diagnostic_zero_mean=experiment,any_other_nonzero=int((matrix[:count,11]>0).any())))
    data = pd.DataFrame(rows)
    traces = pd.DataFrame(failures)
    assert len(data)==manifest["inputs"] and data.window_id.is_unique
    bad = data[data.failed_periods>0]
    assert len(bad)==traces["first"].sum()
    OUT.mkdir(exist_ok=True,parents=True)
    data.to_csv(OUT/"all_windows.csv",index=False,encoding="utf-8-sig")
    traces.to_csv(OUT/"failed_periods.csv",index=False,encoding="utf-8-sig")
    first = traces[traces["first"]==1]
    draw_examples(first)
    print(pd.crosstab(first.group,first.cause,margins=True))
    print(pd.crosstab(first[first.group=="pn"].record,first.cause,margins=True))
    print("all failures",len(traces),traces.cause.value_counts().to_dict())
    print("multiple errors",bad.failed_periods.value_counts().sort_index().to_dict())
    print("diagnostic zero, nonzero",int((bad.diagnostic_zero_mean>0).sum()),
          ">=0.5",int((bad.diagnostic_zero_mean>=.5).sum()))
    print("matched previous status:",len(data),"unchanged success:",len(data)-len(bad))
    print(first.groupby("cause").head(2).to_string(index=False))


if __name__=="__main__":
    diagnose()
