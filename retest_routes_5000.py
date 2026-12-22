"""Both five-second CPU routes, before and after the conservative SQI fix.

Run after retest_sqi_5000.py. Each version uses its own local source copies.
Only adapt the frozen WK3 harness dimensions, input crop and output path.
"""
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys

from retest_so_sqi import (DATA, OUT, ROOT, SO, WEB, FIX, PARTS, apply_patch,
                           configure, pinned)

HERE = OUT / "5000"


def stage():
    frozen = json.loads((DATA / "verified.json").read_text(encoding="utf8"))
    reference = json.loads((HERE / "summary.json").read_text(encoding="utf8"))
    hashes = frozen["source_sha256"]
    shape = SO / "components/local_algorithm/src/window_shape.h"
    cpp = pinned(ROOT / "bench_so_native.cpp", hashes[str(ROOT / "bench_so_native.cpp")]).decode()
    cpp = cpp.replace("window = 6400", "window = 5000").replace("i += 64", "i += 50")
    cpp = cpp.replace("block(raw + i, 64)", "block(raw + i, 50)")
    native = pinned(ROOT / "bench_so_native.py", hashes["bench_so_native.py"]).decode()
    native = native.replace("6400", "5000").replace("6401", "5001").replace("(800, 4)", "(625, 4)")
    native = native.replace("def _source_hashes():",
                            'HEADERS.append(NATIVE.parent / "src/window_shape.h")\n\ndef _source_hashes():')
    parity = pinned(ROOT / "bench_so_parity.py", hashes["bench_so_parity.py"]).decode()
    parity = parity.replace("p = codes / 128.", "p = codes[:5000] / 128.")
    parity = parity.replace('OUT = Path(__file__).resolve().parent / "validation/pressure_bench"',
                            f"OUT = Path({str(DATA)!r})")
    parity = parity.replace('output = OUT / "so_parity.csv"',
                            'output = Path(__file__).resolve().parent / "routes.csv"')
    if "output = OUT" in parity or "codes[:5000]" not in parity:
        raise ValueError("Unexpected harness layout")
    copies = {Path("bench_so_native.cpp"): cpp.encode(), Path("bench_so_native.py"): native.encode(),
              Path("bench_so_parity.py"): parity.encode(),
              Path("bench_so_pressure.py"): pinned(ROOT / "bench_so_pressure.py", hashes["bench_so_pressure.py"]),
              Path("PythonWeb/my_django_server/__init__.py"): b"",
              Path("SO") / shape.relative_to(SO): shape.read_bytes()}
    for name, digest in hashes.items():
        p = Path(name)
        if p.is_relative_to(SO):
            copies[Path("SO") / p.relative_to(SO)] = p.read_bytes()
        elif p.is_relative_to(WEB):
            copies[Path("PythonWeb") / p.relative_to(WEB)] = pinned(p, digest)
    for name, digest in reference["source_sha256"].items():
        raw = copies[Path("SO/components/local_algorithm") / name]
        if sha256(raw).hexdigest() != digest:
            raise ValueError(f"SO source changed since isolated test: {name}")
    for version in ("old", "new"):
        folder = HERE / version
        for rel, data in copies.items():
            if version == "new" and rel.name in ("abp_sqi.cpp", "unified_sqi.py"):
                data = apply_patch(data, FIX / (rel.stem + ".patch"))
            path = folder / rel
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
        audit = {str(rel): sha256((folder / rel).read_bytes()).hexdigest() for rel in copies}
        (folder / "sha256.json").write_text(json.dumps(audit, indent=2), encoding="utf8")


def compare():
    import pandas as pd
    from summarize_sqi_retest import check, load, POINTS
    ref = pd.read_csv(HERE / "windows.csv", index_col="window_id", keep_default_na=False)
    old, new = [load(HERE / ver / "routes.csv") for ver in ("old", "new")]
    check((old[["window_id", "route"]] == new[["window_id", "route"]]).all().all(), "Key change")
    check(new.status.eq("paired").all(), "New detector error")
    for version, data in (("old", old), ("new", new)):
        check(data.rejected_blocks.eq("0").all(), "Unexpected block replacement")
        expected = ref.loc[data.window_id].reset_index()
        check((expected[version + "_error"] == data.native_error).all(), "Unexpected native error")
        mean = pd.to_numeric(expected[version + "_mean"])
        check((mean.fillna(-1) == data.native_sqi.fillna(-1)).all(), "Isolated SQI differs")
        for side in ("native", "web"):
            sqi = data.pivot(index="window_id", columns="route", values=side+"_sqi")
            check(sqi.legacy.equals(sqi.analysis), "SQI differs between routes")
            for k in POINTS:
                for seq in data[side+"_"+k]:
                    check(not seq or int(seq.split()[-1]) < 5000 + (k == "end"), "Outside source")
    rows = []
    for side in ("native", "web"):
        sqi = side+"_sqi"
        for route in ("legacy", "analysis"):
            a, b = [df[df.route == route] for df in (old, new)]
            ok = a[sqi].notna()
            check((a.loc[ok, sqi] == b.loc[ok, sqi]).all(), "Valid SQI changed")
            for k in POINTS:
                col = side+"_"+k
                check(a.loc[ok, col].equals(b.loc[ok, col]), "Valid points changed")
            rows.append(dict(side=side, route=route, windows=len(a), errors_before=(~ok).sum(),
                             errors_after=b[sqi].isna().sum(), original_preserved=ok.sum(),
                             recovered_dn=(~ok & b[side+"_dn"].ne("")).sum(),
                             recovered_ge05=(~ok & (b[sqi]>=.5)).sum(),
                             recovered_ge05_dn=(~ok & (b[sqi]>=.5) & b[side+"_dn"].ne("")).sum()))
    summary = pd.DataFrame(rows)
    print(summary.to_string(index=False))
    summary.to_csv(HERE / "route_summary.csv", index=False, encoding="utf-8-sig")


if __name__ == "__main__":
    stage()
    for version in ("old", "new"):
        folder = HERE / version
        configure(folder)
        with (folder / "log.txt").open("w", encoding="utf8") as log:
            subprocess.run([sys.executable, "-B", str(folder / "bench_so_parity.py"),
                            *PARTS, "--workers", "6"], cwd=folder, stdout=log, check=True)
        print(version, "replayed", flush=True)
    compare()
