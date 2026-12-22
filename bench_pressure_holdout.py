"""Additional database selected after freezing the experimental WK3 variants."""
import wfdb

from bench_pressure_data import PUBLIC, OUT, save_windows


def challenge():
    folder = PUBLIC/"PhysioNet_CinC_Challenge_2015_v1.0.0/training"
    for path in sorted(folder.glob("*.hea")):
        name = str(path.with_suffix(""))
        h = wfdb.rdheader(name)
        base = dict(group="challenge",record=path.stem,channel="ABP",fs=h.fs)
        if h.sig_name.count("ABP") != 1 or h.units[h.sig_name.index("ABP")].lower()!="mmhg":
            yield dict(base,reason="no_unique_ABP_mmHg"),None
            continue
        for seconds in [150,293.6]:
            start = round(h.fs * seconds)
            x = wfdb.rdrecord(name,channel_names=["ABP"],sampfrom=start,
                              sampto=start+round(6.4*h.fs)).p_signal[:,0]
            yield dict(base,window_id=f"cinc_{path.stem}_{start}",start=start),x


if __name__=="__main__":
    OUT.mkdir(parents=True,exist_ok=True)
    save_windows(challenge(),OUT,"holdout")
