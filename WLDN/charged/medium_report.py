"""Summarize saved medium-run artifacts and draw time traces of actual GPU use."""
import argparse
from bisect import bisect_left, bisect_right
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from statistics import mean, median


def read(path):
    return json.loads(path.read_text())


def timestamp(value):
    return datetime.fromisoformat(value).timestamp() if isinstance(value,str) else value


def gpu_stats(folder, intervals, rows_per_epoch):
    stats=read(folder/"gpu-minutes.json")
    with (folder/"gpu-1s.csv").open() as f:
        samples=[(datetime.strptime(t,"%Y/%m/%d %H:%M:%S.%f").replace(tzinfo=timezone.utc).timestamp(),float(u)) for t,u,_ in csv.reader(f,skipinitialspace=True)]
    training=[u for t,u in samples if any(start <= t <= end for start,end in intervals)]
    durations=[end-start for start,end in intervals]
    if stats["rolling_60s_testable"]:
        times=[x[0] for x in samples]
        starts=[stats["start"], stats["end"]-60]+[t+1e-6 for t in times if t+1e-6+60<=stats["end"]]
        stats["rolling_60s_min_peak"]=min(max(u for _,u in samples[bisect_left(times,s):bisect_right(times,s+60)])
                                        for s in starts)
        assert (stats["rolling_60s_min_peak"]>60)==stats["every_rolling_60s_peak_gt60"]
    stats.update(update_samples=len(training), update_mean=mean(training), update_peak=max(training),
                 update_rows_per_second=rows_per_epoch*len(intervals)/sum(durations),
                 median_epoch_rows_per_second=median(rows_per_epoch/seconds for seconds in durations))
    return stats,samples


def plot(file, stages, platform):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(2,1,figsize=(8.0,4.8),layout="constrained")
    for ax,(label,(stats, readings)) in zip(axes,stages.items()):
        x=[(t-stats["start"])/60 for t,_ in readings]
        y=[u for _,u in readings]
        ax.plot(x,y,color="#246c83",linewidth=.9,label="1-second GPU utilization")
        ax.axhline(60,color="#a44519",linestyle="--",linewidth=1,label="60% threshold")
        api=[i for i in platform[label]["metrics"]["series"] if i["metric"]=="gpu_usage_rate"]
        points=[(p["timestamp"],p["value"]*100) for entry in api for p in entry["samples"]
                if stats["start"]<=p["timestamp"]<=stats["end"]]
        ax.scatter([(t-stats["start"])/60 for t,_ in points],[v for _,v in points],
                   s=22,facecolors="none",edgecolors="#8d4092",zorder=4,label="Inspire 1-minute samples")
        for m in stats["minutes"]:
            if m["full"]:
                lo=timestamp(m["start_utc"])
                when=next(t for t,u in readings if lo<=t<lo+60 and u==m["peak"])
                ax.scatter((when-stats["start"])/60,m["peak"],color="#142f39",s=20,zorder=3)
        ax.set(ylim=(-3,105),xlim=(0,stats["seconds"]/60),ylabel="GPU use (%)",title=label)
        ax.set_yticks([0,30,60,100])
        ax.spines[["right","top"]].set_visible(False)
        ax.grid(axis="y",alpha=.15)
    axes[0].scatter([],[],s=20,color="#142f39",label="Complete calendar minute peak")
    axes[0].legend(loc="lower right",fontsize=7)
    axes[1].set_xlabel("Minutes from workload start")
    fig.savefig(file,dpi=175)
    plt.close(fig)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("run","manifest","json","plot","platform"):
        p.add_argument("--"+name,type=Path,required=True)
    args=p.parse_args()
    run=args.run
    core,rank,pilot=(read(run/name/"training.json") for name in ("core-long","rank","core"))
    assert (core["trainable_parameters"],rank["parameters"])==(811230,1802501)
    assert rank["hidden"]==500 and rank["depth"]==3
    assert core["train_rows"]==8192 and rank["train_rows"]==2048 and core["val_rows"]==rank["eval_rows"]==512
    curves=core["curve"],rank["history"]
    periods=[[(v["train_start"],v["train_end"]) for v in curves[0]],
             [(timestamp(v["started_utc"]),timestamp(v["ended_utc"])) for v in curves[1]]]
    stages={label:gpu_stats(run/folder,ints,n) for label,folder,ints,n in
            zip(("Core","Ranker"),("core-long-util","rank-util"),periods,(8192,2048))}
    platform={label:{t:read(args.platform/f"{name}.{t}.json")["data"] for t in ("metrics","status")}
              for label,name in (("Core","core-long-gpu"),("Ranker","rank-gpu"),("Pilot","core-gpu"))}
    assert all(p["status"]["status"]=="SUCCEEDED" for p in platform.values())
    plot(args.plot,stages,platform)
    manifest=read(args.manifest)
    results=read(run/"validation.metrics.json")
    rows=results.pop("rows")
    assert len(rows)==512
    assert results["counts"]["reachable"]==int(read(run/"rank/validation.json")["reachable"])
    s={k:{a:b for a,b in v.items() if a not in ("source_rows","train_subset_rows")} for k,v in manifest["splits"].items()}
    report=dict(run=run.name, manifest_sha256=hashlib.sha256(args.manifest.read_bytes()).hexdigest(),
                sample_splits=s, reference_counts=manifest["references"],query_overlap=manifest["query_overlap"],
                metrics=results,per_query=[{k:r[k] for k in ("row","gold_rank","reference_count","multiple_reference_rank",
                                                                "multiple_reference_prior_rank","single_reference_prior_rank")} for r in rows],
                core=core,ranker=rank,pilot=pilot, gpu={k:v[0] for k,v in stages.items()},
                pilot_gpu=read(run/"core-util/gpu-minutes.json"),platform=platform,
                weight_sha256=(run/"weights.sha256").read_text().splitlines(),
                implementation_sha256=(run/"delivery-source.sha256").read_text().splitlines())
    args.json.write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    main()
