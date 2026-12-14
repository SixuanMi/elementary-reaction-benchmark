"""Measure actual one-second GPU utilization while a benchmark command runs."""
import argparse
import csv
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import statistics
import subprocess
import time


def summarize(path, start, end):
    samples = []
    with path.open() as f:
        for stamp, gpu, memory in csv.reader(f, skipinitialspace=True):
            stamp = datetime.strptime(stamp, "%Y/%m/%d %H:%M:%S.%f").replace(tzinfo=timezone.utc).timestamp()
            samples.append((stamp, float(gpu), float(memory)))
    if not samples:
        raise ValueError("No GPU readings")
    minutes = []
    for minute in range(int(start // 60), int(end // 60) + 1):
        lo, hi = minute * 60, (minute + 1) * 60
        window = [s for s in samples if lo <= s[0] < hi]
        if not window:
            continue
        times = [max(start, lo)] + [s[0] for s in window] + [min(end, hi)]
        gaps = [b - a for a, b in zip(times, times[1:])]
        minutes.append(dict(start_utc=datetime.fromtimestamp(lo, timezone.utc).isoformat(),
                            samples=len(window), full=start <= lo and hi <= end, max_gap_s=max(gaps),
                            peak=max(s[1] for s in window), mean=statistics.mean(s[1] for s in window)))
    peaks = [m["peak"] for m in minutes if m["full"]]
    high = [s[0] for s in samples if s[1] > 60]
    gaps = [(b-a, a, b) for a,b in zip([start]+high, high+[end])]
    longest, lo, hi = max(gaps)
    # Rolling window criterion also covers the allocation start/end, and can
    # detect low periods which straddle two successful calendar minutes.
    raw_gaps = [b-a for a,b in zip([start]+[s[0] for s in samples], [s[0] for s in samples]+[end])]
    return dict(start=start, end=end, seconds=end-start, samples=len(samples), overall_mean=statistics.mean(s[1] for s in samples),
                overall_peak=max(s[1] for s in samples), memory_peak_mib=max(s[2] for s in samples),
                max_sample_gap_seconds=max(raw_gaps), longest_without_observed_peak_gt60_seconds=longest,
                longest_gap_unix=[lo, hi], rolling_60s_testable=end-start >= 60 and max(raw_gaps) < 3,
                every_rolling_60s_peak_gt60=end-start >= 60 and max(raw_gaps) < 3 and longest < 60,
                complete_calendar_minutes=len(peaks), complete_calendar_minutes_peak_gt60=sum(v > 60 for v in peaks),
                minutes=minutes)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    cmd = args.command[1:] if args.command[:1] == ["--"] else args.command
    if not cmd:
        parser.error("Expected a workload command")
    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / "gpu-1s.csv"
    start = time.time()
    with path.open("x", buffering=1) as stream:
        monitor = subprocess.Popen(["stdbuf", "-oL", "nvidia-smi", "--query-gpu=timestamp,utilization.gpu,memory.used",
                                    "--format=csv,noheader,nounits", "-lms", "1000"], stdout=stream, env={**os.environ, "TZ":"UTC"})
        try:
            status = subprocess.run(cmd).returncode
        finally:
            end = time.time()
            monitor.terminate()
            try:
                monitor.wait(timeout=5)
            except subprocess.TimeoutExpired:
                monitor.kill()
                monitor.wait()
    metrics = summarize(path, start, end)
    metrics["exit_code"] = status
    (args.out/"gpu-minutes.json").write_text(json.dumps(metrics, indent=2)+"\n")
    print("Measured GPU utilization", {k:v for k,v in metrics.items() if k not in ("minutes","longest_gap_unix")}, flush=True)
    raise SystemExit(status)


if __name__ == "__main__":
    main()
