"""Sample a single GPU during long Ranker runs and summarize the CSV in one pass."""
import argparse
import csv
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import time


def utilization_summary(path, start, end):
    minutes = {}
    count = total = peak = memory_peak = 0
    previous = last_high = start
    max_gap = longest_low = 0.
    with path.open() as stream:
        for stamp, gpu, memory in csv.reader(stream, skipinitialspace=True):
            t = datetime.strptime(stamp, "%Y/%m/%d %H:%M:%S.%f").replace(tzinfo=timezone.utc).timestamp()
            gpu, memory = int(gpu), int(memory)
            count += 1
            total += gpu
            peak, memory_peak = max(peak, gpu), max(memory_peak, memory)
            max_gap, previous = max(max_gap, t - previous), t
            if gpu > 60:
                longest_low, last_high = max(longest_low, t - last_high), t
            minute = int(t // 60)
            minutes[minute] = max(gpu, minutes.get(minute, 0))
    longest_low = max(longest_low, end - last_high)
    max_gap = max(max_gap, end - previous)
    complete = [minutes.get(i, 0) for i in range(math.ceil(start / 60), math.floor(end / 60))]
    return dict(start=start, end=end, seconds=end-start, samples=count,
                overall_mean=total/count if count else None, overall_peak=peak, memory_peak_mib=memory_peak,
                complete_calendar_minutes=len(complete), complete_calendar_minutes_peak_gt60=sum(p>60 for p in complete),
                complete_minute_min_peak=min(complete, default=None), max_sample_gap_seconds=max_gap,
                longest_without_observed_peak_gt60_seconds=longest_low,
                every_rolling_60s_peak_gt60=end-start>=60 and max_gap<3 and longest_low<60)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    command = args.command[1:] if args.command[:1] == ["--"] else args.command
    if not command:
        parser.error("A training command is required")
    path = args.out/"gpu-1s.csv"
    start = time.time()
    with path.open("x") as stream:
        monitor = subprocess.Popen(["stdbuf", "-oL", "nvidia-smi", "--query-gpu=timestamp,utilization.gpu,memory.used",
                                    "--format=csv,noheader,nounits", "-lms", "1000"], stdout=stream,
                                   env={**os.environ, "TZ": "UTC"})
        try:
            with subprocess.Popen(command) as trainer:
                for sig in (signal.SIGTERM, signal.SIGINT):
                    signal.signal(sig, lambda signum, _: trainer.send_signal(signum))
                status = trainer.wait()
        finally:
            end = time.time()
            monitor.terminate()
            try:
                monitor.wait(timeout=5)
            except subprocess.TimeoutExpired:
                monitor.kill()
                monitor.wait()
    result = dict(utilization_summary(path, start, end), exit_code=status)
    (args.out/"gpu-minutes.json").write_text(json.dumps(result, indent=2)+"\n")
    raise SystemExit(status)


if __name__ == "__main__":
    main()
