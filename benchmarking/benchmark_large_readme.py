"""Run the seven README configurations against two installed Simod CLIs.

Example: python benchmarking/benchmark_large_readme.py --upstream /base/bin/simod
    --fork /fork/bin/simod --output /tmp/readme-bench --cases 13000 --repeats 3

Each CLI must be installed from its intended revision. Use taskset externally to
restrict the entire benchmark to the same CPUs. An existing output directory
is rejected to avoid mixing old results with a new comparison.
"""
import argparse
import csv
import os
import shutil
import statistics
import subprocess
import time
from pathlib import Path

import numpy as np
import pandas as pd


CONFIGS = (
    "configuration_one_shot", "configuration_example_with_provided_process_model",
    "configuration_example", "configuration_example_fuzzy", "configuration_example_data_aware",
    "configuration_example_with_evaluation", "complete_configuration",
)
CLOCKS = ["start_time", "end_time", "enabled_time"]


def prepare(root, cases):
    repo = Path(__file__).resolve().parents[1]
    for name in ("config", "models", "event_logs"):
        (root / name).mkdir()
    for name in CONFIGS:
        shutil.copy(repo / "resources" / "config" / f"{name}.yml", root / "config")
    shutil.copy(repo / "resources/models/LoanApp_simplified.bpmn", root / "models")
    template = pd.read_csv(repo / "tests/assets/LoanApp_simplified.csv.gz").rename(columns={
        "case:concept:name": "case_id", "concept:name": "activity", "org:resource": "resource",
        "start_timestamp": "start_time", "time:timestamp": "end_time", "AssignedTime": "enabled_time",
    })
    for clock in CLOCKS:
        template[clock] = pd.to_datetime(template[clock], format="mixed", utc=True)
    by_arrival = template.groupby("case_id").start_time.min().sort_values(kind="stable").index
    rng = np.random.default_rng(20261130)
    train_weeks = 5 * ((cases + 399) // 400)
    for part, cohort, size, spacing, weeks, first_id in (
        ("train", by_arrival[:400], cases, 5, 0, 0),
        ("test", by_arrival[400:], max(1, cases // 4), 2, train_weeks, cases),
    ):
        source = template[template.case_id.isin(cohort)]
        ids = source.case_id.unique()
        batches = []
        for batch, offset in enumerate(range(0, size, len(ids))):
            selected = ids[:min(size - offset, len(ids))]
            frame = source[source.case_id.isin(selected)].copy()
            jitter = pd.to_timedelta(rng.integers(0, 600, len(selected)), unit="s")
            shift = frame.case_id.map(dict(zip(selected, jitter))) + pd.Timedelta(weeks=weeks + spacing * batch)
            for clock in CLOCKS:
                frame[clock] += shift
            start_id = first_id + offset
            case_ids = dict(zip(selected, range(start_id, start_id + len(selected))))
            frame["case_id"] = frame.case_id.map(case_ids)
            batches.append(frame)
        pd.concat(batches).to_csv(root / "event_logs" / f"LoanApp_simplified_{part}.csv.gz", index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("upstream", "fork", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--cases", type=int, default=13000)
    parser.add_argument("--repeats", type=int, default=1)
    args = parser.parse_args()
    if args.cases <= 10000 or args.repeats < 1:
        parser.error("Use more than 10000 training cases and at least one repetition")
    root = args.output.resolve()
    root.mkdir(parents=True, exist_ok=False)
    prepare(root, args.cases)
    passed = True
    with (root / "timings.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["config", "version", "repeat", "wall_seconds"])
        for config in CONFIGS:
            timings = {"upstream": [], "fork": []}
            for i in range(args.repeats):
                order = ("upstream", "fork") if i % 2 == 0 else ("fork", "upstream")
                for version in order:
                    cli = getattr(args, version).resolve()
                    dest = root / version / config / str(i)
                    dest.mkdir(parents=True)
                    env = dict(os.environ, PATH=str(cli.parent) + os.pathsep + os.environ["PATH"],
                               OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", PYTHONHASHSEED="42")
                    env.pop("PYTHONPATH", None)
                    with (dest / "cli.log").open("w") as log:
                        start = time.perf_counter()
                        subprocess.run([cli, "-c", root / "config" / f"{config}.yml", "-o", dest], cwd=dest,
                                       env=env, check=True, stdout=log, stderr=subprocess.STDOUT)
                        elapsed = time.perf_counter() - start
                    timings[version].append(elapsed)
                    writer.writerow([config, version, i, elapsed])
                    f.flush()
            speedup = statistics.median(timings["upstream"]) / statistics.median(timings["fork"])
            print(f"{config}: {speedup:.2f}x", flush=True)
            passed &= speedup > 1
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
