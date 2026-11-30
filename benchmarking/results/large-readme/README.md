# Large-log README benchmark

Upstream Simod 7e5de02 and fork 128fcbc ran all seven README configurations. Each training input had 13,000 cases and 94,046 events. Simod used 10,400 cases for fitting and 2,600 for validation. Both versions used the same log, YAML, supplied BPMN and configured budgets. Speedup is upstream wall time divided by fork wall time. Lower metric distances indicate a closer match.

| Configuration | Upstream seconds | Fork seconds | Speedup | 2-gram upstream / fork | Circadian hours upstream / fork |
|---|---:|---:|---:|---:|---:|
| One-shot | 170.3 | 46.2 | 3.68× | 0.122 / 0.122 | 0.356 / 0.358 |
| Provided BPMN | 360.5 | 84.4 | 4.27× | 0.207 / 0.215 | 0.259 / 0.267 |
| Basic | 566.5 | 167.8 | 3.38× | 0.130 / 0.124 | 0.316 / 0.303 |
| Fuzzy calendars | 364.7 | 185.5 | 1.97× | 0.067 / 0.064 | 0.357 / 0.293 |
| Data-aware | 1549.4 | 245.7 | 6.31× | 0.131 / 0.129 | 0.351 / 0.310 |
| With evaluation | 637.8 | 167.5 | 3.81× | 0.120 / 0.126 | 0.326 / 0.297 |
| Complete | 1455.3 | 328.4 | 4.43× | 0.108 / 0.089 | 0.342 / 0.288 |

## Measurement conditions

Each timed measurement used a fresh CLI process including launch, mining, export and any evaluation requested by its YAML. Each CLI had three virtual CPUs. Simultaneous mining jobs used disjoint sets. Additional baselines ran on available three-CPU sets. Java and multiprocessing were capped at three processors, BLAS at one. Each optimizer used its normal candidate selection. Wall times are single observations per configuration. Independent quality evaluations shared the third CPU set with some jobs.

Inputs were derived from the bundled LoanApp_simplified fixture. The first 400 and last 100 cases by earliest start formed independent template cohorts. Each cohort was expanded with unique case IDs, weekday-preserving shifts and a per-case jitter of 0–599 seconds (NumPy seed 20261130). No template crossed from training into test. These logs preserve the fixture’s repeated routes. They do not measure every possible topology or trace length.

For independent evaluation, each exported model generated three logs of 3,250 cases with its matching Prosimos version and seeds 4217–4219. Both sets were scored using upstream Simod metrics against the same 3,250-case, 23,596-event test log. This timing is excluded from mining wall time. The YAML-configured final evaluations are recorded separately.

- [Exported gateways, timers and rules](models.csv)
- [Wall time and stage timing](timings.csv)
- [Search counts and scores](search.csv)
- [Held-out metrics by seed](held-out.csv)
- [Configured final evaluations](configured-evaluation.csv)

## Independent near-threshold check

The one-shot configuration also ran on 10,001 insurance claims (54,437 events) with no supplied enabled times. Upstream took 201.8 s and the fork took 42.1 s (4.80×). Both serial runs used the same three CPUs. The Insurance_Claims_train fixture was expanded in four-week increments with per-case jitter below one minute (seed 741). Only the input path changed.

Run the [large-log benchmark](../../benchmark_large_readme.py) with two installed CLI environments to repeat the seven configurations. The runner exits with status 1 if any fork median is slower than or equal to its upstream median. Its default workload reproduces the 13,000-case training and 3,250-case test inputs; the optional repeat count alternates execution order.

## Fuzzy-calendar repeat

A second full fit of the slowest-speedup configuration used the same 13,000 cases, YAML and CPU limits in fresh CLI processes. Upstream took 418.8 s and the fork took 197.2 s (2.12×).

[Additional timing checks by stage](confirmations.csv)
