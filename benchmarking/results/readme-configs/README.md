# Simod README configuration benchmark

All seven README YAML files ran once on upstream Simod `7e5de02e1b81ca4abb8d8dcd28b0ad315520b43e` and the Cimba fork `04591b38df3d3bd8ac80ba4761e44b873410a4bb`. Wall time covers the full CLI invocation, including startup, mining, artifact export and any evaluation requested in the YAML. Speedup is upstream time divided by fork time. Quality is the mean across ten additional simulations per exported model on a common held-out cohort. Lower distances are better.

| Configuration | Base seconds | Fork seconds | Speedup | Base 2-gram | Fork 2-gram | Base circadian (h) | Fork circadian (h) |
|---|---:|---:|---:|---:|---:|---:|---:|
| One-shot | 13.9 | 17.2 | 0.81× | 0.093 | 0.093 | 0.329 | 0.340 |
| Provided BPMN | 17.1 | 18.5 | 0.92× | 0.078 | 0.088 | 0.250 | 0.277 |
| Basic | 39.1 | 36.2 | 1.08× | 0.097 | 0.095 | 0.328 | 0.347 |
| Fuzzy calendars | 35.3 | 96.8 | 0.36× | 0.096 | 0.099 | 0.307 | 0.264 |
| Data-aware | 103.3 | 93.1 | 1.11× | 0.101 | 0.087 | 0.347 | 0.309 |
| With evaluation | 40.6 | 43.6 | 0.93× | 0.089 | 0.095 | 0.323 | 0.352 |
| Complete | 73.5 | 77.9 | 0.94× | 0.106 | 0.092 | 0.361 | 0.336 |

## Inputs and timing

The example train and test CSVs are absent from these commits. Both versions used identical copies of the seven YAMLs and the supplied BPMN. The replacement input was `tests/assets/LoanApp_simplified.csv.gz`, renamed to the YAML's column names. `AssignedTime` mapped to `enabled_time`; the other activity attributes were preserved. Cases were ordered by earliest start and split into 400 training and 100 held-out cases. Simod performed its own internal training/validation split. The one-shot row ran the README YAML through the regular configuration entry point.

Each version ran serially across its seven examples in the displayed order, using a separate virtual environment and a new CLI process per config. The versions ran side by side on disjoint sets of three virtual CPUs on the same AMD EPYC 9V74 host. Python 3.12.14, NumPy 2.5.5, pandas 2.3.3, PIX 0.15.0 and log-distance-measures 2.2.0 were shared dependency versions. Upstream used the released Prosimos 2.1.0; the fork used its pinned Prosimos commit and Cimba. The harness capped multiprocessing CPU count and Java active processors at three, BLAS/OpenMP threads at one, and set PYTHONHASHSEED to 42. The configured candidate and replication budgets were preserved. Searches and training simulations used each implementation's normal randomness. These are single-run wall times on one small log.

## Output comparison

Each exported model was simulated with its own Prosimos engine for the same 100 cases starting at the minimum held-out start time. Ten replications used Python and NumPy seeds 4217 through 4226. Identical seed labels across different simulators need not give identical random draws. Both sets of logs were scored with the upstream metric implementation. These extra evaluations ran after the timed jobs finished. Two-gram distance measures consecutive activity patterns. Circadian distance measures differences in event hour by weekday. Replications describe simulation variation for a single fitted model per config.

- [Stage and wall times](timings.csv)
- [All seven held-out metrics for all 140 simulations](held-out.csv)
- [Final evaluation emitted by configurations requesting it](configured-evaluation.csv)
- [Stage search counts and best mean candidate scores](search.csv)
- [Exported model counts](models.csv)
