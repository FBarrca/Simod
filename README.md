# Simod: Automated discovery of business process simulation models

![Simod](https://github.com/AutomatedProcessImprovement/Simod/actions/workflows/simod.yml/badge.svg)
![version](https://img.shields.io/github/v/tag/AutomatedProcessImprovement/simod)
[![Documentation Status](https://readthedocs.org/projects/simod/badge/?version=latest)](https://simod.readthedocs.io/en/latest/)

SIMOD combines process mining and machine learning techniques to automate the discovery and tuning of Business Process
Simulation models from event logs extracted from enterprise information systems (ERPs, CRM, case management systems,
etc.).
SIMOD takes as input an event log in CSV format, a configuration file, and (optionally) a BPMN process model, and
discovers a business process simulation model that can be simulated using
the [FBarrca fork of Prosimos](https://github.com/FBarrca/Prosimos). Simod pins the engine to a specific commit in `pyproject.toml`.

## Dependencies

### Required

| Dependency | Version | Notes                                                                                                                                          |
|------------|---------|------------------------------------------------------------------------------------------------------------------------------------------------|
| Python     | 3.11    | For Windows, [Python 3.11.16](https://www.python.org/downloads/release/python-31116/) is the last distribution with Windows installers.        |
| Java       | 1.8     | For example, use [Amazon Corretto 8](https://docs.aws.amazon.com/corretto/latest/corretto-8-ug/downloads-list.html).                           |
| Poetry     | latest  | If using Docker or compiling from source, use [Poetry](https://python-poetry.org/) for building, installing, and managing Python dependencies. |

### Optional

Depending on your CPU architecture, some dependencies might not be pre-compiled for your platform. In that case, you
will most likely also need the following dependencies:

| Dependency     | Version | Notes                                            |
|----------------|---------|--------------------------------------------------|
| Cargo and Rust | latest  | Install it with [rustup.rs](https://rustup.rs/). |

## Getting Started

### PyPI

❗️Make sure `java -version` returns `1.8` and `pip` is installed.

Then, install Simod and run it with the following commands:

```shell
pip install simod
simod --configuration resources/config/configuration_example.yml
```

Use your own configuration file instead of `resources/config/configuration_example.yml` and specify the path to the
event log in the configuration file itself. Paths are relative to the configuration file, or absolute.

PyPI project is available at https://pypi.org/project/simod/.

### Docker

```shell
docker pull nokal/simod
```

To start a container:

```shell
docker run -it -v /path/to/resources/:/usr/src/Simod/resources -v /path/to/output:/usr/src/Simod/outputs nokal/simod bash
```

Use the `resources` directory to store event logs and configuration files. The `outputs` directory will contain the
results of Simod.

From inside the container, you can run Simod with:

```shell
poetry run simod --configuration <path-to-config>
```

Docker images for different Simod versions are available at https://hub.docker.com/r/nokal/simod/tags.

## Configuration file

A set of example configurations can be found in the
[resources](https://github.com/AutomatedProcessImprovement/Simod/tree/master/resources) folder along with a description
of each element:

- Basic configuration to discover the full BPS
  model ([here](https://github.com/AutomatedProcessImprovement/Simod/blob/master/resources/config/configuration_example.yml)).
- Basic configuration to discover the full BPS model using fuzzy (probabilistic) resource
  calendars ([here](https://github.com/AutomatedProcessImprovement/Simod/blob/master/resources/config/configuration_example_fuzzy.yml)).
- Basic configuration to discover the full BPS model with data-aware branching rules
  ([here](https://github.com/AutomatedProcessImprovement/Simod/blob/master/resources/config/configuration_example_data_aware.yml)).
- Basic configuration to discover the full BPS model, and evaluate it with a specified event
  log ([here](https://github.com/AutomatedProcessImprovement/Simod/blob/master/resources/config/configuration_example_with_evaluation.yml)).
- Basic configuration to discover a BPS model with a provided BPMN process model as starting
  point ([here](https://github.com/AutomatedProcessImprovement/Simod/blob/master/resources/config/configuration_example_with_provided_process_model.yml)).
- Basic configuration to discover a BPS model with no optimization process (one-shot) ([here](https://github.com/AutomatedProcessImprovement/Simod/blob/master/resources/config/configuration_one_shot.yml)).
- Complete configuration example with all the possible
  parameters ([here](https://github.com/AutomatedProcessImprovement/Simod/blob/master/resources/config/complete_configuration.yml)).

## Mining performance

Control-flow, case-arrival and resource-model mining use differential evolution from
[Cimba 0.10.0](https://github.com/FBarrca/cimba_python/tree/v0.10.0) with its `optimize` extra.
`num_iterations` caps distinct candidate evaluations per stage. When a fixed or categorical
search space fits within the budget, Simod evaluates each configuration once. Case-arrival candidates with the same retained observations share a distribution fit. Candidates with
identical arrival models share their Cimba simulations and validation scores. Resource-calendar candidates
reuse timestamp counts and working durations for crisp per-resource and pooled calendars. For the circadian
metric, Simod can score the hourly event counts captured by Cimba-backed Prosimos directly. The
control-flow optimizer also prepares its validation n-gram counts once per run.
Run `python benchmarking/benchmark_mining_optimization.py arrivals` or replace `arrivals` with `resources`
to compare continuous Cimba optimization with independent evaluations of the selected candidates.
For crisp-calendar models with probability-based routing, Prosimos compiles a smaller Cimba trial
when it writes simulation logs. Models with data rules, priorities, batching, or multitasking use
the full trial. Parallel repetitions reuse worker processes throughout the stage to amortize compilation.

## For developers

### Testing

Use `pytest` to run tests on the package:

```shell
poetry run pytest
```

To run unit tests, execute:

```shell
poetry run pytest -m "not integration"
```

Coverage:

```shell
poetry run pytest -m "not integration" --cov=simod
```

### Documentation

For more details about the installation, usage, and implementation **visit the documentation here:**  
📖 ️ [https://simod.readthedocs.io/en/latest/](https://simod.readthedocs.io/en/latest/)

### Activity postconditions

Simod writes `best_result/activity_postconditions.json` during model discovery. For each observed state change it records the activity, attribute, previous value, new value, and how often the change occurred among activity executions starting from that observed state. Unchanged executions count in the denominator. For example, a review that sets a flag in 8 of 20 opportunities has a rate of 0.4. Use `common.discover_activity_postconditions: false` to disable the report.

This analysis treats event attributes as snapshots at completion. It examines binary numeric or Boolean flags and categorical strings with up to 16 states. A previous observation from the same case supplies the incoming state. Missing snapshots, ambiguous completion order and overlapping executions are excluded from the relevant comparisons. Cases with missing or invalid recorded activity times are excluded. The first observation of a flag establishes its value. Logs that record only changed fields need conversion to completion snapshots to use this interpretation.

The report includes per-transition counts for earlier and later cases. The later group starts at the 70th percentile of case arrival order. Cases spanning the cutoff appear only in the overall counts. A transition earns `repeated_in_later_cases` when at least three distinct cases exhibit it in each group. This is evidence of recurrence and leaves causality for the process owner to assess. Executable Prosimos updates continue to come from simulation attribute discovery.

### Optimizing the gateway-rule F1 threshold

With `control_flow.discover_branch_rules: true` and an interval such as `f_score: [0.5, 1.0]`, Cimba differential evolution chooses cutoffs in that continuous interval. The control-flow optimizer reuses a validated rule fit for each byte-identical BPMN graph within the run. The cutoff still applies independently to inclusive branches and to the weakest qualifying branch of each exclusive gateway. Trials with identical executable models share the first successful simulation evaluation and retain their own parameter files, logs, and scores. Set `num_evaluations_per_iteration` to the desired number of replications per distinct policy.

Each distinct policy uses the same replication seeds, starting at `control_flow.threshold_seed` (default 4217). This setting also seeds candidate selection. Equivalent policies share those replications. The optimizer leaves the saved simulation budget unused.

Run `python benchmarking/benchmark_threshold_sweep.py` from the checkout to benchmark the continuous search and independently verify the rules, seeded event logs and validation distances at the cutoffs it chose.
