# Permit routing on later cases

On 720 later applications, all three policies assigned exactly the same probabilities. The hybrid abstained in each window. The older PIX miner exported two rules per window, but all six matched zero times. Every alternative clause required a PIX-generated row position (`level_1`) unavailable at routing time. The JSON alongside this report records every exported expression, match count, correct-match count and the hybrid's validation diagnostics.

## Decision and evidence

The bundled BPI Challenge 2015 Municipality 1 extract contains 52,217 building-permit events from 1,199 cases. Every start timestamp is missing. We projected each case onto one binary choice. Given its first recorded calendar day, will the next **recorded** calendar day contain any activity whose code does not start with `01_HOOFD_`? A mixed day counts as yes. Exactly one case had no later day and is outside this population. The projection describes recorded activity and requires confirmation before it can stand for an operational decision. It does not establish performance across the municipality's BPMN gateways. [Dataset provenance](https://research.tue.nl/en/datasets/bpi-challenge-2015-municipality-1/)

At the end of day one, the available predictors count event rows, distinct activity codes, distinct resource IDs and rows outside the prefix. All four use day-one records alone. Neither individual resource identities nor case identifiers are predictors. The data gives completion dates but does not establish when staff entered or could view those records.

## Chronological replay

Cases were grouped by their first recorded date. The first 40% provided historical data, with ties kept together at each boundary. Each test window covers the next approximately 20%. Only cases whose last recorded date preceded that window entered outer training. Both miners used their default 0.7 acceptance threshold. The baseline used the observed historical branch frequencies. The two rule policies used the same weights and the Prosimos XOR eligibility and fallback behavior. We scored predicted probabilities directly. Binary Brier loss is the mean squared error for the probability of a day with any activity outside the prefix. Lower is better. Each held-out case contributes once, including every fallback.

| Test start (inclusive) | Test end (exclusive) | Training cases | Test cases | Historical probability | Observed outside prefix | Probability Brier | PIX Brier | Hybrid Brier |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 2012-02-08 | 2012-12-01 | 382 | 239 | 28.3% | 219/239 | .4781 | .4781 | .4781 |
| 2012-12-01 | 2014-02-16 | 637 | 241 | 53.2% | 221/241 | .2242 | .2242 | .2242 |
| 2014-02-16 | 2015-02-27 | 894 | 240 | 63.6% | 223/240 | .1515 | .1515 | .1515 |
| Pooled | | | 720 | | 663/720 | .2842 | .2842 | .2842 |

In the last window the hybrid's candidate for the common branch had F1 of .937 on its internal validation cases, while the complementary branch had F1 of .367. Requiring support for both alternatives prevented exporting that partition. All 720 decisions ultimately relied on historical frequencies. Their substantial underprediction in every window points to a concrete follow-up experiment with more recent observations weighted more heavily.

## Pending process-owner review

There were zero activated rules to rank. The following questions cover the decision definition and what a future rule could legitimately use.

1. Does the appearance of a non-`01_HOOFD_` code on the next recorded day represent a choice staff actually make? What is the operational name of that decision, and when is it made?
2. At that point, were day-one events, codes and resource assignments visible to the decision maker? Could backfilling or bulk entry change any of the four counts retrospectively?
3. The non-prefix outcome was recorded in 28% of the first training cohort and 92% of the immediately following cohort. Did workflow, code definitions, case mix or recording practice change? Which evidence dates the change?

Owner, decision definition and sign-off remain open. No business rule is recommended for deployment from this benchmark.

## Reproduce

From a checkout with the fork's dependencies installed, run `python benchmarking/benchmark_permit_routing.py`. It recreates `benchmarking/permit_routing_results.json` using the bundled dataset. The PIX hyperparameter search uses a seeded sampler. Replay checks the held-out case count, available feature names and observed target flow for every case.
