# Interval-join execution of the ISEQL+ specifications — results

All numbers below are reproduced by the scripts in this folder, run against
`data/train_enriched.parquet` (590,540 rows). Each script writes its own
`results_*.txt` log beside it. Test month = elapsed day >= 150 (92,427 rows,
fraud base rate 3.4763%).

Run from the repository root, in the order given in `RUN.md` step 8:
`engine/test_ops.py`, `engine/ref_pandas.py` (writes `engine/out/ref.parquet`),
`engine/run_eval.py`, `engine/run_alerts.py`, `engine/run_p1_readings.py`,
`engine/run_p3.py`, `engine/verify_p3.py`, `engine/test_inexpressibility.py`. Paths can be overridden
with the `ISEQL_DATA` and `ISEQL_OUT` environment variables.

## 1. The operators are executable and agree with the paper's examples

`iseql_join.py` implements `DJ` with a cardinality constraint and `RDJ` with the
set-level coverage constraint `C(r)` of Eq. (2) of the paper, group equality folded into the
join predicate. Two independent implementations:

- `reference_eval*` materialises every window and partner interval and computes
  `C(r)` by clipping to `r`, merging overlaps and counting chronons;
- `sweep_*` sorts once by (group, start point) and sweeps each group with
  monotone endpoints, one pass per operator.

Ten operator tests pass (`results_test_ops.txt`), including the paper's own
worked examples: `r=[1,10]`, `s1=[1,8]`, `s2=[3,10]` gives normalised pairwise
sum 1.6 against `C(r) = 1.0`; `s1=[2,9]`, `s2=[4,5]` gives capped sum 1 against
`C = 0.8`. Boundedness, duplicate-invariance, monotonicity under added partners,
and equality with the normalised sum under disjointness all hold.

## 2. Conformance at full scale, and timing

`results_run_eval.txt`. The sweep agrees with the manually derived (pandas)
values on **all 590,540 rows**, for every exactly-expressible statistic:

| statistic | specification | disagreement |
|---|---|---|
| `micro_tx_ratio_3min` | `w_180 ^{C(>=0.6)} RDJ sigma_amt<10(Tx)` | max abs diff 0 |
| `subthreshold_count_elapsed` | `sigma_amt<9500(Tx) DJ_{>=3} [d(t), t-1]` | 0 rows |
| `tx_count_1h` | `Tx DJ_{>=5} w_3600` | 0 rows |
| `tx_count_6h` | `Tx DJ_{>=5} w_21600` | 0 rows |
| `tx_count_24h` | `Tx DJ_{>=5} w_86400` | 0 rows |

The literal implementation then agrees with both the sweep and the manual values
on 178,237 rows spanning all 62 tied-timestamp `card1` groups plus 300 random
groups — the same scope as the paper's existing reference check.

Evaluation time is illustrative, not a benchmark. Single unrepeated runs on
different machines gave totals of **1.77 s** and **1.47 s** for all five
specifications over 590,540 anchors including the sort, against roughly 4.4 s for
the pandas derivation; the per-specification splits differ between those runs
(P1 0.59 s vs 0.30 s), so subtimings from different runs are not combined. The
supplement quotes the 1.8 s figure; the checked-in `results_run_eval.txt`
captures the other run. Preprocessing and parquet I/O are excluded. `day = (dt - 86400) // 86400`,
so the P4 bucket starts at `86400*(day+1)`.

Alert level reproduces the published table exactly (`results_run_alerts.txt`):

| rule | alerts | TP | precision | lift |
|---|---|---|---|---|
| P1 `C >= 0.6` | 216 | 22 | 10.185% | 2.930 |
| P4 `card >= 3` | 41,590 | 1,501 | 3.609% | 1.038 |
| P5 `card >= 5` (1h) | 6,275 | 152 | 2.422% | 0.697 |
| P5 `card >= 5` (6h) | 26,064 | 907 | 3.480% | 1.001 |
| P5 `card >= 5` (24h) | 47,506 | 1,707 | 3.593% | 1.034 |

## 3. The burst composition fires and catches nothing

The paper proposes `w_180 ^{(>=3), C(>=0.6)} RDJ sigma_amt<10(Tx)` as the
specification a genuine burst would need. Evaluated on the test month:

| specification | alerts | TP |
|---|---|---|
| `C >= 0.6` (P1 as published) | 216 | 22 |
| `C >= 0.6` and micro-cardinality `>= 2` | 64 | **0** |
| `C >= 0.6` and micro-cardinality `>= 3` | 9 | **0** |
| `C >= 0.6` and micro-cardinality `>= 5` | 0 | — |

152 of the 216 alerts have a history of exactly one event, and all 22 true
positives lie there; the 64 alerts with two or more prior events contain no
fraud. Adding the cardinality constraint removes every true positive. So the
dominance reading is not merely weaker than the burst reading — on this data it
is the only one that fires at all.

## 4. P1 is satisfiable only under the declared rank reading

`results_run_p1_readings.txt`. Under the declared bijection from the history to
ranks `1..n`, P1 yields 883 alerts overall and 216 in the test month. Under a
literal wall-clock reading, where `r = [t-180, t-1]` and each transaction is the
point interval `[t_j, t_j]`:

- point-interval partners give `C(r) <= n/|r|`, so `C >= 0.6` over 180 chronons
  would need at least 108 covered seconds;
- the largest 180 s history anywhere in the data is `n = 21`, capping attainable
  coverage at 21/180 = 0.1167;
- the maximum actually observed is **0.0222**, and explicit evaluation of all
  51,996 rows with a non-empty history gives **0 alerts** at `p = 0.6` — and
  still 0 at `p = 0.05`.

The rank bijection is therefore load-bearing rather than a notational
convenience: without it the constraint is unsatisfiable on point-interval data.

## 5. P3's faithful specification: two readings, verified

`results_run_p3.txt` (corrected script) and `results_verify_p3.txt` (independent
check). P3 is the row labelled a lossy summary and it has no rule alert in the
published table. The engine evaluates `Esc ^{(>=0.8)}(LOJ union DJ) w_3600`
directly, under two readings (Supplement S4):

- **history-only** `Phi3H(t)`: both events strictly before the anchor; the span
  ends in `w = [t-3600, t-1]` with `#([t_i,t_k] ^ w) >= 0.8 (t_k - t_i + 1)`;
- **anchor-closing** `Phi3A(t)`: every history-only span, plus spans closed by the
  anchor itself (`t_k = t`), with coverage on `[t-3600, t]` (3,601 chronons).

In both, a span needs `t_i < t_k` strictly and `a_k > 10 a_i`, and other events
of the group at the anchor's timestamp are excluded. A span that starts before
`t-3600` and ends at `t-u` (`u >= 1` history-only, `u = 0` anchor-closing) needs
`t - t_i <= 4500.25 - 0.25u`, so a 4500 s lookback is exact for both readings.

| | alerts | TP | precision | lift |
|---|---|---|---|---|
| faithful span spec, history-only | 2,444 | 68 | 2.782% | **0.800** |
| faithful span spec, anchor-closing | 3,676 | 120 | 3.264% | 0.939 |
| `escalation_ratio_1h >= 0.8` (the statistic) | 11,209 | 373 | 3.328% | 0.957 |
| `escalation_ratio_1h >= 2.2694` (count-matched to history-only) | 2,445 | 55 | 2.249% | 0.647 |
| `escalation_ratio_1h >= 1.8622` (count-matched to anchor-closing) | 3,677 | 93 | 2.529% | 0.728 |

Both faithful readings have lift below 1. Every history-only alert is also an
anchor-closing alert; the readings differ on 1,232 test-month anchors, all of
them closed by the anchor (52 TP).

Count matching: for `k` span alerts the threshold is the `(k+1)`-th largest
test-month value of the statistic, and the statistic alerts when `>=` it. No
other test-month value equals the threshold, so exactly `k+1` anchors alert.

| reading | common | spec-only | stat-only | Jaccard | stat > 0, no span | span, stat = 0 |
|---|---|---|---|---|---|---|
| history-only | 1,587 | 857 | 858 | **0.481** | 15,653 | 63 |
| anchor-closing | 2,060 | 1,616 | 1,617 | **0.389** | 14,944 | 586 |

At the history-only threshold the anchor-closing set shares 1,662 alerts with
the statistic (Jaccard 0.373). The summary is not a conservative approximation
of either reading, in either direction. Alert-set identifiers and the
comparison table are in `results_p3/`.

**Correction (camera-ready revision).** `verify_p3.py` enumerates every ordered
pair in `[t-8100, t)` without the lookback derivation. It agrees with the
corrected `run_p3.py` on all 92,427 anchors for both readings. The previously
released `run_p3.py` did not test `t_i < t_k`, so two earlier events with the
same timestamp (\$29.00 and \$768.95, 88 s before anchor 3558808) counted as a
span. That single history-only alert is removed. Previously reported values:
2,445 alerts, threshold 2.2685, 2,446 statistic alerts, 858 / 859 exclusive,
Jaccard 0.480, 1,231 differing anchors, 15,652 non-zero statistics without a
span. The anchor-closing count, the 1,587 common alerts, the 68 TP and the 63
converse cases are unchanged. The released version is kept under the tag
`icsc2027-pre-camera-ready`.

## 6. Set-level coverage is inexpressible by pairwise overlap ratios

`results_test_inexpressibility.txt`. The paper's 1.6-against-1.0 counterexample shows
the normalised pairwise sum is not `C`; it does not show `C` is inexpressible.

**Proposition.** `C(r)` is not a function of the anchor, the number of partners,
and the multisets of pairwise left ratios `#(r^s)/|r|` and right ratios
`#(r^s)/|s|`. Hence no constraint built from pairwise overlap ratios on the same
operator — under any boolean combination or aggregate (sum, capped sum, max,
min, mean, order statistics) — expresses `C(r) theta p`.

**Witnesses** (verified in exact rational arithmetic; all partners distinct and
of equal length):

- `r = [1,10]`, A = `{[1,5],[6,10]}` and B = `{[1,5],[2,6]}`: both have left
  ratios `{1/2, 1/2}` and right ratios `{1, 1}`, yet `C(A) = 1.0` and
  `C(B) = 0.6`. Normalised pairwise sum is 1.0 for both, capped sum 1.0 for both.
- `r = [1,12]`, A = `{[1,4],[5,8],[9,12]}` and B = `{[1,4],[2,5],[3,6]}`: left
  ratios `{1/3,1/3,1/3}`, right ratios `{1,1,1}`, `C(A) = 1.0`, `C(B) = 0.5`.

**Corollary (the discrepancy can approach one).** With `|r| = k^2`, A tiling `r` in `k`
blocks of length `k` and B the `k` unit-shifted intervals `[i, i+k-1]`, the
profiles are identical while `C(A) = 1` and `C(B) = (2k-1)/k^2`, so the gap is
`1 - (2k-1)/k^2 -> 1`. Verified for k = 2..8: gaps 0.250, 0.444, 0.563, 0.640,
0.694, 0.735, 0.766.

## 7. What this says about the absence of a predictive gain

The pre-registered gain experiment reported in the paper and supplement found no
held-out gain over the 436-feature baseline. A further raw-field-baseline
experiment was run but is not part of this release and is not relied on by the
submitted manuscript; it is mentioned here only to record that it exists.

Sections 3 to 5 supply a mechanism rather than a restatement. Where the
specifications are written faithfully, they either stop firing (the burst
composition, 0 true positives), are unsatisfiable (P1 under wall-clock
coverage, 0 alerts), or are anti-predictive (P3 faithful, lift 0.800). The
absence of gain is therefore consistent with the specified behaviours not being
what the chargeback labels mark, which is a statement about the dataset rather
than about the language.
