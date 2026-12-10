# Submission 3: deployment model, benchmark, and alert threshold

**Decision.** The class demonstration deploys the Submission 2 frozen depth-3
tree at the fixed **0.50** alert threshold. Nothing in this report changes the
model, its two inputs, its preprocessing, or its threshold.

**What this report adds.**

1. A verified local deployment artifact of the frozen tree.
2. A stronger benchmark: the frozen tree is exactly a four-row lookup of
   training late rates by shipping profile.
3. A development comparison with the model v2 experiment (PR #18). One extra
   predictor, the order hour, helps, and only for Same Day orders.
4. Evidence for the 0.50 cutoff, including a comparison at a common workload.

Everything new here is measured on the **validation** partition. Validation
numbers are development evidence, not a new final-test estimate. The final test
was already examined in Submission 2 and is not scored, read for labels, or used
for any choice in this work.

## 1. Data, split, and units

| Item | Value |
|---|---|
| Source | DataCo CSV, SHA-256 `994b3c8d…f6b9bc0d`, checked before every run |
| Split | Chronological by whole order, manifest SHA-256 `7fbeb2d5…74d08aaa` |
| Training | 118,245 order items / 39,451 orders, 2015-01-01 to 2016-11-21 |
| Validation | 39,496 order items / 13,150 orders, 2016-11-21 to 2017-07-09 |
| Final test | Not used here. Archived results only (section 7) |
| Target | `late_delivery_risk`, 1 = late |
| Alert rule | Alert when the late score is at or above the threshold |

Two units are reported, each with its own denominator:

- **Order item**: every row counts once. This is the unit of the frozen
  Submission 2 evaluation. Validation has 39,496 items, 21,510 late.
- **Unique order**: every `order_id` counts once. This matches the deployed
  request, where one entry is one order's shipping profile. Validation has
  13,150 orders, 7,172 late.

A unique-order result is reported only for models whose score is identical on
every item of an order. That was verified, not assumed (section 5).

### Where each result comes from

| Result | Source |
|---|---|
| Always late, profile rule, frozen tree, lean candidate (both units) | Recomputed by `python -m src.submission3_model_comparison`; stored in `reports/submission3_model_selection.json` and `.csv` |
| Model v2 with six inputs, with and without order hour (item level) | Quoted from PR #18, `reports/model_v2_validation.csv` at commit `ebd355b`. Not recomputed on this branch |
| Frozen tree alert policies P0 to P4 | `reports/validation_alert_policies.json` (Submission 2) |
| Final-test results | `reports/final_evaluation.json` and `reports/order_level_evaluation.json` (Submission 2 archive) |
| Reference predictions for the four profiles | `reports/submission3_reference_predictions.json`, written by the exporter |

The comparison run fails unless its recomputed rows reproduce the tracked
frozen-tree item results, the tracked unique-order results, the tracked
always-late result, and the PR #18 rows for the tree and the lean candidate.
The PR #18 tree row matches on the same 39,496 items, which is the evidence
that both comparisons used identical validation rows.

## 2. Deployment artifact

```bash
python -m src.export_deployment_model
```

The exporter writes three local files under `models/submission3/`. The
directory is ignored by Git, so the binary stays out of the repository.

| File | Content |
|---|---|
| `late_delivery.joblib` | The frozen pipeline, fitted on training only |
| `manifest.json` | `schema_version` 1, `model_version` `frozen-tree-v1`, `threshold` 0.5, `features`, `artifact_sha256`, `scikit_learn_version` |
| `reference_predictions.json` | Expected output for the four permitted profiles |

Before anything is written, the exporter checks, in this order:

1. The frozen configuration and the recorded code hashes in
   `docs/FINAL_MODEL_CONFIG.json`.
2. The raw file checksum and the split manifest.
3. The refitted tree's parameters, input order
   (`days_for_shipment_scheduled`, `shipping_mode`), and classes (1 = late).
4. The archived validation metrics and confusion counts in
   `reports/tree_validation.json`.
5. The four profile probabilities against the archive, within **1e-9**.
6. Identical predictions after saving and reloading the file.

The final-test rows are dropped before fitting and are never scored. If any
check fails, nothing is written and an earlier verified artifact is left in
place.

### Reference predictions

| `shipping_mode` | `days_for_shipment_scheduled` | `late_probability` | `late_alert` |
|---|---:|---:|---|
| Same Day | 0 | 0.43953125 | false |
| First Class | 1 | 0.9563050977385972 | true |
| Second Class | 2 | 0.7690353143841516 | true |
| Standard Class | 4 | 0.3814843239248458 | false |

These are synthetic shipping profiles, not customer rows. On this machine the
export also reproduced the archived fitted-model fingerprint
`02e9c0f389e8a06d811f09d0a7be7927`. The fingerprint is reported, not enforced,
because it can differ across platforms; the prediction checks are enforced.

### Loading it

```python
from src.export_deployment_model import load_deployment_artifact, profile_predictions

model, manifest = load_deployment_artifact()          # reads models/submission3/
profile_predictions(model, manifest["features"], manifest["threshold"])
```

The loader rejects a manifest with missing or extra keys, a wrong schema or
model version, a threshold other than 0.50, a different feature order, a
scikit-learn version other than the one that exported it, and an artifact whose
SHA-256 differs from the manifest. The hash is checked before the file is
unpickled. It detects a corrupted or mismatched file. It does not make a file
from an untrusted source safe, so only load an artifact exported locally.

## 3. Comparison at the 0.50 threshold

### Order items (39,496 validation items, 21,510 late)

| Model | AP | AP, ties shuffled | Precision | Recall | Alert rate | Alerts | False alerts | Missed late |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Always late (reference) | 0.545 | 0.545 | 54.5% | 100.0% | 100.0% | 39,496 | 17,986 | 0 |
| Shipping-profile late-rate rule | 0.742 | 0.790 | 84.2% | 53.1% | 34.4% | 13,577 | 2,146 | 10,079 |
| **Frozen tree (deployed)** | **0.742** | **0.790** | **84.2%** | **53.1%** | **34.4%** | **13,577** | **2,146** | **10,079** |
| Lean candidate: + order hour | 0.803 | 0.806 | 84.9% | 57.6% | 37.0% | 14,600 | 2,211 | 9,121 |
| Model v2, six inputs (PR #18) | 0.807 | 0.807 | 84.0% | 58.0% | 37.6% | 14,843 | 2,377 | 9,044 |
| Model v2 without order hour (PR #18) | 0.792 | 0.792 | 82.2% | 54.8% | 36.3% | 14,345 | 2,552 | 9,717 |

### Unique orders (13,150 validation orders, 7,172 late)

| Model | AP | AP, ties shuffled | Precision | Recall | Alert rate | Alerts | False alerts | Missed late |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Always late (reference) | 0.545 | 0.545 | 54.5% | 100.0% | 100.0% | 13,150 | 5,978 | 0 |
| Shipping-profile late-rate rule | 0.746 | 0.793 | 84.7% | 53.5% | 34.4% | 4,528 | 692 | 3,336 |
| **Frozen tree (deployed)** | **0.746** | **0.793** | **84.7%** | **53.5%** | **34.4%** | **4,528** | **692** | **3,336** |
| Lean candidate: + order hour | 0.807 | 0.810 | 85.4% | 58.1% | 37.1% | 4,883 | 714 | 3,003 |

Model v2 with six inputs has no unique-order row. Its inputs include the product
category, and 10,205 of the 13,150 validation orders contain more than one
category, so its score can differ between items of the same order. It stays an
item-level analysis.

Item and order results are close. Counting each order once does not change any
conclusion.

## 4. Benchmark finding: the frozen tree is a profile lookup

The actionable benchmark is a rule with no model: give each order the late rate
that its shipping profile had in training, and alert at 0.50 or above.

| Profile | Training items | Training late rate = rule score | Frozen tree score |
|---|---:|---:|---:|
| First Class / 1 day | 18,263 | 0.956305 | 0.956305 |
| Second Class / 2 days | 23,220 | 0.769035 | 0.769035 |
| Same Day / 0 days | 6,400 | 0.439531 | 0.439531 |
| Standard Class / 4 days | 70,362 | 0.381484 | 0.381484 |

On all 39,496 validation items the tree and the rule give the same score
(largest difference 0.0), the same ranking, and the same alert decision. The
same holds for a rule built from shipping mode alone and one built from
scheduled days alone, because the two fields map one to one: training and
validation each contain exactly four mode/day pairs.

So scheduled days and mode reproduce the profile benchmark completely, and the
tree adds nothing beyond it. The honest description of the deployed model is
"alert on First Class and Second Class". Its value over always-late is real:
at about one third of the alerts, 84% of alerts are correct instead of 54%.

## 5. Predictor finding: order hour

**What was tested.** PR #18 added order region, customer segment, product
category, and the day of week, month, and hour of the order timestamp.

**What holds up.**

- Order hour is the only addition with real ranking skill, and only for Same
  Day orders. Same Day items placed before noon were late 0 of 3,485 times in
  training and 0 of 1,012 times in validation. Placed at noon or later they were
  late 96.5% of the time in training (2,813 of 2,915) and 93.6% in validation
  (958 of 1,023). A Same Day order placed in the afternoon ships on the next
  calendar day.
- Without order hour, the six-input model is no better than the frozen tree on
  the tie-fair measures (tie-shuffled AP 0.792 against 0.790, lower precision).
  Region, segment, category, weekday, and month do not add skill here.
- The **lean candidate** uses only shipping mode, scheduled days, and order
  hour. It matches the six-input model with fewer inputs, so it is the
  preferred development comparison.

**Order consistency, verified before aggregating.** For the always-late
reference, the profile rule, the frozen tree, and the lean candidate, 0 of
13,150 validation orders have items with different scores, and 0 have items
with different labels. The largest within-order score range is 0.0. The lean
candidate's inputs are all order-level: one shipping profile and one timestamp
per order.

**Timestamp semantics.**

- `order_date_dateorders` is the order placement timestamp. The order hour is
  its hour of day. Prediction time is order placement, so the value is known
  when the alert would fire.
- The source has no timezone. Hours are the recorded local order time, and no
  timezone is inferred.
- On the 157,741 training and validation rows: no missing timestamps, no order
  with more than one timestamp, and no row shipped before its order timestamp.
- **Documentation status.** `order_date_dateorders` is still "review-required"
  in `docs/FEATURE_POLICY.md` on `main`. The written order-time decision for it
  is in PR #18, which is open. Until that is reviewed and merged, the lean
  candidate is a development comparison only and is not eligible for deployment.

**Tie handling for ranking metrics.** The frozen tree gives four distinct
scores, so thousands of items are tied. Average precision as computed by
scikit-learn treats a tied group as a single step, which lowers AP for a model
with few distinct scores. A model with many distinct scores gains AP even when
the extra detail is noise. To compare fairly, this report also gives
**AP with ties shuffled**: tied items are put in random order and AP is
averaged over 20 fixed seeds. On that measure the gain from the frozen tree to
the lean candidate is 0.790 to 0.806 for items, not 0.742 to 0.803. Precision,
recall, and alert counts are not affected by ties.

## 6. The 0.50 threshold

### Why 0.50

The tree has four scores, so only five alert policies exist. From
`reports/validation_alert_policies.json` (order items):

| Policy | Profiles alerted | Threshold range | Precision | Recall | Alerts | False alerts | Missed late |
|---|---|---|---:|---:|---:|---:|---:|
| P1 | First Class | 0.769 < t ≤ 0.956 | 94.7% | 26.9% | 6,102 | 322 | 15,730 |
| **P2** | **First Class, Second Class** | **0.440 < t ≤ 0.769** | **84.2%** | **53.1%** | **13,577** | **2,146** | **10,079** |
| P3 | P2 + Same Day | 0.381 < t ≤ 0.440 | 79.4% | 57.6% | 15,612 | 3,223 | 9,121 |
| P4 | All four | t ≤ 0.381 | 54.5% | 100.0% | 39,496 | 17,986 | 0 |

- 0.50 selects P2. Any threshold above 0.440 and up to 0.769 gives the same
  alerts, so the deployed behaviour does not depend on the exact value.
- 0.50 has a plain meaning: alert on a profile when it was late more often than
  not in training.
- Moving from P2 to P3 adds 2,035 alerts, of which 958 are late. Only 47% of
  those extra alerts are correct, below the 54% late rate of all items.
- Moving from P2 to P1 removes 7,475 alerts that were 76% correct and nearly
  halves recall.

The Submission 2 report recorded that no alert budget or cost of a missed late
order was documented, and it set no approved operating point. 0.50 is a
reasonable default supported by this trade-off. It is not an operations
decision.

### Comparison at a common workload

At 0.50 the lean candidate alerts on more orders than the tree, so part of its
higher recall is simply more alerts. To separate the two, both are compared at
the frozen tree's observed alert count. **That workload is a comparison
assumption. Operations has not approved it.** Tied scores move the alert count
in steps, so the two nearest achievable lean policies are shown with their
actual counts.

| Unit | Policy | Threshold | Alerts | vs tree | Precision | Recall | False alerts | Missed late |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Order item | Frozen tree at 0.50 | 0.500 | 13,577 | 0 | 84.2% | 53.1% | 2,146 | 10,079 |
| Order item | Lean, nearest below | 0.753 | 13,320 | −257 | 85.5% | 52.9% | 1,933 | 10,123 |
| Order item | Lean, nearest above | 0.751 | 13,646 | +69 | 85.4% | 54.2% | 1,993 | 9,857 |
| Order item | Lean at 0.50 | 0.500 | 14,600 | +1,023 | 84.9% | 57.6% | 2,211 | 9,121 |
| Unique order | Frozen tree at 0.50 | 0.500 | 4,528 | 0 | 84.7% | 53.5% | 692 | 3,336 |
| Unique order | Lean, nearest below | 0.753 | 4,451 | −77 | 86.0% | 53.4% | 622 | 3,343 |
| Unique order | Lean, nearest above | 0.751 | 4,562 | +34 | 85.9% | 54.7% | 642 | 3,252 |
| Unique order | Lean at 0.50 | 0.500 | 4,883 | +355 | 85.4% | 58.1% | 714 | 3,003 |

Reading it:

- **At about the same workload, the gain is small.** With 69 more item alerts
  (0.5% more), the lean candidate misses 222 fewer late items and raises 153
  fewer false alerts. That is about one point of precision and one of recall.
- **At 0.50, the gain costs alerts.** The lean candidate catches 958 more late
  items for 1,023 more alerts and 65 more false alerts. Those extra alerts are
  the afternoon Same Day items, and 94% of them are late. The tree can reach the
  same 9,121 missed items only through P3, with 1,012 more false alerts.
- **Uncertainty.** The matched-workload thresholds near 0.75 cut between Second
  Class orders by hour. No evidence shows that hour separates late from on-time
  Second Class orders, so that particular cut is arbitrary. These are single
  validation-period estimates without confidence intervals.

### What a new threshold would need

The frozen 0.50 threshold stays for the live demo. Setting a different one would
need, from stakeholders:

1. How many alerts staff can act on per day or week.
2. The cost of a missed late order relative to an unnecessary alert.
3. The unit that staff act on: an order or an item.
4. A candidate frozen before scoring, then evaluated once on new untouched
   orders, because the current final test has already been examined.

## 7. Final-test claims

Use only the archived Submission 2 results for the frozen tree at 0.50:

| Unit | n | Precision | Recall | False alerts | Missed late | Source |
|---|---:|---:|---:|---:|---:|---|
| Order item | 22,778 | 84.65% | 54.02% | 1,223 | 5,743 | `reports/final_evaluation.json` |
| Unique order | 13,151 | 84.76% | 53.72% | 698 | 3,345 | `reports/order_level_evaluation.json` |

No final-test number exists for the lean candidate or model v2, and none should
be produced from the current test partition.

## 8. Limitations

- The data is historical (2015 to early 2018). Patterns such as the Same Day
  noon cutoff may reflect how this dataset records shipping days and may not
  hold in current operations.
- Risk is concentrated in shipping profile. The deployed model cannot tell two
  orders with the same profile apart, and it misses about 46% of late orders,
  mostly Standard Class.
- For Standard Class and Second Class, nothing tested here separates late from
  on-time orders at placement.
- Scores are training late rates, not calibrated deployment risks.
- The alert is a prioritisation aid for operations staff, not an automatic
  decision.

## 9. Reproduce

```bash
python -m src.export_deployment_model        # writes models/submission3/ (local, ignored)
python -m src.submission3_model_comparison   # rewrites the JSON, CSV, and figure in reports/
python -m pytest -q
```

Both commands need the canonical raw CSV in `data/raw/`. Neither scores the
final test. Results in this report were produced with Python 3.11.18, pandas
2.2.3, NumPy 2.1.3, and scikit-learn 1.5.2.

## 10. Slides for the deck

Source table: `reports/submission3_model_selection.csv`.
Figure: `reports/figures/submission3/alert_tradeoff.png`.

### Slide 1 — Model and benchmark

**Title:** A simple shipping-profile alert beats alerting on everything

- Question: at order placement, which orders should get a late-delivery alert?
- Split by time: train on 2015 to Nov 2016, check on Nov 2016 to Jul 2017
- Deployed model: alert on First Class and Second Class (threshold 0.50)
- 84% of alerts are correct, against 54% when alerting on everything
- It catches 53% of late items with about one third of the alerts

*Visual:* `alert_tradeoff.png`.

*Notes:* We split by time so the model is always checked on later orders than
it learned from, and whole orders stay together. The honest benchmark is a
lookup table of late rates by shipping profile. Our decision tree gives exactly
the same answers as that table, so we describe it as what it is. Compared with
alerting on every order, it sends about a third of the alerts and most of them
are right.

### Slide 2 — What we learned and the threshold

**Title:** One extra signal helps; the threshold is a workload choice

- Tested six more fields. Only the order hour helped, and only for Same Day
- Same Day placed before noon: 0% late. From noon: 94% late (validation)
- Adding order hour: recall 53% → 58%, with about 1,000 more alerts
- At the same number of alerts the gain is about one point
- We keep 0.50 for the demo. A new threshold needs an alert budget from operations
- Limitation: 46% of late orders are still missed, mostly Standard Class

*Notes:* Most extra fields added nothing. Order hour matters because a Same Day
order placed in the afternoon ships the next day. This is a validation result,
not a final-test result, so the deployed model is unchanged. The 0.50 cutoff
means "alert when a shipping profile was late more often than not". Lowering it
catches more late orders but adds mostly wrong alerts. Choosing differently
needs to know how many alerts staff can handle and what a missed late order
costs. The main limitation is that Standard Class lateness looks unpredictable
at order time, so those late orders are missed.

## 11. Handoffs

- **Abhiram (API):** artifact directory `models/submission3/` after running the
  exporter; load with `load_deployment_artifact()`; expected outputs in
  `reports/submission3_reference_predictions.json`, tolerance 1e-9.
- **Naw (deck and summary):** section 10, the CSV source table, and the figure.
