# Executive Summary Report

Team Number: 4

Date: December 9, 2026

Subject: Late Delivery Risk Prediction and Reproducible Deployment

## Project Goal

Identify orders at risk of late delivery when an order is placed so operations staff can prioritize proactive handling. The frozen alert provides a concentrated watch list, while missing many late orders. The demonstration retains Submission 2's depth-3 decision tree and fixed 0.50 threshold.

## Major Findings

DataCo contains 180,519 order-item records across 65,752 orders placed from January 2015 through January 2018. Shipping mode and scheduled shipping days define four permitted profiles. The frozen tree alerts on First Class and Second Class.

On the archived final test, item-level average precision was 0.749683 versus 0.548336 for the always-late reference. This comparison uses 22,778 items. Supplemental unique-order results count each of 13,151 orders once. The units and denominators remain separate below.

| Final test unit | Count | Precision | Recall |
|---|---:|---:|---:|
| Order item | 22,778 | 84.65% | 54.02% |
| Unique order | 13,151 | 84.76% | 53.72% |

The tree missed 5,743 late items and produced 1,223 false item alerts. Counting orders once, it missed 3,345 late orders and produced 698 false alerts. High precision can focus staff attention, but recall limits coverage.

On validation's 39,496 items, the frozen rule alerted on 34.4%, with 84.2% precision and 53.1% recall. Adding Same Day raised recall to 57.6% and workload to 39.5%, while precision fell to 79.4%. No documented intervention budget establishes an economically optimal threshold.

## Recommendations

Use the alerts as a prioritization aid for operations staff. Preserve separate handling for unalerted orders, particularly Standard Class, which accounts for 90.5% of missed late validation items. Agree on intervention capacity and the relative cost of misses and false alarms before selecting a future threshold. Monitor shipping-profile late rates and test interventions with a control group before claiming business impact.

## Analytical Overview

The setup imports an authorized Kaggle archive, verifies the canonical checksum, and normalizes CRLF only in a staged copy. Deterministic cleaning removes direct customer identifiers. Whole orders remain together in chronological partitions: 118,245 training items, 39,496 validation items, and 22,778 final-test items. Learned preprocessing and the frozen model fit training only. The already-examined final test supports archived claims and cannot guide further decisions.

The deployment contract exports one trusted local pipeline for FastAPI individual and batch predictions. Streamlit submits synthetic shipping profiles to that service. Reproduction uses the renamed Conda specification, archive import, preflight, preprocessing, model export, Uvicorn, and Streamlit commands documented in the README. Joined service verification remains pending owner integration.

## Risks and Limitations

Historical shipping patterns may not generalize to current operations. Four profiles cannot distinguish orders within a profile, and the model misses about 46% of late orders. Earlier EDA used the full dataset. Results describe associations and do not establish causal benefits or production readiness. New predictors, preprocessing, or threshold decisions require a fresh protocol and untouched test data.
