"""Submission 3 comparison: metric arithmetic, units, workload matching, and tracked outputs."""

from __future__ import annotations

import hashlib
import json

import numpy as np
import pandas as pd
import pytest

from src import submission3_model_comparison as comparison
from src.baseline_evaluation import (
    EXPECTED_RAW_SHA256, MODEL_FEATURES, ORDER_ID, ORDER_TIMESTAMP, TARGET_COLUMN,
    audit_partitions, chronological_partitions, split_manifest,
)

PROFILES = [("Same Day", 0), ("First Class", 1), ("Second Class", 2), ("Standard Class", 4)]


def synthetic_items() -> pd.DataFrame:
    """Forty made-up orders of twenty items; Same Day is late only when placed from noon."""
    orders = np.repeat(np.arange(40), 20)
    profile, block = orders % 4, orders // 4
    hour = (block * 7) % 24
    late = np.select(
        [profile == 0, profile == 1, profile == 2], [hour >= 12, True, block % 4 != 0],
        default=block % 6 == 0,
    )
    return pd.DataFrame({
        ORDER_ID: orders,
        ORDER_TIMESTAMP: pd.Timestamp("2020-01-01") + pd.to_timedelta(orders * 24 + hour, unit="h"),
        TARGET_COLUMN: late.astype(int),
        "days_for_shipment_scheduled": np.array([days for _, days in PROFILES])[profile],
        "shipping_mode": np.array([mode for mode, _ in PROFILES])[profile],
        "shipping_date_dateorders": pd.Timestamp("2020-01-02") + pd.to_timedelta(orders * 24 + hour, unit="h"),
        "category_name": np.where(np.arange(len(orders)) % 2, "Cleats", "Fishing"),
    })


def test_metric_row_counts_alerts_at_or_above_the_threshold():
    row = comparison.metric_row("model", comparison.ITEM, [1, 0, 0, 1], [0.5, 0.49, 0.9, 0.1], 0.5)

    assert row["n"] == 4 and row["late"] == 2 and row["partition"] == "validation"
    assert row["total_alerts"] == 2 and row["true_alerts"] == 1
    assert row["false_alerts"] == 1 and row["missed_late"] == 1
    assert row["precision"] == 0.5 and row["recall"] == 0.5 and row["alert_rate"] == 0.5
    assert row["distinct_scores"] == 4


def test_metric_row_reports_undefined_precision_without_alerts():
    row = comparison.metric_row("model", comparison.ITEM, [1, 0], [0.2, 0.1], 0.5)

    assert row["precision"] is None and row["total_alerts"] == 0 and row["missed_late"] == 1


def test_metric_row_rejects_single_class_or_misaligned_scores():
    with pytest.raises(ValueError, match="both classes"):
        comparison.metric_row("model", comparison.ITEM, [1, 1], [0.2, 0.1], 0.5)
    with pytest.raises(ValueError, match="one finite score"):
        comparison.metric_row("model", comparison.ITEM, [1, 0], [0.2], 0.5)


def test_tie_shuffling_only_changes_average_precision_when_scores_tie():
    target = np.array([1, 0] * 200)
    tied = np.where(np.arange(400) < 200, 0.8, 0.2)
    distinct = np.linspace(0, 1, 400)
    plain_tied = comparison.metric_row("tied", comparison.ITEM, target, tied, 0.5)
    plain_distinct = comparison.metric_row("distinct", comparison.ITEM, target, distinct, 0.5)

    assert plain_tied["average_precision_ties_shuffled"] != plain_tied["average_precision"]
    assert np.isclose(
        plain_distinct["average_precision_ties_shuffled"], plain_distinct["average_precision"], atol=1e-12
    )


def test_profile_rule_uses_training_labels_only_and_rejects_unseen_profiles():
    items = synthetic_items()
    parts = chronological_partitions(items)
    scores = comparison.group_late_rate_scores(parts["train"], parts["validation"], comparison.PROFILE_COLUMNS)
    flipped = parts["validation"].assign(**{TARGET_COLUMN: 1 - parts["validation"][TARGET_COLUMN]})
    expected = parts["train"].groupby("shipping_mode")[TARGET_COLUMN].mean()

    assert np.array_equal(
        scores, comparison.group_late_rate_scores(parts["train"], flipped, comparison.PROFILE_COLUMNS)
    )
    assert np.allclose(scores, parts["validation"]["shipping_mode"].map(expected).to_numpy())
    unseen = parts["validation"].assign(shipping_mode="Drone")
    with pytest.raises(ValueError, match="never occurs in training"):
        comparison.group_late_rate_scores(parts["train"], unseen, comparison.PROFILE_COLUMNS)


def test_order_consistency_blocks_unique_order_results_for_item_varying_scores():
    validation = chronological_partitions(synthetic_items())["validation"]
    constant = np.full(len(validation), 0.7)
    varying = constant.copy()
    varying[0] = 0.1

    assert comparison.order_consistency(validation, constant)["orders_with_varying_score"] == 0
    assert len(comparison.order_level_rows(validation, constant)) == validation[ORDER_ID].nunique()
    report = comparison.order_consistency(validation, varying)
    assert report["orders_with_varying_score"] == 1
    assert np.isclose(report["max_within_order_score_range"], 0.6)
    with pytest.raises(ValueError, match="consistent value"):
        comparison.order_level_rows(validation, varying)


def test_closest_workload_policies_show_actual_counts_when_ties_prevent_a_match():
    target = np.array([1, 1, 0, 1, 0, 0, 1, 0])
    scores = np.array([0.9, 0.9, 0.9, 0.6, 0.6, 0.3, 0.3, 0.3])
    rows = comparison.closest_workload_policies("model", comparison.ITEM, target, scores, 4)

    assert [row["total_alerts"] for row in rows] == [3, 5]
    assert [row["alerts_minus_workload"] for row in rows] == [-1, 1]
    assert [row["threshold"] for row in rows] == [0.9, 0.6]
    assert all(row["workload_alerts"] == 4 for row in rows)
    exact = comparison.closest_workload_policies("model", comparison.ITEM, target, scores, 5)
    assert [row["total_alerts"] for row in exact] == [5] and exact[0]["alerts_minus_workload"] == 0


def test_score_agreement_detects_different_rankings_and_alerts():
    same = comparison.score_agreement([0.9, 0.4, 0.4], [0.9, 0.4, 0.4], 0.5)
    different = comparison.score_agreement([0.9, 0.4, 0.2], [0.3, 0.6, 0.2], 0.5)

    assert same == {"max_abs_score_difference": 0.0, "distinct_score_pairs": 2,
                    "same_ranking": True, "share_of_rows_with_same_alert": 1.0}
    assert different["same_ranking"] is False
    assert np.isclose(different["share_of_rows_with_same_alert"], 1 / 3)


def test_lean_candidate_reads_only_frozen_inputs_and_the_order_hour():
    items = synthetic_items()
    inputs = comparison.lean_inputs(items)

    comparison.validate_lean_inputs()
    assert list(inputs.columns) == ["shipping_mode", "days_for_shipment_scheduled", "order_hour"]
    assert inputs["order_hour"].equals(items[ORDER_TIMESTAMP].dt.hour.astype(float))
    assert set(comparison.LEAN_SOURCE_COLUMNS) == {*MODEL_FEATURES, ORDER_TIMESTAMP}


def test_lean_candidate_learns_the_same_day_noon_cutoff_from_training():
    items = synthetic_items()
    model = comparison.fit_lean_candidate(items, min_samples_leaf=5, max_iter=40)
    probe = pd.DataFrame({
        "shipping_mode": ["Same Day", "Same Day"], "days_for_shipment_scheduled": [0, 0],
        ORDER_TIMESTAMP: pd.to_datetime(["2020-03-01 09:00", "2020-03-01 15:00"]),
    })
    morning, afternoon = comparison.late_probabilities(model, comparison.lean_inputs(probe))

    assert afternoon > 0.5 > morning


def test_compare_models_scores_identical_rows_per_unit_and_matches_tree_to_profile_rule():
    parts = chronological_partitions(synthetic_items())
    result = comparison.compare_models(parts["train"], parts["validation"])
    items = {row["model"]: row for row in result["item_rows"]}
    orders = {row["model"]: row for row in result["order_rows"]}

    assert {row["n"] for row in result["item_rows"]} == {len(parts["validation"])}
    assert {row["n"] for row in result["order_rows"]} == {parts["validation"][ORDER_ID].nunique()}
    assert {row["unit"] for row in result["item_rows"]} == {comparison.ITEM}
    assert {row["unit"] for row in result["order_rows"]} == {comparison.ORDER}
    assert result["profile_benchmark"]["frozen_tree_vs_profile_rule"]["same_ranking"] is True
    assert result["profile_benchmark"]["frozen_tree_vs_profile_rule"]["share_of_rows_with_same_alert"] == 1.0
    for field in ["precision", "recall", "total_alerts", "false_alerts", "missed_late"]:
        assert items["frozen_tree"][field] == items["shipping_profile_late_rate_rule"][field]
    assert items["always_late"]["recall"] == 1.0 and items["always_late"]["missed_late"] == 0
    assert all(value["orders_with_varying_score"] == 0 for value in result["order_consistency"].values())
    assert set(orders) == set(items)


def test_loader_drops_final_test_before_returning(tmp_path, monkeypatch):
    items = synthetic_items()
    parts = chronological_partitions(items)
    text = split_manifest(parts).to_csv(index=False, date_format="%Y-%m-%d %H:%M:%S", lineterminator="\n")
    baseline = {
        "source": {"sha256": EXPECTED_RAW_SHA256}, "prospective_model_features": list(MODEL_FEATURES),
        "split": {"manifest_sha256": hashlib.sha256(text.encode()).hexdigest(), **audit_partitions(parts)},
    }
    baseline_path = tmp_path / "baseline.json"
    baseline_path.write_text(json.dumps(baseline), encoding="utf-8")
    monkeypatch.setattr(comparison, "BASELINE_REPORT_PATH", baseline_path)
    monkeypatch.setattr(comparison, "raw_file_metadata", lambda path: {"sha256": EXPECTED_RAW_SHA256})
    monkeypatch.setattr(comparison, "load_raw_data", lambda path: items)
    monkeypatch.setattr(comparison, "clean_supply_chain_data", lambda data: (data, {}))

    training, validation, _, _ = comparison.load_training_and_validation()

    test_orders = set(parts["test"][ORDER_ID])
    assert set(training[ORDER_ID]) == set(parts["train"][ORDER_ID])
    assert set(validation[ORDER_ID]) == set(parts["validation"][ORDER_ID])
    assert not test_orders & (set(training[ORDER_ID]) | set(validation[ORDER_ID]))


def tracked_report() -> dict:
    return json.loads(comparison.DEFAULT_REPORT_PATH.read_text(encoding="utf-8"))


def test_tracked_comparison_is_validation_only_on_identical_rows():
    report = tracked_report()
    items, orders = report["threshold_050_item_level"], report["threshold_050_unique_order"]

    assert report["partition"] == "validation" and report["fit_partition"] == "train"
    assert report["final_test_scored"] is False
    assert {row["partition"] for row in items + orders + report["common_workload"]["policies"]} == {"validation"}
    assert {row["n"] for row in items} == {report["validation_items"]} == {39496}
    assert {row["n"] for row in orders} == {report["validation_orders"]} == {13150}
    assert {row["unit"] for row in items} == {"order_item"}
    assert {row["unit"] for row in orders} == {"unique_order"}
    assert all(row["threshold"] == 0.5 for row in items + orders)


def test_tracked_comparison_labels_imported_rows_and_order_consistency():
    report = tracked_report()
    items = {row["model"]: row for row in report["threshold_050_item_level"]}
    orders = {row["model"] for row in report["threshold_050_unique_order"]}

    for name in ["v2_six_inputs", "v2_six_inputs_without_order_hour"]:
        assert "PR #18" in items[name]["source"] and "not recomputed" in items[name]["source"]
        assert name not in orders  # item-varying inputs: no unique-order result
    assert report["validation_orders_with_more_than_one_category_name"] > 0
    assert all(value["orders_with_varying_score"] == 0 for value in report["order_consistency"].values())
    assert set(report["order_consistency"]) == orders
    for field in ["average_precision", "precision", "recall", "total_alerts", "false_alerts", "missed_late"]:
        assert items["frozen_tree"][field] == items["shipping_profile_late_rate_rule"][field]


def test_tracked_common_workload_rows_bracket_the_frozen_tree_alert_count():
    report = tracked_report()
    workload = report["common_workload"]
    tree_items = next(row for row in report["threshold_050_item_level"] if row["model"] == "frozen_tree")
    tree_orders = next(row for row in report["threshold_050_unique_order"] if row["model"] == "frozen_tree")

    assert workload["item_alerts"] == tree_items["total_alerts"]
    assert workload["order_alerts"] == tree_orders["total_alerts"]
    assert "not approved by operations" in workload["assumption"]
    for unit, target in [("order_item", workload["item_alerts"]), ("unique_order", workload["order_alerts"])]:
        lean = [row for row in workload["policies"] if row["model"] == "lean_candidate" and row["unit"] == unit]
        assert lean[0]["total_alerts"] <= target <= lean[-1]["total_alerts"]
        assert all(row["alerts_minus_workload"] == row["total_alerts"] - target for row in lean)


def test_tracked_json_and_csv_tables_agree():
    report = tracked_report()
    table = pd.read_csv(comparison.DEFAULT_TABLE_PATH)
    rows = (
        report["threshold_050_item_level"] + report["threshold_050_unique_order"]
        + report["common_workload"]["policies"]
    )

    assert len(table) == len(rows)
    for index, row in enumerate(rows):
        assert table.loc[index, "model"] == row["model"] and table.loc[index, "unit"] == row["unit"]
        for field in ["average_precision", "precision", "recall", "alert_rate", "threshold"]:
            assert np.isclose(table.loc[index, field], row[field], rtol=0, atol=5e-7)
        for field in ["n", "total_alerts", "false_alerts", "missed_late"]:
            assert table.loc[index, field] == row[field]


def test_tradeoff_figure_is_drawn_from_the_tracked_report(tmp_path):
    path = comparison.write_tradeoff_figure(tracked_report(), tmp_path / "figure.png")

    assert path.read_bytes().startswith(b"\x89PNG")
