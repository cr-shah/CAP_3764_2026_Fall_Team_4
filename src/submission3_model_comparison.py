"""Validation-only model comparison and alert-threshold evidence for Submission 3.

Run ``python -m src.submission3_model_comparison``. Every model is fitted on the
training partition and scored on the same chronological validation rows. The
final-test partition is dropped before fitting and is never scored here.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import platform
from typing import Any

import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder

from .automl_evaluation import late_probabilities
from .baseline_evaluation import (
    DEFAULT_REPORT_PATH as BASELINE_REPORT_PATH,
    EXPECTED_RAW_SHA256,
    MODEL_FEATURES,
    ORDER_ID,
    ORDER_TIMESTAMP,
    TARGET_COLUMN,
    chronological_partitions,
    select_model_features,
)
from .data_loader import REPOSITORY_ROOT, load_raw_data, raw_file_metadata
from .data_validation import validate_target
from .leakage_guardrails import validate_model_features
from .order_level_evaluation import aggregate_orders
from .preprocessing import clean_supply_chain_data
from .tree_evaluation import (
    ALERT_THRESHOLD,
    DEFAULT_REPORT_PATH as TREE_REPORT_PATH,
    fit_tree,
    verify_reference_contract,
)


DEFAULT_REPORT_PATH = REPOSITORY_ROOT / "reports" / "submission3_model_selection.json"
DEFAULT_TABLE_PATH = REPOSITORY_ROOT / "reports" / "submission3_model_selection.csv"
ORDER_REPORT_PATH = REPOSITORY_ROOT / "reports" / "order_level_evaluation.json"
POLICY_REPORT_PATH = REPOSITORY_ROOT / "reports" / "validation_alert_policies.json"
DEFAULT_FIGURE_PATH = REPOSITORY_ROOT / "reports" / "figures" / "submission3" / "alert_tradeoff.png"

ITEM, ORDER = "order_item", "unique_order"
COMPUTED = "computed by src/submission3_model_comparison.py"
TIE_SHUFFLE_SEEDS = 20
PROFILE_COLUMNS = ["shipping_mode", "days_for_shipment_scheduled"]

# Lean development candidate from PR #18: the two frozen inputs plus the order hour.
LEAN_SOURCE_COLUMNS = ("shipping_mode", "days_for_shipment_scheduled", ORDER_TIMESTAMP)
LEAN_FEATURES = ["shipping_mode", "days_for_shipment_scheduled", "order_hour"]
# Settings chosen in PR #18 with chronological folds inside training; not re-tuned here.
LEAN_SETTINGS = {
    "learning_rate": 0.1, "max_iter": 200, "max_leaf_nodes": 15,
    "min_samples_leaf": 100, "early_stopping": False, "random_state": 42,
}

# Checked item-level validation results from PR #18 (reports/model_v2_validation.csv).
PR18_SOURCE = {
    "pull_request": 18,
    "commit": "ebd355b7ee2ca33132f94f9f6d7d022a7b8b4856",
    "file": "reports/model_v2_validation.csv",
}
PR18_LABEL = "PR #18 reports/model_v2_validation.csv at ebd355b; not recomputed on this branch"
PR18_ROWS = {
    "current_tree": {
        "average_precision": 0.742000, "average_precision_ties_shuffled": 0.790077, "roc_auc": 0.722912,
        "precision": 0.841939, "recall": 0.531427, "alert_rate": 0.343756,
        "false_alerts": 2146, "missed_late": 10079, "total_alerts": 13577, "distinct_scores": 4,
    },
    "v2_six_inputs": {
        "average_precision": 0.807032, "average_precision_ties_shuffled": 0.807036, "roc_auc": 0.748706,
        "precision": 0.839857, "recall": 0.579544, "alert_rate": 0.375810,
        "false_alerts": 2377, "missed_late": 9044, "total_alerts": 14843, "distinct_scores": 25690,
    },
    "v2_six_inputs_without_order_hour": {
        "average_precision": 0.791533, "average_precision_ties_shuffled": 0.791553, "roc_auc": 0.722471,
        "precision": 0.822098, "recall": 0.548257, "alert_rate": 0.363201,
        "false_alerts": 2552, "missed_late": 9717, "total_alerts": 14345, "distinct_scores": 15315,
    },
    "lean_candidate": {
        "average_precision": 0.803284, "average_precision_ties_shuffled": 0.806219, "roc_auc": 0.754813,
        "precision": 0.848562, "recall": 0.575965, "alert_rate": 0.369658,
        "false_alerts": 2211, "missed_late": 9121, "total_alerts": 14600, "distinct_scores": 96,
    },
}
PR18_ITEMS = 39496


def tie_shuffled_average_precision(target: np.ndarray, scores: np.ndarray) -> float:
    """Average precision after ordering equal scores at random (mean over fixed seeds).

    Plain AP treats a group of tied scores as one step, which lowers it for a
    model with few distinct scores. Shuffling ties compares models fairly.
    """
    values = []
    for seed in range(TIE_SHUFFLE_SEEDS):
        order = np.lexsort((np.random.default_rng(seed).random(len(scores)), scores))
        ranks = np.empty(len(scores))
        ranks[order] = np.arange(len(scores))
        values.append(average_precision_score(target, ranks))
    return float(np.mean(values))


def metric_row(
    model: str, unit: str, target: Any, scores: Any, threshold: float, source: str = COMPUTED
) -> dict[str, Any]:
    """Validation metrics for one model, one unit, and one alert threshold."""
    values, scores = np.asarray(target), np.asarray(scores, dtype=float)
    if scores.shape != values.shape or not np.isfinite(scores).all():
        raise ValueError("Expected one finite score per evaluated row.")
    if set(np.unique(values)) != {0, 1}:
        raise ValueError("The evaluated rows must contain both classes.")
    alerts, late = scores >= threshold, values == 1
    true_alerts, false_alerts = int((alerts & late).sum()), int((alerts & ~late).sum())
    return {
        "model": model, "unit": unit, "partition": "validation",
        "n": len(values), "late": int(late.sum()), "late_prevalence": float(late.mean()),
        "threshold": float(threshold),
        "average_precision": float(average_precision_score(values, scores)),
        "average_precision_ties_shuffled": tie_shuffled_average_precision(values, scores),
        "roc_auc": float(roc_auc_score(values, scores)),
        "precision": true_alerts / (true_alerts + false_alerts) if true_alerts + false_alerts else None,
        "recall": true_alerts / int(late.sum()),
        "alert_rate": float(alerts.mean()),
        "total_alerts": true_alerts + false_alerts, "true_alerts": true_alerts,
        "false_alerts": false_alerts, "missed_late": int((~alerts & late).sum()),
        "distinct_scores": int(np.unique(scores).size),
        "source": source,
    }


def group_late_rate_scores(training: pd.DataFrame, data: pd.DataFrame, columns: list[str]) -> np.ndarray:
    """Score each row with the training late rate of its group. No model is fitted."""
    rates = training.groupby(columns)[TARGET_COLUMN].mean()
    keys = pd.MultiIndex.from_frame(data[columns]) if len(columns) > 1 else pd.Index(data[columns[0]])
    scores = rates.reindex(keys).to_numpy(dtype=float)
    if np.isnan(scores).any():
        raise ValueError(f"Rows contain a {columns} group that never occurs in training.")
    return scores


def validate_lean_inputs() -> None:
    """The lean candidate may read only the two frozen inputs and the order timestamp."""
    if set(LEAN_SOURCE_COLUMNS) != {*MODEL_FEATURES, ORDER_TIMESTAMP}:
        raise ValueError("Lean candidate inputs differ from the reviewed development set.")
    validate_model_features(LEAN_SOURCE_COLUMNS, allow_review_required=True)


def lean_inputs(data: pd.DataFrame) -> pd.DataFrame:
    """Frozen inputs plus the hour of the order placement timestamp."""
    validate_lean_inputs()
    frame = data.loc[:, PROFILE_COLUMNS].replace({pd.NA: np.nan}).copy()
    frame["order_hour"] = data[ORDER_TIMESTAMP].dt.hour.astype(float)
    return frame.loc[:, LEAN_FEATURES]


def fit_lean_candidate(training: pd.DataFrame, **settings: Any) -> Pipeline:
    """Fit the lean gradient-boosting candidate on training rows only."""
    validate_target(training)
    encode = ColumnTransformer(
        [
            ("categorical", OrdinalEncoder(
                handle_unknown="use_encoded_value", unknown_value=np.nan
            ), ["shipping_mode"]),
            ("numeric", "passthrough", ["days_for_shipment_scheduled", "order_hour"]),
        ],
        remainder="drop",
    )
    model = HistGradientBoostingClassifier(categorical_features=[0], **{**LEAN_SETTINGS, **settings})
    return Pipeline([("encode", encode), ("model", model)]).fit(
        lean_inputs(training), training[TARGET_COLUMN]
    )


def order_consistency(data: pd.DataFrame, scores: Any) -> dict[str, Any]:
    """Count orders whose item rows disagree on the score or on the label."""
    working = pd.DataFrame({
        ORDER_ID: data[ORDER_ID].to_numpy(), "score": np.asarray(scores, dtype=float),
        TARGET_COLUMN: data[TARGET_COLUMN].to_numpy(),
    })
    grouped = working.groupby(ORDER_ID, sort=False)
    spread = grouped["score"].max() - grouped["score"].min()
    return {
        "orders": int(grouped.ngroups),
        "orders_with_varying_score": int((spread > 0).sum()),
        "max_within_order_score_range": float(spread.max()),
        "orders_with_varying_label": int((grouped[TARGET_COLUMN].nunique() > 1).sum()),
    }


def order_level_rows(data: pd.DataFrame, scores: Any) -> pd.DataFrame:
    """One row per order, only after proving label, inputs, and score agree within it."""
    return aggregate_orders(data, np.asarray(scores, dtype=float))


def closest_workload_policies(
    model: str, unit: str, target: Any, scores: Any, workload_alerts: int
) -> list[dict[str, Any]]:
    """Achievable policies nearest a target alert count.

    Rows with equal scores are alerted together, so the count can only move in
    steps. Return the largest policy at or below the workload and the smallest
    at or above it (one row when a policy matches exactly).
    """
    values, scores = np.asarray(target), np.asarray(scores, dtype=float)
    thresholds = np.unique(scores)[::-1]
    counts = np.array([(scores >= threshold).sum() for threshold in thresholds])
    chosen = []
    below = np.flatnonzero(counts <= workload_alerts)
    above = np.flatnonzero(counts >= workload_alerts)
    if below.size:
        chosen.append(("largest policy at or below the workload", below[-1]))
    if above.size and (not below.size or above[0] != below[-1]):
        chosen.append(("smallest policy at or above the workload", above[0]))
    rows = []
    for label, position in chosen:
        row = metric_row(model, unit, values, scores, float(thresholds[position]))
        row.update({
            "workload_policy": label, "workload_alerts": int(workload_alerts),
            "alerts_minus_workload": row["total_alerts"] - int(workload_alerts),
        })
        rows.append(row)
    return rows


def score_agreement(reference: Any, other: Any, threshold: float) -> dict[str, Any]:
    """Compare two score vectors on the same rows: values, ordering, and alerts."""
    reference, other = np.asarray(reference, dtype=float), np.asarray(other, dtype=float)
    pairs = pd.DataFrame({"reference": reference, "other": other}).drop_duplicates()
    ranked = pairs.rank(method="dense")
    return {
        "max_abs_score_difference": float(np.abs(reference - other).max()),
        "distinct_score_pairs": len(pairs),
        "same_ranking": bool((ranked["reference"] == ranked["other"]).all()),
        "share_of_rows_with_same_alert": float(((reference >= threshold) == (other >= threshold)).mean()),
    }


def same_day_hour_evidence(data: pd.DataFrame) -> dict[str, Any]:
    """Same Day late rate before noon and from noon, with item counts."""
    same_day = data.loc[data["shipping_mode"] == "Same Day"]
    after_noon = same_day[ORDER_TIMESTAMP].dt.hour >= 12
    result = {}
    for label, part in [("before_noon", same_day.loc[~after_noon]), ("noon_or_later", same_day.loc[after_noon])]:
        result[label] = {"items": len(part), "late_items": int(part[TARGET_COLUMN].sum()),
                         "late_rate": float(part[TARGET_COLUMN].mean())}
    return result


def timestamp_checks(training: pd.DataFrame, validation: pd.DataFrame) -> dict[str, Any]:
    """Data-quality facts about the placement timestamp on training and validation rows."""
    rows = pd.concat([training, validation])
    stamps = rows[ORDER_TIMESTAMP]
    shipped = rows["shipping_date_dateorders"]
    return {
        "rows_checked": len(rows),
        "missing_order_timestamps": int(stamps.isna().sum()),
        "timezone": "none in the source; hours are the recorded local order time",
        "orders_with_more_than_one_timestamp": int(
            (rows.groupby(ORDER_ID)[ORDER_TIMESTAMP].nunique() > 1).sum()
        ),
        "rows_shipped_before_order_timestamp": int((shipped < stamps).sum()),
        "first_order_timestamp": stamps.min().isoformat(),
        "last_order_timestamp": stamps.max().isoformat(),
    }


def require_close(label: str, actual: dict[str, Any], expected: dict[str, Any], fields: dict[str, str],
                  tolerance: float) -> None:
    """Fail loudly when a recomputed row disagrees with a checked reference."""
    for field, reference_field in fields.items():
        if isinstance(expected[reference_field], int):
            matches = actual[field] == expected[reference_field]
        else:
            matches = np.isclose(actual[field], expected[reference_field], rtol=0, atol=tolerance)
        if not matches:
            raise ValueError(f"{label}: {field} does not reproduce the checked reference.")


def load_training_and_validation(
    raw_path: str | Path | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any], dict[str, Any]]:
    """Rebuild the agreed split, verify it, and drop final test before returning."""
    source = raw_file_metadata(raw_path)
    if source["sha256"] != EXPECTED_RAW_SHA256:
        raise ValueError("Raw source checksum differs from the agreed DataCo source.")
    data, _ = clean_supply_chain_data(load_raw_data(raw_path))
    partitions = chronological_partitions(data)
    baseline = json.loads(BASELINE_REPORT_PATH.read_text(encoding="utf-8"))
    split = verify_reference_contract(partitions, str(source["sha256"]), baseline)
    training, validation = partitions.pop("train"), partitions.pop("validation")
    del partitions, data
    return training, validation, source, split


def compare_models(training: pd.DataFrame, validation: pd.DataFrame) -> dict[str, Any]:
    """Score every model on identical validation rows, per item and per unique order."""
    threshold = ALERT_THRESHOLD
    target = validation[TARGET_COLUMN].to_numpy()
    tree = fit_tree(training)
    scores = {
        "always_late": np.ones(len(validation)),
        "shipping_profile_late_rate_rule": group_late_rate_scores(training, validation, PROFILE_COLUMNS),
        "frozen_tree": late_probabilities(tree, select_model_features(validation).replace({pd.NA: np.nan})),
        "lean_candidate": late_probabilities(fit_lean_candidate(training), lean_inputs(validation)),
    }
    item_rows = [metric_row(name, ITEM, target, values, threshold) for name, values in scores.items()]
    consistency = {name: order_consistency(validation, values) for name, values in scores.items()}
    orders = {name: order_level_rows(validation, values) for name, values in scores.items()}
    order_rows = [
        metric_row(name, ORDER, frame[TARGET_COLUMN], frame["score"], threshold)
        for name, frame in orders.items()
    ]

    by_item = {row["model"]: row for row in item_rows}
    by_order = {row["model"]: row for row in order_rows}
    workload = []
    for name in ["shipping_profile_late_rate_rule", "lean_candidate"]:
        workload += closest_workload_policies(
            name, ITEM, target, scores[name], by_item["frozen_tree"]["total_alerts"]
        )
        workload += closest_workload_policies(
            name, ORDER, orders[name][TARGET_COLUMN], orders[name]["score"],
            by_order["frozen_tree"]["total_alerts"],
        )

    profile = scores["shipping_profile_late_rate_rule"]
    equivalence = {
        "frozen_tree_vs_profile_rule": score_agreement(profile, scores["frozen_tree"], threshold),
        "shipping_mode_only_rule_vs_profile_rule": score_agreement(
            profile, group_late_rate_scores(training, validation, ["shipping_mode"]), threshold
        ),
        "scheduled_days_only_rule_vs_profile_rule": score_agreement(
            profile, group_late_rate_scores(training, validation, ["days_for_shipment_scheduled"]), threshold
        ),
        "distinct_profiles_in_training": int(training[PROFILE_COLUMNS].drop_duplicates().shape[0]),
        "distinct_profiles_in_validation": int(validation[PROFILE_COLUMNS].drop_duplicates().shape[0]),
        "profile_scores": [
            {"shipping_mode": mode, "days_for_shipment_scheduled": int(days),
             "training_late_rate": float(rate), "training_items": int(size)}
            for (mode, days), (rate, size) in training.groupby(PROFILE_COLUMNS)[TARGET_COLUMN]
            .agg(["mean", "size"]).iterrows()
        ],
    }
    return {
        "item_rows": item_rows, "order_rows": order_rows, "workload_rows": workload,
        "order_consistency": consistency, "profile_benchmark": equivalence, "scores": scores,
    }


def imported_rows() -> list[dict[str, Any]]:
    """Item-level v2 rows quoted from PR #18, labelled as not recomputed here."""
    rows = []
    for name in ["v2_six_inputs", "v2_six_inputs_without_order_hour"]:
        rows.append({
            "model": name, "unit": ITEM, "partition": "validation", "n": PR18_ITEMS,
            "threshold": ALERT_THRESHOLD, **PR18_ROWS[name], "source": PR18_LABEL,
        })
    return rows


def run_model_comparison(
    raw_path: str | Path | None = None,
    report_path: Path = DEFAULT_REPORT_PATH,
    table_path: Path = DEFAULT_TABLE_PATH,
) -> dict[str, Any]:
    """Recompute the comparison, verify it against checked references, and write it."""
    training, validation, source, split = load_training_and_validation(raw_path)
    comparison = compare_models(training, validation)
    by_item = {row["model"]: row for row in comparison["item_rows"]}
    by_order = {row["model"]: row for row in comparison["order_rows"]}

    # Recomputed rows must agree with the tracked reports and with PR #18.
    tracked_tree = json.loads(TREE_REPORT_PATH.read_text(encoding="utf-8"))["validation_comparison"][1]
    tracked_tree = {**tracked_tree, **tracked_tree["confusion_counts"]}
    require_close("frozen tree vs reports/tree_validation.json", by_item["frozen_tree"], tracked_tree, {
        "average_precision": "average_precision", "precision": "precision", "recall": "recall",
        "true_alerts": "tp", "false_alerts": "fp", "missed_late": "fn",
    }, 1e-12)
    tracked_always = json.loads(BASELINE_REPORT_PATH.read_text(encoding="utf-8"))["validation_reference"]
    require_close("always late vs reports/always_late_validation.json", by_item["always_late"],
                  tracked_always, {"average_precision": "average_precision"}, 1e-12)
    tracked_order = next(
        row for row in json.loads(ORDER_REPORT_PATH.read_text(encoding="utf-8"))["results"]
        if row["partition"] == "validation"
    )
    require_close("frozen tree vs reports/order_level_evaluation.json", by_order["frozen_tree"], tracked_order, {
        "n": "orders", "late": "late_orders", "average_precision": "average_precision",
        "precision": "precision", "recall": "recall", "false_alerts": "false_alerts",
        "missed_late": "missed_late_orders", "total_alerts": "total_alerts",
    }, 1e-12)
    pr18_fields = {name: name for name in PR18_ROWS["lean_candidate"]}
    require_close("frozen tree vs PR #18", by_item["frozen_tree"], PR18_ROWS["current_tree"], pr18_fields, 1e-6)
    require_close("lean candidate vs PR #18", by_item["lean_candidate"], PR18_ROWS["lean_candidate"],
                  pr18_fields, 1e-6)
    if by_item["frozen_tree"]["n"] != PR18_ITEMS:
        raise ValueError("Validation rows differ from the rows evaluated in PR #18.")

    policies = json.loads(POLICY_REPORT_PATH.read_text(encoding="utf-8"))
    report = {
        "purpose": "development comparison on validation; not a final-test estimate",
        "partition": "validation",
        "fit_partition": "train",
        "final_test_scored": False,
        "source_sha256": source["sha256"],
        "split_manifest_sha256": split["manifest_sha256"],
        "validation_items": len(validation),
        "validation_orders": int(validation[ORDER_ID].nunique()),
        "training_items": len(training),
        "alert_threshold": ALERT_THRESHOLD,
        "alert_rule": "alert when the late score is at or above the threshold",
        "tie_shuffle_seeds": TIE_SHUFFLE_SEEDS,
        "lean_candidate": {
            "inputs": LEAN_FEATURES, "source_columns": list(LEAN_SOURCE_COLUMNS),
            "estimator": "HistGradientBoostingClassifier", "settings": LEAN_SETTINGS,
            "settings_source": "selected in PR #18 with chronological folds inside training",
        },
        "pr18_source": PR18_SOURCE,
        "checked_against": [
            "reports/tree_validation.json", "reports/always_late_validation.json",
            "reports/order_level_evaluation.json", "PR #18 reports/model_v2_validation.csv",
        ],
        "threshold_050_item_level": comparison["item_rows"] + imported_rows(),
        "threshold_050_unique_order": comparison["order_rows"],
        "common_workload": {
            "assumption": "the frozen tree's observed validation alert count; not approved by operations",
            "item_alerts": by_item["frozen_tree"]["total_alerts"],
            "order_alerts": by_order["frozen_tree"]["total_alerts"],
            "policies": comparison["workload_rows"],
        },
        "order_consistency": comparison["order_consistency"],
        "validation_orders_with_more_than_one_category_name": int(
            (validation.groupby(ORDER_ID)["category_name"].nunique() > 1).sum()
        ),
        "profile_benchmark": comparison["profile_benchmark"],
        "same_day_order_hour": {
            "training": same_day_hour_evidence(training),
            "validation": same_day_hour_evidence(validation),
        },
        "order_timestamp_checks": timestamp_checks(training, validation),
        "frozen_tree_policy_report": {
            "file": "reports/validation_alert_policies.json",
            "operating_point_recorded_there": policies["operating_point"],
            "decision_basis_recorded_there": policies["decision_basis"],
        },
        "runtime": {
            "python": platform.python_version(), "pandas": pd.__version__,
            "numpy": np.__version__, "scikit_learn": sklearn.__version__,
        },
    }
    table = pd.concat([
        pd.DataFrame(report["threshold_050_item_level"]).assign(comparison="threshold 0.50"),
        pd.DataFrame(report["threshold_050_unique_order"]).assign(comparison="threshold 0.50"),
        pd.DataFrame(comparison["workload_rows"]).assign(comparison="common workload"),
    ], ignore_index=True)
    leading = ["comparison", "model", "unit", "partition", "n", "late", "threshold"]
    table = table.loc[:, leading + [name for name in table.columns if name not in leading]]
    report_path, table_path = Path(report_path), Path(table_path)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    table_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8", newline="\n")
    table.to_csv(table_path, index=False, lineterminator="\n", float_format="%.6f")
    return report


def write_tradeoff_figure(report: dict[str, Any], path: Path = DEFAULT_FIGURE_PATH) -> Path:
    """Draw precision and recall at the 0.50 threshold for the slide deck."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = {row["model"]: row for row in report["threshold_050_item_level"]}
    policies = [
        ("always_late", "Alert on\nevery item"),
        ("frozen_tree", "Frozen tree\n(deployed)"),
        ("lean_candidate", "Lean candidate\n(experiment)"),
    ]
    series = [("recall", "Late items that get an alert", "#2a78d6"),
              ("precision", "Alerts that are really late", "#eb6834")]
    figure, axis = plt.subplots(figsize=(9, 5.2))
    width = 0.34
    for offset, (field, label, color) in zip([-width / 2 - 0.01, width / 2 + 0.01], series):
        heights = [100 * rows[name][field] for name, _ in policies]
        positions = [index + offset for index in range(len(policies))]
        axis.bar(positions, heights, width=width, color=color, label=label)
        for position, height in zip(positions, heights):
            axis.text(position, height + 1.5, f"{height:.0f}%", ha="center", va="bottom",
                      fontsize=15, color="#191919")
    axis.set_xticks(range(len(policies)), [label for _, label in policies], fontsize=14, color="#191919")
    axis.set_ylim(0, 118)
    axis.set_yticks([0, 25, 50, 75, 100], ["0%", "25%", "50%", "75%", "100%"], fontsize=12, color="#666666")
    axis.grid(axis="y", color="#e5e5e5", linewidth=0.8)
    axis.set_axisbelow(True)
    for side in ["top", "right", "left"]:
        axis.spines[side].set_visible(False)
    axis.spines["bottom"].set_color("#cccccc")
    axis.tick_params(length=0)
    axis.legend(frameon=False, fontsize=13, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.02))
    axis.set_title(
        "Alert quality at the 0.50 threshold", fontsize=17, color="#191919", loc="left", pad=34
    )
    figure.text(
        0.012, 0.012,
        f"Validation orders, {report['validation_items']:,} order items. Not a final-test estimate.",
        fontsize=11, color="#666666",
    )
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.tight_layout(rect=(0, 0.04, 1, 1))
    figure.savefig(path, dpi=150, facecolor="white")
    plt.close(figure)
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-path", type=Path, default=None)
    parser.add_argument("--report-path", type=Path, default=DEFAULT_REPORT_PATH)
    parser.add_argument("--table-path", type=Path, default=DEFAULT_TABLE_PATH)
    parser.add_argument("--figure-path", type=Path, default=DEFAULT_FIGURE_PATH)
    arguments = parser.parse_args()
    report = run_model_comparison(arguments.raw_path, arguments.report_path, arguments.table_path)
    write_tradeoff_figure(report, arguments.figure_path)
    columns = ["model", "unit", "threshold", "average_precision", "average_precision_ties_shuffled",
               "precision", "recall", "alert_rate", "total_alerts", "false_alerts", "missed_late"]
    for key in ["threshold_050_item_level", "threshold_050_unique_order"]:
        print(pd.DataFrame(report[key])[columns].to_string(index=False))
    print(pd.DataFrame(report["common_workload"]["policies"])[columns + ["alerts_minus_workload"]]
          .to_string(index=False))


if __name__ == "__main__":
    main()
