"""Model v2: gradient boosting with extra order-time features, validation only.

Run ``python -m src.model_v2`` from the repository root. The model is fitted on
the training partition, compared with the current depth-3 tree on validation,
and saved as one scikit-learn ``Pipeline``. The final test partition is removed
before any fitting or scoring and is never predicted here.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import platform
from typing import Any

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OrdinalEncoder

from .automl_evaluation import (
    late_probabilities,
    make_inner_folds,
    probability_average_precision,
)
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
from .leakage_guardrails import (
    EDA_ONLY_COLUMNS,
    IDENTIFIER_COLUMNS,
    TARGET_COLUMNS,
    validate_model_features,
)
from .preprocessing import clean_supply_chain_data
from .tree_evaluation import (
    ALERT_THRESHOLD,
    DEFAULT_REPORT_PATH as TREE_REPORT_PATH,
    fit_tree,
    verify_reference_contract,
)


DEFAULT_TABLE_PATH = REPOSITORY_ROOT / "reports" / "model_v2_validation.csv"
DEFAULT_MODEL_PATH = REPOSITORY_ROOT / "models" / "model_v2.joblib"
DEFAULT_FEATURES_PATH = REPOSITORY_ROOT / "models" / "model_v2_features.json"

# Review-required fields promoted for v2; each has a note in docs/FEATURE_POLICY.md.
APPROVED_ORDER_TIME_COLUMNS = frozenset(
    {"order_region", "customer_segment", "category_name", ORDER_TIMESTAMP}
)
# Never model inputs, even though the guardrail's opt-in flag alone would allow some.
NEVER_MODEL_COLUMNS = frozenset(
    TARGET_COLUMNS
    | EDA_ONLY_COLUMNS
    | IDENTIFIER_COLUMNS
    | {"order_status", "benefit_per_order", "order_profit_per_order", "order_item_profit_ratio"}
)
CALENDAR_PARTS = ("order_dayofweek", "order_month", "order_hour")


@dataclass(frozen=True)
class FeatureSet:
    """Raw input columns plus the calendar parts derived from the order date."""

    name: str
    categorical: tuple[str, ...]
    numeric: tuple[str, ...]
    calendar: tuple[str, ...]

    @property
    def input_columns(self) -> list[str]:
        return [*self.categorical, *self.numeric, ORDER_TIMESTAMP]

    @property
    def label(self) -> str:
        return ", ".join([*self.categorical, *self.numeric, *self.calendar])


FEATURE_SETS = {
    # The saved model: the current two inputs, the requested fields, and order hour.
    "v2": FeatureSet(
        "v2",
        ("shipping_mode", "order_region", "customer_segment", "category_name"),
        ("days_for_shipment_scheduled",),
        CALENDAR_PARTS,
    ),
    # Ablation: the same model without order hour.
    "v2_without_order_hour": FeatureSet(
        "v2_without_order_hour",
        ("shipping_mode", "order_region", "customer_segment", "category_name"),
        ("days_for_shipment_scheduled",),
        ("order_dayofweek", "order_month"),
    ),
    # Ablation: only the current two inputs plus order hour.
    "lean": FeatureSet(
        "lean", ("shipping_mode",), ("days_for_shipment_scheduled",), ("order_hour",)
    ),
}

FIXED_PARAMETERS = {"min_samples_leaf": 100, "early_stopping": False, "random_state": 42}
PARAMETER_GRID = {
    "model__learning_rate": [0.05, 0.1],
    "model__max_iter": [100, 200],
    "model__max_leaf_nodes": [7, 15],
}
TIE_SHUFFLE_SEEDS = 20


def validate_v2_inputs(columns: list[str] | tuple[str, ...]) -> None:
    """Allow only the documented order-time fields; forbidden fields always fail."""
    selected = set(columns)
    blocked = sorted(selected & NEVER_MODEL_COLUMNS)
    if blocked:
        raise ValueError(f"Columns that must never be model inputs: {blocked}")
    unreviewed = sorted(selected - APPROVED_ORDER_TIME_COLUMNS - set(MODEL_FEATURES))
    if unreviewed:
        raise ValueError(f"Columns without a documented order-time decision: {unreviewed}")
    # Explicit opt-in through the existing guardrail; forbidden columns still raise there.
    validate_model_features(selected, allow_review_required=True)


def add_order_calendar_features(
    frame: pd.DataFrame,
    calendar: tuple[str, ...] = CALENDAR_PARTS,
    numeric: tuple[str, ...] = ("days_for_shipment_scheduled",),
) -> pd.DataFrame:
    """Turn the order timestamp into day-of-week, month, and hour columns.

    Deterministic and row-wise: nothing is learned, so it is safe before fitting.
    Accepts datetimes or ISO strings such as ``2017-03-14T15:30:00``.
    """
    output = pd.DataFrame(frame).copy()
    stamps = pd.to_datetime(output[ORDER_TIMESTAMP])
    parts = {
        "order_dayofweek": stamps.dt.dayofweek,  # Monday = 0
        "order_month": stamps.dt.month,
        "order_hour": stamps.dt.hour,
    }
    for name in calendar:
        output[name] = parts[name].astype(float)
    for name in numeric:
        output[name] = pd.to_numeric(output[name]).astype(float)
    output = output.drop(columns=[ORDER_TIMESTAMP])
    for name in output.columns.difference([*calendar, *numeric]):
        values = output[name].astype(object)
        output[name] = values.where(values.notna(), np.nan)
    return output


def build_pipeline(feature_set: FeatureSet, **model_parameters: Any) -> Pipeline:
    """Return the unfitted pipeline: calendar parts, category codes, boosting."""
    validate_v2_inputs(feature_set.input_columns)
    categorical = list(feature_set.categorical)
    numeric = [*feature_set.numeric, *feature_set.calendar]
    encode = ColumnTransformer(
        [
            # Unseen or missing categories become NaN, which boosting treats as missing.
            ("categorical", OrdinalEncoder(
                handle_unknown="use_encoded_value", unknown_value=np.nan
            ), categorical),
            ("numeric", "passthrough", numeric),
        ],
        remainder="drop",
    )
    model = HistGradientBoostingClassifier(
        categorical_features=list(range(len(categorical))),
        **{**FIXED_PARAMETERS, **model_parameters},
    )
    calendar = FunctionTransformer(
        add_order_calendar_features,
        kw_args={"calendar": feature_set.calendar, "numeric": feature_set.numeric},
    )
    return Pipeline([("calendar", calendar), ("encode", encode), ("model", model)])


def tune_on_training(
    training: pd.DataFrame, feature_set: FeatureSet
) -> tuple[Pipeline, pd.DataFrame]:
    """Pick boosting settings with chronological folds inside training only."""
    training = training.sort_values([ORDER_TIMESTAMP, ORDER_ID], kind="stable").reset_index(drop=True)
    validate_target(training)
    folds, _ = make_inner_folds(training)
    search = GridSearchCV(
        build_pipeline(feature_set), PARAMETER_GRID, scoring=probability_average_precision,
        cv=folds, refit=True, n_jobs=1, error_score="raise",
    ).fit(training[feature_set.input_columns], training[TARGET_COLUMN])
    table = pd.DataFrame(search.cv_results_["params"])
    table.columns = [name.removeprefix("model__") for name in table.columns]
    table["mean_fold_average_precision"] = search.cv_results_["mean_test_score"]
    table["selected"] = np.arange(len(table)) == search.best_index_
    return search.best_estimator_, table


def tie_shuffled_average_precision(target: np.ndarray, scores: np.ndarray) -> float:
    """Average precision when items with equal scores are ordered at random.

    A model with only a few distinct scores has large ties, which lowers plain
    AP. Shuffling ties puts coarse and fine-grained models on the same footing.
    """
    values = []
    for seed in range(TIE_SHUFFLE_SEEDS):
        order = np.lexsort((np.random.default_rng(seed).random(len(scores)), scores))
        ranks = np.empty(len(scores))
        ranks[order] = np.arange(len(scores))
        values.append(average_precision_score(target, ranks))
    return float(np.mean(values))


def validation_metrics(
    model_name: str, role: str, features: str, target: pd.Series, scores: np.ndarray,
    threshold: float = ALERT_THRESHOLD,
) -> dict[str, Any]:
    """Per-item validation metrics at one alert threshold."""
    values = np.asarray(target)
    scores = np.asarray(scores, dtype=float)
    alerts = scores >= threshold
    true_alerts = int((alerts & (values == 1)).sum())
    false_alerts = int((alerts & (values == 0)).sum())
    missed = int((~alerts & (values == 1)).sum())
    return {
        "model": model_name, "role": role, "features": features, "partition": "validation",
        "items": len(values), "threshold": threshold,
        "average_precision": float(average_precision_score(values, scores)),
        "average_precision_ties_shuffled": tie_shuffled_average_precision(values, scores),
        "roc_auc": float(roc_auc_score(values, scores)),
        "precision": true_alerts / (true_alerts + false_alerts) if true_alerts + false_alerts else None,
        "recall": true_alerts / (true_alerts + missed),
        "alert_rate": float(alerts.mean()),
        "false_alerts": false_alerts, "missed_late_items": missed,
        "total_alerts": true_alerts + false_alerts,
        "distinct_scores": int(np.unique(scores).size),
    }


def compare_on_validation(
    training: pd.DataFrame, validation: pd.DataFrame, saved_feature_set: str = "v2"
) -> dict[str, Any]:
    """Fit every model on training only and score all of them on the same validation items."""
    validate_target(validation)
    target = validation[TARGET_COLUMN]
    tree = fit_tree(training)
    scores = {"current_tree": late_probabilities(
        tree, select_model_features(validation).replace({pd.NA: np.nan})
    )}
    rows = [validation_metrics(
        "current_tree", "current frozen model", ", ".join(MODEL_FEATURES), target, scores["current_tree"]
    )]
    tuned, cv_table = tune_on_training(training, FEATURE_SETS["v2"])
    settings = {
        name: tuned.named_steps["model"].get_params()[name]
        for name in ["learning_rate", "max_iter", "max_leaf_nodes"]
    }
    models = {"current_tree": tree}
    for name, feature_set in FEATURE_SETS.items():
        # Ablations reuse the settings chosen for v2; only the inputs differ.
        model = tuned if name == "v2" else build_pipeline(feature_set, **settings).fit(
            training[feature_set.input_columns], training[TARGET_COLUMN]
        )
        key = f"hgb_{name}"
        models[key] = model
        scores[key] = late_probabilities(model, validation[feature_set.input_columns])
        role = "saved model" if name == saved_feature_set else "ablation"
        rows.append(validation_metrics(key, role, feature_set.label, target, scores[key]))
    return {
        "results": pd.DataFrame(rows), "cv_table": cv_table, "settings": settings,
        "models": models, "scores": scores, "saved_model": f"hgb_{saved_feature_set}",
    }


def load_training_and_validation(
    raw_path: str | Path | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Rebuild the agreed chronological split and drop final test before returning."""
    source = raw_file_metadata(raw_path)
    if source["sha256"] != EXPECTED_RAW_SHA256:
        raise ValueError("Raw source checksum differs from the agreed DataCo source.")
    data, _ = clean_supply_chain_data(load_raw_data(raw_path))
    partitions = chronological_partitions(data)
    baseline = json.loads(BASELINE_REPORT_PATH.read_text(encoding="utf-8"))
    verify_reference_contract(partitions, str(source["sha256"]), baseline)
    training, validation = partitions.pop("train"), partitions.pop("validation")
    del partitions, data
    return training, validation, source


def describe_inputs(
    model: Pipeline, feature_set: FeatureSet, training: pd.DataFrame
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """List the exact API input fields, their types, and one example row."""
    encoder = model.named_steps["encode"].named_transformers_["categorical"]
    fields, example = [], {}
    for name, categories in zip(feature_set.categorical, encoder.categories_):
        allowed = [str(value) for value in categories if isinstance(value, str)]
        example[name] = str(training[name].mode().iloc[0])
        fields.append({
            "name": name, "type": "string", "required": True,
            "values_seen_in_training": allowed,
        })
    for name in feature_set.numeric:
        example[name] = int(training[name].mode().iloc[0])
        fields.append({
            "name": name, "type": "integer", "required": True,
            "values_seen_in_training": sorted(int(value) for value in training[name].unique()),
        })
    example[ORDER_TIMESTAMP] = "2017-03-14T15:30:00"
    fields.append({
        "name": ORDER_TIMESTAMP, "type": "datetime", "required": True,
        "format": "ISO 8601 local order time without timezone, e.g. 2017-03-14T15:30:00",
        "used_for": list(feature_set.calendar),
    })
    return fields, example


def load_model(path: str | Path = DEFAULT_MODEL_PATH) -> Pipeline:
    """Load the saved pipeline. ``src.model_v2`` must be importable where it is loaded."""
    return joblib.load(path)


def predict_late_probability(
    model: Pipeline, records: pd.DataFrame | dict[str, Any] | list[dict[str, Any]]
) -> np.ndarray:
    """Return the late-delivery probability for each input row."""
    frame = pd.DataFrame([records] if isinstance(records, dict) else records)
    expected = list(model.feature_names_in_)
    missing = [name for name in expected if name not in frame.columns]
    if missing:
        raise ValueError(f"Missing input fields: {missing}")
    validate_v2_inputs(expected)
    return late_probabilities(model, frame[expected])


def run_model_v2(
    raw_path: str | Path | None = None,
    table_path: Path = DEFAULT_TABLE_PATH,
    model_path: Path = DEFAULT_MODEL_PATH,
    features_path: Path = DEFAULT_FEATURES_PATH,
    saved_feature_set: str = "v2",
) -> dict[str, Any]:
    """Compare on validation, then write the results table, model, and input schema."""
    training, validation, source = load_training_and_validation(raw_path)
    comparison = compare_on_validation(training, validation, saved_feature_set)
    results = comparison["results"]
    recorded = json.loads(TREE_REPORT_PATH.read_text(encoding="utf-8"))["validation_comparison"][1]
    if not np.isclose(results.loc[0, "average_precision"], recorded["average_precision"], rtol=0, atol=1e-12):
        raise ValueError("Current tree validation AP does not reproduce the recorded result.")

    feature_set = FEATURE_SETS[saved_feature_set]
    model = comparison["models"][comparison["saved_model"]]
    fields, example = describe_inputs(model, feature_set, training)
    table_path, model_path, features_path = Path(table_path), Path(model_path), Path(features_path)
    for path in [table_path, model_path, features_path]:
        path.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(table_path, index=False, lineterminator="\n", float_format="%.6f")
    joblib.dump(model, model_path, compress=3)
    saved_row = results.loc[results["model"] == comparison["saved_model"]].iloc[0]
    schema = {
        "model_file": "models/model_v2.joblib",
        "model": "scikit-learn Pipeline: order-date parts -> category codes -> HistGradientBoostingClassifier",
        "feature_set": saved_feature_set,
        "target": TARGET_COLUMN,
        "output": "predict_proba(X)[:, 1] is the probability that the order item is delivered late",
        "alert_threshold": ALERT_THRESHOLD,
        "input_column_order": feature_set.input_columns,
        "input_fields": fields,
        "derived_inside_pipeline": list(feature_set.calendar),
        "unknown_values": "Unseen category values and nulls are accepted and treated as missing.",
        "example_row": example,
        "example_late_probability": round(float(predict_late_probability(model, example)[0]), 6),
        "how_to_load": (
            "from src.model_v2 import load_model, predict_late_probability; "
            "model = load_model(); predict_late_probability(model, example_row)"
        ),
        "selected_settings": {**comparison["settings"], **FIXED_PARAMETERS},
        "fit_partition": "train",
        "training_items": len(training),
        "validation": {
            name: (None if pd.isna(saved_row[name]) else float(saved_row[name]))
            for name in ["average_precision", "roc_auc", "precision", "recall", "alert_rate"]
        },
        "final_test_evaluated": False,
        "source_sha256": source["sha256"],
        "runtime": {
            "python": platform.python_version(), "pandas": pd.__version__,
            "numpy": np.__version__, "scikit_learn": sklearn.__version__,
            "joblib": joblib.__version__,
        },
    }
    features_path.write_text(json.dumps(schema, indent=2) + "\n", encoding="utf-8", newline="\n")
    return {**comparison, "schema": schema}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-path", type=Path, default=None)
    parser.add_argument("--table-path", type=Path, default=DEFAULT_TABLE_PATH)
    parser.add_argument("--model-path", type=Path, default=DEFAULT_MODEL_PATH)
    parser.add_argument("--features-path", type=Path, default=DEFAULT_FEATURES_PATH)
    parser.add_argument("--feature-set", choices=["v2", "lean"], default="v2",
                        help="Inputs of the saved model; the table always lists every variant.")
    args = parser.parse_args()
    outcome = run_model_v2(
        args.raw_path, args.table_path, args.model_path, args.features_path, args.feature_set
    )
    columns = ["model", "role", "average_precision", "average_precision_ties_shuffled",
               "roc_auc", "precision", "recall", "alert_rate"]
    print(outcome["cv_table"].to_string(index=False))
    print(outcome["results"][columns].to_string(index=False))


if __name__ == "__main__":
    # Import under the package name so the saved pipeline refers to
    # ``src.model_v2`` rather than ``__main__`` and loads from other programs.
    from src.model_v2 import main as _package_main

    _package_main()
