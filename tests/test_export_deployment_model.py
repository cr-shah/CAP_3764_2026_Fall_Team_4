"""Deployment export: manifest contract, serialization parity, and rejection paths."""

from __future__ import annotations

import copy
import errno
import hashlib
import json
import os
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
import sklearn

from src import export_deployment_model as export
from src import final_evaluation as final
from src.baseline_evaluation import (
    EXPECTED_RAW_SHA256, MODEL_FEATURES, ORDER_ID, ORDER_TIMESTAMP, TARGET_COLUMN,
    audit_partitions, chronological_partitions, split_manifest,
)
from src.data_loader import REPOSITORY_ROOT
from src.tree_evaluation import fit_tree


def synthetic_items() -> pd.DataFrame:
    """Forty made-up orders of twenty items that cycle through the four permitted profiles."""
    orders = np.repeat(np.arange(40), 20)
    profile, block = orders % 4, orders // 4
    late = np.select(
        [profile == 0, profile == 1, profile == 2],
        [block % 3 == 0, True, block % 4 != 0],
        default=block % 6 == 0,
    )
    return pd.DataFrame({
        ORDER_ID: orders,
        ORDER_TIMESTAMP: pd.Timestamp("2020-01-01") + pd.to_timedelta(orders, unit="D"),
        TARGET_COLUMN: late.astype(int),
        "days_for_shipment_scheduled": np.array([days for _, days in export.PERMITTED_PROFILES])[profile],
        "shipping_mode": np.array([mode for mode, _ in export.PERMITTED_PROFILES])[profile],
        "delivery_status": "forbidden",
    })


@pytest.fixture
def frozen_case(tmp_path, monkeypatch):
    """A frozen configuration, archive, and data source built from synthetic orders."""
    items = synthetic_items()
    parts = chronological_partitions(items)
    text = split_manifest(parts).to_csv(index=False, date_format="%Y-%m-%d %H:%M:%S", lineterminator="\n")
    split = {"manifest_sha256": hashlib.sha256(text.encode()).hexdigest(), **audit_partitions(parts)}
    model = fit_tree(parts["train"])
    rows, _ = final.score_partition(model, parts["validation"], "validation", 0.5)
    reference_rows = [
        {"model": name, "average_precision": row["average_precision"], "precision": row["precision"],
         "recall": row["recall"],
         "confusion_counts": {"tp": row["true_alerts"], "fp": row["false_alerts"],
                              "fn": row["missed_late_items"], "tn": row["correct_non_alerts"]}}
        for name, row in zip(["shallow_decision_tree", "always_predict_late"], rows)
    ]
    baseline = {"source": {"sha256": EXPECTED_RAW_SHA256},
                "prospective_model_features": list(MODEL_FEATURES), "split": split}
    tree_reference = {"split": split, "validation_comparison": reference_rows}
    baseline_path, tree_path = tmp_path / "baseline.json", tmp_path / "tree.json"
    baseline_path.write_text(json.dumps(baseline), encoding="utf-8")
    tree_path.write_text(json.dumps(tree_reference), encoding="utf-8")
    config = copy.deepcopy(json.loads(final.DEFAULT_CONFIG_PATH.read_text(encoding="utf-8")))
    config.update({
        "split": split, "baseline_report_path": str(baseline_path), "tree_report_path": str(tree_path),
        "reference_report_sha256": {str(p): final.text_sha256(p) for p in [baseline_path, tree_path]},
    })
    config_path = tmp_path / "frozen.json"
    config_path.write_text(json.dumps(config), encoding="utf-8")
    tracked = {
        "training_fitted_model_fingerprint": joblib.hash(model),
        "profile_diagnostics": [
            {"shipping_mode": row["shipping_mode"],
             "days_for_shipment_scheduled": row["days_for_shipment_scheduled"],
             "late_probability": row["late_probability"], "partition": "validation"}
            for row in export.profile_predictions(model, config["features"], 0.5)
        ],
    }
    tracked_path = tmp_path / "final.json"
    tracked_path.write_text(json.dumps(tracked), encoding="utf-8")
    # Reverse held-out outcomes: an exporter that touched them could not match the archive.
    held_out = items[ORDER_ID].isin(parts["test"][ORDER_ID])
    items.loc[held_out, TARGET_COLUMN] = 1 - items.loc[held_out, TARGET_COLUMN]
    monkeypatch.setattr(export, "raw_file_metadata", lambda path: {"sha256": EXPECTED_RAW_SHA256})
    monkeypatch.setattr(export, "load_raw_data", lambda path: items)
    monkeypatch.setattr(export, "clean_supply_chain_data", lambda data: (data, {}))
    return {
        "parts": parts, "config": config, "config_path": config_path, "tracked_path": tracked_path,
        "tracked": tracked, "output": tmp_path / "models" / "submission3",
        "reference": tmp_path / "reference.json",
    }


def run_export(case, **overrides):
    arguments = {
        "output_dir": case["output"], "configuration_path": case["config_path"],
        "tracked_final_path": case["tracked_path"], "reference_report_path": case["reference"],
    }
    return export.export_deployment_model(**{**arguments, **overrides})


def test_export_writes_contract_manifest_and_matching_artifact(frozen_case):
    summary = run_export(frozen_case)
    manifest = json.loads((frozen_case["output"] / "manifest.json").read_text(encoding="utf-8"))
    artifact = frozen_case["output"] / "late_delivery.joblib"

    assert list(manifest) == list(export.MANIFEST_KEYS)
    assert manifest["schema_version"] == 1 and type(manifest["schema_version"]) is int
    assert manifest["model_version"] == "frozen-tree-v1"
    assert manifest["threshold"] == 0.5
    assert manifest["features"] == ["days_for_shipment_scheduled", "shipping_mode"]
    assert manifest["features"] == frozen_case["config"]["features"]
    assert manifest["artifact_sha256"] == hashlib.sha256(artifact.read_bytes()).hexdigest()
    assert manifest["scikit_learn_version"] == sklearn.__version__
    assert summary["manifest"] == manifest
    assert summary["fit_partition"] == "train" and summary["final_test_scored"] is False
    assert summary["fingerprint_matches_archive"] is True
    assert not list(frozen_case["output"].glob("*.tmp"))


def test_loaded_artifact_matches_reference_on_all_four_profiles(frozen_case):
    summary = run_export(frozen_case)
    model, manifest = export.load_deployment_artifact(frozen_case["output"], frozen_case["config_path"])
    reloaded = export.profile_predictions(model, manifest["features"], manifest["threshold"])
    reference = json.loads(frozen_case["reference"].read_text(encoding="utf-8"))
    local = json.loads((frozen_case["output"] / "reference_predictions.json").read_text(encoding="utf-8"))

    assert reloaded == summary["reference_predictions"] == reference["predictions"] == local["predictions"]
    assert [(row["shipping_mode"], row["days_for_shipment_scheduled"]) for row in reloaded] == list(
        export.PERMITTED_PROFILES
    )
    archived = {(row["shipping_mode"], row["days_for_shipment_scheduled"]): row["late_probability"]
                for row in frozen_case["tracked"]["profile_diagnostics"]}
    for row in reloaded:
        key = (row["shipping_mode"], row["days_for_shipment_scheduled"])
        assert abs(row["late_probability"] - archived[key]) <= export.PROBABILITY_TOLERANCE
        assert row["late_alert"] == (row["late_probability"] >= 0.5)
    assert reference["probability_tolerance"] == export.PROBABILITY_TOLERANCE


def test_input_column_order_does_not_change_predictions(frozen_case):
    run_export(frozen_case)
    model, manifest = export.load_deployment_artifact(frozen_case["output"], frozen_case["config_path"])
    ordered = export.profile_frame(manifest["features"])
    reversed_columns = ordered.loc[:, list(reversed(manifest["features"]))]

    assert np.array_equal(model.predict_proba(ordered), model.predict_proba(reversed_columns))
    assert list(model.classes_) == [0, 1]


def test_export_fits_training_only_and_never_scores_final_test(frozen_case, monkeypatch):
    parts = frozen_case["parts"]
    test_index = set(parts["test"].index)
    scored, fitted = [], []
    original_fit, original_score, original_probabilities = (
        export.fit_tree, export.score_partition, export.late_probabilities
    )

    def checked_fit(training):
        fitted.append(set(training[ORDER_ID]))
        return original_fit(training)

    def checked_score(model, data, name, threshold):
        assert not test_index & set(data.index)
        scored.append(name)
        return original_score(model, data, name, threshold)

    def checked_probabilities(model, features):
        # The four-profile frame is synthetic; real rows keep their item index.
        assert len(features) == len(export.PERMITTED_PROFILES) or not test_index & set(features.index)
        return original_probabilities(model, features)

    monkeypatch.setattr(export, "fit_tree", checked_fit)
    monkeypatch.setattr(export, "score_partition", checked_score)
    monkeypatch.setattr(export, "late_probabilities", checked_probabilities)
    run_export(frozen_case)

    assert fitted == [set(parts["train"][ORDER_ID])]
    assert scored == ["validation"]


@pytest.mark.parametrize("change", ["threshold", "features", "parameters", "training"])
def test_export_rejects_changed_frozen_configuration(frozen_case, change):
    config = copy.deepcopy(frozen_case["config"])
    if change == "threshold":
        config["alert_threshold"] = 0.6
    elif change == "features":
        config["features"] = list(reversed(config["features"]))
    elif change == "parameters":
        config["estimator_parameters"]["max_depth"] = 4
    else:
        config["refit_with_validation"] = True
    frozen_case["config_path"].write_text(json.dumps(config), encoding="utf-8")

    with pytest.raises(ValueError, match="Configuration differs|tree parameters differ"):
        run_export(frozen_case)
    assert not frozen_case["output"].exists()


def test_export_rejects_mismatched_profile_reference_without_writing(frozen_case):
    tracked = copy.deepcopy(frozen_case["tracked"])
    tracked["profile_diagnostics"][0]["late_probability"] += 1e-6
    frozen_case["tracked_path"].write_text(json.dumps(tracked), encoding="utf-8")

    with pytest.raises(ValueError, match="Profile probability differs"):
        run_export(frozen_case)
    assert not frozen_case["output"].exists()
    assert not frozen_case["reference"].exists()


def test_export_rejects_validation_mismatch_without_writing(frozen_case, monkeypatch):
    original_score = export.score_partition

    def mismatched_score(model, data, name, threshold):
        rows, profiles = original_score(model, data, name, threshold)
        rows[0]["recall"] = 0.25
        return rows, profiles

    monkeypatch.setattr(export, "score_partition", mismatched_score)
    with pytest.raises(ValueError, match="Validation recall"):
        run_export(frozen_case)
    assert not frozen_case["output"].exists()


def test_export_rejects_a_different_data_source(frozen_case, monkeypatch):
    monkeypatch.setattr(export, "raw_file_metadata", lambda path: {"sha256": "0" * 64})
    with pytest.raises(ValueError, match="Source checksum"):
        run_export(frozen_case)
    assert not frozen_case["output"].exists()


def test_failed_reexport_keeps_the_previous_verified_artifact(frozen_case, monkeypatch):
    run_export(frozen_case)
    before = (frozen_case["output"] / "late_delivery.joblib").read_bytes()
    monkeypatch.setattr(export.joblib, "load", lambda path: fit_tree(frozen_case["parts"]["validation"]))

    with pytest.raises(ValueError, match="changed after serialization"):
        run_export(frozen_case)
    assert (frozen_case["output"] / "late_delivery.joblib").read_bytes() == before
    assert not list(frozen_case["output"].glob("*.tmp"))


def disk_full(*_):
    raise OSError(errno.ENOSPC, "No space left on device")


def fail_manifest_write(monkeypatch):
    """Any write of a manifest file leaves a truncated file behind, then reports a full disk."""
    original = Path.write_text

    def write_text(self, data, *args, **kwargs):
        if self.name.startswith(export.MANIFEST_NAME):
            original(self, data[: len(data) // 2], *args, **kwargs)
            disk_full()
        return original(self, data, *args, **kwargs)

    monkeypatch.setattr(Path, "write_text", write_text)


def fail_first_replace_onto(monkeypatch, name):
    """The first rename onto the named live file reports a full disk; later renames work."""
    original, failed = os.replace, []

    def replace(source, target, *args, **kwargs):
        if Path(target).name == name and not failed:
            failed.append(target)
            disk_full()
        return original(source, target, *args, **kwargs)

    monkeypatch.setattr(export.os, "replace", replace)


def fail_published_check(monkeypatch):
    """The check that runs after both files are published reports a mismatch once."""
    original, failed = export.load_deployment_artifact, []

    def load(*args, **kwargs):
        if not failed:
            failed.append(args)
            raise ValueError("Artifact SHA-256 differs from the manifest.")
        return original(*args, **kwargs)

    monkeypatch.setattr(export, "load_deployment_artifact", load)


PUBLICATION_FAILURES = {
    "manifest_write": (fail_manifest_write, OSError),
    "manifest_replace": (lambda patch: fail_first_replace_onto(patch, export.MANIFEST_NAME), OSError),
    "model_replace": (lambda patch: fail_first_replace_onto(patch, export.ARTIFACT_NAME), OSError),
    "published_check": (fail_published_check, ValueError),
}


def use_different_artifact_bytes(monkeypatch):
    """Make the next export serialize the same tree to different bytes, as a new library build could."""
    original = joblib.dump
    monkeypatch.setattr(export.joblib, "dump", lambda model, path: original(model, path, compress=3))


@pytest.mark.parametrize("failure", list(PUBLICATION_FAILURES))
def test_failed_publication_keeps_the_previous_matching_pair(frozen_case, monkeypatch, failure):
    output = frozen_case["output"]
    original = run_export(frozen_case)["reference_predictions"]
    before = {path.name: path.read_bytes() for path in output.iterdir()}
    inject, error = PUBLICATION_FAILURES[failure]

    with monkeypatch.context() as patch:
        use_different_artifact_bytes(patch)
        inject(patch)
        with pytest.raises(error):
            run_export(frozen_case)

    assert {path.name: path.read_bytes() for path in output.iterdir()} == before
    model, manifest = export.load_deployment_artifact(output, frozen_case["config_path"])
    assert export.profile_predictions(model, manifest["features"], manifest["threshold"]) == original
    assert manifest["threshold"] == 0.5
    assert manifest["artifact_sha256"] == hashlib.sha256(before[export.ARTIFACT_NAME]).hexdigest()


@pytest.mark.parametrize("failure", list(PUBLICATION_FAILURES))
def test_failed_first_publication_leaves_no_partial_export(frozen_case, monkeypatch, failure):
    inject, error = PUBLICATION_FAILURES[failure]
    with monkeypatch.context() as patch:
        inject(patch)
        with pytest.raises(error):
            run_export(frozen_case)

    assert not list(frozen_case["output"].iterdir())
    with pytest.raises(FileNotFoundError, match="export_deployment_model"):
        export.load_deployment_artifact(frozen_case["output"], frozen_case["config_path"])


def test_failed_restore_keeps_the_backup_copies(frozen_case, monkeypatch):
    output = frozen_case["output"]
    original = run_export(frozen_case)["reference_predictions"]
    before = {path.name: path.read_bytes() for path in output.iterdir()}
    replace = os.replace

    def never_onto_manifest(source, target, *args, **kwargs):
        if Path(target).name == export.MANIFEST_NAME:
            disk_full()
        return replace(source, target, *args, **kwargs)

    with monkeypatch.context() as patch:
        use_different_artifact_bytes(patch)
        patch.setattr(export.os, "replace", never_onto_manifest)
        with pytest.raises(RuntimeError, match="could not be restored"):
            run_export(frozen_case)

    assert (output / "manifest.json.bak").read_bytes() == before["manifest.json"]
    assert not list(output.glob("*.tmp"))
    model, manifest = export.load_deployment_artifact(output, frozen_case["config_path"])
    assert export.profile_predictions(model, manifest["features"], manifest["threshold"]) == original


def test_reexport_after_failed_publication_replaces_the_pair(frozen_case, monkeypatch):
    output = frozen_case["output"]
    original = run_export(frozen_case)
    with monkeypatch.context() as patch:
        fail_first_replace_onto(patch, export.MANIFEST_NAME)
        with pytest.raises(OSError):
            run_export(frozen_case)
    with monkeypatch.context() as patch:
        use_different_artifact_bytes(patch)
        replaced = run_export(frozen_case)

    model, manifest = export.load_deployment_artifact(output, frozen_case["config_path"])
    assert manifest == replaced["manifest"]
    assert manifest["artifact_sha256"] != original["manifest"]["artifact_sha256"]
    assert export.profile_predictions(model, manifest["features"], 0.5) == original["reference_predictions"]
    assert sorted(path.name for path in output.iterdir()) == [
        "late_delivery.joblib", "manifest.json", "reference_predictions.json"
    ]


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("schema_version", 2, "schema_version"),
        ("schema_version", "1", "schema_version"),
        ("schema_version", True, "schema_version"),
        ("model_version", "model-v2", "model_version"),
        ("threshold", 0.6, "threshold"),
        ("features", ["shipping_mode", "days_for_shipment_scheduled"], "features"),
        ("artifact_sha256", "not-a-digest", "artifact_sha256"),
        ("artifact_sha256", "0" * 64, "SHA-256 differs"),
        ("scikit_learn_version", "0.0.0", "scikit-learn"),
    ],
)
def test_loader_rejects_invalid_or_mismatched_manifest(frozen_case, field, value, message):
    run_export(frozen_case)
    manifest_path = frozen_case["output"] / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest[field] = value
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    with pytest.raises(ValueError, match=message):
        export.load_deployment_artifact(frozen_case["output"], frozen_case["config_path"])


@pytest.mark.parametrize("change", ["extra", "missing"])
def test_loader_rejects_manifest_with_wrong_keys(frozen_case, change):
    run_export(frozen_case)
    manifest_path = frozen_case["output"] / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if change == "extra":
        manifest["notes"] = "unexpected"
    else:
        del manifest["scikit_learn_version"]
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    with pytest.raises(ValueError, match="exactly these keys"):
        export.load_deployment_artifact(frozen_case["output"], frozen_case["config_path"])


def test_loader_rejects_a_modified_artifact_before_unpickling(frozen_case, monkeypatch):
    run_export(frozen_case)
    artifact = frozen_case["output"] / "late_delivery.joblib"
    artifact.write_bytes(artifact.read_bytes() + b"tampered")
    monkeypatch.setattr(export.joblib, "load", lambda path: pytest.fail("artifact was unpickled"))

    with pytest.raises(ValueError, match="SHA-256 differs"):
        export.load_deployment_artifact(frozen_case["output"], frozen_case["config_path"])


def test_loader_rejects_a_model_that_differs_from_the_frozen_configuration(frozen_case):
    run_export(frozen_case)
    config = copy.deepcopy(frozen_case["config"])
    config["estimator_parameters"]["max_depth"] = 4
    changed = frozen_case["config_path"].with_name("changed.json")
    changed.write_text(json.dumps(config), encoding="utf-8")

    with pytest.raises(ValueError, match="Tree parameters differ"):
        export.load_deployment_artifact(frozen_case["output"], changed)


def test_loader_reports_a_missing_export(tmp_path):
    with pytest.raises(FileNotFoundError, match="export_deployment_model"):
        export.load_deployment_artifact(tmp_path / "absent")


def test_tracked_reference_predictions_match_the_archived_frozen_scores():
    reference = json.loads(export.DEFAULT_REFERENCE_REPORT_PATH.read_text(encoding="utf-8"))
    config = json.loads(final.DEFAULT_CONFIG_PATH.read_text(encoding="utf-8"))
    archived = export.archived_profile_probabilities(
        json.loads((REPOSITORY_ROOT / "reports" / "final_evaluation.json").read_text(encoding="utf-8"))
    )

    assert reference["model_version"] == export.MODEL_VERSION
    assert reference["threshold"] == config["alert_threshold"] == 0.5
    assert reference["features"] == config["features"]
    export.verify_profile_predictions(reference["predictions"], archived, reference["threshold"])
    assert [(row["shipping_mode"], row["days_for_shipment_scheduled"]) for row in reference["predictions"]] == list(
        export.PERMITTED_PROFILES
    )
    assert [row["late_alert"] for row in reference["predictions"]] == [False, True, True, False]
