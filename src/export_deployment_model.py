"""Export the frozen Submission 2 tree as a trusted local deployment artifact.

Run ``python -m src.export_deployment_model`` from the repository root. The
tree is refitted on the training partition only, checked against the archived
validation results and profile scores, and written to ``models/submission3/``
with an adjacent ``manifest.json``. The final-test partition is dropped before
fitting and is never scored here.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import sklearn

from .automl_evaluation import late_probabilities
from .baseline_evaluation import EXPECTED_RAW_SHA256, chronological_partitions
from .data_loader import REPOSITORY_ROOT, load_raw_data, raw_file_metadata
from .final_evaluation import (
    DEFAULT_CONFIG_PATH,
    DEFAULT_REPORT_PATH as TRACKED_FINAL_REPORT_PATH,
    load_frozen_configuration,
    score_partition,
    verify_validation_results,
)
from .preprocessing import clean_supply_chain_data
from .project_preflight import sha256_file
from .tree_evaluation import fit_tree, verify_reference_contract


DEFAULT_OUTPUT_DIR = REPOSITORY_ROOT / "models" / "submission3"
DEFAULT_REFERENCE_REPORT_PATH = REPOSITORY_ROOT / "reports" / "submission3_reference_predictions.json"
ARTIFACT_NAME = "late_delivery.joblib"
MANIFEST_NAME = "manifest.json"
REFERENCE_NAME = "reference_predictions.json"

SCHEMA_VERSION = 1
MODEL_VERSION = "frozen-tree-v1"
MANIFEST_KEYS = (
    "schema_version", "model_version", "threshold", "features",
    "artifact_sha256", "scikit_learn_version",
)
# The only shipping profiles the deployed service accepts: (shipping_mode, scheduled days).
PERMITTED_PROFILES = (("Same Day", 0), ("First Class", 1), ("Second Class", 2), ("Standard Class", 4))
PROBABILITY_TOLERANCE = 1e-9


def profile_frame(features: list[str]) -> pd.DataFrame:
    """Return the four permitted profiles with columns in the frozen feature order."""
    frame = pd.DataFrame(PERMITTED_PROFILES, columns=["shipping_mode", "days_for_shipment_scheduled"])
    return frame.loc[:, list(features)]


def profile_predictions(model: Any, features: list[str], threshold: float) -> list[dict[str, Any]]:
    """Score the four permitted profiles; an alert fires at or above the threshold."""
    probabilities = late_probabilities(model, profile_frame(features))
    return [
        {
            "shipping_mode": mode,
            "days_for_shipment_scheduled": days,
            "late_probability": float(probability),
            "late_alert": bool(probability >= threshold),
        }
        for (mode, days), probability in zip(PERMITTED_PROFILES, probabilities)
    ]


def archived_profile_probabilities(tracked_final_report: dict[str, Any]) -> dict[tuple[str, int], float]:
    """Read the frozen tree's profile scores from the archived final report.

    Only validation-partition diagnostics are read. They are model scores per
    shipping profile, so no final-test outcome is used.
    """
    expected = {
        (row["shipping_mode"], int(row["days_for_shipment_scheduled"])): float(row["late_probability"])
        for row in tracked_final_report.get("profile_diagnostics", [])
        if row.get("partition") == "validation"
    }
    if set(expected) != set(PERMITTED_PROFILES):
        raise ValueError("Archived profile scores do not cover exactly the four permitted profiles.")
    return expected


def verify_profile_predictions(
    predictions: list[dict[str, Any]], expected: dict[tuple[str, int], float], threshold: float
) -> None:
    """Require every profile probability to match the archive within tolerance."""
    for row in predictions:
        key = (row["shipping_mode"], row["days_for_shipment_scheduled"])
        if not np.isclose(row["late_probability"], expected[key], rtol=0, atol=PROBABILITY_TOLERANCE):
            raise ValueError(f"Profile probability differs from the archived reference: {key}")
        if row["late_alert"] != (expected[key] >= threshold):
            raise ValueError(f"Profile alert differs from the archived reference: {key}")


def build_manifest(config: dict[str, Any], artifact_sha256: str) -> dict[str, Any]:
    return {
        "schema_version": SCHEMA_VERSION,
        "model_version": MODEL_VERSION,
        "threshold": config["alert_threshold"],
        "features": list(config["features"]),
        "artifact_sha256": artifact_sha256,
        "scikit_learn_version": sklearn.__version__,
    }


def validate_manifest(manifest: Any, config: dict[str, Any]) -> None:
    """Reject a manifest that differs from the shared contract or frozen configuration."""
    if not isinstance(manifest, dict) or set(manifest) != set(MANIFEST_KEYS):
        raise ValueError(f"Manifest must contain exactly these keys: {list(MANIFEST_KEYS)}")
    version = manifest["schema_version"]
    if type(version) is not int or version != SCHEMA_VERSION:
        raise ValueError("Manifest schema_version must be the integer 1.")
    if manifest["model_version"] != MODEL_VERSION:
        raise ValueError(f"Manifest model_version must be {MODEL_VERSION!r}.")
    threshold = manifest["threshold"]
    if isinstance(threshold, bool) or not isinstance(threshold, (int, float)) or threshold != 0.5:
        raise ValueError("Manifest threshold must be 0.50.")
    if threshold != config["alert_threshold"]:
        raise ValueError("Manifest threshold differs from the frozen configuration.")
    if manifest["features"] != list(config["features"]):
        raise ValueError("Manifest features differ from the frozen configuration order.")
    digest = manifest["artifact_sha256"]
    if not isinstance(digest, str) or len(digest) != 64 or set(digest) - set("0123456789abcdef"):
        raise ValueError("Manifest artifact_sha256 must be a lowercase SHA-256 hex digest.")
    if not isinstance(manifest["scikit_learn_version"], str):
        raise ValueError("Manifest scikit_learn_version must be a string.")


def verify_fitted_model(model: Any, config: dict[str, Any]) -> None:
    """Require the frozen estimator settings, input order, and class labels."""
    if model.named_steps["tree"].get_params() != config["estimator_parameters"]:
        raise ValueError("Tree parameters differ from the frozen configuration.")
    if list(model.named_steps["preprocessing"].feature_names_in_) != list(config["features"]):
        raise ValueError("Model input order differs from the frozen configuration.")
    if list(model.classes_) != [0, 1] or config["positive_class"] != 1:
        raise ValueError("Model classes must be [0, 1] with 1 meaning late.")


def load_deployment_artifact(
    directory: str | Path = DEFAULT_OUTPUT_DIR,
    configuration_path: str | Path = DEFAULT_CONFIG_PATH,
) -> tuple[Any, dict[str, Any]]:
    """Load the local artifact after checking its manifest, hash, and configuration.

    The hash is checked before unpickling. It detects a corrupted or mismatched
    file; it does not make an artifact from an untrusted source safe to load.
    """
    directory = Path(directory)
    config = json.loads(Path(configuration_path).read_text(encoding="utf-8"))
    manifest_path, artifact_path = directory / MANIFEST_NAME, directory / ARTIFACT_NAME
    if not manifest_path.is_file() or not artifact_path.is_file():
        raise FileNotFoundError(
            f"No exported model in {directory}; run python -m src.export_deployment_model."
        )
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    validate_manifest(manifest, config)
    if manifest["scikit_learn_version"] != sklearn.__version__:
        raise ValueError(
            "Artifact was exported with scikit-learn "
            f"{manifest['scikit_learn_version']}, but {sklearn.__version__} is installed."
        )
    if sha256_file(artifact_path) != manifest["artifact_sha256"]:
        raise ValueError("Artifact SHA-256 differs from the manifest.")
    model = joblib.load(artifact_path)
    verify_fitted_model(model, config)
    return model, manifest


def _write_json(path: Path, payload: Any) -> None:
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8", newline="\n")


def _sibling(path: Path, suffix: str) -> Path:
    return path.with_name(path.name + suffix)


def _publish_pair(staged: tuple[Path, ...], live: tuple[Path, ...], verify: Any) -> None:
    """Move the staged model and manifest into place, or put back what was there before.

    The live files are copied aside first. If a move or the check of the published
    pair fails, each live file is restored from its copy, or removed if it did not
    exist. The copies are kept only when that restore itself fails, so the previous
    export can still be recovered by hand.
    """
    backups = tuple(_sibling(path, ".bak") for path in live)
    existed = tuple(path.is_file() for path in live)
    keep_backups = False
    try:
        for path, backup, present in zip(live, backups, existed):
            if present:
                shutil.copy2(path, backup)
        try:
            for source, target in zip(staged, live):
                os.replace(source, target)
            verify()
        except BaseException:
            try:
                for path, backup, present in zip(live, backups, existed):
                    if present:
                        os.replace(backup, path)
                    else:
                        path.unlink(missing_ok=True)
            except OSError as restore_error:
                keep_backups = True
                raise RuntimeError(
                    "Publishing the export failed and the previous export could not be restored. "
                    f"Its files are kept next to the live ones with a .bak suffix in {live[0].parent}."
                ) from restore_error
            raise
    finally:
        if not keep_backups:
            for backup in backups:
                backup.unlink(missing_ok=True)


def export_deployment_model(
    raw_path: str | Path | None = None,
    output_dir: str | Path = DEFAULT_OUTPUT_DIR,
    configuration_path: str | Path = DEFAULT_CONFIG_PATH,
    tracked_final_path: str | Path = TRACKED_FINAL_REPORT_PATH,
    reference_report_path: str | Path | None = DEFAULT_REFERENCE_REPORT_PATH,
) -> dict[str, Any]:
    """Fit on training only, verify against the archive, then write artifact and manifest."""
    configuration_path = Path(configuration_path)
    config, _ = load_frozen_configuration(configuration_path)
    baseline = json.loads((REPOSITORY_ROOT / config["baseline_report_path"]).read_text(encoding="utf-8"))
    tree_reference = json.loads((REPOSITORY_ROOT / config["tree_report_path"]).read_text(encoding="utf-8"))
    tracked = json.loads(Path(tracked_final_path).read_text(encoding="utf-8"))
    expected_profiles = archived_profile_probabilities(tracked)

    source = raw_file_metadata(raw_path)
    if source["sha256"] != EXPECTED_RAW_SHA256 or source["sha256"] != config["source_sha256"]:
        raise ValueError("Source checksum differs from the frozen data source.")
    data, _ = clean_supply_chain_data(load_raw_data(raw_path))
    partitions = chronological_partitions(data)
    split = verify_reference_contract(partitions, str(source["sha256"]), baseline)
    if split != config["split"] or split != tree_reference["split"]:
        raise ValueError("Split differs from the frozen manifest.")
    # Drop final test before any fitting or scoring; only its structure was audited above.
    training, validation = partitions.pop("train"), partitions.pop("validation")
    del partitions, data

    threshold = config["alert_threshold"]
    features = list(config["features"])
    model = fit_tree(training)
    verify_fitted_model(model, config)
    validation_rows, _ = score_partition(model, validation, "validation", threshold)
    verify_validation_results(validation_rows, tree_reference)
    predictions = profile_predictions(model, features, threshold)
    verify_profile_predictions(predictions, expected_profiles, threshold)
    fingerprint = joblib.hash(model)

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    artifact_path, manifest_path = output_dir / ARTIFACT_NAME, output_dir / MANIFEST_NAME
    live = (artifact_path, manifest_path)
    staged_artifact, staged_manifest = staged = tuple(_sibling(path, ".tmp") for path in live)

    def verify_published() -> None:
        loaded, loaded_manifest = load_deployment_artifact(output_dir, configuration_path)
        if loaded_manifest != manifest or profile_predictions(loaded, features, threshold) != predictions:
            raise ValueError("Exported artifact does not reproduce the verified predictions.")

    try:
        # Stage and verify both files under temporary names; the live pair is untouched so far.
        joblib.dump(model, staged_artifact)
        reloaded = joblib.load(staged_artifact)
        validation_inputs = validation.loc[:, features].replace({pd.NA: np.nan})
        if not np.array_equal(
            late_probabilities(reloaded, validation_inputs), late_probabilities(model, validation_inputs)
        ) or profile_predictions(reloaded, features, threshold) != predictions:
            raise ValueError("Predictions changed after serialization.")
        manifest = build_manifest(config, sha256_file(staged_artifact))
        validate_manifest(manifest, config)
        _write_json(staged_manifest, manifest)
        if json.loads(staged_manifest.read_text(encoding="utf-8")) != manifest:
            raise ValueError("Staged manifest differs from the verified manifest.")
        _publish_pair(staged, live, verify_published)
    finally:
        for path in staged:
            path.unlink(missing_ok=True)

    reference = {
        "model_version": MODEL_VERSION,
        "threshold": threshold,
        "features": features,
        "positive_class": config["positive_class"],
        "probability_tolerance": PROBABILITY_TOLERANCE,
        "alert_rule": "late_alert is true when late_probability >= threshold",
        "profiles": "synthetic shipping profiles; no customer data",
        "predictions": predictions,
    }
    _write_json(output_dir / REFERENCE_NAME, reference)
    if reference_report_path is not None:
        Path(reference_report_path).parent.mkdir(parents=True, exist_ok=True)
        _write_json(Path(reference_report_path), reference)
    return {
        "artifact_path": str(artifact_path),
        "manifest_path": str(manifest_path),
        "manifest": manifest,
        "reference_predictions": predictions,
        "fit_partition": "train",
        "training_items": len(training),
        "validation_items_checked": len(validation),
        "validation_reference_reproduced": True,
        "profile_reference_reproduced": True,
        "fitted_model_fingerprint": fingerprint,
        "fingerprint_matches_archive": fingerprint == tracked.get("training_fitted_model_fingerprint"),
        "final_test_scored": False,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-path", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--reference-report-path", type=Path, default=DEFAULT_REFERENCE_REPORT_PATH)
    arguments = parser.parse_args()
    summary = export_deployment_model(
        arguments.raw_path, arguments.output_dir, reference_report_path=arguments.reference_report_path
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
