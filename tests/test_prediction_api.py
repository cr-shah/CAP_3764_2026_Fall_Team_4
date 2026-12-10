"""Service tests with a synthetic fitted pipeline; no customer data or real export needed."""

import json
import shutil
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from app import streamlit_app as ui
from src import export_deployment_model as export
from src import prediction_api as api
from src.tree_evaluation import fit_tree

ROOT = Path(__file__).resolve().parents[1]
# Synthetic late rates per trained profile; Same Day sits exactly on the 0.50 threshold.
RATES = {("Same Day", 0): 0.50, ("First Class", 1): 0.95, ("Second Class", 2): 0.77, ("Standard Class", 4): 0.38}
FIRST = {"shipping_mode": "First Class", "days_for_shipment_scheduled": 1}
STANDARD = {"shipping_mode": "Standard Class", "days_for_shipment_scheduled": 4}
SAME_DAY = {"shipping_mode": "Same Day", "days_for_shipment_scheduled": 0}


def synthetic_training(rows_per_profile=400):
    rows = []
    for (mode, days), rate in RATES.items():
        late = round(rows_per_profile * rate)
        rows += [
            {"shipping_mode": mode, "days_for_shipment_scheduled": days, "late_delivery_risk": int(i < late)}
            for i in range(rows_per_profile)
        ]
    return pd.DataFrame(rows)


def write_manifest(directory, **changes):
    config = json.loads(export.DEFAULT_CONFIG_PATH.read_text(encoding="utf-8"))
    manifest = export.build_manifest(config, export.sha256_file(directory / export.ARTIFACT_NAME))
    manifest.update(changes)
    (directory / export.MANIFEST_NAME).write_text(json.dumps(manifest), encoding="utf-8")


@pytest.fixture(scope="module")
def artifact_dir(tmp_path_factory):
    directory = tmp_path_factory.mktemp("submission3")
    joblib.dump(fit_tree(synthetic_training()), directory / export.ARTIFACT_NAME)
    write_manifest(directory)
    return directory


def service(directory, **client_options):
    return TestClient(api.create_app(lambda: export.load_deployment_artifact(directory)), **client_options)


@pytest.fixture
def client(artifact_dir):
    with service(artifact_dir) as test_client:
        yield test_client


def test_health_reports_ready_model_and_threshold(client):
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {
        "status": "ready",
        "model_version": "frozen-tree-v1",
        "threshold": 0.5,
        "features": ["days_for_shipment_scheduled", "shipping_mode"],
    }


@pytest.mark.parametrize(("profile", "rate"), list(RATES.items()))
def test_each_profile_returns_class_one_probability_and_inclusive_alert(client, profile, rate):
    mode, days = profile
    response = client.post("/predict", json={"shipping_mode": mode, "days_for_shipment_scheduled": days})
    assert response.status_code == 200
    body = response.json()
    assert body["late_probability"] == pytest.approx(rate, abs=1e-12)
    assert body["late_alert"] is (rate >= 0.5)  # Same Day = 0.50 exactly must alert
    assert (body["model_version"], body["threshold"]) == ("frozen-tree-v1", 0.5)
    assert ui._prediction_fields(body) == body  # the Streamlit client accepts it unchanged


def test_batch_keeps_order_and_duplicates_and_matches_individual_route(client):
    items = [FIRST, STANDARD, SAME_DAY, {"shipping_mode": "Second Class", "days_for_shipment_scheduled": 2}, FIRST]
    response = client.post("/predict/batch", json={"items": items})
    assert response.status_code == 200
    predictions = response.json()["predictions"]
    assert predictions == [client.post("/predict", json=item).json() for item in items]
    assert predictions[0] == predictions[-1]


def test_sample_csv_from_the_ui_round_trips(client):
    items = ui.parse_batch_csv((ROOT / "examples" / "submission3_shipping_profiles.csv").read_bytes())
    predictions = client.post("/predict/batch", json={"items": items}).json()["predictions"]
    assert len(predictions) == len(items) == 5
    assert [p["late_alert"] for p in predictions] == [True, False, True, True, True]


def test_batch_accepts_the_500_row_limit(client):
    response = client.post("/predict/batch", json={"items": [STANDARD] * 500})
    assert response.status_code == 200
    assert len(response.json()["predictions"]) == 500


INVALID_SINGLE = {
    "missing field": {"shipping_mode": "First Class"},
    "extra field": {**FIRST, "order_customer_id": 12345},
    "outcome field": {**FIRST, "late_delivery_risk": 1},
    "unknown mode": {"shipping_mode": "Overnight Rocket", "days_for_shipment_scheduled": 1},
    "mismatched days": {"shipping_mode": "First Class", "days_for_shipment_scheduled": 4},
    "string days": {"shipping_mode": "First Class", "days_for_shipment_scheduled": "1"},
    "float days": {"shipping_mode": "First Class", "days_for_shipment_scheduled": 1.0},
    "boolean days": {"shipping_mode": "First Class", "days_for_shipment_scheduled": True},
    "null days": {"shipping_mode": "First Class", "days_for_shipment_scheduled": None},
}


@pytest.mark.parametrize("case", list(INVALID_SINGLE))
def test_invalid_single_input_is_422_without_raw_values(client, case):
    response = client.post("/predict", json=INVALID_SINGLE[case])
    assert response.status_code == 422
    detail = response.json()["detail"]
    assert detail and all(set(error) == {"loc", "msg", "type"} for error in detail)
    assert "Overnight Rocket" not in response.text and "12345" not in response.text


@pytest.mark.parametrize(
    "payload",
    [
        {"items": []},
        {"items": [STANDARD] * 501},
        {"items": [FIRST, {"shipping_mode": "Same Day", "days_for_shipment_scheduled": 3}, FIRST]},
        {"items": [FIRST], "model_path": "/tmp/other.joblib"},
        {"orders": [FIRST]},
        [FIRST],
    ],
    ids=["zero rows", "501 rows", "one bad row", "model path field", "wrong key", "bare list"],
)
def test_invalid_batch_is_rejected_whole(client, payload):
    response = client.post("/predict/batch", json=payload)
    assert response.status_code == 422
    assert "predictions" not in response.json()


def test_bad_row_error_names_its_position(client):
    response = client.post("/predict/batch", json={"items": [FIRST, FIRST, {**FIRST, "days_for_shipment_scheduled": 2}]})
    locations = [error["loc"] for error in response.json()["detail"]]
    assert ["body", "items", 2] in locations


def test_openapi_documents_both_prediction_routes(client):
    schema = client.get("/openapi.json").json()
    assert {"/health", "/predict", "/predict/batch"} <= set(schema["paths"])
    components = schema["components"]["schemas"]
    assert {"OrderFeatures", "Prediction", "BatchRequest", "BatchResponse"} <= set(components)
    assert components["OrderFeatures"]["properties"]["shipping_mode"]["enum"] == list(api.SCHEDULED_DAYS)


def copy_of(artifact_dir, tmp_path):
    target = tmp_path / "submission3"
    shutil.copytree(artifact_dir, target)
    return target


def test_missing_artifact_stops_startup(tmp_path):
    with pytest.raises(FileNotFoundError, match="export_deployment_model"):
        with service(tmp_path / "absent"):
            pass


def test_corrupt_artifact_stops_startup(artifact_dir, tmp_path):
    directory = copy_of(artifact_dir, tmp_path)
    with (directory / export.ARTIFACT_NAME).open("ab") as handle:
        handle.write(b"tampered")
    with pytest.raises(ValueError, match="SHA-256"):
        with service(directory):
            pass


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"scikit_learn_version": "0.0.1"}, "scikit-learn"),
        ({"model_version": "frozen-tree-v2"}, "model_version"),
        ({"threshold": 0.4}, "threshold"),
        ({"schema_version": 2}, "schema_version"),
        ({"features": ["shipping_mode", "days_for_shipment_scheduled"]}, "features"),
    ],
)
def test_incompatible_manifest_stops_startup(artifact_dir, tmp_path, change, message):
    directory = copy_of(artifact_dir, tmp_path)
    write_manifest(directory, **change)
    with pytest.raises(ValueError, match=message):
        with service(directory):
            pass


def test_default_loader_reads_only_the_trusted_directory(monkeypatch):
    calls = []
    monkeypatch.setattr(api, "load_deployment_artifact", lambda directory: calls.append(directory) or ("m", {}))
    assert api.load_trusted_artifact() == ("m", {})
    assert calls == [export.DEFAULT_OUTPUT_DIR]


class NonFiniteModel:
    classes_ = np.array([0, 1])

    def predict_proba(self, frame):
        return np.tile([np.nan, np.nan], (len(frame), 1))


def test_non_finite_probability_is_a_server_error_without_internals():
    manifest = {"model_version": "frozen-tree-v1", "threshold": 0.5,
                "features": ["days_for_shipment_scheduled", "shipping_mode"]}
    app = api.create_app(lambda: (NonFiniteModel(), manifest))
    with TestClient(app, raise_server_exceptions=False) as client:
        response = client.post("/predict", json=FIRST)
    assert response.status_code == 500
    assert "Traceback" not in response.text and "probability" not in response.text


REAL_ARTIFACT = export.DEFAULT_OUTPUT_DIR / export.MANIFEST_NAME


@pytest.mark.skipif(not REAL_ARTIFACT.is_file(), reason="run python -m src.export_deployment_model first")
def test_real_artifact_matches_reference_predictions():
    reference = json.loads((ROOT / "reports" / "submission3_reference_predictions.json").read_text(encoding="utf-8"))
    with TestClient(api.app) as client:
        for expected in reference["predictions"]:
            features = {key: expected[key] for key in ("shipping_mode", "days_for_shipment_scheduled")}
            body = client.post("/predict", json=features).json()
            assert body["late_probability"] == pytest.approx(expected["late_probability"], abs=1e-9)
            assert body["late_alert"] is expected["late_alert"]
