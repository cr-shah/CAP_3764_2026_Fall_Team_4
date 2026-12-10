import csv
import io
import json
from pathlib import Path
from urllib.error import HTTPError, URLError

import pytest

from app import streamlit_app as ui

FIRST_CLASS = {"shipping_mode": "First Class", "days_for_shipment_scheduled": 1}
STANDARD_CLASS = {"shipping_mode": "Standard Class", "days_for_shipment_scheduled": 4}
ALERT = {
    "late_probability": 0.5,
    "late_alert": True,
    "model_version": "frozen-tree-v1",
    "threshold": 0.5,
}
NO_ALERT = {**ALERT, "late_probability": 0.38, "late_alert": False}
CSV_HEADER = b"shipping_mode,days_for_shipment_scheduled\n"


def fake_response(monkeypatch, payload):
    requests = []

    def open_request(request, *, timeout):
        requests.append(
            (request.full_url, request.method, json.loads(request.data), timeout)
        )
        return io.BytesIO(json.dumps(payload).encode())

    monkeypatch.setattr(ui, "urlopen", open_request)
    return requests


def test_parse_csv_preserves_order_and_duplicates_with_reordered_headers():
    source = b"\xef\xbb\xbfdays_for_shipment_scheduled,shipping_mode\r\n1,First Class\r\n4,Standard Class\r\n1,First Class\r\n"
    assert ui.parse_batch_csv(source) == [FIRST_CLASS, STANDARD_CLASS, FIRST_CLASS]


def test_checked_in_sample_has_four_profiles_and_repeated_rows():
    sample = (
        Path(__file__).resolve().parents[1]
        / "examples"
        / "submission3_shipping_profiles.csv"
    )
    rows = ui.parse_batch_csv(sample.read_bytes())
    assert rows[0] == rows[-1] == FIRST_CLASS
    assert {row["shipping_mode"] for row in rows} == set(ui.SHIPPING_PROFILES)


@pytest.mark.parametrize(
    ("source", "message"),
    [
        (b"", "empty"),
        (CSV_HEADER, "at least one"),
        (b"shipping_mode\nFirst Class\n", "two columns"),
        (b"shipping_mode,shipping_mode\nFirst Class,First Class\n", "two columns"),
        (
            b"shipping_mode,days_for_shipment_scheduled,customer\nFirst Class,1,hidden\n",
            "two columns",
        ),
        (CSV_HEADER + b"First Class\n", "Row 2"),
        (CSV_HEADER + b"First Class,2\n", "expects 1"),
        (CSV_HEADER + b"First Class,1.0\n", "expects 1"),
        (CSV_HEADER + b"untrusted raw value,1\n", "unsupported shipping mode"),
        (CSV_HEADER + b'"First Class,1\n', "Malformed CSV"),
        (CSV_HEADER + b"First Class,\xff\n", "UTF-8"),
    ],
)
def test_bad_csv_is_rejected_without_echoing_data(source, message):
    with pytest.raises(ui.CsvInputError, match=message) as error:
        ui.parse_batch_csv(source)
    assert "untrusted raw value" not in str(error.value)


def test_batch_limits():
    row = b"First Class,1\n"
    assert len(ui.parse_batch_csv(CSV_HEADER + row * 500)) == 500
    with pytest.raises(ui.CsvInputError, match="500"):
        ui.parse_batch_csv(CSV_HEADER + row * 501)
    with pytest.raises(ui.CsvInputError, match="1 MiB"):
        ui.parse_batch_csv(b"x" * (1024 * 1024 + 1))


def test_predict_one_posts_exact_payload_with_timeout(monkeypatch):
    requests = fake_response(monkeypatch, ALERT)
    assert ui.predict_one("http://127.0.0.1:8000/", FIRST_CLASS) == ALERT
    assert requests == [("http://127.0.0.1:8000/predict", "POST", FIRST_CLASS, 5)]


def test_predict_batch_and_download_keep_the_api_response_order(monkeypatch):
    requests = fake_response(monkeypatch, {"predictions": [ALERT, NO_ALERT, ALERT]})
    inputs = [FIRST_CLASS, STANDARD_CLASS, FIRST_CLASS]
    rows = ui.predict_batch("http://127.0.0.1:8000", inputs)
    assert requests == [
        ("http://127.0.0.1:8000/predict/batch", "POST", {"items": inputs}, 5)
    ]
    assert rows == [
        {**FIRST_CLASS, **ALERT},
        {**STANDARD_CLASS, **NO_ALERT},
        {**FIRST_CLASS, **ALERT},
    ]
    download = csv.DictReader(io.StringIO(ui.results_csv(rows)))
    assert download.fieldnames == [
        "shipping_mode",
        "days_for_shipment_scheduled",
        "late_probability",
        "late_alert",
        "model_version",
        "threshold",
    ]
    downloaded_rows = list(download)
    assert [row["shipping_mode"] for row in downloaded_rows] == [
        "First Class",
        "Standard Class",
        "First Class",
    ]
    assert downloaded_rows[0] == downloaded_rows[-1]
    assert downloaded_rows[1]["late_probability"] == "0.38"


@pytest.mark.parametrize(
    "payload",
    [
        None,
        {**ALERT, "late_probability": True},
        {**ALERT, "late_probability": float("nan")},
        {**ALERT, "late_probability": 10**400},
        {**ALERT, "threshold": 1.01},
        {**ALERT, "late_alert": "true"},
        {**ALERT, "late_alert": False},
        {**ALERT, "model_version": "=untrusted"},
        {key: value for key, value in ALERT.items() if key != "threshold"},
    ],
)
def test_invalid_prediction_response_is_not_displayed(monkeypatch, payload):
    fake_response(monkeypatch, payload)
    with pytest.raises(ui.PredictionError, match="invalid prediction"):
        ui.predict_one("http://127.0.0.1:8000", FIRST_CLASS)


def test_partial_batch_payload_is_rejected(monkeypatch):
    fake_response(monkeypatch, {"predictions": [ALERT]})
    with pytest.raises(ui.PredictionError, match="batch response"):
        ui.predict_batch("http://127.0.0.1:8000", [FIRST_CLASS, STANDARD_CLASS])


@pytest.mark.parametrize(
    ("failure", "message"),
    [
        (URLError("untrusted raw value"), "Could not reach"),
        (URLError(TimeoutError()), "timed out"),
        (TimeoutError(), "timed out"),
        (HTTPError("http://localhost", 422, "", {}, None), "rejected"),
        (HTTPError("http://localhost", 503, "", {}, None), "HTTP 503"),
    ],
)
def test_api_errors_are_actionable_without_leaking_response_details(
    monkeypatch, failure, message
):
    def fail(*args, **kwargs):
        raise failure

    monkeypatch.setattr(ui, "urlopen", fail)
    with pytest.raises(ui.PredictionError, match=message) as error:
        ui.predict_one("http://127.0.0.1:8000", FIRST_CLASS)
    assert "untrusted raw value" not in str(error.value)


@pytest.mark.parametrize(
    "response", [b"<html>private detail</html>", b" " * (1024 * 1024 + 1)]
)
def test_invalid_or_oversized_api_body_is_rejected(monkeypatch, response):
    monkeypatch.setattr(ui, "urlopen", lambda *args, **kwargs: io.BytesIO(response))
    with pytest.raises(ui.PredictionError, match="invalid response") as error:
        ui.predict_one("http://127.0.0.1:8000", FIRST_CLASS)
    assert "private detail" not in str(error.value)
