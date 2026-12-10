"""Streamlit client for the late-delivery prediction API."""

import csv
import io
import json
import os
import re
from http.client import HTTPException
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

SHIPPING_PROFILES = {
    "First Class": 1,
    "Second Class": 2,
    "Same Day": 0,
    "Standard Class": 4,
}
INPUT_COLUMNS = ("shipping_mode", "days_for_shipment_scheduled")
PREDICTION_COLUMNS = ("late_probability", "late_alert", "model_version", "threshold")
MAX_BATCH_ROWS = 500
MAX_BODY_BYTES = 1024 * 1024
API_TIMEOUT_SECONDS = 5
DEFAULT_API_URL = "http://127.0.0.1:8000"
EXAMPLE_CSV = (
    Path(__file__).resolve().parents[1]
    / "examples"
    / "submission3_shipping_profiles.csv"
)


class CsvInputError(ValueError):
    """A batch upload did not match the prediction input contract."""


class PredictionError(RuntimeError):
    """The prediction API could not return a usable result."""


def parse_batch_csv(data: bytes) -> list[dict]:
    if len(data) > MAX_BODY_BYTES:
        raise CsvInputError("Upload a CSV of 1 MiB or less.")
    if not data.strip():
        raise CsvInputError("The CSV is empty. Upload a file with at least one order.")
    try:
        text = data.decode("utf-8-sig")
    except UnicodeDecodeError as error:
        raise CsvInputError(
            "Save the CSV with UTF-8 encoding and try again."
        ) from error

    reader = csv.reader(io.StringIO(text, newline=""), strict=True)
    rows = []
    try:
        header = next(reader, [])
        if len(header) != len(INPUT_COLUMNS) or set(header) != set(INPUT_COLUMNS):
            raise CsvInputError(
                "Use exactly two columns: shipping_mode and days_for_shipment_scheduled."
            )
        mode_index = header.index("shipping_mode")
        days_index = header.index("days_for_shipment_scheduled")
        for row in reader:
            if not row:
                continue
            location = f"Row {reader.line_num}"
            if len(rows) >= MAX_BATCH_ROWS:
                raise CsvInputError(
                    "Use at most 500 orders per CSV. Split the file and try again."
                )
            if len(row) != len(INPUT_COLUMNS):
                raise CsvInputError(f"{location} must contain exactly two values.")
            mode = row[mode_index].strip()
            days = SHIPPING_PROFILES.get(mode)
            if days is None:
                raise CsvInputError(f"{location} has an unsupported shipping mode.")
            if row[days_index].strip() != str(days):
                raise CsvInputError(
                    f"{location} expects {days} in days_for_shipment_scheduled for that shipping mode."
                )
            rows.append({"shipping_mode": mode, "days_for_shipment_scheduled": days})
    except csv.Error as error:
        raise CsvInputError(
            f"Malformed CSV near line {reader.line_num}. Check commas and quotes."
        ) from error

    if not rows:
        raise CsvInputError("Add at least one order below the CSV header.")
    return rows


def _post_json(api_url: str, endpoint: str, payload: dict) -> object:
    try:
        request = Request(
            f"{api_url.rstrip('/')}{endpoint}",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json", "Accept": "application/json"},
            method="POST",
        )
        with urlopen(request, timeout=API_TIMEOUT_SECONDS) as response:
            data = response.read(MAX_BODY_BYTES + 1)
        if len(data) > MAX_BODY_BYTES:
            raise PredictionError(
                "The prediction service returned an invalid response."
            )
        return json.loads(data)
    except HTTPError as error:
        error.close()
        if error.code == 422:
            raise PredictionError(
                "The service rejected the prediction input. Check the shipping profiles and try again."
            ) from error
        raise PredictionError(
            f"The prediction service returned HTTP {error.code}. Try again."
        ) from error
    except URLError as error:
        if isinstance(error.reason, TimeoutError):
            raise PredictionError(
                "The prediction request timed out. Try again."
            ) from error
        raise PredictionError(
            "Could not reach the prediction service. Check that FastAPI is running."
        ) from error
    except TimeoutError as error:
        raise PredictionError("The prediction request timed out. Try again.") from error
    except (OSError, HTTPException) as error:
        raise PredictionError(
            "Could not reach the prediction service. Check that FastAPI is running."
        ) from error
    except (ValueError, RecursionError) as error:
        raise PredictionError(
            "The prediction service returned an invalid response."
        ) from error


def _is_probability(value: object) -> bool:
    return type(value) in (float, int) and 0 <= value <= 1


def _prediction_fields(result: object) -> dict:
    if (
        not isinstance(result, dict)
        or not _is_probability(result.get("late_probability"))
        or not _is_probability(result.get("threshold"))
        or not isinstance(result.get("late_alert"), bool)
        or result["late_alert"] != (result["late_probability"] >= result["threshold"])
        or not isinstance(result.get("model_version"), str)
        or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,63}", result["model_version"])
    ):
        raise PredictionError("The prediction service returned an invalid prediction.")
    return {key: result[key] for key in PREDICTION_COLUMNS}


def predict_one(api_url: str, features: dict) -> dict:
    return _prediction_fields(_post_json(api_url, "/predict", features))


def predict_batch(api_url: str, features: list[dict]) -> list[dict]:
    result = _post_json(api_url, "/predict/batch", {"items": features})
    predictions = result.get("predictions") if isinstance(result, dict) else None
    if not isinstance(predictions, list) or len(predictions) != len(features):
        raise PredictionError(
            "The prediction service returned an incomplete or invalid batch response."
        )
    return [
        {**item, **_prediction_fields(prediction)}
        for item, prediction in zip(features, predictions, strict=True)
    ]


def results_csv(rows: list[dict]) -> str:
    output = io.StringIO(newline="")
    writer = csv.DictWriter(output, fieldnames=INPUT_COLUMNS + PREDICTION_COLUMNS)
    writer.writeheader()
    writer.writerows(rows)
    return output.getvalue()


def _individual_panel(st, api_url: str) -> None:
    def clear_result():
        st.session_state.pop("individual_result", None)

    with st.container(border=True):
        st.subheader("Single order")
        fields, schedule = st.columns([2, 1], vertical_alignment="center")
        mode = fields.selectbox(
            "Shipping mode",
            SHIPPING_PROFILES,
            key="shipping_mode",
            on_change=clear_result,
        )
        days = SHIPPING_PROFILES[mode]
        schedule.metric("Scheduled shipping days", days)
        if st.button("Predict late risk", key="predict_one", type="primary"):
            clear_result()
            try:
                with st.spinner("Requesting prediction…"):
                    st.session_state.individual_result = predict_one(
                        api_url,
                        {"shipping_mode": mode, "days_for_shipment_scheduled": days},
                    )
            except PredictionError as error:
                st.error(str(error))

    result = st.session_state.get("individual_result")
    if result is not None:
        with st.container(border=True):
            st.subheader("Prediction")
            probability, threshold = st.columns(2)
            probability.metric(
                "Late-delivery probability", f"{result['late_probability']:.1%}"
            )
            threshold.metric("Alert threshold", f"{result['threshold']:.1%}")
            if result["late_alert"]:
                st.warning("Late alert · Review this order for possible intervention.")
            else:
                st.success("No late alert triggered.")
            st.caption(f"Model version {result['model_version']}")


def _batch_panel(st, api_url: str) -> None:
    def clear_result():
        st.session_state.pop("batch_result", None)

    with st.container(border=True):
        st.subheader("Batch orders")
        st.write(
            "Upload 1–500 orders with `shipping_mode` and `days_for_shipment_scheduled` columns."
        )
        st.download_button(
            "Download sample CSV",
            EXAMPLE_CSV.read_bytes(),
            file_name=EXAMPLE_CSV.name,
            mime="text/csv",
            on_click="ignore",
            key="sample_csv",
        )
        uploaded = st.file_uploader(
            "Shipping profiles CSV",
            type=["csv"],
            max_upload_size=1,
            key="batch_upload",
            on_change=clear_result,
        )
        if st.button(
            "Predict batch",
            key="predict_batch",
            type="primary",
            disabled=uploaded is None,
        ):
            clear_result()
            try:
                items = parse_batch_csv(uploaded.getvalue())
                with st.spinner("Requesting batch predictions…"):
                    st.session_state.batch_result = predict_batch(api_url, items)
            except (CsvInputError, PredictionError) as error:
                st.error(str(error))

    rows = st.session_state.get("batch_result")
    if rows:
        with st.container(border=True):
            st.subheader("Batch results")
            flags = sum(row["late_alert"] for row in rows)
            count, flagged = st.columns(2)
            count.metric("Orders scored", len(rows))
            flagged.metric("Orders flagged", flags)
            st.dataframe(
                rows,
                hide_index=True,
                column_order=INPUT_COLUMNS + PREDICTION_COLUMNS,
                column_config={
                    "shipping_mode": "Shipping mode",
                    "days_for_shipment_scheduled": "Scheduled days",
                    "late_probability": st.column_config.NumberColumn(
                        "Late probability", format="percent"
                    ),
                    "late_alert": "Late alert",
                    "model_version": "Model version",
                    "threshold": st.column_config.NumberColumn(
                        "Threshold", format="percent"
                    ),
                },
            )
            st.download_button(
                "Download predictions CSV",
                results_csv(rows),
                file_name="late_delivery_predictions.csv",
                mime="text/csv",
                on_click="ignore",
                key="predictions_csv",
            )


def main() -> None:
    import streamlit as st

    st.set_page_config(page_title="Late delivery risk", layout="centered")
    st.title("Late delivery risk")
    st.write("Use planned shipping details to prioritize orders for review.")
    api_url = os.environ.get("LATE_RISK_API_URL", DEFAULT_API_URL)
    individual, batch = st.tabs(["Individual prediction", "Batch CSV"])
    with individual:
        _individual_panel(st, api_url)
    with batch:
        _batch_panel(st, api_url)


if __name__ == "__main__":
    main()
