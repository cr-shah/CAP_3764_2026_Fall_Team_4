"""FastAPI service for individual and batch late-delivery predictions.

Run from the repository root after ``python -m src.export_deployment_model``:

    uvicorn src.prediction_api:app --host 127.0.0.1 --port 8000

At startup the service loads the frozen depth-3 tree once, from the trusted
export directory only, through ``load_deployment_artifact``. That loader checks
the manifest keys and values, scikit-learn version, and artifact SHA-256 before
unpickling, then checks the fitted settings. A missing or incompatible artifact
stops startup with an error, so the service never reports ready without a
verified model. Requests accept only the four trained shipping profiles; any
other input is rejected with HTTP 422 before scoring.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from contextlib import asynccontextmanager
from typing import Any, Literal

import pandas as pd
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field, model_validator

from .automl_evaluation import late_probabilities
from .export_deployment_model import DEFAULT_OUTPUT_DIR, PERMITTED_PROFILES, load_deployment_artifact

MAX_BATCH_ITEMS = 500
SCHEDULED_DAYS = dict(PERMITTED_PROFILES)
ShippingMode = Literal[tuple(SCHEDULED_DAYS)]


class OrderFeatures(BaseModel):
    """One order's shipping profile: the two inputs of the frozen model."""

    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={"examples": [{"shipping_mode": "First Class", "days_for_shipment_scheduled": 1}]},
    )

    shipping_mode: ShippingMode
    days_for_shipment_scheduled: int = Field(strict=True)

    @model_validator(mode="after")
    def matches_a_trained_profile(self) -> OrderFeatures:
        expected = SCHEDULED_DAYS[self.shipping_mode]
        if self.days_for_shipment_scheduled != expected:
            raise ValueError(f"{self.shipping_mode} requires days_for_shipment_scheduled = {expected}")
        return self


class Prediction(BaseModel):
    late_probability: float = Field(ge=0, le=1, allow_inf_nan=False)
    late_alert: bool
    model_version: str
    threshold: float


class BatchRequest(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={"examples": [{"items": [
            {"shipping_mode": "First Class", "days_for_shipment_scheduled": 1},
            {"shipping_mode": "Standard Class", "days_for_shipment_scheduled": 4},
        ]}]},
    )

    items: list[OrderFeatures] = Field(min_length=1, max_length=MAX_BATCH_ITEMS)


class BatchResponse(BaseModel):
    predictions: list[Prediction]


class Health(BaseModel):
    status: Literal["ready"]
    model_version: str
    threshold: float
    features: list[str]


def load_trusted_artifact() -> tuple[Any, dict[str, Any]]:
    """Load the locally exported artifact from the one approved directory."""
    return load_deployment_artifact(DEFAULT_OUTPUT_DIR)


def score(model: Any, manifest: dict[str, Any], items: list[OrderFeatures]) -> list[Prediction]:
    """Shared path for both routes: rows keep request order and duplicates.

    Probabilities come from the class-1 column; an alert fires when the
    probability is at least the manifest threshold.
    """
    frame = pd.DataFrame([item.model_dump() for item in items]).loc[:, manifest["features"]]
    threshold = float(manifest["threshold"])
    predictions = []
    for probability in late_probabilities(model, frame):
        probability = float(probability)
        if not (math.isfinite(probability) and 0.0 <= probability <= 1.0):
            raise ValueError("Model returned a probability outside [0, 1].")
        predictions.append(Prediction(
            late_probability=probability,
            late_alert=probability >= threshold,
            model_version=manifest["model_version"],
            threshold=threshold,
        ))
    return predictions


async def _validation_error(_: Request, error: RequestValidationError) -> JSONResponse:
    # Keep field locations and messages; drop the rejected raw values and internals.
    detail = [
        {"loc": list(item["loc"]), "msg": item["msg"], "type": item["type"]}
        for item in error.errors()
    ]
    return JSONResponse(status_code=422, content={"detail": detail})


def create_app(loader: Callable[[], tuple[Any, dict[str, Any]]] = load_trusted_artifact) -> FastAPI:
    """Build the service; tests pass a loader that returns a fitted fixture pipeline."""

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.model, app.state.manifest = loader()
        yield

    app = FastAPI(
        title="Late delivery risk API",
        description=(
            "Scores orders with the frozen depth-3 decision tree from Submission 2, using shipping mode "
            "and scheduled shipping days. An alert fires when the late probability is at least 0.50. "
            "Probabilities are training-partition rates for four shipping profiles, not calibrated "
            "individual risks. Use synthetic examples only."
        ),
        version="1.0.0",
        lifespan=lifespan,
    )
    app.add_exception_handler(RequestValidationError, _validation_error)

    @app.get("/health", response_model=Health)
    def health() -> Health:
        """Ready only after the verified artifact has loaded."""
        manifest = app.state.manifest
        return Health(
            status="ready",
            model_version=manifest["model_version"],
            threshold=float(manifest["threshold"]),
            features=list(manifest["features"]),
        )

    @app.post("/predict", response_model=Prediction)
    def predict(order: OrderFeatures) -> Prediction:
        """Score one order's shipping profile."""
        return score(app.state.model, app.state.manifest, [order])[0]

    @app.post("/predict/batch", response_model=BatchResponse)
    def predict_batch(request: BatchRequest) -> BatchResponse:
        """Score 1-500 orders in input order; one invalid row rejects the whole request."""
        return BatchResponse(predictions=score(app.state.model, app.state.manifest, request.items))

    return app


app = create_app()
