# Submission 3 prediction API

`src/prediction_api.py` serves the frozen Submission 2 depth-3 tree for individual and batch predictions. Streamlit (`app/streamlit_app.py`) is its client. The model, its two inputs, and the 0.50 threshold are unchanged; the final test is not used.

## Launch

From the repository root, in the shared Conda environment (which pins `fastapi`, `uvicorn`, and `httpx`):

```bash
python -m src.export_deployment_model
uvicorn src.prediction_api:app --host 127.0.0.1 --port 8000
```

The first command writes the trusted local artifact to `models/submission3/` (ignored by Git). The service loads it once at startup from that directory only. Keep it on loopback (`127.0.0.1`) for the class demo.

Check readiness:

```bash
curl --fail --silent --show-error http://127.0.0.1:8000/health
```

```json
{"status":"ready","model_version":"frozen-tree-v1","threshold":0.5,"features":["days_for_shipment_scheduled","shipping_mode"]}
```

## Read `/docs`

Open `http://127.0.0.1:8000/docs`. It lists `GET /health`, `POST /predict`, and `POST /predict/batch`, with the request schemas (`OrderFeatures`, `BatchRequest`) and response schemas (`Prediction`, `BatchResponse`). The `shipping_mode` field shows its four allowed values. Use **Try it out** with the pre-filled synthetic example and press **Execute**.

## Requests

Each input is one order's shipping profile. Only these pairs are accepted:

| `shipping_mode` | `days_for_shipment_scheduled` |
|---|---:|
| Same Day | 0 |
| First Class | 1 |
| Second Class | 2 |
| Standard Class | 4 |

Individual:

```bash
curl --fail --silent --show-error http://127.0.0.1:8000/predict \
  -H 'Content-Type: application/json' \
  --data '{"shipping_mode":"First Class","days_for_shipment_scheduled":1}'
```

```json
{"late_probability":0.9563050977385972,"late_alert":true,"model_version":"frozen-tree-v1","threshold":0.5}
```

Batch (1–500 items, returned in input order, duplicates kept):

```bash
curl --fail --silent --show-error http://127.0.0.1:8000/predict/batch \
  -H 'Content-Type: application/json' \
  --data '{"items":[{"shipping_mode":"First Class","days_for_shipment_scheduled":1},{"shipping_mode":"Standard Class","days_for_shipment_scheduled":4}]}'
```

```json
{"predictions":[{"late_probability":0.9563050977385972,"late_alert":true,"model_version":"frozen-tree-v1","threshold":0.5},{"late_probability":0.3814843239248458,"late_alert":false,"model_version":"frozen-tree-v1","threshold":0.5}]}
```

`late_alert` is true when `late_probability >= threshold`. The probability is the class-1 (late) column of the model. `model_version` and `threshold` come from the artifact's `manifest.json`, which the exporter writes from `docs/FINAL_MODEL_CONFIG.json`. Both routes use the same scoring function, so a profile gets the same result individually and in a batch.

## Errors

| Situation | Result |
|---|---|
| Unknown shipping mode, mismatched days, missing field, extra field (IDs, outcomes, customer fields), non-integer days | HTTP 422 |
| Batch with 0 or more than 500 items, or any invalid row | HTTP 422 for the whole request; no partial predictions |
| Missing, corrupt, or incompatible artifact | Startup fails; the service never reports ready |
| Unexpected server fault | HTTP 500 `Internal Server Error`, with no stack trace |

A 422 body names the field and row position but does not echo the rejected value:

```json
{"detail":[{"loc":["body","items",2],"msg":"Value error, First Class requires days_for_shipment_scheduled = 1","type":"value_error"}]}
```

Request bodies are not logged.

## Troubleshooting

- **`Application startup failed` with `No exported model`**: run `python -m src.export_deployment_model`, then restart uvicorn.
- **`Source checksum differs from the frozen data source`** during export: the local raw CSV probably has CRLF line endings. Run `python -m src.project_preflight`. If it reports `crlf_only_mismatch`, convert the CSV to LF (without committing it), or export from an LF copy with `--raw-path`.
- **`Artifact was exported with scikit-learn X, but Y is installed`** or **`Artifact SHA-256 differs from the manifest`**: re-export in the shared environment. Never copy a model file from another machine or from a request.
- **`address already in use`**: another process holds port 8000. Stop it, or start uvicorn with another `--port` and set `LATE_RISK_API_URL` before launching Streamlit.
- **Streamlit says it could not reach the service**: check `/health` from a terminal and that both apps use `127.0.0.1`.

## Tests

```bash
pytest -q tests/test_prediction_api.py
```

The suite fits a synthetic pipeline, so it needs no customer data and no real export. It covers every profile, with one exactly at the 0.50 threshold, mixed and duplicate batches, 0, 500, and 501 rows, invalid inputs, OpenAPI shapes, and startup failure for missing, corrupt, and incompatible artifacts. `test_real_artifact_matches_reference_predictions` runs only when `models/submission3/` exists.

## Real-artifact smoke test (December 9, 2026)

- **Source.** Branch `feature/submission3-fastapi-inference` at commit `c833466`, which includes Param's exporter from PR #22 (`5ce1961`) and `main` at `eb97f8b`. Python 3.11.16, scikit-learn 1.5.2, pandas 2.2.3, numpy 2.1.3, fastapi 0.166.0, uvicorn 0.56.0, starlette 1.10.0, pydantic 2.14.4, httpx 0.28.1. macOS arm64.
- **Export.** Ran from an LF copy of the raw CSV, because the local file was the CRLF variant; its SHA-256 matched `994b3c8d…`. The exporter reproduced the archived validation results and profile scores, and the fitted-model fingerprint matched the archive (`02e9c0f389e8a06d811f09d0a7be7927`). The final test was not scored. The generated reference predictions were identical to `reports/submission3_reference_predictions.json`.
- **Service.** Started with the documented uvicorn command. `/health` returned ready, `frozen-tree-v1`, and 0.5. `/docs` returned HTTP 200.
- **Parity.** All four profiles matched the reference probabilities and alerts: First Class 0.9563 alert, Second Class 0.7690 alert, Same Day 0.4395 no alert, Standard Class 0.3815 no alert. The five-row sample CSV returned the same values in input order, with the repeated First Class row.
- **Streamlit client.** `predict_one`, `parse_batch_csv`, `predict_batch`, and `results_csv` from `app/streamlit_app.py` ran against the live service. They accepted every response, and the CSV started with the agreed six columns.
- **Startup failure.** With the artifact directory moved away, uvicorn exited with code 3 and printed `No exported model … run python -m src.export_deployment_model` and `Application startup failed`.
- **Not verified.** The Streamlit browser UI was not clicked through in this run, so the joined UI check with Chaitanya is still pending. The service was not tested on Windows or Linux.

## Presentation notes (Abhiram, 6:00–9:00)

1. **What the service does** (about 30 s). It turns the frozen tree into a small API: one route for a single order and one for a batch, both on the same scoring path. Inputs are only shipping mode and scheduled days, and it returns a late probability, an alert, the model version, and the threshold.
2. **Live `/docs`** (about 60 s). Show the three routes and the `OrderFeatures` schema with the four allowed modes. Try `/predict` with First Class / 1: probability 0.956, alert true. Try `/predict/batch` with First Class, Standard Class, and First Class again, and point out that the order and duplicate are preserved.
3. **Validation** (about 45 s). Send First Class with 4 days to get a 422 that names the field without echoing the value. Batches are all-or-nothing. Extra fields such as IDs or outcomes are rejected.
4. **Where the version and threshold come from** (about 30 s). The exporter writes `manifest.json` from the frozen configuration. At startup the API checks the manifest, scikit-learn version, and SHA-256 before loading, and refuses to start otherwise.
5. **Handoff** (about 15 s). "Chaitanya will now show the same service through Streamlit."

Slide text suggestion: *"FastAPI service: /health · /predict · /predict/batch. Same frozen tree, same 0.50 threshold. Strict input validation (4 shipping profiles, 1–500 rows). Verified artifact loaded once at startup."*
