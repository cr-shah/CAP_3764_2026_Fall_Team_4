# Submission 3 live demo

## Set up the demo machine

Start from a reviewed checkout containing the Streamlit app, Param's model exporter, and Abhiram's FastAPI service. Follow the README to create the shared Conda environment and verify the local dataset. The API uses the frozen tree fitted on training data and a 0.50 alert threshold. Keep the raw dataset and generated artifact on the demo machine.

Install the Streamlit dependency if the shared environment does not already include it. The HTTP client uses the Python standard library.

```bash
python -m pip install -r app/requirements.txt
python -m src.export_deployment_model
```

Start FastAPI from the repository root in one terminal.

```bash
uvicorn src.prediction_api:app --host 127.0.0.1 --port 8000
```

Check readiness in a second terminal. The response should show `ready`, `frozen-tree-v1`, and threshold `0.5`.

```bash
curl --fail --silent --show-error http://127.0.0.1:8000/health
```

Start Streamlit in another terminal. Keep both processes running. Once the dependencies and trusted model artifact are local, both apps can run over loopback during class.

```bash
STREAMLIT_BROWSER_GATHER_USAGE_STATS=false streamlit run app/streamlit_app.py --server.address 127.0.0.1
```

Open `http://127.0.0.1:8501` for Streamlit and `http://127.0.0.1:8000/docs` for FastAPI. If the API port changes, set `LATE_RISK_API_URL` before launching Streamlit.

## Verify the same prediction in both apps

1. In FastAPI or a terminal, request a First Class prediction.

   ```bash
   curl --fail --silent --show-error http://127.0.0.1:8000/predict \
     -H 'Content-Type: application/json' \
     --data '{"shipping_mode":"First Class","days_for_shipment_scheduled":1}'
   ```

2. In Streamlit, choose **First Class** and select **Predict late risk**. Compare the probability, alert, threshold, and model version with the direct response. The UI rounds the displayed probability to one decimal place as a percentage.
3. Switch to **Batch CSV** and upload [submission3_shipping_profiles.csv](../examples/submission3_shipping_profiles.csv). Show five scored rows, including the repeated First Class profile at the end. First Class and Second Class should trigger alerts for this model. Standard Class and Same Day should remain below the threshold. The first and last rows should match the individual prediction. Download the results and confirm that the CSV preserves row order and both First Class rows.
4. During rehearsal, confirm a CSV containing First Class with four scheduled days shows a row-level validation error. Stop FastAPI, then retry a valid request and verify the UI clears the old result and explains that it could not reach the service. Restart FastAPI before class.

## Reset between rehearsals

Reload the Streamlit tab to clear both prediction panels. Reopen the sample CSV from `examples/`. If either service has stopped, restart it from its terminal and check `/health` before reopening the UI. Keep the trusted model directory, sample CSV, and both local URLs available on the demo machine.

## Speaker handoff and talking points

| Time | Presenter | Action |
| --- | --- | --- |
| 0:00–3:00 | Naw Lin Lun Nway | Explain the problem, dataset, cleaning, and EDA. |
| 3:00–6:00 | Param Patel | Present the model, baseline, threshold trade-off, and evaluation. |
| 6:00–9:00 | Abhiram | Demonstrate FastAPI individual and batch predictions. |
| 9:00–12:00 | Chaitanya Raj Shah | Demonstrate the same service in Streamlit and close. |
| 12:00–17:00 | All presenters | Answer questions. |

For the Streamlit segment, show the order input and individual result in the first 45 seconds. Upload the CSV and display and download its results in the next 90 seconds. Use the final 45 seconds to explain that operations staff can review flagged orders first and that unflagged orders can still arrive late. Mention that the frozen model uses only the planned shipping profile, so orders with the same profile receive the same score.

Give Naw one slide with an individual result, the five-row batch example, and the sentence about prioritizing review. Use the test evidence below as the source for any example number.

## Verification record

On December 9, 2026, the app was smoke-tested in headless Chrome with Streamlit 1.68.0 and a temporary loopback FastAPI fixture. The fixture reused the frozen training code from repository commit `1f3b46422ab3adabcd99c7bdc5f5923bd0c3281c`. Its model fingerprint matched the tracked Submission 2 report. The test used five synthetic inputs and did not score the final-test partition.

- The browser's individual First Class display matched the direct API result of approximately 0.95630510 with an alert at threshold 0.50. The five downloaded CSV rows matched the direct batch response, with three alerts and the repeated First Class profile preserved.
- The browser rejected a mismatched shipping profile, cleared results when the upload changed, and cleared the old individual result when the API stopped.
- Run `python -m pytest -q tests/test_streamlit_app.py` for the repeatable client checks. They exercise file validation, response errors, row order, duplicates, and CSV serialization without deployment dependencies or customer data.

Run the joined check above after the team exporter and API are available, and record their commit IDs, the health output, the individual and batch comparison, and any errors on the implementation PR. The team rehearsal and integration with those branches remain separate from the fixture check.
