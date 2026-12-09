# Submission 3 — Param Patel

**Moderate · 24% estimated effort.** Own the deployment model artifact, stronger benchmark, and evidence for the alert policy. Your feature branch is `feature/submission3-model-export-evaluation`. Use your existing model v2 PR #18 as the source of experimental evidence and coordinate any follow-up with its reviewers.

Estimated team effort by deliverable is 10% for export and tests, 9% for validation comparisons and threshold evidence, and 5% for PR review and presentation.

## Your deliverables

- `src/export_deployment_model.py` and `tests/test_export_deployment_model.py` for the frozen training-only artifact and manifest. Generated binaries and raw data remain local.
- `reports/submission3_model_selection.md` and a compact machine-readable comparison under `reports/` if needed to regenerate the table. Document item and order units, partitions, baselines, thresholds, and where every result came from.
- Give Abhiram one generated artifact path plus a verified manifest and reference predictions for the four permitted profiles. Give Naw one or two slides and a source table of report-ready metrics.

## What to do

1. Reuse the checksum validation, chronological whole-order split, feature policy, and model fitting logic in `src/tree_evaluation.py` and `docs/FINAL_MODEL_CONFIG.json`. Export the frozen pipeline fitted on training only. Validate its configuration and expected fingerprint or reference validation predictions before writing the trusted local artifact. Use identical input ordering, positive class 1, and threshold 0.50. Test manifest compatibility, prediction parity after serialization, and rejection of invalid or mismatched configuration. The exporter must complete without scoring the already-examined final-test partition.
2. Use the always-late result as a reference and a train-only shipping-profile late-rate rule or equivalent simple shipping-profile model as an actionable benchmark. Compare with the frozen tree and the v2 candidate on the same chronological validation rows. Use the existing checked results and code from PR #18 where possible. Quantify whether scheduled days and mode alone reproduce the profile benchmark ranking. Include AP, precision, recall, alert rate, and false alerts or misses, with sample sizes and split labels.
3. Address the predictor feedback by checking the v2 order-hour ablation and the lean candidate. Verify that the decision-time feature and timestamp semantics are documented. Prefer the lean candidate for a development comparison when its inputs yield a consistent score across each order. Verify that consistency before computing a unique-order result and clearly label an analysis as item-level if aggregation has not been established. Describe tie handling when comparing ranking metrics. Never present validation as a new final-test estimate.
4. Explain the 0.50 deployed cutoff using existing evidence and its precision/recall trade-off. Compare validation policies at a common workload, such as the frozen tree's observed alert rate, with actual rates shown when tied scores make exact matching impossible. Label that workload as a comparison assumption unless operations has approved it. Report the additional alerts, missed late cases, and any difference in unit. Keep the frozen operating threshold for the live demo and document what would be needed to set a new threshold with stakeholder input.
5. Present the question, chronological split, benchmark, feature finding, and threshold trade-off in your three minutes. Give a plain-language takeaway and one limitation. Review Abhiram's test evidence for parity with the artifact before the handoff.

## Acceptance checks

- A teammate can export the frozen model from the canonical local source and load the resulting manifest and artifact. Exported probabilities agree with the reference on all four profiles within a stated tolerance. The test partition plays no role in model export or selection.
- The validation comparison uses identical rows per model and identifies item-level versus unique-order results. Report evidence for the additional predictor and a defensible threshold comparison, with any remaining uncertainty labeled.
- The PR contains code and verification evidence, and the generated model and customer data are outside its diff.

## Scope and team handoffs

The Canvas screenshots define the course deliverables. This brief assigns the work required to produce them. Use the latest reviewed `main`, which includes the CI fix from PR #19. The repository already has data ingestion, cleaning, numerical and categorical EDA, a frozen decision tree, and evaluation artifacts. [PR #18](https://github.com/cr-shah/CAP_3764_2026_Fall_Team_4/pull/18) contains a model v2 experiment that was open when these briefs were written.

| Owner | Workstream | Estimated effort |
| --- | --- | ---: |
| Chaitanya Raj Shah | Streamlit, end-to-end verification, demo coordination | 26% |
| Param Patel | Model export, stronger comparison, threshold evidence | 24% |
| Naw Lin Lun Nway | Reproducible setup, executive summary, deck assembly | 23% |
| Abhiram | FastAPI service, artifact checks, API tests | 27% |

The split estimates implementation, review, and presentation time. The rubric separately awards 25 points each for problem definition and analytical framing, design and evaluation, collaboration, and lifecycle mastery and stakeholder communication.

### Shared deployment contract

Use the Submission 2 frozen depth-3 tree as the class demonstration model. Deploy the same fitted pipeline for individual and batch predictions. Model v2 is a validation experiment unless the team separately reviews its schema, evaluation, and integration. Keep the already-examined final test out of all model, predictor, threshold, and preprocessing decisions. Use the archived frozen results for final-test claims.

- Param exports a trusted, locally generated `models/submission3/late_delivery.joblib` and adjacent `manifest.json`. Manifest keys are `schema_version` (integer 1), `model_version` (`frozen-tree-v1`), `threshold` (0.50), `features` (ordered as in `docs/FINAL_MODEL_CONFIG.json`), `artifact_sha256`, and `scikit_learn_version`. The API reads the same directory by default.
- Each prediction request contains `shipping_mode` and the integer `days_for_shipment_scheduled`. Valid pairs are Same Day / 0, First Class / 1, Second Class / 2, and Standard Class / 4. The API rejects unknown or mismatched values and extra fields. Each entry represents one order's shipping profile. Use synthetic examples without customer data.
- `GET /health` returns `status` (`ready`), `model_version`, and `threshold` on a ready service. `POST /predict` accepts one input object and returns `late_probability`, `late_alert`, `model_version`, and `threshold`. An alert fires when the probability is at least the threshold.
- `POST /predict/batch` accepts an object with an `items` array of 1–500 input objects. It returns an object with a `predictions` array of the same prediction objects in input order, including repeated inputs. Reject the entire invalid request with a 422 response. Error messages may identify fields or row positions and should omit rejected raw values. Streamlit accepts a UTF-8, comma-separated CSV with those exact two headers in either order. The downloaded CSV starts with `shipping_mode` and `days_for_shipment_scheduled`, followed by `late_probability`, `late_alert`, `model_version`, and `threshold`.
- Use `python -m src.export_deployment_model` to export the local artifact, `uvicorn src.prediction_api:app --host 127.0.0.1 --port 8000` to start the API, and `streamlit run app/streamlit_app.py --server.address 127.0.0.1` to start the UI. These commands are the implementation targets. Naw verifies the final commands in a clean checkout.

Example individual input:

```json
{"shipping_mode": "First Class", "days_for_shipment_scheduled": 1}
```

### Coordination and submission

- **Tonight, December 9:** Each person starts their feature branch from current `main`, confirms this contract in the team channel, and opens an early PR as soon as there is a useful reviewable change. Build against fixtures or a mock while waiting for another owner. Post evidence and blockers on the PR as work progresses.
- **December 10 team targets, Eastern time:** Core PRs reviewable by noon, joined workflow and final figures checked by 2:30 PM, full rehearsal by 3:30 PM, and submission materials and demo machine ready by 4:30 PM. These are team planning targets. Check the actual Canvas upload deadline separately.
- **In-person presentation:** December 10 class, 5:00–7:00 PM. Plan a 12-minute talk within the 10–15 minute window, then five minutes of Q&A. Naw speaks 0:00–3:00 on the problem, data collection, cleaning, and EDA. Param speaks 3:00–6:00 on modeling, evaluation, and the decision threshold. Abhiram speaks 6:00–9:00 and demos FastAPI. Chaitanya speaks 9:00–12:00, demos Streamlit, and closes. Show live individual and batch predictions. All four contribute to preparation and delivery and should participate in Q&A. The assignment offers an extra point for active Q&A participation.
- Each person supplies one or two slides with notes and one named evidence artifact to Naw. Use readable labels, large text, and simplified visuals. The deck should cover the agenda, dataset source and time span, variables, problem and goal, major phases, findings, limitations, and live deployment. Naw coordinates the executive summary and submits the deck used in class to Canvas. Each student submits their own peer-review evaluation form.
- Report item-level and unique-order results with their own denominators and split names. Treat the alert as a prioritization aid for operations staff. Cover the historical dataset, feature eligibility, shipping-profile concentration, alert misses, and limits on generalizing to current operations. Use synthetic demo rows in any material shared outside the team.

---

# Mandatory Agent Instructions

## 1. Git and GitHub Workflow

- Always work on a separate feature or fix branch.
- You may create branches, commit changes, and push to those branches.
- Always create a Pull Request (PR) for changes.
- Never commit or push directly to main, master, or protected branches.
- Never approve or merge your own Pull Requests.
- Never bypass branch protection rules.
- Never force push or overwrite existing user changes.
- The user has final authority over approving and merging changes.

## 2. Verification and Quality Control

Before creating or updating a Pull Request:

- Verify that all original requirements are satisfied.
- Review the entire Git diff for unintended changes.
- Perform a second review of the implementation.
- Run applicable tests, linting, type checks, and build checks.
- Check logic, edge cases, dependencies, and security vulnerabilities.
- Verify calculations and outputs where applicable.
- Use independent verification methods whenever possible.
- Never assume correctness without sufficient evidence.
- Never modify or remove tests simply to make them pass.

## 3. Error Handling and Reporting

- Report all discovered errors, bugs, and potential risks.
- Fix task-related errors and rerun the relevant checks.
- Report discovered errors even if successfully resolved.
- Report unrelated issues separately without modifying them.
- Clearly distinguish verified results from assumptions.
- Explicitly report anything that could not be verified.
- Never hide failures or falsely claim successful completion.

## 4. Prompts and Delegation

When generating prompts or instructions for other AI agents,
subagents, assistants, or coding tools:

- Include all mandatory rules from this document.
- Require the same GitHub and Pull Request workflow.
- Require the same verification and error reporting standards.
- Never delegate actions that you are prohibited from performing.
- Require subsequent agents to follow and propagate these rules.

## 5. Final Report

After completing every task, provide a concise report containing:

- Summary of changes
- Files modified
- Tests and verification performed
- Errors discovered and their resolution
- Remaining issues, assumptions, or limitations
- Pull Request link and status

Never mark a task as fully verified if any required checks
could not be completed.

These instructions apply to every task, regardless of size
or complexity.
