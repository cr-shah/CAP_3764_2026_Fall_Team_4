# Submission 3 — Naw Lin Lun Nway

**Moderate · 23% estimated effort.** Own clean-checkout reproducibility, the executive summary, and the unified class deck. Your feature branch is `feature/submission3-reproducibility-report`. Teammates supply their evidence and initial slides. You assemble the final story and verify it.

Estimated team effort by deliverable is 8% for data setup and environment, 10% for assembling and checking the team-supplied report and deck materials, and 5% for PR review and presentation.

## Your deliverables

- `README.md`, `docs/DATA_PREPROCESSING.md`, and a dataset setup entry point such as `src/acquire_data.py` or a small documented script with a focused test. Add a verified archive import command and document the manual download fallback.
- The team's descriptive Conda specification, preferably `environment-cap3764-team4.yml`, with its references updated across the repository. You own the environment and CI path edits. Ask Chaitanya and Abhiram for tested dependency requirements before pinning versions.
- `reports/submission3_executive_summary.docx` and `reports/submission3_presentation.pptx`. Use the previous report template and the slide material each teammate supplies. If the classroom deck uses another format, use that format consistently and submit the exact deck shown.

## What to do

1. Document the DataCo source, dataset size, date range, fields, and raw file location. Explain why the roughly 96 MB source CSV is kept local and how the pipeline removes direct customer identifiers. Preserve the original source and existing dataset and project license distinction. Use one verified archive-import command as the default. Document how to obtain the archive from the official Kaggle source, including the provider-approved CLI path when available. Credentials remain local. Validate the expected checksum and handle the known CRLF case by normalizing a copy and verifying its checksum. Fail clearly on changed content and leave existing raw data intact on failure.
2. Validate the renamed environment file and update all current references, including the GitHub Actions `environment-file` setting and README commands. Add compatible, tested deployment pins agreed with the service and UI owners, covering FastAPI, Uvicorn, Streamlit, the HTTP client and artifact tooling as used. Keep existing reproducibility pins and align the runtime preflight checks where applicable. Verify in a clean Conda environment and check that CI's fixtures need neither real data nor Kaggle credentials.
3. Run the clean-checkout instructions from acquisition through preflight, preprocessing, model export, and service launch once the owner PRs are available. Verify both demo modes at least once with Chaitanya. Record package/environment, results and any provider-access limitation. Cite the verified download source and give exact launch commands in the README.
4. Write the executive summary using Submission 2's format and 600-word maximum. Include team number, date and subject, business goal, major findings with business implications, recommendations, analytical overview, and risks or limitations. Aim below 600 including table text and captions to make the limit safe. Describe the deployment and how to reproduce it. Use Param's approved numbers with the split and unit attached. The frozen final test has 22,778 item rows and 13,151 unique orders. Label the always-late AP comparison as item-level. Review the generated Word file for legibility, wording, and consistency with its sources.
5. Assemble the deck with contributions from all four teammates. Include an agenda, dataset source and coverage, problem framing, data quality and EDA, model evidence, threshold trade-off, limitations, and the live FastAPI and Streamlit demo. Make the heatmap or replacement plot readable at presentation size. Verify the exact deck used is submitted through Canvas by at least one teammate, with you as primary uploader. Coordinate the team report upload and check Canvas for the assignment deadline. Submit your own peer-review form.
6. Open the talk with your three-minute problem and data story. Explain who uses the alert, why lateness matters, what the dataset covers, and one meaningful source of bias or uncertainty. Hand off to Param on schedule.

## Acceptance checks

- A teammate can reproduce the setup from a fresh checkout, starting with a verified archive or an authorized download. Unsafe or incorrect inputs fail without replacing a good file.
- The executive summary fits within 600 words and agrees with tracked metrics. The deck is legible, contains all four contributions, and fits the joint 12-minute rehearsal.
- The PR identifies the clean-run evidence and any access, environment, or submission check that remains pending.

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
