# Submission 3 presentation handoff

The PowerPoint is an integration draft for a 12-minute talk. Its speaker notes
contain the opening script, sources, demo steps, and handoffs. It allocates three
minutes to each teammate. API slides describe the agreed contract while its
implementation remains pending. They do not establish an Abhiram contribution
or a completed live demo. All four owners must review their sections and supply
their final contributions before this becomes the classroom deck.

| Slides | Speaker | Time | Evidence |
|---|---|---|---|
| 1 to 3 | Naw Lin Lun Nway | 0:00 to 3:00 | Data preprocessing, canonical import, validation profile diagnostics |
| 4 to 6 | Param Patel | 3:00 to 6:00 | Frozen configuration, archived final metrics, validation alert policies |
| 7 to 8 | Abhiram | 6:00 to 9:00 | Shared API contract; owner implementation and slides pending |
| 9 to 11 | Chaitanya Raj Shah | 9:00 to 12:00 | Merged app, synthetic CSV, and demo runbook from PR #21 |

## Sources and review

The summary preserves Submission 2's section order, header fields, page geometry,
body typography, and table structure using the tracked Word report as reference.
Its source text is `SUBMISSION3_EXECUTIVE_SUMMARY_SOURCE.md`. The builder counts
all visible document text, including headings, metadata, table cells, captions,
and footer text, and fails above 600 words.

Final-test metrics come exclusively from `reports/final_evaluation.json` and
`reports/order_level_evaluation.json`. The always-late AP comparison is explicitly
item-level. The slide replacing the dense heatmap is an editable chart of the
four validation shipping-profile late rates with readable labels.

Param's open [PR #22](https://github.com/cr-shah/CAP_3764_2026_Fall_Team_4/pull/22)
also supplies model-selection prose, a trade-off figure, and slide notes on its
feature branch at `5ce1961dda1d6b6b7744cf8c44c7621f1e3e83a0`. Its new
validation experiments require owner approval before incorporation into a final
classroom deck. No candidate final-test claim is added here.

## Remaining classroom checks

- Review the report wording and all owner sections together.
- Run the integrated API and Streamlit individual and batch demos with Chaitanya.
- Rehearse the exact deck for 12 minutes, with handoffs at 3:00, 6:00, and 9:00.
- Confirm the actual Canvas deadline and required file formats from the assignment.
- Naw uploads the exact classroom deck and coordinates the team report upload.
- Verify the Canvas receipts, filenames, and final deck hash in the verification record.
- Each student completes their own peer-review form using their own assessment.
- All four prepare to answer questions during the five-minute Q&A.

## Rebuild the materials

Document authoring dependencies are separate from the project runtime:

```bash
python -m pip install -r scripts/requirements-submission3.txt
python scripts/build_submission3_materials.py
```

Rendering and visual review are required after a rebuild. Keep QA PDFs and PNGs
outside the repository. The submitted files must be the reviewed DOCX and exact
PPTX used in class, not this source or the temporary renders.
