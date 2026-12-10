# Submission 3 verification record

Work started from reviewed `main` at
`eb97f8b` (including PR #19's CI fix and merged Streamlit PR #21) on
December 9, 2026. Branch: `feature/submission3-reproducibility-report`.
The setup and draft materials are reviewable. Joined deployment, content review,
and course submission remain incomplete.

## Environment and clean setup

A new Conda environment was created on macOS arm64 from
`environment-cap3764-team4.yml`, using conda-forge and no default channels:

```bash
conda env create --prefix /private/tmp/cap3764-submission3-final -f environment-cap3764-team4.yml
```

Preflight verified Python 3.11.18, pandas 2.2.3, NumPy 2.1.3, scikit-learn
1.5.2, matplotlib 3.9.4, seaborn 0.13.2, SciPy 1.17.1, pytest 8.3.5,
JupyterLab 4.2.7, ipykernel 6.29.5, Plotly 5.24.1, and Streamlit 1.68.0.
`python -m pip check` reported no broken requirements. The UI pin comes from
Chaitanya's merged `app/requirements.txt`; its HTTP client uses standard-library
`urllib.request`, so no extra HTTP-client package is needed there.

FastAPI/Uvicorn dependency versions and an explicit artifact-tooling pin still
need service-owner agreement and joined testing. Joblib 1.6.0 was resolved in
the fresh environment and passed the isolated export check below, but is not
yet an owner-agreed explicit pin. No service pin is represented as approved.

## Acquisition and preprocessing

The [official Kaggle dataset](https://www.kaggle.com/datasets/shashwatwork/dataco-smart-supply-chain-for-big-data-analysis)
was downloaded successfully using the provider's
[official CLI](https://github.com/Kaggle/kaggle-cli/blob/main/docs/README.md).
The separate acquisition environment used Kaggle 2.2.5 and six 1.17.0.
An initial fresh CLI install failed with `ModuleNotFoundError: six`; installing
the missing dependency resolved the failure. README installation instructions
include both tested versions. Credentials were neither printed nor committed.

```bash
python -m pip install kaggle==2.2.5 six==1.17.0
kaggle datasets download -d shashwatwork/dataco-smart-supply-chain-for-big-data-analysis -p /private/tmp/cap3764-kaggle-download
python -m src.acquire_data --archive /private/tmp/cap3764-kaggle-download/dataco-smart-supply-chain-for-big-data-analysis.zip
python -m src.project_preflight
python -m src.preprocessing
```

The acquisition command was exercised in an isolated checkout with no raw CSV
initially present. The provider ZIP was then imported into that checkout and
verified against the same canonical content. The original working-tree source
and both input archives remained unchanged.

| Check | Result |
|---|---|
| Downloaded ZIP size | 26,920,609 bytes |
| Downloaded ZIP SHA-256 | `96f3a04ce2e5384248b393f20221ab9d16b33f94b9af72439170e8e220d7b0b1` |
| Provider CSV | 95,910,149 bytes, known CRLF variant |
| Normalized CSV | 95,729,629 bytes |
| Canonical CSV SHA-256 | `994b3c8d24049cc46bf20e8161fedece9a9b95376cc0dc929921d76cf6b9bc0d` |
| Preflight | Raw and runtime checks passed |
| Preprocessing | 180,519 rows and 53 columns became 180,519 rows and 47 columns |
| Exact duplicates removed | 0 |
| Unique orders retained | 65,752 |

The ZIP also contains a dictionary and access-log CSV. Neither is extracted.
The member checksum, rather than the ZIP checksum, is the acceptance boundary
because ZIP metadata and non-source members can change independently. No
provider-access limitation remained in this run. Manual browser download was
documented but not independently exercised.

## Automated checks

- Full branch suite: **179 passed**, including 13 focused archive-import cases.
- Synthetic importer checks cover exact/CRLF copies, boundary-spanning CRLF,
  changed content, missing/duplicate CSV entries, traversal/absolute/backslash
  paths, oversize input, symlinks, corrupt ZIP/CRC, cleanup and CLI failures.
- A separate fixture checkout contains no raw CSV. Tests run with an empty
  Kaggle configuration directory and blank Kaggle credential variables to
  verify the CI path requires neither source data nor provider access:
  **179 passed**.
- All tracked notebook/report JSON parses, Python source compiles, and
  `git diff --check` passes. CI uses the renamed specification.
- Existing Matplotlib/pyparsing and scikit-learn/SciPy deprecation warnings
  remain. They did not cause test failures and no model code was changed.

## Isolated exporter handoff

Param's open [PR #22](https://github.com/cr-shah/CAP_3764_2026_Fall_Team_4/pull/22)
was checked separately at commit
`5ce1961dda1d6b6b7744cf8c44c7621f1e3e83a0`. It was not merged into this branch.
With the fresh project environment and canonical source, the documented
`python -m src.export_deployment_model` command succeeded:

- Training: 118,245 items. Validation reference: 39,496 items reproduced.
- Fingerprint: `02e9c0f389e8a06d811f09d0a7be7927`, matching the archive.
- Manifest: schema 1, `frozen-tree-v1`, threshold 0.5, correct feature order,
  scikit-learn 1.5.2. All four synthetic reference predictions reproduced.
- First Class / 1: probability `0.9563050977385972`, alert true.
- Exporter explicitly reported `final_test_scored: false`.
- Exporter tests: **37 passed** in the separate owner checkout.

This is export-handoff evidence, not proof of a joined service or live UI demo.

## Report and deck checks

The two-page Word summary follows the tracked Submission 2 report's format.
Only `word/document.xml` changed relative to that reference; all other package
parts are byte-identical. The builder's all-text count is **471**, including
metadata, headings, table content and footer material. Independent extraction
from the rendered two-page PDF counts **475 words**, also below 600.
The previous report source disclosed 696 words when tables/captions were counted;
the new summary removes that ambiguity and labels the always-late AP as item-level.

The PowerPoint contains **11 slides** with editable tables and a native chart
replacing the dense heatmap. Speaker notes include project explanations, sources,
and demo steps. The current deck and builder omit presenter assignments and
rehearsal schedules.

Presentation privacy review removed the presenter metadata, timed agenda,
assigned footers, and rehearsal handoffs from the public builder and regenerated
deck. All 11 slides, footers, and embedded notes were checked, and the deck was
rendered for visual inspection. The project text, tables, chart values, demo
steps, and ordinary team credits were preserved. The repository suite passed
179 tests; the reviewed setup files and executive summary remained byte-identical.

Both report pages and every slide were rendered with LibreOffice and visually
inspected. Metadata emphasis and a split Recommendations paragraph were fixed
and the report was rendered again. Package integrity and slide geometry checks
pass. Word/PowerPoint native-app review was not performed.

The requested artifact runtime was unavailable. The user explicitly authorized
local Python/Office tooling instead. Authoring dependencies are isolated from
the project environment; optional versions are in
`scripts/requirements-submission3.txt`. The report template remains unchanged.

## Pending acceptance checks

| Check | Owner or dependency | Status |
|---|---|---|
| Integrate reviewed exporter | Param, PR #22 | Open when checked |
| Service implementation and tested FastAPI/Uvicorn/artifact pins | Abhiram | Not available on main or as an open PR when checked |
| Both live modes, parity, invalid input and failure recovery | Naw with Chaitanya and Abhiram | Pending integrated service |
| All four slide contributions and owner approval of final numbers | All teammates | Draft sections assembled; final handoffs pending |
| Exact classroom deck review | All teammates | Pending |
| Actual Canvas deadline and format requirements | Naw | Unverified; Computer Use permission unavailable |
| Report upload and exact classroom deck upload receipts | Naw as primary uploader | Not submitted |
| Individual peer-review form | Each student | Not submitted; requires each student's assessment |

Confirm the Canvas deadline from the assignment. Do not represent these draft
materials as the exact submitted/classroom deck until the remaining checks
are complete.
