"""Build the Submission 3 report and integration deck from tracked evidence.

Optional dependencies: scripts/requirements-submission3.txt. Rendering and visual
review are separate required checks. No raw data or model fitting is performed.
"""

from copy import deepcopy
import hashlib
import json
from pathlib import Path
import re
from zipfile import ZipFile

from lxml import etree as ET
from pptx import Presentation
from pptx.chart.data import CategoryChartData
from pptx.dml.color import RGBColor
from pptx.enum.chart import XL_CHART_TYPE, XL_LABEL_POSITION, XL_TICK_MARK
from pptx.util import Inches, Pt


ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"
NS = {"w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main"}
W = "{" + NS["w"] + "}"
TEMPLATE_SHA256 = "e3b084bbcd4c10d793353f1d796631322b2b1a6085de6fff9451600eae21597f"
NAVY, TEAL, GRAY = "16324F", "007F86", "536273"


def build_report():
    reference = REPORTS / "executive_summary_report.docx"
    if hashlib.sha256(reference.read_bytes()).hexdigest() != TEMPLATE_SHA256:
        raise ValueError("Submission 2 reference changed; review its template before rebuilding.")
    source = (ROOT / "docs/SUBMISSION3_EXECUTIVE_SUMMARY_SOURCE.md").read_text()
    with ZipFile(reference) as archive:
        document = ET.fromstring(archive.read("word/document.xml"))
        body = document.find("w:body", NS)
        paragraphs = body.findall("w:p", NS)
        title, metadata, heading, prose = [deepcopy(paragraphs[i]) for i in (0, 1, 5, 6)]
        table = deepcopy(body.find("w:tbl", NS))
        section = deepcopy(body.find("w:sectPr", NS))

        def paragraph(pattern, text):
            element = deepcopy(pattern)
            properties = element.find("w:pPr", NS)
            run_properties = element.find("w:r/w:rPr", NS)
            for child in list(element):
                if child.tag != W + "pPr":
                    element.remove(child)
            run = ET.SubElement(element, W + "r")
            if run_properties is not None:
                run.append(deepcopy(run_properties))
            ET.SubElement(run, W + "t").text = text
            if pattern is heading:
                if properties is None:
                    properties = ET.Element(W + "pPr")
                    element.insert(0, properties)
                ET.SubElement(properties, W + "keepNext")
            return element

        for element in list(body):
            body.remove(element)
        lines = source.splitlines()
        rows = []
        for line in lines:
            if not line.strip():
                continue
            if line.startswith("|---"):
                continue
            if line.startswith("|"):
                rows.append([x.strip() for x in line.strip("|").split("|")])
                continue
            if rows:
                append_table(body, table, rows, paragraph)
                rows = []
            if line.startswith("# "):
                node = paragraph(title, line[2:])
                properties = node.find("w:pPr", NS)
                if properties is None:
                    properties = ET.Element(W + "pPr")
                    node.insert(0, properties)
                style = ET.Element(W + "pStyle")
                style.set(W + "val", "Title")
                properties.insert(0, style)
                border = properties.find("w:pBdr", NS)
                if border is not None:
                    properties.remove(border)
            elif line.startswith("## "):
                node = paragraph(heading, line[3:])
                if line == "## Recommendations":
                    ET.SubElement(node.find("w:pPr", NS), W + "pageBreakBefore")
            elif line.startswith(("Team Number:", "Date:", "Subject:")):
                index = 1 if line.startswith("Team Number:") else 2 if line.startswith("Date:") else 3
                pattern = paragraphs[index]
                label, value = line.split(":", 1)
                node = paragraph(pattern, label + ":")
                run = ET.SubElement(node, W + "r")
                value_properties = pattern.findall("w:r", NS)[-1].find("w:rPr", NS)
                if value_properties is not None:
                    run.append(deepcopy(value_properties))
                value_node = ET.SubElement(run, W + "t")
                value_node.set("{http://www.w3.org/XML/1998/namespace}space", "preserve")
                value_node.text = value
            else:
                node = paragraph(prose, line)
            body.append(node)
        if rows:
            append_table(body, table, rows, paragraph)
        body.append(section)
        visible = document.findall(".//w:t", NS)
        text = " ".join(t.text or "" for t in visible)
        # Include footer text, including its cached page number.
        for name in archive.namelist():
            if re.fullmatch(r"word/(header|footer)\d+\.xml", name):
                text += " " + " ".join(ET.fromstring(archive.read(name)).itertext())
        word_count = len(text.split())
        if word_count > 600:
            raise ValueError(f"Report exceeds 600 words: {word_count}")
        output = REPORTS / "submission3_executive_summary.docx"
        with ZipFile(output, "w") as result:
            for info in archive.infolist():
                result.writestr(info, ET.tostring(document, xml_declaration=True,
                                encoding="UTF-8", standalone=True)
                                if info.filename == "word/document.xml"
                                else archive.read(info.filename))
        print(f"Report all-text word count: {word_count}")


def append_table(body, pattern, rows, paragraph):
    table = deepcopy(pattern)
    source_rows = table.findall("w:tr", NS)
    for row in source_rows:
        table.remove(row)
    for index, values in enumerate(rows):
        row = deepcopy(source_rows[0 if index == 0 else 1])
        for cell, value in zip(row.findall("w:tc", NS), values):
            existing = cell.find("w:p", NS)
            updated = paragraph(existing, value)
            for child in list(cell):
                if child.tag != W + "tcPr":
                    cell.remove(child)
            cell.append(updated)
        table.append(row)
    body.append(table)


def text(slide, value, x, y, width, height, size=27, color=NAVY, bold=False):
    box = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(width), Inches(height))
    frame = box.text_frame
    frame.word_wrap = True
    frame.margin_left = frame.margin_right = 0
    frame.margin_top = frame.margin_bottom = 0
    for index, line in enumerate(value.split("\n")):
        p = frame.paragraphs[0] if index == 0 else frame.add_paragraph()
        p.text = line
        p.font.name, p.font.size, p.font.bold = "Arial", Pt(size), bold
        p.font.color.rgb = RGBColor.from_string(color)
        p.space_after = Pt(17)
    return box


def native_table(slide, rows, widths, y=2, size=23):
    shape = slide.shapes.add_table(len(rows), len(rows[0]), Inches(.7), Inches(y),
                                   Inches(sum(widths)), Inches(.7 * len(rows)))
    for col, width in zip(shape.table.columns, widths):
        col.width = Inches(width)
    for i, row in enumerate(rows):
        for j, value in enumerate(row):
            cell = shape.table.cell(i, j)
            cell.text = str(value)
            cell.fill.solid()
            cell.fill.fore_color.rgb = RGBColor.from_string(NAVY if i == 0 else "F1F5F8")
            cell.margin_left = cell.margin_right = Inches(.14)
            for p in cell.text_frame.paragraphs:
                p.font.name, p.font.size, p.font.bold = "Arial", Pt(size), i == 0
                p.font.color.rgb = RGBColor.from_string("FFFFFF" if i == 0 else NAVY)


def build_deck():
    presentation = Presentation()
    presentation.slide_width, presentation.slide_height = 12192000, 6858000
    final = json.loads((REPORTS / "final_evaluation.json").read_text())
    order = json.loads((REPORTS / "order_level_evaluation.json").read_text())
    item_test = next(x for x in final["results"] if x["partition"] == "test" and x["model"] == "frozen_depth_3_tree")
    order_test = next(x for x in order["results"] if x["partition"] == "test")
    assert item_test["items"] == 22778 and order_test["orders"] == 13151
    timings = []

    def slide(title, speaker, seconds, notes, source, subtitle=None):
        s = presentation.slides.add_slide(presentation.slide_layouts[6])
        text(s, title, .7, .55, 11.95, 1.05, 34, bold=True)
        if subtitle:
            text(s, subtitle, .7, 1.65, 11.9, .55, 21, GRAY)
        text(s, f"Team 4    {speaker}    {len(presentation.slides):02d}", .7, 7.03, 11.9, .25, 13, GRAY)
        s.notes_slide.notes_text_frame.text = (
            f"Planned speaker: {speaker}. Duration: {seconds} seconds.\n{notes}\n\nSources: {source}\n"
            "Integration draft: owner review and full live rehearsal are pending."
        )
        timings.append(seconds)
        return s

    s = slide("Late delivery risk at order placement", "Naw", 35,
        "Our user is an operations coordinator deciding which newly placed orders deserve attention. "
        "Late deliveries can undermine promised service and create follow-up work. We ask whether a small, "
        "early alert can help staff prioritize that work. We have not measured a financial benefit. "
        "I will introduce the problem and data. Param will explain the evidence and threshold. "
        "Abhiram will demonstrate the API, and Chaitanya will show the Streamlit workflow and close.",
        "README.md; Submission 3 shared deployment contract", "Team 4    December 10 2026    Integration draft")
    text(s, "Operations staff need an early watch list", .7, 2.7, 11.7, .8, 36, TEAL, True)
    text(s, "Problem and data      0:00–3:00\nModel and threshold   3:00–6:00\nFastAPI demonstration 6:00–9:00\nStreamlit and close    9:00–12:00", .7, 3.8, 11.9, 2.8, 25)

    s = slide("DataCo source and coverage", "Naw", 65,
        "We use the DataCo Smart Supply Chain dataset from Kaggle. It contains 180,519 order-item "
        "records across 65,752 unique orders from January 2015 through January 2018. A row is an item, "
        "so several rows can describe the same order. That distinction matters when we report results "
        "and when we split the data. All items from one order stay together. The 53 original fields "
        "include shipping mode, scheduled and actual shipping days, dates, product and financial details, "
        "customer attributes, geography and outcomes. The raw CSV is about 96 megabytes and contains "
        "direct identifiers, so it stays local. The project MIT license is separate from the dataset terms. "
        "An archive importer verifies a staged copy before publishing it and handles the known line-ending variation.",
        "docs/DATA_PREPROCESSING.md; docs/FINAL_MODEL_CONFIG.json; https://www.kaggle.com/datasets/shashwatwork/dataco-smart-supply-chain-for-big-data-analysis")
    text(s, "180,519 item rows\n65,752 unique orders\nJanuary 2015 through January 2018", .7, 2.05, 11.8, 2.7, 31)
    text(s, "53 fields covering shipping, orders, products, customers and outcomes\nLocal raw CSV with a verified checksum and separate dataset terms", .7, 5, 11.8, 1.5, 23, GRAY)

    s = slide("Cleaning and shipping-profile evidence", "Naw", 80,
        "Cleaning is deterministic. We normalize column names and dates, retain valid repeated order IDs, "
        "and remove exact duplicate rows only if they exist. The verified source has no exact duplicates. "
        "We remove the all-missing product description and direct customer email, password, names and street address. "
        "We retain other missing values so learned treatment can happen within training. Delivery status and actual "
        "shipping days reveal outcomes and cannot become early predictors. Our numerical and categorical EDA "
        "examined distributions and associations. The readable chart here shows validation late rates by shipping "
        "profile, with its own denominator. These rates explain why shipping profile dominates this simple model. "
        "They do not prove that a shipping mode causes lateness. Earlier EDA examined the full historical dataset, "
        "and the final test is already known. We therefore preserve the frozen model and need untouched future "
        "data for new decisions. Historical patterns and shipping mix may differ today. Param will now explain "
        "the frozen tree and what the alert captures and misses.",
        "docs/DATA_PREPROCESSING.md; docs/FEATURE_POLICY.md; reports/final_evaluation.json /profile_diagnostics", "Observed late rate on 39,496 validation items")
    data = CategoryChartData()
    profiles = {r["shipping_mode"]: r for r in final["profile_diagnostics"] if r["partition"] == "validation"}
    names = ["First Class", "Second Class", "Same Day", "Standard Class"]
    data.categories = names
    data.add_series("Late rate", [profiles[n]["late_rate"] for n in names])
    chart = s.shapes.add_chart(XL_CHART_TYPE.BAR_CLUSTERED, Inches(.7), Inches(2.45), Inches(7.4), Inches(3.8), data).chart
    chart.has_legend = False
    chart.category_axis.tick_labels.font.name = "Arial"
    chart.category_axis.tick_labels.font.size = Pt(19)
    chart.value_axis.minimum_scale, chart.value_axis.maximum_scale = 0, 1
    chart.value_axis.tick_labels.number_format = "0%"
    chart.value_axis.tick_labels.font.name = "Arial"
    chart.value_axis.tick_labels.font.size = Pt(17)
    chart.value_axis.major_tick_mark = XL_TICK_MARK.NONE
    plot = chart.plots[0]
    plot.has_data_labels = True
    plot.data_labels.position = XL_LABEL_POSITION.OUTSIDE_END
    plot.data_labels.number_format = "0.0%"
    plot.data_labels.font.name, plot.data_labels.font.size = "Arial", Pt(18)
    chart.series[0].format.fill.solid()
    chart.series[0].format.fill.fore_color.rgb = RGBColor.from_string(TEAL)
    text(s, "Direct identifiers removed\nWhole orders stay together\nOutcome fields excluded", 8.45, 2.6, 4.1, 3.4, 23)
    text(s, "Historical associations and full-data EDA limit generalization", .7, 6.45, 12, .45, 20, GRAY)

    s = slide("Frozen model and chronological evaluation", "Param", 60,
        "The demonstration preserves the Submission 2 depth-3 tree and 0.50 threshold. Fit uses training only. "
        "Approved features are scheduled days followed by shipping mode. No order crosses a partition. "
        "The two inputs map to four profiles and four scores. Param's PR #22 also compares a profile lookup "
        "and order-hour candidate on validation. It remains a separate experiment pending review. "
        "No new final-test scoring or selection is performed for this deck.",
        "docs/FINAL_MODEL_CONFIG.json; docs/MODEL_INTERPRETATION.md; PR #22 at 5ce1961")
    native_table(s, [["Partition", "Items", "Unique orders"], ["Training", "118,245", "39,451"], ["Validation", "39,496", "13,150"], ["Final test", "22,778", "13,151"]], [5.2, 3.3, 3.4])
    text(s, "Two approved inputs    Four shipping profiles    Threshold 0.50\nFinal-test evidence remains archived and cannot guide new decisions", .7, 5.4, 12, 1.3, 24)

    s = slide("Archived final-test results", "Param", 60,
        "Item-level AP is 0.749683 against the always-late reference 0.548336 on 22,778 items. "
        "The separate order supplement counts 13,151 unique orders once. At 0.50 there are 5,743 "
        "missed late items and 1,223 false item alerts. Unique-order counts are 3,345 misses and 698 "
        "false alerts. High precision supports prioritization, while recall limits coverage. "
        "Do not attach the item-level always-late AP to a unique-order comparison.",
        "reports/final_evaluation.json /results test; reports/order_level_evaluation.json /results test", "Frozen tree at 0.50, July 2017 through January 2018")
    native_table(s, [["Unit", "Count", "Precision", "Recall"], ["Order item", "22,778", "84.65%", "54.02%"], ["Unique order", "13,151", "84.76%", "53.72%"]], [4.1, 2.3, 2.8, 2.7], y=2.5)
    text(s, "Item-level average precision\nFrozen tree 0.749683    Always late 0.548336", .7, 5.3, 12, 1.3, 27, TEAL)

    s = slide("Threshold choice changes workload", "Param", 60,
        "These policies use 39,496 validation items. Adding Same Day catches more late items but increases "
        "workload and false alarms. The scores are tied within each profile, so alerts increase in steps. "
        "We preserve 0.50 for the demonstration. A new operating threshold needs an agreed alert budget, "
        "the cost of misses and false alerts, and new untouched evaluation data. Hand off to Abhiram at 6:00.",
        "reports/validation_alert_policies.csv, depth_3_tree P1 to P4", "39,496 validation items, never a new final-test estimate")
    native_table(s, [["Profiles alerted", "Alert rate", "Precision", "Recall"], ["First Class", "15.4%", "94.7%", "26.9%"], ["First + Second", "34.4%", "84.2%", "53.1%"], ["+ Same Day", "39.5%", "79.4%", "57.6%"], ["All profiles", "100%", "54.5%", "100%"]], [4.7, 2.4, 2.4, 2.4], y=2.4, size=22)
    text(s, "The 0.50 rule has no approved intervention budget behind it", .7, 6.3, 12, .5, 24, TEAL)

    s = slide("FastAPI prediction contract", "Abhiram", 45,
        "Owner implementation and contributed slides remain pending. Confirm these routes against the "
        "reviewed service before presenting. One request entry is an order shipping profile. The service "
        "must use the same trusted local artifact for individual and batch requests, validate exact pairs, "
        "and return no rejected raw values in errors.", "Submission 3 shared deployment contract")
    text(s, "GET /health\nPOST /predict\nPOST /predict/batch", .7, 2.05, 5.4, 3, 31, TEAL)
    text(s, "One order profile per entry\nExact shipping mode and scheduled-day pairs\nBatch size from 1 to 500\nProbability, alert, model version and threshold", 6.2, 2.1, 6.1, 3.8, 25)
    text(s, "Same Day / 0     First Class / 1     Second Class / 2     Standard Class / 4", .7, 6.2, 12, .6, 21)

    s = slide("Live API demonstration", "Abhiram", 135,
        "Run after the service owner PR is integrated. Launch with uvicorn src.prediction_api:app --host "
        "127.0.0.1 --port 8000. Open http://127.0.0.1:8000/docs. Show /health ready, frozen-tree-v1, 0.5. "
        "Send First Class / 1 and show probability approximately 0.95630510 and alert true. Send the "
        "five synthetic profiles from examples/submission3_shipping_profiles.csv as a batch items array. "
        "Confirm five outputs, three alerts, order preserved, and repeated First Class outputs equal. "
        "Show that First Class / 4 returns 422 for the entire request. Do not use customer rows. "
        "If live verification is still unavailable, explain that limitation instead of implying success. "
        "Hand off to Chaitanya at 9:00.", "docs/SUBMISSION3_DEMO.md; reports/final_evaluation.json /profile_diagnostics; shared contract")
    text(s, "1   Confirm service readiness\n2   Score First Class with one scheduled day\n3   Score five synthetic entries, including a repeat\n4   Reject an invalid shipping profile", .7, 2.1, 11.9, 3.8, 29)
    text(s, "http://127.0.0.1:8000/docs", .7, 6.2, 12, .6, 29, TEAL)

    s = slide("Streamlit individual prediction", "Chaitanya", 90,
        "Use Chaitanya's merged PR #21 app. Start streamlit run app/streamlit_app.py --server.address "
        "127.0.0.1 and open http://127.0.0.1:8501. Choose First Class and Predict late risk. "
        "Compare 95.6% displayed risk, alert, threshold, and model version to the API. Explain that the "
        "UI rounds the probability. The prior browser smoke test used a temporary API fixture, not the "
        "final repository service. Repeat this with Abhiram's integrated service before class.",
        "app/streamlit_app.py; docs/SUBMISSION3_DEMO.md, PR #21")
    text(s, "Select First Class\nPredict late risk\nCompare the UI result with the API", .7, 2.15, 11.9, 2.7, 31)
    text(s, "Same fitted model    Same threshold    Synthetic order profile", .7, 5.7, 12, .7, 25, TEAL)

    s = slide("Streamlit batch prediction", "Chaitanya", 60,
        "Switch to Batch CSV and upload examples/submission3_shipping_profiles.csv. Show five rows "
        "and three alerts. Download the CSV and verify original order and the repeated First Class row. "
        "Headers begin shipping_mode and days_for_shipment_scheduled, followed by probability, alert, "
        "model version, threshold. Show the mismatch validation error and check stale results clear. "
        "If time permits, stop the API and demonstrate the UI connection error, then restart.",
        "examples/submission3_shipping_profiles.csv; app/streamlit_app.py; docs/SUBMISSION3_DEMO.md")
    text(s, "Upload the synthetic CSV\nCheck five predictions and the repeated input\nDownload results and confirm row order\nShow a mismatched-profile error", .7, 2.05, 11.9, 3.8, 29)
    text(s, "One shared prediction service supports both demo modes", .7, 6.1, 12, .6, 26, TEAL)

    s = slide("Operational use and limitations", "Chaitanya", 30,
        "Close by recommending a monitored prioritization pilot. The historical data and shipping-profile "
        "concentration limit generalization. Roughly 46% of late orders remain missed. Standard Class "
        "accounts for 90.5% of missed late validation items. We need stakeholder costs, approved new inputs, "
        "and untouched evaluation data before changing the alert. End at 12:00 and invite five minutes "
        "of questions. All four teammates should participate.",
        "docs/CALIBRATION_ERROR_ANALYSIS.md; docs/ORDER_LEVEL_EVALUATION.md; docs/FEATURE_POLICY.md")
    text(s, "Use alerts to prioritize staff attention\nKeep a process for unalerted orders\nMonitor profile mix and late rates\nValidate changes on untouched future data", .7, 2.1, 11.9, 3.7, 29)
    text(s, "Historical data    Four risk scores    About 46% of late orders missed", .7, 6.15, 12, .6, 23, TEAL)
    assert sum(timings) == 720
    presentation.save(REPORTS / "submission3_presentation.pptx")
    print(f"Deck: {len(presentation.slides)} slides, {sum(timings)} planned seconds")


if __name__ == "__main__":
    build_report()
    build_deck()
