"""Report generation service: CSV exports and ReportLab PDF executive & research reports."""

from datetime import datetime, timezone
from pathlib import Path
from typing import Any
import io

import pandas as pd
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle


def generate_executive_pdf_report(
    summary_data: dict[str, Any],
    churn_models: list[dict[str, Any]],
    uplift_models: list[dict[str, Any]],
    segment_summary: list[dict[str, Any]],
    policy_comparison: dict[str, Any],
    output_path: str | Path | None = None,
) -> bytes:
    """Generate a structured research & executive PDF report using ReportLab."""
    buffer = io.BytesIO()
    doc = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        rightMargin=1.8 * cm,
        leftMargin=1.8 * cm,
        topMargin=1.8 * cm,
        bottomMargin=1.8 * cm,
        title="Customer Churn Prediction & Causal Retention Optimization Report",
    )
    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "ReportTitle",
        parent=styles["Heading1"],
        fontSize=17,
        leading=22,
        textColor=colors.HexColor("#0F172A"),
        spaceAfter=6,
    )
    h2_style = ParagraphStyle(
        "SectionH2",
        parent=styles["Heading2"],
        fontSize=12.5,
        leading=16,
        textColor=colors.HexColor("#1E3A8A"),
        spaceBefore=12,
        spaceAfter=6,
    )
    body_style = ParagraphStyle(
        "Body",
        parent=styles["BodyText"],
        fontSize=9.5,
        leading=13.5,
        textColor=colors.HexColor("#334155"),
        spaceAfter=6,
    )

    elements: list[Any] = []
    ts = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    elements.append(Paragraph("Customer Churn Prediction & Causal Retention Optimization", title_style))
    elements.append(Paragraph(f"Orange Belgium Telecom Uplift Benchmark Report | Generated {ts}", body_style))
    elements.append(Spacer(1, 8))

    # 1. Dataset & Causal Overview
    elements.append(Paragraph("1. Dataset & Causal Estimand Summary", h2_style))
    ds_rows = [
        ["Metric", "Observed Value"],
        ["Total Customers", f"{summary_data.get('total_customers', 0):,}"],
        ["Overall Churn Rate (y=1)", f"{summary_data.get('churn_rate', 0.0)*100:.2f}%"],
        ["Treatment Assignment Rate (t=1)", f"{summary_data.get('treatment_rate', 0.0)*100:.2f}%"],
        ["Causal Forest ATE (Retention Uplift)", f"{summary_data.get('ate_uplift', 0.0)*100:+.3f} pp"],
        ["Estimated Persuadables", f"{summary_data.get('persuadables_count', 0):,}"],
    ]
    elements.append(_styled_table(ds_rows, [8.5 * cm, 8.5 * cm]))
    elements.append(Spacer(1, 8))

    # 2. Conventional Churn Model Comparison
    elements.append(Paragraph("2. Conventional Churn Prediction Benchmark (Untouched Test Set)", h2_style))
    churn_rows = [["Model", "ROC-AUC", "PR-AUC", "F1-Score", "Brier", "ECE"]]
    for m in churn_models:
        churn_rows.append([
            str(m.get("display_name", m.get("model_name", ""))),
            f"{m.get('roc_auc', 0.0):.4f}",
            f"{m.get('pr_auc', 0.0):.4f}",
            f"{m.get('f1_score', 0.0):.4f}",
            f"{m.get('brier_score', 0.0):.4f}",
            f"{m.get('ece', 0.0):.4f}",
        ])
    elements.append(_styled_table(churn_rows, [5.0 * cm, 2.4 * cm, 2.4 * cm, 2.4 * cm, 2.4 * cm, 2.4 * cm]))
    elements.append(Spacer(1, 8))

    # 3. Uplift & Causal Models
    elements.append(Paragraph("3. Uplift & Causal Model Evaluation (Untouched Test Set)", h2_style))
    uplift_rows = [["Model", "Qini Coeff", "AUUC", "Uplift@10%", "Uplift@20%", "DR Policy Val"]]
    for m in uplift_models:
        uplift_rows.append([
            str(m.get("display_name", m.get("model_name", ""))),
            f"{m.get('qini_coefficient', 0.0):.5f}",
            f"{m.get('auuc', 0.0):.4f}",
            f"{(m.get('uplift_at_10') or 0.0)*100:+.2f}%",
            f"{(m.get('uplift_at_20') or 0.0)*100:+.2f}%",
            f"{(m.get('dr_policy_value') or 0.0)*100:.2f}%",
        ])
    elements.append(_styled_table(uplift_rows, [4.8 * cm, 2.5 * cm, 2.3 * cm, 2.4 * cm, 2.4 * cm, 2.6 * cm]))
    elements.append(Spacer(1, 8))

    # 4. Customer Segmentation
    elements.append(Paragraph("4. Causal Customer Segmentation", h2_style))
    seg_rows = [["Segment", "Customers", "Share", "Avg Churn Risk", "Avg Retention Uplift"]]
    for s in segment_summary:
        seg_rows.append([
            str(s.get("segment", "")),
            f"{s.get('count', 0):,}",
            f"{s.get('share', 0.0)*100:.1f}%",
            f"{s.get('avg_churn_prob', 0.0)*100:.2f}%",
            f"{s.get('avg_retention_uplift', 0.0)*100:+.3f} pp",
        ])
    elements.append(_styled_table(seg_rows, [4.2 * cm, 2.8 * cm, 2.5 * cm, 3.5 * cm, 4.0 * cm]))
    elements.append(Spacer(1, 8))

    # 5. Targeting Policy Comparison (Simulated Business Layer)
    elements.append(Paragraph("5. Retention Policy Comparison (Configurable Business Simulation)", h2_style))
    policies = policy_comparison.get("policies", {})
    pol_rows = [["Strategy", "Targeted", "Cost", "Sim. Inc. Retained", "Sim. Net Value", "DR Gain vs None"]]
    for key in ["causal_uplift", "churn_risk", "random"]:
        if key in policies:
            p = policies[key]
            pol_rows.append([
                key.replace("_", " ").title(),
                f"{p.get('targeted_customers', 0):,}",
                f"${p.get('campaign_cost', 0.0):,.0f}",
                f"{p.get('simulated_incremental_retained', 0.0):.2f}",
                f"${p.get('simulated_net_business_value', 0.0):,.0f}",
                f"{p.get('dr_gain_over_treat_none', 0.0)*100:+.3f} pp",
            ])
    elements.append(_styled_table(pol_rows, [3.6 * cm, 2.2 * cm, 2.3 * cm, 3.0 * cm, 3.0 * cm, 2.9 * cm]))
    elements.append(Spacer(1, 8))

    elements.append(
        Paragraph(
            "<b>Methodological Note & Limitations:</b> The Orange Belgium dataset records a single binary retention "
            "call assignment (t in {0,1}) and 2-month churn outcome (y in {0,1}) over anonymized PC and FACTOR features "
            "(CC BY-NC-ND 4.0). Economic figures (LTV, offer cost, ROI) represent configurable business simulations; "
            "high churn ROC-AUC does not imply causal treatment effectiveness.",
            body_style,
        )
    )

    doc.build(elements)
    pdf_bytes = buffer.getvalue()
    if output_path is not None:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(pdf_bytes)
    return pdf_bytes


def _styled_table(rows: list[list[str]], col_widths: list[float]) -> Table:
    tbl = Table(rows, colWidths=col_widths)
    tbl.setStyle(
        TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1E293B")),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
            ("FONTSIZE", (0, 0), (-1, -1), 8.5),
            ("ALIGN", (1, 0), (-1, -1), "RIGHT"),
            ("ALIGN", (0, 0), (0, -1), "LEFT"),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F8FAFC")]),
            ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#CBD5E1")),
            ("TOPPADDING", (0, 0), (-1, -1), 5),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
        ])
    )
    return tbl


def dataframe_to_csv_bytes(df: pd.DataFrame) -> bytes:
    """Serialize DataFrame cleanly to UTF-8 CSV bytes."""
    return df.to_csv(index=False).encode("utf-8")
