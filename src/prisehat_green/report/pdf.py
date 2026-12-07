"""Generate Prisehat Green Space Assessment PDF reports."""

from datetime import datetime
from io import BytesIO
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import cv2
import numpy as np
from reportlab.lib.colors import HexColor
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import Image as RLImage, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle


def _rgb_jpeg(rgb: np.ndarray, quality: int = 86, max_side: int = 960) -> bytes:
    """Encode an RGB image to JPEG bytes for report embedding."""
    if rgb.ndim == 2:
        rgb = np.repeat(rgb[..., None], 3, axis=2).clip(0, 255).astype(np.uint8)
    h, w = rgb.shape[:2]
    if max(h, w) > max_side:
        scale = max_side / max(h, w)
        rgb = cv2.resize(rgb, (max(1, round(w * scale)), max(1, round(h * scale))), interpolation=cv2.INTER_AREA)
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    ok, encoded = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise RuntimeError("Could not encode report image")
    return encoded.tobytes()


def build_pdf(
    result: dict[str, Any],
    original: np.ndarray,
    overlay: np.ndarray,
    heatmap: np.ndarray,
    output_path: str | Path,
    multiclass: np.ndarray | None = None,
    class_legend: np.ndarray | None = None,
    heatmap_legend: np.ndarray | None = None,
    instances: np.ndarray | None = None,
    confidence: np.ndarray | None = None,
    non_vegetation: np.ndarray | None = None,
) -> bytes:
    """Build a 2-page PDF report with segmentation visuals, scientific metrics, and limitations."""
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    doc = SimpleDocTemplate(
        str(output), pagesize=A4, rightMargin=14 * mm, leftMargin=14 * mm,
        topMargin=12 * mm, bottomMargin=12 * mm,
    )
    styles = getSampleStyleSheet()
    title = ParagraphStyle("TitleGreen", parent=styles["Title"], textColor=HexColor("#1B5E20"), fontSize=18)
    normal = styles["BodyText"]
    small = ParagraphStyle("Small", parent=normal, fontSize=8, leading=10)
    story: list[Any] = [
        Paragraph("Prisehat Green Space Assessment", title),
        Paragraph("Powered by Prisehat Pulse · Vegetation Intelligence Platform", styles["Heading4"]),
        Spacer(1, 3 * mm),
    ]
    location = result.get("location", {})
    now = datetime.now(ZoneInfo("Asia/Kolkata"))
    method = result["method"]
    info = [
        ["Report ID", result["analysis_id"]],
        ["Reference", result.get("external_ref") or "-"],
        ["Date and time", now.strftime("%d %b %Y %H:%M IST")],
        ["Ward / Location", f"{location.get('ward') or '-'} ({location.get('latitude', '-')}, {location.get('longitude', '-')})"],
        ["Location source", location.get("location_source") or location.get("source") or "not set"],
        ["Image size", f"{result['image']['processed_width']} x {result['image']['processed_height']} px"],
        ["Method / Version", f"{method['label']} ({method.get('model_version', '-')})"],
        ["Processing time", f"{result.get('processing_time_ms', '-')} ms"],
    ]
    table = Table(info, colWidths=[42 * mm, 130 * mm])
    table.setStyle(TableStyle([
        ("FONTNAME", (0, 0), (-1, -1), "Helvetica"),
        ("FONTSIZE", (0, 0), (-1, -1), 8.5),
        ("BACKGROUND", (0, 0), (0, -1), HexColor("#E8F5E9")),
        ("GRID", (0, 0), (-1, -1), 0.25, HexColor("#A5D6A7")),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
    ]))
    story.append(table)
    story.append(Spacer(1, 3 * mm))

    max_width = 82 * mm

    def embedded(rgb: np.ndarray) -> RLImage:
        height, width = rgb.shape[:2]
        display_height = min(58 * mm, max_width * height / max(1, width))
        display_width = display_height * width / max(1, height)
        return RLImage(BytesIO(_rgb_jpeg(rgb)), width=display_width, height=display_height)

    image_rows: list[list[Any]] = [
        [embedded(original), embedded(overlay)],
        [Paragraph("Original image", small), Paragraph("Transparent vegetation overlay", small)],
    ]
    if multiclass is not None:
        image_rows.extend([
            [embedded(multiclass), embedded(instances) if instances is not None else (embedded(class_legend) if class_legend is not None else Paragraph("", small))],
            [Paragraph("Semantic vegetation segmentation", small),
             Paragraph("Instance / canopy region map" if instances is not None else "Class legend", small)],
        ])
    images = Table(image_rows, colWidths=[86 * mm, 86 * mm])
    images.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "TOP")]))
    story.append(images)
    story.append(Spacer(1, 3 * mm))

    metrics = result["metrics"]
    density = metrics["density_pct"]
    structure = result.get("structure", {})
    health = result.get("health", {})
    env = result.get("environmental", {})

    area_row = (
        ["Area", f"{metrics.get('green_area_m2', '-')} m2 green / {metrics.get('total_area_m2', '-')} m2 total"]
        if "green_area_m2" in metrics
        else ["Area", "Scale not calibrated for unreferenced RGB photo"]
    )
    rows = [
        ["Vegetation coverage", f"{metrics['coverage_pct']}% ({metrics['green_pixels']:,} / {metrics['valid_pixels']:,} valid px)"],
        ["Non-vegetation", f"{metrics.get('non_vegetation_coverage_pct', round(100.0 - metrics['coverage_pct'], 1))}%"],
        ["Green Score", f"{result['score']['value']} / 100 ({result['score']['label']})"],
        ["Density (within veg)", f"Sparse {density['sparse']}% | Moderate {density['moderate']}% | Dense {density['dense']}%"],
        area_row,
    ]
    if structure:
        rows.append([
            "Structure (patches)",
            f"{structure.get('instance_count', 0)} regions / {structure.get('patch_count', 0)} patches | "
            f"Fragmentation {structure.get('fragmentation_index', 0)} | Connectivity {structure.get('patch_connectivity_pct', 0)}%",
        ])
    if health and "chlorophyll_proxy_score" in health:
        rows.append([
            "Health proxy (RGB est.)",
            f"Greenness proxy {health['chlorophyll_proxy_score']}/100 | Yellowing {health['yellowing_stress_pct_of_veg']}% | Dry {health['dry_senescent_pct_of_veg']}%",
        ])
    if env and env.get("status") != "unavailable":
        rows.append([
            "Environment (RGB est.)",
            f"Built-up {env.get('built_up_pavement_pct')}% | Soil {env.get('bare_soil_pct')}% | "
            f"Water {env.get('water_pct')}% | Shadow {env.get('shadow_pct')}%",
        ])

    metric_table = Table(rows, colWidths=[42 * mm, 130 * mm])
    metric_table.setStyle(TableStyle([
        ("FONTNAME", (0, 0), (-1, -1), "Helvetica"),
        ("FONTSIZE", (0, 0), (-1, -1), 8.5),
        ("BACKGROUND", (0, 0), (0, -1), HexColor("#E8F5E9")),
        ("GRID", (0, 0), (-1, -1), 0.25, HexColor("#A5D6A7")),
    ]))
    story.append(metric_table)
    story.append(Spacer(1, 3 * mm))

    score = result["score"]["value"]
    label = result["score"]["label"]
    score_colour = {"Low": "#D32F2F", "Moderate": "#F9A825", "Good": "#66BB6A", "High": "#00C853"}[label]
    bar = Table([["", ""]], colWidths=[max(1.0, (score / 100) * 172) * mm, max(0.0, ((100 - score) / 100) * 172) * mm], rowHeights=[5 * mm])
    bar.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (0, 0), HexColor(score_colour)),
        ("BACKGROUND", (1, 0), (1, 0), HexColor("#EEEEEE")),
        ("BOX", (0, 0), (-1, -1), 0.5, HexColor("#888888")),
    ]))
    story.append(Paragraph(f"Green Score: {score} — {label}", styles["Heading4"]))
    story.append(bar)

    story.append(PageBreak())
    story.append(Paragraph(
        "Spectral / Probability & Confidence Maps",
        styles["Heading3"],
    ))
    page2_rows: list[list[Any]] = [
        [embedded(heatmap), embedded(confidence) if confidence is not None else Paragraph("", small)],
        [Paragraph("Green probability / index heatmap", small),
         Paragraph("Per-pixel segmentation confidence" if confidence is not None else "", small)],
    ]
    if non_vegetation is not None:
        page2_rows.extend([
            [embedded(non_vegetation), embedded(class_legend) if class_legend is not None else Paragraph("", small)],
            [Paragraph("Non-vegetation surface estimate", small), Paragraph("Semantic class legend", small)],
        ])
    p2_table = Table(page2_rows, colWidths=[86 * mm, 86 * mm])
    p2_table.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "TOP")]))
    story.append(p2_table)
    if heatmap_legend is not None:
        story.append(Spacer(1, 2 * mm))
        story.append(embedded(heatmap_legend))

    insights = result.get("insights", {})
    if insights.get("summary"):
        story.append(Spacer(1, 3 * mm))
        story.append(Paragraph(f"<b>Automated Insights:</b> {insights['summary']}", small))

    if method["is_true_ndvi"]:
        method_text = "Calculated with true NDVI using near-infrared and red bands."
    else:
        method_text = (
            "Estimated with RGB superpixel/spectral proxy segmentation. "
            "True NDVI and biochemical plant health require near-infrared (NIR) bands."
        )
    story.append(Spacer(1, 3 * mm))
    story.append(Table([[Paragraph(f"<b>Method & Scientific Limitations:</b> {method['label']}<br/>{method_text}", small)]],
                       colWidths=[172 * mm], style=[
                           ("BACKGROUND", (0, 0), (-1, -1), HexColor("#F1F8E9")),
                           ("BOX", (0, 0), (-1, -1), 0.5, HexColor("#A5D6A7")),
                           ("LEFTPADDING", (0, 0), (-1, -1), 8),
                           ("RIGHTPADDING", (0, 0), (-1, -1), 8),
                       ]))
    limitations = (
        "Limitations: RGB estimation can confuse painted green surfaces, artificial turf, green nets/tarpaulins, "
        "and algae with vegetation. Segmented region counts represent visual canopy patches, not biological plant counts."
    )
    story.append(Spacer(1, 2 * mm))
    story.append(Paragraph(limitations, small))

    def footer(canvas: Any, document: Any) -> None:
        canvas.saveState()
        canvas.setFont("Helvetica", 8)
        canvas.drawString(14 * mm, 8 * mm, f"Generated {now.strftime('%Y-%m-%d %H:%M:%S IST')}")
        canvas.drawRightString(196 * mm, 8 * mm, f"Page {document.page}")
        canvas.restoreState()

    doc.build(story, onFirstPage=footer, onLaterPages=footer)
    return output.read_bytes()
