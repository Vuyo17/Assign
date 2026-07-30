"""
Typesetting helpers for the PDF report (ReportLab Platypus).

Kept separate from ``make_report.py`` so that the report script contains only
content, and every number in it is pulled from the results files rather than
typed by hand.
"""

from __future__ import annotations

from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.enums import TA_JUSTIFY, TA_LEFT, TA_RIGHT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import (Image, KeepTogether, Paragraph, Spacer, Table,
                                TableStyle)
from reportlab.platypus.flowables import HRFlowable

PAGE = A4
MARGIN = 18 * mm
CONTENT_WIDTH = PAGE[0] - 2 * MARGIN

INK = colors.HexColor("#0b0b0b")
INK_SECONDARY = colors.HexColor("#52514e")
MUTED = colors.HexColor("#898781")
GRID = colors.HexColor("#e1e0d9")
ACCENT = colors.HexColor("#2a78d6")
BAND = colors.HexColor("#f4f4f1")

_ss = getSampleStyleSheet()

STYLES = {
    "title": ParagraphStyle("title", parent=_ss["Title"], fontName="Helvetica-Bold",
                            fontSize=19, leading=23, textColor=INK,
                            alignment=TA_LEFT, spaceAfter=2),
    "subtitle": ParagraphStyle("subtitle", parent=_ss["Normal"],
                               fontName="Helvetica", fontSize=11, leading=15,
                               textColor=INK_SECONDARY, spaceAfter=10),
    # keepWithNext stops a heading from being orphaned at the foot of a page.
    "h1": ParagraphStyle("h1", parent=_ss["Heading1"], fontName="Helvetica-Bold",
                         fontSize=13, leading=16, textColor=INK,
                         spaceBefore=14, spaceAfter=5, keepWithNext=1),
    "h2": ParagraphStyle("h2", parent=_ss["Heading2"], fontName="Helvetica-Bold",
                         fontSize=10.5, leading=13, textColor=INK,
                         spaceBefore=10, spaceAfter=4, keepWithNext=1),
    "body": ParagraphStyle("body", parent=_ss["BodyText"], fontName="Helvetica",
                           fontSize=9.3, leading=13.2, textColor=INK,
                           alignment=TA_JUSTIFY, spaceAfter=6),
    "bullet": ParagraphStyle("bullet", parent=_ss["BodyText"], fontName="Helvetica",
                             fontSize=9.3, leading=13.2, textColor=INK,
                             alignment=TA_JUSTIFY, leftIndent=11,
                             bulletIndent=2, spaceAfter=3),
    "caption": ParagraphStyle("caption", parent=_ss["Normal"], fontName="Helvetica",
                              fontSize=8.2, leading=11, textColor=INK_SECONDARY,
                              spaceBefore=3, spaceAfter=10),
    "code": ParagraphStyle("code", parent=_ss["Normal"], fontName="Courier",
                           fontSize=8, leading=11, textColor=INK_SECONDARY,
                           leftIndent=8, spaceAfter=6),
}


LR_FMT = {0.0005: "0.0005", 0.001: "0.001", 0.005: "0.005", 0.01: "0.01"}


def fmt_lr(v) -> str:
    """Learning rates printed as written in the brief, not in float repr."""
    return LR_FMT.get(round(float(v), 6), f"{float(v):g}")


def P(text: str, style: str = "body") -> Paragraph:
    return Paragraph(text, STYLES[style])


def H1(text: str):
    return KeepTogether([Paragraph(text, STYLES["h1"]),
                         HRFlowable(width="100%", thickness=0.7, color=GRID,
                                    spaceBefore=1, spaceAfter=5)])


def H2(text: str) -> Paragraph:
    return Paragraph(text, STYLES["h2"])


def bullets(items: list[str]) -> list:
    return [Paragraph(t, STYLES["bullet"], bulletText="•") for t in items]


def figure(path: Path, caption: str, width: float = CONTENT_WIDTH,
           max_height: float = 190 * mm) -> KeepTogether:
    """Place a PNG scaled to ``width`` (capped at ``max_height``) with a caption."""
    from PIL import Image as PILImage  # optional; fall back to a fixed ratio

    try:
        with PILImage.open(path) as im:
            ratio = im.height / im.width
    except Exception:
        ratio = 0.5

    h = width * ratio
    w = width
    if h > max_height:
        w = max_height / ratio
        h = max_height
    return KeepTogether([Image(str(path), width=w, height=h),
                         Paragraph(caption, STYLES["caption"])])


def table(header: list[str], rows: list[list[str]], caption: str,
          col_widths: list[float] | None = None,
          align_right_from: int = 1,
          highlight_rows: list[int] | None = None) -> KeepTogether:
    """A hairline-ruled table with a banded header and optional highlighted rows
    (1-indexed into ``rows``)."""
    # Alignment has to live on the Paragraph, not on the TableStyle: a
    # Paragraph fills its cell, so a TableStyle ALIGN has nothing to move.
    def _mk(name, bold, align):
        return ParagraphStyle(
            name, fontName="Helvetica-Bold" if bold else "Helvetica",
            fontSize=7.8, leading=9.6, textColor=INK, alignment=align)

    th_l, th_r = _mk("th", True, TA_LEFT), _mk("thr", True, TA_RIGHT)
    td_l, td_r = _mk("td", False, TA_LEFT), _mk("tdr", False, TA_RIGHT)

    def right(i: int) -> bool:
        return 0 <= align_right_from <= i

    data = [[Paragraph(h, th_r if right(i) else th_l)
             for i, h in enumerate(header)]]
    for r in rows:
        data.append([Paragraph(str(c), td_r if right(i) else td_l)
                     for i, c in enumerate(r)])

    t = Table(data, colWidths=col_widths, repeatRows=1, hAlign="LEFT")
    style = [
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 3),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
        ("LEFTPADDING", (0, 0), (-1, -1), 4),
        ("RIGHTPADDING", (0, 0), (-1, -1), 4),
        ("LINEBELOW", (0, 0), (-1, 0), 0.8, INK_SECONDARY),
        ("LINEBELOW", (0, 1), (-1, -2), 0.35, GRID),
        ("LINEBELOW", (0, -1), (-1, -1), 0.8, INK_SECONDARY),
    ]
    for i in range(1, len(data)):
        if i % 2 == 0:
            style.append(("BACKGROUND", (0, i), (-1, i), BAND))
    for i in (highlight_rows or []):
        style.append(("BACKGROUND", (0, i), (-1, i), colors.HexColor("#e4efff")))
        style.append(("LINEBEFORE", (0, i), (0, i), 2.0, ACCENT))
    t.setStyle(TableStyle(style))
    return KeepTogether([t, Paragraph(caption, STYLES["caption"])])


def spacer(h: float = 4) -> Spacer:
    return Spacer(1, h)


def page_furniture(canvas, doc) -> None:
    """Footer: page number + a running short title."""
    canvas.saveState()
    canvas.setFont("Helvetica", 7.5)
    canvas.setFillColor(MUTED)
    canvas.drawString(MARGIN, 11 * mm,
                      "CSC5025 Intelligent Systems - Assignment 1")
    canvas.drawRightString(PAGE[0] - MARGIN, 11 * mm, f"Page {doc.page}")
    canvas.setStrokeColor(GRID)
    canvas.setLineWidth(0.5)
    canvas.line(MARGIN, 14 * mm, PAGE[0] - MARGIN, 14 * mm)
    canvas.restoreState()
