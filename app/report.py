from pathlib import Path
from xml.sax.saxutils import escape

from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle


LABELS = {
    "changed": "Изменился смысл", "rephrased": "Переформулировано", "moved": "Перенесено",
    "left_only": "Только слева", "right_only": "Только справа",
    "uncertain": "Требует проверки", "same": "Совпадает",
}
TOPICS = {
    "deadline": "Сроки", "amount": "Суммы и величины", "owner": "Ответственные",
    "obligation": "Обязанности и запреты", "exception": "Условия и исключения", "other": "Прочее",
}


def make_pdf(report: dict, path: Path) -> None:
    fonts = Path("/usr/share/fonts/truetype/dejavu")
    if "DocCompare" not in pdfmetrics.getRegisteredFontNames():
        pdfmetrics.registerFont(TTFont("DocCompare", str(fonts / "DejaVuSans.ttf")))
        pdfmetrics.registerFont(TTFont("DocCompareBold", str(fonts / "DejaVuSans-Bold.ttf")))
    ink, muted, line = map(colors.HexColor, ("#25251f", "#52584e", "#d8dcd0"))
    body = ParagraphStyle("Body", fontName="DocCompare", fontSize=9, leading=14,
                          textColor=ink, alignment=TA_LEFT, spaceAfter=5, splitLongWords=True)
    caption = ParagraphStyle("Caption", parent=body, fontSize=8, leading=12, textColor=muted, spaceAfter=4)
    title = ParagraphStyle("Title", parent=body, fontName="DocCompareBold",
                           fontSize=23, leading=30, spaceAfter=11)
    heading = ParagraphStyle("Heading", parent=body, fontName="DocCompareBold",
                             fontSize=11, leading=16, spaceBefore=10, keepWithNext=True)
    content = [Paragraph("Сравнение документов", title)]

    def para(text: str, style=body) -> Paragraph:
        return Paragraph(escape(text), style)

    for key, side in (("left", "Слева"), ("right", "Справа")):
        document = report[key]
        content.append(para(f"{side} · {document['name']} · {document['pages']} стр.", caption))
        if document["unreadable"]:
            pages = ", ".join(map(str, document["unreadable"]))
            content.append(para(f"Неполное извлечение текста, страницы {pages}."))
    summary = "  ·  ".join(f"{LABELS[key]} {number}" for key, number in report["counts"].items() if number)
    content.append(para(summary or "Нет текста для сопоставления."))
    ordered = sorted(report["findings"], key=lambda item: list(LABELS).index(item["kind"]))
    for item in ordered:
        label = LABELS[item["kind"]]
        if item["moved"] and item["kind"] != "moved":
            label += " · перенесено"
        content.append(para(label, heading))
        if item["topics"]:
            content.append(para(" · ".join(TOPICS[topic] for topic in item["topics"]), caption))
        if item["explanation"]:
            content.append(para(item["explanation"]))
        if item.get("checks"):
            content.append(para("Проверить · " + " · ".join(item["checks"]), caption))
        columns = []
        for key, side in (("left", "Слева"), ("right", "Справа")):
            citations = [block for block in (item[key], *item.get("related_" + key, ())) if block]
            lines = []
            for block in citations:
                location = f"{side} · стр. {block['page']}" + (" · OCR" if block["ocr"] else "")
                if block["label"]:
                    location += " · " + block["label"]
                lines.extend([para(location, caption), para(block["text"])])
            columns.append(lines or [para(side, caption), para("—")])
        table = Table([columns], colWidths=[(A4[0] - 84) / 2] * 2)
        table.setStyle(TableStyle([
            ("VALIGN", (0, 0), (-1, -1), "TOP"), ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#f3f5ef")),
            ("LINEBEFORE", (1, 0), (1, 0), .5, line), ("LEFTPADDING", (0, 0), (-1, -1), 10),
            ("RIGHTPADDING", (0, 0), (-1, -1), 10), ("TOPPADDING", (0, 0), (-1, -1), 7),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
        ]))
        content.extend([table, Spacer(1, 6)])

    def footer(canvas, doc):
        canvas.setStrokeColor(line)
        canvas.line(42, 40, A4[0] - 42, 40)
        canvas.setFont("DocCompare", 8)
        canvas.setFillColor(muted)
        canvas.drawString(42, 27, "Сравнение документов")
        canvas.drawRightString(A4[0] - 42, 27, str(doc.page))

    SimpleDocTemplate(str(path), pagesize=A4, leftMargin=42, rightMargin=42, topMargin=38,
                      bottomMargin=52, title="Сравнение документов",
                      author="Сравнение документов").build(content, onFirstPage=footer, onLaterPages=footer)
