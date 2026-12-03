from pathlib import Path
import shutil
from zipfile import ZipFile

from PIL import Image, ImageDraw, ImageFont
import pytest
from reportlab.lib.utils import ImageReader
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas

from app.documents import prepare


FONTS = Path("/usr/share/fonts/truetype/dejavu")


def docx_fixture(path):
    content_types = """<?xml version="1.0" encoding="UTF-8"?>
    <Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">
      <Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>
      <Default Extension="xml" ContentType="application/xml"/>
      <Override PartName="/word/document.xml"
        ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/>
    </Types>"""
    relationships = """<?xml version="1.0" encoding="UTF-8"?>
    <Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
      <Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument"
        Target="word/document.xml"/>
    </Relationships>"""
    borders = "".join(f'<w:{edge} w:val="single" w:sz="6"/>' for edge in
                      ("top", "left", "bottom", "right", "insideH", "insideV"))
    def paragraph(text):
        return f'<w:p><w:r><w:t>{text}</w:t></w:r></w:p>'
    def row(*values):
        return "<w:tr>" + "".join("<w:tc>" + paragraph(text) + "</w:tc>" for text in values) + "</w:tr>"
    document = ('<?xml version="1.0" encoding="UTF-8"?>'
                '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"><w:body>'
                + paragraph("ПОРЯДОК СДАЧИ ОТЧЁТОВ")
                + paragraph("1. Представить отчёт в десятидневный срок.")
                + '<w:tbl><w:tblPr><w:tblBorders>' + borders + '</w:tblBorders></w:tblPr>'
                + '<w:tblGrid><w:gridCol w:w="3400"/><w:gridCol w:w="3400"/></w:tblGrid>'
                + row("Документ", "Срок") + row("Квартальный отчёт", "20 дней")
                + '</w:tbl><w:sectPr/></w:body></w:document>')
    with ZipFile(path, "w") as archive:
        archive.writestr("[Content_Types].xml", content_types)
        archive.writestr("_rels/.rels", relationships)
        archive.writestr("word/document.xml", document)


def mixed_fixture(path):
    image = Image.new("RGB", (1200, 280), "white")
    ImageDraw.Draw(image).text((70, 85), "Контроль ведётся ежемесячно.", fill="black",
                               font=ImageFont.truetype(str(FONTS / "DejaVuSans.ttf"), 52))
    pdfmetrics.registerFont(TTFont("FixtureFont", str(FONTS / "DejaVuSans.ttf")))
    canvas = Canvas(str(path))
    canvas.setFont("FixtureFont", 13)
    canvas.drawString(48, 770, "Нативный текст документа")
    canvas.drawImage(ImageReader(image), 45, 560, 500, 120)
    canvas.showPage()
    canvas.drawImage(ImageReader(image), 45, 600, 500, 120)
    canvas.save()


@pytest.mark.skipif(not shutil.which("libreoffice"), reason="Requires LibreOffice")
def test_local_docx_conversion_and_table_rows(tmp_path):
    source = tmp_path / "source.docx"
    docx_fixture(source)
    document = prepare(source, tmp_path, "l")
    assert document.pages == 1
    assert not document.unreadable
    assert any("десятидневный срок" in item.text for item in document.blocks)
    assert any(item.label == "Строка таблицы" and "Квартальный отчёт | 20 дней" in item.text
               for item in document.blocks), document


@pytest.mark.skipif(not shutil.which("ocrmypdf") or not shutil.which("tesseract"), reason="Requires local OCR")
def test_local_ocr_marks_recognized_text_on_mixed_and_full_scan_pages(tmp_path):
    source = tmp_path / "source.pdf"
    mixed_fixture(source)
    document = prepare(source, tmp_path, "r")
    assert document.pages == 2
    assert not document.unreadable
    assert any(item.page == 1 and "Нативный текст документа" in item.text and not item.ocr
               for item in document.blocks)
    for page in (1, 2):
        assert any(item.page == page and "Контроль ведётся ежемесячно" in item.text and item.ocr
                   for item in document.blocks), document
