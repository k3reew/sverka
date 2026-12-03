from collections.abc import Iterator
from contextlib import closing
from dataclasses import dataclass
import errno
from io import BytesIO
import os
from pathlib import Path
import re
import shutil
import subprocess
from threading import Lock
import zipfile

from PIL import ImageOps
import pdfplumber
import pypdfium2 as pdfium
from pypdf import PdfReader

from app.compare import Block, NUMBER

MAX_FILE = 100 * 1024 * 1024
MAX_PAGES = 100
MAX_FRAGMENT = 850
PDFIUM_LOCK = Lock()
BULLET = re.compile(r"^\s*[•●▪–—]\s+")
HEADING = re.compile(r"^(?:РАЗДЕЛ|ГЛАВА|ПРИЛОЖЕНИЕ|ПРИКАЗ|SECTION|CHAPTER)\b", re.I)


class DocumentError(RuntimeError):
    pass


@dataclass(frozen=True)
class Document:
    blocks: list[Block]
    pages: int
    unreadable: list[int]


def run_document_tool(command: list[str], timeout: int, error: str, cwd: Path) -> None:
    import signal

    env = dict(os.environ, TMPDIR=str(cwd))
    own_group = not os.getenv("DOCCOMPARE_JOB_GROUP")
    try:
        process = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                                   stderr=subprocess.DEVNULL, start_new_session=own_group, cwd=cwd, env=env)
        try:
            if process.wait(timeout) != 0:
                raise DocumentError(error)
        except subprocess.TimeoutExpired:
            if own_group:
                os.killpg(process.pid, signal.SIGKILL)
            else:
                process.kill()
            process.wait()
            raise DocumentError(error) from None
    except OSError as exc:
        if exc.errno in {errno.ENOSPC, errno.EDQUOT, errno.EFBIG}:
            raise
        raise DocumentError(error) from None


def validate_pdf(path: Path) -> int:
    try:
        with path.open("rb") as stream:
            reader = PdfReader(stream)
            if reader.is_encrypted:
                raise DocumentError("PDF защищён паролем. Загрузите доступную для чтения копию.")
            pages = len(reader.pages)
    except DocumentError:
        raise
    except Exception:
        raise DocumentError("Повреждённый PDF. Проверьте, открывается ли файл.") from None
    if not 1 <= pages <= MAX_PAGES:
        raise DocumentError(f"Поддерживается от 1 до {MAX_PAGES} страниц на документ.")
    return pages


def validate_docx(path: Path) -> None:
    try:
        with zipfile.ZipFile(path) as docx:
            files = docx.infolist()
            names = {item.filename for item in files}
            if not {"[Content_Types].xml", "word/document.xml"} <= names:
                raise DocumentError("Файл должен быть документом DOCX.")
            if any(item.flag_bits & 1 or "vbaproject" in item.filename.lower() for item in files):
                raise DocumentError("Защищённые документы и документы с макросами не поддерживаются.")
            if len(names) != len(files) or len(files) > 10000 or sum(item.file_size for item in files) > 400 * 1024**2:
                raise DocumentError("Архив DOCX превышает допустимый объём распакованных данных.")
    except (OSError, zipfile.BadZipFile):
        raise DocumentError("Повреждённый или защищённый паролем DOCX.") from None


def prepare(source: Path, folder: Path, side: str) -> Document:
    original = folder / "source.pdf"
    if source.suffix == ".docx":
        validate_docx(source)
        profile = folder / "office-profile"
        (profile / "user").mkdir(parents=True)
        (profile / "user/registrymodifications.xcu").write_text(
            '<?xml version="1.0"?><oor:items xmlns:oor="http://openoffice.org/2001/registry">'
            '<item oor:path="/org.openoffice.Office.Common/Security/Scripting">'
            '<prop oor:name="MacroSecurityLevel" oor:op="fuse"><value>3</value></prop>'
            '</item></oor:items>', encoding="utf-8")
        run_document_tool(["libreoffice", f"-env:UserInstallation={profile.as_uri()}",
                           "--headless", "--norestore", "--convert-to", "pdf:writer_pdf_Export",
                           "--outdir", str(folder), str(source)],
                          150, "Не удалось преобразовать DOCX в PDF.", folder)
        shutil.rmtree(profile)
    if not original.is_file():
        raise DocumentError("Не удалось открыть PDF документа.")
    validate_pdf(original)
    return prepare_pdf(original, folder, side)


def prepare_pdf(original: Path, folder: Path, side: str) -> Document:
    preview = folder / "preview.pdf"
    sidecar = folder / "recognized.txt"
    try:
        with pdfplumber.open(original) as pdf:
            needs_ocr = any(needs_recognition(page) for page in pdf.pages)
        if needs_ocr:
            run_document_tool(["ocrmypdf", "--mode", "redo", "-l", "rus+eng", "--output-type", "pdf",
                               "--rasterizer", "pypdfium", "--sidecar", str(sidecar),
                               "--optimize", "0", "--jobs", "2", "--tesseract-timeout", "60",
                               "--skip-big", "50", str(original), str(preview)],
                              3600, "Не удалось распознать скан. Проверьте PDF или загрузите текстовую копию.", folder)
        else:
            preview.hardlink_to(original)
        recognized = sidecar.read_text(encoding="utf-8").split("\f") if sidecar.is_file() else []
        return extract(original, preview, side, recognized)
    except (DocumentError, OSError):
        raise
    except Exception:
        raise DocumentError("Не удалось прочитать страницы документа.") from None


def vision_page(path: Path, index: int, max_dimension: int):
    with PDFIUM_LOCK, pdfium.PdfDocument(path) as document:
        with closing(document[index]) as page:
            width, height = page.get_size()
            scale = min(2, max_dimension / max(width, height))
            with closing(page.render(scale=scale)) as bitmap:
                return bitmap.to_pil().copy()


def render_page(path: Path, index: int) -> bytes:
    image = vision_page(path, index, 1350)
    data = BytesIO()
    image.save(data, format="PNG")
    return data.getvalue()


def needs_recognition(page) -> bool:
    # Text over a large image can be a partial OCR layer or a native caption.
    return not page.chars or any(
        (image["x1"] - image["x0"]) * (image["bottom"] - image["top"]) >= 5000
        for image in page.images
    )


def page_has_marks(path: Path, index: int) -> bool:
    image = ImageOps.grayscale(vision_page(path, index, 750))
    histogram = image.histogram()
    return sum(histogram[:223]) > image.width * image.height * .0002


def normalized(text: str) -> str:
    return " ".join(text.split())


def is_heading(text: str) -> bool:
    words = sum(character.isalpha() for character in text)
    return len(text) <= 130 and (bool(HEADING.match(text)) or words >= 4 and text.isupper())


def split_text(text: str) -> Iterator[str]:
    while len(text) > MAX_FRAGMENT:
        end = text.rfind(" ", MAX_FRAGMENT // 2, MAX_FRAGMENT + 1)
        if end < 0:
            end = MAX_FRAGMENT
        yield text[:end]
        text = text[end:].lstrip()
    if text:
        yield text


def page_entries(page) -> list[tuple[float, str, str]]:
    # shortcut: ruled tables have explicit rows, unruled or complex tables use text order.
    tables = page.find_tables() if len(page.edges) <= 2500 else []
    rows = []
    boxes = [table.bbox for table in tables]
    for table in tables:
        for row in table.rows:
            cells = [normalized(page.crop(cell, strict=False).extract_text() or "") if cell else ""
                     for cell in row.cells]
            if any(cells):
                rows.append((row.bbox[1], " | ".join(cells), "Строка таблицы"))

    def outside_tables(obj):
        return not any(x0 <= (obj["x0"] + obj["x1"]) / 2 <= x1
                       and top <= (obj["top"] + obj["bottom"]) / 2 <= bottom
                       for x0, top, x1, bottom in boxes)

    body = page.filter(outside_tables) if tables else page
    lines = body.extract_text_lines(layout=False, strip=True, return_chars=False)
    events = [(line["top"], normalized(line["text"]), "", line) for line in lines if line["text"].strip()]
    events.extend((top, text, label, None) for top, text, label in rows)
    events.sort(key=lambda event: event[0])
    entries = []
    current = []
    anchor, last = 0.0, None
    for top, text, label, line in events:
        separate = label or is_heading(text)
        new_paragraph = (not last or separate or NUMBER.match(text) or BULLET.match(text)
                         or top - last["bottom"] > max(4, (last["bottom"] - last["top"]) * .54)
                         or line and line["x0"] - last["x0"] > 13
                         or current and current[-1].endswith((".", "!", "?", ";")) and last["x1"] < page.width * .66)
        if current and new_paragraph:
            entries.append((anchor, " ".join(current), ""))
            current = []
        if separate:
            entries.append((top, text, label or "Заголовок"))
            last = None
        else:
            if not current:
                anchor = top
            current.append(text)
            last = line
    if current:
        entries.append((anchor, " ".join(current), ""))
    return entries


def extract(original: Path, preview: Path, side: str, recognized: list[str] | None = None) -> Document:
    blocks, unreadable = [], []
    section = ""
    ocr_ran = original != preview and not original.samefile(preview)
    with pdfplumber.open(preview) as result, pdfplumber.open(original) as source:
        if len(result.pages) != len(source.pages):
            raise DocumentError("После распознавания изменилась нумерация страниц.")
        for index, page in enumerate(result.pages):
            entries = page_entries(page)
            original_text = normalized(source.pages[index].extract_text() or "") if ocr_ran else ""
            original_comparable = re.sub(r"\s*\|\s*", " ", original_text)
            ocr_text = normalized(recognized[index]) if recognized and index < len(recognized) else ""

            def from_ocr(text):
                plain = re.sub(r"\s*\|\s*", " ", text)
                return ocr_ran and (plain not in original_comparable or plain in ocr_text)

            extracted_chars = sum(character.isalnum() for _, text, _ in entries for character in text)
            has_ocr_text = any(from_ocr(text) for _, text, _ in entries)
            if (not entries or ocr_ran and needs_recognition(source.pages[index]) and
                    (not has_ocr_text or extracted_chars < 8)):
                if page_has_marks(preview, index):
                    unreadable.append(index + 1)
            for _, text, label in entries:
                if label == "Заголовок":
                    section = text[:130]
                ocr = from_ocr(text)
                for piece in split_text(text):
                    blocks.append(Block(f"{side}{len(blocks) + 1}", index + 1, piece, section, ocr, label))
            page.close()
            source.pages[index].close()
        return Document(blocks, len(result.pages), unreadable)
