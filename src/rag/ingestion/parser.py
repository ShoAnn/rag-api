import io
import shutil
import subprocess
import tempfile
import zipfile
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from markitdown import FileConversionException, MarkItDown, UnsupportedFormatException
from pypdf import PdfReader
from pypdf.generic import DictionaryObject

# Scanned pages carry no text layer, so render them at a resolution OCR
# handles well and let tesseract recover the text in reading order.
OCR_DPI = 400

SUPPORTED_EXTENSIONS = {".pdf", ".md", ".txt", ".docx", ".doc"}
MAX_FILE_SIZE_BYTES = 50 * 1024 * 1024
MIN_TEXT_LENGTH = 20

_PDF_MAGIC = b"%PDF-"
_DOC_MAGIC = b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1"  # OLE Compound File (legacy Word .doc)


@dataclass(frozen=True)
class ParsedDocument:
    source: Path
    text: str
    # Per-page text in page order ("" for blank pages, preserving numbering).
    # Non-PDF formats have no pages: a single entry with the whole text.
    pages: tuple[str, ...] = ()


def parse_document(path: str | Path) -> ParsedDocument:
    source = Path(path)
    extension = source.suffix.lower()
    if extension not in SUPPORTED_EXTENSIONS:
        raise ValueError(f"Unsupported document type: {source.suffix!r}")

    size = source.stat().st_size
    if size > MAX_FILE_SIZE_BYTES:
        raise ValueError(
            f"File exceeds maximum size of 50 MB ({size} bytes > {MAX_FILE_SIZE_BYTES})"
        )
    data = source.read_bytes()
    _validate_magic(extension, data)

    if extension == ".pdf":
        return _parse_pdf(source, data)
    return _finalize(source, (_convert_with_markitdown(data, extension).strip(),))


def parse_pdf(path: str | Path) -> ParsedDocument:
    source = Path(path)
    if source.suffix.lower() != ".pdf":
        raise ValueError(f"Unsupported document type: {source.suffix!r}")
    return parse_document(source)


def _validate_magic(extension: str, data: bytes) -> None:
    if extension == ".pdf":
        if not data.startswith(_PDF_MAGIC):
            raise ValueError("Invalid PDF file: content does not start with %PDF- magic bytes")
    elif extension == ".docx":
        try:
            with zipfile.ZipFile(io.BytesIO(data)) as archive:
                names = archive.namelist()
        except zipfile.BadZipFile as error:
            raise ValueError("Invalid DOCX file: content is not a ZIP archive") from error
        if "word/document.xml" not in names:
            raise ValueError("Invalid DOCX file: ZIP archive has no word/document.xml")
    elif extension == ".doc":
        if not data.startswith(_DOC_MAGIC):
            raise ValueError("Invalid DOC file: content lacks OLE compound file magic bytes")
    else:  # .md / .txt: no magic bytes; must be decodable UTF-8 text without NULs
        if b"\x00" in data:
            raise ValueError(f"Invalid {extension} file: content appears to be binary (NUL bytes)")
        try:
            data.decode("utf-8-sig")
        except UnicodeDecodeError as error:
            raise ValueError(
                f"Invalid {extension} file: content is not valid UTF-8 text"
            ) from error


def _finalize(source: Path, pages: tuple[str, ...]) -> ParsedDocument:
    cleaned = tuple(page.strip() for page in pages)
    text = "\n\n".join(page for page in cleaned if page)
    if not text or not any(char.isalnum() for char in text):
        raise ValueError("Parsed document is empty: no text could be extracted from the file")
    if len(text) < MIN_TEXT_LENGTH:
        raise ValueError(
            f"Parsed document is near-empty: {len(text)} characters (minimum {MIN_TEXT_LENGTH})"
        )
    return ParsedDocument(source=source, text=text, pages=cleaned)


def _parse_pdf(source: Path, data: bytes) -> ParsedDocument:
    markitdown_pages: tuple[str, ...] | None = None
    try:
        markdown = _convert_with_markitdown(data, ".pdf")
    except ValueError:
        markdown = ""
    if markdown.strip():
        # MarkItDown's PDF converter separates pages with form feeds.
        markitdown_pages = tuple(markdown.split("\x0c"))
        if len("\n\n".join(p for p in markitdown_pages if p.strip()).strip()) >= MIN_TEXT_LENGTH:
            return _finalize(source, markitdown_pages)

    # MarkItDown found little/no text (e.g. scanned PDF): fall back to
    # pypdf text extraction, then OCR for pages still empty.
    try:
        fallback_pages = _pdf_fallback_pages(source)
    except Exception as error:  # surface as a parse failure below
        if markitdown_pages is None:
            raise ValueError(f"Could not parse PDF document: {error}") from error
        fallback_pages = ()
    if markitdown_pages is not None and len(
        "\n\n".join(p for p in fallback_pages if p.strip())
    ) < len("\n\n".join(p for p in markitdown_pages if p.strip())):
        return _finalize(source, markitdown_pages)
    return _finalize(source, fallback_pages)


def _pdf_fallback_pages(source: Path) -> tuple[str, ...]:
    reader = PdfReader(str(source))
    pages = [(page.extract_text() or "").strip() for page in reader.pages]
    ocr_indexes = [index for index, text in enumerate(pages) if not text]
    if ocr_indexes:
        ocr_texts = _ocr_pages(reader, source, ocr_indexes)
        for index, text in ocr_texts.items():
            pages[index] = text
    return tuple(pages)


def _convert_with_markitdown(data: bytes, extension: str) -> str:
    try:
        result = MarkItDown().convert_stream(io.BytesIO(data), file_extension=extension)
        return result.markdown or ""
    except (UnsupportedFormatException, FileConversionException) as error:
        if extension == ".doc":
            return _convert_doc_via_libreoffice(data)
        raise ValueError(f"Failed to convert {extension} document: {error}") from error
    except Exception as error:  # normalize converter failures for callers
        raise ValueError(f"Failed to convert {extension} document: {error}") from error


def _convert_doc_via_libreoffice(data: bytes) -> str:
    """Legacy .doc is beyond MarkItDown: convert to .docx, then MarkItDown."""
    soffice = shutil.which("soffice") or shutil.which("libreoffice")
    if soffice is None:
        raise ValueError(
            "Legacy .doc files are not supported by MarkItDown and LibreOffice "
            "is not installed; convert the file to .docx first"
        )
    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        (tmp_dir / "input.doc").write_bytes(data)
        out_dir = tmp_dir / "out"
        out_dir.mkdir()
        try:
            subprocess.run(
                [
                    soffice,
                    "--headless",
                    "--convert-to",
                    "docx",
                    "--outdir",
                    str(out_dir),
                    str(tmp_dir / "input.doc"),
                ],
                check=True,
                capture_output=True,
                text=True,
                timeout=120,
            )
            converted = out_dir / "input.docx"
            if not converted.exists():
                raise ValueError("LibreOffice .doc conversion produced no output")
            return MarkItDown().convert_local(converted).markdown or ""
        except (OSError, subprocess.SubprocessError) as error:
            raise ValueError(f"Failed to convert .doc document via LibreOffice: {error}") from error


def _ocr_pages(reader: PdfReader, source: Path, indexes: list[int]) -> dict[int, str]:
    """OCR the pages that produced no text, keyed by 0-based page index."""
    tesseract = shutil.which("tesseract")
    if tesseract is None:
        if any(_page_has_image(reader.pages[index]) for index in indexes):
            raise RuntimeError(
                "PDF page has no extractable text and OCR is unavailable: "
                "install tesseract (and poppler-utils for pdftoppm) to parse scanned PDFs"
            )
        return {}

    with tempfile.TemporaryDirectory() as tmp:
        rendered = _render_pages(source, indexes, Path(tmp)) if shutil.which("pdftoppm") else None
        if rendered is not None:
            return {index: _run_tesseract(tesseract, rendered[index]) for index in indexes}

    # Fall back to embedded JPEG images when pdftoppm is unavailable.
    with tempfile.TemporaryDirectory() as tmp:
        texts: dict[int, str] = {}
        for index in indexes:
            page_texts = []
            for number, data in enumerate(_embedded_jpegs(reader.pages[index])):
                image = Path(tmp) / f"page{index}-{number}.jpg"
                image.write_bytes(data)
                page_texts.append(_run_tesseract(tesseract, image))
            texts[index] = "\n".join(text for text in page_texts if text)
        return texts


def _render_pages(source: Path, indexes: list[int], tmp: Path) -> dict[int, Path] | None:
    """Render needed pages with pdftoppm; None if rendering fails."""
    first, last = min(indexes), max(indexes)
    try:
        subprocess.run(
            [
                "pdftoppm",
                "-png",
                "-r",
                str(OCR_DPI),
                "-f",
                str(first + 1),
                "-l",
                str(last + 1),
                str(source),
                str(tmp / "page"),
            ],
            check=True,
            capture_output=True,
            text=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return None
    images = sorted(tmp.glob("page-*.png"))
    if len(images) != last - first + 1:
        return None
    return {index: images[index - first] for index in indexes}


@lru_cache(maxsize=1)
def _tesseract_language() -> str:
    try:
        result = subprocess.run(
            ["tesseract", "--list-langs"],
            check=True,
            capture_output=True,
            text=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return "eng"
    return "ind+eng" if "ind" in result.stdout.split() else "eng"


def _run_tesseract(tesseract: str, image: Path) -> str:
    try:
        result = subprocess.run(
            [tesseract, str(image), "stdout", "--psm", "3", "-l", _tesseract_language()],
            check=True,
            capture_output=True,
            text=True,
        )
    except subprocess.CalledProcessError as error:
        raise RuntimeError(f"tesseract failed for {image}: {error.stderr.strip()}") from error
    lines = [line.rstrip() for line in result.stdout.splitlines()]
    return "\n".join(lines).strip()


def _image_xobjects(page) -> list[DictionaryObject]:
    resources = page.get("/Resources")
    if not resources:
        return []
    xobjects = resources.get_object().get("/XObject")
    if not xobjects:
        return []
    images = []
    for value in xobjects.get_object().values():
        obj = value.get_object()
        if obj.get("/Subtype") == "/Image":
            images.append(obj)
    return images


def _page_has_image(page) -> bool:
    return bool(_image_xobjects(page))


def _embedded_jpegs(page) -> list[bytes]:
    images = []
    for obj in _image_xobjects(page):
        try:
            data = obj.get_data()
        except Exception:  # noqa: BLE001, S112 - undecodable image: skip it
            continue
        if data[:2] == b"\xff\xd8":  # JPEG magic; other filters need rendering.
            images.append(data)
    return images
