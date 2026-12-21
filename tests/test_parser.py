import zipfile
from pathlib import Path

import pytest

from rag.ingestion.parser import (
    MAX_FILE_SIZE_BYTES,
    ParsedDocument,
    parse_document,
    parse_pdf,
)

LONG_TEXT = "Hello world, this is a sufficiently long sample document text."


def test_parse_pdf_extracts_text(sample_pdf: Path) -> None:
    document = parse_pdf(sample_pdf)

    assert isinstance(document, ParsedDocument)
    assert document.source == sample_pdf
    assert "Hello PDF" in document.text


def test_parse_document_dispatches_pdf(sample_pdf: Path) -> None:
    assert parse_document(sample_pdf) == parse_pdf(sample_pdf)


def test_parse_document_rejects_unsupported_type(tmp_path: Path) -> None:
    path = tmp_path / "image.png"
    path.write_bytes(b"\x89PNG\r\n")

    with pytest.raises(ValueError, match="Unsupported document type"):
        parse_document(path)


def test_parse_txt_and_md(tmp_path: Path) -> None:
    txt = tmp_path / "notes.txt"
    txt.write_text(LONG_TEXT)
    assert parse_document(txt).text == LONG_TEXT

    md = tmp_path / "notes.md"
    md.write_text(f"# Title\n\n{LONG_TEXT}")
    assert LONG_TEXT in parse_document(md).text


def test_parse_docx(tmp_path: Path) -> None:
    path = tmp_path / "sample.docx"
    document_xml = (
        '<?xml version="1.0"?>'
        '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
        f"<w:body><w:p><w:r><w:t>{LONG_TEXT}</w:t></w:r></w:p></w:body></w:document>"
    )
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("word/document.xml", document_xml)

    assert LONG_TEXT in parse_document(path).text


@pytest.mark.parametrize(
    ("name", "content"),
    [
        ("fake.pdf", b"not a pdf at all, just plain text pretending"),
        ("fake.docx", b"not a zip archive at all, just plain text"),
        ("fake.doc", b"not an OLE compound file, just plain text here"),
        ("fake.txt", b"binary\x00content that is long enough to pass size"),
        ("fake.md", b"\xff\xfe not valid utf-8 text content here at all"),
    ],
)
def test_magic_bytes_mismatch_rejected(tmp_path: Path, name: str, content: bytes) -> None:
    path = tmp_path / name
    path.write_bytes(content)

    with pytest.raises(ValueError, match="Invalid"):
        parse_document(path)


def test_docx_without_document_xml_rejected(tmp_path: Path) -> None:
    path = tmp_path / "fake.docx"
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("hello.txt", LONG_TEXT)

    with pytest.raises(ValueError, match="word/document.xml"):
        parse_document(path)


def test_oversized_file_rejected(tmp_path: Path) -> None:
    path = tmp_path / "big.pdf"
    with path.open("wb") as handle:
        handle.truncate(MAX_FILE_SIZE_BYTES + 1)

    with pytest.raises(ValueError, match="exceeds maximum size of 50 MB"):
        parse_document(path)


@pytest.mark.parametrize(
    ("name", "content", "message"),
    [
        ("empty.txt", "", "empty"),
        ("blank.md", "   \n\t  ", "empty"),
        ("tiny.txt", "hi", "near-empty"),
    ],
)
def test_empty_or_near_empty_rejected(
    tmp_path: Path, name: str, content: str, message: str
) -> None:
    path = tmp_path / name
    path.write_text(content)

    with pytest.raises(ValueError, match=message):
        parse_document(path)
