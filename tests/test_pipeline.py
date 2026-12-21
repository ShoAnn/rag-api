from pathlib import Path

from rag.ingestion.pipeline import ingest


def test_ingest_parses_and_chunks_pdf(sample_pdf: Path) -> None:
    chunks = ingest(sample_pdf)

    assert len(chunks) == 1
    assert chunks[0].text == "Hello PDF world, this is a sample document."
    assert chunks[0].source == str(sample_pdf)


def test_ingest_respects_chunk_options(sample_pdf: Path) -> None:
    chunks = ingest(sample_pdf, chunk_size=10, overlap=2)

    assert len(chunks) > 1
    assert all(len(chunk.text) <= 10 for chunk in chunks)
