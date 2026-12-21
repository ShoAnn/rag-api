import pytest

from rag.ingestion.chunking import Chunk, chunk_pages, chunk_text


def test_chunk_text_returns_empty_for_blank_text() -> None:
    assert chunk_text("   \n\t ") == []


def test_chunk_text_splits_into_sized_chunks() -> None:
    chunks = chunk_text("alpha beta gamma delta epsilon zeta eta theta", chunk_size=20, overlap=6)

    assert [chunk.text for chunk in chunks] == [
        "alpha beta gamma",
        "gamma delta epsilon",
        "zeta eta theta",
    ]
    assert all(len(chunk.text) <= 20 for chunk in chunks)
    assert [chunk.index for chunk in chunks] == [0, 1, 2]


def test_chunks_overlap() -> None:
    chunks = chunk_text("alpha beta gamma delta epsilon zeta eta theta", chunk_size=20, overlap=6)

    assert chunks[1].text.startswith("gamma ")
    assert chunks[0].text.endswith(" gamma")


def test_chunk_text_handles_single_long_word() -> None:
    chunks = chunk_text("supercalifragilistic", chunk_size=5, overlap=2)

    assert [chunk.text for chunk in chunks] == ["supercalifragilistic"]


def test_chunk_pages_assigns_pages_and_global_index() -> None:
    chunks = chunk_pages(["alpha beta", "", "gamma delta"], source="doc.pdf")

    assert [(c.index, c.page, c.text) for c in chunks] == [
        (0, 1, "alpha beta"),
        (1, 3, "gamma delta"),
    ]


def test_chunk_text_sets_source() -> None:
    chunks = chunk_text("hello world", source="doc.pdf")

    assert chunks == [Chunk(index=0, text="hello world", source="doc.pdf")]


@pytest.mark.parametrize(
    ("chunk_size", "overlap"),
    [(0, 0), (-1, 0), (10, -1), (10, 10), (10, 11)],
)
def test_chunk_text_validates_arguments(chunk_size: int, overlap: int) -> None:
    with pytest.raises(ValueError):
        chunk_text("hello world", chunk_size=chunk_size, overlap=overlap)
