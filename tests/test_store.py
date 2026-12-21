import pytest

from rag.store.search import rrf


def test_rrf_merges_and_dedupes() -> None:
    hits = rrf([[10, 20, 30], [20, 10]])

    assert [hit.chunk_id for hit in hits] == [10, 20, 30]
    by_id = {hit.chunk_id: hit.score for hit in hits}
    assert by_id[10] == pytest.approx(1 / 61 + 1 / 62)
    assert by_id[20] == pytest.approx(1 / 62 + 1 / 61)
    assert by_id[30] == pytest.approx(1 / 63)


def test_rrf_weights() -> None:
    hits = rrf([[1], [2]], weights=[3.0, 1.0])

    assert [hit.chunk_id for hit in hits] == [1, 2]
    assert hits[0].score == pytest.approx(3 / 61)


def test_rrf_validates() -> None:
    with pytest.raises(ValueError, match="weights must match"):
        rrf([[1]], weights=[1.0, 2.0])
