import pytest

from bankrag.chunking import MODEL_MAX_SEQ, chunk_document, max_content_tokens
from bankrag.config import overlap_for

from .conftest import DEMO_MANIFEST


def test_overlap_strategy():
    assert overlap_for(250) == 38 and overlap_for(500) == 75 and overlap_for(1000) == 150


def test_chunk_sizes_measured_in_tokens(demo_chunks, minilm_tokenizer):
    for c in demo_chunks:
        assert c.n_tokens <= 60
        # re-tokenising the chunk text gives (almost exactly) the recorded token count
        n = len(minilm_tokenizer(c.text, add_special_tokens=False)["input_ids"])
        assert abs(n - c.n_tokens) <= 2, (n, c.n_tokens, c.chunk_id)


def test_overlap_between_consecutive_chunks(demo_pages, minilm_tokenizer):
    pages = [p for p in demo_pages["demo_fy2025"] if p.text.strip()]
    chunks = chunk_document(pages, minilm_tokenizer, "minilm", 40, overlap=10, manifest=DEMO_MANIFEST)
    assert len(chunks) > 3
    for a, b in zip(chunks[:-2], chunks[1:-1]):  # last window may overlap more (tail handling)
        if a.page_end == b.page_start == a.page_start == b.page_end:  # same page: text overlap is contiguous
            assert b.text[:20] in a.text
            assert a.text.index(b.text[:20]) > 0


def test_stable_ids_and_metadata(demo_chunks, demo_pages, minilm_tokenizer):
    again = chunk_document([p for p in demo_pages["demo_fy2025"] if p.text.strip()], minilm_tokenizer, "minilm", 60,
                           overlap=10, manifest=DEMO_MANIFEST)
    first = [c for c in demo_chunks if c.doc_id == "demo_fy2025"]
    assert [c.chunk_id for c in again] == [c.chunk_id for c in first]
    assert len({c.chunk_id for c in demo_chunks}) == len(demo_chunks)
    for c in demo_chunks:
        assert c.chunk_id.startswith(f"{c.doc_id}|minilm|c60|")
        assert c.company == "Demo Bank (synthetic)" and c.fy_label in ("2024-25", "2025-26")
        assert c.filename == f"{c.doc_id}.pdf"
        assert c.page_start <= c.page_end and c.pages[0] == c.page_start and c.pages[-1] == c.page_end
        assert 4 not in c.pages  # empty page contributes no tokens


def test_page_reference_points_to_text(demo_chunks, demo_pages):
    pages = {(p.doc_id, p.page): p.text for ps in demo_pages.values() for p in ps}
    for c in demo_chunks:
        first_piece = c.text.split("\n\n")[0][:30]
        assert first_piece in pages[(c.doc_id, c.page_start)]


def test_table_flag_and_units_propagate(demo_chunks):
    table_chunks = [c for c in demo_chunks if 3 in c.pages]
    assert table_chunks and all("table_like" in c.flags for c in table_chunks)
    assert all("crore" in c.units for c in table_chunks)


def test_embedded_fraction(demo_pages, minilm_tokenizer):
    pages = [p for p in demo_pages["demo_fy2025"] if p.text.strip()]
    big = chunk_document(pages, minilm_tokenizer, "minilm", 1000, overlap=150, manifest=DEMO_MANIFEST)
    limit = max_content_tokens("minilm")
    assert limit == MODEL_MAX_SEQ["minilm"] - 2 == 254
    for c in big:
        assert c.embedded_tokens == min(c.n_tokens, limit)
        assert c.embedded_fraction == pytest.approx(c.embedded_tokens / c.n_tokens, abs=1e-3)


def test_invalid_overlap(demo_pages, minilm_tokenizer):
    with pytest.raises(ValueError):
        chunk_document(demo_pages["demo_fy2025"], minilm_tokenizer, "minilm", 50, overlap=50, manifest=DEMO_MANIFEST)


def test_jsonl_roundtrip(demo_chunks, tmp_path):
    from bankrag.chunking import read_chunks_jsonl, write_chunks_jsonl
    p = tmp_path / "c.jsonl"
    write_chunks_jsonl(demo_chunks, p)
    back = read_chunks_jsonl(p)
    assert [c.chunk_id for c in back] == [c.chunk_id for c in demo_chunks]
    assert back[0].pages == demo_chunks[0].pages and back[0].text == demo_chunks[0].text
