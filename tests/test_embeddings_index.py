import numpy as np
import pytest

from bankrag.chunking import MODEL_MAX_SEQ
from bankrag.index import ChunkIndex, build_index

from .conftest import HashEmbedder


@pytest.fixture(scope="module")
def minilm():
    try:
        from bankrag.embeddings import load_model
        return load_model("minilm", "cpu")
    except Exception as e:  # pragma: no cover
        pytest.skip(f"MiniLM unavailable: {e}")


def test_minilm_dimension_and_normalisation(minilm):
    from bankrag.embeddings import embed_texts
    v = embed_texts(minilm, ["net interest income", "capital adequacy ratio"])
    assert v.shape == (2, 384) and v.dtype == np.float32
    assert np.allclose(np.linalg.norm(v, axis=1), 1.0, atol=1e-4)
    assert minilm.max_seq_length == MODEL_MAX_SEQ["minilm"]


def test_mpnet_dimension():
    try:
        from bankrag.embeddings import embed_texts, load_model
        m = load_model("mpnet", "cpu")
    except Exception as e:  # pragma: no cover
        pytest.skip(f"MPNet unavailable: {e}")
    v = embed_texts(m, ["deposits"])
    assert v.shape == (1, 768)
    assert m.max_seq_length == MODEL_MAX_SEQ["mpnet"]


def test_embedding_cache(tmp_path, monkeypatch):
    from bankrag import embeddings
    monkeypatch.setattr(embeddings, "load_model", lambda name, device="auto": HashEmbedder())
    texts = ["alpha beta", "gamma delta"]
    v1, m1 = embeddings.cached_embeddings(texts, "minilm", tmp_path / "e.npy")
    v2, m2 = embeddings.cached_embeddings(texts, "minilm", tmp_path / "e.npy")
    assert not m1["from_cache"] and m2["from_cache"]
    assert np.array_equal(v1, v2)
    _, m3 = embeddings.cached_embeddings(texts + ["new"], "minilm", tmp_path / "e.npy")
    assert not m3["from_cache"]  # fingerprint changed -> recomputed


def test_build_index_requires_normalised_vectors():
    with pytest.raises(ValueError):
        build_index(np.ones((3, 4), dtype=np.float32))


def _index(demo_chunks):
    emb = HashEmbedder()
    vecs = emb.encode([c.text for c in demo_chunks])
    return ChunkIndex(build_index(vecs), demo_chunks), emb


def test_faiss_search_is_cosine_and_sorted(demo_chunks):
    idx, emb = _index(demo_chunks)
    q = emb.encode(["deposits borrowings reserves balance sheet"])
    hits = idx.search(q, 5)
    scores = [h.score for h in hits]
    assert scores == sorted(scores, reverse=True)
    assert [h.rank for h in hits] == list(range(1, len(hits) + 1))
    vecs = emb.encode([h.chunk.text for h in hits])
    assert np.allclose(scores, vecs @ q[0], atol=1e-5)  # inner product of unit vectors = cosine
    assert 3 in hits[0].chunk.pages


def test_doc_filter(demo_chunks):
    idx, emb = _index(demo_chunks)
    q = emb.encode(["net profit"])
    hits = idx.search(q, 50, doc_ids=["demo_fy2026"])
    assert hits and all(h.chunk.doc_id == "demo_fy2026" for h in hits)
    assert idx.search(q, 5, doc_ids=["not_a_doc"]) == []


def test_save_load_roundtrip(demo_chunks, tmp_path):
    from bankrag.chunking import write_chunks_jsonl
    idx, emb = _index(demo_chunks)
    idx.save(tmp_path / "ix")
    write_chunks_jsonl(demo_chunks, tmp_path / "c.jsonl")
    back = ChunkIndex.load(tmp_path / "ix", tmp_path / "c.jsonl")
    q = emb.encode(["capital adequacy"])
    assert [h.chunk.chunk_id for h in back.search(q, 3)] == [h.chunk.chunk_id for h in idx.search(q, 3)]
    write_chunks_jsonl(list(reversed(demo_chunks)), tmp_path / "bad.jsonl")
    with pytest.raises(ValueError):
        ChunkIndex.load(tmp_path / "ix", tmp_path / "bad.jsonl")


def test_index_chunk_count_mismatch(demo_chunks):
    vecs = HashEmbedder().encode([c.text for c in demo_chunks])
    with pytest.raises(ValueError):
        ChunkIndex(build_index(vecs), demo_chunks[:-1])


def test_faiss_matches_numpy_bruteforce():
    """Guards against wrong results from the macOS duplicate-OpenMP workaround (see bankrag/__init__.py)."""
    from bankrag.chunking import Chunk
    rng = np.random.default_rng(0)
    x = rng.standard_normal((2000, 64)).astype(np.float32)
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    chunks = [Chunk(chunk_id=f"d{i % 4}|m|c1|{i:05d}", doc_id=f"d{i % 4}", company="", bank_code="", financial_year="",
                    fy_label="", document_type="", filename="", source_url="", page_start=1, page_end=1, pages=[1],
                    chunk_index=i, chunk_size=1, overlap=0, tokenizer="", n_tokens=1, embedded_tokens=1,
                    embedded_fraction=1.0, text="") for i in range(len(x))]
    idx = ChunkIndex(build_index(x), chunks)
    for qi in range(20):
        q = x[qi] + 0.1 * rng.standard_normal(64).astype(np.float32)
        q /= np.linalg.norm(q)
        sims = x @ q
        assert [h.chunk.chunk_index for h in idx.search(q, 10)] == list(np.argsort(-sims)[:10])
        mask = np.array([i % 4 == 1 for i in range(len(x))])
        expect = np.where(mask)[0][np.argsort(-sims[mask])[:10]]
        assert [h.chunk.chunk_index for h in idx.search(q, 10, doc_ids=["d1"])] == list(expect)
