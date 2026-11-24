"""Smoke test of the Streamlit UI (retrieval-only path). Skipped when no real index has been built."""
from pathlib import Path

import pytest

from bankrag.retrieval import available_chunk_sets

APP = Path(__file__).resolve().parent.parent / "app" / "streamlit_app.py"


@pytest.mark.corpus
def test_streamlit_retrieval_only():
    if not available_chunk_sets():
        pytest.skip("no FAISS index built")
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(str(APP), default_timeout=300)
    at.run()
    assert not at.exception
    at.checkbox[1].uncheck()  # disable LLM generation
    at.text_input[0].input("What was HDFC Bank's capital adequacy ratio at the end of FY2025-26?")
    at.button[0].click()
    at.run()
    assert not at.exception
    assert any("hdfc_fy2026" in i.value for i in at.info)
    assert at.expander and all("HDFC Bank 2025-26" in e.label and "PDF p" in e.label for e in at.expander)
