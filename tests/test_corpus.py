import csv

import pytest

from bankrag import corpus
from bankrag.corpus import SOURCE_URL_PLACEHOLDER, fy_label, parse_filename


def test_fy_label():
    assert fy_label(2026) == "2025-26"
    assert fy_label(2023) == "2022-23"


def test_parse_filename():
    assert parse_filename("sbi_fy2026.pdf") == ("sbi", 2026)
    with pytest.raises(ValueError):
        parse_filename("sbi-2026.pdf")
    with pytest.raises(ValueError):
        parse_filename("xyz_fy2026.pdf")


@pytest.fixture
def demo_registered(monkeypatch):
    import re
    monkeypatch.setitem(corpus.BANK_NAMES, "demo", "Demo Bank (synthetic)")
    monkeypatch.setitem(corpus.BANK_PATTERNS, "demo", re.compile(r"Demo Bank", re.I))


def test_validate_synthetic_pdf(demo_dir, demo_registered):
    r = corpus.validate_pdf(demo_dir / "demo_fy2025.pdf")
    assert r.page_count == 5
    assert r.bank_confirmed and r.year_confirmed and r.is_annual_report
    assert r.empty_text_pages == [4]
    assert len(r.sha256) == 64
    # The synthetic document has no auditor's report, so it must be flagged.
    assert not r.has_financial_statements
    assert any("financial statements not detected" in f for f in r.flags)
    assert any("partial" in f for f in r.flags)


def test_year_mismatch_is_flagged(demo_dir, demo_registered, tmp_path):
    import shutil
    wrong = tmp_path / "demo_fy2023.pdf"
    shutil.copy(demo_dir / "demo_fy2025.pdf", wrong)
    r = corpus.validate_pdf(wrong)
    assert not r.year_confirmed
    assert not r.ok


def test_manifest_never_invents_urls(demo_dir, demo_registered, tmp_path):
    results = [corpus.validate_pdf(p) for p in sorted(demo_dir.glob("*.pdf"))]
    path = tmp_path / "manifest.csv"
    corpus.write_manifest(results, path)
    rows = list(csv.DictReader(open(path)))
    assert len(rows) == 2
    assert all(r["source_url"] == SOURCE_URL_PLACEHOLDER for r in rows)
    assert set(corpus.MANIFEST_FIELDS) <= set(rows[0])
