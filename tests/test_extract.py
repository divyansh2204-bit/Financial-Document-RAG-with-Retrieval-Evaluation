from bankrag.extract import extract_document, normalise_rupee


def test_page_by_page_extraction(demo_pages):
    pages = demo_pages["demo_fy2025"]
    assert [p.page for p in pages] == [1, 2, 3, 4, 5]
    assert all(p.doc_id == "demo_fy2025" for p in pages)


def test_empty_page_detected(demo_pages):
    p4 = demo_pages["demo_fy2025"][3]
    assert "empty_text" in p4.flags and p4.text == ""


def test_table_rows_reconstructed(demo_pages):
    p3 = demo_pages["demo_fy2025"][2]
    assert p3.mode == "rows" and "table_like" in p3.flags
    # label and both year columns stay on one line, in order
    assert "Deposits | 3 | 56,789.00 | 50,100.00" in p3.text
    assert "crore" in p3.units
    assert p3.basis_hint == "standalone"


def test_repeated_header_and_folio_removed(demo_pages):
    for p in demo_pages["demo_fy2025"][1:]:
        assert "Demo Bank Limited | Annual Report" not in p.text
        assert not any(line.strip() in {"2", "3", "5"} for line in p.text.splitlines())


def test_synthetic_banner_kept(demo_pages):
    assert "SYNTHETIC TEST DOCUMENT" in demo_pages["demo_fy2025"][1].text


def test_rupee_normalisation_in_extraction(demo_pages):
    assert "₹1,234.50 crore" in demo_pages["demo_fy2025"][1].text


def test_normalise_rupee_rules():
    assert normalise_rupee("`2,000 crore") == "₹2,000 crore"
    assert normalise_rupee("(H in thousands)") == "(₹ in thousands)"
    assert normalise_rupee("H61,79,694 Crore") == "₹61,79,694 Crore"
    assert normalise_rupee("was H 16,450.08 crore") == "was ₹ 16,450.08 crore"
    assert normalise_rupee("C19,020 Crore") == "₹19,020 Crore"
    # must NOT touch these
    for s in ["H1 FY26", "H12025 (as per", "Tier I 1,234 crore", "Face value of H5 per share", "ICICI 1,23,456"]:
        assert normalise_rupee(s) == s


def test_extract_document_is_deterministic(demo_dir):
    a = extract_document(demo_dir / "demo_fy2026.pdf")
    b = extract_document(demo_dir / "demo_fy2026.pdf")
    assert [p.text for p in a] == [p.text for p in b]
