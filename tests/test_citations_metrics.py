import math

import pytest

from bankrag.citations import (check_numbers, digits_key, extract_numbers, format_citation,
                               parse_citation_ids)
from bankrag.index import SearchHit
from bankrag.metrics import (first_relevant_rank, group_coverage_at_k, hit_at_k, hit_rate_at_k,
                             latency_summary, mean_reciprocal_rank, reciprocal_rank)


def test_parse_citations():
    assert parse_citation_ids("Profit rose [S2]. Deposits [S1, S3] and [S2; S4].") == [2, 1, 3, 4]
    assert parse_citation_ids("no citations here") == []


def test_format_citation(demo_chunks):
    c = next(c for c in demo_chunks if 3 in c.pages)
    s = format_citation(SearchHit(chunk=c, score=0.5, rank=1), 2)
    assert s.startswith("[S2] Demo Bank (synthetic), Annual Report")
    assert c.filename in s and "PDF p" in s and str(c.page_start) in s


def test_digits_key_handles_indian_grouping():
    assert digits_key("27,14,715") == digits_key("2,714,715") == "2714715"
    assert digits_key("19.70") == digits_key("19.7") == "19.7"
    assert digits_key("8.00") == "8"


def test_extract_numbers_ignores_years_and_citations():
    nums = extract_numbers("In FY 2026 [S1] profit was ₹80,032 crore, up 12.88%.")
    assert nums == ["80,032", "12.88"]


def test_check_numbers():
    checks = check_numbers("Profit was ₹80,032 crore [S1], up 12.88%, total 99,999.",
                           cited_texts=["net profit grew by 12.88% to ₹80,032 crore"],
                           all_texts=["net profit grew by 12.88% to ₹80,032 crore", "other 99,999"])
    st = {c.number: (c.in_cited_source, c.in_any_retrieved) for c in checks}
    assert st == {"80,032": (True, True), "12.88": (True, True), "99,999": (False, True)}


def test_hit_and_rr():
    ranked = ["a", "b", "c", "d"]
    assert first_relevant_rank(ranked, {"c"}) == 3
    assert hit_at_k(ranked, {"c"}, 2) == 0.0 and hit_at_k(ranked, {"c"}, 3) == 1.0
    assert reciprocal_rank(ranked, {"c", "d"}) == pytest.approx(1 / 3)
    assert reciprocal_rank(ranked, {"c"}, k=2) == 0.0
    assert reciprocal_rank(ranked, set()) == 0.0


def test_hit_rate_and_mrr():
    runs = [["a", "b"], ["x", "y"], ["p", "q"]]
    rels = [{"a"}, {"y"}, {"z"}]
    assert hit_rate_at_k(runs, rels, 1) == pytest.approx(1 / 3)
    assert hit_rate_at_k(runs, rels, 2) == pytest.approx(2 / 3)
    assert mean_reciprocal_rank(runs, rels) == pytest.approx((1 + 0.5 + 0) / 3)
    with pytest.raises(ValueError):
        hit_rate_at_k(runs, rels[:2], 1)
    assert math.isnan(mean_reciprocal_rank([], []))


def test_group_coverage_and_latency():
    assert group_coverage_at_k(["d1", "d1", "d2"], [{"d1"}, {"d3"}], 3) == 0.5
    s = latency_summary([1, 2, 3, 4, 100])
    assert s["p50_ms"] == 3 and s["mean_ms"] == 22


def test_citation_variants_seen_in_real_outputs():
    assert parse_citation_ids("₹80,032 crore [S5, Table IV. Net Profit for the year].") == [5]
    assert parse_citation_ids("deposits were ₹5,975,642,12,27 (S1).") == [1]
    assert parse_citation_ids("see [S1], [S2]") == [1, 2]
    assert parse_citation_ids("in [Schedule 3] and (note 4)") == []


def test_fy_labels_are_not_numeric_claims():
    assert extract_numbers("net profit for FY2025-26 was ₹80,032 crore in FY 2024-25 terms") == ["80,032"]
