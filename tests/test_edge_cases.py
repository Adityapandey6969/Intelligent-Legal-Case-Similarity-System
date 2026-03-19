# tests/test_edge_cases.py
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest
from modules.preprocessor import clean_text, preprocess, validate_input, ValidationError


class TestEdgeCases:

    # ── Input edge cases ────────────────────────────────────────
    def test_unicode_text(self):
        text = "The petitioner filed a writ petition under Article 226 of the Constitution."
        result = clean_text(text)
        assert isinstance(result, str)

    def test_numbers_only(self):
        result = clean_text("12345 6789 0000")
        assert result.strip() == ""

    def test_single_word(self):
        result = preprocess("murder")
        # Single legal word — might or might not be in stopwords
        assert isinstance(result, str)

    def test_very_long_citation_string(self):
        text = "See 2001 AIR 5, 2002 SCC 10, 2003 AIR 200 and 2004 SCC 300 for reference."
        result = clean_text(text)
        for keyword in ["AIR", "SCC"]:
            assert keyword not in result

    def test_repeated_text(self):
        text = "contract breach contract breach contract breach " * 100
        result = preprocess(text)
        assert isinstance(result, str)
        assert len(result) > 0

    def test_text_with_only_stopwords(self):
        # All legal stopwords → should return very short or empty after preprocess
        text = "honourable court petitioner respondent learned counsel submitted argued"
        result = preprocess(text)
        # Most of these are in legal_stopwords — result should be very short
        assert isinstance(result, str)

    # ── Validation edge cases ───────────────────────────────────
    def test_non_english_text(self):
        # Spanish text
        with pytest.raises(ValidationError):
            validate_input(
                "El acusado fue acusado de homicidio según el código penal. "
                "El tribunal lo absolvió por falta de pruebas suficientes en el juicio."
            )

    def test_numeric_heavy_text(self):
        # Mostly numbers and citations — after cleaning, might have too few tokens
        text = "Case 1234/2020 filed on 01/01/2020 with ref 2019 AIR 100 SCC 200."
        # Just check it doesn't crash
        try:
            validate_input(text)
        except ValidationError:
            pass  # Expected — not enough meaningful content

    def test_html_like_text(self):
        text = ("<div>The accused was charged under <b>Section 302 IPC</b> "
                "for committing murder in the first degree. The trial court "
                "found him guilty based on circumstantial evidence.</div>")
        result = clean_text(text)
        assert "<div>" not in result
        assert "<b>" not in result

    # ── Entity extraction edge cases ────────────────────────────
    def test_entity_extraction_empty(self):
        from modules.feature_extractor import extract_legal_entities
        result = extract_legal_entities("")
        assert isinstance(result, dict)
        assert "laws" in result

    def test_entity_match_score_both_empty(self):
        from modules.feature_extractor import entity_match_score
        e1 = {"laws": [], "organizations": [], "dates": [], "persons": [], "locations": []}
        e2 = {"laws": [], "organizations": [], "dates": [], "persons": [], "locations": []}
        score = entity_match_score(e1, e2)
        assert score == 0.5  # Neutral score for both empty

    def test_entity_match_score_identical(self):
        from modules.feature_extractor import entity_match_score
        e1 = {"laws": ["IPC 302"], "organizations": ["Supreme Court"],
              "dates": [], "persons": [], "locations": []}
        e2 = {"laws": ["IPC 302"], "organizations": ["Supreme Court"],
              "dates": [], "persons": [], "locations": []}
        score = entity_match_score(e1, e2)
        assert score == 1.0

    def test_entity_match_score_no_overlap(self):
        from modules.feature_extractor import entity_match_score
        e1 = {"laws": ["IPC 302"], "organizations": [], "dates": [], "persons": [], "locations": []}
        e2 = {"laws": ["CrPC 161"], "organizations": [], "dates": [], "persons": [], "locations": []}
        score = entity_match_score(e1, e2)
        assert score == 0.0

    # ── Hybrid score edge cases ─────────────────────────────────
    def test_hybrid_score_range(self):
        from modules.similarity_engine import compute_hybrid_score
        score = compute_hybrid_score(1.0, 1.0, 1.0)
        assert score == 1.0

        score = compute_hybrid_score(0.0, 0.0, 0.0)
        assert score == 0.0

        score = compute_hybrid_score(0.5, 0.5, 0.5)
        assert 0.0 <= score <= 1.0

    def test_confidence_levels(self):
        from modules.similarity_engine import get_confidence
        assert get_confidence(0.90) == "HIGH"
        assert get_confidence(0.80) == "MEDIUM"
        assert get_confidence(0.65) == "LOW"

    # ── Filter results edge cases ───────────────────────────────
    def test_filter_empty_results(self):
        from modules.similarity_engine import filter_results
        result = filter_results([])
        assert result[0].get("is_empty") is True

    def test_filter_all_below_threshold(self):
        from modules.similarity_engine import filter_results
        results = [
            {"hybrid_score": 0.30, "confidence": "LOW",
             "rank": 1, "case_title": "Test", "corpus_idx": 0}
        ]
        filtered = filter_results(results)
        assert filtered[0].get("is_empty") is True


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
