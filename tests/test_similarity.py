# tests/test_similarity.py
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest
from modules.similarity_engine import (
    compute_hybrid_score, get_confidence, filter_results
)


class TestHybridScore:
    def test_full_weight_check(self):
        # 0.7*0.9 + 0.2*0.8 + 0.1*0.5 = 0.63 + 0.16 + 0.05 = 0.84
        score = compute_hybrid_score(0.9, 0.8, 0.5)
        assert abs(score - 0.84) < 1e-3

    def test_zeros(self):
        assert compute_hybrid_score(0.0, 0.0, 0.0) == 0.0

    def test_ones(self):
        assert compute_hybrid_score(1.0, 1.0, 1.0) == 1.0

    def test_returns_float(self):
        result = compute_hybrid_score(0.5, 0.4, 0.3)
        assert isinstance(result, float)

    def test_rounded_to_4_decimals(self):
        result = compute_hybrid_score(0.123456789, 0.987654321, 0.5)
        assert result == round(result, 4)


class TestConfidence:
    def test_high(self):
        assert get_confidence(0.85) == "HIGH"
        assert get_confidence(1.00) == "HIGH"
        assert get_confidence(0.90) == "HIGH"

    def test_medium(self):
        assert get_confidence(0.75) == "MEDIUM"
        assert get_confidence(0.80) == "MEDIUM"
        assert get_confidence(0.849) == "MEDIUM"

    def test_low(self):
        assert get_confidence(0.60) == "LOW"
        assert get_confidence(0.74) == "LOW"
        assert get_confidence(0.00) == "LOW"


class TestFilterResults:
    def _make_result(self, score, confidence):
        return {
            "hybrid_score": score,
            "confidence": confidence,
            "rank": 1,
            "case_title": "Test Case",
            "corpus_idx": 0,
        }

    def test_high_confidence_kept(self):
        results = [self._make_result(0.90, "HIGH")]
        filtered = filter_results(results)
        assert len(filtered) == 1
        assert filtered[0]["display_badge"] == "✅ HIGH CONFIDENCE"
        assert filtered[0]["show_warning"] == False

    def test_medium_confidence_kept(self):
        results = [self._make_result(0.80, "MEDIUM")]
        filtered = filter_results(results)
        assert len(filtered) == 1
        assert "MODERATE" in filtered[0]["display_badge"]

    def test_low_confidence_kept_with_warning(self):
        results = [self._make_result(0.65, "LOW")]
        filtered = filter_results(results)
        assert len(filtered) == 1
        assert filtered[0]["show_warning"] == True
        assert len(filtered[0]["warning_message"]) > 0

    def test_below_threshold_rejected(self):
        results = [self._make_result(0.40, "LOW")]
        filtered = filter_results(results)
        assert filtered[0].get("is_empty") is True

    def test_empty_input(self):
        results = filter_results([])
        assert results[0].get("is_empty") is True
        assert "message" in results[0]

    def test_mixed_results(self):
        results = [
            self._make_result(0.92, "HIGH"),
            self._make_result(0.78, "MEDIUM"),
            self._make_result(0.62, "LOW"),
            self._make_result(0.30, "LOW"),  # Should be rejected
        ]
        filtered = filter_results(results)
        assert len(filtered) == 3  # 4th result rejected


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
