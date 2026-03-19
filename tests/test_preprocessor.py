# tests/test_preprocessor.py
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest
from modules.preprocessor import clean_text, preprocess, validate_input, ValidationError


class TestCleanText:
    def test_lowercase(self):
        assert clean_text("HELLO WORLD") == "hello world"

    def test_removes_special_characters(self):
        result = clean_text("hello! @world# $test%")
        assert "!" not in result and "@" not in result

    def test_removes_legal_citations(self):
        text = "As held in 1999 AIR 123 and (2021) 3 SCC 400, the principle is clear."
        result = clean_text(text)
        assert "AIR" not in result
        assert "SCC" not in result

    def test_collapses_whitespace(self):
        result = clean_text("hello     world")
        assert "  " not in result

    def test_empty_string(self):
        assert clean_text("") == ""

    def test_non_string_returns_empty(self):
        assert clean_text(None) == ""
        assert clean_text(123) == ""


class TestPreprocess:
    def test_returns_string(self):
        result = preprocess("This is a legal text about murder and IPC 302.")
        assert isinstance(result, str)

    def test_removes_stopwords(self):
        result = preprocess("the case is about a very important legal matter")
        # Common stopwords like 'the', 'is', 'a' should be removed
        tokens = result.split()
        assert "the" not in tokens
        assert "is"  not in tokens

    def test_result_not_empty_for_legal_text(self):
        text = ("The accused was charged under Section 302 IPC for murder. "
                "Eyewitness testimony and forensic evidence were presented.")
        result = preprocess(text)
        assert len(result.strip()) > 0

    def test_truncation(self):
        long_text = "legal case murder " * 10_000
        result = preprocess(long_text)
        # Should not hang or error
        assert isinstance(result, str)


class TestValidateInput:
    def test_valid_text(self):
        text = ("The accused was charged under Section 302 IPC for committing murder. "
                "The sessions court acquitted him on lack of evidence presented by prosecution.")
        result = validate_input(text)
        assert result == text.strip()

    def test_empty_text_raises(self):
        with pytest.raises(ValidationError):
            validate_input("")

    def test_whitespace_only_raises(self):
        with pytest.raises(ValidationError):
            validate_input("   ")

    def test_too_short_raises(self):
        with pytest.raises(ValidationError):
            validate_input("short")

    def test_minimum_length_boundary(self):
        # Exactly at boundary — 50 chars but likely fails post-processing check
        with pytest.raises(ValidationError):
            validate_input("a" * 50)  # 50 non-legal chars → too few tokens after preprocess


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
