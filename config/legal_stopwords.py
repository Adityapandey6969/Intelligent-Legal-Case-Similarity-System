# ─────────────────────────────────────────────────────────────
# config/legal_stopwords.py  –  Domain-specific stopword list
# ─────────────────────────────────────────────────────────────

LEGAL_STOPWORDS = [
    # Procedural / courtroom terms
    "honourable", "hon", "court", "petitioner", "respondent", "appellant",
    "appellee", "plaintiff", "defendant", "accused", "complainant",
    "learned", "counsel", "advocate", "solicitor", "attorney",
    "submitted", "argued", "contended", "stated", "pleaded", "urged",
    "versus", "order", "dated", "annexed", "hereinafter", "aforesaid",
    "herein", "thereof", "therein", "whereby", "wherein", "heretofore",
    "notwithstanding", "aforementioned", "abovementioned",

    # Judgment boilerplate
    "judgment", "judgement", "bench", "division", "single",
    "hearing", "perusal", "record", "matter", "present",
    "case", "cases", "appeal", "revision", "petition", "writ",
    "file", "filed", "filing", "coram", "bench",

    # Common legal filler
    "may", "shall", "would", "could", "said", "also",
    "thus", "therefore", "hence", "accordingly", "thereto",
    "whereas", "wheras", "upon", "per", "viz", "ie", "eg",
    "inter", "alia", "prima", "facie", "sine", "qua", "non",

    # Citation noise
    "supra", "infra", "ibid", "op", "cit", "loc",

    # Indian court specific
    "honble", "lordship", "ladyship", "justice", "judge",
    "session", "sessions", "magistrate", "registrar",
    "high", "supreme", "district", "civil", "criminal",
    "additional", "assistant", "chief", "principal",
]
