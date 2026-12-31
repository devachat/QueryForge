"""NLP utilities for QueryForge: Enterprise RAG and Evaluation Platform:
1. Lexical normalization (tokenization, stopword removal, light lemmatization)
2. HR & Enterprise acronym/synonym query expansion
3. Structure-aware policy chunking (heading & paragraph boundaries)
4. Metadata enrichment (policy topic & entity extraction)
5. Query intent classification for routing
"""

import re
from typing import Any, Dict, List, Tuple

from langchain_text_splitters import RecursiveCharacterTextSplitter

_STOPWORDS = frozenset({
    "a", "an", "and", "are", "as", "at", "be", "been", "being", "by", "can",
    "could", "did", "do", "does", "for", "from", "had", "has", "have", "he",
    "her", "his", "how", "i", "if", "in", "into", "is", "it", "its", "may",
    "me", "might", "more", "most", "must", "my", "no", "not", "of", "on", "or",
    "our", "shall", "she", "should", "so", "such", "than", "that", "the",
    "their", "them", "then", "there", "these", "they", "this", "to", "was",
    "we", "were", "what", "when", "where", "which", "who", "will", "with",
    "would", "you", "your",
})

# Domain-specific HR & enterprise acronym / synonym map
HR_SYNONYMS: Dict[str, List[str]] = {
    "pto": ["paid", "time", "off", "vacation", "leave"],
    "wfh": ["work", "from", "home", "remote", "telecommute"],
    "fmla": ["family", "medical", "leave", "act"],
    "cobra": ["continuation", "health", "coverage", "insurance"],
    "hr": ["human", "resources", "personnel"],
    "pip": ["performance", "improvement", "plan"],
    "nda": ["non-disclosure", "confidentiality", "agreement"],
    "ill": ["sick", "medical", "illness", "health"],
    "sick": ["illness", "medical", "absence"],
    "fired": ["termination", "dismissal", "discharge"],
    "quit": ["resignation", "voluntary", "termination"],
    "pay": ["salary", "compensation", "wage", "payroll"],
    "salary": ["compensation", "pay", "wage", "review"],
    "holiday": ["holidays", "paid", "time", "off"],
}

# Topic keywords for policy metadata tagging
_TOPIC_RULES: List[Tuple[str, Tuple[str, ...]]] = [
    ("leave_and_pto", ("sick leave", "paid time off", "pto", "vacation", "holiday", "bereavement", "jury duty", "fmla", "maternity", "paternity", "parental leave")),
    ("conduct_and_harassment", ("harassment", "discrimination", "retaliation", "code of conduct", "ethics", "confidentiality", "conflict of interest")),
    ("compensation_and_benefits", ("salary", "compensation", "payroll", "overtime", "insurance", "401(k)", "benefits", "reimbursement", "bonus")),
    ("onboarding_and_employment", ("introductory period", "probationary", "onboarding", "employment status", "full-time", "part-time", "at-will")),
    ("performance_and_records", ("performance review", "personnel file", "disciplinary", "grievance", "termination", "resignation")),
    ("safety_and_workplace", ("safety", "osha", "workers compensation", "drug-free", "smoke-free", "emergency", "remote work")),
]


def _normalize_token(tok: str) -> str:
    if len(tok) > 4 and tok.endswith("ies"):
        return tok[:-3] + "y"
    if len(tok) > 4 and tok.endswith("ing"):
        return tok[:-3]
    if len(tok) > 3 and tok.endswith("s") and not tok.endswith("ss"):
        return tok[:-1]
    return tok


def nlp_tokenize(text: str, expand_synonyms: bool = False) -> List[str]:
    """Tokenize text with stopword removal, light normalization, and optional HR synonym expansion."""
    raw_tokens = re.findall(r"[a-z0-9]+(?:[-'][a-z0-9]+)?", text.lower())
    tokens: List[str] = []
    for tok in raw_tokens:
        if len(tok) <= 1 or tok in _STOPWORDS:
            continue
        norm = _normalize_token(tok)
        tokens.append(norm)
        if expand_synonyms and tok in HR_SYNONYMS:
            for syn in HR_SYNONYMS[tok]:
                tokens.append(_normalize_token(syn))
    return tokens


def expand_query_with_synonyms(query: str) -> str:
    """Append relevant HR synonym terms to a user query for dense/hybrid retrieval."""
    words = re.findall(r"[a-z0-9]+", query.lower())
    expansions: List[str] = []
    for w in words:
        if w in HR_SYNONYMS:
            expansions.extend(HR_SYNONYMS[w])
    if not expansions:
        return query
    unique_exp = list(dict.fromkeys(expansions))
    return f"{query} ({' '.join(unique_exp)})"


def extract_policy_metadata(text: str) -> Dict[str, Any]:
    """Extract policy topic tags and numeric duration mentions as ChromaDB-compatible scalar metadata."""
    lower = text.lower()
    matched_topics: List[str] = []
    for topic, keywords in _TOPIC_RULES:
        if any(kw in lower for kw in keywords):
            matched_topics.append(topic)

    durations = re.findall(r"\b\d+\s+(?:days?|weeks?|months?|years?|hours?)\b", lower)
    return {
        "policy_topic": matched_topics[0] if matched_topics else "general",
        "policy_topics_csv": ",".join(matched_topics) if matched_topics else "general",
        "has_duration_rule": len(durations) > 0,
    }


def split_text_structure_aware(
    text: str,
    chunk_size: int = 1000,
    chunk_overlap: int = 200,
) -> List[str]:
    """Split policy text prioritizing section headings and paragraph boundaries."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n\n", "\n\n", "\n", ". ", " ", ""],
    )
    return splitter.split_text(text)


def classify_query_intent(query: str) -> str:
    """Lightweight rule-based intent classifier for query routing.
    Returns one of: 'greeting', 'comparative', 'policy_question'.
    """
    q = query.strip().lower()
    if re.fullmatch(r"(hi|hello|hey|good\s+(morning|afternoon|evening)|thanks|thank\s+you)[!.]*", q):
        return "greeting"
    if any(kw in q for kw in ("compare", "difference between", "versus", "vs.", "vs ", "both ")):
        return "comparative"
    return "policy_question"
