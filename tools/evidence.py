from __future__ import annotations

from collections import Counter
from typing import Any, Dict, List
from urllib.parse import urlparse


DOMAIN_TERMS = {
    "dataset": ["sep-28k", "fluencybank", "talkbank", "uclass", "corpus", "dataset"],
    "event_type": ["repetition", "prolongation", "block", "interjection", "disfluency", "stuttering"],
    "model": ["wav2vec", "whisper", "bert", "cnn", "rnn", "lstm", "hmm", "svm", "transformer"],
    "metric": ["accuracy", "precision", "recall", "f1", "f1-score", "auc"],
}


def source_domain(url: str) -> str:
    try:
        domain = urlparse(url).netloc.lower()
        return domain[4:] if domain.startswith("www.") else domain
    except Exception:
        return ""


def normalize_source_type(source: Dict[str, Any]) -> str:
    hint = str(source.get("source_type_hint", "")).lower()
    category = str(source.get("category", "")).lower()
    url = str(source.get("url", "")).lower()
    text = f"{source.get('title', '')} {source.get('content', '')[:1000]}".lower()

    if any(term in text + url + hint for term in ["sep-28k", "fluencybank", "talkbank", "uclass", "dataset", "corpus"]):
        return "dataset"
    if any(term in source_domain(url) for term in ["asha.org", "nih.gov", "ncbi.nlm.nih.gov"]):
        return "clinical_resource"
    if any(term in source_domain(url) for term in ["arxiv.org", "ieee.org", "acm.org", "springer", "frontiersin", "nature.com"]):
        return "academic_paper"
    if "documentation" in category or "docs" in url:
        return "documentation"
    if any(term in hint + category for term in ["official", "company_page"]):
        return "official_resource"
    if any(term in category for term in ["blog", "news", "article", "opinion"]):
        return "blog_or_article"
    if "seed_reference" in hint or url.startswith("seed://"):
        return "seed_reference"
    return "unknown"


def enrich_source_metadata(sources: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    enriched = []
    for source in sources:
        item = dict(source)
        item["domain"] = source_domain(item.get("url", ""))
        item["source_type"] = normalize_source_type(item)
        item["credibility_score"] = int(item.get("source_quality_score", item.get("credibility_score", 5)) or 5)
        item["classification_reason"] = item.get("classification_reason") or item.get("credibility_note", "")
        enriched.append(item)
    return enriched


def build_source_classification_rows(sources: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    rows = []
    for index, source in enumerate(enrich_source_metadata(sources), start=1):
        rows.append({
            "id": index,
            "title": source.get("title", "Untitled"),
            "url": source.get("url", ""),
            "domain": source.get("domain", ""),
            "source_type": source.get("source_type", "unknown"),
            "relevance_score": int(source.get("relevance_score", 0) or 0),
            "credibility_score": int(source.get("credibility_score", 0) or 0),
            "reason": source.get("classification_reason", ""),
        })
    return rows


def build_evidence_table(
    sources: List[Dict[str, Any]],
    entities: List[Dict[str, Any]] | None = None,
) -> List[Dict[str, Any]]:
    entities = entities or []
    source_rows = build_source_classification_rows(sources)
    entity_text = " ".join(str(e.get("text", "")) for e in entities).lower()
    combined = [
        (
            source,
            f"{source.get('title', '')} {source.get('snippet', '')} {source.get('content', '')}".lower(),
        )
        for source in sources
    ]

    claims = [
        {
            "claim": "Stuttering events can include repetitions, prolongations, blocks, and interjections.",
            "terms": ["repetition", "prolongation", "block", "interjection"],
            "fallback_type": "clinical_resource",
        },
        {
            "claim": "SEP-28k is relevant to stuttering event detection research.",
            "terms": ["sep-28k", "sep28k"],
            "fallback_type": "dataset",
        },
        {
            "claim": "FluencyBank/TalkBank and UCLASS are relevant speech fluency dataset resources.",
            "terms": ["fluencybank", "talkbank", "uclass"],
            "fallback_type": "dataset",
        },
        {
            "claim": "Self-supervised speech models such as wav2vec can support audio representation learning.",
            "terms": ["wav2vec"],
            "fallback_type": "academic_paper",
        },
        {
            "claim": "Whisper or ASR models can support transcript-oriented analysis but may miss acoustic stuttering cues.",
            "terms": ["whisper", "asr", "speech recognition"],
            "fallback_type": "academic_paper",
        },
        {
            "claim": "Evaluation should include accuracy, precision, recall, F1-score, and AUC when available.",
            "terms": ["accuracy", "precision", "recall", "f1", "auc"],
            "fallback_type": "seed_reference",
        },
        {
            "claim": "CNN, RNN, LSTM, HMM, SVM, and transformer models are plausible method families for speech classification.",
            "terms": ["cnn", "rnn", "lstm", "hmm", "svm", "transformer"],
            "fallback_type": "seed_reference",
        },
    ]

    evidence = []
    for claim in claims:
        match = find_best_source_match(combined, claim["terms"])
        confidence = "medium"
        if match:
            source = match
            summary = make_snippet(source, claim["terms"])
            if any(term in entity_text for term in claim["terms"]):
                confidence = "high"
        else:
            source = find_source_by_type(sources, claim["fallback_type"]) or (sources[0] if sources else {})
            summary = "Claim is supported only weakly by the collected source pack; verify in live mode."
            confidence = "low"

        evidence.append({
            "claim": claim["claim"],
            "evidence_summary": summary,
            "source": source.get("title", "No source available"),
            "source_url": source.get("url", ""),
            "source_type": normalize_source_type(source) if source else "unknown",
            "confidence": confidence,
        })

    return evidence


def summarize_evidence_by_type(evidence_rows: List[Dict[str, Any]]) -> Dict[str, int]:
    return dict(Counter(row.get("source_type", "unknown") for row in evidence_rows))


def find_best_source_match(combined_sources, terms: List[str]) -> Dict[str, Any] | None:
    best = None
    best_score = 0
    for source, text in combined_sources:
        score = sum(1 for term in terms if term in text)
        if score > best_score:
            best = source
            best_score = score
    return best if best_score > 0 else None


def find_source_by_type(sources: List[Dict[str, Any]], source_type: str) -> Dict[str, Any] | None:
    for source in sources:
        if normalize_source_type(source) == source_type:
            return source
    return None


def make_snippet(source: Dict[str, Any], terms: List[str], max_len: int = 230) -> str:
    text = f"{source.get('title', '')}. {source.get('content', '')}"
    lower = text.lower()
    positions = [lower.find(term) for term in terms if lower.find(term) >= 0]
    start = max(0, min(positions) - 60) if positions else 0
    snippet = " ".join(text[start:start + max_len].split())
    return snippet or source.get("snippet", "") or source.get("title", "")


def markdown_table(rows: List[Dict[str, Any]], columns: List[str]) -> str:
    if not rows:
        return "| " + " | ".join(columns) + " |\n|" + "|".join(["---"] * len(columns)) + "|\n"

    header = "| " + " | ".join(columns) + " |"
    sep = "|" + "|".join(["---"] * len(columns)) + "|"
    body = []
    for row in rows:
        body.append("| " + " | ".join(clean_cell(row.get(col, "")) for col in columns) + " |")
    return "\n".join([header, sep] + body)


def clean_cell(value: Any) -> str:
    text = str(value if value is not None else "")
    return text.replace("\n", " ").replace("|", "/").strip()
