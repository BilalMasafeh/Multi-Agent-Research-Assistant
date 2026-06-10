from urllib.parse import urlparse
import re


HIGH_QUALITY_DOMAINS = {
    "arxiv.org": 10,
    "aclanthology.org": 10,
    "openreview.net": 10,
    "pubmed.ncbi.nlm.nih.gov": 10,
    "pmc.ncbi.nlm.nih.gov": 10,
    "ncbi.nlm.nih.gov": 10,
    "ieee.org": 9,
    "ieeexplore.ieee.org": 10,
    "acm.org": 9,
    "dl.acm.org": 10,
    "sciencedirect.com": 9,
    "springer.com": 9,
    "link.springer.com": 10,
    "frontiersin.org": 9,
    "nature.com": 9,
    "asha.org": 9,
    "talkbank.org": 10,
    "fluency.talkbank.org": 10,
    "kaggle.com": 7,
    "zenodo.org": 9,
    "physionet.org": 9,
    "neurips.cc": 10,
    "research.google": 10,
    "semanticscholar.org": 9,
    "paperswithcode.com": 9,
    "huggingface.co": 8,
    "ibm.com": 8,
    "mistral.ai": 10,
    "deepseek.com": 9,
    "openai.com": 9,
    "anthropic.com": 9,
    "microsoft.com": 8,
    "nvidia.com": 9,
}

MEDIUM_QUALITY_DOMAINS = {
    "towardsdatascience.com": 6,
    "substack.com": 6,
    "cameronrwolfe.substack.com": 7,
    "wikipedia.org": 5,
    "linkedin.com": 4,
    "medium.com": 4,
}

BLOCKED_DOMAINS = [
    "dictionary.com",
    "cambridge.org",
    "merriam-webster.com",
    "thesaurus.com",
    "quora.com",
    "reddit.com",
    "pinterest.com",
    "facebook.com",
    "instagram.com",
    "tiktok.com",
    "scribd.com",
    "researchgate.net",
    "academia.edu",
    "liner.com",
    "mindstudio.ai",
    "billparker.ai",
]

LOW_QUALITY_KEYWORDS = [
    "dictionary",
    "thesaurus",
    "definition",
    "jobs",
    "course",
    "bootcamp",
    "advertisement",
    "sponsored",
    "login",
    "signup",
    "pricing",
    "download app",
]

SEARCH_OR_INDEX_PATTERNS = [
    "/search",
    "?q=",
    "&q=",
    "papers?q=",
    "site_search",
]


def get_domain(url: str) -> str:
    try:
        netloc = urlparse(url).netloc.lower()
        if netloc.startswith("www."):
            netloc = netloc[4:]
        return netloc
    except Exception:
        return ""


def normalize_url_for_duplicate_check(url: str) -> str:
    lowered = url.lower().strip()
    lowered = lowered.split("?")[0].split("#")[0]
    lowered = lowered.rstrip("/")

    # Normalize all arXiv formats to arxiv.org/abs/<id>
    arxiv_match = re.search(r"arxiv\.org/(abs|html|pdf)/(\d+\.\d+)(v\d+)?", lowered)
    if arxiv_match:
        return f"arxiv.org/abs/{arxiv_match.group(2)}"

    # Normalize ACL PDF/html
    lowered = lowered.replace(".pdf", "")
    return lowered


def is_search_or_index_page(url: str) -> bool:
    lowered = url.lower()
    return any(pattern in lowered for pattern in SEARCH_OR_INDEX_PATTERNS)


def is_blocked_source(url: str, title: str = "", snippet: str = "") -> bool:
    domain = get_domain(url)
    combined = f"{url} {title} {snippet}".lower()

    if any(blocked in domain for blocked in BLOCKED_DOMAINS):
        return True

    if any(keyword in combined for keyword in LOW_QUALITY_KEYWORDS):
        return True

    # Block search/listing pages, not real sources
    if is_search_or_index_page(url):
        # Exception: some URLs can contain query params but still be content.
        # For this project, search pages hurt source quality, so block them.
        return True

    return False


def source_quality_score(url: str, title: str = "", snippet: str = "", topic: str = "") -> int:
    domain = get_domain(url)
    combined = f"{title} {snippet} {url}".lower()
    topic_words = [w.lower() for w in topic.replace("-", " ").split() if len(w) > 3]

    score = 5

    for good_domain, domain_score in HIGH_QUALITY_DOMAINS.items():
        if domain == good_domain or domain.endswith("." + good_domain) or good_domain in domain:
            score = max(score, domain_score)

    for med_domain, domain_score in MEDIUM_QUALITY_DOMAINS.items():
        if med_domain in domain:
            score = max(score, domain_score)

    if "arxiv.org/abs" in url or "arxiv.org/html" in url or "arxiv.org/pdf" in url:
        score = max(score, 10)

    if "aclanthology.org" in domain:
        score = max(score, 10)

    if "openreview.net" in domain:
        score = max(score, 10)

    if "developer.nvidia.com/blog" in url:
        score = max(score, 9)

    if "huggingface.co/blog" in url:
        score = max(score, 9)

    if "huggingface.co/papers" in url:
        score -= 3

    if any(word in combined for word in [
        "paper",
        "survey",
        "benchmark",
        "architecture",
        "technical",
        "research",
        "stuttering",
        "disfluency",
        "speech disorder",
        "clinical",
        "dataset",
        "corpus",
    ]):
        score += 1

    if any(word in combined for word in ["official", "documentation", "docs", "technical blog"]):
        score += 1

    if topic_words:
        matched = sum(1 for word in topic_words if word in combined)
        if matched >= 2:
            score += 1
        elif matched == 0:
            score -= 2

    if "linkedin.com" in domain:
        score -= 3

    if "wikipedia.org" in domain:
        score -= 2

    if "medium.com" in domain:
        score -= 2

    if is_search_or_index_page(url):
        score -= 4

    return max(1, min(10, score))


def source_type_hint(url: str, title: str = "") -> str:
    domain = get_domain(url)
    combined = f"{url} {title}".lower()

    if "arxiv.org" in domain or "openreview.net" in domain or "aclanthology.org" in domain:
        return "academic_paper"

    if "developer.nvidia.com/blog" in combined:
        return "technical_blog_official"

    if any(d in domain for d in ["huggingface.co", "ibm.com", "mistral.ai", "openai.com", "anthropic.com"]):
        return "official_or_technical"

    if "wikipedia.org" in domain:
        return "encyclopedia_backup"

    if "medium.com" in domain or "substack.com" in domain or "towardsdatascience.com" in domain:
        return "technical_blog"

    if "linkedin.com" in domain:
        return "professional_blog_low_priority"

    return "general_web"
