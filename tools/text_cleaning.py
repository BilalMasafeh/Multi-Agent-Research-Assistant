import re


def clean_title(title: str, max_len: int = 120) -> str:
    """
    Cleans noisy search result titles.
    """
    if not title:
        return "Untitled"

    title = title.replace("\n", " ")
    title = " ".join(title.split())

    # Remove obvious search-result concatenation artifacts.
    repeated_phrases = [
        "Semantic Scholar",
        "ADS",
        "Intelligent LLM Orchestration",
        "Efficient scaling",
        "Accelerating Mixture-of-Experts",
    ]

    # If title looks like many unrelated titles merged together, keep first meaningful part.
    split_patterns = [
        r"(?<=Models)(?=[A-Z])",
        r"(?<=Experts)(?=[A-Z])",
        r"(?<=LLMs)(?=[A-Z])",
        r"\.\.\.",
    ]

    for pattern in split_patterns:
        parts = re.split(pattern, title)
        if parts and len(parts[0].strip()) >= 20:
            title = parts[0].strip()
            break

    # Remove PDF prefix noise.
    title = re.sub(r"^PDF\s+", "", title, flags=re.IGNORECASE).strip()

    # Hard trim if still too long.
    if len(title) > max_len:
        title = title[:max_len].rsplit(" ", 1)[0] + "..."

    return title or "Untitled"