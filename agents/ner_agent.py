from typing import Dict, Any, List
from collections import Counter, defaultdict
import logging
import re
import spacy

from config.settings import MAX_NER_LLM_SOURCES
from tools.llm_factory import get_llm
from tools.json_utils import extract_json_array
from tools.schemas import NERResult


logger = logging.getLogger(__name__)

try:
    NLP = spacy.load("en_core_web_sm")
except Exception as exc:
    logger.warning("NER Agent: spaCy model en_core_web_sm is not available: %s", exc)
    NLP = None


TECHNOLOGY_TERMS = {
    "ai",
    "artificial intelligence",
    "llm",
    "llms",
    "large language model",
    "large language models",
    "nlp",
    "natural language processing",
    "transformer",
    "transformers",
    "moe",
    "moes",
    "mixture of experts",
    "mixture-of-experts",
    "sparse activation",
    "sparse computation",
    "expert routing",
    "router",
    "routing",
    "feed-forward network",
    "ffn",
    "pytorch",
    "tensorflow",
    "cuda",
    "gpu",
    "gpus",
    "cpu",
    "cpus",
    "inference",
    "training",
    "tensor parallelism",
    "model parallelism",
    "ollama",
    "langchain",
    "langgraph",
    "chromadb",
    "bert",
    "gpt",
    "gshard",
    "speech recognition",
    "automatic speech recognition",
    "asr",
    "wav2vec",
    "whisper",
    "cnn",
    "rnn",
    "lstm",
    "hmm",
    "svm",
}

MODEL_TERMS = {
    "mixtral",
    "mixtral 8x7b",
    "switch transformer",
    "deepseek-moe",
    "deepseek moe",
    "deepseek",
    "kimi k2",
    "kimi",
    "qwen",
    "qwen3",
    "llama",
    "llama 3",
    "llama3",
    "gemini",
    "gpt-4",
    "gpt-3",
    "palm",
    "moiie",
    "meld",
    "wav2vec",
    "whisper",
    "bert",
    "cnn",
    "rnn",
    "lstm",
    "hmm",
}

DATASET_TERMS = {
    "sep-28k",
    "sep28k",
    "fluencybank",
    "fluency bank",
    "talkbank",
    "uclass",
}

STUTTERING_EVENT_TERMS = {
    "repetition",
    "repetitions",
    "prolongation",
    "prolongations",
    "block",
    "blocks",
    "interjection",
    "interjections",
    "stuttering",
    "disfluency",
    "disfluencies",
}

METRIC_TERMS = {
    "accuracy",
    "precision",
    "recall",
    "f1",
    "f1-score",
    "auc",
}

TOOL_TERMS = {
    "ollama",
    "langgraph",
    "chromadb",
    "playwright",
    "weasyprint",
    "graphviz",
}

ORG_TERMS = {
    "google",
    "mistral ai",
    "mistral",
    "openai",
    "anthropic",
    "meta",
    "ibm",
    "hugging face",
    "huggingface",
    "microsoft",
    "nvidia",
    "deepseek ai",
    "asha",
    "american speech-language-hearing association",
    "university college london",
}

AUTHOR_SURNAME_TERMS = {
    "shazeer",
    "wang",
    "fedus",
    "lepikhin",
    "zhou",
    "zhang",
}

METHOD_TERMS = {
    "mixture of experts",
    "mixture-of-experts",
    "expert choice routing",
    "top-k routing",
    "top-2 routing",
    "load balancing",
    "expert parallelism",
    "expert pruning",
    "expert skipping",
    "quantization",
    "fine-tuning",
    "pre-training",
    "inference optimization",
    "sparse computation",
    "sparse activation",
}

BAD_ENTITIES = {
    "english",
    "figure",
    "fig",
    "table",
    "section",
    "abstract",
    "introduction",
    "conclusion",
    "references",
    "copyright",
    "license",
    "paper",
    "article",
    "page",
    "one",
    "two",
    "three",
    "four",
    "five",
    "first",
    "second",
    "third",
    "submitted",
    "accepted",
    "published",
    "preprint",
    "appendix",
    "author",
    "authors",
    "corresponding author",
    "email",
    "utc",
    "gmt",
    "al.",
    "et al.",
    "vol",
    "no",
    "pp",
    "pdf",
    "html",
    "latex",
}

ALLOWED_ENTITY_LABELS = {
    "PERSON",
    "ORG",
    "GPE",
    "LOC",
    "DATE",
    "NORP",
    "PRODUCT",
    "EVENT",
    "WORK_OF_ART",
    "LAW",
    "LANGUAGE",
    "TECHNOLOGY",
    "MODEL",
    "DATASET",
    "METHOD",
    "METRIC",
    "EVENT_TYPE",
    "TOOL",
    "INSTITUTION",
    "CLINICAL_TERM",
}


def ner_agent(state: Dict[str, Any]) -> Dict[str, Any]:
    """
    NER Agent:
    - Extracts entities using spaCy.
    - Corrects labels for AI/ML technologies, models, organizations, and methods.
    - Uses LLM-based extraction only on top sources for speed.
    - Aggregates clean entity frequencies and relationships.
    """
    sources = state.get("classified_sources", [])
    logs = state.get("logs", [])

    logs.append("NER Agent: extracting, correcting, and filtering named entities.")
    logger.info("NER Agent: extracting, correcting, and filtering named entities.")

    all_entities: List[Dict[str, Any]] = []

    for source_index, source in enumerate(sources):
        content = source.get("content", "")[:7000]
        url = source.get("url", "")
        title = source.get("title", "")

        if NLP:
            doc = NLP(content)

            for ent in doc.ents:
                text = clean_entity_text(ent.text)
                label = correct_entity_label(text, ent.label_)

                if not is_valid_entity(text, label):
                    continue

                all_entities.append({
                    "text": normalize_display_name(text),
                    "label": label,
                    "source_url": url,
                    "source_title": title,
                })

        # For speed: use LLM-based NER only on top sources.
        if source_index < MAX_NER_LLM_SOURCES:
            llm_entities = extract_entities_with_llm(content, url, title)
            all_entities.extend(llm_entities)

    normalized = aggregate_entities(all_entities)
    normalized = enrich_stuttering_entities(normalized, sources, state.get("topic", ""))
    relationships = build_simple_relationships(all_entities)

    logs.append(f"NER Agent: extracted {len(normalized)} unique cleaned entities.")
    logger.info("NER Agent: extracted %s unique cleaned entities.", len(normalized))

    return {
        **state,
        "entities": normalized,
        "entity_relationships": relationships,
        "status": "ner_completed",
        "logs": logs,
    }


def clean_entity_text(text: str) -> str:
    text = text.strip()
    text = text.replace("\n", " ")
    text = " ".join(text.split())

    # Remove trailing punctuation, but keep model names like GPT-4.
    text = text.strip(" ,;:()[]{}")

    # Convert citation-style years like 2024b -> 2024.
    year_suffix = re.match(r"^(\d{4})[a-z]$", text.lower())
    if year_suffix:
        return year_suffix.group(1)

    return text


def correct_entity_label(text: str, original_label: str) -> str:
    lowered = clean_entity_text(text).lower().strip()

    if lowered.isdigit() and len(lowered) == 4:
        return "DATE"

    if re.match(r"^\d{4}[a-z]$", lowered):
        return "DATE"

    if re.match(r"^\d{4}[-/]\d{1,2}[-/]\d{1,2}$", lowered):
        return "DATE"

    if lowered in BAD_ENTITIES:
        return "BAD"
    if lowered in AUTHOR_SURNAME_TERMS:
        return "PERSON"
    # Force important competition-specific labels.
    if lowered in {"moe", "moes", "mixture of experts", "mixture-of-experts"}:
        return "METHOD"

    if lowered in {"gpu", "gpus", "cpu", "cpus", "cuda", "pytorch", "tensorflow"}:
        return "TECHNOLOGY"

    if lowered in ORG_TERMS:
        return "INSTITUTION"

    if lowered in MODEL_TERMS:
        return "MODEL"

    if lowered in DATASET_TERMS:
        return "DATASET"

    if lowered in STUTTERING_EVENT_TERMS:
        if lowered in {"stuttering", "disfluency", "disfluencies"}:
            return "CLINICAL_TERM"
        return "EVENT_TYPE"

    if lowered in METRIC_TERMS:
        return "METRIC"

    if lowered in TOOL_TERMS:
        return "TOOL"

    if lowered in TECHNOLOGY_TERMS:
        return "TECHNOLOGY"

    if lowered in METHOD_TERMS:
        return "METHOD"

    if "mixture of experts" in lowered or "mixture-of-experts" in lowered:
        return "METHOD"

    if "expert" in lowered and any(
        word in lowered
        for word in ["routing", "pruning", "skipping", "parallelism", "selection"]
    ):
        return "METHOD"

    if "transformer" in lowered:
        if lowered in {"switch transformer"}:
            return "MODEL"
        return "TECHNOLOGY"

    if looks_like_ai_model_name(text):
        return "MODEL"

    if original_label == "DATE":
        return "DATE"

    if original_label == "ORG":
        if lowered in {
            "ai",
            "llm",
            "llms",
            "nlp",
            "moe",
            "moes",
            "ffn",
            "gpu",
            "gpus",
        }:
            return "TECHNOLOGY"
        return "INSTITUTION"

    if original_label == "PERSON":
        return "PERSON"

    if original_label in {"GPE", "LOC"}:
        return original_label

    if original_label == "PRODUCT":
        return "MODEL"

    if original_label in ALLOWED_ENTITY_LABELS:
        return original_label

    return "TECHNOLOGY"


def looks_like_ai_model_name(text: str) -> bool:
    cleaned = clean_entity_text(text)

    if len(cleaned) < 3:
        return False

    lowered = cleaned.lower()

    if lowered in BAD_ENTITIES:
        return False

    # Examples: GPT-4, Mixtral-8x7B, Qwen2.5, Llama-3.
    if re.search(r"[a-zA-Z]+\s*-?\s*\d+(\.\d+)?", cleaned):
        return True

    # Examples: MoIIE, GShard.
    uppercase_count = sum(1 for char in cleaned if char.isupper())
    lowercase_count = sum(1 for char in cleaned if char.islower())

    if uppercase_count >= 2 and lowercase_count >= 1:
        return True

    return False


def is_valid_entity(text: str, label: str) -> bool:
    if not text:
        return False

    text = clean_entity_text(text)
    lowered = text.lower().strip()

    if len(text) < 2:
        return False

    if label == "BAD":
        return False

    if lowered in BAD_ENTITIES:
        return False

    if label not in ALLOWED_ENTITY_LABELS:
        return False

    # Remove citation artifacts like [12].
    if re.match(r"^\[?\d+\]?$", lowered):
        return False

    # Remove version fragments like v1, v2.
    if re.match(r"^v\d+$", lowered):
        return False
        # Remove standalone parameter-size fragments like 4b, 26b, 27b
    if re.match(r"^\d+\s*b$", lowered):
        return False

    # Remove fragments like "4 27b"
    if re.match(r"^\d+\s+\d+\s*b$", lowered):
        return False

    # Remove very short lowercase fragments like vl, ml unless known terms
    if len(lowered) <= 2 and lowered.isalpha():
        if lowered not in {"ai"}:
            return False
    # Remove weird fragments ending with a dot.
    if lowered.endswith("."):
        return False

    # Remove "Liu et al" style as PERSON if it is too citation-like.
    if lowered.endswith(" et al") or lowered.endswith(" et al."):
        return False

    # Avoid generic single common words unless known.
    if len(lowered.split()) == 1 and lowered.isalpha():
        allowed_single_word = (
            lowered in TECHNOLOGY_TERMS
            or lowered in MODEL_TERMS
            or lowered in DATASET_TERMS
            or lowered in STUTTERING_EVENT_TERMS
            or lowered in METRIC_TERMS
            or lowered in TOOL_TERMS
            or lowered in ORG_TERMS
            or label in {"PERSON", "ORG", "DATE", "MODEL", "DATASET", "EVENT", "EVENT_TYPE", "METRIC", "TOOL", "CLINICAL_TERM"}
        )

        if not allowed_single_word:
            return False

    return True


def extract_entities_with_llm(content: str, url: str, title: str) -> List[Dict[str, Any]]:
    """
    LLM-based extraction focused on AI research entities.
    Runs only on top sources for speed.
    """
    llm = get_llm("ner", temperature=0.1, num_predict=800)

    prompt = f"""
You are a strict named entity extraction agent for stuttering event detection research.

Extract only important entities from the text.

Allowed entity types:
- PERSON: researchers/authors
- ORG: companies, universities, labs
- MODEL: AI models or model families
- TECHNOLOGY: software, frameworks, architectures, AI technologies
- METHOD: algorithms, training methods, routing methods, optimization methods
- DATASET: datasets or benchmarks
- DATE: years or important dates
- GPE/LOC: countries, cities, locations

Rules:
- Do NOT extract generic words like first, submitted, paper, section, table, figure.
- Label AI as TECHNOLOGY, not ORG.
- Label GPU, PyTorch, TensorFlow, CUDA as TECHNOLOGY, not MODEL.
- Label SEP-28k, FluencyBank, and UCLASS as DATASET.
- Label repetitions, prolongations, blocks, and interjections as EVENT.
- Label wav2vec, Whisper, BERT, CNN, RNN, LSTM, and HMM as MODEL or TECHNOLOGY.
- Return clean JSON only.

Text:
{content[:3500]}

Return ONLY a valid JSON array:
[
  {{"text": "SEP-28k", "label": "DATASET"}},
  {{"text": "FluencyBank", "label": "DATASET"}},
  {{"text": "repetitions", "label": "EVENT"}},
  {{"text": "wav2vec", "label": "MODEL"}}
]
"""

    try:
        try:
            structured_llm = llm.with_structured_output(NERResult)
            result: NERResult = structured_llm.invoke(prompt)
            items = [entity.model_dump() for entity in result.entities]
        except Exception as structured_exc:
            logger.warning(
                "Structured NER output failed, falling back to manual parsing for %s: %s",
                url,
                structured_exc,
            )
            response = llm.invoke(prompt)
            items = extract_json_array(response.content)
    except Exception as exc:
        logger.error("NER Agent: LLM entity extraction failed for %s: %s", url, exc)
        items = []

    entities = []

    for item in items:
        text = clean_entity_text(str(item.get("text", "")))
        label = str(item.get("label", "TECHNOLOGY")).strip().upper()

        label = correct_entity_label(text, label)

        if not is_valid_entity(text, label):
            continue

        entities.append({
            "text": normalize_display_name(text),
            "label": label,
            "source_url": url,
            "source_title": title,
        })

    return entities


def aggregate_entities(entities: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    counter = Counter()
    labels = {}
    sources = defaultdict(set)

    label_priority = {
        "METHOD": 7,
        "MODEL": 6,
        "TECHNOLOGY": 5,
        "ORG": 4,
        "PERSON": 3,
        "DATE": 2,
        "GPE": 1,
        "LOC": 1,
        "DATASET": 8,
        "EVENT_TYPE": 8,
        "METRIC": 7,
        "TOOL": 5,
        "INSTITUTION": 4,
        "CLINICAL_TERM": 6,
    }

    for ent in entities:
        text = clean_entity_text(ent.get("text", ""))
        label = ent.get("label", "TECHNOLOGY")

        if not is_valid_entity(text, label):
            continue

        key = canonical_entity_key(text)
        final_label = correct_entity_label(key, label)

        if not is_valid_entity(key, final_label):
            continue

        counter[key] += 1
        sources[key].add(ent.get("source_url", ""))

        old_label = labels.get(key)
        if old_label is None:
            labels[key] = final_label
        else:
            if label_priority.get(final_label, 0) > label_priority.get(old_label, 0):
                labels[key] = final_label

    output = []

    for key, freq in counter.most_common(100):
        final_text = normalize_display_name(key)
        final_label = labels.get(key, "TECHNOLOGY")

        # Force canonical labels after aggregation.
        if key == "mixture of experts":
            final_text = "Mixture of Experts"
            final_label = "METHOD"

        if key == "artificial intelligence":
            final_text = "Artificial Intelligence"
            final_label = "TECHNOLOGY"

        if key == "large language model":
            final_text = "Large Language Model"
            final_label = "TECHNOLOGY"

        if key == "natural language processing":
            final_text = "Natural Language Processing"
            final_label = "TECHNOLOGY"

        if key == "feed-forward network":
            final_text = "Feed-Forward Network"
            final_label = "TECHNOLOGY"

        if key == "gpu":
            final_text = "GPU"
            final_label = "TECHNOLOGY"

        if key == "meld":
            final_text = "MELD"
            final_label = "MODEL"

        output.append({
            "entity": final_text,
            "text": final_text,
            "type": final_label,
            "label": final_label,
            "frequency": freq,
            "source_urls": list(sources[key])[:5],
            "source_url": next(iter(sources[key]), ""),
            "source_title": "",
            "confidence": 0.75 if freq == 1 else 0.9,
            "evidence_snippet": f"Detected {freq} time(s) in collected source text.",
        })

    return output


def canonical_entity_key(text: str) -> str:
    lowered = clean_entity_text(text).lower().strip()

    aliases = {
        "moe": "mixture of experts",
        "moes": "mixture of experts",
        "mixture-of-experts": "mixture of experts",
        "llm": "large language model",
        "llms": "large language model",
        "ai": "artificial intelligence",
        "nlp": "natural language processing",
        "ffn": "feed-forward network",
        "gpu": "gpu",
        "gpus": "gpu",
        "cpu": "cpu",
        "cpus": "cpu",
        "large language models": "large language model",
        "moiie": "moiie",
        "sep28k": "sep-28k",
        "fluency bank": "fluencybank",
        "talkbank": "talkbank",
        "repetitions": "repetition",
        "prolongations": "prolongation",
        "blocks": "block",
        "interjections": "interjection",
        "disfluencies": "disfluency",
    }

    return aliases.get(lowered, lowered)


def normalize_display_name(text: str) -> str:
    lowered = clean_entity_text(text).lower().strip()

    special = {
        "moe": "Mixture of Experts",
        "moes": "Mixture of Experts",
        "mixture of experts": "Mixture of Experts",
        "mixture-of-experts": "Mixture of Experts",
        "llm": "Large Language Model",
        "llms": "Large Language Model",
        "large language model": "Large Language Model",
        "ai": "Artificial Intelligence",
        "artificial intelligence": "Artificial Intelligence",
        "nlp": "Natural Language Processing",
        "natural language processing": "Natural Language Processing",
        "gpt": "GPT",
        "bert": "BERT",
        "ffn": "Feed-Forward Network",
        "feed-forward network": "Feed-Forward Network",
        "gshard": "GShard",
        "openai": "OpenAI",
        "deepseek": "DeepSeek",
        "mixtral": "Mixtral",
        "pytorch": "PyTorch",
        "tensorflow": "TensorFlow",
        "cuda": "CUDA",
        "gpu": "GPU",
        "gpus": "GPU",
        "cpu": "CPU",
        "cpus": "CPU",
        "nvidia": "NVIDIA",
        "ibm": "IBM",
        "mistral ai": "Mistral AI",
        "hugging face": "Hugging Face",
        "meld": "MELD",
        "moiie": "MoIIE",
        "switch transformer": "Switch Transformer",
        "gpt-3": "GPT-3",
        "sep-28k": "SEP-28k",
        "sep28k": "SEP-28k",
        "fluencybank": "FluencyBank",
        "fluency bank": "FluencyBank",
        "uclass": "UCLASS",
        "talkbank": "TalkBank",
        "wav2vec": "wav2vec",
        "whisper": "Whisper",
        "cnn": "CNN",
        "rnn": "RNN",
        "lstm": "LSTM",
        "hmm": "HMM",
        "svm": "SVM",
        "asha": "ASHA",
        "university college london": "University College London",
        "repetition": "Repetition",
        "prolongation": "Prolongation",
        "block": "Block",
        "interjection": "Interjection",
        "stuttering": "Stuttering",
        "disfluency": "Disfluency",
    }

    return special.get(lowered, text)


def enrich_stuttering_entities(
    entities: List[Dict[str, Any]],
    sources: List[Dict[str, Any]],
    topic: str,
) -> List[Dict[str, Any]]:
    corpus = " ".join(
        [topic]
        + [
            f"{src.get('title', '')} {src.get('snippet', '')} {src.get('content', '')[:3000]}"
            for src in sources
        ]
    ).lower()

    existing = {canonical_entity_key(ent.get("text", "")) for ent in entities}
    additions = []

    labels = {}
    for term in DATASET_TERMS:
        labels[term] = "DATASET"
    for term in STUTTERING_EVENT_TERMS:
        labels[term] = "CLINICAL_TERM" if term in {"stuttering", "disfluency", "disfluencies"} else "EVENT_TYPE"
    for term in METRIC_TERMS:
        labels[term] = "METRIC"
    for term in {"wav2vec", "whisper", "bert", "cnn", "rnn", "lstm", "hmm"}:
        labels[term] = "MODEL"

    for term, label in labels.items():
        key = canonical_entity_key(term)
        if key in existing or term not in corpus:
            continue

        additions.append({
            "text": normalize_display_name(term),
            "label": label,
            "entity": normalize_display_name(term),
            "type": label,
            "frequency": max(1, corpus.count(term)),
            "source_urls": [],
            "source_title": "Collected source text",
            "source_url": "",
            "confidence": 0.82,
            "evidence_snippet": extract_term_snippet(corpus, term),
        })
        existing.add(key)

    return sorted(
        entities + additions,
        key=lambda item: (int(item.get("frequency", 0) or 0), item.get("text", "")),
        reverse=True,
    )


def extract_term_snippet(text: str, term: str, max_len: int = 180) -> str:
    idx = text.find(term)
    if idx < 0:
        return ""
    start = max(0, idx - 60)
    return " ".join(text[start:start + max_len].split())


def build_simple_relationships(entities: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    Simple co-occurrence relationships by source.
    """
    by_source = defaultdict(list)

    for ent in entities:
        text = ent.get("text", "")
        label = ent.get("label", "")

        if not is_valid_entity(text, label):
            continue

        by_source[ent.get("source_url", "")].append(ent)

    relationships = []
    seen = set()

    for url, ents in by_source.items():
        unique = []
        seen_texts = set()

        for ent in ents:
            txt = canonical_entity_key(ent["text"])

            if txt not in seen_texts:
                seen_texts.add(txt)
                unique.append(ent)

        for i in range(min(len(unique), 10)):
            for j in range(i + 1, min(len(unique), 10)):
                e1 = unique[i]["text"]
                e2 = unique[j]["text"]

                key = tuple(sorted([
                    canonical_entity_key(e1),
                    canonical_entity_key(e2),
                    url,
                ]))

                if key in seen:
                    continue

                seen.add(key)

                relationships.append({
                    "entity1": normalize_display_name(e1),
                    "entity2": normalize_display_name(e2),
                    "relation": "co-occurs_in_source",
                    "context": url,
                })

    return relationships[:120]
