from pathlib import Path
from dotenv import load_dotenv
import os

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent.parent

OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
TOPIC_DEFAULT = os.getenv("TOPIC_DEFAULT", "Stuttering Events Detection Using AI")

FAST_MODEL = os.getenv("FAST_MODEL", "qwen3:8b")
BACKUP_MODEL = os.getenv("BACKUP_MODEL", "llama3.1:8b")
MOE_MODEL = os.getenv("MOE_MODEL", "mixtral:8x7b")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "nomic-embed-text")

DEMO_MODE = os.getenv("DEMO_MODE", "true").lower() == "true"
LIVE_SEARCH_ENABLED = os.getenv("LIVE_SEARCH_ENABLED", "false").lower() == "true"
PDF_EXPORT_ENABLED = os.getenv("PDF_EXPORT_ENABLED", "true").lower() == "true"
PLAYWRIGHT_ENABLED = os.getenv("PLAYWRIGHT_ENABLED", "false").lower() == "true"
CHROMA_ENABLED = os.getenv("CHROMA_ENABLED", "true").lower() == "true"
LLM_WRITER_ENABLED = os.getenv("LLM_WRITER_ENABLED", "false").lower() == "true"
LLM_ANALYZER_ENABLED = os.getenv("LLM_ANALYZER_ENABLED", "false").lower() == "true"
LLM_CLASSIFICATION_ENABLED = os.getenv("LLM_CLASSIFICATION_ENABLED", "false").lower() == "true"
LLM_NER_ENABLED = os.getenv("LLM_NER_ENABLED", "false").lower() == "true"
LLM_CRITIC_ENABLED = os.getenv("LLM_CRITIC_ENABLED", "false").lower() == "true"

MAX_SEARCH_RESULTS = int(os.getenv("MAX_SEARCH_RESULTS", "10"))
MAX_SOURCES_TO_SCRAPE = int(os.getenv("MAX_SOURCES_TO_SCRAPE", "8"))
MAX_NER_LLM_SOURCES = int(os.getenv("MAX_NER_LLM_SOURCES", "1"))
MAX_REVISIONS = int(os.getenv("MAX_REVISIONS", "0"))
OLLAMA_TIMEOUT_SECONDS = int(os.getenv("OLLAMA_TIMEOUT_SECONDS", "120"))
BROWSER_TIMEOUT_MS = int(os.getenv("BROWSER_TIMEOUT_MS", "6000"))
SCRAPE_TIMEOUT_SECONDS = int(os.getenv("SCRAPE_TIMEOUT_SECONDS", "6"))

REPORTS_DIR = BASE_DIR / os.getenv("REPORTS_DIR", "reports")
GENERATED_IMAGES_DIR = BASE_DIR / os.getenv("GENERATED_IMAGES_DIR", "generated_images")
CHROMA_DIR = BASE_DIR / os.getenv("CHROMA_DIR", "data/chroma")
DEMO_SOURCES_PATH = BASE_DIR / os.getenv(
    "DEMO_SOURCES_PATH",
    "data/demo_sources/stuttering_sources.json",
)
LOGS_DIR = BASE_DIR / "logs"
LATEST_MANIFEST_PATH = REPORTS_DIR / "latest_run_manifest.json"

for path in [REPORTS_DIR, GENERATED_IMAGES_DIR, CHROMA_DIR, LOGS_DIR]:
    path.mkdir(parents=True, exist_ok=True)

MODEL_ROLES = {
    "research": FAST_MODEL,
    "classification": FAST_MODEL,
    "ner": FAST_MODEL,
    "browser": FAST_MODEL,
    "analyzer": FAST_MODEL,
    "writer": MOE_MODEL,
    "illustration": FAST_MODEL,
    "critic": MOE_MODEL,
    "moe_analysis": MOE_MODEL,
}
