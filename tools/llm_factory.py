import os
from dotenv import load_dotenv

from langchain_ollama import ChatOllama

try:
    from langchain_groq import ChatGroq
except Exception:
    ChatGroq = None


load_dotenv()


OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
OLLAMA_TIMEOUT_SECONDS = int(os.getenv("OLLAMA_TIMEOUT_SECONDS", "90"))

FAST_MODEL = os.getenv("FAST_MODEL", "qwen3:8b")
BACKUP_MODEL = os.getenv("BACKUP_MODEL", "llama3.1:8b")
MOE_MODEL = os.getenv("MOE_MODEL", "mixtral:8x7b")

USE_GROQ_FOR_WRITER = os.getenv("USE_GROQ_FOR_WRITER", "false").lower() == "true"
USE_GROQ_FOR_CRITIC = os.getenv("USE_GROQ_FOR_CRITIC", "false").lower() == "true"

GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
GROQ_WRITER_MODEL = os.getenv("GROQ_WRITER_MODEL", "llama-3.3-70b-versatile")
GROQ_CRITIC_MODEL = os.getenv("GROQ_CRITIC_MODEL", "llama-3.1-8b-instant")


def get_llm(
    role: str = "default",
    temperature: float = 0.1,
    num_ctx: int = 4096,
    num_predict: int = 1024,
):
    """
    Central LLM router.

    Routing strategy:
    - Writer Agent: Groq if enabled, otherwise Ollama MoE/local model.
    - Critic Agent: Groq if enabled, otherwise Ollama MoE/local model.
    - Other agents: local Ollama fast model.

    This gives the project:
    - Local-first baseline through Ollama.
    - Fast competition mode through Groq for Writer/Critic.
    - Optional Mixtral MoE support through Ollama.
    """

    role = (role or "default").lower().strip()

    if role == "writer" and USE_GROQ_FOR_WRITER:
        return get_groq_llm(
            model=GROQ_WRITER_MODEL,
            temperature=temperature,
            max_tokens=num_predict,
        )

    if role == "critic" and USE_GROQ_FOR_CRITIC:
        return get_groq_llm(
            model=GROQ_CRITIC_MODEL,
            temperature=temperature,
            max_tokens=num_predict,
        )

    if role in ["writer", "critic", "moe"]:
        return get_ollama_llm(
            model=MOE_MODEL,
            temperature=temperature,
            num_ctx=num_ctx,
            num_predict=num_predict,
        )

    return get_ollama_llm(
        model=FAST_MODEL,
        temperature=temperature,
        num_ctx=num_ctx,
        num_predict=num_predict,
    )


def get_ollama_llm(
    model: str,
    temperature: float = 0.1,
    num_ctx: int = 4096,
    num_predict: int = 1024,
):
    return ChatOllama(
        model=model,
        base_url=OLLAMA_BASE_URL,
        temperature=temperature,
        num_ctx=num_ctx,
        num_predict=num_predict,
        client_kwargs={"timeout": OLLAMA_TIMEOUT_SECONDS},
    )


def get_groq_llm(
    model: str,
    temperature: float = 0.1,
    max_tokens: int = 1024,
):
    if ChatGroq is None:
        raise ImportError(
            "langchain-groq is not installed. Run: pip install langchain-groq groq"
        )

    if not GROQ_API_KEY:
        raise ValueError(
            "GROQ_API_KEY is missing. Add it to your .env file."
        )

    return ChatGroq(
        model=model,
        api_key=GROQ_API_KEY,
        temperature=temperature,
        max_tokens=max_tokens,
    )


def get_runtime_label(role: str = "default") -> str:
    role = (role or "default").lower().strip()

    if role == "writer" and USE_GROQ_FOR_WRITER:
        return "Groq Cloud"

    if role == "critic" and USE_GROQ_FOR_CRITIC:
        return "Groq Cloud"

    return "Ollama local"


def get_model_name_for_role(role: str = "default") -> str:
    role = (role or "default").lower().strip()

    if role == "writer" and USE_GROQ_FOR_WRITER:
        return GROQ_WRITER_MODEL

    if role == "critic" and USE_GROQ_FOR_CRITIC:
        return GROQ_CRITIC_MODEL

    if role in ["writer", "critic", "moe"]:
        return MOE_MODEL

    return FAST_MODEL
