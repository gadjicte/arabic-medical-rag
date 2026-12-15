"""Optional answer-generation layer.

Retrieval and evaluation never touch this module: the pipeline runs
retrieval-only unless a provider is explicitly configured.

Providers
---------
``none``    (default) No model is called. The pipeline returns the retrieved
            documents with their citations.
``groq``    Groq's free tier. Needs ``GROQ_API_KEY`` in the environment.
            Small models such as llama-3.1-8b-instant are enough for grounding
            a short answer in three passages.
``ollama``  A local model served by Ollama (https://ollama.com). Needs Ollama
            running locally, for example ``ollama serve`` after
            ``ollama pull qwen2.5:1.5b-instruct``.

Both providers are called with ``urllib`` so the project keeps its small
dependency list. A provider failure never invents an answer: the pipeline
catches ``GenerationError`` and falls back to retrieval-only output.
"""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Any, Protocol, Sequence

from .config import GenerationConfig

SYSTEM_PROMPT = (
    "You answer questions using only the numbered passages provided by the user. "
    "Cite the passage you used as [1], [2] or [3]. "
    "If the passages do not contain the answer, say that the corpus does not cover it. "
    "Do not add facts that are not in the passages. "
    "Answer in the language of the question, in at most five sentences, "
    "and add a short reminder that this is general information and not a medical diagnosis."
)


class GenerationError(RuntimeError):
    """Raised when a generation provider cannot produce an answer."""


@dataclass(frozen=True)
class Passage:
    rank: int
    doc_id: str
    category: str
    text: str


class AnswerGenerator(Protocol):
    name: str

    def generate(self, question: str, passages: Sequence[Passage]) -> str:
        ...


def build_user_prompt(question: str, passages: Sequence[Passage]) -> str:
    blocks = [f"[{p.rank}] ({p.category}) {p.text}" for p in passages]
    return "Passages:\n" + "\n".join(blocks) + f"\n\nQuestion: {question}"


def _post_json(url: str, payload: dict[str, Any], headers: dict[str, str], timeout: int) -> dict[str, Any]:
    body = json.dumps(payload).encode("utf-8")
    request = urllib.request.Request(url, data=body, headers=headers, method="POST")
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:  # pragma: no cover - network dependent
        detail = exc.read().decode("utf-8", errors="replace")[:500]
        raise GenerationError(f"{url} returned HTTP {exc.code}: {detail}") from exc
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:  # pragma: no cover
        raise GenerationError(f"could not reach {url}: {exc}") from exc


class RetrievalOnlyGenerator:
    """No model. The pipeline formats the retrieved documents itself."""

    name = "none"

    def generate(self, question: str, passages: Sequence[Passage]) -> str:  # noqa: ARG002
        return ""


class GroqGenerator:
    """Groq chat completions (free tier, OpenAI-compatible endpoint)."""

    endpoint = "https://api.groq.com/openai/v1/chat/completions"

    def __init__(self, model: str, timeout_seconds: int = 60, api_key: str | None = None):
        self.model = model
        self.timeout_seconds = timeout_seconds
        self.api_key = api_key or os.environ.get("GROQ_API_KEY", "")
        self.name = f"groq:{model}"
        if not self.api_key:
            raise GenerationError(
                "GROQ_API_KEY is not set. Create a free key at https://console.groq.com "
                "and export GROQ_API_KEY, or run with --provider none."
            )

    def generate(self, question: str, passages: Sequence[Passage]) -> str:
        payload = {
            "model": self.model,
            "temperature": 0.2,
            "max_tokens": 512,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": build_user_prompt(question, passages)},
            ],
        }
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
            "User-Agent": "arabic-medical-rag/1.0",
        }
        data = _post_json(self.endpoint, payload, headers, self.timeout_seconds)
        try:
            return str(data["choices"][0]["message"]["content"]).strip()
        except (KeyError, IndexError, TypeError) as exc:
            raise GenerationError(f"unexpected Groq response: {json.dumps(data)[:300]}") from exc


class OllamaGenerator:
    """Local generation through Ollama's /api/chat endpoint."""

    def __init__(self, model: str, host: str = "http://localhost:11434", timeout_seconds: int = 120):
        self.model = model
        self.host = host.rstrip("/")
        self.timeout_seconds = timeout_seconds
        self.name = f"ollama:{model}"

    def generate(self, question: str, passages: Sequence[Passage]) -> str:
        payload = {
            "model": self.model,
            "stream": False,
            "options": {"temperature": 0.2},
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": build_user_prompt(question, passages)},
            ],
        }
        headers = {"Content-Type": "application/json", "User-Agent": "arabic-medical-rag/1.0"}
        data = _post_json(f"{self.host}/api/chat", payload, headers, self.timeout_seconds)
        message = data.get("message") or {}
        content = str(message.get("content", "")).strip()
        if not content:
            raise GenerationError(f"Ollama returned no content: {json.dumps(data)[:300]}")
        return content


def build_generator(cfg: GenerationConfig) -> AnswerGenerator:
    provider = (cfg.provider or "none").lower().strip()
    if provider in {"none", "retrieval", "off", ""}:
        return RetrievalOnlyGenerator()
    if provider == "groq":
        return GroqGenerator(cfg.groq_model, timeout_seconds=cfg.timeout_seconds)
    if provider == "ollama":
        return OllamaGenerator(
            cfg.ollama_model, host=cfg.ollama_host, timeout_seconds=cfg.timeout_seconds
        )
    raise ValueError(f"unknown generation provider {cfg.provider!r}; expected none, groq or ollama")
