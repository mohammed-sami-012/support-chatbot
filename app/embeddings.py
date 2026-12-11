import math
import os
import time

import httpx

from app.config import CONFIG

GEMINI_URL = "https://generativelanguage.googleapis.com/v1beta/models/{model}:batchEmbedContents"
BATCH = 50
_local_model = None


def provider() -> str:
    """EMBEDDING_PROVIDER env var overrides config.yaml (used on the server)."""
    name = os.getenv("EMBEDDING_PROVIDER") or CONFIG["embedding"]["provider"]
    if name not in ("local", "gemini"):
        raise ValueError(f"Unknown embedding provider: {name}")
    return name


def collection_name() -> str:
    # Separate collection per provider, because vector sizes differ.
    return f"support_docs_{provider()}"


def min_similarity() -> float:
    return CONFIG["embedding"]["min_similarity"][provider()]


def _local(texts: list[str], prefix: str) -> list[list[float]]:
    global _local_model
    if _local_model is None:
        # Imported here so the server never loads PyTorch in gemini mode.
        from sentence_transformers import SentenceTransformer
        _local_model = SentenceTransformer(CONFIG["embedding"]["local_model"])
    return _local_model.encode(
        [f"{prefix}: {t}" for t in texts], normalize_embeddings=True
    ).tolist()


def _normalize(vec: list[float]) -> list[float]:
    norm = math.sqrt(sum(x * x for x in vec)) or 1.0
    return [x / norm for x in vec]


def _gemini(texts: list[str], task_type: str) -> list[list[float]]:
    cfg = CONFIG["embedding"]
    key = os.getenv("GEMINI_API_KEY")
    if not key:
        raise RuntimeError("GEMINI_API_KEY is missing")
    model = cfg["gemini_model"]
    url = GEMINI_URL.format(model=model)

    vectors: list[list[float]] = []
    for i in range(0, len(texts), BATCH):
        body = {"requests": [{
            "model": f"models/{model}",
            "content": {"parts": [{"text": t}]},
            "taskType": task_type,
            "outputDimensionality": cfg["gemini_dimensions"],
        } for t in texts[i:i + BATCH]]}

        delay = 2
        for attempt in range(4):
            r = httpx.post(url, json=body, headers={"x-goog-api-key": key}, timeout=30)
            if r.status_code == 200:
                vectors += [_normalize(e["values"]) for e in r.json()["embeddings"]]
                break
            if r.status_code in (429, 500, 502, 503, 504) and attempt < 3:
                time.sleep(delay)
                delay *= 2
                continue
            raise RuntimeError(f"Gemini embedding error {r.status_code}: {r.text[:200]}")
    return vectors


def embed_documents(texts: list[str]) -> list[list[float]]:
    if provider() == "local":
        return _local(texts, "passage")
    return _gemini(texts, "RETRIEVAL_DOCUMENT")


def embed_query(text: str) -> list[float]:
    if provider() == "local":
        return _local([text], "query")[0]
    return _gemini([text], "RETRIEVAL_QUERY")[0]