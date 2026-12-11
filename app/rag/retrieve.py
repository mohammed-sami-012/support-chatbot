from datetime import date

import chromadb

from app.config import CONFIG, ROOT
from app.embeddings import collection_name, embed_query, min_similarity
from app.rag.ingest import date_to_int

_collection = None
_collection_for = None


def _get_collection():
    global _collection, _collection_for
    name = collection_name()
    if _collection is None or _collection_for != name:
        client = chromadb.PersistentClient(path=str(ROOT / CONFIG["rag"]["chroma_path"]))
        _collection = client.get_collection(name)
        _collection_for = name
    return _collection


def allowed_levels(role: str) -> list[str]:
    """Which access levels a role may see. Unknown roles get customer access."""
    roles = CONFIG["security"]["role_access"]
    return roles.get(role, roles["customer"])


def _valid_filter(role: str, region: str, as_of_int: int) -> dict:
    """Metadata rules applied INSIDE the database, before any ranking."""
    return {"$and": [
        {"access_level": {"$in": allowed_levels(role)}},
        {"region": {"$in": [region, "all"]}},
        {"effective_int": {"$lte": as_of_int}},   # not future-dated
        {"expiry_int": {"$gte": as_of_int}},      # not expired
    ]}


def retrieve(query: str, role: str = "customer", region: str = "IN",
             as_of=None, top_k: int | None = None) -> list[dict]:
    """Return the best valid chunks for a question.

    as_of: the date the policy must be valid on. Defaults to today.
    """
    cfg = CONFIG["rag"]
    top_k = top_k or cfg["top_k"]
    as_of_int = date_to_int(as_of or date.today())
    col = _get_collection()
    where = _valid_filter(role, region, as_of_int)

    # 1. Newest valid version of every document, regardless of similarity.
    valid = col.get(where=where, include=["metadatas"])
    latest: dict[str, int] = {}
    for m in valid["metadatas"]:
        latest[m["doc_id"]] = max(latest.get(m["doc_id"], 0), m["version"])
    if not latest:
        return []

    # 2. Semantic search among valid chunks only.
    res = col.query(
        query_embeddings=[embed_query(query)],
        n_results=min(top_k * 3, len(valid["ids"])),
        where=where,
        include=["documents", "metadatas", "distances"],
    )

    threshold = min_similarity()
    hits = []
    for text, meta, dist in zip(res["documents"][0], res["metadatas"][0], res["distances"][0]):
        score = 1 - dist
        if score < threshold:
            continue
        if meta["version"] != latest[meta["doc_id"]]:
            continue
        hits.append({
            "text": text,
            "score": round(score, 3),
            "doc_id": meta["doc_id"],
            "version": meta["version"],
            "source_file": meta["source_file"],
            "effective_date": meta["effective_date"],
            "expiry_date": meta["expiry_date"],
        })
    return sorted(hits, key=lambda h: h["score"], reverse=True)[:top_k]