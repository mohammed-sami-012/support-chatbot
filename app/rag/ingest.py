import argparse
import hashlib
import re

import chromadb
import yaml
from sentence_transformers import SentenceTransformer

from app.config import CONFIG, ROOT

COLLECTION = "support_docs"
DOCS_DIR = ROOT / "data" / "docs"
REQUIRED = ["doc_id", "version", "product", "region",
            "access_level", "effective_date", "expiry_date"]


def date_to_int(value) -> int:
    """2026-01-01 -> 20260101, so Chroma can filter dates numerically."""
    return int(str(value).replace("-", ""))


def parse_document(path):
    """Split a file into (metadata, body). Raises ValueError if invalid."""
    text = path.read_text(encoding="utf-8").replace("\r\n", "\n")
    match = re.match(r"^---\s*\n(.*?)\n---\s*\n(.*)$", text, re.DOTALL)
    if not match:
        raise ValueError("missing front matter")
    meta = yaml.safe_load(match.group(1)) or {}
    body = match.group(2).strip()
    missing = [k for k in REQUIRED if k not in meta]
    if missing:
        raise ValueError(f"missing metadata fields: {missing}")
    if not body:
        raise ValueError("empty document body")
    return meta, body


def chunk_text(body: str, size: int, overlap: int) -> list[str]:
    words = body.split()
    step = max(size - overlap, 1)
    chunks = []
    for start in range(0, len(words), step):
        chunks.append(" ".join(words[start:start + size]))
        if start + size >= len(words):
            break
    return chunks


def ingest(reset: bool = False) -> None:
    cfg = CONFIG["rag"]
    model = SentenceTransformer(cfg["embedding_model"])
    client = chromadb.PersistentClient(path=str(ROOT / cfg["chroma_path"]))

    if reset:
        try:
            client.delete_collection(COLLECTION)
        except Exception:
            pass
    col = client.get_or_create_collection(
        COLLECTION, metadata={"hnsw:space": "cosine"}
    )

    loaded, quarantined = 0, []
    for path in sorted(DOCS_DIR.glob("*.md")):
        try:
            meta, body = parse_document(path)
        except ValueError as err:
            quarantined.append((path.name, str(err)))
            continue

        chunks = chunk_text(body, cfg["chunk_words"], cfg["chunk_overlap"])
        # e5 models expect this prefix on documents
        embeddings = model.encode(
            [f"passage: {c}" for c in chunks], normalize_embeddings=True
        ).tolist()

        file_hash = hashlib.sha256(path.read_bytes()).hexdigest()
        base = {
            "doc_id": str(meta["doc_id"]),
            "version": int(meta["version"]),
            "product": str(meta["product"]),
            "region": str(meta["region"]),
            "access_level": str(meta["access_level"]),
            "effective_date": str(meta["effective_date"]),
            "expiry_date": str(meta["expiry_date"]),
            "effective_int": date_to_int(meta["effective_date"]),
            "expiry_int": date_to_int(meta["expiry_date"]),
            "source_file": path.name,
            "content_hash": file_hash,
        }
        col.upsert(
            ids=[f"{base['doc_id']}-v{base['version']}-{i}" for i in range(len(chunks))],
            documents=chunks,
            embeddings=embeddings,
            metadatas=[{**base, "chunk_index": i} for i in range(len(chunks))],
        )
        loaded += 1
        print(f"  loaded {path.name}: {len(chunks)} chunk(s)")

    print(f"\nDone. {loaded} documents loaded, {col.count()} chunks in database.")
    for name, reason in quarantined:
        print(f"  QUARANTINED {name}: {reason}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--reset", action="store_true",
                        help="wipe the database and rebuild")
    ingest(reset=parser.parse_args().reset)