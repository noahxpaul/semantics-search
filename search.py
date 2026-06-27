
from pathlib import Path
import chromadb
from sentence_transformers import SentenceTransformer

# ── Configuration (must match ingest.py) ─────────────────────────────────────
CHROMA_PATH     = Path("chroma_data")
COLLECTION_NAME = "semantic_search"
MODEL_NAME      = "all-MiniLM-L6-v2"


def get_collection():
    client = chromadb.PersistentClient(path=str(CHROMA_PATH))

    try:
        return client.get_collection(COLLECTION_NAME)
    except Exception:
        return None

def search(
    query: str,
    n_results: int = 5,
    sources: list[str] = None,
    distance_threshold: float = None,
) -> list[dict]:

    if not query.strip():
        return []

    collection = get_collection()
    if collection is None:
        return []

    model = SentenceTransformer(MODEL_NAME)

    query_embedding = model.encode([query]).tolist()[0]

    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=n_results
    )

    output = []

    for doc, meta, dist in zip(
        results["documents"][0],
        results["metadatas"][0],
        results["distances"][0]
    ):

        if sources and meta["source"] not in sources:
            continue

        if distance_threshold is not None and dist > distance_threshold:
            continue

        output.append({
            "text": doc,
            "source": meta["source"],
            "chunk_index": meta["chunk_index"],
            "distance": dist,
            "score": 1 - dist
        })

    return output


def get_collection_stats():

    collection = get_collection()

    if collection is None:
        return {
            "total_chunks": 0,
            "unique_sources": 0,
            "source_names": []
        }

    data = collection.get()

    sources = {m["source"] for m in data["metadatas"]}

    return {
        "total_chunks": len(data["ids"]),
        "unique_sources": len(sources),
        "source_names": sorted(list(sources))
    }