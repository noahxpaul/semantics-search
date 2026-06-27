
import argparse
from pathlib import Path
from xml.parsers.expat import model
from annotated_types import doc
import chromadb
from sentence_transformers import SentenceTransformer

# ── Configuration ─────────────────────────────────────────────────────────────
DOCS_DIR        = Path("docs")
CHROMA_PATH     = Path("chroma_data")
COLLECTION_NAME = "semantic_search"
MODEL_NAME      = "all-MiniLM-L6-v2"
DEFAULT_CHUNK_SIZE = 500
DEFAULT_OVERLAP    = 100


def ingest(chunk_size=500, overlap=100):

    docs = load_documents(DOCS_DIR)

    print(f"Loaded {len(docs)} documents")

    client = chromadb.PersistentClient(path=str(CHROMA_PATH))

    try:
        client.delete_collection(COLLECTION_NAME)
    except:
        pass

    collection = client.create_collection(COLLECTION_NAME)

    model = SentenceTransformer(MODEL_NAME)

    chunk_counter = 0

    for doc in docs:

        chunks = chunk_text(
        doc["text"],
        chunk_size,
        overlap
        )

        print(f"{doc['filename']} -> {len(chunks)} chunks")

        if not chunks:
            print(f"Skipping empty document: {doc['filename']}")
            continue

        embeddings = model.encode(chunks).tolist()

        ids = [
            f"{doc['filename']}_{i}"
            for i in range(len(chunks))
        ]

        metadatas = [
            {
                "source": doc["filename"],
                "chunk_index": i
            }
            for i in range(len(chunks))
        ]

        collection.add(
            ids=ids,
            documents=chunks,
            embeddings=embeddings,
            metadatas=metadatas
        )

        chunk_counter += len(chunks)

    print(f"Stored {chunk_counter} chunks")

def load_documents(docs_dir):

    docs = []

    for file in docs_dir.glob("*"):

        if file.suffix not in [".txt", ".md"]:
            continue

        docs.append({
            "filename": file.name,
            "text": file.read_text(encoding="utf-8")
        })

    return docs

def chunk_text(text, chunk_size, overlap):

    text = text.strip()

    if not text:
        return []

    chunks = []

    start = 0

    while start < len(text):

        end = start + chunk_size

        chunk = text[start:end].strip()

        if chunk:
            chunks.append(chunk)

        start += chunk_size - overlap

    return chunks

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Index docs into ChromaDB")
    parser.add_argument("--chunk-size", type=int, default=DEFAULT_CHUNK_SIZE)
    parser.add_argument("--overlap", type=int, default=DEFAULT_OVERLAP)

    args = parser.parse_args()

    ingest(
        chunk_size=args.chunk_size,
        overlap=args.overlap
    )

