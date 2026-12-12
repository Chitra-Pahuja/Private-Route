"""Load synthetic data into a Chroma vector store.

Each email, note and calendar event becomes one document. Embeddings are made
locally with sentence-transformers, so nothing leaves the laptop.

Run from the repo root (rebuilds the store from scratch every time):
    python -m privateroute.ingest
"""
import json

from privateroute.config import CHROMA_DIR, COLLECTION, DATA_DIR, EMBED_MODEL


def to_text(rec: dict) -> str:
    """Turn one record into the text that gets embedded and later shown to the model."""
    if rec["type"] == "email":
        return (
            f"[Email {rec['id']}] From: {rec['from']} | Date: {rec['date']}\n"
            f"Subject: {rec['subject']}\n{rec['body']}"
        )
    if rec["type"] == "note":
        return f"[Note {rec['id']}] Date: {rec['date']}\nTitle: {rec['title']}\n{rec['body']}"
    return (
        f"[Calendar {rec['id']}] {rec['title']}\n"
        f"Start: {rec['start']} | End: {rec['end']} | Location: {rec['location']}"
    )


def load_records() -> list[dict]:
    records = []
    for name in ("emails.json", "notes.json", "calendar.json"):
        records += json.loads((DATA_DIR / name).read_text(encoding="utf-8"))
    return records


def get_collection(create: bool = False):
    import chromadb
    from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction

    client = chromadb.PersistentClient(path=str(CHROMA_DIR))
    embed = SentenceTransformerEmbeddingFunction(model_name=EMBED_MODEL)
    if create:
        try:
            client.delete_collection(COLLECTION)
        except Exception:
            pass  # did not exist yet
        return client.create_collection(COLLECTION, embedding_function=embed, metadata={"hnsw:space": "cosine"})
    return client.get_collection(COLLECTION, embedding_function=embed)


def main():
    records = load_records()
    col = get_collection(create=True)
    col.add(
        ids=[r["id"] for r in records],
        documents=[to_text(r) for r in records],
        metadatas=[
            {
                "type": r["type"],
                "date": r.get("date") or r.get("start", ""),
                "category": r.get("category", "note"),
            }
            for r in records
        ],
    )
    print(f"Ingested {col.count()} records into {CHROMA_DIR} (collection '{COLLECTION}').")


if __name__ == "__main__":
    main()
