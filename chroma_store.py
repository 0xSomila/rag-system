"""Keeps the snippets and their vectors in Chroma, a vector database saved in cache/chroma."""

import sys

import chromadb
from chromadb.config import Settings

import search

COLLECTION = "handbook"
BATCH = 1000


def open_collection(folder):
    """Open the database in a folder, creating it the first time."""
    client = chromadb.PersistentClient(
        path=str(folder), settings=Settings(anonymized_telemetry=False)
    )
    return client.get_or_create_collection(
        COLLECTION,
        # Compare directions, not lengths. Chroma's index takes shortcuts to stay fast on
        # millions of vectors; a high ef_search makes it look at nearly everything.
        configuration={"hnsw": {"space": "cosine", "ef_search": 2000}},
        embedding_function=None,  # we make the vectors ourselves, with Ollama
    )


class ChromaIndex:
    """Matches a question to snippets, then returns the full passages they came from."""

    def __init__(self, passages, embed=None):
        self.passages = passages
        self.collection = open_collection(search.CACHE / "chroma")
        self.owners = {}  # snippet id -> position of its passage
        self.sync(embed or (lambda texts: search.embed(texts, "document")))

    def sync(self, embed):
        """Make the database match the documents, embedding only what is new or changed."""
        records = {}
        for position, passage in enumerate(self.passages):
            details = {
                "file": passage["file"], "title": passage["title"], "place": passage["place"],
                "date": passage["date"], "approved": bool(passage.get("approved")),
            }
            for text in search.split_snippets(passage):
                # The id comes from the content, so any change makes a new record.
                key = search.fingerprint(search.EMBEDDING_MODEL, text, details)
                records[key] = (text, details)
                self.owners[key] = position
        saved = set(self.collection.get(include=[])["ids"])
        new, old = [k for k in records if k not in saved], list(saved - records.keys())
        if len(new) > 100:
            print(f"[indexing {len(new)} snippets, this can take a few minutes]", file=sys.stderr)
        if new:
            vectors = embed([records[key][0] for key in new])
            for start in range(0, len(new), BATCH):
                keys = new[start:start + BATCH]
                self.collection.add(
                    ids=keys,
                    embeddings=vectors[start:start + BATCH],
                    documents=[records[key][0] for key in keys],
                    metadatas=[records[key][1] for key in keys],
                )
        for start in range(0, len(old), BATCH):
            self.collection.delete(ids=old[start:start + BATCH])

    def search(self, question, count):
        found = self.collection.query(
            query_embeddings=search.embed([question], "query"),
            n_results=self.collection.count(),
            include=["distances"],
        )
        # Nearest snippet first; a passage ranks where its best snippet does.
        positions = dict.fromkeys(self.owners[key] for key in found["ids"][0])
        return [self.passages[i] for i in list(positions)[:count]]
