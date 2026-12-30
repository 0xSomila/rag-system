"""Learn Chroma in six small steps, using a made-up bakery.

    python chroma_walkthrough.py            the six steps (nothing is saved)
    python chroma_walkthrough.py --inside   look inside the project's own database

Ollama has to be running. No Claude calls, so it's free.
"""

import sys

import chromadb
import numpy as np
from chromadb.config import Settings

import search

NOTES = {
    "hours": ("We open at 7am and close at 3pm, Monday to Saturday.", {"topic": "visit", "year": 2026}),
    "parking": ("Customers can leave their cars behind the shop for free.", {"topic": "visit", "year": 2025}),
    "cakes": ("Birthday cakes need three days' notice and a deposit.", {"topic": "orders", "year": 2026}),
    "refunds": ("If something is wrong with your order, we replace it the same day.", {"topic": "orders", "year": 2025}),
    "flour": ("All our bread is made with stoneground wheat from the Free State.", {"topic": "food", "year": 2026}),
}


def show(found):
    for key, text, distance in zip(found["ids"][0], found["documents"][0], found["distances"][0]):
        print(f"  {distance:.3f}  {key:8} {text}")


def ask(collection, question, **options):
    print(f'\n  "{question}"')
    show(collection.query(query_embeddings=search.embed([question], "query"),
                          n_results=2, **options))


def six_steps():
    print("1. MAKE A COLLECTION. It's like a table, but it can sort rows by meaning.")
    client = chromadb.EphemeralClient(settings=Settings(anonymized_telemetry=False))
    notes = client.create_collection(
        "bakery", configuration={"hnsw": {"space": "cosine"}}, embedding_function=None)

    print("\n2. ADD RECORDS. Each has an id, a vector, its text and some details (metadata).")
    texts = [text for text, _ in NOTES.values()]
    vectors = search.embed(texts, "document")
    notes.add(ids=list(NOTES), embeddings=vectors, documents=texts,
              metadatas=[details for _, details in NOTES.values()])
    print(f"  {notes.count()} records. Each vector is {vectors.shape[1]} numbers, starting "
          f"{np.round(vectors[0][:4], 3).tolist()}")

    print("\n3. SEARCH BY MEANING. The number is the distance: smaller means closer.")
    ask(notes, "Where do I put my vehicle?")
    ask(notes, "My loaf was stale, what now?")

    print("\n4. FILTER BY DETAILS. Only search the records you want.")
    ask(notes, "Where do I put my vehicle?", where={"topic": "orders"})
    ask(notes, "What do I need to know?",
        where={"$and": [{"topic": "visit"}, {"year": {"$gte": 2026}}]})

    print("\n5. CHANGE AND DELETE. A new text needs a new vector, or search uses the old meaning.")
    text = "We are closed for renovations until March."
    notes.update(ids=["hours"], documents=[text], embeddings=search.embed([text], "document"))
    notes.delete(ids=["flour"])
    ask(notes, "Are you open at the moment?")
    print(f"  {notes.count()} records left")

    print("\n6. IT ALWAYS ANSWERS. Nothing here is about rugby, but Chroma still returns the")
    print("   nearest records. That's why ask.py tells Claude to say when it can't find it.")
    ask(notes, "Who won the rugby?")


def inside_the_project():
    import chroma_store

    collection = chroma_store.ChromaIndex(search.cached_passages()).collection
    print(f"{collection.count()} snippets in {search.CACHE / 'chroma'}\n\nOne record:")
    record = collection.get(limit=1, include=["documents", "metadatas", "embeddings"])
    print(f"  id        {record['ids'][0][:16]}...\n  details   {record['metadatas'][0]}")
    print(f"  text      {record['documents'][0][:90]!r}...")
    print(f"  vector    {len(record['embeddings'][0])} numbers")

    question = "How much is a deposit?"
    query = search.embed([question], "query")
    print(f'\nClosest snippets to "{question}"')
    for label, options in (("all documents", {}), ("approved only", {"where": {"approved": True}})):
        found = collection.query(query_embeddings=query, n_results=3, **options)
        print(f"  {label}:")
        for details, distance in zip(found["metadatas"][0], found["distances"][0]):
            print(f"    {distance:.3f}  {details['title']} ({details['place']})")

    # Chroma's index takes shortcuts, so check it against comparing every vector.
    everything = collection.get(include=["embeddings"])
    vectors = np.array(everything["embeddings"])
    closeness = vectors @ query[0] / np.linalg.norm(vectors, axis=1) / np.linalg.norm(query[0])
    exact = {everything["ids"][i] for i in np.argsort(-closeness)[:10]}
    found = set(collection.query(query_embeddings=query, n_results=10)["ids"][0])
    print(f"\nOf the 10 truly closest snippets, Chroma found {len(exact & found)}.")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    try:
        inside_the_project() if "--inside" in sys.argv else six_steps()
    except search.EmbeddingUnavailable as error:
        sys.exit(f"{error}. Start Ollama, then run: ollama pull {search.EMBEDDING_MODEL}")
