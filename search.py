"""Finds the passages that best match a question, by keywords and by meaning."""

import hashlib
import json
from pathlib import Path

import numpy as np
import requests
from minsearch import Index

from documents_reader import list_files, load_passages

ROOT = Path(__file__).parent
DOCUMENTS = ROOT / "documents"
SOURCES = ROOT / "sources.json"
REDACTIONS = ROOT / "redactions.json"  # private names to replace
CACHE = ROOT / "cache"

OLLAMA_URL = "http://127.0.0.1:11434/api/embed"  # "localhost" adds 2 seconds a call on Windows
EMBEDDING_MODEL = "nomic-embed-text"
# Chosen by comparing options on a larger, private set of documents, not on this example.
SNIPPET_CHARS = 350
KEYWORD_WEIGHT = 0.5
# Claude's rewordings differ each time, so the user's own words count for more.
REWORDING_WEIGHT = 0.33
RESULTS = 6
# Approved documents can only win a conflict if Claude sees them, so always include some
# passages from each: more from those approved for everything than for one subject.
MIN_APPROVED, MIN_APPROVED_SUBJECT = 2, 1
MODES = ("hybrid", "vector", "keyword")


class EmbeddingUnavailable(Exception):
    """Ollama isn't running or doesn't have the embedding model."""


def embed(texts, kind):
    """Turn texts into vectors on this computer. kind is "document" or "query"."""
    vectors = []
    for start in range(0, len(texts), 32):
        # nomic-embed-text expects these prefixes.
        batch = [f"search_{kind}: {text}" for text in texts[start:start + 32]]
        try:
            reply = requests.post(
                OLLAMA_URL, json={"model": EMBEDDING_MODEL, "input": batch}, timeout=120
            )
        except requests.RequestException as error:
            raise EmbeddingUnavailable("Ollama isn't running") from error
        if not reply.ok:
            raise EmbeddingUnavailable(f"Ollama can't use {EMBEDDING_MODEL}: {reply.text[:200]}")
        vectors.extend(reply.json()["embeddings"])
    return np.array(vectors)


def fingerprint(*parts):
    return hashlib.sha256(json.dumps(parts).encode()).hexdigest()


def cached_passages():
    """Read the documents once, then reuse the result until a file changes."""
    code = (ROOT / "documents_reader.py").read_text(encoding="utf-8")
    files = [(p.name, p.stat().st_size, p.stat().st_mtime) for p in list_files(DOCUMENTS)]
    redactions = {}
    if REDACTIONS.exists():
        redactions = json.loads(REDACTIONS.read_text(encoding="utf-8"))
    key = fingerprint(code, SOURCES.read_text(encoding="utf-8"), files, redactions)
    path = CACHE / "passages.json"
    if path.exists():
        saved = json.loads(path.read_text(encoding="utf-8"))
        if saved["key"] == key:
            return saved["passages"]
    passages = load_passages(DOCUMENTS, SOURCES, redactions)
    CACHE.mkdir(exist_ok=True)
    path.write_text(json.dumps({"key": key, "passages": passages}), encoding="utf-8")
    return passages


def split_snippets(passage):
    """Cut a passage into small pieces, so one sentence on a topic isn't drowned out."""
    snippets, lines = [], []
    for line in passage["text"].splitlines():
        if lines and sum(map(len, lines)) + len(line) > SNIPPET_CHARS:
            snippets.append(lines)
            lines = []
        lines.append(line)
    snippets.append(lines)
    heading = [passage["title"]]
    if not passage["place"].startswith("page "):  # a section name says what the text is about
        heading.append(passage["place"])
    return ["\n".join([*heading, *lines]) for lines in snippets]


def merge_rankings(rankings, count, k=60):
    """Weighted reciprocal rank fusion. rankings is a list of (weight, passages)."""
    scores, found = {}, {}
    for weight, ranking in rankings:
        for position, passage in enumerate(ranking, start=1):
            found[passage["id"]] = passage
            scores[passage["id"]] = scores.get(passage["id"], 0) + weight / (k + position)
    return [found[i] for i in sorted(scores, key=scores.get, reverse=True)[:count]]


class Library:
    def __init__(self, passages, meanings=None):
        self.passages = passages
        self.meanings = meanings
        self.keywords = Index(
            text_fields=["title", "place", "text"],
            vectorizer_params={"stop_words": "english"},
        ).fit(passages)

    def search(self, question, mode="hybrid", count=RESULTS, rewordings=()):
        rankings = []
        queries = [(1.0, question), *((REWORDING_WEIGHT, text) for text in rewordings)]
        for importance, query in queries:
            if mode != "keyword":
                rankings.append((importance, self.meanings.search(query, len(self.passages))))
            if mode != "vector":
                weight = KEYWORD_WEIGHT if mode == "hybrid" else 1.0
                rankings.append((importance * weight, self.keywords.search(
                    query, boost_dict={"text": 2.0, "title": 0.5, "place": 0.5},
                    num_results=len(self.passages),
                )))
        ranked = merge_rankings(rankings, len(self.passages))
        best, rest = ranked[:count], ranked[count:]
        extra = []
        for file, approved in {p["file"]: p.get("approved") for p in ranked}.items():
            if approved:
                minimum = MIN_APPROVED if approved is True else MIN_APPROVED_SUBJECT
                missing = max(0, minimum - sum(p["file"] == file for p in best))
                extra += [p for p in rest if p["file"] == file][:missing]
        return best + extra
