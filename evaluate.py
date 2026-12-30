"""Checks whether search finds the right section for casual and for direct questions.

    python evaluate.py              compare keyword, vector and hybrid search (free)
    python evaluate.py reworded     also let Claude reword each question first, as ask.py
                                    does (32 small paid calls)
"""

import sys
from concurrent.futures import ThreadPoolExecutor

import anthropic
from dotenv import load_dotenv

import ask
import chroma_store
import search

TOP = 3

# question -> (file, section) that answers it. Each set was written before it was first run.
# CASUAL avoids the documents' own words, which is hard on keyword search. DIRECT uses exact
# names and terms, which is where keywords should help.
CASUAL = {
    "someone wants their money back for a bike they never rode": ("policies.md", "Returns"),
    "a guy left his bike with us months ago and won't answer": ("policies.md", "Repairs left behind"),
    "can I knock something off the price": ("policies.md", "Discounts"),
    "an angry woman is shouting at me, what do I do": ("policies.md", "Complaints"),
    "the frame snapped after a year, do we fix it": ("policies.md", "Warranty"),
    "I found a wallet under the bench": ("policies.md", "Lost property"),
    "what do we charge to fix a flat": ("price-list-2026.md", "Workshop"),
    "somewhere to keep my bike from June to August": ("price-list-2026.md", "Storage"),
    "a dozen colleagues want to ride together, is it cheaper": ("price-list-2026.md", "Weekly and group rates"),
    "they brought it back an hour after closing time on the form": ("rental-guide.md", "Late returns"),
    "her rental got nicked outside a cafe": ("rental-guide.md", "Stolen bicycles"),
    "can a 14 year old hire one alone": ("rental-guide.md", "Young riders"),
    "it's going to pour, can they come another day": ("rental-guide.md", "Bad weather"),
    "tourist stuck with a broken chain across town": ("rental-guide.md", "Breakdown on the road"),
    "how far can you go before it runs flat": ("electric-bicycles.md", "Range"),
    "the power pack looks puffy": ("electric-bicycles.md", "Damaged batteries"),
    "customer wants it to go faster than 25": ("electric-bicycles.md", "Speed limit"),
    "I want time off over Christmas": ("staff-guide.docx", "Holiday"),
    "I woke up with a fever": ("staff-guide.docx", "Sick days"),
    "I cut my hand on the wheel stand": ("workshop-safety.pdf", "page 1"),
}
DIRECT = {
    "wheel truing price": ("price-list-2026.md", "Workshop"),
    "child seat per day": ("price-list-2026.md", "Rentals"),
    "what is Thabo's job": ("staff-guide.docx", "Who to ask"),
    "red steel box": ("electric-bicycles.md", "Battery disposal"),
    "blue book": ("workshop-safety.pdf", "page 1"),
    "nitrile gloves": ("workshop-safety.pdf", "page 2"),
    "R4,000 excess": ("rental-guide.md", "Stolen bicycles"),
    "helmet returns": ("policies.md", "Returns"),
    "route briefing": ("price-list-2026.md", "Weekly and group rates"),
    "second-hand bicycles": ("meeting-notes-may.md", "Open questions"),
    "passport": ("rental-guide.md", "Identification"),
    "rota": ("staff-guide.docx", "Working hours"),
}
QUESTIONS = {**CASUAL, **DIRECT}


def found_near_top(library, question, mode, rewordings=()):
    best = library.search(question, mode, count=TOP, rewordings=rewordings)[:TOP]
    return QUESTIONS[question] in {(p["file"], p["place"].split(", part ")[0]) for p in best}


def main():
    passages = search.cached_passages()
    places = {(p["file"], p["place"].split(", part ")[0]) for p in passages}
    if missing := set(QUESTIONS.values()) - places:
        sys.exit(f"These sections no longer exist; update the questions: {missing}")
    try:
        library = search.Library(passages, chroma_store.ChromaIndex(passages))
        runs = [(mode, mode, {}) for mode in ("keyword", "vector", "hybrid")]
        if "reworded" in sys.argv:
            load_dotenv(search.ROOT / ".env")
            client = anthropic.Anthropic()
            with ThreadPoolExecutor(5) as pool:
                replies = pool.map(lambda q: ask.reword(client, q, passages)[0], QUESTIONS)
                runs.append(("hybrid + reworded", "hybrid", dict(zip(QUESTIONS, replies))))
        for name, mode, rewordings in runs:
            missed = [q for q in QUESTIONS
                      if not found_near_top(library, q, mode, rewordings.get(q, ()))]
            scores = [f"{len(group) - len(group.keys() & set(missed))}/{len(group)} {label}"
                      for label, group in (("casual", CASUAL), ("direct", DIRECT))]
            print(f"{name}: {', '.join(scores)} in the top {TOP}")
            for question in missed:
                print(f"    missed: {question}")
    except search.EmbeddingUnavailable as error:
        sys.exit(f"{error}. Run: ollama pull {search.EMBEDDING_MODEL}")


if __name__ == "__main__":
    main()
