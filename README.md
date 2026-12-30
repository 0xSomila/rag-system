# Ask the Handbook

Ask a question in everyday words and get a short answer from a company's own documents,
with sources. When two documents disagree, it says so and tells you which one wins. When the
answer isn't there, it says that too, and logs the question.

It runs on eight documents from **Marula Cycles, an invented bicycle shop**. The company,
its people, prices and rules are made up.

A real answer:

```text
> How much is a full service?

A full service costs R1,150, with any parts charged on top [1].

The older Price List 2025 (2025-02-01) differs: it shows R950 [2]. Use the 2026 price, as
that list is the approved one for prices.

Sources
[1] Price List 2026, 2026-03-01, APPROVED for prices: price-list-2026.md (Workshop)
[2] Price List 2025, 2025-02-01: price-list-2025.md (Workshop)

[about $0.017]
```

## How it works

```mermaid
flowchart LR
    D[Word, PDF and Markdown files] --> P[Split into passages]
    P --> O[Ollama turns text into vectors]
    O --> C[(Chroma)]
    P --> K[Keyword index]
    Q[Question] --> R[Claude rewords it]
    R --> C
    R --> K
    C --> M[Merge the rankings]
    K --> M
    M --> A[Claude answers with citations]
```

| File | What it does |
|---|---|
| `documents_reader.py` | Reads the files, splits them and swaps private names for neutral words |
| `chroma_store.py` | Keeps the vectors in Chroma; only new or changed text is embedded again |
| `search.py` | Searches by meaning and by keywords, then merges the two rankings |
| `ask.py` | Rewords the question, asks Claude and numbers the citations |
| `evaluate.py` | Scores the search on 32 questions |
| `chroma_walkthrough.py` | Teaches Chroma in six small steps |

## Choices worth a look

- **Conflicts.** `sources.json` gives each document a date and can mark it as approved, for
  everything or for one subject. The two price lists above disagree on purpose. It doesn't
  catch every conflict: asked about returns, it gave the approved 30 days but didn't mention
  that the old Staff Guide says 14.
- **Private names.** Names in `redactions.json` are replaced before anything is indexed or
  sent. The example is an invented customer; keep a real list out of git.
- **Local vectors.** Embeddings are made on your computer. Claude receives the question, the
  document and section titles, and the matching passages.

## How well search works

The share of questions where the right section is in the top 3 results. Casual questions avoid
the documents' own words ("I woke up with a fever"); direct ones use exact terms ("rota").

| Search | Casual (20) | Direct (12) |
|---|---|---|
| Keywords | 7 | 12 |
| Meaning | 17 | 12 |
| Both merged | 13 | 12 |
| Meaning, reworded by Claude | 19 | 11 |
| Both merged, reworded by Claude (used by `ask.py`) | 18 | 12 |

On these documents, adding keywords did not improve the total: with rewording, both ways find
30 of 32. Without rewording, keywords pull casual questions off course. This is a small
test set written by the project's author, and the reworded rows are from a single run on
30 December 2026, so expect small changes between runs.

## Run it

You need Python (tested with 3.14 on Windows), [Ollama](https://ollama.com) and, for answers, an Anthropic
API key.

    python -m venv .venv
    .venv\Scripts\python -m pip install -r requirements.txt
    ollama pull nomic-embed-text

On Mac or Linux, use `.venv/bin/python`. Copy `.env.example` to `.env` and add your key.

    .venv\Scripts\python ask.py "How much is a full service?"
    .venv\Scripts\python ask.py --dry-run "How much is a full service?"   # free, no key
    .venv\Scripts\python chroma_walkthrough.py                            # free, no key
    .venv\Scripts\python evaluate.py                                      # free, no key
    .venv\Scripts\python -m unittest                                      # free, no key

## Use your own documents

Replace the files in `documents/`, list them in `sources.json`, and change `COMPANY` in
`ask.py`. Rewrite the questions in `evaluate.py` to match. If the documents are private, add
`documents/`, `sources.json` and `redactions.json` to `.gitignore` before your first commit.

## Limits

- Each question stands alone; it doesn't remember the one before.
- Scanned PDFs need text recognition first.
- Answers can still be wrong. That's why every answer lists its sources.
