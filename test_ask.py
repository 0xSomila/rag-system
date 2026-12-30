"""Offline checks with made-up documents. Run: python -m unittest -v"""

import contextlib
import io
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace as Obj
from unittest import mock

import numpy as np

import ask
import chroma_store
import documents_reader as reader
import search

PASSAGES = [
    {"id": 0, "file": "old.pdf", "title": "Old Prices", "date": "2026-01-01",
     "place": "page 1", "text": "A service costs R950."},
    {"id": 1, "file": "new.pdf", "title": "New Prices", "date": "2026-11-01",
     "place": "page 2", "text": "A service costs R1,150."},
    {"id": 2, "file": "repairs.md", "title": "Repairs", "date": "2026-11-01",
     "place": "Uncollected", "text": "Bicycles not collected in 60 days may be sold."},
]


def text_block(text, *passages):
    return Obj(type="text", text=text, citations=[
        Obj(title=f"{p['title']}, {p['date']}", source=f"{p['file']} ({p['place']})")
        for p in passages
    ])


class FakeClient:
    def __init__(self, *content, stop_reason="end_turn"):
        self.beta = Obj(messages=self)
        self.reply = Obj(content=content, stop_reason=stop_reason,
                         usage=Obj(input_tokens=1000, output_tokens=100))

    def create(self, **request):
        self.request = request
        return self.reply


class ReaderTest(unittest.TestCase):
    def test_split_keeps_every_line_and_overlaps(self):
        lines = [f"line {n} " + "x" * 90 for n in range(40)]
        parts = [part.splitlines() for part in reader.split(lines)]
        self.assertEqual({line for part in parts for line in part}, set(lines))
        self.assertEqual(parts[0][-reader.OVERLAP_LINES:], parts[1][:reader.OVERLAP_LINES])

    def test_split_handles_lines_longer_than_a_passage(self):
        lines = ["a" * 3000, "b" * 3000, "c" * 3000]
        text = "".join(reader.split(lines))
        self.assertTrue(all(line in text for line in lines))

    def test_files_without_a_sources_entry_are_still_read(self):
        with tempfile.TemporaryDirectory() as folder:
            Path(folder, "note.md").write_text("# Hours\nWe open at nine.", encoding="utf-8")
            Path(folder, "sources.json").write_text("{}", encoding="utf-8")
            (passage,) = reader.load_passages(folder, Path(folder, "sources.json"))
        self.assertEqual((passage["title"], passage["place"]), ("note", "Hours"))
        self.assertIn("nine", passage["text"])

    def test_private_names_are_replaced(self):
        names = {"Jane": "a lead", "Jane Doe": "a lead"}
        text = "Jane  Doe replied. JANE\nDoe's plan. Ask Jane. Janet stays."
        self.assertEqual(
            reader.redact(text, names),
            "a lead replied. a lead's plan. Ask a lead. Janet stays.",
        )


class SearchTest(unittest.TestCase):
    def open_index(self, passages, embed):
        """Use a throwaway in-memory database instead of the one on disk."""
        client = chroma_store.chromadb.EphemeralClient(
            settings=chroma_store.Settings(anonymized_telemetry=False))
        collection = client.get_or_create_collection(
            self.id()[-60:], configuration={"hnsw": {"space": "cosine"}}, embedding_function=None)
        with mock.patch.object(chroma_store, "open_collection", return_value=collection):
            return chroma_store.ChromaIndex(passages, embed)

    def test_hybrid_finds_what_keywords_miss(self):
        vectors = np.array([[0.1, 1], [0.1, 1], [1, 0.1]])
        library = search.Library(PASSAGES, self.open_index(PASSAGES, lambda texts: vectors))
        question = "he vanished"
        self.assertEqual(library.search(question, "keyword"), [])
        with mock.patch.object(search, "embed", return_value=np.array([[1.0, 0.1]])):
            self.assertEqual(library.search(question)[0]["id"], 2)

    def test_database_follows_the_documents(self):
        embed = mock.Mock(side_effect=lambda texts: np.ones((len(texts), 2)))
        self.open_index(PASSAGES, embed)
        changed = [PASSAGES[0], {**PASSAGES[1], "text": "A service costs R1,200."}]
        index = self.open_index(changed, embed)
        (texts,) = embed.call_args.args
        self.assertEqual(len(texts), 1)  # only the changed one is embedded again
        self.assertIn("R1,200", texts[0])
        saved = " ".join(index.collection.get()["documents"])
        self.assertEqual(index.collection.count(), 2)
        self.assertNotIn("R1,150", saved)
        self.assertNotIn("60 days", saved)

    def test_snippets_keep_every_line(self):
        lines = [f"line {n} " + "x" * 90 for n in range(20)]
        snippets = search.split_snippets({"title": "T", "place": "page 1", "text": "\n".join(lines)})
        self.assertGreater(len(snippets), 1)
        self.assertEqual([x for s in snippets for x in s.splitlines()[1:]], lines)

    def test_approved_passages_are_always_included(self):
        other = {"file": "x", "title": "Service", "date": "2026-01-01", "place": "page 1"}
        passages = [{**other, "id": n, "text": "service price " * 3} for n in range(20)]
        text = "price and many other unrelated words about company rules"
        passages.append({**other, "id": 20, "file": "rules", "approved": True, "text": text})
        passages.append({**other, "id": 21, "file": "card", "approved": "media", "text": text})
        found = search.Library(passages).search("service price", "keyword", count=5)
        self.assertEqual(len(found), 7)
        self.assertEqual({p["id"] for p in found[-2:]}, {20, 21})

    def test_the_users_own_words_count_for_more_than_a_rewording(self):
        other = {"file": "x", "title": "T", "date": "2026-01-01", "place": "page 1"}
        passages = [{**other, "id": 0, "text": "invoice timing"},
                    {**other, "id": 1, "text": "deposit rule"}]
        found = search.Library(passages).search("deposit", "keyword", rewordings=["invoice"])
        self.assertEqual([p["id"] for p in found], [1, 0])


class AnswerTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        patcher = mock.patch.object(ask, "GAPS", Path(folder.name) / "gaps.md")
        self.gaps = patcher.start()
        self.addCleanup(patcher.stop)
        self.library = search.Library(PASSAGES)

    def run_question(self, client, question="What does a service cost?"):
        output = io.StringIO()
        with contextlib.redirect_stdout(output), contextlib.redirect_stderr(io.StringIO()):
            ask.answer(client, self.library, question, "keyword")
        return output.getvalue()

    def test_citations_are_numbered_once_per_source(self):
        old, new, _ = PASSAGES
        output = self.run_question(FakeClient(
            text_block("R1,150 now.", new), text_block(" It was R950.", old, new)
        ))
        self.assertIn("R1,150 now. [1] It was R950. [2] [1]", output)
        self.assertIn("[1] New Prices, 2026-11-01: new.pdf (page 2)", output)
        self.assertFalse(self.gaps.exists())

    def test_request_carries_dated_passages_and_question(self):
        client = FakeClient(text_block("ok"))
        self.run_question(client)
        *results, question = client.request["messages"][0]["content"]
        self.assertIn("New Prices, 2026-11-01", [r["title"] for r in results])
        self.assertEqual(question["text"], "What does a service cost?")

    def test_approved_documents_are_labelled(self):
        approved = {**PASSAGES[1], "approved": True}
        self.assertEqual(ask.label(approved), "New Prices, 2026-11-01, APPROVED")
        approved["approved"] = "media prices"
        self.assertEqual(
            ask.label(approved), "New Prices, 2026-11-01, APPROVED for media prices"
        )
        self.assertEqual(ask.label(PASSAGES[0]), "Old Prices, 2026-01-01")

    def test_rewordings_widen_the_search(self):
        client = FakeClient(text_block("sold bicycles\nuncollected"))
        self.run_question(client, "he vanished")  # shares no words with the document
        *results, _ = client.request["messages"][0]["content"]
        self.assertEqual([r["title"] for r in results], ["Repairs, 2026-11-01"])

    def test_unanswered_questions_are_logged(self):
        self.run_question(FakeClient(text_block(ask.NOT_FOUND)), "Do you repair boats?")
        self.run_question(FakeClient(), "zebra")  # nothing matches, so Claude isn't asked
        log = self.gaps.read_text(encoding="utf-8")
        self.assertIn("Do you repair boats?", log)
        self.assertIn("zebra", log)

    def test_refusal_is_reported(self):
        self.assertIn("declined", self.run_question(FakeClient(stop_reason="refusal")))


if __name__ == "__main__":
    unittest.main()
