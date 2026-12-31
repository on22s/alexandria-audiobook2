"""A check of a cast must not keep a book in the server's memory (#4782), and the Script tab must not hold the book lock
while it decodes a book, decode it twice, or judge the same book and cast again (#4783).

All text is synthetic. The older-reading cases reuse the fixtures of #4705.
"""
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
import gc
import hashlib
import importlib
import inspect
import json
from pathlib import Path
import tempfile
import threading
import unittest
from unittest.mock import patch

from hypothesis import example, given, strategies as st

from tests import hypothesis_profile  # noqa: F401 - install the shared deterministic profile
from book_state_transaction import ensure_book_state
from cast_list import get_cast_list_path
import paul_cast_names
import ruijerd_batch_script_jobs as script_batch_jobs
from routers import ruijerd_script_uploads
import source_encoding
import sylphiette_cast_context
from tests.refactor_patch_helpers import patch_family
from tests.script_router_family import SCRIPT_ROUTER_FAMILY
from tests.test_issue_4705_cast_older_reading import (
    POLISH, build_document, get_misread, patch_reading)

BOOK_HELPERS = ("_get_text_with_normalized_dashes", "_is_noun_capital_book", "_is_part_of_fuller_name_in_text",
                "_get_label_style", "_get_label_kind")


class Book(str):
    """A book that says when nothing holds it any more. A plain str can't have a weak reference or a finalizer."""
    live = 0

    def __new__(cls, text):
        cls.live += 1
        return super().__new__(cls, text)

    def __del__(self):
        type(self).live -= 1


def use_every_cache(book, name="ANNA"):
    """Fill the word index and the five other caches, and return what they say."""
    return (paul_cast_names.get_cast_label_attestation(name, book),
            paul_cast_names._get_text_with_normalized_dashes(book),
            paul_cast_names._is_noun_capital_book(book),
            paul_cast_names._is_part_of_fuller_name_in_text(name, book),
            paul_cast_names._get_label_style(name, book),
            paul_cast_names._get_label_kind(name, book))


def get_shared_sizes():
    return (len(paul_cast_names._ATTESTATION_TOKEN_CACHE),
            *(getattr(paul_cast_names, name).cache_info().currsize for name in BOOK_HELPERS))


def clear_shared_caches(test):
    def clear():
        paul_cast_names._ATTESTATION_TOKEN_CACHE.clear()
        for name in BOOK_HELPERS:
            getattr(paul_cast_names, name).cache_clear()
    clear()
    test.addCleanup(clear)


class BookTextCacheTests(unittest.TestCase):
    def setUp(self):
        clear_shared_caches(self)

    def test_every_helper_that_caches_by_book_text_is_scoped(self):
        """A new cached helper with a ``text`` argument must use the scope too."""
        cached = {name for name, helper in vars(paul_cast_names).items()
                  if hasattr(helper, "cache_clear") and "text" in inspect.signature(helper).parameters}
        self.assertEqual(set(BOOK_HELPERS), cached)
        with paul_cast_names.book_text_cache_scope():
            use_every_cache(Book("Then Anna Bell spoke to Anna. " * 9))
        self.assertEqual((0,) * 6, get_shared_sizes())

    def test_a_scope_releases_every_book_when_it_ends(self):
        gc.collect()
        before = Book.live
        with paul_cast_names.book_text_cache_scope():
            for number in range(5):
                use_every_cache(Book(f"Then Anna Bell spoke to Anna in chapter {number}. " * 9))
            self.assertGreater(Book.live, before, "the control must be cached")
        gc.collect()
        self.assertEqual(before, Book.live)

    def test_a_scope_that_ends_with_an_error_releases_the_book_too(self):
        gc.collect()
        before = Book.live
        with self.assertRaises(ZeroDivisionError), paul_cast_names.book_text_cache_scope():
            use_every_cache(Book("Then Anna Bell spoke to Anna. " * 9))
            raise ZeroDivisionError
        gc.collect()
        self.assertEqual(before, Book.live)
        use_every_cache("Then Anna spoke. ")
        self.assertNotIn(0, get_shared_sizes(), "after the scope, a build uses the shared caches again")

    def test_a_scope_reads_one_book_once_for_each_question(self):
        book = "Then Anna Bell spoke to Anna. " * 9
        with paul_cast_names.book_text_cache_scope(), \
                patch.object(paul_cast_names, "remove_silent_word_characters",
                             wraps=paul_cast_names.remove_silent_word_characters) as clean, \
                patch.object(paul_cast_names, "_is_cast_group_or_plural_label",
                             wraps=paul_cast_names._is_cast_group_or_plural_label) as kind:
            first = [use_every_cache(book) for _ in range(3)]
            with paul_cast_names.book_text_cache_scope():       # An inner scope is the same scope.
                first.append(use_every_cache(book))
            first.append(use_every_cache(book))
            self.assertEqual(1, sum(call.args[0] is book for call in clean.call_args_list))
            self.assertEqual(1, kind.call_count)
        self.assertEqual([first[0]] * 5, first)

    def test_a_scope_leaves_the_caches_of_a_build_alone(self):
        book = "Then Anna spoke. "
        use_every_cache(book)
        index = paul_cast_names._get_attestation_tokens(book)[2]
        before = get_shared_sizes()
        with paul_cast_names.book_text_cache_scope():
            use_every_cache("Then Tom spoke. ", "TOM")
        self.assertEqual(before, get_shared_sizes())
        self.assertIs(index, paul_cast_names._get_attestation_tokens(book)[2])

    def test_scopes_in_many_threads_stay_apart_and_give_the_same_answers(self):
        books = [f"Then Anna Bell{'e' * number} spoke to Anna-Lee near the old\u00ad mill in chapter {number}. " * 9 for number in range(6)]
        expected = [use_every_cache(book) for book in books]
        clear_shared_caches(self)
        start = threading.Barrier(8, timeout=20)

        def check(worker):
            start.wait()
            answers = []
            for turn in range(40):
                number = (worker + turn) % len(books)
                with paul_cast_names.book_text_cache_scope():
                    answers.append((number, use_every_cache(books[number]), use_every_cache(books[number - 1])))
            return answers

        with ThreadPoolExecutor(max_workers=8) as pool:
            for answers in pool.map(check, range(8)):
                for number, answer, other in answers:
                    self.assertEqual((expected[number], expected[number - 1]), (answer, other))
        self.assertEqual((0,) * 6, get_shared_sizes())

    @given(st.text("Aa\u00adnN-. \u200b蓮さん", max_size=40), st.sampled_from(("ANNA", "ANNA NAN", "蓮-SAN", "蓮", "AN-NA")))
    @example("a An\u00adna-Nan. 蓮-san ", "蓮-SAN")
    def test_a_scope_never_changes_an_answer(self, text, name):
        expected = use_every_cache(text, name)
        with paul_cast_names.book_text_cache_scope():
            self.assertEqual([expected] * 2, [use_every_cache(text, name) for _ in range(2)])


class DigestCacheTests(unittest.TestCase):
    def test_a_result_is_computed_once_and_the_oldest_unused_one_goes_first(self):
        cache, asked = script_batch_jobs.DigestCache(2), []

        def ask(key):
            return cache.get(key, lambda: asked.append(key) or key.upper())
        self.assertEqual(["A", "B", "A", "C", "A", "B"], [ask(key) for key in "abacab"])
        self.assertEqual(["a", "b", "c", "b"], asked)

    def test_a_false_result_counts_and_an_error_does_not(self):
        cache, results = script_batch_jobs.DigestCache(2), iter((ValueError("busy"), False))

        def compute():
            result = next(results)
            if isinstance(result, Exception):
                raise result
            return result
        with self.assertRaises(ValueError):
            cache.get("a", compute)
        self.assertEqual([False, False], [cache.get("a", compute) for _ in range(2)])

    def test_threads_do_not_wait_for_each_other_or_break_the_limit(self):
        cache, inside = script_batch_jobs.DigestCache(3), threading.Barrier(2, timeout=10)
        with ThreadPoolExecutor(max_workers=2) as pool:     # Both compute at once. A lock around compute() would time out.
            self.assertEqual(["a", "b"], list(pool.map(lambda key: cache.get(key, lambda: inside.wait() < 2 and key), "ab")))
        with ThreadPoolExecutor(max_workers=8) as pool:
            keys = [number % 7 for number in range(4000)]
            self.assertEqual(keys, list(pool.map(lambda key: cache.get(key, lambda: key), keys)))
        self.assertEqual(3, len(cache._entries))


class IngestStatusTests(unittest.TestCase):
    """The Script tab, through the real route."""

    def setUp(self):
        for name, module in (("_SOURCE_FACTS", ruijerd_script_uploads), ("_OLDER_READING_VERDICTS", script_batch_jobs)):
            if hasattr(module, name):       # The fixtures of #4705 read the same bytes with different decoders.
                size = getattr(module, name)._maxsize       # An app cache that keeps nothing must fail here too.
                patcher = patch.object(module, name, script_batch_jobs.DigestCache(size))
                patcher.start()
                self.addCleanup(patcher.stop)

    def open_book(self, stack, raw=None):
        from tests.test_single_narrator_source_preview import SingleNarratorSourcePreviewTests
        root = Path(stack.enter_context(tempfile.TemporaryDirectory()))
        client, source, _ = SingleNarratorSourcePreviewTests().fixture(root, stack, "Chapter 1\n\nAnna said “hello”.\n")
        if raw is not None:
            source.write_bytes(raw)
        stack.enter_context(patch_family(SCRIPT_ROUTER_FAMILY, "SCRIPT_PATH", str(root / "annotated_script.json")))
        return client, root, source

    def write_cast(self, root, source, document):
        path = Path(get_cast_list_path(str(source), str(root)))
        path.parent.mkdir(exist_ok=True)
        path.write_text(json.dumps(document), encoding="utf-8")
        return path

    def test_one_look_decodes_the_book_once_and_the_next_one_not_at_all(self):
        with ExitStack() as stack:
            client, root, source = self.open_book(stack)
            decode = stack.enter_context(patch("source_encoding.get_decoded_source_text",
                                               wraps=source_encoding.get_decoded_source_text))
            first = client.get("/api/script/ingest-status")
            self.assertEqual(200, first.status_code, first.text)
            self.assertEqual(1, decode.call_count)
            self.assertEqual(first.json(), client.get("/api/script/ingest-status").json())
            self.assertEqual(1, decode.call_count, "the same bytes need no second look")
            self.assertEqual(["book_token", "source_name", "imported_source_name", "source_sha256", "encoding", "total_chars",
                              "truncated", "word_count", "chapter_count", "estimated_minutes"], list(first.json()["source"]))
            source.write_text("Tom left. Anna stayed.", encoding="utf-8")
            changed = client.get("/api/script/ingest-status").json()["source"]
            self.assertEqual((4, 0, 22), (changed["word_count"], changed["chapter_count"], changed["total_chars"]))
            self.assertEqual(2, decode.call_count)

    def test_a_book_with_the_same_bytes_keeps_its_own_identity(self):
        with ExitStack() as stack:
            client, root, source = self.open_book(stack)
            first = client.get("/api/script/ingest-status").json()["source"]
            other = root / "other.txt"
            other.write_bytes(source.read_bytes())
            (root / "state.json").write_text(json.dumps(
                {"active_book_id": "two", "book_generation": "two", "input_file_path": str(other)}))
            second = client.get("/api/script/ingest-status").json()["source"]
            self.assertEqual("other.txt", second["source_name"])
            self.assertNotEqual(first["book_token"], second["book_token"])
            self.assertEqual(first["word_count"], second["word_count"])

    def check_the_book_is_free_during(self, stack, step):
        raw = POLISH.encode("cp1250")
        self.setUp()
        client, root, source = self.open_book(stack, raw)
        self.write_cast(root, source, build_document(raw, "MAREK"))
        owner, name = step.rsplit(".", 1)
        real, admitted = getattr(importlib.import_module(owner), name), []

        def work(*args, **kwargs):
            def write():
                try:
                    with ensure_book_state(root, timeout=0):
                        admitted.append(True)
                except TimeoutError:
                    admitted.append(False)
            writer = threading.Thread(target=write)     # Another request has a thread of its own.
            writer.start()
            writer.join()
            return real(*args, **kwargs)
        stack.enter_context(patch(step, work))
        reply = client.get("/api/script/ingest-status")
        self.assertEqual(200, reply.status_code, reply.text)
        self.assertTrue(admitted, "the step must run")
        self.assertTrue(all(admitted), admitted)

    def test_the_book_is_free_while_it_is_decoded_counted_and_judged(self):
        """The character review takes the book lock without waiting, so it answered 409 during all of this work."""
        for step in ("source_encoding.get_decoded_source_text", "project.get_chapter_heading_offsets",
                     "sylphiette_cast_context.is_cast_from_older_reading"):
            with self.subTest(step), ExitStack() as stack:
                self.check_the_book_is_free_during(stack, step)

    def test_many_looks_and_many_saves_do_not_get_in_each_others_way(self):
        with ExitStack() as stack:
            client, root, source = self.open_book(stack)
            texts = {source.read_text(encoding="utf-8"): 5, "Tom left. Anna stayed.": 4}
            slow = threading.Event()

            def decode(raw, real=source_encoding.get_decoded_source_text):
                slow.wait(0.05)     # A long book.
                return real(raw)
            stack.enter_context(patch("source_encoding.get_decoded_source_text", decode))
            stack.enter_context(patch.object(ruijerd_script_uploads, "_SOURCE_FACTS", script_batch_jobs.DigestCache(1)))
            done, busy = threading.Event(), []

            def save():
                """Saves wait their turn here, because two saves may not run at once. They need the book for an instant."""
                while not done.is_set():
                    for text in texts:
                        try:
                            with ensure_book_state(root, timeout=1):
                                source.write_text(text, encoding="utf-8")
                        except TimeoutError as error:
                            busy.append(error)
                        done.wait(0.11)
            writer = threading.Thread(target=save)
            writer.start()
            try:
                with ThreadPoolExecutor(max_workers=4) as pool:
                    replies = list(pool.map(lambda _: client.get("/api/script/ingest-status"), range(24)))
            finally:
                done.set()
                writer.join()
            replies.append(client.get("/api/script/ingest-status"))     # Nobody saves now.
            self.assertEqual(200, replies[-1].status_code)
            self.assertEqual([], busy)
            good = [reply.json()["source"] for reply in replies if reply.status_code == 200]
            for facts in good:      # Never the hash of one text with the counts of the other.
                self.assertIn((facts["total_chars"], facts["word_count"]), {(len(text), words) for text, words in texts.items()})
                self.assertEqual({hashlib.sha256(text.encode()).hexdigest(): words for text, words in texts.items()}
                                 [facts["source_sha256"]], facts["word_count"])
            for reply in replies:
                if reply.status_code != 200:        # A real change of the book during the look, never a busy lock.
                    self.assertEqual((409, "Source changed while reading ingest facts; refresh."),
                                     (reply.status_code, reply.json()["detail"]))

    def check_a_change_is_refused(self, stack, change):
        self.setUp()
        client, root, source = self.open_book(stack)
        count = []

        def decode(raw, real=source_encoding.get_decoded_source_text):
            count.append(raw)
            if change == "source":
                source.write_text("Tom left.", encoding="utf-8")
            else:
                (root / "state.json").write_text(json.dumps(
                    {"active_book_id": "two", "book_generation": "two", "input_file_path": str(source)}))
            return real(raw)
        stack.enter_context(patch("source_encoding.get_decoded_source_text", decode))
        reply = client.get("/api/script/ingest-status")
        self.assertEqual((409, "Source changed while reading ingest facts; refresh."),
                         (reply.status_code, reply.json()["detail"]))
        self.assertEqual(1, len(count))

    def test_a_change_during_the_look_is_refused_without_another_decode(self):
        for change in ("source", "book"):
            with self.subTest(change), ExitStack() as stack:
                self.check_a_change_is_refused(stack, change)

    def test_the_verdict_on_a_cast_is_kept_until_the_cast_or_the_book_changes(self):
        raw = POLISH.encode("cp1250")
        with ExitStack() as stack:
            stack.enter_context(patch_reading("cp1250"))
            client, root, source = self.open_book(stack, raw)
            judge = stack.enter_context(patch("sylphiette_cast_context.is_cast_from_older_reading",
                                              wraps=sylphiette_cast_context.is_cast_from_older_reading))

            def look():
                return client.get("/api/script/ingest-status").json()["cast"]
            old = build_document(raw, "MAREK", get_misread("Stanisław"))
            path = self.write_cast(root, source, old)
            flagged = {"status": "available", "count": 2, "from_older_reading": True}
            self.assertEqual([flagged] * 3, [look() for _ in range(3)])
            self.assertEqual(1, judge.call_count)
            self.write_cast(root, source, {key: old[key] for key in reversed(list(old))})
            self.assertEqual(flagged, look())
            self.assertEqual(1, judge.call_count, "reordered cast keys reuse the verdict")
            self.write_cast(root, source, {**old, "cast": [old["cast"][0], {"name": "STANISŁAW", "aliases": []}]})
            self.assertEqual([{"status": "available", "count": 2}] * 2, [look() for _ in range(2)])
            self.assertEqual(2, judge.call_count)
            # Another preparation choice or another record is another question, even with the same names.
            self.write_cast(root, source, build_document(raw, "MAREK", get_misread("Stanisław"), strip=False))
            self.assertEqual(flagged, look())
            self.assertEqual(3, judge.call_count)
            path.write_text("{", encoding="utf-8")
            self.assertEqual({"status": "unavailable", "count": 0}, look())
            path.unlink()
            self.assertEqual({"status": "not_built", "count": 0}, look())
            self.write_cast(root, source, old)
            self.assertEqual(flagged, look())
            self.assertEqual(3, judge.call_count)
            source.write_bytes(raw + b" Koniec.")
            self.write_cast(root, source, old)
            self.assertEqual(flagged, look())
            self.assertEqual(4, judge.call_count, "other bytes are another book")

    def test_the_kept_results_hold_no_book(self):
        raw = POLISH.encode("cp1250")
        with ExitStack() as stack:
            stack.enter_context(patch_reading("cp1250"))
            client, root, source = self.open_book(stack, raw)
            self.write_cast(root, source, build_document(raw, "MAREK", get_misread("Stanisław")))
            for _ in range(2):
                self.assertEqual(200, client.get("/api/script/ingest-status").status_code)
            facts, verdicts = ruijerd_script_uploads._SOURCE_FACTS._entries, script_batch_jobs._OLDER_READING_VERDICTS._entries
            self.assertEqual([1, 1], [len(facts), len(verdicts)])
            self.assertLess(len(repr(facts)) + len(repr(verdicts)), 6000)
            self.assertNotIn("text_start", client.get("/api/script/ingest-status").json()["source"])

    def test_an_unreadable_book_is_refused_at_each_look(self):
        with ExitStack() as stack:
            client, _, _ = self.open_book(stack, b"Tom\x00left.")
            for _ in range(2):
                self.assertEqual((409, "Active source text could not be decoded; inspect it in Script instead."),
                                 (lambda reply: (reply.status_code, reply.json()["detail"]))(client.get("/api/script/ingest-status")))


class BatchPreflightTests(unittest.TestCase):
    JOBS = [{"filename": "one.txt"}, {"filename": "two.txt"}]
    REPORT = {"chunk_count": 1, "worst_predicted_tokens": 60, "p95_predicted_tokens": 9, "average_predicted_tokens": 9}

    def enter(self, stack):
        for name, value in (("get_planned_request_context", {"parallel": 2, "context": 100}),
                            ("get_script_sizing_settings", {"chunk_size": 0}),
                            ("_get_validated_batch_source_capture", ("Tom и Анна.", 3, ("0" * 64,))),
                            ("get_batch_script_source_preflight", self.REPORT)):
            stack.enter_context(patch.object(script_batch_jobs, name, return_value=value))
        audit = stack.enter_context(patch.object(script_batch_jobs, "audit_unicode_text", wraps=script_batch_jobs.audit_unicode_text))
        judge = stack.enter_context(patch.object(script_batch_jobs, "is_batch_cast_from_older_reading", return_value=True))
        return audit, judge

    def test_the_dispatcher_sizes_the_books_without_the_facts_for_the_page(self):
        with ExitStack() as stack:
            audit, judge = self.enter(stack)
            self.assertEqual((1, 60, 100), script_batch_jobs._get_batch_script_workers(self.JOBS, config={}))
            audit.assert_not_called()
            judge.assert_not_called()

    def test_the_page_still_gets_every_fact(self):
        with ExitStack() as stack:
            audit, judge = self.enter(stack)
            report = script_batch_jobs.build_batch_script_preflight(self.JOBS, config={}, include_cast_notices=True)
            self.assertEqual((2, 2), (audit.call_count, judge.call_count))
            self.assertEqual((1, 60, 100), (report["workers"], report["worst_request_tokens"], report["context_length"]))
            self.assertEqual([
                ("filename", "one.txt"), ("chunk_count", 1), ("worst_predicted_tokens", 60), ("p95_predicted_tokens", 9),
                ("average_predicted_tokens", 9), ("scripts", ["CYRILLIC", "LATIN"]), ("is_nfc", True), ("known_normalizations", 3),
                ("largest_predicted_completion", 0), ("output_ceiling", 0), ("exceeds_output_ceiling", False),
                ("suggested_chunk_size", None), ("cast_from_older_reading", True), ("fits_selected_slot", True)],
                list(report["books"][0].items()))

    def test_the_batch_question_judges_the_same_book_and_cast_once(self):
        raw = POLISH.encode("cp1250")
        with ExitStack() as stack:
            stack.enter_context(patch.object(script_batch_jobs, "_OLDER_READING_VERDICTS", script_batch_jobs.DigestCache(8)))
            stack.enter_context(patch_reading("cp1250"))
            root = Path(stack.enter_context(tempfile.TemporaryDirectory()))
            source = root / "book.txt"
            source.write_bytes(raw)
            document = build_document(raw, "MAREK", get_misread("Stanisław"))
            path = Path(get_cast_list_path(str(source), str(root)))
            path.parent.mkdir()
            path.write_text(json.dumps(document), encoding="utf-8")
            stack.enter_context(patch.object(script_batch_jobs, "DATA_DIR", str(root)))
            judge = stack.enter_context(patch("sylphiette_cast_context.is_cast_from_older_reading",
                                              wraps=sylphiette_cast_context.is_cast_from_older_reading))
            job, digest = {"input_path": str(source)}, document["provenance"]["source_sha256"]
            self.assertEqual([True] * 3, [script_batch_jobs.is_batch_cast_from_older_reading(job, digest) for _ in range(3)])
            self.assertEqual(1, judge.call_count)
            source.write_bytes(raw + b" Koniec.")
            self.assertFalse(script_batch_jobs.is_batch_cast_from_older_reading(job, digest), "the file is another book now")


if __name__ == "__main__":
    unittest.main()
