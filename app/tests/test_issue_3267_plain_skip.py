"""#3267: Skip can accept a whole unmarked chunk without guessing a split."""
import contextlib
import copy
import hashlib
import io
import json
import os
import re
import unicodedata
import unittest
from functools import partial
from pathlib import Path
from unittest.mock import patch

from fastapi import FastAPI
from fastapi.testclient import TestClient

import book_state_transaction as books
import core
import review_startup
import run_spec_receipt
import three_pass_generate as tp
import three_pass_run_spec
from routers import script
from tests import test_issue_2713_recovery_quote_depth as depth
from tests.test_recovery_validation_matrix import _Harness, _config, _factory
from three_pass_generate import three_pass_checkpoint_path, three_pass_manifest_path


def _validate_fsync_fd(fd):
    """Validate that fd is open (preserving EBADF) without btrfs flush latency."""
    os.fstat(fd)


class PlainSkipTests(depth._FailedSegment, unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls._class_stack = contextlib.ExitStack()
        app_version = review_startup.get_app_version()
        cls._class_stack.enter_context(
            patch.object(review_startup, "get_app_version", return_value=app_version)
        )
        # Validate open fds without btrfs disk-flush stalls; Skip tests check
        # text/quote/script validation and HTTP transitions, not disk flush durability.
        cls._class_stack.enter_context(patch.object(os, "fsync", _validate_fsync_fd))
        orig_segment_chunk = tp.segment_chunk

        def _single_attempt_segment(*args, **kwargs):
            kwargs["max_retries"] = 0
            return orig_segment_chunk(*args, **kwargs)

        cls._class_stack.enter_context(
            patch.object(tp, "segment_chunk", side_effect=_single_attempt_segment)
        )
        app = FastAPI()
        app.include_router(script.router)
        cls._shared_client = cls._class_stack.enter_context(TestClient(app))

        # Build one real failed-segment fixture via admit() + worker() to reuse
        # for single-chunk refusal checks (still hitting the real HTTP route and
        # verifying full receipt/checkpoint admission and snapshot immutability).
        tpl_harness = _Harness(
            {"case": "issue-3267-template", "inputs": {}, "order": [], "expected": {},
             "observed": {}, "artifacts": {}, "comparison": {}},
            config=_config(force_segment_llm=True),
            source_text="Template source.",
        )
        cls._class_stack.callback(tpl_harness.close)
        command, *_ = tpl_harness.admit()
        with contextlib.redirect_stdout(io.StringIO()):
            tpl_harness.worker(command, _factory({}, fail=("segment", "attribute", "instruct")), policy="fail")
        # Stop the template harness patches until _assert_missing_entries activates them.
        for item in reversed(tpl_harness.patches):
            item.stop()
        tpl_harness.patches = []
        cls._refusal_harness = tpl_harness
        cls._refusal_checkpoint_path = Path(three_pass_checkpoint_path(str(tpl_harness.script_path)))
        cls._refusal_manifest_path = Path(three_pass_manifest_path(str(tpl_harness.script_path)))
        cls._refusal_receipt_path = tpl_harness.root / "script_run_spec.json"
        cls._refusal_state_path = tpl_harness.root / "state.json"
        cls._refusal_receipt_tpl = json.loads(cls._refusal_receipt_path.read_bytes())
        cls._refusal_manifest_tpl = json.loads(cls._refusal_manifest_path.read_bytes())
        cls._refusal_state_tpl = json.loads(cls._refusal_state_path.read_bytes())
        cls._refusal_checkpoint_tpl = json.loads(cls._refusal_checkpoint_path.read_bytes())

    @classmethod
    def tearDownClass(cls):
        cls._class_stack.close()
        super().tearDownClass()

    def _skip(self, harness, checkpoint):
        return self._shared_client.post(
            "/api/generate_script/skip", json={"chunk": checkpoint["failed"]["chunk"]}
        )

    def _assert_saved_and_published(self, harness, path, checkpoint, source):
        self.assertEqual(source, checkpoint["failed"]["source"])
        response = self._skip(harness, checkpoint)
        self.assertEqual(200, response.status_code, response.text)
        saved = json.loads(path.read_bytes())
        self.assertNotEqual(script.get_script_recovery_token(checkpoint), script.get_script_recovery_token(saved))
        self.assertIsNone(saved["failed"])
        self.assertEqual(checkpoint["chunks_done"] + 1, saved["chunks_done"])
        self.assertEqual([*checkpoint["segmented"], {"type": "NARRATOR", "text": source}], saved["segmented"])
        self.assertEqual([*checkpoint["segment_chunk_counts"], 1], saved["segment_chunk_counts"])
        self.assertEqual("narrated_as_is", saved["resolutions"][-1])
        manifest = json.loads(Path(three_pass_manifest_path(str(harness.script_path))).read_bytes())
        self.assertEqual("incomplete", manifest["status"])
        self.assertEqual(saved["chunks_done"], manifest["progress"]["chunks_completed"])
        self.assertEqual(len(saved["segmented"]), manifest["progress"]["segmented_entries"])
        self.assertEqual("narrated_as_is", manifest["chunks"][-1]["resolution"])

        retry = self._shared_client.post("/api/generate_script/retry", json={})
        self.assertEqual(200, retry.status_code, retry.text)
        calls = []
        with contextlib.redirect_stdout(io.StringIO()):
            code = harness.worker(harness.scheduled[-1][4], _factory({}, fail=("segment",), calls=calls),
                                  policy="fail")
        self.assertEqual(0, code)
        self.assertNotIn("segment", calls)
        published = harness.rows()
        self.assertEqual(len(saved["segmented"]), len(published))
        self.assertEqual(("NARRATOR", source), (published[-1]["speaker"], published[-1]["text"]))
        self.assertFalse(published[-1].get("spoken"))

    def test_skip_saves_the_whole_unmarked_chunk(self):
        for source in ("He waited by the door for an hour. Then he left the house.",
                       "The rain stopped.  Mara walked home.\n\nShe didn't take the coat.",
                       "LINA: Stay here!\nMILO: I will."):
            with self.subTest(source=source):
                self._assert_saved_and_published(*self._failed_segment(source), source)
                self.doCleanups()

    def test_skip_preserves_the_accepted_dialogue_prefix(self):
        prefix = "“Where?” “Here.” " + "The wind blew across the lake. " * 15 + "Mira went indoors."
        source = "Mira said nothing: the house was empty."
        harness, path, checkpoint = self._failed_segment(
            prefix + "\n\n" + source, chunk_size=520, fail_when=source)
        self.assertEqual(2, checkpoint["failed"]["chunk"])
        self.assertIn("SPOKEN", [row["type"] for row in checkpoint["segmented"]])
        self._assert_saved_and_published(harness, path, checkpoint, source)

    def test_skip_refuses_bracketed_paragraphs_under_every_bracket_role(self):
        # Brackets other than ( ) are outside Skip's allow list, so every
        # role keeps main's refusal with the checkpoint, manifest and journal intact.
        for shape, paragraph in (("square", "[Stay here.]"), ("angle", "<Stay here.>"),
                                 ("lenticular", "【Stay here.】")):
            for role in ("speech", "system"):
                with self.subTest(shape=shape, role=role), contextlib.ExitStack() as stack:
                    source = f"MIRA waited.\n\n{paragraph}\n\nThe lamp  flickered."
                    harness = _Harness({}, config=_config(force_segment_llm=True), source_text=source)
                    stack.callback(harness.close)
                    state = dict(harness.state, three_pass_bracket_roles={shape: role})
                    (harness.root / "state.json").write_text(json.dumps(state), encoding="utf-8")
                    command, *_ = harness.admit()
                    with contextlib.redirect_stdout(io.StringIO()):
                        harness.worker(command, _factory({}, fail=("segment",)), policy="fail")
                    path = Path(three_pass_checkpoint_path(str(harness.script_path)))
                    checkpoint = json.loads(path.read_bytes())
                    self.assertEqual("segment", checkpoint["failed"]["pass"])
                    self._assert_refused_unchanged(harness, checkpoint)

    def test_skip_translates_book_faults_at_read_and_recovery(self):
        harness, _, checkpoint = self._failed_segment("The rain stopped. Mara walked home.")
        chunk = checkpoint["failed"]["chunk"]
        app = FastAPI()
        app.include_router(script.router)
        app.add_exception_handler(core.AppError, core.handle_app_error)
        journal = harness.root / books.JOURNAL
        before = harness.snapshot()
        with TestClient(app, raise_server_exceptions=False) as client, patch.object(
                script, "ensure_book_state", partial(books.ensure_book_state, timeout=0.1)):
            for stage in ("read", "recovery"):
                # For the second lock, capture a successful admission before inducing the fault.
                admission = (patch.object(script, "_require_failed_unit", return_value=script._require_failed_unit(chunk))
                             if stage == "recovery" else contextlib.nullcontext())
                with admission:
                    with self.subTest(stage=stage, fault="busy"), books.book_operator_locked(harness.root):
                        reply = client.post("/api/generate_script/skip", json={"chunk": chunk})
                        self.assertEqual(before, harness.snapshot())
                        self.assertFalse(journal.exists())
                        self.assertEqual(409, reply.status_code, reply.text)
                        self.assertNotIn(str(harness.root), reply.text)
                        self.assertEqual({"detail": books.BOOK_STATE_BUSY_DETAIL,
                                          "message_key": books.BOOK_STATE_BUSY_KEY}, reply.json())
                    journal.write_bytes(b"{damaged")
                    with self.subTest(stage=stage, fault="damaged"):
                        reply = client.post("/api/generate_script/skip", json={"chunk": chunk})
                        self.assertEqual(before, harness.snapshot())
                        self.assertEqual(b"{damaged", journal.read_bytes())
                        self.assertEqual(500, reply.status_code, reply.text)
                        self.assertNotIn(str(harness.root), reply.text)
                        self.assertIn("application/json", reply.headers["content-type"])
                        self.assertEqual({"detail": books.BookTransactionError.DETAIL,
                                          "message_key": "safety.generation.book_recovery_detail",
                                          "message_values": {"detail": books.BookTransactionError.DETAIL}}, reply.json())
                    journal.unlink()

    def test_legacy_first_chunk_must_have_no_accepted_rows(self):
        source = "It was dark. Rain fell."
        writer = depth._legacy_writer(source, chunk=1)

        def write_partial(tmp):
            target = writer(tmp)
            path = Path(three_pass_checkpoint_path(target))
            checkpoint = json.loads(path.read_bytes())
            checkpoint["segmented"] = [{"type": "NARRATOR", "text": "It was dark."}]
            path.write_text(json.dumps(checkpoint), encoding="utf-8")
            return target

        post = depth.LegacyCheckpointDepthTests()._post
        route = "/api/generate_script/skip"
        response, unchanged, _ = post(write_partial, route, {"chunk": 1})
        self.assertEqual(422, response.status_code, response.text)
        self.assertTrue(unchanged)
        response, _, saved = post(writer, route, {"chunk": 1})
        self.assertEqual(200, response.status_code, response.text)
        self.assertEqual([{"type": "NARRATOR", "text": source}], saved["segmented"])

    def _rebound_refusal_fixture(self, source):
        prepared, _, _ = tp.get_prepared_generation_text(source, True)
        chunks = tp.split_into_chunks(prepared, max_size=3000)
        if prepared != source or chunks != [source]:
            return None
        harness = self._refusal_harness
        source_bytes = source.encode("utf-8")
        harness.source.write_bytes(source_bytes)
        source_sha256 = hashlib.sha256(source_bytes).hexdigest()
        selection = script.capture_generation_selection(str(harness.root), str(harness.source))
        book_token = selection["book_token"]

        receipt_body = copy.deepcopy(self._refusal_receipt_tpl)
        receipt_body.pop("sha256", None)
        receipt_body["book_token"] = book_token
        receipt_body["source_sha256"] = source_sha256
        receipt_body["prepared_text_sha256"] = source_sha256
        receipt_body["fingerprint"]["source_sha256"] = source_sha256
        receipt_body["spec"]["book_token"] = book_token
        receipt_body["spec"]["source_sha256"] = source_sha256
        receipt_body["spec"]["chunk_digests"] = [source_sha256]
        receipt_body["settings"]["digest"] = three_pass_run_spec.spec_digest(receipt_body["spec"])
        receipt = run_spec_receipt._sign_receipt(receipt_body)
        self._refusal_receipt_path.write_bytes(run_spec_receipt.receipt_bytes(receipt))

        manifest = copy.deepcopy(self._refusal_manifest_tpl)
        manifest["fingerprint"]["source_sha256"] = source_sha256
        manifest["run_spec_sha256"] = receipt["sha256"]
        self._refusal_manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

        state = copy.deepcopy(self._refusal_state_tpl)
        state["script_generation_receipt_sha256"] = receipt["sha256"]
        state["script_generation_selection"] = selection
        self._refusal_state_path.write_text(json.dumps(state), encoding="utf-8")

        checkpoint = copy.deepcopy(self._refusal_checkpoint_tpl)
        checkpoint["failed"]["source"] = source
        checkpoint["fingerprint"]["source_sha256"] = source_sha256
        checkpoint["run_spec_binding_sha256"] = run_spec_receipt.get_checkpoint_spec_digest(receipt)
        self._refusal_checkpoint_path.write_text(json.dumps(checkpoint), encoding="utf-8")
        return harness, checkpoint

    def _assert_missing_entries(self, source):
        rebound = self._rebound_refusal_fixture(source)
        if rebound is None:
            harness, _, checkpoint = self._failed_segment(source)
            self.assertEqual(source, checkpoint["failed"]["source"])
            self._assert_refused_unchanged(harness, checkpoint)
            return
        harness, checkpoint = rebound
        self.assertEqual(source, checkpoint["failed"]["source"])
        with contextlib.ExitStack() as stack:
            stack.enter_context(patch.object(script, "DATA_DIR", str(harness.root)))
            stack.enter_context(patch.object(script, "SCRIPT_PATH", str(harness.script_path)))
            stack.enter_context(patch.object(script, "CONFIG_PATH", str(harness.root / "config.json")))
            stack.enter_context(patch.object(core, "process_state", harness.states))
            stack.enter_context(patch.object(script, "process_state", harness.states))
            self._assert_refused_unchanged(harness, checkpoint)

    def _assert_refused_unchanged(self, harness, checkpoint):
        before = harness.snapshot()
        journal = harness.root / books.JOURNAL
        self.assertFalse(journal.exists())
        response = self._skip(harness, checkpoint)
        self.assertEqual(422, response.status_code, response.text)
        self.assertEqual(["missing_entries"], [f["code"] for f in response.json()["detail"]["findings"]])
        self.assertEqual(before, harness.snapshot())
        self.assertFalse(journal.exists())

    def test_skip_requires_letters_on_both_sides_of_an_apostrophe(self):
        # Decision for #3267: even clear plural possessives keep the old refusal.
        for source in ("Get off that bus’ immediately, Mira said.", "Why all this fuss' today? Inez asked.",
                       "The twins' Swiss passports were on the tray.", "The cousins’ Xbox sat beside the window.",
                       "Both hikers’ boots were soaked.", "Both hikers’\u00a0boots were soaked.",
                       "The twins’ coats dried.", "She didn't take James' old lamp.",
                       "Both hikersʼ boots were soaked.", "It was theirsʼ", "AʼʼB stood there.",
                       "Shelf 2's label.", "The code was A’7.", "ʼStart here."):
            with self.subTest(source=source):
                self._assert_missing_entries(source)
                self.doCleanups()

        for mark in ("'", "’"):
            source = f"O{mark}Brien stayed."
            with self.subTest(source=source):
                self._assert_saved_and_published(*self._failed_segment(source), source)
                self.doCleanups()
        # U+02BC is a modifier letter, outside the two allowed apostrophes.
        self._assert_missing_entries("OʼBrien stayed.")

    def test_skip_requires_word_evidence_for_letter_adjacent_quotes(self):
        for mark in ("'", "’", "ʼ"):
            for text in ("Ira shouted'Wait here'and ran away.", "美咲は'待って'と叫んだ。鳥が飛び立った。",
                         "他喊'救命'便跑开了。", "เขาบอกว่า'หยุด'แล้วเดินออกไป",
                         "ລາວ'ຢຸດ'ແລ້ວໄປ", "គេ'មក'ហើយទៅ។", "သူ'လာ'ဟုပြောသည်။",
                         "Είπε'Μείνε εδώ'και έφυγε.", "Ира сказала'Стой здесь'и ушла.",
                         "She read aloud'Wait here.", "She read a\u0301d'Wait here.",
                         "The mark was O'海.", "The label read α's.", "The label read я's.",
                         "A bird'song filled the air.", "She wrote Mira's\u0301name here.",
                         "O'Neil called'Go'and left.", "Ira's coat was blue'and wet."):
                source = text.replace("'", mark)
                with self.subTest(source=source):
                    self._assert_missing_entries(source)
                    self.doCleanups()

            for text in ("It's late.", "Don't wait.", "We're here.", "They've left.", "We'll go.",
                         "I'd say so.", "I'm ready.",
                         "O'Brien", "d'Artagnan", "D'Arcy", "l'homme", "L'été", "qu'il",
                         "j'aime", "n'est", "s'il", "c'est", "m'aide", "t'aime", "O'Άρης waited.",
                         "d'Иван waited."):
                source = text.replace("'", mark)
                with self.subTest(source=source):
                    if mark in script._SKIP_APOSTROPHES:
                        self._assert_saved_and_published(*self._failed_segment(source), source)
                    else:
                        self._assert_missing_entries(source)
                    self.doCleanups()
            # The ideographic full stop is outside the allow list.
            self._assert_missing_entries(f"雨が降った。 O{mark}Neil stayed.")
            self.doCleanups()

    def test_skip_preserves_combining_marks_on_letters_next_to_apostrophes(self):
        for mark in ("'", "’", "ʼ"):
            for source in (f"Rene\u0301{mark}s bicycle stood near the gate.",
                           f"L{mark}e\u0301cole was closed."):
                with self.subTest(source=source):
                    if mark in script._SKIP_APOSTROPHES:
                        self._assert_saved_and_published(*self._failed_segment(source), source)
                    else:
                        self._assert_missing_entries(source)
                    self.doCleanups()
            # The ending requires a Latin base even when a combining mark precedes it.
            # So does a generic combining mark that NFKC cannot fold into its letter.
            for source in (f"Rene\u0301\u0323{mark}s bicycle stood near the gate.", f"मीरा{mark}s coat was dry.", f"\u1112\u1161\u11ab{mark}s scarf was blue.",
                           f"The bicycle was Rene\u0301{mark}.", f"Rene\u0301{mark} stood there.",
                           f"Label 2\u0301{mark}s box.", f"A{mark}\u0301s box.",
                           f"Label 👍🏽{mark}s box.", f"Label A{mark}👍🏽."):
                with self.subTest(source=source):
                    self._assert_missing_entries(source)
                    self.doCleanups()

    def test_skip_rejects_pairs_even_when_both_marks_touch_letters(self):
        for mark in ("'", "’", "ʼ", "`", "´"):
            for text in ("Elle dit|D'accord|d'une voix basse.",
                         "Elle dit|D’accord, we’ll go|d’un ton calme.",
                         "Elle dit|D accord|d un ton sec.",
                         "Elle répéta le code l|Άλφα, appuie sur O|d'une voix basse.",
                         "Elle répéta le code l|Бета, appuie sur O|d'une voix basse.",
                         "Le code l|Alpha|s était effacé.",
                         "Le code l|Άλφα, appuie sur O|d ici.",
                         "Le code l|Delta, appuie sur O|vite.",
                         "Le code l|A, puis l|B en rouge."):
                source = text.replace("|", mark)
                with self.subTest(source=source):
                    self._assert_missing_entries(source)
                    self.doCleanups()

        for source in ("The code was AˮB.", "The code was AߴB."):
            with self.subTest(source=source):
                self._assert_missing_entries(source)
                self.doCleanups()

        for source in ("O’Brien stayed.", "Voici l'homme.", "Je sais qu'il attend."):
            with self.subTest(source=source):
                self._assert_saved_and_published(*self._failed_segment(source), source)
                self.doCleanups()

    def test_skip_rejects_multiple_apostrophes_across_the_chunk(self):
        for mark in ("'", "’", "ʼ", "`", "´"):
            for text in ("On line it|S is for stop. Wait here|LL appears on the next line.",
                         "On line it|S is for stop. I'll wait here|LL appears on the next line.",
                         "On line it|S is for stop. Wait here’LL appears on the next line."):
                with self.subTest(mark=mark, text=text):
                    self._assert_missing_entries(text.replace("|", mark))
                    self.doCleanups()

        for source in ("On line d'Leave through gate O'Next comes a diagram.",
                       "Read line l’Άνοιξε την πύλη OʼТеперь смотри на карту.",
                       "Read the letter in rock'n'roll aloud.", "The bag's clasp held René’s map.",
                       "The label's faded.\n\nIt's late.", "It's on line d'Next comes a diagram.",
                       "It's marked 2n't.", "It's marked αn't.", "It’s the rabbit’s den.",
                       "It's late. How'll we get home?", "She would've left if she'd known.",
                       "The sign reads let'll and let's.", "It's marked exit't.", "We'll read n't."):
            with self.subTest(source=source):
                self._assert_missing_entries(source)
                self.doCleanups()

        # Kept main's refusal: these readings need more context to rule out a pair.
        for source in ("I don't think the bus'll arrive before noon.", "Your tea'll go cold if you don't drink it.",
                       "There'd be no rain, and nobody'd need an umbrella.", "I'm sure nothing'll change.",
                       "O'Brien met D'Arcy.", "O’Brien likes rock’n’roll.", "Voici l'homme qu'il attend.",
                       "O'Brien didn't play rock'n'roll.", "She didn't take her sister’s coat.",
                       "We'll stop here if you're ready.", "I don't think it's late.",
                       "We'll wait.\n\nYou're early.", "LET'S leave if YOU’LL drive.", "Here’s whatʼs next.",
                       "We'll see who's there if it isn't dark.", "I’M sure they’ve gone.",
                       "They CAN’T see why we DON’T wait.", "She’d know where he’ll be."):
            with self.subTest(source=source):
                self._assert_missing_entries(source)
                self.doCleanups()

        for source in ("The bus'll arrive before noon.", "Her sister’s coat was dry.",
                       "We'll stop here.", "Are you sure you're ready?", "We stopped here."):
            with self.subTest(source=source):
                self._assert_saved_and_published(*self._failed_segment(source), source)
                self.doCleanups()

    def test_skip_checks_the_whole_letter_after_an_elision(self):
        for mark in ("'", "’", "ʼ"):
            for name in ("Ṫoole", "T\u0307oole"):
                source = f"O{mark}{name} closed the door quietly."
                with self.subTest(source=source):
                    if mark in script._SKIP_APOSTROPHES:
                        self._assert_saved_and_published(*self._failed_segment(source), source)
                    else:
                        self._assert_missing_entries(source)
                    self.doCleanups()

    def test_skip_requires_zero_depth_and_a_vouched_context_for_an_empty_split(self):
        source = "The path was quiet."
        harness, path, checkpoint = self._failed_segment(source)
        before = harness.snapshot()
        # Isolate each veto on an otherwise empty split. Actual carried
        # speech usually supplies regions, which already block the fallback.
        analysis, = script.iter_chunk_quote_analyses([source])
        self.assertFalse(analysis["regions"])
        for flag in ("initial_depth", "unverified_quote_split"):
            with self.subTest(flag=flag), patch.object(
                    script, "iter_chunk_quote_analyses", return_value=[dict(analysis, **{flag: True})]):
                response = self._skip(harness, checkpoint)
                self.assertEqual(422, response.status_code, response.text)
                self.assertEqual(["missing_entries"], [f["code"] for f in response.json()["detail"]["findings"]])
                self.assertEqual(before, harness.snapshot())
                self.assertFalse((harness.root / books.JOURNAL).exists())
        self._assert_saved_and_published(harness, path, checkpoint, source)

    def test_skip_refuses_modifier_primes_and_hebrew_quote_marks(self):
        for mark in "ʹʺ׳״":
            for source in (f"Mira said {mark}Turn at the signal.{mark} Dan walked away.",
                           f"The hinge was 7{mark} across.", f"It{mark}s late."):
                with self.subTest(source=source):
                    self._assert_missing_entries(source)
                    self.doCleanups()

        source = "The hinge was seven inches across."
        self._assert_saved_and_published(*self._failed_segment(source), source)

    def test_skip_refuses_lone_and_paired_primes(self):
        for mark in "′″‴‵‶‷⁗":
            for source in (f"The strip measured 9{mark}.", f"Miro said {mark}Wait here.{mark} Then Inez left."):
                with self.subTest(source=source):
                    self._assert_missing_entries(source)
                    self.doCleanups()

        source = "The strip measured nine inches."
        self._assert_saved_and_published(*self._failed_segment(source), source)

    def test_only_an_unmarked_chunk_without_partial_entries_can_supply_a_missing_row(self):
        for source in ("The keys were the Smiths'", "The keys were the twins’.", "‘Wait.’", "‹Wait.›",
                       "The board was 12″ wide.", "Nora said ″Come in.″ Then she opened the door.",
                       "What is this' she asked.", "Why is this’ Nora asked.", "Yes’ said Mira.",
                       "Tell us' now.", "The bells’ they heard were loud.",
                       "﹁Wait.﹂", "﹃Wait.﹄", "｢Wait.｣", "〝Wait.〞", "＇Wait.＇", "〈Wait.〉", "❝Wait.❞"):
            with self.subTest(source=source):
                self._assert_missing_entries(source)
                self.doCleanups()

        source = "The rain stopped. Mara walked home."
        harness, path, checkpoint = self._failed_segment(source)
        checkpoint["failed"]["entries"] = [{"type": "NARRATOR", "text": "The rain stopped."}]
        path.write_text(json.dumps(checkpoint), encoding="utf-8")
        before = harness.snapshot()
        self.assertEqual(422, self._skip(harness, checkpoint).status_code)
        self.assertEqual(before, harness.snapshot())
        del checkpoint["failed"]["entries"]
        path.write_text(json.dumps(checkpoint), encoding="utf-8")
        self._assert_saved_and_published(harness, path, checkpoint, source)

    # Equivalents of a shared mark, beside the canonical mark each stands for,
    # then comma and accent look-alikes that have no such decomposition.
    _EQUIVALENT_MARKS = (("\u1fef", "`"), ("\u1ffd", "´"), ("\uff40", "`"), ("\u02bb", "'"), ("\u02bd", "'"),
                         ("\u0313", "'"), ("\u0314", "'"), ("\u0312", "'"), ("\u0315", "'"), ("\u0343", "'"),
                         ("\u1fbd", "'"), ("\u1fbf", "'"), ("\u1ffe", "'"), ("\u02be", "'"), ("\u02bf", "'"),
                         ("\ua78c", "'"), ("\u02ca", "´"), ("\u02cb", "`"), ("\u0384", "´"), ("\u02c8", "'"))

    def test_skip_counts_unicode_equivalents_of_known_marks(self):
        # The last template has two marks that each pass word evidence alone:
        # only the count refuses it, as it refuses two canonical contractions.
        templates = ("The log reads it{0}Stop now. Stay here{1}ll be written below.",
                     "Mira said {0}Turn at the signal.{1} Dan walked away.",
                     "We{0}ll stop here if you{1}re ready.")
        for equivalent, canonical in self._EQUIVALENT_MARKS:
            for template in templates:
                # The canonical spelling already refuses; each alias must too.
                for pair in ((canonical, canonical), (equivalent, canonical), (canonical, equivalent),
                             (equivalent, equivalent)):
                    source = template.format(*pair)
                    with self.subTest(source=source):
                        self._assert_missing_entries(source)
                        self.doCleanups()
            # One alias still needs word evidence, as one canonical mark does.
            source = f"Mira said {equivalent}Turn at the signal."
            with self.subTest(source=source):
                self._assert_missing_entries(source)
                self.doCleanups()

    def test_skip_saves_single_contractions_and_names_in_either_normal_form(self):
        names = ("José met Zoë and Ștefan at the café.", "Άρης waited.", "Đorđe read Le Mañana.",
                 "René’s map was dry.")
        sources = ["It's late.", "It’s late.", "Don't wait.", "O’Brien stayed.", "Ἀθηνᾶ waited.",
                   unicodedata.normalize("NFD", "Ἀθηνᾶ waited.")]
        sources += [unicodedata.normalize(form, text) for text in names for form in ("NFC", "NFD")]
        self.assertEqual(len(sources), len(set(sources)))
        for source in sources:
            with self.subTest(source=source):
                self._assert_saved_and_published(*self._failed_segment(source), source)
                self.doCleanups()

    def test_skip_refuses_delimiters_outside_the_allow_list(self):
        # Round 9 look-alikes, each beside the recognized spelling it stands
        # for. All keep main's exact refusal and leave the three files alone.
        log = "The dispatch log places it{0}Stop at the arch. Wait here{1}ll be copied later."
        call = "Nia called {0}Bring the rope.{1} The rain intensified."
        cases = {
            "angle": [call.format("\u2329", "\u232a"), call.format("\u3008", "\u3009")],
            "greek numeral sign": [log.format("\u0374", "\u2019"), log.format("\u02b9", "\u2019")],
            "raised comma": [call.format("\u2e34 ", " \u2e34"), call.format("' ", " '"),
                             log.format("\u2e34", "\u2e34"), log.format("'", "'")],
            "armenian comma": [call.format("\u055d", "\u055d"), log.format("\u055d", "\u2019"),
                               call.format("\u2019", "\u2019"), log.format("\u2019", "\u2019")],
            # Main already splits en and em dash dialogue; a hyphen gives no region.
            "dialogue dash": ["Nia waited.\n- Bring the rope.", "- Bring the rope.\nNia waited."],
        }
        for kind, sources in cases.items():
            for source in sources:
                with self.subTest(kind=kind, source=source):
                    self._assert_missing_entries(source)
                    self.doCleanups()

        for source in ("Nia waited by the door. The rain intensified.",
                       "The rain stopped.  Mara walked home.\n\nShe went inside.",
                       "We'll stop here.", "Zoë met Ștefan at the café.",
                       "Room 12, floor 3: open (mostly) at 9.30; really? Yes! Wait\u2026 then go."):
            with self.subTest(source=source):
                self._assert_saved_and_published(*self._failed_segment(source), source)
                self.doCleanups()


    def test_skip_refuses_dash_marked_dialogue_and_saves_plain_controls(self):
        # Round 10 reproductions: a dash or a Unicode line separator can mark
        # speech, so each keeps main's refusal with the files unchanged.
        for source in ("Nia called: \u2014 Bring the rope. The shutters rattled.",
                       "Nia turned.\u2028- Bring the rope.", "Nia turned.\u2029- Bring the rope.",
                       "Nia called, \u2014Bring the rope.\u2014 and the shutters rattled.",
                       "Nia waited \u2013 then left.", "Nia turned.\u2028She left.",
                       "The well--known road was empty.", "The well - known road was empty.",
                       "Nia waited (she was tired \u2014 very tired) and left."):
            with self.subTest(source=source):
                self._assert_missing_entries(source)
                self.doCleanups()
        # Round 11: Canadian syllabics finals drawn like quote marks or a dash.
        for mark in ("\u1426", "\u141f", "\u1420", "\u1425", "\u1428"):
            source = f"Nia called {mark}Bring the rope.{mark} The shutters rattled."
            with self.subTest(source=source):
                self._assert_missing_entries(source)
                self.doCleanups()
        # A hyphen inside a word, an explanatory colon and a parenthetical
        # aside still save exactly.
        for source in ("The well-known road was empty.", "Mira said nothing: the house was empty.",
                       "Mira waited (she was tired) and left."):
            with self.subTest(source=source):
                self._assert_saved_and_published(*self._failed_segment(source), source)
                self.doCleanups()

    def test_skip_refuses_letters_of_another_script_drawn_as_marks(self):
        # Rounds 11 and 12: letters drawn like quote marks or a dash (Duployan
        # affixes, Hangul EU, CJK "one", a Runic twig, syllabics finals). Each
        # stands alone or sticks to a word of another script, so it keeps
        # main's refusal with the three files unchanged.
        call = "Nia called {0}Bring the rope.{0} The shutters rattled."
        sources = [call.format(mark) for mark in ("\U0001bc80", "\U0001bc82", "\U0001bc88", "\u16cc", "\u18df",
                                                  "\u1426", "\u141f", "\u1420", "\u1425")]
        sources += ["Nia turned.\n\U0001bc86 Bring the rope.", "Nia turned.\n\u3161 Bring the rope.",
                    "Nia called, \u3161Bring the rope\u3161 and left.", "Nia called, \uffdaBring the rope\uffda and left.",
                    "\ubbf8\ub77c\uac00 \ub3cc\uc544\uc130\ub2e4.\n\u3161 \ubc27\uc904 \uac00\uc838\uc640.",
                    "Nia called, \u4e00Bring the rope\u4e00 and left.", "Nia turned.\n\u1428 Bring the rope.",
                    # Spaced, so no run mixes scripts: the lone letter still refuses.
                    "Nia called, \u4e00 Bring the rope \u4e00 and left.", "Nia called \u16cc Bring the rope. \u16cc",
                    # Doubled like a dash, the look-alike is still no word.
                    "Nia called, \u4e00\u4e00 Bring the rope \u4e00\u4e00 and left."]
        for source in sources:
            with self.subTest(source=source):
                self._assert_missing_entries(source)
                self.doCleanups()
        # Elided names of another script, polytonic Greek, Korean syllables
        # and plain English still save exactly (round 12's historical saves).
        for source in ("O\u2019\u0386\u03c1\u03b7\u03c2 walked home through the mist.",
                       "D\u2019\u0418\u0432\u0430\u043d left quietly through the side door.",
                       "\u1f08\u03b8\u03b7\u03bd\u1fb6 waited.",
                       "\ube44\uac00 \uadf8\ucce4\ub2e4. \ubbf8\ub77c\ub294 \uc9d1\uc73c\ub85c \uac78\uc5b4\uac14\ub2e4.",
                       "The rain stopped. Mara walked home.", "I saw a cat. J. R. Smith waited."):
            with self.subTest(source=source):
                self._assert_saved_and_published(*self._failed_segment(source), source)
                self.doCleanups()

class SkipAllowListTests(unittest.TestCase):
    # An independent copy of the allow list in #3267, by Unicode category.
    @staticmethod
    def _is_allowed(char):
        category = unicodedata.category(char)
        # The hyphen is allowed only inside a word (tested separately).
        return (category in ("Lu", "Ll", "Lt", "Lo", "Nd", "Mn", "Mc")
                or char in " \t\n\r.,!?;:-()\u2026'\u2019")

    def test_every_rejected_character_keeps_the_refusal(self):
        # Walk every plane, so the next quote look-alike cannot slip in:
        # as a spaced pair, a pair inside words, and alone inside a word.
        # An unassigned, private or surrogate code point gets the short form.
        templates = ("Nia called {0}Bring the rope.{0} The rain intensified.",
                     "Nia called{0}Bring the rope{0}and left.", "It{0}s late.")
        saved = []
        for code_point in range(0x110000):
            char = chr(code_point)
            if self._is_allowed(char) and unicodedata.category(char) not in ("Mn", "Mc"):
                continue
            # A combining mark is tested off a letter only; on a letter it may be part of the word.
            unassigned = unicodedata.category(char) in ("Cn", "Co", "Cs")
            for template in templates[:1] if self._is_allowed(char) else templates[2:] if unassigned else templates:
                if script._is_unmarked_skip_source(template.format(char)):
                    saved.append(f"U+{code_point:04X}")
        self.assertEqual([], saved)

    def test_quote_like_letters_and_marks_are_refused(self):
        # Letters whose names describe a quote, apostrophe or comma shape are
        # refused even though they are letters; letters only carrying a comma are not.
        shape = re.compile(r"QUOTATION|APOSTROPHE|COMMA|PRIME|SALTILLO|GERESH|GERSHAYIM|HALF RING"
                           r"|ACUTE|GRAVE|STROKE")
        saved = []
        for code_point in range(0x110000):
            char = chr(code_point)
            if shape.search(unicodedata.name(char, "").split(" WITH ")[0]):
                if code_point in (0x2c, 0x2019, 0x27):
                    continue
                # A combining mark only joins a word through the letter it sits on (tested below).
                spaced = unicodedata.category(char) in ("Mn", "Mc")
                for template in (("Nia called {0}Bring the rope.{0} The rain.",) if spaced
                                 else ("Nia called{0}Bring the rope{0}and left.", "It{0}s late.")):
                    if script._is_unmarked_skip_source(template.format(char)):
                        saved.append(f"U+{code_point:04X}")
        self.assertEqual([], saved)
        for source in ("Ştefan waited.", "Șerban waited.", "Zoë met José."):
            self.assertTrue(script._is_unmarked_skip_source(source), source)

    def test_every_script_needs_a_word_of_its_own(self):
        # A run of letters must be one script, and each script in the text
        # must have a run of two or more letters. Hangul jamo always refuse.
        for source in ("I saw a cat.", "J. R. Smith waited.", "\u03bf \u03b4\u03c1\u03cc\u03bc\u03bf\u03c2.",
                       "\u0928\u0940\u0930\u093e \u0928\u0947 \u0926\u0947\u0916\u093e.",
                       "\u1401\u1403 \u1405\u1406.", unicodedata.normalize("NFD", "\ube44\uac00 \uadf8\ucce4\ub2e4."), "\uff2e\uff49\uff41 waited."):
            self.assertTrue(script._is_unmarked_skip_source(source), source)
        for source in ("I.", "The sign said \u5c71 and nothing more.", "\u732b\u304c\u6765\u305f",
                       "Nia\u0391 waited.", "Nia waited \u03b1.", "\u3131\u314f waited.",
                       "\u1173 waited.", "\uffa1 waited.", "Nia waited \U0001bc80\U0001bc80.",
                       "Nia waited \u4e00\u4e00 then left.",
                       # An elided letter is no word of its script on its own.
                       "O\u2019\u0386\u03c1\u03b7\u03c2", "d\u2019\u0418\u0432\u0430\u043d"):
            self.assertFalse(script._is_unmarked_skip_source(source), source)

    def test_look_alikes_inside_a_run_of_their_own_script_stay_excluded(self):
        # The script rule cannot see a look-alike inside a word of its own
        # script; the closed exclusion list keeps these refused.
        for source in ("Nia called \ua78cBring the rope.\ua78c The rain.",
                       "\u14c0\u1426\u14c2\u152d\u1426 \u1431\u14a7\u1426.",
                       "\u092e\u0940\u0930\u093e\ua8fb\u0928\u0947 \u0926\u0947\u0916\u093e."):
            self.assertFalse(script._is_unmarked_skip_source(source), source)

    def test_a_generic_combining_mark_must_fold_into_its_letter(self):
        # Composed forms are plain; a comma-like mark with no precomposed
        # letter keeps the refusal, while a script's own vowel signs do not.
        for source in ("Rene\u0301 waited.", "T\u0307oole waited.", unicodedata.normalize("NFD", "Ἀθηνᾶ waited."),
                       "मीरा ने दरवाज़ा खोला", "Nia waited\tthere."):
            self.assertTrue(script._is_unmarked_skip_source(source), source)
        for source in ("The log reads it\u0313Stop now.", "Nia called\u0315Bring it.", "Rene\u0301\u0323 waited.",
                       "Nia waited \u0301there.", "\u0301Nia waited."):
            self.assertFalse(script._is_unmarked_skip_source(source), source)

    def test_a_hyphen_is_plain_only_between_two_letters(self):
        for source in ("The well-known road.", "Zoe\u0308-Ann waited.", "\u00c9le-de-ville waited."):
            self.assertTrue(script._is_unmarked_skip_source(source), source)
        for source in ("-Bring the rope.", "Nia waited.\n- Bring the rope.", "Nia waited.\n\t-Bring it.",
                       "The well--known road.", "The well -known road.", "The well- known road.",
                       "The road was well-", "A 12-year wait.", "The north-12 road.", "Nia (-) waited."):
            self.assertFalse(script._is_unmarked_skip_source(source), source)
