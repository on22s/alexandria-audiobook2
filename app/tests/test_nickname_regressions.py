"""Alias discovery must reject group mappings and malformed input shapes."""

from tests.test_support import assert_file_lock_released, use_private_cpu_fixture_lock
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import sys
import tempfile
import unicodedata
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import find_nicknames
import generate_script
import llm_provider
import cliff_speaker_dedupe
from tests.refactor_patch_helpers import patch_family
from tests.script_router_family import SCRIPT_ROUTER_FAMILY
import badigadi_artifacts
import badigadi_llm


class SetupReached(Exception):
    pass


class NicknameRegressionTests(unittest.TestCase):
    @staticmethod
    def client(contents):
        results = iter(contents)
        def create(**_kwargs):
            item = next(results)
            if isinstance(item, Exception):
                raise item
            return SimpleNamespace(choices=[SimpleNamespace(
                message=SimpleNamespace(content=item), finish_reason="stop")], usage=None)
        return SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=Mock(side_effect=create))))

    def test_chunk_retry_recovers_and_exhaustion_is_not_empty_success(self):
        entries = [{"speaker": "ALICE", "text": "Hello."},
                   {"speaker": "BETTY", "text": "Good day."}]
        error = RuntimeError("rate limited"); error.status_code = 429
        params = generate_script.LLMGenParams(api_retry_limit=1, retry_initial_delay_seconds=0)
        for replies, succeeds in (([error, '{"aliases":{"BETTY":"ALICE"}}'], True),
                                  ([error, error], False)):
            with self.subTest(succeeds=succeeds), tempfile.TemporaryDirectory() as tmp, \
                 patch_family((badigadi_artifacts, badigadi_llm, generate_script), 'get_response_log_path', return_value=str(Path(tmp, "response.log"))), \
                 redirect_stdout(io.StringIO()):
                client = self.client(replies)
                if succeeds:
                    aliases, _ = find_nicknames.find_nicknames(client, "model", entries, params=params)
                    self.assertEqual({"BETTY": "ALICE"}, aliases)
                else:
                    with self.assertRaisesRegex(RuntimeError, "chunk 1/1"):
                        find_nicknames.find_nicknames(client, "model", entries, params=params)
                self.assertEqual(2, client.chat.completions.create.call_count)

    def run_cli(self, tmp, config, primary, secondary=None, append=False, output=None):
        from contextlib import ExitStack
        script = Path(tmp, "script.json")
        script.write_text(json.dumps([{"speaker": "ALICE", "text": "Hello."},
                                      {"speaker": "BETTY", "text": "Good day."}]))
        aliases = Path(tmp, "aliases.json")
        if not aliases.exists():
            aliases.write_text('{"OLD":"CANONICAL"}')
        argv = ["find_nicknames.py", "--input", str(script), "--aliases-file", str(aliases)]
        if append:
            argv.append("--append")
        output = output if output is not None else io.StringIO()
        with ExitStack() as stack:
            stack.enter_context(redirect_stdout(output))
            stack.enter_context(patch.object(sys, "argv", argv))
            stack.enter_context(patch.object(find_nicknames, "get_runtime_data_dir", return_value=tmp))
            stack.enter_context(patch.object(find_nicknames, "load_app_config", return_value=config))
            stack.enter_context(patch.object(find_nicknames, "ensure_ideal_settings",
                                            return_value=(False, {"loaded": True, "context_length": 8192}, "test")))
            stack.enter_context(patch.object(find_nicknames, "ensure_cached_or_benchmarked_concurrency", return_value=1))
            stack.enter_context(patch.object(find_nicknames, "make_llm_client", return_value=primary, create=True))
            stack.enter_context(patch.object(llm_provider, "make_llm_client",
                                            side_effect=[primary, secondary] if secondary else [primary]))
            stack.enter_context(patch_family((badigadi_artifacts, badigadi_llm, generate_script), 'get_response_log_path', return_value=str(Path(tmp, "response.log"))))
            find_nicknames.main()
        return aliases, output

    def test_cli_uses_actual_run_factory_and_switches_to_secondary_profile(self):
        error = RuntimeError("rate limited"); error.status_code = 429
        primary = self.client([error])
        secondary = self.client(['{"aliases":{"BETTY":"ALICE"}}'])
        config = {"llm_mode": "local", "llm_failover": True,
                  "llm_local": {"base_url": "http://localhost:1234/v1", "model_name": "primary",
                                "api_retry_limit": 0, "retry_initial_delay_seconds": 0},
                  "llm_remote": {"base_url": "http://remote:1234/v1", "model_name": "secondary"}}
        with tempfile.TemporaryDirectory() as tmp:
            aliases, output = self.run_cli(tmp, config, primary, secondary)
            self.assertEqual({"BETTY": "ALICE", "OLD": "CANONICAL"},
                             json.loads(aliases.read_text()))
            self.assertIn("completed successfully", output.getvalue())
        primary.chat.completions.create.assert_called_once()
        secondary.chat.completions.create.assert_called_once()
        self.assertEqual("secondary", secondary.chat.completions.create.call_args.kwargs["model"])

    def test_cli_failure_preserves_previous_alias_file_and_does_not_report_success(self):
        error = RuntimeError("unavailable"); error.status_code = 503
        config = {"llm_local": {"model_name": "primary", "api_retry_limit": 1,
                                "retry_initial_delay_seconds": 0}}
        with tempfile.TemporaryDirectory() as tmp:
            aliases = Path(tmp, "aliases.json")
            aliases.write_text('{"OLD":"CANONICAL"}')
            before = aliases.read_bytes()
            output = io.StringIO()
            with self.assertRaisesRegex(RuntimeError, "chunk 1/1"):
                self.run_cli(tmp, config, self.client([error, error]), output=output)
            self.assertEqual(before, aliases.read_bytes())
            self.assertNotIn("completed successfully", output.getvalue())

    def test_later_chunk_failure_does_not_publish_successful_partial_aliases(self):
        error = RuntimeError("unavailable"); error.status_code = 503
        config = {"llm_local": {"model_name": "primary", "api_retry_limit": 0,
                                "retry_initial_delay_seconds": 0}}
        client = self.client(['{"aliases":{"BETTY":"ALICE"}}', error])
        with tempfile.TemporaryDirectory() as tmp, \
             patch.object(find_nicknames, "_chunk_evidence", return_value=[["- first"], ["- second"]]):
            aliases = Path(tmp, "aliases.json")
            aliases.write_text('{"OLD":"CANONICAL"}')
            before = aliases.read_bytes()
            output = io.StringIO()
            with self.assertRaisesRegex(RuntimeError, "chunk 2/2"):
                self.run_cli(tmp, config, client, output=output)
            self.assertEqual(before, aliases.read_bytes())
            self.assertNotIn("completed successfully", output.getvalue())
            self.assertEqual(2, client.chat.completions.create.call_count)

    def test_valid_existing_registry_is_normalized_without_mutating_input(self):
        entries = [{"speaker": "ALICE", "text": "Hello."},
                   {"speaker": "BETTY", "text": "Good day."}]
        registry = {" ALICE ": " BETTY "}
        client = self.client(["{}"])
        with tempfile.TemporaryDirectory() as tmp, \
             patch_family((badigadi_artifacts, badigadi_llm, generate_script), 'get_response_log_path', return_value=str(Path(tmp, "response.log"))), \
             redirect_stdout(io.StringIO()):
            self.assertEqual(({}, {}), find_nicknames.find_nicknames(
                client, "model", entries, existing_aliases=registry))
        self.assertEqual({" ALICE ": " BETTY "}, registry)
        prompt = client.chat.completions.create.call_args.kwargs["messages"][-1]["content"]
        self.assertIn('"ALICE": "BETTY"', prompt)

    def test_batch_review_does_not_review_or_clear_checkpoint_after_nickname_failure(self):
        import asyncio
        from fastapi import BackgroundTasks
        from routers import script as routes
        with use_private_cpu_fixture_lock(), tempfile.TemporaryDirectory() as tmp:
            book = Path(tmp, "book.json")
            book.write_text('[{"speaker":"ALICE","text":"Keep this."}]')
            checkpoint = Path(str(book) + ".review_checkpoint.json")
            checkpoint.write_text("preserve checkpoint")
            state = {"batch_review": {"running": False, "cancel": False}}
            background = BackgroundTasks()
            import core
            with patch.object(core, "DATA_DIR", tmp), \
                 patch.object(core, "process_state", state), \
                 patch.object(core, "_task_claims", {}), \
                 patch_family(SCRIPT_ROUTER_FAMILY, "SCRIPTS_DIR", tmp), \
                 patch_family(SCRIPT_ROUTER_FAMILY, "process_state", state), \
                 patch_family(SCRIPT_ROUTER_FAMILY, "check_global_gpu_lock"), \
                 patch.object(core, "claim_gpu_task", wraps=core.claim_gpu_task) as claim, \
                 patch_family(SCRIPT_ROUTER_FAMILY, "_init_task_log", return_value=str(Path(tmp, "task.log"))), \
                 patch_family(SCRIPT_ROUTER_FAMILY, "_write_batch_review_report", return_value=None), \
                 patch_family(SCRIPT_ROUTER_FAMILY, "_stream_subprocess_to_logs", return_value=(1, ["Nickname discovery failed"])) as stream:
                asyncio.run(routes.review_script_batch_start(routes.BatchReviewRequest(
                    script_names=["book"], dedupe_speakers=True, find_nicknames=True,
                    bidirectional=False), background))
                # Execute the registered ownership wrapper, including lease cleanup.
                asyncio.run(background())
                claim.assert_called_once_with("batch_review", resources=(core.get_saved_book_destination_path(book),))
                self.assertEqual({}, core._task_claims)
                self.assertFalse(state["batch_review"]["running"])
            stream.assert_called_once()
            self.assertEqual("failed", state["batch_review"]["tasks"][0]["status"])
            self.assertEqual("preserve checkpoint", checkpoint.read_text())
            self.assertEqual('[{"speaker":"ALICE","text":"Keep this."}]', book.read_text())
            self.assertTrue(any("nickname" in line.lower() and "failed" in line.lower()
                                for line in state["batch_review"]["logs"]))

    def test_bad_existing_registry_is_rejected_before_client_setup(self):
        for value in (["ALICE"], {"ALICE": 7}, {"ALICE": None}, {"ALICE": ["BETTY"]}):
            with self.subTest(value=value), tempfile.TemporaryDirectory() as tmp:
                script = Path(tmp, "script.json")
                script.write_text('[{"speaker":"ALICE","text":"Hi."}]')
                aliases = Path(tmp, "aliases.json")
                aliases.write_text(json.dumps(value))
                before = aliases.read_bytes()
                with patch.object(sys, "argv", ["nicknames", "--input", str(script), "--append",
                                                "--aliases-file", str(aliases)]), \
                     patch.object(find_nicknames, "load_app_config", side_effect=SetupReached) as setup, \
                     redirect_stdout(io.StringIO()) as output:
                    with self.assertRaises(SystemExit) as error:
                        find_nicknames.main()
                self.assertEqual(1, error.exception.code)
                self.assertIn("alias", output.getvalue().lower())
                setup.assert_not_called()
                self.assertEqual(before, aliases.read_bytes())

    def test_direct_invalid_registry_raises_controlled_error_before_scanning(self):
        for value in (["ALICE"], {7: "BETTY"}, {"ALICE": 7}):
            with self.subTest(value=value), patch.object(find_nicknames, "collect_context") as scan:
                with self.assertRaisesRegex(ValueError, "alias"):
                    find_nicknames.find_nicknames(object(), "model", [], existing_aliases=value)
                scan.assert_not_called()

    def test_groups_on_either_side_are_rejected(self):
        speakers = ["ALICE", "BETTY", "TWINS", "LIO AND LEA", "CROWD"]
        for aliases in ({"ALICE": "TWINS"}, {"ALICE": "LIO AND LEA"},
                        {"TWINS": "ALICE"}, {"TWINS": "CROWD"}):
            with self.subTest(aliases=aliases), redirect_stdout(io.StringIO()):
                actual, _ = find_nicknames._parse_alias_response(json.dumps({"aliases": aliases}), speakers)
                self.assertEqual({}, actual)
        actual, _ = find_nicknames._parse_alias_response(
            json.dumps({"aliases": {"ALICE": "BETTY"}}), speakers)
        self.assertEqual({"ALICE": "BETTY"}, actual)

    def test_word_prefixes_do_not_fabricate_name_cooccurrence(self):
        entries = [{"speaker": "ANN", "text": "Hello."},
                   {"speaker": "BEAT", "text": "Good day."},
                   {"speaker": "NARRATOR", "text": "The annual report described a beating."}]
        self.assertEqual([], find_nicknames.collect_context(entries)[2])
        entries[-1]["text"] = "Ann and Beat met."
        self.assertEqual(["Ann and Beat met."], find_nicknames.collect_context(entries)[2])

    def test_apostrophe_ending_name_token_still_counts_as_a_mention(self):
        entries = [{"speaker": "JAMES'", "text": "Hello."},
                   {"speaker": "ANN", "text": "Good day."},
                   {"speaker": "NARRATOR", "text": "James' and Ann met."}]
        self.assertEqual(["James' and Ann met."], find_nicknames.collect_context(entries)[2])

    def test_bad_evidence_is_reported_and_does_not_crash_wave_merge(self):
        entries = [{"speaker": "ALICE", "text": "Hello."},
                   {"speaker": "BETTY", "text": "Good day."}]
        response = SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=json.dumps({
            "aliases": {"BETTY": "ALICE"}, "evidence": "oops"})), finish_reason="stop")], usage=None)
        client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(
            create=Mock(return_value=response))))
        with patch.object(find_nicknames, "warn_unparseable_llm_json") as warn:
            aliases, evidence = find_nicknames.find_nicknames(client, "model", entries)
        self.assertEqual({"BETTY": "ALICE"}, aliases)
        self.assertEqual({}, evidence)
        warn.assert_called_once()

    def test_valid_evidence_mapping_is_preserved(self):
        expected = {"BETTY": "Alice called her Betty."}
        aliases, evidence = find_nicknames._parse_alias_response(json.dumps({
            "aliases": {"BETTY": "ALICE"}, "evidence": expected}), ["ALICE", "BETTY"])
        self.assertEqual({"BETTY": "ALICE"}, aliases)
        self.assertEqual(expected, evidence)

    def test_cli_rejects_bad_script_shape_before_model_setup(self):
        for value in ({"speaker": "ALICE"}, [None]):
            with self.subTest(value=value), tempfile.TemporaryDirectory() as tmp:
                script = Path(tmp, "script.json")
                script.write_text(json.dumps(value))
                with patch.object(sys, "argv", ["find_nicknames.py", "--input", str(script)]), \
                     patch.object(find_nicknames, "get_runtime_data_dir", return_value=tmp), \
                     patch.object(find_nicknames, "load_app_config", side_effect=SetupReached) as load, \
                     redirect_stdout(io.StringIO()) as output:
                    with self.assertRaises(SystemExit) as raised:
                        find_nicknames.main()
                self.assertEqual(1, raised.exception.code)
                load.assert_not_called()
                self.assertIn("JSON list", output.getvalue())

    def test_cli_accepts_entry_objects_before_model_setup(self):
        with tempfile.TemporaryDirectory() as tmp:
            script = Path(tmp, "script.json")
            script.write_text(json.dumps([{"speaker": "ALICE", "text": "Hi."}]))
            with patch.object(sys, "argv", ["find_nicknames.py", "--input", str(script)]), \
                 patch.object(find_nicknames, "get_runtime_data_dir", return_value=tmp), \
                 patch.object(find_nicknames, "load_app_config", side_effect=SetupReached), \
                 redirect_stdout(io.StringIO()):
                with self.assertRaises(SetupReached):
                    find_nicknames.main()




class NicknameResponseShapeTests(unittest.TestCase):
    client = staticmethod(NicknameRegressionTests.client)
    run_cli = NicknameRegressionTests.run_cli

    def test_invalid_alias_container_refuses_without_overwriting_human_registry(self):
        for aliases in ([], ['BETTY'], 'BETTY', 7, 0, True, False, None):
            with self.subTest(aliases=aliases), tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp, 'aliases.json')
                path.write_bytes(b'{"OLD":"CANONICAL"}')
                before = path.read_bytes()
                output = io.StringIO()
                config = {'llm_local': {'model_name': 'primary', 'api_retry_limit': 0,
                                        'retry_initial_delay_seconds': 0}}
                reply = json.dumps({'aliases': aliases, 'evidence': {}})
                with self.assertRaisesRegex(ValueError, 'aliases must be an object'):
                    self.run_cli(tmp, config, self.client([reply]), output=output)
                self.assertEqual(before, path.read_bytes())
                self.assertNotIn('completed successfully', output.getvalue())

    def test_valid_empty_object_is_success_without_registry_loss(self):
        with tempfile.TemporaryDirectory() as tmp:
            path, output = self.run_cli(tmp, {}, self.client(['{"aliases":{}}']))
            self.assertEqual({'OLD': 'CANONICAL'}, json.loads(path.read_text()))
            self.assertIn('completed successfully', output.getvalue())


class SharedNameContextEvidenceTests(unittest.TestCase):
    def test_two_full_names_reach_discovery_but_one_ambiguous_name_is_not_two_characters(self):
        import copy
        passages = ["Harry Potter met Harry Dunbar near the gate.",
                    "Potter and Dunbar spoke quietly."]
        ambiguous = "Harry walked alone down the street."
        entries = [{"speaker": "HARRY POTTER", "text": "I will wait."},
                   {"speaker": "HARRY DUNBAR", "text": "I am here."},
                   {"speaker": "NARRATOR", "text": ambiguous}] + [
                       {"speaker": "NARRATOR", "text": text} for text in passages]
        before = copy.deepcopy(entries)
        for ordered in (entries, list(reversed(entries))):
            with self.subTest(reversed=ordered is not entries):
                speakers, samples, evidence = find_nicknames.collect_context(ordered)
                self.assertEqual(["HARRY DUNBAR", "HARRY POTTER", "NARRATOR"], speakers)
                self.assertEqual(set(passages), set(evidence))
                self.assertNotIn(ambiguous, evidence)
                with patch.object(find_nicknames, "call_llm_for_object", return_value={}) as request, \
                     redirect_stdout(io.StringIO()):
                    self.assertEqual(({}, {}), find_nicknames.find_nicknames(object(), "fixture", ordered))
                prompt = request.call_args.args[3]
                context = prompt.split("CONTEXT PASSAGES", 1)[1]
                self.assertTrue(all(text in context for text in passages))
                self.assertNotIn(ambiguous, context)
                self.assertIn('"HARRY POTTER"', prompt)
                self.assertIn('"HARRY DUNBAR"', prompt)
        self.assertEqual(before, entries)


class ReservedNarratorAliasTests(unittest.TestCase):
    @staticmethod
    def entries():
        return [{"speaker": "NARRATION", "text": "Alice watched Betty enter."},
                {"speaker": "NARRATIVE", "text": "Betty waved at Alice."},
                {"speaker": "ALICE", "text": "Hello, Betty."},
                {"speaker": "BETTY", "text": "Hello, Alice."}]

    def test_shared_review_guard_blocks_every_reserved_narrator_in_both_directions(self):
        import review_script
        for label in ("NARRATOR", "NARRATION", "NARRATIVE", "Narration", "narrative"):
            with self.subTest(label=label):
                self.assertFalse(review_script.is_speaker_merge_allowed(label, "ALICE"))
                self.assertFalse(review_script.is_speaker_merge_allowed("ALICE", label))
                self.assertEqual({}, review_script.get_resolved_speaker_merge_map({label: "ALICE"}))
                self.assertEqual({}, review_script.get_resolved_speaker_merge_map({"ALICE": label}))
        self.assertTrue(review_script.is_speaker_merge_allowed("BETTY", "ALICE"))
        self.assertFalse(review_script.is_speaker_merge_allowed("ALICE AND BETTY", "ALICE"))
        self.assertFalse(review_script.is_speaker_merge_allowed("ALICE", "UNKNOWN"))

    def test_actual_nickname_cli_publishes_character_alias_without_narrator_aliases(self):
        from contextlib import ExitStack
        proposals = {"NARRATION": "ALICE", "ALICE": "NARRATIVE", "BETTY": "ALICE"}
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            script = root / "script.json"
            script.write_text(json.dumps(self.entries()))
            original = script.read_bytes()
            registry = root / "aliases.json"
            registry.write_text('{"OLD":"HUMAN ROOT"}')
            client = NicknameRegressionTests.client([json.dumps({"aliases": proposals})])
            output = io.StringIO()
            config = {"llm_mode": "local", "llm_local": {"model_name": "fixture"}}
            with ExitStack() as stack:
                stack.enter_context(redirect_stdout(output))
                stack.enter_context(patch.object(sys, "argv", ["find_nicknames.py", "--input", str(script),
                    "--aliases-file", str(registry)]))
                stack.enter_context(patch.object(find_nicknames, "get_runtime_data_dir", return_value=tmp))
                stack.enter_context(patch.object(find_nicknames, "load_app_config", return_value=config))
                stack.enter_context(patch.object(find_nicknames, "make_run_client", return_value=client))
                stack.enter_context(patch.object(find_nicknames, "ensure_ideal_settings",
                    return_value=(False, {"loaded": True, "context_length": 8192}, "fixture")))
                stack.enter_context(patch.object(find_nicknames, "ensure_cached_or_benchmarked_concurrency", return_value=1))
                stack.enter_context(patch_family((badigadi_artifacts, badigadi_llm, generate_script), 'get_response_log_path', return_value=str(root / "responses.log")))
                find_nicknames.main()
            self.assertEqual({"OLD": "HUMAN ROOT", "BETTY": "ALICE"}, json.loads(registry.read_text()))
            self.assertEqual(original, script.read_bytes())
            self.assertIn("protected speaker mapping", output.getvalue())
            self.assertIn("completed successfully", output.getvalue())
            client.chat.completions.create.assert_called_once()
            assert_file_lock_released(str(registry))

    def test_actual_review_dedupe_applies_a_legacy_multilingual_alias(self):
        import review_script

        with tempfile.TemporaryDirectory() as tmp:
            registry = Path(tmp) / "aliases.json"
            original = json.dumps({"众人": "张三"}, ensure_ascii=False).encode()
            registry.write_bytes(original)
            entries = [{"speaker": "众人", "text": "We can start now."},
                       {"speaker": "村民们", "text": "So can we."},
                       {"speaker": "张三", "text": "Please do."}]
            with patch.object(cliff_speaker_dedupe, "call_llm_for_object", return_value={"村民们": "张三"}) as model, \
                    redirect_stdout(io.StringIO()):
                result = review_script.dedupe_speakers(None, "fixture", entries, registry_path=str(registry))
            self.assertIn('"众人": "张三"', model.call_args.args[3])
            self.assertEqual(({"众人": "张三"}, 1, [(0, "speaker", "张三")]), result)
            self.assertEqual(original, registry.read_bytes())

    def test_a_new_link_does_not_carry_another_spelling_of_a_group(self):
        import review_script

        with tempfile.TemporaryDirectory() as tmp:
            entries = [{"speaker": name, "text": "Please wait."} for name in ("太郎・花子", "太郎 花子", "健司")]
            path = Path(tmp) / "aliases.json"
            proposed = {"太郎 花子": "健司"}
            expected = (proposed, 1, [(1, "speaker", "健司")])
            with patch.object(cliff_speaker_dedupe, "call_llm_for_object", side_effect=[proposed, {}]), \
                    redirect_stdout(io.StringIO()):
                first = review_script.dedupe_speakers(None, "fixture", entries, registry_path=str(path))
                self.assertEqual(expected, first)
                self.assertEqual(proposed, json.loads(path.read_bytes()))
                retry = review_script.dedupe_speakers(None, "fixture", entries, registry_path=str(path))
            self.assertEqual(expected, retry)

    def test_a_saved_group_link_covers_other_punctuation_of_that_group(self):
        import review_script

        for stored, actual in (("太郎・花子", "太郎･花子"), ("太郎・花子", "太郎 ・ 花子"), ("众人", "众人。"),
                               ("les gardes", "Les Gardes!"), ("Hans und Grete", "“Hans und Grete”")):
            with self.subTest(actual=actual), tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp) / "aliases.json"
                path.write_text(json.dumps({stored: "健司"}), encoding="utf-8")
                entries = [{"speaker": name, "text": "Please wait."} for name in (actual, "健司")]
                with patch.object(cliff_speaker_dedupe, "call_llm_for_object", return_value={}), redirect_stdout(io.StringIO()):
                    merges, _, _ = review_script.dedupe_speakers(None, "fixture", entries, registry_path=str(path))
                self.assertEqual({actual: "健司"}, merges)
                self.assertEqual({stored: "健司"}, json.loads(path.read_bytes()))

    def test_an_unrelated_proposal_keeps_the_saved_chain_to_a_group(self):
        import review_script

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "aliases.json"
            stored = {"老李": "阿伯", "阿伯": "众人"}
            path.write_text(json.dumps(stored), encoding="utf-8")
            entries = [{"speaker": name, "text": "Please wait."} for name in ("老李", "小王", "王明", "众人")]
            with patch.object(cliff_speaker_dedupe, "call_llm_for_object", return_value={"小王": "王明"}), \
                    redirect_stdout(io.StringIO()):
                merges, _, changes = review_script.dedupe_speakers(None, "fixture", entries, registry_path=str(path))
            self.assertEqual({"老李": "众人", "小王": "王明"}, merges)
            self.assertEqual([(0, "speaker", "众人"), (1, "speaker", "王明")], changes)
            self.assertEqual(stored | {"小王": "王明"}, json.loads(path.read_bytes()))

    def test_review_reloads_saved_chains_and_guards_new_aliases_under_lock(self):
        import review_script

        with tempfile.TemporaryDirectory() as tmp:
            registry = Path(tmp) / "aliases.json"
            registry.write_text(json.dumps({"众人": "张三"}))
            current = {"众人": "老李", "老李": "李四", "守卫": "NARRATOR", "CROWD": "李四"}
            entries = [{"speaker": name, "text": "Please wait."}
                       for name in ("众人", "村民们", "守卫", "CROWD", "小李", "李四", "阿明")]

            def propose(*args, **kwargs):
                registry.write_text(json.dumps(current))
                # A competing group proposal for the same alias must not displace a valid one.
                return {"村民们": "李四", "小李": "李四", "小李 ": "众人", "阿明": "众人"}

            staging = {}
            with patch.object(cliff_speaker_dedupe, "call_llm_for_object", side_effect=propose), \
                    redirect_stdout(io.StringIO()):
                result = review_script.dedupe_speakers(None, "fixture", entries, registry_path=str(registry),
                                                       registry_staging=staging)
            self.assertEqual(({"众人": "李四", "小李": "李四"}, 2,
                              [(0, "speaker", "李四"), (4, "speaker", "李四")]), result)
            self.assertEqual(registry.read_bytes(), staging["before"])
            self.assertEqual(current | {"小李": "李四"}, json.loads(staging["after"]))
            assert_file_lock_released(str(registry))

    def test_actual_review_dedupe_ignores_protected_registry_and_model_proposals(self):
        import copy
        import review_script
        proposals = {"NARRATION": "ALICE", "ALICE": "NARRATIVE", "BETTY": "ALICE"}
        for with_registry in (False, True):
            with self.subTest(with_registry=with_registry), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                registry = root / "aliases.json"
                registry.write_text(json.dumps({"NARRATION": "ALICE", "ALICE": "NARRATIVE"}))
                original_registry = registry.read_bytes()
                entries = self.entries()
                before = copy.deepcopy(entries)
                client = NicknameRegressionTests.client([json.dumps(proposals)])
                with patch_family((badigadi_artifacts, badigadi_llm, generate_script), 'get_response_log_path', return_value=str(root / "responses.log")), \
                     redirect_stdout(io.StringIO()):
                    mapping, renamed, changes = review_script.dedupe_speakers(
                        client, "fixture", entries, registry_path=str(registry) if with_registry else None)
                if with_registry:
                    # The human ALICE→NARRATIVE edge stays on disk. Automatic
                    # BETTY→ALICE must not reach that protected narrator root.
                    self.assertEqual(({}, 0, []), (mapping, renamed, changes))
                    self.assertEqual(original_registry, registry.read_bytes())
                else:
                    self.assertEqual({"BETTY": "ALICE"}, mapping)
                    self.assertEqual(1, renamed)
                    self.assertEqual([(3, "speaker", "ALICE")], changes)
                    self.assertEqual(original_registry, registry.read_bytes())
                self.assertEqual(before, entries)



class NicknameAliasGraphSafetyTests(unittest.TestCase):
    def test_protected_intermediate_cannot_be_flattened_away(self):
        # #1801 A: every edge of a chain is checked, not just its endpoints.
        from speaker_identity import get_resolved_speaker_merge_map
        for protected in ("NARRATOR", "LIO AND LEA"):
            with self.subTest(protected=protected):
                self.assertEqual({}, get_resolved_speaker_merge_map({"A": protected, protected: "ALICE"}))
                # A legitimate prefix survives; resolution stops before the protected edge.
                self.assertEqual({"B": "A"}, get_resolved_speaker_merge_map(
                    {"B": "A", "A": protected, protected: "ALICE"}))
        # Unprotected chains still flatten, cycles are still omitted.
        self.assertEqual({"A": "C", "B": "C"}, get_resolved_speaker_merge_map({"A": "B", "B": "C"}))
        self.assertEqual({}, get_resolved_speaker_merge_map({"A": "B", "B": "A"}))

    def test_protected_alias_is_not_a_library_member_label_or_exact_match(self):
        # #1801 B: a protected narrator/group alias never becomes a member label.
        import core
        from routers import voice_library
        aliases = {"NARRATOR": "ALICE", "LIO AND LEA": "ALICE", "ALLY": "ALICE"}
        labels = core.get_member_labels({"name": "ALICE"}, aliases)
        self.assertEqual(["ALICE", "ALLY"], labels)
        pool = {"alice": {"key": "alice", "name": "ALICE", "source": "cast", "type": "lora",
                          "labels": labels, "known_as": []}}
        proposals = {p["character"]: p["match"] for p in voice_library._build_match_proposals(
            {"NARRATOR": 9, "LIO AND LEA": 5, "ALLY": 3}, pool)}
        for protected in ("NARRATOR", "LIO AND LEA"):
            match = proposals[protected]
            self.assertFalse(match and match["exact"], f"{protected} was an exact match: {match}")
        self.assertEqual((True, "alias"), (proposals["ALLY"]["exact"], proposals["ALLY"]["via"]))

    def test_locked_publication_preserves_human_terminal_identity(self):
        from speaker_identity import get_resolved_speaker_merge_map
        human = {'HUMAN ALIAS': 'APPROVED ROOT'}
        for proposals in ({'APPROVED ROOT': 'OTHER ROOT'},
                          {'approved-root': 'OTHER ROOT'},
                          {'APPROVED ROOT': 'BRIDGE', 'BRIDGE': 'OTHER ROOT'}):
            with self.subTest(proposals=proposals), tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp, 'aliases.json')
                path.write_text(json.dumps(human, indent=3) + '\n')
                before = path.read_bytes()
                saved = find_nicknames.save_discovered_aliases(
                    str(path), proposals, roster=['APPROVED ROOT', 'OTHER ROOT'])
                self.assertEqual('APPROVED ROOT',
                                 get_resolved_speaker_merge_map(saved)['HUMAN ALIAS'])
                expected = dict(human)
                if 'BRIDGE' in proposals:
                    expected['BRIDGE'] = 'OTHER ROOT'
                self.assertEqual(expected, saved)
                self.assertEqual(expected, json.loads(path.read_text()))
                if expected == human:
                    self.assertEqual(before, path.read_bytes())
                assert_file_lock_released(str(path))

    def test_safe_proposals_protect_normalized_terminal_roots_in_both_modes(self):
        from speaker_identity import get_safe_alias_proposals
        human = {'HUMAN ALIAS': 'INTERMEDIATE', 'INTERMEDIATE': 'APPROVED JOS\u00c9'}
        for flatten in (True, False):
            for root in ('APPROVED JOS\u00c9', 'approved-jose\u0301'):
                for target in ('OTHER ROOT', 'BRIDGE'):
                    proposals = {root: target, 'BRIDGE': 'OTHER ROOT',
                                 'NEW ALIAS': 'HUMAN ALIAS', 'SAFE ALIAS': 'OTHER ROOT'}
                    original = dict(proposals)
                    with self.subTest(flatten=flatten, root=root, target=target):
                        safe = get_safe_alias_proposals(
                            [proposals], ['APPROVED JOS\u00c9', 'OTHER ROOT'], human,
                            flatten=flatten)
                        self.assertEqual({
                            'BRIDGE': 'OTHER ROOT', 'SAFE ALIAS': 'OTHER ROOT',
                            'NEW ALIAS': 'APPROVED JOS\u00c9' if flatten else 'HUMAN ALIAS',
                        }, safe)
                        self.assertEqual(original, proposals)
                        self.assertEqual({'HUMAN ALIAS': 'INTERMEDIATE',
                                          'INTERMEDIATE': 'APPROVED JOS\u00c9'}, human)

    def test_actual_discovery_rejects_cycles_across_and_within_waves_and_resolves_chains(self):
        from unittest.mock import patch
        entries=[{'speaker':name,'text':'Line '+name} for name in ('A','B','C','D')]
        cases=[([{'A':'B','B':'A','C':'A'}],1,{}),
               ([{'A':'B'},{'B':'A'}],1,{}),
               ([{'A':'B'},{'B':'A'},{'C':'A'}],3,{}),
               ([{'A':'B'},{'B':'C'}],1,{'A':'C','B':'C'}),
               ([{'A':'B'},{'a':'C'}],2,{})]
        for proposals,concurrency,expected in cases:
            with self.subTest(proposals=proposals,concurrency=concurrency),tempfile.TemporaryDirectory() as tmp:
                root=Path(tmp);script=root/'script.json';registry=root/'aliases.json'
                script.write_text(json.dumps(entries));source_before=script.read_bytes()
                registry.write_text('{}')
                with patch.object(find_nicknames,'_chunk_evidence',return_value=[[] for _ in proposals]), \
                     patch.object(find_nicknames,'call_llm_for_object',side_effect=[{'aliases':p} for p in proposals]):
                    aliases,_=find_nicknames.find_nicknames(object(),'fixture-model',json.loads(script.read_text()),concurrency=concurrency)
                self.assertEqual(expected,aliases)
                saved=find_nicknames.save_discovered_aliases(str(registry),aliases,roster=["A","B","C","D"])
                self.assertEqual(expected,saved)
                if expected:
                    self.assertEqual(expected,json.loads(registry.read_text()))
                self.assertEqual(source_before,script.read_bytes())

    def test_parser_refuses_unknown_canonical_and_retains_roster_chains(self):
        cases=[({'A':'INVENTED'},{}),({'A':'B','a':'C'},{}),({'A':'B','B':'C'},{'A':'C','B':'C'}),
               ({'A':'B','B':'A','C':'A'},{}),({'A':'UNKNOWN'},{}),
               ({'A':'A AND B'},{}),({'A AND B':'A'}, {})]
        for proposal,expected in cases:
            with self.subTest(proposal=proposal):
                actual,_=find_nicknames._parse_alias_response(json.dumps({'aliases':proposal}),['A','B','C','A AND B'])
                self.assertEqual(expected,actual)

    def test_locked_publication_keeps_normalized_human_keys_and_resolves_human_roots(self):
        for human,proposals,expected in (
                ({'Alice':'Betty'},{'A-L-I-C-E':'Betty'},{'Alice':'Betty'}),
                ({'A':'B'},{'B':'A'},{'A':'B'}),
                ({'Beth':'Elizabeth'},{'Liz':'Beth'},{'Beth':'Elizabeth','Liz':'Elizabeth'}),
                ({'Human':'APPROVED_ROOT'},{'Auto':'APPROVED_ROOT'},{'Human':'APPROVED_ROOT','Auto':'APPROVED_ROOT'}),
                ({},{'Auto':'UNAPPROVED_ROOT'},{})):
            with self.subTest(human=human,proposals=proposals),tempfile.TemporaryDirectory() as tmp:
                path=Path(tmp,'aliases.json');path.write_text(json.dumps(human,indent=3)+'\n')
                before=path.read_bytes();original_proposals=json.loads(json.dumps(proposals))
                result=find_nicknames.save_discovered_aliases(str(path),proposals)
                self.assertEqual(expected,result)
                self.assertEqual(expected,json.loads(path.read_text()))
                if expected==human:self.assertEqual(before,path.read_bytes())
                self.assertEqual(original_proposals,proposals)
                assert_file_lock_released(str(path))

    def test_invalid_human_graph_is_refused_without_changing_registry_bytes(self):
        for human in ({'A':'B','B':'A'},{'A':'B','a':'C'},{'A':None},['A']):
            with self.subTest(human=human),tempfile.TemporaryDirectory() as tmp:
                path=Path(tmp,'aliases.json');path.write_text(json.dumps(human,indent=3)+'\n');before=path.read_bytes()
                with self.assertRaises(ValueError):
                    find_nicknames.save_discovered_aliases(str(path),{'Auto':'A'})
                self.assertEqual(before,path.read_bytes())
                assert_file_lock_released(str(path))

    def test_out_of_book_human_root_is_available_to_real_discovery_without_prompt_bloat(self):
        entries=[{'speaker':'Liz','text':'Hello.'},{'speaker':'OTHER','text':'Reply.'}]
        human={'Beth':'Elizabeth'}
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp,'aliases.json');path.write_text(json.dumps(human));before=path.read_bytes()
            with patch.object(find_nicknames,'call_llm_for_object',return_value={'aliases':{'Liz':'Elizabeth'}}) as call:
                aliases,_=find_nicknames.find_nicknames(object(),'fixture-model',entries,existing_aliases=human)
            self.assertEqual({'Liz':'Elizabeth'},aliases)
            self.assertNotIn('"Beth":',call.call_args.args[3])
            self.assertEqual(before,path.read_bytes())
            saved=find_nicknames.save_discovered_aliases(str(path),aliases)
            self.assertEqual({'Beth':'Elizabeth','Liz':'Elizabeth'},saved)


    def test_latest_human_edit_during_discovery_cannot_be_closed_into_an_automatic_cycle(self):
        from utils import atomic_json_write,file_lock
        entries=[{'speaker':'A','text':'First.'},{'speaker':'B','text':'Second.'}]
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp,'aliases.json');path.write_text('{}')
            existing=find_nicknames.get_existing_aliases(str(path))
            def reply(*args,**kwargs):
                # A human edit lands after discovery captured its initial registry.
                with file_lock(str(path)):
                    atomic_json_write({'A':'B'},str(path))
                return {'aliases':{'B':'A'}}
            with patch.object(find_nicknames,'call_llm_for_object',side_effect=reply):
                aliases,_=find_nicknames.find_nicknames(object(),'fixture-model',entries,existing_aliases=existing)
            self.assertEqual({'B':'A'},aliases)
            human_bytes=path.read_bytes()
            saved=find_nicknames.save_discovered_aliases(str(path),aliases,roster=['A','B'])
            self.assertEqual({'A':'B'},saved)
            self.assertEqual(human_bytes,path.read_bytes())
            self.assertEqual({},existing)
            assert_file_lock_released(str(path))


def _abugida_words(script):
    """Synthetic words built from one script's letters and vowel signs (#2666)."""
    if script == "SINHALA":
        letter = {"RA": "RAYANNA", "MA": "MAYANNA", "SA": "DANTAJA SAYANNA",
                  "TA": "ALPAPRAANA TAYANNA", "PA": "ALPAPRAANA PAYANNA",
                  "NA": "DANTAJA NAYANNA", "LA": "DANTAJA LAYANNA"}
        sign = {"AA": "AELA-PILLA", "II": "DIGA IS-PILLA", "U": "KETTI PAA-PILLA",
                "I": "KETTI IS-PILLA"}
        get = lambda kind, key: unicodedata.lookup(
            f"SINHALA {'LETTER' if kind == 'L' else 'VOWEL SIGN'} "
            f"{letter[key] if kind == 'L' else sign[key]}")
    elif script == "THAI":
        letter = {"RA": "RO RUA", "MA": "MO MA", "SA": "SO SUA", "TA": "TO TAO",
                  "PA": "PO PLA", "NA": "NO NU", "LA": "LO LING"}
        sign = {"AA": "SARA I", "II": "SARA II", "U": "SARA U", "I": "SARA UE"}
        get = lambda kind, key: unicodedata.lookup(
            f"THAI CHARACTER {letter[key] if kind == 'L' else sign[key]}")
    else:
        get = lambda kind, key: unicodedata.lookup(
            f"{script} {'LETTER' if kind == 'L' else 'VOWEL SIGN'} {key}")
    word = lambda *parts: "".join(get(part[0], part[1:]) for part in parts)
    return {
        # speakers: RA-AA-MA and SA-II-TA-AA (like राम and सीता)
        "a": word("LRA", "VAA", "LMA"), "b": word("LSA", "VII", "LTA", "VAA"),
        # other words that start with the speakers' first letters, then a sign
        "c": word("LRA", "VU", "LPA", "VAA"), "d": word("LSA", "VU", "LNA", "VI", "LLA"),
        # a word whose tail after a sign is a whole other word
        "pa": word("LPA", "VAA"), "nil": word("LNA", "VI", "LLA"),
        "ra": word("LRA"), "sa": word("LSA"),
    }


ABUGIDA_SCRIPTS = ("DEVANAGARI", "BENGALI", "GUJARATI", "ORIYA", "TAMIL", "SINHALA", "THAI")


class AbugidaNameWordTests(unittest.TestCase):
    """#2666: a name in an abugida matches only whole words, signs included."""

    @staticmethod
    def cooccur(speakers, line):
        entries = [{"speaker": speaker, "text": "Hello."} for speaker in speakers]
        entries.append({"speaker": "NARRATOR", "text": line})
        return find_nicknames.collect_context(entries)[2]

    def test_the_issue_example_is_no_longer_cooccurrence(self):
        self.assertEqual(["राम"], find_nicknames._name_tokens("राम"))
        self.assertEqual(["सीता"], find_nicknames._name_tokens("सीता"))
        self.assertEqual([], self.cooccur(("राम", "सीता"), "रूपा और सुनील बाज़ार गए।"))
        self.assertEqual(["राम और सीता बाज़ार गए।"],
                         self.cooccur(("राम", "सीता"), "राम और सीता बाज़ार गए।"))

    def test_each_fixture_abugida_keeps_vowel_signs_inside_the_name(self):
        for script in ABUGIDA_SCRIPTS:
            w = _abugida_words(script)
            with self.subTest(script=script):
                self.assertEqual([w["a"]], find_nicknames._name_tokens(w["a"]))
                self.assertEqual([w["b"]], find_nicknames._name_tokens(w["b"]))
                self.assertEqual([], self.cooccur((w["a"], w["b"]), f"{w['c']} {w['d']}."))
                both = f"{w['a']} {w['b']}."
                self.assertEqual([both], self.cooccur((w["a"], w["b"]), both))
                self.assertEqual([], self.cooccur((w["a"], w["b"]), f"{w['a']} {w['a']}."))

    def test_a_word_never_starts_after_a_vowel_sign(self):
        # `pa` and `nil` are whole speakers, but here they are only the tails of
        # longer words after a vowel sign.
        for script in ABUGIDA_SCRIPTS:
            w = _abugida_words(script)
            with self.subTest(script=script):
                self.assertEqual([], self.cooccur((w["pa"], w["nil"]), f"{w['c']} {w['d']}."))

    def test_a_name_never_ends_before_a_vowel_sign(self):
        # One-letter speakers match their letter only when no sign follows it.
        for script in ABUGIDA_SCRIPTS:
            w = _abugida_words(script)
            with self.subTest(script=script):
                self.assertEqual([], self.cooccur((w["ra"], w["sa"]), f"{w['c']} {w['d']}."))
                line = f"{w['ra']} {w['sa']}."
                self.assertEqual([line], self.cooccur((w["ra"], w["sa"]), line))

    def test_zwj_and_zwnj_stay_inside_an_abugida_name(self):
        # A joiner only picks a glyph form, so the word is the same without it.
        for name in ("क्\u200dष", "क्\u200cष", "क्\u200d\u200dष"):
            with self.subTest(name=repr(name)):
                self.assertEqual(["क्ष"], find_nicknames._name_tokens(name))
        line = "क्ष क्\u200dषमा मिले।"
        self.assertEqual([], self.cooccur(("क्\u200dष", "मि"), line))

    def test_an_abugida_name_matches_with_and_without_a_joiner(self):
        # Devanagari kssa and Sinhala sri, typed with ZWJ or ZWNJ after the
        # virama and without it: the identity key drops both joiners, so the
        # nickname search must find either spelling of the name.
        for joined, plain, other in (("क्{}ष", "क्ष", "मिले"), ("ශ්{}රී", "ශ්රී", "සමන්")):
            for joiner in ("\u200d", "\u200c"):
                name = joined.format(joiner)
                with self.subTest(name=repr(name)):
                    line = f"{plain} {other}."
                    self.assertEqual([line], self.cooccur((name, other), line))
                    line = f"{name} {other}."
                    self.assertEqual([line], self.cooccur((plain, other), line))
                    self.assertEqual([], self.cooccur((name, other), f"{plain}{other}."))

    def test_a_joiner_outside_an_abugida_still_separates_words(self):
        # Persian ZWNJ and a ZWJ after a Latin letter split words exactly as before.
        self.assertEqual(["ann", "marie"], find_nicknames._name_tokens("Ann\u200dMarie"))
        line = "می\u200cروم با سارا."
        self.assertEqual([line], self.cooccur(("روم", "سارا"), line))
        line = "Ann\u200dMarie met Zoe."
        self.assertEqual([line], self.cooccur(("Marie", "Zoe"), line))

    def test_other_scripts_tokenise_as_before(self):
        # ZWNJ in Persian, a trailing mark with no composed form and CJK are
        # unchanged: the masking only touches abugida characters. Decomposed
        # accents are composed first now (#2705, see `OptionalMarkNameWordTests`).
        for name, tokens in (("می\u200cروم", ["می", "روم"]), ("ИВАН\u0301", ["иван"]),
                             ("田中 太郎", ["田中", "太郎"]), ("O'BRIEN", ["o'brien"]),
                             ("ANN (INTERNAL)", ["ann"])):
            with self.subTest(name=repr(name)):
                self.assertEqual(tokens, find_nicknames._name_tokens(name))
        self.assertEqual(["Иван\u0301 и Анна."], self.cooccur(("ИВАН\u0301", "Анна"), "Иван\u0301 и Анна."))
        self.assertEqual(["Иван и Анна."], self.cooccur(("ИВАН\u0301", "Анна"), "Иван и Анна."))

    def test_dotless_i_cooccurrence_matches_case_variants(self):
        for pair, prose, expected in (
            (("Ayşe", "Can"), "AYŞE ve Can geldi.", True),
            (("AYŞE", "Can"), "Ayşe ve Can geldi.", True),
            (("Kılıç", "Can"), "KILIÇ ve Can geldi.", True),
            (("KILIÇ", "Can"), "Kılıç ve Can geldi.", True),
            (("Kalıç", "Can"), "KILIÇ ve Can geldi.", False),
        ):
            with self.subTest(pair=pair, prose=prose):
                self.assertEqual([prose] if expected else [], self.cooccur(pair, prose))

    def test_existing_alias_snapshot_keeps_dotless_i_case_variants(self):
        for speaker, existing_key, target in (
            ("Ayşe", "AYŞE", "Ayşe Hanım"),
            ("Kılıç", "KILIÇ", "Kılıç Bey"),
        ):
            with self.subTest(speaker=speaker, existing_key=existing_key):
                prompts = []
                def create(**kwargs):
                    prompts.append(kwargs["messages"][1]["content"])
                    return SimpleNamespace(choices=[SimpleNamespace(
                        message=SimpleNamespace(content='{"aliases":{},"evidence":{}}'),
                        finish_reason="stop")], usage=None)
                client = SimpleNamespace(chat=SimpleNamespace(
                    completions=SimpleNamespace(create=Mock(side_effect=create))))
                entries = [
                    {"speaker": speaker, "text": "Merhaba."},
                    {"speaker": "Can", "text": "Selam."},
                ]
                with tempfile.TemporaryDirectory() as tmp, \
                     patch_family((badigadi_artifacts, badigadi_llm, generate_script), 'get_response_log_path', return_value=str(Path(tmp, "response.log"))), \
                     redirect_stdout(io.StringIO()):
                    find_nicknames.find_nicknames(
                        client, "model", entries,
                        existing_aliases={existing_key: target, "Kalıç": "Kalıç Bey"})
                self.assertEqual(1, len(prompts))
                self.assertIn(f'"{existing_key}": "{target}"', prompts[0])
                self.assertNotIn("Kalıç", prompts[0])


class OptionalMarkNameWordTests(unittest.TestCase):
    """#2705: decomposed text and optional marks do not cut a name apart."""

    cooccur = staticmethod(AbugidaNameWordTests.cooccur)

    def test_vocalised_arabic_and_hebrew_names_are_one_word(self):
        # Harakat and niqqud are optional, as in the identity key.
        for name, plain in (("مُحَمَّد", "محمد"), ("دَاوُد", "داود"),
                            ("דָּוִד", "דוד"), ("שָׂרָה", "שרה")):
            with self.subTest(name=name):
                self.assertEqual([plain], find_nicknames._name_tokens(name))
                self.assertEqual([plain], find_nicknames._name_tokens(plain))

    def test_a_spacing_mark_outside_an_abugida_goes_too(self):
        # The Middle Korean tone dot U+302E is a spacing mark (Mc), and the
        # identity key drops it like harakat.
        self.assertEqual(["철수"], find_nicknames._name_tokens("철\u302e수"))
        self.assertEqual(["철수 영희."], self.cooccur(("철\u302e수", "영희"), "철수 영희."))

    def test_vocalised_and_plain_spellings_match_each_other(self):
        for speakers, line in ((("مُحَمَّد", "سارة"), "محمد و سارة."),
                               (("محمد", "سارة"), "مُحَمَّد و سارة."),
                               (("דָּוִד", "רות"), "דוד, רות."),
                               (("דוד", "רות"), "דָּוִד, רוּת.")):
            with self.subTest(line=line):
                self.assertEqual([line], self.cooccur(speakers, line))

    def test_a_vocalised_name_matches_only_whole_words(self):
        # Main cut مُحَمَّد into one-letter words, so any word that starts with
        # its first letter counted: مَدْرَسَة (school), and the other name مَحْمُود.
        for speakers, line in ((("مُحَمَّد", "سارة"), "مَدْرَسَة و سارة."),
                               (("مُحَمَّد", "سارة"), "مَحْمُود و سارة."),
                               (("דָּוִד", "רות"), "דּוֹדָה, רוּת.")):
            with self.subTest(line=line):
                self.assertEqual([], self.cooccur(speakers, line))

    def test_decomposed_text_matches_composed_names(self):
        nfd = lambda text: unicodedata.normalize("NFD", text)
        self.assertEqual(["josé"], find_nicknames._name_tokens(nfd("José")))
        self.assertEqual(["josé"], find_nicknames._name_tokens("José"))
        for speakers, line in ((("José", "María"), nfd("José y María.")),
                               ((nfd("José"), nfd("María")), "José y María.")):
            with self.subTest(line=line):
                self.assertEqual([line], self.cooccur(speakers, line))
        self.assertEqual([], self.cooccur(("José", "María"), nfd("Josefa y Mariana.")))
        # A decomposed name now behaves as its composed form: `Zoë` never
        # matched a plain `Zoe`, and its decomposed spelling no longer does.
        self.assertEqual([], self.cooccur(("José", "Zoë"), "José and Zoe met."))
        self.assertEqual([], self.cooccur((nfd("José"), nfd("Zoë")), "José and Zoe met."))

    def test_a_letter_casefold_decomposes_keeps_its_accent(self):
        # `ΐ` casefolds to `ι` plus two marks. NFC after the fold composes it
        # again, so it keeps its accent as `Zoë` does and is not `Λαις` (#2717).
        self.assertEqual(["λαΐσ"], find_nicknames._name_tokens("Λαΐς"))
        self.assertEqual(["Λαΐς και Νίκος."], self.cooccur(("Λαΐς", "Νίκος"), "Λαΐς και Νίκος."))
        self.assertEqual([], self.cooccur(("Λαΐς", "Νίκος"), "Λαις και Νίκος."))

    def test_a_marks_own_script_decides_whether_it_stays(self):
        # A Latin acute inside a Devanagari name is optional, as in the identity
        # key. The Devanagari letter before it does not keep it in the word (#2717).
        self.assertEqual(["राम"], find_nicknames._name_tokens("रा\u0301म"))
        self.assertEqual(["राम और सीता।"], self.cooccur(("रा\u0301म", "सीता"), "राम और सीता।"))

    def test_dotted_capital_i_is_a_plain_i_in_a_name(self):
        self.assertEqual(["ipek"], find_nicknames._name_tokens("İPEK"))
        self.assertEqual(["ibrahim"], find_nicknames._name_tokens("İbrahim"))
        self.assertEqual(["İpek ve Can geldi."], self.cooccur(("IPEK", "Can"), "İpek ve Can geldi."))
        self.assertEqual(["Ipek ve Can geldi."], self.cooccur(("İPEK", "Can"), "Ipek ve Can geldi."))
        self.assertEqual([], self.cooccur(("İPEK", "Can"), "Pek ve Can geldi."))
        self.assertEqual([], self.cooccur(("İlker", "Can"), "Ilkay ve Can geldi."))

    def test_an_atomic_chillu_matches_its_older_spelling(self):
        atomic, older, other = ("\u0d30\u0d3e\u0d1c\u0d7b", "\u0d30\u0d3e\u0d1c\u0d28\u0d4d\u200d",
                                "\u0d38\u0d40\u0d24")
        self.assertEqual(find_nicknames._name_tokens(atomic), find_nicknames._name_tokens(older))
        for speaker, written in ((atomic, older), (older, atomic)):
            with self.subTest(speaker=repr(speaker)):
                line = f"{written} {other}."
                self.assertEqual([line], self.cooccur((speaker, other), line))
        # A different chillu at the end is a different word.
        self.assertEqual([], self.cooccur((atomic, other), "\u0d30\u0d3e\u0d1c\u0d7c " + other + "."))


if __name__ == "__main__":
    unittest.main()
