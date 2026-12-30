"""cast_list.py: the whole-book cast request the Script tab runs (#653).

The measured reason it exists is in the module docstring; these pin the parts
the app relies on: a list is found by the source's bytes, a list generation
would refuse is never written, and the model is sent the text generation sees.
"""
import contextlib
import io
import json
import os
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import cast_list
import paul_cast_parsing
from three_pass_generate import get_prepared_source
import badigadi_artifacts
import badigadi_llm
import generate_script
from tests.refactor_patch_helpers import patch_family

# Mojibake the shared source repair fixes ("Itâ€™s" -> "It’s"), so the prepared
# text differs from the file and a CLI that sent the raw file would be caught.
SOURCE = ('"Itâ€™s late," said the detective. ' * 40
          + "Maurice Oakley, known as Mr. Oakley, went out. " * 30)
CAST = [{"name": "THE DETECTIVE", "aliases": []},
        {"name": "MAURICE OAKLEY", "aliases": ["MR. OAKLEY"]}]


class _Client:
    def __init__(self, content=json.dumps(CAST), finish_reason="stop"):
        self.prompts = []
        self.content, self.finish_reason = content, finish_reason
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))

    def create(self, **kwargs):
        self.prompts.append(kwargs["messages"][0]["content"])
        return SimpleNamespace(
            choices=[SimpleNamespace(finish_reason=self.finish_reason,
                                     message=SimpleNamespace(content=self.content))],
            usage=SimpleNamespace(prompt_tokens=10, completion_tokens=5))


class CastListTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.dir = self._tmp.name
        self.source = os.path.join(self.dir, "book.txt")
        with open(self.source, "w", encoding="utf-8") as handle:
            handle.write(SOURCE)

    def tearDown(self):
        self._tmp.cleanup()

    def run_main(self, client, *extra):
        """Send the whole book in one request, unless ``extra`` says otherwise."""
        out = os.path.join(self.dir, "lists", "cast.json")
        with patch("config_settings.load_app_config", return_value={}), \
                patch("lmstudio_settings.get_active_llm_config", return_value={"model_name": "m"}), \
                patch("llm_provider.make_run_client", return_value=client):
            code = cast_list.main([self.source, "--out", out, "--no-incremental", *extra])
        return code, out

    def test_path_is_keyed_by_bytes_not_name(self):
        renamed = os.path.join(self.dir, "renamed.txt")
        with open(renamed, "w", encoding="utf-8") as handle:
            handle.write(SOURCE)
        self.assertEqual(cast_list.get_cast_list_path(self.source, self.dir),
                         cast_list.get_cast_list_path(renamed, self.dir))
        with open(renamed, "a", encoding="utf-8") as handle:
            handle.write(".")
        self.assertNotEqual(cast_list.get_cast_list_path(self.source, self.dir),
                            cast_list.get_cast_list_path(renamed, self.dir))

    def test_a_list_generation_would_refuse_is_not_written(self):
        path = os.path.join(self.dir, "lists", "cast.json")
        for bad in ([], [{"aliases": ["X"]}], [{"name": "X", "aliases": "Y"}]):
            with self.assertRaises(ValueError):
                cast_list.save_cast_list(path, bad)
            self.assertFalse(os.path.exists(path))

    def test_documented_bare_output_saves_valid_cast_and_rejects_invalid_replacement(self):
        previous = os.getcwd()
        os.chdir(self.dir)
        try:
            for path in ('cast.json', './relative.json', 'nested/cast.json'):
                with self.subTest(path=path):
                    cast_list.save_cast_list(path, CAST, {'model': 'fixture'})
                    with open(path, encoding='utf-8') as stream:
                        self.assertEqual({'cast': CAST, 'provenance': {'model': 'fixture'}}, json.load(stream))
                    with open(path, 'rb') as stream:
                        before = stream.read()
                    with self.assertRaises(ValueError):
                        cast_list.save_cast_list(path, [])
                    with open(path, 'rb') as stream:
                        self.assertEqual(before, stream.read())
        finally:
            os.chdir(previous)

    def test_model_is_sent_the_text_generation_sees(self):
        client = _Client()
        code, out = self.run_main(client)
        self.assertEqual(0, code)
        prepared, _ = get_prepared_source(self.source, True)
        self.assertNotEqual(SOURCE, prepared)          # the fixture really differs
        self.assertEqual([cast_list.PROMPT + prepared], client.prompts)
        with open(out, encoding="utf-8") as handle:
            written = json.load(handle)
        self.assertEqual(CAST, written["cast"])
        self.assertEqual("m", written["provenance"]["model"])
        with open(out, 'rb') as stream:
            previous = stream.read()
        for failure, message in ((TimeoutError('fixture'), 'cast list is busy'),
                                 (PermissionError('fixture'), 'could not save the cast list')):
            with self.subTest(save_error=type(failure).__name__):
                output = io.StringIO()
                with patch.object(cast_list, 'save_cast_list', side_effect=failure), \
                        contextlib.redirect_stdout(output):
                    code, _ = self.run_main(_Client())
                self.assertEqual(1, code)
                self.assertIn(message, output.getvalue())
                self.assertNotIn('fixture', output.getvalue())
                if isinstance(failure, PermissionError):
                    self.assertIn('PermissionError', output.getvalue())
                with open(out, 'rb') as stream:
                    self.assertEqual(previous, stream.read())

    def test_a_build_records_the_version_of_the_builder(self):
        """#3778: a later version can tell that this one built the cast. A new build with the later version ends that."""
        for extra in ((), ("--incremental",)):
            with self.subTest(extra=extra):
                self.assertEqual(0, self.run_main(_Client(), *extra)[0])
                provenance = self.read_provenance()
                self.assertEqual(cast_list.CAST_BUILDER_VERSION, provenance["builder_version"])
                self.assertFalse(cast_list.is_cast_from_older_builder(provenance))
                self.assertTrue(cast_list.is_cast_from_older_builder({**provenance, "builder_version": 0}))      # Real versions start at 1.
                with patch.object(cast_list, "CAST_BUILDER_VERSION", cast_list.CAST_BUILDER_VERSION + 1):
                    self.assertTrue(cast_list.is_cast_from_older_builder(provenance))
                    self.assertEqual(0, self.run_main(_Client(), *extra)[0])
                    self.assertFalse(cast_list.is_cast_from_older_builder(self.read_provenance()))

    def read_provenance(self):
        with open(os.path.join(self.dir, "lists", "cast.json"), encoding="utf-8") as handle:
            return json.load(handle)["provenance"]

    def test_source_over_the_limit_is_refused_before_any_request(self):
        client = _Client()
        with patch.object(cast_list, "MAX_SOURCE_CHARS", 100):
            code, out = self.run_main(client)
        self.assertEqual(1, code)
        self.assertEqual([], client.prompts)
        self.assertFalse(os.path.exists(out))

    def test_unparseable_reply_writes_nothing(self):
        with patch_family((badigadi_artifacts, badigadi_llm, generate_script), 'get_response_log_path', return_value=os.path.join(self.dir, "responses.log")):
            code, out = self.run_main(_Client(content="Here are the characters: Holmes."))
        self.assertEqual(1, code)
        self.assertFalse(os.path.exists(out))


    def test_a_model_list_with_refused_aliases_is_saved_without_them(self):
        """#1913: one protected alias used to throw the whole list away."""
        with open(self.source, "a", encoding="utf-8") as handle:
            handle.write(" Then I said, while the pupils and the class watched a clerk.")
        reply = [{"name": "MAURICE OAKLEY", "aliases": ["MR. OAKLEY", "NARRATOR", "I"]},
                 {"name": "THE PUPILS", "aliases": ["THE CROWD", "THE CLASS"]},
                 {"name": "THE DETECTIVE", "aliases": ["MAURICE OAKLEY", "THE INSPECTOR"]},
                 {"name": "A CLERK", "aliases": ["THE INSPECTOR", "UNKNOWN"]}]
        cleaned, legacy_dropped = cast_list.get_cast_without_refused_aliases(reply)
        self.assertEqual(
            [{"name": "MAURICE OAKLEY", "aliases": ["MR. OAKLEY", "I"]},
             {"name": "THE PUPILS", "aliases": ["THE CLASS"]},
             {"name": "THE DETECTIVE", "aliases": []},
             {"name": "A CLERK", "aliases": []}], cleaned)
        self.assertEqual(
            [("NARRATOR", "MAURICE OAKLEY", "narration, UNKNOWN and groups stay separate speakers"),
             ("THE CROWD", "THE PUPILS", "narration, UNKNOWN and groups stay separate speakers"),
             ("MAURICE OAKLEY", "THE DETECTIVE", "it is another character's name"),
             ("THE INSPECTOR", "THE DETECTIVE", "more than one character claims it"),
             ("THE INSPECTOR", "A CLERK", "more than one character claims it"),
             ("UNKNOWN", "A CLERK", "narration, UNKNOWN and groups stay separate speakers")],
            legacy_dropped)
        with patch_family((badigadi_artifacts, badigadi_llm, generate_script), 'get_response_log_path', return_value=os.path.join(self.dir, "responses.log")), \
                contextlib.redirect_stdout(io.StringIO()) as printed:
            code, out = self.run_main(_Client(content=json.dumps(reply)))
        self.assertEqual(0, code, printed.getvalue())
        with open(out, encoding="utf-8") as handle:
            saved = json.load(handle)
        self.assertEqual(
            [{"name": "MAURICE OAKLEY", "aliases": ["MR. OAKLEY", "I"]},
             {"name": "THE PUPILS", "aliases": ["THE CLASS"]},
             {"name": "THE DETECTIVE", "aliases": []},
             {"name": "A CLERK", "aliases": []}], saved["cast"])
        self.assertCountEqual(
            [("NARRATOR", "MAURICE OAKLEY", "narration, UNKNOWN and groups stay separate speakers"),
             ("THE CROWD", "THE PUPILS", "narration, UNKNOWN and groups stay separate speakers"),
             ("MAURICE OAKLEY", "THE DETECTIVE", "it is another character's name"),
             ("THE INSPECTOR", "THE DETECTIVE", "more than one character claims it"),
             ("THE INSPECTOR", "A CLERK", "more than one character claims it"),
             ("UNKNOWN", "A CLERK", "narration, UNKNOWN and groups stay separate speakers")],
            [(row["alias"], row["name"], row["reason"])
             for row in saved["provenance"]["dropped_aliases"]])
        self.assertIn("Dropped alias NARRATOR from MAURICE OAKLEY", printed.getvalue())

    def test_a_hand_saved_list_with_a_protected_alias_is_still_refused(self):
        path = os.path.join(self.dir, "lists", "cast.json")
        with self.assertRaisesRegex(ValueError, "protected cast alias: NARRATOR"):
            cast_list.save_cast_list(path, [{"name": "X", "aliases": ["NARRATOR"]}])
        self.assertFalse(os.path.exists(path))

    def test_a_clean_model_list_is_saved_unchanged(self):
        cleaned, dropped = cast_list.get_cast_without_refused_aliases(CAST)
        self.assertEqual((CAST, []), (cleaned, dropped))

    def test_standalone_main_ascii_stdout_saves_and_exits_zero_on_non_ascii_notice(self):
        """#3350: printing non-ASCII notices or errors on strict ASCII stdout must not fail."""
        with open(self.source, "w", encoding="utf-8") as handle:
            handle.write("「こんにちは」と太郎は言った。")
        reply = [{"name": "太郎", "aliases": ["NARRATOR"]}]
        non_ascii_out = os.path.join(self.dir, "太郎_cast.json")
        raw_out = io.BytesIO()
        ascii_stdout = io.TextIOWrapper(raw_out, encoding="ascii", errors="strict")
        with patch("config_settings.load_app_config", return_value={}), \
                patch("lmstudio_settings.get_active_llm_config", return_value={"model_name": "m"}), \
                patch("llm_provider.make_run_client",
                      return_value=_Client(content=json.dumps(reply, ensure_ascii=False))), \
                patch_family((badigadi_artifacts, badigadi_llm, generate_script), 'get_response_log_path', return_value=os.path.join(self.dir, "responses.log")), \
                contextlib.redirect_stdout(ascii_stdout):
            code = cast_list.main([self.source, "--out", non_ascii_out, "--no-incremental"])
            ascii_stdout.flush()
        self.assertEqual(0, code)
        self.assertTrue(os.path.exists(non_ascii_out))
        with open(non_ascii_out, "rb") as handle:
            saved = json.loads(handle.read().decode("utf-8"))
        self.assertEqual([{"name": "太郎", "aliases": []}], saved["cast"])
        printed = raw_out.getvalue().decode("ascii")
        self.assertIn("Dropped alias NARRATOR from", printed)
        self.assertIn("Cast list: 1 characters -> \\u592a\\u90ce_cast.json", printed)

        # Partial cast save with non-ASCII --out basename on strict ASCII stdout (kills S02).
        partial_src = os.path.join(self.dir, "partial_book.txt")
        partial_out = os.path.join(self.dir, "花子_cast.json")
        w1 = "「こんにちは」と太郎は言った。\n\n"
        w2 = "「さようなら」と花子は言った。\n"
        with open(partial_src, "w", encoding="utf-8") as handle:
            handle.write(w1 + w2)

        class _PartialClient:
            def __init__(self):
                self._replies = [
                    json.dumps([{"name": "太郎", "aliases": []}], ensure_ascii=False),
                    "not json", "not json", "not json",
                ]
                self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

            def _create(self, **kwargs):
                content = self._replies.pop(0)
                return SimpleNamespace(
                    choices=[SimpleNamespace(message=SimpleNamespace(content=content), finish_reason="stop")],
                    usage=SimpleNamespace(prompt_tokens=10, completion_tokens=5),
                )

        partial_buf = io.BytesIO()
        partial_stdout = io.TextIOWrapper(partial_buf, encoding="ascii", errors="strict")
        with patch("config_settings.load_app_config", return_value={}), \
                patch("lmstudio_settings.get_active_llm_config", return_value={"model_name": "m"}), \
                patch("llm_provider.make_run_client", return_value=_PartialClient()), \
                patch_family((badigadi_artifacts, badigadi_llm, generate_script), 'get_response_log_path', return_value=os.path.join(self.dir, "responses.log")), \
                contextlib.redirect_stdout(partial_stdout):
            p_code = cast_list.main([partial_src, "--out", partial_out, "--incremental",
                                     "--source-chars", str(len(w1))])
            partial_stdout.flush()
        self.assertEqual(1, p_code)
        self.assertTrue(os.path.exists(partial_out + ".partial.json"))
        self.assertIn("Partial cast saved to \\u82b1\\u5b50_cast.json.partial.json",
                      partial_buf.getvalue().decode("ascii"))

        # cp1252 non-ASCII source filename notice via get_prepared_source(..., report=_print_safe).
        cp_src = os.path.join(self.dir, "café_book.txt")
        cp_out = os.path.join(self.dir, "cafe_cast.json")
        with open(cp_src, "wb") as handle:
            handle.write("José said hello to Marie in the café.\n".encode("cp1252"))
        cp_notice_buf = io.BytesIO()
        cp_notice_stdout = io.TextIOWrapper(cp_notice_buf, encoding="ascii", errors="strict")
        with patch("config_settings.load_app_config", return_value={}), \
                patch("lmstudio_settings.get_active_llm_config", return_value={"model_name": "m"}), \
                patch("llm_provider.make_run_client",
                      return_value=_Client(content=json.dumps([{"name": "JOSÉ", "aliases": []}],
                                                              ensure_ascii=False))), \
                patch_family((badigadi_artifacts, badigadi_llm, generate_script), 'get_response_log_path', return_value=os.path.join(self.dir, "responses.log")), \
                contextlib.redirect_stdout(cp_notice_stdout):
            cp_code = cast_list.main([cp_src, "--out", cp_out, "--no-incremental"])
            cp_notice_stdout.flush()
        self.assertEqual(0, cp_code)
        self.assertTrue(os.path.exists(cp_out))
        self.assertIn("Read caf\\xe9_book.txt as cp1252", cp_notice_buf.getvalue().decode("ascii"))

        # Non-ASCII error and report paths on strict ASCII stdout must exit 1 without UnicodeEncodeError.
        error_cases = [
            ("source_prep_value_error",
             patch("three_pass_generate.get_prepared_source", side_effect=ValueError("壊れた入力")),
             {}, _Client(), ["--no-incremental"]),
            ("missing_non_ascii_cast_preset",
             contextlib.nullcontext(),
             {"prompts": {"cast_preset": "日本語プリセット"}}, _Client(), ["--no-incremental"]),
            ("provider_error_non_ascii",
             patch("llm_provider.classify_llm_error",
                   return_value={"category": "connection", "status_code": None, "error": "接続失敗"}),
             {}, SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(
                 create=lambda **kw: (_ for _ in ()).throw(ConnectionError("接続失敗"))))),
             ["--no-incremental"]),
            ("runtime_error_non_ascii",
             patch("cast_list.request_cast_list", side_effect=RuntimeError("実行時エラー")),
             {}, _Client(), ["--no-incremental"]),
            ("build_refused_value_error_non_ascii",
             patch("cast_list.request_cast_list", side_effect=ValueError("拒否理由")),
             {}, _Client(), ["--no-incremental"]),
            ("publication_value_error_non_ascii",
             patch("cast_list.save_cast_list", side_effect=ValueError("保存拒否")),
             {}, _Client(content=json.dumps([{"name": "太郎", "aliases": []}], ensure_ascii=False)),
             ["--no-incremental"]),
        ]
        for err_tag, err_patch, err_cfg, err_client, err_args in error_cases:
            with self.subTest(error_case=err_tag):
                err_buf = io.BytesIO()
                err_stdout = io.TextIOWrapper(err_buf, encoding="ascii", errors="strict")
                with patch("config_settings.load_app_config", return_value=err_cfg), \
                        patch("lmstudio_settings.get_active_llm_config", return_value={"model_name": "m"}), \
                        patch("llm_provider.make_run_client", return_value=err_client), \
                        patch_family((badigadi_artifacts, badigadi_llm, generate_script), 'get_response_log_path', return_value=os.path.join(self.dir, "responses.log")), \
                        err_patch, contextlib.redirect_stdout(err_stdout):
                    err_code = cast_list.main([self.source, "--out", os.path.join(self.dir, "err.json"), *err_args])
                    err_stdout.flush()
                self.assertEqual(1, err_code, err_tag)
                self.assertIn("Error:", err_buf.getvalue().decode("ascii"), err_tag)

        class _NoEncodingAsciiStream:
            encoding = None

            def __init__(self):
                self.chunks = []
                self.flush_calls = 0

            def write(self, data):
                data.encode("ascii")
                self.chunks.append(data)
                return len(data)

            def flush(self):
                self.flush_calls += 1

        # Incremental progress report callback with non-ASCII message on strict ASCII stdout (line 1246).
        inc_stream = _NoEncodingAsciiStream()
        report_flush_delta = []

        def _fake_inc_cast(client, model, text, source_chars, max_tokens, *, report, **kwargs):
            before = inc_stream.flush_calls
            report("進捗: 太郎")
            report_flush_delta.append(inc_stream.flush_calls - before)
            return [{"name": "太郎", "aliases": []}], [], []

        with patch("config_settings.load_app_config", return_value={}), \
                patch("lmstudio_settings.get_active_llm_config", return_value={"model_name": "m"}), \
                patch("llm_provider.make_run_client", return_value=_Client()), \
                patch("cast_list.request_incremental_cast", side_effect=_fake_inc_cast), \
                contextlib.redirect_stdout(inc_stream):
            inc_code = cast_list.main([self.source, "--out", os.path.join(self.dir, "inc.json"), "--incremental"])
        self.assertEqual(0, inc_code)
        self.assertIn("\\u592a\\u90ce", "".join(inc_stream.chunks))
        self.assertEqual([1], report_flush_delta)

        # Also cover _print_safe with cp1252 (preserves é while escaping 太郎), encoding=None, and flush default.
        cp_buf = io.BytesIO()
        cp_stdout = io.TextIOWrapper(cp_buf, encoding="cp1252", errors="strict")
        with contextlib.redirect_stdout(cp_stdout):
            paul_cast_parsing._print_safe("José and 太郎")
            cp_stdout.flush()
        cp_text = cp_buf.getvalue().decode("cp1252")
        self.assertIn("José", cp_text)
        self.assertIn("\\u592a\\u90ce", cp_text)

        no_enc = _NoEncodingAsciiStream()
        with contextlib.redirect_stdout(no_enc):
            paul_cast_parsing._print_safe("太郎", flush=True)
            paul_cast_parsing._print_safe("ok", flush=True)
            paul_cast_parsing._print_safe("noflush")
        self.assertEqual("\\u592a\\u90ce\nok\nnoflush\n", "".join(no_enc.chunks))
        self.assertEqual(2, no_enc.flush_calls)

    def test_batch_config_sha256_accepts_match_and_refuses_mismatch(self):
        """#3407: --batch-config-sha256 saves on match and refuses without LLM call on mismatch."""
        from three_pass_generate import get_batch_config_digest
        expected_digest = get_batch_config_digest({})
        match_client = _Client()
        with contextlib.redirect_stdout(io.StringIO()):
            code, out = self.run_main(match_client, "--batch-config-sha256", expected_digest)
        self.assertEqual(0, code)
        self.assertEqual(1, len(match_client.prompts))
        self.assertTrue(os.path.exists(out))

        os.remove(out)
        mismatch_client = _Client()
        stdout = io.StringIO()
        with patch("config_settings.load_app_config", return_value={}), \
                patch("lmstudio_settings.get_active_llm_config", return_value={"model_name": "m"}), \
                patch("llm_provider.make_run_client", return_value=mismatch_client) as mock_make, \
                contextlib.redirect_stdout(stdout):
            bad_code = cast_list.main([
                self.source, "--out", out, "--batch-config-sha256", "0" * 64,
            ])
        self.assertEqual(1, bad_code)
        self.assertIn("Batch generation settings changed after sizing", stdout.getvalue())
        self.assertEqual(0, len(mismatch_client.prompts))
        mock_make.assert_not_called()
        self.assertFalse(os.path.exists(out))


if __name__ == "__main__":
    unittest.main()
