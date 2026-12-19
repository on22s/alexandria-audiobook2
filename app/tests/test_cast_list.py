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
from three_pass_generate import get_prepared_source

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
        out = os.path.join(self.dir, "lists", "cast.json")
        with patch("config_settings.load_app_config", return_value={}), \
                patch("lmstudio_settings.get_active_llm_config", return_value={"model_name": "m"}), \
                patch("llm_provider.make_run_client", return_value=client):
            code = cast_list.main([self.source, "--out", out, *extra])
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

    def test_source_over_the_limit_is_refused_before_any_request(self):
        client = _Client()
        with patch.object(cast_list, "MAX_SOURCE_CHARS", 100):
            code, out = self.run_main(client)
        self.assertEqual(1, code)
        self.assertEqual([], client.prompts)
        self.assertFalse(os.path.exists(out))

    def test_unparseable_reply_writes_nothing(self):
        with patch("generate_script.get_response_log_path", return_value=os.path.join(self.dir, "responses.log")):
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
        with patch("generate_script.get_response_log_path",
                   return_value=os.path.join(self.dir, "responses.log")), \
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
        """#3350: printing a non-ASCII dropped-alias notice on strict ASCII stdout must not fail."""
        with open(self.source, "w", encoding="utf-8") as handle:
            handle.write("「こんにちは」と太郎は言った。")
        reply = [{"name": "太郎", "aliases": ["NARRATOR"]}]
        raw_out = io.BytesIO()
        ascii_stdout = io.TextIOWrapper(raw_out, encoding="ascii", errors="strict")
        with patch("generate_script.get_response_log_path",
                   return_value=os.path.join(self.dir, "responses.log")), \
                contextlib.redirect_stdout(ascii_stdout):
            code, out = self.run_main(_Client(content=json.dumps(reply, ensure_ascii=False)))
            ascii_stdout.flush()
        self.assertEqual(0, code)
        self.assertTrue(os.path.exists(out))
        saved = json.loads(open(out, "rb").read().decode("utf-8"))
        self.assertEqual([{"name": "太郎", "aliases": []}], saved["cast"])
        printed = raw_out.getvalue().decode("ascii")
        self.assertIn("Dropped alias NARRATOR from", printed)
        self.assertIn("Cast list: 1 characters -> cast.json", printed)

        # Also cover _print_safe with cp1252 (preserves é while escaping 太郎) and encoding=None fallback.
        cp_buf = io.BytesIO()
        cp_stdout = io.TextIOWrapper(cp_buf, encoding="cp1252", errors="strict")
        with contextlib.redirect_stdout(cp_stdout):
            cast_list._print_safe("José and 太郎")
            cp_stdout.flush()
        cp_text = cp_buf.getvalue().decode("cp1252")
        self.assertIn("José", cp_text)
        self.assertIn("\\u592a\\u90ce", cp_text)

        class _NoEncodingAsciiStream:
            encoding = None

            def __init__(self):
                self.chunks = []

            def write(self, data):
                data.encode("ascii")
                self.chunks.append(data)
                return len(data)

        no_enc = _NoEncodingAsciiStream()
        with contextlib.redirect_stdout(no_enc):
            cast_list._print_safe("太郎")
        self.assertEqual("\\u592a\\u90ce\n", "".join(no_enc.chunks))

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
