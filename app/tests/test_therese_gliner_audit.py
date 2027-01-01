"""Synthetic Pass 2 candidates. Never load weights, even when GLiNER is installed."""
import contextlib
from dataclasses import FrozenInstanceError
import io
import json
from pathlib import Path
import re
import subprocess
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch
import weakref

from hypothesis import example, given, settings, strategies as st
from tests import hypothesis_profile, test_cast_list


def rows(*names):
    return [{"name": name, "aliases": []} for name in names]


class Model:
    def __init__(self, **scores):
        self.scores = scores
        self.windows = []
        self.closed = False

    def inference(self, texts, labels, *, batch_size, multi_label, threshold):
        self.windows.extend(texts)
        self.options = (set(labels), batch_size, multi_label, threshold)
        return [[{"start": m.start(), "end": m.end(), "text": m.group(), "label": label, "score": score}
                 for name, scores in self.scores.items()
                 for m in re.finditer(re.escape(name), text, re.I)
                 for label, score in scores.items()] for text in texts]

    def close(self):
        self.closed = True


class CastBuildTests(unittest.TestCase):
    def build(self, mode, *args):
        fixture = test_cast_list.CastListTest()
        fixture.setUp()
        self.addCleanup(fixture.tearDown)
        Path(fixture.source).write_text('The guide saw Mara walking to Vale. She learned Ember. "Wait," said Sol.',
                                        encoding="utf-8")
        client = test_cast_list._Client(json.dumps(rows("MARA", "VALE", "EMBER", "SOL")))
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            code, path = fixture.run_main(client, mode, *args)
        self.assertEqual(code, 0, output.getvalue())
        return json.loads(Path(path).read_bytes()), output.getvalue()

    def test_default_never_imports_auditor(self):
        with patch.dict(sys.modules, therese_gliner_audit=None, gliner=None):
            for mode in ("--incremental", "--no-incremental"):
                saved, log = self.build(mode)
                self.assertEqual(saved["cast"], rows("MARA", "VALE", "EMBER", "SOL"))
                self.assertNotIn("gliner", (json.dumps(saved) + log).lower())

    def test_complete_build_filters_only_confirmed_nonpeople(self):
        for mode in ("--incremental", "--no-incremental"):
            model = Model(Mara={"person": .9}, Vale={"place": .9}, Ember={"skill": .95}, Sol={"title": .99})
            load = Mock(return_value=model)
            with patch.dict(sys.modules, gliner=SimpleNamespace(GLiNER=SimpleNamespace(from_pretrained=load))):
                saved, log = self.build(mode, "--gliner-audit")
            load.assert_called_once_with("urchade/gliner_small-v2.1")
            self.assertEqual(saved["cast"], rows("MARA", "SOL"))
            self.assertEqual(saved["provenance"]["gliner_audit"]["excluded"], ["VALE", "EMBER"])
            self.assertIn("GLiNER", log)
            self.assertTrue(model.closed)

    def test_missing_package_keeps_the_cast_and_reports_why(self):
        with patch.dict(sys.modules, gliner=None):
            saved, log = self.build("--incremental", "--gliner-audit")
        self.assertEqual(saved["cast"], rows("MARA", "VALE", "EMBER", "SOL"))
        self.assertIn("not installed", log)

    def test_partial_build_and_oversized_input_preserve_cast(self):
        fixture = test_cast_list.CastListTest()
        fixture.setUp()
        self.addCleanup(fixture.tearDown)
        first = "Mara walked to Vale.\n\n"
        Path(fixture.source).write_text(first + "Sol walked to Ember.\n", encoding="utf-8")
        replies = [json.dumps(rows("MARA")), "bad", "bad", "bad"]
        partial_client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(
            create=lambda **kw: SimpleNamespace(
                choices=[SimpleNamespace(finish_reason="stop", message=SimpleNamespace(content=replies.pop(0)))],
                usage=SimpleNamespace(prompt_tokens=10, completion_tokens=5)))))
        output = io.StringIO()
        with patch.dict(sys.modules, therese_gliner_audit=None, gliner=None), contextlib.redirect_stdout(output):
            code, path = fixture.run_main(partial_client, "--incremental", "--source-chars", str(len(first)),
                                          "--gliner-audit")
        self.assertEqual(code, 1)
        self.assertTrue(Path(path + ".partial.json").is_file())
        self.assertNotIn("gliner", output.getvalue().lower())

        names = [f"Char{i}" for i in range(129)]
        Path(fixture.source).write_text(" ".join(f"Then {name} appeared." for name in names), encoding="utf-8")
        big_output = io.StringIO()
        with contextlib.redirect_stdout(big_output):
            code, path = fixture.run_main(test_cast_list._Client(json.dumps(rows(*(n.upper() for n in names)))),
                                          "--incremental", "--gliner-audit")
        self.assertEqual(code, 0, big_output.getvalue())
        saved = json.loads(Path(path).read_bytes())
        self.assertEqual(len(saved["cast"]), 129)
        self.assertEqual(saved["provenance"]["gliner_audit"]["status"], "skipped (invalid or oversized input)")
        self.assertEqual(saved["provenance"]["gliner_audit"]["excluded"], [])
        self.assertIn("skipped", big_output.getvalue().lower())

        Path(fixture.source).write_text("The guide saw Vale and Mara.", encoding="utf-8")
        class Éxception(Exception):
            pass
        raw = io.BytesIO()
        ascii_out = io.TextIOWrapper(raw, encoding="ascii", errors="strict")
        with patch.dict(sys.modules, gliner=SimpleNamespace(GLiNER=SimpleNamespace(
                from_pretrained=Mock(side_effect=Éxception("boom"))))), contextlib.redirect_stdout(ascii_out):
            code, path = fixture.run_main(test_cast_list._Client(json.dumps(rows("MARA", "VALE"))), "--gliner-audit")
            ascii_out.flush()
        self.assertEqual(code, 0)
        self.assertEqual(json.loads(Path(path).read_bytes())["cast"], rows("MARA", "VALE"))
        self.assertIn("GLiNER audit: model unavailable", raw.getvalue().decode("ascii"))


class AuditTests(unittest.TestCase):
    def setUp(self):
        import therese_gliner_audit
        self.audit = therese_gliner_audit.audit_candidates

    def test_cold_import_does_not_attempt_ml_imports(self):
        code = """
import sys
def guard(event, args):
    if event == 'import' and args[0].split('.')[0] in {'gliner', 'torch', 'transformers'}:
        raise AssertionError(args[0])
sys.addaudithook(guard)
import therese_gliner_audit
"""
        subprocess.run([sys.executable, "-B", "-c", code], cwd=Path(__file__).resolve().parents[1], check=True)

    def test_scores_are_immutable_and_belong_only_to_the_exact_mention(self):
        model = Model(Lark={"person": .86, "spell": .99}, Vale={"place": .7}, Glow={"skill": .69},
                      Mage={"title": .95}, Rune={"spell": .9}, Guild={"organization": .92}, Wand={"item": .87})
        load = Mock(return_value=model)
        result = self.audit("Lark in Vale cast Glow. Mage Rune Guild Wand.", rows(
            "Lark", "Vale", "Glow", "Mage", "Rune", "Guild", "Wand", "Ark", "Run", "Cast"),
            loader=load, model_id="fixture")
        load.assert_called_once_with("fixture")
        self.assertEqual(model.options, ({"person", "skill", "place", "spell", "title", "organization", "item"},
                                         8, True, .3))
        self.assertEqual(result.excluded, ("Vale", "Mage", "Rune", "Guild", "Wand"))
        lark = result.verdicts[0]
        self.assertEqual((lark.name, lark.person_score, lark.label, lark.nonperson_score), ("Lark", .86, "spell", .99))
        with self.assertRaises(FrozenInstanceError):
            lark.name = "Changed"
        with self.assertRaises(FrozenInstanceError):
            result.verdicts = ()

    def test_spoken_rows_aliases_and_late_speech_cues_win(self):
        cast = rows("Rene", "Ash", "Cloud", "Oak", "Lake")
        cast[1]["aliases"] = ["Red"]
        text = 'Rene Ash Cloud Oak Lake. Cloud grew. Cloud said, "Wait." "Yes," replied Oak.'
        spoken = [{"type": "SPOKEN", "speaker": s, "text": "Yes."} for s in ("RENÉ", "RED")]
        model = Model(**{r["name"]: {"place": .95} for r in cast})
        result = self.audit(text, cast, spoken_rows=spoken, loader=lambda _: model)
        self.assertEqual(result.excluded, ("Lake",))
        self.assertEqual(cast[1]["aliases"], ["Red"])

    def test_wrapped_silent_accented_apostrophe_and_titled_speech_tags_win(self):
        text = (
            'They passed the detective, Mara, Rene, O\'Connor, Vale, and Ember.\n'
            '"Wait," said the\ndetective. "Stop," said Ma\u00adra. "Go," said Ren\u00e9.\n'
            '"Now," said O\u2019Connor. "Stay," said Mr. Vale.'
        )
        cast = rows("THE DETECTIVE", "MARA", "RENE", "O'CONNOR", "VALE", "EMBER")
        model = Model(**{
            "the detective": {"title": .92},
            "Mara": {"place": .92},
            "Rene": {"place": .92},
            "O'Connor": {"place": .92},
            "Vale": {"place": .92},
            "Ember": {"spell": .95},
        })
        result = self.audit(text, cast, loader=lambda _: model)
        self.assertEqual(result.excluded, ("EMBER",))

    def test_person_veto_boundary_at_thirty_percent(self):
        model = Model(Keep={"place": .95, "person": .3}, Drop={"place": .95, "person": .29})
        result = self.audit("Keep and Drop stood nearby.", rows("Keep", "Drop"), loader=lambda _: model)
        self.assertEqual(result.excluded, ("Drop",))

    def test_wrapped_mentions_keep_the_model_window_bounded(self):
        load = Mock()
        text = "North Vale and North" + " " * 100_000 + "Vale"
        result = self.audit(text, rows("North Vale"), loader=load)
        load.assert_not_called()
        self.assertEqual(result.excluded, ())

    def test_no_work_and_invalid_requests_do_not_load(self):
        load = Mock()
        self.assertEqual(self.audit("Sandy", rows("Sand"), loader=load).verdicts[0].name, "Sand")
        self.assertEqual(self.audit("Sand " * 257, rows("Sand"), loader=load).excluded, ())
        too_many = rows(*(str(i) for i in range(129)))
        for text, cast in [(None, []), ("a" * 1_200_001, []), ("A", too_many), ("A", rows("A", "A")),
                           ("A", rows(" ")), ("A", rows("a" * 97)), ("A", [{}]),
                           ("A", [{"name": "A", "aliases": "B"}]), ("A", "A")]:
            with self.assertRaises(ValueError):
                self.audit(text, cast, loader=load)
        for args in ({"spoken_rows": [None]}, {"spoken_rows": [{"type": "SPOKEN"}]}, {"model_id": " "}):
            with self.assertRaises(ValueError):
                self.audit("A", rows("A"), loader=load, **args)
        load.assert_not_called()

    def test_backend_failures_discard_all_decisions_and_release(self):
        load = Mock(side_effect=OSError("private detail"))
        result = self.audit("Mara", rows("Mara"), loader=load)
        self.assertIn("unavailable", result.status)
        self.assertNotIn("private", repr(result))
        entity = {"label": "skill", "start": 0, "end": 4, "score": .9}
        invalid = [{"score": score} for score in (False, 1.1, float("nan"), "0.9")]
        invalid.extend([{"start": False}, {"end": 5}, {"label": "other"}, {"text": "Rene"}])
        batches = [[], [[{}]], [[entity] * 513]]
        batches.extend([[entity | change]] for change in invalid)
        for bad in batches:
            model = Model()
            model.inference = Mock(return_value=bad)
            result = self.audit("Mara", rows("Mara"), loader=Mock(return_value=model))
            self.assertEqual(result.excluded, ())
            self.assertIn("unavailable", result.status)
            self.assertTrue(model.closed)

    def test_late_failure_discards_earlier_exclusions(self):
        names = [f"Place{i}" for i in range(9)]
        model = Model(**{name: {"place": .9} for name in names})
        infer = model.inference
        calls = []

        def fail_second(texts, *args, **kwargs):
            calls.append(len(texts))
            if len(calls) > 1:
                raise RuntimeError("private")
            return infer(texts, *args, **kwargs)

        model.inference = fail_second
        result = self.audit(" ".join(names), rows(*names), loader=lambda _: model)
        self.assertEqual(calls, [8, 1])
        self.assertEqual(result.excluded, ())
        self.assertIn("unavailable", result.status)
        self.assertTrue(model.closed)

    def test_second_mention_can_veto_first_and_unrelated_spans_cannot_vote(self):
        model = Model()
        model.inference = Mock(return_value=[
            [{"start": 0, "end": 4, "label": "place", "score": .98}],
            [{"start": 5, "end": 9, "label": "person", "score": .45}],
            [{"start": 0, "end": 4, "label": "place", "score": .98}]])
        result = self.audit("Vale Vale Rose", rows("Vale", "Rose"), loader=lambda _: model)
        self.assertEqual(result.excluded, ())
        self.assertEqual(result.verdicts[0].person_score, .45)
        self.assertEqual(result.verdicts[1].nonperson_score, 0)

    def test_no_persistent_model_reference(self):
        refs = []

        def load(_):
            model = Model(Mara={"person": .9})
            refs.append(weakref.ref(model))
            return model

        for _ in range(2):
            self.assertEqual(self.audit("Mara", rows("Mara"), loader=load).status, "ok")
            self.assertIsNone(refs[-1]())
        self.assertEqual(len(refs), 2)

    @given(st.integers(0, 500), st.integers(0, 500), st.integers(1, 12))
    @example(300, 400, 5)
    def test_bounded_windows(self, before, after, count):
        model = Model(**{"A+B": {"item": .9}})
        text = ("x" * before + " A+B " + "y" * after + ".") * count
        result = self.audit(text, rows("A+B"), loader=lambda _: model)
        self.assertEqual(result.excluded, ("A+B",))
        self.assertEqual(len(model.windows), min(count, 2))
        self.assertTrue(all("A+B" in w and w in text and len(w) <= 195 for w in model.windows))

    def test_uses_shared_profile(self):
        self.assertEqual(set(hypothesis_profile.given_test_settings(sys.modules[__name__]).values()), {settings.default})
