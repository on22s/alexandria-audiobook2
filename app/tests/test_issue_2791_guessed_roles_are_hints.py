"""#2791: Auto hint shapes guide routing. Rule decisions and lone pauses bind a current reply (#3214)."""
import io
import json
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pass_quality as pq
import three_pass_generate as tp
from generate_script import LLMGenParams
import ruijerd_script_recovery_admission
from tests.pass_quality_family import PASS_QUALITY_FAMILY
from tests.refactor_patch_helpers import patch_family
from tests.script_router_family import SCRIPT_ROUTER_FAMILY


POLICY = tp.get_auto_quote_policy(tp.AUTO_QUOTE_CUT_PLAN)
# The issue's example. The parse frees "Hell" (#2759); "Grimfang" is a guess.
ISSUE = 'He beat the infamous “Hell” mode, then the boss “Grimfang”. “Not again,” Mara said.'
ISSUE_TERMS = 'He beat the infamous “Hell” mode, then the boss “Grimfang”.'
ISSUE_CORRECT = [{"type": "NARRATOR", "text": ISSUE_TERMS},
                 {"type": "SPOKEN", "text": "Not again,"}, {"type": "NARRATOR", "text": "Mara said."}]
# A rule decides "Extreme", so each chunk below reaches the gate as Auto spans.
LEAD = 'Players could pick the “Extreme” mode. '
TAIL = '\n\n“Quiet,” Mara said.'
TAIL_CORRECT = [{"type": "SPOKEN", "text": "Quiet,"}, {"type": "NARRATOR", "text": "Mara said."}]


def analyze(text, policy=POLICY):
    return pq.analyze_outer_quote_regions(text, auto_quote_roles=policy, earlier_reading=False)


def validate(text, entries, policy=POLICY):
    return pq.validate_segment_quality(text, entries, quote_analysis=analyze(text, policy), auto_quote_roles=policy)


def guessed(text, analysis):
    return {text[start + 1:end]: role for start, end, role in analysis.get("auto_quote_defaults", ())}


class GuessedRoleHintTests(unittest.TestCase):
    def test_issue_reply_that_narrates_both_terms_passes(self):
        analysis = analyze(ISSUE)
        # The guess is still recorded, and still routes the chunk.
        self.assertEqual({"Hell": None, "Grimfang": "SPOKEN"}, guessed(ISSUE, analysis))
        self.assertIn((ISSUE.index("“Grimfang”"), ISSUE.index("”. “"), "SPOKEN"), analysis["auto_quote_spans"])
        report = validate(ISSUE, ISSUE_CORRECT)
        self.assertTrue(report["passed"], report["findings"])
        # The model, not the guess, decides: splitting the term out still passes.
        start = ISSUE.index("“Grimfang”")
        split = [{"type": "NARRATOR", "text": ISSUE[:start].rstrip()}, {"type": "SPOKEN", "text": "Grimfang"},
                 {"type": "NARRATOR", "text": "."}, *ISSUE_CORRECT[1:]]
        self.assertTrue(validate(ISSUE, split)["passed"])

    def test_step1_accepts_the_issue_reply_on_the_first_attempt(self):
        calls = []

        def create(**kwargs):
            calls.append(kwargs)
            return SimpleNamespace(choices=[SimpleNamespace(
                message=SimpleNamespace(content=json.dumps(ISSUE_CORRECT, ensure_ascii=False)),
                finish_reason="stop")], usage=None)

        client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
        params = LLMGenParams(segmentation="auto", quoted_must_be_spoken=True, unquoted_must_be_narrator=True)
        params.auto_quote_roles = POLICY
        with redirect_stdout(io.StringIO()):
            entries = tp.segment_chunk(client, "stub", ISSUE, params, quote_analysis=analyze(ISSUE))
        self.assertEqual(ISSUE_CORRECT, entries)
        self.assertEqual(1, len(calls))

    def test_progress_saved_with_a_narrated_term_resumes(self):
        # A reply the gate accepted must also certify the saved prefix on resume.
        self.assertTrue(pq.is_completed_prefix_matching(ISSUE_CORRECT, [ISSUE], 1, auto_quote_roles=POLICY))

    def test_a_rule_decided_role_still_binds_beside_a_hint(self):
        # Narrating the tagged speech is still rejected, and the evidence names
        # its row, not the narrated term's row.
        rows = [{"type": "NARRATOR", "text": ISSUE_TERMS}, {"type": "NARRATOR", "text": "“Not again,” Mara said."}]
        report = validate(ISSUE, rows)
        self.assertEqual([("quote_region_misclassified", 2)],
                         [(f["code"], f["entry_number"]) for f in report["findings"]])

    def test_a_single_quoted_guess_is_a_hint_too(self):
        # A single quote's guess is NARRATOR. In a hint shape the model may
        # type it either way; an older policy still binds it.
        text = LEAD + "He beat the boss ‘Grimfang’ at last." + TAIL
        self.assertEqual("NARRATOR", guessed(text, analyze(text))["Grimfang"])
        start = text.index("‘")
        rows = [{"type": "NARRATOR", "text": text[:start].rstrip()}, {"type": "SPOKEN", "text": "Grimfang"},
                {"type": "NARRATOR", "text": "at last."}] + TAIL_CORRECT
        self.assertTrue(validate(text, rows)["passed"])
        self.assertFalse(validate(text, rows, pq.REPORT_SUBJECT_AUTO_QUOTE_ROLES)["passed"])

    def test_older_policies_keep_binding_the_guess(self):
        # A run admitted under an older plan resumes with the roles it was issued.
        text = LEAD + "He beat the boss “Grimfang” at last." + TAIL
        rows = [{"type": "NARRATOR", "text": text.split("\n\n")[0]}] + TAIL_CORRECT
        self.assertTrue(validate(text, rows)["passed"])
        for policy in (pq.REPORT_SUBJECT_AUTO_QUOTE_ROLES, pq.UTTERANCE_AUTO_QUOTE_ROLES):
            with self.subTest(policy):
                self.assertEqual("SPOKEN", guessed(text, analyze(text, policy))["Grimfang"])
                self.assertFalse(validate(text, rows, policy)["passed"])
                self.assertFalse(pq.is_completed_prefix_matching(rows, [text], 1, auto_quote_roles=policy))

    def test_older_policies_leave_auto_quote_spans_empty_for_hint_only_chunks(self):
        # #3107: when only a hint makes the current policy keep auto_quote_spans,
        # older policies must leave auto_quote_spans empty instead of populating it.
        chunks = (
            'He beat the boss “Grimfang” at last.',
            'The words “Life is real” were written for him.',
            '彼は「出口」を見た。',
        )
        older_policies = (
            pq.REPORT_SUBJECT_AUTO_QUOTE_ROLES,
            pq.UTTERANCE_AUTO_QUOTE_ROLES,
            pq.GROUNDED_AUTO_QUOTE_ROLES,
            pq.LEGACY_AUTO_QUOTE_ROLES,
        )
        for text in chunks:
            self.assertTrue(analyze(text, POLICY).get("auto_quote_spans"), text)
            for policy in older_policies:
                with self.subTest(text=text, policy=policy):
                    self.assertEqual([], analyze(text, policy).get("auto_quote_spans", []))

    def test_pass1_repair_uses_reply_spans_to_preserve_nested_marks_beside_a_hint(self):
        # #3107: repair() must check matches_auto_quote_roles against
        # get_auto_quote_reply_spans rather than raw auto_quote_spans so a
        # narrated hint returns early and preserves inner paired marks in SPOKEN.
        def make_client(rows):
            def create(**_kwargs):
                return SimpleNamespace(choices=[SimpleNamespace(
                    message=SimpleNamespace(content=json.dumps(rows, ensure_ascii=False)),
                    finish_reason="stop")], usage=None)

            return SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))

        for inner in ('「青い空」', '«Run.»'):
            text = f'He beat the boss “Grimfang”. “{inner}” Mara said.'
            draft = [
                {"type": "NARRATOR", "text": 'He beat the boss “Grimfang”.'},
                {"type": "SPOKEN", "text": inner},
                {"type": "NARRATOR", "text": 'Mara said.'},
            ]
            analysis = analyze(text)
            raw_spans = analysis["auto_quote_spans"]
            reply_spans = pq.get_auto_quote_reply_spans(text, analysis, POLICY)
            with self.subTest(inner=inner):
                self.assertEqual(["SPOKEN", "SPOKEN"], [role for _, _, role in raw_spans])
                self.assertEqual([None, "SPOKEN"], [role for _, _, role in reply_spans])
                self.assertFalse(pq.matches_auto_quote_roles(text, draft, raw_spans))
                self.assertTrue(pq.matches_auto_quote_roles(text, draft, reply_spans))

                client = make_client(draft)
                params = LLMGenParams(segmentation="auto", quoted_must_be_spoken=True, unquoted_must_be_narrator=True)
                params.auto_quote_roles = POLICY
                with redirect_stdout(io.StringIO()):
                    saved = tp.segment_chunk(client, "stub", text, params, max_retries=0, quote_analysis=analysis)
                self.assertEqual(draft, saved)


class RecoveryPolicyTests(unittest.TestCase):
    """A pasted recovery reply is checked with the policy the run was admitted under (#2791 F4)."""

    TEXT = LEAD + "He beat the boss “Grimfang” at last." + TAIL
    ROWS = [{"type": "NARRATOR", "text": TEXT.split("\n\n")[0]}] + TAIL_CORRECT

    def _paste(self, plan):
        from tests.test_recovery_validation_matrix import _Harness, _config, _factory
        from routers import script

        harness = _Harness({}, config=_config(), source_text=self.TEXT)
        self.addCleanup(harness.close)
        canonical = script.three_pass_run_spec.canonical_spec
        with patch_family(SCRIPT_ROUTER_FAMILY, "get_script_sizing_settings",
                          return_value=dict(script.get_script_sizing_settings(harness.config),
                                            relocate_source_cuts=plan)), \
                patch.object(script.three_pass_run_spec, "canonical_spec",
                             side_effect=lambda **kw: canonical(**dict(kw, relocate_source_cuts=plan))):
            command, _, _, receipt = harness.admit()
        self.assertEqual(tp.get_auto_quote_policy(plan), ruijerd_script_recovery_admission.get_spec_auto_quote_policy(receipt["spec"]))
        with redirect_stdout(io.StringIO()):
            harness.worker(command, _factory({}, fail=("segment", "attribute", "instruct")), policy="fail")
        checkpoint = json.loads(Path(tp.three_pass_checkpoint_path(str(harness.script_path))).read_text())
        self.assertEqual(("segment", 1), (checkpoint["failed"]["pass"], checkpoint["failed"]["chunk"]))
        return harness.api("post", "/api/generate_script/inject", {"chunk": 1, "entries": self.ROWS})

    def test_the_current_plan_accepts_a_narrated_hint(self):
        response = self._paste(tp.AUTO_QUOTE_CUT_PLAN)
        self.assertEqual(200, response.status_code, response.text)

    def test_an_older_plan_keeps_binding_the_guess(self):
        for plan in (tp.REPORT_SUBJECT_QUOTE_CUT_PLAN, tp.UTTERANCE_QUOTE_CUT_PLAN):
            with self.subTest(plan):
                response = self._paste(plan)
                self.assertEqual(422, response.status_code, response.text)
                self.assertEqual(["quote_region_misclassified"],
                                 [f["code"] for f in response.json()["detail"]["findings"]])


    def test_a_legacy_first_chunk_is_checked_by_its_marks(self):
        # #2893: a checkpoint saved before admitted records has no Auto
        # analysis of the chunk, so a paste is checked by the quote marks
        # alone, as before #2791, and not by an Auto reading of the chunk alone.
        from tests import test_issue_2713_recovery_quote_depth as depth
        source = "The “weatherproof” crate leaked. “Keep it dry,” Tavi said."
        self.assertTrue(analyze(source).get("auto_quote_spans"))
        rows = [{"type": "NARRATOR", "text": "The “weatherproof” crate leaked."},
                {"type": "SPOKEN", "text": "Keep it dry,"}, {"type": "NARRATOR", "text": "Tavi said."}]
        response, unchanged, _ = depth.LegacyCheckpointDepthTests()._post(
            depth._legacy_writer(source, chunk=1), "/api/generate_script/inject", {"chunk": 1, "entries": rows})
        self.assertEqual(422, response.status_code, response.text)
        self.assertEqual(["mixed_quote_region"], [f["code"] for f in response.json()["detail"]["findings"]])
        self.assertTrue(unchanged)


class LoneEllipsisTests(unittest.TestCase):
    """A lone “…” reply is the character's pause, a speech turn. Its guess
    binds: a lone quote opens its paragraph, and an ellipsis is a clause mark."""

    QUESTION = [{"type": "NARRATOR", "text": "Players could pick the “Extreme” mode."},
                {"type": "SPOKEN", "text": "Where were you?"}, {"type": "NARRATOR", "text": "Mara asked."}]

    def test_an_ellipsis_guess_binds_as_speech(self):
        paragraphs = ("“…”", "“...”", "“. . .”", "“……”", "“ … ”", "She waited. “…”", "She only managed “…” then.")
        for paragraph in paragraphs:
            with self.subTest(paragraph):
                text = f"Players could pick the “Extreme” mode.\n\n“Where were you?” Mara asked.\n\n{paragraph}"
                body = paragraph.split("“")[1].split("”")[0]
                self.assertEqual("SPOKEN", guessed(text, analyze(text)).get(body))
                narrated = validate(text, self.QUESTION + [{"type": "NARRATOR", "text": paragraph}])
                self.assertEqual(["quote_region_misclassified"], [f["code"] for f in narrated["findings"]])
                before, after = paragraph.split("“" + body + "”")
                rows = [{"type": "NARRATOR", "text": before.strip()}, {"type": "SPOKEN", "text": body.strip()},
                        {"type": "NARRATOR", "text": after.strip()}]
                spoken = validate(text, self.QUESTION + [row for row in rows if row["text"]])
                self.assertTrue(spoken["passed"], spoken["findings"])


class HintShapeTests(unittest.TestCase):
    """Hint shapes and their near misses still route differently."""

    CASES = {
        "a capital letter": ("She wrote “A” twice.", "A", True),
        "a capital letter with a sign": ("She wrote “B+” twice.", "B+", True),
        "a capital letter with a sign opening its paragraph": ("\n\n“B+” was all she got.", "B+", True),
        "a capital letter alone in its paragraph": ("\n\n“A”\n\nShe frowned.", "A", False),
        "a capital letter at a paragraph start, then a dash": ("\n\n“I”—he coughed.", "I", False),
        "a name inside a sentence": ("They marched toward “Iron Wastes” at dawn.", "Iron Wastes", True),
        "a four-word name": ("They marched toward “Old North Iron Road” at dawn.", "Old North Iron Road", True),
        "a five-word name": ("They marched toward “Old North Iron Toll Road” at dawn.", "Old North Iron Toll Road",
                             True),
        "a name after a speech verb": ("Then he went “Mister Grey” and laughed.", "Mister Grey", False),
        # #2928: a comma or a full stop in the quote no longer binds.
        "a name with a comma": ("They marched toward “Iron Wastes,” at dawn.", "Iron Wastes,", True),
        "a name with a clause mark": ("They marched toward “Iron Wastes!” at dawn.", "Iron Wastes!", False),
        "a name with a lowercase word": ("They marched toward “Iron wastes” at dawn.", "Iron wastes", True),
        "a bare word inside a sentence": ("He beat the boss “Grimfang” at last.", "Grimfang", True),
        "a bare word opening its paragraph": ("\n\n“Grimfang” was gone.", "Grimfang", False),
        "a bare word after a sentence end": ("He looked up. “Grimfang” was gone.", "Grimfang", False),
        "a word with a clause mark": ("He kept saying “Hullo!” to everyone.", "Hullo!", False),
        "a hyphenated word": ("He kept saying “hullo-hullo” to everyone.", "hullo-hullo", False),
        "two lowercase words": ("He kept saying “come in” to everyone.", "come in", False),
        # Boundaries of each shape. Routing keeps each near miss.
        "a capital letter with two signs opening its paragraph": ("\n\n“B++” was all she got.", "B++", True),
        "a capital letter with three signs opening its paragraph": ("\n\n“B+++” was all she got.", "B+++", False),
        "a lowercase letter opening its paragraph": ("\n\n“b” was all she got.", "b", False),
        "a capital letter, a space, then a dash": ("\n\n“I” —he coughed.", "I", False),
        "a capital letter, then an en dash": ("\n\n“I” – he coughed.", "I", False),
        "a capital letter, then a hyphen": ("\n\n“I”-he coughed.", "I", False),
        "a hyphenated name": ("They marched toward “Iron-Gate Wastes” at dawn.", "Iron-Gate Wastes", True),
        "a name with two spaces": ("They marched toward “Iron  Wastes” at dawn.", "Iron  Wastes", True),
        "a name with a number after a hyphen": ("They took “Old Route-7” north at dawn.", "Old Route-7", True),
        "a name ending in a hyphen": ("They marched toward “Iron Wastes-” at dawn.", "Iron Wastes-", True),
        "a name after saying": ("He kept saying “Mister Grey” to everyone.", "Mister Grey", False),
        "a capitalised hyphenated word": ("He signed it “AS-IS” and left.", "AS-IS", True),
        "a word in asterisks": ("He kept saying “*Help*” to everyone.", "*Help*", False),
        "a word in tildes": ("He kept saying “~Help~” to everyone.", "~Help~", False),
        "a word with a full-width semicolon": ("He kept saying “Hullo；” to everyone.", "Hullo；", False),
        # The quote before "Run" is itself a hint, so only "Run" can bind.
        "a word after a closing quote": ("He typed “Grimfang” “Run” over and over.", "Run", False),
        "a word after a closing corner bracket": ("He typed 「Grimfang」 “Run” over and over.", "Run", False),
        "a word after an ellipsis": ("He waited… “Run” was all.", "Run", False),
        "a word after a CJK full stop": ("He looked up。“Grimfang” was gone.", "Grimfang", False),
        "a word after a full-width exclamation mark": ("He looked up！“Grimfang” was gone.", "Grimfang", False),
        # #3076: a change of script no longer binds an uncertain mention.
        "a Chinese line after a colon": ("他看着她说：“我们走吧。”她点了点头。", "我们走吧。", False),
        "a Chinese exclamation after a comma": ("他看着她，“快跑！”然后转身离开。", "快跑！", False),
        "a Chinese line after a full stop": ("她笑了。“走吧”他说。", "走吧", False),
        "a Chinese line with no mark": ("他看着她“走吧”然后转身离开。", "走吧", True),
        "a Japanese line without a particle": ("彼は「行こう。」そう決めた。", "行こう。", True),
        "a Japanese exclamation without a particle": ("彼は「行こう！」そう決めた。", "行こう！", False),
        "a Japanese sign with no mark": ("彼は「出口」を見た。", "出口", True),
        "a Latin word in a Chinese sentence": ("他说“OK”然后走了。", "OK", True),
        "a Latin word before Chinese text": ("Then he heard “OK” 然后走了。", "OK", True),
        "a Latin word closing a Chinese paragraph": ("他说：“OK”", "OK", True),
        "a capital letter in a Chinese sentence": ("他在纸上写了“A”两次。", "A", True),
        "a Latin name in a Chinese sentence": ("他们走向“Iron Wastes”然后停下。", "Iron Wastes", True),
        "a Cyrillic word": ("He heard “Привет” from the door.", "Привет", True),
        "an accented Latin word": ("He heard “Olá” from the door.", "Olá", True),
        "a Latin word with a Vietnamese letter": ("He heard “Ngọc” from the door.", "Ngọc", True),
        "a Greek word": ("He heard “Γεια” from the door.", "Γεια", True),
        # Neither typography nor the surrounding letters decide the role.
        "an IPA letter elsewhere": ("He wrote [ɐ] and beat the boss “Grimfang” at last.", "Grimfang", True),
        "a Latin Extended-B letter elsewhere": ("He beat the boss “Grimfang” in Brașov.", "Grimfang", True),
        "a ligature elsewhere": ("He ﬁnally beat the boss “Grimfang” at last.", "Grimfang", True),
        "an okina elsewhere": ("In Hawaiʻi he beat the boss “Grimfang” at last.", "Grimfang", True),
        "a modifier apostrophe elsewhere": ("He didnʼt beat the boss “Grimfang” yet.", "Grimfang", True),
        "a full-width Latin word": ("He beat the boss “Ｇｒｉｍｆａｎｇ” at last.", "Ｇｒｉｍｆａｎｇ", True),
        "a Chinese paragraph after the quote's paragraph": (
            "They marched toward “Iron Wastes” at dawn.\n\n他点了点头。", "Iron Wastes", True),
        # #2893: the hint verbs build on _AUTO_SPEECH_VERB.
        "a name after retorted": ("She had retorted “Mister Grey” at him.", "Mister Grey", False),
        "a name after stammered": ("She had stammered “Mister Grey” at him.", "Mister Grey", False),
        # #2893: a corner bracket inside the body is a word mark.
        "a word in corner brackets": ("He kept saying “「Run」” to everyone.", "「Run」", False),
    }

    def test_japanese_particle_decides_the_role_instead_of_guessing(self):
        text = LEAD + "彼は「行こう。」と言った。" + TAIL
        analysis = analyze(text)
        self.assertNotIn("行こう。", guessed(text, analysis))
        self.assertIn((text.index("「"), text.index("」"), "SPOKEN"), analysis["auto_quote_spans"])
        narrated = [{"type": "NARRATOR", "text": text.split("\n\n")[0]}, *TAIL_CORRECT]
        self.assertFalse(validate(text, narrated)["passed"])

    def test_hint_shapes_and_their_near_misses(self):
        for label, (middle, body, hint) in self.CASES.items():
            with self.subTest(label):
                text = LEAD + middle + TAIL
                analysis = analyze(text)
                self.assertEqual("SPOKEN", guessed(text, analysis).get(body))
                paragraphs = text.split("\n\n")
                rows = [{"type": "NARRATOR", "text": p} for p in paragraphs[:-1]] + TAIL_CORRECT
                report = validate(text, rows)
                self.assertTrue(report["passed"], report["findings"])
                start = next(a for a, b, _ in analysis["auto_quote_defaults"] if text[a + 1:b] == body)
                self.assertIn((start, start + len(body) + 1, None if hint else "SPOKEN"),
                              pq.get_auto_quote_reply_spans(text, analysis, POLICY))

    def test_the_issue_2793_shapes_are_hints_whatever_the_parse_says(self):
        # #2793 lists one-word quotes the #2759 parse frees although they are
        # speech. Each one is also a bare word mid-sentence, which #2791 made a
        # hint, so a rule that binds them after the parse could not change the
        # reply the gate accepts. This now includes longer unpunctuated phrases (#3076).
        cases = {"He said a quick “Thanks” sir.": True, "He heard a faint “Help” mum.": True,
                 "He muttered a quiet “Thanks” verdict.": True, "He shouted an angry “No” verdict.": True,
                 "She called a cheerful “Hello” upstairs.": True, "They shouted the same “Help” hour after hour.": True,
                 "He shouted an angry “No way” verdict.": True}
        for middle, hint in cases.items():
            text = LEAD + middle + TAIL
            rows = [{"type": "NARRATOR", "text": text.split("\n\n")[0]}] + TAIL_CORRECT
            with self.subTest(middle):
                self.assertTrue(validate(text, rows)["passed"])
                with patch_family(PASS_QUALITY_FAMILY, "_is_auto_quoted_noun_modifier", return_value=False):
                    self.assertEqual(hint, validate(text, rows)["passed"])

    def assert_hints(self, cases):
        """Check which guesses route as hints and that the reply may narrate each guess."""
        for middle, hint in cases.items():
            text = LEAD + middle + TAIL
            start = len(LEAD) + middle.index("“", 1 if middle.startswith("“") else 0)
            body = text[start + 1:text.index("”", start)]
            with self.subTest(middle):
                self.assertEqual("SPOKEN", guessed(text, analyze(text)).get(body))
                if middle.startswith("“"):
                    line, rest = middle[1:].split("”", 1)
                    rows = [{"type": "NARRATOR", "text": LEAD.rstrip()}, {"type": "SPOKEN", "text": line},
                            {"type": "NARRATOR", "text": rest.strip()}] + TAIL_CORRECT
                else:
                    rows = [{"type": "NARRATOR", "text": text.split("\n\n")[0]}] + TAIL_CORRECT
                report = validate(text, rows)
                self.assertTrue(report["passed"], report["findings"])
                self.assertIn((start, start + 1 + len(body), None if hint else "SPOKEN"),
                              pq.get_auto_quote_reply_spans(text, analyze(text), POLICY))

    def test_a_plain_lowercase_phrase_inside_a_sentence_is_a_hint(self):
        # Keep the clause and reporting lead controls. Case, apostrophes and
        # hyphenation alone no longer turn a phrase into speech (#3076).
        self.assert_hints({
            "She expected him to “live like a pig” all winter.": True,
            "He called it “a fine mess” and left.": True,
            "She expected him to “live like 2 pigs” all winter.": True,
            # Two words is enough, and a hard line wrap inside the quote is a space.
            "He called it “a mess” and left.": True,
            "She expected him to “live like\na pig” all winter.": True,
            # Punctuation inside the quote. A comma or a full stop is no evidence (#2928).
            "She expected him to “live like a pig,” all winter.": True,
            "She expected him to “live like a pig;” all winter.": False,
            "She expected him to “live like a pig:” all winter.": False,
            "She expected him to “live like a pig!” all winter.": False,
            "She expected him to “live like a pig?” all winter.": False,
            "She expected him to “live like a pig…” all winter.": False,
            "She expected him to “live like a pig.” all winter.": True,
            "She expected him to “live like a pig-dog” all winter.": True,
            "She expected him to “live like a dog's pup” all winter.": True,
            "She expected him to “live like a pig (or worse)” all winter.": True,
            # The text before the quote. A comma is no evidence either (#2928).
            "She expected him, “live like a pig” all winter.": True,
            "She expected him; “live like a pig” all winter.": False,
            "She expected him: “live like a pig” all winter.": False,
            "She expected him— “live like a pig” all winter.": False,
            "She expected him – “live like a pig” all winter.": False,
            "She expected him -- “live like a pig” all winter.": False,
            "She expected him，“live like a pig” all winter.": True,
            "She expected him；“live like a pig” all winter.": False,
            "She expected him：“live like a pig” all winter.": False,
            "She expected him (“live like a pig”) all winter.": False,
            "She expected him [“live like a pig”] all winter.": False,
            "She expected him (twice) “live like a pig” all winter.": False,
            # A speech verb still matters. An initial capital does not.
            "She expected him to “Live like a pig” all winter.": True,
            "He kept saying “come in” to everyone.": False,
        })

    def test_a_line_that_goes_on_after_its_tag_still_routes_as_speech(self):
        # The guard's reason: `said the Duchess; "and the moral…"` continues a
        # line after its tag, and PDNC marks that shape as speech. The same body
        # in narration is a hint.
        self.assert_hints({
            "“You are tired,” said the clerk; “and the moral of that is plain enough”": False,
            "“You are tired,” said the clerk, “and the moral of that is plain enough”": False,
            "“You are tired,” said the clerk: “and the moral of that is plain enough”": False,
            "The clerk wrote under the heading “and the moral of that is plain enough” in pencil.": True,
        })

    def test_written_lead_anchor_does_not_turn_a_later_quote_into_a_hint(self):
        # #3107: _AUTO_WRITTEN_LEAD's \s*$ anchor limits written-lead hints to
        # the quote immediately after the lead, not a later punctuated quote in
        # the same paragraph.
        for text in (
            'It was called “Dawn.” Then came “Run!”',
            'The words “Dawn.” Then came “Run!”',
            'I saw the title, it was “Dawn.” Then came “Run!”',
        ):
            with self.subTest(text=text):
                analysis = analyze(text)
                reply_spans = pq.get_auto_quote_reply_spans(text, analysis, POLICY)
                self.assertEqual([None, "SPOKEN"], [role for _, _, role in reply_spans])
                self.assertIn((text.index("“Run!"), text.rindex("”"), "SPOKEN"), analysis["auto_quote_defaults"])
                self.assertTrue(pq._is_auto_quote_hint(text, text.index("“Dawn."), text.index("”")))
                self.assertFalse(pq._is_auto_quote_hint(text, text.index("“Run!"), text.rindex("”")))

        # With no earlier quote at all, an earlier "called" in the same
        # paragraph must not turn a later punctuated utterance into a hint.
        later_only = 'He called the meeting to order. “Run!”'
        analysis = analyze(later_only)
        self.assertEqual([], analysis.get("auto_quote_spans", []))
        self.assertEqual(
            "auto_quote_roles_skipped_no_auto_quote_spans",
            tp.quote_regions_decision("auto", later_only, analysis, with_reason=True)[2],
        )


if __name__ == "__main__":
    unittest.main()
