"""#2759: a guessed Auto quote role on a term does not bind; roles with evidence still do."""
import io
import json
import unittest
from contextlib import redirect_stdout
from types import SimpleNamespace
from unittest.mock import patch

import pass_quality as pq
import quote_role_parser
import three_pass_generate as tp
from generate_script import LLMGenParams
from validation_reporting import format_validation_findings


POLICY = tp.get_auto_quote_policy(tp.AUTO_QUOTE_CUT_PLAN)
# The issue's repro: the rules decide "Extreme" and the tagged speech. Nothing
# decides "Hell", and it is a label inside the sentence.
REPRO = ('The game offered three modes. Players could pick the “Extreme” mode after one clear, '
         'and the infamous “Hell” mode after a second clear.\n\n“Not again,” Mara said.')
REPRO_CORRECT = [{"type": "NARRATOR", "text": REPRO.split("\n\n")[0]},
                 {"type": "SPOKEN", "text": "Not again,"}, {"type": "NARRATOR", "text": "Mara said."}]
LEAD = 'Players could pick the “Extreme” mode. '
TAIL = '\n\n“Quiet,” Mara said.'
TAIL_CORRECT = [{"type": "SPOKEN", "text": "Quiet,"}, {"type": "NARRATOR", "text": "Mara said."}]


def analyze(text, policy=POLICY):
    return pq.analyze_outer_quote_regions(text, auto_quote_roles=policy)


def get_role(text, analysis, body):
    return next(role for start, end, role in analysis["auto_quote_spans"] if text[start + 1:end] == body)


def validate(text, entries, analysis=None):
    return pq.validate_segment_quality(text, entries, quote_analysis=analysis or analyze(text),
                                       auto_quote_roles=POLICY)


def narrate(text):
    """The reply the gate exists to stop: every line narrated, quote marks kept."""
    return [{"type": "NARRATOR", "text": paragraph} for paragraph in text.split("\n\n")]


def narrate_guess(text):
    """Every line narrated except the tagged speech in TAIL, which is typed
    right. Only the quote under test can make the gate refuse this reply."""
    return narrate(text)[:-1] + TAIL_CORRECT


class GuessedTermRoleTests(unittest.TestCase):
    def test_issue_repro_passes_and_the_guess_is_recorded(self):
        analysis = analyze(REPRO)
        self.assertEqual("NARRATOR", get_role(REPRO, analysis, "Extreme"))
        self.assertIsNone(get_role(REPRO, analysis, "Hell"))
        self.assertEqual("SPOKEN", get_role(REPRO, analysis, "Not again,"))
        start = REPRO.index("“Hell”")
        self.assertEqual(((start, start + 5, None),), analysis["auto_quote_defaults"])
        report = validate(REPRO, REPRO_CORRECT, analysis)
        self.assertTrue(report["passed"], report["findings"])
        # The model, not the guess, decides the label. Splitting it out still passes.
        split = [{"type": "NARRATOR", "text": REPRO[:start].rstrip()}, {"type": "SPOKEN", "text": "Hell"},
                 {"type": "NARRATOR", "text": REPRO[start + 7:].split("\n\n")[0]}, *REPRO_CORRECT[1:]]
        self.assertTrue(validate(REPRO, split, analysis)["passed"])
        self.assertEqual("auto_quote_role_undecided",
                         tp.quote_regions_decision("auto", REPRO, analysis, auto_quote_roles=POLICY,
                                                   with_reason=True)[2])

    def test_narrating_the_tagged_speech_still_fails(self):
        report = validate(REPRO, narrate(REPRO))
        self.assertFalse(report["passed"])
        self.assertEqual(["quote_region_misclassified"], [f["code"] for f in report["findings"]])

    def test_terms_that_modify_a_noun_are_left_to_the_model(self):
        cases = {
            "a phrase term": ("Then came the usual “Not again” chant from the back row.", "Not again"),
            "the issue's term at a sentence end": ("He beat the infamous “Hell” mode at last.", "Hell"),
            "a greeting as a modifier": ("He kept the old “Hello” routine.", "Hello"),
            "an article other than the": ("He shouted an angry “No” verdict.", "No"),
            "a plural noun": ("They heard the faint “Help” songs at night.", "Help"),
        }
        for label, (middle, body) in cases.items():
            with self.subTest(label):
                text = LEAD + middle + TAIL
                analysis = analyze(text)
                self.assertIsNone(get_role(text, analysis, body))
                start = text.index("“" + body)
                self.assertIn((start, start + len(body) + 1, None), analysis["auto_quote_defaults"])
                self.assertTrue(validate(text, narrate(text)[:1] + TAIL_CORRECT, analysis)["passed"])

    def test_without_a_parse_the_guess_binds(self):
        # The shape filters never free a quote alone. No parser, or a parse
        # that fails, keeps the guess bound. A bare word like "Hell" is only a
        # hint to the gate (#2791), so a phrase term shows the binding.
        def broken(text):
            raise RuntimeError("parse failed")
        phrase = LEAD + "Then came the usual “Not again” chant from the back row." + TAIL
        for label, parser in (("no parser", None), ("a failing parse", broken)):
            with self.subTest(label), patch.object(quote_role_parser, "_ensure_parser", return_value=parser):
                self.assertEqual("SPOKEN", get_role(REPRO, analyze(REPRO), "Hell"))
                analysis = analyze(phrase)
                self.assertEqual("SPOKEN", get_role(phrase, analysis, "Not again"))
                self.assertFalse(validate(phrase, narrate(phrase)[:1] + TAIL_CORRECT, analysis)["passed"])

    def test_clause_shaped_guesses_still_bind(self):
        cases = {
            "ends a clause": ("Then came the usual “Not again!” chant from the back row.", "Not again!"),
            "breaks off with a dash": ("Then came the captain’s “we hold the line until—” speech.",
                                       "we hold the line until—"),
            "ends a clause inside emphasis": ("The bear made the usual “_Help!_” noises in the jar.", "_Help!_"),
            "holds a clause break": ("They gave the usual “Oh, help” chant from the back row.", "Oh, help"),
            "ends a sentence": ("They gave the usual “We lose again.” chant from the back row.", "We lose again."),
            "ends a sentence inside emphasis": ("They gave the usual “_We lose again._” chant from the back row.",
                                                "_We lose again._"),
            "ends in a question mark": ("Then came the usual “Why me?” chant from the back row.", "Why me?"),
            "holds a question mark": ("Then came the usual “Why me? why” chant from the back row.", "Why me? why"),
            "trails off": ("Then came the usual “Well…” sigh from the back row.", "Well…"),
            "ends a CJK clause": ("Then came the usual “好吧。” chant from the back row.", "好吧。"),
            "holds a CJK comma": ("Then came the usual “好吧、走” chant from the back row.", "好吧、走"),
        }
        for label, (middle, body) in cases.items():
            with self.subTest(label):
                self.assert_guess_binds(LEAD + middle + TAIL, body)

    def test_guesses_outside_a_noun_phrase_stay_guesses(self):
        cases = {
            "no article before it": ("He kept saying “Hullo” to everyone.", "Hullo"),
            "a comma before it": ("He paused, “Ugh” on his lips, and left.", "Ugh"),
            "a possessive before it": ("He gave his usual “Not again” chant from the back row.", "Not again"),
            "a verb after it": ("A sharp “Come in” followed.", "Come in"),
            "a preposition after it": ("The faint “Eleanor” in the hall woke him.", "Eleanor"),
            "a particle after it": ("They heard a sharp “Hullo” to everyone.", "Hullo"),
            "a conjunction after it": ("She gave the old “Hello” or a nod to everyone.", "Hello"),
            "an adverb after it": ("She gave the old “Hello” cheerfully to everyone.", "Hello"),
            "a capital letter after it": ("He beat the infamous “Hell” Mode at last.", "Hell"),
        }
        # The parse frees none of these. Two words with a lowercase one bind;
        # one bare word inside a sentence is only a hint to the model (#2791).
        binds = {"Not again", "Come in"}
        for label, (middle, body) in cases.items():
            with self.subTest(label):
                if body in binds:
                    self.assert_guess_binds(LEAD + middle + TAIL, body)
                else:
                    self.assert_guess_is_hint(LEAD + middle + TAIL, body)

    # Speech verbs that no rule lists. The ones past "breathed" are in no list
    # in the code at all.
    UNLISTED_VERBS = ("screamed chanted barked roared bellowed shrieked hollered howled sang hissed groaned sobbed "
                      "snapped growled gasped sighed breathed warbled keened croaked rasped squeaked trilled wailed "
                      "bawled").split()

    # In the tests below the parse keeps the guess, and the body is one bare
    # word inside a sentence, so since #2791 the guess is only a hint: the gate
    # lets the model type the word. That is the trade-off the PDNC
    # narrate-everything stub measured (no speech line lost). A change to the
    # bare-word hint shape fails these tests.
    def test_speech_after_a_subject_and_its_verb_keeps_its_guess(self):
        # A lead of an article and two words can end in a verb no rule lists.
        # Only an article and one word lead to a term. A noun after the quote
        # leaves the lead as the only reason the parse keeps these.
        for verb in self.UNLISTED_VERBS:
            for tail in ("slogans", "noises", "songs"):
                with self.subTest(verb=verb, tail=tail):
                    self.assert_guess_is_hint(f"{LEAD}The girl {verb} “Help” {tail} at them.{TAIL}", "Help")

    def test_speech_followed_by_an_adverb_keeps_its_guess(self):
        # The scorer's set: 17 verbs (plus 8 more) times 7 endings. With no noun
        # after it, the quote heads its phrase and can be an utterance.
        for verb in self.UNLISTED_VERBS:
            for tail in ("again", "twice", "all night", "every time", "once more", "back", "too"):
                with self.subTest(verb=verb, tail=tail):
                    self.assert_guess_is_hint(f"{LEAD}The girl {verb} “Help” {tail}.{TAIL}", "Help")

    def test_a_quote_that_heads_its_phrase_keeps_its_guess(self):
        # An article and one word lead to these, but no noun follows the quote.
        cases = {
            "again": "They heard the faint “Help” again.",
            "twice": "They heard the faint “Help” twice.",
            "every time": "They heard the usual “Help” every time.",
            "even": "He liked the name “Help” even better.",
            "sometimes": "A little “Help” sometimes does wonders.",
            "where": "It came from the superior “Help” where he worked.",
            "his": "He gave the faint “Help” his best.",
        }
        for label, middle in cases.items():
            with self.subTest(label):
                self.assert_guess_is_hint(LEAD + middle + TAIL, "Help")

    # Every speech shape the second review found freed. Each reply that
    # narrates the quote passed the gate there and failed on main. The parse
    # keeps every guess here. Since #2791 most of them are one bare word inside
    # a sentence, a known trade-off: the guess is only a hint to the model.
    # Two words with a lowercase one still bind.
    REVIEW_SPEECH_THAT_BINDS = {"Come in", "Rain again", "Good morning", " Au secours "}
    REVIEW_SPEECH = {
        "a speech verb after the quote": [
            "Then a voice “Come in” spoke from behind the door.", "Then the clerk “Next” says to the line.",
            "Then a voice “Hullo” replies from the dark.", "Then the raven “Nevermore” quoth he.",
            "She looked at the sky “Rain again” thought Mara."],
        "a subject after the quote": [
            "Then the boy “Run” somebody yelled.", "Then the boy “Run” someone yelled.",
            "Then the boy “Run” everyone yelled.", "Then the boy “Run” nobody yelled.",
            "She told the child “Hush” mother said.", "She told the child “Hush” mother quietly said.",
            "Then the boy “Run” tom said."],
        "a quantity, time word or comparative after the quote": [
            "She screamed at the boy “Run” three times.", "She screamed at the boy “Run” many times.",
            "She screamed at the boy “Run” several times.", "She screamed at the boy “Run” last night.",
            "She screamed at the boy “Run” next morning.", "She screamed at the boy “Run” first.",
            "She screamed at the boy “Run” louder.", "She let out a shrill “Help” three times."],
        "a conjunction or preposition after the quote": [
            "She screamed at the boy “Run” though he could not hear.",
            "She screamed at the boy “Run” although he could not hear.",
            "She screamed at the boy “Run” unless he stopped.", "She screamed at the boy “Run” whenever he stopped.",
            "She screamed at the boy “Run” like a madwoman.", "She screamed at the boy “Run” despite the noise.",
            "She screamed at the boy “Run” past midnight."],
        "a speech verb before the article": [
            "He muttered a quiet “Thanks” though he meant none of it.", "He shouted an angry “No” whenever asked."],
        "a greeting given as a speech act": [
            "He gave a cheerful “Good morning” though nobody answered.", "He offered a quiet “Thanks” like always."],
        "French a (has)": [
            "Il a dit « Bonjour » doucement.", "Elle a crié « Au secours » plusieurs fois.",
            "Il a murmuré “Merci” encore.", "Elle a hurlé “Non” trois fois."],
        "Spanish, Italian or Portuguese a (to)": [
            "Le dijo a Juan “Vete” otra vez.", "Gritó a María «Corre» varias veces.",
            "Disse a Marco “Vieni” piano.", "Ele gritou a Maria “Corre” muitas vezes."],
        "a present-tense verb after an utterance": [
            "Then a shrill “Help” cuts through the night.", "Then a shrill “Help” sounds through the night.",
            "Then a shrill “Help” floats through the night.", "Then a shrill “Help” reaches the night.",
            "Then a shrill “Help” goes through the night."],
        "dialect a (have)": ["I would a screamed “Help” louder."],
        # Found by this round's fuzz: the parse reads the verb as a noun.
        "a bare verb after a perception verb's object": [
            "We heard a faint “Help” fade through the night.", "They heard a sharp “Help” boom through the night.",
            "He heard the old “Help” shatter through the night.", "They heard a sharp “Help” trail through the night."],
        "a verb's -s form after the quote": [
            "Then came a shrill “Help” pierces through the night.", "They heard a sharp “Help” pierces through the night.",
            "He heard the old “Help” shatters through the night."],
        "an unknown word after the quote, tagged a noun": [
            "He muttered a quiet “Thanks” doucement.", "She let out a shrill “Merci” doucement.",
            "Then came the usual “Hell” doucement."],
        "a speech verb and its addressee before the quote": [
            "She told the child “Hush” verdict.", "She screamed at the boy “Run” mode.",
            "She told the child “Run” song at night."],
    }

    def test_speech_shapes_from_the_reviews_keep_their_guess(self):
        bound = set()
        for shape, sentences in self.REVIEW_SPEECH.items():
            for middle in sentences:
                with self.subTest(shape=shape, sentence=middle):
                    mark = "«" if "«" in middle else "“"
                    body = middle.split(mark)[1].split("»" if mark == "«" else "”")[0]
                    if body in self.REVIEW_SPEECH_THAT_BINDS:
                        bound.add(body)
                        self.assert_guess_binds(LEAD + middle + TAIL, body, mark)
                    else:
                        self.assert_guess_is_hint(LEAD + middle + TAIL, body, mark)
        self.assertEqual(self.REVIEW_SPEECH_THAT_BINDS, bound)

    def test_each_clause_mark_binds_a_quote_the_parse_would_free(self):
        # For each sentence the parse alone reads the quote as a noun
        # modifier, so the clause mark is the only reason the guess binds.
        bodies = ("Hell, yes", "Very; hard", "Hell: yes", "Hell!", "Hell?", "Hell…", "Hell。", "Hell！", "Hell？",
                  "Hell，", "Hell、", "Hell— yes", "Hell–", "Hell--", "Hell.", "Hell._")
        for body in bodies:
            with self.subTest(body):
                middle = f"He beat the infamous “{body}” mode at last."
                start = middle.index("“")
                self.assertTrue(quote_role_parser.is_quoted_noun_modifier(middle, start, start + len(body) + 1))
                self.assert_guess_binds(LEAD + middle + TAIL, body)

    def test_leads_that_are_not_an_article_and_one_word_keep_the_guess(self):
        cases = {
            "a three-word lead": "The old man screamed “Help” slogans at them.",
            "a relative clause": "It was the crowd that chanted “Help” slogans at them.",
            "a demonstrative pronoun": "Some fled. Those chanted “Help” slogans at them.",
            "a demonstrative before a pronoun": "He knew that she “Help” mode.",
            "a demonstrative before a noun": "He beat this old “Trick” move.",
            "a preposition after the noun": "It was a result of “Help” mode.",
        }
        for label, middle in cases.items():
            with self.subTest(label):
                body = middle.split("“")[1].split("”")[0]
                self.assert_guess_is_hint(LEAD + middle + TAIL, body)

    def test_a_single_quote_guess_stays_narration(self):
        # A single quote's default is NARRATOR, and #2759 frees only SPOKEN.
        text = "Players could pick the “Extreme” mode and the infamous ‘Hell’ mode.\n\n“Go,” Mara said."
        start = text.index("‘Hell’")
        analysis = analyze(text)
        self.assertIn((start, start + 5, "NARRATOR"), analysis["auto_quote_spans"])
        self.assertIn((start, start + 5, "NARRATOR"), analysis["auto_quote_defaults"])

    def test_an_unverified_chunk_still_records_its_guesses(self):
        # The strict pairing reads this chunk, the continued-speech pairing does not.
        text = "＂Stay close,\n\n＂Run,\n\nThey picked the infamous “Hell” mode."
        start = text.index("“Hell”")
        analysis = analyze(text)
        self.assertTrue(analysis["auto_quote_unverified"])
        self.assertIn((start, start + 5, None), analysis["auto_quote_defaults"])

    def assert_guess_recorded(self, text, body, mark="“"):
        """The parse did not free the guess: it stays SPOKEN and is recorded as a guess."""
        analysis = analyze(text)
        start = text.index(mark + body)
        self.assertEqual("SPOKEN", get_role(text, analysis, body))
        self.assertIn((start, start + len(body) + 1, "SPOKEN"), analysis["auto_quote_defaults"])
        return analysis

    def assert_guess_binds(self, text, body, mark="“"):
        """The guess binds: narrating only this quote is refused."""
        analysis = self.assert_guess_recorded(text, body, mark)
        report = validate(text, narrate_guess(text), analysis)
        self.assertEqual(["quote_region_misclassified"], [f["code"] for f in report["findings"]])

    def assert_guess_is_hint(self, text, body, mark="“"):
        """The guess is only a hint (#2791): narrating only this quote passes."""
        analysis = self.assert_guess_recorded(text, body, mark)
        report = validate(text, narrate_guess(text), analysis)
        self.assertTrue(report["passed"], report["findings"])

    def test_term_shaped_roles_with_evidence_still_bind(self):
        cases = {
            "grounded speech verb": ("Mara whispered “Hell” and left the room.", "Hell"),
            "older rules' speech verb inside a noun phrase": ("Then Tom said the word “Hell” twice.", "Hell"),
            "opens its paragraph": ("The door opened.\n\n“Ugh”\n\nNobody answered.", "Ugh"),
        }
        for label, (middle, body) in cases.items():
            with self.subTest(label):
                text = LEAD + middle + TAIL
                analysis = analyze(text)
                self.assertEqual("SPOKEN", get_role(text, analysis, body))
                self.assertNotIn(text.index("“" + body),
                                 [start for start, _, _ in analysis.get("auto_quote_defaults", ())])
                report = validate(text, narrate_guess(text), analysis)
                self.assertEqual(["quote_region_misclassified"], [f["code"] for f in report["findings"]])

    def test_saved_policies_keep_binding_the_guess(self):
        # A run admitted under an older plan resumes with the roles it was issued.
        analysis = analyze(REPRO, pq.REPORT_SUBJECT_AUTO_QUOTE_ROLES)
        self.assertEqual("SPOKEN", get_role(REPRO, analysis, "Hell"))
        self.assertFalse(pq.validate_segment_quality(
            REPRO, REPRO_CORRECT, quote_analysis=analysis,
            auto_quote_roles=pq.REPORT_SUBJECT_AUTO_QUOTE_ROLES)["passed"])

    def test_progress_saved_with_the_guess_still_resumes(self):
        # Before #2759 every role here was the default, so the marks settled the chunk.
        text = "The players picked the infamous “Hell” mode after a clear.\n\n“Not again,” Mara said."
        saved = [{"type": "NARRATOR", "text": "The players picked the infamous"},
                 {"type": "SPOKEN", "text": "Hell"}, {"type": "NARRATOR", "text": "mode after a clear."},
                 {"type": "SPOKEN", "text": "Not again,"}, {"type": "NARRATOR", "text": "Mara said."}]
        self.assertIsNone(get_role(text, analyze(text), "Hell"))
        self.assertTrue(pq.is_completed_prefix_matching(saved, [text], 1, auto_quote_roles=POLICY))

    def test_step1_accepts_the_correct_reply_on_the_first_attempt(self):
        calls = []

        def create(**kwargs):
            calls.append(kwargs)
            return SimpleNamespace(choices=[SimpleNamespace(
                message=SimpleNamespace(content=json.dumps(REPRO_CORRECT, ensure_ascii=False)),
                finish_reason="stop")], usage=None)

        client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
        params = LLMGenParams(segmentation="auto", quoted_must_be_spoken=True, unquoted_must_be_narrator=True)
        params.auto_quote_roles = POLICY
        with redirect_stdout(io.StringIO()):
            entries = tp.segment_chunk(client, "stub", REPRO, params, quote_analysis=analyze(REPRO))
        self.assertEqual(REPRO_CORRECT, entries)
        self.assertEqual(1, len(calls))


class QuotedNounModifierParseTests(unittest.TestCase):
    """quote_role_parser.is_quoted_noun_modifier, called directly so the
    shape filters in pass_quality do not hide a condition. Each refused
    sentence fails exactly one condition under en_core_web_sm 3.8.0."""

    def is_modifier(self, sentence):
        start = max(sentence.rfind("“"), sentence.rfind("«"))
        close = sentence.index("»" if sentence[start] == "«" else "”", start)
        return quote_role_parser.is_quoted_noun_modifier(sentence, start, close)

    def test_a_term_that_modifies_the_noun_after_it(self):
        for sentence in ("He beat the infamous “Hell” mode at last.",
                         "Then came the usual “Not again” chant from the back row.",
                         "He hated the old «Hell» mode."):
            with self.subTest(sentence):
                self.assertTrue(self.is_modifier(sentence))

    def test_each_condition_refuses_on_its_own(self):
        cases = {
            "the word after the quote is not a common noun": "He beat the infamous “Hell” Mode.",
            "the noun is not in the English lexicon": "He beat the infamous “Hell” doucement.",
            "the parse has no verb at its root": "An old “Hell” mode, at last.",
            "the noun is the subject of a later verb": "The old “Hell” mode of the game was hard.",
            "the noun is the passive subject of a later verb": "Then the usual “Help” cry of the crowd was heard.",
            "a verb follows the noun, past an adverb": "He hated the old “Hell” mode once played.",
            "the noun can be a verb": "He shouted an angry “No” vote.",
            "a plural subject after its verb can be a verb": "Then came a shrill “Help” pierces through the night.",
            "the lead is not an article": "He hated this infamous “Hell” mode.",
            "the article belongs to another noun": "He read the dull “Not today” verdict.",
            "the word before the quote modifies another noun": "He read the dull “Help” songs at night.",
            "the word before the quote is a noun": "She told the child “Hush” verdict.",
            "the word before the quote is a determiner": "He hated the a “Hell” mode.",
            "the word before the quote is a verb": "He hated the running “Help” mode.",
            "the quote holds a verb": "He hated the old “Go home” mode.",
            "a quote token hangs from outside the phrase": "Then came a big “Not for sale” sign from the back.",
            "no quote token modifies the noun": "He read the dull “His” verdict.",
            "no article and word before the quote": "Old “Hell” mode was hard.",
            "nothing follows the quote": "He beat the infamous “Hell”",
        }
        for label, sentence in cases.items():
            with self.subTest(label):
                self.assertFalse(self.is_modifier(sentence))

    def test_a_singular_subject_after_its_verb_may_be_a_verb_word(self):
        # "chant" is a verb form, but a singular subject after its verb is not a verb.
        self.assertTrue(self.is_modifier("Then came the usual “Not again” chant from the back row."))
        self.assertTrue(quote_role_parser._can_be_verb("chant"))

    def test_the_lexicon_reads_word_forms(self):
        for word, verb, noun in (("mode", False, True), ("fade", True, True), ("faded", True, False),
                                 ("pierces", True, True), ("cries", True, True), ("rang", True, False),
                                 ("carriage", False, True), ("songs", False, True), ("geese", False, True),
                                 ("doucement", False, False)):
            with self.subTest(word):
                self.assertEqual((verb, noun), (quote_role_parser._can_be_verb(word),
                                                quote_role_parser._is_english_noun(word)))

    def test_without_a_lexicon_the_guess_binds(self):
        sentence = "He beat the infamous “Hell” mode at last."
        real = quote_role_parser._get_lexicon
        for missing in ("verb", "noun"):
            with self.subTest(missing), patch.object(quote_role_parser, "_get_lexicon",
                                                     side_effect=lambda pos: None if pos == missing else real(pos)):
                self.assertFalse(self.is_modifier(sentence))

    def test_a_lexicon_that_cannot_be_read_is_no_lexicon(self):
        quote_role_parser._get_lexicon.cache_clear()
        self.addCleanup(quote_role_parser._get_lexicon.cache_clear)
        with patch("spacy.lookups.Lookups.from_disk", side_effect=OSError("unreadable")):
            self.assertIsNone(quote_role_parser._get_lexicon("verb"))
            self.assertTrue(quote_role_parser._can_be_verb("mode"))
            self.assertFalse(quote_role_parser._is_english_noun("mode"))
            self.assertFalse(self.is_modifier("He beat the infamous “Hell” mode at last."))

    def test_the_parse_reads_the_quotes_own_sentence(self):
        # A sentence mark or a blank line ends the sentence. A single line
        # break does not: wrapped text breaks lines inside sentences.
        # Without a mark, the sentence reaches 300 characters on each side.
        unbroken = "x " * 200 + "He took the comic “purdah” carriage " + "y " * 200
        cases = (("First one here. Then came the usual “Not again” chant; and more.",
                  "Then came the usual “Not again” chant;"),
                 ("A line.\n\nHe took the comic\n“purdah” carriage away\n\nNext part.",
                  "He took the comic\n“purdah” carriage away\n\n"),
                 (unbroken, unbroken[unbroken.index("“") - 300:unbroken.index("”") + 301].lstrip()))
        for text, sentence in cases:
            with self.subTest(sentence[:40]), patch.object(quote_role_parser, "is_quoted_noun_modifier",
                                                           return_value=False) as parse:
                pq._is_auto_quoted_noun_modifier(text, text.index("“"), text.index("”"))
                self.assertEqual((sentence, sentence.index("“"), sentence.index("”")), parse.call_args.args)

    def test_marks_that_are_not_tokens_refuse(self):
        sentence = "He beat the infamous “Hell” mode at last."
        self.assertFalse(quote_role_parser.is_quoted_noun_modifier(sentence, sentence.index("“") + 1,
                                                                   sentence.index("”")))

    def test_without_a_parse_nothing_is_a_modifier(self):
        def broken(text):
            raise RuntimeError("parse failed")
        sentence = "He beat the infamous “Hell” mode at last."
        for parser in (None, broken):
            with self.subTest(parser=parser), patch.object(quote_role_parser, "_ensure_parser", return_value=parser):
                self.assertFalse(self.is_modifier(sentence))


class DisputedQuoteFindingTests(unittest.TestCase):
    """The finding names the row the rejection evidence (#2758) finds, not entry 1."""

    def assert_names(self, entries, number, word):
        report = validate(REPRO, entries)
        codes = [f["code"] for f in report["findings"]]
        self.assertEqual(1, codes.count("quote_region_misclassified"))
        index = codes.index("quote_region_misclassified")
        self.assertEqual(number, report["findings"][index]["entry_number"])
        evidence = report["rejection_evidence"][index]
        self.assertEqual(("auto_quote_roles", number, REPRO.index(word)),
                         (evidence["rule"], evidence["entry_number"], evidence["offset"]))
        self.assertTrue(evidence["span"].startswith(word))
        return report

    def test_narrated_quote_names_its_row(self):
        report = self.assert_names([{"type": "NARRATOR", "text": REPRO.split("\n\n")[0]},
                                    {"type": "NARRATOR", "text": "“Not again,” Mara said."}], 2, "Not again,”")
        self.assertIn("(entry 2)", format_validation_findings(report["findings"]))

    def test_spoken_narration_names_its_row(self):
        self.assert_names([{"type": "NARRATOR", "text": REPRO.split("\n\n")[0]},
                           {"type": "SPOKEN", "text": "Not again,"}, {"type": "SPOKEN", "text": "Mara said."}],
                          3, "Mara said.")

    def test_rows_that_run_out_name_the_last_row(self):
        first, second = REPRO.split("\n\n")[0].split(", and ")
        self.assert_names([{"type": "NARRATOR", "text": first + ","}, {"type": "NARRATOR", "text": "and " + second}],
                          2, "Not again,”")

    def test_continued_speech_does_not_stop_the_count(self):
        # The mark that reopens a continued speech is not a divergence (#2735).
        text = ("“We crossed the river.\n\n“Then we rested,” Tavi said.\n\n"
                "The sign read “the Ferry” on the post. “Hurry,” Nella said.")
        analysis = analyze(text)
        self.assertEqual((text.index("“Then"),), analysis["auto_quote_continuations"])
        truth = [{"type": "SPOKEN", "text": "We crossed the river.\n\nThen we rested,"},
                 {"type": "NARRATOR", "text": "Tavi said.\n\nThe sign read “the Ferry” on the post."},
                 {"type": "SPOKEN", "text": "Hurry,"}, {"type": "NARRATOR", "text": "Nella said."}]
        self.assertTrue(validate(text, truth, analysis)["passed"])
        wrong = [*truth[:2], {"type": "NARRATOR", "text": "Hurry,"}, truth[3]]
        self.assertEqual([3], [f["entry_number"] for f in validate(text, wrong, analysis)["findings"]])

    def test_a_row_the_gate_cannot_read_is_named(self):
        # The word walk passes over these rows. The gate's row walk stops there.
        first, spoken, tag = REPRO_CORRECT
        cases = {
            "an empty row": [first, {"type": "NARRATOR", "text": ""}, spoken, tag],
            "a blank row": [first, {"type": "NARRATOR", "text": "  "}, spoken, tag],
            "not a dict": [first, "Not again,", spoken, tag],
            "an unknown type": [first, {"type": "SPEECH", "text": "Not again,"}, tag],
            "a source label": [first, {**spoken, "source_label": True}, tag],
        }
        for label, entries in cases.items():
            with self.subTest(label):
                report = validate(REPRO, entries)
                index = [f["code"] for f in report["findings"]].index("quote_region_misclassified")
                self.assertEqual(2, report["findings"][index]["entry_number"])
                self.assertEqual(("auto_quote_roles", 2), (report["rejection_evidence"][index]["rule"],
                                                           report["rejection_evidence"][index]["entry_number"]))
                self.assertIn("(entry 2)", format_validation_findings(report["findings"][index:index + 1]))

    def test_a_spacing_only_refusal_names_the_row(self):
        # #2792: only row spacing differs. The word walk does not model it, so
        # the gate's own row walk names the row and the offset where it stopped.
        first = REPRO.split("\n\n")[0]
        message = "Preserve the source text and order, keeping spoken quotations separate from narration."
        for number, rows, offset in (
                (1, [{"type": "NARRATOR", "text": first.replace("one clear,", "one clear ,")}, *REPRO_CORRECT[1:]],
                 REPRO.index("one clear,") + len("one clear")),
                (3, [*REPRO_CORRECT[:2], {"type": "NARRATOR", "text": "Mara said ."}],
                 REPRO.index("Mara said.") + len("Mara said"))):
            with self.subTest(number):
                report = validate(REPRO, rows)
                self.assertEqual([{"code": "quote_region_misclassified", "entry_number": number,
                                   "message": message}], report["findings"])
                evidence = report["rejection_evidence"][0]
                self.assertEqual(("auto_quote_roles", number, offset),
                                 (evidence["rule"], evidence["entry_number"], evidence["offset"]))

    def test_rows_that_run_out_are_named_by_the_last_row(self):
        # #2792: when no row is left to match the source, the walk names the
        # last row, not the first.
        rows = [{"type": "NARRATOR", "text": "Mara waited."}, {"type": "NARRATOR", "text": "Then she left."}]
        self.assertEqual((None, (1, 0)), pq._walk_auto_quote_rows("Mara waited. Then she left.", rows, [], 2))

    def test_the_log_reuses_the_finding_evidence(self):
        # The evidence walk runs once for a rejected Auto chunk.
        entries = [{"type": "NARRATOR", "text": REPRO.split("\n\n")[0]},
                   {"type": "NARRATOR", "text": "“Not again,” Mara said."}]
        with patch.object(pq, "_get_first_role_divergence", wraps=pq._get_first_role_divergence) as walk:
            report = validate(REPRO, entries)
        self.assertEqual(1, walk.call_count)
        self.assertEqual(2, report["rejection_evidence"][0]["entry_number"])

    def test_other_findings_keep_their_own_evidence(self):
        # Only the Auto quote finding reuses its record.
        first = REPRO.split("\n\n")[0]
        entries = [{"type": "NARRATOR", "text": first.split(", and ")[0] + ","}, *REPRO_CORRECT[1:]]
        report = validate(REPRO, entries)
        codes = [f["code"] for f in report["findings"]]
        self.assertIn("quote_region_misclassified", codes)
        self.assertGreater(len(codes), 1)
        self.assertEqual(codes, [e["check"] for e in report["rejection_evidence"]])


if __name__ == "__main__":
    unittest.main()
