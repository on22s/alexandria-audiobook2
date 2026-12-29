"""`He asked her “Where are you going?”` is speech, and `her “back-hair”` is a term (#4305)."""
import unittest

from hypothesis import example, given, strategies as st

from lara_auto_role_readings import _get_grounded_auto_quote_role
from lara_written_quote_roles import _is_quote_addressed_to_her
import pass_quality as pq
import three_pass_generate as worker
from generate_script import LLMGenParams
from roxy_checkpoint_prefix import _row_matches_slice_role
from tests import hypothesis_profile  # noqa: F401 - install the shared test profile
from tests.pass_quality_family import PASS_QUALITY_FAMILY
from tests.test_issue_2928_comma_quotes import get_client


MARKS = ("“”", "‘’", '""', "''")
MODES = ("auto", "llm", "lexical", "quotes")


def get_reading(text, mode="auto"):
    params = LLMGenParams(segmentation=mode)
    return params, next(pq.iter_chunk_quote_analyses(
        [text], auto_quote_roles=worker.get_segment_auto_quote_policy(params)))


def get_rows(lead, body, tail, role):
    rows = [("NARRATOR", lead), (role, body), ("NARRATOR", tail)]
    return [{"type": kind, "text": text} for kind, text in rows if any(map(str.isalnum, text))]


HEARER_LEADS = (
    "He asked", "I told", "They answered", "She replied to", "He whispered softly to", "He called back to",
    "She shouted across at", "After asking", "While telling", "Mr. Vale warned", "They urged", "The guard assured",
    "He was calling to", "She will tell", "Tom bade", "And he said unto", "They spoke to", "He turned and cried toward",
)


# Each form of each verb that has her as its listener, and of each verb that needs `to`, `at`, or `with`.
TOLD_HER = """address addresses addressed addressing advise advises advised advising answer answers answered answering
    ask asks asked asking assure assures assured assuring beg begs begged begging bid bids bade bidding caution cautions
    cautioned cautioning command commands commanded commanding entreat entreats entreated entreating implore implores implored
    imploring inform informs informed informing instruct instructs instructed instructing order orders ordered ordering
    promise promises promised promising question questions questioned questioning reassure reassures reassured reassuring
    remind reminds reminded reminding tell tells told telling urge urges urged urging warn warns warned warning""".split()
SAID_TO_HER = """answer answers answered answering bark barks barked barking bellow bellows bellowed bellowing call calls
    called calling confide confides confided confiding cry cries cried crying exclaim exclaims exclaimed exclaiming explain
    explains explained explaining growl growls growled growling hiss hisses hissed hissing mumble mumbles mumbled mumbling
    murmur murmurs murmured murmuring mutter mutters muttered muttering plead pleads pleaded pleading remark remarks remarked
    remarking reply replies replied replying respond responds responded responding roar roars roared roaring say says said
    saying scream screams screamed screaming shout shouts shouted shouting shriek shrieks shrieked shrieking snap snaps
    snapped snapping speak speaks spoke speaking stammer stammers stammered stammering talk talks talked talking whisper
    whispers whispered whispering yell yells yelled yelling""".split()
SPOKE_WITH_HER = "plead pleads pleaded pleading speak speaks spoke speaking talk talks talked talking".split()
BAD_TYPES = ("SYSTEM", "BOGUS_ROLE", "", None, 123, ["SPOKEN"])


class AskedHerTests(unittest.TestCase):
    def assert_speech(self, lead, body, tail, marks, gap=" ", modes=MODES):
        text = f"{lead}{gap}{marks[0]}{body}{marks[1]}{tail}"
        rows = get_rows(lead, body, tail.strip(), "SPOKEN")
        for mode in modes:
            params, analysis = get_reading(text, mode)
            report = pq.get_segment_chunk_quality(text, rows, analysis, params)
            self.assertTrue(report["passed"], (mode, text, report["findings"]))

    def assert_term(self, lead, body, tail, marks):
        text = f"{lead} {marks[0]}{body}{marks[1]}{tail}"
        for mode in ("auto", "lexical"):
            params, analysis = get_reading(text, mode)
            if mode == "auto":
                self.assertEqual([(len(lead) + 1, len(lead) + len(body) + 2, "NARRATOR")],
                                 analysis.get("auto_quote_spans"), text)
            spoken = pq.get_segment_chunk_quality(text, get_rows(lead, body, tail.strip(), "SPOKEN"), analysis, params)
            self.assertFalse(spoken["passed"], (mode, text))
            narrated = pq.get_segment_chunk_quality(text, get_rows(lead, body, tail.strip(), "NARRATOR"), analysis, params)
            self.assertTrue(narrated["passed"], (mode, text, narrated["findings"]))

    @given(lead=st.sampled_from(HEARER_LEADS), marks=st.sampled_from(MARKS), gap=st.sampled_from((" ", "  ", "\t", "\n")),
        words=st.lists(st.sampled_from(("wait", "here", "still", "me", "now")), min_size=0, max_size=6),
        end=st.sampled_from(("", ",", "?", "!", ".", "…")),
        tail=st.sampled_from(("", " She smiled.", " and left.", " as she ran.", " softly.", " once more.",
                              " in a low voice.", " but she went on.", " his hand on the door.")))
    @example(lead="He turned and asked", marks="“”", gap=" ", words=["where", "are", "you"], end="?", tail=" She smiled.")
    @example(lead="He turned and asked", marks="‘’", gap=" ", words=["where", "are", "you"], end="?", tail=" She smiled.")
    @example(lead="He told", marks="“”", gap=" ", words=["home"], end=",", tail=" and left.")
    @example(lead="He whispered softly to", marks="“”", gap=" ", words=["down"], end="", tail=" as she ran.")
    def test_the_hearer_of_a_speech_verb_allows_speech_in_every_mode(self, lead, marks, gap, words, end, tail):
        self.assert_speech(f"{lead} her", " ".join(["Stay", *words]) + end, tail, marks, gap)

    def test_every_speech_verb_can_address_her(self):
        for lead in HEARER_LEADS:
            for marks in MARKS:
                with self.subTest(lead=lead, marks=marks):
                    self.assert_speech(f"{lead} her", "Stay here", " and left.", marks)

    def test_every_form_of_a_speech_verb_can_address_her(self):
        for lead in (*TOLD_HER, *(f"{verb} to" for verb in SAID_TO_HER), *(f"{verb} at" for verb in SAID_TO_HER),
                     *(f"{verb} softly with" for verb in SPOKE_WITH_HER)):
            for her in ("her", "HER"):
                with self.subTest(lead=lead, her=her):
                    self.assertTrue(_is_quote_addressed_to_her(f"Then {lead} {her} ", "It is late,", " and left.", needs_speech_verb=True))
        for lead in ("mumbleing to", "added to", "answered with", "replied with"):
            with self.subTest(lead=lead):
                self.assertFalse(_is_quote_addressed_to_her(f"Then {lead} her ", "It is late,", " and left."))

    def test_a_question_or_a_sentence_after_her_allows_speech_without_a_speech_verb(self):
        for lead, body, tail in (
            ("He turned to her", "Are you ready?", " She nodded."),
            ("He turned to her", "Ready?", " She nodded."),
            ("He turned to her", "You should go.", " She nodded."),
            ("He looked at her", "We have to go…", " She nodded."),
            ("He looked at her", "You should never—", " She ran."),
            ("He said good-bye, on leaving her", "you will not escape tonight!", " At ten he came back."),
        ):
            for marks in MARKS:
                with self.subTest(lead=lead, body=body, marks=marks):
                    self.assert_speech(lead, body, tail, marks, modes=("auto", "llm", "quotes"))
                if marks in ("“”", '""'):
                    # No model can settle a doubt in this mode, so her own words stay with the narrator without a verb.
                    text = f"{lead} {marks[0]}{body}{marks[1]}{tail}"
                    params, analysis = get_reading(text, "lexical")
                    self.assertTrue(pq.get_segment_chunk_quality(
                        text, get_rows(lead, body, tail.strip(), "NARRATOR"), analysis, params)["passed"], text)

    def test_the_shape_of_the_words_and_the_tail_do_not_hide_the_hearer(self):
        for lead, body, tail in (
            ("He told her", "Captain Vane.", " She nodded."),
            ("He asked her", "why?", ""),
            ("He told her", "no, only the old one,", " and left."),
            ("He asked her", "Where are you going?", " looking at the door."),
            ("He asked her", "Where are you going?", " slowly and clearly."),
            ("He asked her", "Where are you going?", " very softly."),
            ("He asked her", "Where are you going?", " most politely."),
            ("He asked her", "Where are you going?", " quite calmly and rather slowly."),
            ("He asked her", "Where are you going?", " rather slowly."),
            ("He asked HER", "Where are you going?", " She smiled."),
            ("He stood mumbling to her", "Wait here,", " and left."),
            ("He explained to her", "It is late,", " and left."),
            ("He questioned her", "Where were you?", " She looked down."),
            ("He pleaded with her", "Please stay!", " She hesitated."),
            ("He asked her", "Where are you going?", " his hand on the door."),
        ):
            for marks in MARKS:
                with self.subTest(lead=lead, body=body, marks=marks):
                    self.assert_speech(lead, body, tail, marks)

    def test_a_term_that_belongs_to_her_stays_narration(self):
        for lead, body, tail in (
            ("She braided her", "back-hair", " quickly."),
            ("She wore her", "new", " coat."),
            ("She wore her", "New", " coat."),
            ("She gave him her", "Are you sure?", " look."),
            ("She gave him her", "Are you sure?", " friendly look."),
            ("She gave him her", "Are you sure?", " very friendly look."),
            ("She gave him her", "Are you sure?", " most friendly look."),
            ("She gave him her", "Are you sure?", "\nlook."),
            ("She gave him her", "Are you sure?", "-look."),
            ("She pinned on her", "Go away!", " OK badge."),
            ("He answered her", "Are you sure?", " look with a nod."),
            ("She gave a lecture in her", "How to win", " meeting room."),
            ("She pocketed her", "treasure.", " Then she left."),
            ("She missed her", "love!", " It was gone."),
            ("She admired her", "handiwork,", " and smiled."),
            ("She opened her", "Are you sure?", " meeting with a nod."),
            ("She admired her", "long, dark braid", " and smiled."),
            ("She sang her", "Song of the river", " and wept."),
            ("He told her", "Rose Cottage", " before bed."),
            ("He told her", "secret,", " and left."),
            ("He told her", "secret", " to everyone."),
            ("He answered her", "kind invitation", " with a smile."),
            ("He told her", "The Tale of Peter Rabbit", " before bed."),
            ("She sang her", "Ave Maria.", " He wept."),
            ("She murmured her", "Ave Maria", " and slept."),
            ("He called her", "Mouse.", " She smiled."),
            ("He kept calling her", "My little one!", " and smiled."),
            ("They named her", "Queen of the fair!", " and cheered."),
            ("Her", "Are you sure?", " and her smile hurt him."),
            ("He sighed, her", "Are you sure?", " and her smile in his mind."),
            ("Her", "Good night, sir,", " was cold."),
            ("CHAPTER ONE\nHer", "Are you sure?", " and her smile hurt him."),
            ("Georgiana added to her", "How do you do?", " several remarks."),
            ("She gave him her", "Good night, sir!", " was all he heard."),
        ):
            for marks in ("“”", '""'):
                with self.subTest(lead=lead, body=body, tail=tail, marks=marks):
                    self.assert_term(lead, body, tail, marks)
        for owner in ("his", "their"):
            with self.subTest(owner=owner):
                self.assert_term(f"She told {owner}", "Go home!", "", "“”")

    def test_lexical_keeps_the_words_that_she_speaks_herself(self):
        for lead in ("She answered with her", "He turned to her"):
            text = f"{lead} “Never!” and left."
            params, analysis = get_reading(text, "lexical")
            for role in ("NARRATOR", "SPOKEN"):
                with self.subTest(lead=lead, role=role):
                    report = pq.get_segment_chunk_quality(text, get_rows(lead, "Never!", "and left.", role), analysis, params)
                    self.assertEqual(role == "NARRATOR", report["passed"])

    def test_marks_without_words_are_not_addressed_to_her(self):
        for body in ("?!", "…"):
            with self.subTest(body=body):
                self.assertFalse(_is_quote_addressed_to_her("He asked her ", body, " She smiled."))

    def test_the_next_speech_keeps_its_own_role(self):
        text = "He asked her “Ready?” Then he said, “Wait!”"
        for mode in ("auto", "lexical"):
            params, analysis = get_reading(text, mode)
            rows = [{"type": "NARRATOR", "text": "He asked her"}, {"type": "SPOKEN", "text": "Ready?"},
                    {"type": "NARRATOR", "text": "Then he said,"}, {"type": "SPOKEN", "text": "Wait!"}]
            with self.subTest(mode=mode):
                self.assertTrue(pq.get_segment_chunk_quality(text, rows, analysis, params)["passed"])
                for index, role in ((0, "SPOKEN"), (2, "SPOKEN"), (3, "NARRATOR")):
                    wrong = [*rows]
                    wrong[index] = dict(rows[index], type=role)
                    self.assertFalse(pq.get_segment_chunk_quality(text, wrong, analysis, params)["passed"], wrong)

    def test_a_tag_after_the_quote_still_settles_it(self):
        text = "He turned to her “Go now!” Tom said, “Quick!”"
        _, analysis = get_reading(text)
        self.assertNotIn(None, [span[2] for span in analysis.get("auto_quote_spans") or ()])

    def test_step_1_accepts_the_reply_that_it_refused(self):
        rows = [{"type": "NARRATOR", "text": "He asked her"}, {"type": "SPOKEN", "text": "Ready?"}]
        for marks in MARKS:
            with self.subTest(marks=marks):
                client = get_client(rows)
                self.assertEqual(rows, worker.segment_chunk_adaptively(
                    client, "stub", f"He asked her {marks[0]}Ready?{marks[1]}", LLMGenParams()))
                self.assertEqual(1, client.chat.completions.create.call_count)

    def test_a_book_saved_with_the_old_narration_can_resume(self):
        chunks = ["He asked her “Ready?” She nodded.", "She braided her “back-hair” quickly."]
        old = [{"type": "NARRATOR", "text": text} for text in ("He asked her", "Ready?", "She nodded.")]
        term = [{"type": "NARRATOR", "text": text} for text in ("She braided her", "back-hair", "quickly.")]
        new = [old[0], {"type": "SPOKEN", "text": "Ready?"}, old[2]]
        for mode in ("auto", "lexical"):
            params = LLMGenParams(segmentation=mode)

            def is_matching(rows, counts=None, params=params):
                return pq.is_completed_prefix_matching(
                    rows, chunks, 2, auto_quote_roles=worker.get_segment_auto_quote_policy(params),
                    segment_controls=params, quote_resolutions=worker.get_step1_quote_resolutions(chunks, params),
                    resolutions=["clean" if params.segmentation == "auto" else "quote_presegmented"] * 2,
                    segment_chunk_counts=counts)

            for counts in (None, [3, 3]):
                with self.subTest(mode=mode, counts=counts):
                    self.assertTrue(is_matching(old + term, counts))
                    self.assertTrue(is_matching(new + term, counts))
                    for index in (0, 2, 3, 4, 5):
                        wrong = [*new, *term]
                        wrong[index] = dict(wrong[index], type="SPOKEN")
                        self.assertFalse(is_matching(wrong, counts), wrong[index])
                    for wrong in (*(dict(new[1], type=kind) for kind in BAD_TYPES), {"text": "Ready?"}):
                        self.assertFalse(is_matching([new[0], wrong, new[2], *term], counts), wrong)

    def test_a_system_row_cannot_stand_for_what_he_asked_her(self):
        # The type itself is allowed here. Only the two readings of a quote that the marks settle can refuse it.
        chunk = "He asked her “Ready?” She nodded."
        params = LLMGenParams(segmentation="lexical", model_system=True)
        for role in ("SPOKEN", "NARRATOR", "SYSTEM"):
            for counts in (None, [3]):
                with self.subTest(role=role, counts=counts):
                    self.assertEqual(role != "SYSTEM", pq.is_completed_prefix_matching(
                        get_rows("He asked her", "Ready?", "She nodded.", role), [chunk], 1, model_system=True, segment_controls=params,
                        quote_resolutions=["quote_presegmented"], resolutions=["quote_presegmented"], segment_chunk_counts=counts))

    def test_the_marks_never_settled_what_he_asked_her_in_auto(self):
        chunks, params = ["He asked her “Ready?” She nodded.", "Then she left soon."], LLMGenParams(segmentation="auto")
        for role in ("SPOKEN", "NARRATOR"):
            rows = [*get_rows("He asked her", "Ready?", "She nodded.", role), {"type": "NARRATOR", "text": "Then she left, soon."}]
            for label in ("clean", "quote_presegmented", "quote_presegmented_continuation"):
                for counts in (None, [3, 1]):
                    with self.subTest(role=role, label=label, counts=counts):
                        self.assertEqual(label == "clean", pq.is_completed_prefix_matching(
                            rows, chunks, 2, auto_quote_roles=True, segment_controls=params, resolutions=[label, "clean"],
                            quote_resolutions=worker.get_step1_quote_resolutions(chunks, params), segment_chunk_counts=counts))

    def test_a_row_needs_a_role_that_all_its_words_allow(self):
        both = ("SPOKEN", "NARRATOR")
        for roles, allowed in (([both], set(both)), ([both, "NARRATOR", None], {"NARRATOR"}), (["SPOKEN", both], {"SPOKEN"}),
                               (["SPOKEN", "NARRATOR", both], set()), ([None], {*both, "SYSTEM"})):
            for role in (*both, "SYSTEM"):
                with self.subTest(roles=roles, role=role):
                    self.assertEqual(role in allowed, _row_matches_slice_role({"type": role}, roles))

    def test_a_lexical_chunk_that_the_model_split_can_resume(self):
        # The nested quotation leaves the chunk to the model. Its reply left out the last period, so only the gate can accept it.
        chunk = "He asked her “Ready?” ‘Then he said “Wait,”’ she added."
        params = LLMGenParams(segmentation="lexical")
        decisions = worker.get_step1_quote_resolutions([chunk], params)
        self.assertEqual([None], decisions)
        saved = [{"type": "NARRATOR", "text": "He asked her"}, {"type": "NARRATOR", "text": "Ready?"},
                 {"type": "SPOKEN", "text": "‘Then he said “Wait,”’"}, {"type": "NARRATOR", "text": "she added"}]
        cases = [(saved, True), ([saved[0], dict(saved[1], type="SPOKEN"), *saved[2:]], True),
                 ([dict(saved[0], type="SPOKEN"), *saved[1:]], False), ([*saved[:3], dict(saved[3], type="SPOKEN")], False),
                 *(([saved[0], dict(saved[1], type=kind), *saved[2:]], False) for kind in BAD_TYPES)]
        for rows, expected in cases:
            for counts in (None, [4]):
                with self.subTest(rows=rows, counts=counts):
                    self.assertEqual(expected, pq.is_completed_prefix_matching(
                        rows, [chunk], 1, auto_quote_roles=False, segment_controls=params, quote_resolutions=decisions,
                        resolutions=["clean"], segment_chunk_counts=counts))

    def test_single_quotes_resume_with_either_role(self):
        chunks = ["He asked her ‘Ready?’ She nodded.", "Then she left."]
        for mode in ("auto", "llm", "lexical"):
            params = LLMGenParams(segmentation=mode)
            for role in ("SPOKEN", "NARRATOR"):
                # Only Auto drops the single marks from its rows.
                rows = [{"type": "NARRATOR", "text": "He asked her"},
                        {"type": role, "text": "Ready?" if mode == "auto" else "‘Ready?’"},
                        {"type": "NARRATOR", "text": "She nodded."}, {"type": "NARRATOR", "text": "Then she left."}]
                for counts in (None, [3, 1]):
                    with self.subTest(mode=mode, role=role, counts=counts):
                        self.assertTrue(pq.is_completed_prefix_matching(
                            rows, chunks, 2, auto_quote_roles=worker.get_segment_auto_quote_policy(params),
                            segment_controls=params, quote_resolutions=worker.get_step1_quote_resolutions(chunks, params),
                            resolutions=["clean", "quote_presegmented"], segment_chunk_counts=counts))
                        for index in range(len(rows)):
                            for kind in BAD_TYPES:
                                wrong = [*rows]
                                wrong[index] = dict(rows[index], type=kind)
                                # Auto has its own rule for a SYSTEM row in a chunk without quotes (#3214).
                                expected = (mode, kind, index) == ("auto", "SYSTEM", 3)
                                self.assertEqual(expected, pq.is_completed_prefix_matching(
                                    wrong, chunks, 2, auto_quote_roles=worker.get_segment_auto_quote_policy(params),
                                    segment_controls=params, quote_resolutions=worker.get_step1_quote_resolutions(chunks, params),
                                    resolutions=["clean", "quote_presegmented"], segment_chunk_counts=counts), wrong[index])

    def test_saved_auto_policies_keep_the_old_reading(self):
        policies = {value for module in PASS_QUALITY_FAMILY for name, value in vars(module).items()
                    if name.endswith("_AUTO_QUOTE_ROLES") and isinstance(value, str)}
        self.assertGreaterEqual(len(policies), 26)
        text = "He asked her “Ready?”"
        for options in (*(dict(auto_quote_roles=policy, earlier_reading=False) for policy in sorted(policies)),
                        dict(auto_quote_roles=True, earlier_reading=True)):
            with self.subTest(options=options):
                analysis = next(pq.iter_chunk_quote_analyses([text], **options))
                self.assertEqual([(13, 20, "NARRATOR")], analysis.get("auto_quote_spans"))
        for policy in policies - {"mixed_v1"}:  # The legacy policy has a reader of its own.
            with self.subTest(policy=policy):
                self.assertEqual("NARRATOR", _get_grounded_auto_quote_role("He asked her ", "Ready?", "", False, policy))


if __name__ == "__main__":
    unittest.main()
