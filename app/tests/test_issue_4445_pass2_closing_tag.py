"""A split needs every word back to the opener before a closing tag can count."""
import json
import unittest

from pass_quality import (
    get_attribution_tag_evidence,
    get_attribution_tag_proofs,
    get_preceding_entries,
    split_outer_quote_regions,
    validate_attribution,
)


def spoken(text):
    return {"type": "SPOKEN", "text": text}


CAST = {"MARA", "TOM"}
SOURCE = "“Hey, look under the stone,” Mara whispered."
ROWS = [spoken(word) for word in ("Hey,", "look", "under the stone,")]


class ClosingTagTests(unittest.TestCase):
    def test_a_shorter_batch_cannot_supply_the_missing_prefix(self):
        saved = json.loads(json.dumps(ROWS))
        self.assertEqual({0: "MARA", 1: "MARA", 2: "MARA"}, get_attribution_tag_evidence(saved, SOURCE, CAST))
        lead = {"type": "NARRATOR", "text": "Night fell. " * 30}
        self.assertEqual({1: "MARA", 2: "MARA", 3: "MARA"},
                         get_attribution_tag_evidence([lead, *saved], lead["text"] + SOURCE, CAST))
        self.assertEqual({1: "MARA"}, get_attribution_tag_evidence(
            [lead, spoken("Hey, look under the stone,")], lead["text"] + SOURCE, CAST))
        self.assertEqual([None, *ROWS[:-1]], get_preceding_entries(ROWS, range(len(ROWS))))
        self.assertEqual({}, get_attribution_tag_evidence(ROWS[1:], SOURCE, CAST))
        self.assertEqual({}, get_attribution_tag_evidence(ROWS[-1:], SOURCE, CAST, None, [ROWS[1]]))
        whole_prefix = spoken("Hey, look")
        self.assertEqual({0: "MARA"}, get_attribution_tag_evidence(ROWS[-1:], SOURCE, CAST, None, [whole_prefix]))
        self.assertEqual({0: "MARA", 1: "MARA"},
                         get_attribution_tag_evidence([whole_prefix, ROWS[-1]], SOURCE, CAST))
        repeated = "“Hey,” " + SOURCE
        self.assertEqual({0: "MARA", 1: "MARA"},
                         get_attribution_tag_evidence([whole_prefix, ROWS[-1]], repeated, CAST))
        self.assertEqual({}, get_attribution_tag_evidence([*ROWS[1:], ROWS[0]], SOURCE, CAST))

    def test_step_one_omits_the_opening_mark_at_each_new_paragraph(self):
        for gap in ("\n\n", "\r\n \r\n", "\u2029"):
            source = f"“Hey,{gap}“look{gap}“under the stone,” Mara whispered."
            with self.subTest(gap=gap):
                rows = split_outer_quote_regions(source)
                self.assertEqual(ROWS, rows[:-1])
                self.assertEqual({0: "MARA", 1: "MARA", 2: "MARA"}, get_attribution_tag_evidence(rows, source, CAST))
                self.assertEqual({}, get_attribution_tag_evidence(rows[1:], source, CAST))
                self.assertEqual({0: "MARA", 1: "MARA", 2: "MARA"},
                                 get_attribution_tag_evidence(rows, "It grew dark. " + source, CAST))

    def test_only_the_last_row_has_the_direct_proof_at_every_batch_cut(self):
        for source, pieces in (
            ('"I must go," Mara whispered.', ("I", "must", "go,")),
            ("“I must go,” Mara whispered.", ("I", "must", "go,")),
            (SOURCE, ("Hey,", "look", "under the stone,")),
            (SOURCE, ("Hey,", "look", "under", "the", "stone,")),
            ('"Hey,  look\tunder the stone," said Mara.', ("Hey,", "look", "under", "the stone,")),
            ("“Hey, lo\u00adok under the sto\u2060ne,” Mara whispered.", ("Hey,", "look", "under the stone,")),
            ("“Hey,\n\n“look under the stone,” Mara whispered.", ("Hey,", "look", "under the stone,")),
            ('"Hey,\r\n\r\n"look\r\n\r\n"under the stone," Mara whispered.', ("Hey,", "look", "under", "the stone,")),
        ):
            rows = list(map(spoken, pieces))
            with self.subTest(source=source, pieces=pieces):
                proofs, continuations = get_attribution_tag_proofs(rows, source, CAST)
                self.assertEqual({}, continuations)
                self.assertEqual([len(rows) - 1], list(proofs))
                proof = proofs[len(rows) - 1]
                self.assertEqual("MARA", proof["speaker"])
                self.assertEqual(0, proof["opener_offset"])
                self.assertEqual(source.rindex(",") + 1, proof["closing_offset"])
                self.assertEqual([source.index(pieces[-1].split()[0]), proof["closing_offset"]], proof["quote_bounds"])
                self.assertEqual("Mara", source[slice(*proof["name_bounds"])])
                for cut in range(1, len(rows)):
                    preceding = get_preceding_entries(rows, range(cut, len(rows)))
                    self.assertEqual(({len(rows) - cut - 1: proof}, {}),
                                     get_attribution_tag_proofs(rows[cut:], source, CAST, None, iter(preceding)))

    def test_a_batch_that_holds_only_the_end_of_the_tagged_quote_is_checked(self):
        source = "“No.” Tom said. " + SOURCE
        rows = [spoken("No."), {"type": "NARRATOR", "text": "Tom said."}, *ROWS]
        batch = [rows[0], rows[-1]]
        previous = get_preceding_entries(rows, [0, 4])
        self.assertEqual({0: "TOM", 1: "MARA"}, get_attribution_tag_evidence(batch, source, CAST, None, previous))
        for speaker in CAST:
            report = validate_attribution(batch, [{"n": 0, "speaker": "TOM"}, {"n": 1, "speaker": speaker}],
                                          source, CAST, preceding_entries=previous)
            self.assertEqual(speaker == "MARA", report["passed"])
            if speaker == "TOM":
                self.assertEqual(["speaker_contradicts_source_tag"], [f["code"] for f in report["findings"]])

    def test_no_proof_across_a_gap_or_a_damaged_row(self):
        # A bad suffix must not hide a later, independently tagged quote.
        source = SOURCE + " “Run,” Tom cried."
        self.assertEqual({1: "TOM"}, get_attribution_tag_evidence([ROWS[-1], spoken("Run,")], source, CAST))
        self.assertEqual({}, get_attribution_tag_evidence(ROWS[:2], "““look” Mara whispered.", CAST))
        self.assertEqual({}, get_attribution_tag_evidence([ROWS[0], spoken(SOURCE[:SOURCE.index("”")])],
                                                          SOURCE, CAST))
        damaged = [{"type": None, "text": "Hey, look"}, ROWS[-1]]
        self.assertEqual({}, get_attribution_tag_evidence(ROWS[-1:], SOURCE, CAST, None,
                                                         get_preceding_entries(damaged, [1])))
        for prefix in ([], ROWS[1:2], ROWS[:1], [*reversed(ROWS[:2])],
                       [spoken("Hey,"), spoken("lo"), spoken("ok")],
                       [spoken("Hey,"), spoken("extra"), spoken("look")],
                       [spoken("Hey,"), {"type": "NARRATOR", "text": "Tom said."}, spoken("look")]):
            rows = [*prefix, ROWS[-1]]
            with self.subTest(prefix=prefix):
                self.assertEqual({}, get_attribution_tag_evidence(rows, SOURCE, CAST))
        for bad in (None, "Hey,", {}, {"type": "NARRATOR", "text": "Hey,"}, spoken(""), spoken(None),
                    spoken("  "), spoken(42), spoken("hey,"), spoken("Hey"), spoken("Well, Hey,")):
            previous = get_preceding_entries([bad, *ROWS[1:]], [2])
            with self.subTest(first=bad):
                self.assertEqual({}, get_attribution_tag_evidence(ROWS[-1:], SOURCE, CAST, None, previous))

    def test_only_the_same_quote_and_a_direct_closing_tag_count(self):
        echo = [spoken("Go"), spoken("Go"), spoken("now,")]
        self.assertEqual({}, get_attribution_tag_evidence(echo, "“Go” “Go Go now,” Mara whispered.", CAST))
        for source in (
            "Mara whispered, “Hey, look under the stone,”",
            "“Hey, look under the stone,” Mara nodded.",
            "“Hey, look under the stone,”\n\nMara whispered.",
            "“Hey, look under the stone,” she whispered.",
            "“Hey, look under the stone,” “Wait,” Mara whispered.",
            "“Hey, look under the stone,” Tom said. “Hey, look under the stone,” Mara whispered.",
            "“Hey, “look under the stone,” Mara whispered.",
            "“Hey,” “Hey, look under the stone,” Mara whispered.",
            "“Hey, look” “Hey, look under the stone,” Mara whispered.",
            "“No.” “Hey,” “Hey, look under the stone,” Mara whispered.",
            "“Wait.” “No.” “Hey,” “Hey, look under the stone,” Mara whispered.",
        ):
            with self.subTest(source=source):
                self.assertEqual(({}, {}), get_attribution_tag_proofs(ROWS, source, CAST))

    def test_an_adjacent_speech_can_have_its_own_speaker(self):
        whole = {0: "MARA", 1: "MARA", 2: "MARA"}
        self.assertEqual(whole, get_attribution_tag_evidence(ROWS, "“Hey” " + SOURCE, CAST))
        self.assertEqual(whole, get_attribution_tag_evidence(ROWS, SOURCE + " “Hey, look”", CAST))
        self.assertEqual(whole, get_attribution_tag_evidence(ROWS, "“Hey,”—" + SOURCE, CAST))
        for gap in (" ", "\n\n", " Tom whispered. "):
            source = f"“Wait!”{gap}{SOURCE}"
            rows = [spoken("Wait!"), *ROWS]
            with self.subTest(gap=gap):
                # The adjacent speech never takes the speaker of the split one.
                expected = {1: "MARA", 2: "MARA", 3: "MARA", **({0: "TOM"} if "Tom" in gap else {})}
                self.assertEqual(expected, get_attribution_tag_evidence(rows, source, CAST))

    def test_a_speaker_change_cannot_supply_a_missing_opening_row(self):
        source = "“Hey,” Tom whispered. “Hey, look under the stone,” Mara whispered."
        rows = [spoken("Hey,"), {"type": "NARRATOR", "text": "Tom whispered."}, *ROWS[1:]]
        self.assertEqual([rows[0], rows[1], rows[2]], get_preceding_entries(rows, [1, 2, 3]))
        self.assertEqual({}, get_attribution_tag_evidence(rows, source, CAST))
        batch = [rows[0], *rows[2:]]
        self.assertEqual({}, get_attribution_tag_evidence(batch, source, CAST, None,
                                                         get_preceding_entries(rows, [0, 2, 3])))
        self.assertEqual({2: "MARA", 3: "MARA", 4: "MARA"},
                         get_attribution_tag_evidence([*rows[:2], *ROWS], source, CAST))
