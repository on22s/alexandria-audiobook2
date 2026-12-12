"""European quotation direction, source offsets and reporting clauses."""
import unittest

import dialogue_spans as ds
import pass_quality as pq


class EuropeanDialogueTests(unittest.TestCase):
    def check_line(self, line, expected):
        parts, ambiguous = ds.split_dash_line(line, 1, len(line))
        self.assertEqual(expected, [(kind, line[a:b]) for kind, a, b in parts])
        self.assertFalse(ambiguous)
        self.assertEqual([value for kind, value in expected if kind == "SPOKEN"],
                         [line[a:b] for a, b in ds.spoken_spans(line, "dash_lines")])
        analysis = pq.analyze_outer_quote_regions(line)
        self.assertFalse(analysis.get("unverified_dash"))
        self.assertEqual(expected, [(r["type"], r["text"]) for r in analysis["regions"]])

    def test_padded_guillemets_before_punctuation(self):
        for pad in (" ", "\xa0", "\u202f"):
            for mark in ".,;:!?…":
                with self.subTest(pad=pad, mark=mark):
                    text = f"Il dit : «{pad}Bonjour{pad}»{mark} Puis : «{pad}Salut{pad}»."
                    self.assertEqual(("«", "»"), ds.get_guillemet_direction(text))
                    self.assertEqual(["Bonjour", "Salut"], [
                        text[a:b] for a, b in ds.spoken_spans(text, "paired_quotes")])
                    self.assertEqual(["Bonjour", "Salut"], [
                        r["text"] for r in pq.analyze_outer_quote_regions(text)["regions"]
                        if r["type"] == "SPOKEN"])
                    self.assertEqual(0, ds._count_guillemet_shapes(f"»{mark}", "»", "«"))
        self.assertEqual(("»", "«"), ds.get_guillemet_direction("Er rief »Hallo!«, dann »Ja!«."))

    def test_padded_pairs_outvote_a_breadcrumb(self):
        text = "Menu » Chapitre\nVoir « Bonjour » et « Salut » ici."
        self.assertEqual(("«", "»"), ds.get_guillemet_direction(text))
        self.assertEqual(("»", "«"), ds.get_guillemet_direction("Menu « Kapitel\nEr sagte »Ja«."))

    def test_horizontal_dash_spacing_and_line_boundaries(self):
        for pad in (" ", "\t", "\xa0", "\u202f"):
            with self.subTest(pad=pad):
                book = "\n".join(f"—{pad}Bonjour {i}, dit Paul." for i in range(6))
                self.assertEqual("dash_lines", ds.detect_convention(book))
                self.assertEqual([f"Bonjour {i}," for i in range(6)],
                                 [book[a:b] for a, b in ds.spoken_spans(book)])
                self.assertEqual(12, len(pq.analyze_outer_quote_regions(book)["regions"]))
                indented = f"{pad}—{pad}Salut, dit Paul."
                self.assertTrue(ds.has_strong_dash_line(indented))
                regions = pq.analyze_outer_quote_regions(indented)["regions"]
                self.assertEqual(["Salut,", "dit Paul."], [r["text"] for r in regions])
                self.assertFalse(ds.DASH_LINE.search(f"—{pad}\nProse."))
                self.check_line(f"—{pad}Viens ici{pad}—{pad}cria Luc{pad}—,{pad}vite.{pad}",
                                [("SPOKEN", "Viens ici"), ("NARRATOR", "cria Luc"),
                                 ("SPOKEN", "vite.")])
                self.check_line(f"–{pad}Oui,{pad}dit Luc,{pad}demain.",
                                [("SPOKEN", "Oui,"), ("NARRATOR", "dit Luc,"),
                                 ("SPOKEN", "demain.")])
                self.check_line(f"—{pad}Oui.", [("SPOKEN", "Oui.")])

    def test_padding_preserves_proof_offsets(self):
        for pad in (" ", "\t", "\xa0", "\u202f"):
            with self.subTest(pad=pad):
                source = f"«{pad}Bonjour,{pad}» said Paul."
                row = {"type": "SPOKEN", "text": "Bonjour,"}
                proofs, _ = pq.get_attribution_tag_proofs([row], source, {"PAUL"})
                self.assertIn(0, proofs)
                self.assertEqual("PAUL", proofs[0]["speaker"])
                self.assertEqual([2, 10], proofs[0]["quote_bounds"])
                self.assertEqual(11, proofs[0]["closing_offset"])
                self.assertEqual({}, pq.get_attribution_tag_proofs([row], source * 2, {"PAUL"})[0])

    def test_comma_tags_and_truthful_gate(self):
        for speech, tag in (("Arrivo subito,", "rispose Lucia."), ("Ti aspetto,", "aggiunse Paolo."),
                            ("Bom dia,", "disse João."), ("Olá,", "falou Maria."),
                            ("Tak,", "powiedziała Ewa."), ("Ja,", "sagte Anna."),
                            ("Да,", "ответила Мария.")):
            with self.subTest(tag=tag):
                line = f"— {speech} {tag}"
                self.check_line(line, [("SPOKEN", speech), ("NARRATOR", tag)])
                analysis = pq.analyze_outer_quote_regions(line)
                gold = [{"type": "SPOKEN", "text": speech}, {"type": "NARRATOR", "text": tag}]
                self.assertTrue(pq.validate_segment_quality(line, gold, quote_analysis=analysis)["passed"])
                wrong = [{"type": "SPOKEN", "text": line[2:]}]
                self.assertFalse(pq.validate_segment_quality(line, wrong, quote_analysis=analysis)["passed"])

    def test_interrupted_speech_and_enclitics(self):
        for tag in ("disse Marco", "chiese Lucia", "respondeu-lhe Inês", "perguntou-lhes João",
                    "disse ela", "сказал он", "тихо сказал Алексей", "fragte sie", "odparł Jan",
                    "répondit-elle", "dijo Ana"):
            with self.subTest(tag=tag):
                self.check_line(f"— Ah — {tag} —, oh.",
                                [("SPOKEN", "Ah"), ("NARRATOR", tag), ("SPOKEN", "oh.")])
        self.check_line("— Привет!\xa0— воскликнула Ольга.\xa0—\u202fКак я рада!",
                        [("SPOKEN", "Привет!"), ("NARRATOR", "воскликнула Ольга."),
                         ("SPOKEN", "Как я рада!")])

    def test_pronouns_and_clitics_do_not_license_speech_clauses(self):
        for tag, clause in (
                ("lui rispose", "io risposi"), ("disse lui", "disse io"),
                ("lei disse", "mi disse che veniva"), ("disse Luca", "disse Luca che sì"),
                ("gli disse Marco", "come disse Marco"), ("mi disse Carlo", "io dissi"),
                ("ele falou", "eu disse"), ("falou Maria", "falou Maria tudo"),
                ("lhe respondeu João", "disse-lhe eu"), ("respondeu-lhes ela", "falou que sim"),
                ("она сказала", "я сказал"), ("сказал он", "сказал"), ("сказал Иван", "сказал я"),
                ("ответил он", "Я сказал"), ("он ответил", "как Иван сказал"),
                ("он спросил", "он сказал что придёт"), ("sie fragte", "ich fragte"),
                ("er sagte", "sagte ich"), ("on powiedział", "powiedziałem"),
                ("ona zapytała", "powiedział że tak")):
            with self.subTest(tag=tag, clause=clause):
                line = f"— Ah, {clause}."
                parts, _ = ds.split_dash_line(line, 1, len(line))
                self.assertEqual([("SPOKEN", 2, len(line))], parts)
                self.check_line(f"— Ah, {tag}.", [("SPOKEN", "Ah,"), ("NARRATOR", tag + ".")])
