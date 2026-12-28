"""European quotation direction, source offsets and reporting clauses."""
import unittest

import aisha_dash_dialogue
import dialogue_spans as ds
import pass_quality as pq
from tests.refactor_patch_helpers import patch_family


class EuropeanDialogueTests(unittest.TestCase):
    def test_inverted_reporting_subjects_in_dash_and_quote_readers(self):
        for tag in ("sagte der Vater.", "sagte die Mutter.", "sagte ich.", "powiedział ojciec.",
                    "mówiła.", "сказал отец.", "sagte der alte Mann.", "sagte die Alte.",
                    "сказал старик.", "сказал я.", "powiedział stary ojciec.", "rzekł ojciec.",
                    "disse o pai.", "respondeu a mãe.", "dijo So.", "said Tom.", "said her mother."):
            with self.subTest(tag=tag):
                self.assertTrue(ds.is_quote_reporting_tag(tag))
                self.check_line(f"— Ah, {tag}", [("SPOKEN", "Ah,"), ("NARRATOR", tag)])
        for clause in ("sagte der.", "sagte die Wahrheit.", "sagte ich dasselbe.", "ich sagte.",
                       "powiedział prawdę.", "сказал правду.", "сказал я правду.", "sagte die alte Wahrheit.",
                       "powiedział całą prawdę.", "disse o segredo.", "o dijo.", "said it.", "called me.",
                       "said so.", "says hello.", "demands it."):
            with self.subTest(clause=clause):
                self.assertFalse(ds.is_quote_reporting_tag(clause))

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
                ("она сказала", "я сказал"), ("сказал он", "сказал"), ("сказал Иван", "сказал я правду"),
                ("ответил он", "Я сказал"), ("он ответил", "как Иван сказал"),
                ("он спросил", "он сказал что придёт"), ("sie fragte", "ich fragte"),
                ("sagte ich", "ich sagte"), ("on powiedział", "powiedziałem"),
                ("ona zapytała", "powiedział że tak")):
            with self.subTest(tag=tag, clause=clause):
                line = f"— Ah, {clause}."
                parts, _ = ds.split_dash_line(line, 1, len(line))
                self.assertEqual([("SPOKEN", 2, len(line))], parts)
                self.check_line(f"— Ah, {tag}.", [("SPOKEN", "Ah,"), ("NARRATOR", tag + ".")])

    def test_dash_tag_comma_tail_is_unverified_narration(self):
        from three_pass_generate import quote_regions_decision

        for speech, tag, tail in (
                ("Sono io!", "rispose il burattino,", "ridendo."),
                ("¡Soy yo!", "respondió el muñeco,", "riendo."),
                ("C'est moi !", "répondit le pantin,", "en riant."),
                ("Ja", "sagte er,", "lachend."), ("Tak", "powiedział Jan,", "śmiejąc się.")):
            with self.subTest(tag=tag):
                line = f"— {speech} —{tag} {tail}"
                parts, ambiguous = ds.split_dash_line(line, 1, len(line))
                self.assertEqual([("SPOKEN", speech), ("NARRATOR", f"{tag} {tail}")],
                                 [(kind, line[a:b]) for kind, a, b in parts])
                self.assertTrue(ambiguous)
                self.assertEqual([(line.index(tail), len(line))], ds.dash_line_unverified_tails(line))
                analysis = pq.analyze_outer_quote_regions(line, auto_quote_roles=True)
                self.assertEqual((None, None), quote_regions_decision("auto", line, analysis))
                rows, resolution = quote_regions_decision("quotes", line, analysis)
                self.assertEqual("quote_forced", resolution)
                self.assertEqual([speech], [r["text"] for r in rows if r["type"] == "SPOKEN"])

        line = "— Sì — disse Marco,"
        self.assertTrue(ds.split_dash_line(line, 1, len(line))[1])

    def test_dash_tag_comma_waits_for_next_dash(self):
        self.check_line("– Ja – sagte er, lachend – komm mit.",
                        [("SPOKEN", "Ja"), ("NARRATOR", "sagte er, lachend"), ("SPOKEN", "komm mit.")])
        self.check_line("— Sì — rispose Luca, ridendo, e si alzò.\xa0—\u202fVieni.",
                        [("SPOKEN", "Sì"), ("NARRATOR", "rispose Luca, ridendo, e si alzò."),
                         ("SPOKEN", "Vieni.")])
        self.check_line("— Я не понимаю,\xa0— сказал он тихо,\xa0— что же ты хочешь?",
                        [("SPOKEN", "Я не понимаю,"), ("NARRATOR", "сказал он тихо,"),
                         ("SPOKEN", "что же ты хочешь?")])
        self.check_line("— Sí —dijo Juan, sonriendo—. Vamos.",
                        [("SPOKEN", "Sí"), ("NARRATOR", "dijo Juan, sonriendo"), ("SPOKEN", "Vamos.")])
        self.check_line("— Oui, répondit-il,\xa0je viens demain.",
                        [("SPOKEN", "Oui,"), ("NARRATOR", "répondit-il,"), ("SPOKEN", "je viens demain.")])

    def test_gate_without_analysis_protects_each_split_opening(self):
        line = "— Non lo so — disse Marco —, forse domani."
        wrong = [{"type": "NARRATOR", "text": "Non lo so disse Marco, forse domani."}]
        gold = [{"type": "SPOKEN", "text": "Non lo"}, {"type": "SPOKEN", "text": "so"},
                {"type": "NARRATOR", "text": "disse Marco"}, {"type": "SPOKEN", "text": "forse domani."}]
        for prefix in ("", "— Oui, dit Luc.\n"):
            with self.subTest(prefix=prefix):
                rows = ([{"type": "SPOKEN", "text": "Oui,"}, {"type": "NARRATOR", "text": "dit Luc."}]
                        if prefix else [])
                report = pq.validate_segment_quality(prefix + line, rows + wrong)
                self.assertFalse(report["passed"])
                self.assertIn("quote_region_misclassified", [f["code"] for f in report["findings"]])
                self.assertTrue(pq.validate_segment_quality(prefix + line, rows + gold)["passed"])

    def test_ellipsis_starts_speech_after_a_breadcrumb(self):
        for dots in ("…", "..."):
            with self.subTest(dots=dots):
                text = f"Menu » Chapitre\n«{dots}Oui», dit-il. «{dots}Non», dit-elle."
                self.assertEqual(("«", "»"), ds.get_guillemet_direction(text))
                self.assertEqual(0, ds._count_guillemet_shapes(text, "»", "«"))
                self.assertEqual(4, ds._count_guillemet_shapes(text, "«", "»"))
                self.assertEqual([dots + "Oui", dots + "Non"],
                                 [text[a:b] for a, b in ds.spoken_spans(text, "paired_quotes")])
        self.assertEqual(("«", "»"), ds.get_guillemet_direction("Menu » Chapitre\n« … Oui », dit-il."))
        self.assertEqual(("»", "«"), ds.get_guillemet_direction("Menü « Kapitel\n»…Ja«, sagte er."))

    def test_guillemet_votes_distinguish_padding_and_punctuation(self):
        # A lone comma is not speech, while a lone ellipsis reply is speech (#3908).
        self.assertEqual(0, ds._count_guillemet_shapes("Voir « , » ici.", "«", "»"))
        self.assertEqual(1, ds._count_guillemet_shapes("Voir « … » ici.", "«", "»"))
        self.assertEqual(1, ds._count_guillemet_shapes("\xa0« Bonjour", "«", "»"))
        self.assertEqual(1, ds._count_guillemet_shapes("Fin », dit-il.", "«", "»"))

    def test_horizontal_spaces_in_turns_abbreviations_and_measurements(self):
        for pad in (" ", "\t", "\xa0", "\u202f"):
            with self.subTest(pad=pad):
                text = f"Il se tut un moment.{pad}—{pad}Bonjour,{pad}—{pad}dit Paul en riant."
                self.assertEqual([(23, 31)], ds.get_interior_dash_ambiguities(text, "dash_lines"))
                self.check_line(f"— Oui, dit M{pad}. Homais,{pad}je viens.",
                                [("SPOKEN", "Oui,"), ("NARRATOR", f"dit M{pad}. Homais,"),
                                 ("SPOKEN", "je viens.")])
                self.assertTrue(ds.is_measurement_continuation(f'6"{pad}by{pad}8"', 1))
                self.assertFalse(ds.is_measurement_continuation(f'6"{pad}and{pad}8 people', 1))

    def test_weak_dash_space_and_continuation_offsets(self):
        text = "Fin.\xa0\n\u202f--Bonjour tout le monde !\n\xa0Voici Luc."
        self.assertEqual(["Bonjour tout le monde !"], [m.group(1) for m in ds._weak_dash_evidence(text)])
        self.assertEqual([(text.index("Voici"), len(text))], ds._weak_dash_continuation_ranges(text))
        self.assertFalse(ds._has_weak_dash_speech_opener("\xa0--\xa0", 0, 4))

    def test_crlf_and_inverted_russian_tag(self):
        line = "— Да, громко сказал Иван.\r\n— Нет."
        self.assertEqual([("SPOKEN", 2, 5), ("NARRATOR", 6, line.index("\r"))],
                         ds.split_dash_line(line, 1, line.index("\n"))[0])

    def test_padded_earlier_speaker_controls_continuation(self):
        for name, expected in (("Paul", {0: "PAUL"}), ("Jean", {})):
            source = f"«\xa0Oui,\xa0» said {name}. «Non,» said Paul. «Demain.»"
            row = {"type": "SPOKEN", "text": "Demain."}
            self.assertEqual(({}, expected), pq.get_attribution_tag_proofs([row], source, {"PAUL", "JEAN"}))

    def test_italian_conjunction_and_first_person_are_speech(self):
        line = "— Sì, ma Luca disse."
        self.assertEqual([("SPOKEN", 2, len(line))], ds.split_dash_line(line, 1, len(line))[0])
        # Even if a later table adds the first-person form, the guard must veto it.
        with patch_family([aisha_dash_dialogue, ds], "_dash_tag_verb", return_value=(0, 1)):
            self.assertEqual(ds._DASH_NOT_TAG, ds._get_dash_tag_verdict("dissi.", 0, 6, ","))

    def test_auto_defers_padded_guillemet_before_dash_line_tag(self):
        from three_pass_generate import quote_regions_decision

        for pad in (" ", "\xa0", "\u202f"):
            with self.subTest(pad=pad):
                text = ("— Bonjour, dit Luc.\n— Salut, répondit Anne.\n"
                        f"— Il a lu «{pad}Germinal{pad}», ajouta Luc.\n— Vraiment ? demanda Anne.")
                analysis = pq.analyze_outer_quote_regions(text, auto_quote_roles=True)
                self.assertEqual((None, None, "auto_quote_unverified"),
                                 quote_regions_decision("auto", text, analysis, with_reason=True))
                plain = pq.analyze_outer_quote_regions(text, auto_quote_roles=False)
                self.assertEqual((None, None), quote_regions_decision("lexical", text, plain))
                self.assertEqual("quote_forced", quote_regions_decision("quotes", text, plain)[1])
                self.assertTrue(plain.get("unverified_quote_split"))
                wrong = pq.validate_segment_quality(text, plain["regions"], quote_analysis=analysis)
                self.assertFalse(wrong["passed"])
                self.assertIn("quote_region_misclassified", [f["code"] for f in wrong["findings"]])

        for text in ("— Il a lu «Le livre», ajouta Luc.", "— Il a lu « Le livre ».",
                     "— Tu as vu « Le Monde » ce matin ?", "Il a lu « Le livre », ajouta Luc.",
                     "— Il a lu « Le livre » avant de sortir.", "— Oui.\nElle a lu « Le livre ».",
                     "— Oui.\nIl a dit “Bonjour.”", "-- Il a lu « Le livre »."):
            with self.subTest(text=text):
                analysis = pq.analyze_outer_quote_regions(text, auto_quote_roles=True)
                _, decision, why = quote_regions_decision("auto", text, analysis, with_reason=True)
                # The dash guard must not fire. A guillemet title goes to the
                # model as an undecided quote role instead (#3076).
                if "“" in text:
                    self.assertEqual("quote_presegmented", decision)
                else:
                    self.assertEqual("auto_quote_role_undecided", why)

    def test_padded_title_guard_needs_one_top_level_title_after_speech(self):
        from three_pass_generate import quote_regions_decision

        title = "Il a lu « Le livre », dit Luc."
        for text, reason in (
                ("— " + title + "\n« Salut ! »", "auto_quote_role_undecided"),
                ("“Elle demanda :\n— " + title + "”", "no_quote_boundaries"),
                ("— Lis« Le livre », dit Luc.", "auto_quote_role_undecided"),
                # A stray » makes the counts unequal, so the title guard
                # must not certify the dash line.
                ("» Avant.\n— " + title, "auto_quote_unverified"),
                # A weak dash needs both the book convention and weak-dash
                # evidence. The chunk reader has no book convention.
                ("-- " + title, "auto_quote_role_undecided")):
            with self.subTest(text=text):
                analysis = pq.analyze_outer_quote_regions(text, auto_quote_roles=True)
                self.assertFalse(analysis.get("unverified_dash"))
                self.assertEqual((None, None, reason),
                                 quote_regions_decision("auto", text, analysis, with_reason=True))

    def test_a_wrap_without_a_tag_split_keeps_the_automatic_decision(self):
        from three_pass_generate import quote_regions_decision

        text = "— Vorrei\ntornare a casa."
        analysis = pq.analyze_outer_quote_regions(text)
        self.assertFalse(analysis.get("unverified_quote_split"))
        self.assertEqual("quote_presegmented", quote_regions_decision("auto", text, analysis)[1])

    def test_unverified_prefixes_exclude_verified_and_empty_openings(self):
        text = "— Ah — dit Luc.\n— Non — peut-être.\n— — Elle sort."
        self.assertEqual(["Ah", "Non"], ds.dash_line_opening_prefixes(text))
        self.assertEqual(["Non"], ds.dash_line_unverified_prefixes(text))

    def test_only_a_single_manner_adverb_can_precede_the_inverted_tag(self):
        self.check_line("— Да, тихо сказал он.", [("SPOKEN", "Да,"), ("NARRATOR", "тихо сказал он.")])
        line = "— Да, очень тихо сказал он."
        parts, ambiguous = ds.split_dash_line(line, 1, len(line))
        self.assertTrue(ambiguous)
        self.assertEqual([("SPOKEN", line[2:])], [(kind, line[a:b]) for kind, a, b in parts])

    def test_a_dash_joining_two_words_does_not_close_a_comma_tag(self):
        from three_pass_generate import quote_regions_decision

        for text in ("— Sì — disse Marco, nato nel 1830–1840.",
                     "— Sì — disse Marco, guardando la strada Milano–Roma.",
                     "— Да, — сказал он, глядя на карту Москва–Петербург."):
            with self.subTest(text=text):
                analysis = pq.analyze_outer_quote_regions(text, auto_quote_roles=True)
                self.assertEqual((None, None), quote_regions_decision("auto", text, analysis))
        text = "—Hola —dijo Ana, mirando a Juan—. Vamos."
        analysis = pq.analyze_outer_quote_regions(text, auto_quote_roles=True)
        rows, why = quote_regions_decision("auto", text, analysis)
        self.assertEqual("quote_presegmented", why)
        self.assertEqual([("SPOKEN", "Hola"), ("NARRATOR", "dijo Ana, mirando a Juan"), ("SPOKEN", "Vamos.")],
                         [(row["type"], row["text"]) for row in rows])

    def test_wrapped_speech_is_not_certified_by_a_dash_tag(self):
        from three_pass_generate import quote_regions_decision

        for text in ("— Sí —dijo Juan, sonriendo—, pero no\nquiero ir.",
                     "— Sì — disse Marco — vorrei\n\xa0tornare a casa.",
                     "— Sì — disse Marco.\n\n— Io voglio\r\ntornare a casa.",
                     "— No —dijo Ana, pensativa—;\nno quiero ir.",
                     # Speech that runs on past a blank line after a comma.
                     "— Sì — disse Marco — ricordo la canzone,\n\ncantata sotto la pioggia,\n\ne non la scordo.\n",
                     # A wrap at a sentence end in a blank-line paragraph book.
                     "Il burattino guardò Luca.\n\n— Vuoi saperlo? — replicò Luca. — Non te lo dico.\n"
                     "Lo sai già, vero?\n\nPoi se ne andò.\n",
                     "Он посмотрел на Луку.\n\n— Хочешь знать? — сказал Лука. — Не скажу.\n"
                     "Ты и так знаешь, правда?\n\nПотом он ушёл.\n"):
            with self.subTest(text=text):
                analysis = pq.analyze_outer_quote_regions(text)
                self.assertTrue(analysis.get("unverified_quote_split"))
                for mode in ("auto", "lexical"):
                    self.assertEqual((None, None), quote_regions_decision(mode, text, analysis))
                self.assertEqual("quote_forced", quote_regions_decision("quotes", text, analysis)[1])

        for tail in ("domani.\nLuca uscì.", "domani\n\nLuca uscì.", "domani\n— Certo."):
            text = "— Sì — disse Marco — " + tail
            analysis = pq.analyze_outer_quote_regions(text)
            self.assertEqual("quote_presegmented", quote_regions_decision("auto", text, analysis)[1])
