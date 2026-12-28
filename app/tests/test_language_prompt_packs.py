"""Tests for opt-in per-language prompt packs (#3406 Item #2, PR B)."""

from __future__ import annotations

from dataclasses import replace
import json
import os
import re
import sys
import tempfile
from types import SimpleNamespace
from typing import get_args
import unittest
from unittest.mock import MagicMock, patch

from hypothesis import example as hyp_example, given, strategies as st

from tests import hypothesis_profile
import attribution_prompt_variants as apv
import config_settings
import default_prompts
from experimental_prompts import PromptTemplateBraceError, validate_prompt_template_braces
import generate_personas as gp
from generate_script import LLMGenParams
import language_prompt_packs as lpp
from pass_quality import validate_segment_for_controls, validate_segment_quality
import persona_prompts
from pydantic import ValidationError
from quotation_style import BookMarks, get_plain_copy
import review_prompts
import review_script as rs
from tests.test_review_directional_proof import ProofHarness
import three_pass_generate as tp
import three_pass_run_spec as run_spec
from tests.refactor_patch_helpers import patch_family
from tests.three_pass_family import THREE_PASS_FAMILY

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ROOT = os.path.dirname(HERE)

# Synthetic, copyright-free passages covering all 11 supported languages.
SAMPLES = {
    "en": (
        "She paused beside the gate and listened to the rain on the roof. "
        "“We should leave before the last train departs,” Mara said quietly, "
        "but Tomas only shook his head and asked whether the road was clear. "
        "He thought they were safer inside the station for another hour."
    ),
    "it": (
        "Elena si fermò vicino alla porta e ascoltò la pioggia sul tetto della casa. "
        "«Dobbiamo partire prima che arrivi la sera» disse Marco con calma, "
        "che non voleva restare in questo paese senza una ragione. "
        "La sua voce era bassa, ma anche gli altri hanno capito il segnale."
    ),
    "fr": (
        "Claire s'arrêta près de la porte et écouta la pluie sur les toits de la ville. "
        "«\u00a0Nous devons partir avant que le dernier train ne passe,\u00a0» dit-elle "
        "avec calme. Mais Luc répondit qu'il était plus sûr d'attendre dans la salle "
        "avec les autres pour ne pas se perdre."
    ),
    "es": (
        "Ana se detuvo junto a la puerta y escuchó la lluvia sobre el tejado de la casa. "
        "—Tenemos que salir antes de que oscurezca —dijo ella en voz baja—. "
        "Pero Mateo respondió que estaba muy oscuro para caminar por el camino "
        "con todas las maletas y preguntó qué había pensado ella."
    ),
    "de": (
        "Hanna blieb an der Tür stehen und hörte den Regen auf dem Dach der alten Halle. "
        "„Wir müssen gehen, bevor der letzte Zug fährt“, sagte Erik leise und nahm "
        "seinen Mantel. Aber sie war nicht sicher, ob der Weg über die Straße "
        "mit dem Gepäck auch sicher sein würde."
    ),
    "ru": (
        "Анна остановилась у двери и прислушалась к тихому дождю за окном дома. "
        "— Надо уходить, пока не стемнело, — сказал Иван спокойно и взял сумку. "
        "— Я не уверен, что дорога сейчас свободна, — ответила она и подумала, "
        "что лучше немного подождать у станции."
    ),
    "zh": (
        "林明停下脚步，站在门边听着外面的雨声。“我们得在天黑以前出发，”他低声说道。"
        "“可是车站那边的路还没修好，”周芳回答，心里想着或许再等一个小时会更安全。"
    ),
    "ja": (
        "健は玄関の前で立ち止まり、屋根を打つ雨の音に耳を澄ませた。"
        "「暗くなる前に出発したほうがいい」と彼は静かに言った。"
        "「でも駅までの道はまだ滑りやすい」と美咲は答え、もう少し待つべきだと思った。"
    ),
    "ko": (
        "민수는 문 앞에 멈춰 서서 지붕 위로 떨어지는 빗소리를 들었다. "
        "“어두워지기 전에 출발해야 해.” 그가 조용히 말했다. "
        "“하지만 역까지 가는 길이 아직 미끄러워.” 지수가 대답했고, "
        "‘조금 더 기다리는 편이 낫겠어.’ 그녀는 생각했다."
    ),
    "pt": (
        "Pedro parou perto da porta e ouviu a chuva no telhado da casa antiga. "
        "— Vamos embora antes que escureça — disse ele em voz baixa. "
        "Mas Ana respondeu que não estava pronto para seguir por este caminho "
        "com tanta pressa e perguntou para onde eles iriam depois."
    ),
    "pl": (
        "Anna zatrzymała się przy drzwiach i słuchała deszczu na dachu starego domu. "
        "– Wyjdźmy, zanim się całkiem ściemni – powiedziała cicho. "
        "Ale Jan odpowiedział, że nie jest pewien, czy droga przez las jest bezpieczna "
        "i tylko pomyślał, że lepiej poczekać jeszcze chwilę."
    ),
}

_GALICIAN = (
    "Na beira do río, os rapaces da vila miraban as luces das casas. "
    "Ela pensou que o ruído da auga non deixaba oír os pasos do pai. "
    "Cando chegou á porta, viu unha sombra no chan e dixo que xa era tarde. "
)
_CATALAN_CLAUSES = (
    "Les veïnes que van arribar amb les nenes van dir que les claus que "
    "buscaven eren les que havia trobat qui va sortir abans que elles. "
)
_CATALAN_PER = (
    "Era una nit de pluja i feia fred. Per primera vegada, era massa tard "
    "per tornar a casa amb els amics i massa aviat per anar a dormir. "
)
_CATALAN_INITIALS = (
    "Els homes són a la plaça. Amb presses, la dona va al mercat. "
    "Amb un cistell, ella torna a casa."
)
_NAMES_IN_PROSE = (
    ("fr", "Les clefs que les sœurs Amb et Els cherchent sont les clefs que les voisins ont cachées."),
    ("fr", "Les enfants que les Amb, les Els et les Pel connaissent sont les enfants que les voisins ont vus."),
    ("es", "El gato de Els estaba en el jardín de Amb. El tío de Pau la vio en el patio."),
    ("pt", "Na sala da casa do guia, os nomes Peirao e Xente estavam no mapa da vila."),
    ("pt", "Na sala da casa do guia, os nomes Iraq e Qatar brilhavam na margem do mapa."),
    ("es", "El padre de «Amb» vive en el barrio. El abuelo de «Els» va en el tren."),
    ("it", "Il padre di “Amb” era sotto il balcone. Il nonno di “Els” era dietro la porta."),
)

_FORBIDDEN_RULE7_RE = re.compile(
    r"(?:quoted\s+thought|thoughts?\s+inside\s+quote|mimick?(?:ed|ry)?)"
    r"[^.\n]{0,40}\b(?:in|as|are|is|stay|stays|belong|belongs)\s+NARRATOR\b",
    re.IGNORECASE,
)


class PackContractAndGateTests(unittest.TestCase):
    def test_all_eleven_codes_shipped_and_config_literal_matches(self):
        expected = ("en", "it", "fr", "es", "de", "ru", "zh", "ja", "ko", "pt", "pl")
        self.assertEqual(expected, lpp.SUPPORTED_PACK_CODES)
        self.assertEqual(expected, tuple(pack.code for pack in lpp.list_language_packs()))
        self.assertEqual(lpp.PROMPT_LANGUAGE_MODES, get_args(config_settings.PromptLanguage))
        self.assertEqual("off", config_settings.PromptConfig().prompt_language)
        with self.assertRaises(ValidationError):
            config_settings.PromptConfig(prompt_language="xx")

    def test_every_shipped_example_passes_segment_gates_verbatim(self):
        for pack in lpp.list_language_packs():
            self.assertTrue(pack.step1_examples_native, pack.code)
            self.assertTrue(pack.step1_examples_american_copy, pack.code)
            for variant, examples in (
                ("native", pack.step1_examples_native),
                ("american_copy", pack.step1_examples_american_copy),
            ):
                for idx, example in enumerate(examples, 1):
                    with self.subTest(code=pack.code, variant=variant, index=idx):
                        rows = example.as_rows()
                        plain = validate_segment_quality(example.source, rows)
                        self.assertTrue(plain["passed"], (pack.code, variant, idx, plain))
                        self.assertEqual([], plain.get("findings", []), (pack.code, variant, idx, plain))
                        literal = validate_segment_for_controls(
                            example.source, rows, literal_source_preserving=True
                        )
                        self.assertTrue(literal["passed"], (pack.code, variant, idx, literal))
                        self.assertEqual([], literal.get("findings", []), (pack.code, variant, idx, literal))

    def test_step1_example_rows_are_isolated_copies(self):
        pack = lpp.get_language_pack("fr")
        first = pack.step1_examples_native[0].as_rows()
        first[0]["text"] = "MUTATED"
        second = pack.step1_examples_native[0].as_rows()
        self.assertNotEqual("MUTATED", second[0]["text"])

    def test_standing_rule_no_pack_puts_quoted_thought_or_mimicry_in_narrator(self):
        # Validate the detector itself catches a bad wording (Rule 21).
        self.assertIsNotNone(
            _FORBIDDEN_RULE7_RE.search("Quoted thought stays NARRATOR.")
        )
        self.assertIsNotNone(
            _FORBIDDEN_RULE7_RE.search("Mimicry should be labeled as NARRATOR.")
        )
        for pack in lpp.list_language_packs():
            with self.subTest(code=pack.code):
                all_lines = (
                    pack.step1_rules_en
                    + pack.step1_rules_american_copy_en
                    + pack.step2_notes_en
                    + pack.review_notes_en
                    + pack.persona_notes_en
                )
                for line in all_lines:
                    self.assertIsNone(_FORBIDDEN_RULE7_RE.search(line), (pack.code, line))
                joined_native = " ".join(pack.step1_rules_en)
                joined_am = " ".join(pack.step1_rules_american_copy_en)
                self.assertIn("SPOKEN", joined_native)
                self.assertIn("SPOKEN", joined_am)
                self.assertRegex(joined_native.lower(), r"thought")
                self.assertRegex(joined_native.lower(), r"mimic")
                self.assertIn("English", " ".join(pack.persona_notes_en))
                self.assertIn("ref_text", " ".join(pack.persona_notes_en))

    def test_step1_prompts_stay_consistent_across_off_packs_and_auto_override(self):
        # #4256: off and all 11 language packs (native and American-copy) keep
        # unquoted thought in line 4, Rule 7 verbatim, and Auto override wording.
        expected_rule = (
            "7. Thought and mimicry inside quote marks are speech: words a character thinks, "
            "or repeats in imitation of someone else, are that character's SPOKEN entry, "
            "exactly like quoted dialogue."
        )
        modes = ("off", *lpp.SUPPORTED_PACK_CODES)
        for mode in modes:
            variants = (False,) if mode == "off" else (False, True)
            for american_copy in variants:
                for auto_override in (False, True):
                    with self.subTest(mode=mode, american_copy=american_copy, auto_override=auto_override):
                        payload = "“Hallo”" if american_copy else "›Hallo‹"
                        marks = BookMarks(text="›Hallo‹", copy="“Hallo”") if american_copy else None
                        qa = {"marks": marks} if marks is not None else {}
                        if auto_override:
                            qa["auto_quote_spans"] = [(0, 4)]
                        params = LLMGenParams(
                            segmentation="auto" if auto_override else "llm",
                            auto_quote_roles=auto_override,
                            prompt_language=mode,
                            quotation_style="›‹" if american_copy else "",
                        )
                        sys_prompt, _ = tp.get_segment_request_prompts(
                            params, chunk=payload, quote_analysis=qa or None, payload_text=payload
                        )
                        self.assertIn("(description, action, unquoted thought, scene-setting)", sys_prompt)
                        self.assertNotIn("(description, action, thought, scene-setting)", sys_prompt)
                        self.assertIn(expected_rule, sys_prompt)
                        for line in sys_prompt.splitlines():
                            self.assertIsNone(_FORBIDDEN_RULE7_RE.search(line), (mode, american_copy, auto_override, line))
                        if auto_override:
                            self.assertIn(
                                "Keep quoted modifiers, names used as labels and inscriptions in NARRATOR.",
                                sys_prompt,
                            )
                            self.assertIn(
                                "Spoken lines, quoted thoughts, and mimicked speech in either single or double quotes remain SPOKEN.",
                                sys_prompt,
                            )

    def test_every_quoted_region_of_an_example_is_a_spoken_row(self):
        # The segment gates accept «...» or ‘...’ speech labeled NARRATOR.
        quoted = re.compile(r"«([^»]+)»|„([^“”]+)[“”]|“([^”]+)”|「([^」]+)」|^‘([^’]+)’")
        checked = set()
        for pack in lpp.list_language_packs():
            for example in pack.step1_examples_native + pack.step1_examples_american_copy:
                spoken = [text for label, text in example.entries if label == "SPOKEN"]
                for groups in quoted.findall(example.source):
                    checked.add(pack.code)
                    with self.subTest(code=pack.code, source=example.source):
                        self.assertIn("".join(groups).strip(), spoken)
        self.assertEqual(set(lpp.SUPPORTED_PACK_CODES), checked)

    def test_pack_identity_and_sha256_are_canonical_and_unique(self):
        digests = set()
        for pack in lpp.list_language_packs():
            code, version, digest = lpp.get_language_pack_identity(pack)
            self.assertEqual(pack.code, code)
            self.assertEqual(pack.version, version)
            self.assertRegex(digest, r"^[0-9a-f]{64}$")
            self.assertEqual(
                {"code": code, "version": version, "sha256": digest},
                lpp.get_language_pack_fingerprint(pack),
            )
            digests.add(digest)
        self.assertEqual(len(lpp.SUPPORTED_PACK_CODES), len(digests))
        self.assertIsNone(lpp.get_language_pack_identity(None))
        self.assertIsNone(lpp.get_language_pack_fingerprint(None))
        fr = lpp.get_language_pack("fr")
        changed = replace(fr, version="2")
        self.assertNotEqual(lpp.get_language_pack_sha256(fr), lpp.get_language_pack_sha256(changed))
        for field in ("step1_examples_native", "step1_examples_american_copy", "step1_rules_en"):
            changed_field = replace(fr, **{field: ()})
            self.assertNotEqual(
                lpp.get_language_pack_sha256(fr),
                lpp.get_language_pack_sha256(changed_field),
                field,
            )

    def test_is_default_matches_blank_and_whitespace_normalized_defaults(self):
        defaults = ("You produce concise JSON.\nLine two.", "Other default.")
        self.assertTrue(lpp.is_default(None, defaults))
        self.assertTrue(lpp.is_default("", defaults))
        self.assertTrue(lpp.is_default("   \n\t ", defaults))
        self.assertTrue(lpp.is_default("You produce concise JSON.   Line   two.", defaults))
        self.assertFalse(lpp.is_default("My custom prompt.", defaults))

    def test_validate_prompt_language_mode_and_lookup(self):
        self.assertEqual("off", lpp.validate_prompt_language_mode(None))
        self.assertEqual("off", lpp.validate_prompt_language_mode(""))
        self.assertEqual("off", lpp.validate_prompt_language_mode("  "))
        self.assertEqual("fr", lpp.validate_prompt_language_mode(" FR "))
        self.assertEqual("auto", lpp.validate_prompt_language_mode("AUTO"))
        for bad in ("xx", "english", 123, True):
            with self.assertRaises(ValueError):
                lpp.validate_prompt_language_mode(bad)
        self.assertIsNone(lpp.get_language_pack("off"))
        self.assertIsNone(lpp.get_language_pack("auto"))
        self.assertIsNone(lpp.get_language_pack("xx"))
        self.assertIsNone(lpp.get_language_pack(None))
        self.assertEqual("fr", lpp.get_language_pack(" FR ").code)
        self.assertEqual("ja", lpp.get_language_pack("Ja").code)
        self.assertEqual("fr", lpp.resolve_book_prompt_language("AUTO", SAMPLES["fr"]))
        self.assertEqual("off", lpp.resolve_book_prompt_language("AUTO", "Hello."))
        self.assertEqual("ru", lpp.resolve_book_prompt_language(" RU ", "Hello."))


class AutoDetectorTests(unittest.TestCase):
    def test_detects_all_eleven_languages(self):
        for code, sample in SAMPLES.items():
            with self.subTest(code=code):
                self.assertEqual(code, lpp.detect_book_language(sample))

    def test_returns_empty_for_short_empty_ambiguous_or_mixed_inputs(self):
        cases = {
            "empty": "",
            "whitespace": "   \n\t  ",
            "none": None,
            "short_en": "Hello world.",
            "short_ru": "Привет мир.",
            "short_ja": "こんにちは。",
            "short_zh": "你好世界。",
            "short_ko": "안녕하세요.",
            "gibberish_latin": "blorp flibber snazz quux zibble twang mumble frazz gribble zorp wumble klang",
            "too_few_english_words": "blorp flibber snazz the quux zibble twang mumble frazz and gribble zorp wumble",
            "thinly_spread_english_words": (
                "blorp flibber snazz quux zibble twang mumble frazz gribble zorp " * 4
                + "the and that with"
            ),
            "chinese_with_some_kana": SAMPLES["zh"] + "她在本子上写了ありがとう。",
            "arabic": "توقفت عند الباب واستمعت إلى صوت المطر على السطح في المساء الهادئ جدا.",
            "greek": "Σταμάτησε στην πόρτα και άκουσε τη βροχή στη στέγη του παλιού σπιτιού.",
            "ukrainian": "Вона зупинилася біля дверей і слухала дощ на даху будинку цієї тихої ночі.",
            "serbian": (
                "Ана је стала поред врата и слушала кишу на крову старе куће. "
                "— Морамо да кренемо пре него што падне мрак — рекао је Марко тихо."
            ),
            "macedonian": (
                "Таа застана покрај вратата и го слушаше дождот на покривот од старата куќа. "
                "Мораме да тргнеме пред да се стемни, рече тој тивко."
            ),
            "bulgarian": (
                "Тя спря до вратата и слушаше дъжда по покрива на старата къща в тихата вечер. "
                "— Трябва да тръгнем, преди да се стъмни — каза Иван тихо и взе чантата си."
            ),
            "bulgarian_no_hard_sign": (
                "Тя спря там до вратата или при прозореца и каза, че беше много тихо, "
                "а после попита дали ще дойде, защото само той знаеше това и когато тя се усмихна."
            ),
            "two_stop_hits_with_umlauts": (
                "der und blörp flübber snäzz qüux zibble twäng mümble fräzz gribble zorp wümble "
                "klang bleep florp dingle wangle snortle"
            ),
            "three_stop_hits_low_density_with_umlauts": (
                "der die und " + " ".join(f"blörp{i}" for i in range(42))
            ),
            "mongolian": (
                "Тэр хаалганы дэргэд зогсоод хуучин байшингийн дээвэр дээр орох борооны чимээг чагнав. "
                "Харанхуй болохоос өмнө явах хэрэгтэй гэж тэр намуухан хэлэв."
            ),
            "finnish_umlauts": (
                "Päärynä päättyi yöhön, päivä jäi kylmään säähän, höyry nousi pöydältä hiljaa äkkiä yössä tänään."
            ),
            "turkish_umlauts": (
                "Güneş döndü, gökyüzü büyüdü, yürüyüş sürdü, gülümseyip düşündü, düğüm çözüldü, öykü bitti güzelce."
            ),
            "swedish_umlauts": (
                "Hon stod vid dörren och lyssnade på regnet över taket på det gamla huset. "
                "Vi måste gå innan mörkret faller, sade han tyst."
            ),
            "hungarian_umlauts": (
                "Megállt az ajtónál, és hallgatta az esőt a régi ház tetején. "
                "Mennünk kell, mielőtt besötétedik, mondta halkan, és fogta a táskáját."
            ),
            "lithuanian_ogonek": (
                "Žąsis šaukė prie ežero, ąžuolų lapai krito žemyn, vėjas pūtė per žalią mišką tyliai."
            ),
            "catalan": (
                "La Maria es va aturar a la porta i va escoltar la pluja sobre la teulada de la casa vella. "
                "—Hem de marxar abans que es faci fosc —va dir en Joan en veu baixa, i va agafar la bossa. "
                "Ella no estava segura que el camí fos lliure i va pensar que era millor esperar una mica més."
            ),
            "python_code": (
                "from pathlib import Path\n"
                "for item in items:\n"
                "    if item is not None and item.name != 'this':\n"
                "        with open(item) as fh:\n"
                "            if not fh.read() or this_flag and not that_flag:\n"
                "                return None\n"
            ),
            "html_markup": (
                "<html><body><div class='the and that with from this have were said'>"
                "<a href='https://example.com/the/and/that/with/from'>12345</a></div></body></html>"
            ),
            "urls_only": (
                "https://example.org/the/and/that/with/from/this/have/were/said "
                "https://example.net/would/could/their/there/which/about/thought/asked"
            ),
            "mixed_zh_ja_comma": (
                "林明停下脚步看着远方的雨幕想着什么时候才能到达那个古老的车站，"
                "健は玄関の前で立ち止まって屋根を打つ雨の音に静かに耳を澄ませた"
            ),
            "mixed_en_ru": SAMPLES["en"] + "\n" + SAMPLES["ru"],
            "mixed_zh_ja": SAMPLES["zh"] + "\n" + SAMPLES["ja"],
            "mixed_en_de": SAMPLES["en"] + "\n" + SAMPLES["de"],
            "mixed_es_pt": SAMPLES["es"] + "\n" + SAMPLES["pt"],
        }
        for label, text in cases.items():
            with self.subTest(case=label):
                self.assertEqual("", lpp.detect_book_language(text), (label, text))

    def test_auto_rejects_galician_and_catalan_even_when_shared_words_dominate(self):
        cases = {
            "gl": _GALICIAN * 100,
            "ca_fr": _CATALAN_CLAUSES,
            "ca_it": _CATALAN_PER,
            "ca_es": "El rellotge del carrer és el que la seva mare va penjar en el balcó del pis.",
            "gl_sparse": (
                "As ondas do mar batían nas rochas da costa e os barcos da vila xa estaban "
                "no porto. Ela non sabía se os homes da tripulación chegarían a tempo."
            ),
            "ca_fr_sparse": (
                "Les cartes que les noies van escriure des de casa deien que les portes "
                "que havia tancat la mare eren obertes."
            ),
        }
        for label, text in cases.items():
            with self.subTest(case=label):
                self.assertEqual("", lpp.detect_book_language(text))
                self.assertEqual("off", lpp.resolve_book_prompt_language("auto", text))
                self.assertIsNone(lpp.resolve_active_language_pack("auto", source_text=text))
        # Italian articles and però are not evidence against Italian.
        italian = "I bambini però non videro i gatti che correvano per i vicoli con i cani."
        self.assertEqual("it", lpp.detect_book_language(italian))
        self.assertEqual("fr", lpp.resolve_book_prompt_language("fr", _CATALAN_CLAUSES))

    def test_multiple_foreign_spellings_outweigh_shared_portuguese_words(self):
        for text in (
            "Na estación da vila, os nenos do barrio falaban da canción das mañás de verán.",
            "Da safe na ga ƙaramin yaro da ɗan littafi a bakin ƙofa da dare.",
            "Da loq da qom na laya da pioq na yate da talec.",
        ):
            with self.subTest(text=text):
                self.assertEqual("", lpp.detect_book_language(text))
        with_name = "O retrato de Peña na parede da sala ficava perto da janela da varanda. Peña!"
        self.assertEqual("pt", lpp.detect_book_language(with_name))

    def test_galician_enclitics_and_spelling_outweigh_shared_portuguese_words(self):
        self._assert_auto_variants(
            "off", "Na taberna do lugar xuntáronse os veciños para falar do temporal da noite anterior. "
            "Un deles contou que a lancha pequena perdera o rumbo preto das illas.",
        )
        self._assert_auto_variants("off", "Na sala da casa xuntáronse os amigos para falar da viaxe ás illas.")
        self._assert_auto_variants("off", "Os compañeiros da escola reuníronse na sala do fondo para falar da festa.")
        self._assert_auto_variants("pt", "Na sala da casa juntaram-se os amigos de Peña e Miller para falar da festa.")
        self._assert_auto_variants("pt", "Na sala da casa de Peña, os amigos de Miller falavam da festa.")

    def test_galician_nouns_support_spelling_evidence_without_an_enclitic(self):
        for text in (
            "Os barcos da vila agardan na entrada do porto. A tripulación mira as luces da montaña.",
            "A comisión da festa reservou a sala do centro. Os carteis das illas quedaron na parede.",
            "Na sala da asociación cultural, William abriu a caixa. Os mapas do porto quedaron na mesa.",
            "Os músicos da aldea preparan a festa do verán. A banda toca na torre.",
        ):
            self._assert_auto_variants("off", text)
        self._assert_auto_variants(
            "pt", "Os retratos de Iván Bellini e Julián Castillo estavam na sala da casa dos avós. "
            "A luz do sol batia na parede.",
        )

    def test_galician_article_and_palatal_spelling_outweigh_shared_portuguese_words(self):
        for text in (
            "O castelo da vila é un símbolo da comarca. Os barcos do porto pasan ao lado das illas.",
            "O mapa da vila é un recordo da viaxe. Os nomes dos camiños figuran no reverso do papel.",
        ):
            self._assert_auto_variants("off", text)
        self._assert_auto_variants(
            "pt", "O autor da carta é um amigo de Peña. Os retratos de Miller ficam na sala da casa.",
        )
        self._assert_auto_variants("pt", "O filho de Miller é universitário. Os livros ficam na mesa da sala.")
        self._assert_auto_variants(
            "pt", "O filho de Miller e Bellini é universitário. Os livros ficam na sala da casa.",
        )
        self._assert_auto_variants(
            "pt", "O título do livro é Un verán de sol. Os mapas da vila ficam na mesa da sala.",
        )

    def test_portuguese_names_can_share_galician_spellings(self):
        for text in (
            "Na sala da casa dos avós, Iván Bellini deixou os sapatos ao lado da porta.",
            "Na varanda da casa, Julián Castillo pousou as malas dos avós perto da porta.",
            "Os documentos da pessoa que ocupa a sala do fundo trazem as iniciais de Miller.",
        ):
            self._assert_auto_variants("pt", text)

    def test_portuguese_place_names_and_surnames_do_not_count_as_competing_words(self):
        cases = (
            "Na varanda da casa do guia, os nomes Qatar e Qom brilhavam na capa do mapa.",
            "Os retratos dos Peña e dos Piñón estavam na sala da casa dos avós, ao lado da janela azul.",
            "O ponto fixo do mapa ficava perto da casa de Muñoz, mas ninguém notou que a rua ao lado estava vazia.",
            "Na parede da sala da casa dos meus avós, o ponto fixo do mapa fixo era fixo.",
        )
        for text in cases:
            with self.subTest(text=text):
                self.assertEqual("pt", lpp.resolve_book_prompt_language("auto", text))

    def test_sparse_galician_and_hausa_prose_leaves_the_pack_off(self):
        for text in (
            "As voces dos rapaces soaban no peirao cando pasou o barco da vila.",
            "Da safe na shiga kasuwa da wata jaka. Na sayi abinci da littafi, kuma na koma gida da yamma.",
            "Na tafi kasuwa da Musa da safe kuma na dawo da littafi.",
            "Na praia, os rapaces miraban as ondas do mar mentres o sol baixaba detrás das montañas.",
            "As mulleres do pobo xuntáronse na praza para falar das colleitas deste ano, "
            "mentres os homes arranxaban as redes.",
            "Ao amencer, os nenos xogaban na rúa diante da casa. O sol baixaba detrás dos outeiros "
            "e a muller chamou os rapaces para cear. Na mesa puxeron pan, queixo e leite fresco. "
            "O pai chegou do traballo e sentou xunto á ventá. Mentres comían, falaban da escola "
            "e dos xogos do verán. A noite caeu pouco a pouco sobre o tellado vermello da vila.",
        ):
            with self.subTest(text=text):
                self.assertIsNone(lpp.resolve_active_language_pack("auto", source_text=text))

    def test_sparse_present_tense_and_short_spelling_cues(self):
        for text in (
            "Os homes saen cedo cara ao mercado. O pan véndese rápido e as nais volven contentas ao fogar. "
            "Na praza os cativos corren detrás do can.",
            "A muller abriu a ventá e mirou o mar pola mañá, mentres os paxaros cantaban no tellado da casa vella.",
            "Da safe na tafi gari, yara da mace suka wasa da kare.",
            "Da safe na tafi gari, yara da mace suka wasa da kare a gida.",
            "O nacemento e o crecemento da vila aparecen no libro do museo.",
            "El text de la publicació diu que el bosc pertanyi al poble.",
            "Les accions que la direcció proposa a les escoles són les que la població vol.",
        ):
            for sample in (text, text.upper()):
                with self.subTest(sample=sample):
                    self.assertEqual("off", lpp.resolve_book_prompt_language("auto", sample))
        galician = "A idea do benestar xeral está nunha carta da vila ao lado do mapa."
        self.assertEqual("off", lpp.resolve_book_prompt_language("auto", galician))

    def test_repeated_french_noun_does_not_count_as_catalan(self):
        french = "Les fins de mois, les fins d'année et les fins de semaine sont courtes."
        self.assertEqual("fr", lpp.detect_book_language(french))
        catalan = "El pare va arribar del mercat i va deixar la fruita sobre la taula."
        self.assertEqual("", lpp.detect_book_language(catalan))

    def test_shared_nouns_and_capitalized_names_are_not_function_words(self):
        for code, text in (
            ("pt", "Os animais das moitas do polo norte corriam na borda da mata ao lado do campo."),
            ("pt", "Na sala da casa do guia, os nomes Iraq e Qatar brilhavam na margem do mapa."),
            ("fr", "Les clefs que les sœurs Amb et Els cherchent sont les clefs que les voisins ont cachées."),
            ("fr", "La clé est à côté de la porte que les enfants ont fermée après le dîner."),
            ("it", "Il caffè è pronto, ma il tè non è ancora sul tavolo della cucina."),
            ("es", "El tren va por el valle y los niños van en el vagón del medio."),
            ("pt", "O ás da equipa e o ás do clube viram a filha do capitão sair do campo."),
            ("pt", "Na praça da vila, o menino sai do show da escola com a irmã e o pai."),
        ):
            with self.subTest(text=text):
                self.assertEqual(code, lpp.resolve_book_prompt_language("auto", text))

    def test_competing_spellings_exclude_native_words(self):
        for code, text in (
            ("pt", "O xadrez e o xarope estavam na mesa ao lado do mapa."),
            ("pt", "O elemento e o xadrez estavam na sala ao lado do mapa."),
            ("pt", "O elemento e o suplemento estavam na sala ao lado do mapa."),
            ("pt", "A conversa era diversa da outra na sala ao lado do mapa."),
            ("es", "El médico va a inyectar el líquido con el inyector en el brazo del paciente."),
            ("es", "El médico va a inyectar la inyección en el brazo del paciente."),
            ("es", "El inyector viejo y la inyección estaban sobre la mesa del médico."),
            ("fr", "L'état des résultats est sur la table que les élèves ont quittée."),
            ("fr", "L'état des résultats est sur le bureau du directeur depuis hier."),
            ("fr", "L'état du résultat est que les élèves sont partis avant midi."),
        ):
            with self.subTest(text=text):
                self.assertEqual(code, lpp.resolve_book_prompt_language("auto", text))

    def test_catalan_sentence_starts_count_even_after_quotation_marks(self):
        for text in (_CATALAN_INITIALS, "«Els homes van al mercat!» «Amb ella van al poble.»"):
            for sample in (text, text.upper(), text.lower()):
                with self.subTest(sample=sample):
                    self.assertEqual("off", lpp.resolve_book_prompt_language("auto", sample))

    def test_french_verbs_confirm_names_at_sentence_starts(self):
        for text in (
            "Amb sait que les clefs que les voisines cherchent sont les clefs que les voisins ont prises. "
            "Els croit que les clefs sont ici.",
            "Els pense que les arbres étaient vieux. Amb croit que les voisins avaient raison.",
            "Amb pense que les livres sont là. Els dit que les enfants sont partis.",
        ):
            for sample in (text, text.upper()):
                with self.subTest(sample=sample):
                    self.assertEqual("fr", lpp.resolve_book_prompt_language("auto", sample))

    def test_shared_romance_words_and_portuguese_loans_preserve_the_pack(self):
        for code, text in (
            ("fr", "Les habitats que les guides montrent sont les habitats que les voisins ont décrits. "
                   "Les guides parlent de leur habitat."),
            ("fr", "Les constats que les experts ont faits sur l'état de cet habitat sont sur la table."),
            ("fr", "Les microhabitats que les guides décrivent sont les refuges que ce microhabitat protège."),
            ("fr", "Les habitats et les microhabitats que les voisins ont découverts sont dans les bois."),
            ("fr", "Les visiteurs que les guides ont salués parlent du comitat et des comitats du pays."),
            ("off", "Les cases que les dones de la comunitat han triat tenen la qualitat que les famílies volen."),
            ("es", "El barco va a arribar al puerto antes de que el té esté listo."),
            ("es", "El niño va a pedir que pare antes del té en el patio de la casa."),
            ("pt", "O show da cidade sai da praça e vai para o teatro do bairro."),
            ("pt", "O show do bairro e os shows da praça fazem parte da festa."),
            ("pt", "O ônibus do shopping sai da praça e volta ao centro da cidade."),
            ("pt", "O rapaz sai da sala de shiatsu na hora da festa do bairro."),
            ("pt", "O show da cidade e o shopping do bairro ficam na rua da escola."),
        ):
            for sample in (text, text.upper()):
                with self.subTest(sample=sample):
                    self.assertEqual(code, lpp.resolve_book_prompt_language("auto", sample))

    def _assert_auto_variants(self, expected, passage):
        for text in (passage, passage.upper()):
            book = (text + "\n") * (lpp.DETECT_SAMPLE_CHARS // len(text) + 1)
            for sample in (text, book):
                with self.subTest(text=text, length=len(sample)):
                    self.assertEqual(expected, lpp.resolve_book_prompt_language("auto", sample))

    def test_short_narrative_and_multilingual_rights_prose(self):
        # Synthetic windows with the same kinds of evidence as the Chekhov excerpts.
        self._assert_auto_variants(
            "ru", "Когда доктор уезжал за город, она сильно скучала и часами смотрела в окно.",
        )
        self._assert_auto_variants("ru", "Бледные полосы света на стенах и выцветших шторах.")
        # Synthetic legal prose with the shared articles found in UDHR windows.
        for text in (
            "As persoas da vila teñen dereito a participar na vida cultural da comunidade e nas festas do pobo.",
            "Les persones que viuen al poble tenen el dret de triar els representants que les defensen.",
            "Всеки човек има право на работа и на свободен избор на място за живеене.",
        ):
            self._assert_auto_variants("off", text)
        self._assert_auto_variants("pt", "As pessoas da cidade têm o direito de participar na vida da comunidade.")

    def test_shared_contractions_need_portuguese_context_across_the_book(self):
        self._assert_auto_variants("pt", "A luz da casa da rua brilha na janela da sala na hora da festa.")
        # One scattered word cannot rescue a sample made of shared tokens.
        repeated = "da laya na talec da laya na tala " * 20
        self._assert_auto_variants("off", repeated + "de")

    def test_everyday_russian_genitives_and_locations(self):
        for noun in ("брата", "солдата", "депутата"):
            self._assert_auto_variants("ru", f"Как там звучат голоса {noun}?")
        for noun in ("кредите", "визите", "защите"):
            self._assert_auto_variants("ru", f"Как там говорят дети о {noun}?")
        for phrase in ("у него", "у самого дома", "у того окна"):
            self._assert_auto_variants("ru", f"Она после обеда тихо сидела {phrase}.")
        for text in (
            "Как там говорят адвокатите «договор»?",
            "Как там работят в завода?",
            "Как резервираш хотел по интернету?",
            "Там малышка працуе на дачы.",
        ):
            self._assert_auto_variants("off", text)

    def test_short_russian_verbs_and_unchanged_nouns_after_prepositions(self):
        for text in (
            "Он ел суп после обеда дома.", "Она ела суп после обеда дома.",
            "Оно ело сено при свечах дома.", "Они ели суп после обеда дома.",
            "Она много ест при свечах.", "Она после кофе ест торт дома.",
            "Она не читала при желании.", "Они не разговаривали при чтении.",
            "Она пишет заметки у Ким при том.",
        ):
            self._assert_auto_variants("ru", text)
        for noun in ("метро", "такси", "депо", "рагу"):
            self._assert_auto_variants("ru", f"Она после {noun} читала газету.")
            self._assert_auto_variants("ru", f"Она после {noun} пишет заметки.")

    def test_narration_outweighs_a_foreign_name_or_quotation(self):
        self._assert_auto_variants(
            "ru", "Она спросила: «Как се пише на руски?» Он передал ей записку.",
        )
        self._assert_auto_variants(
            "pt", "O concertista Moito chega da Bahia. O pianista Xeral sai da sala e fica na varanda.",
        )
        self._assert_auto_variants("ru", "Он не шевельнулся, комар сел прямо на носе.")
        self._assert_auto_variants("ru", "Он сохнет на столе и пахнет сиренью.")

    def test_russian_surname_after_a_noun_phrase_survives_line_breaks(self):
        for text in (
            "Она после встречи Су молчала.",
            "Она после встречи\nСу молчала и ждала.",
            "Она после разговора\r\nСу медленно шла домой и молчала.",
            "Она около дома Су тихо сидела и ждала.",
            "Она после Су долго молчала.",
        ):
            self._assert_auto_variants("ru", text)
        self._assert_auto_variants("off", "После смене\nсу гости читали роман.")

    def test_reporting_clause_can_have_prepositional_modifiers_after_quote(self):
        self._assert_auto_variants("ru", "«Ты вернёшься сюда?» — с сомнением в голосе спросила Марта.")
        self._assert_auto_variants("off", "«Ты вернёшься сюда?» — с усмивка на лицето попита Марта.")

    def test_sampled_russian_questions_keep_the_original_minimum(self):
        text = "Как там работа шла?"
        self.assertEqual("", lpp.detect_book_language(text))
        self._assert_auto_variants("ru", (text + "\n") * 2)
        self._assert_auto_variants("ru", "Там малыш работает на даче.")
        self._assert_auto_variants("ru", "Как чуваш пишет заметки за столом?")

    def test_serbian_and_russian_spelling_of_letter(self):
        self._assert_auto_variants("off", "Она читала роман и писала писмо.")
        self._assert_auto_variants("ru", "Она читала роман и писала письмо.")

    def test_italian_surname_with_middle_initial_and_catalan_prose_outside_the_name(self):
        self._assert_auto_variants("it", "Il libro di (Els V. Pels Amb Aquest) parla della casa e non della strada.")
        self._assert_auto_variants("off", "El pare de [Els Van Pels Amb Aquest] espera que el tren arribi abans del vespre.")
        self._assert_auto_variants("es", "El abuelo de [Els Van Pels Amb Aquest] vive con su hijo en el barrio.")
        self._assert_auto_variants("fr", "Les lettres de [Els Van Pels Amb Aquest] sont dans cette boîte avec les photos.")

    def test_portuguese_names_and_nouns_do_not_outvote_the_prose(self):
        for text in (
            "Foi a unha do dedo mindinho que a Non cortou com a tesoura na sala.",
            "Foi a unha do polegar de Non que a doutora Muller cortou com a tesoura na sala.",
            "O problema foi a unha do pé e ela mostrou as unhas para o médico.",
            "Na casa da professora Muller, a senhora Non foi para o jardim com os amigos.",
        ):
            self._assert_auto_variants("pt", text)
        self._assert_auto_variants("off", "Foi a unha festa da aldea que a muller organizou para os nenos.")
        self._assert_auto_variants("off", "Na vila os nenos saen da casa e van para o xardín da escola.")

    def test_book_samples_keep_supported_languages_and_reject_rival_scripts(self):
        for code, passage in SAMPLES.items():
            with self.subTest(code=code):
                self._assert_auto_variants(code, passage)
        for text in (
            "Би багшийн бичсэн номыг аваад ахын хамт хотын зах руу явлаа.",
            "Вона вже була вдома, коли її брат нарешті прийшов.",
            "Яна вярнулася дадому, калі ўжо сцямнела і пайшоў дождж.",
            "Таа читаше книга додека нејзините деца играа во дворот.",
            "Она је после ручка читала књигу и чекала сестру.",
            "Утре ще изляза, ако няма дъжд и ако всички са готови.",
            "Watoto walirudi nyumbani na mama na baba baada ya kufika sokoni.",
            "Pada pagi itu ia pergi ke pasar dan pulang membawa buah untuk anaknya.",
        ):
            self._assert_auto_variants("off", text)

    def test_reporting_clause_allows_names_objects_and_modifiers_across_wraps(self):
        for report in (
            "Она проворчала", "Она спросила тихо сестру", "Она спросила сестру тихо и строго",
            "Она проговорила тихо и медленно", "Она вскрикнула от страха",
        ):
            self._assert_auto_variants("ru", f"{report}:\n«Он сказал правду».")
        for report in ("с улыбкой спросила Вера", "тихо\nспросила Вера", "Ирина тихо спросила"):
            self._assert_auto_variants("ru", f"«Куда ты идёшь?» — {report}.")
        self._assert_auto_variants("off", "После Иван написал: „Ты вернёшься сюда?“ По-късно затвори тетрадката.")
        self._assert_auto_variants("ru", "Анна написала: «Ты вернёшься сюда?» Рядом был подъезд.")

    def test_catalan_kinship_terms_outside_wrapped_names(self):
        first, second = "[«Amb de la del Pel»]", "[«Els Van Pel»]"
        self._assert_auto_variants("off", f"El pare de {first} viu al valle. El avi de {second} torna en el tren.")
        self._assert_auto_variants("off", "El pare de Jardín viu al valle. El avi de Nina torna en el tren.")
        spanish = f"El padre de {first} vive en el valle. El abuelo de {second} vuelve en el tren desde la ciudad."
        self._assert_auto_variants("es", spanish)

    def test_clipped_italian_surnames_need_a_matching_complete_name(self):
        sentence = "Il libro di [«Els Van Pels Amb Aquest»] parla della casa e non della strada."
        self._assert_auto_variants("it", sentence)
        for fragment in ("Pels Amb Aquest»]\n\n", "\n\ndi [«Els Van Pels Amb"):
            text = fragment + sentence if fragment.endswith("\n\n") else sentence + fragment
            self.assertEqual("it", lpp.resolve_book_prompt_language("auto", text.upper()))
        other = sentence + "\n\nEls van amb aquest llibre i les dones miren el carrer."
        self.assertEqual("off", lpp.resolve_book_prompt_language("auto", other.upper()))

    def test_french_context_distinguishes_names_and_mentioned_words(self):
        for text in (
            "Amb sait que les clefs que les voisines cherchent restent dans le jardin. "
            "Els croit que les clefs restent ici.",
            "Amb sait que les portes que les guides ouvrent restent au fond. Els croit que les portes restent ici.",
            "Les guides ont mis les mots amb et els sur les panneaux que les voisins sont venus lire.",
            "Les enfants que la guide anime visitent les salles où les récits catalans citent souvent pare et mare.",
            "Els raconte que les portes qui donnent sur les quais restent ouvertes. Amb regarde les bateaux.",
        ):
            self._assert_auto_variants("fr", text)
        self._assert_auto_variants("off", "Les portes del carrer són les portes que les dones volen que pintem ara.")

    def test_spanish_and_catalan_shared_words_need_context(self):
        self._assert_auto_variants(
            "off", "El pare va arribar a casa. El té era calent i la taula era gran en un racó de la sala, "
            "sobre la catifa.",
        )
        self._assert_auto_variants("off", "El pare va arribar a la casa del poble sobre un carro de fusta.")
        self._assert_auto_variants("off", "El nen va arribar a la casa del poble en un carro de fusta.")
        self._assert_auto_variants("es", "El barco va a arribar al puerto antes de que el té esté listo.")
        self._assert_auto_variants("es", "El niño va a pedir que pare antes del té en el patio de la casa.")
        self._assert_auto_variants("es", "El tren va a arribar a la estación del centro justo en la hora del té.")
        self._assert_auto_variants("es", "El niño con el cartel pide que pare el tren a la hora del té.")

    def test_catalan_place_names_with_son_do_not_supply_a_spanish_verb(self):
        self._assert_auto_variants(
            "off", "El camí de Son Valls passa entre els camps de Son Ferrer. "
            "Al pont de Son Valls gira i arriba a Son Ferrer.",
        )
        self._assert_auto_variants(
            "es", "Los caminos de Son Valls y Son Ferrer son muy largos. El primero pasa por el pueblo.",
        )

    def test_catalan_spelling_needs_catalan_vocabulary_in_spanish_prose(self):
        for purpose in (
            "agafar el transatlàntic", "prendre un cafè", "visitar el port històric",
            "travessar el braç de mar", "visitar la nova estació", "visitar les exposicions",
        ):
            self._assert_auto_variants(
                "off", f"El tren del matí arriba al port. Els viatgers baixen del tren per {purpose}.",
            )
        self._assert_auto_variants(
            "es", "El mapa de Lluçà ocupa el centro del mural. El de Vallès ocupa un lateral.",
        )

    def test_portuguese_loans_and_hausa_names_need_context(self):
        for text in (
            "O sushi da cidade fica na mesa, mas o sashimi da casa sai quente.",
            "O shawarma da banca fica na mesa, mas a shisha da loja chega mais tarde.",
            "Na sala da casa alguém grita: «Shakira e Sheila chegaram!»; da varanda ninguém responde.",
            "O shampoo da loja fica na mala, mas o sachê da farmácia sai mais barato.",
            "O sushi da rua e o sashimi da casa ficam na mesa da sala.",
        ):
            self._assert_auto_variants("pt", text)
        self._assert_auto_variants(
            "off", "Da Alhamis na ziyarci gidan Alhaji, na karbi abinci, sai na dawo da kayan zuwa gidan.",
        )
        self._assert_auto_variants("off", "Da Alhaji na sayi abinci da Alhamis na je Alhassan da dare.")
        self._assert_auto_variants("off", "Da safe na sayi shinkafa da wake da dare na zo da mota.")
        self._assert_auto_variants("off", "Da safe na tafi gida da dare na zo da mota.")
        self._assert_auto_variants("off", "Da safe na sha shayi da dare na sha ruwan zafi.")
        # One Portuguese contraction alongside two independent Hausa cues.
        self._assert_auto_variants("off", "da na da na do da na sayi shinkafa da na da na")

    def test_shared_tea_and_future_endings_need_independent_spanish_cues(self):
        for text in (
            "El té está en el patio. El jardinero espera que el viento pare. El sol ya sale sobre el jardín.",
            "El hombre bebe té en la mesa mientras espera que pare pronto de hablar en el salón de la casa.",
            "El hijo de Amb vive en un pueblo en el valle. El tío de Els llega de un viaje en tren.",
            "El té queda en la mesa. Esperamos que el viento pare en el valle.",
            "Amb comía en el patio del barrio. Els tenía un gato en el patio.",
            "Amb espera en el jardín del barrio mientras Els lee un libro en casa.",
        ):
            self._assert_auto_variants("es", text)
        for text in (
            "El pare va arribar a casa. El té era calent i la taula era gran en un racó de la sala.",
            "També aniré amb els nens al parc del barri i compraré pa; després tornaré a casa i faré el sopar.",
            "El pare va guardar un paraigua en un racó. La mare es va asseure sobre el banc a l'ombra.",
            "El noi va posar el got sobre el banc. En un moment, el pare va tornar i es va asseure al seu costat.",
            "El nen va arribar a la casa del poble en un carro de fusta. On va? A casa.",
        ):
            self._assert_auto_variants("off", text)

    def test_surnames_and_catalan_motion_clauses(self):
        self._assert_auto_variants("es", "El padre de Amb vive en el valle. El abuelo de Els vuelve en el tren.")
        self._assert_auto_variants(
            "it", "Il gatto di Amb dormiva. Il gatto di Els vegliava. Il cane di Pel era sotto il tavolo.",
        )
        self._assert_auto_variants(
            "es", "El padre de “Amb” vive en el valle. El abuelo de “Els” vuelve en el tren.",
        )
        self._assert_auto_variants("es", "El padre de « Amb » vive en el valle. El abuelo de «\u00a0Els\u00a0» vuelve en el tren.")
        self._assert_auto_variants(
            "off", "El gat de «Amb» va al poble amb el nen. El gat de «Els» va al forn amb un amic.",
        )
        self._assert_auto_variants(
            "off", "Ella va a comprar un pa amb el gat i amb el gos. Muñoz va a passar el dia al jardí amb ella.",
        )
        self._assert_auto_variants(
            "off", "Ella va a comprar un pa amb el nen al mercat. Ella va a menjar al parc amb el nen.",
        )
        # Amb is both a name and a preposition here. The surname with ñ
        # cannot turn the shared motion phrase into a second Spanish cue.
        self._assert_auto_variants(
            "off", "El gat de Amb va a comprar un pastís amb el gos i amb el llop. Muñoz va a cantar al parc.",
        )
        self._assert_auto_variants(
            "es", "El técnico va a revisar el reloj. El cartel en el salón indica el tiempo de la visita.",
        )

    def test_historical_portuguese_contractions_are_shared_with_galician(self):
        self._assert_auto_variants("pt", "O barco da companhia partiu ás onze da manhã e voltou á vila ao cair da noite.")
        # Only two stopwords in one copy. Repetition clears the three-hit minimum.
        lean = "Na sala do palácio, ás nove, o menino voltou á janela para olhar o mar."
        self.assertEqual("off", lpp.resolve_book_prompt_language("auto", lean))
        self._assert_auto_variants("pt", (lean + "\n") * 2)
        self._assert_auto_variants("off", "Os rapaces da vila saen á praza ás cinco e volven pola beira do río.")
        self._assert_auto_variants("off", "Ela estaba na casa da vila ás doce e foi á feira cando saíu o sol.")
        self._assert_auto_variants("pt", "Ela estava na casa ás doze. Ela estava no campo quando o viu ao longe.")

    def test_wrapped_and_parenthesized_surnames(self):
        for code, passage in (
            ("es", "El padre de {amb} vive en el valle. El abuelo de {els} vuelve en el tren."),
            ("it", "Il padre di {amb} era sotto il balcone. Il nonno di {els} era dietro la porta."),
        ):
            for before, after in (("\n", ""), ("\r\n«", "»"), ("(«", "»)")):
                self._assert_auto_variants(code, passage.format(amb=f"{before}Amb{after}", els=f"{before}Els{after}"))
        self._assert_auto_variants(
            "off", "El gat de («Amb») va al poble amb el nen. El gat de («Els») va al forn amb un amic.",
        )
        self._assert_auto_variants("es", "El padre de «Amb-Pel» vive en el valle. El abuelo de «Amb-Els» vuelve en el tren.")

    def test_portuguese_unha_with_a_determiner_is_a_noun(self):
        self._assert_auto_variants("pt", "ela viu uma unha na mesa da sala de non e foi ao balcão da casa.")
        for article in ("uma", "a", "minha", "sua", "tua", "esta", "essa", "aquela"):
            self._assert_auto_variants("pt", f"Ela viu {article} unha na mesa da sala de Non e foi ao balcão da casa.")
        for phrase in ("da unha", "na unha", "com unha"):
            self._assert_auto_variants("pt", f"Ela falou {phrase} na sala de Non e foi ao balcão da casa.")
        self._assert_auto_variants("off", "Unha nena estaba na porta da casa e non saíu ata a mañá.")

    def test_quoted_russian_words_do_not_veto_russian_prose(self):
        for passage in (
            "Он не произнёс «Носи пальто» вслух.",
            "Она не расслышала «Носи шарф» из-за шума.",
            "Она «се» прочла не сразу и замолчала.",
            "Он не прокричал «Носи этот шарф!», а прошептал.",
        ):
            self._assert_auto_variants("ru", passage)

    def test_bulgarian_hard_sign_and_particles_outweigh_shared_words(self):
        for text in (
            "Вчера тя съобщи на брат си, че около дома е тихо и никой не играе на карти.",
            "Вчера вечер тихо си стояхме в стаята. Около печката беше топло, а ние тримата "
            "пихме чай и говорихме за лятото. Всички почти веднага заспахме.",
            "Вчера вечер тя съобщи новината на всички, после тихо се прибра дома.",
            "Тя разказа как вчера вечер валя до полунощ.",
            "Как звучат думите в книгата?",
            "Как много хора бяха дошли вчера?",
            "Как звучала песента вчера?",
            "Как там произнасят «договор»?",
            "Вчера вечер около дома мина стар съученик на брат ми.",
            "Вчера вечер около дома раздаваха вестника на местния съюз.",
            "Вчера вечер около дома водачите получиха съответно три и пет точки.",
            "Вчера вечер радиото съобщи новината тихо около полунощ.",
        ):
            self._assert_auto_variants("off", text)
        self._assert_auto_variants("ru", "Он объявил, что подъезд закрыт, а подъём на объект запрещён.")

    def test_one_ambiguous_bulgarian_word_can_also_be_russian(self):
        for text in (
            "Она после урока у Се отдыхала и не скучала.",
            "Она поёт высокую ноту си.",
            "Как там солнце било прямо в глаза!",
            "Она после концерта ждала Е. Иванова.",
        ):
            self._assert_auto_variants("ru", text)
        self._assert_auto_variants("off", "Вчера около дома си той каза, че е тихо.")

    def test_russian_dialogue_can_contain_one_shared_dialect_word(self):
        for text in (
            "— Што ты ищешь под мостом? — окликнул я старика. Старик поднял голову.",
            "«Погоди!» — окликнул я деда. — Што ты ищешь под мостом?",
            "— Нешто ты забыл дорогу? — удивился я. Старик кивнул.",
        ):
            self._assert_auto_variants("ru", text)
        # A quote or a place name alone cannot turn Bulgarian narration into Russian.
        for text in (
            "«Ты слышишь?» — попита Мария.",
            "Днес в музея има карта на Рыбинск. Как изглежда реката?",
            "Вчера в музея имаше карта на Рыбинск. Днес е на витрината.",
            "Вчера в музея имаше карта на Нарын. Днес липсва.",
        ):
            self._assert_auto_variants("off", text)

    def test_kyrgyz_postposition_with_one_shared_word_is_not_russian_dialogue(self):
        self._assert_auto_variants("off", "Биз Асан менен базарга бардык. Жолдо алма же алмурут сатып алдык.")
        self._assert_auto_variants("off", "Атам менен базарга бардым. Ал мага китеп же калем сатып берди.")
        for text in (
            "— Што за шум? — крикнул я из окна. Рыбак поднял голову.",
            "— Нешто замёрз? — окликнул я рыбака. Старик кивнул.",
            "— Знам я его повадки, — проворчал старый рыбак и отвернулся.",
            "— Знам, ты забыл ключи, — усмехнулся старик.",
        ):
            self._assert_auto_variants("ru", text)

    def test_bulgarian_dialogue_can_use_two_shared_prepositions(self):
        self._assert_auto_variants(
            "off", "— От гарата ли идваш? — Не, от пазара. — Между двата моста ли мина? — Точно оттам.",
        )
        self._assert_auto_variants("ru", "Между домами в саду погас фонарь. Затихли шаги.")
        self._assert_auto_variants("ru", "После обеда от пристани отчалил катер. Над рекой раздался гудок.")

    def test_bulgarian_signs_need_enough_independent_russian_context(self):
        ticket = "Велико Търново. Два билета по три лева."
        self._assert_auto_variants("off", ticket + " Он сказал, что пора.")
        self._assert_auto_variants("ru", ticket + " Он сказал, что уже пора.")
        self._assert_auto_variants("off", ticket + " Съюз на артистите. Он сказал, что уже пора.")

    def test_russian_questions_use_two_distinct_words_without_a_topic_list(self):
        for text in (
            "Как там громко звучала песня?",
            "Как там болото замерзло?",
            "Как там золото заблестело?",
            "Как там варят суп повара?",
            "Как там произносят «договор»?",
            "Как там говорят договор?",
            "Как там звучит песня края?",
            "Как там твоя младшая сестра?",
            "Как там поживает твой брат?",
            "Как там рабочие строят дом?",
        ):
            self._assert_auto_variants("ru", text)

    def test_short_russian_narration_can_quote_a_bulgarian_question(self):
        for text in (
            "Он сказал: «Как се пише договор?» и улыбнулся.",
            "Как там звучит «Как се пише договор?» по-русски?",
        ):
            self._assert_auto_variants("ru", text)
        self._assert_auto_variants("off", "Тя попита: «Как там твоя младшая сестра?»")
        self._assert_auto_variants("off", "Там написано: «Ти си тук\nсега».")

    def test_two_distinct_marked_words_can_support_short_russian_prose(self):
        for text in (
            "Серые тучи закрыли солнце.",
            "Белая берёза укрылась снегом.",
            "Сёстры мыли окна, брат вытирал пыль.",
            "Крылья бабочки ярко блестели, стёкла звенели.",
            "Брат мыл крыльцо, а сестра вытерла стол.",
        ):
            self._assert_auto_variants("ru", text)
        self._assert_auto_variants("off", "Серые, серые, серые, серые.")
        self._assert_auto_variants("off", "Ээж эмээ хоёр эм дэлгүүрт явсан.")
        self._assert_auto_variants("off", "Аав маань гэртээ ирээд, ээжтэйгээ хамт хоол идэв.")

    def test_mongolian_long_vowels_and_dates_disambiguate_multiple_marked_words(self):
        for ending in (
            "зам хаагдав.", "гэрээ барив.", "цас орлоо.", "шувууд ирэв.",
            "цэргийн анги ирэв.", "бид очив.",
        ):
            self._assert_auto_variants("off", f"Халхын голын эрэгт {ending}")
        self._assert_auto_variants("off", "1939 он. Халхын голын эрэгт их цас оров.")

    def test_mongolian_genitive_and_recent_past_outweigh_lookalike_noun(self):
        self._assert_auto_variants("off", "Хотын захын айлуудын хурал сая тарлаа.")
        self._assert_auto_variants("off", "Хотын захын айлуудын хурал сая эхэллээ.")
        self._assert_auto_variants("off", "Хотын захын айлуудын хурал сая боллоо.")
        self._assert_auto_variants("ru", "Сын врача любил тихий город.")

    def test_mongolian_genitives_and_unmarked_adjective_like_words(self):
        self._assert_auto_variants("off", "Хотын захын айлын бор нохой хуцлаа.")
        self._assert_auto_variants("off", "Хотын захын айлын шар нохой орой хуцлаа.")
        self._assert_auto_variants("off", "Хотын захын бор нохой их чанга хуцдаг.")
        self._assert_auto_variants("ru", "Серый пёс быстро помчался домой.")
        self._assert_auto_variants("ru", "Пёстрые крыши сверкали на солнце.")

    def test_russian_clause_evidence_disambiguates_shared_bulgarian_words(self):
        self._assert_auto_variants("ru", "После той ночи много воды утекло, но след остался.")
        self._assert_auto_variants("ru", "Там много дали на ремонт, и след старой трещины сразу исчез.")
        self._assert_auto_variants("ru", "После той бури много дней шли дожди, но след от молнии оставался виден на сосне.")
        self._assert_auto_variants("off", "След много дни вчера вечер видях дома му.")
        self._assert_auto_variants("off", "След бурята много клони паднаха от дърветата край селото.")

    def test_colon_does_not_hide_cyrillic_rival_from_ambiguous_narration(self):
        self._assert_auto_variants("off", "Вчера около дома беше тихо: това е обичайно за нашия квартал.")
        self._assert_auto_variants("ru", "Всё это было написано на вывеске: Това е написано за децата.")

    def test_bulgarian_explanation_after_a_colon_is_not_an_inscription(self):
        for text in (
            "Вчера около дома цареше тишина: всички бяха заминали за града. Реката шумеше в далечината.",
            "Вчера вечер около дома стана тихо: всички бяха заспали. Котката спеше до печката.",
            "Вчера около дома стана тихо: всички бяха заспали. На вратата остана само едно име, написано с молив.",
            "На брега останаха два коня и три лодки: всички бяха заминали за града.",
            "Писмото написано. Вчера около дома: това е обичайно за града.",
        ):
            self._assert_auto_variants("off", text)
        self._assert_auto_variants("ru", "Он замер у двери. На доске написано мелом: Входът е от другата страна.")
        self._assert_auto_variants("ru", "Написано было на двери: Входът е от другата страна.")
        self._assert_auto_variants("ru", "Я уже знал его ответ: Тук няма място за всички. Старик вздохнул.")

    def test_russian_plural_predicates_support_short_statements(self):
        for text in (
            "Выборы полностью завершены.",
            "Выборы окончательно завершены.",
            "Выборы депутатов завершены.",
            "Выборы завершены без споров.",
            "Документы полностью готовы.",
            "Документы окончательно проверены.",
            "Документы окончательно подписаны.",
            "Результаты полностью объявлены.",
            "Приказы окончательно отменены.",
            "Работы полностью закончены.",
            "Маршруты тщательно изучены.",
            "Материалы окончательно потеряны.",
            "Журналы аккуратно прошиты.",
            "Склады временно закрыты.",
            "Законы официально приняты.",
            "Границы слегка сдвинуты.",
        ):
            self._assert_auto_variants("ru", text)
        self._assert_auto_variants("off", "Готовы, готовы, готовы, готовы.")

    def test_bulgarian_object_pronoun_does_not_license_a_russian_place_name(self):
        for text in (
            "Иван я видя с учител във Варна.",
            "Той я видя на стол във стаята.",
            "Той я заведе при учител във Варна.",
            "Той я срещна с учител във Варна.",
            "Той я помоли за помощ във Варна.",
            "Мария я помоли за помощ във Варна.",
            "Иван я помоли за помощ във Варна.",
            "Иван я видя с приятел в Търново.",
        ):
            self._assert_auto_variants("off", text)
        self._assert_auto_variants("ru", "Я уже был в Велико Търново.")
        self._assert_auto_variants("ru", "Она любит отдыхать в Търново.")

    def test_bulgarian_object_clitic_without_a_hard_sign(self):
        for text in (
            "Той я срещна с приятел на гарата.",
            "Той я помоли за помощ на гарата.",
            "Той я покани на вечеря в града.",
            "Анна я изпрати с приятел на гарата.",
            "Той я чака с приятел на гарата.",
            "Той я видя с учител на гарата.",
            "Той я остави сама на гарата.",
            "Иван я заведе при приятел на гарата.",
            "Мария я помоли за помощ в града.",
            "Иван я покани с приятел в града.",
            "Той я помоли за помощ с приятел: «Ела!»",
        ):
            self._assert_auto_variants("off", text)
        self._assert_auto_variants("ru", "Вечером я уехал на вокзал.")
        self._assert_auto_variants("ru", "Вечером я наконец приехал на вокзал.")
        self._assert_auto_variants("ru", "На рассвете я с другом сел в поезд.")
        self._assert_auto_variants("ru", "К вечеру я с братом добрался до порта.")
        self._assert_auto_variants("ru", "У той двери я заметил незнакомца.")

    def test_russian_subject_can_precede_an_adverb_and_past_verb(self):
        for text in (
            "За обедом я едва удержался от смеха.",
            "За дверью я едва различал шаги.",
            "На рассвете я едва успела добежать до станции.",
            "На рассвете я едва не опоздал на поезд.",
            "На перроне я молча сжал билет.",
        ):
            self._assert_auto_variants("ru", text)
        self._assert_auto_variants("off", "Вчера едва я забеляза в мъглата.")

    def test_russian_subjects_and_verbs_can_govern_a_bulgarian_place_name(self):
        for clause in (
            "Я приехал", "Я приехала", "Я уже приехал", "Он едет", "Она едет", "Они едут",
            "Они работают", "Он учится", "Она учится", "Они учатся", "Он часто ездит", "Она часто гуляет",
        ):
            self._assert_auto_variants("ru", f"{clause} в Велико Търново.")
        self._assert_auto_variants("ru", "Я приехал в Велико Търново вчера.")
        self._assert_auto_variants("ru", "Я приехал в Велико Търново с другом.")
        self._assert_auto_variants("ru", "— Я приехал в Велико Търново.")
        self._assert_auto_variants("ru", "Я живу в Велико Търново уже давно.")
        self._assert_auto_variants("ru", "Он работает в Велико Търново.")
        self._assert_auto_variants("off", "Иван я покани в Търново на вечеря.")

    def test_russian_present_tense_with_a_bulgarian_location(self):
        for text in (
            "Она уже живёт в Велико Търново.",
            "Она уже живёт в центъра на Велико Търново.",
            "Она уже живёт в старом центре Велико Търново.",
            "Она уже живёт в центре города Велико Търново.",
            "Она уже живёт в Велико Търново вместе с мужем.",
            "Она уже живёт одна в Велико Търново.",
            "Он уже несёт письмо в Велико Търново.",
        ):
            self._assert_auto_variants("ru", text)
        self._assert_auto_variants("off", "Тя живее в центъра на Велико Търново.")
        self._assert_auto_variants("off", "Берёт, берёт, берёт, берёт.")

    def test_mongolian_spelling_and_finite_verbs_outweigh_lookalike_nouns(self):
        for text in (
            "Эрэлхэг багш ажил сайн хийв.",
            "Эрэлхэг цэрэг ажил сайн хийв.",
            "Цэрэг уул руу их хурдан явлаа.",
            "Цэрэг гол руу их хурдан явлаа.",
            "Би монгол хэл сайн мэднэ.",
            "Би монгол хэл сайн мэдэв.",
            "Эрэлхэг баатар ажил сайн хийв.",
            "Цэрэг монгол хэл сайн мэднэ.",
            "Эрэлхэг багш уул руу их хурдан явлаа.",
            "Би монгол хэлээ сайн мэднэ.",
            "Би монгол хэл сайн мэддэг.",
            "Эмч уул руу их хурдан явдаг.",
            "Энх уул руу их хурдан явдаг.",
            "Би монгол хэл сайн ойлгодог.",
            "Хааны ордонд их хурал болов.",
            "Борооны дараа их хурал болов.",
            "Зууны эхэнд их хурал болов.",
            "Тэмээний эзэн хашаа руу алхав.",
            "Эвдэрхий тоостой тэрэг гэнэт замаас гарав.",
            "Морьтой цэрэг шинэ замаар холдов.",
            "Морьтой цэрэг их гол гатлав.",
        ):
            self._assert_auto_variants("off", text)
        self._assert_auto_variants("ru", "Поэт молча смотрел на огни.")
        self._assert_auto_variants("ru", "Старый мэр посетил зоопарк.")
        self._assert_auto_variants("ru", "Серый бульдог спал у входа в зоопарк.")

    def test_russian_spelling_outweighs_endings_shared_with_mongolian(self):
        for text in (
            "Первый луч солнца упал на крыши домов.",
            "Старый врач снял очки, выпив стакан воды.",
            "Рыжий мальчик поймал мяч, показал язык, пробежал мимо столов.",
            "Тяжёлый плащ, старый нож, пара сапогов лежали у порога.",
            "Старый князь Голицын снял перчатки, подозвал адъютантов.",
            "Старый драгун рассказывал мальчишкам о битве при Ватерлоо: пушки, дым, крики.",
        ):
            self._assert_auto_variants("ru", text)

    def test_russian_first_person_verb_can_follow_a_modifier(self):
        for text in (
            "Утром я молча собрал чемодан.",
            "Вчера я Марине подарил букет роз.",
            "Летом я каждое утро плавал в озере.",
            "Зимой я иногда ходил на каток с сестрой.",
            "Потом я тебе расскажу одну историю.",
        ):
            self._assert_auto_variants("ru", text)
        self._assert_auto_variants("off", "Анна я изпрати до учител в града.")

    def test_mongolian_and_kyrgyz_spelling_outvotes_borrowed_words(self):
        for text in (
            "Музей, театр, номын сан хотын захиргааны хажууд бий.",
            "Хурандаа Семёнов анхны хурлын даргаар сонгогдож байжээ.",
            "Эмээ галын дэргэд сууж, ааруул хатаав.",
            "Айыл четинде карыя жана анын кызы жашачу.",
        ):
            self._assert_auto_variants("off", text)

    def test_mongolian_possessives_and_comitatives_do_not_supply_russian_endings(self):
        for text in (
            "Тэдний хурдан морь хотод ирэв.",
            "Бидний цэрэг хотод ирэв.",
            "Миний эрэлхэг цэрэг хотод ирэв.",
            "Цэрэг манай хотод ажил хийв.",
            "Цэрэг хотод удаан ажил хийв.",
            "Морьтой цэрэг ажил хийв.",
            "Тэдний морьтой цэрэг хотод ирэв.",
            "Цэрэг морьтой хотод ирэв.",
            "Морьтой эр манай хотод ирэв.",
        ):
            self._assert_auto_variants("off", text)
        self._assert_auto_variants("ru", "Седой рыбак стоял у кромки воды.")
        self._assert_auto_variants("ru", "Пустой вагон покинул ряд старых складов.")

    def test_russian_verb_endings_disambiguate_shared_vowel_spellings(self):
        self._assert_auto_variants(
            "ru", "Синий дым клубился. Рыбак молча грёб. Красный фонарь качался. Порыв ветра погасил огонёк."
        )
        for text in (
            "Ранний снег укрыл белые поля.",
            "Василий вымыл пыльные окна.",
            "Белый пёс обожает зоопарк.",
            "Умный пёс боится вакуума.",
            "Рыбак грёб молча вдоль берега.",
            "Серый ёж бежал вдоль кустов.",
            "Сын мыл бабушкины чашки.",
            "Серый пёс пообедал быстро.",
            "Он прочитал: «Яркий луч осветил белые стены.»",
        ):
            self._assert_auto_variants("ru", text)
        self._assert_auto_variants("off", "Халхын голын эрэгт цэргийн анги ирэв.")

    def test_russian_inflection_supports_a_single_marked_word(self):
        for text in (
            "Тёмные облака сгущались.",
            "Пыльный ветер кружил сухие листья.",
            "Вымытый пол ярко блестел.",
            "Вымытый двор сиял чистотой.",
            "Жёлтый лист медленно кружился.",
            "Он разбил пыльный кувшин.",
            "Он любовался тёмными облаками.",
            "Он прочитал: «Тёмные облака сгущались.»",
        ):
            self._assert_auto_variants("ru", text)
        self._assert_auto_variants("off", "Тёмные, тёмные, тёмные, тёмные.")
        self._assert_auto_variants("off", "На двары стаяла малая хата.")

    def test_mongolian_case_and_verb_endings_without_long_vowels(self):
        for text in (
            "Халхын голд цэрэг ирж, байлдав.",
            "Монголын цэрэг хотод ирэв.",
            "Халхын голын эрэгт их цэрэг оров.",
            "Монголын цэрэг хотод ирж, амарч болов.",
            "Хурлын танхимд санал хураалт эхлэв.",
            "Монголын ардын их хурал эхлэв.",
            "Ээж надад захидал бичив.",
            "Аав ээж хоёр захидал бичив.",
            "Цэрэг хотод ирж хурал хийв.",
            "Монголын цэрэг жагсаал хийв.",
            "1945 он. Цэрэг хурал хийв.",
            "1945 онд цэрэг хурал хийв.",
            "1945 оны намар их хурал эхлэв.",
            "1945 онд Халхын голд цэрэг ирэв.",
            "1945 оны намар Халхын голд цэрэг ирэв.",
            "За, захидлаа тэнд тавиарай.",
            "За, захидал тэнд хэвтэнэ.",
            "Аав охиндоо хандаж ярив. За, явахаасаа урьтаж захидлаа тэнд тавиарай. Орой би очиж авна.",
        ):
            self._assert_auto_variants("off", text)
        self._assert_auto_variants("ru", "Сын врача любил тихий город.")

    def test_short_russian_sentences_can_name_a_bulgarian_place_or_read_a_sign(self):
        for text in (
            "Он всё ещё помнил Велико Търново.",
            "Друзья всё ещё спорили о Велико Търново.",
            "Мы посетили Велико Търново прошлым летом.",
            "Они уже давно жили в Велико Търново.",
            "Всё ещё помню Велико Търново.",
            "Она привезла подарок из Велико Търново.",
            "Он сообщил: «Това е написано за децата» и пожал плечами.",
            "Она ответила: «Това е написано за децата».",
            "Он всё это прочитал на табличке: Велико Търново.",
            "Всё это было написано на вывеске: Това е написано за децата.",
        ):
            self._assert_auto_variants("ru", text)
        self._assert_auto_variants("off", "Тя прочете на табелата: Това е написано за децата.")
        self._assert_auto_variants("off", "Вчера вечер той се прибра във Велико Търново.")

    def test_bulgarian_hard_sign_before_e_and_shared_vocabulary(self):
        for text in (
            "Той сам все говори за съединението.",
            "Сам мой брат все пита за съединението.",
            "Сам мой брат все пита за съединени части.",
            "Той сам много говори за нас и за вас.",
            "Той сам все говори за вас и за приятелите.",
            "Вчера вечер приятелите са в града.",
            "Дали само вчера вечер валя в града?",
            "След много дни вчера вечер видях дома му.",
            "Той сам все говори за вас след работа.",
            "Вчера вечер тихо си стояхме в стаята и говорихме за лятото.",
        ):
            self._assert_auto_variants("off", text)
        for text in (
            "Он сам говорил про съезд депутатов.",
            "Они много дали той школе, когда работали там.",
            "Она после той встречи много читала.",
            "У той двери стояла сестра.",
            "Маша много читала при свечах.",
            "Мы искали свежий след в снегу.",
        ):
            self._assert_auto_variants("ru", text)

    def test_russian_that_is_abbreviation_does_not_count_as_a_bulgarian_word(self):
        self._assert_auto_variants(
            "ru",
            "Било восемь. Учитель, т. е. руководитель хора, долго держал ноту си. "
            "Потом скрипач взял смычок, а пианист посмотрел на часы. Это был последний прогон.",
        )
        self._assert_auto_variants("off", "Вчера около дома си той каза, че е тихо.")
        self._assert_auto_variants("ru", "Он перечислил ноты, т. е. до, ре, ми, фа, соль, ля, си и т. д.")

    def test_short_bulgarian_insertions_keep_russian_prompts_for_the_book(self):
        scene = (
            "Она долго стояла у окна. Потом зажгла лампу и посмотрела, что лежало на столе. "
            "Он уже снял пальто, но всё ещё прислушивался к шуму на лестнице. "
        )
        for insertion in (
            "На обложке было написано: «Това е написано за децата». ",
            "На станции она посмотрела на табличку: «Велико Търново». ",
            "Поезд остановился в Велико Търново. ",
            "На вывеске стояло: Това е написано за децата. ",
        ):
            with self.subTest(insertion=insertion):
                book = scene * 55 + insertion + scene * 55
                self.assertEqual("ru", lpp.resolve_book_prompt_language("auto", book))

    def test_bulgarian_spellings_still_reject_bulgarian_books(self):
        scene = (
            "Тя беше там, но братът каза, че това е написано от друг човек. "
            "Навън валеше дъжд, а той стоеше до прозореца и чакаше да се върне сестра му. "
        )
        self.assertEqual("off", lpp.resolve_book_prompt_language("auto", scene * 150))

    def test_bare_parentheses_and_wrapped_closers_in_surnames(self):
        for code, passage in (
            ("es", "El padre de {amb} vive en el valle. El abuelo de {els} vuelve en el tren."),
            ("it", "Il padre di {amb} era sotto il balcone. Il nonno di {els} era dietro la porta."),
        ):
            for before, after in (("(", ")"), ("\n(", ")"), ("(«", "\n»)"), ("( «", "» )")):
                self._assert_auto_variants(code, passage.format(amb=f"{before}Amb{after}", els=f"{before}Els{after}"))
        self._assert_auto_variants("off", "El pare de (Amb) va entrar al pati amb els nens. El cosí va pel carrer.")

    def test_galician_spelling_survives_uppercase_and_shared_contractions(self):
        self._assert_auto_variants("off", "Os nenos van á escola ás oito da mañá, mais non comen nada no patio.")
        self._assert_auto_variants(
            "off", "Na aldea ninguén sabía que o vello pescador gardaba unha carta no fondo do baúl.",
        )
        self._assert_auto_variants("pt", "O barco partiu ás onze da manhã e voltou á vila ao cair da noite.")

    def test_russian_reporting_verbs_and_dialogue(self):
        for passage in (
            "Она не промолвила «ещё раз, всё сначала».",
            "Она шепнула: «Скажи ему „дождь“, если надо».",
            "Там написано: «Она читала книгу».",
            "Как там сказано: «Он сказал правду».",
            "Там написано: «Я люблю тебя».",
            "Там написано: «Вы читали книгу».",
            "В книге написано: «Мы уходим домой».",
            "Там написано: «Птицы улетают на юг».",
            "Мама крикнула: «Дождь скоро кончится, не бойся».",
        ):
            self._assert_auto_variants("ru", passage)

    def test_bounded_compound_names_and_adjacent_quote_openers(self):
        for amb, els in (
            ("(Amb Pel)", "(Els Pel)"), ("«Amb Pel»", "«Els Pel»"), ("«Amb»", "«Els»"),
            ("(«Amb Pel»)", "(«Els Pel»)"), ("«Amb\nPel»", "«Els\nPel»"),
        ):
            gap = "" if amb == "«Amb»" else " "
            self._assert_auto_variants(
                "it", f"Il padre di{gap}{amb} era nel cortile. Il nonno di{gap}{els} era dietro la porta.",
            )
            self._assert_auto_variants(
                "es", f"El padre de{gap}{amb} vive en el valle. El abuelo de{gap}{els} vuelve en el tren.",
            )
        self._assert_auto_variants("off", "El pare de (Amb) va entrar al pati amb els nens. El cosí va pel carrer.")

    def test_reporting_clauses_on_either_side_of_a_quote(self):
        for passage in (
            "«Ты вернёшься завтра?» — шепнула она.",
            "Она спросила — «Где же ты был вчера?»",
            "Она написала: „Я больше сюда не приду“.",
            "Он прошептал: «Я уже всё знаю, но ты молчи».",
        ):
            with self.subTest(passage=passage):
                self._assert_auto_variants("ru", passage)
        self._assert_auto_variants("off", "Там е написано: «Ты мне напишешь после завтрака?»")

    def test_complete_wrappers_can_contain_longer_compound_surnames(self):
        for amb, els in (
            ("(«Amb De Pel»)", "(«Els Van Pel»)"), ("«Amb Del Pel»", "«Els De Pel»"),
        ):
            with self.subTest(amb=amb, els=els):
                self._assert_auto_variants(
                    "it", f"Il padre di {amb} era dietro la porta. Il nonno di {els} era nel cortile.",
                )

    def test_reporting_verbs_and_quoted_paragraphs(self):
        for verb in ("воскликнула", "пробормотала", "проговорила", "произнесла", "закричала",
                     "заметила", "добавила", "зашептала", "прошептала"):
            self._assert_auto_variants("ru", f"Она {verb}: «Он сказал правду».")
        self._assert_auto_variants("ru", "Там написано:\n\n«Он сказал правду».")
        self._assert_auto_variants("ru", "Она написала: «Я завтра не приду».")
        self._assert_auto_variants("ru", "Марина прошептала: «Ты видел книгу?»")
        self._assert_auto_variants("ru", "На двери написано: «Вход закрыт».")
        self._assert_auto_variants("ru", "«Ты видел эту книгу?» — спросила она.")
        self._assert_auto_variants("ru", "«Есть суп», — написано на листке.")
        self._assert_auto_variants("ru", "В газете написано: «Погода будет тёплой».")
        self._assert_auto_variants("ru", "Она громко крикнула: «Стой!».")
        self._assert_auto_variants("ru", "Там написано слово «роман».")
        self._assert_auto_variants("off", "Там е написано:\n\n«Он сказал правду».")

    def test_reporting_verbs_allow_an_adverb_or_object(self):
        for report in (
            "Она буркнула", "Она процедила", "Она вскрикнула", "Она хихикнула", "Она бормотала",
            "Она забормотала", "Она спросила тихо", "Тихо спросила она", "Она спросила сестру",
        ):
            self._assert_auto_variants("ru", f"{report}: «Он сказал правду».")
        self._assert_auto_variants("ru", "«Ты вернёшься завтра?»\n— тихо спросила она.")
        self._assert_auto_variants("ru", "«Зачем включили свет?» — пробормотал он.")
        self._assert_auto_variants("ru", "Марта написала: «Зачем включили свет?»")
        self._assert_auto_variants("ru", "Она при встрече с Су спросила: «Зачем повернули назад?»")
        self._assert_auto_variants("off", "Там е написано: «Он сказал правду».")

    def test_long_wrapped_surnames_stay_inside_their_brackets(self):
        text = "Il padre di («Amb de la del Pel») era dietro la porta. Il nonno di «Els Van Pel» era nel cortile."
        self._assert_auto_variants("it", text)

    def test_preposed_speech_verbs_and_named_speakers(self):
        for text in (
            "Спросила она:\n\n«Ты повернёшь сюда утром?»",
            "Марта сказала: «Я завтра не приеду».",
            "«Я завтра не приду» — сказала Вера.",
        ):
            self._assert_auto_variants("ru", text)
        self._assert_auto_variants("off", "Там е написано:\n\n«Ты повернёшь сюда утром?»")

    def test_well_formed_square_brackets_can_wrap_a_compound_surname(self):
        passage = "Il padre di [«Amb de Pel»] era dietro la porta. Il nonno di [«Els Van Pel»] era nella casa."
        for sample in (passage, passage.upper()):
            self.assertEqual("it", lpp.resolve_book_prompt_language("auto", sample))

    def test_portuguese_plural_loans_and_hausa_consonants(self):
        for text in (
            "O sushi da barraca fica na mesa ao lado dos kits de sashimi, mas ninguém toca na comida.",
            "O sushi da banca chega na mesa. O sashimi sai da casa. Os rapazes de shorts vão embora cedo.",
            "O sushi da casa chega na bandeja; sashimi sai da cozinha, e os kits ficam na mesa.",
            "O sushi da casa chega na mesa. O shawarma sai da banca, e os kits ficam na loja.",
        ):
            self._assert_auto_variants("pt", text)
        self._assert_auto_variants("off", "Da na ga tsuntsu da na ga tsamiya da na dawo da su gida.")
        self._assert_auto_variants("off", "Da safe na ga tsuntsu da dare na sha ruwan tsamiya.")
        self._assert_auto_variants("off", "Da safe na ji tsuntsu a kan tsamiya da rana na koma can.")

    def test_grammar_distinguishes_passages_with_shared_articles(self):
        for text in (
            "Na beira do mar, as luces da vila reflectían nas ondas e os barcos do porto voltaban no luscofusco.",
            "Os homes saíron cedo cara ao mercado. O pan vendíase rápido e as nais regresaban contentas "
            "ao fogar. Na praza os cativos corrían ata que escurecía.",
            "Les cases del poble són les cases que les dones deien que estaven tancades des de febrer.",
            "El text de la publicació parla de la llibertat en el món actual.",
            "Da safe na je da Audu na sayi shinkafa da wake a kasuwa.",
            "Da qom na qalo da qalaxanaq na qota da laya na talec.",
            "Da safe na zo da kaya da yawa na je gida da kowa.",
            "As persoas da vila volven á casa dos amigos no centro da cidade.",
            "Les portes del carrer són les portes que les dones volen que pintem ara.",
            "Da safe na ɗauki ƙaramin kwando na tafi gona da Musa da Ali.",
            "Da safe na tafi da wani mutum daga gidanmu na dawo da dare.",
            "De man die het huis der buren zag, wist niet dat de hond die hij zocht bij ons zat.",
            # Shared contractions still dominate this synthetic sequence.
            "da na da na da na do dos da na mutum daga",
        ):
            with self.subTest(text=text):
                self.assertIsNone(lpp.resolve_active_language_pack("auto", source_text=text))

    def test_da_and_na_with_hausa_or_toba_particles_are_not_portuguese(self):
        # Synthetic word sequences, including the contractions that drive the false match.
        for text in (
            "Na tafi kasuwa da Musa da safe, kuma na dawo da littafi da takarda. Ya ce ba zai zo ba.",
            "da huo na laya da so na talec da ca na nache",
            "Da qa na talec da loq na laya da yate na loma da tala.",
        ):
            with self.subTest(text=text):
                self.assertEqual("", lpp.detect_book_language(text))
        portuguese = "A luz da janela da cozinha refletia na água da fonte na praça da vila."
        self.assertEqual("pt", lpp.detect_book_language(portuguese))

    def test_short_cyrillic_needs_russian_words_even_inside_the_russian_alphabet(self):
        cases = {
            "mn": "Тэр хаалганы дэргэд зогсоод хуучин байшингийн дээвэр дээр орох борооны чимээг чагнав.",
            "be": "Гэта была цёплая ноч, там ля лесу стаяла хата.",
            "be_shared": "Там была высокая сасна, а пад сасной стаяла малая хата.",
            "uk": "Там було тихо, коли вона стояла перед старим будинком.",
            "bg": "Там пред вратата или при прозореца спи котката.",
            "sr": "Она седи за столом или спава под дрветом.",
            "bg_ru": "Беше пълен дворът. Она уже дома.",
            "repeated": "ыЭё" * 10,
            "one_word": "Это " * 12,
        }
        for label, text in cases.items():
            with self.subTest(case=label):
                self.assertEqual("", lpp.detect_book_language(text))
        for text in (
            "Она уже вернулась домой.",
            "ВЪЕЗД ВО ДВОР ЗАКРЫТ, ОНА УЖЕ ДОМА.",
            "Мы вышли из дома и пошли к остановке.",
            "Старик вышел на крыльцо. Звёзды горели в небе, словно угольки.",
            "Тёмные крыши блестели под луной. В переулке шуршали листья.",
            "Это не ветер. Это стук колёс.",
            "Анна вышла на улицу и посмотрела на звёзды.",
            "Ёлка стояла в углу комнаты, и дети ждали праздника.",
            "Вечер был тихим, и звёзды ярко светили над лесом.",
            "Ты была там, а мы ждали на станции.",
        ):
            with self.subTest(text=text):
                self.assertEqual("ru", lpp.detect_book_language(text))

    def test_shared_pronouns_allow_russian_prose_but_not_serbian(self):
        for text in (
            "Она пришла после него и села у двери. Он молчал, или они говорили слишком тихо? "
            "Она посмотрела на него и тихо вздохнула. После такого вечера они не будут вместе.",
            "— Она пришла после него? — спросил Иван тихо. — Да, она пришла после, — кивнула Анна. "
            "— Они или он? — спросил Иван снова. — Они, — прошептала Анна и посмотрела в окно. "
            "— А он придёт после обеда? — спросил Иван. — Он придёт после, — снова кивнула Анна.",
            "Он и она пришли после обеда.",
        ):
            with self.subTest(text=text):
                self.assertEqual("ru", lpp.detect_book_language(text))
        serbian = "Он и она су отишли после у град. "
        self.assertEqual("", lpp.detect_book_language(serbian * 6))

    def test_russian_spelling_and_grammar_support_short_passages(self):
        for text in (
            "За крышей дым, под крышей мышь, а на пороге рыжий кот.",
            "Вдали горы, высокие сосны и светлый дом.",
            "Маша открыла окно и посмотрела на тихий сад.",
            "Около дома были видны крыши сараев.",
            "Дым вдали, серый кот, тёмный лес.",
            "На небе звёзды, над домом дым.",
            "Тихий вечер и светлая полоса за рекой.",
            "В саду тишина, на крыльце дым и шум листвы.",
            "Я хотел бы увидеть вершину до рассвета.",
            "Кто хотел бы начать разговор первым?",
            "Они увидели их у порога старого дома.",
            "Кто написал письмо сестре вчера?",
            "Помню, как в лодке сидела девочка.",
            "Ты увидишь их на берегу у реки.",
            "Кофе бы, пирог, конфеты, бананы.",
            "Она уже дома, а брат в школе.",
            "Мы ждали, а ты была далеко.",
        ):
            with self.subTest(text=text):
                self.assertEqual("ru", lpp.detect_book_language(text))

    def test_shared_cyrillic_grammar_cannot_supply_russian_evidence(self):
        for text in (
            "Все не намирам никого у дома и не знам как да поискам помощ.",
            "Все не знам как да намеря някого там, или да чакам до сутринта.",
            "Все пак децата вече си легнали, но не спят.",
            "Там сестра работеше, а брат не дойде.",
            "Там сестра працювала, а брат не прийде.",
            "Там сястра працавала, а брат не прыйдзе.",
            "Там пад дахам стаяла хата, а за ёй раслі сосны.",
            "Там была старая хата, а на ганку спала малая котка.",
            "Там не работили, а седели и говорили.",
            "Он и она радили, ходали и певали.",
            "Уже давно не працювала, а вчора заговорила.",
            "Там тихий хлопчик працював, а брат не прийде.",
            "Там тихий хлопчик готувався, а сестра не працювала.",
            "Там още не са дошли родителите.",
            "На гору насувався тихий туман.",
            "Там не чекали, а сидели и гледали.",
            "В и на ыыыы эээээ ёёёё ыыыы эээээ.",
            "На ыыб ыыб ыыб ыыб ыыб ыыб ыыб.",
        ):
            with self.subTest(text=text):
                self.assertEqual("off", lpp.resolve_book_prompt_language("auto", text))

    def test_short_russian_clauses_only_activate_above_the_letter_minimum(self):
        for text in ("Она после обеда молчит.", "Ты там босиком, а мы дома.", "Вы там с тётей, а мы дома."):
            for sample in (text, text.upper()):
                self.assertEqual("", lpp.detect_book_language(sample))
            self._assert_auto_variants("ru", (text + "\n") * 2)

    def test_bulgarian_and_ukrainian_shared_words_do_not_select_russian(self):
        for text in (
            "Все още не знам какво да правя, но после ще разбера.",
            "Тя все още не е сигурна какво да каже или направи.",
            "Той все още както него не може да разбере защо после всичко се случи.",
            "Все още не мога да разбера какво става тук или там.",
            "Все не знам как да стигна там.",
            "Вона уже там, а брат скоро прийде.",
        ):
            with self.subTest(text=text):
                self.assertEqual("", lpp.detect_book_language(text))

    def test_korean_with_minor_kana_loanword_still_detects_korean(self):
        ko_with_kana = (
            SAMPLES["ko"]
            + " 지수는 책상에 놓인 メモ를 집어 들며 잠시 생각에 잠겼다."
        )
        self.assertEqual("ko", lpp.detect_book_language(ko_with_kana))

    def test_russian_with_wiki_section_headings_still_detects_russian(self):
        wiki_ru = "\n".join([
            "== Глава 1 ==",
            SAMPLES["ru"],
            "== Глава 2 ==",
            SAMPLES["ru"],
            "== Глава 3 ==",
            SAMPLES["ru"],
        ])
        self.assertEqual("ru", lpp.detect_book_language(wiki_ru))

    def test_foreign_diacritics_do_not_override_stopword_winner(self):
        text = (
            "The travelers stayed near the quiet hall for the rain and waited with their bags. "
            "One visitor carried a tiny brochure labeled für Päärynä, höyry, päivä, äkkiä, yössä, tänään."
        )
        self.assertEqual("en", lpp.detect_book_language(text))

    def test_english_notices_around_a_book_do_not_decide_its_language(self):
        notice = SAMPLES["en"] + "\n"
        for code, sample in SAMPLES.items():
            for label, book in (
                ("marked", notice * 20 + "*** START OF THIS EBOOK ***\n" + (sample + "\n") * 30
                 + "*** END OF THIS EBOOK ***\n" + notice * 60),
                ("unmarked", notice * 12 + (sample + "\n") * 400 + notice * 12),
            ):
                with self.subTest(code=code, layout=label):
                    self.assertEqual(code, lpp.detect_book_language(book))

    def test_detection_sample_is_bounded_on_large_books(self):
        large_en = (SAMPLES["en"] + "\n") * 8000
        self.assertGreater(len(large_en), 1_000_000)
        bounded = lpp._get_detection_sample(large_en)
        self.assertLessEqual(len(bounded), lpp.DETECT_SAMPLE_CHARS + 2)
        self.assertEqual("en", lpp.detect_book_language(large_en))
        # Sampling start/middle/end detects mixed books even if the middle differs.
        mixed_large = (SAMPLES["fr"] + "\n") * 1500 + (SAMPLES["ru"] + "\n") * 2000 + (SAMPLES["fr"] + "\n") * 1500
        self.assertEqual("", lpp.detect_book_language(mixed_large))

    def test_sample_edges_do_not_supply_partial_words(self):
        for word in ("sushi", "какаду"):
            with self.subTest(word=word):
                book = (word + " ") * 3071
                sample = lpp._get_detection_sample(book)
                self.assertEqual({word}, set(sample.split()))
                self.assertEqual(3, len(sample.split("\n")))
        # Script detection also supports long runs with no word separators.
        self.assertEqual("zh", lpp.detect_book_language("天空" * 8000))
        aligned = "word " * (lpp.DETECT_SLICE_CHARS // 5)
        self.assertEqual("\n".join([aligned] * 3), lpp._get_detection_sample(aligned * 4))
        # Punctuation in a shared phrase must not change the surrounding language.
        for gap in ("\n", "\r", ". ", ", "):
            self._assert_auto_variants("es", f"El tren va{gap}arribar al puerto en el centro de la ciudad.")
        phrase = "EL PARE VA ARRIBAR A CASA AMB EL NEN DEL CARRER EN UN COTXE."
        self.assertEqual("", lpp.detect_book_language((phrase + "\n") * (lpp.DETECT_SAMPLE_CHARS // len(phrase) + 2)))

    def test_russian_combining_acute_stress_marks_keep_russian_pack(self):
        # Combining acute stress marks (U+0301) must not split Cyrillic words into
        # Bulgarian-looking fragments such as "се" and "ние" (#4330).
        stressed_ru_samples = (
            (
                "Се\u0301льское у\u0301тро нача\u0301лось ти\u0301хо. Пото\u0301м они\u0301 до\u0301лго "
                "сиде\u0301ли на скаме\u0301йке и слу\u0301шали ве\u0301чернее пе\u0301ние птиц в ста\u0301ром саду\u0301. "
                "Реше\u0301ние было просты\u0301м, но вре\u0301мя уже\u0301 уходи\u0301ло."
            ),
            (
                "В зда\u0301нии бы\u0301ло ти\u0301хо. Се\u0301льское собра\u0301ние реши\u0301ло ждать до ве\u0301чера. "
                "Ста\u0301рое се\u0301дло лежа\u0301ло у две\u0301ри."
            ),
            (
                "В ста\u0301ром до\u0301ме жи\u0301ли ти\u0301хо, т. е\u0301. почти\u0301 не выходи\u0301ли "
                "на у\u0301лицу и чита\u0301ли до\u0301лгими вечера\u0301ми."
            ),
        )
        for text in stressed_ru_samples:
            self._assert_auto_variants("ru", text)

        # Slice-boundary trimming must treat U+0301 as part of the Cyrillic word.
        stressed_word = "се\u0301льское"
        self.assertTrue(lpp._splits_detection_word(stressed_word, 2))
        self.assertTrue(lpp._splits_detection_word(stressed_word, 3))
        self.assertEqual({stressed_word}, set(lpp._get_detection_sample((stressed_word + " ") * 3000).split()))

        # Unsupported Cyrillic languages stay rejected even with stress or grave marks.
        for unsupported in (
            "В съ\u0301щата су\u0301трин тя до\u0301йде в къ\u0301щата и ка\u0301за, че вси\u0301чки ще ча\u0301кат до вечерта\u0301.",
            "Тя му ка\u0300за, че и\u0300ма писмо от него, но той не знаеше защо не е дошло навреме и какво трябва да направи.",
            "У ве\u0301ликому мі\u0301сті жи\u0301ли дру\u0301зі, які що\u0301дня ходи\u0301ли до бібліоте\u0301ки і чи\u0301тали ста\u0301рі кни\u0301ги.",
            "У ста\u0301рој ку\u0301ћи ни\u0301је би\u0301ло ни\u0301кога, а де\u0301ца су ду\u0301го седе\u0301ла и че\u0301кала у со\u0301би.",
            "У ста\u0301рай ха\u0301це жы\u0301лі лю\u0301дзі, які\u0301я ко\u0301жны дзе\u0301нь хадзі\u0301лі ў лес па грыбы\u0301.",
        ):
            with self.subTest(unsupported=unsupported):
                self.assertEqual("", lpp.detect_book_language(unsupported))

    def test_whole_book_latin_threshold_recovers_literary_and_archaic_books(self):
        # Build synthetic literary/archaic passages with density between 0.05 and 0.08
        # (below the short-sample floor of 0.08/0.12) and >= 12 distinct stopwords.
        # Filler words use pure letters so _WORD_RE counts one token per filler word.
        def make_sparse_book(stops, filler_count):
            tokens = list(stops)
            block = []
            for idx in range(filler_count):
                block.append("zqxwv")
                if idx % 15 == 0:
                    block.append(tokens[(idx // 15) % len(tokens)])
            return " ".join(block)

        it_stops = ("il", "lo", "gli", "della", "dello", "degli", "delle", "che", "non",
                    "sono", "era", "disse", "chiese", "rispose", "questo", "questa")
        pt_stops = ("os", "as", "um", "uma", "do", "da", "dos", "das", "no", "na", "em",
                    "ao", "pelo", "pela", "não", "são", "foi", "disse", "perguntou", "respondeu")
        pl_stops = ("nie", "się", "jest", "był", "była", "było", "oraz", "jestem", "tego",
                    "jak", "ale", "czy", "już", "tylko", "przez", "powiedział", "powiedziała", "jego")

        for code, stops in (("it", it_stops), ("pt", pt_stops), ("pl", pl_stops)):
            sparse_long = make_sparse_book(stops, 640)
            sparse_short = make_sparse_book(stops, 240)
            words = lpp._WORD_RE.findall(sparse_long.lower())
            density = sum(1 for word in words if word in lpp._LATIN_STOPWORDS[code]) / len(words)
            with self.subTest(code=code):
                self.assertGreaterEqual(len(words), lpp.LONG_LATIN_SAMPLE_WORDS)
                self.assertGreaterEqual(density, lpp.LONG_LATIN_MIN_STOP_RATIO)
                self.assertLess(density, 0.08)
                self.assertEqual(code, lpp.detect_book_language(sparse_long))
                self.assertEqual(code, lpp.resolve_book_prompt_language("auto", sparse_long))
                self.assertEqual("", lpp.detect_book_language(sparse_short))

        # Verify exact 499-word vs 500-word boundary for the long-sample threshold.
        def make_exact_words(stops, total_words, stop_count):
            tokens = [stops[i % len(stops)] for i in range(stop_count)]
            tokens += ["zqxwv"] * (total_words - stop_count)
            return " ".join(tokens)

        self.assertEqual("", lpp.detect_book_language(make_exact_words(pl_stops, 499, 30)))
        self.assertEqual("pl", lpp.detect_book_language(make_exact_words(pl_stops, 500, 30)))
        # Fewer than 12 distinct stopwords must still abstain on a 600-word sample.
        self.assertEqual("", lpp.detect_book_language(make_exact_words(pl_stops[:11], 600, 40)))
        # Weak runner-up margin (< 2.0x) must abstain on a 600-word sparse sample.
        mixed_sparse = (
            " ".join(pl_stops[i % len(pl_stops)] for i in range(36))
            + " "
            + " ".join(it_stops[i % len(it_stops)] for i in range(24))
            + " "
            + " ".join(["zqxwv"] * 540)
        )
        self.assertEqual("", lpp.detect_book_language(mixed_sparse))

        # Parallel bilingual sparse books where a second supported language also reaches
        # >= 12 distinct stopwords must abstain even when the leader holds a >= 2x margin.
        bilingual_sparse = (
            " ".join(pt_stops[i % len(pt_stops)] for i in range(60))
            + " "
            + " ".join(it_stops[i % len(it_stops)] for i in range(24))
            + " "
            + " ".join(["zqxwv"] * 560)
        )
        self.assertEqual("", lpp.detect_book_language(bilingual_sparse))

        # Unsupported whole-length Catalan, Galician, Czech, and Ladino texts must still abstain.
        unsupported_long = (
            "Les dones de la comunitat que viuen al poble tenen el dret de triar els seus representants. "
            * 40,
            "Os homes da aldea que viven na praza teñen o dereito de traballar con liberdade. "
            * 40,
            "Když lidé přišli do města, našli starou školu u řeky a mluvili s učitelem o dětech. "
            * 40,
            "Kada persona tiene el derecho a la libertad i a la djustisia en su paiz kon toda la famiya, "
            "porke dinguno no puede kitar la palavra ni las kreensias sovre el mundo. "
            * 25,
        )
        for text in unsupported_long:
            with self.subTest(unsupported=text[:40]):
                self.assertEqual("", lpp.detect_book_language(text))

    def test_asturian_aragonese_and_occitan_do_not_select_spanish_pack(self):
        # Close Iberian and Occitan relatives must abstain instead of attaching Spanish (#4290).
        unsupported_cases = (
            # Asturian medium narrative & short dialogue
            (
                "Al amanecer, los pescadores salieron del puertu colos sos redes y los sos barcos vieyos. "
                "La borrina cubría entá les llombes, pero el vientu empezó a soplar dende l'este. "
                "Cuando llegaron a la bahía, el cielu abrióse y el mar rellució como un espeyu tranquilo. "
                "Naide faluó mientres un ratu, sacante'l vieyu que recordaba otres tormentes."
            ),
            "—¿Ónde dexé les llaves? —preguntó Marta. —Creo que tán sobre la mesa de la cocina —respondió'l so hermanu.",
            "El neñu abrió el llibru vieyu y atopó una carta d'un amigu que vivía nun pueblu pequeñu de la montaña. Nun sabía si dir pel camín llargu o tornar pa casa.",
            "Dende que llegaron, nun tuvieron tiempu pa falar con naide. Los sos vecinos taben trabayando nel güertu colos fíos.",
            # Aragonese short dialogue & unseen narrative
            "—¿An has deixau as claus? —preguntó Marta. —Creo que son sobre a mesa d'a cocina —respondió o suyo chirmán.",
            "A muller salió d'a suya casa cuan o sol encomenzaba a baixar por as montanyas. Os suyos fillos l'asperaban en a plaza d'o lugar.",
            "—¿Ón has trobau o libro? —preguntó Chusé. —Yera sobre a mesa chunta d'a finestra —respondió a suya mai.",
            # Occitan short narrative & unseen sentences
            "Los pescadors sortiguèron del pòrt al matin, e las rets èran sobre la taula en un racant escur.",
            "La dròlla dobriguèt la fenèstra e regardèt lo camin blanc de nèu. Son fraire èra partit abans lo jorn per trobar un mètge al vilatge vesin.",
            "Aquel ser, los amics se trobèron dins l'ostal del vielh marin e parlèron totjorn de la mar.",
            # Typographic curly apostrophe (U+2019) elisions in Asturian, Aragonese, and Occitan
            "Al amanecer, los barcos salen del mar dende l\u2019este, pero ella es una amiga del sur.",
            "El barco ye grande sobre l\u2019agua, pero ella mira al sur en el mar.",
            "Los barcos son dins l\u2019aiga al sur, pero ella mira una nave del mar.",
        )
        for text in unsupported_cases:
            for variant in (text, text.upper()):
                with self.subTest(text=variant[:60]):
                    self.assertEqual("", lpp.detect_book_language(variant))
                    self.assertEqual("off", lpp.resolve_book_prompt_language("auto", variant))

        # Genuine Spanish controls (including close-call pronouns, homographs, Rioplatense voseo,
        # and isolated foreign names) must keep the Spanish pack.
        spanish_controls = (
            "—¿Dónde dejé las llaves? —preguntó Marta. —Creo que están sobre la mesa de la cocina —respondió su hermano.",
            "Al amanecer, los pescadores salieron del puerto con sus redes y sus barcos viejos. La niebla cubría las colinas, pero el viento empezó a soplar.",
            "Los padres les contaron una historia antigua sobre el viejo barco que navegaba cerca del puerto durante el invierno.",
            "Los soldados no podían salir del campamento, so pena de recibir un castigo muy severo del capitán.",
            "—¿Vos sos el hermano de Marta? —preguntó el hombre. —Sí, soy yo, y vos sos el vecino nuevo del barrio —respondió Carlos.",
            "El espíritu de la tribu se sentía en el viento. Los ancianos les contaron la historia cerca de la casa de d'Artagnan.",
            "El camarero les trajo el menú del día con una sonrisa. Todos los clientes comieron en el restaurante L'Étoile.",
            "En la pequeña cocina de la casa, la abuela preparaba el café y un poco de crème con mucho cariño para los niños.",
            "El mapa de Lluçà ocupa el centro del mural. El de Vallès ocupa un lateral.",
            "El frío en los polos es extremo, pero ella les dio una manta en el barco del sur.",
            "En el huerto, el agua riega las coles, pero ella les sirve una sopa en el plato del día.",
            "El sudor sale por cada poro en el calor del verano, pero ella les da una toalla fresca.",
            "El capitán encara el problema en el mar, pero ella os mira sobre la cubierta del barco.",
            "El capitán plegó el mapa sobre la mesa, pero ella os espera en el puerto del sur.",
            "En el libro de Rousseau sobre el contrato social, ella os explica una idea del siglo pasado.",
            "El landau de d'Artagnan cruzó el puente al amanecer, pero ella es una dama del sur.",
            "El doctor Moreau dejó el sobre en el bureau de la sala, pero ella es una testigo del caso.",
            "¡Cambiá el plan y confiá en ella! El tren en el sur es lento, pero ella sale al amanecer.",
            "El pintor Juliá y la doctora Sarriá viven en el centro, pero ella es una amiga del museo.",
            "En el viaje a Machu Picchu, el frío es duro como en los polos, pero ella ama el cielo del sur.",
            "Hacia la ciudad, el señor Deu y la señora Bòn miran el mar, pero el barco es viejo.",
            "Dende el puerto, el espíritu de la tribu es fuerte, pero ella mira el mar del sur en el barco.",
        )
        for text in spanish_controls:
            for variant in (text, text.upper()):
                with self.subTest(spanish=variant[:60]):
                    self.assertEqual("es", lpp.detect_book_language(variant))
                    self.assertEqual("es", lpp.resolve_book_prompt_language("auto", variant))


class BraceSafetyAndQuoteStyleTests(unittest.TestCase):
    def test_json_examples_never_break_format_or_brace_validator(self):
        for pack in lpp.list_language_packs():
            for american_copy in (False, True):
                with self.subTest(code=pack.code, american_copy=american_copy):
                    params = LLMGenParams(
                        segmentation="llm",
                        prompt_language=pack.code,
                        quotation_style="›‹" if american_copy else "",
                    )
                    marks = (
                        BookMarks(text="›Hallo‹", copy="“Hallo”")
                        if american_copy else None
                    )
                    qa = {"marks": marks} if marks else None
                    payload = "“Hallo”" if american_copy else "›Hallo‹"
                    sys_prompt, usr_template = tp.get_segment_request_prompts(
                        params, chunk=payload, quote_analysis=qa, payload_text=payload
                    )
                    self.assertIn('{"type":', sys_prompt)
                    self.assertIn("}", sys_prompt)
                    # User template stays untouched and valid for str.format and brace validation.
                    validate_prompt_template_braces(usr_template, ("chunk",), step="Step 1", preset="default")
                    rendered_user = usr_template.format(chunk="Sample {braces} text.")
                    self.assertIn("Sample {braces} text.", rendered_user)
        with self.assertRaises(PromptTemplateBraceError):
            validate_prompt_template_braces("Bad {json} {chunk}", ("chunk",), step="Step 1", preset="custom")

    def test_quotestyle_american_copy_variant_activates_only_when_payload_rewritten(self):
        native_disallowed = ("«", "»", "„", "‚", "›", "‹", "「", "」", "『", "』")
        for pack in lpp.list_language_packs():
            for ex in pack.step1_examples_american_copy:
                with self.subTest(code=pack.code, source=ex.source):
                    for mark in native_disallowed:
                        self.assertNotIn(mark, ex.source, (pack.code, mark, ex.source))

        # Rewritten German chunk using ›‹ -> “”
        native_text = "›Wir müssen gehen‹, sagte Erik."
        copy_text = get_plain_copy(native_text, "›‹")
        self.assertEqual("“Wir müssen gehen”, sagte Erik.", copy_text)
        marks = BookMarks(text=native_text, copy=copy_text)
        qa = {"marks": marks}
        params = LLMGenParams(segmentation="llm", prompt_language="de", quotation_style="›‹")

        # When payload IS the rewritten American copy, activate american_copy examples/rules.
        self.assertTrue(lpp.uses_american_copy_payload(params, quote_analysis=qa, payload_text=copy_text))
        sys_am, _ = tp.get_segment_request_prompts(params, chunk=copy_text, quote_analysis=qa, payload_text=copy_text)
        self.assertIn("normalized American quotes", sys_am)
        self.assertIn("“Wir müssen gehen”", sys_am)
        self.assertNotIn("„Wir müssen gehen“", sys_am)

        # When payload IS the original native marks (live segment_chunk behavior), stay on native pack.
        self.assertFalse(lpp.uses_american_copy_payload(params, quote_analysis=qa, payload_text=native_text))
        sys_nat, _ = tp.get_segment_request_prompts(params, chunk=copy_text, quote_analysis=qa, payload_text=native_text)
        self.assertNotIn("normalized American quotes", sys_nat)
        self.assertIn("„Wir müssen gehen“", sys_nat)

        # Without quotation_style or marks, stay on native pack.
        self.assertFalse(lpp.uses_american_copy_payload(
            LLMGenParams(prompt_language="de"), quote_analysis=qa, payload_text=copy_text
        ))
        self.assertFalse(lpp.uses_american_copy_payload(params, quote_analysis=None, payload_text=copy_text))

        # Live segment_chunk sends marks.text, so system prompt matches native marks in the payload.
        reply = [{"type": "SPOKEN", "text": "Wir müssen gehen"}, {"type": "NARRATOR", "text": ", sagte Erik."}]
        client = MagicMock()
        client.chat.completions.create.return_value = SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=json.dumps(reply)), finish_reason="stop")]
        )
        result = tp.segment_chunk(client, "test-model", native_text, params, quote_analysis=qa)
        self.assertTrue(result)
        messages = client.chat.completions.create.call_args.kwargs["messages"]
        self.assertIn("„Wir müssen gehen“", messages[0]["content"])
        self.assertNotIn("normalized American quotes", messages[0]["content"])
        self.assertIn(native_text, messages[1]["content"])


class ZeroDriftCheckpointAndOverrideTests(unittest.TestCase):
    def test_off_mode_has_zero_drift_across_prompts_settings_and_run_spec(self):
        base_seg_sys, base_seg_usr = default_prompts.load_segment_prompts()
        base_attr_sys, base_attr_usr = default_prompts.load_attribute_prompts()
        params_off = LLMGenParams(segmentation="llm", prompt_language="off")

        seg_sys, seg_usr = tp.get_segment_request_prompts(params_off, chunk=SAMPLES["fr"])
        self.assertEqual(base_seg_sys, seg_sys)
        self.assertEqual(base_seg_usr, seg_usr)

        attr_sys, attr_usr = tp.build_attribute_request(
            [{"type": "SPOKEN", "text": "Bonjour."}], params_off, ["CLAIRE"]
        )
        self.assertEqual(base_attr_sys, attr_sys)
        self.assertIn("Bonjour.", attr_usr)

        var_sys_off, _ = apv.build_variant_request(
            "michel2_full", [{"type": "SPOKEN", "text": "Bonjour."}], params_off,
            ["CLAIRE"], surround={"before": "", "after": ""}
        )
        self.assertEqual(apv.builtin_texts("michel2_full")["system"], var_sys_off)

        rev_sys, rev_pack = rs.resolve_review_system_prompt({}, source_text=SAMPLES["fr"])
        self.assertEqual(review_prompts.REVIEW_SYSTEM_PROMPT, rev_sys)
        self.assertIsNone(rev_pack)

        per_sys, per_pack = gp.resolve_persona_system_prompt({}, source_text=SAMPLES["fr"])
        self.assertEqual(persona_prompts.PERSONA_SYSTEM_PROMPT, per_sys)
        self.assertIsNone(per_pack)

        # Settings dict and canonical run spec omit prompt_language when "off".
        settings = tp.resolve_three_pass_generation_settings({})
        self.assertNotIn("prompt_language", settings)
        self.assertEqual("fr", tp.resolve_three_pass_generation_settings(
            {"prompts": {"prompt_language": "fr"}})["prompt_language"])
        self.assertEqual("ru", tp.resolve_three_pass_generation_settings(
            {"prompts": {"prompt_language": "fr"}}, prompt_language_override="ru")["prompt_language"])

        spec = run_spec.canonical_spec(
            prepared_text=SAMPLES["fr"], model_name="m", chunk_size=3000, params=params_off, options={}
        )["spec"]
        self.assertNotIn("prompt_language", spec["params"])
        spec_fr = run_spec.canonical_spec(
            prepared_text=SAMPLES["fr"], model_name="m", chunk_size=3000,
            params=LLMGenParams(segmentation="llm", prompt_language="fr"), options={}
        )["spec"]
        self.assertEqual("fr", spec_fr["params"]["prompt_language"])

        # Step 3 stays strictly English-only regardless of prompt_language.
        instruct_sys, _ = default_prompts.load_instruct_prompts()
        self.assertNotIn("LANGUAGE DIALOGUE CONVENTIONS", instruct_sys)
        self.assertNotIn("LANGUAGE ATTRIBUTION NOTES", instruct_sys)

    def test_active_pack_changes_checkpoint_fingerprint_and_refuses_silent_resume(self):
        source = SAMPLES["fr"]
        p_off = LLMGenParams(segmentation="llm", prompt_language="off")
        p_fr = LLMGenParams(segmentation="llm", prompt_language="fr")
        p_ru = LLMGenParams(segmentation="llm", prompt_language="ru")
        p_auto = LLMGenParams(segmentation="llm", prompt_language="auto")

        fp_off = tp.three_pass_fingerprint(source, "test-model", 3000, p_off)
        fp_fr = tp.three_pass_fingerprint(source, "test-model", 3000, p_fr)
        fp_ru = tp.three_pass_fingerprint(source, "test-model", 3000, p_ru)
        fp_auto = tp.three_pass_fingerprint(source, "test-model", 3000, p_auto)

        self.assertEqual(fp_fr["settings_sha256"], fp_auto["settings_sha256"])
        self.assertEqual(3, len({fp_off["settings_sha256"], fp_fr["settings_sha256"], fp_ru["settings_sha256"]}))

        # Short/ambiguous auto input matches "off" exactly.
        fp_short_off = tp.three_pass_fingerprint("Hello.", "test-model", 3000, p_off)
        fp_short_auto = tp.three_pass_fingerprint("Hello.", "test-model", 3000, p_auto)
        self.assertEqual(fp_short_off["settings_sha256"], fp_short_auto["settings_sha256"])

        # Mutating a pack changes its sha256 and therefore checkpoint identity.
        fr_pack = lpp.get_language_pack("fr")
        with patch_family(THREE_PASS_FAMILY, "resolve_active_language_pack", return_value=replace(fr_pack, version="99")):
            fp_fr_v99 = tp.three_pass_fingerprint(source, "test-model", 3000, p_fr)
        self.assertNotEqual(fp_fr["settings_sha256"], fp_fr_v99["settings_sha256"])

        with tempfile.TemporaryDirectory() as tmp:
            out_path = os.path.join(tmp, "script.json")
            tp._save_three_pass_checkpoint(out_path, fp_off, "segment", [{"type": "NARRATOR", "text": "x"}], 1, [], [])
            self.assertIsNotNone(tp._load_three_pass_checkpoint(out_path, fp_off, chunk_count=1))
            self.assertIsNone(tp._load_three_pass_checkpoint(out_path, fp_fr, chunk_count=1))
            self.assertIsNone(tp._load_three_pass_checkpoint(out_path, fp_ru, chunk_count=1))

        # Review fingerprint also separates off vs active pack.
        args = SimpleNamespace(
            context_window=0, context_chars=0, dedupe_speakers=False,
            alias_registry=None, remap_voice_config=None, review_pass="forward",
        )
        llm_cfg = {"base_url": "http://127.0.0.1:1234/v1", "api_key": "sk", "model_name": "m"}
        cfg = {"llm": llm_cfg, "llm_mode": "local", "generation": {}}
        rev_off_sys, rev_off_fp = rs.resolve_review_system_prompt({}, source_text=source)
        rev_fr_sys, rev_fr_fp = rs.resolve_review_system_prompt({"prompt_language": "fr"}, source_text=source)
        self.assertIn("LANGUAGE REVIEW NOTES (French):", rev_fr_sys)
        self.assertEqual(lpp.get_language_pack_fingerprint(fr_pack), rev_fr_fp)
        r_off = rs.get_completed_review_fingerprint(
            cfg, llm_cfg, LLMGenParams(system_prompt=rev_off_sys), args, None, "m",
            companions={"aliases": None, "voice": None}, prompt_language_pack=rev_off_fp,
        )
        r_fr = rs.get_completed_review_fingerprint(
            cfg, llm_cfg, LLMGenParams(system_prompt=rev_fr_sys), args, None, "m",
            companions={"aliases": None, "voice": None}, prompt_language_pack=rev_fr_fp,
        )
        self.assertNotEqual(r_off, r_fr)
        # Labels-only mode never appends review pack notes.
        lo_sys, lo_fp = rs.resolve_review_system_prompt(
            {"prompt_language": "fr"}, source_text=source, labels_only=True
        )
        self.assertEqual(review_prompts.REVIEW_SYSTEM_PROMPT, lo_sys)
        self.assertIsNone(lo_fp)

    def test_custom_user_prompts_are_never_modified_by_active_language_packs(self):
        custom_seg = "CUSTOM SEGMENT SYSTEM"
        custom_attr = "CUSTOM ATTRIBUTION SYSTEM"
        custom_rev = "CUSTOM REVIEW SYSTEM"
        custom_per = "CUSTOM PERSONA SYSTEM"

        p_seg = LLMGenParams(segmentation="llm", prompt_language="fr", segment_system_prompt=custom_seg)
        seg_sys, _ = tp.get_segment_request_prompts(p_seg, chunk=SAMPLES["fr"])
        self.assertEqual(custom_seg, seg_sys)

        p_sys = LLMGenParams(segmentation="llm", prompt_language="ru", system_prompt=custom_seg)
        seg_sys2, _ = tp.get_segment_request_prompts(p_sys, chunk=SAMPLES["ru"])
        self.assertEqual(custom_seg, seg_sys2)

        p_attr = LLMGenParams(prompt_language="fr", attribute_system_prompt=custom_attr)
        attr_sys, _ = tp.build_attribute_request([{"type": "SPOKEN", "text": "Oui."}], p_attr, ["CLAIRE"])
        self.assertEqual(custom_attr, attr_sys)

        var_sys, _ = apv.build_variant_request(
            "michel2_full", [{"type": "SPOKEN", "text": "Oui."}],
            LLMGenParams(prompt_language="fr"), ["CLAIRE"],
            surround={"before": "", "after": ""},
            texts={"system": custom_attr},
        )
        self.assertEqual(custom_attr, var_sys)

        # Default variant with active pack DOES append Step 2 notes.
        var_sys_fr, _ = apv.build_variant_request(
            "michel2_full", [{"type": "SPOKEN", "text": "Oui."}],
            LLMGenParams(prompt_language="fr"), ["CLAIRE"],
            surround={"before": "", "after": ""},
        )
        self.assertIn("LANGUAGE ATTRIBUTION NOTES (French):", var_sys_fr)

        rev_sys, rev_fp = rs.resolve_review_system_prompt(
            {"prompt_language": "fr", "review_system_prompt": custom_rev}, source_text=SAMPLES["fr"]
        )
        self.assertEqual(custom_rev, rev_sys)
        self.assertIsNone(rev_fp)

        per_sys, per_fp = gp.resolve_persona_system_prompt(
            {"prompt_language": "fr", "persona_system_prompt": custom_per}, source_text=SAMPLES["fr"]
        )
        self.assertEqual(custom_per, per_sys)
        self.assertIsNone(per_fp)

    def test_ui_saved_shipped_defaults_still_activate_review_and_persona_packs(self):
        # GET /api/config fills the shipped text and POST /api/config saves it back.
        for resolve, key, default, header in (
            (rs.resolve_review_system_prompt, "review_system_prompt", review_prompts.REVIEW_SYSTEM_PROMPT,
             "LANGUAGE REVIEW NOTES (French):"),
            (gp.resolve_persona_system_prompt, "persona_system_prompt", persona_prompts.PERSONA_SYSTEM_PROMPT,
             "LANGUAGE PERSONA NOTES (French):"),
        ):
            with self.subTest(prompt=key):
                saved, fingerprint = resolve({key: default, "prompt_language": "fr"})
                self.assertTrue(saved.startswith(default.rstrip()))
                self.assertIn(header, saved)
                self.assertEqual("fr", fingerprint["code"])
                edited = default + "\nKeep titles intact."
                self.assertEqual((edited, None), resolve({key: edited, "prompt_language": "fr"}))
                # "off" preserves stored whitespace verbatim.
                self.assertEqual((default + "\n\n", None), resolve({key: default + "\n\n"}))

    def test_review_fingerprints_propagate_language_pack_consistently(self):
        source = SAMPLES["fr"]
        args = SimpleNamespace(
            context_window=0, context_chars=0, dedupe_speakers=False,
            alias_registry=None, remap_voice_config=None, review_pass="forward",
        )
        llm_cfg = {"base_url": "http://127.0.0.1:1234/v1", "api_key": "sk", "model_name": "m"}
        cfg = {"llm": llm_cfg, "llm_mode": "local", "generation": {}}
        rev_fr_sys, rev_fr_fp = rs.resolve_review_system_prompt({"prompt_language": "fr"}, source_text=source)
        params_fr = LLMGenParams(system_prompt=rev_fr_sys, prompt_language="fr")

        fp_with = rs.get_completed_review_fingerprint(
            cfg, llm_cfg, params_fr, args, None, "m",
            companions={"aliases": None, "voice": None}, prompt_language_pack=rev_fr_fp,
        )
        fp_without = rs.get_completed_review_fingerprint(
            cfg, llm_cfg, params_fr, args, None, "m",
            companions={"aliases": None, "voice": None},
        )
        self.assertNotEqual(fp_with, fp_without)

        s_with = rs.get_review_settings_fingerprint(
            cfg, llm_cfg, params_fr, args, None, "m", None, (), prompt_language_pack=rev_fr_fp
        )
        s_without = rs.get_review_settings_fingerprint(
            cfg, llm_cfg, params_fr, args, None, "m", None, ()
        )
        self.assertNotEqual(s_with, s_without)

        with open(os.path.join(HERE, "review_script.py"), encoding="utf-8") as fh:
            rs_src = fh.read()
        self.assertEqual(5, rs_src.count("prompt_language_pack=active_prompt_language_pack"))

    def test_null_text_entries_do_not_crash_review_or_persona_sample_building(self):
        rows = [{"type": "SPOKEN", "text": None}, {"type": "NARRATOR", "text": "Bonjour."}]
        rev_sample = "\n".join(e["text"] for e in rows if isinstance(e, dict) and isinstance(e.get("text"), str))
        self.assertEqual("Bonjour.", rev_sample)
        with open(os.path.join(HERE, "review_script.py"), encoding="utf-8") as fh:
            self.assertIn("isinstance(e.get(\"text\"), str)", fh.read())
        with open(os.path.join(HERE, "generate_personas.py"), encoding="utf-8") as fh:
            self.assertIn("isinstance(e.get(\"text\"), str)", fh.read())


class PersonaPromptGuidanceTests(unittest.TestCase):
    def test_persona_prompts_require_english_description_and_native_ref_text(self):
        sys_p, user_p, adv_p = persona_prompts.load_persona_prompts()
        self.assertTrue(sys_p)
        for text, required in (
            (user_p, ("{speaker}", "{narrator_context}", "{sample_lines}")),
            (adv_p, ("{character_ref}",)),
        ):
            self.assertIn("in English", text)
            self.assertIn("native <Language> speaker", text)
            self.assertIn("verbatim in the book's language", text)
            for placeholder in required:
                self.assertIn(placeholder, text)

        with open(os.path.join(ROOT, "persona_prompts.txt"), encoding="utf-8") as handle:
            raw = handle.read()
        self.assertEqual(2, raw.count("---SEPARATOR---"))

        per_sys, per_fp = gp.resolve_persona_system_prompt({"prompt_language": "ja"}, source_text=SAMPLES["ja"])
        self.assertIn("LANGUAGE PERSONA NOTES (Japanese):", per_sys)
        self.assertIn("native Japanese speaker", per_sys)
        self.assertEqual("ja", per_fp["code"])


class RunThreePassAutoResolutionTests(unittest.TestCase):
    def test_auto_mode_resolves_once_per_book_and_reaches_step1_and_step2(self):
        source = SAMPLES["fr"]
        # Construct exact verbatim split of source for Step 1 response.
        m = re.match(r"^(.*?)(«\u00a0[^»]+\u00a0»)(.*)$", source, re.S)
        self.assertIsNotNone(m)
        before, quoted, after = m.groups()
        spoken_inner = quoted[2:-2]
        seg_rows = [
            {"type": "NARRATOR", "text": before.strip()},
            {"type": "SPOKEN", "text": spoken_inner},
            {"type": "NARRATOR", "text": after.strip()},
        ]
        attr_rows = [{"n": i, "speaker": "CLAIRE" if r["type"] == "SPOKEN" else "NARRATOR"}
                     for i, r in enumerate(seg_rows)]
        instruct_rows = [{"n": i, "instruct": "Calm, even tone."} for i in range(len(seg_rows))]

        recorded = []
        replies = [seg_rows, attr_rows, instruct_rows]

        def create(**kwargs):
            recorded.append(kwargs["messages"])
            return SimpleNamespace(
                choices=[SimpleNamespace(
                    message=SimpleNamespace(content=json.dumps(replies.pop(0), ensure_ascii=False)),
                    finish_reason="stop",
                )],
                usage=None,
            )

        client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
        params = LLMGenParams(segmentation="llm", prompt_language="auto", max_tokens=1000)
        result = tp.run_three_pass(
            client, "test-model", source, params, chunk_size=6000,
            cast={"names": ["CLAIRE"], "known_names": ["CLAIRE"], "alias_to_name": {}, "alias_groups": [], "sha256": "0" * 64},
        )
        self.assertEqual(len(seg_rows), len(result))
        self.assertEqual(3, len(recorded))
        self.assertIn("LANGUAGE DIALOGUE CONVENTIONS (French):", recorded[0][0]["content"])
        self.assertIn("LANGUAGE ATTRIBUTION NOTES (French):", recorded[1][0]["content"])
        # Step 3 remains English-only.
        self.assertNotIn("LANGUAGE DIALOGUE CONVENTIONS", recorded[2][0]["content"])
        self.assertNotIn("LANGUAGE ATTRIBUTION NOTES", recorded[2][0]["content"])


class CompletedReviewReuseTests(ProofHarness):
    def test_an_unchanged_review_with_a_pack_is_not_paid_for_twice(self):
        self.cli("forward", extra=("--prompt-language", "fr"))
        self.assertTrue(self.calls)
        self.calls.clear()
        out = self.cli("forward", extra=("--prompt-language", "fr"))
        self.assertEqual([], self.calls)
        self.assertIn("No changes since the completed review", out)
        # Another pack is another prompt, so it runs again.
        self.cli("forward", extra=("--prompt-language", "es"))
        self.assertTrue(self.calls)


class AutoPlanningTests(unittest.TestCase):
    def test_admission_and_worker_cut_an_auto_book_alike(self):
        mixed = "\n\n".join(
            [SAMPLES["fr"]] * 40 + [SAMPLES["ru"]] * 40 + [SAMPLES["fr"]] * 20 + [SAMPLES["ru"]] * 20
        )
        french = "\n\n".join([SAMPLES["fr"]] * 90)
        for label, text, code in (("mixed", mixed, "off"), ("french", french, "fr")):
            with self.subTest(book=label):
                params = LLMGenParams(
                    segmentation="llm", context_length=4096, max_tokens=4096,
                    prompt_language="auto", quotation_style="",
                )
                self.assertEqual(code, lpp.resolve_book_prompt_language("auto", text))
                admitted = run_spec.canonical_spec(
                    prepared_text=text, model_name="m", chunk_size=12000, params=params, options={},
                    relocate_source_cuts=True,
                )
                self.assertEqual(code, admitted["spec"]["params"].get("prompt_language", "off"))
                auto, fixed = (
                    tp.get_segment_chunk_digests(tp.get_segment_chunk_records(
                        text, 12000, replace(params, prompt_language=mode), relocate_source_cuts=True
                    ))
                    for mode in ("auto", code)
                )
                self.assertEqual(fixed, auto)
                with patch_family(THREE_PASS_FAMILY, "_call_segment", side_effect=RuntimeError("reached the model")), \
                        patch("builtins.print"), self.assertRaisesRegex(RuntimeError, "reached the model"):
                    tp.run_three_pass(
                        None, "m", text, params, chunk_size=12000, relocate_source_cuts=True,
                        run_spec_receipt={**admitted, "prepared_text_sha256": "fixture"},
                    )

    def test_auto_mode_matches_concrete_code_in_chunk_plan_canonical_spec_and_preflight(self):
        fr_para = SAMPLES["fr"] + " " + SAMPLES["fr"]
        ambig_chunk = " ".join(f"Chapitre {i}. Nom{i}, Rue {i * 10}." for i in range(1, 55))
        book = (fr_para + "\n\n") * 6 + ambig_chunk + "\n\n" + (fr_para + "\n\n") * 6
        self.assertEqual("fr", lpp.detect_book_language(book))
        self.assertEqual("", lpp.detect_book_language(ambig_chunk))

        p_auto = LLMGenParams(
            segmentation="llm", prompt_language="AUTO",
            context_length=2280, max_tokens=800, hard_max_tokens=800,
        )
        p_fr = LLMGenParams(
            segmentation="llm", prompt_language="fr",
            context_length=2280, max_tokens=800, hard_max_tokens=800,
        )
        rec_auto = tp.get_segment_chunk_records(book, 1400, p_auto, relocate_source_cuts=True)
        rec_fr = tp.get_segment_chunk_records(book, 1400, p_fr, relocate_source_cuts=True)
        self.assertEqual(tp.get_segment_chunk_digests(rec_auto), tp.get_segment_chunk_digests(rec_fr))

        admitted = run_spec.canonical_spec(
            prepared_text=book, model_name="m", chunk_size=1400,
            params=p_auto, options={}, relocate_source_cuts=True,
        )
        self.assertEqual(admitted["spec"]["chunk_digests"], tp.get_segment_chunk_digests(rec_fr))

        settings_auto = tp.resolve_three_pass_generation_settings({"prompts": {"prompt_language": "AUTO"}})
        settings_fr = tp.resolve_three_pass_generation_settings({"prompts": {"prompt_language": "fr"}})
        settings_off = tp.resolve_three_pass_generation_settings({})
        for s in (settings_auto, settings_fr, settings_off):
            s["segmentation"] = "llm"
            s["attribute_prompt_variant"] = "michel2_full"
        pf_auto = tp.build_three_pass_request_preflight(book, settings_auto, 16384, 1)
        pf_fr = tp.build_three_pass_request_preflight(book, settings_fr, 16384, 1)
        pf_off = tp.build_three_pass_request_preflight(book, settings_off, 16384, 1)
        self.assertEqual(pf_fr, pf_auto)
        self.assertNotEqual(pf_off, pf_auto)


class LanguagePackPropertyTests(unittest.TestCase):
    @given(
        st.sampled_from((
            ("ru", "Седой экскурсовод свернул к пустой автостоянке", "у старых складов."),
            ("ru", "Этажом выше хлопнуло окно,", "у пустой остановки прибавилось голосов."),
            ("off", "Ширээний хажууд", "шилэн аяга хагарав."),
            ("off", "Эртний сэлэмтэй цэрэг", "замаар оров."),
            ("off", "Халхын голын эрэгт", "их цэрэг оров."),
        )),
        st.sampled_from((" ", "\n", "\n\n")),
        st.booleans(),
    )
    @hyp_example(("ru", "Седой экскурсовод свернул к пустой автостоянке", "у старых складов."), " ", False)
    @hyp_example(("off", "Ширээний хажууд", "шилэн аяга хагарав."), " ", False)
    def test_cyrillic_case_and_verb_endings_need_independent_evidence(self, case, gap, upper):
        expected, first, last = case
        source = f"{first}{gap}{last}"
        self.assertEqual(expected, lpp.resolve_book_prompt_language("auto", source.upper() if upper else source))

    @given(
        st.sampled_from(("Старый врач", "Рыжий скрипач", "Сонный сторож", "Усатый силач")),
        st.sampled_from(("вымыл пол", "открыл багаж", "выронил ключ", "услышал крики")),
        st.sampled_from(("возле домов", "у прилавков", "напротив складов", "среди столов")),
        st.sampled_from((" ", "\n")), st.booleans(),
    )
    @hyp_example("Старый врач", "вымыл пол", "возле домов", " ", False)
    def test_russian_nouns_with_mongolian_looking_endings_keep_the_pack(self, subject, verb, place, gap, upper):
        text = f"{subject}{gap}{verb}{gap}{place}."
        self.assertEqual("ru", lpp.resolve_book_prompt_language("auto", text.upper() if upper else text))

    @given(st.sampled_from(("манай", "танай", "миний", "бидний", "тэдний")),
           st.sampled_from((" ", "\n", "\n\n")), st.booleans())
    @hyp_example("манай", " ", False)
    def test_mongolian_work_noun_is_not_a_russian_past_verb(self, owner, gap, upper):
        text = f"Цэрэг {owner} ангид{gap}ажил хийв."
        self.assertEqual("off", lpp.resolve_book_prompt_language("auto", text.upper() if upper else text))

    @given(st.sampled_from((", ", ",\n", "! ", " ")), st.booleans(), st.sampled_from((
        "захидлаа тэнд тавиарай.", "ангийн багшийн номыг авчир.",
    )))
    @hyp_example(", ", False, "захидлаа тэнд тавиарай.")
    @hyp_example(", ", False, "ангийн багшийн номыг авчир.")
    def test_mongolian_za_does_not_count_as_independent_russian_evidence(self, gap, upper, instruction):
        text = f"За{gap}{instruction}"
        self.assertEqual("off", lpp.resolve_book_prompt_language("auto", text.upper() if upper else text))
        self.assertEqual("ru", lpp.resolve_book_prompt_language("auto", "За высоким забором шуршали мыши."))

    @given(st.sampled_from((", ", ",\n", "! ", ". ")), st.booleans())
    @hyp_example(", ", False)
    def test_mongolian_za_interjection_disambiguates_several_marked_words(self, gap, upper):
        text = f"За{gap}Захирлын номыг тэнд тавь."
        self.assertEqual("off", lpp.resolve_book_prompt_language("auto", text.upper() if upper else text))

    @given(st.integers(min_value=1900, max_value=2099), st.sampled_from((" ", "\n", "\n\n")), st.booleans(),
           st.sampled_from(("Хотод их цас орж зам хаагдав.", "Халхын голд их тулалдаан болов.")))
    @hyp_example(1939, " ", False, "Хотод их цас орж зам хаагдав.")
    @hyp_example(1939, " ", False, "Халхын голд их тулалдаан болов.")
    def test_mongolian_year_and_intensifier_do_not_activate_russian(self, year, gap, upper, sentence):
        text = f"{year} он.{gap}{sentence}"
        self.assertEqual("off", lpp.resolve_book_prompt_language("auto", text.upper() if upper else text))

    @given(st.sampled_from(("Това е написано за децата", "Това е казано преди години", "Велико Търново")),
           st.sampled_from(("«»", "„“", '""')), st.integers(min_value=1, max_value=110), st.booleans())
    @hyp_example("Това е написано за децата", "«»", 55, False)
    @hyp_example("Велико Търново", "«»", 55, False)
    @hyp_example("Това е казано преди години", "«»", 1, False)
    def test_one_bulgarian_cue_does_not_erase_strong_russian_evidence(self, quote, marks, copies, upper):
        before = "Она долго стояла у окна. Потом зажгла лампу и посмотрела, что лежало на столе. "
        after = "Он уже снял пальто, но всё ещё прислушивался к шуму на лестнице. "
        text = f"{before * copies}На стене висела табличка: {marks[0]}{quote}{marks[1]}. {after * copies}"
        self.assertEqual("ru", lpp.resolve_book_prompt_language("auto", text.upper() if upper else text))

    @given(st.sampled_from(("спросила", "прошептала", "воскликнула", "проговорила")),
           st.sampled_from(("«»", "„“", '""')), st.sampled_from((" ", "\n", "\n\n")), st.booleans())
    @hyp_example("спросила", "«»", "\n\n", False)
    def test_reporting_position_preserves_russian_and_bulgarian_framing(self, verb, marks, gap, upper):
        quote = marks[0] + "Ты видел эту книгу?" + marks[1]
        for code, text in (
            ("ru", f"Она {verb}:{gap}{quote}"), ("ru", f"{quote} — {verb} она."),
            ("off", f"Там е написано:{gap}{quote}"),
        ):
            self.assertEqual(code, lpp.resolve_book_prompt_language("auto", text.upper() if upper else text))

    @given(st.sampled_from(("Там написано", "Там сказано", "В книге написано")),
           st.sampled_from(("Он сказал правду", "Она читала книгу", "Я люблю тебя", "Они пришли домой")),
           st.sampled_from(("«»", "„“", '""')), st.booleans())
    @hyp_example("Там написано", "Он сказал правду", "«»", False)
    def test_quoted_russian_speech_depends_on_the_reporting_clause(self, frame, speech, marks, upper):
        quote = marks[0] + speech + marks[1]
        for code, text in (
            ("ru", f"{frame}: {quote}."), ("off", f"Как се пише {quote} на руски?"),
        ):
            self.assertEqual(code, lpp.resolve_book_prompt_language("auto", text.upper() if upper else text))

    @given(st.sampled_from((" ", "\n", "\r\n", "\u00a0")), st.sampled_from(("", "«", "“", '"')),
           st.sampled_from((" ", "\n", "\r\n", "\u00a0")), st.booleans(), st.sampled_from(("()", "[]")))
    @hyp_example(" ", "«", "\n", True, "()")
    @hyp_example(" ", "", " ", False, "()")
    @hyp_example(" ", "«", " ", True, "[]")
    def test_balanced_surname_punctuation_preserves_the_pack(self, gap, opening, inner, upper, brackets):
        closer = {"": "", "«": "»", "“": "”", '"': '"'}[opening]
        names = [f"de{gap}{brackets[0]}{opening}{word}{inner}{closer}{brackets[1]}" for word in ("Amb", "Els")]
        text = f"El padre {names[0]} vive en el valle. El abuelo {names[1]} vuelve en el tren."
        self.assertEqual("es", lpp.resolve_book_prompt_language("auto", text.upper() if upper else text))

    @given(st.sampled_from(("Анна Петровна", "тихо Мария", "девочка Ирина")), st.booleans())
    @hyp_example("Анна Петровна", False)
    def test_reporting_verbs_with_two_named_or_modifying_words(self, subject, upper):
        for text in (
            f"Спросила {subject}: «Ты вернёшься сюда?»",
            f"«Ты вернёшься сюда?» — {subject} спросила.",
        ):
            self.assertEqual("ru", lpp.resolve_book_prompt_language("auto", text.upper() if upper else text))

    @given(st.sampled_from(("[]", "()")), st.sampled_from(("", "«»")), st.sampled_from((" ", "\n")))
    @hyp_example("[]", "«»", " ")
    def test_wrapped_multiword_surname_keeps_rival_tokens_together(self, brackets, marks, gap):
        opening, closing = marks or ("", "")
        name = f"{brackets[0]}{opening}Els Van Pels{gap}Amb Aquest{closing}{brackets[1]}"
        italian = f"Il libro di {name} parla della casa e non della strada."
        catalan = f"Els van amb aquest llibre di {name} i les dones miren el carrer."
        self.assertEqual("it", lpp.resolve_book_prompt_language("auto", italian.upper()))
        self.assertEqual("off", lpp.resolve_book_prompt_language("auto", catalan.upper()))

    def test_hypothesis_profile_active(self):
        configured = hypothesis_profile.given_test_settings(sys.modules[__name__])
        self.assertTrue(configured)
        for name, active in configured.items():
            self.assertIs(hypothesis_profile.ACTIVE_SETTINGS, active, name)

    @given(st.text(max_size=400))
    @hyp_example("")
    @hyp_example("https://example.org/the/and/that/with/from/this")
    @hyp_example("Тя спря до вратата и слушаше дъжда по покрива на старата къща.")
    @hyp_example("Päärynä päättyi yöhön, päivä jäi kylmään säähän, höyry nousi pöydältä.")
    def test_detect_book_language_always_returns_empty_or_supported_code(self, text):
        result = lpp.detect_book_language(text)
        self.assertIn(result, ("", *lpp.SUPPORTED_PACK_CODES))

    @given(st.sampled_from((_GALICIAN, _CATALAN_CLAUSES, _CATALAN_PER, _CATALAN_INITIALS)),
           st.integers(min_value=1, max_value=120), st.booleans())
    @hyp_example(_GALICIAN, 100, False)
    @hyp_example(_CATALAN_CLAUSES, 1, False)
    @hyp_example(_CATALAN_PER, 1, False)
    @hyp_example(_CATALAN_INITIALS, 1, False)
    def test_repeating_unsupported_prose_never_activates_a_pack(self, passage, copies, upper):
        text = (passage.upper() if upper else passage) * copies
        self.assertIsNone(lpp.resolve_active_language_pack("auto", source_text=text))

    @given(st.text(alphabet="ыэёЫЭЁ", min_size=20, max_size=200),
           st.sampled_from(("", "она ", "что ")))
    @hyp_example("ыэ" * 10, "")
    @hyp_example("Э" * 20, "что ")
    def test_cyrillic_letter_counts_cannot_replace_russian_words(self, letters, prefix):
        self.assertEqual("", lpp.detect_book_language(prefix + letters))

    @given(st.sampled_from(("Все пак децата вече си легнали, но не спят.",
                            "Там сестра працювала, а брат не прийде.",
                            "Там сястра працавала, а брат не прыйдзе.")),
           st.integers(min_value=1, max_value=12), st.booleans())
    @hyp_example("Там сестра працювала, а брат не прийде.", 4, True)
    def test_repeating_shared_cyrillic_grammar_cannot_activate_a_pack(self, text, copies, upper):
        sample = (text + " ") * copies
        self.assertEqual("", lpp.detect_book_language(sample.upper() if upper else sample))

    @given(st.sampled_from(("Он", "Она", "Они")),
           st.sampled_from(("говорил", "спорил", "шептал", "повторял")),
           st.sampled_from(("о погоде", "с другом", "о поезде", "тихо у окна")), st.booleans())
    @hyp_example("Они", "говорил", "о погоде", False)
    def test_russian_past_tense_does_not_depend_on_the_topic(self, pronoun, verb, complement, upper):
        ending = {"Он": "", "Она": "а", "Они": "и"}[pronoun]
        text = f"{pronoun} после {verb}{ending} {complement}."
        self.assertEqual("ru", lpp.resolve_book_prompt_language("auto", text.upper() if upper else text))

    @given(st.sampled_from(_NAMES_IN_PROSE), st.integers(min_value=1, max_value=12))
    @hyp_example(_NAMES_IN_PROSE[0], 1)
    @hyp_example(_NAMES_IN_PROSE[1], 1)
    @hyp_example(_NAMES_IN_PROSE[2], 1)
    @hyp_example(_NAMES_IN_PROSE[3], 1)
    @hyp_example(_NAMES_IN_PROSE[4], 1)
    @hyp_example(_NAMES_IN_PROSE[5], 1)
    @hyp_example(_NAMES_IN_PROSE[6], 1)
    def test_capitalized_names_preserve_the_pack_in_uppercase_prose(self, case, copies):
        code, passage = case
        text = (passage + " ") * copies
        for sample in (text, text.upper()):
            self.assertEqual(code, lpp.resolve_book_prompt_language("auto", sample))

    @given(st.sampled_from(("Peña", "Muñoz", "Piñón", "Qom", "Qatar", "Qantas")),
           st.sampled_from(("Peña", "Muñoz", "Piñón", "Qom", "Qatar", "Qantas")), st.booleans())
    @hyp_example("Peña", "Piñón", False)
    @hyp_example("Qatar", "Qom", True)
    @hyp_example("Qatar", "Qantas", False)
    def test_portuguese_pack_survives_foreign_names(self, first, second, upper):
        text = f"Na varanda da casa do guia, os nomes {first} e {second} brilhavam na capa do mapa."
        self.assertEqual("pt", lpp.detect_book_language(text.upper() if upper else text))

    @given(st.sampled_from(lpp.PROMPT_LANGUAGE_MODES), st.text(alphabet=" \t\n", max_size=3))
    @hyp_example("auto", " ")
    @hyp_example("off", "")
    def test_validate_prompt_language_mode_is_case_and_whitespace_idempotent(self, mode, pad):
        variant = f"{pad}{mode.upper()}{pad}"
        normalized = lpp.validate_prompt_language_mode(variant)
        self.assertEqual(mode, normalized)
        self.assertEqual(normalized, lpp.validate_prompt_language_mode(normalized))

    @given(st.text(max_size=120))
    @hyp_example("You produce concise JSON.\nLine two.")
    def test_is_default_matches_whitespace_variants_and_rejects_edits(self, base_text):
        normalized = " ".join(base_text.split())
        if not normalized:
            self.assertTrue(lpp.is_default(base_text, ()))
        else:
            spaced = "  " + "\n\t".join(normalized.split(" ")) + "  "
            self.assertTrue(lpp.is_default(spaced, (base_text,)))
            self.assertFalse(lpp.is_default(normalized + " EXTRA_USER_EDIT", (base_text,)))

    @given(st.sampled_from(lpp.SUPPORTED_PACK_CODES))
    def test_get_language_pack_and_sha256_are_deterministic(self, code):
        pack = lpp.get_language_pack(f" {code.upper()} ")
        self.assertIsNotNone(pack)
        self.assertEqual(code, pack.code)
        self.assertEqual(lpp.get_language_pack_sha256(pack), lpp.get_language_pack_sha256(pack))


if __name__ == "__main__":
    unittest.main()
