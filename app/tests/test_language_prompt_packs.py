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

    def test_bulgarian_article_endings_and_russian_noun_stems(self):
        for noun in ("жените", "учениците", "родителите", "братята", "момичетата", "сестрите", "децата"):
            self._assert_auto_variants("off", f"Как там говорят\n{noun} «договор»?")
        for phrase in ("звучало пианото", "звучала музиката", "звучат мелодиите", "звучат барабаните"):
            self._assert_auto_variants("off", f"Как там громко {phrase}?")
        for phrase in ("болото замерзло", "золото заблестело", "звучат голоса края", "звучат песни родного края"):
            self._assert_auto_variants("ru", f"Как там\n{phrase}?")

    def test_verb_endings_on_objects_and_ethnonyms_need_a_predicate(self):
        for verb in ("чуваш", "чуеш"):
            self._assert_auto_variants("off", f"{verb} ли как там говорят «договор»?")
        for phrase in (
            "чуваш ответ", "чуваш отчет", "купи жилет", "купи корсет", "купи буфет",
            "намери метеорит", "намери факультет", "намери авторитет", "купя полет", "купи амулет",
        ):
            self._assert_auto_variants("off", f"Как {phrase}\nпо интернету?")
        for noun in ("герой", "жокей", "плейбой"):
            self._assert_auto_variants("off", f"Как резервираш полет за {noun}?")
            self._assert_auto_variants("off", f"Там за {noun} оставил пари.")
        for phrase in (
            "чуваш пишет по интернету", "чуваш говорит по интернету", "лаваш лежит на столе",
            "лежит лаваш под стеклом", "палаш лежал под столом", "лаваш тихо лежит под стеклом",
            "лаваш лежит тихо рядом прямо под стеклом", "лаваш лежит под чистым стеклом",
        ):
            self._assert_auto_variants("ru", f"Как {phrase}?")

    def test_plural_questions_require_russian_context_with_shared_endings(self):
        for phrase in (
            "подредят\nкниги по рафта", "спят дома жените", "произнасят дома «договор»",
            "играят дома жените", "знаят книги наизуст",
        ):
            self._assert_auto_variants("off", f"Как там {phrase}?")
        for phrase in ("кричат дети в зале", "лежат книги на столе", "говорят по интернету", "держат громко «договор»"):
            self._assert_auto_variants("ru", f"Как там {phrase}?")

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

    def test_serbian_motion_and_clitics_survive_wrapping_and_modifiers(self):
        for phrase in (
            "ушла тихо\nу болницу", "ушла тихо у зелену продавницу", "пришла одна у болницу",
            "пришла у село", "ушла у море", "ушла у позориште", "читала дома", "читала тихо",
        ):
            self._assert_auto_variants("off", f"Она после рада {phrase}.")
        self._assert_auto_variants(
            "off", "Деца су након неког\nвеома дугог тешког мирног светлог топлог сунчаног ведрог "
            "хладног мирног дана нашла лопту или торбу.",
        )
        for phrase in ("читала роман", "готовила обед", "сидела дома", "работала на кухне", "танцевала", "просто спала"):
            self._assert_auto_variants("ru", f"Она после Рада {phrase}.")
        self._assert_auto_variants("ru", "Она читала роман\nпосле Рада.")

    def test_portuguese_proper_names_and_wrapped_nail_phrases(self):
        for subject in ("o Non", "Non", "a Doutora Muller", "a Dra. Muller"):
            self._assert_auto_variants("pt", f"O problema foi a unha do pé\nque {subject} viu na vila.")
            self._assert_auto_variants(
                "pt", f"O problema foi a unha que {subject} viu na sala e depois ela mostrou as unhas.",
            )
        self._assert_auto_variants(
            "pt", "O problema foi a unha que a Dra. Muller viu na sala e depois ela mostrou as unhas."
            "\n\n. Muller viu na sala e depois ela mostrou as unhas.",
        )
        self._assert_auto_variants("off", "Ela foi a unha que a muller non viu na vila e depois mostrou as unhas.")
        for prep in ("com", "sem", "para", "por"):
            self._assert_auto_variants("pt", f"O problema foi a unha do pé que apareceu {prep} Non na vila ontem.")
        self._assert_auto_variants("pt", "A causa foi a unha\nem si e ela mostrou as unhas.")
        self._assert_auto_variants(
            "pt", "Ela viu aquela longa, fina, clara, velha, dura, seca unha na caixa e depois viu as unhas do pé.",
        )
        for noun in ("casa", "tenda"):
            self._assert_auto_variants("off", f"Ela foi a unha {noun}\nque viu na vila para o mercado.")
            self._assert_auto_variants("off", f"Ela foi a unha {noun} que viu na vila e depois levou pan para o mercado.")
        self._assert_auto_variants("off", "Ela foi a unha\nque estaba na casa de pedra para o mercado.")
        self._assert_auto_variants("off", "Ela foi a unha que estaba na vila e depois levou pan para o mercado.")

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

    def test_nominative_after_za_does_not_supply_russian_case(self):
        text = "Там за тролей оставил пари."
        for sample in (text, text.upper()):
            self.assertEqual("off", lpp.resolve_book_prompt_language("auto", sample))

    def test_serbian_clitic_host_distinguishes_russian_name_after_preposition(self):
        for text in (
            "Она после Су долго читала статью и ждала.",
            "Она около Су сидела и ждала.",
        ):
            for sentence in (text, text.upper()):
                book = (sentence + "\n") * (lpp.DETECT_SAMPLE_CHARS // len(sentence) + 10)
                self.assertEqual("ru", lpp.resolve_book_prompt_language("auto", book))
        self._assert_auto_variants("off", "После су они радили до мрака.")
        self._assert_auto_variants("off", "После су деца нашла лопту или торбу.")
        self._assert_auto_variants("off", "После дугог рада су гости читали роман.")

    def test_portuguese_nail_with_modifier_before_anatomy_phrase(self):
        self._assert_auto_variants(
            "pt", "Foi a unha curta do dedão que a Non cortou com a tesoura na sala e depois mostrou as unhas.",
        )
        for text in (
            "Foi a unha do dedão que a Non cortou com a tesoura na sala.",
            "Foi a unha grossa do polegar que a Non cortou com a tesoura.",
            "Foi a unha mais fina da mão, e a Non cortou depois com a tesoura.",
            "Foi a unha muito fina, bem rosa, curta e bastante fraca do dedo que a Non cortou com a tesoura.",
        ):
            for sentence in (text, text.upper()):
                book = (sentence + "\n") * (lpp.DETECT_SAMPLE_CHARS // len(sentence) + 10)
                with self.subTest(text=text):
                    self.assertEqual("pt", lpp.resolve_book_prompt_language("auto", book))
        self._assert_auto_variants("off", "Foi a unha festa con música e baile para o seu irmán.")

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
        self.assertNotIn(("de", "amb"), list(lpp._get_adjacent_word_pairs("DE\n\n«AMB»", name_prefix="de")))
        self.assertNotIn(("de", "amb"), list(lpp._get_adjacent_word_pairs("DE («AMB»", name_prefix="de")))
        self.assertNotIn(("de", "amb"), list(lpp._get_adjacent_word_pairs("DE («AMB”)", name_prefix="de")))
        self._assert_auto_variants("es", "El padre de «Amb-Pel» vive en el valle. El abuelo de «Amb-Els» vuelve en el tren.")

    def test_portuguese_unha_with_a_determiner_is_a_noun(self):
        self._assert_auto_variants("pt", "ela viu uma unha na mesa da sala de non e foi ao balcão da casa.")
        for article in ("uma", "a", "minha", "sua", "tua", "esta", "essa", "aquela"):
            self._assert_auto_variants("pt", f"Ela viu {article} unha na mesa da sala de Non e foi ao balcão da casa.")
        for phrase in ("da unha", "na unha", "com unha"):
            self._assert_auto_variants("pt", f"Ela falou {phrase} na sala de Non e foi ao balcão da casa.")
        self._assert_auto_variants("off", "Unha nena estaba na porta da casa e non saíu ata a mañá.")

    def test_russian_cafe_and_serbian_after_e(self):
        for passage in (
            "Она после кафе пошла домой и долго спала.",
            "Она после кофе читала газету.",
            "Она после кофе пошла на прогулку.",
            "Они после кафе пришли в театр.",
            "Он после карате готовил ужин.",
            "Он после кофе пошёл домой.",
            "Она после дефиле снимала макияж и собирала вещи.",
            "Они после шоссе повернули к станции и встали у ворот.",
        ):
            self._assert_auto_variants("ru", passage)
        self._assert_auto_variants("off", "Она после кафе спрема собу и пази на сат.")
        self._assert_auto_variants("off", "Она у клубу разгледала плакат до мрака.")
        self._assert_auto_variants("off", "Она после наставе читала новине.")
        self._assert_auto_variants("off", "Она после вечере читала новине.")
        self._assert_auto_variants("off", "После смене нашли торбу или капут.")

    def test_russian_verb_endings_and_case_after_shared_words(self):
        for passage in (
            "Она не читала при свечах.", "Они не обедали дома при всех.", "Она смотрит строго при всех.",
            "Она не пишет заметки при свечах.", "Она много читает после обеда.", "Они много читают после обеда.",
            "Она не читает газету дома.", "Они не ужинают дома вместе с мамой.", "Они работают дома допоздна.",
            "Они не ехали на работу или на дачу.", "Она на работу ехала утром.",
            "Он не читал газету дома вечером.", "Она не видит доску около дома.",
            "Она не думала о Ким при всех.", "Она не сидела у Ким при свечах.",
            "Она читала газету у Ким дома.", "Она тихо думала о Ким дома.",
            "Она после урока стояла у Су и ждала подругу.",
            "Они давно рисуют портрет.", "Они давно умеют танцевать.",
        ):
            self._assert_auto_variants("ru", passage)
        for passage in (
            "Она макет не стави на сто.", "Они салют на столу не виде.", "Она много пази на сат.",
            "Она писала на столу или на поду.",
        ):
            self._assert_auto_variants("off", passage)

    def test_serbian_noun_subjects_and_russian_fixed_nouns(self):
        for passage in (
            "Деца су се нашла у дворишту или у стану.", "Жена се нашла у селу или у дворишту.",
            "Деца су нашла нешто или га изгубила.", "Гости су на столу нашли нешто или га изгубили.",
            "Жена се одмах нашла на спрату или на тргу.", "Она после часа певала у селу.",
            "Деца су одмах на трави нашла нешто или га сакрила.", "Жена се потом нашла на тргу или у парку.",
            "Она после часа читала у стану.", "Она после часа читала у дворишту.",
        ):
            self._assert_auto_variants("off", passage)
        for passage in (
            "Она певала песни о шоу у него.", "Она певала песни о шоу каждый вечер.",
            "Она певала песни у него дома.", "Она певала песни о кенгуру.",
            "Она спела ноту си при всех.", "Она нашла два су на полу дома.",
        ):
            self._assert_auto_variants("ru", passage)

    def test_quoted_russian_words_do_not_veto_russian_prose(self):
        for passage in (
            "Он не произнёс «Носи пальто» вслух.",
            "Она не расслышала «Носи шарф» из-за шума.",
            "Она «се» прочла не сразу и замолчала.",
            "Он не прокричал «Носи этот шарф!», а прошептал.",
        ):
            self._assert_auto_variants("ru", passage)
        self._assert_auto_variants("off", "Она носи торбу на посао и пази на сат.")

    def test_shared_context_needs_evidence_outside_bulgarian_quotes(self):
        for passage in (
            "Как в селските училища превеждате „дочь“?",
            "Как в селските училища превеждате «Моя\nдочь»?",
            "Как в малките градове изписвате „печь“?",
            "Как Игорь купи билет за влака?",
            "Как «мне больно» звучи в интернет?",
            "Как «он уже сказал» звучи в интернет?",
            "В интернет пишат „Она уже пришла домой“.",
            "Как звучи „Как там\nзвучит слово дождь?“ в интернет?",
        ):
            self._assert_auto_variants("off", passage)
        for passage in (
            "Как в стихах звучит слово «ночь»?", "Как там слово «дождь» звучало?",
            "Как там «дождь» шумел за окном?", "Как там «дождь» стучал по окну?",
            "Как там слово «договор» звучит по-русски?", "Как там звучит «Как се пише договор?» по-русски?",
            "Как в комнате пахнет елью. Там после дождя стало прохладно.",
            "Как сегодня произносят слово «дождь»?", "Как в стихах пишут слово «дождь»?",
            "Как там «дождь» шумит за окном?", "Как там «дождь» стучит по окну?",
            "Как там будет «завтра» по-русски?",
            "Он сказал: «Тя беше тук вчера, когато той пристигна.»",
            "Было написано «Скорый поезд проехал станцию».",
        ):
            self._assert_auto_variants("ru", passage)

    def test_bare_parentheses_and_wrapped_closers_in_surnames(self):
        for code, passage in (
            ("es", "El padre de {amb} vive en el valle. El abuelo de {els} vuelve en el tren."),
            ("it", "Il padre di {amb} era sotto il balcone. Il nonno di {els} era dietro la porta."),
        ):
            for before, after in (("(", ")"), ("\n(", ")"), ("(«", "\n»)"), ("( «", "» )")):
                self._assert_auto_variants(code, passage.format(amb=f"{before}Amb{after}", els=f"{before}Els{after}"))
        for invalid in ("DE (AMB", "DE (AMB»)", "DE («AMB\n\n»)", "DE (AMB\n\n)", "DE («AMB”)", "DE («AMB»"):
            self.assertNotIn(("de", "amb"), list(lpp._get_adjacent_word_pairs(invalid, name_prefix="de")))
        self._assert_auto_variants("off", "El pare de (Amb) va entrar al pati amb els nens. El cosí va pel carrer.")

    def test_portuguese_unha_with_wrapping_or_a_modifier(self):
        for noun in ("uma\nunha", "uma\u00a0unha", "uma pequena unha", "sem unha", "uma pequena\nunha", "uma grande unha"):
            self._assert_auto_variants("pt", f"Ela ficou {noun} e foi ao balcão da casa de Non.")
        self._assert_auto_variants("off", "Ela non viu a unha do gato. Unha nena gardou o gato na casa.")

    def test_portuguese_determiners_and_galician_prepositional_articles(self):
        for phrase in (
            "passou o dedo pela", "tirou o esmalte desta", "tirou o esmalte dessa", "tirou o esmalte daquela",
            "passou esmalte nesta", "passou esmalte nessa", "passou esmalte naquela", "não pintou nenhuma",
            "pintou outra", "pintou cada",
        ):
            self._assert_auto_variants("pt", f"Ela {phrase} unha do pé e olhou as unhas da mão com cuidado.")
        self._assert_auto_variants("pt", "O menino passou o dedo pela unha do polegar e olhou as unhas com cuidado.")
        self._assert_auto_variants("pt", "Nenhuma unha do pé ficou sem cor e as unhas da outra ficaram lindas.")
        self._assert_auto_variants("pt", "Ela cortou a unha partida do dedo e olhou as unhas da mão.")
        self._assert_auto_variants("pt", "Ela viu uma unha e a unha do gato na sala de Non.")
        self._assert_auto_variants("pt", "Ela olhou a unha quebrada e lavou as unhas com cuidado na sala.")
        self._assert_auto_variants("off", "Ela foi a unha feira da aldea e mercou pan para a súa nai.")
        self._assert_auto_variants("off", "Ela foi a unha\nfeira da aldea e mercou pan para a súa nai.")
        self._assert_auto_variants("off", "Ela foi a unha casa da aldea e mercou unhas mazás para a súa nai.")
        self._assert_auto_variants("off", "Ela viu a unha do gato. Unha nena foi á casa de Non e foi ao patio.")

    def test_galician_spelling_survives_uppercase_and_shared_contractions(self):
        self._assert_auto_variants("off", "Os nenos van á escola ás oito da mañá, mais non comen nada no patio.")
        self._assert_auto_variants(
            "off", "Na aldea ninguén sabía que o vello pescador gardaba unha carta no fondo do baúl.",
        )
        self._assert_auto_variants("pt", "O barco partiu ás onze da manhã e voltou á vila ao cair da noite.")

    def test_russian_reporting_verb_survives_stripped_dialogue(self):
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
        self._assert_auto_variants("off", "Она носи плакат «ещё раз, всё сначала».")
        self._assert_auto_variants("off", "Как се пише «Он сказал правду»?")
        self._assert_auto_variants("off", "Как звучи „Там написано: он был дома“ в интернет?")
        self._assert_auto_variants("off", "Она носи плакат «Он сказал правду».")
        self._assert_auto_variants("off", "Там е написано: «Он сказал правду».")
        self._assert_auto_variants("off", "Там написано: «Как се пише договор?».")
        self._assert_auto_variants("off", "Там написано име.\n\n«Он сказал правду».")

    def test_serbian_case_forms_can_be_russian_names(self):
        self._assert_auto_variants("ru", "Она не позвала Гледа, а ждала брата.")
        self._assert_auto_variants("ru", "Она не поехала к врачу после Рада.")
        self._assert_auto_variants("off", "Она после рада читала реч «сидела» у дому.")

    def test_serbian_locative_does_not_establish_russian_agreement(self):
        self._assert_auto_variants("off", "Она у парку сликала мост и чекала.")
        self._assert_auto_variants("off", "Она у хотелу читала роман и слушала радио.")
        self._assert_auto_variants("ru", "Она в парке читала роман и слушала радио.")
        self._assert_auto_variants("off", "Она показала плакат «Ждала и ждала», а затим отишла у парк.")

    def test_serbian_genitive_and_loan_nouns_need_independent_russian_evidence(self):
        for text in (
            "Оно после кише нашло нешто у трави.", "Оно после кафе пошло у двориште.",
            "Оно после свадбе видело нешто у трави.", "Оно после школе нашло новине у соби.",
            "Она певала песме о шоу и филму.", "Она певала песме о кенгуру сваки дан.",
            "Она певала о рагу сваки дан.", "Гости су након дугог тешког пута нашли сат или торбу.",
            "Деца су након тог дугог топлог дана нашла лопту или играчке.",
        ):
            self._assert_auto_variants("off", text)
        self._assert_auto_variants("ru", "Оно после кафе пошло в кино.")
        self._assert_auto_variants("ru", "Она певала песни о шоу и театре.")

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

    def test_shared_sound_verb_needs_russian_context(self):
        self._assert_auto_variants("off", "Как в морето звучат гласовете на хората?")
        self._assert_auto_variants("off", "Как днес звучат песните в радиото?")
        self._assert_auto_variants("off", "Как звучала песента, изпята от хора?")
        self._assert_auto_variants("off", "Как звучали думите в старата зала?")
        self._assert_auto_variants("off", "Как звучало детето по радиото?")
        self._assert_auto_variants("off", "Как Игорь намира билет в интернет?")
        self._assert_auto_variants("ru", "Как в песне звучат голоса?")
        self._assert_auto_variants("ru", "Как в стихах звучат голоса?")

    def test_bulgarian_nouns_do_not_act_as_russian_verbs(self):
        for text in (
            "Как Игорь купи билет по интернету?", "Как Игорь плати кредит по интернету?",
            "Как избереш пастет по меню?", "Как избереш омлет по меню?",
            "Как купи билет за музей?", "Как Игорь изтегли кредит за дом?",
            "Как избрал омлет по меню?", "Как платил кредит по интернету?",
            "Как намериш кабинет под наем?", "Как намериш хубав кабинет под наем?",
            "Как намерил кабинет под наем?",
            "Как много ученици бяха дошли вчера?", "Как купи билет за прозорец с изглед?",
        ):
            self._assert_auto_variants("off", text)
        self._assert_auto_variants("ru", "Она много читает после обеда.")
        self._assert_auto_variants("ru", "Как там «дождь» шумит за окном?")
        self._assert_auto_variants("ru", "Как там «дождь» стучал по окну?")

    def test_russian_plural_questions_about_a_quoted_word(self):
        for verb in ("пишут", "произносят", "читают", "склоняют", "проверяют"):
            self._assert_auto_variants("ru", f"Как там слово «договор» {verb}?")
        for verb in ("пишут", "говорят"):
            self._assert_auto_variants("ru", f"Как там {verb} «Как се пише договор?»?")
        self._assert_auto_variants("off", "Как там звучат думите «дождь» и «дочь»?")
        self._assert_auto_variants("off", "Как се произнася думата „дождь“?")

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
        for invalid in ("DI «AMB\n\nPEL»", "DI (AMB PEL", "DI «AMB PEL”"):
            self.assertNotIn(("di", "amb"), list(lpp._get_adjacent_word_pairs(invalid, name_prefix="di")))

    def test_modified_portuguese_nail_and_independent_galician_article(self):
        for noun in ("uma longa e fina unha", "aquela velha unha", "essa vermelha unha"):
            self._assert_auto_variants("pt", f"Ela viu {noun} na caixa da sala de Non e saiu.")
        self._assert_auto_variants("pt", "Ela viu a sua pequena unha na caixa da sala de Non e foi ao balcão.")
        for adjective in ("pequena", "partida", "nova", "quebrada"):
            self._assert_auto_variants("pt", f"Ela viu a unha {adjective} e depois examinou as unhas do pé.")
        self._assert_auto_variants("pt", "Ela cortou a unha partida do dedo e depois viu as unhas da perna.")
        self._assert_auto_variants("pt", "Ela viu a unha nova e depois viu as unhas do pé.")
        self._assert_auto_variants("pt", "Ela viu a unha nova e viu as unhas no pátio da casa.")
        for verb in ("cortou", "examinou"):
            self._assert_auto_variants("pt", f"Ela {verb} a unha partida do dedo e viu as unhas do pé.")
        self._assert_auto_variants("off", "Na sala da casa viu a unha na mesa e non quixo ir a unha feira.")
        self._assert_auto_variants("off", "Ela deu a aquela nena unha caixa e non volveu á casa.")
        self._assert_auto_variants("off", "Ela deu a aquela nena unha caixa na sala e non volveu a casa.")
        self._assert_auto_variants("off", "Ela foi a unha da vila, e non a outra casa no monte.")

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

    def test_quoted_russian_word_cannot_override_bulgarian_sound_question(self):
        self._assert_auto_variants("off", "Как звучало слово «дверь» в края на песента?")
        self._assert_auto_variants("ru", "Как в стихах звучало слово «дверь»?")
        self._assert_auto_variants("ru", "Как там слово «дождь» звучало?")

    def test_location_and_name_context_need_independent_evidence(self):
        self._assert_auto_variants("off", "Она у аутобусу читала роман и спавала.")
        self._assert_auto_variants("ru", "Она в автобусе читала роман и спала.")
        self._assert_auto_variants("ru", "Она после Рада устала и легла спать.")
        self._assert_auto_variants("off", "Она после рада читала реч «сидела» у дому.")

    def test_complete_wrappers_can_contain_longer_compound_surnames(self):
        for amb, els in (
            ("(«Amb De Pel»)", "(«Els Van Pel»)"), ("«Amb Del Pel»", "«Els De Pel»"),
        ):
            with self.subTest(amb=amb, els=els):
                self._assert_auto_variants(
                    "it", f"Il padre di {amb} era dietro la porta. Il nonno di {els} era nel cortile.",
                )
        for invalid in ("DI «AMB DEL PEL”", "DI (AMB DEL PEL", "DI «AMB\n\nDEL PEL»"):
            self.assertNotIn(("di", "amb"), list(lpp._get_adjacent_word_pairs(invalid, name_prefix="di")))

    def test_unha_after_demonstratives_and_coordinated_adjectives(self):
        for noun in ("uma longa, fina e velha unha", "esta pequena unha", "aquela longa e fina unha"):
            with self.subTest(noun=noun):
                self._assert_auto_variants("pt", f"Ela viu {noun} na caixa da sala de Non e saiu.")
        self._assert_auto_variants("off", "Ela deu a aquela nena unha caixa na sala e non volveu a casa.")
        self._assert_auto_variants("off", "Ela vai a unha feira da aldea e leva pan para a súa nai.")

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
        self._assert_auto_variants("off", "Там написано имя.\n\n«Он сказал правду».")

    def test_bulgarian_plural_in_a_question_does_not_borrow_the_quoted_language(self):
        for question in (
            "Как там произнасят «здравей»?", "Как там говорят „здравей“?",
            "Как там говорят хората «договор»?",
            "Как там говорят «здравей?»?",
            "Как там стоят нещата с «договор»?", "Как там знаят думата «мерси»?",
            "Как там\nживеят хората според «Книгата»?", "Как там спят децата в «стаята»?",
            "Как там ходят децата на «училище»?", "Как там летят птиците над «София»?",
        ):
            self._assert_auto_variants("off", question)
        for question in (
            "Как там говорят договор?", "Как там пишут договор в банке?", "Как произносят «договор»?",
            "Как там говорят «Как се пише договор?»?", "Как там слово «договор» держат?",
            "Как там говорят «самолёт»?", "Как там пишут ответ в письме?",
        ):
            self._assert_auto_variants("ru", question)

    def test_sound_verbs_with_russian_cases_and_bulgarian_articles(self):
        for phrase in (
            "там\nгромко звучат голоса", "там громко звучал голос", "там громко звучала песня",
            "там в зале звучали голоса", "в комнате звучала музыка", "звучат голоса диких птиц",
            "звучат стихи Пушкина", "звучат слова моей песни", "звучал голос певца в зале",
            "в зале звучали слова",
        ):
            self._assert_auto_variants("ru", f"Как {phrase}?")
        self._assert_auto_variants("ru", "Он звучал уверенно и ровно.")
        for phrase in (
            "звучат имената на този език", "звучат стиховете на този поет",
            "там звучат думите в песента", "звучало слово «дверь» в края на приказката",
        ):
            self._assert_auto_variants("off", f"Как {phrase}?")

    def test_bulgarian_auxiliaries_and_second_person_endings(self):
        for phrase in (
            "бе дошла вчера домой", "бе отишла без билет вчера", "бе писала по фейсбуку",
            "е купила билет по интернету", "разбра за кой влак е купила билет",
            "избрала завеси за дом", "намериш журнал за някой", "избереш канал за дом",
            "избереш сигнал за дом", "намериш квартал за дом", "бе минала под някой мост",
            "купиш билет по нету", "платиш кредит по имейлу", "резервираш кабинет за музей",
            "намериш предмет по интернету", "избереш предмет по меню", "резервираш полет по нету",
            "намерил билет за някой", "платил за кой влак", "избрала завеси за свой дом",
            "разбра кой платил по скайпу", "разбра как някой платил по скайпу",
        ):
            self._assert_auto_variants("off", f"Как {phrase}?")
        for phrase in ("наш малыш спит под столом", "ваш малыш сидит за столом", "сильно шумит душ за окном",
                       "растет камыш под мостом", "звучит марш за окном", "лежит карандаш под столом",
                       "стоит шалаш под мостом"):
            self._assert_auto_variants("ru", f"Как {phrase}?")

    def test_russian_instrumentals_accept_productive_verb_endings(self):
        for phrase in (
            "пишет автор за столом", "сидит кошка под столом", "спит собака под столом",
            "едет поезд под мостом", "растет трава за окном", "летит птица над домом",
            "плачет ребенок под столом", "блестит снег за окном", "стоит стол под окном",
            "купила билет по интернету", "заказала блюдо по меню", "прочитала меню по меню",
        ):
            self._assert_auto_variants("ru", f"Как {phrase}?")
        for noun in ("билет", "пастет", "кредит", "кабинет", "журнал", "канал", "сигнал", "квартал"):
            self._assert_auto_variants("off", f"Как купи {noun} за музей?")
        self._assert_auto_variants("ru", "Там дети сидят под столом.")
        self._assert_auto_variants("ru", "Там пишет заметки за столом.")
        self._assert_auto_variants("off", "Как купиш стол за музей?")
        self._assert_auto_variants("off", "Как избереш шкаф за дом?")
        self._assert_auto_variants("off", "Как купил билет за твой дом?")
        self._assert_auto_variants("off", "Как избрала песен за мой дом?")

    def test_serbian_locations_after_rain_and_russian_fixed_nouns(self):
        for place in ("ресторану", "аутобусу", "возу", "врту", "супермаркету", "позоришту"):
            self._assert_auto_variants("off", f"Она у {place} читала роман.")
        for ending in ("у воду", "у цркву", "у школу", "у двориште и нашло кост", "и видело птицу"):
            self._assert_auto_variants("off", f"Оно после кише пошло {ending}.")
        for noun in ("какао", "табло"):
            self._assert_auto_variants("ru", f"Она после {noun} читала газету.")
        self._assert_auto_variants("ru", "Оно после метро ело суп дома.")
        self._assert_auto_variants("ru", "Оно после метро читало газету.")
        self._assert_auto_variants("off", "Она после кише тихо читала у возу.")
        self._assert_auto_variants("ru", "Она певала песни о кино и театре.")
        self._assert_auto_variants("ru", "Она после урока читала у Нацу.")

    def test_serbian_quantifiers_and_long_clitics(self):
        self._assert_auto_variants("off", "Она при том свако лето читала.")
        self._assert_auto_variants("off", "Она певала о шоу сваког лета.")
        self._assert_auto_variants("off", "Деца су након неког веома дугог топлог дана нашла лопту или торбу.")
        self._assert_auto_variants("off", "Гости су након тог неког веома дугог тешког пута нашли сат или торбу.")
        self._assert_auto_variants("ru", "Она пишет заметки у Ким при том.")

    def test_russian_verb_order_around_a_name(self):
        for phrase in (
            "Поехала она домой", "Пришла она домой", "Она вошла в дом", "Она ушла домой",
            "Она вернулась", "Она прошептала", "Она читала книгу", "Она молчала тихо", "Она спала дома",
        ):
            self._assert_auto_variants("ru", f"{phrase} после Рада.")
        self._assert_auto_variants("off", "Она после рада читала реч «сидела» у дому.")
        self._assert_auto_variants("off", "Они после обеда долго тихо она говорили.")

    def test_portuguese_foi_can_link_a_subject_to_a_noun(self):
        for subject in ("O problema", "A causa", "A resposta"):
            self._assert_auto_variants("pt", f"{subject} foi a unha do pé e ela mostrou as unhas para o médico.")
        self._assert_auto_variants("off", "Ela chegou a unha feira no pátio da escola e levou pan.")
        self._assert_auto_variants("off", "Ela foi a unha feira na vila e mercou pan.")
        self._assert_auto_variants("off", "Ela mirou a unha árbore na rúa antes de entrar.")
        self._assert_auto_variants("off", "Ela foi a unha da vila, e non a outra casa no monte.")
        self._assert_auto_variants("off", "Ela foi a unha feira da aldea e mercou unhas mazás para a súa nai.")

    def test_russian_nouns_and_imperatives_do_not_imply_bulgarian_articles(self):
        for phrase in (
            "ребята пишут «договор»", "ребята говорят «Как се пише договор?»", "пишут ребята слово «договор»",
            "ребята сидят за столом", "громко звучат ребята", "пишут «договор», скажите",
            "пишут слово «договор» в анкете студента", "пишут «золото» ребята", "ребята\nчитают «договор»",
        ):
            self._assert_auto_variants("ru", f"Как там {phrase}?")
        for noun in ("думите", "имената", "песните", "героите", "хората", "децата", "гласовете"):
            self._assert_auto_variants("off", f"Как там говорят {noun} «договор»?")

    def test_instrumental_phrases_distinguish_subjects_from_bulgarian_verbs(self):
        for phrase in (
            "милаш говорит тихо за столом", "чуваш пишет заметки за столом", "торгаш шумит за окном",
            "шабаш шумит за окном", "наш палаш лежит под столом", "лежит гуляш под стеклом",
            "лаваш лежит рядом под стеклом", "лаваш лежит под стеклом", "лежит палаш под столом",
        ):
            self._assert_auto_variants("ru", f"Как {phrase}?")
        for phrase in ("резервираш полет по нету", "намериш предмет по меню", "купиш билет за музей"):
            self._assert_auto_variants("off", f"Как {phrase}?")
        self._assert_auto_variants("off", "Как избираш букет за герой, получил медал?")

    def test_loan_nouns_cannot_supply_a_predicate_or_instrumental_case(self):
        for noun in (
            "предмет", "букет", "макет", "сюжет", "пистолет", "туалет", "визит", "лимит", "секрет", "совет",
            "привет", "балет", "браслет", "скелет", "аппетит", "алфавит", "бандит", "гранит", "магнит",
            "транзит", "дефицит",
        ):
            self._assert_auto_variants("off", f"Как купи {noun} по интернету?")
        for noun in ("музей", "лицей", "трофей", "юбилей", "ручей", "хоккей", "лакей", "злодей", "дисплей"):
            self._assert_auto_variants("off", f"Как избрала билет за {noun}?")
        self._assert_auto_variants("ru", "Как купил билет по интернету?")
        self._assert_auto_variants("ru", "Как там кошка спит за печкой?")

    def test_plural_questions_use_the_language_of_the_frame(self):
        for verb in ("пишат", "кажат", "решат"):
            self._assert_auto_variants("off", f"Как там {verb}\nслово «договор»?")
        for verb in ("слышат", "держат"):
            self._assert_auto_variants("ru", f"Как там {verb} слово «договор»?")
        for phrase in (
            "поют дети в зале дружно", "живут люди в городе", "говорят правду дети", "пишут письма девочки",
            "читают книги ученики", "строят дома рабочие", "варят суп повара", "ждут письмо на почте",
            "зовут мастера в цеху", "танцуют весело до утра", "строят дома летом", "варят суп зимой дома",
            "говорят дети вечером", "говорят в городе летом",
        ):
            self._assert_auto_variants("ru", f"Как там {phrase}?")
        for noun in ("институт", "маршрут", "минут", "приют", "салют", "уют", "тут"):
            self._assert_auto_variants("off", f"Как там {noun} «поздрав»?")
        self._assert_auto_variants("off", "Как там говорят за книги в парка?")

    def test_serbian_destinations_outrank_shared_past_forms(self):
        for place in ("школу", "ресторан", "цркву", "реку", "собу", "пошту", "воду", "град", "продавницу", "болницу"):
            self._assert_auto_variants("off", f"Она после рада пришла у {place}.")
            self._assert_auto_variants("off", f"Они ушли у {place} поново.")
        self._assert_auto_variants("off", "Она после кише ушла у школу.")
        self._assert_auto_variants("ru", "Она после Рада пришла в школу.")
        self._assert_auto_variants("ru", "Она после Рада ушла домой.")

    def test_serbian_clitics_and_time_phrases_around_loan_words(self):
        for phrase in (
            "Она у шоу поново читала роман.", "Она певала у шоу вечерас.", "Она певала у шоу сваке године.",
            "Она при том сваку годину читала.", "Она при том свака жена читала.", "Она при том сваким гласом певала.",
            "Деца су након неког веома дугог тешког мирног светлог дана нашла лопту или торбу.",
        ):
            self._assert_auto_variants("off", phrase)
        self._assert_auto_variants("ru", "Она в Су читала статью и ждала.")

    def test_agreeing_russian_past_with_objects_or_locations_after_a_name(self):
        for phrase in (
            "читала газету", "писала письмо", "смотрела фильм", "готовила ужин", "мыла посуду", "учила уроки",
            "пела песню", "прибежала", "прилетела", "позвонила", "работала в саду", "гуляла в парке",
            "спала одна", "молчала одна", "лежала одна",
        ):
            self._assert_auto_variants("ru", f"Она {phrase} после Рада.")
        self._assert_auto_variants("ru", "Она читала газету\nпосле Рада.")
        self._assert_auto_variants("off", "Она после рада читала реч «сидела» у дому.")
        self._assert_auto_variants("off", "Она после рада спавала и читала.")

    def test_neuter_past_after_an_unchanged_noun_needs_another_clue(self):
        for phrase in ("кафе читало газету", "кафе крепко спало", "кафе крепко уснуло", "шоссе крепко спало"):
            self._assert_auto_variants("ru", f"Оно после {phrase}.")
        self._assert_auto_variants("off", "Оно после кафе пошло у двориште.")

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
        for name in ("[«AMB DE PEL»)", "[«AMB DE PEL”]", "[«AMB\n\nDE PEL»]", "[«AMB DE PEL»"):
            self.assertNotIn(("di", "amb"), list(lpp._get_adjacent_word_pairs("DI " + name, name_prefix="di")))

    def test_foi_with_portuguese_context_and_galician_destinations(self):
        for text in (
            "O problema foi a unha que doeu e depois ela mostrou as unhas.",
            "O problema foi a unha\nque doeu e depois ela mostrou as unhas.",
            "O problema foi a unha que doeu e ela mostrou as unhas para o médico.",
            "A causa foi a unha em si e ela mostrou as unhas.",
            "O problema foi a unha do pé e ela mostrou as unhas na feira.",
            "A causa foi a unha do pé e depois ela viu as unhas na vila.",
            "A causa foi a unha da mão e ela viu as unhas na sala.",
            "O problema foi a unha dolorida e depois ela mostrou as unhas.",
            "O problema foi a unha\ndo pé e depois ela mostrou as unhas.",
            "Foi a unha do dedo que a Non viu na vila e levou para o médico.",
            "Ela viu aquela longa, fina, clara, velha unha na caixa e depois viu as unhas do pé.",
        ):
            self._assert_auto_variants("pt", text)
        for text in (
            "Ela foi a unha feira na vila e mercou pan.",
            "Ela foi a unha da vila, e non a outra casa no monte.",
            "Ela foi a unha casa onde a muller gardaba a chave da porta.",
            "Ela foi a unha da vila e gardaba a chave da porta.",
            "Ela foi a unha feira da vila e depois levou pan para o mercado.",
        ):
            self._assert_auto_variants("off", text)

    def test_preposed_speech_verbs_and_named_speakers(self):
        for text in (
            "Спросила она:\n\n«Ты повернёшь сюда утром?»",
            "Марта сказала: «Я завтра не приеду».",
            "«Я завтра не приду» — сказала Вера.",
        ):
            self._assert_auto_variants("ru", text)
        self._assert_auto_variants("off", "Там е написано:\n\n«Ты повернёшь сюда утром?»")

    def test_russian_case_checks_allow_independent_verbs_and_nouns(self):
        for text in (
            "Она после Рада плакала и долго молчала.",
            "Там гуляш стоит под стеклом.",
            "Там по интернету мастер заказал билет.",
            "Как там строго судят по меню?",
            "Как там обычно ходят по мосту?",
        ):
            self._assert_auto_variants("ru", text)
        for text in (
            "Она после рада спавала и читала.",
            "Как там избра пица по меню?",
            "Как резервираш полет по нету?",
            "Как там говорят хората «договор»?",
        ):
            self._assert_auto_variants("off", text)

    def test_well_formed_square_brackets_can_wrap_a_compound_surname(self):
        passage = "Il padre di [«Amb de Pel»] era dietro la porta. Il nonno di [«Els Van Pel»] era nella casa."
        for sample in (passage, passage.upper()):
            self.assertEqual("it", lpp.resolve_book_prompt_language("auto", sample))
        self.assertNotIn(("di", "amb"), list(lpp._get_adjacent_word_pairs("DI [«AMB DE PEL»)", name_prefix="di")))

    def test_unha_with_coordinated_or_modified_adjectives_and_foi(self):
        for adverb in ("muito", "pouco", "bem", "bastante", "tão"):
            self._assert_auto_variants("pt", f"Ela viu aquela {adverb} fina unha na caixa da sala de Non e saiu.")
        for text in (
            "Ela viu esta fina, quebrada, clara e curva unha na caixa da sala de Non e saiu.",
            "Foi a unha do polegar que a Non cortou com a tesoura na sala.",
            "Ela viu esta fina, clara unha na caixa da sala de Non e saiu.\n\n, clara unha na caixa da sala de Non.",
        ):
            self._assert_auto_variants("pt", text)
        self._assert_auto_variants("off", "Ela viu esta pequena casa e unha muller na porta da casa.")
        self._assert_auto_variants("off", "Ela foi a unha casa onde a muller gardaba a chave da porta.")
        self._assert_auto_variants("off", "Ela foi a unha punta do dedo de pedra que tiña unha fenda.")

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
            # Two Hausa words tie two unshared Portuguese words in this synthetic sequence.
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

    def test_shared_nouns_verbs_and_adjectives_need_other_russian_evidence(self):
        for text in (
            "Не зная за кой ден става дума, но не искам да чакам до сутринта.",
            "Моят приятел не работи, а почива.",
            "Там учител чака, а не спят.",
            "Наш малий брат не спить вдома.",
            "Тихий сад, а брат не спить.",
            "Там тихий сад, а сестра не спить.",
            "На двары стаяла малая хата.",
            "На двары высокая сасна стаяла.",
            "Она данас мирно чека хотел.",
            "Они после модел градили.",
            "Учител чека долу, а не спие.",
            "Там учител чака, а не спие.",
        ):
            with self.subTest(text=text):
                self.assertEqual("off", lpp.resolve_book_prompt_language("auto", text))

    def test_shared_past_forms_with_russian_context(self):
        for text in (
            "Он и она после обеда читали книгу.",
            "Он и она после ужина читали книгу.",
            "Они после говорили долго.",
            "Они при встрече говорили долго.",
            "Они при встрече говорили тихо.",
            "Она не говорила с ним после обеда.",
            "Он не читал книгу после обеда.",
            "Он посмотрел в окно. Она молчала.",
            "Не зная дороги, путник поднялся по склону к дому.",
            "Сидевший у реки мальчик глядел на воду.",
            "Не успел ее догнать и остановить.",
            "Они после обеда читали газету.",
            "Они читали книгу до рассвета.",
            "Она говорила с ним до утра.",
            "Она смотрела на него и молчала.",
            "Они говорили после обеда.",
            "Там не было видно ни огонька.",
            "Они стояли при входе и ждали.",
        ):
            with self.subTest(text=text):
                self.assertEqual("ru", lpp.resolve_book_prompt_language("auto", text))

    def test_belarusian_instrumental_and_adverb_endings_are_ambiguous(self):
        for text in (
            "На двары стаяла малая хата, а кругом сад.",
            "На двары стаяла малая хата за сталом.",
            "На двары за акном стаяла высокая сасна.",
        ):
            with self.subTest(text=text):
                self.assertEqual("off", lpp.resolve_book_prompt_language("auto", text))
        self.assertEqual("ru", lpp.detect_book_language("На небе звёзды, над домом дым."))

    def test_russian_short_predicates_and_serbian_adjectives(self):
        for code, text in (
            ("ru", "Она спокойна, она молчалива, она сосредоточена, она собрана."),
            ("ru", "Она внимательна, она собрана."),
            ("ru", "Она после болезни бодра и здорова."),
            ("off", "Она мирна, она тиха, она сталожена."),
            ("off", "Она после одмора бодра и здрава."),
        ):
            for sample in (text, text.upper()):
                with self.subTest(sample=sample):
                    self.assertEqual(code, lpp.resolve_book_prompt_language("auto", sample))

    def test_russian_past_agreement_and_serbian_auxiliaries(self):
        for text in (
            "Они после говорили о погоде.",
            "Они после говорили с другом.",
            "Они после говорили тихо.",
            "Они после говорили о поезде.",
            "Она не говорила с соседом о погоде.",
            "Он сам говорил о погоде за ужином.",
            "Я сам открыл своё окно на шумной улице.",
            "Сам старик открыл тяжёлую дверь.",
            "Он и сам молчал после обеда.",
            "Оно лежало на полу у двери.",
            "Она взглянула на него и кивнула.",
            "Они долго пели на берегу моря.",
            "Она до утра пела у двери дома.",
            "Они не сразу поняли друг друга.",
            "Он после захода солнца ждал у двери.",
            "Они при свете лампы говорили негромко.",
        ):
            with self.subTest(text=text):
                self.assertEqual("ru", lpp.resolve_book_prompt_language("auto", text))
        for text in (
            "Они су после говорили тихо.",
            "Они нису после говорили тихо.",
            "Она се после вратила кући.",
            "Она се после вратила у град.",
            "После се она вратила у град.",
            "Они после модел градили.",
            "Он и она радили, ходали и певали.",
            "Он и она радили, ходали и певали. " * 3,
            "Она данас мирно чека хотел.",
            "Он данас мирно чека хотел.",
            "Она данас чека испред хотела.",
        ):
            with self.subTest(text=text):
                self.assertEqual("off", lpp.resolve_book_prompt_language("auto", text))

    def test_russian_predicates_with_shared_subjects(self):
        for text in (
            "Они после вчерашней встречи тихо говорили.",
            "Они после встречи с другом тихо говорили.",
            "Они после летней встречи с другом тихо говорили.",
            "Они после обеда долго тихо говорили.",
            "Она тиха и спокойна после обеда.",
            "Они после ужина говорят в саду.",
            "Они после обеда читают книгу.",
            "Она молчит, она терпит, она помнит.",
            "Он работает, он читает, он отдыхает.",
            "Он считает, он пишет, он верит.",
            "Он не молчит. Он не смотрит. Он не спит.",
            "Они идут, они бегут, они спешат.",
            "Она готова, она собрана, она полна сил.",
            "Он спокоен, он сосредоточен, он внимателен.",
            "Он молчалив, он насторожен, он собран.",
            "Она читала вслух у окна до обеда.",
            "Она тихо уснула у окна дома.",
            "Они шептали о доме и саде.",
            "Они сами долго говорили о школе.",
            "Она говорила с другом до ночи.",
            "Они в саду долго пели до зари.",
            "Она ходила на работу рано.",
            "Они играли возле старого дома.",
            "Он молчал долго и слушал радио.",
            "Он молчал и слушал радио дома.",
            "Я говорю, я молчу, я жду от утра до заката.",
            "Я сам говорил, я сам молчал, я сам спал.",
        ):
            self._assert_auto_variants("ru", text)

    def test_serbian_conditional_and_clipped_narrative(self):
        for text in (
            "После би они говорили о времену.",
            "После би они говорили тихо.",
            "Они после говорили о времену, а она седела поред прозора.",
            "Она читала наглас у соби до ручка.",
            "Она после читала наглас у соби до ручка.",
            "Она пала у блато, лежала до зоре.",
            "Она устала у зору, кувала кафу, читала до подне.",
            "Она мирна, она тиха, она сталожена.",
            "Он миран, он тих, он сталожен.",
            "Она ради, она чита, она гледа.",
            "Она читала у соби до зоре.",
            "Они после певали у хору.",
            "Они после ручка играли карте.",
            "Она после ручка читала новине.",
            "Она чита интернет, она користи интернет.",
        ):
            self._assert_auto_variants("off", text)

    def test_russian_case_and_spelling_against_east_slavic_rivals(self):
        self._assert_auto_variants("ru", "Ты там с братом, а мы с утра дома.")
        self._assert_auto_variants("ru", "Ты там найдёшь тёплое место у окна.")
        self._assert_auto_variants("off", "На двары стаяла малая хата, а кругом сад.")
        self._assert_auto_variants("off", "Я встаю, я мовчу, я чекаю до ранку.")

    def test_russian_present_and_short_adjectives(self):
        for text in (
            "Она после обеда молчит. Она молчит до вечера.",
            "Она не молчит, она тихо молчит.",
            "Она после концерта шуршит бумагой.",
            "Она не молчит дома вечером.",
            "Она после молчит до рассвета.",
            "Она после обеда сидит у окна.",
            "Она носит пакет и билет в сумке.",
            "Она сидит и смотрит на дом.",
            "Она после обеда читает и пишет.",
            "Она после ужина долго молчит.",
            "Она молчит долго и тихо дома.",
            "Она бледна и полна сил после сна.",
            "Она грустна и нарочито тиха после разговора.",
        ):
            self._assert_auto_variants("ru", text)
        for text in (
            "Она носи пакет и билет у торби.",
            "Она има билет и кредит у банци.",
            "Она има кредит и депозит у банци.",
            "Они носе апарат и плакат у торби.",
            "Она пакет и билет носи у торби.",
            "Они апарат и плакат носе у торби.",
            "Она после носи пакет и билет у торби.",
            "Они после носе апарат и плакат у торби.",
            "Она ради, она броји, она пева до мрака.",
            "Она мирна, она тиха, она сталожена.",
        ):
            self._assert_auto_variants("off", text)

    def test_russian_predicates_after_modifiers_and_prepositions(self):
        for text in (
            "Она после урока дома готовит обед.",
            "Она после болезни слаба и худа.",
            "Она после болезни бледна и слаба.",
            "Они после урока учат слова.",
            "Они после прогулки шли к реке.",
            "Они после обеда спешат в школу.",
            "Она после дождя сидела у гуру.",
            "Она не колет и не мелет зерно дома после обеда.",
            "Она колет дрова во дворе.",
            "Он колет дрова, она мелет зерно.",
            "Она мелет и колет на кухне.",
            "Она после обеда платит кредит.",
            "Она кредит не платит до обеда.",
            "Она колет дрова одна до ночи.",
        ):
            self._assert_auto_variants("ru", text)
        for text in (
            "Она после болести гладна и слаба.",
            "Она после болести слаба и мршава.",
            "Она после концерта причала о ручку.",
            "Она после часа сама носи кревет и депозит у салу.",
            "Она после болести мила и блага.",
            "Она после наставе певала у новом парку.",
            "Она после наставе седела у старом дому.",
        ):
            self._assert_auto_variants("off", text)

    def test_serbian_fronted_objects_and_finite_verbs(self):
        for text in (
            "Она интернет не користи у школи.",
            "Она кредит троши на поклоне.",
            "Она кредит и депозит чува у банци.",
            "Она цео кредит и депозит чува у банци.",
            "Она кредит врати банци после подне.",
            "Она после чува кредит у банци.",
            "Она после носи интернет и кредит.",
            "Она не користи интернет.",
            "Она после интернета чува пакет.",
            "Она кредит и депозит држи за децу.",
            "Она после радила у банци.",
            "Она портрет не користи за рекламу.",
            "Она портрет чува на зиду.",
            "Она портрет врати после часа.",
            "Она пакет и билет носи на посао.",
            "Она кларинет не носи на пробу.",
            "Она портрет и кларинет носи у школу.",
            "Она после часа седела у школи.",
            "Она после паузе носила пакет у торби.",
            "Она после подне читала писмо.",
            "Она и он после радили у башти.",
            "Она и он радили у башти после подне.",
        ):
            self._assert_auto_variants("off", text)
        # No known Serbian predicate or locative to rule these objects out.
        for noun in ("интернет", "билет", "пакет", "кабинет", "букет", "комитет", "лимит", "магнит", "депозит", "портрет"):
            self._assert_auto_variants("off", f"Она {noun} не жели да види.")
        self._assert_auto_variants("off", "Они плакат не желе да виде.")

    def test_russian_imperatives_and_homographs_are_not_serbian_vetoes(self):
        for text in (
            "Она говорит: носи новую шляпу, она тебе идёт.",
            "Она говорит: носи новый плащ, он тебе идёт.",
            "Носи новую шляпу, она тебе идёт.",
            "Она говорит: носи новую шапку.",
            "Она просит: носи новый плащ.",
            "Она шепчет: носи новую шапку.",
            "Она носит новые очки на носе.",
            "Она поёт высокую ноту си.",
            "Она нашла старую монету в один су.",
            "Она прочла: се человек. Она закрыла книгу.",
            "Она говорит: сам выбирай шляпу.",
            "Она говорит: ходи в школу, води сестру за руку.",
        ):
            self._assert_auto_variants("ru", text)
        self._assert_auto_variants("off", "Она се после вратила у град.")
        self._assert_auto_variants("off", "Он и она су отишли после у град.")

    def test_loan_noun_families_and_russian_verb_stems(self):
        for text in (
            "Она балет уопште не воли.",
            "Она балет не гледа често.",
            "Она тоалет не чисти често.",
            "Она омлет уопште не воли.",
            "Она жилет уопште не пере.",
            "Она рулет уопште не воли.",
            "Они квадрат уопште не користе.",
            "Она квалитет не цени високо.",
            "Она не гледа балет често.",
            "Она слаба и бледна после тешке болести.",
        ):
            self._assert_auto_variants("off", text)
        for predicate in (
            "колет дрова", "проколет шину", "мелет зерно", "перемелет кофе", "полет огород",
            "стелет ковер", "постелет плед", "грозит кулаком", "возит сестру", "победит в споре",
        ):
            self._assert_auto_variants("ru", f"Она после обеда {predicate}.")

    def test_soft_sign_distinguishes_russian_from_bulgarian_only(self):
        self._assert_auto_variants("ru", "Как горько в пустом доме, как тихо и тускло за окном.")
        self._assert_auto_variants("ru", "Как тихо за окном, как светла ночь.")
        self._assert_auto_variants("ru", "Как тихо за окном, как долго спала лошадь.")
        self._assert_auto_variants("ru", "Как тихо, как горько и пусто.")
        self._assert_auto_variants("off", "Как вика името Игорь на снимката, как го произнася?")
        self._assert_auto_variants("off", "Как се пишат имената «Игорь» и «Любовь»? Как ги произнася?")
        self._assert_auto_variants("off", "Как е на руски «горько»? Как звучи на глас?")
        self._assert_auto_variants("off", "Как се пише думата « горько » на руски?")
        # A sample starts between the opening quote and the quoted word.
        self._assert_auto_variants("off", "Как се пише думата « горько » на руски?\n" * 317)
        self._assert_auto_variants("off", "Как се пише думата „горько“ на руски?")
        self._assert_auto_variants("off", "Как да кажа «горько!» на руски?")
        self._assert_auto_variants("off", "Как там нощем пеят, Доньо? Как там по тихите улици се прибираш?")
        self._assert_auto_variants("off", "Там малий хлопчик спить у саду.")

    def test_bulgarian_russian_mentions_and_russian_soft_sign_nouns(self):
        for text in (
            "Как се пише договор за наем с Игорь?",
            "Казаха: «Как горько и больно звучат слова.»",
            "Казаха: „Как горько и больно звучат слова.“",
            "Казаха: «Как горько, но вярно звучат слова.»",
            "Как звучи думата «Мне очень больно» на руски?",
            "Казаха: «Мне очень жаль, что сегодня темно».",
            "Как е името Игорь? Там под навесом на гарата ли стои табелата?",
            "Как се казва израз «как горько плаче» на руски?",
            "Как се казва „Мне жаль, господин“ на руски, как звучи?",
            "Как се пише „Мне так больно сегодня“ на руски? Как звучи на глас?",
            "Как се пише „Мне горько от этих слов“ на руски? Как звучи?",
        ):
            self._assert_auto_variants("off", text)
        self._assert_auto_variants("ru", "Там вдали стояла ель, а после дождя темнела даль.")
        self._assert_auto_variants("ru", "Как на самом деле звучит слово «горько»?")
        self._assert_auto_variants("ru", "Как сегодня звучит слово «горько»?")
        self._assert_auto_variants("ru", "Как слово «больно» звучит в стихах?")
        self._assert_auto_variants("ru", "Как «горько» и «больно» звучит на самом деле.")
        self._assert_auto_variants("ru", "Как «жаль» и «больно» звучат в песне?")
        self._assert_auto_variants("ru", "Как жаль, там трудно. После дождя стало так горько.")
        self._assert_auto_variants(
            "ru", "Она сказала, что не поняла вопрос. Он ответил, что поможет ей потом. "
            "— Как се пише на руски? Она только покачала головой.",
        )

    def test_russian_fixed_names_and_shared_serbian_context(self):
        for text in (
            "Она после урока читала у Нацу.",
            "Она после урока пила чай у Чжоу.",
            "Она после урока у Лу читала газету.",
            "Она читала долго у Нацу и ждала подругу.",
            "Она ждала подругу у Чжоу.",
            "Она говорила о Ху после завтрака.",
            "Они остались у Нацу до самого вечера.",
            "Она после урока стояла у Ху и ждала подругу.",
            "Она после обеда осталась у Лу и пила какао.",
            "Она после урока сидела долго у Ху и пила молоко.",
            "Она после урока о Ху говорила спокойно.",
            "Он после урока сам читает книгу.",
            "Она потом читает газету дома.",
        ):
            self._assert_auto_variants("ru", text)
        for text in (
            "Она после паузе се умила и строго пазила на ред.",
            "После паузе су они радили до мрака.",
            "Она после паузе носи торбу и строго пази на сат.",
            "Они после паузе носе торбе и строго пазе на сат.",
            "Она предмет и пакет носи до сале.",
            "Она рукомет не воли, хоче да гледа балет.",
            "Она после наставе седела у старом дому.",
            "Он после паузе оста сам и строго пази на сат.",
            "Он оста сам и строго пази на сат.",
            "Послао сам пакет после паузе, а она потом строго пази на сат.",
            "Она после часа читала у граду.",
        ):
            self._assert_auto_variants("off", text)

    def test_serbian_clitics_after_phrases_and_finite_nosi(self):
        for text in (
            "Овде су они сада нешто нашли.",
            "Они и гости су на спрату нашли благо.",
            "Они и други гости су нашли нешто на столу.",
            "После дугог рада су они нешто нашли.",
            "После паузе су они радили до мрака.",
            "Тада се она на месту окренула.",
            "Тада се она нашла на спрату.",
            "Она рече да си нешто нашла.",
            "Он сам тврди да су пронашли благо.",
            "Он носи журнал у руци сваки дан.",
            "Он носи плакат „Нашли благо!“",
            "Они носе плакат „Нашли благо!“",
            "Они носе бели папир на спрату.",
            "Она носи ствари на послу сваки дан.",
        ):
            self._assert_auto_variants("off", text)
        for text in (
            "Она пела ноту си и тут же умолкла.",
            "Он после обеда нашёл ещё два су.",
            "Она нашла пятно на носе у кота.",
            "Она шепчет: «Се истина, се правда».",
            "Она говорит: носи шляпу каждый день.",
        ):
            self._assert_auto_variants("ru", text)

    def test_shared_negation_and_location_do_not_make_a_russian_predicate(self):
        for word in ("апетит", "дефицит", "квартет", "буфет", "кадет", "предмет", "паркет", "рукомет"):
            self._assert_auto_variants("off", f"Она {word} уопште не воли.")
        for word in ("институт", "маршрут", "салют", "атрибут", "регрут"):
            self._assert_auto_variants("off", f"Они {word} уопште не воле.")
        for word in ("канал", "журнал", "финал", "сигнал", "скандал", "вокзал", "кристалл", "идеал"):
            self._assert_auto_variants("off", f"Он сам {word} не гледа често.")
        self._assert_auto_variants("off", "Она апетит на столу не губи.")
        self._assert_auto_variants("off", "Она после часа апетит не губи лако.")
        self._assert_auto_variants("off", "Она строго пазила на децу.")
        self._assert_auto_variants("off", "Она певала на спрату цео дан.")
        self._assert_auto_variants("ru", "Она после урока не видит доску.")
        self._assert_auto_variants("ru", "Они после урока бегут домой.")
        self._assert_auto_variants("ru", "Они после урока учат слова.")
        self._assert_auto_variants("ru", "Он после урока читал журнал.")
        self._assert_auto_variants("ru", "Он вчера читал газету дома.")
        self._assert_auto_variants("ru", "Он долго молчал за столом.")
        self._assert_auto_variants("ru", "Он не знал ответа на вопрос.")
        self._assert_auto_variants("ru", "Они подолгу не играли дома.")
        self._assert_auto_variants("ru", "Она ждала старого друга дома.")

    def test_russian_instrumentals_and_indeclinable_nouns(self):
        for text in (
            "Ты там с сестрой, а мы дома.",
            "Вы там с тётей, а мы дома до утра.",
            "Ты там с\nбратом, а мы с утра дома.",
            "Она после обеда сидела у какаду.",
            "Он после обеда сидел у кенгуру.",
            "Она после урока сидела у Том и пила молоко.",
            "Она после урока пила чай у Том.",
            "Она после урока читала у Чжу.",
            "Она после урока говорила у фрау.",
            "Она после урока тихо сидела у Нацу.",
            "Она после урока сидела у Чжу. Она после обеда читала роман у Чжу.",
            "Она после урока сидела у фрау. Она после обеда читала у фрау.",
        ):
            self._assert_auto_variants("ru", text)
        self._assert_auto_variants("off", "Ты там з сястрой, а мы каля дома.")
        self._assert_auto_variants("off", "Они после певали у хору.")
        self._assert_auto_variants("off", "Она чита реч «сидела» у старом дому.")
        self._assert_auto_variants("off", "Она после рада читала реч «сидела» у дому.")
        self._assert_auto_variants("off", "Она после рада седела у том парку.")
        self._assert_auto_variants("off", "Она после наставе седела у великом стану.")

    def test_short_russian_clauses_only_activate_above_the_letter_minimum(self):
        for text in ("Она после обеда молчит.", "Ты там босиком, а мы дома.", "Вы там с тётей, а мы дома."):
            for sample in (text, text.upper()):
                self.assertEqual("", lpp.detect_book_language(sample))
            self._assert_auto_variants("ru", (text + "\n") * 2)

    def test_russian_joint_subjects_and_serbian_locatives(self):
        self._assert_auto_variants("ru", "Она и он играли на дворе до ночи.")
        self._assert_auto_variants("ru", "Она и он читали книгу дома.")
        self._assert_auto_variants("ru", "Она и он вместе ужинали дома.")
        self._assert_auto_variants("off", "Он и она радили, ходали и певали.")
        self._assert_auto_variants("off", "Она после концерта причала о плесу.")
        self._assert_auto_variants("off", "Она на путу певала песму.")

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
        self.assertLessEqual(len(bounded), lpp.DETECT_SAMPLE_CHARS + 4)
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
                self.assertEqual(3, len(sample.split("\n\n")))
        # Script detection also supports long runs with no word separators.
        self.assertEqual("zh", lpp.detect_book_language("天空" * 8000))
        aligned = "word " * (lpp.DETECT_SLICE_CHARS // 5)
        self.assertEqual("\n\n".join([aligned] * 3), lpp._get_detection_sample(aligned * 4))
        # Separate Spanish excerpts cannot supply the Catalan phrase "va arribar".
        for gap in ("\n", "\r", ". ", ", "):
            self._assert_auto_variants("es", f"El tren va{gap}arribar al puerto en el centro de la ciudad.")
        # A slice ending in "va" followed by one starting with "a"
        # must not invent the Spanish construction "va a".
        phrase = "EL PARE VA ARRIBAR A CASA AMB EL NEN DEL CARRER EN UN COTXE."
        self.assertEqual("", lpp.detect_book_language((phrase + "\n") * (lpp.DETECT_SAMPLE_CHARS // len(phrase) + 2)))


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
        with patch.object(tp, "resolve_active_language_pack", return_value=replace(fr_pack, version="99")):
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
                with patch.object(tp, "_call_segment", side_effect=RuntimeError("reached the model")), \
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
            ("off", f"Она носи плакат {quote}."),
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

    @given(st.lists(st.sampled_from(("долго", "тихо", "медленно", "с другом", "у окна")), max_size=12),
           st.booleans())
    @hyp_example(["долго", "тихо"], True)
    def test_past_agreement_extends_to_the_clause_boundary(self, modifiers, upper):
        for separator, expected in ((" ", "ru"), (". ", "off"), (" она ", "off")):
            text = " ".join(["Они после обеда", *modifiers]) + separator + "говорили."
            self.assertEqual(expected, lpp.resolve_book_prompt_language("auto", text.upper() if upper else text))

    @given(st.sampled_from(("Она носи", "Она има", "Они носе")),
           st.permutations(("билет", "кредит", "пакет", "апарат", "плакат", "депозит")), st.booleans())
    @hyp_example("Она носи", ("пакет", "билет", "кредит", "апарат", "плакат", "депозит"), False)
    @hyp_example("Они носе", ("плакат", "апарат", "кредит", "билет", "пакет", "депозит"), True)
    @hyp_example("Она има", ("кредит", "депозит", "билет", "пакет", "апарат", "плакат"), True)
    def test_serbian_objects_cannot_supply_russian_predicates(self, subject_and_verb, nouns, upper):
        text = f"{subject_and_verb} {nouns[0]} и {nouns[1]} у торби."
        self.assertEqual("", lpp.detect_book_language(text.upper() if upper else text))

    @given(st.sampled_from((
        "кредит", "депозит", "интернет", "билет", "пакет", "кабинет", "бюджет", "букет", "секрет",
        "сюжет", "комитет", "университет", "факультет", "визит", "лимит", "транзит", "магнит", "бандит", "аудит",
    )), st.sampled_from(("чува у банци", "не користи у школи", "троши на поклоне", "врати после подне")),
           st.booleans())
    @hyp_example("интернет", "не користи у школи", True)
    @hyp_example("кредит", "троши на поклоне", False)
    def test_fronted_objects_do_not_imply_russian_present_tense(self, noun, predicate, upper):
        for obj in (noun, f"{noun} и депозит"):
            text = f"Она {obj} {predicate}."
            self.assertEqual("", lpp.detect_book_language(text.upper() if upper else text))

    @given(st.sampled_from(("балет", "буклет", "браслет", "пистолет", "скелет", "омлет", "жилет", "квалитет")),
           st.sampled_from(("апарат", "квадрат", "плакат", "формат", "сертификат", "аутомат")),
           st.sampled_from(("не воле", "не цене", "не користе")), st.booleans())
    @hyp_example("квалитет", "квадрат", "не цене", True)
    @hyp_example("буклет", "формат", "не воле", False)
    @hyp_example("скелет", "плакат", "не воле", True)
    @hyp_example("браслет", "апарат", "не користе", False)
    @hyp_example("пистолет", "аутомат", "не цене", True)
    def test_serbian_loan_nouns_do_not_agree_with_a_subject(self, singular, plural, predicate, upper):
        for text in (f"Она {singular} не жели да види.", f"Они {plural} уопште {predicate}."):
            self.assertEqual("", lpp.detect_book_language(text.upper() if upper else text))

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
