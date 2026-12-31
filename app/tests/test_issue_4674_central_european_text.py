"""Windows-1250 and ISO-8859-2 plain-text books keep their own letters (#4674)."""
import hashlib
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from hypothesis import given, strategies as st

import alexandria_alignment as alignment
import source_encoding
from source_encoding import get_decoded_source_text, get_legacy_source_text
from tests import hypothesis_profile  # noqa: F401 - install the shared deterministic profile
from three_pass_generate import get_generation_source_decoding, get_prepared_generation_text, get_prepared_source

# Synthetic prose. Both encodings have every letter.
_CENTRAL_EUROPEAN = {
    "Polish": "Późnym wieczorem chłopiec wrócił do łódki. Wiał zimny wiatr, więc dziewczynka wzięła ciepły płaszcz, "
              "a potem poszła ścieżką przez las. Koń stał spokojnie, gdy późna mgła opadła na łąkę i wąską rzekę. "
              "Żołnierz pomyślał, że może jeszcze zdąży. Kobieta położyła książkę na stole i zamknęła drzwi.",
    "Czech": "Večer se chlapec vrátil k řece. Foukal studený vítr, a tak si dívka vzala teplý kabát a šla pěšinou přes "
             "les. Kůň stál klidně, když na louku padla mlha. Žádný člověk neviděl, že loďka už dávno odplula k moři. "
             "Děda dříve říkal, že dům na kopci býval mlýn. Zítra půjdeme zpátky, ať je vidět celé údolí, řekla tiše.",
    "Slovak": "Večer sa chlapec vrátil k rieke. Fúkal studený vietor, a tak si dievča vzalo teplý kabát a kráčalo "
              "chodníkom cez les. Kôň stál pokojne, keď na lúku padla hmla. Mäkká tráva šušťala a každý videl loďku. "
              "Babička tvrdila, že môže prísť ešte väčší dážď. Vľavo stál kríž, ďalej tiekol čistý potôčik. "
              "Ráno všetci pôjdeme späť domov, lebo líška už dávno ušla.",
    "Hungarian": "Este a fiú visszatért a folyóhoz. Hideg szél fújt, ezért a lány felvette a meleg kabátját, és az "
                 "erdőn át gyalogolt. A ló nyugodtan állt, amikor a köd leszállt a zöld mezőre. Később egy öreg hajó "
                 "tűnt fel a sűrű ködben, és a tücskök újra ciripeltek.",
    "Croatian": "Navečer se dječak vratio kući. Puhao je hladan vjetar, pa je djevojčica uzela topli kaput i pošla "
                "kroz šumu. Vođa je mirno čekao među borovima, a noćna magla pala je na livadu. Možda će sutra doći "
                "ljepši dan.",
    "Slovene": "Zvečer se je deček vrnil k reki. Pihal je mrzel veter, zato je deklica vzela topel plašč in odšla "
               "skozi gozd. Konj je mirno čakal, ko je megla padla na travnik. Lažje je bilo šele naslednje jutro.",
    "Romanian": "Seara băiatul s-a întors la râu. Bătea un vânt rece, aşa că fetiţa şi-a luat haina călduroasă şi a "
                "pornit prin pădure. Calul stătea liniştit când ceaţa a căzut peste câmp. A doua zi înţelese totul.",
}
_WESTERN = {
    "French": "« Où est passée Élodie ? » Le garçon regardait la façade du café près du pont. Le maître naïf rêvait "
              "d'une île où les bûches brûlaient sans fumée, et sa sœur Anaïs riait près de la forêt.",
    "Spanish": "¿Dónde está la niña? —preguntó el señor López—. ¡Quizá volvió después! El pingüino miró al otro lado "
               "del río y se quedó allí, junto al árbol, con la compañía de una cigüeña.",
    "Portuguese": "A menina não quis dormir. O avô contou histórias de dragões, leões e princesas até à manhã, e a mãe "
                  "pôs água fresca à janela. Ninguém ouviu o vento, porém todos sonharam com o verão.",
    "Italian": "La città dormì a lungo. Perché il ragazzo partì così presto? Più tardi arrivò la libertà, e però "
               "nessuno restò là. Il caffè era già freddo. Il piccolo prìncipe lesse il codicìllo.",
    "Catalan": "La Mercè va sortir després de sopar. El camí era ple de pedres, però la noia no tenia por. Què veié a "
               "la platja? Una barqueta plena d'aigua, països llunyans i peixos petitíssims.",
    "German": "Der Junge ging über die Brücke. „Schön, dass du da bist“, sagte die Müllerin. Draußen wehte ein kühler "
              "Wind, und die Bäume rauschten. Später hörten sie das Mühlrad.",
    "Danish": "Drengen gik over broen. »Hvor er båden?« spurgte pigen. Søen var mørk, og tågen lå tæt på vandet. Kæden "
              "raslede, da færgen lagde til, og månen så ned på dem én gang til.",
    "Icelandic": "Drengurinn gekk yfir brúna. Það var kalt í veðri og stúlkan fór í þykka úlpu. Hesturinn stóð kyrr við "
                 "ána þegar þokan læddist yfir túnið. Síðan sást báturinn aftur og öllum létti.",
    "Estonian": "Poiss läks üle silla. Õhtu oli külm ja tüdruk võttis sooja mantli. Hobune seisis rahulikult, kui udu "
                "langes põllule. Järgmisel päeval nägid nad jõel väikest šokolaadipruuni paati.",
    "English": "“Søren’s naïve brother ordered crème brûlée,” she said. The café cost £5 – not £3½ – and the façade¹ "
               "needed 20 m³ of paint.³ “Señor Müller disagrees…”",
}


class CentralEuropeanTextTests(unittest.TestCase):
    def assert_decoded(self, text, encoding, raw=None):
        raw = text.encode(encoding) if raw is None else raw
        decoded, label = get_decoded_source_text(raw)
        self.assertEqual(text, decoded)
        self.assertEqual(encoding, label)

    def test_each_language_keeps_its_letters(self):
        for language, text in _CENTRAL_EUROPEAN.items():
            with self.subTest(language=language, encoding="cp1250"):
                self.assert_decoded(f"„{text}” – …\r\n\r\n{text.upper()}\r\n", "cp1250")
            # The two encodings give one reading for these letters, so Windows-1250 is the answer.
            shared = text.encode("cp1250") == text.encode("iso8859_2")
            self.assertEqual(language in ("Hungarian", "Romanian"), shared)
            with self.subTest(language=language, encoding="iso8859_2"):
                self.assert_decoded(text, "cp1250" if shared else "iso8859_2")

    def test_no_detector_library_is_needed(self):
        with patch.dict(sys.modules, charset_normalizer=None, ftfy=None):
            for language, text in _CENTRAL_EUROPEAN.items():
                with self.subTest(language=language):
                    self.assert_decoded(text, "cp1250")

    def test_western_books_are_still_read_as_windows_1252(self):
        for language, text in _WESTERN.items():
            for count in (1, 8):
                with self.subTest(language=language, count=count):
                    self.assert_decoded("\r\n".join([text] * count), "cp1252")

    def test_a_western_book_with_a_few_foreign_names_is_still_windows_1252(self):
        # Each name alone reads as Central European. The rest of the book decides.
        names = "Søren, Père Noël, Brûlé, Mañana, Åse, Ægir, São Tomé, naïve, Dvorák, Tomáš, Žižka, Košice"
        for language, text in _WESTERN.items():
            with self.subTest(language=language):
                self.assert_decoded(" ".join([text] * 10 + [names]), "cp1252")
        self.assert_decoded("Plain English prose about a boat. " * 50 + names, "cp1252")

    def test_foreign_names_in_an_english_book_do_not_decide(self):
        # In Windows-1250 the names of each line spell one alphabet. Only their number shows that the book is English.
        prose = "The captain walked down to the harbour and counted the boats before the evening tide came in. "
        for alphabet, count, names in (
                ("Polish", 12, "Cæsar, Phœnix, a crêpe, the señor and Ramón. "), ("Romanian", 8, "São Paulo, Câmara and a dîner. "),
                ("Croatian", 8, "Dušan, Cæsar and Molière. "), ("Hungarian", 4, "Thélden, Lórith, Vánir, Gíldor, Andúrin and Barzûl. "),
                ("Czech", 5, "Andréi, Natásha, Kutúzov, Rostóv, Denísov, Khrýsa, Søren and Molière. "),
                ("Slovak", 5, "Andréi, Natásha, Kutúzov, Rostóv, Denísov, Khrýsa, a naïf rôle and Molière. ")):
            for repeat in (1, 30):
                with self.subTest(alphabet=alphabet, repeat=repeat):
                    self.assert_decoded((prose * count + names) * repeat, "cp1252")

    def test_a_few_letters_of_an_alphabet_are_not_enough(self):
        self.assert_decoded("Pérez, García and Cádiz met Molière. " * 4, "cp1252")

    def test_catalan_is_not_slovak(self):
        # Windows-1250 reads à, è, ò and ï as the Slovak letters ŕ, č, ň and ď.
        self.assert_decoded(
            "La Núria llegia una pàgina d'història a la veïna. Després parlaven de música, de física i de ciència prop "
            "de l'església. El raïm de Cádiz era bo, i un home amb mal d'estómac el mirava. ", "cp1252")

    def test_marks_beside_words_are_not_letters(self):
        # Windows-1250 reads these marks as the letters ł, ą, ż, ş, Ł and Ą.
        text = "The room held 20 m³ of air.³ See note¹ on the façade¹. ¿Qué? Nº 5, Dª María, £5, ¥9, œuvre, fiancé, æon. "
        self.assert_decoded(text * 40, "cp1252")
        # The marks and the letters at the edges of words spell seven Polish letters.
        self.assert_decoded("The señor read a note¹ about 20 m³ of formulæ. ¿Cuando? He sang «Você» and «êtes-vous» over an "
                            "œuvre from an æon ago. ", "cp1252")

    def test_shared_accents_alone_stay_windows_1252(self):
        # Irish uses only letters that both encodings have. One French name must not decide.
        irish = "Bhí an buachaill ag siúl cois farraige. Tháinig an oíche go mall, agus d'fhéach sé ar an mbád mór úr. "
        self.assert_decoded(irish, "cp1252")
        self.assert_decoded(irish * 20 + "Brûlé. Größe.", "cp1252")

    def test_short_text_without_enough_evidence_keeps_the_old_reading(self):
        for text in ("Café", "père", "Søren", "São", "niño", "Où ?", "½ £5 m³", "ÅÄÖ åäö", "è à ù"):
            with self.subTest(text=text):
                self.assert_decoded(text, "cp1252")

    def test_a_book_with_quoted_foreign_words_is_still_central_european(self):
        text = _CENTRAL_EUROPEAN["Polish"] * 10 + "„Schön”, powiedział Müller. Café René, façade."
        self.assert_decoded(text, "cp1250")

    def test_other_encodings_are_never_read_as_central_european(self):
        russian = "Сегодня ранним утром мы отправились в лес за грибами. Дети увидели маленького ежа."
        for encoding, text in (
                ("cp1251", russian), ("koi8_r", russian), ("cp866", russian), ("iso8859_5", russian),
                ("cp1253", "Το αγόρι γύρισε στο ποτάμι το βράδυ. Φυσούσε κρύος άνεμος και το κορίτσι πήρε το παλτό."),
                ("cp1254", "Akşam çocuk nehre döndü. Soğuk bir rüzgâr esiyordu, kız kalın paltosunu giydi ve ağaçların "
                           "arasından yürüdü. Işık sönüktü."),
                ("cp1257", "Vakare berniukas grįžo prie upės. Pūtė šaltas vėjas, todėl mergaitė apsivilko šiltą paltą ir "
                           "nuėjo per mišką. Žirgas ramiai stovėjo. Ąžuolas ošė, čiulbėjo paukščiai, švietė mėnulis."),
                ("cp852", _CENTRAL_EUROPEAN["Polish"]), ("mac_latin2", _CENTRAL_EUROPEAN["Czech"]),
                ("cp1255", "הילד חזר אל הנהר בערב. רוח קרה נשבה והילדה לקחה מעיל חם."),
                ("cp1256", "عاد الولد إلى النهر في المساء. هبت ريح باردة فأخذت الفتاة معطفا دافئا."),
                ("mac_roman", _WESTERN["French"]), ("cp850", _WESTERN["Portuguese"])):
            with self.subTest(encoding=encoding):
                self.assertNotRegex(get_decoded_source_text((text * 5).encode(encoding))[1], "1250|8859")

    def test_a_damaged_utf8_book_is_not_central_european(self):
        for language, text in {**_CENTRAL_EUROPEAN, **_WESTERN}.items():
            with self.subTest(language=language):
                raw = (text * 3).encode() + b"\xc5 end."
                self.assertNotRegex(get_decoded_source_text(raw)[1], "1250|8859")
                for encoding in ("cp1250", "iso8859_2"):
                    letters = raw.decode(encoding, "replace").lower()
                    self.assertEqual([], source_encoding._INNER_ACCENTED_LETTER.findall(letters))

    def test_a_byte_that_windows_1250_does_not_have_stays_visible(self):
        # A silent Windows-1252 reading would garble every word to keep this one byte.
        raw = _CENTRAL_EUROPEAN["Polish"].encode("cp1250") + b" \x98"
        self.assertEqual((_CENTRAL_EUROPEAN["Polish"] + " \ufffd", "cp1250/replace"), get_decoded_source_text(raw))

    @given(language=st.sampled_from(sorted(_CENTRAL_EUROPEAN)), encoding=st.sampled_from(["cp1250", "iso8859_2"]),
           separator=st.sampled_from(["\r\n", "\n\n", " "]), count=st.integers(1, 6), upper=st.booleans())
    def test_paragraphs_keep_all_text(self, language, encoding, separator, count, upper):
        text = separator.join([_CENTRAL_EUROPEAN[language]] * count)
        text = text.upper() if upper else text
        self.assertEqual(text, get_decoded_source_text(text.encode(encoding))[0])


class CentralEuropeanSourceFileTests(unittest.TestCase):
    TEXT = "\n\n".join([_CENTRAL_EUROPEAN["Polish"], "„Gdzie jest łódź?” – zapytała cicho.", "Koń zarżał."])

    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name) / "book.txt"
        self.raw = self.TEXT.replace("\n", "\r\n").encode("cp1250")
        self.path.write_bytes(self.raw)

    def test_script_generation_and_the_preparer_read_the_same_letters(self):
        notes = []
        self.assertEqual(self.TEXT, get_prepared_source(str(self.path), report=notes.append)[0])
        self.assertIn("Read book.txt as cp1250 (not valid UTF-8)", notes)
        self.assertEqual(self.TEXT, alignment.load_source(str(self.path)))
        self.assertEqual(self.raw, self.path.read_bytes())

    def test_a_book_in_progress_keeps_the_text_it_started_with(self):
        # The saved rows of an older run hold the Windows-1252 letters.
        old = get_legacy_source_text(self.raw)
        self.assertEqual("cp1252", old[1])
        prepared = get_prepared_generation_text(old[0].replace("\r\n", "\n"), True)[0]
        proof = hashlib.sha256(self.raw).hexdigest(), hashlib.sha256(prepared.encode()).hexdigest()
        self.assertEqual(old, get_generation_source_decoding(self.raw, True, proof))
        for other in (None, (proof[0], "0" * 64), ("0" * 64, proof[1])):
            self.assertEqual("cp1250", get_generation_source_decoding(self.raw, True, other)[1])

    def test_a_repaired_romanian_book_in_progress_keeps_its_text(self):
        # The older run read "Ă " as "Ã ", and ftfy then wrote "à". app/env can lack ftfy, and CI has it.
        text = "O CASĂ VECHE\n\n" + _CENTRAL_EUROPEAN["Romanian"]
        raw = text.encode("cp1250")
        fixer = SimpleNamespace(fix_and_explain=lambda text, **_: SimpleNamespace(text=text.replace("Ã ", "à")))
        with patch.dict(sys.modules, ftfy=fixer):
            old = raw.decode("cp1252").replace("Ã ", "à"), "cp1252"
            self.assertNotEqual(old, get_legacy_source_text(raw))
            prepared = get_prepared_generation_text(old[0], True)[0]
            proof = hashlib.sha256(raw).hexdigest(), hashlib.sha256(prepared.encode()).hexdigest()
            self.assertEqual(old, get_generation_source_decoding(raw, True, proof))
            for other in (None, (proof[0], "0" * 64), ("0" * 64, proof[1])):
                self.assertEqual((text, "cp1250"), get_generation_source_decoding(raw, True, other))

    def test_the_preparer_refuses_a_book_that_lost_a_character(self):
        self.path.write_bytes(self.raw + b"\x98")
        with self.assertRaisesRegex(alignment.SourceFileRefusal, "Save it as UTF-8 text"):
            alignment.load_source(str(self.path))


if __name__ == "__main__":
    unittest.main()
