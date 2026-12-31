"""A cast list keeps its file name when the app learns to read the book better, so the old names came back in silence (#4705).

The older version is real here: get_legacy_source_text reads the bytes as it did, and the cast has the names and the text
hash of that reading. All text is synthetic. Windows-1251 needs no patch. Windows-1250 is the case of the issue; the
decoder for it is a change of its own (#4674), so those tests put its result in place.
"""
from contextlib import ExitStack
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from hypothesis import example, given, strategies as st

from tests import hypothesis_profile  # noqa: F401 - install the shared deterministic profile
from cast_list import CAST_BUILDER_VERSION, get_cast_list_path
from paul_cast_names import get_cast_label_attestation
from source_encoding import get_decoded_source_text, get_legacy_source_text, get_normalized_source_newlines
import ruijerd_batch_script_jobs as script_batch_jobs
import script_selection_binding
import sylphiette_cast_context
from sylphiette_cast_context import load_cast
from tests.frontend_source import build_frontend_js_dir
from tests.refactor_patch_helpers import patch_family
from tests.script_router_family import SCRIPT_ROUTER_FAMILY
from tests.test_batch_script_cancel_js import SETUP as BATCH_PAGE
from three_pass_generate import get_prepared_generation_text

POLISH = ("Marek i Stanisław rozmawiali cicho. Potem Węgrzyn wrócił, a Łukasz odszedł. Grażyna milczała, "
          "Żaneta głośno się śmiała, a stary rybak czekał na brzegu. ") * 30
RUSSIAN = ("Марек и Станислав долго говорили у старой мельницы. Потом старый Василий вернулся домой, а Ольга ушла. "
           "Рыбак ждал их на берегу большой реки. ") * 30
ABSENT = "not attested in source text"
STATIC = build_frontend_js_dir()


def is_cast_from_older_reading(document, raw):
    return sylphiette_cast_context.is_cast_from_older_reading(document, raw)


def get_reading_hash(text, strip=True):
    prepared, _, _ = get_prepared_generation_text(get_normalized_source_newlines(text), strip)
    return hashlib.sha256(prepared.encode()).hexdigest()


def build_document(raw, *names, strip=True, reading=get_legacy_source_text, **provenance):
    """The file that a build writes when ``reading`` decodes the book."""
    rows = [name if isinstance(name, dict) else {"name": name, "aliases": []} for name in names]
    return {"cast": rows, "provenance": {
        "written": "2026-12-29T10:00:00", "builder_version": CAST_BUILDER_VERSION, "source": "book.txt",
        "source_sha256": hashlib.sha256(raw).hexdigest(), "strip_front_matter": strip,
        "prepared_source_sha256": get_reading_hash(reading(raw)[0], strip), **provenance}}


def get_refused(name, reason=ABSENT):
    return [{"name": name, "reason": reason}]


def get_misread(name, encoding="cp1250"):
    return name.encode(encoding).decode("cp1252").upper()


def patch_reading(encoding):
    """Read a book that isn't valid UTF-8 as ``encoding``, as the app does after #4674."""
    def read(raw, **_):
        try:
            return raw.decode("utf-8"), "utf-8"
        except UnicodeDecodeError:
            return raw.decode(encoding), encoding
    return patch("source_encoding.get_decoded_source_text", read)


class OlderReadingRuleTests(unittest.TestCase):
    def test_every_misread_name_shows_that_the_cast_is_old(self):
        for encoding in ("cp1250", "iso8859_2"):
            raw = POLISH.encode(encoding)
            with patch_reading(encoding):
                # An accent alone is wrong too: Ê for Ę. The capitals Ł and Ż became symbols, which no word has.
                for name in ("Stanisław", "Węgrzyn", "Łukasz", "Grażyna", "Żaneta"):
                    misread = get_misread(name, encoding)
                    with self.subTest(encoding=encoding, misread=misread):
                        self.assertNotEqual(name.upper(), misread)
                        self.assertTrue(is_cast_from_older_reading(build_document(raw, "MAREK", misread), raw))
                        self.assertTrue(is_cast_from_older_reading(
                            build_document(raw, {"name": "MAREK", "aliases": [misread]}), raw), "an alias counts too")
                        self.assertFalse(is_cast_from_older_reading(build_document(raw, "MAREK", name.upper()), raw),
                                         "the user corrected the name")

    def test_a_reading_that_changed_without_any_patch(self):
        raw = RUSSIAN.encode("cp1251")
        self.assertEqual("cp1251", get_decoded_source_text(raw)[1])
        self.assertTrue(is_cast_from_older_reading(build_document(raw, get_misread("Станислав", "cp1251")), raw))
        self.assertFalse(is_cast_from_older_reading(
            build_document(raw, "СТАНИСЛАВ", reading=get_decoded_source_text), raw))

    def test_a_name_that_the_misread_text_could_not_confirm_is_missing(self):
        """The model wrote the right name, the old text did not have it, and the build left the character out."""
        raw = POLISH.encode("cp1250")
        refused = get_refused("STANISŁAW")
        with patch_reading("cp1250"):
            for name in ("STANISŁAW", "ŁUKASZ", "GRAZYNA"):         # The build also accepts a name without its accents.
                self.assertTrue(is_cast_from_older_reading(build_document(raw, "MAREK", refused_names=get_refused(name)), raw), name)
                self.assertTrue(is_cast_from_older_reading(
                    build_document(raw, "MAREK", "WĘGRZYN", refused_names=get_refused(name)), raw), "Wêgrzyn confirmed it")
                self.assertTrue(is_cast_from_older_reading(
                    build_document(raw, "MAREK", dropped_aliases=[{"alias": name, "name": "MAREK", "reason": ABSENT}]), raw), name)
            self.assertTrue(is_cast_from_older_reading(
                build_document(raw, "MAREK", refused_names=get_refused("ŚWIĘTOPEŁK") + refused), raw), "one lost name is enough")
            for case, names, rows in (
                    ("the user added it", ("MAREK", "STANISŁAW"), refused),
                    ("the user added it without the accent", ("MAREK", "GRAZYNA"), get_refused("GRAŻYNA")),
                    ("the user added it as an alias", ({"name": "MAREK", "aliases": ["GRAZYNA"]},), get_refused("GRAŻYNA")),
                    ("the build found another one without the accent", ("MAREK", "GRAZYNA"), refused),
                    ("the user added it with a hyphen", ("MAREK", "ŻANETA-GŁOŚNO"), get_refused("ŻANETA GŁOŚNO")),
                    ("the user added another one with a title", ("MAREK", "PAN STANISŁAW"), get_refused("ŁUKASZ")),
                    ("the user added another one with a hyphen", ("MAREK-STANISŁAW",), get_refused("ŁUKASZ")),
                    ("no reading has it", ("MAREK",), get_refused("ŚWIĘTOPEŁK")),
                    ("this text has the words apart", ("MAREK",), get_refused("GRAŻYNA ŁUKASZ")),
                    ("both readings have it", ("JAN",), get_refused("MAREK")),
                    ("no name in this text either", ("MAREK",), get_refused("MILCZAŁA", "only a word with a small letter in source text")),
                    ("another reason", ("MAREK",), get_refused("STANISŁAW", "two characters claim it")),
                    ("another reason beside an invented name", ("MAREK",), get_refused("ŚWIĘTOPEŁK") + get_refused("STANISŁAW", "two characters claim it")),
                    ("damaged rows", ("MAREK",), [None, "STANISŁAW", {"name": 7, "reason": ABSENT}, {"reason": ABSENT}, {"name": "STANISŁAW", "reason": []}]),
                    ("damaged list", ("MAREK",), {"name": "STANISŁAW"}), ("a number", ("MAREK",), 7), ("no list", ("MAREK",), None)):
                with self.subTest(case):
                    self.assertFalse(is_cast_from_older_reading(build_document(raw, *names, refused_names=rows), raw))

    def test_a_missing_name_can_be_an_alias_of_a_refused_label(self):
        """The model wrote {"name": "THE OLD SOLDIER", "aliases": ["STANISŁAW"]}, and the build dropped both."""
        polish, owner = POLISH.encode("cp1250"), "THE OLD SOLDIER"
        russian = (RUSSIAN + "Близнецы ждали у моста. Потом Близнецы ушли, а старый солдат молчал. " * 20).encode("cp1251")
        for alias, owners, missing in (
                ("STANISŁAW", (owner,), True), ("STANISŁAW", (owner, owner), True), ("MAREK", (owner,), False), ("ŚWIĘTOPEŁK", (owner,), False),
                ("STANISŁAW", (owner, "THE TALL MAN"), False),         # This version leaves out an alias that two names claim,
                ("STANISŁAW", (owner, "THE OLD-SOLDIER"), True),        # but these two are one label.
                ("СТАНИСЛАВ", (owner,), True), ("БЛИЗНЕЦЫ", (owner,), False),          # It gives no row to a group, such as "the twins".
                ("СТАРЫЙ СОЛДАТ", (owner,), False)):           # Maybe the row had a name too, and the build kept only the name.
            encoding, raw = ("cp1250", polish) if alias.isascii() or alias in ("STANISŁAW", "ŚWIĘTOPEŁK") else ("cp1251", russian)
            with patch_reading(encoding), self.subTest(alias=alias, owners=owners):
                self.assertEqual(missing, is_cast_from_older_reading(build_document(
                    raw, "ANNA", refused_names=get_refused(owner), dropped_aliases=[
                        {"alias": alias, "name": name, "reason": "its character's name is not attested"} for name in owners]), raw))
        with patch_reading("cp1250"):
            self.assertTrue(is_cast_from_older_reading(build_document(
                polish, "ANNA", refused_names=get_refused("RYBAK", "only a word with a small letter in source text"),
                dropped_aliases=[{"alias": "STANISŁAW", "name": "RYBAK", "reason": "its character's name is not attested"}]), polish))
            for other in ((), ("ŚWIĘTOPEŁK",)):          # The second alias makes the check read the whole record.
                self.assertFalse(is_cast_from_older_reading(build_document(polish, "ANNA", dropped_aliases=[
                    {"alias": "STANISŁAW", "name": "ANNA", "reason": "only a description joins the two names"},
                    *({"alias": alias, "name": "ANNA", "reason": ABSENT} for alias in other)]), polish),
                    "a new build leaves it out for the same reason")
            self.assertTrue(is_cast_from_older_reading(build_document(polish, "MAREK", "WĘGRZYN", dropped_aliases=[
                {"alias": alias, "name": name, "reason": ABSENT}
                for alias, name in (("STANISŁAW", "MAREK"), ("ŁUKASZ", "MAREK"), ("ŁUKASZ", "WĘGRZYN"))]), polish),
                "a contested alias after the lost one")

    def test_a_missing_alias_is_one_that_a_new_build_would_add(self):
        """A build in parts records a group or a contested alias as absent. A new build leaves it out for its real reason."""
        polish = POLISH.encode("cp1250")
        russian = (RUSSIAN + "Близнецы ждали у моста. Потом Близнецы ушли, а Tom молчал. " * 20).encode("cp1251")
        for encoding, raw, alias, names, missing in (
                ("cp1251", russian, "БЛИЗНЕЦЫ", ("TOM",), False), ("cp1251", russian, "СТАНИСЛАВ", ("TOM",), True),
                ("cp1250", polish, "STANISŁAW", ("MAREK",), True), ("cp1250", polish, "STANISŁAW", ("MAREK", "WĘGRZYN"), False)):
            with patch_reading(encoding), self.subTest(alias=alias, names=names):
                self.assertEqual(missing, is_cast_from_older_reading(build_document(
                    raw, *names, dropped_aliases=[{"alias": alias, "name": name, "reason": ABSENT} for name in names]), raw))
        text = "Tom Hart waved. Then the café twins saw Tom Hart, and Zoë laughed. " * 30
        raw = text.encode().decode("cp1252").encode()
        with patch("source_encoding.get_decoded_source_text", return_value=(text, "utf-8")):
            for alias, missing in (("THE CAFÃ© TWINS", False), ("ZOÃ«", True)):         # The model copied the misread label.
                self.assertEqual(missing, is_cast_from_older_reading(build_document(
                    raw, "TOM HART", dropped_aliases=[{"alias": alias, "name": "TOM HART", "reason": ABSENT}]), raw), alias)
        raw = ("Tom Hart, 你好！”张三说。他看着大海，没有回答。" * 30).encode("gb18030")
        for alias, missing in (("张三", True), ("他", False)):         # No build gives a row to "he".
            self.assertEqual(missing, is_cast_from_older_reading(build_document(
                raw, "TOM HART", refused_names=get_refused("THE HERO"),
                dropped_aliases=[{"alias": alias, "name": "THE HERO", "reason": "its character's name is not attested"}]), raw), alias)

    def test_a_title_dropped_from_a_saved_character_is_old(self):
        from paul_cast_names import _get_label_kind
        from paul_cast_parts import _finalize_whole_book_cast

        text = RUSSIAN + "Tom, ваш доктор уже подошёл. Ваш доктор ждёт у окна, Tom. " * 20
        raw = text.encode("cp1251")
        current, encoding = get_decoded_source_text(raw)
        self.assertEqual("cp1251", encoding)
        old = get_legacy_source_text(raw)[0]
        reply = [{"name": "TOM", "aliases": ["ВАШ ДОКТОР"]}]
        self.assertNotEqual("name", _get_label_kind("ВАШ ДОКТОР", current))
        saved, dropped, _, _ = _finalize_whole_book_cast(reply, old)
        self.assertEqual([{"name": "TOM", "aliases": []}], saved)
        self.assertEqual([("ВАШ ДОКТОР", "TOM", ABSENT)], dropped)
        self.assertEqual(reply, _finalize_whole_book_cast(reply, current)[0])
        provenance = {"dropped_aliases": [{"alias": label, "name": owner, "reason": reason}
                                           for label, owner, reason in dropped]}
        self.assertTrue(is_cast_from_older_reading(build_document(raw, *saved, **provenance), raw))
        self.assertFalse(is_cast_from_older_reading(build_document(raw, *reply, **provenance), raw))

    def test_a_disputed_alias_does_not_promote_a_refused_character(self):
        raw = (POLISH + "Marek i Anna patrzyli, jak Włodarczyk usiadł przy oknie. " * 20).encode("cp1250")
        for reason in ("more than one character claims it", "contested in an earlier window"):
            with patch_reading("cp1250"), self.subTest(reason=reason):
                private = {"alias": "WŁODARCZYK", "name": "INVENTED",
                           "reason": "its character's name is not attested"}
                disputed = [{"alias": "WŁODARCZYK", "name": owner, "reason": reason}
                            for owner in ("MAREK", "ANNA")]
                history = {"refused_names": get_refused("INVENTED"), "prepared_source_sha256": "0" * 64}
                self.assertTrue(is_cast_from_older_reading(
                    build_document(raw, "MAREK", "ANNA", dropped_aliases=[private], **history), raw))
                self.assertFalse(is_cast_from_older_reading(
                    build_document(raw, "MAREK", "ANNA", dropped_aliases=[private, *disputed], **history), raw))

    def test_a_misread_alias_that_both_readings_dispute_is_not_missing(self):
        from paul_cast_parts import _finalize_whole_book_cast

        raw = (POLISH + "Marek i Anna dobrze znali Węgrzyna. Węgrzyn usiadł obok nich. " * 20).encode("cp1250")
        misread = get_misread("Węgrzyn")
        claims = [{"name": owner, "aliases": [misread]} for owner in ("MAREK", "ANNA")]
        saved, old_drops, _, _ = _finalize_whole_book_cast(claims, get_legacy_source_text(raw)[0])
        current, new_drops, _, _ = _finalize_whole_book_cast(claims, raw.decode("cp1250"))
        self.assertEqual(saved, current)
        self.assertEqual([(misread, owner, "more than one character claims it")
                          for owner in ("MAREK", "ANNA")], old_drops)
        self.assertEqual(old_drops, new_drops)
        with patch_reading("cp1250"):
            for reason in ("more than one character claims it", "contested in an earlier window"):
                with self.subTest(reason=reason):
                    disputes = [{"alias": alias, "name": owner, "reason": reason}
                                for alias, owner, _ in old_drops]
                    self.assertFalse(is_cast_from_older_reading(build_document(raw, *saved, dropped_aliases=disputes), raw))
            retained = build_document(raw, {"name": "MAREK", "aliases": [misread]}, "ANNA")
            self.assertTrue(is_cast_from_older_reading(retained, raw))

    def test_a_refused_word_that_is_no_name_in_this_text_either(self):
        """In Hungarian, a misread letter keeps its plain form, so no name of the cast shows which text the build had."""
        raw = ("Este Erdős Anna kinyitotta az ajtót, és Béla hallgatott. Aztán a nővér kérdezte, hol van Béla. "
               "A kertben hűvös szél fújt, és az öreg tűzoltó a kapu mellett ült. " * 30).encode("cp1250")
        small = "only a word with a small letter in source text"
        with patch_reading("cp1250"):
            for word, names, old in (("nővér", ("BÉLA",), False), ("nővér", ("BÉLA", "ERDŐS ANNA"), False),
                                     ("Erdős", ("BÉLA",), True), ("Erdős", ("BÉLA", "ERDŐS ANNA"), False)):
                with self.subTest(word=word, names=names):
                    self.assertEqual(old, is_cast_from_older_reading(build_document(
                        raw, *names, refused_names=get_refused(get_misread(word), small)), raw))

    def test_a_correction_ends_the_notice_and_another_edit_does_not(self):
        """The record of the build stays in the file after an edit. Its misread name is no problem if the list has the right one."""
        raw, edited = POLISH.encode("cp1250"), "2026-12-30T10:00:00"
        misread = get_misread("Węgrzyn")
        with patch_reading("cp1250"):
            for refused, names, old in (
                    (f"PAN {misread}", ("MAREK",), True), (f"PAN {misread}", ("MAREK", misread), True), (f"PAN {misread}", ("MAREK", "WĘGRZYN"), False),
                    (f"{get_misread('Łukasz')} {misread}", ("MAREK", "WĘGRZYN"), True),
                    ("STANISŁAW", ("MAREK", "WĘGRZYN"), True), ("STANISŁAW", ("MAREK", "WĘGRZYN", "STANISŁAW"), False)):
                with self.subTest(refused=refused, names=names):
                    self.assertEqual(old, is_cast_from_older_reading(build_document(raw, *names, edited=edited, refused_names=get_refused(refused)), raw))
            for name, copied in (("Kowalska-Węgrzyn",) * 2, ("O’Węgrzyn",) * 2, ("Kowalska-Węgrzyn", "Węgrzyn"), ("K.Węgrzyn",) * 2, ("Ę.",) * 2):
                raw = (POLISH + f"Potem Anna {name} wstała. ").encode("cp1250")
                for names, old in (("MAREK",), True), (("MAREK", f"ANNA {name.upper()}"), False):
                    with self.subTest(name=name, copied=copied, names=names):
                        self.assertEqual(old, is_cast_from_older_reading(build_document(
                            raw, *names, edited=edited, refused_names=get_refused(f"PANI {get_misread(copied)}")), raw))

    def test_a_cast_with_names_that_only_this_reading_has_lost_nothing(self):
        """A build in parts refuses names that its part doesn't have. They stay in the file after each later update."""
        raw, refused = RUSSIAN.encode("cp1251"), get_refused("ВАСИЛИЙ")
        self.assertTrue(is_cast_from_older_reading(build_document(raw, "JOHN", refused_names=refused), raw))
        self.assertFalse(is_cast_from_older_reading(build_document(
            raw, "МАРЕК", reading=get_decoded_source_text, prepared_source_sha256="0" * 64, refused_names=refused), raw))

    def test_a_name_inside_text_without_spaces_is_missing_too(self):
        raw = ("Tom Hart, 你好！”张三说。李四看着大海，没有回答。" * 30).encode("gb18030")
        self.assertEqual("gb18030", get_decoded_source_text(raw)[1])
        self.assertTrue(is_cast_from_older_reading(build_document(raw, "TOM HART", refused_names=get_refused("张三")), raw))

    def test_a_name_that_both_readings_confirm_is_not_missing(self):
        """A build in parts refuses 黛玉 in part 1, and part 2 has 林黛玉. The older version misread no name of these books."""
        for text, names, refused in (
                ("“你好！”张三说。李四看着大海。“我来了。”林黛玉说。" * 30, ("张三", "林黛玉"), "黛玉"),
                ("“Stop,” said Tom, and Zoë came. " * 30, ("TOM", "ZOË"), "ZOE"),
                ("“Stop,” said Tom, and Zoë came. " * 30, ("TOM",), "ZOE"),
                ("O’Brien waved, and Tom saw O’Brien. " * 30, ("TOM",), "O’BRIEN"),
                ("Марек ждал Марию у реки. Потом Марек увидел Марию. " * 30, ("МАРЕК",), "МАРИЯ")):
            self.assertTrue(get_cast_label_attestation(refused, text), "the whole book has the name")
            for start, start_now in (("\ufeff", ""), ("Itâ€™s late. ", "It’s late. ")):         # A start mark, and an apostrophe.
                raw = (start + text).encode()
                with self.subTest(refused=refused, names=names, start=start), \
                        patch("source_encoding.get_decoded_source_text", return_value=(start_now + text, "utf-8")):
                    self.assertEqual(start + text, get_legacy_source_text(raw)[0])
                    self.assertFalse(is_cast_from_older_reading(build_document(
                        raw, *names, prepared_source_sha256="0" * 64, refused_names=get_refused(refused)), raw))

    def test_an_apostrophe_that_preparation_repairs_is_no_proof_of_this_reading(self):
        """The old build read Oâ€™Brien as O’Brien and could confirm him. It could not confirm ZoÃ«."""
        text = "Tom saw O’Brien. Then Zoë met Tom, and O’Brien waved at Zoë. " * 30
        raw = text.encode().decode("cp1252").encode()
        with patch("source_encoding.get_decoded_source_text", return_value=(text, "utf-8")):
            for name in ("O’BRIEN", "O'BRIEN"):
                self.assertTrue(is_cast_from_older_reading(build_document(raw, "TOM", name, refused_names=get_refused("ZOË")), raw))
            self.assertFalse(is_cast_from_older_reading(build_document(raw, "TOM", "ZOË", refused_names=get_refused("O’BRIEN")), raw))

    def test_a_part_of_another_word_is_not_the_name(self):
        text = ("Marek szukał drogi, gdy Żak wrócił z zakupów, oraz Żaneta czytała. Staś szedł do miasta. Jeż spał, a Marek wołał: moje, "
                "moje. Stanisław milczał. Potem Marek Żak odszedł. ") * 30 + POLISH
        for encoding in ("cp1250", "iso8859_2"):
            raw = text.encode(encoding)
            aneta = get_refused(get_misread("Żaneta", encoding), "only a word with a small letter in source text")
            with patch_reading(encoding), self.subTest(encoding=encoding):
                for name in ("ŻAK", "ŻANETA", "MAREK ŻAK"):
                    self.assertTrue(is_cast_from_older_reading(build_document(raw, "MAREK", refused_names=get_refused(name)), raw), name)
                    self.assertFalse(is_cast_from_older_reading(build_document(
                        raw, "MAREK", name, prepared_source_sha256="0" * 64, refused_names=get_refused("STANISŁAW")), raw), name)
                self.assertTrue(is_cast_from_older_reading(build_document(raw, "MAREK", "ŁUK", refused_names=get_refused("STANISŁAW")), raw),
                                "Łukasz doesn't show that the build read a name Łuk")
                for name in ("Staś", "Jeż"):
                    self.assertTrue(is_cast_from_older_reading(build_document(raw, "MAREK", get_misread(name, encoding)), raw), name)
                self.assertTrue(is_cast_from_older_reading(build_document(raw, "MAREK", refused_names=aneta), raw))
                self.assertFalse(is_cast_from_older_reading(build_document(raw, "MAREK", "ŻANETA", refused_names=aneta), raw))

    def test_a_name_with_another_accent_is_a_correction_too(self):
        """Romanian books have Ş with a cedilla. The user types Ș with a comma, as Romanian has it today."""
        raw = ("Radu şi Ştefan au plecat. Ţuţea a rămas, iar Radu l-a strigat pe Ştefan. " * 30).encode("iso8859_2")
        with patch_reading("iso8859_2"):
            self.assertTrue(is_cast_from_older_reading(build_document(raw, "RADU", refused_names=get_refused("ŢUŢEA")), raw))
            self.assertFalse(is_cast_from_older_reading(build_document(raw, "RADU", "ȘTEFAN", refused_names=get_refused("ŢUŢEA")), raw))

    def test_a_cast_from_this_reading_of_text_without_spaces_lost_nothing(self):
        raw = ("“你好！”张三说。李四看着大海，没有回答。“我来了。”林黛玉说。村里的人都很安静。" * 30).encode("gb18030")
        self.assertEqual("gb18030", get_decoded_source_text(raw)[1])
        refused = get_refused("黛玉") + get_refused("张三")
        self.assertFalse(is_cast_from_older_reading(build_document(
            raw, "李四", "林黛玉", prepared_source_sha256="0" * 64, refused_names=refused), raw))
        self.assertTrue(is_cast_from_older_reading(build_document(raw, "TOM", refused_names=refused), raw), "the control must be flagged")

    def test_a_name_with_chinese_and_latin_letters(self):
        raw = ("“你好！”张三说。李四看着大海，没有回答。“我来了。”阿Q说。村里的人都很安静。" * 30).encode("gb18030")
        self.assertEqual("gb18030", get_decoded_source_text(raw)[1])
        self.assertTrue(is_cast_from_older_reading(build_document(raw, "TOM", refused_names=get_refused("张三")), raw), "the control must be flagged")
        self.assertFalse(is_cast_from_older_reading(build_document(raw, "TOM", "阿Q", refused_names=get_refused("张三")), raw), "the user typed 阿Q")

    def test_a_misread_name_with_a_plain_apostrophe_or_dash(self):
        raw = ("Вечером Мар’яна ждала у реки. Анна–Мария молчала, а Мар’яна снова говорила о старой мельнице. " * 30).encode("cp1251")
        self.assertEqual("cp1251", get_decoded_source_text(raw)[1])
        for name in ("Мар’яна", "Мар'яна", "Анна–Мария", "Анна-Мария"):
            self.assertTrue(is_cast_from_older_reading(build_document(raw, get_misread(name, "cp1251")), raw), name)

    def test_a_name_that_the_user_added_in_another_form_is_not_missing(self):
        """The builder confirms Мария from the word Марию, which is not the typed name."""
        raw = ("Марек ждал Марию у реки. Потом Марек увидел Марию. " * 30).encode("cp1251")
        self.assertEqual("cp1251", get_decoded_source_text(raw)[1])
        self.assertTrue(is_cast_from_older_reading(build_document(raw, "JOHN", refused_names=get_refused("МАРИЯ")), raw))
        for name in ("МАРИЯ", "МАРИ\u0301Я"):         # Russian dictionaries write this accent.
            self.assertFalse(is_cast_from_older_reading(build_document(raw, "JOHN", name, refused_names=get_refused("МАРИЯ")), raw), name)

    def test_a_misread_name_that_the_build_refused_shows_it_too(self):
        """£ukasz and ¯aneta begin with a small letter for the build, so it left out the names that the model copied."""
        small, contested = "only a word with a small letter in source text", "two characters claim it"
        # A part of the book without the last sentence left out the alias ¯ANETA. The word Aneta is in both readings.
        for encoding, text in ((encoding, text) for encoding in ("cp1250", "iso8859_2") for text in (POLISH, POLISH + "Potem Aneta wyszła.")):
            raw = text.encode(encoding)
            misread = {name: get_misread(name, encoding) for name in ("Łukasz", "Żaneta", "Stanisław")}
            with patch_reading(encoding):
                for record in ({"refused_names": get_refused(misread["Łukasz"], small)},
                               {"dropped_aliases": [{"alias": misread["Żaneta"], "name": "MAREK", "reason": ABSENT}]},
                               {"dropped_aliases": [{"alias": misread["Stanisław"], "name": "MAREK", "reason": contested}]}):
                    with self.subTest(encoding=encoding, end=text[-20:], record=record):
                        self.assertTrue(is_cast_from_older_reading(build_document(raw, "MAREK", **record), raw))
                        if text != POLISH:
                            self.assertTrue(is_cast_from_older_reading(build_document(raw, "MAREK", "ANETA", **record), raw), "another person")
                        self.assertFalse(is_cast_from_older_reading(build_document(raw, "MAREK", "STANISŁAW", **record), raw),
                                         "the user corrected the cast")
        raw = ("Марек и Станислав долго говорили у старой мельницы, а Tom Hart молчал. " * 30).encode("koi8_r")
        self.assertEqual("koi8_r", get_decoded_source_text(raw)[1])
        self.assertTrue(is_cast_from_older_reading(
            build_document(raw, "TOM HART", refused_names=get_refused(get_misread("Марек", "koi8_r"), small)), raw))

    def test_a_damaged_letter_that_preparation_replaced(self):
        """An older version kept a few unreadable letters, and preparation made quote marks and dashes of them."""
        raw = ('"Hello," said Tom Hart. Ťapák and Źrebak waved at the old man near the river, and then Tom Hart left the house '
               'for a long walk with Anna Bell, who said nothing at all about it. ' * 30).encode("cp1250")
        self.assertEqual("utf-8/replace", get_legacy_source_text(raw)[1])
        with patch_reading("cp1250"):
            for name in ("“AP—K", "“AP-K"):         # A model often writes the plain dash.
                self.assertTrue(is_cast_from_older_reading(build_document(raw, "TOM HART", name), raw), name)
            self.assertTrue(is_cast_from_older_reading(build_document(raw, "TOM HART", refused_names=get_refused("—REBAK")), raw))
            self.assertFalse(is_cast_from_older_reading(
                build_document(raw, "TOM HART", "ANNA BELL", refused_names=get_refused("“MAREK”")), raw))

    def test_concurrent_cast_checks_keep_separate_word_indexes(self):
        from concurrent.futures import ThreadPoolExecutor
        from threading import Barrier
        import time

        import paul_cast_names

        class YieldBeforeEviction(dict):
            def __iter__(self):
                for key in super().__iter__():
                    time.sleep(0.001)  # Let another check try to evict the same book.
                    yield key

        start = Barrier(2, timeout=10)
        cache = YieldBeforeEviction()

        def check(name):
            start.wait()
            for number in range(32):
                text = f"{name} spoke in chapter {number}."
                cleaned, tokens, index = paul_cast_names._get_attestation_tokens(text)
                self.assertEqual(text, cleaned)
                self.assertEqual([0], index[paul_cast_names.get_speaker_identity_key(name)])
                self.assertEqual((0, len(name)), tokens[0][1:])

        with patch.object(paul_cast_names, "_ATTESTATION_TOKEN_CACHE", cache), ThreadPoolExecutor(max_workers=2) as pool:
            list(pool.map(check, ("Anna", "Tom")))
        self.assertEqual(2, len(cache))

    def test_the_name_check_leaves_no_book_in_memory(self):
        """Several helpers of the builder keep the last text that they saw. A server must not hold on to whole books."""
        raw, texts = POLISH.encode("cp1250"), []
        def prepare(*args):
            texts.append(get_prepared_generation_text(*args))
            return texts[-1]
        with patch_reading("cp1250"), patch("three_pass_generate.get_prepared_generation_text", prepare):
            for alias in ("STANISŁAW", "ŚWIĘTOPEŁK"):
                self.assertEqual(alias == "STANISŁAW", is_cast_from_older_reading(build_document(
                    raw, "MAREK", refused_names=get_refused("RYBAK") + get_refused("凛-SAN"),
                    dropped_aliases=[{"alias": alias, "name": "RYBAK", "reason": "its character's name is not attested"}]), raw))
        self.assertEqual(4, len(texts), "both readings, twice")
        unused = ("Marek " * 9).strip(), None
        for prepared in texts:
            self.assertEqual(sys.getrefcount(unused[0]), sys.getrefcount(prepared[0]), "only this list has the text")

    def test_a_cast_from_this_text_is_never_old(self):
        """The hash decides, even if a user types a name that only the old reading has."""
        raw = POLISH.encode("cp1250")
        with patch_reading("cp1250"):
            document = build_document(raw, "MAREK", get_misread("Stanisław"), reading=lambda data: (data.decode("cp1250"), "cp1250"))
            self.assertFalse(is_cast_from_older_reading(document, raw))

    def test_the_hash_uses_the_front_matter_choice_of_the_build(self):
        raw = ("*** START OF THE PROJECT GUTENBERG EBOOK SYNTHETIC ***\n\n" + POLISH
               + "\n\n*** END OF THE PROJECT GUTENBERG EBOOK SYNTHETIC ***\n").replace("\n", "\r\n").encode("cp1250")
        current = raw.decode("cp1250")
        self.assertNotEqual(get_reading_hash(current, True), get_reading_hash(current, False), "the choice must matter here")
        with patch_reading("cp1250"):
            for strip in (True, False):
                with self.subTest(strip=strip):
                    document = build_document(raw, get_misread("Stanisław"), strip=strip,
                                              reading=lambda data: (data.decode("cp1250"), "cp1250"))
                    self.assertFalse(is_cast_from_older_reading(document, raw))

    def test_a_name_in_the_removed_front_matter_is_not_missing(self):
        raw = ("The Project Gutenberg eBook of Synthetic\n\nProduced by Marek and Bożydar, Bożydar.\n\n"
               "*** START OF THE PROJECT GUTENBERG EBOOK SYNTHETIC ***\n\n" + POLISH
               + "\n\n*** END OF THE PROJECT GUTENBERG EBOOK SYNTHETIC ***\n").encode("cp1250")
        with patch_reading("cp1250"):
            for strip in (True, False):
                self.assertEqual(not strip, is_cast_from_older_reading(
                    build_document(raw, "MAREK", strip=strip, refused_names=get_refused("BOŻYDAR")), raw))

    def test_another_hash_alone_is_no_reason(self):
        """Most updates change the prepared text of a book and leave its names as they are."""
        for text, names in ((POLISH, ("STANISŁAW", "WĘGRZYN", "THE OLD NEIGHBOUR", "ŻONA MŁYNARZA")),
                            ("“Hello,” said José O’Brien. Zoë waved. " * 30, ("JOSÉ O’BRIEN", "ZOË", "JOSE")),
                            ("「はい」と田中は言った。" * 60, ("田中", "佐藤"))):
            raw = text.encode()
            with self.subTest(text=text[:20]):
                self.assertFalse(is_cast_from_older_reading(build_document(raw, *names, prepared_source_sha256="0" * 64), raw))
        raw = POLISH.encode("cp1250")
        with patch_reading("cp1250"):
            for names in (("STANISŁAW", "WĘGRZYN", "ŻONA MŁYNARZA"), ("MAREK", "WĘGRZYN"), ("MAREK", "THE OLD NEIGHBOUR")):
                self.assertFalse(is_cast_from_older_reading(build_document(raw, *names, prepared_source_sha256="0" * 64), raw), names)

    def test_names_that_the_user_typed_do_not_count(self):
        """Nobody can tell a typed row from a built one, but no reading of the book has the typed name."""
        raw = POLISH.encode("cp1250")
        with patch_reading("cp1250"):
            self.assertFalse(is_cast_from_older_reading(
                build_document(raw, "MAREK", "THE OLD NEIGHBOUR", "ŻONA MŁYNARZA", "王", edited="2026-12-30T10:00:00"), raw))
        # The build doesn't see Tom in Tomは, so the user adds him. In the old reading, a symbol follows the name.
        for text, encoding in (("「はい」と田中は言った。佐藤は海を見ていた。Tomは笑った。", "euc_jp"),
                               ("“你好！”张三说。李四看着大海，没有回答。Tom走了。", "gb18030")):
            raw = (text * 30).encode(encoding)
            with self.subTest(encoding=encoding):
                self.assertEqual(encoding, get_decoded_source_text(raw)[1])
                for name in ("TOM", "TOM.", "TOM。", "“TOM”"):
                    self.assertFalse(is_cast_from_older_reading(
                        build_document(raw, "MAREK", name, prepared_source_sha256="0" * 64), raw))

    def test_generation_refused_the_old_reading_so_no_cast_comes_from_it(self):
        """The old text has none of these names, but only a build in parts by a newer version can have refused them."""
        for text, encoding, name in (
                ("Marek spoke to Stanisław at the gate. ", "utf-16", "STANISŁAW"),
                ("「はい」と田中は言った。少年はKを見た。佐藤さんは家に帰った。村の人々は静かに見ていた。", "cp932", "田中")):
            raw = (text * 30).encode(encoding)
            with self.subTest(encoding=encoding):
                current, previous = get_decoded_source_text(raw)[0].lstrip("\ufeff"), get_legacy_source_text(raw)[0]
                self.assertEqual(text * 30, current)
                self.assertEqual([True, False], [get_cast_label_attestation(name, reading) for reading in (current, previous)])
                self.assertFalse(is_cast_from_older_reading(build_document(
                    raw, "K", reading=get_decoded_source_text, prepared_source_sha256="0" * 64, refused_names=get_refused(name)), raw))

    def test_spelling_that_both_readings_share_does_not_count(self):
        """A soft hyphen, a separate accent mark, italics marks or small letters are no other name."""
        old = "Zoe\u0308 met Márek and Grösse. "
        for name in ("ZOË", "MÁREK", "GRÖSSE", "ZOE\u0308"):
            with self.subTest(name=name), patch("source_encoding.get_legacy_source_text", return_value=(old, "utf-8")), \
                    patch("source_encoding.get_decoded_source_text", return_value=("Zoë met _Má\u00adrek_ and Größe!", "utf-8")):
                self.assertFalse(is_cast_from_older_reading(build_document(b"x", name, reading=lambda _: (old, "utf-8")), b"x"))
        with patch("source_encoding.get_legacy_source_text", return_value=("Má\u00adrek and _A\u0302me_ ", "utf-8")), \
                patch("source_encoding.get_decoded_source_text", return_value=("Anna and _Ame_ ", "utf-8")):
            for name in ("MÁREK", "Má\u00adrek", "ÂME"):
                self.assertTrue(is_cast_from_older_reading(build_document(b"x", name, prepared_source_sha256="0" * 64), b"x"))

    def test_a_cast_without_a_usable_record_stays_as_it_is(self):
        raw = POLISH.encode("cp1250")
        good = build_document(raw, get_misread("Stanisław"))
        with patch_reading("cp1250"):
            self.assertTrue(is_cast_from_older_reading(good, raw), "the control must be flagged")
            for case, document in (
                    ("a bare list", good["cast"]), ("no provenance", {"cast": good["cast"]}),
                    ("null", {**good, "provenance": None}), ("a list", {**good, "provenance": ["x"]}),
                    ("approved in the roster", {**good, "provenance": {"character_roster": 1}}),
                    ("built before the hash", {**good, "provenance": {k: v for k, v in good["provenance"].items() if k != "prepared_source_sha256"}}),
                    ("a number", {**good, "provenance": {**good["provenance"], "prepared_source_sha256": 7}})):
                with self.subTest(case):
                    self.assertFalse(is_cast_from_older_reading(document, raw))
            with patch("three_pass_generate.get_prepared_generation_text", side_effect=ValueError("fixture")):
                self.assertFalse(is_cast_from_older_reading(good, raw), "generation gives its own reason for a refused source")

    def test_a_book_that_reads_the_same_costs_no_more_work(self):
        for start in (b"", b"\xef\xbb\xbf"):         # A start mark is no other reading.
            raw = start + "“Hello,” said José.".encode()
            with patch("three_pass_generate.get_prepared_generation_text", side_effect=AssertionError("slow")), \
                    patch("sylphiette_cast_context._get_comparable_text", side_effect=AssertionError("slow")):
                self.assertFalse(is_cast_from_older_reading(build_document(raw, "JOSÉ", prepared_source_sha256="0" * 64), raw))

    def test_a_look_at_the_raw_text_ends_most_checks(self):
        """The page asks at each look at the Script tab, and to prepare a long book takes seconds."""
        raw = POLISH.encode("cp1250")
        documents = [build_document(raw, *names, prepared_source_sha256="0" * 64, refused_names=refused) for names, refused in (
            (("MAREK", "WĘGRZYN", "THE OLD NEIGHBOUR"), []), (("STANISŁAW",), get_refused("ŁUKASZ")),
            (("MAREK",), get_refused("RYBAK", "only a word with a small letter in source text")))]
        with patch_reading("cp1250"), patch("three_pass_generate.get_prepared_generation_text", side_effect=AssertionError("slow")):
            for document in documents:
                self.assertFalse(is_cast_from_older_reading(document, raw))

    @given(st.text("abcdeąćęłńóśźżĄĆĘŁŃÓŚŻ", min_size=2, max_size=8))      # An older version refused a book with Ź.
    @example("Stanisław")
    @example("Węgrzyn")
    def test_a_name_counts_exactly_if_the_old_reading_changed_it(self, name):
        raw = f"{name} czekał. ".encode("cp1250")
        misread = get_misread(name)
        with patch_reading("cp1250"):
            old = is_cast_from_older_reading(build_document(raw, "MAREK", {"name": f"PAN {misread}", "aliases": []}), raw)
            new = is_cast_from_older_reading(build_document(raw, "MAREK", {"name": f"PAN {name.upper()}", "aliases": []}), raw)
        self.assertFalse(new)
        if misread == name.upper():
            self.assertFalse(old)
        else:
            self.assertTrue(old)


class OlderReadingDispatchTests(unittest.TestCase):
    def test_worker_sizing_does_not_repeat_the_advisory_cast_check(self):
        job = {"filename": "book.txt"}
        report = {"chunk_count": 1, "worst_predicted_tokens": 9, "p95_predicted_tokens": 9,
                  "average_predicted_tokens": 9}
        with (
            patch.object(script_batch_jobs, "get_planned_request_context", return_value={"parallel": 1, "context": 100}),
            patch.object(script_batch_jobs, "get_script_sizing_settings", return_value={"chunk_size": 0}),
            patch.object(script_batch_jobs, "_get_validated_batch_source_capture", return_value=("Tom.", 0, ("0" * 64,))),
            patch.object(script_batch_jobs, "get_batch_script_source_preflight", return_value=report),
            patch.object(script_batch_jobs, "is_batch_cast_from_older_reading", return_value=True) as advisory,
        ):
            self.assertEqual((1, 9, 100), script_batch_jobs._get_batch_script_workers([job], config={}))
            advisory.assert_not_called()


class OlderReadingNoticeTests(unittest.TestCase):
    """The Script tab and the batch question, through the real routes."""

    def open_book(self, stack, raw):
        from tests.test_single_narrator_source_preview import SingleNarratorSourcePreviewTests
        root = Path(stack.enter_context(tempfile.TemporaryDirectory()))
        client, source, _ = SingleNarratorSourcePreviewTests().fixture(root, stack)
        source.write_bytes(raw)
        stack.enter_context(patch_family(SCRIPT_ROUTER_FAMILY, "SCRIPT_PATH", str(root / "annotated_script.json")))
        cast = Path(get_cast_list_path(str(source), str(root)))
        cast.parent.mkdir()
        return client, root, cast

    def test_the_script_tab_learns_about_the_old_reading_and_the_file_stays_as_it_is(self):
        for raw, reading in ((POLISH.encode("cp1250"), "cp1250"), (RUSSIAN.encode("cp1251"), None)):
            with self.subTest(reading=reading), ExitStack() as stack:
                if reading:
                    stack.enter_context(patch_reading(reading))
                client, _, cast = self.open_book(stack, raw)
                name = "Stanisław" if reading else "Станислав"
                document = build_document(raw, "MAREK", get_misread(name, reading or "cp1251"), edited="2026-12-30T10:00:00")
                cast.write_text(json.dumps(document), encoding="utf-8")
                before = cast.read_bytes()
                reply = client.get("/api/script/ingest-status")
                self.assertEqual(200, reply.status_code, reply.text)
                self.assertEqual({"status": "available", "count": 2, "from_older_reading": True}, reply.json()["cast"])
                self.assertNotIn("raw", reply.json()["source"])
                self.assertEqual(before, cast.read_bytes())
                loaded = load_cast(cast)          # A paused run needs the same names and the same file.
                self.assertEqual(["MAREK", get_misread(name, reading or "cp1251")], loaded["names"])
                self.assertEqual(hashlib.sha256(before).hexdigest(), loaded["sha256"])
                document["cast"][1]["name"] = name.upper()
                cast.write_text(json.dumps(document), encoding="utf-8")
                self.assertEqual({"status": "available", "count": 2}, client.get("/api/script/ingest-status").json()["cast"])

    def test_the_script_tab_says_nothing_about_other_casts(self):
        raw = POLISH.encode("cp1250")
        with ExitStack() as stack:
            stack.enter_context(patch_reading("cp1250"))
            client, _, cast = self.open_book(stack, raw)
            misread = get_misread("Stanisław")
            for case, document in (
                    ("matching text", build_document(raw, "STANISŁAW", reading=lambda data: (data.decode("cp1250"), "cp1250"))),
                    ("no record", {"cast": [{"name": misread, "aliases": []}]}),
                    ("no hash", {"cast": [{"name": misread, "aliases": []}], "provenance": {"character_roster": 1}})):
                with self.subTest(case):
                    cast.write_text(json.dumps(document), encoding="utf-8")
                    self.assertEqual({"status": "available", "count": 1}, client.get("/api/script/ingest-status").json()["cast"])

    def test_the_batch_check_names_only_the_book_with_the_old_cast(self):
        old, new = POLISH.encode("cp1250"), POLISH.encode()
        with ExitStack() as stack:
            stack.enter_context(patch_reading("cp1250"))
            client, root, _ = self.open_book(stack, old)
            uploads = root / "uploads"
            uploads.mkdir()
            stack.enter_context(patch_family(SCRIPT_ROUTER_FAMILY, "UPLOADS_DIR", str(uploads)))
            stack.enter_context(patch_family(SCRIPT_ROUTER_FAMILY, "SCRIPTS_DIR", str(root / "scripts")))
            stack.enter_context(patch_family(SCRIPT_ROUTER_FAMILY, "load_app_config", return_value={"generation": {}, "prompts": {}}))
            stack.enter_context(patch("lmstudio_settings.get_planned_ideal_settings", return_value={"context_length": 100000, "parallel": 1}))
            for name, raw, label in (("old.txt", old, get_misread("Stanisław")), ("new.txt", new, "STANISŁAW")):
                (uploads / name).write_bytes(raw)
                Path(get_cast_list_path(str(uploads / name), str(root))).write_text(
                    json.dumps(build_document(raw, label)), encoding="utf-8")
            (uploads / "none.txt").write_text(POLISH + "Koniec.", encoding="utf-8")
            (uploads / "bare.txt").write_bytes(old + b"Koniec.")       # A list that somebody wrote by hand has no record.
            Path(get_cast_list_path(str(uploads / "bare.txt"), str(root))).write_text(
                json.dumps([{"name": get_misread("Stanisław"), "aliases": []}]), encoding="utf-8")
            damage = stack.enter_context(patch("review_startup.record_failure"))
            files = sorted((root / "cast_lists").iterdir())
            before = [path.read_bytes() for path in files]
            read = stack.enter_context(patch("script_selection_binding._capture_raw_source", wraps=script_selection_binding._capture_raw_source))
            for build in (False, True):
                read.reset_mock()
                reply = client.post("/api/generate_script/batch/preflight", json={
                    "tasks": [{"filename": name} for name in ("old.txt", "new.txt", "none.txt", "bare.txt")], "build_cast_lists": build})
                self.assertEqual(200, reply.status_code, reply.text)
                self.assertEqual({"old.txt": True, "new.txt": None, "none.txt": None, "bare.txt": None},
                                 {book["filename"]: book.get("cast_from_older_reading") for book in reply.json()["books"]})
                self.assertEqual(1, sum(Path(call.args[0]).name == "none.txt" for call in read.call_args_list),
                                 "a book without a cast is read once")
            size = script_batch_jobs.get_batch_script_source_preflight
            def size_and_lose(job, *args):
                report = size(job, *args)
                Path(job["input_path"]).unlink()
                return report
            with patch.object(script_batch_jobs, "get_batch_script_source_preflight", size_and_lose):
                reply = client.post("/api/generate_script/batch/preflight", json={"tasks": [{"filename": "old.txt"}]})
            self.assertEqual(200, reply.status_code, reply.text)
            self.assertNotIn("cast_from_older_reading", reply.json()["books"][0], "the book is gone")
            damage.assert_not_called()
            self.assertEqual(files, sorted((root / "cast_lists").iterdir()))
            self.assertEqual(before, [path.read_bytes() for path in files])


NODE = r'''
const assert=require('assert'),fs=require('fs'),vm=require('vm'),path=require('path'),dir=path.dirname(process.argv[1]);
const source=fs.readFileSync(process.argv[1],'utf8'),read=name=>fs.readFileSync(path.join(dir,name),'utf8');
const slice=(from,to)=>{const a=source.indexOf(from),b=source.indexOf(to,a);assert(a>=0&&b>a,from);return source.slice(a,b);};
const CAST={cast:[{name:'STANIS³AW',aliases:[]}],count:1,edited:false};
// The real cast list, check and book code of the page. Requests wait until the test replies.
function open(tab){
 const elements={},el=id=>elements[id]||(elements[id]={style:{display:'none'},dataset:{},innerHTML:'',textContent:'',value:'',setAttribute(){},getAttribute(){return null;},removeAttribute(){}});
 let node=null,statusHtml='';       // A new status line has a new notice, as in the page.
 Object.defineProperty(el('cast-list-status'),'innerHTML',{get:()=>statusHtml,set(html){statusHtml=html;const m=/<div [^>]*id="cast-list-older-version"([^>]*)>/.exec(html);
  node=m&&{hidden:/ hidden$/.test(m[1]),dataset:/ data-older-builder="true"/.test(m[1])?{olderBuilder:'true'}:{}};}});
 Object.defineProperty(el('cast-list-status'),'textContent',{set(){node=null;}});
 const waiting=[],asked=[],ask=(url,prefix='')=>new Promise(resolve=>{asked.push(prefix+url);waiting.push({url:prefix+url,resolve});});
 const c={document:{getElementById:el,querySelector:s=>s==='#cast-list-older-version'?node:el(s.slice(1)),
   querySelectorAll:()=>[{querySelector:s=>({value:s==='.cast-list-name'?'STANIS³AW':''})}]},
  API:{get:ask,post:url=>ask(url,'POST ')},escapeHtml:String,showToast(){},showActionError(){},describeApiError:e=>e.message};
 c.window=c;vm.createContext(c);for(const name of ['app-i18n.js','app-ui-followups.js','app-eris-book-state.js']){vm.runInContext(read(name),c);}
 vm.runInContext('let currentTabName='+JSON.stringify(tab)+';'+slice('let castListLoaded =','let characterAliasesLoaded'),c);
 const settle=async()=>{for(let turn=0;turn<30;turn++){await null;}};
 const reply=async(url,value)=>{const at=waiting.findIndex(w=>w.url.includes(url));assert(at>=0,'no request for '+url);waiting.splice(at,1)[0].resolve(value);await settle();};
 const facts=async(flag,answers=true)=>{const value={source:{source_name:'A.txt',total_chars:9,word_count:2,chapter_count:0,estimated_minutes:1},
  cast:{status:'available',count:1,...flag},script:{status:'not_built'}};if(answers){await reply('ingest-status',value);}else{c.renderScriptIngestFacts(value);}};
 return {c,waiting,asked,settle,reply,facts,notice:show=>{if(show===false){node.hidden=true;}return node&&!node.hidden;},state:()=>el('script-ingest-feedback').dataset.state};
}
'''
# The same page with the real approval code of the character review.
ROSTER = r'''
const FLAGGED={from_older_reading:true},roster=read('app-character-roster.js'),hash='a'.repeat(64);
const part=(from,to)=>{const a=roster.indexOf(from),b=roster.indexOf(to,a);assert(a>=0&&b>a,from);return roster.slice(a,b);};
function openWithRoster(edit=false){
 const p=open('script');Object.assign(p.c,{showConfirm:async()=>true,formatUiSafetyText:(key,text)=>text,getActionErrorMessage:text=>text,resetCharacterRosterBook(){}});
 vm.runInContext(`(()=>{let writes=0;const endpoint='/api/character_roster',s={},el=()=>({checked:true}),same=()=>1,nothing=()=>{};
const owner=same,current=same,fingerprint=same,remember=nothing,status=nothing,sync=nothing,setRows=nothing,render=nothing,request=()=>({});
window.resetCharacterRosterBook=()=>{s.meta=null;s.undo=null;};
window.loadRoster=()=>load();
window.pressRoster=kind=>{Object.assign(s,{dirty:false,preview:{review:{can_approve:true}},undo:{available:kind!=='apply',can_undo:true,revision:1},meta:{undo_revision:1}});return mutate(kind);};
`+part('function reloadSavedCast()','function addCharacter()')+part('async function mutate(kind) {','function safe(action)')+'})()',p.c);
 // The server refuses these two while a check or another request holds the book, so nothing new may run beside them.
 const read_back=async()=>{const others=p.waiting.length-1;
  await p.reply('/api/character_roster',{context_revision:hash,source_sha256:hash,undo_revision:null,cast:[],roster:null});
  assert.strictEqual(p.waiting.length-1,others,'the review loads alone');
  await p.reply('/api/character_roster/undo',{available:false,can_undo:false,revision:null});};
 p.load=async()=>{const done=p.c.loadRoster();await read_back();await done;};
 p.press=async(kind,answer)=>{const saved=!(answer instanceof Promise),done=p.c.pressRoster(kind);await p.settle();
  const others=p.waiting.length-1;await p.reply('POST /api/character_roster/'+kind,answer);
  if(saved){assert.strictEqual(p.waiting.length-1,others,'the review loads first');await read_back();}await done;};
 p.c.currentBookFilename='A.txt';p.c.loadCastList(edit);return p;
}
'''
CHECK_END = "let finished=false;process.on('beforeExit',()=>assert(finished,'all assertions must finish'));"


class OlderReadingPageTests(unittest.TestCase):
    def run_js(self, script, setup=NODE):
        result = subprocess.run(["node", "-e", setup + CHECK_END + "(async()=>{" + script + "finished=true;})().catch(e=>{console.error(e);process.exitCode=1;});",
                                 str(STATIC / "app-core.js")], capture_output=True, text=True, encoding="utf-8", timeout=30)
        self.assertEqual(0, result.returncode, result.stdout + result.stderr)

    def test_the_notice_follows_the_saved_cast(self):
        self.run_js(r'''
const p=open('script'),FLAGGED={from_older_reading:true};
p.c.currentBookFilename='A.txt';p.c.loadCastList(true);
await p.reply('/api/cast_list',CAST);assert.strictEqual(p.notice(),false,'hidden until the check replies');
await p.facts(FLAGGED);assert.strictEqual(p.notice(),true,'an old reading shows the notice');
p.notice(false);p.c.renderFollowupLocaleChrome();assert.strictEqual(p.notice(),true,'a new language draws it again');
const save=async()=>{const saving=p.c.saveCastList();await p.reply('POST',{status:'saved',count:1});await saving;};
await save();await p.facts(FLAGGED);assert.strictEqual(p.notice(),true,'the name is still wrong');
await save();await p.facts({});assert.strictEqual(p.notice(),false,'the user corrected it');
p.c.loadCastList(false);await p.reply('/api/cast_list',CAST);await p.facts(FLAGGED);assert.strictEqual(p.notice(),true);
p.c.refreshScriptIngestFacts();await p.facts({});assert.strictEqual(p.notice(),false,'the cast changed in another place');
p.c.loadCastList(false);await p.reply('/api/cast_list',{cast:null});await p.facts(FLAGGED);assert.strictEqual(p.notice(),null);assert.strictEqual(p.state(),'snapshot','no cast line, no error');
// The other reason for the notice (#3778) stays, whatever this check says.
p.c.loadCastList(false);await p.reply('/api/cast_list',{...CAST,built_by_older_version:true});
await p.facts({});assert.strictEqual(p.notice(),true);await p.facts(FLAGGED,false);assert.strictEqual(p.notice(),true);
''')

    def test_a_check_from_before_a_save_says_nothing_about_the_saved_cast(self):
        self.run_js(r'''
const p=open('script');p.c.currentBookFilename='A.txt';p.c.loadCastList(true);
await p.reply('/api/cast_list',CAST);assert.strictEqual(p.waiting.length,1,'the first check still runs');
const saving=p.c.saveCastList();await p.reply('POST',{status:'saved',count:1});await saving;
assert.strictEqual(p.waiting.length,2,'the save starts a check of its own');
await p.facts({from_older_reading:true});assert.strictEqual(p.notice(),false,'the first check read the old names');
await p.facts({});assert.strictEqual(p.notice(),false);assert.strictEqual(p.waiting.length,0);
''')

    def test_the_notice_follows_an_approval_in_the_character_review(self):
        self.run_js(ROSTER + r'''
const p=openWithRoster();await p.reply('/api/cast_list',CAST);await p.facts(FLAGGED);assert.strictEqual(p.notice(),true);
for(const [kind,answer] of [['apply',{}],['undo',FLAGGED]]){
 const before=kind==='apply';p.c.refreshScriptIngestFacts();           // This check still reads the list from before.
 await p.press(kind,{});await p.reply('/api/cast_list',CAST);assert.strictEqual(p.waiting.length,2,kind);
 await p.facts(before?FLAGGED:{});assert.strictEqual(p.notice(),false,kind+': the first check read the other list');
 await p.facts(answer);assert.strictEqual(p.notice(),!before,kind);
}
await p.press('discard_undo',{});assert.strictEqual(p.waiting.length,0,'the cast is the same, so there is nothing to ask');
await p.press('apply',Promise.reject(Error('lost')));assert.strictEqual(p.waiting.length,0,'the page does not know what the server has');
await p.load();await p.reply('/api/cast_list',CAST);await p.facts({});assert.strictEqual(p.notice(),false,'the server had saved it');
p.c.refreshScriptIngestFacts();await p.press('apply',{});await p.reply('/api/cast_list',Promise.reject(Error('offline')));
await p.facts(FLAGGED);await p.facts({});assert.strictEqual(p.state(),'snapshot','the check ends without the cast list too');
assert.strictEqual(p.c.document.getElementById('cast-list-panel').style.display,'none','nobody asked for the editor');
''')

    def test_an_open_cast_editor_follows_an_approval_but_keeps_unsaved_edits(self):
        self.run_js(ROSTER + r'''
const panel=p=>p.c.document.getElementById('cast-list-panel').innerHTML;
for(const edited of [false,true]){
 const p=openWithRoster(true),messages=[];p.c.showToast=message=>messages.push(message);await p.reply('/api/cast_list',CAST);await p.facts(FLAGGED);assert(panel(p).includes('STANIS³AW'));
 if(edited){p.c.document.querySelectorAll=()=>[{querySelector:s=>({value:s==='.cast-list-name'?'ANNA':''})}];}
 await p.press('apply',{});
 await p.reply('/api/cast_list',{...CAST,count:2,cast:[{name:'STANISŁAW',aliases:[]},{name:'TOM',aliases:[]}]});
 if(edited){
   assert(panel(p).includes('STANIS³AW'),'the draft editor was not replaced');
   assert(!messages.some(message=>message.includes('Save them')),'approval must not advise overwriting the new cast');
 }else{assert(panel(p).includes('STANISŁAW')&&!panel(p).includes('STANIS³AW'),'a save must not bring the old name back');}
 await p.facts({});assert.strictEqual(p.waiting.length,0);assert.strictEqual(p.notice(),false,'edited: '+edited);
 const saving=p.c.saveCastList();await p.reply('POST /api/cast_list',{status:'saved',count:1});await saving;
}
''')

    def test_incomplete_approval_readback_leaves_an_open_cast_savable(self):
        self.run_js(ROSTER + r"""
const p=openWithRoster(true);await p.reply('/api/cast_list',CAST);await p.facts(FLAGGED);
await p.press('apply',Promise.reject(Error('offline')));
const reloading=p.c.loadRoster();
await p.reply('/api/character_roster',Promise.reject(Error('offline')));
await p.reply('/api/character_roster/undo',Promise.reject(Error('offline')));
await reloading;assert.strictEqual(p.waiting.length,0,'an incomplete readback must not refresh the cast editor');
p.c.document.querySelectorAll=()=>[{querySelector:s=>({value:s==='.cast-list-name'?'ANNA':''})}];
const saving=p.c.saveCastList();await p.reply('POST /api/cast_list',{status:'saved',count:1});await saving;
""")

    def test_retry_after_failed_cast_refresh_keeps_the_open_draft_savable(self):
        self.run_js(ROSTER + r"""
let completed = false;
process.on('beforeExit', () => assert(completed, 'the reload and save must finish'));
const p = openWithRoster(true);
await p.reply('/api/cast_list', CAST);
await p.facts(FLAGGED);
p.c.document.querySelectorAll = () => [{querySelector: selector => ({
    value: selector === '.cast-list-name' ? 'ANNA' : ''
})}];
const panel = p.c.document.getElementById('cast-list-panel');
const before = panel.innerHTML;
const checking = p.c.refreshScriptIngestFacts();
assert.strictEqual(p.state(), 'checking');
await p.press('apply', {});
await p.reply('/api/cast_list', Promise.reject(Error('temporary read failure')));
await p.facts(FLAGGED);
await checking;
assert.strictEqual(p.state(), 'checking', 'the check from before approval is stale');
await p.facts({});
assert.strictEqual(p.state(), 'snapshot', 'the new check must finish even when the cast read fails');
await p.c.saveCastList();
assert(!p.waiting.some(request => request.url === 'POST /api/cast_list'));
const reload = p.c.loadCastList(true);
await p.reply('/api/cast_list', {count: 2, cast: [{name: 'STANISŁAW'}, {name: 'TOM'}]});
await p.facts({});
await reload;
assert.strictEqual(panel.innerHTML, before);
assert(p.c.hasUnsavedCastListEdits());
const save = p.c.saveCastList();
await p.reply('POST /api/cast_list', {status: 'saved', count: 1});
await p.facts({});
await save;
assert(!p.c.hasUnsavedCastListEdits());
completed = true;
""")

    def test_roster_approval_refresh_waits_for_an_inflight_cast_save(self):
        self.run_js(ROSTER + r"""
let completed = false;
process.on('beforeExit', () => assert(completed, 'the saved summary checks must finish'));
const finalCasts = [
    {count: 1, edited: true, cast: [{name: 'ANNA'}], expected: '1 people, edited'},
    {count: 2, cast: [{name: 'STANISŁAW'}, {name: 'TOM'}], expected: '2 people'},
];
for (const cast of finalCasts) {
    const p = openWithRoster(true);
    await p.reply('/api/cast_list', CAST);
    await p.facts(FLAGGED);
    p.c.document.querySelectorAll = () => [{querySelector: selector => ({
        value: selector === '.cast-list-name' ? 'ANNA' : ''
    })}];
    const saving = p.c.saveCastList();
    await p.press('apply', {});
    assert(!p.waiting.some(request => request.url === '/api/cast_list'));
    await p.facts({});
    await p.reply('POST /api/cast_list', {status: 'saved', count: 1});
    await saving;
    await p.reply('/api/cast_list', cast);
    await p.facts({});
    assert(p.c.document.getElementById('cast-list-status').innerHTML.includes(cast.expected));
    if (cast.count === 2) {
        const panel = p.c.document.getElementById('cast-list-panel').innerHTML;
        assert(panel.includes('STANISŁAW') && panel.includes('TOM') && !panel.includes('STANIS³AW'),
            'the next save must not restore the old cast from a clean editor');
    }
    assert.strictEqual(p.waiting.length, 0);
}
completed = true;
""")

    def test_a_check_from_before_the_end_of_a_rebuild_says_nothing_about_the_new_cast(self):
        self.run_js(r'''
const FLAGGED={from_older_reading:true},polling=read('app-eris-task-polling.js');let end;
const openWithPolling=tab=>{const page=open(tab);
 Object.assign(page.c,{createTaskLogRenderer(){},renderActivity(){},notifyJobDone(){},getTaskCompletionOutcome(){},_startPolling:(key,ask,how)=>{end=how.onDone;}});
 vm.runInContext(polling.slice(polling.indexOf('async function pollLogs('),polling.indexOf('// --- Script tab progress')),page.c);return page;};
const p=openWithPolling('script');
p.c.currentBookFilename='A.txt';p.c.loadCastList(false);await p.reply('/api/cast_list',CAST);await p.facts(FLAGGED);assert.strictEqual(p.notice(),true);
p.c.pollLogs('cast_list','script-logs',()=>p.c.loadCastList(true));
p.c.refreshScriptIngestFacts();end({running:false,logs:[]});          // The user looks again just before the build ends.
await p.reply('/api/cast_list',CAST);assert.strictEqual(p.waiting.length,2,'the end of the build starts one check of its own');
await p.facts(FLAGGED);assert.strictEqual(p.notice(),false,'the first check read the old list');
await p.facts({});assert.strictEqual(p.notice(),false);
p.c.pollLogs('review','review-logs');end({running:false,logs:[]});          // Another tab of the browser chose a saved book.
await p.reply('ingest-status',Promise.reject(Object.assign(Error('saved'),{status:409,ingestState:'saved'})));
assert.strictEqual(p.state(),'unavailable','the page showed facts, so this is a problem and no first look');
const away=openWithPolling('script');away.c.currentBookFilename='A.txt';away.c.loadCastList(false);await away.reply('/api/cast_list',CAST);await away.facts(FLAGGED);
vm.runInContext("currentTabName='setup'",away.c);away.c.pollLogs('cast_list','script-logs',()=>away.c.loadCastList(false));end({running:false,logs:[]});
await away.reply('/api/cast_list',CAST);away.c.renderFollowupLocaleChrome();assert.strictEqual(away.notice(),false,'a new language must not draw the fact about the old list');
const same=openWithPolling('script');same.c.currentBookFilename='A.txt';same.c.loadCastList(false);await same.reply('/api/cast_list',CAST);await same.facts(FLAGGED);
vm.runInContext("currentTabName='setup'",same.c);same.c.pollLogs('review','review-logs');end({running:false,logs:[]});await same.settle();
same.c.renderFollowupLocaleChrome();assert.strictEqual(same.notice(),true,'a review changes no cast');
for(const [tab,checks] of [['script',2],['setup',1]]){           // The other jobs load no cast list, so they start the check themselves.
 const other=openWithPolling(tab);other.c.refreshScriptIngestFacts();other.c.pollLogs('review','review-logs');end({running:false,logs:[]});await other.settle();
 assert.strictEqual(other.asked.filter(url=>url.includes('ingest-status')).length,checks,tab);
 await other.facts(FLAGGED);assert.strictEqual(other.state(),'checking',tab+': the first check is out of date');
}
''')

    def test_the_notice_is_there_after_the_page_loads(self):
        """The first look after an update. The page used to drop a cast reply that came after the book name (#4705)."""
        self.run_js(r'''
const start=read('app-workbench.js'),from=start.indexOf('const startupConfig = loadConfig();'),block=start.slice(from,start.indexOf('loadSavedScripts();',from));
assert(from>0&&block.includes('loadCastList'));
for(const config of ['replies','fails']){for(const tab of ['script','setup']){
 const p=open(tab);let done;p.c.loadVoices=async()=>{};
 p.c.loadConfig=()=>new Promise((resolve,reject)=>{done=()=>{if(config==='fails'){reject(Error('offline'));return;}p.c.applyCurrentBookFilename('A.txt');resolve();};});
 vm.runInContext('(()=>{'+block+'})()',p.c);
 if(tab==='script'){p.c.refreshScriptIngestFacts();}          // The page opens the last tab again.
 done();await p.settle();           // The settings reply first. A cast reply after it was the one that got lost.
 while(p.waiting.some(w=>w.url.includes('cast_list'))){await p.reply('/api/cast_list',CAST);}
 if(tab!=='script'){vm.runInContext("currentTabName='script'",p.c);p.c.refreshScriptIngestFacts();}
 while(p.waiting.length){await p.facts({from_older_reading:true});}
 assert.strictEqual(p.notice(),true,config+' '+tab);
 assert.strictEqual(p.asked.filter(url=>url.includes('cast_list')).length,1,'one request at the start');
}}
''')

    def test_the_batch_question_names_the_books(self):
        self.run_js(r'''
const run=async books=>{
 const c=client('none');c.ctx.API.post=async url=>{c.requests.push({url});return {books,book_count:books.length,workers:1,loaded_parallel:1,per_slot_context:10000,worst_request_tokens:1000};};
 await c.ctx._startBatchScript();assert.strictEqual(c.confirmation.length,1);assert(c.requests.at(-1).url.endsWith('/start'),'the user can still start');
 return c.confirmation[0];};
const book=(filename,extra)=>({filename,scripts:['Latin'],exceeds_output_ceiling:false,...extra}),old={cast_from_older_reading:true};
const text=await run([book('old.txt',old),book('new.txt'),book('also old.txt',old)]);
for(const name of ['old.txt','also old.txt']){assert(text.includes('\n'+name+': An older version of the app built this cast list.'),text);}
assert(!text.includes('new.txt'),text);assert(text.endsWith('\n\nStart generation?'),text);
assert.strictEqual((await run([book('new.txt')])).split('\n').length,7);
''', BATCH_PAGE)


if __name__ == "__main__":
    unittest.main()
