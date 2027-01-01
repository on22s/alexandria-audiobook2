"""Regression, property, and performance tests for Lane UL-Cast-Prov (#4787, #4788, #4780, #4687).

All fixtures and texts are synthetic.
"""
import json
import tracemalloc
import unittest
from pathlib import Path
from unittest.mock import patch

import tests.hypothesis_profile  # noqa: F401
from hypothesis import example, given
from hypothesis import strategies as st

import cast_list
import paul_cast_identity
import paul_cast_names
import paul_cast_parts
from paul_cast_parsing import _DESCRIPTION_JOIN_REASON, _SHARED_DESCRIPTION_REASON
from routers import ruijerd_script_review, voice_library
from speaker_identity import get_speaker_identity_key as get_key
from tests import test_voice_collisions as collisions
from tests.test_earlier_voice_offers import DISPUTED, OLD, YARD, OfferCase, dropped, row

STATIC = Path(__file__).resolve().parent.parent / "static"


class Issue4787ProvenanceLabelKindTests(OfferCase):
    """#4787: build-time alias_kind/name_kind in provenance.dropped_aliases override English article guesses."""

    def test_build_records_explicit_kinds_for_article_prefix_personal_names(self):
        cases = (
            ("AN NGUYEN", "NGUYEN VAN AN", "Tom spoke. Harry smiled. Mabel listened. I met An Nguyen today. An Nguyen waved."),
            ("A O'BRIEN", "ALICE O'BRIEN", "Tom spoke. Harry smiled. Mabel listened. I met A O'Brien today. A O'Brien waved."),
            ("A. J. RAFFLES", "ARTHUR RAFFLES", "Tom spoke. Harry smiled. Mabel listened. I met A. J. Raffles today. A. J. Raffles waved."),
            ("LE BLANC", "MONSIEUR LE BLANC", "Tom spoke. Harry smiled. Mabel listened. I met Le Blanc today. Le Blanc waved."),
        )
        for name, alternate, text in cases:
            with self.subTest(name=name):
                built = self.build_cast(text, [row(name, "TOM")], [row(name, "HARRY"), row("MABEL")])
                records = built["provenance"]["dropped_aliases"]
                self.assertTrue(records)
                for rec in records:
                    self.assertEqual("name", rec.get("alias_kind"), rec)
                    self.assertEqual("name", rec.get("name_kind"), rec)
                # Even when the user gives this personal name a speaking alias, it is not a reassigned description.
                self.write_book({name: OLD}, ["TOM", "HARRY", alternate])
                self.edit_cast(*(row(name, alternate) if item["name"] == name else item for item in built["cast"]))
                self.assertEqual([(name, ["TOM", "HARRY", alternate])], self.names())

    def test_build_records_description_kind_for_article_free_and_non_english_descriptions(self):
        cases = (
            ("EN article-free", "OLD MAN", "TOM", "HARRY", "MABEL",
             "Now Tom spoke. Now Harry spoke. Now Mabel spoke. Now old man waved. That old man nodded."),
            ("ES", "EL JARDINERO", "TOM", "HARRY", "MABEL",
             "Ahora Tom habló. Ahora Harry habló. Ahora Mabel habló. Ahora el jardinero saludó. Entonces el jardinero rió."),
            ("FR", "LE JARDINIER", "TOM", "HARRY", "MABEL",
             "Maintenant Tom parla. Maintenant Harry parla. Maintenant Mabel parla. Maintenant le jardinier salua. Alors le jardinier rit."),
            ("JA", "庭の男", "太郎", "次郎", "花子",
             "太郎は言った。太郎は笑った。太郎は歩いた。次郎は言った。次郎は笑った。次郎は歩いた。花子は言った。花子は笑った。花子は歩いた。庭の男が答えた。"),
            ("ZH", "老人", "张三", "李四", "王五",
             "张三说了。张三笑了。张三走了。李四说了。李四笑了。李四走了。王五说了。王五笑了。王五走了。老人点了点头。"),
        )
        for lang, desc, p1, p2, new_owner, text in cases:
            with self.subTest(lang=lang, desc=desc):
                built = self.build_cast(text, [row(desc, p1)], [row(desc, p2), row(new_owner)])
                records = built["provenance"]["dropped_aliases"]
                self.assertTrue(records)
                for rec in records:
                    self.assertEqual("name", rec.get("alias_kind"), rec)
                    self.assertEqual("description", rec.get("name_kind"), rec)
                # Reassigning the description to a brand-new speaking speaker OTTO closes prior claimants' offers.
                self.write_book({desc: OLD}, [p1, p2, "OTTO"])
                self.assertEqual([(desc, [p1, p2])], self.names())
                self.edit_cast(row(p1), row(p2), row(new_owner), row("OTTO", desc))
                self.assertEqual([(desc, ["OTTO"])], self.names())
                self.assertEqual(409, self.give(desc, p1).status_code)
                self.assertEqual(200, self.give(desc, "OTTO").status_code)

    def test_explicit_kinds_take_precedence_and_legacy_fallback_handles_missing_or_invalid_kinds(self):
        # Explicit name_kind="name" overrides the legacy "AN ..." article regex for AN NGUYEN.
        explicit_name_doc = {
            "cast": [row("TOM"), row("AN NGUYEN", "OTTO")],
            "provenance": {
                "built_cast": [row("TOM"), row("AN NGUYEN")],
                "dropped_aliases": [{
                    "alias": "TOM", "name": "AN NGUYEN", "reason": _DESCRIPTION_JOIN_REASON,
                    "alias_kind": "name", "name_kind": "name",
                }],
            },
        }
        self.assertEqual(
            [{"name": "AN NGUYEN", "speakers": ["TOM", "OTTO"]}],
            voice_library.get_earlier_voices(explicit_name_doc, {"AN NGUYEN": OLD}, ["TOM", "OTTO"]),
        )

        # Explicit name_kind="description" works for non-English labels without English articles.
        explicit_desc_doc = {
            "cast": [row("TOM"), row("OTTO", "EL JARDINERO")],
            "provenance": {
                "built_cast": [row("TOM"), row("EL JARDINERO")],
                "dropped_aliases": [{
                    "alias": "TOM", "name": "EL JARDINERO", "reason": _DESCRIPTION_JOIN_REASON,
                    "alias_kind": "name", "name_kind": "description",
                }],
            },
        }
        self.assertEqual(
            [{"name": "EL JARDINERO", "speakers": ["OTTO"]}],
            voice_library.get_earlier_voices(explicit_desc_doc, {"EL JARDINERO": OLD}, ["TOM", "OTTO"]),
        )

        # Unknown/corrupted kind values fall back cleanly without crashing (tolerant reader).
        for bad_kind in (None, "", "bogus", 123, ["description"]):
            with self.subTest(bad_kind=bad_kind):
                corrupt_doc = {
                    "cast": [row("TOM"), row("MABEL", YARD)],
                    "provenance": {
                        "built_cast": [row("TOM"), row(YARD), row("MABEL")],
                        "dropped_aliases": [{
                            "alias": YARD, "name": "TOM", "reason": _SHARED_DESCRIPTION_REASON,
                            "alias_kind": bad_kind, "name_kind": bad_kind,
                        }],
                    },
                }
                self.assertEqual(
                    [{"name": YARD, "speakers": ["MABEL"]}],
                    voice_library.get_earlier_voices(corrupt_doc, {YARD: OLD}, ["TOM", "MABEL"]),
                )

    def test_legacy_a_obrien_is_not_misclassified_as_article_description(self):
        doc = {
            "cast": [row("TOM"), row("A O'BRIEN", "OTTO")],
            "provenance": {
                "built_cast": [row("TOM"), row("A O'BRIEN")],
                "dropped_aliases": [dropped("TOM", "A O'BRIEN", _DESCRIPTION_JOIN_REASON)],
            },
        }
        self.assertEqual(
            [{"name": "A O'BRIEN", "speakers": ["TOM", "OTTO"]}],
            voice_library.get_earlier_voices(doc, {"A O'BRIEN": OLD}, ["TOM", "OTTO"]),
        )

    def test_provenance_label_kind_and_legacy_description_guards(self):
        # Closed groups, group mentions, definite-article capitalized roles, and article-prefix personal names.
        self.assertEqual("closed", paul_cast_names._get_provenance_label_kind("THE MEN", "The men spoke."))
        self.assertEqual("closed", paul_cast_names._get_provenance_label_kind("NARRATOR", "Narrator spoke."))
        self.assertEqual(
            "description",
            paul_cast_names._get_provenance_label_kind("A MAN IN THE CROWD", "Now A Man In The Crowd spoke."),
        )
        self.assertEqual(
            "description",
            paul_cast_names._get_provenance_label_kind("THE GARDENER", "Now The Gardener spoke. The Gardener nodded."),
        )
        self.assertEqual(
            "name",
            paul_cast_names._get_provenance_label_kind("LE BLANC", "Now Le Blanc spoke. Le Blanc nodded."),
        )
        # Legacy unclear-description detection: generic single words, modifier+role phrases, personal-title guard.
        self.assertTrue(paul_cast_names._is_legacy_unclear_description("STRANGER"))
        self.assertTrue(paul_cast_names._is_legacy_unclear_description("ANOTHER GARDENER"))
        self.assertFalse(paul_cast_names._is_legacy_unclear_description("MASTER BAKER"))
        self.assertFalse(paul_cast_names._is_legacy_unclear_description("FRAU BAKER"))
        self.assertFalse(paul_cast_names._is_legacy_unclear_description("TOM BAKER"))
        # Explicit name_kind overrides legacy article heuristic in built_cast unnamed check and across mixed records.
        mixed_doc = {
            "cast": [row("TOM"), row("MABEL", "AN NGUYEN", "THE GUARD")],
            "provenance": {
                "built_cast": [row("TOM"), row("AN NGUYEN", "THE GUARD"), row("MABEL")],
                "dropped_aliases": [
                    dropped("TOM", "THE GUARD", _DESCRIPTION_JOIN_REASON),
                    {"alias": "TOM", "name": "AN NGUYEN", "reason": _DESCRIPTION_JOIN_REASON,
                     "alias_kind": "name", "name_kind": "name"},
                    # Legacy record without kinds that would otherwise treat AN NGUYEN as description via regex:
                    dropped("AN NGUYEN", "HARRY", _SHARED_DESCRIPTION_REASON),
                ],
            },
        }
        # AN NGUYEN is explicitly a name (not unnamed), so THE GUARD staying with AN NGUYEN keeps TOM's offer.
        self.assertEqual(
            [{"name": "THE GUARD", "speakers": ["TOM", "MABEL"]}],
            voice_library.get_earlier_voices(mixed_doc, {"THE GUARD": OLD}, ["TOM", "MABEL"]),
        )
        # Explicit alias_kind="description" on slot 1 overrides missing English article (e.g. EL JARDINERO -> OTTO).
        slot1_explicit = {
            "cast": [row("TOM"), row("OTTO", "EL JARDINERO")],
            "provenance": {
                "built_cast": [row("TOM"), row("EL JARDINERO")],
                "dropped_aliases": [{
                    "alias": "EL JARDINERO", "name": "TOM", "reason": _SHARED_DESCRIPTION_REASON,
                    "alias_kind": "description", "name_kind": "name",
                }],
            },
        }
        self.assertEqual(
            [{"name": "EL JARDINERO", "speakers": ["OTTO"]}],
            voice_library.get_earlier_voices(slot1_explicit, {"EL JARDINERO": OLD}, ["TOM", "OTTO"]),
        )


class Issue4780SharedDescriptionSecondSlotTests(OfferCase):
    """#4780: reassigning a description in the second (name) slot of a shared-label record closes old offers."""

    def test_exact_issue_4780_reproduction_closes_offer_on_legacy_cast(self):
        doc = {
            "cast": [{"name": "MABEL", "aliases": ["OLD MAN"]}, {"name": "HARRY", "aliases": []}],
            "provenance": {
                "built_cast": [{"name": "HARRY", "aliases": []}, {"name": "OLD MAN", "aliases": []}, {"name": "MABEL", "aliases": []}],
                "dropped_aliases": [{"alias": "HARRY", "name": "OLD MAN", "reason": _SHARED_DESCRIPTION_REASON}],
            },
        }
        self.assertEqual(
            [{"name": "OLD MAN", "speakers": ["MABEL"]}],
            voice_library.get_earlier_voices(doc, {"OLD MAN": OLD}, ["MABEL", "HARRY"]),
        )

    def test_second_slot_description_closes_offers_for_new_and_legacy_casts(self):
        cases = (
            ("article-free OLD MAN (legacy)", "HARRY", "OLD MAN", {}, "MABEL", ["MABEL"]),
            ("article-free OLD MAN (explicit)", "HARRY", "OLD MAN", {"alias_kind": "name", "name_kind": "description"}, "MABEL", ["MABEL"]),
            ("article-free OLD MAN -> new speaker OTTO (explicit)", "HARRY", "OLD MAN", {"alias_kind": "name", "name_kind": "description"}, "OTTO", ["OTTO"]),
            ("desc-to-desc THE GARDENER / YARD (legacy)", "THE GARDENER", YARD, {}, "MABEL", ["MABEL"]),
            ("desc-to-desc THE GARDENER / YARD (explicit)", "THE GARDENER", YARD, {"alias_kind": "description", "name_kind": "description"}, "OTTO", ["OTTO"]),
            ("desc-to-desc THE GARDENER / OLD MAN (legacy)", "THE GARDENER", "OLD MAN", {}, "MABEL", ["MABEL"]),
            ("desc-to-desc THE GARDENER / OLD MAN (explicit)", "THE GARDENER", "OLD MAN", {"alias_kind": "description", "name_kind": "description"}, "OTTO", ["OTTO"]),
            ("non-English second slot (explicit)", "TOM", "EL JARDINERO", {"alias_kind": "name", "name_kind": "description"}, "MABEL", ["MABEL"]),
            ("CJK second slot (legacy)", "太郎", "庭の男", {}, "花子", ["花子"]),
        )
        for label, first_slot, second_slot, kinds, new_owner, expected_speakers in cases:
            with self.subTest(label=label):
                built = [row(first_slot), row(second_slot), row("MABEL")]
                if new_owner not in ("MABEL", "OTTO"):
                    built.append(row(new_owner))
                edited = [row(first_slot), row(new_owner, second_slot)]
                if new_owner != "MABEL":
                    edited.append(row("MABEL"))
                record = {"alias": first_slot, "name": second_slot, "reason": _SHARED_DESCRIPTION_REASON, **kinds}
                self.write_cast(*built, dropped_aliases=[record])
                self.edit_cast(*edited)
                self.write_book({second_slot: OLD}, [first_slot, new_owner])
                self.assertEqual([(second_slot, expected_speakers)], self.names())
                self.assertEqual(409, self.give(second_slot, first_slot).status_code)
                self.assertEqual(200, self.give(second_slot, new_owner).status_code)

    def test_real_build_with_description_to_description_shared_record_closes_on_reassign(self):
        text = (
            "Now Tom spoke. Now Harry spoke. Now Mabel spoke. "
            "Now old man waved. Now the gardener waved. That old man nodded. The gardener smiled."
        )
        self.build_cast(
            text,
            [row("OLD MAN", "THE GARDENER"), row("TOM", "THE GARDENER")],
            [row("OLD MAN", "HARRY"), row("MABEL")],
        )
        self.write_book({"OLD MAN": OLD}, ["TOM", "HARRY", "MABEL", "THE GARDENER"])
        self.edit_cast(row("TOM"), row("HARRY"), row("THE GARDENER"), row("MABEL", "OLD MAN"))
        self.assertEqual([("OLD MAN", ["MABEL"])], self.names())
        self.assertEqual(409, self.give("OLD MAN", "THE GARDENER").status_code)
        self.assertEqual(409, self.give("OLD MAN", "HARRY").status_code)
        self.assertEqual(200, self.give("OLD MAN", "MABEL").status_code)

    @given(
        first_is_desc=st.booleans(),
        second_label=st.sampled_from(("OLD MAN", "YOUNG WOMAN", YARD, "THE GARDENER", "庭の男")),
        use_explicit_kinds=st.booleans(),
        lead_new_owner=st.booleans(),
    )
    @example(first_is_desc=False, second_label="OLD MAN", use_explicit_kinds=False, lead_new_owner=True)
    @example(first_is_desc=True, second_label=YARD, use_explicit_kinds=True, lead_new_owner=False)
    def test_property_second_slot_description_always_withdraws_old_claimant_when_reassigned_to_built_owner(
        self, first_is_desc, second_label, use_explicit_kinds, lead_new_owner
    ):
        first_label = "THE BAKER" if first_is_desc else "HARRY"
        if first_label == second_label:
            first_label = "THE COOK"
        record = {"alias": first_label, "name": second_label, "reason": _SHARED_DESCRIPTION_REASON}
        if use_explicit_kinds:
            record["alias_kind"] = "description" if first_is_desc else "name"
            record["name_kind"] = "description"
        moved_row = row("MABEL", second_label) if lead_new_owner else row(second_label, "MABEL")
        doc = {
            "cast": [row(first_label), moved_row],
            "provenance": {
                "built_cast": [row(first_label), row(second_label), row("MABEL")],
                "dropped_aliases": [record],
            },
        }
        offers = voice_library.get_earlier_voices(doc, {second_label: OLD}, [first_label, "MABEL"])
        self.assertEqual([{"name": second_label, "speakers": ["MABEL"]}], offers)


class Issue4687WholeBookDisputedOwnRowTests(OfferCase):
    """#4687: whole-book builds with a disputed description that also has its own row match incremental offers."""

    def test_whole_book_disputed_description_with_own_row_matches_incremental_offers(self):
        text = "Now Tom spoke. Now Harry spoke. Now Mabel spoke. Now a man in the yard waved. Now old man nodded."
        for desc in (YARD, "OLD MAN"):
            wb_rows = [row("TOM", desc), row("HARRY", desc), row(desc), row("MABEL")]
            with self.subTest(desc=desc):
                wb = self.build_cast(text, wb_rows)
                self.assertIn(desc, {item["name"] for item in wb["cast"]})
                wb_reasons = {item["reason"] for item in wb["provenance"]["dropped_aliases"]}
                self.assertNotIn("it is another character's name", wb_reasons)
                self.write_book({desc: OLD}, ["TOM", "HARRY", "MABEL"])
                self.assertEqual([(desc, ["TOM", "HARRY"])], self.names())
                # Reassigning the description to MABEL withdraws TOM and HARRY offers cleanly.
                self.edit_cast(row("TOM"), row("HARRY"), row("MABEL", desc))
                self.assertEqual([(desc, ["MABEL"])], self.names())
                self.assertEqual(409, self.give(desc, "TOM").status_code)
                self.assertEqual(200, self.give(desc, "MABEL").status_code)

    def test_whole_book_personal_name_with_own_row_stays_non_offer(self):
        text = "Now Tom spoke. Now Harry spoke. Now Alice spoke. Now Mabel spoke."
        wb = self.build_cast(text, [row("TOM", "ALICE"), row("HARRY", "ALICE"), row("ALICE"), row("MABEL")])
        self.assertEqual(
            {"it is another character's name"},
            {item["reason"] for item in wb["provenance"]["dropped_aliases"]},
        )
        self.write_book({"ALICE": OLD}, ["TOM", "HARRY", "MABEL"])
        self.assertEqual([], self.names())
        self.assertEqual(409, self.give("ALICE", "TOM").status_code)

    def test_whole_book_single_claimant_description_with_own_row_matches_incremental(self):
        text = "Now Tom spoke. Now Mabel spoke. Now a man in the yard waved."
        self.build_cast(text, [row("TOM", YARD), row(YARD), row("MABEL")])
        self.write_book({YARD: OLD}, ["TOM", "MABEL"])
        self.assertEqual([(YARD, ["TOM"])], self.names())
        self.assertEqual(200, self.give(YARD, "TOM").status_code)

    def test_whole_book_unattested_alias_with_own_row_never_offers(self):
        text = "Now Tom spoke. Now Harry spoke. Now Mabel spoke."
        self.build_cast(text, [row("TOM", YARD), row("HARRY", YARD), row(YARD), row("MABEL")])
        self.write_book({YARD: OLD}, ["TOM", "HARRY", "MABEL"])
        self.assertEqual([], self.names())
        self.assertEqual(409, self.give(YARD, "TOM").status_code)

    def test_pre_4685_whole_book_cast_triggers_older_builder_notice_and_rebuild_restores_offers(self):
        text = "Now Tom spoke. Now Harry spoke. Now Mabel spoke. Now a man in the yard waved."
        self.source.write_text(text, encoding="utf-8")
        # Pre-#4685 whole-book casts had builder_version <= 4 and no contested_aliases.
        self.write_cast(
            row("TOM"), row("HARRY"), row("MABEL"),
            dropped_aliases=[dropped(YARD, "TOM", DISPUTED), dropped(YARD, "HARRY", DISPUTED)],
            builder_version=4, incremental=False,
        )
        self.replace(ruijerd_script_review, DATA_DIR=str(self.root))
        with collisions.api_client(ruijerd_script_review.router) as client:
            resp = client.get("/api/cast_list")
        self.assertEqual(200, resp.status_code)
        self.assertTrue(resp.json().get("built_by_older_version"))
        # UI catalog explicitly mentions older whole-book casts / earlier-voice offers in all 4 locales.
        for locale, token in (
            ("en", "whole-book"),
            ("es-419", "libro completo"),
            ("ja", "本全体"),
            ("zh-CN", "整本"),
        ):
            with self.subTest(locale=locale):
                catalog = json.loads((STATIC / "i18n" / f"ui.{locale}.json").read_text(encoding="utf-8"))
                self.assertIn(token, catalog["script.cast_list.older-version"])


class Issue4788PerformanceAndParityTests(unittest.TestCase):
    """#4788: skip redundant previews, O(1) reply_lead_keys, and linear-time worklist in paul_cast_identity."""

    def test_skip_redundant_preview_when_joined_equals_rows_and_when_prior_empty(self):
        text = "Now Tom spoke. Now Harry spoke. Now the guards spoke."
        rows = [{"name": "THE GUARDS", "aliases": ["TOM", "HARRY"]}]
        calls = 0
        real_preview = paul_cast_parts._preview_cast_window

        def counting_preview(*args, **kwargs):
            nonlocal calls
            calls += 1
            return real_preview(*args, **kwargs)

        with patch.object(paul_cast_parts, "_preview_cast_window", side_effect=counting_preview):
            out_rows, preview = paul_cast_parts._get_rows_and_preview(rows, text, set(), {}, frozenset())
        self.assertEqual(rows, out_rows)
        self.assertIsNotNone(preview[3])
        self.assertEqual(1, calls)

        # With non-empty prior where neither joined nor proposed changes rows, joined==rows skips the joined preview.
        prior_person = (get_key("CLARA HART"), frozenset({get_key("THE GUARD")}), frozenset({"CLARA HART", "THE GUARD"}))
        prior = {get_key("CLARA HART"): prior_person, get_key("THE GUARD"): prior_person}
        calls = 0
        with patch.object(paul_cast_parts, "_preview_cast_window", side_effect=counting_preview):
            out_rows, preview = paul_cast_parts._get_rows_and_preview(
                rows, text + " Now Clara Hart spoke. Now the guard waved.", set(prior), prior, frozenset()
            )
        self.assertEqual(rows, out_rows)
        self.assertIsNotNone(preview[3])
        # Only initial preview + lenient retry (no redundant joined preview when joined == rows).
        self.assertLessEqual(calls, 2)

    def test_get_rows_without_group_names_accepts_reply_lead_keys_and_matches_full_scan(self):
        replies = [[{"name": f"SPEAKER {i}", "aliases": []} for i in range(40)] for _ in range(15)]
        replies.append([{"name": "THECROWD", "aliases": []}, {"name": "THE CROWD", "aliases": ["TOM"]}])
        claims = set().union(*map(paul_cast_identity._get_group_claims, replies))
        groups = paul_cast_identity._get_group_owners(claims)
        reply_lead_keys = {get_key(r["name"]) for reply in replies for r in reply}
        target_rows = [
            {"name": "THECROWD", "aliases": ["THE TALL MAN"]},
            {"name": "MABEL", "aliases": ["THECROWD"]},
        ]
        # Passing reply_lead_keys must match omitting it without rescanning replies.
        expected = paul_cast_identity._get_rows_without_group_names(target_rows, replies, groups)
        actual = paul_cast_identity._get_rows_without_group_names(
            target_rows, [], groups, reply_lead_keys=reply_lead_keys
        )
        self.assertEqual(expected, actual)
        self.assertEqual(
            [{"name": "THECROWD", "aliases": ["THE TALL MAN"]}, {"name": "MABEL", "aliases": []}],
            actual[0],
        )

    def test_large_reply_worklist_stays_fast_and_low_memory(self):
        n = 300  # 600 rows total
        text = " ".join(
            f"Now Person{i} Alpha{i} spoke. The guard{i} waved. Person{i} smiled."
            for i in range(n)
        )
        prior = {}
        for i in range(n):
            full = f"PERSON{i} ALPHA{i}"
            desc = f"THE GUARD{i}"
            fk, dk = get_key(full), get_key(desc)
            person = (fk, frozenset({dk}), frozenset({full, desc}))
            prior[fk] = person
            prior[dk] = person
        rows = [{"name": f"PERSON{i}", "aliases": [f"PERSON{i} ALPHA{i}"]} for i in range(n)]
        rows += [{"name": f"PERSON{i} ALPHA{i}", "aliases": [f"THE GUARD{i}"]} for i in range(n)]

        # Warm text attestation token cache once so timing measures the worklist itself.
        paul_cast_names._get_label_kind("PERSON0 ALPHA0", text)

        counts = {"part": 0, "kind": 0, "name_of": 0}
        real_part = paul_cast_identity._is_part_of
        real_kind = paul_cast_identity._get_label_kind
        real_name_of = paul_cast_identity._is_name_of

        def count_part(*args, **kwargs):
            counts["part"] += 1
            return real_part(*args, **kwargs)

        def count_kind(*args, **kwargs):
            counts["kind"] += 1
            return real_kind(*args, **kwargs)

        def count_name_of(*args, **kwargs):
            counts["name_of"] += 1
            return real_name_of(*args, **kwargs)

        for is_refused in (False, True):
            with self.subTest(is_refused=is_refused):
                counts["part"] = counts["kind"] = counts["name_of"] = 0
                tracemalloc.start()
                with (
                    patch.object(paul_cast_identity, "_is_part_of", side_effect=count_part),
                    patch.object(paul_cast_identity, "_get_label_kind", side_effect=count_kind),
                    patch.object(paul_cast_identity, "_is_name_of", side_effect=count_name_of),
                ):
                    out = paul_cast_identity._get_rows_with_known_names(rows, prior, text, is_refused=is_refused)
                _, peak = tracemalloc.get_traced_memory()
                tracemalloc.stop()
                self.assertEqual(n, len(out))
                # Worklist + piece indices must stay linear in n (quadratic restarts exceed 100k+ calls on 600 rows).
                self.assertLessEqual(counts["part"], 6 * n, counts)
                self.assertLessEqual(counts["kind"], 4 * n, counts)
                self.assertLessEqual(counts["name_of"], 3 * n, counts)
                self.assertLess(peak, 32 * 1024 * 1024)

    def test_multi_hop_chain_and_cast_builder_version_and_tci_invariants(self):
        # Verify multi-hop rename chain where an earlier-ranked lead (CLARA) must be re-queued via next_heap
        # after a later-ranked lead (MISS CLARA) resolves, AND carries a non-hers description row (THE TALL MAN).
        text = (
            "Now Clara Hart spoke. Now Miss Clara spoke. Now Clara spoke. "
            "Now the guard waved. Now the tall man nodded. Now the cook smiled. Now Edward spoke."
        )
        fk, dk = get_key("CLARA HART"), get_key("THE GUARD")
        person = (fk, frozenset({dk}), frozenset({"CLARA HART", "THE GUARD"}))
        prior = {fk: person, dk: person}
        rows = [
            {"name": "CLARA", "aliases": ["MISS CLARA", "THE TALL MAN"]},
            {"name": "MISS CLARA", "aliases": ["CLARA HART"]},
            {"name": "CLARA HART", "aliases": ["THE GUARD"]},
        ]
        out = paul_cast_identity._get_rows_with_known_names(rows, prior, text, is_refused=False)
        self.assertEqual(1, len(out))
        self.assertEqual("CLARA HART", out[0]["name"])
        self.assertEqual({"THE GUARD", "THE TALL MAN", "CLARA", "MISS CLARA"}, set(out[0]["aliases"]))

        # Verify claimed non-name guard: a new character claiming THE GUARD keeps Clara's guard row separate.
        rows_claimed = [
            {"name": "CLARA", "aliases": ["CLARA HART"]},
            {"name": "THE GUARD", "aliases": ["CLARA HART"]},
            {"name": "EDWARD", "aliases": ["THE GUARD"]},
        ]
        out_claimed = paul_cast_identity._get_rows_with_known_names(rows_claimed, prior, text, is_refused=False)
        self.assertEqual(3, len(out_claimed))

        # Verify _is_shared_short_name when alias is a multi-word full form that still has a longer form in ours.
        hart_text = "Now Anne Hart spoke. Now Mary Anne Hart spoke. Now Clara Anne Hart spoke."
        hart_labels = {
            get_key("ANNE HART"): "ANNE HART",
            get_key("MARY ANNE HART"): "MARY ANNE HART",
            get_key("CLARA ANNE HART"): "CLARA ANNE HART",
        }
        self.assertTrue(
            paul_cast_identity._is_shared_short_name(
                get_key("ANNE HART"),
                {get_key("ANNE HART"), get_key("MARY ANNE HART")},
                (),
                hart_labels,
                hart_text,
            )
        )

        # Verify single-row longer-new-full-name restatement stays deferred to _get_reply_rows (is_sole_pair_row).
        wentworth_text = "Now Captain Wentworth spoke. Now Captain Frederick Wentworth spoke."
        wk = get_key("CAPTAIN WENTWORTH")
        w_prior = {wk: (wk, frozenset(), frozenset({"CAPTAIN WENTWORTH"}))}
        w_rows = [{"name": "CAPTAIN FREDERICK WENTWORTH", "aliases": ["CAPTAIN WENTWORTH"]}]
        self.assertEqual(
            w_rows,
            paul_cast_identity._get_rows_with_known_names(w_rows, w_prior, wentworth_text, is_refused=False),
        )

        # Hard invariant: CAST_BUILDER_VERSION stays 6.
        self.assertEqual(6, cast_list.CAST_BUILDER_VERSION)

    def test_restated_labels_tie_breaking_follows_reply_row_order(self):
        text = "Now Clara spoke. Now Hart spoke. Now the guard waved. Now the tall man nodded."
        fk, hk, gk, tk = map(get_key, ("CLARA", "HART", "THE GUARD", "THE TALL MAN"))
        person = (fk, frozenset({hk, gk, tk}), frozenset({"CLARA", "HART", "THE GUARD", "THE TALL MAN"}))
        prior = {key: person for key in (fk, hk, gk, tk)}
        rows_hart_first = [
            {"name": "THE GUARD", "aliases": ["CLARA", "HART"]},
            {"name": "HART", "aliases": ["THE GUARD"]},
            {"name": "CLARA", "aliases": ["THE GUARD"]},
        ]
        rows_clara_first = [
            {"name": "THE GUARD", "aliases": ["CLARA", "HART"]},
            {"name": "CLARA", "aliases": ["THE GUARD"]},
            {"name": "HART", "aliases": ["THE GUARD"]},
        ]
        self.assertEqual(
            "HART",
            paul_cast_identity._get_restated_labels(rows_hart_first, prior, text, frozenset(), frozenset())[gk][0],
        )
        self.assertEqual(
            "CLARA",
            paul_cast_identity._get_restated_labels(rows_clara_first, prior, text, frozenset(), frozenset())[gk][0],
        )

    def test_titled_unowned_leads_stay_linear_and_pass_order_matches_base(self):
        # 200 titled leads sharing "MR." must not collapse into an O(N^2) bucket in get_unowned_lead_index.
        with self.subTest(check="titled_unowned_leads_linear_ops"):
            n = 200
            mr_text = " ".join(
                f"Now Mr. John Smith{i} spoke. Now Mr. Smith{i} smiled. Now John Smith{i} waved."
                for i in range(n)
            )
            mr_prior = {
                get_key(f"MR. JOHN SMITH{i}"): (
                    get_key(f"MR. JOHN SMITH{i}"),
                    frozenset(),
                    frozenset({f"MR. JOHN SMITH{i}"}),
                )
                for i in range(n)
            }
            mr_rows = [{"name": f"MR. SMITH{i}", "aliases": [f"MR. JOHN SMITH{i}"]} for i in range(n)]
            paul_cast_names._get_label_kind("MR. JOHN SMITH0", mr_text)
            part_of_calls = 0
            real_is_part_of = paul_cast_identity._is_part_of

            def counting_is_part_of(label, other):
                nonlocal part_of_calls
                part_of_calls += 1
                return real_is_part_of(label, other)

            with patch.object(paul_cast_identity, "_is_part_of", side_effect=counting_is_part_of):
                mr_out = paul_cast_identity._get_rows_with_known_names(mr_rows, mr_prior, mr_text, is_refused=False)
            self.assertEqual(n, len(mr_out))
            # Quadratic bucket collapse makes ~40,000 _is_part_of calls at N=200; rarest-piece indexing stays O(N).
            self.assertLess(part_of_calls, 2000, f"titled leads _is_part_of calls={part_of_calls}")

        # Pass-by-pass heap ordering: earlier-ranked MISS CLARA must retry in next_heap after Pass 1 finishes.
        with self.subTest(check="pass_by_pass_heap_order"):
            text = (
                "Now Clara Hart spoke. Now Miss Clara spoke. Now Clara spoke. Now Hart spoke. "
                "Now Miss Hart spoke. Now the guard waved. Now the cook smiled. "
                "Now Toby Reed spoke. Now Mr. Reed smiled."
            )
            fk1, gk1 = get_key("CLARA HART"), get_key("THE GUARD")
            p1 = (fk1, frozenset({gk1}), frozenset({"CLARA HART", "THE GUARD"}))
            fk2, ck2 = get_key("TOBY REED"), get_key("THE COOK")
            p2 = (fk2, frozenset({ck2}), frozenset({"TOBY REED", "THE COOK"}))
            prior = {fk1: p1, gk1: p1, fk2: p2, ck2: p2}
            pass_rows = [
                {"name": "MISS CLARA", "aliases": ["MISS HART", "CLARA"]},
                {"name": "CLARA HART", "aliases": ["MISS HART", "HART"]},
                {"name": "CLARA", "aliases": ["THE COOK"]},
                {"name": "TOBY REED", "aliases": ["MR. REED"]},
                {"name": "CLARA", "aliases": ["THE COOK", "THE GUARD"]},
                {"name": "MISS HART", "aliases": ["CLARA HART"]},
            ]
            pass_out = paul_cast_identity._get_rows_with_known_names(pass_rows, prior, text, is_refused=False)
            self.assertEqual("CLARA HART", pass_out[0]["name"])
            self.assertEqual(["CLARA", "MISS CLARA", "MISS HART", "HART"], pass_out[0]["aliases"])

        # _get_people_drops must evaluate _get_label_kind lazily once per unique label.
        with self.subTest(check="people_drops_lazy_kind_cache"):
            drops_text = "Now Tom spoke. Now Harry spoke. Now the guard waved."
            people = [{"name": "TOM", "aliases": []}, {"name": "HARRY", "aliases": []}, {"name": "THE GUARD", "aliases": []}]
            led_rows = [(0, [get_key("THE GUARD"), get_key("TOM"), get_key("HARRY")])] * 6
            labels = {get_key(x): x for x in ("TOM", "HARRY", "THE GUARD")}
            calls = 0
            real_kind = paul_cast_identity._get_label_kind

            def counting_kind(label, txt):
                nonlocal calls
                calls += 1
                return real_kind(label, txt)

            with patch.object(paul_cast_identity, "_get_label_kind", side_effect=counting_kind):
                paul_cast_identity._get_people_drops(people, [], led_rows, labels, drops_text)
            self.assertEqual(3, calls)

    def test_provenance_kind_rejects_capitalized_honorifics_and_german_nouns_and_whole_book_keeps_article_names(self):
        # Capitalized English epithets/honorifics and German nouns must classify as descriptions, not names.
        noun_cap_text = (
            " ".join(f"der Baum{chr(97 + i // 26)}{chr(97 + i % 26)} und das Haus{chr(97 + i // 26)}{chr(97 + i % 26)}" for i in range(160))
            + " ich traf Le Blanc heute. Le Blanc winkte."
        )
        for label, text in (
            ("YOUR MAJESTY", "Tom spoke. I bowed to Your Majesty. Your Majesty nodded."),
            ("MY LORD", "Tom spoke. I told My Lord yesterday. My Lord nodded."),
            ("THE VOICE", "Tom spoke. I heard The Voice today. The Voice echoed."),
            ("THE FIGURE", "Tom spoke. I saw The Figure today. The Figure moved."),
            ("A STRANGER", "Tom spoke. A Stranger entered. A Stranger smiled."),
            ("A B GUARD", "Tom spoke. I met A B Guard today. A B Guard smiled."),
            ("A MAN IN THE YARD", "Tom spoke. A Man In The Yard waved. A Man In The Yard smiled."),
            ("AN OFFICER", "Tom spoke. I met An Officer today. An Officer waved."),
            ("AN UNSEEN TALL ROVER", "Tom spoke. I met An Unseen Tall Rover today. An Unseen Tall Rover waved."),
            ("LE CAPTAIN", "Tom spoke. I met Le Captain today. Le Captain waved."),
            ("LE GRAND VERT ROUGE", "Tom spoke. I met Le Grand Vert Rouge today. Le Grand Vert Rouge waved."),
            ("LE BLANC", noun_cap_text),
            ("DER GÄRTNER", "Der Gärtner sprach. Der Gärtner nickte."),
            ("EIN MANN", "Ein Mann sprach. Ein Mann nickte."),
        ):
            with self.subTest(desc=label):
                self.assertEqual("description", paul_cast_names._get_provenance_label_kind(label, text))
        self.assertEqual(
            "name",
            paul_cast_names._get_provenance_label_kind("A. J. BAKER", "Tom spoke. I met A. J. Baker. A. J. Baker waved."),
        )

        # Whole-book builds must not turn article-prefix personal names into own-row description offers.
        for name, pretty in (
            ("AN NGUYEN", "An Nguyen"),
            ("A O'BRIEN", "A O'Brien"),
            ("A. J. RAFFLES", "A. J. Raffles"),
            ("LE BLANC", "Le Blanc"),
        ):
            with self.subTest(whole_book_name=name):
                text = f"Now Tom spoke. Now Harry spoke. I met {pretty} today. {pretty} waved."
                final_cast, dropped_list, _, _ = paul_cast_parts._finalize_whole_book_cast(
                    [{"name": "TOM", "aliases": [name]}, {"name": "HARRY", "aliases": [name]}, {"name": name, "aliases": []}],
                    text,
                )
                records = paul_cast_parts.get_dropped_alias_records(dropped_list, text)
                self.assertEqual({"it is another character's name"}, {r["reason"] for r in records})
                doc = {"cast": final_cast, "provenance": {"built_cast": final_cast, "dropped_aliases": records}}
                self.assertEqual([], voice_library.get_earlier_voices(doc, {name: OLD}, ["TOM", "HARRY"]))

        # Whole-book builds still offer earlier voices for unclear (mixed-case) own-row labels.
        unclear_text = "Now Tom spoke. Now Harry spoke. Now old man spoke. I met Old Man today."
        self.assertEqual("unclear", paul_cast_names._get_provenance_label_kind("OLD MAN", unclear_text))
        unclear_cast, unclear_dropped, _, _ = paul_cast_parts._finalize_whole_book_cast(
            [{"name": "TOM", "aliases": ["OLD MAN"]}, {"name": "HARRY", "aliases": ["OLD MAN"]}, {"name": "OLD MAN", "aliases": []}],
            unclear_text,
        )
        unclear_records = paul_cast_parts.get_dropped_alias_records(unclear_dropped, unclear_text)
        self.assertEqual({paul_cast_parts._DISPUTED_DESCRIPTION_OWN_ROW_REASON}, {r["reason"] for r in unclear_records})
        unclear_doc = {"cast": unclear_cast, "provenance": {"built_cast": unclear_cast, "dropped_aliases": unclear_records}}
        self.assertEqual(
            [{"name": "OLD MAN", "speakers": ["TOM", "HARRY"]}],
            voice_library.get_earlier_voices(unclear_doc, {"OLD MAN": OLD}, ["TOM", "HARRY"]),
        )

        # Shared _SEPARATED_REASONS stays a tuple so unhashable corrupt JSON reasons do not raise TypeError.
        self.assertIs(voice_library._SEPARATED_REASONS, paul_cast_parts._SEPARATED_DROP_REASONS)
        corrupt_doc = {
            "cast": [{"name": "TOM", "aliases": []}],
            "provenance": {
                "built_cast": [{"name": "TOM", "aliases": []}],
                "dropped_aliases": [{"alias": YARD, "name": "TOM", "reason": ["corrupt"]}],
            },
        }
        self.assertEqual([], voice_library.get_earlier_voices(corrupt_doc, {YARD: OLD}, ["TOM"]))


if __name__ == "__main__":
    unittest.main()
