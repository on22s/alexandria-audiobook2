"""Property tests for voice suggestion payload validation (#4077).

Every generated payload is synthetic.
"""
import copy
import unittest

from hypothesis import example, given, strategies as st
from pydantic import ValidationError

from routers import voices
from tests.hypothesis_profile import ACTIVE_SETTINGS, given_test_settings
from tests.test_voices_apply_and_personas import BOOL_SUGGESTION_FIELDS, STRING_SUGGESTION_FIELDS


_NON_STRING_STRATEGY = st.one_of(
    st.integers(),
    st.floats(allow_nan=False, allow_infinity=False),
    st.booleans(),
    st.lists(st.integers(), max_size=3),
    st.dictionaries(st.text(max_size=6), st.integers(), max_size=3),
)

_NON_BOOL_STRATEGY = st.one_of(
    st.integers(),
    st.floats(allow_nan=False, allow_infinity=False),
    st.text(max_size=10),
    st.lists(st.booleans(), max_size=3),
    st.dictionaries(st.text(max_size=6), st.booleans(), max_size=3),
)


class VoiceSuggestionValidationPropertyTests(unittest.TestCase):
    def test_property_tests_use_shared_profile(self):
        configured = given_test_settings(__import__(__name__, fromlist=["*"]))
        self.assertTrue(configured)
        for name, item_settings in configured.items():
            self.assertIs(ACTIVE_SETTINGS, item_settings, name)

    @example(field="book_id", bad_value=123)
    @example(field="adapter_id", bad_value=123)
    @example(field="adapter_id", bad_value=[])
    @example(field="character_style", bad_value=123)
    @example(field="reason", bad_value=123)
    @example(field="trait_evidence", bad_value=123)
    @example(field="local_trait_evidence", bad_value=True)
    @example(field="llm_trait_evidence", bad_value={"k": 1})
    @given(field=st.sampled_from(STRING_SUGGESTION_FIELDS), bad_value=_NON_STRING_STRATEGY)
    def test_any_non_string_value_for_string_fields_fails_request_validation(self, field, bad_value):
        payload = {"adapter_id": "warm_alto", "book_id": "active-book", field: bad_value}
        with self.assertRaises(ValidationError):
            voices.VoiceSuggestionApplyRequest(character="Hero", suggestion=payload)
        with self.assertRaises(ValidationError):
            voices.VoiceSuggestionApplyBulkRequest(suggestions={"Hero": payload})

    @example(field="gender_fallback", bad_value=1)
    @example(field="existing_trait_mismatch", bad_value="true")
    @given(field=st.sampled_from(BOOL_SUGGESTION_FIELDS), bad_value=_NON_BOOL_STRATEGY)
    def test_any_non_bool_value_for_bool_fields_fails_request_validation(self, field, bad_value):
        payload = {"adapter_id": "warm_alto", "book_id": "active-book", field: bad_value}
        with self.assertRaises(ValidationError):
            voices.VoiceSuggestionApplyRequest(character="Hero", suggestion=payload)
        with self.assertRaises(ValidationError):
            voices.VoiceSuggestionApplyBulkRequest(suggestions={"Hero": payload})

    @given(
        string_values=st.fixed_dictionaries({
            field: st.one_of(st.none(), st.text(max_size=24))
            for field in STRING_SUGGESTION_FIELDS
        }),
        bool_values=st.fixed_dictionaries({
            field: st.one_of(st.none(), st.booleans())
            for field in BOOL_SUGGESTION_FIELDS
        }),
        extra_key=st.text(min_size=1, max_size=12).filter(
            lambda key: key not in STRING_SUGGESTION_FIELDS and key not in BOOL_SUGGESTION_FIELDS
        ),
        extra_value=st.one_of(st.integers(), st.booleans(), st.text(max_size=12), st.lists(st.integers(), max_size=2)),
    )
    def test_valid_typed_fields_with_extra_ui_keys_round_trip_without_mutation(
        self, string_values, bool_values, extra_key, extra_value
    ):
        suggestion = {**string_values, **bool_values, extra_key: extra_value}
        before = copy.deepcopy(suggestion)
        single = voices.VoiceSuggestionApplyRequest(character="Hero", suggestion=suggestion)
        bulk = voices.VoiceSuggestionApplyBulkRequest(suggestions={"Hero": suggestion})
        self.assertEqual(before, single.suggestion)
        self.assertEqual(before, bulk.suggestions["Hero"])
        self.assertEqual(before, suggestion)


if __name__ == "__main__":
    unittest.main()
