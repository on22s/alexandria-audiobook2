"""Hypothesis property tests for adapter naming transaction safety (#4181)."""
import json
from pathlib import Path
import stat
import tempfile
from types import SimpleNamespace
import unittest

import tests.hypothesis_profile  # noqa: F401 - activates deterministic CI profile
from hypothesis import example, given, strategies as st

import adapter_naming_transaction as naming_tx
from tests import hypothesis_profile


_JSON_TEXT_ALPHABET = st.sampled_from(
    list('abc0123{}[]"\\ \t\n')
)
_SAFE_JSON_STRINGS = st.text(
    alphabet=st.characters(
        blacklist_categories=("Cs",),
        blacklist_characters="\x00",
    ),
    max_size=40,
)
_FINITE_FLOATS = st.floats(
    allow_nan=False,
    allow_infinity=False,
    min_value=-1e12,
    max_value=1e12,
)
_NONFINITE_FLOATS = st.sampled_from([float("nan"), float("inf"), float("-inf")])


def _reference_max_container_depth(text):
    """Simple character-by-character reference depth scanner for differential testing."""
    depth = 0
    max_depth = 0
    in_string = False
    escaped = False
    for char in text:
        if in_string:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                in_string = False
        elif char == '"':
            in_string = True
        elif char in "{[":
            depth += 1
            if depth > max_depth:
                max_depth = depth
        elif char in "}]":
            depth -= 1
            if depth < 0:
                return None
    return max_depth


_SHALLOW_FINITE_JSON = st.recursive(
    st.one_of(
        st.none(),
        st.booleans(),
        st.integers(min_value=-10**9, max_value=10**9),
        _FINITE_FLOATS,
        _SAFE_JSON_STRINGS,
    ),
    lambda children: st.one_of(
        st.lists(children, max_size=4),
        st.dictionaries(_SAFE_JSON_STRINGS, children, max_size=4),
    ),
    max_leaves=16,
)


def _nest_value(value, depth, use_dict_flags):
    current = value
    for step in range(depth):
        if use_dict_flags[step % len(use_dict_flags)]:
            current = {"k": current}
        else:
            current = [current]
    return current


class AdapterNamingTransactionPropertyTests(unittest.TestCase):
    @given(
        text=st.text(alphabet=_JSON_TEXT_ALPHABET, max_size=120),
        max_depth=st.integers(min_value=1, max_value=8),
    )
    @example(text='{"a": "\\\\"[', max_depth=1)
    @example(text='{"a": "\\\\\\"[["}', max_depth=1)
    @example(text='{"a": "[[[[[[[[[["}', max_depth=1)
    @example(text="][" * 10, max_depth=5)
    @example(text='{"a": "unterminated\\', max_depth=2)
    def test_preparse_depth_scanner_matches_reference_scanner(self, text, max_depth):
        expected_depth = _reference_max_container_depth(text)
        should_accept = expected_depth is not None and expected_depth <= max_depth
        if should_accept:
            naming_tx._check_json_text_depth(text, max_depth, "journal")
        else:
            with self.assertRaises(ValueError):
                naming_tx._check_json_text_depth(text, max_depth, "journal")

    @given(
        payload=_SHALLOW_FINITE_JSON,
    )
    @example(payload={"note": "NaN", "label": "Infinity", "loss": 0.5})
    @example(payload="NaN")
    @example(payload="Infinity")
    def test_strict_json_roundtrip_preserves_finite_values(self, payload):
        encoded = naming_tx._encode_strict_json_bytes(
            payload,
            max_depth=naming_tx.MAX_NAMING_JSON_DEPTH,
            max_bytes=naming_tx.MAX_NAMING_METADATA_BYTES,
            label="manifest",
        )
        decoded = naming_tx._load_strict_json_bytes(
            encoded,
            max_depth=naming_tx.MAX_NAMING_JSON_DEPTH,
            label="manifest",
        )
        self.assertEqual(payload, decoded)

    @given(
        bad_float=_NONFINITE_FLOATS,
        depth=st.integers(min_value=1, max_value=12),
        use_dict_flags=st.lists(st.booleans(), min_size=1, max_size=6),
    )
    def test_strict_json_encoding_and_decoding_always_reject_nonfinite_floats(
        self, bad_float, depth, use_dict_flags
    ):
        nested = _nest_value(bad_float, depth, use_dict_flags)
        with self.assertRaises(ValueError):
            naming_tx._encode_strict_json_bytes(
                nested,
                max_depth=naming_tx.MAX_NAMING_JSON_DEPTH,
                max_bytes=naming_tx.MAX_NAMING_METADATA_BYTES,
                label="manifest",
            )
        raw_nonfinite = json.dumps(nested, allow_nan=True).encode("utf-8")
        with self.assertRaises(ValueError):
            naming_tx._load_strict_json_bytes(
                raw_nonfinite,
                max_depth=naming_tx.MAX_NAMING_JSON_DEPTH,
                label="journal",
            )

    @given(
        depth=st.integers(min_value=1, max_value=24),
        max_depth=st.integers(min_value=1, max_value=16),
        use_dict_flags=st.lists(st.booleans(), min_size=1, max_size=6),
    )
    @example(depth=16, max_depth=16, use_dict_flags=[False])
    @example(depth=17, max_depth=16, use_dict_flags=[False])
    @example(depth=16, max_depth=16, use_dict_flags=[True])
    @example(depth=17, max_depth=16, use_dict_flags=[True])
    def test_text_and_object_depth_checks_agree_at_every_depth(
        self, depth, max_depth, use_dict_flags
    ):
        nested = _nest_value(0, depth, use_dict_flags)
        raw = json.dumps(nested).encode("utf-8")
        if depth <= max_depth:
            naming_tx._check_json_object_depth(nested, max_depth, "manifest")
            decoded = naming_tx._load_strict_json_bytes(
                raw, max_depth=max_depth, label="journal"
            )
            self.assertEqual(nested, decoded)
        else:
            with self.assertRaises(ValueError):
                naming_tx._check_json_object_depth(nested, max_depth, "manifest")
            with self.assertRaises(ValueError):
                naming_tx._load_strict_json_bytes(
                    raw, max_depth=max_depth, label="journal"
                )

    @given(
        dev_a=st.integers(min_value=0, max_value=10),
        dev_b=st.integers(min_value=0, max_value=10),
        ino_a=st.one_of(st.just(0), st.integers(min_value=1, max_value=10)),
        ino_b=st.one_of(st.just(0), st.integers(min_value=1, max_value=10)),
        size_a=st.integers(min_value=0, max_value=4096),
        size_b=st.integers(min_value=0, max_value=4096),
        mtime_a=st.integers(min_value=0, max_value=5),
        mtime_b=st.integers(min_value=0, max_value=5),
        ctime_a=st.integers(min_value=0, max_value=5),
        ctime_b=st.integers(min_value=0, max_value=5),
    )
    @example(dev_a=7, dev_b=7, ino_a=0, ino_b=0, size_a=12, size_b=12, mtime_a=1, mtime_b=1, ctime_a=1, ctime_b=1)
    @example(dev_a=7, dev_b=8, ino_a=0, ino_b=0, size_a=12, size_b=12, mtime_a=1, mtime_b=1, ctime_a=1, ctime_b=1)
    @example(dev_a=7, dev_b=7, ino_a=0, ino_b=1, size_a=12, size_b=12, mtime_a=1, mtime_b=1, ctime_a=1, ctime_b=1)
    @example(dev_a=7, dev_b=7, ino_a=1, ino_b=0, size_a=12, size_b=12, mtime_a=1, mtime_b=1, ctime_a=1, ctime_b=1)
    def test_file_identity_comparison_handles_zero_inode_and_mismatches(
        self, dev_a, dev_b, ino_a, ino_b, size_a, size_b, mtime_a, mtime_b, ctime_a, ctime_b
    ):
        first = SimpleNamespace(
            st_mode=stat.S_IFREG | 0o644,
            st_dev=dev_a,
            st_ino=ino_a,
            st_size=size_a,
            st_mtime_ns=mtime_a,
            st_ctime_ns=ctime_a,
        )
        second = SimpleNamespace(
            st_mode=stat.S_IFREG | 0o644,
            st_dev=dev_b,
            st_ino=ino_b,
            st_size=size_b,
            st_mtime_ns=mtime_b,
            st_ctime_ns=ctime_b,
        )
        expected = (
            dev_a == dev_b
            and ino_a == ino_b
            and size_a == size_b
            and mtime_a == mtime_b
            and ctime_a == ctime_b
        )
        self.assertIs(expected, naming_tx._same_file_identity(first, second))

    @given(
        payload=st.binary(min_size=0, max_size=256),
        limit=st.integers(min_value=0, max_value=256),
    )
    def test_bounded_regular_file_reader_enforces_exact_byte_cap(self, payload, limit):
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "sample.bin"
            target.write_bytes(payload)
            if len(payload) <= limit:
                data, info = naming_tx._read_regular_file_bytes(
                    str(target), max_bytes=limit, label="sample"
                )
                self.assertEqual(payload, data)
                self.assertEqual(len(payload), info.st_size)
                self.assertTrue(stat.S_ISREG(info.st_mode))
            else:
                with self.assertRaisesRegex(ValueError, "exceeds size limit"):
                    naming_tx._read_regular_file_bytes(
                        str(target), max_bytes=limit, label="sample"
                    )

    @given(
        codepoint=st.integers(min_value=0xD800, max_value=0xDFFF),
        astral_cp=st.integers(min_value=0x10000, max_value=0x10FFFF),
        depth=st.integers(min_value=1, max_value=10),
        in_key=st.booleans(),
        use_dict_flags=st.lists(st.booleans(), min_size=1, max_size=5),
    )
    @example(codepoint=0xD800, astral_cp=0x1F600, depth=1, in_key=False, use_dict_flags=[True])
    @example(codepoint=0xDC00, astral_cp=0x1F600, depth=2, in_key=True, use_dict_flags=[True, False])
    def test_lone_surrogates_are_rejected_at_any_depth_while_pairs_survive(
        self, codepoint, astral_cp, depth, in_key, use_dict_flags
    ):
        token = "__SURR_TOKEN__"
        escape = f"\\u{codepoint:04x}"
        leaf = {token: 1} if in_key else token
        nested_bad = _nest_value(leaf, depth, use_dict_flags)
        raw_bad = json.dumps(nested_bad).replace(f'"{token}"', f'"{escape}"').encode("utf-8")
        with self.assertRaises(ValueError):
            naming_tx._load_strict_json_bytes(
                raw_bad, max_depth=naming_tx.MAX_NAMING_JSON_DEPTH, label="journal"
            )
        # Valid astral character encoded as a UTF-16 surrogate pair decodes cleanly.
        high = 0xD800 + ((astral_cp - 0x10000) >> 10)
        low = 0xDC00 + ((astral_cp - 0x10000) & 0x3FF)
        pair_escape = f"\\u{high:04x}\\u{low:04x}"
        raw_pair = json.dumps(_nest_value(token, depth, use_dict_flags)).replace(
            f'"{token}"', f'"{pair_escape}"'
        ).encode("utf-8")
        decoded = naming_tx._load_strict_json_bytes(
            raw_pair, max_depth=naming_tx.MAX_NAMING_JSON_DEPTH, label="journal"
        )
        self.assertEqual(_nest_value(chr(astral_cp), depth, use_dict_flags), decoded)

    def test_all_properties_use_shared_hypothesis_profile(self):
        configured = hypothesis_profile.given_test_settings(
            __import__(__name__, fromlist=["*"])
        )
        self.assertEqual(7, len(configured), sorted(configured))
        for name, active in configured.items():
            self.assertIs(hypothesis_profile.ACTIVE_SETTINGS, active, name)


if __name__ == "__main__":
    unittest.main()
