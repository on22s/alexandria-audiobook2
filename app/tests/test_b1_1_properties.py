"""Hypothesis property tests for Wave B1-1 (#4159 run_history + #4029 validation).

Separated from bare-Python unit modules so CI shards without Hypothesis can
run the unit modules directly while full shards run these properties under the
shared deterministic Hypothesis profile. Every generated payload is synthetic.
"""

from decimal import Decimal
import json
from pathlib import Path
import tempfile
import unittest

from hypothesis import example, given, strategies as st

import app as app_module
import run_history
from tests.hypothesis_profile import ACTIVE_SETTINGS, given_test_settings


def _reject_json_constant(value):
    raise ValueError(f"Unsupported JSON constant: {value}")


def _make_huge_int(digits):
    return 10 ** digits


_ADVERSARIAL_LEAVES = st.one_of(
    st.none(),
    st.booleans(),
    st.integers(),
    st.floats(allow_nan=True, allow_infinity=True),
    st.text(max_size=16),
    st.binary(max_size=16),
    st.binary(max_size=16).map(bytearray),
    st.integers(min_value=4301, max_value=4500).map(_make_huge_int),
    st.sampled_from([
        Decimal("NaN"),
        Decimal("sNaN"),
        Decimal("Infinity"),
        Decimal("-Infinity"),
        Decimal("1e5000"),
        complex(1, 2),
        "\ud800",
        "ok\udfff",
        object(),
    ]),
)

_ADVERSARIAL_VALUES = st.recursive(
    _ADVERSARIAL_LEAVES,
    lambda children: st.one_of(
        st.lists(children, max_size=4),
        st.tuples(children),
        st.sets(st.one_of(st.integers(), st.binary(max_size=8), st.floats(allow_nan=True, allow_infinity=True)), max_size=4),
        st.dictionaries(
            st.one_of(
                st.text(max_size=8),
                st.integers(),
                st.binary(max_size=6),
                st.tuples(st.integers(), st.integers()),
            ),
            children,
            max_size=4,
        ),
    ),
    max_leaves=12,
)

_CLEAN_JSON_LEAVES = st.one_of(
    st.none(),
    st.booleans(),
    st.integers(min_value=-10**12, max_value=10**12),
    st.floats(allow_nan=False, allow_infinity=False),
    st.text(alphabet=st.characters(blacklist_categories=("Cs",)), max_size=16),
)

_CLEAN_JSON_VALUES = st.recursive(
    _CLEAN_JSON_LEAVES,
    lambda children: st.one_of(
        st.lists(children, max_size=4),
        st.dictionaries(
            st.text(alphabet=st.characters(blacklist_categories=("Cs",)), max_size=8),
            children,
            max_size=4,
        ),
    ),
    max_leaves=12,
)

_DAMAGED_RUN_BYTES = st.one_of(
    st.binary(max_size=128),
    st.sampled_from([
        b'{"status":"running"}',
        b'{"id":123,"status":"running"}',
        b'{"id":"../escape","status":"running"}',
        b'{"id":"run_other","status":"running"}',
        b'{"id":"run_fuzz","status":"running","artifacts":null}',
        b'{"id":"run_fuzz","status":"running","artifacts":[123]}',
        b'{"id":"run_fuzz","status":"running","progress":NaN}',
        b'{"id":"run_fuzz","status":"running","progress":Infinity}',
        b'{"id":"run_fuzz","status":"running","error":"\\ud800"}',
        b'{"id":"run_fuzz","status":"running","started_at":999}',
        b'[]',
        b'null',
        b'\xff\xfe\x80',
        (b"[" * 1200 + b"0" + b"]" * 1200),
    ]),
)


class WaveB11PropertyTests(unittest.TestCase):
    def test_property_tests_use_shared_profile(self):
        configured = given_test_settings(__import__(__name__, fromlist=["*"]))
        self.assertTrue(configured)
        for name, item_settings in configured.items():
            self.assertIs(ACTIVE_SETTINGS, item_settings, name)

    @example(value={b"\xff\xfe"})
    @example(value=bytearray(b"\xff\xfe"))
    @example(value={(1, 2): "val"})
    @example(value=complex(1, 2))
    @example(value=Decimal("sNaN"))
    @example(value=Decimal("1e5000"))
    @example(value=float("nan"))
    @example(value="\ud800")
    @given(value=_ADVERSARIAL_VALUES)
    def test_validation_sanitizer_always_produces_strict_utf8_json(self, value):
        sanitized = app_module._sanitize_validation_detail(value)
        raw = json.dumps(sanitized, ensure_ascii=False, allow_nan=False).encode("utf-8")
        json.loads(raw.decode("utf-8"), parse_constant=_reject_json_constant)

    @example(value={"type": "missing", "loc": ["body", "lr"], "msg": "Field required", "input": {"x": 1.5}})
    @given(value=_CLEAN_JSON_VALUES)
    def test_validation_sanitizer_preserves_clean_json_values_exactly(self, value):
        self.assertEqual(value, app_module._sanitize_validation_detail(value))

    @example(raw=b'{"status":"running"}')
    @example(raw=b'{"id":123,"status":"running"}')
    @example(raw=b'{"id":"run_fuzz","status":"running","artifacts":null}')
    @example(raw=b'{"id":"run_fuzz","status":"running","progress":NaN}')
    @example(raw=b'{"id":"run_fuzz","status":"running","error":"\\ud800"}')
    @example(raw=b'\xff\xfe')
    @given(raw=_DAMAGED_RUN_BYTES)
    def test_damaged_run_file_never_crashes_recovery_or_blocks_valid_runs(self, raw):
        with tempfile.TemporaryDirectory() as tmp:
            valid_id = run_history.start_run(tmp, "review")
            damaged = Path(tmp) / "run_fuzz.json"
            damaged.write_bytes(raw)

            changed = run_history.mark_interrupted_runs(tmp)
            listed = run_history.list_runs(tmp)

            self.assertIn(valid_id, [row["id"] for row in changed])
            self.assertEqual("interrupted", run_history.get_run(tmp, valid_id)["status"])
            self.assertIn(valid_id, [row["id"] for row in listed])
            # Serializing list_runs output must always be strict JSON UTF-8.
            encoded = json.dumps(listed, ensure_ascii=False, allow_nan=False).encode("utf-8")
            json.loads(encoded.decode("utf-8"), parse_constant=_reject_json_constant)


if __name__ == "__main__":
    unittest.main()
