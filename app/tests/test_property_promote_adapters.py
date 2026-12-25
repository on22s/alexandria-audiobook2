"""Property tests for strict JSON safety in ``promote_adapters.py`` (#4128).

Every JSON file loaded by ``promote_adapters.py`` (receipts, manifests,
``training_meta.json``, fidelity evidence, and publication journals) must fail
cleanly on arbitrary malformed, non-dict, non-finite, duplicate-key, or deeply
nested JSON without leaking ``AttributeError``, ``TypeError``, or
``RecursionError`` across Python 3.10 and Python 3.14.

Deterministic and bounded for CI: ``tests/hypothesis_profile.py``.
The generated data is synthetic; no book or person data is used.
"""
import contextlib
import io
import json
import math
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

from hypothesis import example, given, strategies as st

from tests import hypothesis_profile

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
import promote_adapters


_JSON_SCALARS = st.one_of(
    st.none(),
    st.booleans(),
    st.integers(min_value=-1000, max_value=1000),
    st.floats(allow_nan=False, allow_infinity=False, width=32),
    st.text(
        alphabet=st.characters(
            whitelist_categories=("L", "N", "P", "S"),
            whitelist_characters='{}[]"\\ \t',
        ),
        max_size=16,
    ),
)

_JSON_VALUES = st.recursive(
    _JSON_SCALARS,
    lambda children: st.one_of(
        st.lists(children, max_size=4),
        st.dictionaries(
            st.sampled_from(["a", "b", "adapters", "adapter", "shipped_ecapa",
                             "results", "id", "gate_ecapa", "lr", "num_samples",
                             "epochs_run", "epoch_losses", "version", "names"]),
            children,
            max_size=4,
        ),
    ),
    max_leaves=12,
)

_NON_DICT_JSON = st.one_of(
    st.none(),
    st.booleans(),
    st.integers(min_value=-1000, max_value=1000),
    st.floats(allow_nan=False, allow_infinity=False),
    st.text(max_size=12),
    st.lists(_JSON_SCALARS, max_size=4),
)

_FINITE_NUMBERS = st.one_of(
    st.integers(min_value=0, max_value=1000),
    st.floats(min_value=0.0, max_value=100.0, allow_nan=False, allow_infinity=False),
)

_VALID_TRAINING_META = st.fixed_dictionaries(
    {},
    optional={
        "epochs_run": st.one_of(st.none(), st.integers(min_value=0, max_value=200)),
        "sample_count": st.one_of(st.none(), st.integers(min_value=0, max_value=5000)),
        "num_samples": st.one_of(st.none(), st.integers(min_value=0, max_value=5000)),
        "lora_r": st.one_of(st.none(), st.integers(min_value=1, max_value=128)),
        "final_loss": st.one_of(st.none(), _FINITE_NUMBERS),
        "best_loss": st.one_of(st.none(), _FINITE_NUMBERS),
        "lr": st.one_of(st.none(), _FINITE_NUMBERS),
        "epoch_losses": st.one_of(
            st.none(),
            st.lists(_FINITE_NUMBERS, max_size=4),
            st.dictionaries(st.sampled_from(["1", "2", "3"]), _FINITE_NUMBERS, max_size=3),
        ),
    },
)


def _reference_container_depth(value):
    """Iterative oracle for exact container nesting depth (top-level container = 1)."""
    if not isinstance(value, (dict, list)):
        return 0
    deepest = 0
    stack = [(value, 1)]
    while stack:
        current, depth = stack.pop()
        if depth > deepest:
            deepest = depth
        children = current.values() if isinstance(current, dict) else current
        for child in children:
            if isinstance(child, (dict, list)):
                stack.append((child, depth + 1))
    return deepest


class PromoteAdaptersPropertyTests(unittest.TestCase):
    def test_profile_is_active_for_all_properties(self):
        configured = hypothesis_profile.given_test_settings(sys.modules[__name__])
        self.assertGreaterEqual(len(configured), 4)
        for name, active in configured.items():
            self.assertIs(hypothesis_profile.ACTIVE_SETTINGS, active, name)

    @given(value=_JSON_VALUES, limit=st.integers(min_value=0, max_value=6))
    def test_preparse_and_decoded_depth_guards_match_exact_container_depth(self, value, limit):
        exact = _reference_container_depth(value)
        raw = json.dumps(value)
        if exact > limit:
            with self.assertRaises(ValueError):
                promote_adapters._check_json_nesting_depth(raw, max_depth=limit)
            with self.assertRaises(ValueError):
                promote_adapters._ensure_json_container_depth(value, max_depth=limit)
        else:
            promote_adapters._check_json_nesting_depth(raw, max_depth=limit)
            promote_adapters._ensure_json_container_depth(value, max_depth=limit)

    @example(receipt=[], meta=123)
    @given(receipt=_JSON_VALUES, meta=_JSON_VALUES)
    def test_revert_manifest_never_crashes_on_arbitrary_receipt_or_training_meta(self, receipt, meta):
        with tempfile.TemporaryDirectory() as tmp:
            models = Path(tmp, "models")
            backups = Path(tmp, "backups")
            models.mkdir()
            (backups / "stamp" / "voice").mkdir(parents=True)
            manifest = models / "manifest.json"
            manifest.write_text(json.dumps([
                {"id": "voice", "gate_ecapa": 0.9, "retrained_at": "stamp", "lr": 0.001},
            ]), encoding="utf-8")
            (backups / "stamp.json").write_text(json.dumps(receipt), encoding="utf-8")
            (backups / "stamp" / "voice" / "training_meta.json").write_text(
                json.dumps(meta), encoding="utf-8")
            with patch.object(promote_adapters, "MODELS", str(models)), \
                 patch.object(promote_adapters, "BACKUPS", str(backups)):
                reverted = promote_adapters.revert_manifest({"voice"}, "stamp")
            self.assertEqual(1, reverted)
            row = json.loads(manifest.read_text(encoding="utf-8"))[0]
            self.assertNotIn("retrained_at", row)
            if "gate_ecapa" in row:
                self.assertTrue(promote_adapters.is_finite_score(row["gate_ecapa"]))

    @example(bad_meta=123)
    @given(bad_meta=_NON_DICT_JSON)
    def test_update_manifest_always_raises_value_error_on_non_dict_training_meta(self, bad_meta):
        with tempfile.TemporaryDirectory() as tmp:
            models = Path(tmp, "models")
            source = Path(tmp, "source")
            models.mkdir()
            source.mkdir()
            manifest = models / "manifest.json"
            manifest.write_text(json.dumps([{"id": "voice", "sample_count": 10}]), encoding="utf-8")
            before = manifest.read_bytes()
            (source / "training_meta.json").write_text(json.dumps(bad_meta), encoding="utf-8")
            with patch.object(promote_adapters, "MODELS", str(models)):
                with self.assertRaises(ValueError):
                    promote_adapters.update_manifest(
                        {"voice": 0.8}, "stamp", source_paths={"voice": str(source)})
            self.assertEqual(before, manifest.read_bytes())

    @given(meta=_VALID_TRAINING_META, score=st.floats(min_value=0.0, max_value=1.0,
                                                      allow_nan=False, allow_infinity=False))
    def test_update_manifest_accepts_all_valid_training_meta_objects(self, meta, score):
        with tempfile.TemporaryDirectory() as tmp:
            models = Path(tmp, "models")
            source = Path(tmp, "source")
            models.mkdir()
            source.mkdir()
            manifest = models / "manifest.json"
            manifest.write_text(json.dumps([{"id": "voice"}]), encoding="utf-8")
            (source / "training_meta.json").write_text(json.dumps(meta), encoding="utf-8")
            with patch.object(promote_adapters, "MODELS", str(models)), \
                 contextlib.redirect_stdout(io.StringIO()):
                promote_adapters.update_manifest(
                    {"voice": score}, "stamp", source_paths={"voice": str(source)})
            updated = json.loads(manifest.read_text(encoding="utf-8"))[0]
            self.assertEqual("stamp", updated["retrained_at"])
            self.assertEqual(score, updated["gate_ecapa"])
            if "num_samples" in meta:
                self.assertEqual(meta["num_samples"], updated["sample_count"])

    @example(
        fidelity={"results": [{"adapter": "voice", "ecapa": 0.4}]},
        manifest_doc=[],
        journal_doc={
            "version": True,
            "operation": "promotion",
            "status": "committed",
            "stamp": "stamp",
            "workspace": ".promotion-a",
            "names": [],
        },
        depth=65,
    )
    @example(
        fidelity={"results": [{"adapter": "voice", "ecapa": 0.4}]},
        manifest_doc=[],
        journal_doc={
            "version": 1,
            "operation": "promotion",
            "status": "committed",
            "stamp": "stamp",
            "workspace": ".promotion-a",
            "names": [[]],
        },
        depth=1200,
    )
    @given(
        fidelity=_JSON_VALUES,
        manifest_doc=_JSON_VALUES,
        journal_doc=st.one_of(
            _JSON_VALUES,
            st.builds(
                lambda version, names: {
                    "version": version,
                    "operation": "promotion",
                    "status": "committed",
                    "stamp": "stamp",
                    "workspace": ".promotion-a",
                    "names": names,
                },
                version=st.sampled_from([True, False, 1, 2, "1"]),
                names=st.sampled_from([[], [[]], [{}], [123], ["voice", "voice"]]),
            ),
        ),
        depth=st.integers(min_value=65, max_value=80),
    )
    def test_shipped_scores_and_recover_publication_never_leak_raw_errors(
        self, fidelity, manifest_doc, journal_doc, depth
    ):
        with tempfile.TemporaryDirectory() as tmp:
            gates = Path(tmp, "gates")
            models = Path(tmp, "models")
            backups = Path(tmp, "backups")
            gates.mkdir()
            models.mkdir()
            backups.mkdir()
            if isinstance(journal_doc, dict) and journal_doc.get("operation") == "promotion":
                journal_doc = dict(journal_doc, backup_root=os.path.realpath(str(backups)))
            (gates / "library_voice_fidelity_n10.json").write_text(
                json.dumps(fidelity), encoding="utf-8")
            (models / "manifest.json").write_text(json.dumps(manifest_doc), encoding="utf-8")
            (models / promote_adapters.CLI_PUBLICATION_JOURNAL).write_text(
                json.dumps(journal_doc), encoding="utf-8")
            with patch.object(promote_adapters, "GATES", str(gates)), \
                 patch.object(promote_adapters, "MODELS", str(models)), \
                 patch.object(promote_adapters, "BACKUPS", str(backups)), \
                 contextlib.redirect_stderr(io.StringIO()):
                result = promote_adapters.shipped_scores()
                self.assertTrue(result is None or isinstance(result, dict))
                if isinstance(result, dict):
                    for key, value in result.items():
                        self.assertIsInstance(key, str)
                        self.assertTrue(value is None or (
                            type(value) in (int, float) and math.isfinite(value)))
                is_valid_committed = (
                    isinstance(journal_doc, dict)
                    and type(journal_doc.get("version")) is int
                    and journal_doc["version"] == 1
                    and journal_doc.get("names") == []
                )
                if is_valid_committed:
                    with contextlib.redirect_stdout(io.StringIO()):
                        self.assertTrue(promote_adapters._recover_publication_locked())
                else:
                    with self.assertRaises(ValueError):
                        promote_adapters._recover_publication_locked()
                deep_nest = "[" * depth + "]" * depth
                deep_journal = (
                    '{"version": 1, "operation": "promotion", "status": "committed", '
                    '"stamp": "stamp", "workspace": ".promotion-a", "backup_root": '
                    + json.dumps(os.path.realpath(str(backups)))
                    + ', "names": [], "deep": ' + deep_nest + "}"
                )
                (models / promote_adapters.CLI_PUBLICATION_JOURNAL).write_text(
                    deep_journal, encoding="utf-8")
                with self.assertRaises(ValueError):
                    promote_adapters._recover_publication_locked()
                deep_fidelity = '{"results": [{"adapter": "voice", "ecapa": 0.4}], "deep": ' + deep_nest + "}"
                (gates / "library_voice_fidelity_n10.json").write_text(
                    deep_fidelity, encoding="utf-8")
                self.assertIsNone(promote_adapters.shipped_scores())


if __name__ == "__main__":
    unittest.main()
