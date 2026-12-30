"""Hypothesis property tests for Wave B1-5 (#4076, #4033, #3899, #4120)."""

import asyncio
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from fastapi import HTTPException
from hypothesis import example, given, strategies as st

import core
import lmstudio_settings as settings
from routers import dataset_builder, lora, sound_design, voice_design as vd
import pursena_lora_catalog
import pursena_lora_serving
from tests.refactor_patch_helpers import patch_family
from tests import hypothesis_profile  # noqa: F401 - installs shared profile
from tests.junction_support import JunctionMaker, get_files

_CONTROL_CHARS = st.one_of(
    st.integers(min_value=0, max_value=31).map(chr),
    st.just("\x7f"),
    st.integers(min_value=0x80, max_value=0x9F).map(chr),
    st.sampled_from(["\u200b", "\ufeff", "\u00ad", "\u202e", "\u2060", "\ud800"]),
)
_SAFE_LABEL = st.text(alphabet="abcdefghijklmnopqrstuvwxyz0123456789", min_size=1, max_size=10)
_SAFE_PATH_SEGMENT = st.text(alphabet="abcdefghijklmnopqrstuvwxyz0123456789_-", min_size=1, max_size=10)
_LOCAL_OR_THUNDER_HOST = st.one_of(
    st.sampled_from(["127.0.0.1", "localhost", "[::1]", "thundercompute.net"]),
    _SAFE_LABEL.map(lambda label: f"{label}.thundercompute.net"),
)


class LlmUrlPropertyTests(unittest.TestCase):
    @example("http", "sub.thundercompute.net", 8000, "v1", "evil", "", "", "")
    @example("http", "127.0.0.1", 8080, "v1", "", "x=1", "", "")
    @example("http", "127.0.0.1", 8080, "v1", "", "", "frag", "")
    @example("http", "127.0.0.1", 8080, "v1", "", "a=b", "", "\t")
    @example("http", "127.0.0.1", 8080, "v1", "", "", "", "\x80")
    @example("http", "127.0.0.1", 8080, "v1", "", "", "", "\u200b")
    @given(
        scheme=st.sampled_from(["http", "https"]),
        host=_LOCAL_OR_THUNDER_HOST,
        port=st.one_of(st.none(), st.integers(min_value=1, max_value=65535)),
        segment=_SAFE_PATH_SEGMENT,
        userinfo=st.one_of(st.just(""), _SAFE_LABEL),
        query=st.one_of(st.just(""), _SAFE_LABEL),
        fragment=st.one_of(st.just(""), _SAFE_LABEL),
        ctrl=st.one_of(st.just(""), _CONTROL_CHARS),
    )
    def test_any_userinfo_query_fragment_or_control_char_is_rejected(
        self, scheme, host, port, segment, userinfo, query, fragment, ctrl
    ):
        authority = f"{userinfo}@{host}" if userinfo else host
        if port is not None:
            authority = f"{authority}:{port}"
        url = f"{scheme}://{authority}/{segment}"
        if query:
            url += f"?{query}"
        if fragment:
            url += f"#{fragment}"
        url += ctrl

        if userinfo or query or fragment or ctrl:
            self.assertIsNone(settings.normalize_llm_endpoint(url, strict=True), repr(url))
            with self.assertRaises(core.LLMConfigError, msg=repr(url)):
                core._validate_local_llm_base_url(url)
        else:
            self.assertEqual(url, settings.normalize_llm_endpoint(url))
            self.assertEqual(url, settings.normalize_llm_endpoint(url, strict=True))
            core._validate_local_llm_base_url(url)

    @example(".")
    @example("..")
    @example("127.0.0.1.")
    @example("0.0.0.0.")
    @given(
        host=st.one_of(
            st.text(alphabet=".", min_size=1, max_size=4),
            st.tuples(
                st.integers(0, 255),
                st.integers(0, 255),
                st.integers(0, 255),
                st.integers(0, 255),
            ).map(lambda octets: f"{octets[0]}.{octets[1]}.{octets[2]}.{octets[3]}."),
        )
    )
    def test_dot_only_hosts_and_trailing_dot_ipv4_are_rejected(self, host):
        url = f"http://{host}:8080/v1"
        self.assertIsNone(settings.normalize_llm_endpoint(url), repr(url))
        self.assertIsNone(settings.normalize_llm_endpoint(url, strict=True), repr(url))
        self.assertFalse(settings.is_local_llm_endpoint(url), repr(url))
        with self.assertRaises(core.LLMConfigError, msg=repr(url)):
            core._validate_local_llm_base_url(url)


class VoiceManifestPropertyTests(unittest.TestCase):
    @example(b"[123]")
    @example(b"\xff\xfe\x80")
    @example(b"{}")
    @example(b'[{"id":"v1","filename":"v1.wav","duration_s":NaN}]')
    @example(b'[{"id":"v1","filename":"v1.wav","name":"\\ud800"}]')
    @given(
        payload=st.one_of(
            # Non-dict JSON list entries
            st.lists(
                st.one_of(st.integers(-100, 100), st.booleans(), st.none(), st.text(max_size=8)),
                min_size=1,
                max_size=5,
            ).map(lambda items: json.dumps(items).encode("utf-8")),
            # Non-list JSON roots
            st.one_of(
                st.dictionaries(st.text(max_size=6), st.integers(-10, 10), max_size=3),
                st.integers(-100, 100),
                st.booleans(),
                st.none(),
                st.text(max_size=10),
            ).map(lambda obj: json.dumps(obj).encode("utf-8")),
            # Guaranteed invalid UTF-8 sequences
            st.binary(min_size=0, max_size=16).map(lambda tail: b"\xff\xfe" + tail),
        )
    )
    def test_corrupt_manifests_never_leak_parent_path(self, payload):
        with tempfile.TemporaryDirectory() as tmp:
            secret_dir = Path(tmp) / "prop_secret_host_dir"
            secret_dir.mkdir()
            manifest = secret_dir / "manifest.json"
            manifest.write_bytes(payload)
            with self.assertRaises(ValueError) as raised:
                core._load_manifest(str(manifest), for_update=True)
            self.assertNotIn(str(secret_dir), str(raised.exception))
            self.assertNotIn("prop_secret_host_dir", str(raised.exception))

    @example([{"id": "a"}, {"id": "b", "final_loss": float("nan")}])
    @given(
        st.lists(
            st.dictionaries(
                st.text(max_size=6),
                st.one_of(st.floats(), st.text(max_size=6), st.none()),
                max_size=3,
            ),
            max_size=5,
        )
    )
    def test_a_library_read_returns_every_row_that_json_accepts(self, rows):
        """The LoRA library saves what this read returns, so a missing row is a lost voice."""
        with tempfile.TemporaryDirectory() as tmp:
            manifest = Path(tmp) / "manifest.json"
            manifest.write_text(json.dumps(rows), encoding="utf-8")
            self.assertEqual(json.dumps(rows), json.dumps(core._load_manifest(str(manifest))))

    @example([{"name": "noid"}], "v1")
    @given(
        rows=st.lists(
            st.dictionaries(
                st.sampled_from(["name", "description", "filename"]),
                st.text(alphabet="abc123", max_size=8),
                max_size=3,
            ),
            min_size=1,
            max_size=5,
        ),
        voice_id=_SAFE_LABEL,
    )
    def test_delete_routes_never_keyerror_on_rows_missing_id(self, rows, voice_id):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manifest = root / "manifest.json"
            manifest.write_text(json.dumps(rows), encoding="utf-8")
            with patch.object(vd, "DESIGNED_VOICES_DIR", str(root)), \
                    patch.object(vd, "DESIGNED_VOICES_MANIFEST", str(manifest)), \
                    patch.object(vd, "CLONE_VOICES_DIR", str(root)), \
                    patch.object(vd, "CLONE_VOICES_MANIFEST", str(manifest)):
                for fn in (vd._delete_voice_design, vd._delete_clone_voice):
                    with self.assertRaises(HTTPException) as raised:
                        fn(voice_id)
                    self.assertEqual(404, raised.exception.status_code)


class AppErrorPreservationPropertyTests(unittest.TestCase):
    @example("error.task.gpu_busy", {"task": "lora training", "running": "audio"}, {"n": 1}, "Busy.")
    @given(
        key=st.sampled_from(["error.task.gpu_busy", "error.task.already_running", "error.task.admission_busy"]),
        values=st.dictionaries(_SAFE_LABEL, _SAFE_LABEL, max_size=3),
        data=st.dictionaries(_SAFE_LABEL, st.integers(-10, 10), max_size=3),
        detail=st.text(alphabet="abcdefghijklmnopqrstuvwxyz .", min_size=1, max_size=30),
    )
    def test_sound_candidate_busy_rewrite_preserves_every_apperror_field(self, key, values, data, detail):
        class DummyRequest:
            async def is_disconnected(self):
                return False

        original = core.AppError(400, detail, key=key, values=dict(values), data=dict(data))

        async def fail_busy(*_args, **_kwargs):
            raise original

        with patch.object(sound_design, "run_claimed_task_worker", side_effect=fail_busy):
            with self.assertRaises(core.AppError) as raised:
                asyncio.run(
                    sound_design._dispatch_sound_candidate(
                        DummyRequest(),
                        lambda _cancel: None,
                        busy_conflicts=True,
                    )
                )
        rewritten = raised.exception
        self.assertEqual(409, rewritten.status_code)
        self.assertEqual(detail, rewritten.detail)
        self.assertEqual(key, rewritten.message_key)
        self.assertEqual(values, rewritten.message_values)
        self.assertEqual(data, rewritten.data)
        self.assertEqual(400, original.status_code)


class DatasetJunctionPropertyTests(unittest.TestCase):
    def setUp(self):
        self.make_junction = JunctionMaker(self)

    @example("alpha", "beta")
    @given(target_name=_SAFE_LABEL, link_name=_SAFE_LABEL)
    def test_linked_dataset_delete_never_deletes_target_directory(self, target_name, link_name):
        if target_name == link_name:
            link_name = link_name + "x"
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            lora_dir = root / "lora"
            builder_dir = root / "builder"
            lora_target = lora_dir / target_name
            builder_target = builder_dir / target_name
            lora_target.mkdir(parents=True)
            builder_target.mkdir(parents=True)
            (lora_target / "metadata.jsonl").write_text('{"text":"hi"}\n', encoding="utf-8")
            (lora_target / "sample.wav").write_bytes(b"RIFFdata")
            (builder_target / "state.json").write_text('{"samples":[]}', encoding="utf-8")
            self.make_junction(lora_dir / link_name, lora_target)
            self.make_junction(builder_dir / link_name, builder_target)
            lora_before = get_files(lora_target)
            builder_before = get_files(builder_target)

            with patch_family((lora, pursena_lora_catalog), "LORA_DATASETS_DIR", str(lora_dir)), \
                    patch.object(dataset_builder, "DATASET_BUILDER_DIR", str(builder_dir)), \
                    patch_family((core, lora, pursena_lora_serving), "claim_gpu_task", return_value="owner") as claim, \
                    patch_family((lora, pursena_lora_serving), "release_gpu_task_claim"):
                with self.assertRaises(HTTPException) as lora_exc:
                    asyncio.run(lora.lora_delete_dataset(link_name))
                self.assertEqual(400, lora_exc.exception.status_code)

                with self.assertRaises(HTTPException) as builder_exc:
                    dataset_builder._dataset_builder_delete_sync(link_name)
                self.assertEqual(400, builder_exc.exception.status_code)
                claim.assert_not_called()

            self.assertEqual(lora_before, get_files(lora_target))
            self.assertEqual(builder_before, get_files(builder_target))


if __name__ == "__main__":
    unittest.main()
