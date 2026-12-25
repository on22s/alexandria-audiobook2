"""Regression and property tests for batch_train_lora safety (#4044, #4046, #4047)."""

from contextlib import redirect_stdout
import importlib.util
import io
import json
import math
import ntpath
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import wave
import zipfile

from hypothesis import example, given, strategies as st

from tests import hypothesis_profile  # noqa: F401 - activate the shared CI profile
from tests.test_support import assume_ample_free_disk, skip_unless_symlink, write_test_adapter


ROOT = Path(__file__).resolve().parents[2]
_SPEC = importlib.util.spec_from_file_location(
    "batch_train_lora_safety_target",
    ROOT / "tools" / "voice_lab" / "batch_train_lora.py",
)
assert _SPEC is not None and _SPEC.loader is not None
batch_train = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(batch_train)


def _make_pcm_wav_bytes() -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as audio:
        audio.setparams((1, 2, 24000, 0, "NONE", "not compressed"))
        audio.writeframes(b"\x01\x00" * 2400)
    return buf.getvalue()


def _write_zip(path: Path, members: dict[str, bytes | str]) -> Path:
    with zipfile.ZipFile(path, "w") as archive:
        for name, content in members.items():
            archive.writestr(name, content)
    return path


def _make_train_args(root: Path) -> SimpleNamespace:
    return SimpleNamespace(
        datasets_dir=str(root / "datasets"),
        models_dir=str(root / "models"),
        manifest=str(root / "models" / "manifest.json"),
        python=sys.executable,
        train_script="synthetic_trainer.py",
        max_epochs=2,
        lr=1e-6,
        lora_r=4,
        lora_alpha=8,
        grad_accum=1,
        language="english",
        target_loss=4.0,
        keep_datasets=False,
    )


def _run_train_one_with_raw_meta(
    root: Path,
    raw_meta: str,
    *,
    existing_output: bool = False,
    bypass_completed_check: bool = False,
):
    archive = _write_zip(
        root / "speaker.zip",
        {
            "metadata.jsonl": '{"audio_filepath":"clip.wav","text":"Synthetic sample."}\n',
            "clip.wav": b"synthetic-wav",
        },
    )
    args = _make_train_args(root)
    output = Path(args.models_dir) / "speaker_100"
    if existing_output:
        output.mkdir(parents=True)
        (output / "prior.txt").write_bytes(b"keep-existing")

    class FakeTrainerProcess:
        def __init__(self, command, **kwargs):
            write_test_adapter(output)
            (output / "training_meta.json").write_text(raw_meta, encoding="utf-8")
            self.stdout = io.StringIO("[EPOCH] 1/2 avg_loss=2.5000\n")
            self.returncode = 0

        def wait(self):
            return 0

        def poll(self):
            return 0

    logs = io.StringIO()
    with patch.object(batch_train.subprocess, "Popen", FakeTrainerProcess), redirect_stdout(logs):
        if bypass_completed_check:
            with patch.object(batch_train, "is_completed_adapter", return_value=True):
                result = batch_train.train_one(str(archive), "speaker", "speaker_100", args)
        else:
            result = batch_train.train_one(str(archive), "speaker", "speaker_100", args)
    return result, logs.getvalue(), output, Path(args.datasets_dir) / "speaker", archive


_SAFE_TOKEN = st.from_regex(r"[a-z][a-z0-9_]{0,8}", fullmatch=True).filter(
    lambda token: token not in {"train", "val", "metadata", "__macosx"}
)


class ExtractZipFlatteningSafetyTests(unittest.TestCase):
    """Tests for #4044: safe single-wrapper flattening and collision refusal."""

    def setUp(self):
        assume_ample_free_disk(self)

    def _assert_no_staging_leftovers(self, parent: Path) -> None:
        leftovers = [
            p.name for p in parent.iterdir()
            if p.name.startswith(".batch-dataset-")
        ]
        self.assertEqual([], leftovers)

    def test_top_level_file_collision_is_refused_without_overwriting_or_changing_destination(self):
        for top_name, nested_name in (("clip.wav", "clip.wav"), ("CLIP.wav", "clip.wav")):
            with self.subTest(top_name=top_name, nested_name=nested_name), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                dest = root / "dest"
                dest.mkdir()
                (dest / "prior.txt").write_bytes(b"prior")
                archive = _write_zip(
                    root / "colliding.zip",
                    {
                        top_name: b"from_top",
                        "sub/metadata.jsonl": '{"audio_filepath":"clip.wav","text":"hi"}\n',
                        f"sub/{nested_name}": b"from_sub",
                    },
                )
                with self.assertRaisesRegex(ValueError, rf"conflicts with root archive entries: {nested_name}"):
                    batch_train.extract_zip(str(archive), str(dest))
                self.assertEqual(["prior.txt"], [p.name for p in dest.iterdir()])
                self.assertEqual(b"prior", (dest / "prior.txt").read_bytes())
                self._assert_no_staging_leftovers(root)

    def test_top_level_directory_collision_is_refused_without_silent_nesting(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            dest = root / "dest"
            dest.mkdir()
            (dest / "prior.txt").write_bytes(b"prior")
            archive = _write_zip(
                root / "dir_collision.zip",
                {
                    "data/b.wav": b"from_top",
                    "sub/metadata.jsonl": '{"audio_filepath":"data/a.wav","text":"hi"}\n',
                    "sub/data/a.wav": b"from_sub",
                },
            )
            with self.assertRaisesRegex(ValueError, "conflicts with root archive entries: data"):
                batch_train.extract_zip(str(archive), str(dest))
            self.assertEqual(["prior.txt"], [p.name for p in dest.iterdir()])
            self.assertEqual(b"prior", (dest / "prior.txt").read_bytes())
            self._assert_no_staging_leftovers(root)

    def test_non_colliding_sibling_with_nested_dataset_is_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            dest = root / "dest"
            dest.mkdir()
            (dest / "prior.txt").write_bytes(b"prior")
            archive = _write_zip(
                root / "extra_sibling.zip",
                {
                    "extra.txt": b"extra",
                    "sub/metadata.jsonl": '{"audio_filepath":"clip.wav","text":"hi"}\n',
                    "sub/clip.wav": b"from_sub",
                },
            )
            with self.assertRaisesRegex(ValueError, "sole top-level archive entry"):
                batch_train.extract_zip(str(archive), str(dest))
            self.assertEqual(["prior.txt"], [p.name for p in dest.iterdir()])
            self.assertEqual(b"prior", (dest / "prior.txt").read_bytes())
            self._assert_no_staging_leftovers(root)

    def test_multiple_nested_dataset_directories_are_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            dest = root / "dest"
            archive = _write_zip(
                root / "multi_nested.zip",
                {
                    "sub1/metadata.jsonl": '{"audio_filepath":"a.wav","text":"one"}\n',
                    "sub1/a.wav": b"one",
                    "sub2/metadata.jsonl": '{"audio_filepath":"b.wav","text":"two"}\n',
                    "sub2/b.wav": b"two",
                },
            )
            with self.assertRaisesRegex(ValueError, "sole top-level archive entry"):
                batch_train.extract_zip(str(archive), str(dest))
            self.assertFalse(dest.exists())
            self._assert_no_staging_leftovers(root)

    def test_sole_wrapper_with_same_named_child_dir_or_file_flattens_cleanly(self):
        cases = (
            ("same-dir", "sub", "sub/a.wav", b"nested-dir-audio"),
            ("same-file", "sub", "sub", b"nested-file-bytes"),
            ("case-variant-dir", "SUB", "sub/a.wav", b"case-variant-audio"),
        )
        for label, wrapper, child_rel, payload in cases:
            with self.subTest(case=label), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                dest = root / "dest"
                meta = '{"audio_filepath":"sub/a.wav","text":"hello"}\n'
                archive = _write_zip(
                    root / f"{label}.zip",
                    {
                        f"{wrapper}/metadata.jsonl": meta,
                        f"{wrapper}/{child_rel}": payload,
                    },
                )
                batch_train.extract_zip(str(archive), str(dest))
                self.assertEqual(meta, (dest / "metadata.jsonl").read_text(encoding="utf-8"))
                self.assertEqual(payload, (dest / child_rel).read_bytes())
                self._assert_no_staging_leftovers(root)

    def test_macos_metadata_dir_beside_sole_wrapper_flattens_and_refuses_conflicts(self):
        with self.subTest(case="valid-macos-wrapper"), tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            dest = root / "dest"
            meta = '{"audio_filepath":"clip.wav","text":"hello"}\n'
            archive = _write_zip(
                root / "macos.zip",
                {
                    "__MACOSX/sub/._metadata.jsonl": b"appledouble",
                    "sub/metadata.jsonl": meta,
                    "sub/clip.wav": b"audio",
                    "sub/sub/extra.wav": b"self-named",
                },
            )
            batch_train.extract_zip(str(archive), str(dest))
            self.assertEqual(meta, (dest / "metadata.jsonl").read_text(encoding="utf-8"))
            self.assertEqual(b"audio", (dest / "clip.wav").read_bytes())
            self.assertEqual(b"self-named", (dest / "sub" / "extra.wav").read_bytes())
            self._assert_no_staging_leftovers(root)

        for nested_name in ("__MACOSX", "__macosx"):
            with self.subTest(case=f"collision-{nested_name}"), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                dest = root / "dest"
                dest.mkdir()
                (dest / "prior.txt").write_bytes(b"prior")
                archive = _write_zip(
                    root / "macos_conflict.zip",
                    {
                        "__MACOSX/._sub": b"appledouble",
                        "sub/metadata.jsonl": '{"audio_filepath":"clip.wav","text":"hello"}\n',
                        f"sub/{nested_name}/payload.txt": b"conflict",
                    },
                )
                with self.assertRaisesRegex(ValueError, rf"conflicts with root archive entries: {nested_name}"):
                    batch_train.extract_zip(str(archive), str(dest))
                self.assertEqual(["prior.txt"], [p.name for p in dest.iterdir()])
                self._assert_no_staging_leftovers(root)

        with self.subTest(case="macosx-file-is-not-ignored"), tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            dest = root / "dest"
            archive = _write_zip(
                root / "macosx_file.zip",
                {
                    "__MACOSX": b"not-a-directory",
                    "sub/metadata.jsonl": '{"audio_filepath":"clip.wav","text":"hello"}\n',
                    "sub/clip.wav": b"audio",
                },
            )
            with self.assertRaisesRegex(ValueError, "sole top-level archive entry"):
                batch_train.extract_zip(str(archive), str(dest))
            self.assertFalse(dest.exists())
            self._assert_no_staging_leftovers(root)

        with self.subTest(case="macosx-only-not-flattened"), tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            dest = root / "dest"
            archive = _write_zip(
                root / "macosx_only.zip",
                {"__MACOSX/metadata.jsonl": '{"audio_filepath":"clip.wav","text":"hello"}\n'},
            )
            batch_train.extract_zip(str(archive), str(dest))
            self.assertFalse((dest / "metadata.jsonl").exists())
            self.assertTrue((dest / "__MACOSX" / "metadata.jsonl").is_file())
            self._assert_no_staging_leftovers(root)

    def test_ds_store_file_beside_sole_wrapper_flattens_and_refuses_conflicts_or_dir(self):
        with self.subTest(case="valid-ds-store-wrapper"), tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            dest = root / "dest"
            meta = '{"audio_filepath":"clip.wav","text":"hello"}\n'
            ds_store = b"\x00\x00\x00\x01Bud1"
            archive = _write_zip(
                root / "ds_store.zip",
                {
                    ".DS_Store": ds_store,
                    "sub/metadata.jsonl": meta,
                    "sub/clip.wav": b"audio",
                },
            )
            batch_train.extract_zip(str(archive), str(dest))
            self.assertEqual(meta, (dest / "metadata.jsonl").read_text(encoding="utf-8"))
            self.assertEqual(b"audio", (dest / "clip.wav").read_bytes())
            self.assertEqual(ds_store, (dest / ".DS_Store").read_bytes())
            self._assert_no_staging_leftovers(root)

        with self.subTest(case="ds-store-at-root-and-inside"), tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            dest = root / "dest"
            meta = '{"audio_filepath":"clip.wav","text":"hello"}\n'
            archive = _write_zip(
                root / "ds_store_twice.zip",
                {".DS_Store": b"root", "sub/.DS_Store": b"nested",
                 "sub/metadata.jsonl": meta, "sub/clip.wav": b"audio"},
            )
            batch_train.extract_zip(str(archive), str(dest))
            self.assertEqual(meta, (dest / "metadata.jsonl").read_text(encoding="utf-8"))
            self.assertEqual(b"audio", (dest / "clip.wav").read_bytes())
            self.assertEqual(b"nested", (dest / ".DS_Store").read_bytes())
            self._assert_no_staging_leftovers(root)

        for nested_ds, expected_name in ((".DS_Store/x", r"\.DS_Store"), (".ds_store", r"\.ds_store")):
            with self.subTest(case=f"ds-store-collision-{nested_ds}"), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                dest = root / "dest"
                dest.mkdir()
                (dest / "prior.txt").write_bytes(b"prior")
                archive = _write_zip(
                    root / "ds_store_conflict.zip",
                    {
                        ".DS_Store": b"root",
                        "sub/metadata.jsonl": '{"audio_filepath":"clip.wav","text":"hello"}\n',
                        f"sub/{nested_ds}": b"nested",
                    },
                )
                with self.assertRaisesRegex(ValueError, rf"conflicts with root archive entries: {expected_name}"):
                    batch_train.extract_zip(str(archive), str(dest))
                self.assertEqual(["prior.txt"], [p.name for p in dest.iterdir()])
                self._assert_no_staging_leftovers(root)

        with self.subTest(case="ds-store-kept-when-other-conflict-fails"), tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            parent = root / "parent"
            staging = parent / "stage"
            (staging / "__MACOSX").mkdir(parents=True)
            (staging / ".DS_Store").write_bytes(b"root-ds")
            (staging / "sub" / "__MACOSX").mkdir(parents=True)
            (staging / "sub" / ".DS_Store").write_bytes(b"nested-ds")
            (staging / "sub" / "metadata.jsonl").write_text('{"audio_filepath":"clip.wav","text":"hi"}\n', encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "conflicts with root archive entries: __MACOSX"):
                batch_train._apply_nested_dataset_flattening(str(staging), str(parent))
            self.assertEqual(b"root-ds", (staging / ".DS_Store").read_bytes())
            self._assert_no_staging_leftovers(parent)

        with self.subTest(case="ds-store-dir-not-ignored"), tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            dest = root / "dest"
            archive = _write_zip(
                root / "ds_store_dir.zip",
                {
                    ".DS_Store/": b"",
                    "sub/metadata.jsonl": '{"audio_filepath":"clip.wav","text":"hello"}\n',
                    "sub/clip.wav": b"audio",
                },
            )
            with self.assertRaisesRegex(ValueError, "sole top-level archive entry"):
                batch_train.extract_zip(str(archive), str(dest))
            self.assertFalse(dest.exists())
            self._assert_no_staging_leftovers(root)

    @skip_unless_symlink
    def test_apply_nested_dataset_flattening_refuses_symlinks(self):
        with self.subTest(case="symlinked-nested-dir"), tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            parent = root / "parent"
            staging = parent / "stage"
            outside = root / "outside"
            staging.mkdir(parents=True)
            outside.mkdir()
            (outside / "metadata.jsonl").write_text('{"audio_filepath":"a.wav","text":"hi"}\n', encoding="utf-8")
            (outside / "a.wav").write_bytes(b"keep-outside")
            os.symlink(outside, staging / "sub")
            with self.assertRaisesRegex(ValueError, "symlink"):
                batch_train._apply_nested_dataset_flattening(str(staging), str(parent))
            self.assertEqual(b"keep-outside", (outside / "a.wav").read_bytes())
            self._assert_no_staging_leftovers(parent)

        with self.subTest(case="symlinked-macosx-dir"), tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            parent = root / "parent"
            staging = parent / "stage"
            outside = root / "outside"
            sub = staging / "sub"
            sub.mkdir(parents=True)
            outside.mkdir()
            os.symlink(outside, staging / "__MACOSX")
            (sub / "metadata.jsonl").write_text('{"audio_filepath":"a.wav","text":"hi"}\n', encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "sole top-level archive entry"):
                batch_train._apply_nested_dataset_flattening(str(staging), str(parent))
            self._assert_no_staging_leftovers(parent)

        with self.subTest(case="symlinked-ds-store"), tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            parent = root / "parent"
            staging = parent / "stage"
            outside_file = root / "outside.bin"
            sub = staging / "sub"
            sub.mkdir(parents=True)
            outside_file.write_bytes(b"x")
            os.symlink(outside_file, staging / ".DS_Store")
            (sub / "metadata.jsonl").write_text('{"audio_filepath":"a.wav","text":"hi"}\n', encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "sole top-level archive entry"):
                batch_train._apply_nested_dataset_flattening(str(staging), str(parent))
            self._assert_no_staging_leftovers(parent)

        with self.subTest(case="symlinked-nested-ds-store"), tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            parent = root / "parent"
            staging = parent / "stage"
            outside_file = root / "outside.bin"
            sub = staging / "sub"
            sub.mkdir(parents=True)
            outside_file.write_bytes(b"external-ds")
            (staging / ".DS_Store").write_bytes(b"root-ds")
            os.symlink(outside_file, sub / ".DS_Store")
            (sub / "metadata.jsonl").write_text('{"audio_filepath":"a.wav","text":"hi"}\n', encoding="utf-8")
            with self.assertRaisesRegex(ValueError, r"conflicts with root archive entries: \.DS_Store"):
                batch_train._apply_nested_dataset_flattening(str(staging), str(parent))
            self.assertEqual(b"root-ds", (staging / ".DS_Store").read_bytes())
            self.assertEqual(b"external-ds", outside_file.read_bytes())
            self._assert_no_staging_leftovers(parent)

        for label in ("symlinked-metadata", "dangling-metadata"):
            with self.subTest(case=label), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                parent = root / "parent"
                staging = parent / "stage"
                sub = staging / "sub"
                sub.mkdir(parents=True)
                target = root / ("ext.jsonl" if label == "symlinked-metadata" else "missing.jsonl")
                if label == "symlinked-metadata":
                    target.write_text("{}\n", encoding="utf-8")
                os.symlink(target, sub / "metadata.jsonl")
                with self.assertRaisesRegex(ValueError, "regular file"):
                    batch_train._apply_nested_dataset_flattening(str(staging), str(parent))
                self.assertFalse(os.path.lexists(staging / "metadata.jsonl"))
                self._assert_no_staging_leftovers(parent)

        with self.subTest(case="dangling-root-metadata"), tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            parent = root / "parent"
            staging = parent / "stage"
            sub = staging / "sub"
            sub.mkdir(parents=True)
            (sub / "metadata.jsonl").write_text("{}\n", encoding="utf-8")
            os.symlink(root / "missing-root.jsonl", staging / "metadata.jsonl")
            batch_train._apply_nested_dataset_flattening(str(staging), str(parent))
            self.assertTrue((sub / "metadata.jsonl").is_file())
            self.assertTrue(os.path.islink(staging / "metadata.jsonl"))
            self._assert_no_staging_leftovers(parent)

        with self.subTest(case="symlinked-moved-wrapper-cleanup"), tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            parent = root / "parent"
            staging = parent / "stage"
            outside = root / "outside"
            sub = staging / "sub"
            sub.mkdir(parents=True)
            outside.mkdir()
            (outside / "keep.txt").write_bytes(b"keep-outside")
            (sub / "metadata.jsonl").write_text('{"audio_filepath":"a.wav","text":"hi"}\n', encoding="utf-8")
            (sub / "a.wav").write_bytes(b"audio")

            def swap_to_symlink(src, dst):
                if ".batch-dataset-flatten-" in str(dst):
                    os.symlink(outside, dst)
                    raise OSError("synthetic symlink swap")
                return os.replace(src, dst)

            with patch.object(batch_train.os, "replace", side_effect=swap_to_symlink):
                with self.assertRaisesRegex(OSError, "synthetic symlink swap"):
                    batch_train._apply_nested_dataset_flattening(str(staging), str(parent))
            self.assertEqual(b"keep-outside", (outside / "keep.txt").read_bytes())
            self._assert_no_staging_leftovers(parent)

    def test_nested_metadata_directory_is_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            dest = root / "dest"
            dest.mkdir()
            (dest / "prior.txt").write_bytes(b"prior")
            archive = _write_zip(
                root / "dir_meta.zip",
                {
                    "sub/metadata.jsonl/": b"",
                    "sub/clip.wav": b"audio",
                },
            )
            with self.assertRaisesRegex(ValueError, "regular file"):
                batch_train.extract_zip(str(archive), str(dest))
            self.assertEqual(["prior.txt"], [p.name for p in dest.iterdir()])
            self._assert_no_staging_leftovers(root)

    def test_split_dataset_without_root_metadata_is_preserved_and_mixed_nested_refused(self):
        with self.subTest(case="valid-split"), tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            dest = root / "dest"
            train_meta = '{"audio_filepath":"train/clip.wav","text":"train"}\n'
            val_meta = '{"audio_filepath":"val/clip.wav","text":"val"}\n'
            archive = _write_zip(
                root / "split.zip",
                {
                    "train/metadata.jsonl": train_meta,
                    "train/clip.wav": b"train-audio",
                    "val/metadata.jsonl": val_meta,
                    "val/clip.wav": b"val-audio",
                },
            )
            batch_train.extract_zip(str(archive), str(dest))
            self.assertFalse((dest / "metadata.jsonl").exists())
            self.assertEqual(train_meta, (dest / "train" / "metadata.jsonl").read_text(encoding="utf-8"))
            self.assertEqual(val_meta, (dest / "val" / "metadata.jsonl").read_text(encoding="utf-8"))
            self._assert_no_staging_leftovers(root)

        with self.subTest(case="split-plus-colliding-nested"), tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            dest = root / "dest"
            archive = _write_zip(
                root / "split_plus_sub.zip",
                {
                    "train/metadata.jsonl": '{"audio_filepath":"clip.wav","text":"train"}\n',
                    "sub/metadata.jsonl": '{"audio_filepath":"clip.wav","text":"sub"}\n',
                    "sub/train/x.wav": b"x",
                },
            )
            with self.assertRaisesRegex(ValueError, "conflicts with root archive entries: train"):
                batch_train.extract_zip(str(archive), str(dest))
            self.assertFalse(dest.exists())
            self._assert_no_staging_leftovers(root)

        with self.subTest(case="split-plus-noncolliding-nested"), tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            dest = root / "dest"
            archive = _write_zip(
                root / "split_plus_disjoint_sub.zip",
                {
                    "train/metadata.jsonl": '{"audio_filepath":"clip.wav","text":"train"}\n',
                    "train/sub/x.wav": b"x",
                    "sub/metadata.jsonl": '{"audio_filepath":"clip.wav","text":"sub"}\n',
                    "sub/clip.wav": b"clip",
                },
            )
            with self.assertRaisesRegex(ValueError, "sole top-level archive entry"):
                batch_train.extract_zip(str(archive), str(dest))
            self.assertFalse(dest.exists())
            self._assert_no_staging_leftovers(root)

    def test_flatten_temp_wrapper_is_cleaned_up_when_item_replace_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            dest = root / "dest"
            dest.mkdir()
            (dest / "prior.txt").write_bytes(b"prior")
            archive = _write_zip(
                root / "wrapper.zip",
                {
                    "sub/metadata.jsonl": '{"audio_filepath":"clip.wav","text":"hi"}\n',
                    "sub/clip.wav": b"audio",
                },
            )
            real_replace = os.replace
            replace_calls = 0

            def fail_second_flatten_replace(src, dst):
                nonlocal replace_calls
                if ".batch-dataset-flatten-" in str(src):
                    replace_calls += 1
                    if replace_calls == 2:
                        raise OSError("synthetic move failure")
                return real_replace(src, dst)

            with patch.object(batch_train.os, "replace", side_effect=fail_second_flatten_replace):
                with self.assertRaisesRegex(OSError, "synthetic move failure"):
                    batch_train.extract_zip(str(archive), str(dest))
            self.assertEqual(["prior.txt"], [p.name for p in dest.iterdir()])
            self._assert_no_staging_leftovers(root)

    def test_flatten_temp_folder_stays_on_the_dataset_volume(self):
        """os.replace cannot cross filesystems, and the system temp folder is often another one."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            parent = root / "volume"
            archive = _write_zip(
                root / "wrapper.zip",
                {"sub/metadata.jsonl": '{"audio_filepath":"clip.wav","text":"hi"}\n', "sub/clip.wav": b"audio"},
            )
            real_replace = os.replace

            def refuse_other_volume(src, dst):
                for path in (src, dst):
                    self.assertTrue(Path(path).is_relative_to(parent), path)
                return real_replace(src, dst)

            with patch.object(batch_train.os, "replace", side_effect=refuse_other_volume):
                batch_train.extract_zip(str(archive), str(parent / "dest"))
            self.assertEqual(b"audio", (parent / "dest" / "clip.wav").read_bytes())

    def test_root_metadata_archive_with_nested_subdirectory_is_unchanged(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            dest = root / "dest"
            root_meta = '{"audio_filepath":"clip.wav","text":"root"}\n'
            sub_meta = '{"audio_filepath":"clip.wav","text":"sub"}\n'
            archive = _write_zip(
                root / "both.zip",
                {
                    "metadata.jsonl": root_meta,
                    "clip.wav": b"root-audio",
                    "sub/metadata.jsonl": sub_meta,
                    "sub/clip.wav": b"sub-audio",
                },
            )
            batch_train.extract_zip(str(archive), str(dest))
            self.assertEqual(root_meta, (dest / "metadata.jsonl").read_text(encoding="utf-8"))
            self.assertEqual(b"root-audio", (dest / "clip.wav").read_bytes())
            self.assertEqual(sub_meta, (dest / "sub" / "metadata.jsonl").read_text(encoding="utf-8"))
            self.assertEqual(b"sub-audio", (dest / "sub" / "clip.wav").read_bytes())

    def test_get_batch_archive_preflight_reports_nested_collision_cleanly(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            pcm = _make_pcm_wav_bytes()
            archive = _write_zip(
                root / "bad_nested.zip",
                {
                    "clip.wav": pcm,
                    "sub/metadata.jsonl": '{"audio_filepath":"clip.wav","text":"Hello."}\n',
                    "sub/clip.wav": pcm,
                },
            )
            report = batch_train.get_batch_archive_preflight([str(archive)])
            self.assertEqual([], report["datasets"])
            self.assertEqual(1, len(report["errors"]))
            self.assertEqual("bad_nested.zip", report["errors"][0]["archive"])
            self.assertIn("conflicts with root archive entries: clip.wav", report["errors"][0]["error"])


    def test_split_dataset_that_passes_preflight_also_trains(self):
        """Preflight and train_one must agree: a split ZIP without root metadata is one dataset."""
        pcm = _make_pcm_wav_bytes()
        train = {"train/metadata.jsonl": '{"audio_filepath":"train/a.wav","text":"One."}\n', "train/a.wav": pcm}
        val = {"val/metadata.jsonl": '{"audio_filepath":"val/v.wav","text":"Two."}\n', "val/v.wav": pcm}
        for label, members in (("train-first", {**train, **val}), ("val-first", {**val, **train}),
                               ("root-reference", {"ref.wav": pcm, **train, **val})):
            with self.subTest(case=label), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                archive = _write_zip(root / "speaker.zip", members)
                report = batch_train.get_batch_archive_preflight([str(archive)])
                self.assertEqual([], report["errors"])
                self.assertTrue(report["datasets"][0]["used_split"])
                args = _make_train_args(root)
                output = Path(args.models_dir) / "speaker_100"

                class FakeTrainer:
                    def __init__(self, command, *, target=output, **kwargs):
                        write_test_adapter(target)
                        self.stdout = io.StringIO("[EPOCH] 1/2 avg_loss=2.5000\n")
                        self.returncode = 0

                    def wait(self):
                        return 0

                    def poll(self):
                        return 0

                logs = io.StringIO()
                with patch.object(batch_train.subprocess, "Popen", FakeTrainer), redirect_stdout(logs):
                    result = batch_train.train_one(str(archive), "speaker", "speaker_100", args)
                self.assertIsNotNone(result, logs.getvalue())
                self.assertEqual(1, result["metadata_count"])


class BatchOutputPreflightRootGuardTests(unittest.TestCase):
    """Tests for #4046: ancestor walk must stop at missing root/unmounted drive."""

    def test_unmounted_windows_drive_terminates_and_reports_unwritable(self):
        real_exists = os.path.exists
        real_dirname = os.path.dirname
        real_abspath = os.path.abspath
        drive_dirname_calls = 0

        def fake_exists(path):
            if str(path).startswith("Z:\\"):
                return False
            return real_exists(path)

        def fake_dirname(path):
            nonlocal drive_dirname_calls
            if str(path).startswith("Z:\\"):
                drive_dirname_calls += 1
                if drive_dirname_calls > 20:
                    raise RuntimeError(f"infinite loop at {path!r}")
                return ntpath.dirname(str(path))
            return real_dirname(path)

        def fake_abspath(path):
            if str(path).startswith("Z:\\"):
                return str(path)
            return real_abspath(path)

        args = SimpleNamespace(
            datasets_dir="Z:\\ds",
            models_dir="Z:\\models",
            manifest="Z:\\models\\manifest.json",
            keep_datasets=False,
        )
        real_disk_usage = batch_train.shutil.disk_usage
        measured_paths = []

        def tracked_disk_usage(path):
            measured_paths.append(str(path))
            return real_disk_usage(path)

        with patch.object(batch_train.os.path, "exists", side_effect=fake_exists), \
             patch.object(batch_train.os.path, "dirname", side_effect=fake_dirname), \
             patch.object(batch_train.os.path, "abspath", side_effect=fake_abspath), \
             patch.object(batch_train.shutil, "disk_usage", side_effect=tracked_disk_usage):
            errors = batch_train.get_batch_output_preflight(args, [])

        self.assertLessEqual(drive_dirname_calls, 10)
        by_label = {row["archive"]: row["error"] for row in errors}
        self.assertEqual({"datasets", "models", "manifest"}, set(by_label))
        self.assertIn("Output path is not writable: Z:\\ds", by_label["datasets"])
        self.assertIn("Output path is not writable: Z:\\models", by_label["models"])
        self.assertIn("Output path is not writable: Z:\\models", by_label["manifest"])
        self.assertFalse(any(p.startswith("Z:\\") for p in measured_paths))

    def test_missing_root_reports_unwritable_even_when_isdir_would_return_true(self):
        real_dirname = os.path.dirname
        calls = 0

        def bounded_dirname(path):
            nonlocal calls
            calls += 1
            if calls > 100:
                raise RuntimeError(f"infinite loop at {path!r}")
            return real_dirname(path)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            args = SimpleNamespace(
                datasets_dir=str(root / "datasets"),
                models_dir=str(root / "models"),
                manifest=str(root / "models" / "manifest.json"),
                keep_datasets=False,
            )
            with patch.object(batch_train.os.path, "exists", return_value=False), \
                 patch.object(batch_train.os.path, "dirname", side_effect=bounded_dirname), \
                 patch.object(batch_train.os.path, "isdir", return_value=True), \
                 patch.object(batch_train.os, "access", return_value=True), \
                 patch.object(batch_train.shutil, "disk_usage", side_effect=AssertionError("must not call disk_usage")):
                errors = batch_train.get_batch_output_preflight(args, [])

            self.assertEqual(
                {"datasets", "models", "manifest", "scratch"},
                {row["archive"] for row in errors},
            )
            for row in errors:
                self.assertIn("Output path is not writable:", row["error"])

    def test_file_ancestor_reports_unwritable_and_valid_nested_paths_pass(self):
        assume_ample_free_disk(self)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            obstacle = root / "blocker"
            obstacle.write_bytes(b"file")
            bad_args = SimpleNamespace(
                datasets_dir=str(obstacle / "datasets"),
                models_dir=str(root / "models"),
                manifest=str(root / "models" / "manifest.json"),
                keep_datasets=False,
            )
            errors = batch_train.get_batch_output_preflight(bad_args, [])
            self.assertEqual(["datasets"], [row["archive"] for row in errors])
            self.assertIn("Output path is not writable:", errors[0]["error"])

            good_args = SimpleNamespace(
                datasets_dir=str(root / "nested" / "datasets"),
                models_dir=str(root / "nested" / "models"),
                manifest=str(root / "nested" / "models" / "manifest.json"),
                keep_datasets=False,
            )
            self.assertEqual([], batch_train.get_batch_output_preflight(good_args, []))
            self.assertFalse((root / "nested").exists())


class TrainOneMetadataValidationTests(unittest.TestCase):
    """Tests for #4047: strict finite-number and JSON validation in train_one."""

    def setUp(self):
        assume_ample_free_disk(self)

    def test_rejects_boolean_non_finite_and_overflow_best_loss(self):
        huge_int = "1" + "0" * 400
        bad_payloads = (
            ("bool-true", '{"num_samples": 1, "best_loss": true, "final_loss": 2.5}'),
            ("bool-false", '{"num_samples": 1, "best_loss": false, "final_loss": 2.5}'),
            ("nan", '{"num_samples": 1, "best_loss": NaN, "final_loss": 2.5}'),
            ("inf", '{"num_samples": 1, "best_loss": Infinity, "final_loss": 2.5}'),
            ("neg-inf", '{"num_samples": 1, "best_loss": -Infinity, "final_loss": 2.5}'),
            ("overflow-float", '{"num_samples": 1, "best_loss": 1e309, "final_loss": 2.5}'),
            ("neg-overflow-float", '{"num_samples": 1, "best_loss": -1e309, "final_loss": 2.5}'),
            ("huge-int", f'{{"num_samples": 1, "best_loss": {huge_int}, "final_loss": 2.5}}'),
            ("string", '{"num_samples": 1, "best_loss": "2.5", "final_loss": 2.5}'),
            ("null-best", '{"num_samples": 1, "best_loss": null, "final_loss": 2.5}'),
            ("missing-both", '{"num_samples": 1}'),
        )
        for label, raw_meta in bad_payloads:
            with self.subTest(case=label), tempfile.TemporaryDirectory() as tmp:
                result, logs, output, dataset_dir, archive = _run_train_one_with_raw_meta(
                    Path(tmp), raw_meta
                )
                self.assertIsNone(result, logs)
                self.assertIn("ERROR invalid training metadata", logs)
                self.assertFalse(output.exists())
                self.assertFalse(dataset_dir.exists())
                self.assertTrue(archive.exists())

    def test_rejects_boolean_non_finite_and_invalid_final_loss(self):
        huge_int = "1" + "0" * 400
        bad_payloads = (
            ("final-bool-true", '{"num_samples": 1, "best_loss": 2.5, "final_loss": true}'),
            ("final-bool-false", '{"num_samples": 1, "best_loss": 2.5, "final_loss": false}'),
            ("final-nan", '{"num_samples": 1, "best_loss": 2.5, "final_loss": NaN}'),
            ("final-inf", '{"num_samples": 1, "best_loss": 2.5, "final_loss": Infinity}'),
            ("final-neg-inf", '{"num_samples": 1, "best_loss": 2.5, "final_loss": -Infinity}'),
            ("final-1e309", '{"num_samples": 1, "best_loss": 2.5, "final_loss": 1e309}'),
            ("final-huge-int", f'{{"num_samples": 1, "best_loss": 2.5, "final_loss": {huge_int}}}'),
            ("final-string", '{"num_samples": 1, "best_loss": 2.5, "final_loss": "2.5"}'),
            ("fallback-bool", '{"num_samples": 1, "final_loss": true}'),
            ("fallback-nan", '{"num_samples": 1, "final_loss": NaN}'),
            ("fallback-1e309", '{"num_samples": 1, "final_loss": 1e309}'),
        )
        for label, raw_meta in bad_payloads:
            with self.subTest(case=label), tempfile.TemporaryDirectory() as tmp:
                result, logs, output, dataset_dir, _archive = _run_train_one_with_raw_meta(
                    Path(tmp), raw_meta
                )
                self.assertIsNone(result, logs)
                self.assertIn("ERROR invalid training metadata", logs)
                self.assertFalse(output.exists())
                self.assertFalse(dataset_dir.exists())

    def test_rejects_non_finite_constants_and_overflow_floats_in_other_metadata_fields(self):
        for label, raw_meta in (
            ("extra-nan", '{"num_samples": 1, "best_loss": 2.5, "final_loss": 2.6, "extra": NaN}'),
            ("extra-inf", '{"num_samples": 1, "best_loss": 2.5, "final_loss": 2.6, "extra": Infinity}'),
            ("extra-1e309", '{"num_samples": 1, "best_loss": 2.5, "final_loss": 2.6, "extra": 1e309}'),
        ):
            with self.subTest(case=label), tempfile.TemporaryDirectory() as tmp:
                result, logs, output, _dataset_dir, _archive = _run_train_one_with_raw_meta(
                    Path(tmp), raw_meta
                )
                self.assertIsNone(result, logs)
                self.assertIn("ERROR invalid training metadata", logs)
                self.assertFalse(output.exists())

    def test_rejects_deeply_nested_training_meta_recursion_error_cleanly(self):
        nested = '{"a":' * 2000 + "1" + "}" * 2000
        for bypass in (False, True):
            for existing in (False, True):
                with self.subTest(bypass=bypass, existing=existing), tempfile.TemporaryDirectory() as tmp:
                    result, logs, output, dataset_dir, _archive = _run_train_one_with_raw_meta(
                        Path(tmp),
                        nested,
                        existing_output=existing,
                        bypass_completed_check=bypass,
                    )
                    self.assertIsNone(result, logs)
                    self.assertEqual(existing, output.exists())
                    if existing:
                        self.assertEqual(b"keep-existing", (output / "prior.txt").read_bytes())
                    self.assertFalse(dataset_dir.exists())

    def test_rejects_non_object_json_when_completed_check_is_bypassed(self):
        with tempfile.TemporaryDirectory() as tmp:
            result, logs, output, _dataset_dir, _archive = _run_train_one_with_raw_meta(
                Path(tmp),
                "[1, 2, 3]",
                bypass_completed_check=True,
            )
            self.assertIsNone(result, logs)
            self.assertIn("ERROR invalid training metadata", logs)
            self.assertFalse(output.exists())

    def test_is_finite_number_guard_still_rejects_non_finite_values_from_loaded_dict(self):
        for label, loaded in (
            ("best-nan", {"num_samples": 1, "best_loss": float("nan"), "final_loss": 2.5}),
            ("final-inf", {"num_samples": 1, "best_loss": 2.5, "final_loss": float("inf")}),
        ):
            with self.subTest(case=label), tempfile.TemporaryDirectory() as tmp:
                with patch.object(batch_train.json, "load", return_value=loaded):
                    result, logs, output, _dataset_dir, _archive = _run_train_one_with_raw_meta(
                        Path(tmp),
                        '{"num_samples": 1, "best_loss": 2.5}',
                        bypass_completed_check=True,
                    )
                self.assertIsNone(result, logs)
                self.assertIn("ERROR invalid training metadata", logs)
                self.assertFalse(output.exists())

    def test_accepts_valid_finite_int_and_float_losses(self):
        cases = (
            ("floats", '{"num_samples": 2, "best_loss": 2.5, "final_loss": 2.75}', 2.5, 2.75),
            ("zero-ints", '{"num_samples": 2, "best_loss": 0, "final_loss": 0}', 0, 0),
            ("no-final", '{"num_samples": 2, "best_loss": 3.25}', 3.25, None),
            ("null-final", '{"num_samples": 2, "best_loss": 3.25, "final_loss": null}', 3.25, None),
            ("fallback-final", '{"num_samples": 2, "final_loss": 3.5}', 3.5, 3.5),
        )
        for label, raw_meta, expected_best, expected_final in cases:
            with self.subTest(case=label), tempfile.TemporaryDirectory() as tmp:
                result, logs, output, dataset_dir, _archive = _run_train_one_with_raw_meta(
                    Path(tmp), raw_meta
                )
                self.assertIsNotNone(result, logs)
                self.assertEqual(expected_best, result["best_loss"])
                self.assertIs(type(expected_best), type(result["best_loss"]))
                self.assertEqual(expected_final, result["final_loss"])
                self.assertTrue(output.is_dir())
                self.assertFalse(dataset_dir.exists())


class BatchTrainLoraSafetyProperties(unittest.TestCase):
    """Hypothesis properties for #4044, #4046, and #4047."""

    def setUp(self):
        assume_ample_free_disk(self)

    def test_module_properties_use_shared_hypothesis_profile(self):
        configured = hypothesis_profile.given_test_settings(sys.modules[__name__])
        self.assertEqual(4, len(configured), sorted(configured))
        for name, active in configured.items():
            self.assertIs(hypothesis_profile.ACTIVE_SETTINGS, active, name)

    @given(
        wrapper=_SAFE_TOKEN,
        children=st.dictionaries(
            _SAFE_TOKEN.map(lambda name: f"{name}.wav"),
            st.binary(min_size=1, max_size=32),
            min_size=1,
            max_size=4,
        ),
        include_self_named=st.booleans(),
        include_macosx=st.booleans(),
        include_ds_store=st.booleans(),
    )
    @example(
        wrapper="sub", children={"a.wav": b"from_sub"},
        include_self_named=True, include_macosx=False, include_ds_store=False,
    )
    @example(
        wrapper="sub", children={"clip.wav": b"audio"},
        include_self_named=True, include_macosx=True, include_ds_store=True,
    )
    def test_property_sole_wrapper_flattens_every_member_verbatim(
        self, wrapper, children, include_self_named, include_macosx, include_ds_store
    ):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            dest = root / "dest"
            meta = '{"audio_filepath":"clip.wav","text":"synthetic"}\n'
            members: dict[str, bytes | str] = {f"{wrapper}/metadata.jsonl": meta}
            for child_name, data in children.items():
                members[f"{wrapper}/{child_name}"] = data
            if include_self_named:
                members[f"{wrapper}/{wrapper}/inner.wav"] = b"self-named-child"
            if include_macosx:
                members[f"__MACOSX/{wrapper}/._metadata.jsonl"] = b"appledouble"
            if include_ds_store:
                members[".DS_Store"] = b"\x00\x00\x00\x01Bud1"
            archive = _write_zip(root / "dataset.zip", members)

            batch_train.extract_zip(str(archive), str(dest))

            self.assertEqual(meta, (dest / "metadata.jsonl").read_text(encoding="utf-8"))
            for child_name, data in children.items():
                self.assertEqual(data, (dest / child_name).read_bytes())
            if include_self_named:
                self.assertEqual(b"self-named-child", (dest / wrapper / "inner.wav").read_bytes())
            if include_ds_store:
                self.assertEqual(b"\x00\x00\x00\x01Bud1", (dest / ".DS_Store").read_bytes())
            leftovers = [p.name for p in root.iterdir() if p.name.startswith(".batch-dataset-")]
            self.assertEqual([], leftovers)

    @given(
        wrapper=_SAFE_TOKEN,
        sibling=_SAFE_TOKEN,
        collide_kind=st.sampled_from(("file", "dir", "disjoint")),
    )
    @example(wrapper="sub", sibling="clip", collide_kind="file")
    @example(wrapper="sub", sibling="data", collide_kind="dir")
    @example(wrapper="sub", sibling="extra", collide_kind="disjoint")
    def test_property_mixed_top_level_and_nested_dataset_always_refused(
        self, wrapper, sibling, collide_kind
    ):
        if wrapper.casefold() == sibling.casefold():
            sibling = sibling + "_other"
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            dest = root / "dest"
            dest.mkdir()
            (dest / "keep.txt").write_bytes(b"keep")
            members: dict[str, bytes | str] = {
                f"{wrapper}/metadata.jsonl": '{"audio_filepath":"a.wav","text":"synthetic"}\n',
            }
            if collide_kind == "file":
                members[f"{sibling}.wav"] = b"top"
                members[f"{wrapper}/{sibling}.wav"] = b"nested"
            elif collide_kind == "dir":
                members[f"{sibling}/b.wav"] = b"top"
                members[f"{wrapper}/{sibling}/a.wav"] = b"nested"
            else:
                members[f"{sibling}.txt"] = b"top"
                members[f"{wrapper}/clip.wav"] = b"nested"
            archive = _write_zip(root / "ambiguous.zip", members)

            with self.assertRaises(ValueError):
                batch_train.extract_zip(str(archive), str(dest))
            self.assertEqual(["keep.txt"], [p.name for p in dest.iterdir()])
            self.assertEqual(b"keep", (dest / "keep.txt").read_bytes())
            leftovers = [p.name for p in root.iterdir() if p.name.startswith(".batch-dataset-")]
            self.assertEqual([], leftovers)

    @given(
        drive=st.sampled_from("DEFGHIJKLMNOPQRSTUVWXYZ"),
        parts=st.lists(_SAFE_TOKEN, min_size=0, max_size=5),
    )
    @example(drive="Z", parts=["ds"])
    @example(drive="Z", parts=[])
    def test_property_unmounted_drive_preflight_always_terminates_boundedly(self, drive, parts):
        prefix = f"{drive}:\\"
        target = prefix + "\\".join(parts)
        manifest = target + ("manifest.json" if target.endswith("\\") else "\\manifest.json")
        real_exists = os.path.exists
        real_dirname = os.path.dirname
        real_abspath = os.path.abspath
        calls = 0
        limit = (len(parts) + 3) * 4

        def fake_exists(path):
            if str(path).startswith(prefix):
                return False
            return real_exists(path)

        def fake_dirname(path):
            nonlocal calls
            if str(path).startswith(prefix):
                calls += 1
                if calls > limit:
                    raise RuntimeError(f"exceeded {limit} dirname calls at {path!r}")
                return ntpath.dirname(str(path))
            return real_dirname(path)

        def fake_abspath(path):
            if str(path).startswith(prefix):
                return str(path)
            return real_abspath(path)

        args = SimpleNamespace(
            datasets_dir=target,
            models_dir=target,
            manifest=manifest,
            keep_datasets=False,
        )
        with patch.object(batch_train.os.path, "exists", side_effect=fake_exists), \
             patch.object(batch_train.os.path, "dirname", side_effect=fake_dirname), \
             patch.object(batch_train.os.path, "abspath", side_effect=fake_abspath):
            errors = batch_train.get_batch_output_preflight(args, [])

        self.assertLessEqual(calls, limit)
        by_label = {row["archive"]: row["error"] for row in errors}
        self.assertEqual({"datasets", "models", "manifest"}, set(by_label))
        for label in ("datasets", "models", "manifest"):
            self.assertIn("Output path is not writable:", by_label[label])

    @given(
        best=st.one_of(
            st.booleans(),
            st.floats(allow_nan=True, allow_infinity=True),
            st.integers(-10**12, 10**12),
            st.text(max_size=8),
            st.none(),
        ),
        final=st.one_of(
            st.booleans(),
            st.floats(allow_nan=True, allow_infinity=True),
            st.integers(-10**12, 10**12),
            st.text(max_size=8),
            st.none(),
        ),
    )
    @example(best=True, final=float("nan"))
    @example(best=False, final=1.0)
    @example(best=float("inf"), final=1.0)
    @example(best=1.5, final=True)
    @example(best=1.5, final=float("nan"))
    @example(best=1.5, final=None)
    @example(best=1.5, final=1.25)
    def test_property_train_one_loss_admission_matches_finite_number_oracle(self, best, final):
        expected_ok = (
            type(best) in (int, float)
            and math.isfinite(best)
            and (final is None or (type(final) in (int, float) and math.isfinite(final)))
        )
        raw_meta = json.dumps(
            {"num_samples": 1, "best_loss": best, "final_loss": final},
            allow_nan=True,
        )
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            archive = _write_zip(
                root / "speaker.zip",
                {
                    "metadata.jsonl": '{"audio_filepath":"clip.wav","text":"Synthetic sample."}\n',
                    "clip.wav": b"wav",
                },
            )
            args = _make_train_args(root)
            output = Path(args.models_dir) / "speaker_100"

            class LightweightTrainer:
                def __init__(self, command, **kwargs):
                    output.mkdir(parents=True, exist_ok=True)
                    (output / "training_meta.json").write_text(raw_meta, encoding="utf-8")
                    self.stdout = io.StringIO("[EPOCH] 1/2 avg_loss=2.5000\n")
                    self.returncode = 0

                def wait(self):
                    return 0

                def poll(self):
                    return 0

            with patch.object(batch_train.subprocess, "Popen", LightweightTrainer), \
                 patch.object(batch_train, "is_completed_adapter", return_value=True), \
                 redirect_stdout(io.StringIO()):
                result = batch_train.train_one(str(archive), "speaker", "speaker_100", args)

            if expected_ok:
                self.assertIsNotNone(result)
                self.assertEqual(best, result["best_loss"])
                self.assertIs(type(best), type(result["best_loss"]))
                self.assertEqual(final, result["final_loss"])
                if final is not None:
                    self.assertIs(type(final), type(result["final_loss"]))
            else:
                self.assertIsNone(result)
                self.assertFalse(output.exists())


if __name__ == "__main__":
    unittest.main()
