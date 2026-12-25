"""Build an unlabeled listening package and a separate concealed key."""
import argparse
import json
import os
import random
import secrets
import shutil
import statistics
import string
import sys

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
APP = os.path.join(REPO, "app")
sys.path.insert(0, APP)

from experiments.private_data_guard import (
    ensure_private_output_path, get_private_output_path, is_counts_only_summary,
)
from experiments.provenance import file_sha256, provenance

RATING_FIELDS = (
    "delivery", "emotional_fit", "voice_distinction", "intelligibility",
    "defects", "preference",
)
SAMPLE_RATING_FIELDS = RATING_FIELDS[:-1]
PUBLIC_PROVENANCE_GIT_KEYS = (
    "commit", "dirty", "source_state", "harness_sha256", "harness_sha256_scheme",
)


class ListeningPackageError(RuntimeError):
    """The source arms cannot support a blinded listening package."""


from experiments.instruct_listening import identical_arms

SCENE_ARMS = ("line", "scene", "wrong_scene")
# The legacy package is four instruction sets, one casting set and three
# controls; a scene package's size follows from its sources instead.
LEGACY_SET_COUNT = 8


def _load_document(path, expected_script=None):
    try:
        with open(path, encoding="utf-8") as handle:
            doc = json.load(handle)
    except (OSError, ValueError) as exc:
        raise ListeningPackageError(f"cannot read {path}: {exc}") from exc
    if not isinstance(doc, dict):
        raise ListeningPackageError(f"{path} root must be an object")
    if is_counts_only_summary(doc):
        raise ListeningPackageError(
            f"{path} holds counts only without private rows; supply a local private copy"
        )
    provenance = doc.get("provenance")
    if not isinstance(provenance, dict):
        raise ListeningPackageError(f"{path} has no provenance")
    if expected_script and provenance.get("script") != expected_script:
        raise ListeningPackageError(
            f"{path} came from {provenance.get('script')!r}, expected "
            f"{expected_script!r}")
    git = provenance.get("git")
    if not isinstance(git, dict):
        raise ListeningPackageError(f"{path} provenance.git must be an object")
    if not isinstance(git.get("harness_sha256"), str) or \
            len(git["harness_sha256"]) != 64:
        raise ListeningPackageError(f"{path} has no harness fingerprint")
    return doc


def _validate_wav(path):
    from experiments.generation import _check_riff_completeness
    try:
        import soundfile as sf
        info = sf.info(path)
        if not info.frames or not info.samplerate or not info.channels:
            raise ListeningPackageError(f"WAV has no usable audio: {path}")
        with sf.SoundFile(path) as handle:
            while handle.read(65536).size:
                pass
        _check_riff_completeness(path, "listening", "blind package")
    except ListeningPackageError:
        raise
    except Exception as exc:
        raise ListeningPackageError(
            f"cannot fully decode WAV {path}: {exc}") from exc


def _resolve_file(path):
    if not isinstance(path, str):
        raise ListeningPackageError("source WAV path must be a string")
    resolved = os.path.realpath(
        path if os.path.isabs(path) else os.path.join(REPO, path))
    repo = os.path.realpath(REPO)
    if os.path.commonpath((repo, resolved)) != repo:
        raise ListeningPackageError(f"source WAV escapes repository: {path}")
    if not os.path.isfile(resolved):
        raise ListeningPackageError(f"source WAV does not exist: {path}")
    return resolved


def _resolve_source(path):
    resolved = _resolve_file(path)
    _validate_wav(resolved)
    return resolved


def _source_groups(instruction_doc, casting_doc, control_doc):
    if instruction_doc.get("status") != "complete" or not \
            instruction_doc.get("all_arms_rendered"):
        raise ListeningPackageError("instruction source is incomplete")
    comparisons = instruction_doc.get("comparisons")
    if not isinstance(comparisons, list) or not comparisons:
        raise ListeningPackageError("instruction source has no comparisons")
    groups = []
    for index, comparison in enumerate(comparisons):
        if not isinstance(comparison, dict):
            raise ListeningPackageError("scene comparison must be an object")
        files = comparison.get("arm_files")
        if set(files or {}) != {"none", "per_char", "per_line"}:
            raise ListeningPackageError(
                f"instruction comparison {index} has wrong arms")
        # Two arms that are the same bytes cannot be compared by a listener.
        # The 2026-08-22 package carried four such sets and a person rated
        # them; the source now records this, and the package refuses it.
        hollow = identical_arms({arm: os.path.join(REPO, path)
                                 for arm, path in files.items()})
        if hollow:
            raise ListeningPackageError(
                f"instruction comparison {index} has identical renders for {hollow}")
        groups.append({"kind": "instruction_delivery",
                       "source_id": f"instruction_{index:02d}",
                       "arms": dict(files)})

    if casting_doc.get("status") != "complete" or not \
            casting_doc.get("published"):
        raise ListeningPackageError("casting source is incomplete")
    casting_arms = casting_doc.get("arms") or {}
    if set(casting_arms) != {"current", "scene_aware"}:
        raise ListeningPackageError("casting source has wrong arms")
    expected_lines = list(range(casting_doc.get("lines", -1)))
    if any(arm.get("lines") != expected_lines for arm in casting_arms.values()):
        raise ListeningPackageError("casting arms do not contain identical lines")
    groups.append({"kind": "casting", "source_id": "casting_00",
                   "arms": {name: value.get("path")
                            for name, value in casting_arms.items()}})
    return groups + _control_groups(control_doc)


def _scene_source_groups(scene_doc, control_doc):
    """Scene-context comparisons, followed by the same positive controls."""
    if scene_doc.get("status") != "complete" or scene_doc.get("published") is not True:
        raise ListeningPackageError("scene-context source is incomplete")
    comparisons = scene_doc.get("comparisons")
    if not isinstance(comparisons, list) or not comparisons:
        raise ListeningPackageError("scene-context source has no comparisons")
    groups = []
    for index, comparison in enumerate(comparisons):
        if not isinstance(comparison, dict):
            raise ListeningPackageError("scene comparison must be an object")
        files = comparison.get("arm_files")
        if not isinstance(files, dict) or set(files) != set(SCENE_ARMS):
            raise ListeningPackageError(
                f"scene-context comparison {index} has wrong arms")
        from experiments.scene_context_listening import get_content_regressions
        if (comparison.get("content_regressions")
                or get_content_regressions(comparison.get("wer"))):
            raise ListeningPackageError(
                f"scene-context comparison {index} failed its WER gate")
        hashes = comparison.get("arm_sha256")
        if (not isinstance(hashes, dict) or set(hashes) != set(SCENE_ARMS)
                or any(file_sha256(_resolve_source(path)) != hashes[arm]
                       for arm, path in files.items())):
            raise ListeningPackageError(
                f"scene-context comparison {index} audio hash changed or missing")
        hollow = identical_arms({arm: os.path.join(REPO, path)
                                 for arm, path in files.items()})
        if hollow:
            raise ListeningPackageError(
                f"scene-context comparison {index} has identical renders for {hollow}")
        groups.append({"kind": "scene_context",
                       "source_id": f"scene_{index:02d}", "arms": dict(files),
                       "arm_sha256": dict(hashes)})
    return groups + _control_groups(control_doc)


def _control_groups(control_doc):
    groups = []
    rows = control_doc.get("rows")
    if not isinstance(rows, list) or not rows:
        raise ListeningPackageError("positive-control source has no rows")
    for index, row in enumerate(rows):
        controls = row.get("instruction_controls") or {}
        if not row.get("duration_order_control_passes") or \
                not {"very_slow", "very_fast"} <= set(controls):
            raise ListeningPackageError(
                f"positive control {index} did not pass")
        arms = {}
        for name in ("very_slow", "very_fast"):
            item = controls[name]
            source = _resolve_source(item.get("file", ""))
            if file_sha256(source) != item.get("sha256"):
                raise ListeningPackageError(
                    f"positive control {index} {name} hash changed")
            arms[name] = item["file"]
        groups.append({"kind": "positive_control",
                       "source_id": f"control_{index:02d}", "arms": arms})
    return groups


def _validate_output_paths(package_dir, public_path, key_path):
    from pathlib import Path
    paths = [Path(os.path.realpath(path)) for path in (package_dir, public_path, key_path)]
    if len(set(os.path.normcase(str(path)) for path in paths)) != 3:
        raise ListeningPackageError("package and manifest output paths must be distinct")
    if any(paths[i].is_relative_to(paths[j]) for i in range(3)
           for j in range(3) if i != j):
        raise ListeningPackageError("package and manifest outputs must not contain one another")
    for path in (package_dir, public_path, key_path):
        if os.path.lexists(path):
            raise ListeningPackageError(f"refusing to overwrite existing {path}")


def build_package(instruction_path, casting_path, control_path, package_dir,
                  public_path, key_path, seed):
    """Create the package once; refuse overwrite and return both manifests."""
    _validate_output_paths(package_dir, public_path, key_path)
    instruction = _load_document(
        instruction_path, "instruct_listening.py")
    casting = _load_document(casting_path, "casting_ab_audio.py")
    controls = _load_document(control_path, "seed_instruction_controls.py")
    groups = _source_groups(instruction, casting, controls)
    return _write_package(
        groups, (instruction_path, casting_path, control_path), package_dir,
        public_path, key_path, seed,
        ["No human ratings are included; this artifact only prepares it.",
         "Non-prose remedies are absent because Stage 5 stopped at its gate."])


def build_scene_package(scene_path, control_path, package_dir, public_path,
                        key_path, seed):
    """The scene-context package: same blinding, key and controls."""
    _validate_output_paths(package_dir, public_path, key_path)
    for path in (scene_path, control_path):
        _resolve_file(path)
    scene = _load_document(scene_path, "scene_context_listening.py")
    controls = _load_document(control_path, "seed_instruction_controls.py")
    groups = _scene_source_groups(scene, controls)
    return _write_package(
        groups, (scene_path, control_path), package_dir, public_path,
        key_path, seed,
        ["No human ratings are included; this artifact only prepares it."])


def get_scene_set_count(scene_path, control_path):
    """How many sets a scene package built from these sources must hold."""
    scene = _load_document(scene_path, "scene_context_listening.py")
    controls = _load_document(control_path, "seed_instruction_controls.py")
    comparisons, rows = scene.get("comparisons"), controls.get("rows")
    if (not isinstance(comparisons, list) or not 1 <= len(comparisons) <= 32
            or not isinstance(rows, list) or not rows):
        raise ListeningPackageError("scene source inventory is missing or invalid")
    # Analysis uses the copied package audio; original WAVs need not remain.
    # validate_package still binds these source JSON bytes to its saved hashes.
    return len(comparisons) + len(rows)


def _write_package(groups, source_paths, package_dir, public_path, key_path,
                   seed, limitations):
    temporary = package_dir + ".building"
    if os.path.exists(temporary):
        raise ListeningPackageError(
            f"stale temporary package exists: {temporary}")
    os.makedirs(temporary)
    if seed is None:
        seed = secrets.randbits(128)
    rng = random.Random(seed)
    public_sets, key_sets = [], []
    try:
        for index, group in enumerate(groups):
            ordered = list(group["arms"].items())
            rng.shuffle(ordered)
            samples, mapping = [], {}
            for sample_index, (arm, source_path) in enumerate(ordered):
                source = _resolve_source(source_path)
                letter = string.ascii_uppercase[sample_index]
                filename = f"set_{index:02d}_{letter}.wav"
                destination = os.path.join(temporary, filename)
                shutil.copy2(source, destination)
                _validate_wav(destination)
                expected = group.get("arm_sha256", {}).get(arm)
                if expected is not None and (file_sha256(destination) != expected
                                             or file_sha256(source) != expected):
                    raise ListeningPackageError("scene audio changed while packaging")
                samples.append({"file": filename,
                                "sha256": file_sha256(destination)})
                mapping[filename] = {"arm": arm,
                                     "source_sha256": file_sha256(source)}
            public_sets.append({"id": f"set_{index:02d}",
                                "kind": group["kind"], "samples": samples,
                                "rating_fields": list(RATING_FIELDS)})
            key_sets.append({"id": f"set_{index:02d}",
                             "source_id": group["source_id"],
                             "mapping": mapping})
        os.rename(temporary, package_dir)
    except Exception:
        if os.path.isdir(temporary):
            shutil.rmtree(temporary)
        raise

    from utils import atomic_json_write
    try:
        full_provenance = provenance(
            __file__, None,
            source_artifacts={
                os.path.relpath(path, REPO): file_sha256(path)
                for path in source_paths},
            randomization_seed=seed)
        public_provenance = dict(full_provenance)
        # The seed reconstructs arm-to-letter assignments and belongs in the key.
        public_provenance.pop("randomization_seed", None)
        # Branch names and dirty-file paths can disclose the concealed arms.
        # Keep exact source identities publicly, and the full Git evidence in the key.
        public_provenance["git"] = {
            name: value for name, value in full_provenance.get("git", {}).items()
            if name in PUBLIC_PROVENANCE_GIT_KEYS}
        key = {"status": "complete", "randomization_seed": seed,
               "sets": key_sets, "provenance": full_provenance}
        atomic_json_write(key, key_path)
        public = {
            "status": "complete",
            "provenance": public_provenance,
            "package_dir": os.path.relpath(package_dir, REPO),
            "sets": public_sets,
            "concealed_key_sha256": file_sha256(key_path),
            "limitations": list(limitations),
        }
        atomic_json_write(public, public_path)
    except Exception:
        for path in (public_path, key_path):
            if os.path.isfile(path):
                os.unlink(path)
        if os.path.isdir(package_dir):
            shutil.rmtree(package_dir)
        raise
    return public, key


def _load_json(path):
    try:
        with open(path, encoding="utf-8") as handle:
            doc = json.load(handle)
    except (OSError, ValueError) as exc:
        raise ListeningPackageError(f"cannot read {path}: {exc}") from exc
    if not isinstance(doc, dict):
        raise ListeningPackageError(f"{path} root must be an object")
    if is_counts_only_summary(doc):
        raise ListeningPackageError(
            f"{path} holds counts only without private rows; supply a local private copy"
        )
    return doc


def validate_package(public_path, key_path, package_dir,
                     expected_sets=LEGACY_SET_COUNT):
    """Fully verify a previously built package without exposing its key."""
    public = _load_document(public_path, "blinded_listening.py")
    key = _load_json(key_path)
    if public.get("status") != "complete" or key.get("status") != "complete":
        raise ListeningPackageError("blind package is not complete")
    if file_sha256(key_path) != public.get("concealed_key_sha256"):
        raise ListeningPackageError("concealed key hash does not match")
    if not isinstance(public.get("package_dir"), str):
        raise ListeningPackageError("public package_dir must be a string")
    if os.path.realpath(os.path.join(REPO, public.get("package_dir", ""))) != \
            os.path.realpath(package_dir):
        raise ListeningPackageError("public manifest names a different package")
    source_artifacts = public["provenance"].get("source_artifacts")
    if not isinstance(source_artifacts, dict) or not source_artifacts:
        raise ListeningPackageError("public manifest has no source identities")
    for relative, expected_hash in source_artifacts.items():
        if not isinstance(relative, str) or not isinstance(expected_hash, str):
            raise ListeningPackageError("source identity paths and hashes must be strings")
        source_path = os.path.realpath(os.path.join(REPO, relative))
        if os.path.commonpath((os.path.realpath(REPO), source_path)) != \
                os.path.realpath(REPO) or not os.path.isfile(source_path):
            raise ListeningPackageError(f"source artifact is unavailable: {relative}")
        if file_sha256(source_path) != expected_hash:
            raise ListeningPackageError(f"source artifact changed: {relative}")
    public_sets = public.get("sets")
    key_sets = key.get("sets")
    if not isinstance(public_sets, list) or not isinstance(key_sets, list) or \
            len(public_sets) != expected_sets or len(key_sets) != expected_sets:
        raise ListeningPackageError(
            f"blind package must contain {expected_sets} sets")
    for label, sets in (("public", public_sets), ("key", key_sets)):
        for index, item in enumerate(sets):
            if not isinstance(item, dict):
                raise ListeningPackageError(f"{label} set {index} must be an object")
            if not isinstance(item.get("id"), str):
                raise ListeningPackageError(f"{label} set {index} id must be a string")
    keyed = {item.get("id"): item for item in key_sets}
    if len(keyed) != len(key_sets):
        raise ListeningPackageError("concealed key has duplicate set IDs")
    forbidden = ("very_slow", "very_fast", "per_char", "per_line",
                 '\"current\"', '\"scene_aware\"',
                 '\"line\"', '\"scene\"', "wrong_scene")
    leaked = [label for label in forbidden
              if label in json.dumps(public, sort_keys=True)]
    if leaked:
        raise ListeningPackageError(
            f"public manifest leaks arm labels: {leaked}")
    for item in public_sets:
        set_id = item.get("id")
        key_item = keyed.get(set_id)
        if not key_item:
            raise ListeningPackageError(f"concealed key lacks {set_id}")
        samples = item.get("samples")
        mapping = key_item.get("mapping")
        if not isinstance(samples, list):
            raise ListeningPackageError(f"samples in {set_id} must be a list")
        if not isinstance(mapping, dict):
            raise ListeningPackageError(f"mapping in {set_id} must be an object")
        for sample in samples:
            if not isinstance(sample, dict):
                raise ListeningPackageError(f"sample in {set_id} must be an object")
            if not isinstance(sample.get("file"), str) or not isinstance(sample.get("sha256"), str):
                raise ListeningPackageError(f"sample file and sha256 in {set_id} must be strings")
        for name, entry in mapping.items():
            if not isinstance(name, str) or not isinstance(entry, dict):
                raise ListeningPackageError(f"mapping entries in {set_id} must be objects with string keys")
            if not isinstance(entry.get("source_sha256"), str):
                raise ListeningPackageError(f"mapping source_sha256 in {set_id} must be a string")
        names = [sample.get("file") for sample in samples]
        if len(samples) < 2 or set(names) != set(mapping):
            raise ListeningPackageError(f"sample/key mismatch in {set_id}")
        for sample in samples:
            filename = sample.get("file")
            if (not isinstance(filename, str) or not filename
                    or os.path.basename(filename) != filename
                    or "\\" in filename or filename in (".", "..")):
                raise ListeningPackageError("sample file must be a package basename")
            path = os.path.join(package_dir, filename)
            _validate_wav(path)
            if file_sha256(path) != sample.get("sha256"):
                raise ListeningPackageError(
                    f"packaged WAV hash changed: {sample['file']}")
            if mapping[sample["file"]].get("source_sha256") != \
                    sample.get("sha256"):
                raise ListeningPackageError(
                    f"source/package hash mismatch: {sample['file']}")
    expected_files = {sample["file"] for item in public_sets
                      for sample in item["samples"]}
    actual_files = set(os.listdir(package_dir))
    if actual_files != expected_files:
        raise ListeningPackageError(
            f"package file inventory changed: expected {len(expected_files)}, "
            f"found {len(actual_files)}")
    return public, key


def analyze_responses(public_path, key_path, package_dir, responses_path,
                      expected_listeners, expected_sets=LEGACY_SET_COUNT):
    """Validate complete blinded responses and summarize only observed ratings."""
    if type(expected_listeners) is not int or expected_listeners < 1:
        raise ListeningPackageError("expected_listeners must be explicitly positive")
    public, key = validate_package(public_path, key_path, package_dir,
                                   expected_sets)
    responses = _load_json(responses_path)
    listeners = responses.get("listeners")
    if not isinstance(listeners, list) or len(listeners) != expected_listeners:
        found = len(listeners) if isinstance(listeners, list) else 0
        raise ListeningPackageError(
            f"expected {expected_listeners} listeners, found {found}")
    public_sets = {item["id"]: item for item in public["sets"]}
    keyed_sets = {item["id"]: item for item in key["sets"]}
    listener_ids, observations, preferences = set(), [], []
    for listener in listeners:
        if not isinstance(listener, dict):
            raise ListeningPackageError("listener must be an object")
        listener_id = listener.get("id")
        if not isinstance(listener_id, str) or not listener_id.strip() or \
                listener_id in listener_ids:
            raise ListeningPackageError("listener IDs must be non-empty and unique")
        listener_ids.add(listener_id)
        sets = listener.get("sets")
        if (not isinstance(sets, list)
                or any(not isinstance(item, dict) or not isinstance(item.get("id"), str) for item in sets)):
            raise ListeningPackageError("listener sets must contain objects with string IDs")
        if {item.get("id") for item in sets} != \
                set(public_sets) or len(sets) != len(public_sets):
            raise ListeningPackageError(
                f"listener {listener_id} must rate every set exactly once")
        for response in sets:
            set_id = response["id"]
            samples = {item["file"] for item in public_sets[set_id]["samples"]}
            ratings = response.get("ratings")
            if not isinstance(ratings, dict) or set(ratings) != samples:
                raise ListeningPackageError(
                    f"listener {listener_id} has incomplete ratings for {set_id}")
            mapping = keyed_sets[set_id]["mapping"]
            for filename, values in ratings.items():
                if not isinstance(values, dict) or set(values) != set(SAMPLE_RATING_FIELDS):
                    raise ListeningPackageError(
                        f"listener {listener_id} has wrong rating fields for {filename}")
                if any(type(value) is not int or not 1 <= value <= 5
                       for value in values.values()):
                    raise ListeningPackageError("all sample ratings must be integers from 1 to 5")
                observations.append({"kind": public_sets[set_id]["kind"],
                                     "arm": mapping[filename]["arm"], **values})
            preference = response.get("preference")
            if not isinstance(preference, str) or (preference != "tie" and preference not in samples):
                raise ListeningPackageError(
                    f"listener {listener_id} has invalid preference for {set_id}")
            preferences.append({"kind": public_sets[set_id]["kind"],
                                "arm": "tie" if preference == "tie"
                                else mapping[preference]["arm"]})

    summary = []
    for kind, arm in sorted({(row["kind"], row["arm"]) for row in observations}):
        rows = [row for row in observations
                if row["kind"] == kind and row["arm"] == arm]
        summary.append({"kind": kind, "arm": arm, "ratings": len(rows),
                        "means": {field: statistics.fmean(row[field] for row in rows)
                                  for field in SAMPLE_RATING_FIELDS},
                        "preference_count": sum(
                            item["kind"] == kind and item["arm"] == arm
                            for item in preferences)})
    return {
        "status": "complete", "listener_count": len(listeners),
        "response_count": len(observations), "summary": summary,
        "ties": sum(item["arm"] == "tie" for item in preferences),
        "provenance": provenance(
            __file__, None, source_artifacts={
                os.path.relpath(path, REPO): file_sha256(path)
                for path in (public_path, key_path, responses_path)},
            expected_listeners=expected_listeners),
        "limitations": [
            "Descriptive results only; no production threshold or statistical sufficiency was assumed.",
            "Listener recruitment, independence, and listening conditions are not verified by this file.",
        ],
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--instruction", default=os.path.join(
        REPO, "ab_test_runtime", "experiments", "stage6_instruction_source.json"))
    ap.add_argument("--casting", default=os.path.join(
        REPO, "ab_test_runtime", "stage6_casting", "manifest.json"))
    ap.add_argument("--controls", default=os.path.join(
        REPO, "ab_test_runtime", "experiments", "seed_instruction_controls.json"))
    ap.add_argument("--package-dir", default=os.path.join(
        REPO, "ab_test_runtime", "blinded_listening"))
    ap.add_argument("--out", default=str(
        get_private_output_path("experiments/blinded_listening.json")))
    ap.add_argument("--key", default=str(
        get_private_output_path("blinded_listening_concealed_key.json")))
    ap.add_argument("--scene-context",
                    help="scene_context_listening.py artifact; builds a scene package "
                         "(with --controls) instead of the instruction/casting one")
    ap.add_argument("--seed", type=int, default=None,
                    help="private shuffle seed; default uses fresh randomness; keep it concealed")
    ap.add_argument("--responses")
    ap.add_argument("--expected-listeners", type=int)
    ap.add_argument("--results")
    args = ap.parse_args()
    if args.responses:
        if args.expected_listeners is None or not args.results:
            ap.error("--responses requires --expected-listeners and --results")
        ensure_private_output_path(args.results)
        if os.path.exists(args.results):
            raise ListeningPackageError(
                f"refusing to overwrite existing {args.results}")
        expected_sets = (get_scene_set_count(args.scene_context, args.controls)
                         if args.scene_context else LEGACY_SET_COUNT)
        result = analyze_responses(
            args.out, args.key, args.package_dir, args.responses,
            args.expected_listeners, expected_sets)
        from utils import atomic_json_write
        atomic_json_write(result, args.results)
        print(f"wrote descriptive results for {result['listener_count']} listeners")
        return
    ensure_private_output_path(args.out)
    ensure_private_output_path(args.key)
    if args.scene_context:
        public, _ = build_scene_package(
            args.scene_context, args.controls, args.package_dir, args.out,
            args.key, args.seed)
    else:
        public, _ = build_package(
            args.instruction, args.casting, args.controls, args.package_dir,
            args.out, args.key, args.seed)
    print(f"wrote {len(public['sets'])} blinded sets to {args.package_dir}")
    print(f"public manifest: {args.out}")
    print(f"concealed key: {args.key}")


if __name__ == "__main__":
    main()
