"""Install gated retrained adapters over their shipped counterparts.

THIS OVERWRITES SHIPPED VOICES. Every adapter promoted here replaces one a
user may already have assigned to a character in a saved book, so the whole
design is built around being able to put it back: the originals are copied to
a timestamped backup directory BEFORE anything is written, and `--rollback`
restores them from it. Originals remain in their durable backups.

WHAT QUALIFIES. An adapter is promoted only if it passed an independent
identity gate - `verify_adapter_identity.py`, re-measuring held-out ECAPA
against the adapter's own dataset rather than trusting the score the training
run reported about itself - AND beats the shipped adapter it replaces. Both
conditions are re-checked here from the gate artifacts on disk, so this refuses
to promote anything whose evidence is missing, unreadable, or below threshold,
regardless of what the caller passes on the command line.

The weights are copied, not moved: the retrain directories stay intact as the
provenance for what was installed. Interrupted publications leave a durable
journal; --recover restores uncommitted adapter bundles, manifest and receipt
before the HTTP writers admit another mutation. Committed journals resume only
cleanup. All writers coordinate through the shared manifest lock.
"""
import argparse
import datetime
import errno
import hashlib
import json
import math
import os
import re
import shlex
import shutil
import stat
import sys
import tempfile

REPO = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(REPO, "app"))
from adapter_artifacts import AdapterValidationError, validate_adapter_artifacts
from adapter_checkpoint_transaction import clear_lora_preview_cache
from adapter_publication import (
    CHECKPOINT_GENERATION_PREFIX,
    CLI_PUBLICATION_JOURNAL, is_adapter_naming_recovery_pending,
    is_adapter_checkpoint_recovery_pending, get_adapter_checkpoint_generation_recovery_command,
    get_adapter_bundle_sha256 as _get_bundle_sha256,
    sync_adapter_directory as _sync_directory,
    sync_adapter_tree as _sync_tree,
    save_adapter_publication_bytes as _save_bytes,
)
from link_check import _NAME_SURROGATE_TAG_BIT, is_link_or_junction
from utils import atomic_json_write, file_lock
from gate_campaign import (
    JOURNAL_NAME as GATE_CAMPAIGN_JOURNAL_NAME,
    get_campaign_gate_evidence,
    get_campaign_gate_evidence_snapshot,
)
from voice_manifest import (
    ADAPTER_ID_ALIASES_FILE,
    get_adapter_id_map_locked,
    get_resolved_adapter_manifest_rows_locked,
)
MODELS = os.path.join(REPO, "lora_models")
GATES = os.path.join(REPO, "ab_test_runtime", "experiments")
SOURCE = os.path.join(REPO, "ab_test_runtime", "retrain_honest")
DECONTAMINATE_SOURCE = os.path.join(REPO, "ab_test_runtime", "decontaminate")
REFERENCE_RANK1_SOURCE = os.path.join(
    REPO, "ab_test_runtime", "reference_rank1_all21")
REFERENCE_RANK2_SOURCE = os.path.join(
    REPO, "ab_test_runtime", "reference_rank2_failed")
# the goal 2.7 small-set retrain of 2026-09-28: gated on unseen clips, and three
# of its voices beat shipped but were refused as "no retrained adapter on disk"
GOAL27_SMALL_SOURCE = os.path.join(
    REPO, "ab_test_runtime", "goal27_small_20260928")
BACKUPS = os.path.join(REPO, "ab_test_runtime", "promotion_backups")

# ONE TABLE, so a campaign cannot be half-added. The prefix used to live in an
# if/else next to a separate `choices` tuple, and adding reference-rank2 in one
# place but not the other is exactly what happened: the rank-2 gates were
# written, passed, and then invisible to the promoter, which went on reading
# gate_promote__ and reported "no gate artifact" for adapters that had one.
GATE_CAMPAIGNS = {
    "promote": "gate_promote__",
    "reference-rank1": "gate_reference_rank1__",
    "reference-rank2": "gate_reference_rank2__",
    # Both adapters scored on clips NEITHER trained on (build_unseen_holdout +
    # verify_adapter_identity, GOALS 2.7 2026-09-04): the artifact pair is
    # unseen_gate__<name>__clean.json and unseen_gate__<name>__shipped.json,
    # and "beats the shipped adapter" is decided between those two, not
    # against a shipped score measured on the shipped adapter's own training
    # clips - the comparison that blocked fourteen passing retrains.
    "unseen": "unseen_gate__",
}
UNSEEN_PREFIX = GATE_CAMPAIGNS["unseen"]
GATE_PREFIX = GATE_CAMPAIGNS["promote"]


def retrain_sources(gate_prefix=None):
    """Supported retrain directories, restricted by a selected rank campaign.

    A promotion resolves only inside these, so a gate artifact naming some
    other path cannot talk the promoter into installing it. General promotion
    and unseen-clip gates cover all supported retrains; reference-rank gates
    cover only their corresponding rank's retrain directory.

    A FUNCTION, not a tuple, because a module-level tuple snapshots these
    constants at import and then stops tracking them - which silently defeats
    the tests that patch the roots to temporary directories, and quietly makes
    this a SECOND place the source list lives.
    """
    if gate_prefix == GATE_CAMPAIGNS["reference-rank1"]:
        return (REFERENCE_RANK1_SOURCE,)
    if gate_prefix == GATE_CAMPAIGNS["reference-rank2"]:
        return (REFERENCE_RANK2_SOURCE,)
    if gate_prefix is not None and gate_prefix not in GATE_CAMPAIGNS.values():
        return ()
    return (SOURCE, DECONTAMINATE_SOURCE,
            REFERENCE_RANK1_SOURCE, REFERENCE_RANK2_SOURCE, GOAL27_SMALL_SOURCE)


MIN_ECAPA = 0.45

# Bound JSON file size and container nesting so Python 3.10 and Python 3.14
# enforce the same limits before json.loads() or copy.deepcopy() can recurse.
MAX_JSON_DEPTH = 64
MAX_JSON_BYTES = 16 * 1024 * 1024
_JSON_OUTSIDE_TOKEN_RE = re.compile(r'["{}\[\]]')
_JSON_STRING_TOKEN_RE = re.compile(r'["\\]')
_TRAINING_META_INT_FIELDS = ("epochs_run", "sample_count", "num_samples", "lora_r")
_TRAINING_META_FLOAT_FIELDS = ("final_loss", "best_loss", "lr")
_TRAINING_META_FIELDS = (
    "epochs_run", "epoch_losses", "final_loss",
    "best_loss", "sample_count", "lora_r", "lr",
)

# Only the model itself and its provenance move. Files a promotion must NOT
# carry over are excluded by listing what it copies rather than what it skips:
# a shipped directory can hold sample renders whose filenames encode the old
# training run, and copying those would attach stale provenance to new weights.
PROMOTE_FILES = ("adapter_config.json", "adapter_model.safetensors",
                 "training_meta.json", "README.md", "ref_sample.wav")


def _reject_json_constant(value):
    raise ValueError(f"non-finite JSON constant: {value}")


def _parse_finite_float(value):
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"non-finite JSON float: {value}")
    return number


def _unique_json_object_pairs(pairs):
    mapping = {}
    for key, value in pairs:
        if key in mapping:
            raise ValueError(f"duplicate JSON object key: {key!r}")
        mapping[key] = value
    return mapping


def _check_json_nesting_depth(text, max_depth=None):
    """Reject JSON text whose container nesting exceeds max_depth before decode."""
    limit = MAX_JSON_DEPTH if max_depth is None else max_depth
    depth = 0
    in_string = False
    pos = 0
    while True:
        if in_string:
            match = _JSON_STRING_TOKEN_RE.search(text, pos)
            if match is None:
                return
            if match.group(0) == "\\":
                pos = match.end() + 1
            else:
                in_string = False
                pos = match.end()
        else:
            match = _JSON_OUTSIDE_TOKEN_RE.search(text, pos)
            if match is None:
                return
            token = match.group(0)
            pos = match.end()
            if token == '"':
                in_string = True
            elif token in ("{", "["):
                depth += 1
                if depth > limit:
                    raise ValueError(f"JSON nesting depth exceeds limit ({limit})")
            elif depth > 0:
                depth -= 1


def _ensure_json_container_depth(value, max_depth=None):
    """Iteratively reject decoded JSON containers nested deeper than max_depth."""
    limit = MAX_JSON_DEPTH if max_depth is None else max_depth
    if not isinstance(value, (dict, list)):
        return
    frames = [iter((value,))]
    while frames:
        try:
            item = next(frames[-1])
        except StopIteration:
            frames.pop()
            continue
        if isinstance(item, dict):
            children = iter(item.values())
        elif isinstance(item, list):
            children = iter(item)
        else:
            continue
        if len(frames) > limit:
            raise ValueError(f"JSON nesting depth exceeds limit ({limit})")
        frames.append(children)


def _json_file_version(info):
    """Return an identity snapshot that stays compatible with Windows st_ino == 0."""
    return (
        stat.S_IFMT(info.st_mode),
        info.st_dev,
        info.st_ino,
        info.st_size,
        info.st_mtime_ns,
    )


def _is_non_regular_or_link(info):
    reparse = getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0)
    return (
        stat.S_ISLNK(info.st_mode)
        or not stat.S_ISREG(info.st_mode)
        or bool(reparse and getattr(info, "st_file_attributes", 0) & reparse)
        or bool(getattr(info, "st_reparse_tag", 0) & _NAME_SURROGATE_TAG_BIT)
    )


def _open_regular_file(path, *, max_bytes=None, label="JSON file"):
    """Open one regular file without following symlinks or blocking on FIFOs."""
    info = os.lstat(path)
    if _is_non_regular_or_link(info):
        raise ValueError(f"{label} must be a regular file")
    if max_bytes is not None and info.st_size > max_bytes:
        raise ValueError(f"{label} exceeds size limit ({max_bytes} bytes)")
    before = _json_file_version(info)
    flags = (
        os.O_RDONLY
        | getattr(os, "O_BINARY", 0)
        | getattr(os, "O_NOFOLLOW", 0)
        | getattr(os, "O_NONBLOCK", 0)
    )
    try:
        descriptor = os.open(path, flags)
    except OSError as exc:
        if exc.errno in (
            errno.ELOOP,
            errno.EISDIR,
            getattr(errno, "EMLINK", -1),
            getattr(errno, "ENXIO", -1),
        ):
            raise ValueError(f"{label} must be a regular file") from exc
        raise
    try:
        stream = os.fdopen(descriptor, "rb")
        descriptor = None
    finally:
        if descriptor is not None:
            os.close(descriptor)
    try:
        opened = os.fstat(stream.fileno())
        if _is_non_regular_or_link(opened):
            raise ValueError(f"{label} must be a regular file")
        if max_bytes is not None and opened.st_size > max_bytes:
            raise ValueError(f"{label} exceeds size limit ({max_bytes} bytes)")
        if _json_file_version(opened) != before:
            raise ValueError(f"{label} changed while opening")
        return stream, before, opened
    except BaseException:
        stream.close()
        raise


def _read_bounded_json_bytes(path, *, max_bytes=None):
    """Read one bounded regular JSON file without following symlinks or blocking on FIFOs."""
    limit = MAX_JSON_BYTES if max_bytes is None else max_bytes
    stream, before, opened = _open_regular_file(path, max_bytes=limit)
    with stream:
        chunks = []
        total = 0
        remaining = limit + 1
        while remaining > 0:
            chunk = stream.read(min(65536, remaining))
            if not chunk:
                break
            total += len(chunk)
            if total > limit:
                raise ValueError(f"JSON file exceeds size limit ({limit} bytes)")
            chunks.append(chunk)
            remaining -= len(chunk)
        after = os.fstat(stream.fileno())
        if total != opened.st_size or _json_file_version(after) != before:
            raise ValueError("JSON file changed while reading")
        return b"".join(chunks)


def _copy_regular_file(source_path, target_path, *, max_bytes=None, label="file"):
    """Copy one regular file without following symlinks or blocking on FIFOs."""
    stream, before, opened = _open_regular_file(source_path, max_bytes=max_bytes, label=label)
    with stream:
        total = 0
        with open(target_path, "wb") as output:
            while True:
                read_size = 65536 if max_bytes is None else min(65536, max_bytes - total + 1)
                chunk = stream.read(read_size)
                if not chunk:
                    break
                total += len(chunk)
                if max_bytes is not None and total > max_bytes:
                    raise ValueError(f"{label} exceeds size limit ({max_bytes} bytes)")
                output.write(chunk)
        after = os.fstat(stream.fileno())
        if total != opened.st_size or _json_file_version(after) != before:
            raise ValueError(f"{label} changed while reading")
    os.utime(target_path, ns=(opened.st_atime_ns, opened.st_mtime_ns))
    os.chmod(target_path, stat.S_IMODE(opened.st_mode))


def _read_bounded_json_text(path, *, max_bytes=None):
    return _read_bounded_json_bytes(path, max_bytes=max_bytes).decode("utf-8")


def _parse_json_bytes(raw, *, max_depth=None,
                      reject_nonfinite=True, reject_duplicates=True):
    text = raw.decode("utf-8")
    _check_json_nesting_depth(text, max_depth=max_depth)
    kwargs = {}
    if reject_nonfinite:
        kwargs["parse_constant"] = _reject_json_constant
        kwargs["parse_float"] = _parse_finite_float
    if reject_duplicates:
        kwargs["object_pairs_hook"] = _unique_json_object_pairs
    try:
        return json.loads(text, **kwargs)
    except RecursionError as exc:
        raise ValueError("JSON nesting depth exceeds recursion limit") from exc


def _load_json_file(path, *, max_depth=None, max_bytes=None,
                    reject_nonfinite=True, reject_duplicates=True):
    """Read and decode a bounded UTF-8 JSON file with strict safety checks."""
    raw = _read_bounded_json_bytes(path, max_bytes=max_bytes)
    return _parse_json_bytes(
        raw,
        max_depth=max_depth,
        reject_nonfinite=reject_nonfinite,
        reject_duplicates=reject_duplicates,
    )


def _validate_gate_file_json(path):
    """Bound gate JSON (and campaign journal/members); score finiteness is checked by check()."""
    if not os.path.lexists(path):
        return None
    raw = _read_bounded_json_bytes(path)
    _parse_json_bytes(raw, reject_nonfinite=False, reject_duplicates=True)
    base = os.path.basename(path)
    if base.startswith("gate_promote__") and base.endswith(".json"):
        parent = os.path.dirname(path)
        campaign_path = os.path.join(parent, GATE_CAMPAIGN_JOURNAL_NAME)
        if os.path.lexists(campaign_path):
            campaign = _load_json_file(campaign_path)
            members = campaign.get("members") if isinstance(campaign, dict) else None
            name = base[len("gate_promote__"):-len(".json")]
            if isinstance(members, dict) and name in members:
                for member in members:
                    if (isinstance(member, str) and member and member not in (".", "..")
                            and os.path.basename(member) == member
                            and "/" not in member and "\\" not in member):
                        sibling = os.path.join(parent, f"gate_promote__{member}.json")
                        if sibling != path and os.path.lexists(sibling):
                            _load_json_file(sibling, reject_nonfinite=False, reject_duplicates=True)
    return hashlib.sha256(raw).hexdigest()


def _validate_adapter_identity_files_locked(*, manifest_validated=False):
    aliases_path = os.path.join(MODELS, ADAPTER_ID_ALIASES_FILE)
    if os.path.lexists(aliases_path):
        _load_json_file(aliases_path)
    elif not manifest_validated:
        manifest_path = os.path.join(MODELS, "manifest.json")
        if os.path.lexists(manifest_path):
            _load_json_file(manifest_path)


def _get_adapter_id_map_locked(*, manifest_validated=False):
    _validate_adapter_identity_files_locked(manifest_validated=manifest_validated)
    try:
        return get_adapter_id_map_locked(MODELS)
    except RecursionError as exc:
        raise ValueError("adapter identity metadata exceeds recursion limit") from exc


def _load_manifest_entries_locked(path):
    raw_entries = _load_json_file(path)
    if (not isinstance(raw_entries, list)
            or any(not isinstance(row, dict) for row in raw_entries)):
        raise ValueError("manifest must be a JSON list of objects")
    _validate_adapter_identity_files_locked(manifest_validated=True)
    try:
        return get_resolved_adapter_manifest_rows_locked(MODELS, raw_entries)
    except RecursionError as exc:
        raise ValueError("manifest metadata exceeds recursion limit") from exc


def _validate_adapter_artifacts(path):
    """Pre-validate adapter_config.json before calling validate_adapter_artifacts()."""
    config_path = os.path.join(path, "adapter_config.json")
    if os.path.lexists(config_path):
        try:
            config = _load_json_file(config_path)
            if not isinstance(config, dict):
                raise ValueError("adapter_config.json must be a JSON object")
        except (OSError, ValueError) as error:
            raise AdapterValidationError(
                f"Invalid adapter artifact at {path}: {error}"
            ) from error
    try:
        validate_adapter_artifacts(path)
    except RecursionError as error:
        raise AdapterValidationError(
            f"Invalid adapter artifact at {path}: {error}"
        ) from error


def _get_checkpoint_generation_recovery_command():
    """Pre-validate retained checkpoint journals before delegating to adapter_publication."""
    first = None
    if os.path.isdir(MODELS):
        root = os.path.realpath(MODELS)
        first = next(
            (
                name
                for name in sorted(os.listdir(root))
                if name.startswith(CHECKPOINT_GENERATION_PREFIX)
            ),
            None,
        )
        if first is not None:
            journal_path = os.path.join(root, first)
            try:
                _load_json_file(journal_path)
            except (OSError, ValueError):
                return "inspect retained checkpoint generation journal " + shlex.quote(first)
    try:
        return get_adapter_checkpoint_generation_recovery_command(MODELS)
    except RecursionError:
        label = first if first is not None else CHECKPOINT_GENERATION_PREFIX
        return "inspect retained checkpoint generation journal " + shlex.quote(label)


def _load_training_meta(path):
    meta = _load_json_file(path)
    if not isinstance(meta, dict):
        raise ValueError("training_meta.json must be a JSON object")
    for field in _TRAINING_META_INT_FIELDS:
        if field in meta and meta[field] is not None and type(meta[field]) is not int:
            raise ValueError(f"training_meta.json field {field!r} must be an integer")
    for field in _TRAINING_META_FLOAT_FIELDS:
        if field in meta and meta[field] is not None and not is_finite_score(meta[field]):
            raise ValueError(f"training_meta.json field {field!r} must be a finite number")
    if "epoch_losses" in meta and meta["epoch_losses"] is not None:
        losses = meta["epoch_losses"]
        if isinstance(losses, list):
            if any(item is not None and not is_finite_score(item) for item in losses):
                raise ValueError("training_meta.json field 'epoch_losses' must contain finite numbers")
        elif isinstance(losses, dict):
            if any(not isinstance(k, str) or (v is not None and not is_finite_score(v))
                   for k, v in losses.items()):
                raise ValueError("training_meta.json field 'epoch_losses' must map strings to finite numbers")
        else:
            raise ValueError("training_meta.json field 'epoch_losses' must be a list or object")
    return meta


def _load_receipt_previous_scores(receipt_path):
    receipt = _load_json_file(receipt_path)
    if not isinstance(receipt, dict):
        raise ValueError("promotion receipt must be a JSON object")
    adapters = receipt.get("adapters", [])
    if not isinstance(adapters, list):
        raise ValueError("promotion receipt adapters must be a list")
    previous = {}
    for row in adapters:
        if not isinstance(row, dict):
            raise ValueError("promotion receipt adapter row must be an object")
        adapter = row.get("adapter")
        if not isinstance(adapter, str) or not adapter:
            raise ValueError("promotion receipt adapter name must be a non-empty string")
        shipped = row.get("shipped_ecapa")
        if shipped is not None and not is_finite_score(shipped):
            raise ValueError("promotion receipt shipped_ecapa must be a finite number")
        previous[adapter] = shipped
    return previous


def get_adapter_source(name, gate=None):
    """Return a gated adapter only inside the selected campaign's sources."""
    roots = [os.path.realpath(root) for root in retrain_sources(GATE_PREFIX)]

    def get_permitted_path(path):
        candidate = os.path.realpath(path)
        if (os.path.isdir(candidate)
                and any(os.path.commonpath((candidate, root)) == root for root in roots)):
            return candidate
        return None

    gate = gate_result(name) if gate is None else gate
    if gate is not None and not isinstance(gate, dict):
        return None
    gated_path = gate.get("adapter") if gate else None
    if gated_path is not None and gated_path != "":
        if not isinstance(gated_path, str) or "\x00" in gated_path:
            return None
        return get_permitted_path(gated_path if os.path.isabs(gated_path)
                                  else os.path.join(REPO, gated_path))
    for root in roots:
        ranked = get_permitted_path(os.path.join(root, name, "adapter"))
        if ranked:
            return ranked
    if os.path.realpath(DECONTAMINATE_SOURCE) not in roots:
        return None
    import glob
    matches = sorted(glob.glob(os.path.join(
        DECONTAMINATE_SOURCE, "batch*", name, "adapter")))
    return get_permitted_path(matches[0]) if len(matches) == 1 else None


def get_publication_adapter_names_locked(names):
    """Resolve destinations, retaining original gate/backup names; caller locks root."""
    aliases = _get_adapter_id_map_locked()
    mapping = {}
    for name in names:
        _validate_component(name)
        mapping[name] = aliases.get(os.path.normcase(name), name)
    if len(set(mapping.values())) != len(names):
        raise ValueError("duplicate publication adapters")
    return mapping


def shipped_scores():
    """Adapter -> best recorded score for the weights currently shipped."""
    path = os.path.join(GATES, "library_voice_fidelity_n10.json")
    try:
        fidelity = _load_json_file(path)
        if not isinstance(fidelity, dict):
            raise ValueError("fidelity evidence must be a JSON object")
        results = fidelity.get("results")
        if not isinstance(results, list):
            raise ValueError("fidelity evidence results must be a list")
        scores = {}
        for row in results:
            if not isinstance(row, dict):
                raise ValueError("fidelity evidence row must be an object")
            adapter = row.get("adapter")
            if not isinstance(adapter, str) or not adapter:
                raise ValueError("fidelity evidence adapter name must be a non-empty string")
            ecapa = row.get("ecapa")
            if ecapa is not None and not is_finite_score(ecapa):
                raise ValueError("fidelity evidence ecapa must be a finite number")
            scores[adapter] = ecapa
        manifest = os.path.join(MODELS, "manifest.json")
        if os.path.lexists(manifest):
            entries = _load_json_file(manifest)
            if not isinstance(entries, list):
                raise ValueError("manifest must be a JSON list")
            aliases = None
            for entry in entries:
                if not isinstance(entry, dict):
                    raise ValueError("manifest row must be an object")
                gate_ecapa = entry.get("gate_ecapa")
                if gate_ecapa is not None:
                    if not is_finite_score(gate_ecapa):
                        raise ValueError("manifest gate_ecapa must be a finite number")
                    entry_id = entry.get("id")
                    if not isinstance(entry_id, str) or not entry_id:
                        raise ValueError("manifest row id must be a non-empty string")
                    if aliases is None:
                        aliases = _get_adapter_id_map_locked(manifest_validated=True)
                    current = aliases.get(os.path.normcase(entry_id), entry_id)
                    scores[current] = gate_ecapa
                    for old, target in aliases.items():
                        if os.path.normcase(target) == os.path.normcase(current):
                            scores[old] = gate_ecapa
    except (OSError, ValueError) as exc:
        print(f"Cannot read shipped-score evidence: {exc}", file=sys.stderr)
        return None
    return scores


def get_gate_evidence(path):
    """Read a gate object, refusing unreadable or malformed evidence."""
    if not os.path.lexists(path):
        return None
    try:
        _validate_gate_file_json(path)
        gate = get_campaign_gate_evidence(path)
        if not isinstance(gate, dict):
            raise ValueError("gate evidence must be a JSON object")
        _ensure_json_container_depth(gate)
        return gate
    except (OSError, ValueError, RecursionError) as exc:
        print(f"Cannot read gate evidence {path}: {exc}", file=sys.stderr)
        return None


def get_gate_result_path(name):
    suffix = "__clean" if GATE_PREFIX == UNSEEN_PREFIX else ""
    return os.path.join(GATES, f"{GATE_PREFIX}{name}{suffix}.json")


def gate_result(name):
    """The gate's verdict for one adapter, or None if it was never gated."""
    return get_gate_evidence(get_gate_result_path(name))


def shipped_unseen_score(name):
    """The shipped adapter's median on the same unseen clips, or None."""
    path = os.path.join(GATES, f"{UNSEEN_PREFIX}{name}__shipped.json")
    gate = get_gate_evidence(path)
    return get_shipped_unseen_score(gate)


def get_shipped_unseen_score(gate):
    if not isinstance(gate, dict):
        return None
    failures = gate.get("generation_failures")
    if failures is not None and (type(failures) is not int or failures != 0):
        return None
    return gate.get("median_ecapa", gate.get("ecapa"))


def is_finite_score(score):
    """Accept JSON numbers usable in score comparisons, excluding booleans."""
    if type(score) not in (int, float):
        return False
    try:
        return math.isfinite(score)
    except OverflowError:
        return False


def check(name, before, destination=None, gate=None, shipped_gate=None):
    """-> (ok, score, reason). Refuses on missing or insufficient evidence."""
    gate = gate_result(name) if gate is None else gate
    if gate is None:
        return False, None, "no gate artifact - run verify_adapter_identity"
    if not isinstance(gate, dict):
        return False, None, "gate artifact must be a JSON object"
    score = gate.get("median_ecapa", gate.get("ecapa"))
    if score is None:
        return False, None, "gate artifact carries no score"
    if not is_finite_score(score):
        return False, None, "gate score must be a finite real number"
    # THE GATE'S VERDICT, NOT A RE-DERIVED ONE. The docstring above promises an
    # adapter is promoted only if it passed the identity gate, but this used to
    # re-decide that from MIN_ECAPA alone and never read `passed`. The gate
    # computes `passed` against its own --min-ecapa, so a gate run at a
    # stricter threshold could report FAIL and be promoted anyway. Every gate
    # on disk today happens to have run at the default 0.45, so this refuses
    # nothing that was previously accepted - it closes the gap before a
    # non-default threshold opens it.
    if gate.get("passed") is not True:
        verdict = "FAIL" if gate.get("passed") is False else "missing"
        return False, score, f"gate verdict is {verdict} at its own threshold " \
                             f"{gate.get('threshold', '?')}"
    # An identity check that could not generate every line measured a median
    # over the survivors. That is not the held-out evidence promotion claims.
    raw_failures = gate.get("generation_failures")
    if raw_failures is None:
        failures = 0
    elif type(raw_failures) is not int or raw_failures < 0:
        return False, score, "gate generation_failures must be a non-negative integer"
    else:
        failures = raw_failures
    if failures:
        return False, score, f"gate had {failures} generation failure(s)"
    if score < MIN_ECAPA:
        return False, score, f"gate score {score:.3f} below {MIN_ECAPA}"
    if GATE_PREFIX == UNSEEN_PREFIX:
        old = shipped_unseen_score(name) if shipped_gate is None else get_shipped_unseen_score(shipped_gate)
        if old is None:
            return False, score, "no shipped arm on the same unseen clips"
    else:
        old = before.get(name) if isinstance(before, dict) else None
        if old is None:
            return False, score, "no shipped score to compare against"
    if not is_finite_score(old):
        return False, score, "shipped score must be a finite real number"
    if score <= old:
        if GATE_PREFIX == UNSEEN_PREFIX:
            return False, score, (f"clean {score:.3f} does not beat shipped "
                                  f"{old:.3f} on unseen clips")
        return False, score, f"gate {score:.3f} does not beat shipped {old:.3f}"
    source = get_adapter_source(name, gate=gate)
    if source is None:
        return False, score, "no retrained adapter on disk"
    try:
        _validate_adapter_artifacts(source)
    except AdapterValidationError as error:
        return False, score, str(error)
    destination = destination or get_publication_adapter_names_locked([name])[name]
    if not os.path.isdir(os.path.join(MODELS, destination)):
        return False, score, "no shipped adapter to replace"
    return True, score, f"{old:.3f} -> {score:.3f}"


def backup_dir(stamp):
    return os.path.join(BACKUPS, stamp)


def _validate_component(value):
    if (not isinstance(value, str) or not value or value in (".", "..")
            or os.path.basename(value) != value or "/" in value or "\\" in value):
        raise ValueError(f"invalid publication path component: {value!r}")


def _recover_publication_locked():
    """Undo an uncommitted transaction, or clean a durably committed one.

    Caller holds the manifest lock. Original directories are renamed back,
    never reconstructed file by file; interrupted recovery is itself repeatable.
    """
    path = os.path.join(MODELS, CLI_PUBLICATION_JOURNAL)
    if not os.path.lexists(path):
        return False
    if os.path.islink(path):
        raise ValueError("invalid publication recovery journal")
    journal = _load_json_file(path)
    if (not isinstance(journal, dict)
            or type(journal.get("version")) is not int
            or journal["version"] != 1
            or journal.get("operation") not in ("promotion", "rollback")
            or journal.get("status") not in ("pending", "committed", "recovered")
            or journal.get("backup_root") != os.path.realpath(BACKUPS)):
        raise ValueError("invalid publication recovery journal")
    for field in ("workspace", "stamp"):
        _validate_component(journal.get(field))
    if not journal["workspace"].startswith(".promotion-"):
        raise ValueError("invalid publication recovery workspace")
    names = journal.get("names")
    if not isinstance(names, list):
        raise ValueError("invalid publication recovery names")
    for name in names:
        _validate_component(name)
    if len(set(names)) != len(names):
        raise ValueError("invalid publication recovery names")
    workspace = os.path.join(MODELS, journal["workspace"])
    if is_link_or_junction(workspace):
        raise ValueError("invalid publication recovery workspace")
    if journal["status"] == "pending":
        if not os.path.isdir(workspace) or not isinstance(journal.get("manifest_present"), bool):
            raise ValueError("invalid publication recovery snapshot")
        for subdir in ("originals", "failed", "staged"):
            directory = os.path.join(workspace, subdir)
            if not os.path.isdir(directory) or is_link_or_junction(directory):
                raise ValueError("invalid publication recovery directory")
        manifest = os.path.join(MODELS, "manifest.json")
        snapshot = os.path.join(workspace, "manifest.before")
        try:
            original = _read_bounded_json_bytes(snapshot)
        except ValueError as exc:
            raise ValueError("invalid publication manifest snapshot") from exc
        manifest_sha = journal.get("manifest_sha256")
        if not isinstance(manifest_sha, str) or hashlib.sha256(original).hexdigest() != manifest_sha:
            raise ValueError("publication manifest snapshot is corrupt")
        hashes = journal.get("original_bundle_sha256")
        if (not isinstance(hashes, dict) or set(hashes) != set(names)
                or any(not isinstance(digest, str) or not digest for digest in hashes.values())):
            raise ValueError("invalid publication recovery bundle hashes")
        for name in names:
            target = os.path.join(MODELS, name)
            old = os.path.join(workspace, "originals", name)
            if (is_link_or_junction(old) or is_link_or_junction(target)
                    or not (os.path.isdir(old) or os.path.isdir(target))):
                raise ValueError(f"invalid publication recovery original: {name}")
            original_path = old if os.path.isdir(old) else target
            if _get_bundle_sha256(original_path) != hashes[name]:
                raise ValueError(f"publication recovery original is corrupt or missing: {name}")
        for name in reversed(names):
            target = os.path.join(MODELS, name)
            old = os.path.join(workspace, "originals", name)
            if os.path.isdir(old):
                if os.path.lexists(target):
                    failed = os.path.join(workspace, "failed", name)
                    if os.path.exists(failed):
                        shutil.rmtree(failed)
                    os.replace(target, failed)
                    _sync_directory(MODELS)
                    _sync_directory(os.path.dirname(failed))
                os.replace(old, target)
                _sync_directory(os.path.dirname(old))
                _sync_directory(MODELS)
            elif not os.path.isdir(target):
                raise ValueError(f"publication recovery original is missing: {name}")
        if journal.get("manifest_present") is True:
            _save_bytes(manifest, original)
        elif journal.get("manifest_present") is False:
            if os.path.lexists(manifest):
                os.remove(manifest)
                _sync_directory(MODELS)
        else:
            raise ValueError("publication journal has invalid manifest presence")
        if journal["operation"] == "promotion":
            receipt = os.path.join(BACKUPS, journal["stamp"] + ".json")
            if os.path.lexists(receipt):
                os.remove(receipt)
                _sync_directory(BACKUPS)
        journal["status"] = "recovered"
        atomic_json_write(journal, path)
    # Terminal state is durable before deleting scratch evidence. Cleanup may
    # itself be interrupted; a terminal journal needs no deleted snapshots.
    if os.path.exists(workspace):
        shutil.rmtree(workspace)
    _sync_directory(MODELS)
    os.remove(path)
    _sync_directory(MODELS)
    print(f"publication {journal['operation']} {journal['stamp']}: {journal['status']}")
    return True


def get_publication_file_sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _apply_publication(names, stamp, operation, publish_metadata, sources=None,
                       receipt_record=None, source_names=None):
    _validate_component(stamp)
    for name in names:
        _validate_component(name)
    if len(set(names)) != len(names):
        raise ValueError("duplicate publication adapters")
    path = os.path.join(MODELS, CLI_PUBLICATION_JOURNAL)
    if os.path.lexists(path):
        raise ValueError("publication recovery is required first")
    receipt_rows = {}
    workspace = tempfile.mkdtemp(prefix=".promotion-", dir=MODELS)
    try:
        staged = os.path.join(workspace, "staged")
        os.mkdir(staged)
        os.mkdir(os.path.join(workspace, "originals"))
        os.mkdir(os.path.join(workspace, "failed"))
        try:
            for name in names:
                live = os.path.join(MODELS, name)
                if not os.path.isdir(live) or is_link_or_junction(live):
                    raise ValueError(f"invalid publication adapter: {name}")
                if is_adapter_checkpoint_recovery_pending(live):
                    raise ValueError(f"checkpoint recovery is required first: {name}")
                target = os.path.join(staged, name)
                # Copy the whole bundle to preserve non-owned assets and history.
                bundle = sources[name] if operation == "rollback" else live
                if operation == "rollback" and is_adapter_checkpoint_recovery_pending(bundle):
                    raise ValueError(f"rollback backup contains a pending checkpoint: {name}")
                shutil.copytree(bundle, target, symlinks=True)
                clear_lora_preview_cache(target)
                if operation == "promotion":
                    evidence_name = (source_names or {}).get(name, name)
                    source = sources[name] if sources is not None else get_adapter_source(evidence_name)
                    if source is None or os.path.realpath(source) != source:
                        raise AdapterValidationError(f"Adapter source disappeared or changed: {name}")
                    owned = os.path.join(workspace, "source-" + name)
                    os.mkdir(owned)
                    for filename in PROMOTE_FILES:
                        source_file = os.path.join(source, filename)
                        if os.path.lexists(source_file):
                            is_json = filename.endswith(".json")
                            max_bytes = MAX_JSON_BYTES if is_json else None
                            try:
                                _copy_regular_file(
                                    source_file,
                                    os.path.join(owned, filename),
                                    max_bytes=max_bytes,
                                    label="JSON file" if is_json else "adapter file",
                                )
                            except ValueError as error:
                                raise AdapterValidationError(
                                    f"Unable to stage adapter bundle: {error}"
                                ) from error
                    identity = os.path.join(source, "identity_check")
                    if os.path.isdir(identity):
                        shutil.copytree(identity, os.path.join(owned, "identity_check"))
                    _validate_adapter_artifacts(owned)
                    source_hashes = {filename: get_publication_file_sha256(os.path.join(owned, filename))
                                     for filename in PROMOTE_FILES if os.path.isfile(os.path.join(owned, filename))}
                    for filename in PROMOTE_FILES:
                        if os.path.exists(os.path.join(owned, filename)):
                            os.replace(os.path.join(owned, filename), os.path.join(target, filename))
                    if os.path.isdir(os.path.join(owned, "identity_check")):
                        previous = os.path.join(target, "identity_check")
                        if os.path.islink(previous):
                            os.remove(previous)
                        elif os.path.exists(previous):
                            shutil.rmtree(previous)
                        os.replace(os.path.join(owned, "identity_check"), previous)
                    _validate_adapter_artifacts(target)
                    receipt_rows[name] = {"source": os.path.realpath(source),
                                          "source_file_sha256": source_hashes,
                                          "installed_file_sha256": {
                                              filename: get_publication_file_sha256(os.path.join(target, filename))
                                              for filename in PROMOTE_FILES if os.path.isfile(os.path.join(target, filename))},
                                          "installed_bundle_sha256": _get_bundle_sha256(target)}
        except OSError as error:
            if operation == "promotion":
                raise AdapterValidationError(f"Unable to stage adapter bundle: {error}") from error
            raise
        manifest = os.path.join(MODELS, "manifest.json")
        manifest_present = os.path.lexists(manifest)
        original = _read_bounded_json_bytes(manifest) if manifest_present else b""
        _save_bytes(os.path.join(workspace, "manifest.before"), original)
        if operation == "promotion":
            os.makedirs(BACKUPS, exist_ok=True)
            receipt = os.path.join(BACKUPS, stamp + ".json")
            if os.path.lexists(receipt):
                raise FileExistsError(f"promotion receipt already exists: {receipt}")
            dest = backup_dir(stamp)
            os.mkdir(dest)  # A stamp is never silently reused or overwritten.
            incomplete = os.path.join(dest, ".incomplete")
            _save_bytes(incomplete, b"backup copy is not complete")
            _sync_directory(BACKUPS)
            for name in names:
                shutil.copytree(os.path.join(MODELS, name), os.path.join(dest, name), symlinks=True)
            _sync_tree(dest)
            os.remove(incomplete)
            _sync_directory(dest)
            _sync_directory(BACKUPS)
        _sync_tree(workspace)
        _sync_directory(MODELS)
        original_hashes = {name: _get_bundle_sha256(os.path.join(MODELS, name)) for name in names}
        journal = {"version": 1, "operation": operation, "status": "pending",
                   "stamp": stamp, "workspace": os.path.basename(workspace),
                   "backup_root": os.path.realpath(BACKUPS), "names": names,
                   "manifest_present": manifest_present,
                   "original_bundle_sha256": original_hashes,
                   "manifest_sha256": hashlib.sha256(original).hexdigest()}
        atomic_json_write(journal, path)
        try:
            for name in names:
                target = os.path.join(MODELS, name)
                old = os.path.join(workspace, "originals", name)
                os.replace(target, old)
                _sync_directory(MODELS)
                _sync_directory(os.path.dirname(old))
                os.replace(os.path.join(staged, name), target)
                _sync_directory(staged)
                _sync_directory(MODELS)
            publish_metadata({name: os.path.join(MODELS, name) for name in names})
            if receipt_record is not None:
                receipt = dict(receipt_record,
                               manifest_before_sha256=hashlib.sha256(original).hexdigest(),
                               adapters=[dict(row, **receipt_rows[row["adapter"]])
                                         for row in receipt_record["adapters"]])
                atomic_json_write(receipt, os.path.join(BACKUPS, stamp + ".json"))
            journal["status"] = "committed"
            atomic_json_write(journal, path)
        except BaseException:
            _recover_publication_locked()
            raise
        _recover_publication_locked()
    finally:
        # A failed recovery owns its evidence until a later --recover succeeds.
        if not os.path.lexists(path) and os.path.isdir(workspace):
            shutil.rmtree(workspace)


def promote(names, stamp, dry_run):
    with file_lock(os.path.join(MODELS, "manifest.json")):
        if dry_run and os.path.lexists(os.path.join(MODELS, CLI_PUBLICATION_JOURNAL)):
            raise ValueError("publication recovery is required: run --recover first")
        checkpoint_recovery = _get_checkpoint_generation_recovery_command()
        if checkpoint_recovery:
            raise ValueError('checkpoint recovery is required: run ' + checkpoint_recovery)
        if is_adapter_naming_recovery_pending(MODELS):
            raise ValueError("naming recovery is required: run name_voices.py --recover")
        _recover_publication_locked()
        before = shipped_scores()
        if before is None:
            print("REFUSE promotion: unreadable shipped-score evidence", file=sys.stderr)
            return 1
        destinations = get_publication_adapter_names_locked(names)
        plan, refused = [], []
        gate_records, source_paths, shipped_gates = {}, {}, {}
        for name in names:
            _validate_component(name)
            try:
                gate_path = get_gate_result_path(name)
                expected_digest = _validate_gate_file_json(gate_path)
                gate, digest = get_campaign_gate_evidence_snapshot(gate_path)
                if expected_digest is None or digest != expected_digest:
                    raise ValueError("gate evidence changed during validation")
                _ensure_json_container_depth(gate)
                gate_records[name] = {"path": os.path.realpath(gate_path), "sha256": digest}
                shipped_gate = None
                if GATE_PREFIX == UNSEEN_PREFIX:
                    shipped_path = os.path.join(GATES, f"{UNSEEN_PREFIX}{name}__shipped.json")
                    expected_shipped_digest = _validate_gate_file_json(shipped_path)
                    shipped_gate, shipped_digest = get_campaign_gate_evidence_snapshot(shipped_path)
                    if expected_shipped_digest is None or shipped_digest != expected_shipped_digest:
                        raise ValueError("shipped gate evidence changed during validation")
                    _ensure_json_container_depth(shipped_gate)
                    shipped_gates[name] = {"path": os.path.realpath(shipped_path), "sha256": shipped_digest,
                                           "ecapa": get_shipped_unseen_score(shipped_gate)}
                ok, score, reason = check(name, before, destination=destinations[name],
                                          gate=gate, shipped_gate=shipped_gate)
                if ok:
                    source_paths[destinations[name]] = get_adapter_source(name, gate=gate)
            except (OSError, ValueError, RecursionError) as error:
                print(f"Cannot read gate evidence: {error}", file=sys.stderr)
                ok, score, reason = False, None, f"unreadable gate provenance: {error}"
            (plan if ok else refused).append((name, score, reason))
        for name, _score, reason in refused:
            print(f"  REFUSE {name[:34]:36} {reason}")
        for name, _score, reason in plan:
            print(f"  ready  {name[:34]:36} {reason}")
        if not plan:
            print("\nnothing to promote")
            return 1
        if dry_run:
            print(f"\ndry run - {len(plan)} would be promoted, no adapters changed")
            return 0
        record = {"promoted_at": stamp, "backup": backup_dir(stamp), "min_ecapa": MIN_ECAPA,
                  "gate_campaign": next((campaign for campaign, prefix in GATE_CAMPAIGNS.items()
                                         if prefix == GATE_PREFIX), GATE_PREFIX),
                  "gate_prefix": GATE_PREFIX,
                  "adapters": [{"adapter": destinations[n], "gate_ecapa": score,
                                "shipped_ecapa": before.get(n),
                                "comparison_shipped_ecapa": shipped_gates[n]["ecapa"] if n in shipped_gates else before.get(n),
                                "gate_artifact": gate_records[n],
                                **({"shipped_gate_artifact": shipped_gates[n]} if n in shipped_gates else {}),
                                **({"evidence_adapter": n} if destinations[n] != n else {})}
                               for n, score, _reason in plan]}
        try:
            _apply_publication([destinations[n] for n, _s, _r in plan], stamp, "promotion",
                               lambda staged: update_manifest({destinations[n]: score for n, score, _r in plan},
                                                              stamp, source_paths=staged),
                               receipt_record=record, sources=source_paths,
                               source_names={destinations[n]: n for n, _s, _r in plan})
        except AdapterValidationError as error:
            print(f"REFUSE promotion: unable to stage valid adapter: {error}")
            return 1
        print(f"\npromoted {len(plan)}; receipt {os.path.join(BACKUPS, stamp + '.json')}")
        print(f"rollback: python promote_adapters.py --rollback {stamp}")
        return 0


def update_manifest(promoted, stamp, source_paths=None):
    """Record on each entry that its weights were replaced, and by what."""
    path = os.path.join(MODELS, "manifest.json")
    entries = _load_manifest_entries_locked(path)
    for entry in entries:
        entry_id = entry.get("id")
        if not isinstance(entry_id, str):
            continue
        score = promoted.get(entry_id)
        if score is None:
            continue
        if not is_finite_score(score):
            raise ValueError(f"promoted score must be a finite real number: {entry_id!r}")
        source = (source_paths.get(entry_id) if source_paths is not None
                  else get_adapter_source(entry_id))
        meta = os.path.join(source, "training_meta.json") if source else ""
        if meta and os.path.lexists(meta):
            fresh = _load_training_meta(meta)
            for field in _TRAINING_META_FIELDS:
                if field in fresh:
                    entry[field] = fresh[field]
            if "num_samples" in fresh:
                entry["sample_count"] = fresh["num_samples"]
        entry["retrained_at"] = stamp
        entry["gate_ecapa"] = score
    atomic_json_write(entries, path)
    print(f"  manifest updated for {len(promoted)} entries")


def revert_manifest(names, stamp, backup_names=None):
    """Undo what update_manifest recorded, from the receipt and the backups.

    WHY THIS IS NOT OPTIONAL. `shipped_scores` PREFERS manifest `gate_ecapa`
    over the fidelity file, and `check` refuses to promote anything that does
    not beat the shipped score. Leaving the retrained score in the manifest
    after the weights were restored means the next promotion compares against
    a number the shipped weights do not have - a phantom baseline, set higher
    than reality, so a genuine improvement gets refused. The old code printed
    a NOTE about this and left it to the reader.

    The receipt records each adapter's pre-promotion `shipped_ecapa`, and the
    backup holds its original training_meta.json, so both halves of what
    update_manifest overwrote are recoverable.
    """
    path = os.path.join(MODELS, "manifest.json")
    if not os.path.lexists(path):
        return 0
    receipt_path = os.path.join(BACKUPS, f"{stamp}.json")
    previous = {}
    if os.path.lexists(receipt_path):
        try:
            previous = _load_receipt_previous_scores(receipt_path)
        except (OSError, ValueError):
            previous = {}
    entries = _load_manifest_entries_locked(path)
    reverted = 0
    for entry in entries:
        name = entry.get("id")
        if not isinstance(name, str) or name not in names:
            continue
        backup_name = (backup_names or {}).get(name, name)
        meta = os.path.join(backup_dir(stamp), backup_name, "training_meta.json")
        if os.path.lexists(meta):
            original_loaded = True
            try:
                original = _load_training_meta(meta)
            except (OSError, ValueError):
                original = {}
                original_loaded = False
            for field in _TRAINING_META_FIELDS:
                if field in original:
                    entry[field] = original[field]
                elif original_loaded:
                    entry.pop(field, None)
            if "num_samples" in original:
                entry["sample_count"] = original["num_samples"]
        entry.pop("retrained_at", None)
        if previous.get(backup_name) is not None:
            entry["gate_ecapa"] = previous[backup_name]
        else:
            # Either the receipt is gone, or the adapter had no shipped score
            # before promotion. Removing the key is the honest option: it falls
            # back to the measured fidelity file rather than leaving a score
            # that belongs to weights no longer installed.
            entry.pop("gate_ecapa", None)
        reverted += 1
    atomic_json_write(entries, path)
    return reverted


def rollback(stamp):
    with file_lock(os.path.join(MODELS, "manifest.json")):
        checkpoint_recovery = _get_checkpoint_generation_recovery_command()
        if checkpoint_recovery:
            raise ValueError('checkpoint recovery is required: run ' + checkpoint_recovery)
        if is_adapter_naming_recovery_pending(MODELS):
            raise ValueError("naming recovery is required: run name_voices.py --recover")
        _recover_publication_locked()
        _validate_component(stamp)
        dest = backup_dir(stamp)
        if not os.path.isdir(dest) or is_link_or_junction(dest):
            print(f"no backup at {dest}")
            return 1
        names = sorted(os.listdir(dest))
        destinations = get_publication_adapter_names_locked(names)
        for name in names:
            _validate_component(name)
            source, target = os.path.join(dest, name), os.path.join(MODELS, destinations[name])
            if (not os.path.isdir(source) or is_link_or_junction(source)
                    or not os.path.isdir(target) or is_link_or_junction(target)):
                raise ValueError(f"invalid rollback adapter: {name}")
        _apply_publication(list(destinations.values()), stamp, "rollback",
                           lambda _staging: revert_manifest(set(destinations.values()), stamp,
                               backup_names={current: old for old, current in destinations.items()}),
                           sources={destinations[name]: os.path.join(dest, name) for name in names})
        print(f"restored {len(names)} adapters from {stamp}")
        return 0


def recover_publication():
    with file_lock(os.path.join(MODELS, "manifest.json")):
        checkpoint_recovery = _get_checkpoint_generation_recovery_command()
        if checkpoint_recovery:
            raise ValueError('checkpoint recovery is required: run ' + checkpoint_recovery)
        if is_adapter_naming_recovery_pending(MODELS):
            raise ValueError("naming recovery is required: run name_voices.py --recover")
        return _recover_publication_locked()


def main():
    global GATE_PREFIX
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--adapters", nargs="*", default=None,
                    help="default: every adapter with a passing gate artifact")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--rollback", metavar="STAMP")
    ap.add_argument("--recover", action="store_true", help="recover an interrupted publication without promoting")
    ap.add_argument("--gate-campaign", choices=tuple(GATE_CAMPAIGNS),
                    default="promote",
                    help="select the independently generated gate campaign")
    args = ap.parse_args()

    if args.recover:
        recover_publication()
        return 0

    if args.rollback:
        return rollback(args.rollback)

    GATE_PREFIX = GATE_CAMPAIGNS[args.gate_campaign]
    names = args.adapters
    if not names:
        import glob
        names = sorted(os.path.basename(p)[len(GATE_PREFIX):-len(".json")]
                       for p in glob.glob(os.path.join(
                           GATES, f"{GATE_PREFIX}*.json")))
        if GATE_PREFIX == UNSEEN_PREFIX:
            names = sorted(n[:-len("__clean")] for n in names if n.endswith("__clean"))
    if not names:
        print("no gate artifacts found")
        return 1
    stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    return promote(names, stamp, args.dry_run)


if __name__ == "__main__":
    sys.exit(main())
