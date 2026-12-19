#!/usr/bin/env python3
"""Audit every legacy ExperimentRecord artifact against current evidence."""
import argparse
import collections
import difflib
import hashlib
import json
import os
import subprocess
import sys

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.join(REPO, "app"))
from tools.audit.audit_experiment_artifacts import tracked_state  # noqa: E402
from experiments.manifest import ExperimentRecord  # noqa: E402
from experiments.provenance import (  # noqa: E402
    check_harness_provenance,
    is_valid_ancestry_rewritten_to,
    is_valid_gold_rewritten_from,
    is_valid_rewritten_from,
    load_history_rewrite_record,
)
from experiments.scoring import alias_groups, same_speaker  # noqa: E402

STRUCTURAL = os.path.join(
    REPO, "ab_test_runtime", "audit", "artifact_structural_audit.json")
EXPERIMENTS = os.path.join(REPO, "ab_test_runtime", "experiments")
DEFAULT_JSON = os.path.join(
    REPO, "ab_test_runtime", "audit", "legacy_attribution_audit.json")
DEFAULT_MD = os.path.join(REPO, "LEGACY_ATTRIBUTION_AUDIT_2026-08-05.md")

FAMILY_LIMITS = {
    "batch_alignment": "One book. Where a batch is CUT is not where a batch is SIZED; this cannot be read as a batching policy.",
    "batch_contiguity": "Isolates companion ordering, not end-to-end production quality.",
    "booknlp_baseline": "An external baseline on one PDNC book, recorded with no notes field. Its provenance is thinner than every other family here; treat it as a reference point, not a measurement of ours.",
    "cascade": "Live end-to-end routing whose decisions come from answers produced in the SAME run, so routing and outcome are not independent. Offline pricing is a prediction, not a control arm.",
    "distill_eval": "LoRA adapter arms that share one loaded model and differ only by peft disable_adapter(), scored on Japanese light-novel gold books. Three limits travel with every number here. (1) Light novels in translation only - nothing in this family speaks to PDNC or Chinese. (2) A single-book arm is 88 scoreable rows on setcx18, where a five-point gap is about five rows; the 14B strength ladder\'s +14.8 at r32 against +9.1 at the shipped r16 is exactly that size. (3) Measured 2026-09-03: every PDNC-trained adapter in this family learned from a corpus where 18.1% of rows carried apostrophes stripped to spaces upstream, which caps the TUNED arm and not the base one, so the deltas are a floor rather than the adapter\'s ceiling.",
    "batch_size": "Accuracy and throughput must be considered together; books differ.",
    "because_production": "A justification field test; explanations are not confidence estimates.",
    "candidate_id": "One model/corpus comparison; opaque IDs do not prove general naming gains.",
    "closed_set": "Oracle candidate arms are invalid for current claims because their lists used superseded labels.",
    "committed_history": "Oracle history is an upper bound and is not shippable state.",
    "context_width": "A harness diagnostic; production-path confirmation is separate.",
    "context_width_production": "Book-specific repeats; report each book/repeat rather than pooling.",
    "grammar_constraint": "Roster-valid output does not establish correct speaker identity.",
    "joint_scene": "Joint and shuffled controls answer ordering only within the tested fixtures.",
    "lora_serving_eval": "Two gold books and one serving stack; not a universal adapter claim.",
    "narrator_prior": "A predeclared book-contrast test, not a general narrator rule.",
    "pdnc_context_evidence": "A five-book English PDNC pilot at 120 lines per book whose arms differ by 5 correct lines in 600 (57.7% vs 58.5%); sized to decide whether the confirmatory run is worth doing, not to establish an effect, and no confirmatory run exists.",
    "pdnc_sequence": "A five-book English PDNC pilot at 120 lines per book; sequence-aware resolution beats baseline by 14 correct lines in 600 (57.7% vs 60.0%), which is a reason to run the confirmatory arm, not a result.",
    "pdnc_targeted_sequence": "A pilot on five newly-opened PDNC books, 120 lines each; the three arms span 8 correct lines in 600 (73.5% / 74.5% / 74.8%), inside noise, and the books were previously sealed so this is also their first exposure.",
    "pdnc_evidence": "A five-book English PDNC pilot, 120 lines per book, run 2026-08-18: baseline 58.5% against evidence 59.5% overall (351 vs 357 correct of 600), conditional 59.0% vs 61.1%. Six lines apart on a pre-declared gate the arm did NOT clear, so the twenty-book confirmatory set stayed sealed - which is the pilot working, not a result. Nothing here supports a claim that supplying evidence spans helps attribution; it is the reason not to spend the confirmatory run.",
    "pdnc_narrator_prior": "Two books and 120 rows per book with an explicitly supplied narrator identity; not a general held-out attribution result.",
    "qwen38_forced_choice": "Sixteen rows SELECTED for being tuned-empty and base-answered - conditioned on the outcome it is asked about. It can show whether the answer was recoverable on those rows; it cannot estimate any rate, because the denominator was chosen after seeing the result.",
    "reasoning_arms": "Reasoning/justification settings are model- and serving-stack-specific.",
    "reasoning_check": "Justification disagreement is a routing signal, not calibrated confidence.",
    "reexamine": "Selected previously negative results; selection prevents broad inference.",
    "two_stage_attribution": "Three English PDNC books (Pride and Prejudice, The Awakening, The Sign of the Four), 2,494 quotes, one request per quote with the cast supplied, qwen3-14b, 2026-08-19: 54.5% against the one-pass baseline of 83.6% on these SAME books. The arm is 29 points WORSE, so this is evidence against this design, not for it - and it is one form (cast-supplied, single request) of one model, not two-stage attribution in general. The internal split is the interesting part and is also the reason not to read the headline alone: Explicit quotes, where the text names the speaker, score 52.9% - LOWER than Anaphoric at 61.7%. A method that misses half the cases the text answers outright is not a weaker method, it is a broken one, and the number to quote is that contrast rather than the 54.5%.",
    "roster_quality": "Gold-roster arms are upper bounds and not deployable inputs.",
    "roster_warmup": "Book-quartile diagnostic; oracle roster is not deployable.",
    "scene_cast": "Scene-cast extraction and attribution effects cannot be conflated.",
    "segmentation_crossover": "Factorial diagnostic on one book; retain repeat-level uncertainty.",
    "tag_priority": "Prompt rule effects vary by book/model and require per-book reporting.",
    "two_by_two": "The two factors are not independent; this prices context, not batching.",
    "voting": "Voting cost and routing coverage accompany accuracy; no pooled policy claim.",
}


def _sha256(data):
    return hashlib.sha256(data).hexdigest()


def _commit_is_in_history(commit):
    if not commit:
        return False
    try:
        result = subprocess.run(
            ["git", "merge-base", "--is-ancestor", commit, "HEAD"], cwd=REPO,
            env={**os.environ, "GIT_NO_LAZY_FETCH": "1", "GIT_TERMINAL_PROMPT": "0"},
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=10)
    except (OSError, subprocess.TimeoutExpired):
        return None
    return result.returncode == 0 if result.returncode in (0, 1) else None


def _git_commit_is_in_history(git):
    """Check whether a git provenance block's commit is an ancestor of HEAD.

    Rewrite metadata is accepted only when it is bound to the
    history_rewrite.json record committed at HEAD, which only the re-anchor
    tool writes and only during a real history rewrite. Before a rewrite there
    is no record, so a hand-written field changes nothing. `rewritten_from`
    must carry the record's commit-map digest, and the block's own (re-anchored)
    `commit` must still be an ancestor. `ancestry_rewritten_to` must carry the
    same digest, its `(from_commit, commit)` pair must be listed in the record,
    its `from_commit` must not be an ancestor of HEAD, and its `commit` must be.

    Whether the old commit object is still present locally is deliberately not
    asked. Clones keep pre-rewrite objects in reflogs after a fetch and reset,
    and this audit is committed, so its answer must not depend on one
    checkout's object database. Fails closed if any rewrite metadata is
    malformed or unbound.
    """
    if not isinstance(git, dict):
        return False
    if "rewritten_from" in git and "ancestry_rewritten_to" in git:
        return False
    if "rewritten_from" in git:
        rf = git["rewritten_from"]
        if not is_valid_rewritten_from(rf):
            return False
        record = load_history_rewrite_record(REPO)
        if record is None or rf["map_sha256"] != record["map_sha256"]:
            return False
    commit = git.get("commit")
    if "ancestry_rewritten_to" in git:
        if git.get("dirty") is not True:
            return False
        ancestry = git["ancestry_rewritten_to"]
        if not is_valid_ancestry_rewritten_to(ancestry, commit):
            return False
        record = load_history_rewrite_record(REPO)
        if record is None or ancestry["map_sha256"] != record["map_sha256"]:
            return False
        if (ancestry["from_commit"], ancestry["commit"]) not in record["ancestry_pairs"]:
            return False
        # A missing old object makes git error out (None): that is the normal
        # state of a fresh clone after the rewrite, and it is not an ancestor.
        if _commit_is_in_history(commit) is True:
            return False
        return _commit_is_in_history(ancestry["commit"])
    return _commit_is_in_history(commit)


def _gold_hash_matches(raw_sha256, meta):
    """Compare a gold fixture digest against recorded meta, validating re-anchor state."""
    if "gold_rewritten_from" in meta:
        grf = meta["gold_rewritten_from"]
        if not is_valid_gold_rewritten_from(grf):
            return False
        record = load_history_rewrite_record(REPO)
        if record is None or grf["map_sha256"] != record["map_sha256"]:
            return False
    return raw_sha256 == meta.get("gold_sha256")


def is_path_within_repo(path):
    """Return whether path resolves inside this checkout."""
    try:
        return os.path.commonpath(
            [os.path.realpath(REPO), os.path.realpath(path)]) == os.path.realpath(REPO)
    except (OSError, ValueError):
        return False


def names_path_inside_repo(path):
    """Return whether path, unresolved, names a location inside this checkout.

    A gold path that is itself a link must reach the link validation below
    rather than be dropped as "outside the checkout", because its target's
    bytes have not been inspected yet.
    """
    try:
        return os.path.commonpath(
            [os.path.abspath(REPO), os.path.abspath(path)]) == os.path.abspath(REPO)
    except (OSError, ValueError):
        return False


LINK_MODE = "120000"


class GoldPathRefused(RuntimeError):
    """A gold fixture whose pointer cannot be trusted is refused, not skipped.

    "available": False has one meaning in this audit - a clean checkout cannot
    see the fixture. It must not also absorb "the fixture is here but its bytes
    are not the tracked pointer, or that pointer leaves the checkout". That is
    the plausible-looking fallback Rule 21 warns about: a configuration fault
    would be reported as evidence that simply is not present.
    """


def _blob_oid(data, object_id):
    """Git's blob hash for DATA, in the object format OBJECT_ID declares.

    The width of the index object id is Git's own answer to which format this
    repository uses (40 hex is sha1, 64 is sha256), so the digest costs no
    extra subprocess per file and cannot disagree with the entry it is
    compared against. An id of any other width is refused rather than hashed.
    """
    algorithm = {40: "sha1", 64: "sha256"}.get(len(object_id))
    if algorithm is None:
        raise GoldPathRefused(
            f"index object id {object_id!r} is not a Git object id")
    hasher = hashlib.new(algorithm)
    hasher.update(b"blob %d\0" % len(data))
    hasher.update(data)
    return hasher.hexdigest()


def _index_entry(rel):
    """-> (mode, blob) for exactly one index entry, None when Git cannot answer.

    Same offline posture as _commit_is_in_history: no lazy fetch, no terminal
    prompt, bounded. More than one entry for one path is an unmerged index
    (stages 1/2/3) and cannot say which pointer is authoritative.
    """
    try:
        result = subprocess.run(
            ["git", "ls-files", "-s", "-z", "--", rel], cwd=REPO,
            env={**os.environ, "GIT_NO_LAZY_FETCH": "1", "GIT_TERMINAL_PROMPT": "0"},
            capture_output=True, timeout=10)
    except (OSError, subprocess.SubprocessError):
        return None
    if result.returncode != 0:
        return None
    records = [record for record in result.stdout.split(b"\0") if record]
    if not records:
        return None
    if len(records) != 1:
        raise GoldPathRefused(
            f"gold path {rel!r} has {len(records)} index entries; an unmerged "
            "or ambiguous index cannot name one gold file")
    fields = records[0].split(b" ", 2)
    if len(fields) != 3:
        raise GoldPathRefused(f"gold path {rel!r} has an unreadable index entry")
    return (fields[0].decode("ascii", "replace"),
            fields[1].decode("ascii", "replace"))


def _unsafe_link_target(target):
    """Whether a link target may ever be followed. One answer, one place."""
    if not target or target != target.strip():
        return True
    if any(char in target for char in "\0\n\r"):
        return True
    if target.startswith(("/", "\\")):
        return True
    if os.path.isabs(target) or os.path.splitdrive(target)[0]:
        return True
    if len(target) > 1 and target[1] == ":":
        return True
    return ".." in target.replace("\\", "/").split("/")


def _resolve_tracked_link(path, rel, pointer):
    """-> the gold path a tracked 120000 entry names, from its POINTER bytes.

    Four fixtures are committed as mode-120000 links. On a POSIX checkout
    open() follows them and the audit reads the target's bytes; where
    core.symlinks=false - the supported Windows CI path - the same commit
    materialises each link as a small plain-text file holding the target name.
    BOTH forms are validated here, against the index, so a link retargeted in
    the working tree cannot pass on the platform that happens to support
    links: the pointer bytes - os.readlink() there, the materialised file here
    - must equal the index blob of a 120000 entry.

    Only the TRACKED pointer is honoured. "These bytes are not JSON" is also
    true of a truncated fixture and of a hand-edited pointer, so the working
    bytes must equal the index blob of a 120000 entry, and the target must be
    one tracked regular file inside this checkout, reached without an absolute
    or '..' step and without a second link. Everything else is refused.
    """
    entry = _index_entry(rel)
    if entry is None:
        raise GoldPathRefused(
            f"gold path {rel!r} is not JSON and Git cannot confirm it is a "
            "tracked link")
    mode, blob = entry
    if mode != LINK_MODE or blob != _blob_oid(pointer, blob):
        raise GoldPathRefused(
            f"gold path {rel!r} is not JSON and is not the tracked link it "
            "claims to be")
    try:
        target = pointer.decode("utf-8")
    except UnicodeDecodeError:
        raise GoldPathRefused(
            f"gold path {rel!r} holds an undecodable link target") from None
    if _unsafe_link_target(target):
        raise GoldPathRefused(
            f"gold link {rel!r} -> {target!r} is unsafe to follow")
    resolved = os.path.normpath(os.path.join(
        os.path.dirname(path), *target.replace("\\", "/").split("/")))
    if not is_path_within_repo(resolved):
        raise GoldPathRefused(
            f"gold link {rel!r} -> {target!r} escapes this checkout")
    target_rel = os.path.relpath(resolved, REPO).replace(os.sep, "/")
    if target_rel == rel or tracked_state(target_rel, REPO) != "tracked":
        raise GoldPathRefused(
            f"gold link {rel!r} -> {target!r} does not name a tracked file in "
            "this checkout")
    target_entry = _index_entry(target_rel)
    if target_entry is None:
        raise GoldPathRefused(
            f"gold link {rel!r} -> {target!r} cannot be confirmed by Git")
    if target_entry[0] == LINK_MODE:
        raise GoldPathRefused(
            f"gold link {rel!r} -> {target!r} is another link, not a chain")
    if os.path.islink(resolved):
        raise GoldPathRefused(
            f"gold link {rel!r} -> {target!r} is a link on disk but a regular "
            "file in Git")
    if not os.path.isfile(resolved):
        raise GoldPathRefused(
            f"gold link {rel!r} -> {target!r} is not a regular file")
    return resolved


def _require_gold_object(fixture, rel):
    if not isinstance(fixture, dict):
        raise GoldPathRefused(f"gold fixture {rel!r} is not a JSON object")
    return fixture


def read_gold_fixture(path, rel):
    """Read a gold fixture once: -> (raw bytes, parsed fixture).

    THE ONE READER. The audit and the results index's --rescore-repeats both
    come through here, so neither can grow a second resolver for the 120000
    pointer that the other would not honour.

    An ordinary JSON fixture is opened and parsed exactly once. A pointer is
    opened once to prove its bytes are the tracked link, and only then is its
    target opened - the only way to know a file is a pointer is to look at
    what it holds. The returned bytes are always the TARGET's bytes, because
    that is what the artifact's gold_sha256 was computed from on the machine
    that scored it.
    """
    if os.path.islink(path):
        resolved = _resolve_tracked_link(
            path, rel, os.fsencode(os.readlink(path)))
    else:
        with open(path, "rb") as handle:
            raw = handle.read()
        try:
            fixture = json.loads(raw)
        except ValueError:
            resolved = _resolve_tracked_link(path, rel, raw)
        else:
            return raw, _require_gold_object(fixture, rel)
    with open(resolved, "rb") as handle:
        raw = handle.read()
    target = os.path.relpath(resolved, REPO)
    try:
        fixture = json.loads(raw)
    except ValueError as error:
        raise GoldPathRefused(
            f"gold link {rel!r} -> {target!r} is not JSON") from error
    return raw, _require_gold_object(fixture, rel)


def _current_gold(meta, rows):
    """Compare an artifact's rows against the gold it was scored on.

    ONLY IF THAT GOLD IS IN THE REPOSITORY. This audit is committed, so a
    classification derived from a fixture that exists on one machine is not a
    fact about the evidence - it is a fact about that machine, and CI
    regenerating the file gets a different answer. ab_test_runtime/pdnc_inputs
    is 6.5 MB of untracked PDNC fixtures today, and four artifacts' verdicts
    moved between supported_measurement and historical_only depending purely
    on whether the machine happened to have them.

    Same reasoning as indexable_artifacts in audit_experiment_artifacts.py,
    and the same borrowed distinction: DVC hashes a stage's declared `deps`
    rather than asking whether the tree is dirty, so what a run was scored
    against is pinned by content instead of by the machine's mood. Gold is a
    dep in that sense - it just cannot be pinned by a machine nobody else can
    read the file from.

    "Untracked" and "absent" must produce the SAME record, because a clean
    checkout cannot tell them apart: the untracked file simply is not there.
    Recording the difference is what broke the first attempt at this fix - the
    machine holding the fixture wrote an extra field that CI could never
    reproduce. Which artifacts have gold on this machine but not in the
    repository is reported by --check on stderr, where it is a message to the
    person running it rather than content in a shared file.
    """
    rel = str(meta.get("gold_path") or "")
    path = os.path.join(REPO, rel)
    result = {"available": False, "hash_changed": None, "missing_rows": None,
              "expected_changed_rows": None, "correctness_changed_rows": None}
    if not rel or not names_path_inside_repo(path):
        return result
    if not os.path.islink(path) and not is_path_within_repo(path):
        return result
    # Skip ONLY on a definite "untracked". Outside a repository git cannot
    # answer, and refusing to read the fixture there would mean auditing
    # nothing while reporting success.
    if not os.path.islink(path) and not os.path.isfile(path):
        return result
    if tracked_state(rel, REPO) == "untracked":
        return result
    # A materialised pointer and a real symlink take the same validation path,
    # and an unsafe or edited one raises GoldPathRefused rather than being
    # skipped: "this checkout cannot see the fixture" is a different answer.
    raw, fixture = read_gold_fixture(path, rel)
    entries = {entry["id"]: entry for entry in fixture.get("entries", [])}
    groups = alias_groups(fixture)
    missing = expected_changed = correctness_changed = 0
    for row in rows:
        row_id = str(row.get("id", "")).split(":")[-1]
        entry = entries.get(row_id)
        if entry is None:
            missing += 1
            continue
        expected = entry.get("expected_speaker")
        expected_changed += str(row.get("expected") or "").upper() != \
            str(expected or "").upper()
        rescored = bool(row.get("predicted")) and same_speaker(
            expected, row.get("predicted"), groups)
        correctness_changed += rescored != bool(row.get("correct"))
    result.update({
        "available": True,
        "hash_changed": not _gold_hash_matches(_sha256(raw), meta),
        "line_count_changed": len(entries) != meta.get("gold_lines"),
        "missing_rows": missing,
        "expected_changed_rows": expected_changed,
        "correctness_changed_rows": correctness_changed,
    })
    return result


def _harness_provenance_problem(git):
    """Return a problem string if a claimed ancestor commit cannot reproduce its harness.

    Prevents promoting an unverified artifact by editing meta.git.commit to an
    arbitrary ancestor of HEAD. Runs only when commit ancestry is already
    verified in HEAD's history, so unreachable objects retained in one local
    clone never affect the committed audit. A working-tree-only match is
    refused for the same reason: the committed audit must not depend on
    uncommitted edits.
    """
    status, detail = check_harness_provenance({"git": git}, repo=REPO)
    if status == "verified":
        if detail.startswith("harness reproduced at WORKTREE"):
            return "verified: harness matched only the uncommitted worktree"
        return None
    return f"{status}: {detail}"


def inspect_artifact(name):
    path = os.path.join(EXPERIMENTS, name)
    with open(path, encoding="utf-8") as handle:
        doc = json.load(handle)
    meta, rows = doc["meta"], doc["rows"]
    malformed = (not isinstance(rows, list) or any(
        not isinstance(row, dict) or not isinstance(row.get("arm"), str)
        or not row["arm"] or type(row.get("correct")) is not bool
        or "in_candidates" not in row
        for row in rows))
    if malformed:
        family = meta.get("experiment")
        return {"artifact": name, "family": family,
                "rows": len(rows) if isinstance(rows, list) else 0,
                "arms": [], "classification": "exploratory",
                "dirty": bool((meta.get("git") or {}).get("dirty")),
                "problems": ["Malformed rows: arm must be a nonempty string, correct a JSON boolean, and in_candidates present"],
                "current_gold": {"available": False},
                "semantic_limit": FAMILY_LIMITS.get(family, "Malformed artifact; no measurement supported")}
    record = ExperimentRecord.__new__(ExperimentRecord)
    record.meta, record.rows = meta, rows
    problems = list(record.validate())
    if record.summary() != doc.get("summary"):
        problems.append("saved summary differs from row recomputation")
    git = meta.get("git") or {}
    in_history = _git_commit_is_in_history(git)
    # An unrelated local object and an object absent from a fresh clone both
    # lack verified ancestry. Their shared audit record must not depend on
    # unreachable objects retained in one checkout's object database.
    if in_history is not True:
        problems.append("recorded commit ancestry is not verified in current history")
    elif "ancestry_rewritten_to" not in git or git.get("dirty") is not True:
        prov_problem = _harness_provenance_problem(git)
        if prov_problem:
            problems.append(
                f"recorded commit harness provenance is not verified ({prov_problem})")
    if meta.get("validation") != "ok":
        problems.append("artifact validation is not ok")
    gold = _current_gold(meta, rows)
    core = bool(problems)
    score_stale = bool(gold.get("correctness_changed_rows") or
                       gold.get("missing_rows"))
    # WHAT MAKES A MEASUREMENT PROVISIONAL IS THE ANSWERS MOVING, NOT THE BYTES.
    # This used to key on hash_changed, a sha256 of the whole gold file, so
    # correcting a description field downgraded every measurement scored against
    # that book. On 2026-08-06 fixing one false sentence - the gold said
    # "Hand-labelled" when its own status field said no human read the passages -
    # took supported_measurement from 39 to 1 without a single label changing.
    #
    # That is an incentive to leave documentation wrong, so the check now asks
    # whether the ANSWERS moved: a changed expected_speaker, or a different
    # number of rows. Alias edits are not missed by this - they change scoring,
    # which correctness_changed_rows already catches above as historical_only.
    # hash_changed is still recorded, because "these bytes differ" is true and
    # worth knowing; it just no longer decides the classification alone.
    answers_changed = bool(gold.get("expected_changed_rows") or
                           gold.get("line_count_changed"))
    if core:
        classification = "exploratory"
    elif score_stale:
        classification = "historical_only"
    elif (meta.get("git") or {}).get("dirty") or answers_changed:
        classification = "provisional"
    else:
        classification = "supported_measurement"
    family = meta.get("experiment")
    if family not in FAMILY_LIMITS:
        raise RuntimeError(f"no declared semantic limit for family {family!r}")
    return {
        "artifact": name, "family": family, "rows": len(rows),
        "arms": sorted({row["arm"] for row in rows}),
        "classification": classification,
        "dirty": bool((meta.get("git") or {}).get("dirty")),
        "problems": sorted(set(problems)), "current_gold": gold,
        "semantic_limit": FAMILY_LIMITS[family],
    }


def build_audit():
    with open(STRUCTURAL, "rb") as handle:
        structural_sha256 = _sha256(handle.read())
    with open(STRUCTURAL, encoding="utf-8") as handle:
        structural = json.load(handle)
    names = [row["artifact"] for row in structural["artifacts"]
             if row["classification"] == "provisional"]
    artifacts = [inspect_artifact(name) for name in sorted(names)]
    if len(artifacts) != len(names) or len({r["artifact"] for r in artifacts}) != len(names):
        raise RuntimeError("legacy audit did not cover every provisional structural artifact")
    return {
        "scope": "legacy ExperimentRecord artifacts; integrity and current-gold compatibility, not perceptual evidence",
        "source_structural_sha256": structural_sha256,
        "summary": dict(sorted(collections.Counter(
            row["classification"] for row in artifacts).items())),
        "artifacts": artifacts,
    }


def render_markdown(audit):
    lines = ["# Legacy attribution audit — 2026-08-05", "",
             f"All {len(audit['artifacts'])} legacy-metadata artifacts are listed exactly once. "
             "Classification describes whether the recorded measurement can be "
             "used with today's fixtures; it does not turn accuracy into a "
             "product or perceptual conclusion.", "",
             "## Counts", ""]
    for key, value in audit["summary"].items():
        lines.append(f"- `{key}`: {value}")
    lines += ["", "`historical_only` means current-gold rescoring changes at "
              "least one judgment or cannot map at least one row. Original files "
              "remain preserved; their saved summaries were not rewritten.", "",
              "## Per-artifact audit", "",
              "| artifact | family | class | rows | changed scores | unmapped | dirty | problems |",
              "|---|---|---|---:|---:|---:|---|---|"]
    for row in audit["artifacts"]:
        gold = row["current_gold"]
        lines.append("| `{}` | {} | {} | {} | {} | {} | {} | {} |".format(
            row["artifact"], row["family"], row["classification"], row["rows"],
            gold.get("correctness_changed_rows"), gold.get("missing_rows"),
            row["dirty"], "; ".join(row["problems"])))
    lines += ["", "## Family-level interpretation limits", ""]
    for family, limit in sorted(FAMILY_LIMITS.items()):
        lines.append(f"- `{family}`: {limit}")
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--json", default=DEFAULT_JSON)
    parser.add_argument("--markdown", default=DEFAULT_MD)
    args = parser.parse_args()
    audit = build_audit()
    markdown = render_markdown(audit)
    # Local-only gold is a message to the operator, never content in the file:
    # it says "these verdicts could be sharper if you committed the fixture",
    # and it is the only place that information can live without making the
    # audit machine-dependent.
    local_only = sorted({
        rel for rel in (
            str(json.load(open(os.path.join(EXPERIMENTS, row["artifact"]),
                               encoding="utf-8"))["meta"].get("gold_path") or "")
            for row in audit["artifacts"])
        if rel and is_path_within_repo(os.path.join(REPO, rel))
        and os.path.isfile(os.path.join(REPO, rel))
        and tracked_state(rel, REPO) == "untracked"})
    if local_only:
        print(f"note: {len(local_only)} gold fixture(s) exist here but are not "
              f"tracked, so artifacts scored on them are audited without gold:",
              file=sys.stderr)
        for rel in local_only[:5]:
            print(f"  {rel}", file=sys.stderr)
    if args.check:
        with open(args.json, encoding="utf-8") as handle:
            existing = json.load(handle)
        with open(args.markdown, encoding="utf-8") as handle:
            existing_md = handle.read()
        if existing != audit or existing_md != markdown:
            existing_json = json.dumps(
                existing, indent=2, ensure_ascii=False, sort_keys=True).splitlines()
            expected_json = json.dumps(
                audit, indent=2, ensure_ascii=False, sort_keys=True).splitlines()
            for line in difflib.unified_diff(
                    existing_json, expected_json,
                    fromfile="committed legacy audit",
                    tofile="regenerated legacy audit", lineterm=""):
                print(line, file=sys.stderr)
            for line in difflib.unified_diff(
                    existing_md.splitlines(), markdown.splitlines(),
                    fromfile="committed legacy audit markdown",
                    tofile="regenerated legacy audit markdown", lineterm=""):
                print(line, file=sys.stderr)
            raise SystemExit("legacy attribution audit is stale")
        print(f"legacy attribution audit is current ({len(audit['artifacts'])} artifacts)")
        return
    from utils import atomic_json_write
    atomic_json_write(audit, args.json, newline="\n", allow_nonatomic_fallback=False)
    tmp = args.markdown + ".tmp"
    with open(tmp, "w", encoding="utf-8", newline="\n") as handle:
        handle.write(markdown)
    os.replace(tmp, args.markdown)
    print(f"wrote {len(audit['artifacts'])} artifacts; {audit['summary']}")


if __name__ == "__main__":
    main()
