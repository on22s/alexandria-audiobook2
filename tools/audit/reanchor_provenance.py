#!/usr/bin/env python3
"""Re-anchor experiment provenance blocks and gold hashes after a Git history rewrite.

Given the pre-rewrite archive repository, the rewritten repository, the
`git filter-repo` commit-map, and a working tree checked out at the rewritten
tip, this tool:

1. Finds every provenance block (`{"git": {...}}`) in tracked JSON files.
2. For each block that verifies against `--archive` via
   `check_harness_provenance`, maps `git.commit` through `--commit-map`,
   recomputes `git.harness_sha256` at the mapped source commit using the stored
   `harness_sha256_scheme` (preserving legacy raw-byte hashing when absent),
   rebuilds `git.harness_commit_proof` if present, and preserves the pre-rewrite
   values in `git.rewritten_from = {commit, harness_sha256, map_sha256}`.
3. Leaves blocks that do not verify against `--archive` with their original
   `commit`, `harness_sha256`, and status (`unverifiable` or `inconsistent`).
   For an `unverifiable` block whose recorded commit was an ancestor of the
   archive's HEAD, records `git.ancestry_rewritten_to` so the legacy attribution
   audit preserves history ancestry without making the harness verify.
4. For tracked artifacts whose `meta.gold_sha256` (or `meta.gold_files`) matched
   the archive gold fixture at HEAD, records the rewritten digest alongside the
   original in `meta.gold_rewritten_from`.
5. Writes `ab_test_runtime/audit/history_rewrite.json` with the commit-map
   sha256, every `(from_commit, commit)` ancestry pair it vouched for, and the
   number of re-anchored provenance blocks. The legacy attribution audit
   accepts rewrite metadata only when it matches this record as committed at
   HEAD, so commit the record before regenerating indexes. Regenerating an
   artifact replaces its re-anchored block with one written after the rewrite,
   so run the tool again after regenerating indexes to update the count.

A block re-anchored through its squash proof keeps no pre-rewrite proof bytes,
so a later run cannot re-verify it from the archive. It is counted as
`reanchored_unrecheckable` after checking that it verifies on the work tree and
that its commit is the commit-map target of an archive commit holding the
recorded pre-rewrite harness. Any other `rewritten_from` block the archive no
longer confirms is counted as `rewritten_from_unconfirmed`.

A block whose commit exists only in the rewritten history was written after the
rewrite (the regenerated goal evidence audit is the first). The archive cannot
judge it, so it is judged on the work tree, never modified, and counted as
`written_after_rewrite` when it verifies.

Writes go through `utils.atomic_json_write`. `--check` modifies nothing and
exits non-zero if any verifiable record is not yet re-anchored, if any
`rewritten_from` block cannot be confirmed, or if the record's count of
re-anchored blocks differs from `already_reanchored + reanchored_unrecheckable`
(a block whose `rewritten_from` was deleted no longer counts).
"""
import argparse
import copy
import functools
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if REPO not in sys.path:
    sys.path.insert(0, REPO)
APP_DIR = os.path.join(REPO, "app")
if APP_DIR not in sys.path:
    sys.path.insert(0, APP_DIR)

from experiments import provenance as prov_mod  # noqa: E402
from utils import atomic_json_write  # noqa: E402

_HEX_COMMIT_RE = re.compile(r"[0-9a-f]{7,40}")
_HEX_64_RE = re.compile(r"[0-9a-f]{64}")
_NULL_SHA = "0" * 40


def _git_env():
    env = os.environ.copy()
    for key in ("GIT_DIR", "GIT_WORK_TREE", "GIT_INDEX_FILE", "GIT_EDITOR"):
        env.pop(key, None)
    env["GIT_NO_LAZY_FETCH"] = "1"
    env["GIT_TERMINAL_PROMPT"] = "0"
    return env


def _git_output(repo, *args):
    return subprocess.run(
        ["git", "-C", str(repo), *args],
        capture_output=True,
        check=True,
        env=_git_env(),
    ).stdout


def parse_commit_map(path):
    """Parse a git-filter-repo commit-map file -> (mapping dict, file sha256)."""
    raw = Path(path).read_bytes()
    map_sha256 = hashlib.sha256(raw).hexdigest()
    mapping = {}
    for line_no, line in enumerate(raw.decode("ascii").splitlines(), start=1):
        stripped = line.strip()
        if not stripped:
            continue
        parts = stripped.split()
        if line_no == 1 and parts == ["old", "new"]:
            continue
        if len(parts) != 2 or not (
            re.fullmatch(r"[0-9a-f]{40}", parts[0])
            and re.fullmatch(r"[0-9a-f]{40}", parts[1])
        ):
            raise ValueError(f"invalid commit-map line {line_no}: {line!r}")
        mapping[parts[0]] = parts[1]
    return mapping, map_sha256


def _build_commit_resolver(commits):
    commit_set = set(commits)
    prefix_map = {}
    ambiguous = set()
    for sha in commit_set:
        for plen in (7, 8, 9, 10, 11, 12):
            prefix = sha[:plen]
            if prefix in prefix_map and prefix_map[prefix] != sha:
                ambiguous.add(prefix)
            else:
                prefix_map[prefix] = sha

    def resolve(sha):
        if not isinstance(sha, str) or not _HEX_COMMIT_RE.fullmatch(sha):
            return None
        if len(sha) == 40:
            return sha if sha in commit_set else None
        if len(sha) in (7, 8, 9, 10, 11, 12):
            return None if sha in ambiguous else prefix_map.get(sha)
        hits = [candidate for candidate in commit_set if candidate.startswith(sha)]
        return hits[0] if len(hits) == 1 else None

    return resolve


def extract_provenance_blocks(obj, path_prefix=""):
    """Yield (json_path, container_dict) for every dict holding a git provenance object."""
    if isinstance(obj, dict):
        git = obj.get("git")
        if isinstance(git, dict) and ("commit" in git or "harness_sha256" in git):
            yield (path_prefix or "$", obj)
        for key, value in obj.items():
            if key == "git":
                continue
            if isinstance(value, (dict, list)):
                child = f"{path_prefix}.{key}" if path_prefix else key
                yield from extract_provenance_blocks(value, child)
    elif isinstance(obj, list):
        for idx, item in enumerate(obj):
            if isinstance(item, (dict, list)):
                yield from extract_provenance_blocks(item, f"{path_prefix}[{idx}]")


def _ls_tree_index(repo, ref="HEAD"):
    out = _git_output(repo, "ls-tree", "-rz", ref)
    index = {}
    for record in out.split(b"\0"):
        if not record:
            continue
        meta, raw_path = record.split(b"\t", 1)
        mode, obj_type, oid = meta.split()
        rel = raw_path.decode("utf-8", "surrogateescape")
        index[rel] = (mode.decode("ascii"), obj_type.decode("ascii"), oid.decode("ascii"))
    return index


def _read_tree_blob_following_link(repo, tree_index, rel):
    entry = tree_index.get(rel)
    if not entry:
        return None
    mode, obj_type, oid = entry
    if obj_type != "blob":
        return None
    raw = _git_output(repo, "cat-file", "blob", oid)
    if mode == "120000":
        target = raw.decode("utf-8")
        resolved = os.path.normpath(
            os.path.join(os.path.dirname(rel), *target.replace("\\", "/").split("/"))
        ).replace(os.sep, "/")
        target_entry = tree_index.get(resolved)
        if not target_entry or target_entry[0] == "120000" or target_entry[1] != "blob":
            return None
        return _git_output(repo, "cat-file", "blob", target_entry[2])
    return raw


def _read_worktree_gold(worktree, rew_tree_index, rel):
    """Read a tracked gold fixture from worktree, following tracked mode-120000 links."""
    entry = rew_tree_index.get(rel)
    if not entry:
        return None
    mode, obj_type, _oid = entry
    if obj_type != "blob":
        return None
    full = Path(worktree) / rel
    if mode == "120000":
        if full.is_symlink():
            target = os.readlink(full)
        elif full.is_file():
            target = full.read_text(encoding="utf-8")
        else:
            return None
        resolved_rel = os.path.normpath(
            os.path.join(os.path.dirname(rel), *target.replace("\\", "/").split("/"))
        ).replace(os.sep, "/")
        target_entry = rew_tree_index.get(resolved_rel)
        if not target_entry or target_entry[0] == "120000":
            return None
        target_path = Path(worktree) / resolved_rel
        return target_path.read_bytes() if target_path.is_file() else None
    return full.read_bytes() if full.is_file() else None


def _gold_structural_signature(doc, rel, mode):
    entries = doc.get("entries")
    if not isinstance(entries, list):
        return None
    return (
        mode,
        rel.endswith("_provisional.json"),
        len(entries),
        tuple(
            (
                entry.get("expected_speaker"),
                entry.get("entry_index"),
                entry.get("pdnc_quote_id"),
                entry.get("quote_type"),
                entry.get("category"),
            )
            for entry in entries
            if isinstance(entry, dict)
        ),
    )


def _build_gold_sha_index(archive_repo, worktree, archive_tree, rew_tree, referenced_dirs):
    """Map tracked rewritten gold paths -> (archive_sha256, rewritten_sha256)."""
    if not referenced_dirs:
        return {}, {}

    # Pre-index renamed-only archive candidates in the relevant directories.
    archive_only_by_dir_sig = {}
    for rel, (mode, obj_type, _oid) in archive_tree.items():
        if obj_type != "blob" or not rel.endswith(".json"):
            continue
        directory = os.path.dirname(rel)
        if directory not in referenced_dirs or rel in rew_tree:
            continue
        raw = _read_tree_blob_following_link(archive_repo, archive_tree, rel)
        if raw is None:
            continue
        try:
            doc = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, ValueError):
            continue
        if not isinstance(doc, dict):
            continue
        sig = _gold_structural_signature(doc, rel, mode)
        if sig is None:
            continue
        sha = hashlib.sha256(raw).hexdigest()
        archive_only_by_dir_sig.setdefault((directory, sig), set()).add(sha)

    by_path = {}
    by_stem = {}
    for rel, (mode, obj_type, _oid) in sorted(rew_tree.items()):
        if obj_type != "blob" or not rel.endswith(".json"):
            continue
        directory = os.path.dirname(rel)
        if directory not in referenced_dirs:
            continue
        rew_raw = _read_worktree_gold(worktree, rew_tree, rel)
        if rew_raw is None:
            continue
        rew_sha = hashlib.sha256(rew_raw).hexdigest()

        orig_sha = None
        if rel in archive_tree:
            orig_raw = _read_tree_blob_following_link(archive_repo, archive_tree, rel)
            if orig_raw is not None:
                orig_sha = hashlib.sha256(orig_raw).hexdigest()
        else:
            try:
                rew_doc = json.loads(rew_raw.decode("utf-8"))
            except (UnicodeDecodeError, ValueError):
                rew_doc = None
            if isinstance(rew_doc, dict):
                sig = _gold_structural_signature(rew_doc, rel, mode)
                if sig is not None:
                    cands = archive_only_by_dir_sig.get((directory, sig), set())
                    if len(cands) == 1:
                        orig_sha = next(iter(cands))

        if orig_sha is None:
            continue
        by_path[rel] = (orig_sha, rew_sha)

        base = os.path.basename(rel)
        if base.startswith("attribution_gold_") and base.endswith(".json"):
            stem = base[len("attribution_gold_"):-len(".json")]
            by_stem.setdefault(stem, []).append((orig_sha, rew_sha))
            if stem.endswith("_provisional"):
                short_stem = stem[:-len("_provisional")]
                by_stem.setdefault(short_stem, []).append((orig_sha, rew_sha))

    return by_path, by_stem


def _expected_reanchored_block(
    orig_block,
    archive_repo,
    rewritten_repo,
    commit_map,
    resolve_archive,
    map_sha256,
    harness_path,
):
    """Compute target re-anchor fields for an archive-verifying block, or None if not verifiable."""
    orig_status, _detail = prov_mod.check_harness_provenance(
        orig_block, repo=str(archive_repo), harness_path=harness_path
    )
    if orig_status != "verified":
        return orig_status, None

    orig_git = orig_block["git"]
    old_commit = orig_git["commit"]
    old_harness = orig_git["harness_sha256"]
    resolved = prov_mod.get_reproducible_harness_source(
        orig_block, repo=str(archive_repo), harness_path=harness_path
    )
    if not resolved or resolved == "WORKTREE":
        return "unverifiable", None

    old_full = resolve_archive(old_commit)
    resolved_full = resolve_archive(resolved)
    if resolved_full is None:
        raise ValueError(f"verified harness source {resolved!r} could not be resolved in archive")

    mapped_resolved = commit_map.get(resolved_full)
    if not mapped_resolved or mapped_resolved == _NULL_SHA:
        raise ValueError(f"commit-map has no valid target for harness source {resolved_full}")

    if old_full is not None:
        new_commit = commit_map.get(old_full)
        if not new_commit or new_commit == _NULL_SHA:
            raise ValueError(f"commit-map has no valid target for recorded commit {old_full}")
    else:
        # Squash-proof record whose pre-squash commit was outside the archive.
        new_commit = mapped_resolved

    scheme = orig_git.get("harness_sha256_scheme")
    new_harness = prov_mod.get_harness_sha256_at_commit(
        str(rewritten_repo), mapped_resolved, harness_path, scheme
    )
    new_proof = None
    if "harness_commit_proof" in orig_git:
        new_proof = prov_mod.get_harness_commit_proof(
            str(rewritten_repo), new_commit, harness_path
        )

    return "verified", {
        "commit": new_commit,
        "harness_sha256": new_harness,
        "harness_commit_proof": new_proof,
        "rewritten_from": {
            "commit": old_commit,
            "harness_sha256": old_harness,
            "map_sha256": map_sha256,
        },
    }


def _is_valid_squash_reanchored_block(
    block,
    archive_repo,
    rewritten_repo,
    worktree,
    rewritten_to_archive,
    map_sha256,
    harness_path,
):
    """Verify a squash-proof re-anchored block on the worktree and commit-map.

    Pre-rewrite proof bytes are omitted from rewritten_from (Rule 27), so the
    pre-squash commit cannot be re-verified from the archive. Confirm instead
    that rewritten_from.map_sha256 matches, the block still verifies on the
    worktree, its commit equals commit_map[resolved] for an archive commit whose
    harness digest matches rewritten_from.harness_sha256, and its harness digest
    and proof match rewritten_repo at that commit.
    """
    git = block["git"]
    rf = git["rewritten_from"]
    if rf["map_sha256"] != map_sha256:
        return False
    status, _detail = prov_mod.check_harness_provenance(
        block, repo=str(worktree), harness_path=harness_path
    )
    if status != "verified":
        return False
    commit = git.get("commit")
    if not isinstance(commit, str) or commit not in rewritten_to_archive:
        return False
    scheme = git.get("harness_sha256_scheme")
    matched_archive = False
    for archive_resolved in rewritten_to_archive[commit]:
        try:
            arch_harness = prov_mod.get_harness_sha256_at_commit(
                str(archive_repo), archive_resolved, harness_path, scheme
            )
        except (OSError, ValueError, subprocess.SubprocessError):
            continue
        if arch_harness == rf["harness_sha256"]:
            matched_archive = True
            break
    if not matched_archive:
        return False
    try:
        expected_harness = prov_mod.get_harness_sha256_at_commit(
            str(rewritten_repo), commit, harness_path, scheme
        )
        expected_proof = prov_mod.get_harness_commit_proof(
            str(rewritten_repo), commit, harness_path
        )
    except (OSError, ValueError, subprocess.SubprocessError):
        return False
    return (
        git.get("harness_sha256") == expected_harness
        and git.get("harness_commit_proof") == expected_proof
    )


def _reanchor_git_block(
    block,
    archive_repo,
    rewritten_repo,
    worktree,
    commit_map,
    rewritten_to_archive,
    resolve_archive,
    resolve_rewritten,
    archive_head_ancestors,
    rewritten_head_ancestors,
    vouched_ancestry_pairs,
    map_sha256,
    harness_path,
    check,
    stats,
):
    """Inspect and optionally re-anchor one provenance block. Returns (modified, missed)."""
    stats["total"] += 1
    git = block["git"]
    has_harness = (
        isinstance(git.get("harness_sha256"), str)
        and bool(_HEX_64_RE.fullmatch(git["harness_sha256"]))
    )
    if has_harness:
        stats["with_harness"] += 1

    # Already has rewritten_from: validate against archive + commit-map for idempotency.
    if "rewritten_from" in git:
        rf = git["rewritten_from"]
        if prov_mod.is_valid_rewritten_from(rf):
            if (
                resolve_archive(rf["commit"]) is None
                and "harness_commit_proof" in git
                and git.get("dirty") is False
                and git.get("harness_sha256_scheme") is not None
            ):
                if _is_valid_squash_reanchored_block(
                    block,
                    archive_repo,
                    rewritten_repo,
                    worktree,
                    rewritten_to_archive,
                    map_sha256,
                    harness_path,
                ):
                    stats["reanchored_unrecheckable"] += 1
                    return False, False
                stats["rewritten_from_unconfirmed"] += 1
                return False, True
            orig_block = copy.deepcopy(block)
            orig_block["git"]["commit"] = rf["commit"]
            orig_block["git"]["harness_sha256"] = rf["harness_sha256"]
            orig_block["git"].pop("rewritten_from", None)
            orig_block["git"].pop("harness_commit_proof", None)
            orig_status, target = _expected_reanchored_block(
                orig_block,
                archive_repo,
                rewritten_repo,
                commit_map,
                resolve_archive,
                map_sha256,
                harness_path,
            )
            if orig_status == "verified" and target is not None:
                expected_proof = None
                if "harness_commit_proof" in git:
                    expected_proof = prov_mod.get_harness_commit_proof(
                        str(rewritten_repo), target["commit"], harness_path
                    )
                matches = (
                    git.get("commit") == target["commit"]
                    and git.get("harness_sha256") == target["harness_sha256"]
                    and rf == target["rewritten_from"]
                    and ("harness_commit_proof" not in git
                         or git.get("harness_commit_proof") == expected_proof)
                    and prov_mod.check_harness_provenance(
                        block, repo=str(worktree), harness_path=harness_path
                    )[0] == "verified"
                )
                if matches:
                    stats["already_reanchored"] += 1
                    return False, False
                if check:
                    stats["missed_in_check"] += 1
                    return False, True
                git["commit"] = target["commit"]
                git["harness_sha256"] = target["harness_sha256"]
                git["rewritten_from"] = target["rewritten_from"]
                if expected_proof is not None:
                    git["harness_commit_proof"] = expected_proof
                post_status, post_detail = prov_mod.check_harness_provenance(
                    block, repo=str(worktree), harness_path=harness_path
                )
                if post_status != "verified":
                    raise RuntimeError(
                        f"re-anchored block failed verification on worktree: {post_status}: {post_detail}"
                    )
                stats["reanchored"] += 1
                return True, False
        # Only this tool writes rewritten_from, and only for a block that
        # verified against the archive. One that is malformed, or that the
        # archive and commit-map no longer confirm, was edited afterwards: keep
        # its bytes, and report it so --check fails.
        stats["rewritten_from_unconfirmed"] += 1
        return False, True

    if (
        has_harness
        and resolve_archive(git.get("commit")) is None
        and resolve_rewritten(git.get("commit")) is not None
    ):
        # Written after the rewrite: its commit exists only in the rewritten
        # history, so the archive cannot judge it. Judge it on the work tree
        # and leave it alone.
        status, _detail = prov_mod.check_harness_provenance(
            block, repo=str(worktree), harness_path=harness_path
        )
        if status == "verified":
            stats["written_after_rewrite"] += 1
        elif status == "inconsistent":
            stats["kept_inconsistent"] += 1
        else:
            stats["kept_unverifiable"] += 1
        return False, False

    if has_harness:
        orig_status, target = _expected_reanchored_block(
            block,
            archive_repo,
            rewritten_repo,
            commit_map,
            resolve_archive,
            map_sha256,
            harness_path,
        )
        if orig_status == "verified" and target is not None:
            # If neither commit nor harness changed and it already verifies on worktree, keep untouched.
            if (
                git.get("commit") == target["commit"]
                and git.get("harness_sha256") == target["harness_sha256"]
                and prov_mod.check_harness_provenance(
                    block, repo=str(worktree), harness_path=harness_path
                )[0] == "verified"
            ):
                stats["unchanged_verified"] += 1
                return False, False
            if check:
                stats["missed_in_check"] += 1
                return False, True
            git["rewritten_from"] = target["rewritten_from"]
            git["commit"] = target["commit"]
            git["harness_sha256"] = target["harness_sha256"]
            if target["harness_commit_proof"] is not None:
                git["harness_commit_proof"] = target["harness_commit_proof"]
            post_status, post_detail = prov_mod.check_harness_provenance(
                block, repo=str(worktree), harness_path=harness_path
            )
            if post_status != "verified":
                raise RuntimeError(
                    f"re-anchored block failed verification on worktree: {post_status}: {post_detail}"
                )
            stats["reanchored"] += 1
            return True, False

        if orig_status == "inconsistent":
            stats["kept_inconsistent"] += 1
            return False, False

        stats["kept_unverifiable"] += 1
    else:
        orig_status = "unverifiable"

    # Unverifiable block (dirty uncommitted harness or missing harness): never touch
    # git.commit or git.harness_sha256, but preserve main-branch ancestry when the
    # original commit was an ancestor of archive HEAD.
    old_commit = git.get("commit")
    old_full = resolve_archive(old_commit)
    if old_full and old_full in archive_head_ancestors:
        new_commit = commit_map.get(old_full)
        if (
            new_commit
            and new_commit != _NULL_SHA
            and new_commit != old_commit
            and new_commit in rewritten_head_ancestors
        ):
            vouched_ancestry_pairs.add((old_commit, new_commit))
            expected_anc = {
                "commit": new_commit,
                "from_commit": old_commit,
                "map_sha256": map_sha256,
            }
            if git.get("ancestry_rewritten_to") == expected_anc:
                stats["ancestry_already_reanchored"] += 1
                return False, False
            if check:
                stats["ancestry_missed_in_check"] += 1
                return False, True
            git["ancestry_rewritten_to"] = expected_anc
            post_status, post_detail = prov_mod.check_harness_provenance(
                block, repo=str(worktree), harness_path=harness_path
            )
            if post_status != "unverifiable":
                raise RuntimeError(
                    f"ancestry-anchored block changed provenance status to {post_status}: {post_detail}"
                )
            stats["ancestry_reanchored"] += 1
            return True, False

    return False, False


def _reanchor_gold_meta(meta, gold_by_path, gold_by_stem, map_sha256, check, stats):
    """Re-anchor meta.gold_sha256 and meta.gold_files when verified against archive."""
    modified = False
    missed = False

    rel = str(meta.get("gold_path") or "").replace("\\", "/")
    gsha = meta.get("gold_sha256")
    if rel and isinstance(gsha, str) and _HEX_64_RE.fullmatch(gsha) and rel in gold_by_path:
        orig_sha, new_sha = gold_by_path[rel]
        grf = meta.get("gold_rewritten_from")
        if (
            orig_sha != new_sha
            and isinstance(grf, dict)
            and grf.get("map_sha256") == map_sha256
            and grf.get("gold_sha256") == orig_sha
            and gsha == new_sha
        ):
            stats["already_reanchored"] += 1
        elif gsha == orig_sha:
            if orig_sha == new_sha:
                stats["kept_unchanged"] += 1
            elif check:
                stats["missed_in_check"] += 1
                missed = True
            else:
                meta["gold_sha256"] = new_sha
                rewritten_from = meta.setdefault("gold_rewritten_from", {})
                rewritten_from["gold_sha256"] = orig_sha
                rewritten_from["map_sha256"] = map_sha256
                stats["reanchored"] += 1
                modified = True
        else:
            stats["kept_stale"] += 1

    gold_files = meta.get("gold_files")
    if isinstance(gold_files, dict):
        for stem, sha in list(gold_files.items()):
            if not isinstance(sha, str) or not _HEX_64_RE.fullmatch(sha):
                continue
            pairs = gold_by_stem.get(stem, [])
            if not pairs:
                continue
            grf = meta.get("gold_rewritten_from")
            grf_files = grf.get("gold_files") if isinstance(grf, dict) else None
            # Check already re-anchored
            if (
                isinstance(grf, dict)
                and grf.get("map_sha256") == map_sha256
                and isinstance(grf_files, dict)
                and stem in grf_files
                and any(o == grf_files[stem] and n == sha and o != n for o, n in pairs)
            ):
                stats["gold_files_already_reanchored"] += 1
                continue
            # Find unique matching archive digest that changed in the rewrite
            matching = [(o, n) for o, n in pairs if o == sha and o != n]
            unique_targets = {n for _, n in matching}
            if len(unique_targets) == 1:
                new_stem_sha = next(iter(unique_targets))
                if check:
                    stats["gold_files_missed_in_check"] += 1
                    missed = True
                else:
                    gold_files[stem] = new_stem_sha
                    rewritten_from = meta.setdefault("gold_rewritten_from", {})
                    rewritten_from["map_sha256"] = map_sha256
                    rewritten_from.setdefault("gold_files", {})[stem] = sha
                    stats["gold_files_reanchored"] += 1
                    modified = True

    return modified, missed


def reanchor_worktree(
    archive_repo,
    rewritten_repo,
    commit_map_path,
    worktree,
    *,
    check=False,
    harness_path="app/experiments",
):
    """Re-anchor all verifiable provenance blocks and gold hashes in tracked JSON files."""
    archive_repo = Path(archive_repo).resolve()
    rewritten_repo = Path(rewritten_repo).resolve()
    worktree = Path(worktree).resolve()

    commit_map, map_sha256 = parse_commit_map(commit_map_path)
    rewritten_to_archive = {}
    for old_sha, new_sha in commit_map.items():
        if new_sha != _NULL_SHA:
            rewritten_to_archive.setdefault(new_sha, []).append(old_sha)
    archive_commits = _git_output(archive_repo, "rev-list", "--all").decode("ascii").splitlines()
    resolve_archive = _build_commit_resolver(archive_commits)
    archive_head_ancestors = set(
        _git_output(archive_repo, "rev-list", "HEAD").decode("ascii").splitlines()
    )
    rewritten_head_ancestors = set(
        _git_output(worktree, "rev-list", "HEAD").decode("ascii").splitlines()
    )
    resolve_rewritten = _build_commit_resolver(rewritten_head_ancestors)

    tracked = [
        item.decode("utf-8", "surrogateescape")
        for item in _git_output(worktree, "ls-files", "-z").split(b"\0")
        if item
    ]
    tracked_json = [rel for rel in tracked if rel.endswith(".json")]

    # First pass: parse tracked JSONs with provenance or gold metadata and collect gold dirs.
    parsed_docs = []
    referenced_gold_dirs = set()
    for rel in tracked_json:
        full_path = worktree / rel
        if full_path.is_symlink() or not full_path.is_file():
            continue
        raw = full_path.read_bytes()
        try:
            doc = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, ValueError):
            continue
        blocks = list(extract_provenance_blocks(doc))
        has_gold_meta = (
            isinstance(doc, dict)
            and isinstance(doc.get("meta"), dict)
            and ("gold_sha256" in doc["meta"] or "gold_files" in doc["meta"])
        )
        if not blocks and not has_gold_meta:
            continue
        if has_gold_meta:
            gp = str(doc["meta"].get("gold_path") or "").replace("\\", "/")
            if gp:
                referenced_gold_dirs.add(os.path.dirname(gp))
            if isinstance(doc["meta"].get("gold_files"), dict) and doc["meta"]["gold_files"]:
                referenced_gold_dirs.add("app/fixtures")
        parsed_docs.append((rel, full_path, raw, doc, blocks, has_gold_meta))

    archive_tree = _ls_tree_index(archive_repo, "HEAD")
    rew_tree = _ls_tree_index(worktree, "HEAD")

    prov_stats = {
        "total": 0,
        "with_harness": 0,
        "reanchored": 0,
        "already_reanchored": 0,
        "reanchored_unrecheckable": 0,
        "rewritten_from_unconfirmed": 0,
        "unchanged_verified": 0,
        "written_after_rewrite": 0,
        "missed_in_check": 0,
        "kept_unverifiable": 0,
        "kept_inconsistent": 0,
        "ancestry_reanchored": 0,
        "ancestry_already_reanchored": 0,
        "ancestry_missed_in_check": 0,
    }
    gold_stats = {
        "reanchored": 0,
        "already_reanchored": 0,
        "missed_in_check": 0,
        "kept_stale": 0,
        "kept_unchanged": 0,
        "gold_files_reanchored": 0,
        "gold_files_already_reanchored": 0,
        "gold_files_missed_in_check": 0,
    }

    modified_paths = set()
    missed_paths = set()
    vouched_ancestry_pairs = set()

    # Temporarily expand get_harness_sha256_at_commit cache across this run.
    original_fn = prov_mod.get_harness_sha256_at_commit
    wrapped_fn = getattr(original_fn, "__wrapped__", original_fn)
    prov_mod.get_harness_sha256_at_commit = functools.lru_cache(maxsize=None)(wrapped_fn)
    try:
        # Pass 1: provenance blocks (must finish before hashing gold fixtures,
        # because a gold fixture may itself carry a provenance block).
        for rel, full_path, raw, doc, blocks, _has_gold_meta in parsed_docs:
            if not blocks:
                continue
            file_modified = False
            file_missed = False
            for _jpath, block in blocks:
                mod, miss = _reanchor_git_block(
                    block,
                    archive_repo,
                    rewritten_repo,
                    worktree,
                    commit_map,
                    rewritten_to_archive,
                    resolve_archive,
                    resolve_rewritten,
                    archive_head_ancestors,
                    rewritten_head_ancestors,
                    vouched_ancestry_pairs,
                    map_sha256,
                    harness_path,
                    check,
                    prov_stats,
                )
                file_modified = file_modified or mod
                file_missed = file_missed or miss

            if file_missed:
                missed_paths.add(rel)
            if file_modified and not check:
                atomic_json_write(
                    doc,
                    str(full_path),
                    newline="\n",
                    trailing_newline=raw.endswith(b"\n"),
                    allow_nonatomic_fallback=False,
                )
                modified_paths.add(rel)

        # Pass 2: gold fixture hashes, reading final post-Pass-1 bytes on disk.
        gold_by_path, gold_by_stem = _build_gold_sha_index(
            archive_repo, worktree, archive_tree, rew_tree, referenced_gold_dirs
        )
        for rel, full_path, raw, doc, _blocks, has_gold_meta in parsed_docs:
            if not has_gold_meta:
                continue
            gmod, gmiss = _reanchor_gold_meta(
                doc["meta"], gold_by_path, gold_by_stem, map_sha256, check, gold_stats
            )
            if gmiss:
                missed_paths.add(rel)
            if gmod and not check:
                atomic_json_write(
                    doc,
                    str(full_path),
                    newline="\n",
                    trailing_newline=raw.endswith(b"\n"),
                    allow_nonatomic_fallback=False,
                )
                modified_paths.add(rel)
    finally:
        prov_mod.get_harness_sha256_at_commit = original_fn

    # Pass 3: tracked history_rewrite.json binding map_sha256, vouched ancestry
    # pairs and the number of re-anchored blocks. In check mode nothing is
    # re-anchored, so the count is already_reanchored + reanchored_unrecheckable,
    # and a block that lost its rewritten_from makes the record differ.
    reanchored_blocks = (
        prov_stats["reanchored"]
        + prov_stats["already_reanchored"]
        + prov_stats["reanchored_unrecheckable"]
    )
    expected_rewrite_record = {
        "schema_version": 1,
        "map_sha256": map_sha256,
        "ancestry_mappings": [
            {"from_commit": from_commit, "commit": to_commit}
            for from_commit, to_commit in sorted(vouched_ancestry_pairs)
        ],
        "reanchored_blocks": reanchored_blocks,
    }
    rewrite_record_path = worktree / prov_mod.HISTORY_REWRITE_REL
    rewrite_record_current = False
    recorded_reanchored_blocks = None
    if not rewrite_record_path.is_symlink() and rewrite_record_path.is_file():
        try:
            existing_record = json.loads(rewrite_record_path.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, ValueError):
            existing_record = None
        if isinstance(existing_record, dict):
            recorded_reanchored_blocks = existing_record.get("reanchored_blocks")
        rewrite_record_current = existing_record == expected_rewrite_record

    history_rewrite_missed = False
    if rewrite_record_current:
        history_rewrite_status = "already_current"
    elif check:
        history_rewrite_status = "missed_in_check"
        history_rewrite_missed = True
        missed_paths.add(prov_mod.HISTORY_REWRITE_REL)
    else:
        rewrite_record_path.parent.mkdir(parents=True, exist_ok=True)
        atomic_json_write(
            expected_rewrite_record,
            str(rewrite_record_path),
            newline="\n",
            trailing_newline=True,
            allow_nonatomic_fallback=False,
        )
        modified_paths.add(prov_mod.HISTORY_REWRITE_REL)
        history_rewrite_status = "written"

    files_modified = len(modified_paths)
    files_needing_update = len(missed_paths)

    needs_update = (
        prov_stats["missed_in_check"] > 0
        or prov_stats["rewritten_from_unconfirmed"] > 0
        or prov_stats["ancestry_missed_in_check"] > 0
        or gold_stats["missed_in_check"] > 0
        or gold_stats["gold_files_missed_in_check"] > 0
        or history_rewrite_missed
    )
    return {
        "check": bool(check),
        "map_sha256": map_sha256,
        "tracked_json_files": len(tracked_json),
        "files_modified": files_modified,
        "files_needing_update": files_needing_update,
        "needs_update": needs_update,
        "provenance_blocks": prov_stats,
        "gold_hashes": gold_stats,
        "history_rewrite_record": {
            "path": prov_mod.HISTORY_REWRITE_REL,
            "status": history_rewrite_status,
            "ancestry_mappings": len(vouched_ancestry_pairs),
            "reanchored_blocks": reanchored_blocks,
            "recorded_reanchored_blocks": recorded_reanchored_blocks,
            "missed_in_check": history_rewrite_missed,
        },
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--archive", required=True, help="Pre-rewrite archive Git repository")
    parser.add_argument("--rewritten", required=True, help="Rewritten Git repository")
    parser.add_argument("--commit-map", required=True, help="git-filter-repo commit-map file")
    parser.add_argument(
        "--worktree",
        default=None,
        help="Checked-out worktree of the rewritten tip (defaults to --rewritten)",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Verify without modifying files; exit non-zero if any verifiable block is missed",
    )
    parser.add_argument("--json-report", default=None, help="Optional path to write JSON report")
    args = parser.parse_args(argv)

    worktree = args.worktree or args.rewritten
    report = reanchor_worktree(
        args.archive,
        args.rewritten,
        args.commit_map,
        worktree,
        check=args.check,
    )
    if args.json_report:
        atomic_json_write(
            report,
            args.json_report,
            newline="\n",
            trailing_newline=True,
            allow_nonatomic_fallback=False,
        )
    print(json.dumps(report, indent=2, sort_keys=True))
    if args.check and report["needs_update"]:
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
