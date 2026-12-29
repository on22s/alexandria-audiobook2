"""Append-only human evaluation-review records with blind A/B sessions.

Pure and self-contained (no FastAPI, no app globals) so it is fully unit-testable
and cannot mutate app state. The router layer loads + integrity-checks the
evaluation evidence, then hands this module the validated probe pairs and an
evidence fingerprint.

Design guarantees (Phase 6 success criteria):
- Blind labels never disclose identity before submission — the client payload
  contains only ``A``/``B`` audio; the label->role map lives only in the pending
  session file on the server.
- Stale/changed evidence cannot receive a rating — submit rejects when the
  current evidence fingerprint differs from the one captured at session open.
- Human feedback never promotes anything — this module only reads/writes review
  JSON; it has no access to promotion code.
- History is bounded, evidence-attributable, and removable.
"""

from contextlib import nullcontext
import datetime
import errno
import json
import logging
import math
import os
import random
import stat

from utils import atomic_json_write, file_lock, get_unique_id, secure_filename
from voice_manifest import validate_adapter_name

logger = logging.getLogger(__name__)

STORE_VERSION = 1
MAX_REVIEWS = 50
MAX_JSON_BYTES = 2 * 1024 * 1024
MAX_JSON_DEPTH = 64
SESSION_MAX_AGE_SECONDS = 6 * 3600
MAX_NOTE_CHARS = 1000
MIN_RATING = 1
MAX_RATING = 5
VALID_CHOICES = ("A", "B", "tie")


class ReviewError(Exception):
    """Expected, user-correctable rejection (maps to HTTP 409 at the router)."""


class _NonRegularFileError(OSError):
    """Raised when a review storage path is not a regular file."""


def _as_dict(value):
    return value if isinstance(value, dict) else {}


def _open_regular_nofollow(path, _flags):
    read_flags = (os.O_RDONLY | getattr(os, "O_BINARY", 0)
                  | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0))
    return os.open(path, read_flags)


def _check_json_depth(text, max_depth=MAX_JSON_DEPTH):
    depth = 0
    in_string = False
    escaped = False
    for ch in text:
        if in_string:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_string = False
        elif ch == '"':
            in_string = True
        elif ch in "{[":
            depth += 1
            if depth > max_depth:
                raise ValueError("JSON nesting exceeds depth limit")
        elif ch in "}]":
            depth -= 1


def _parse_finite_float(raw_value):
    number = float(raw_value)
    if not math.isfinite(number):
        raise ValueError("Non-finite JSON number")
    return number


def _reject_json_constant(constant):
    raise ValueError(f"Non-finite JSON constant: {constant}")


def _unique_json_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate JSON key: {key}")
        result[key] = value
    return result


def _read_json_file(path, *, max_bytes=MAX_JSON_BYTES, max_depth=MAX_JSON_DEPTH):
    info = os.lstat(path)
    if not stat.S_ISREG(info.st_mode):
        raise _NonRegularFileError("Review file must be a regular file")
    with open(path, "rb", opener=_open_regular_nofollow) as handle:
        opened = os.fstat(handle.fileno())
        if (not stat.S_ISREG(opened.st_mode)
                or (opened.st_dev, opened.st_ino) != (info.st_dev, info.st_ino)):
            raise _NonRegularFileError("Review file must be a regular file")
        if opened.st_size > max_bytes:
            raise ValueError("Review file exceeds byte limit")
        raw = handle.read(max_bytes + 1)
    if len(raw) > max_bytes:
        raise ValueError("Review file exceeds byte limit")
    text = raw.decode("utf-8")
    _check_json_depth(text, max_depth=max_depth)
    return json.loads(
        text,
        object_pairs_hook=_unique_json_object,
        parse_float=_parse_finite_float,
        parse_constant=_reject_json_constant,
    )


def _load_store(path):
    default = {"version": STORE_VERSION, "reviews": []}
    try:
        data = _read_json_file(path)
    except FileNotFoundError:
        return default
    except _NonRegularFileError as error:
        raise ReviewError("Review history file must be a regular file") from error
    except OSError as error:
        if error.errno in (errno.ELOOP, errno.ENXIO, errno.EISDIR):
            raise ReviewError("Review history file must be a regular file") from error
        logger.warning("Corrupted/unreadable review store; using default (%s)", type(error).__name__)
        return default
    except (ValueError, RecursionError) as error:
        logger.warning("Corrupted/unreadable review store; using default (%s)", type(error).__name__)
        return default
    if not isinstance(data, dict):
        logger.warning("Unexpected review store shape (%s); using default", type(data).__name__)
        return default
    return data


def _load_session_for_access(path):
    try:
        return _read_json_file(path)
    except (OSError, ValueError, RecursionError):
        return None


def _utc_now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def _sessions_dir(reviews_dir):
    return os.path.join(reviews_dir, "_sessions")


def _store_path(reviews_dir, adapter_id):
    try:
        validate_adapter_name(adapter_id)
    except ValueError as error:
        raise ReviewError("Invalid adapter id") from error
    return os.path.join(reviews_dir, f"{adapter_id}.json")


def _session_path(reviews_dir, session_id):
    if not isinstance(session_id, str):
        raise ReviewError("Invalid session id")
    safe = secure_filename(session_id)
    if not safe or safe != session_id:
        raise ReviewError("Invalid session id")
    return os.path.join(_sessions_dir(reviews_dir), f"{safe}.json")


def _get_session_created_at(session):
    if not isinstance(session, dict):
        return None
    try:
        created = datetime.datetime.fromisoformat(session.get("created_at", ""))
    except (TypeError, ValueError):
        return None
    return created if created.tzinfo is not None else None


def _is_session_expired(session, max_age_seconds=SESSION_MAX_AGE_SECONDS, now=None):
    created = _get_session_created_at(session)
    if created is None:
        return True
    now = now or datetime.datetime.now(datetime.timezone.utc)
    return created < now - datetime.timedelta(seconds=max_age_seconds)


def _decision_path(reviews_dir, session_id):
    return os.path.join(reviews_dir, "_pending_decisions",
                        os.path.basename(_session_path(reviews_dir, session_id)))


def _get_decision_journal(path):
    try:
        journal = _read_json_file(path)
    except FileNotFoundError:
        return None
    except (OSError, ValueError, RecursionError) as error:
        raise ReviewError("Could not read pending review decision") from error
    if (not isinstance(journal, dict)
            or type(journal.get("version")) is not int
            or journal["version"] != STORE_VERSION):
        raise ReviewError("Pending review decision is invalid")
    session, record = journal.get("session"), journal.get("record")
    if not isinstance(session, dict) or not isinstance(record, dict):
        raise ReviewError("Pending review decision is invalid")
    session_id, adapter_id = session.get("session_id"), session.get("adapter_id")
    if not isinstance(session_id, str) or not isinstance(adapter_id, str):
        raise ReviewError("Pending review decision identity is invalid")
    _store_path(os.path.dirname(path), adapter_id)  # validate the stored identity
    if os.path.basename(_session_path(os.path.dirname(path), session_id)) != os.path.basename(path):
        raise ReviewError("Pending review decision identity is invalid")
    if (not {"id", "created_at", "adapter_id", "candidate_id", "blind", "evidence",
             "build", "automated", "human"}.issubset(record)
            or _get_session_created_at(session) is None):
        raise ReviewError("Pending review decision record is invalid")
    session_build, session_automated = session.get("build"), session.get("automated")
    human = record.get("human")
    if (record.get("id") != "hr_" + session_id or record.get("adapter_id") != adapter_id
            or record.get("candidate_id") != session.get("candidate_id")
            or record.get("evidence") != session.get("fingerprint")
            or (session_build is not None and not isinstance(session_build, dict))
            or (session_automated is not None and not isinstance(session_automated, dict))
            or record.get("build") != (session_build or {})
            or record.get("automated") != (session_automated or {})
            or type(session.get("blind")) is not bool
            or type(record.get("blind")) is not bool
            or record.get("blind") != session.get("blind")
            or not isinstance(human, dict)
            or human.get("choice_role") not in ("production", "candidate", "tie")
            or not isinstance(human.get("notes"), str)
            or len(human["notes"]) > MAX_NOTE_CHARS
            or _get_session_created_at(record) is None):
        raise ReviewError("Pending review decision record is invalid")
    rating = human.get("rating")
    if rating is not None and type(rating) is not int:
        raise ReviewError("Pending review decision rating is invalid")
    _clean_rating(rating)
    return journal


def _sync_directory(path):
    # The deletion is the consumption marker; persist it before publishing history.
    if os.name == "posix":
        fd = os.open(os.path.dirname(path), os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)


def _remove_decision_journal(path):
    journal = _get_decision_journal(path)
    if journal is None:
        raise ReviewError("Pending review decision disappeared before recovery finished")
    try:
        os.unlink(path)
        try:
            _sync_directory(path)
        except OSError:
            # A failed deletion sync must retain the replay barrier: a later
            # append/cleanup cannot age out its ID while deletion is uncertain.
            atomic_json_write(journal, path, allow_nonatomic_fallback=False)
            raise
    except OSError as error:
        raise ReviewError("Could not finish pending review decision recovery") from error


def _get_store_with_review(store, record):
    reviews = store.get("reviews") if isinstance(store, dict) else None
    reviews = [item for item in reviews if isinstance(item, dict)] if isinstance(reviews, list) else []
    matches = [item for item in reviews if item.get("id") == record["id"]]
    if matches:
        if len(matches) != 1 or matches[0] != record:
            raise ReviewError("Pending review decision conflicts with recorded history")
        return store
    return {"version": STORE_VERSION, "reviews": (reviews + [record])[-MAX_REVIEWS:]}


def _publish_consumed_decision(store, record, session_path, store_path, journal_path):
    """Commit one consumed decision; foreground submit and recovery share this boundary."""
    updated = _get_store_with_review(store, record)
    _sync_directory(session_path)
    if updated is not store:
        atomic_json_write(updated, store_path, allow_nonatomic_fallback=False)
    _sync_directory(store_path)
    _remove_decision_journal(journal_path)
    return updated


def _apply_pending_decisions(reviews_dir, adapter_id):
    """Recover this adapter while its store lock is held; never take a session lock."""
    store_path = _store_path(reviews_dir, adapter_id)
    store = _load_store(store_path)
    pending_dir = os.path.dirname(_decision_path(reviews_dir, "review"))
    if not os.path.isdir(pending_dir):
        return store
    for name in sorted(os.listdir(pending_dir)):
        if name.startswith(".") or not name.endswith(".json"):
            continue
        path = os.path.join(pending_dir, name)
        journal = _get_decision_journal(path)
        if journal is None or journal["session"]["adapter_id"] != adapter_id:
            continue
        session = journal["session"]
        session_path = _session_path(reviews_dir, session["session_id"])
        try:
            original = _read_json_file(session_path)
            original_present = True
        except FileNotFoundError:
            original_present = False
        except (OSError, ValueError, RecursionError) as error:
            raise ReviewError("Could not verify pending review decision session") from error
        if original_present:
            if original != session:
                raise ReviewError("Pending review decision session identity changed")
            # Preparation alone never accepts a vote. The original remains retryable.
            _remove_decision_journal(path)
            continue
        try:
            store = _publish_consumed_decision(
                store, journal["record"], session_path, store_path, path)
        except OSError as error:
            raise ReviewError("Could not publish pending review decision") from error
    return store


def evidence_fingerprint(production_result, candidate_result):
    """Bind a review to each specification and complete serving generation."""
    prod = _as_dict(_as_dict(production_result).get("evidence"))
    cand = _as_dict(_as_dict(candidate_result).get("evidence"))
    return {
        "production_spec_sha256": prod.get("evaluation_spec_sha256"),
        "candidate_spec_sha256": cand.get("evaluation_spec_sha256"),
        "production_checkpoint_sha256": prod.get("checkpoint_sha256"),
        "candidate_checkpoint_sha256": cand.get("checkpoint_sha256"),
        "production_generation_sha256": prod.get("adapter_generation_sha256"),
        "candidate_generation_sha256": cand.get("adapter_generation_sha256"),
    }


def create_session(reviews_dir, adapter_id, candidate_id, fingerprint, pairs,
                   audio_paths_by_role, build=None, automated_recommended=None,
                   blind=True):
    """Persist a pending blind session and return an identity-free skeleton.

    ``pairs`` is the validated probe list ``[{id, text, seed}, ...]``.
    ``audio_paths_by_role`` is ``{"production": {probe_id: abs_path}, "candidate":
    {probe_id: abs_path}}`` — the on-disk audio for each side. It is stored
    server-side only and reached via :func:`get_session_audio_path`, so the
    client never receives a path or URL that would disclose which side is which
    (a candidate's real URL contains ``/candidates/`` and would leak identity).

    The returned ``pairs`` carry only ``id``/``text``; the router attaches
    identity-neutral proxy URLs (``.../audio/A/<probe_id>``).
    """
    os.makedirs(_sessions_dir(reviews_dir), exist_ok=True)
    prune_sessions(reviews_dir)
    session_id = get_unique_id("review")

    roles = ["production", "candidate"]
    if blind:
        random.SystemRandom().shuffle(roles)
    labels = {"A": roles[0], "B": roles[1]}

    audio_map = _as_dict(audio_paths_by_role)
    audio = {label: dict(_as_dict(audio_map.get(role)))
             for label, role in labels.items()}

    session = {
        "session_id": session_id,
        "adapter_id": adapter_id,
        "candidate_id": candidate_id,
        "created_at": _utc_now(),
        "blind": bool(blind),
        "labels": labels,  # server-only; never returned to the client
        "audio": audio,    # server-only label->probe->path map for the proxy
        "fingerprint": fingerprint,
        "build": _as_dict(build),
        "automated": {"recommended_candidate": automated_recommended},
    }
    atomic_json_write(session, _session_path(reviews_dir, session_id), allow_nonatomic_fallback=False)

    # Client-safe: only probe id + text. No labels, roles, paths, or fingerprint.
    pair_items = pairs if isinstance(pairs, (list, tuple)) else ()
    client_pairs = [{"id": pair.get("id"), "text": pair.get("text", "")}
                    for pair in pair_items if isinstance(pair, dict)]
    return {"session_id": session_id, "blind": bool(blind), "pairs": client_pairs}


def get_session_audio_path(reviews_dir, session_id, label, probe_id, adapter_id=None):
    """Resolve a blind label + probe id to its real audio path, or raise.

    The router validates the returned path is inside the models dir before
    streaming it.
    """
    session = _load_session_for_access(_session_path(reviews_dir, session_id))
    if _is_session_expired(session):
        raise ReviewError("Review session is unknown or has expired")
    if adapter_id is not None and session.get("adapter_id") != adapter_id:
        raise ReviewError("Review session does not belong to this adapter")
    audio = session.get("audio")
    label_audio = audio.get(label) if isinstance(audio, dict) and isinstance(label, str) else None
    path = label_audio.get(probe_id) if isinstance(label_audio, dict) and isinstance(probe_id, str) else None
    if not isinstance(path, str) or not path:
        raise ReviewError("Unknown review audio")
    return path


def _clean_rating(rating):
    if rating is None:
        return None
    if isinstance(rating, bool) or (isinstance(rating, float) and not rating.is_integer()):
        raise ReviewError("Rating must be an integer 1-5 or omitted")
    try:
        value = int(rating)
    except (TypeError, ValueError) as error:
        raise ReviewError("Rating must be an integer 1-5 or omitted") from error
    if not MIN_RATING <= value <= MAX_RATING:
        raise ReviewError("Rating must be between 1 and 5")
    return value


def submit(reviews_dir, adapter_id, session_id, choice, current_fingerprint,
           rating=None, notes=""):
    """Resolve a blind choice into a persisted, evidence-bound review record.

    Rejects unknown/expired sessions and any evidence change since session open.
    Returns the revealed result (identities + which label was production), with
    the automated recommendation kept as a separate field from human preference.
    """
    if choice not in VALID_CHOICES:
        raise ReviewError(f"Choice must be one of {', '.join(VALID_CHOICES)}")
    rating = _clean_rating(rating)
    note_text = ("" if notes is None else str(notes))[:MAX_NOTE_CHARS]

    session_path = _session_path(reviews_dir, session_id)
    os.makedirs(_sessions_dir(reviews_dir), exist_ok=True)  # file_lock needs the parent dir
    store_path = _store_path(reviews_dir, adapter_id)
    # Every public store operation recovers before it can trim or delete history.
    # Keep session -> store ordering; recovery itself never acquires session locks.
    with file_lock(session_path):
        with file_lock(store_path):
            store = _apply_pending_decisions(reviews_dir, adapter_id)
            session = _load_session_for_access(session_path)
            if _is_session_expired(session):
                raise ReviewError("Review session is unknown or has expired")
            if session.get("adapter_id") != adapter_id:
                raise ReviewError("Review session does not belong to this adapter")
            if session.get("session_id") != session_id:
                raise ReviewError("Review session identity is invalid; reopen the review")
            if session.get("fingerprint") != current_fingerprint:
                # Evidence changed (retrained/promoted/rolled back) since the session
                # opened — the human listened to audio that no longer represents state.
                raise ReviewError("Evaluation evidence changed since the review opened; "
                                  "reopen the review")

            labels = session.get("labels")
            if not isinstance(labels, dict):
                raise ReviewError("Review session labels are invalid; reopen the review")
            choice_role = "tie" if choice == "tie" else labels.get(choice)
            if choice_role not in ("production", "candidate", "tie"):
                raise ReviewError("Review session labels are invalid; reopen the review")

            blind = session.get("blind")
            if type(blind) is not bool:
                raise ReviewError("Review session metadata is invalid; reopen the review")

            build = session.get("build")
            automated = session.get("automated")
            if ((build is not None and not isinstance(build, dict))
                    or (automated is not None and not isinstance(automated, dict))):
                raise ReviewError("Review session metadata is invalid; reopen the review")

            record = {
                "id": "hr_" + session_id,
                "created_at": _utc_now(),
                "adapter_id": adapter_id,
                "candidate_id": session.get("candidate_id"),
                "blind": blind,
                "evidence": current_fingerprint,
                "build": build or {},
                "automated": automated or {},
                "human": {"choice_role": choice_role, "rating": rating, "notes": note_text},
            }
            journal_path = _decision_path(reviews_dir, session_id)
            os.makedirs(os.path.dirname(journal_path), exist_ok=True)
            try:
                atomic_json_write({"version": STORE_VERSION, "session": session,
                                   "record": record}, journal_path, allow_nonatomic_fallback=False)
                _sync_directory(journal_path)
                _sync_directory(os.path.dirname(journal_path))
            except OSError as error:
                raise ReviewError("Could not prepare review decision; session remains retryable") from error
            try:
                os.unlink(session_path)
            except OSError as error:
                _remove_decision_journal(journal_path)
                raise ReviewError("Could not consume review session; no decision was recorded") from error
            try:
                _publish_consumed_decision(store, record, session_path, store_path, journal_path)
            except OSError as error:
                raise ReviewError("Review decision is pending recovery") from error

    return {
        "recorded": True,
        "review_id": record["id"],
        "revealed": {"labels": labels, "choice_role": choice_role},
        "human": record["human"],
        "automated": record["automated"],  # kept separate from human preference
    }


def list_reviews(reviews_dir, adapter_id):
    """Return this adapter's review history, newest first (bounded by MAX_REVIEWS)."""
    path = _store_path(reviews_dir, adapter_id)
    if not os.path.isdir(reviews_dir):
        return []
    with file_lock(path):
        store = _apply_pending_decisions(reviews_dir, adapter_id)
        if not store or not isinstance(store.get("reviews"), list):
            return []
        return [item for item in reversed(store["reviews"]) if isinstance(item, dict)]


def summarize(reviews_dir, adapter_id):
    """Compact human-review tally for the models list (never the full records).

    Kept separate from the automated recommendation by the caller — this only
    reports what humans preferred.
    """
    return get_review_summary(list_reviews(reviews_dir, adapter_id))


def get_review_summary(reviews):
    """Summarize an already-loaded history with the existing human-choice policy."""
    tally = {"production": 0, "candidate": 0, "tie": 0}
    valid_reviews = (
        [review for review in reviews if isinstance(review, dict)]
        if isinstance(reviews, (list, tuple))
        else []
    )
    for review in valid_reviews:
        human = review.get("human")
        role = human.get("choice_role") if isinstance(human, dict) else None
        if isinstance(role, str) and role in tally:
            tally[role] += 1
    latest_at = valid_reviews[0].get("created_at") if valid_reviews else None
    if not isinstance(latest_at, str):
        latest_at = None
    return {
        "count": len(valid_reviews),
        "preferred_production": tally["production"],
        "preferred_candidate": tally["candidate"],
        "tie": tally["tie"],
        "latest_at": latest_at,
    }


def cleanup(reviews_dir, adapter_id):
    """Delete this adapter's review history, reporting count and bytes freed."""
    if not os.path.isdir(reviews_dir):
        return {"removed_count": 0, "freed_bytes": 0}
    path = _store_path(reviews_dir, adapter_id)
    with file_lock(path):
        store = _apply_pending_decisions(reviews_dir, adapter_id)
        reviews = store.get("reviews") if isinstance(store, dict) else None
        removed = sum(1 for item in reviews if isinstance(item, dict)) if isinstance(reviews, list) else 0
        freed = 0
        try:
            info = os.lstat(path)
            if not stat.S_ISREG(info.st_mode):
                raise ReviewError("Review history file must be a regular file")
            freed = info.st_size
            os.unlink(path)
        except FileNotFoundError:
            freed = 0
            removed = 0
        except OSError as error:
            raise ReviewError("Could not remove review history; retained reviews remain available") from error
    return {"removed_count": removed, "freed_bytes": freed}


def prune_sessions(reviews_dir, max_age_seconds=SESSION_MAX_AGE_SECONDS):
    """Delete abandoned pending sessions older than the age budget.

    A session whose journal, identity or path cannot be proven is preserved
    untouched and diagnosed; one such leftover must not stop the others.
    """
    sessions = _sessions_dir(reviews_dir)
    if not os.path.isdir(sessions):
        return []
    now = datetime.datetime.now(datetime.timezone.utc)
    removed = []
    for name in os.listdir(sessions):
        if name.startswith(".") or not name.endswith(".json"):
            continue
        session_id = name[:-5]
        try:
            path = _session_path(reviews_dir, session_id)
            with file_lock(path):
                try:
                    record = _read_json_file(path)
                except FileNotFoundError:
                    continue
                except (OSError, ValueError, RecursionError) as error:
                    raise ReviewError("Could not read review session") from error
                if not _is_session_expired(record, max_age_seconds, now):
                    continue
                journal_path = _decision_path(reviews_dir, session_id)
                adapter_id = record.get("adapter_id") if isinstance(record, dict) else None
                lock = file_lock(_store_path(reviews_dir, adapter_id)) if adapter_id is not None else nullcontext()
                with lock:
                    journal = _get_decision_journal(journal_path)
                    if journal is not None and journal["session"] != record:
                        raise ReviewError("Pending review decision session identity changed")
                    if journal is not None:
                        _remove_decision_journal(journal_path)
                    try:
                        os.unlink(path)
                        _sync_directory(path)
                        removed.append(name)
                    except OSError:
                        pass
        except (ReviewError, OSError) as error:
            # Never delete what cannot be proven, and never let one corrupt
            # leftover abort recovery of the other expired sessions.
            from review_startup import record_failure
            record_failure('review_session_prune_failed', error, task='review',
                           operation='prune_session', resource=name, level=logging.WARNING)
    return removed
