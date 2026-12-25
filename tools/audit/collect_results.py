"""Index every experiment artifact into one table.

There are now artifacts from two machines, three inference stacks and two books,
several of which differ only by a filename suffix - and a cloud run has already
overwritten a local one once, before EXPERIMENT_TAG existed. Reading them one at
a time invites exactly that confusion, so this flattens all of them into one
CSV and one markdown summary, regenerable at any time.

Deliberately reports provenance next to every number: validation status, dirty
tree, endpoint and harness fingerprint. A result whose provenance is weak should
be visible as such in the same row, not discoverable by opening the file.
"""
import argparse, collections, csv, glob, io, json, math, os, re, sys, tempfile, time

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, REPO)
from tools.audit.pipeline_repeat_scoring import get_pipeline_repeat_scores
sys.path.insert(0, os.path.join(REPO, "app"))
from generation_checkpoint_deltas import load_generation_delta_checkpoint
from tools.audit.audit_legacy_attribution import (
    GoldPathRefused, read_gold_fixture)
E = os.path.join(REPO, "ab_test_runtime", "experiments")
AUDIT = os.path.join(REPO, "ab_test_runtime", "audit")
MAX_JSON_DEPTH = 100
_REPEAT_MARKDOWN_FIELDS = (
    "book", "model", "env_tag", "backend", "ctx", "arm", "n",
    "accuracy_pct", "evidence_status", "validation", "dirty", "elapsed_s",
)


def _reject_nonfinite_json_constant(constant):
    raise ValueError(f"Non-finite JSON constant is not allowed: {constant}")


def _parse_finite_json_float(raw):
    value = float(raw)
    if not math.isfinite(value):
        raise ValueError(f"Non-finite JSON float is not allowed: {raw}")
    return value


def _ensure_json_depth(value, limit=MAX_JSON_DEPTH):
    """Reject container nesting deeper than ``limit`` without Python recursion."""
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
            raise ValueError(f"JSON nesting exceeds maximum depth ({limit})")
        frames.append(children)


def _load_json_handle(handle, *, limit=MAX_JSON_DEPTH, reject_nonfinite=True):
    """Load JSON from an open stream with depth and optional non-finite guards."""
    parse_constant = _reject_nonfinite_json_constant if reject_nonfinite else None
    parse_float = _parse_finite_json_float if reject_nonfinite else None
    try:
        value = json.load(
            handle, parse_constant=parse_constant, parse_float=parse_float)
    except RecursionError as exc:
        raise ValueError(f"JSON nesting exceeds maximum depth ({limit})") from exc
    _ensure_json_depth(value, limit=limit)
    return value


def _load_audit(name):
    path = os.path.join(AUDIT, name)
    try:
        with open(path, encoding="utf-8") as handle:
            doc = _load_json_handle(handle, reject_nonfinite=True)
        if not isinstance(doc, dict):
            raise ValueError(f"expected JSON object, got {type(doc).__name__}")
    except (OSError, ValueError) as exc:
        raise SystemExit(f"evidence audit is unreadable: {path}: {exc}") from exc
    return doc


def get_audit_maps(document):
    """Read classification and seed maps from the same audit snapshot."""
    if not isinstance(document, dict):
        raise ValueError(
            f"evidence audit must be a JSON object, got {type(document).__name__}")
    artifacts = document.get("artifacts", [])
    if not isinstance(artifacts, list):
        raise ValueError(
            f"evidence audit 'artifacts' must be a list, got {type(artifacts).__name__}")
    statuses, seeds = {}, {}
    for index, row in enumerate(artifacts):
        if not isinstance(row, dict):
            raise ValueError(
                f"evidence audit row {index} must be a JSON object, got {type(row).__name__}")
        artifact = row.get("artifact")
        classification = row.get("classification")
        if not isinstance(artifact, str) or not artifact:
            raise ValueError(f"evidence audit row {index} is missing a valid artifact name")
        if not isinstance(classification, str) or not classification:
            raise ValueError(
                f"evidence audit row {index} is missing a valid classification")
        statuses[artifact] = classification
        if row.get("seed") not in (None, ""):
            seeds[artifact] = row["seed"]
    return statuses, seeds


def _load_audit_maps(name):
    doc = _load_audit(name)
    try:
        return get_audit_maps(doc)
    except ValueError as exc:
        path = os.path.join(AUDIT, name)
        raise SystemExit(f"evidence audit is unreadable: {path}: {exc}") from exc


def _get_repeat_score_rows(document):
    """Extract valid repeat-score row dicts from a repeat_scores snapshot."""
    if not isinstance(document, dict):
        return []
    raw_rows = document.get("rows")
    if not isinstance(raw_rows, list):
        return []
    valid = []
    for row in raw_rows:
        if not isinstance(row, dict):
            continue
        artifact = row.get("artifact")
        if not isinstance(artifact, str) or not artifact:
            continue
        experiment = row.get("experiment")
        if experiment is not None and not isinstance(experiment, str):
            continue
        if experiment:
            if (any(field not in row for field in _REPEAT_MARKDOWN_FIELDS)
                    or not isinstance(row.get("book"), str)
                    or not isinstance(row.get("arm"), str)):
                continue
        elif not row.get("note"):
            continue
        valid.append(row)
    return valid


def get_evidence_status(name, legacy_status, structural_status):
    return legacy_status.get(name, structural_status.get(name, "not_audited"))

def _goal_citations():
    citations, current = {}, None
    try:
        text = open(os.path.join(REPO, "GOALS.md"), encoding="utf-8").read()
    except OSError:
        return citations
    for line in text.splitlines():
        heading = re.match(r"^### (\d+\.\d+)", line)
        if heading:
            current = heading.group(1)
            continue
        if current:
            for cited in re.findall(r"`([A-Za-z0-9_.-]+\.json)`", line):
                citations.setdefault(cited, set()).add(current)
    return {k: ",".join(sorted(v)) for k, v in citations.items()}

def get_origin(name, resolve_producer):
    """-> {producer, resolution_tier, replayable, added_commit} for an artifact."""
    blank = {"producer": "", "resolution_tier": "", "replayable": "",
             "added_commit": ""}
    if resolve_producer is None:
        return blank
    try:
        got = resolve_producer(os.path.join(E, name), sys.executable)
    except Exception:                                       # noqa: BLE001
        return blank
    out = {"producer": got.get("script") or "",
           "resolution_tier": got.get("tier") or "",
           "replayable": "yes" if got.get("argv") else "no",
           "added_commit": (got.get("commit") or "")[:8]}
    return out

def _only_added_commit_filled_in(old_csv, new_csv):
    """-> True when the CSVs differ ONLY by an added_commit going empty->set.

    Returns False for any other difference, including a changed or removed
    sha, so this forgives the unavoidable lag and nothing else.
    """
    import csv as _csv
    import io as _io
    old_rows = list(_csv.reader(_io.StringIO(old_csv)))
    new_rows = list(_csv.reader(_io.StringIO(new_csv)))
    if len(old_rows) != len(new_rows) or not old_rows:
        return False
    header = old_rows[0]
    if header != new_rows[0] or "added_commit" not in header:
        return False
    column = header.index("added_commit")
    for old_row, new_row in zip(old_rows[1:], new_rows[1:]):
        if old_row == new_row:
            continue
        if len(old_row) != len(new_row):
            return False
        for index, (was, now) in enumerate(zip(old_row, new_row)):
            if was == now:
                continue
            if index != column or was != "" or not now:
                return False
    return True

def get_book_identity(metadata):
    """Read explicit book metadata, then the recorded gold-fixture convention."""
    book = metadata.get("book")
    if isinstance(book, str) and book.strip():
        return book.strip()
    gold = str(metadata.get("gold_path") or "").replace("\\", "/")
    filename = gold.rsplit("/", 1)[-1]
    match = re.fullmatch(r"attribution_gold_(.+?)(?:_provisional)?\.json", filename)
    if match:
        book = match.group(1)
        # The original fixture predates book-named files; retain this alias.
        return "seriesa16" if book == "random" else book
    return filename or "?"


def normalize_results_markdown(text):
    """Compare indexed data independently of its historical generation date."""
    return re.sub(r"Generated .*? from ", "Generated TIME from ", text, count=1)


def _fsync_directory(directory):
    """Best-effort POSIX parent-directory sync after an atomic replace."""
    if os.name == "nt":
        return
    flags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0)
    try:
        dir_fd = os.open(directory, flags)
    except OSError:
        return
    try:
        try:
            os.fsync(dir_fd)
        except OSError:
            pass
    finally:
        try:
            os.close(dir_fd)
        except OSError:
            pass


def write_index_atomic(path, text):
    """Keep the previous complete index visible until the new one is closed."""
    target = os.fspath(path)
    directory = os.path.dirname(target) or "."
    fd, temp_path = tempfile.mkstemp(prefix=".tmp-", suffix=".tmp", dir=directory)
    replaced = False
    try:
        try:
            handle = os.fdopen(fd, "w", encoding="utf-8", newline="")
        except BaseException:
            try:
                os.close(fd)
            except OSError:
                pass
            raise
        with handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        try:
            mode = os.stat(target).st_mode & 0o777
        except FileNotFoundError:
            mode = None
        if mode is not None:
            os.chmod(temp_path, mode)
        os.replace(temp_path, target)
        replaced = True
    finally:
        if not replaced:
            try:
                os.unlink(temp_path)
            except OSError:
                pass
    _fsync_directory(directory)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--rescore-repeats", action="store_true",
                        help="recompute pipeline-repeat scores from the gitignored "
                             "checkpoints into repeat_scores.json; needs them present")
    args = parser.parse_args(argv)


    structural_status, structural_seed = _load_audit_maps(
        "artifact_structural_audit.json")
    legacy_status, _legacy_seed = _load_audit_maps(
        "legacy_attribution_audit.json")

    # HOW CONFIDENTLY EACH ARTIFACT'S ORIGIN IS KNOWN, in the table where its
    # numbers are read rather than in an audit nobody opens. Established today:
    # 107 artifacts record their producing script and args, 251 more can be
    # resolved from git plus the naming convention, and 122 from neither. That
    # distinction decided which of them could be re-run at all, and it was
    # invisible here.
    sys.path.insert(0, os.path.join(REPO, "app"))
    try:
        from experiments.replay_artifact import resolve_producer, resolve_producers
    except Exception:                                           # noqa: BLE001
        resolve_producer = resolve_producers = None

    # Which goal, if any, quotes this artifact. Mostly EMPTY on purpose: only 5 of
    # 30 goals name their evidence by filename, so the blanks are the finding -
    # they mark the claims a reader cannot follow back to anything.

    goal_citations = _goal_citations()
    producer_cache = {}


    # ONE definition of "which artifacts belong in a checked-in index" (Rule 15).
    # This file and audit_experiment_artifacts.py are both regenerated by CI and
    # compared against the committed copy, so if they disagreed about untracked
    # artifacts, one of the two --check gates would fail on every machine that had
    # run anything. They did disagree, and it broke PR #340.
    from tools.audit.audit_experiment_artifacts import SCORE_RUN_FIELDS, get_score_groups, indexable_artifacts  # noqa: E402

    files, _untracked = indexable_artifacts(E)
    rows = []

    for path in files:
        name = os.path.basename(path)
        if name.endswith(".ckpt"):
            continue
        try:
            with open(path, encoding="utf-8") as handle:
                d = _load_json_handle(handle, reject_nonfinite=False)
        except (ValueError, OSError) as exc:
            rows.append({"artifact": name, "evidence_status": get_evidence_status(name, legacy_status, structural_status),
                         "note": f"UNREADABLE: {exc}"})
            continue
        # The same lesson as the "rows" check below, one level up: a manifest can
        # legitimately be a LIST (validation_manifest, chapter_manifest and
        # fix_verification all are), and calling .get on it raised AttributeError
        # and killed the whole index rather than skipping one file. Guard the
        # top-level shape too, not just the field.
        if not isinstance(d, dict):
            rows.append({"artifact": name, "evidence_status": get_evidence_status(name, legacy_status, structural_status),
                         "note": f"SKIPPED: not a result object ({type(d).__name__})"})
            continue
        if name.startswith("local_only__") and d.get("local_only") is True:
            rows.append({"artifact": name, "evidence_status": "not_audited",
                         "note": "Local only. The evaluation trace contains private book text. "
                                 "The repository omits the trace and its scores."})
            continue
        groups = get_score_groups(d)
        if groups:
            for group in groups:
                rows.append({"artifact": name, **dict.fromkeys(SCORE_RUN_FIELDS, ""), **d.get("run", {}),
                             **group, "evidence_status": "exploratory",
                             "validation": "counts only", "replayable": "no"})
            continue
        if isinstance(d.get("provenance"), dict) and not isinstance(d.get("meta"), dict):
            rows.append({"artifact": name, "evidence_status": get_evidence_status(name, legacy_status, structural_status),
                         "note": "NOT INDEXED: TTS provenance artifact; read its "
                                 "per-book/category summary directly"})
            continue
        m, rr = d.get("meta", {}), d.get("rows") or []
        if (not isinstance(m, dict)
                or any(not isinstance(m.get(field, {}), dict)
                       for field in ("lmstudio", "git"))):
            rows.append({"artifact": name, "evidence_status": get_evidence_status(name, legacy_status, structural_status),
                         "note": "SKIPPED: malformed metadata (meta, lmstudio and git must be objects)"})
            continue
        # Analysis artifacts are plain JSON and may legitimately use "rows" for a
        # count rather than a list of scored lines - segmentation_classifier.json
        # does. Iterating that raised TypeError and killed the whole index rather
        # than skipping one file, so the shape is checked, not assumed.
        # THE SILENT ONE. Every other skip path above records a reason; this one
        # was a bare `continue`, so an artifact with no `rows` list vanished from
        # the index with no trace at all - not a row, not a note, nothing. On
        # 2026-08-04 `pitch_stability.json` and `pitch_separation.json` were
        # regenerated into the index and simply were not there, and the index still
        # claimed to cover "every experiment artifact".
        #
        # An artifact this table cannot represent must SAY SO. Silence reads as
        # "no such result", which is the most expensive kind of wrong.
        if not isinstance(rr, list) or not rr:
            rows.append({"artifact": name, "evidence_status": get_evidence_status(name, legacy_status, structural_status),
                         "note": "NOT INDEXED: no 'rows' list - this table only "
                                 "represents per-arm attribution results"})
            continue
        if not all(isinstance(r, dict) and "arm" in r for r in rr):
            rows.append({"artifact": name, "evidence_status": get_evidence_status(name, legacy_status, structural_status),
                         "note": "SKIPPED: 'rows' is not a list of scored arms"})
            continue
        if any(type(row.get("correct")) is not bool for row in rr):
            rows.append({"artifact": name,
                         "evidence_status": get_evidence_status(name, legacy_status, structural_status),
                         "note": "SKIPPED: row correct values must be JSON booleans"})
            continue
        finished = m.get("finished")
        timestamp_note = ""
        formatted_finished = ""
        if finished is not None:
            try:
                if type(finished) not in (int, float) or not math.isfinite(finished):
                    raise ValueError("not a finite numeric timestamp")
                formatted_finished = time.strftime("%m-%d %H:%M", time.gmtime(finished))
            except (TypeError, ValueError, OverflowError, OSError):
                timestamp_note = "Malformed finished timestamp; time omitted"
        env = m.get("lmstudio") or {}
        git = m.get("git") or {}
        # Aggregate by (BOOK, arm), not arm alone. gold_path names only the FIRST
        # fixture, so a multi-book artifact was reported as one book: on
        # 2026-08-06 distill_eval__pdnc_only covered four books and
        # lora_serving_eval covered two, and both were labelled seriesb03. The
        # numbers were right and the scope was understated, which is the kind of
        # error that survives a review because nothing looks wrong.
        #
        # Row ids carry the book where the harness wrote one ("seriesb03:
        # seriesb03-00001"). Where they do not, everything falls into one bucket
        # and the metadata book is used, exactly as before.
        def _row_book(r):
            rid = str(r.get("id") or "")
            return rid.split(":")[0] if ":" in rid else None

        by = collections.defaultdict(lambda: [0, 0])
        for r in rr:
            b = by[(_row_book(r), r["arm"])]
            b[0] += 1
            b[1] += r["correct"]
        # Derive book and environment from METADATA, not the filename. Filename
        # parsing mislabelled every pre-EXPERIMENT_TAG artifact - "closed_set__qwen__
        # qwen3-14b.json" split to book="qwen" - and an index that mislabels books is
        # worse than no index. gold_path names the fixture, which names the book.
        book = get_book_identity(m)
        endpoint = str(m.get("endpoint", ""))
        # WHICH MACHINE, then which stack. Endpoint alone is not enough: a run
        # executed ON the rented instance uses 127.0.0.1 loopback, which an
        # endpoint-only rule labels "local" - and that silently merged the A6000's
        # qwen3-32b arms with genuinely local runs. Host is recorded in two places;
        # prefer the environment the caller verified, fall back to the machine that
        # ran the harness.
        host = str(env.get("host") or m.get("host") or "")
        if "thunder" in host.lower() or "thundercompute" in endpoint:
            machine = "cloud-a6000"
        else:
            machine = "local"
        backend = str(env.get("backend") or "")
        if backend:
            stack = backend.split()[0].replace("llama.cpp-", "llamacpp-")
        else:
            stack = "lmstudio"
        env_tag = f"{machine}-{stack}"
        for (row_book, arm), (n, ok) in sorted(
                by.items(), key=lambda kv: (str(kv[0][0]), str(kv[0][1]))):
            rows.append({
                "artifact": name,
                "evidence_status": get_evidence_status(name, legacy_status, structural_status),
                "experiment": m.get("experiment", ""),
                # The book the ROWS say, when they say one. gold_path names only
                # the first fixture and understated multi-book runs.
                "book": row_book or book,
                "model": m.get("model", ""),
                "env_tag": env_tag,
                "host": host,
                "endpoint": m.get("endpoint", ""),
                "backend": env.get("backend", "lmstudio"),
                "ctx": env.get("context_length", ""),
                "parallel": env.get("parallel", ""),
                "kv": env.get("kv_cache", "f16?"),
                "arm": arm,
                "n": n,
                "correct": ok,
                "accuracy_pct": round(ok / n * 100, 1) if n else "",
                "validation": ("ok" if m.get("validation") == "ok"
                               else str(m.get("validation"))[:40]),
                "dirty": git.get("dirty"),
                "commit": (git.get("commit") or "")[:8],
                "elapsed_s": m.get("elapsed_s", ""),
                "finished": formatted_finished,
                "note": timestamp_note,
            })

    # Pipeline repeats are three_pass_generate outputs, not ExperimentRecord
    # artifacts, so the scan above cannot see them - and the determinism finding
    # they produced (SD 0.00 across eight runs) lived only in a log file. Score them
    # here so the consolidated index actually holds all the data.
    #
    # THE CHECKPOINTS THEMSELVES ARE GITIGNORED (.gitignore:190) and are ~1.5 MB
    # each, so scoring them directly made this index a function of files CI does
    # not have: it passed locally and was permanently stale in CI. The mtime-based
    # `finished` field made it irreproducible even on this machine.
    #
    # So the eight scores are computed once, with --rescore-repeats, into a small
    # committed file, and the index reads only that. The evidence survives, the
    # large inputs stay ignored, and the index depends only on committed state.
    _reps = os.path.join(REPO, "ab_test_runtime", "pipeline_repeats")
    _repeat_scores = os.path.join(_reps, "repeat_scores.json")
    if args.rescore_repeats:
        _checkpoint_paths = sorted(glob.glob(os.path.join(_reps, "run*.threepass_checkpoint.json")))
        if not _checkpoint_paths:
            raise SystemExit("No pipeline-repeat checkpoints available; saved scores preserved.")
        try:
            with open(_repeat_scores, encoding="utf-8") as handle:
                _prior = _load_json_handle(handle, reject_nonfinite=True)
        except FileNotFoundError:
            _prior = {"rows": []}
        except (OSError, ValueError) as exc:
            raise SystemExit(f"Saved repeat scores cannot be read; refusing replacement: {exc}") from exc
        _prior_rows = _prior.get("rows") if isinstance(_prior, dict) else None
        if (not isinstance(_prior_rows, list) or any(
                not isinstance(row, dict) or not isinstance(row.get("artifact"), str)
                or not row["artifact"] for row in _prior_rows)):
            raise SystemExit("Saved repeat scores have invalid identities; refusing replacement.")
        _missing = sorted({row["artifact"] for row in _prior_rows}
                          - {os.path.basename(path) for path in _checkpoint_paths})
        if _missing:
            raise SystemExit(f"Missing checkpoints for saved repeats {_missing}; saved scores preserved.")
        _gold_rel = "app/fixtures/attribution_gold_seriesb03_provisional.json"
        try:
            _gold = read_gold_fixture(os.path.join(REPO, _gold_rel), _gold_rel)[1]
            _ensure_json_depth(_gold)
        except (OSError, ValueError, RecursionError, GoldPathRefused) as exc:
            raise SystemExit(
                f"Repeat gold fixture {_gold_rel} is unreadable; saved scores "
                f"preserved: {exc}") from exc
        _scored = []
        for f in _checkpoint_paths:
            try:
                d = load_generation_delta_checkpoint(f)
                _ensure_json_depth(d)
            except (ValueError, OSError, RecursionError) as exc:
                raise SystemExit(f"Repeat checkpoint {f} is unreadable; saved scores preserved: {exc}") from exc
            score = get_pipeline_repeat_scores(d, _gold)
            n, ok = score["n"], score["correct"]
            if not n:
                raise SystemExit(f"Repeat checkpoint {f} has no scoring population; saved scores preserved.")
            _scored.append({
                "artifact": os.path.basename(f), "experiment": "pipeline_repeat",
                "evidence_status": "not_audited",
                "book": "seriesb03", "model": "qwen/qwen3-14b",
                "env_tag": "local-lmstudio", "host": "mitch-linux", "endpoint": "",
                "backend": "lmstudio", "ctx": 16384, "parallel": 1, "kv": "f16",
                "arm": os.path.basename(f).split(".")[0], "n": n, "correct": ok,
                "accuracy_pct": round(ok / n * 100, 1),
                "validation": "n/a (pipeline output, not an ExperimentRecord)",
                "dirty": "", "commit": "", "elapsed_s": "",
                "finished": time.strftime("%m-%d %H:%M",
                                          time.gmtime(os.path.getmtime(f)))})

        _repeat_payload = json.dumps(
            {"source": "run*.threepass_checkpoint.json (gitignored)",
             "rows": _scored},
            indent=1, allow_nan=False)
        write_index_atomic(_repeat_scores, _repeat_payload)
        print(f"rescored {len(_scored)} pipeline repeats -> {_repeat_scores}")

    # Read only the committed scores, so the index is identical with or without
    # the ignored checkpoints present.
    try:
        with open(_repeat_scores, encoding="utf-8") as handle:
            _repeat_doc = _load_json_handle(handle, reject_nonfinite=True)
    except (OSError, ValueError):
        _repeat_doc = None
    rows.extend(_get_repeat_score_rows(_repeat_doc))

    out_csv = os.path.join(REPO, "results_index.csv")
    # `note` is last but it is NOT optional: three code paths write it and it was
    # missing from this list, so extrasaction="ignore" silently threw every skip
    # reason away. Un-indexed artifacts appeared as a filename followed by nineteen
    # empty fields, which looks like a broken row rather than a deliberate note.
    cols = ["artifact", "evidence_status", "resolution_tier", "replayable",
            "producer", "added_commit", "cited_by_goal", "seed",
            "experiment", "book", "model", "env_tag", "host", "backend",
            "ctx", "parallel", "kv", "arm", "n", "correct", "accuracy_pct",
            "validation", "dirty", "commit", "elapsed_s", "finished", "endpoint",
            "note"]
    origin_resolver = resolve_producer
    if resolve_producers is not None:
        try:
            origins = resolve_producers([os.path.join(E, row.get("artifact") or "")
                                         for row in rows], sys.executable)
            def origin_resolver(path, _python):
                return origins[path]
        except Exception as error:  # preserve per-artifact refusal on batch failure
            print(f"Batched producer resolution failed: {error}", file=sys.stderr)
    csv_buffer = io.StringIO(newline="")
    with csv_buffer as fh:
        # csv.excel defaults to CRLF. The repository is LF-normalized, so adding a
        # new result made `git diff --check` report every new CSV row as trailing
        # whitespace even though the fields were valid.
        for r in rows:
            name = r.get("artifact") or ""
            r.setdefault("cited_by_goal", goal_citations.get(name, ""))
            if name not in producer_cache:
                producer_cache[name] = get_origin(name, origin_resolver)
            for key, value in producer_cache[name].items():
                r.setdefault(key, value)
            seed = r.get("seed")
            if seed in (None, ""):
                r["seed"] = structural_seed.get(name, "")
        w = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore",
                           lineterminator="\n")
        w.writeheader()
        for r in rows:
            w.writerow(r)
        csv_text = fh.getvalue()

    md = [f"# Results index\n",
          # DATE, NOT MINUTE. --check normalises this line away (see `normalize`
          # below), so the time buys nothing - and it cost a merge conflict on
          # EVERY branch, because every branch regenerates the index and no two do
          # it in the same minute. All four open PRs conflicted here on 2026-08-20
          # and none of them disagreed about any data. Git records when the file
          # was committed; this line only needs to say which day's artifacts it
          # describes.
          f"Generated {time.strftime('%Y-%m-%d')} from "
          f"`ab_test_runtime/experiments/` — {len(files)} artifacts, "
          f"{len([r for r in rows if r.get('arm')])} arms.\n",
          "Regenerate with `python3 collect_results.py`. Machine-readable copy in "
          "`results_index.csv`.\n",
          "`resolution_tier` says how confidently an artifact's origin is known: "
          "`provenance` records the script and its arguments and can be re-run "
          "exactly (`replayable=yes`); `git+naming` means the producing script "
          "and the commit that added the file are known but the arguments are "
          "not, so it can be read but not reproduced; `none` is neither. "
          f"{sum(r.get('replayable') == 'yes' for r in rows)} of {len(rows)} "
          "rows are replayable.\n\n"
          f"`cited_by_goal` is populated on {sum(bool(r.get('cited_by_goal')) for r in rows)} "
          f"rows of {len(rows)}. It lists goals that cite an artifact by filename. "
          "An empty value means no filename citation was found for that artifact.\n\n"
          "`evidence_status` comes from the committed audit snapshots. "
          "`supported_structure` validates provenance shape only; "
          "`supported_measurement` is the strongest attribution classification. "
          "`not_audited` is explicit and must not be treated as support.\n",
          "`dirty=True` means tracked files were modified when the artifact was "
          "written: the numbers are inspectable but the run is not reproducible "
          "from its recorded commit.\n",
          # `valid=ok` only means the artifact is internally consistent - its rows
          # agree with its summary. It cannot know that an arm's INPUTS were built
          # from labels the gold standard later replaced, which is exactly the
          # closed-oracle case. Without this note the index shows closed-oracle at
          # 83.0% next to real arms, with an ok beside it.
          "**`closed-oracle` arms are invalidated.** Their candidate sets were "
          "built from the pre-gold labels, so the arm was shown shortlists derived "
          "from answers that have since changed. `valid=ok` on those rows means "
          "internally consistent, NOT trustworthy — do not read them as results.\n",
          # Same failure mode as closed-oracle, from the other direction: `valid=ok`
          # says the rows agree with the summary, and they do - an arm that answered
          # nothing is internally consistent. 266 of 383 tuned rows came back empty.
          "**`qwen35_35b_a3b_bf16_speaker_longcontext_tophalf_5epoch` is "
          "invalidated.** Its tuned arm returned an empty prediction on 266 of 383 "
          "rows (69%), against 3-10% for every sibling run in the same batch. The "
          "25.6% it reports measures a generation failure, not attribution "
          "accuracy — see its `.INVALID.json` sidecar. Do not read it as a "
          "result.\n",
          "`closed_set.json` and `two_by_two.json` predate the environment "
          "contract and captured no `context_length` or `parallel`, which cannot "
          "be reconstructed. Their rows and summaries were recomputed and are "
          "internally consistent, but the runs are not comparable to artifacts "
          "that record an environment: inspectable, not citable.\n"]

    md.append("**`valid` = `counts only`:** the source rows are private and are not in this "
              "repository. These scores cannot be checked again here.\n")
    rows_by_experiment = collections.defaultdict(list)
    for row in rows:
        if row.get("experiment"):
            rows_by_experiment[row["experiment"]].append(row)
    for exp in sorted(rows_by_experiment):
        sub = rows_by_experiment[exp]
        md.append(f"\n## {exp}\n")
        md.append("| book | model | env | backend | ctx | arm | n | acc | evidence | valid | dirty | elapsed |")
        md.append("|---|---|---|---|---:|---|---:|---:|---|---|---|---:|")
        for r in sorted(sub, key=lambda x: (x["book"], str(x["model"]), x["arm"])):
            md.append(f"| {r['book']} | {str(r['model']).split('/')[-1][:26]} | "
                      f"{r['env_tag']} | {str(r['backend'])[:18]} | {r['ctx']} | "
                      f"{r['arm']} | {r['n']} | {r['accuracy_pct']}% | "
                      f"{r['evidence_status']} | "
                      f"{r['validation']} | {r['dirty']} | {r['elapsed_s']}s |")

    historical = [r for r in rows if r.get("validation") == "counts only" and not r["experiment"]]
    if historical:
        md.append("\n## Historical counts\n")
        md.append("The source rows are private. These scores cannot be revalidated here.\n")
        md.append("| artifact | book | arm | n | correct | accuracy |")
        md.append("|---|---|---|---:|---:|---:|")
        for r in historical:
            md.append(f"| `{r['artifact']}` | {r['book']} | {r['arm']} | "
                      f"{r['n']} | {r['correct']} | {r['accuracy_pct']}% |")

    # Artifacts this table cannot represent, listed rather than omitted. Most are
    # TTS and audio experiments whose results are per-segment WER and failure
    # counts, not per-arm accuracy - a different shape, not a broken one. Naming
    # them keeps "not in the index" from being read as "no such result".
    skipped = [r for r in rows if r.get("note")]
    if skipped:
        md.append("\n## Not indexed\n")
        md.append("These records have no published per-arm attribution scores. "
                  "Local-only records explain why the original trace is unavailable.\n")
        md.append("| artifact | why |")
        md.append("|---|---|")
        for r in sorted(skipped, key=lambda x: x["artifact"]):
            md.append(f"| `{r['artifact']}` | {r['note']} |")


    md_text = "\n".join(md) + "\n"
    md_path = os.path.join(REPO, "RESULTS_INDEX.md")
    if args.check:
        try:
            with open(out_csv, encoding="utf-8", newline="") as handle:
                old_csv = handle.read()
            with open(md_path, encoding="utf-8") as handle:
                old_md = handle.read()
        except OSError as exc:
            raise SystemExit(f"results index is unreadable: {exc}") from exc
        csv_differs = old_csv != csv_text
        if csv_differs and _only_added_commit_filled_in(old_csv, csv_text):
            # THE ONE DIFFERENCE THAT CANNOT BE AVOIDED BY REGENERATING FIRST.
            # `added_commit` is `git log --diff-filter=A` for the artifact, so it
            # is empty until the commit that adds the file EXISTS. Every commit
            # introducing an artifact therefore leaves the index stale by exactly
            # that field, and CI fails on the commit that could not have been
            # written any other way. It cost five round trips in two days.
            #
            # Only the empty -> value transition is forgiven, per row, in that one
            # column: a WRONG sha, a changed sha, or a difference anywhere else is
            # still stale. The field self-heals on the next regeneration, and is
            # documented as bounding the code version rather than pinning it.
            csv_differs = False
        if csv_differs or normalize_results_markdown(old_md) != normalize_results_markdown(md_text):
            raise SystemExit("results index is stale; regenerate with python3 collect_results.py")
        print("results index is current")
        return 0
    try:
        with open(md_path, encoding="utf-8") as handle:
            old_md = handle.read()
    except (OSError, UnicodeError):
        old_md = None
    if old_md is not None and normalize_results_markdown(old_md) == normalize_results_markdown(md_text):
        md_text = old_md
    write_index_atomic(out_csv, csv_text)
    write_index_atomic(md_path, md_text)
    print(f"{len(files)} artifacts -> "
          f"{len([r for r in rows if r.get('arm')])} arm rows, "
          f"{len(skipped)} not indexed")
    print("wrote RESULTS_INDEX.md and results_index.csv")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
