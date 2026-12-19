"""Ask one question per quote, the way the literature asks it.

THE QUESTION. Our production path segments prose, decides narration from
speech, and names the speaker in one pass. The published formulation hands the
model a KNOWN quote plus the cast and asks only "who said this": LLaMa3 8b
reports 90.6% on PDNC that way, 94.7% on explicit quotes.

THE BAR IS 83.6%, NOT 61.7%. An earlier version of this file compared itself
against 61.7%, which is the baseline arm of the narrator-prior experiment on
two different, deliberately weak PDNC books. The one-pass number on the three
books THIS script runs is 83.6% over 360 rows (GOALS.md, goal 1.3). Quoting the
wrong baseline made the gap look like 29 points when it is 7, and a 7-point gap
is a different decision.

WHAT THIS RECORDS. Every row, through ExperimentRecord: quote id, expected,
predicted, correct, and the raw reply. Four wrong results came out of this
harness before it kept rows - counts alone cannot tell a method that does not
work from a prompt whose replies are not parsed, and cannot be compared
row-by-row against pdnc_eval's batch arm, which does carry ids.

THREE CATEGORIES, KEPT APART. A model that DECLINES (UNKNOWN) is not a model
that is WRONG, and neither is a request that never reached a model. Declines
can be routed to a second pass; wrong answers cannot be found; failures say
nothing about the method at all. `accuracy_when_answered` is the figure
comparable to the published forced-choice number.

SAMPLING IS RANDOM AND SEEDED. --limit used to take the first N entries, and
the head of these books is not representative: The Sign of the Four's first 200
are 59.5% anaphoric against 36.2% for the book, and the three books skew in
opposite directions, so part of their spread was a slicing artifact.
"""
import argparse
import glob
import json
import os
import random
import re
import sys

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
APP = os.path.join(REPO, "app")
sys.path.insert(0, APP)
from core import llm_timeout_seconds  # noqa: E402
from experiments.gpu_guard import require_free_gpu  # noqa: E402
from experiments.manifest import ExperimentRecord  # noqa: E402
from experiments.scoring import alias_groups, normalize, same_speaker  # noqa: E402
from narrator_prompt import add_narrator_prior, get_valid_narrator_name  # noqa: E402

FIXTURES = os.path.join(APP, "fixtures")
DECLINE = "UNKNOWN"

SINGLE_PROMPT = """You are told a line of dialogue from a novel and the text \
around it. Name the character who speaks the line.

Characters in this book:
{roster}

Text before the line:
{prev}

THE LINE:
{line}

Text after the line:
{next}

Answer with ONE name, and nothing else. Use the name at the START of a line \
above - not the alternatives in brackets, which are only there to tell you \
which spellings mean the same person. If the passage does not let you tell who \
speaks, answer UNKNOWN: a wrong name is worse than an honest UNKNOWN, because \
nobody can find it later."""


def build_client(base_url, api_key="local", hosted=False, extra_body=None):
    # Not beside a running job: this talks to the same server a queued
    # generation uses, and calling it by hand during one is the collision the
    # queue exists to prevent. A hosted API never touches this machine's card,
    # so the guard would only refuse a run that cannot collide with anything.
    if not hosted:
        require_free_gpu("two_stage_attribution")
    from llm_provider import OpenAI
    client = OpenAI(base_url=base_url, api_key=api_key,
                    timeout=llm_timeout_seconds())
    if extra_body:
        # The product's own wrapper, as lora_serving_eval uses it, so a
        # provider body (DeepSeek's thinking switch) merges exactly as a
        # profile's provider_extra_body does.
        from llm_provider import ConfiguredOpenAI
        client = ConfiguredOpenAI(client, extra_body)
    return client


def roster_names(lines):
    """-> every name a roster line stands for, canonical and aliases alike.

    "MRS. BENNET [also: BENNET]" -> {"MRS. BENNET", "BENNET"}. Used for the
    artifact's candidate set, which is a question about membership rather than
    about how the cast was shown to the model.
    """
    names = []
    for line in lines:
        match = re.match(r"^(.*?)\s*\[also:\s*(.*?)\]\s*$", line)
        if not match:
            names.append(line.strip())
            continue
        names.append(match.group(1).strip())
        names.extend(alias.strip() for alias in match.group(2).split(","))
    return [n for n in names if n]


def roster_lines(fixture):
    """-> one line per character, canonical name FIRST, aliases in brackets.

    The canonical name is the one the gold actually uses. PDNC alias groups are
    sorted alphabetically, so group[0] is not it: taking group[0] decorated
    ELIZA and left ELIZABETH (401 gold lines) bare, inflated a 74-name cast to
    84 with shadow duplicates, and gave ten characters who never speak an
    alias list of their own.
    """
    speakers = {e.get("expected_speaker") for e in fixture.get("entries", [])}
    aliases = {}
    for group in (fixture.get("aliases") or []):
        names = [n for n in group if n]
        if not names:
            continue
        # Prefer a name the gold speaks with; else the roster's own spelling.
        canonical = next((n for n in names if n in speakers), None)
        if canonical is None:
            canonical = next((n for n in names
                              if n in (fixture.get("roster") or [])), names[0])
        aliases[canonical] = sorted(n for n in names if n != canonical)
    cast = list(fixture.get("roster") or []) or sorted(aliases)
    for name in aliases:
        if name not in cast:
            cast.append(name)
    # A name already listed inside someone's brackets must not ALSO get a bare
    # line of its own. BEAVER speaks in the gold and JOHN BEAVER is the
    # roster's spelling; they are one alias group, and appending the canonical
    # without dropping the roster's spelling printed both - the same shadow
    # duplicate this function was written to remove, surviving on the far side
    # of the fix. One group, one line.
    decorated = {n for rest in aliases.values() for n in rest}
    cast = [n for n in cast if n not in decorated]
    lines = []
    for name in sorted(set(cast)):
        rest = aliases.get(name)
        lines.append(f"{name} [also: {', '.join(rest)}]" if rest else name)
    return lines


def restrict_roster(roster, entry):
    """-> only the roster lines whose character is NAMED near this quote.

    THE LEAD THIS TESTS. arXiv 2307.03734 reports 0.40 end-to-end against 0.78
    once candidates are restricted to coreference-resolved mentions - the
    largest method effect in `external_comparability.json`, and the only one
    the literature credits that is not an oracle. `candidate_restriction.json`
    measured what the same idea costs here with name matching instead of a
    coreference model: the roster falls from 74 characters to 8 and the right
    speaker survives 92.7% of the time.

    WHAT IT CANNOT DO. A speaker named only by pronoun in the window is
    dropped, and that is most of the 7.3 points lost. This is deliberately the
    cheap version - if it moves nothing, a coreference model is the next step
    and not a different idea.

    Matching is whole-word and case-folded on every surface form the line
    carries, canonical and bracketed aliases alike, because a character
    referred to as MRS. BENNET must be kept when the line's head is BENNET.
    """
    import re as _re
    context = " ".join(str(entry.get(k) or "") for k in
                       ("prev_context", "line", "next_context")).upper()
    if not context.strip():
        return roster
    kept = []
    for line in roster:
        head = line.split(" [also:")[0]
        extra = _re.findall(r"\[also: (.+)\]", line)
        forms = [head] + ([x.strip() for x in extra[0].split(",")] if extra else [])
        if any(_re.search(r"\b" + _re.escape(f.upper()) + r"\b", context)
               for f in forms):
            kept.append(line)
    # NEVER HAND BACK AN EMPTY CAST. A quote whose window names nobody would
    # otherwise get a prompt with no candidates at all, which is a different
    # question than the one being asked; fall back to the full roster and let
    # the artifact record how often that happened.
    return kept or roster


def clean_answer(text):
    """-> the name the model meant, from whatever shape it replied in.

    Replies arrive decorated: **NAME**, "NAME", `NAME.`, or the whole roster
    line echoed back because the prompt asked for it verbatim. An exact-string
    comparison scored every one of those wrong, and 19 of 84 cast lines could
    only be answered in a form that failed.
    """
    answer = (text or "").strip()
    answer = re.sub(r"^[\s*_`\"'“‘>-]+|[\s*_`\"'”’.]+$", "", answer)
    answer = answer.split("[also:")[0].split("(also")[0]      # echoed cast line
    answer = answer.split("\n")[0]
    return answer.strip().upper()


def is_decline(answer):
    """UNKNOWN in any decoration the model chooses to wrap it in."""
    return normalize(answer).startswith(DECLINE)


# The measured failure this addresses. On the 2,494 stored PDNC rows, Explicit
# quotes - the category where a 2010 regex, a 2026 encoder and our own trigram
# all score ~.99 - score .645 here, WORSE than Anaphoric. And 186 of the 193
# wrong Explicit rows have the gold speaker's name literally inside this
# prompt: the model is reading "said Mr. Darcy" and answering ELIZABETH.
#
# One sentence, one variable. The control is byte-identical to what shipped, so
# a difference is the sentence and nothing else.
EXPLICIT_HINT = (
    "\n\nIf the text immediately before or after THE LINE names a character "
    "together with a speech verb - for example \"said Elizabeth\", "
    "\"Elizabeth replied\" - then that character is the speaker, and you must "
    "answer with that name even if the surrounding conversation suggests "
    "somebody else."
)

# Measured on the 2,494 stored rows: when the model is wrong, its answer sits
# EARLIER in the alphabetical cast list than the correct one 67.2% of the time
# (563 against 275, sign test p = 1.3e-23). The comparison is paired against
# each row's own gold, so cast composition cancels and a coin would say 50%.
#
# The list is alphabetical because `roster_lines` ends in sorted(); nothing
# about the task wants that order. `shuffled_roster` gives each row its own
# deterministic order, seeded by the quote id, so the systematic component is
# removed rather than replaced by a different fixed one.
# `"Bah!" said Scrooge, "Humbug!"` is ONE quotation whose narration sits between
# its parts, inside the span the context window is measured from - so `said
# Scrooge` appears in neither context and `line` is the joined quote without
# it. Measured before the fixture carried it: among EXPLICIT quotes the
# annotator's own referring expression was absent from everything the model saw
# 69.1% of the time for multi-part quotations against 1.6% for single-part
# ones, costing 11.0 points. `inner_narration` shows it.
# The largest single error mode this project has measured. Using PDNC's
# addressee annotation on the 2,494 stored rows: of the wrong rows where the
# model had a real choice - an addressee AND some other present character both
# available - it named the person being spoken TO 77.8% of the time, against
# 41.2% expected from choosing among present people at random.
#
# It is also cross-lingual. Every error of the Chinese frame rule in #390 was
# `向X道`, "said TO X". A 14B model prompted in English and a regular
# expression in Chinese fail the same way, which makes it a property of the
# task rather than of either system.
SPEAKER_NOT_ADDRESSEE = (
    "\n\nName the character who SPEAKS the line, not the character being "
    "spoken to. A line addressed to someone - "
    "\"he said to Elizabeth\", \"she turned to her father\" - names the "
    "LISTENER, and the listener is not the answer. In a back-and-forth "
    "exchange the speaker of this line is usually whoever was being addressed "
    "in the line before it."
)

# 2026-09-14: on minor-speaker rows the model named one of the book's two
# most frequent speakers in 52% of its wrong answers, and removing those two
# from the cast lifted accuracy +6.5 (GOALS 1.2, the usual-suspect test). The
# cast cannot be trimmed in production, so this is the prompt-level version
# of the same intervention.
MINOR_SPEAKER_HINT = (
    "\n\nDo not default to the story's main characters. Most lines in a novel "
    "are spoken by someone other than the two or three most frequent "
    "speakers, and a minor character on the cast list is the answer whenever "
    "the line's content, address, or the surrounding narration fits them "
    "better. Choose a main character only when the passage supports it."
)

PROMPT_VARIANTS = ("control", "explicit_hint", "shuffled_roster",
                   "inner_narration", "speaker_not_addressee",
                   "minor_speaker_hint")


def build_prompt(entry, roster, narrator=None, variant="control"):
    """-> the exact text sent to the model.

    Extracted so `--keep-prompts` records what was actually asked rather than a
    second copy of this formatting that could drift from it (Rule 15).

    `narrator` appends the book-level first-person prior, using the SAME helper
    pdnc_narrator_prior uses - that experiment measured it worth +17.8 points
    on PDNC (61.7% -> 79.4%), and a second wording here would be a different
    intervention wearing the same name.
    """
    if variant == "shuffled_roster":
        # Seeded by the row, not by the run: two runs of this arm see the same
        # order for the same quote, and no two quotes share one.
        order = random.Random(str(entry.get("id") or entry.get("line") or ""))
        roster = list(roster)
        order.shuffle(roster)
    text = SINGLE_PROMPT.format(
        roster="\n".join(f"- {name}" for name in roster),
        prev=str(entry.get("prev_context") or ""),
        line=str(entry.get("line") or ""),
        next=str(entry.get("next_context") or ""))
    if narrator:
        text = add_narrator_prior(text, narrator)
    if variant == "speaker_not_addressee":
        text += SPEAKER_NOT_ADDRESSEE
    elif variant == "inner_narration":
        inner = str(entry.get("inner_narration") or "").strip()
        if inner:
            # Labelled for what it is. It is neither before nor after the line;
            # calling it either would be a third wrong answer.
            text += ("\n\nNarration interrupting THE LINE:\n%s" % inner)
    elif variant == "explicit_hint":
        text += EXPLICIT_HINT
    elif variant == "minor_speaker_hint":
        text += MINOR_SPEAKER_HINT
    elif variant not in ("control", "shuffled_roster"):
        raise ValueError("unknown prompt variant %r; expected one of %s"
                         % (variant, ", ".join(PROMPT_VARIANTS)))
    return text


def ask(client, model, entry, roster, decoding, narrator=None,
        variant="control"):
    """-> (answer, raw, failure_reason). failure_reason set means no answer."""
    prompt = build_prompt(entry, roster, narrator, variant)
    try:
        response = client.chat.completions.create(
            model=model, temperature=decoding["temperature"],
            max_tokens=decoding["max_tokens"],
            # REASONING OFF. Every sibling harness pins this; without it a
            # thinking model spends the whole budget on its preamble - measured
            # at 213 tokens on this box - and returns an empty string that
            # scores as a WRONG ANSWER rather than as a failure.
            extra_body={"reasoning_effort": decoding.get("reasoning_effort", "none")},
            messages=[{"role": "user", "content": prompt}])
    except Exception as exc:                                  # noqa: BLE001
        return None, None, f"{type(exc).__name__}: {str(exc)[:120]}"
    choice = response.choices[0]
    raw = choice.message.content or ""
    # With --reasoning on, llama.cpp (--reasoning-format deepseek) returns the
    # thinking separately; keep it in the artifact so a wrong pick can be read
    # back to the step where it went wrong (issue #522: "push it against
    # models with the thoughts exposed").
    thinking = getattr(choice.message, "reasoning_content", None) or \
        (getattr(choice.message, "model_extra", None) or {}).get("reasoning_content")
    if thinking:
        raw = raw + "\n<think>" + str(thinking)[:4000] + "</think>"
    if choice.finish_reason == "length" and not clean_answer(raw):
        # Truncated before saying anything: a budget problem, not an opinion.
        return None, raw, "truncated: finish_reason=length with no name"
    if not clean_answer(raw):
        return None, raw, "empty reply"
    return clean_answer(raw), raw, None


def summarise(rows):
    """Counts that keep failures, declines and wrong answers apart."""
    failed = sum(1 for r in rows if r["predicted"] is None)
    declined = sum(1 for r in rows if r["predicted"] == DECLINE)
    correct = sum(1 for r in rows if r["correct"])
    answered = len(rows) - failed - declined
    by_type = {}
    for row in rows:
        kind = (row.get("candidate_provenance") or "unknown").split("|")[-1]
        bucket = by_type.setdefault(kind, {"n": 0, "correct": 0,
                                           "declined": 0, "failed": 0,
                                           "wrong": 0})
        bucket["n"] += 1
        if row["predicted"] is None:
            bucket["failed"] += 1
        elif row["predicted"] == DECLINE:
            bucket["declined"] += 1
        elif row["correct"]:
            bucket["correct"] += 1
        else:
            bucket["wrong"] += 1
    return {
        "n": len(rows), "failed_requests": failed, "declined": declined,
        "answered": answered, "correct": correct,
        # The figure comparable with the published forced-choice number.
        "accuracy_when_answered": (round(correct / answered, 4)
                                   if answered else None),
        # Declines charged as misses, for a run that must answer everything.
        "accuracy_counting_declines": (round(correct / (answered + declined), 4)
                                       if answered + declined else None),
        "by_quote_type": by_type,
    }


def main():
    restricted = unrestricted = 0
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--fixtures", nargs="+",
                    default=sorted(glob.glob(os.path.join(
                        FIXTURES, "attribution_gold_pdnc_*.json"))))
    ap.add_argument("--model", default="qwen3-14b")
    ap.add_argument("--base-url", default="http://127.0.0.1:8090/v1")
    ap.add_argument("--limit", type=int, default=200,
                    help="quotes per book, sampled at random (see --seed)")
    ap.add_argument("--seed", type=int, default=20260819)
    ap.add_argument("--max-tokens", type=int, default=32)
    ap.add_argument("--reasoning", default="none",
                    help="reasoning_effort sent to the server (none|off|low|medium|high). "
                         "Anything but none or off needs --max-tokens large enough for the "
                         "preamble; llama.cpp strips the reasoning from `content` "
                         "when served with --reasoning-format, so the answer parses.")
    ap.add_argument("--tag", default="current",
                    help="artifact suffix; two runs with different --limit "
                         "must not share one path")
    ap.add_argument("--quote-type", default=None,
                    help="measure only one PDNC quote type (Explicit, "
                         "Implicit, Anaphoric). Explicit quotes NAME the "
                         "speaker in the text and are wrong 47.1%% of the time "
                         "with the right name in the supplied cast, which is "
                         "the standout anomaly of the full run.")
    ap.add_argument("--narrator", action="append", default=[],
                    metavar="BOOK=NAME",
                    help="book-level first-person narrator, e.g. "
                         "thesignofthefour=DR. WATSON. The prior measured at "
                         "+17.8 points on PDNC was never combined with the "
                         "wide context window; this is what lets them be. "
                         "Books without an entry are unchanged.")
    ap.add_argument("--restrict-candidates", action="store_true",
                    help="show only characters NAMED in the quote's own "
                         "context window. Measured offline at 74 -> 8 "
                         "candidates for 7.3 points of recall; the run beats "
                         "the unrestricted arm only above 70.7%% on retained "
                         "rows (candidate_restriction.json)")
    ap.add_argument("--drop-top-speakers", type=int, default=0, metavar="K",
                    help="THE USUAL-SUSPECT TEST. Keep only quotes whose "
                         "speaker is NOT one of the book's K most frequent "
                         "gold speakers, and remove those K from the shown "
                         "cast. The 2026-09-13 cue probe found accuracy "
                         "74.5%% for a book's top-2 speakers against 54-60%% "
                         "for everyone else, with 55%% of wrong picks naming "
                         "a MORE frequent speaker; if minor-speaker accuracy "
                         "rises once the frequent names are gone, the model "
                         "was defaulting to them. Pair with "
                         "--keep-top-in-roster for the control arm on the "
                         "same rows.")
    ap.add_argument("--keep-top-in-roster", action="store_true",
                    help="control arm for --drop-top-speakers: same minor-"
                         "speaker rows, full cast shown")
    ap.add_argument("--prompt-variant", default="control",
                    choices=list(PROMPT_VARIANTS),
                    help="control is byte-identical to the shipped prompt")
    ap.add_argument("--keep-prompts", action="store_true",
                    help="record the prompt text, not only its hash. The full "
                         "run stores prompt_sha256 alone, which is enough to "
                         "prove two rows saw the same prompt and useless for "
                         "asking WHY a row failed.")
    ap.add_argument("--out", default=None)
    ap.add_argument("--api-key-env", default=None,
                    help="environment variable holding the API key for a hosted endpoint; "
                         "set, the local GPU guard is skipped and EXPERIMENT_ENV describes the model")
    ap.add_argument("--provider-extra-body", default=None,
                    help="JSON merged into every request body (e.g. DeepSeek's "
                         "'{\"thinking\":{\"type\":\"disabled\"}}')")
    args = ap.parse_args()

    out = args.out or os.path.join(
        REPO, "ab_test_runtime", "experiments",
        f"two_stage_attribution__{args.tag}.json")

    # WHICH MODEL IS ACTUALLY LOADED. models.list() proves a server answers,
    # not which weights it holds - and llama.cpp ignores the model field in the
    # request, so a leftover server (or a LoRA left at a persisted scale) would
    # be measured and reported as this one.
    hosted = bool(args.api_key_env)
    _env = os.environ.get("EXPERIMENT_ENV")
    if _env:
        environment = json.loads(_env)
    elif hosted:
        ap.error("a hosted endpoint needs EXPERIMENT_ENV to say what model answered")
    else:
        from experiments.pdnc_narrator_prior import get_llama_server_environment
        environment = get_llama_server_environment(args.base_url, args.model)

    client = build_client(args.base_url,
                          api_key=os.environ.get(args.api_key_env, "local") if hosted else "local",
                          hosted=hosted,
                          extra_body=json.loads(args.provider_extra_body) if args.provider_extra_body else None)
    decoding = {"temperature": 0.0, "max_tokens": args.max_tokens,
                "reasoning_effort": args.reasoning, "limit": args.limit,
                "seed": args.seed, "sampling": "random",
                "context": "as stored in the fixture (400 chars each side)",
                "provider_extra_body": args.provider_extra_body}
    record = ExperimentRecord(
        "two_stage_attribution", REPO, args.model, args.base_url,
        args.fixtures[0], decoding,
        notes="One request per quote with the cast supplied, against the "
              "one-pass baseline of 83.6% on these same three books "
              "(GOALS.md goal 1.3). Not comparable to 61.7%, which is a "
              "different experiment on different books.",
        environment=environment)
    # The artifact must say which prompt produced it. Two arms whose only
    # difference is one sentence are indistinguishable afterwards otherwise.
    record.meta["prompt_variant"] = args.prompt_variant
    record.meta["restrict_candidates"] = bool(args.restrict_candidates)
    record.enable_checkpoint(out + ".ckpt")

    # BOOK -> NARRATOR, matched on a substring of the fixture stem so the
    # caller writes `thesignofthefour=DR. WATSON` rather than the full
    # `attribution_gold_pdnc_thesignofthefour_w3200`. An entry that matches
    # nothing is fatal: a prior silently applied to no book would report the
    # baseline under the treatment's name.
    narrators = {}
    for spec in args.narrator:
        key, _, name = spec.partition("=")
        if not key or not name:
            raise SystemExit(f"--narrator wants BOOK=NAME, got {spec!r}")
        narrators[key.strip().lower()] = get_valid_narrator_name(name)
    unmatched = [k for k in narrators
                 if not any(k in os.path.basename(p).lower() for p in args.fixtures)]
    if unmatched:
        raise SystemExit(
            f"--narrator names no fixture in this run: {unmatched}\n"
            f"  fixtures: {[os.path.basename(p) for p in args.fixtures]}")

    # Recorded AFTER the map is built. This line used to sit ~11 lines above,
    # before `narrators` existed, so every run of this script raised
    # UnboundLocalError before making a single request - see the commit
    # message. Keep it below the loop that fills the dict.
    record.meta["narrators"] = dict(narrators)

    for path in args.fixtures:
        book = os.path.basename(path).replace(".json", "")
        narrator = next((v for k, v in narrators.items()
                         if k in book.lower()), None)
        if narrator:
            print(f"{book}: first-person narrator = {narrator}", flush=True)
        with open(path, encoding="utf-8") as handle:
            fixture = json.load(handle)
        entries = fixture["entries"]
        if args.quote_type:
            entries = [e for e in entries
                       if e.get("quote_type") == args.quote_type]
            if not entries:
                raise SystemExit(
                    "no %r entries in %s; the gold uses %s"
                    % (args.quote_type, book,
                       sorted({e.get("quote_type") for e in fixture["entries"]})))
        if args.limit and args.limit < len(entries):
            entries = random.Random(args.seed).sample(entries, args.limit)
        groups = alias_groups(fixture)
        roster = roster_lines(fixture)
        if args.drop_top_speakers:
            # Rank by gold quote count on the WHOLE fixture, not the sample.
            counts = {}
            for e in fixture["entries"]:
                counts[e.get("expected_speaker")] = counts.get(e.get("expected_speaker"), 0) + 1
            top = [n for n, _ in sorted(counts.items(), key=lambda kv: -kv[1])[:args.drop_top_speakers]]
            entries = [e for e in entries
                       if not any(same_speaker(e.get("expected_speaker"), t, groups) for t in top)]
            if not args.keep_top_in_roster:
                roster = [line for line in roster
                          if not any(same_speaker(roster_names([line])[0], t, groups) for t in top)]
            print(f"{book}: top-{args.drop_top_speakers} speakers {top} -> "
                  f"{len(entries)} minor-speaker rows, cast {len(roster)}", flush=True)
            record.meta.setdefault("drop_top_speakers", {})[book] = {
                "k": args.drop_top_speakers, "dropped": top, "rows": len(entries),
                "cast_shown": len(roster), "kept_in_roster": bool(args.keep_top_in_roster)}
        for index, entry in enumerate(entries, 1):
            gold_id = f"{book}:{entry['id']}"
            if record.done("single", gold_id):
                continue
            shown = (restrict_roster(roster, entry)
                     if args.restrict_candidates else roster)
            if len(shown) < len(roster):
                restricted += 1
            elif args.restrict_candidates:
                unrestricted += 1
            answer, raw, failure = ask(client, args.model, entry, shown,
                                       decoding, narrator, args.prompt_variant)
            predicted = None if failure else answer
            correct = bool(predicted and predicted != DECLINE
                           and same_speaker(entry.get("expected_speaker"),
                                            predicted, groups))
            # THE NAMES, not the display lines. `roster` is prompt text -
            # "MRS. BENNET [also: BENNET]" - and manifest.add records
            # `in_candidates` as an exact membership test, so passing the
            # decorated form made it False for every character that has an
            # alias: it reported the expected speaker missing from the cast on
            # 2,250 of 2,494 rows when the true figure is ZERO. The prompt keeps
            # the aliases; the artifact records the set they belong to.
            record.add("single", gold_id, entry.get("line"),
                       entry.get("expected_speaker"), predicted, correct,
                       candidates=roster_names(shown),
                       provenance=f"single|{book}|{entry.get('quote_type')}",
                       raw=(raw if raw is not None else failure),
                       prompt=(build_prompt(entry, roster, narrator,
                                            args.prompt_variant)
                               if args.keep_prompts else None))
            if index % 25 == 0:
                print(f"  {book}: {index}/{len(entries)}", flush=True)
        rows = [r for r in record.rows if r["id"].startswith(book + ":")]
        stats = summarise(rows)
        # No format specifier on a value that can be None: that raised
        # TypeError on the all-failed path and lost the book's evidence.
        print(f"{book}: answered {stats['answered']}/{stats['n']}, "
              f"correct {stats['correct']}, declined {stats['declined']}, "
              f"failed {stats['failed_requests']}, "
              f"accuracy_when_answered {stats['accuracy_when_answered']}")

    record.meta["per_book"] = {
        os.path.basename(p).replace(".json", ""): summarise(
            [r for r in record.rows
             if r["id"].startswith(os.path.basename(p).replace(".json", "") + ":")])
        for p in args.fixtures}
    record.meta["overall"] = summarise(record.rows)
    # HOW OFTEN THE RESTRICTION ACTUALLY BIT, so a null result can be told
    # apart from a restriction that never applied. `fell_back` counts quotes
    # whose window named nobody and were shown the full roster instead.
    if args.restrict_candidates:
        record.meta["restriction"] = {
            "rows_restricted": restricted,
            "rows_fell_back_to_full_roster": unrestricted,
            "expected_recall_ceiling": 0.927,
            "beats_unrestricted_only_above": 0.707,
            "measured_by": "candidate_restriction.json",
        }
    written = record.write(out)
    print(f"\nwrote {written}")


if __name__ == "__main__":
    main()
