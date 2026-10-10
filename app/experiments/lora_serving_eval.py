"""Does the adapter still work once it is quantised and served by llama.cpp?

The +11.7 was measured on Qwen3-14B in **bf16 through transformers** with a
peft adapter. Nothing anyone can run on a 16GB card looks like that. The
shippable configuration is a **Q4_K_M base with an f16 LoRA through
llama.cpp**, which is a different numeric stack end to end, and quantisation
could eat some or all of the gain.

This measures the shippable configuration against the same gold.

ONE SERVER, ONE LOADED MODEL. llama-server exposes `POST /lora-adapters`, so
the adapter's scale is toggled between arms rather than restarting with
different weights. Two servers would let a different context size, sampler or
build creep into the comparison and be read as the adapter's effect - the same
reason `distill_eval` used peft's `disable_adapter()` instead of loading two
models.

    base   adapter scale 0.0
    lora   adapter scale 1.0

Everything else - prompts, batching, the text-freeze validator, the retry
policy - is the production `attribute_batch` path, identical between arms.

WHAT A SHORTFALL WOULD MEAN. If `lora` lands well below the +11.7 measured in
bf16, the adapter is not broken: Q4 quantisation of the BASE is the most likely
cause, and the fix is a higher-precision base (Q6_K or Q8_0), not retraining.
Reporting a shortfall as "distillation does not work" would be wrong, and the
bf16 result stands on its own artifact.
"""
import argparse, base64, collections, hashlib, json, os, re, sys, time
import urllib.request

REPO = os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__))))
APP = REPO + "/app/"


def _sha256_file(path):
    """Short sha256 of a file, or a reason it could not be read."""
    try:
        import hashlib
        with open(path, "rb") as fh:
            return hashlib.sha256(fh.read()).hexdigest()[:16]
    except OSError as exc:
        return f"<unreadable: {exc.strerror}>"


sys.path.insert(0, APP)
from generation_checkpoint_deltas import load_generation_delta_checkpoint
from openai import DefaultHttpxClient, OpenAI
from experiments.manifest import ExperimentRecord, strict_shared_summary
from experiments.scoring import (alias_groups, roster_membership_names,
                                 same_speaker)
from experiments.stats import clopper_pearson, paired
from judge_reason_log import record_judge_run
from generate_script import LLMGenParams
# This module lives at app/attribution_prompt_variants.py in this tree; the
# probe checkouts keep a copy under app/experiments/. Importing by bare name
# matches how every other test and caller here reaches it.
from attribution_prompt_variants import make_provider
from three_pass_generate import (PassExhausted, attribute_batch, build_roster,
                                 get_deterministic_named_entry)

M = REPO + "/ab_test_runtime/results/matrix_20260725-115148/"
INPUT_RUN = "qwen3.5-9b-uncensored-hauhaucs-aggressive"
SPECIAL = {"UNKNOWN", "UNNAMED", "NOT_DIALOGUE"}
BATCH = 25


class ServingResponseCapture:
    """Observe HTTP exchanges without changing requests or provider decisions.

    Raw bodies remain private in an explicitly external output directory. Keep
    observer records live until the window ends: validation fills them after
    the callback. HTTP exchanges include the SDK's retries and schema fallback.
    """

    def __init__(self):
        self.attempts = []
        self.pending = {}
        self.validation = []

    def observe_request(self, request):
        body = request.content
        payload = json.loads(body)
        messages = json.dumps(payload.get("messages"), ensure_ascii=False,
                              sort_keys=True, separators=(",", ":"))
        diagnostic = {
            "request_sha256": hashlib.sha256(body).hexdigest(),
            "prompt_sha256": hashlib.sha256(messages.encode("utf-8")).hexdigest(),
            "requested_max_tokens": payload.get("max_tokens"),
            "http_status": None, "raw_response": None,
        }
        self.attempts.append(diagnostic)
        self.pending[id(request)] = diagnostic

    def observe_response(self, response):
        diagnostic = self.pending.pop(id(response.request))
        # The synchronous SDK reads this same body before parsing it. Reading
        # here preserves its bytes and makes non-2xx replies observable too.
        body = response.read()
        diagnostic["http_status"] = response.status_code
        diagnostic["raw_response_body_base64"] = base64.b64encode(body).decode("ascii")
        try:
            payload = json.loads(body)
            choices = payload.get("choices") or []
            choice = choices[0] if choices else {}
            message = choice.get("message") or {}
            diagnostic.update(raw_response=message.get("content"),
                              reasoning_content=message.get("reasoning_content"),
                              finish_reason=choice.get("finish_reason"),
                              usage=payload.get("usage"))
        except (ValueError, AttributeError, TypeError, IndexError):
            diagnostic["response_decode_error"] = True

    def observe_validation(self, record):
        self.validation.append((len(self.attempts) - 1, record))

    def finalize_window(self, start):
        for index, record in self.validation:
            if index >= start:
                # Do not copy the observer's request or exception text: prompt
                # identity and classified failures suffice, without headers.
                self.attempts[index]["validation"] = {
                    key: record[key] for key in (
                        "attempt", "phase", "split_part", "outcome", "failure_codes",
                        "recovery_codes", "quality_metrics", "response_repeat_count",
                        "elapsed_seconds", "effective_max_tokens", "prompt_tokens",
                        "completion_tokens", "reasoning_tokens",
                        "error_category", "retryable", "next_retry_seconds")
                    if key in record}
        self.validation.clear()
        return self.attempts[start:]


def bind_last_attempt(entries, size):
    """Align an exhausted window's final response to its sent entries by `n`.

    validate_attribution rejects the whole response when ONE spoken line comes
    back unnamed, so without this every gold row in the window was recorded as
    batch_failed - including the lines the model answered. The rejected line
    stays unanswered (None); nothing is invented for it. Returns None when the
    response cannot be bound at all (no parseable entries), which keeps the
    batch_failed path for genuine transport failures."""
    if not entries:
        return None
    out = [None] * size
    bound = 0
    for item in entries:
        try:
            n = int(item.get("n"))
        except (AttributeError, TypeError, ValueError):
            continue
        if 0 <= n < size and out[n] is None:
            sp = item.get("speaker")
            sp = sp.strip() if isinstance(sp, str) else None
            out[n] = {"speaker": sp if sp and sp.upper() != "NARRATOR" else None}
            bound += 1
    return out if bound else None


def get_batch_failed_provenance(arm, exc):
    """Provenance for the rows of a window that came back with nothing to score.

    Both ways a window ends unanswered used to write the same `batch_failed`,
    and they mean opposite things. `PassExhausted` with nothing bindable is the
    MODEL failing the contract -- a real failure a user hits, which an adapter
    can genuinely fix (Muse IQ2_XXS gold: 133 base rows, and every failed
    window in its run log is PassExhausted). Anything else is the
    REQUEST failing -- a dead server, a refused connection -- which measures
    nothing about the model. On 2026-09-26 178 base rows of the Q3_K_XL
    nine-novel cell were the second kind and scored as a +6.06 adapter win; an
    earlier complete run of that cell had the same book at 93.2%, 0 unanswered.
    The artifact could not tell the two apart; this records which it was, in
    the `batch_failed=<ExceptionType>` form context_width_production.py uses."""
    return f"{arm}|batch_failed={type(exc).__name__}"


def norm(t):
    return re.sub(r"\W+", "", t or "").lower()


def mentioned_roster(roster, groups, texts, carried=(), cap=30):
    """-> the roster names attested (by name or alias) in `texts`, plus
    `carried` (the previous window's attributed speakers), in roster order,
    capped. XinchaoGou/alexandria-audiobook's related_context() builds its
    roster this way for serial novels - string match on the chunk, not
    embeddings, plus the previous chapter's cast - and it is a cheap attack on
    the usual-suspect prior: a lead who is not on the page is not offered."""
    hay = norm(" ".join(t or "" for t in texts))
    forms = {}
    for name in roster:
        key = norm(name)
        forms[name] = {key} | {a for g in groups if key in g for a in g}
    kept = [name for name in roster
            if any(f and f in hay for f in forms[name])]
    for name in carried:
        if name in roster and name not in kept:
            kept.append(name)
    return kept[:cap]


def set_adapter_scale(base_url, scale):
    """Toggle the served adapter. Verified by reading the state back: a silent
    no-op here would make both arms identical and look like a null result."""
    root = base_url.rsplit("/v1", 1)[0]
    body = json.dumps([{"id": 0, "scale": scale}]).encode()
    req = urllib.request.Request(root + "/lora-adapters", data=body,
                                 headers={"Content-Type": "application/json"},
                                 method="POST")
    urllib.request.urlopen(req, timeout=30).read()
    with urllib.request.urlopen(root + "/lora-adapters", timeout=30) as fh:
        state = json.loads(fh.read())
    got = float(state[0].get("scale", -1))
    if abs(got - scale) > 1e-6:
        raise RuntimeError(f"adapter scale did not take: asked {scale}, "
                           f"server reports {got}")
    return got


def get_book_paths(book, input_dir=None, checkpoint_dir=None):
    source_path = (os.path.join(input_dir, f"{book}.txt") if input_dir
                   else M + f"inputs/{book}.txt")
    checkpoint_path = (
        os.path.join(checkpoint_dir,
                     f"{book}__three_pass.json.threepass_checkpoint.json")
        if checkpoint_dir else
        M + INPUT_RUN + f"/{book}/result.json.threepass_checkpoint.json")
    return source_path, checkpoint_path


def is_attestation_gate_off(gold):
    """Whether this fixture's names are the corpus's own, so the production
    speaker-attestation gate must not judge them.

    The flag lives in `roster_additions.attest_in_source`, a block only SOME
    copies of a fixture carry -- the same drift #670 fixed for the roster.
    main's committed PDNC fixtures have no `roster_additions`, so a run from a
    clean checkout left the gate ON: on 2026-09-27 the 28-book goal-1.3 run
    rejected correct PDNC names ("NANNY", "MAMA") and burned their retries,
    while every nine-novel cell on the boxes, whose copies carry the block,
    ran with it OFF. Every PDNC fixture records `source: "PDNC"`, so that is
    the fallback when the block is absent; an explicit block still decides."""
    additions = gold.get("roster_additions")
    if additions:
        return bool(additions.get("attest_in_source"))
    return gold.get("source") == "PDNC"


def load_book(book, input_dir=None, checkpoint_dir=None):
    gold = json.load(open(APP + f"fixtures/attribution_gold_{book}.json"))
    source_path, checkpoint_path = get_book_paths(
        book, input_dir, checkpoint_dir)
    src = open(source_path, encoding="utf-8").read()
    cp = load_generation_delta_checkpoint(checkpoint_path)
    seg = cp["segmented"]
    roster = [r.upper() for r in
              build_roster([e for e in (cp.get("named") or []) if e], src)]
    # Same fallback as PR #670 on main. Every gold fixture carries its cast in
    # "roster"; only some also duplicate it under "roster_additions", and this
    # line used to read ONLY the duplicate -- so this machine's regenerated
    # nine-novel fixtures resolved to an EMPTY roster and would have scored
    # every row against no candidates while reporting a plausible accuracy.
    # Preferring the duplicate when present keeps existing arms byte-identical.
    extra = ((gold.get("roster_additions") or {}).get("names")
             or gold.get("roster") or [])
    roster = sorted(set(roster) | {n.upper() for n in extra})
    if is_attestation_gate_off(gold):
        # PDNC fixtures name characters the way the corpus does ("A WAITER",
        # "THE COUNT"), which the text only ever writes in lower case, so the
        # production speaker-attestation gate (pass_quality.is_attested_name)
        # rejects a correct answer and burns every retry. The corpus cast list
        # is the roster the model is shown and the gold defines correctness,
        # so the gate is switched off for these books: a wrong name simply
        # scores wrong. Recorded in the artifact's environment notes.
        src = None
    occ = collections.Counter(norm(e.get("text")) for e in seg)
    want = {norm(g["line"]): g for g in gold["entries"]
            if occ[norm(g["line"])] == 1
            and g["expected_speaker"].upper() not in SPECIAL}
    return gold, src, seg, roster, want


def window_surround(seg, win, send, chars):
    """The window as the model could see it whole: every entry of the window
    in order, sent entries carrying their frozen index `n` (unsent narration
    carries None), plus up to `chars` characters of segmented text before and
    after the window. The harness otherwise shows a line only its +-1
    neighbours; Michel et al. attribute inside 4,096-token chunks of the
    complete text and every context-size ablation found (2025-26) says the
    surrounding text is where the accuracy is."""
    pos = {i: n for n, i in enumerate(send)}
    entries = [{"type": seg[i]["type"], "text": seg[i]["text"], "n": pos.get(i)} for i in win]

    def gather(indices, take_from_end):
        out, total = [], 0
        for i in indices:
            t = seg[i].get("text") or ""
            if seg[i].get("type") == "SPOKEN":
                t = f"\u201c{t}\u201d"   # the segmenter strips quote marks; put them back as evidence
            if total + len(t) > chars:
                break
            out.append(t)
            total += len(t) + 1
        return " ".join(reversed(out) if take_from_end else out)
    before = gather(range(win[0] - 1, -1, -1), True) if win and win[0] else ""
    after = gather(range(win[-1] + 1, len(seg)), False) if win else ""
    return {"entries": entries, "before": before, "after": after}


def make_windows(n, batch, cuts=()):
    """Fixed-stride windows over n entries, restarted at every index in cuts
    (the default, no cuts, is the product's own windowing)."""
    edges = sorted({0, n, *(c for c in cuts if 0 < c < n)})
    out = []
    for a, b in zip(edges, edges[1:]):
        for s in range(a, b, batch):
            out.append(list(range(s, min(s + batch, b))))
    return out


def get_eval_arms(base_only=False, lora_only=False):
    """Return serving arms; a base-only server has no adapter endpoint state.

    lora_only runs just the adapter at scale 1. It exists for bases whose own
    arm is already measured and ruinously slow to repeat: Muse IQ2_XXS's base
    holds the JSON contract on 42 of 2,655 nine-novel rows (1.1%) and burns
    every retry doing it, ~600 s a window, so a paired nine-novel cell would
    spend ~60 h re-measuring a known collapse to score the adapter beside it."""
    if base_only and lora_only:
        raise ValueError("base_only and lora_only are mutually exclusive")
    if lora_only:
        return (("lora", 1.0),)
    return (("base", None),) if base_only else (("base", 0.0), ("lora", 1.0))


# The product's own default (generate_script.LLMGenParams.max_tokens). This
# harness used to pin 2000 - half the product's room - which Qwen never
# noticed and Muse overflowed on 70% of batch-25 windows (2026-09-12).
MAX_TOKENS = 4096


def get_eval_metadata(base_only=False, batch=BATCH, reasoning_effort="none",
                      max_tokens=MAX_TOKENS, structured_output="auto",
                      lora_only=False):
    """Describe only settings this evaluator controls or directly observes."""
    arms = get_eval_arms(base_only, lora_only)
    decoding = {"temperature": 0.0, "batch": batch, "max_tokens": max_tokens,
                "reasoning_effort": reasoning_effort,
                # The product's own default since 2026-09-14 (#522 s9.1); the
                # server may still refuse it, which the run log records.
                "structured_output": structured_output,
                "arms": [arm for arm, _ in arms]}
    if base_only:
        notes = (
            "Base-only serving evaluation; no adapter was loaded or toggled. "
            "The evaluator does not observe base quantisation or adapter "
            "precision and makes no claim about either.")
    elif lora_only:
        notes = (
            "Adapter-only serving evaluation: the adapter at scale 1, no base "
            "arm, so nothing here is paired. Compare against a separately "
            "measured base only with the conditions of both stated. The "
            "evaluator does not observe base quantisation or adapter precision "
            "and makes no claim about either.")
    else:
        notes = (
            "Paired serving evaluation. Arms share one server and differ only "
            "by adapter scale, toggled via POST /lora-adapters. The evaluator "
            "does not observe base quantisation or adapter precision and makes "
            "no claim about either.")
    return decoding, notes


@record_judge_run()
def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--books", nargs="+",
                    default=["local_series_0103", "local_series_053"])
    ap.add_argument("--model", default="qwen/qwen3-14b")
    ap.add_argument("--base_url", default="http://127.0.0.1:8090/v1")
    ap.add_argument("--tag", default="local-rocm-lora")
    ap.add_argument("--lora-only", action="store_true",
                    help="score only the adapter arm (scale 1); for a base whose "
                         "own arm is already measured and too slow to repeat. "
                         "The artifact says it is unpaired")
    ap.add_argument("--base-only", action="store_true",
                    help="score an untuned server without querying its empty "
                         "/lora-adapters state")
    ap.add_argument("--batch-size", type=int, default=BATCH,
                    help="segmented entries per attribution request")
    ap.add_argument("--window-limit", type=int, default=0,
                    help="score at most this many evenly spaced windows per book (0 = all)")
    ap.add_argument("--surround-chars", type=int, default=2000,
                    help="characters of segmented text before and after the window "
                         "handed to prompt variants that show the whole passage")
    ap.add_argument("--max-tokens", type=int, default=MAX_TOKENS,
                    help="completion budget per request before escalation "
                         "(default: the product's own)")
    ap.add_argument("--hard-max-tokens", type=int, default=None,
                    help="ceiling for that escalation; set it equal to --max-tokens "
                         "so a runaway reply fails at the first budget instead of "
                         "retrying at 6144/9216/... (default: the product's own)")
    ap.add_argument("--reasoning-effort", default="none",
                    choices=("none", "minimal", "low", "medium", "high",
                             "xhigh", "max"))
    ap.add_argument("--prompt-variant", default="default",
                    help="attribution_prompt_variants.VARIANTS: how the question is asked; "
                         "the output contract and gates are unchanged")
    ap.add_argument("--temperature", type=float, default=0.0,
                    help="attribution sampling temperature; 0 is the product's (deterministic). "
                         "Qwen3.5/3.6 thinking mode documents greedy decoding as degrading "
                         "and looping, so those arms pass the model card's value")
    ap.add_argument("--keep-traces", action="store_true",
                    help="store each window's reasoning trace (message.reasoning_content) "
                         "on its rows, to compare how base and adapter reason")
    ap.add_argument("--capture-responses", action="store_true",
                    help="capture private HTTP replies and final validation; requires "
                         "--output-dir outside the repository")
    ap.add_argument("--output-dir", help="directory for the result and checkpoint "
                    "(default: ab_test_runtime/experiments)")
    ap.add_argument("--api-key-env", default=None,
                    help="environment variable holding the API key for a hosted endpoint")
    ap.add_argument("--provider-extra-body", default=None,
                    help='JSON merged into every request body, e.g. \'{"thinking":{"type":"disabled"}}\'')
    ap.add_argument("--roster-mode", default="full", choices=("full", "mentioned"),
                    help="full: the established roster on every window (the product); "
                         "mentioned: only names attested in this or the previous window's "
                         "text, plus the previous window's attributed speakers, cap 30")
    ap.add_argument("--structured-output", default="auto", choices=("auto", "off"),
                    help="request-level JSON schema on attribution calls "
                         "(the product default is auto)")
    ap.add_argument("--input-dir",
                    help="directory containing corrected <book>.txt inputs")
    ap.add_argument("--checkpoint-dir", help="directory containing corrected "
                    "<book>__three_pass.json.threepass_checkpoint.json files")
    ap.add_argument("--window-cuts", help="chapter_cuts.py output: entry "
                    "indices where a window is forced to start")
    ap.add_argument("--cut-arm", choices=("chapter", "control"),
                    help="which index list in --window-cuts to apply")
    ap.add_argument("--min-roster", type=int, default=1,
                    help="refuse a book whose roster has fewer than this many "
                         "names (default 1: refuse an EMPTY roster). An empty "
                         "roster means the model is shown no candidates at "
                         "all, so every row is scored against nothing while "
                         "the arm still reports a plausible accuracy. Pass 0 "
                         "only when a no-roster arm is deliberately the point.")
    ap.add_argument("--max-hours", type=float, default=0.0,
                    help="stop cleanly if the measured per-window rate "
                         "projects a total longer than this many hours. 0 "
                         "(default) reports the projection and never stops. "
                         "The checkpoint is written as the run goes, so a stop "
                         "here is resumable.")
    args = ap.parse_args()
    if args.base_only and args.lora_only:
        ap.error("--base-only and --lora-only are mutually exclusive")
    if bool(args.window_cuts) != bool(args.cut_arm):
        ap.error("--window-cuts and --cut-arm go together")
    cuts = (json.load(open(args.window_cuts))["books"]
            if args.window_cuts else {})
    if args.batch_size < 1:
        ap.error("--batch-size must be at least 1")
    output_dir = os.path.realpath(args.output_dir or os.path.join(
        REPO, "ab_test_runtime", "experiments"))
    if args.capture_responses:
        if not args.output_dir or os.path.commonpath((output_dir, os.path.realpath(REPO))) == os.path.realpath(REPO):
            ap.error("--capture-responses requires --output-dir outside the repository")
        os.makedirs(output_dir, mode=0o700, exist_ok=True)
        if os.stat(output_dir).st_mode & 0o077:
            ap.error("capture output directory must be private (mode 0700)")

    # A hosted API needs a key and, for DeepSeek, the thinking switch in the
    # request body; a local llama-server needs neither. ConfiguredOpenAI is
    # the product's own wrapper, so the extra body merges exactly as it does
    # for a profile's provider_extra_body.
    api_key = os.environ.get(args.api_key_env, "local") if args.api_key_env else "local"
    capture = ServingResponseCapture() if args.capture_responses else None
    capture_options = ({"http_client": DefaultHttpxClient(event_hooks={
        "request": [capture.observe_request], "response": [capture.observe_response]})}
                       if capture else {})
    client = OpenAI(base_url=args.base_url, api_key=api_key, **capture_options)
    if args.provider_extra_body:
        from llm_provider import ConfiguredOpenAI
        client = ConfiguredOpenAI(client, json.loads(args.provider_extra_body))
    if args.max_tokens < 1:
        ap.error("--max-tokens must be at least 1")
    if args.hard_max_tokens is not None and args.hard_max_tokens < args.max_tokens:
        ap.error("--hard-max-tokens must be at least --max-tokens")
    cap = {} if args.hard_max_tokens is None else {"hard_max_tokens": args.hard_max_tokens}
    params = LLMGenParams(max_tokens=args.max_tokens, context_length=32768,
                          temperature=args.temperature, attribute_temperature=args.temperature,
                          top_p=0.8,
                          reasoning_effort=args.reasoning_effort,
                          structured_output=args.structured_output, **cap)
    _env = os.environ.get("EXPERIMENT_ENV")
    decoding, notes = get_eval_metadata(
        args.base_only, args.batch_size, args.reasoning_effort, args.max_tokens,
        args.structured_output, lora_only=args.lora_only)
    if args.window_cuts:
        decoding["window_cuts"] = {"file": os.path.abspath(args.window_cuts),
                                   "arm": args.cut_arm}
    decoding["hard_max_tokens"] = params.hard_max_tokens
    decoding["prompt_variant"] = args.prompt_variant
    decoding["window_limit"] = args.window_limit
    decoding["roster_mode"] = args.roster_mode
    decoding["temperature"] = args.temperature
    decoding["keep_traces"] = args.keep_traces
    decoding["provider_extra_body"] = args.provider_extra_body
    decoding["capture_responses"] = args.capture_responses
    decoding["surround_chars"] = args.surround_chars
    # Resume identity must include the actual source and reconstructed
    # checkpoint, including shard/delta contents rather than just its header.
    decoding["book_inputs"] = {}
    for book in args.books:
        source_path, checkpoint_path = get_book_paths(book, args.input_dir, args.checkpoint_dir)
        with open(source_path, "rb") as source:
            source_hash = hashlib.sha256(source.read()).hexdigest()
        checkpoint = load_generation_delta_checkpoint(checkpoint_path)
        checkpoint_hash = hashlib.sha256(json.dumps(
            checkpoint, sort_keys=True, ensure_ascii=False, separators=(",", ":")
        ).encode("utf-8")).hexdigest()
        decoding["book_inputs"][book] = {"source_sha256": source_hash,
                                        "checkpoint_sha256": checkpoint_hash}
    if args.window_cuts:
        decoding["window_cuts"]["sha256"] = hashlib.sha256(
            json.dumps(cuts, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()
    record = ExperimentRecord(
        "lora_serving_eval", REPO, args.model, args.base_url,
        # Every book, so gold_files covers every row this run scores.
        [APP + f"fixtures/attribution_gold_{b}.json" for b in args.books],
        decoding,
        environment=json.loads(_env) if _env else None,
        notes=notes)
    record.enable_checkpoint(os.path.join(
        output_dir,
        f"lora_serving_eval__{args.tag}.json.ckpt"))
    per_book, answers = {}, {"base": {}, "lora": {}}
    for book in args.books:
        gold, src, seg, roster, want = load_book(
            book, args.input_dir, args.checkpoint_dir)
        groups = alias_groups(gold)
        provider = (None if args.prompt_variant == "default" else
                    make_provider(args.prompt_variant, [[n.upper() for n in g] for g in groups]))
        # What `in_candidates` is tested against: the names these roster
        # lines stand for, per ExperimentRecord.add's contract. The roster
        # itself is still what the model is SHOWN.
        membership = roster_membership_names(roster, groups)
        windows = make_windows(len(seg), args.batch_size,
                               cuts.get(book, {}).get(args.cut_arm, ()))
        windows = [w for w in windows
                   if any(norm(seg[i].get("text")) in want for i in w)]
        if args.window_limit and len(windows) > args.window_limit:
            # breadth over depth: the same number of windows from every book,
            # evenly spaced through it, so a nine-novel fixture costs what a
            # four-novel one does and no single long book dominates
            step = len(windows) / args.window_limit
            windows = [windows[int(k * step)] for k in range(args.window_limit)]
        print(f"\n{book}: {len(want)} scoreable lines, roster {len(roster)}, "
              f"{len(windows)} windows", flush=True)
        # An empty roster is never a legitimate measurement: the model is shown
        # no candidate names, so every prediction scores against nothing and the
        # arm still reports a plausible-looking accuracy.
        #
        # Measured 2026-09-26: a fixture sync replaced 8 of the 9 nine-novel
        # gold files on one box. The roster comes from the gold's
        # roster_additions, so it went to 0 on every book, and the cell wrote
        # 975 rows and a checkpoint before anyone looked. The same fault cost
        # ~6h on a different box the day before. BOTH TIMES the roster count was
        # printed in this very header and nothing acted on it, which is the
        # whole argument for making it fatal rather than louder.
        if len(roster) < args.min_roster:
            fixture = APP + f"fixtures/attribution_gold_{book}.json"
            raise SystemExit(
                f"REFUSING {book}: roster has {len(roster)} names, need at "
                f"least {args.min_roster}.\n"
                f"  The roster is built from the gold fixture's "
                f"roster_additions, so this usually means a wrong or "
                f"regenerated fixture is on this machine:\n"
                f"    {fixture}\n"
                f"    sha256 {_sha256_file(fixture)}\n"
                f"  Compare that against the hash in an artifact you trust "
                f"(meta.gold_files) before re-running.\n"
                f"  Pass --min-roster 0 only if a no-roster arm is the point.")
        for arm, scale in get_eval_arms(args.base_only, args.lora_only):
            if scale is not None:
                got = set_adapter_scale(args.base_url, scale)
                print(f"  adapter scale now {got}", flush=True)
            started = time.time()
            # PROJECT THE FINISH, EARLY AND OUT LOUD.
            #
            # Three Muse Q1_0 cells consumed ~37 hours across two boxes in
            # September 2026 and produced no artifact at all, because at 5-12
            # minutes per window they could never finish the books they were
            # given. Nothing was wrong with any of them in a way the existing
            # guards could see: the server was healthy, rows bound, the
            # checkpoint advanced, exit codes were clean. They were simply
            # impossible, and nobody could tell until a day had gone.
            #
            # A count of failed or exhausted windows does NOT separate these
            # from a valuable run -- checked against the Muse IQ2_XXS cell that
            # returned +56.8, which logged MORE exhausted windows and FEWER
            # successful bindings than the futile Q1_0 one. Wall-clock
            # projection does separate them, because it is the thing they
            # actually violated.
            projected_at = max(4, len(windows) // 10)
            warned_projection = False
            carried = []
            for k, win in enumerate(windows, 1):
                if k == projected_at and not warned_projection:
                    warned_projection = True
                    per = (time.time() - started) / max(1, k - 1)
                    arm_names = [a for a, _ in get_eval_arms(args.base_only, args.lora_only)]
                    arms_left = len(arm_names) - arm_names.index(arm)
                    books_left = len(args.books) - args.books.index(book)
                    eta_h = per * len(windows) * arms_left * books_left / 3600
                    print(f"  [rate] {per:.1f}s/window after {k - 1}; this cell "
                          f"projects ~{eta_h:.1f}h for the {books_left} "
                          f"book(s) and {arms_left} arm(s) remaining",
                          flush=True)
                    if args.max_hours and eta_h > args.max_hours:
                        raise SystemExit(
                            f"STOPPING: projected ~{eta_h:.1f}h exceeds "
                            f"--max-hours {args.max_hours}.\n"
                            f"  {per:.1f}s per window over the first "
                            f"{k - 1} of {len(windows)}.\n"
                            f"  Rows measured so far are in the checkpoint, so "
                            f"this is resumable -- re-run the same tag once the "
                            f"cell is cheaper (a smaller --window-limit, fewer "
                            f"books) or accept the cost with a larger "
                            f"--max-hours.")
                send = [i for i in win
                        if get_deterministic_named_entry(seg[i]) is None]
                if args.roster_mode == "mentioned":
                    prev = windows[k - 2] if k >= 2 else []
                    shown_roster = mentioned_roster(
                        roster, groups,
                        [seg[i].get("text") for i in list(prev) + list(win)], carried)
                else:
                    shown_roster = roster
                # What the model was SHOWN is what in_candidates must mean
                # (scoring.roster_membership_names): a restricted roster that
                # dropped the gold speaker is recorded as such, not hidden
                # behind the full roster's membership.
                membership = roster_membership_names(shown_roster, groups)
                rows = [i for i in send if norm(seg[i].get("text")) in want]
                if not rows:
                    continue
                if all(record.done(
                        arm,
                        f"{book}:{want[norm(seg[i].get('text'))]['id']}")
                       for i in rows):
                    continue
                frozen = [{"type": seg[i]["type"], "text": seg[i]["text"]}
                          for i in send]
                ctx = [{"previous_context": seg[i - 1] if i else None,
                        "next_context": seg[i + 1] if i + 1 < len(seg) else None}
                       for i in send]
                surround = window_surround(seg, win, send, args.surround_chars)
                why = f"{arm}|scale={scale}"
                traces = []
                capture_start = len(capture.attempts) if capture else 0
                def observe(rec):
                    if args.keep_traces:
                        traces.append(rec.get("reasoning_content"))
                    if capture:
                        capture.observe_validation(rec)
                observer = observe if args.keep_traces or capture else None
                # Reset per window: a stale value would label this window with
                # the previous one's failure.
                failed = f"{arm}|batch_failed=NoOutput"
                outcome = "ok"
                try:
                    out = attribute_batch(client, args.model, frozen, params,
                                          shown_roster, neighbor_contexts=ctx,
                                          source_text=src,
                                          entries_provider=provider,
                                          attempt_observer=observer,
                                          surround=surround)
                except PassExhausted as exc:
                    outcome = "exhausted"
                    # The model answered; one line failed the speaker check and
                    # took the window with it. Score what it said, per row.
                    out = bind_last_attempt(exc.last_entries, len(send))
                    print(f"  {arm} window {k}: PassExhausted, "
                          f"{'scoring last attempt' if out else 'nothing to bind'}",
                          flush=True)
                    why = f"{arm}|scale={scale}|exhausted_last_attempt"
                    failed = get_batch_failed_provenance(arm, exc)
                except Exception as exc:
                    outcome = type(exc).__name__
                    print(f"  {arm} window {k}: {type(exc).__name__}", flush=True)
                    out = None
                    failed = get_batch_failed_provenance(arm, exc)
                finally:
                    if capture:
                        record.meta.setdefault("generation_diagnostics", []).append({
                            "arm": arm, "book": book, "window": k,
                            "outcome": outcome,
                            "attempts": capture.finalize_window(capture_start)})
                last = capture.attempts[-1] if capture and len(capture.attempts) > capture_start else {}
                if out is None:
                    for i in rows:
                        g = want[norm(seg[i].get("text"))]
                        if not record.done(arm, f"{book}:{g['id']}"):
                            record.add(arm, f"{book}:{g['id']}", g["line"],
                                       g["expected_speaker"].upper(), None,
                                       False, candidates=membership,
                                       provenance=failed, raw=last.get("raw_response"),
                                       prompt_sha256=last.get("prompt_sha256"))
                    continue
                carried = sorted({str((o or {}).get("speaker") or "").upper()
                                  for o in (out or []) if (o or {}).get("speaker")}
                                 & set(roster))
                for off, i in enumerate(send):
                    key = norm(seg[i].get("text"))
                    if key not in want:
                        continue
                    g = want[key]
                    row_id = f"{book}:{g['id']}"
                    if record.done(arm, row_id):
                        continue
                    sp = (out[off] or {}).get("speaker") if off < len(out) else None
                    record.add(arm, row_id, g["line"],
                               g["expected_speaker"].upper(), sp,
                               same_speaker(g["expected_speaker"], sp, groups),
                               # The roster the model was shown; see distill_eval.
                               candidates=membership,
                               provenance=why,
                               raw=last.get("raw_response"),
                               prompt_sha256=last.get("prompt_sha256"),
                               reasoning=(next((t for t in reversed(traces) if t), None)
                                          if args.keep_traces else None))
                if k % 25 == 0:
                    print(f"  {arm} {k}/{len(windows)} ...", flush=True)
            arm_rows = [r for r in record.rows
                        if r["arm"] == arm and r["id"].startswith(book + ":")]
            hit = sum(1 for r in arm_rows if r["correct"])
            per_book.setdefault(book, {})[arm] = (hit, len(arm_rows))
            answers[arm].update({r["id"]: r["correct"] for r in arm_rows})
            lo, hi = clopper_pearson(hit, max(len(arm_rows), 1))
            unanswered = sum(1 for r in arm_rows if not r["predicted"])
            causes = collections.Counter(
                (r.get("candidate_provenance") or "").partition("batch_failed=")[2]
                for r in arm_rows
                if "batch_failed=" in (r.get("candidate_provenance") or ""))
            cause_note = (" (" + ", ".join(f"{c} {n}" for c, n in causes.most_common())
                          + ")") if causes else ""
            print(f"  {arm:5} {hit}/{len(arm_rows)} = "
                  f"{hit/max(len(arm_rows),1)*100:5.1f}%  [{lo:.1f}-{hi:.1f}]  "
                  f"unanswered {unanswered}{cause_note}  "
                  f"{time.time()-started:.0f}s",
                  flush=True)

    print("\n  per book")
    if args.lora_only:
        for book, arms in per_book.items():
            l = arms.get("lora", (0, 0))
            print(f"    {book:18} lora {l[0]/max(l[1],1)*100:5.1f}%  (unpaired)")
        tl = sum(v["lora"][0] for v in per_book.values())
        nl = sum(v["lora"][1] for v in per_book.values())
        print(f"\n  pooled  lora {tl}/{nl} = {tl/max(nl,1)*100:.1f}%  (adapter only; no base arm)")
    for book, arms in ({} if args.lora_only else per_book).items():
        b = arms.get("base", (0, 0))
        line = f"    {book:18} base {b[0]/max(b[1],1)*100:5.1f}%"
        if not args.base_only:
            l = arms.get("lora", (0, 0))
            line += (f"  lora {l[0]/max(l[1],1)*100:5.1f}%  "
                     f"{(l[0]/max(l[1],1)-b[0]/max(b[1],1))*100:+6.1f}")
        print(line)
    tb = sum(v.get("base", (0, 0))[0] for v in per_book.values())
    nb = sum(v.get("base", (0, 0))[1] for v in per_book.values())
    if not args.lora_only:
        print(f"\n  pooled  base {tb}/{nb} = {tb/max(nb,1)*100:.1f}%")
    if not args.base_only and not args.lora_only:
        p, x, y, n = paired(answers["base"], answers["lora"])
        tl = sum(v["lora"][0] for v in per_book.values())
        nl = sum(v["lora"][1] for v in per_book.values())
        print(f"  pooled  lora {tl}/{nl} = {tl/max(nl,1)*100:.1f}%")
        print(f"  paired  {(tl/max(nl,1)-tb/max(nb,1))*100:+.1f} points  "
              f"+{y}/-{x} of {n}  p={p:.4g}")
        strict = strict_shared_summary(record.rows)
        if strict and not strict["shared_ids"]:
            print("  strict  nothing shared; accuracy, paired difference and p-value are n/a")
        elif strict:
            sa, sb = strict["arms"]["base"], strict["arms"]["lora"]
            dropped = {a: len(v) for a, v in strict["dropped_ids_by_arm"].items() if v}
            print(f"  strict  base {sa['correct']}/{sa['n']} = {100*(sa['accuracy'] or 0):.1f}%  "
                  f"lora {sb['correct']}/{sb['n']} = {100*(sb['accuracy'] or 0):.1f}%  "
                  f"{100*((sb['accuracy'] or 0)-(sa['accuracy'] or 0)):+.1f} points  "
                  f"+{strict['paired']['improved']}/-{strict['paired']['regressed']} "
                  f"of {strict['shared_ids']}  p={strict['paired']['p']:.4g}  "
                  f"unanswered {dropped or 'none'}")

    out = record.write(os.path.join(
        output_dir,
        f"lora_serving_eval__{args.tag}.json"),
        contract={"expected_arms": tuple(a for a, _ in
                                           get_eval_arms(args.base_only, args.lora_only))})
    print("wrote", out)


if __name__ == "__main__":
    main()
