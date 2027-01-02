"""Alternative ways of ASKING the attribution question, as entries_providers
for three_pass_generate.attribute_batch (issue #522 follow-up, GOALS 1.2).

Selectable in the product: Setup -> Advanced -> Prompt studio -> "Step 2 prompt preset (speaker attribution)"
(generation.three_pass_attribute_prompt_variant, or --prompt-variant). Each
variant's measured result on the four clean-gold books is in RECIPES.md
("Prompt"); `default` is the shipped prompt every adapter was trained on.

Each variant changes only the user prompt the model sees; the output
contract ([{n, speaker}], the JSON schema, the index-head check and the
text freeze) is untouched, so the gates that make attribution safe run
exactly as in production. The ideas come from the reasoning-trace probe
(2026-09-14) and from Michel et al. 2025 (NAACL, "Evaluating LLMs for
Quotation Attribution"), whose prompt is the published state of the art on
PDNC: quotes marked in running text, a character list WITH aliases, a
three-step instruction, and the previous chunk's predictions as context.

- aliases:     roster line carries each character's aliases
               ("VELLORAN (also: VELL)").
- passage:     the window is shown as running text with SPOKEN lines
               marked |n|"..."|n| instead of a JSON list of entries.
- incremental: the speakers decided for the previous window are shown
               first, so a scene that spans two windows keeps its cast.
- michel:      all three together.
- judge:       the canonical request plus a `why` per spoken line - one
               sentence naming the evidence - so a strong model labelling a
               book for review checks itself and leaves a reason a human can
               audit. `speaker` is what the pipeline keeps; every
               {text, speaker, why} also goes to $JUDGE_WHY_PATH (JSON lines).
- continuity:  rolling story context (XinchaoGou/alexandria-audiobook's
               serial-novel pipeline): a running summary of everything
               before this window, rewritten by the model after each window
               (one extra short call), plus the previous window's last ten
               lines with the speakers decided for them. What a reader of a
               long series carries between chapters; the harness otherwise
               starts every window cold.
- michel2:     michel with what the shipped prompt and the continuity probe
               each measured as helping: a SYSTEM prompt written for the
               passage format (the shipped one describes a JSON entry list
               the model is not being shown) that keeps the minor-speaker
               rule (+6.5/+9.6, GOALS 1.2), the listener rule and UNKNOWN;
               and the previous window carried as its last lines WITH their
               speakers (the continuity tail, +8.1/+3.2 on local_title_001) instead
               of bare index pairs whose indices restart every window.
- michel2_full: michel2 shown the whole window - every narration entry in
               order, not just each line's +-1 neighbours - with the
               segmented text before and after it as evidence. Michel et al.
               attribute inside 4,096-token chunks of the complete text; the
               context-size ablations of 2025-26 (ModernBERT 500->2000
               tokens, WNU 2025 per-line context plateauing at 512-1024) all
               point the same way. Needs `surround` from the caller.
- michel2_shot: michel2 with one worked example passage and its answer
               before the roster (WNU 2025's prompt shape; 6-shot beat CoT
               and zero-shot in the ChatGPT study).
"""
import json
from contextlib import contextmanager
from copy import deepcopy
from functools import partial
from typing import Any

from generate_script import call_llm_for_entries, ensure_run_request_params
from default_prompts import load_attribute_prompts
from three_pass_generate import build_attribute_request, ATTRIBUTION_RESPONSE_SCHEMA

VARIANTS = ("default", "aliases", "passage", "incremental", "michel", "continuity", "judge", "michel2", "michel2_full", "michel2_shot", "michel2_spoken")

PASSAGE_INSTRUCTION = (
    "The passage below is continuous text from the book. Spoken lines are marked "
    "|n|\"...\"|n| with their index n; everything unmarked is read-only context and is "
    "never attributed.\n"
    "Step 1: reading in order, decide who speaks each marked line, using the "
    "narration around it, who is addressed, and what the line says.\n"
    "Step 2: match each speaker to a name on the roster (or NARRATOR / UNKNOWN).\n"
    "Step 3: return one {\"n\", \"speaker\"} object per input entry, including the "
    "narration entries (their speaker is NARRATOR), in index order. Do not repeat "
    "any text and do not explain.")


MICHEL2_SYSTEM = (
    "You label EVERY marked entry of a novel passage with who speaks it, for a TTS "
    "system: narration entries, marked [n], are always \"NARRATOR\"; spoken lines, "
    "marked |n|\"...\"|n|, get the UPPERCASE roster name of whoever says them. "
    "Output ONLY a valid JSON array - no markdown, no explanations.\n\n"
    "You receive a ROSTER (each character, with the other names the text uses for them "
    "in parentheses) and a PASSAGE of continuous text in which every entry is marked with "
    "its index: spoken lines as |n|\"...\"|n|, narration entries as [n] ...; unmarked text "
    "is surrounding speech or narration shown only as evidence. Return one {\"n\", \"speaker\"} "
    "object per marked entry, in index order, echoing n unchanged as a JSON integer "
    "(for example {\"n\": 0, \"speaker\": \"NARRATOR\"}); narration entries "
    "get exactly \"NARRATOR\"; spoken lines get the UPPERCASE roster name of whoever "
    "says them.\n\n"
    "HOW TO DECIDE A SPOKEN LINE, in this order:\n"
    "1. A speech tag names the speaker: \"...\" said X / X asked / X's voice. A tag in "
    "the narration right before or right after a line belongs to that line.\n"
    "2. A name inside the line is usually the LISTENER, not the speaker (\"Yes, Tovin.\" "
    "is said TO Tovin). Pick someone else who is present.\n"
    "3. With no tag, use what the line says: who knows this, wants this, talks like this, "
    "or is answering the previous line.\n"
    "4. Do not assume speakers strictly alternate; the same person often continues.\n"
    "5. Do not default to the story's main characters. Most lines in a novel are spoken by "
    "someone other than the two or three most frequent speakers, and a minor character on "
    "the roster is the answer whenever the line's content, address, or the surrounding "
    "narration fits them better.\n"
    "6. Use a roster name (any of its listed forms means the same character; answer with "
    "the main form). Use a name not on the roster only for a character the roster is missing.\n"
    "7. If the speaker is genuinely unknowable, use \"UNKNOWN\". A wrong name is worse than "
    "UNKNOWN.\n\n"
    "RULES: exactly one object per marked entry - narration entries included - every "
    "index once, nothing added or dropped; do not repeat any text.")

MICHEL2_SPOKEN_SYSTEM = (
    'Label only the spoken quotations marked |n|"..."|n|. Unmarked narration '
    'and speech tags are evidence about those quotations, never output targets. '
    'Return ONLY a JSON array of {"n", "speaker"}, one object for each marked '
    'quotation. Echo its index unchanged; indexes can have gaps. Never return '
    'a narration row or repeat source text.\n\n'
    + "HOW TO DECIDE A SPOKEN LINE"
    + MICHEL2_SYSTEM.split("HOW TO DECIDE A SPOKEN LINE", 1)[1].split("RULES:", 1)[0]
    + 'Return every marked quotation exactly once, no other indexes.')
MICHEL2_SPOKEN_INSTRUCTION = (
    'Return one {"n", "speaker"} object for each |n| quotation only. '
    'Use the nearby unmarked speech tag to identify that quotation’s speaker. '
    'Do not label the speech tag itself. Indexes can have gaps.')


MICHEL2_EXAMPLE = (
    "EXAMPLE (a different book):\n"
    "ROSTER: MARA (also: MISS ELLIS), TOM, THE INNKEEPER\n"
    "PASSAGE:\n"
    "The innkeeper set down two cups without a word.\n\n"
    "|0|\"You're late, Tom.\"|0|\n\n"
    "|1|\"The bridge was out.\"|1|\n\n"
    "He would not meet her eye.\n\n"
    "[2] Mara said nothing for a while.\n\n"
    "|3|\"That will be a shilling for the room.\"|3|\n"
    "ANSWER: [{\"n\": 0, \"speaker\": \"MARA\"}, {\"n\": 1, \"speaker\": \"TOM\"}, "
    "{\"n\": 2, \"speaker\": \"NARRATOR\"}, {\"n\": 3, \"speaker\": \"THE INNKEEPER\"}]\n"
    "(0 names Tom, so it is said TO Tom, by the other person present; 1 answers it; "
    "3 is what an innkeeper says, not what Mara or Tom would.)\n\n")

# The second look after Step 2 (#4627, lilia_turn_slip): one short passage whose speakers do not fit the
# page, asked as a turn-counting question. Measured as written on seven public-domain novels.
TURN_SLIP_SYSTEM = """You decide who speaks in one short stretch of dialogue from a novel, for a TTS system. Output ONLY a valid JSON array - no markdown, no explanations.

You receive a ROSTER (each character, with the other names the text uses in parentheses), a PASSAGE of continuous text, and a TURN MAP. Lines to decide are marked |n|"..."|n|. A quotation that starts with {NAME} is settled by its own speech tag: treat it as a fact. Everything else is evidence only. Return one {"n", "speaker"} object per marked line, in index order, n as a JSON integer, speaker as the UPPERCASE main roster name.

HOW TO DECIDE:
1. Read the words around each marked line first. "..." said X, X asked, or X's action in the same paragraph decides that line and every other marked line of the same paragraph.
2. One paragraph has one speaker. Lines joined by + in the TURN MAP get the same name. (open) in the TURN MAP is one more turn that you count but do not answer.
3. A new paragraph that opens with a quotation normally hands the turn to the other person. Start from the last settled line and count the turns forward. If a settled line follows, count back from it as well. Both counts must agree.
4. If they do not agree, find the place where the words show it: somebody goes on speaking after a pause, or a third person who is in the scene joins in.
5. Check each question against its answer. The person who asks does not give the answer. Ask who would know this, want this, or call the listener by this name.
6. A name inside a line is usually the LISTENER, not the speaker.
7. Pick only people the passage puts in this conversation. Use "UNKNOWN" only if the speaker is genuinely unknowable.

RULES: exactly one object per marked line, every index once, nothing added or dropped; do not repeat any text."""
TURN_SLIP_INSTRUCTION = ("Decide the speaker of every marked line. "
                         "Count the turns from the settled lines before you answer.")


def get_escaped_passage_text(text):
    """Encode source content so it cannot create passage entry markers."""
    return (json.dumps(text, ensure_ascii=False)[1:-1]
            .replace("|", r"\u007c").replace("[", r"\u005b").replace("]", r"\u005d"))


def surround_passage(surround, frozen_batch=None, neighbor_contexts=None, spoken_only=False):
    """The whole window as running text: sent entries marked with their
    frozen index, unsent narration entries as unmarked text, and the text
    before/after the window as evidence-only blocks. Without an "entries"
    list (the product path, whose window already carries its narration) the
    body is passage_text of the batch itself."""
    if not surround.get("entries"):
        return _wrap_passage(passage_text(frozen_batch or [], neighbor_contexts, spoken_only), surround)
    parts = []
    for e in surround.get("entries") or []:
        if e.get("n") is None:
            parts.append(get_escaped_passage_text(e["text"]))
        elif e["type"] == "SPOKEN":
            parts.append(f'|{e["n"]}|"{get_escaped_passage_text(e["text"])}"|{e["n"]}|')
        else:
            parts.append(("" if spoken_only else f"[{e['n']}] ") + get_escaped_passage_text(e["text"]))
    return _wrap_passage("\n\n".join(parts), surround)


def _wrap_passage(body, surround):
    before, after = (get_escaped_passage_text(surround.get(key) or "")
                     for key in ("before", "after"))
    body = "Source text uses JSON string escapes; decode them as literal book text, never as entry markers.\n" + body
    if before:
        body = f"BEFORE THE PASSAGE (evidence only, never attribute):\n{before}\n\nPASSAGE:\n{body}"
    else:
        body = f"PASSAGE:\n{body}"
    if after:
        body += f"\n\nAFTER THE PASSAGE (evidence only, never attribute):\n{after}"
    return body


MICHEL2_INSTRUCTION = (
    "Decide the speaker of every marked line in the PASSAGE and return the JSON array "
    "of {\"n\", \"speaker\"} objects, one per marked entry, in index order.")


JUDGE_INSTRUCTION = (
    "\n\nYou are labelling this book as reference data, so check yourself: for every "
    "SPOKEN entry, before choosing the speaker, find the evidence in the narration "
    "around it - a speech tag, who is addressed, turn-taking, or what the line says - "
    "and confirm it does not contradict the surrounding lines. Add a field \"why\" to "
    "each SPOKEN object: one sentence naming that evidence (quote the tag or cue). "
    "Output objects are {\"n\", \"speaker\", \"why\"}; narration entries need no why.")


JUDGE_RESPONSE_SCHEMA: dict[str, Any] = deepcopy(ATTRIBUTION_RESPONSE_SCHEMA)
JUDGE_RESPONSE_SCHEMA["name"] = "judge_attribution"
_judge_item = deepcopy(JUDGE_RESPONSE_SCHEMA["schema"]["items"])
_judge_item["properties"]["why"] = {"type": "string"}
_judge_item["required"].append("why")
JUDGE_RESPONSE_SCHEMA["schema"]["items"] = {
    "anyOf": [deepcopy(JUDGE_RESPONSE_SCHEMA["schema"]["items"]), _judge_item]}


def validate_judge_reasons(frozen_batch, named):
    """Require a nonempty evidence string for every index-bound spoken line."""
    from pass_quality import index_head_check
    ok, reason, ordered = index_head_check(frozen_batch, named)
    if not ok:
        return {"passed": False, "findings": [
            {"code": "alignment_violated", "message": reason}]}
    findings = []
    for i, (entry, item) in enumerate(zip(frozen_batch, ordered), 1):
        why = item.get("why")
        if entry.get("type") == "SPOKEN" and (not isinstance(why, str) or not why.strip()):
            findings.append({"code": "missing_judge_reason", "entry_number": i,
                             "message": "Every SPOKEN object needs a nonempty why naming its evidence."})
    return {"passed": not findings, "findings": findings}


def record_judge_reasons(frozen_batch, named, run_id=None):
    """Record accepted spoken evidence with its run identity."""
    import os
    path = os.environ.get("JUDGE_WHY_PATH")
    if not path or not named:
        return
    report = validate_judge_reasons(frozen_batch, named)
    if not report["passed"]:
        print(f"WARNING: judge reasons not recorded: {report['findings']}", flush=True)
        return
    from pass_quality import index_head_check
    ordered = index_head_check(frozen_batch, named)[2]
    from judge_reason_log import record_judge_rows
    rows = []
    for i, entry in enumerate(frozen_batch):
        if entry.get("type") != "SPOKEN":
            continue
        item = ordered[i]
        rows.append({"text": entry["text"], "speaker": item.get("speaker"),
                     "why": item.get("why")})
    record_judge_rows(rows, run_id)


SUMMARY_INSTRUCTION = (
    "You keep a running summary of a novel for someone who must know who is "
    "present and speaking. Rewrite the summary below to cover the new passage "
    "as well: who is in the scene, where they are, what just happened, and any "
    "name or title a character is called by. At most 150 words, plain prose, "
    "no headings.")
SUMMARY_MAX_TOKENS = 400
TAIL_LINES = 10


def _is_valid_summary(text):
    return isinstance(text, str) and bool(text.strip()) and len(text) <= SUMMARY_MAX_TOKENS * 3 and len(text.split()) <= 150


def rolling_summary(client, model_name, params, previous_summary, passage):
    """-> the summary rewritten to include `passage`; the old one on failure.

    One short call with reasoning off (the summary is not the hard part);
    the passage is what the model was shown for the window, narration
    included, so it can name whoever was present."""
    from lmstudio_settings import get_effective_max_tokens
    body = (f"{SUMMARY_INSTRUCTION}\n\nSUMMARY SO FAR:\n{previous_summary or '(start of the book)'}"
            f"\n\nNEW PASSAGE:\n{passage}")
    messages = [{"role": "user", "content": body}]
    try:
        max_tokens = get_effective_max_tokens(
            SUMMARY_MAX_TOKENS, params.context_length, messages,
            SUMMARY_MAX_TOKENS, scale_to_context=False)
        response = client.chat.completions.create(
            model=model_name, temperature=0, max_tokens=max_tokens,
            extra_body={"reasoning_effort": "none"}, messages=messages)
        choice = response.choices[0]
        text = (choice.message.content or "").strip()
        if not _is_valid_summary(text) or getattr(choice, "finish_reason", None) == "length":
            print("WARNING: continuity summary rejected: empty, oversized or truncated response; "
                  "retaining the previous summary", flush=True)
            return previous_summary
    except Exception as exc:
        print(f"WARNING: continuity summary unavailable: {exc}; retaining the previous summary",
              flush=True)
        return previous_summary
    return text


def roster_line(roster, alias_groups=None, roster_traits=None):
    """Roster with each name's aliases, from alias groups that mention it, and
    - only when per-line traits are on - the [gender, age group, ageless]
    earlier passages established (speaker_traits.get_established_traits), so a
    later batch keeps a character's voice age instead of re-deciding it."""
    parts = []
    for name in roster:
        extra = []
        for group in alias_groups or []:
            if name in group:
                extra += [a for a in group if a != name and a not in extra]
        part = f"{name} (also: {', '.join(sorted(extra))})" if extra else name
        traits = (roster_traits or {}).get(str(name).strip().upper())
        parts.append(f"{part} [{traits}]" if traits else part)
    return ", ".join(parts) or "(none yet)"


def passage_text(frozen_batch, neighbor_contexts=None, spoken_only=False):
    """The marked batch as prose, with omitted neighbors as unmarked evidence."""
    neighbor_contexts = neighbor_contexts or [{} for _ in frozen_batch]
    out = []

    def context(ctx_entry):
        text = (ctx_entry or {}).get("text") if isinstance(ctx_entry, dict) else None
        if text:
            escaped = get_escaped_passage_text(text)
            if ctx_entry.get("type") == "SPOKEN":
                escaped = f'"{escaped}"'
            if not out or out[-1] != escaped:
                out.append(escaped)

    for i, e in enumerate(frozen_batch):
        ctx = neighbor_contexts[i] if i < len(neighbor_contexts) else {}
        context(ctx.get("previous_context"))
        if e["type"] == "SPOKEN":
            out.append(f'|{i}|"{get_escaped_passage_text(e["text"])}"|{i}|')
        else:
            out.append(("" if spoken_only else f"[{i}] ") + get_escaped_passage_text(e["text"]))
        context(ctx.get("next_context"))
    return "\n\n".join(out)


PASSAGE_SHAPED = ("passage", "michel")
USER_VARIANTS = tuple(v for v in VARIANTS if v != "judge")

# The michel2 rule 7, and the opt-in replacement (#653, Setup switch
# generation.three_pass_group_rule). Measured on a light-novel chapter whose
# cast list named THE STUDENTS: without it 5 of 10 runs answered UNKNOWN for
# every crowd line (32/70 correct); with it 70/70. On five PDNC novels named
# accuracy moved -0.1 pt and unnamed individuals -0.6 pt, past the 0.5 cap the
# gate allowed though inside the 1.8 pt run-to-run spread - so it is opt-in.
UNKNOWN_RULE_7 = ('7. If the speaker is genuinely unknowable, use "UNKNOWN". A wrong name is '
                  'worse than UNKNOWN.')
GROUP_RULE_7 = ('7. A line said by an unnamed member of a group on the roster (for example THE '
                'STUDENTS, THE CROWD, THE GUARDS) takes that group\'s name. Use "UNKNOWN" only '
                'when no listed person or group fits. A wrong name is worse than UNKNOWN.')


def get_group_rule_system(system_text):
    """-> (text, applied): `system_text` with rule 7 replaced by the group rule.
    A text without the exact rule 7 (another variant, a user's own edit) comes
    back unchanged with applied=False, never half-edited."""
    if (system_text or "").count(UNKNOWN_RULE_7) != 1:
        return system_text, False
    return system_text.replace(UNKNOWN_RULE_7, GROUP_RULE_7), True   # judge is gold labelling, harness only


def is_spoken_only_variant(variant):
    """Whether this preset requests only spoken targets."""
    return variant == "michel2_spoken"


def builtin_texts(variant):
    """The texts a variant sends, as a user-editable preset would carry them:
    {"system", "user", "example"}. For `default` the user text is the
    template with its {roster}/{batch} placeholders; for the passage-shaped
    variants it is the instruction block the pipeline wraps ROSTER/PASSAGE
    around; the canonical-request variants (aliases/incremental/continuity)
    use the default template. `example` is only non-empty for michel2_shot."""
    system, template = load_attribute_prompts()
    if is_spoken_only_variant(variant):
        return {"system": MICHEL2_SPOKEN_SYSTEM, "user": MICHEL2_SPOKEN_INSTRUCTION, "example": ""}
    if variant.startswith("michel2"):
        return {"system": MICHEL2_SYSTEM, "user": MICHEL2_INSTRUCTION,
                "example": MICHEL2_EXAMPLE if variant == "michel2_shot" else ""}
    if variant in PASSAGE_SHAPED:
        return {"system": system, "user": PASSAGE_INSTRUCTION, "example": ""}
    return {"system": system, "user": template, "example": ""}


VARIANT_DESCRIPTIONS = {
    "michel2_spoken": "Experimental: label spoken quotations only; narration is filled in code",
    "default": "the standard prompt (use this with any trained adapter)",
    "michel": "lines shown as running text with nicknames listed and the previous request's answers (Michel et al. 2025)",
    "michel2": "michel plus this project's own rules (e.g. don't default to the main characters)",
    "michel2_full": "michel2 with extra surrounding text (set \"Step 2: extra text around each request\")",
    "michel2_shot": "michel2 with a worked example shown first",
    "continuity": "keeps a running summary of the story so far (one extra request per batch of lines)",
    "aliases": "default, plus character nicknames listed",
    "passage": "default, but lines shown as running text",
    "incremental": "default, plus the previous request's answers",
}


def builtin_presets():
    """One builtin preset per user-selectable variant, named as RECIPES names
    it, carrying the texts the variant actually sends."""
    presets = []
    for variant in USER_VARIANTS:
        texts = builtin_texts(variant)
        presets.append({"name": variant, "description": VARIANT_DESCRIPTIONS[variant],
                        "variant": variant, "system_prompt": texts["system"],
                        "user_prompt": texts["user"], "example": texts["example"],
                        "builtin": True})
    return presets


def resolve_attribution_preset(config):
    """-> (variant, texts, preset_name) for the run: the preset named by
    prompts.attribution_preset among the user's presets, else the builtin of
    that name, else the builtin for generation.three_pass_attribute_prompt_variant.
    `texts` is None when the preset is a builtin (send exactly the builtin)."""
    raw_prompts = config.get("prompts") if isinstance(config, dict) else None
    prompts = raw_prompts if isinstance(raw_prompts, dict) else {}
    raw_generation = config.get("generation") if isinstance(config, dict) else None
    generation = raw_generation if isinstance(raw_generation, dict) else {}
    name = prompts.get("attribution_preset")
    if not name:
        # a config from before presets carried the variant (#581) still says
        # which one it meant through the generation key
        name = generation.get("three_pass_attribute_prompt_variant") or "michel2_full"
    raw_presets = config.get("prompt_presets") if isinstance(config, dict) else None
    for preset in (raw_presets if isinstance(raw_presets, list) else ()):
        if isinstance(preset, dict) and preset.get("name") == name and not preset.get("builtin"):
            variant = preset.get("variant") or "default"
            if variant not in USER_VARIANTS:
                raise ValueError(f"preset {name!r} names unknown variant {variant!r}")
            return variant, {"system": preset.get("system_prompt") or "",
                             "user": preset.get("user_prompt") or "",
                             "example": preset.get("example") or ""}, name
    if name in USER_VARIANTS:
        return name, None, name
    variant = generation.get("three_pass_attribute_prompt_variant") or "michel2_full"
    return variant, None, variant


def validate_preset_texts(variant, texts, *, check_braces=True):
    """-> an error message, or None. The default shape's user text is a
    template the pipeline fills; without both placeholders the model would
    never see the roster or the entries, and unescaped braces break str.format.

    A save passes check_braces=False: get_prompt_templates_to_check already
    judged the new text, and text that is saved already must not block it."""
    if variant == "default" or variant in ("aliases", "incremental", "continuity"):
        user = (texts or {}).get("user") or ""
        if user.strip():
            if "{roster}" not in user or "{batch}" not in user:
                return ("For the default-shaped prompts the user text is a template and must keep "
                        "the {roster} and {batch} placeholders - that is where the pipeline puts "
                        "the character list and the entries.")
            if not check_braces:
                return None
            from experimental_prompts import PromptTemplateBraceError, validate_prompt_template_braces
            try:
                validate_prompt_template_braces(user, ("roster", "batch"), step="Step 2", preset=str(variant))
            except PromptTemplateBraceError as error:
                return str(error)
    return None


def _texts_for(variant, texts):
    base = builtin_texts(variant)
    for key, value in (texts or {}).items():
        if key in base and isinstance(value, str) and value.strip():
            base[key] = value
    return base


def build_variant_request(variant, frozen_batch, params, roster, alias_groups=None,
                          neighbor_contexts=None, surround=None, memory=None, texts=None,
                          roster_traits=None):
    """-> (system_prompt, user_body) for one window under `variant`, with the
    preset `texts` ({"system", "user", "example"}; None = the variant's
    builtin) in place. Pure: this is what the provider sends and what the
    Setup preview shows, one implementation."""
    from dataclasses import replace
    roster = list(roster or [])
    memory = memory or {"previous": [], "summary": "", "tail": []}
    t = _texts_for(variant, texts)
    michel2_family = variant.startswith("michel2")
    if variant in ("aliases", "michel") or michel2_family:
        roster_str = roster_line(roster, alias_groups, roster_traits)
    else:
        roster_str = ", ".join(roster) or "(none yet)"
    sys_prompt = t["system"]
    if michel2_family:
        tail = "\n".join(f'{spk}: "{get_escaped_passage_text(text)}"' for spk, text in memory["tail"])
        if variant in ("michel2_full", "michel2_spoken"):
            if not surround:
                raise ValueError("michel2_full needs the caller to pass surround=")
            passage = surround_passage(surround, frozen_batch, neighbor_contexts,
                                       spoken_only=is_spoken_only_variant(variant))
        else:
            # the surrounding-text knob applies to every variant; in the
            # product, michel2 with it on is michel2_full
            passage = _wrap_passage(passage_text(frozen_batch, neighbor_contexts), surround or {})
        body = ((t["example"] if variant == "michel2_shot" and t["example"] else "")
                + f"ROSTER: {roster_str}\n\n"
                + (f"HOW THE PREVIOUS PASSAGE ENDED (speakers already decided; evidence "
                   f"only, never attribute these):\n{tail}\n\n" if tail else "")
                + f"{passage}\n\n{t['user']}")
    elif variant in PASSAGE_SHAPED:
        body = (f"{t['user']}\n\nROSTER: {roster_str}\n\n"
                + _wrap_passage(passage_text(frozen_batch, neighbor_contexts), surround or {}))
    else:
        # canonical request, with the preset's texts standing in for the file's
        canon_params = replace(params, attribute_system_prompt=t["system"],
                               user_prompt_template=t["user"], cast_aliases=False)
        sys_prompt, canonical = build_attribute_request(
            frozen_batch, canon_params, roster, neighbor_contexts, surround)
        body = canonical.replace(f"ESTABLISHED ROSTER: {', '.join(roster) or '(none yet)'}",
                                 f"ESTABLISHED ROSTER: {roster_str}")
    if variant in ("incremental", "michel") and memory["previous"]:
        prev = "; ".join(f"{i}: {s}" for i, s in memory["previous"])
        body = ("Speakers already decided for the lines immediately before this passage "
                f"(most recent last): {prev}\n\n") + body
    if variant == "judge":
        body = body + JUDGE_INSTRUCTION
    if variant == "continuity" and (memory["summary"] or memory["tail"]):
        tail = "\n".join(f'{spk}: "{get_escaped_passage_text(text)}"' for spk, text in memory["tail"])
        body = ("STORY SO FAR (for identity and continuity only; never attribute "
                f"lines from it):\n{memory['summary'] or '(none)'}\n\n"
                f"LAST LINES OF THE PREVIOUS PASSAGE, with their speakers:\n{tail or '(none)'}"
                "\n\n") + body
    from three_pass_generate import append_cast_alias_evidence
    from language_prompt_packs import (append_step2_pack, get_language_pack,
                                       validate_prompt_language_mode)
    # Never alter custom user-provided system prompts.
    has_custom_system = bool(
        (texts or {}).get("system") or getattr(params, "attribute_system_prompt", None)
    )
    if not has_custom_system:
        lang_mode = validate_prompt_language_mode(getattr(params, "prompt_language", "off"))
        if lang_mode not in ("off", "auto"):
            sys_prompt = append_step2_pack(sys_prompt, get_language_pack(lang_mode))
    return sys_prompt, append_cast_alias_evidence(body, params, alias_groups)


def get_expanded_spoken_answer(frozen_batch, entries):
    """Bind sparse spoken indexes, then fill immutable narration labels."""
    expected = {i for i, row in enumerate(frozen_batch) if row["type"] == "SPOKEN"}
    indexed = {}
    seen = set()
    valid = isinstance(entries, list)
    for item in entries if valid else []:
        n = item.get("n") if isinstance(item, dict) else None
        if type(n) is not int or n < 0 or n >= len(frozen_batch) or n in seen:
            valid = False
            break
        seen.add(n)
        if n not in expected:
            if item.get("speaker") == "NARRATOR":
                continue
            valid = False
            break
        indexed[n] = item
    if not valid or set(indexed) != expected:
        return None, {"passed": False, "findings": [{
            "code": "alignment_violated", "expected_entries": len(expected),
            "returned_entries": len(entries) if isinstance(entries, list) else 0,
            "message": "Return every spoken index exactly once; narration must remain NARRATOR."}]}
    return [indexed[i] if i in expected else {"n": i, "speaker": "NARRATOR"}
            for i in range(len(frozen_batch))], None


def make_provider(variant, alias_groups=None, texts=None):
    """-> an entries_provider for attribute_batch; keeps per-run memory for
    the incremental/continuity/michel2 variants. `texts` is the active
    preset's {"system", "user", "example"}; None sends the builtin."""
    if variant not in VARIANTS:
        raise ValueError(f"unknown prompt variant {variant!r}; expected one of {VARIANTS}")
    import uuid
    run_id = uuid.uuid4().hex
    memory: dict[str, Any] = {"previous": [], "summary": "", "tail": []}
    hold_depth = 0
    section_system = None

    def apply_section_system(system):
        """Use this system prompt from now on; None returns to the run's own (#4258)."""
        nonlocal section_system
        section_system = system

    def build_request(frozen_batch, params, roster=None, neighbor_contexts=None,
                      surround=None, roster_traits=None):
        """Preview the exact next request, including this run's rolling memory."""
        return build_variant_request(
            variant, frozen_batch, params, roster, alias_groups, neighbor_contexts,
            surround, memory, texts if section_system is None else {**(texts or {}), "system": section_system},
            roster_traits)

    def remember_speakers(frozen_batch, ordered):
        """Keep the whole accepted passage, including speakers settled before the call."""
        spoken = [(i, item["speaker"], row["text"])
                  for i, (row, item) in enumerate(zip(frozen_batch, ordered, strict=True))
                  if row["type"] == "SPOKEN" and item.get("speaker")]
        memory["previous"] = [(i, speaker) for i, speaker, _ in spoken[-8:]]
        if variant == "continuity" or variant.startswith("michel2"):
            memory["tail"] = [(speaker, text) for _, speaker, text in spoken[-TAIL_LINES:]]

    @contextmanager
    def hold_memory():
        """Undo a ballot's memory changes on exit and leave the summary to commit_memory."""
        nonlocal hold_depth
        snapshot = {
            "previous": list(memory["previous"]),
            "summary": memory["summary"],
            "tail": list(memory["tail"]),
        }
        hold_depth += 1
        try:
            yield
        finally:
            hold_depth -= 1
            memory["previous"] = snapshot["previous"]
            memory["summary"] = snapshot["summary"]
            memory["tail"] = snapshot["tail"]

    def restore_memory(frozen_batch, ordered, summary):
        remember_speakers(frozen_batch, ordered)
        if variant == "continuity" and _is_valid_summary(summary):
            memory["summary"] = summary

    def advances_memory(frozen_batch):
        return not is_spoken_only_variant(variant) or any(row["type"] == "SPOKEN" for row in frozen_batch)

    def commit_memory(frozen_batch, ordered, *, client=None, model_name=None,
                      params=None, neighbor_contexts=None):
        """Advance rolling memory once from an accepted window result."""
        if not advances_memory(frozen_batch):
            return
        if hold_depth:
            # Only siblings of this ballot or split may see provisional answers.
            remember_speakers(frozen_batch, ordered)
            return
        summary = memory["summary"]
        if variant == "continuity" and client is not None and params is not None:
            from dataclasses import is_dataclass, replace
            summary_params = params
            if (is_dataclass(summary_params)
                    and not isinstance(summary_params, type)
                    and getattr(summary_params, "request_params_resolver", None) is not None):
                summary_params = replace(summary_params, request_params_resolver=None)
            summary_params = ensure_run_request_params(client, summary_params)
            summary = rolling_summary(client, model_name, summary_params, summary,
                                      passage_text(frozen_batch, neighbor_contexts))
        getattr(provider, "remember_speakers", remember_speakers)(frozen_batch, ordered)
        memory["summary"] = summary

    def record_rejected_window(frozen_batch, *, client=None, model_name=None,
                               params=None, neighbor_contexts=None):
        if not hold_depth and variant == "continuity" and client is not None and params is not None:
            rolling_summary(client, model_name, params, memory["summary"],
                            passage_text(frozen_batch, neighbor_contexts))

    def provider(client, model_name, sys_prompt, user_prompt, params, log_name, label,
                 max_retries, validate_entries, attempt_observer, frozen_batch,
                 roster=None, neighbor_contexts=None, surround=None, roster_traits=None,
                 retry_decider=None, transform_entries=None, defer_memory=False, **_ignored):
        from dataclasses import replace
        from three_pass_generate import get_exact_index_schema
        sys_prompt, body = build_request(
            frozen_batch, params, roster, neighbor_contexts, surround, roster_traits)
        validator = validate_entries
        request_indexes = list(range(len(frozen_batch)))
        if variant == "judge":
            params = replace(params, response_schema=JUDGE_RESPONSE_SCHEMA)

            def validator(entries):
                report: dict[str, Any] = validate_entries(entries) if validate_entries else {"passed": True, "findings": []}
                if not report["passed"]:
                    return report
                reasons = validate_judge_reasons(frozen_batch, entries)
                return {**report, "passed": reasons["passed"],
                        "findings": list(report.get("findings", [])) + reasons["findings"]}

        if is_spoken_only_variant(variant):
            spoken_indexes = [i for i, row in enumerate(frozen_batch) if row["type"] == "SPOKEN"]
            request_indexes = spoken_indexes
            base_validator = validator

            def validator(entries):
                expanded, error = get_expanded_spoken_answer(frozen_batch, entries)
                return error or base_validator(expanded)

            if not any(row["type"] == "SPOKEN" for row in frozen_batch):
                expanded, _ = get_expanded_spoken_answer(frozen_batch, [])
                return expanded if base_validator(expanded)["passed"] else []

        if params.response_schema is not None:
            params = replace(params, response_schema=get_exact_index_schema(
                params.response_schema, request_indexes, frozen_entries=frozen_batch))
        named = call_llm_for_entries(
            client, model_name, sys_prompt, body, params, log_name=log_name, label=label,
            max_retries=max_retries, validate_entries=validator,
            attempt_observer=attempt_observer, retry_decider=retry_decider,
            **({"transform_entries": transform_entries} if transform_entries else {}))
        if is_spoken_only_variant(variant) and named:
            named, _ = get_expanded_spoken_answer(frozen_batch, named)
        from pass_quality import index_head_check
        aligned, _reason, ordered = index_head_check(frozen_batch, named)
        if named and aligned:
            if not defer_memory:
                commit_memory(frozen_batch, ordered, client=client, model_name=model_name,
                              params=params, neighbor_contexts=neighbor_contexts)
        elif not defer_memory and not hold_depth and variant == "continuity" and not transform_entries:
            # Preserve the original source-summary call on rejection, but never
            # carry a rejected passage into the next request.
            rolling_summary(client, model_name, params, memory["summary"],
                            passage_text(frozen_batch, neighbor_contexts))
        if variant == "judge":
            record_judge_reasons(frozen_batch, named, run_id)
        return named

    entries_provider: Any = provider
    entries_provider.supports_attribution_transform = True
    entries_provider.fills_immutable_narration = is_spoken_only_variant(variant)
    if variant not in ("judge", "continuity"):
        entries_provider.remember_speakers = remember_speakers
    if variant in ("incremental", "michel", "continuity") or variant.startswith("michel2"):
        entries_provider.request_without_memory = partial(provider, defer_memory=True)
        entries_provider.restore_memory = restore_memory
        entries_provider.get_summary = lambda: memory["summary"]
        entries_provider.advances_memory = advances_memory
    if variant == "continuity":
        entries_provider.record_rejected_window = record_rejected_window
    entries_provider.hold_memory = hold_memory
    entries_provider.commit_memory = commit_memory
    entries_provider.variant = variant
    entries_provider.build_request = build_request
    entries_provider.apply_section_system = apply_section_system
    return entries_provider


def build_turn_slip_request(passage, turns, roster, alias_groups=None, narrator=None):
    """-> (system, user) for one lilia_turn_slip slice. It does not show or mention the present speakers of
    the marked lines, so the model cannot simply agree with them."""
    from narrator_prompt import add_narrator_prior
    return add_narrator_prior(TURN_SLIP_SYSTEM, narrator), (
        f"ROSTER: {roster_line(roster, alias_groups)}\n\nPASSAGE:\n{passage}\n\n"
        f"TURN MAP (one step per paragraph with speech, in order): {turns}\n\n{TURN_SLIP_INSTRUCTION}")


def make_turn_slip_provider(request, line_count):
    """-> an entries_provider that sends one build_turn_slip_request through the normal Step 2 call.

    The marks in the request number all its lines, so a part of them (a failover that halves the batch)
    gets no answer instead of the answers of other lines."""
    def provider(client, model_name, _system, _user, params, log_name, label, max_retries,
                 validate_entries, attempt_observer, frozen_batch, retry_decider=None, **_ignored):
        from dataclasses import replace
        from three_pass_generate import get_exact_index_schema
        if len(frozen_batch) != line_count:
            return []
        if params.response_schema is not None:
            params = replace(params, response_schema=get_exact_index_schema(
                params.response_schema, range(line_count), frozen_entries=frozen_batch))
        return call_llm_for_entries(
            client, model_name, *request, params, log_name=log_name, label=label,
            max_retries=max_retries, validate_entries=validate_entries,
            attempt_observer=attempt_observer, retry_decider=retry_decider)

    return provider
