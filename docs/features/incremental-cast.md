# Experimental incremental cast discovery (#1931)

In Setup, enable **Experimental incremental cast and Step 2 aliases**, then Save
Configuration. It is off by default. Set **Cast source characters per request**
(default 30,000) and **Cast reply budget (tokens)** (default 8,000).
The reply budget also applies to the existing whole-book mode. Profile input,
output and total-context limits still apply; these controls do not enlarge them.

Build cast list processes every character of the same prepared source generation
uses, in consecutive windows. Each request includes the complete validated roster
with every retained alias from all earlier windows. Only source text counts toward
the character target; instructions and the growing roster also consume context.
The whole-book 1,200,000-character limit remains in the default mode. Experimental
mode can process larger books without dropping a tail or truncating the roster.
Windows pack complete paragraphs and end at blank-line paragraph breaks, including
blank lines containing Unicode whitespace. Unicode line separators (U+2028) follow
the same rule; a single Unicode paragraph separator (U+2029) is also a paragraph
boundary. Publisher-colophon removal uses the same paragraph boundaries and retains the story
as an exact source substring, including its separators. Single wrapped line breaks stay inside their paragraph. Separators count toward
the strict character cap, and all whitespace is preserved. If any paragraph plus
its separator exceeds the cap, discovery refuses before sending any model requests,
including for a whitespace-only block. Increase **Cast source characters per request**
to fit it. For paragraph-per-line text that otherwise becomes one oversized unit,
supply a source with blank-line paragraph breaks. Raising the cap cannot override
model context limits. Editing the source changes its byte identity: existing casts remain
bound to the old source, and a build pinned to the old hash refuses. Select the edited
source again before building a new cast. The builder never splits
the paragraph or silently exceeds the cap. Smaller windows can still lose identity
context, so review the resulting cast. Accuracy improvements have not been established.

Upgrading can change prepared-source identity even when the uploaded bytes are unchanged.
For example, removing closing publisher matter now retains the last story paragraph's
separator, and Unicode boundaries can expose publisher matter that older preparation
left in place. Existing selected-source proofs and literal-origin policies can then
refuse reuse or report source integrity as unavailable. Preserve the old outputs and
re-run generation and any source-range selection against the current prepared source
before continuing that workflow. Rebuild the cast for the current preparation; its old
prepared-source hash continues to describe the earlier build. Source hashes and saved
policies are not automatically rewritten to certify old outputs against changed text.

A reply may contribute an empty list. Exact established names or aliases add to
that same canonical identity. New names remain separate; there is no fuzzy identity
merge. If two characters claim one alias, the builder drops that alias and the build
continues. The task log has a line for each row that loses the alias, and the
provenance lists it under `dropped_aliases`.
Protected narration, UNKNOWN and group aliases are refused and reported. The builder
discards a malformed reply, or a reply cut off at its token limit, and asks again. A
window has three attempts. If the last reply is malformed, the build reads the other
windows, saves a separate partial file and ends with an error. If the last reply is cut
off, the build stops at that window. It then saves a partial file only if it already
refused an earlier window. Other unfinished or unknown completion
reasons are refused in experimental mode even if the JSON parses. No repair of truncated JSON is attempted.

Only a name joins the rows of two parts. A description such as "the guard" or a title
such as "the Doctor" does not, because two characters can share it. If only one character
fits the description, the description goes into the row of that character. If two
characters fit, the builder asks the model one short question: are the two one person?
The question contains short passages from the book. The builder also asks if two
descriptions have the same name, such as "the old man [Hart]" and "the old woman [Hart]".

If the answer is one person, the two rows become one row. If the answer is two people,
each character keeps a row, and no later part puts them into one row. The rows also stay
separate if the model gives no clear answer or if the request fails, and the build
continues. A description that fits two characters gets its own row.

The builder asks no question if the answer cannot change the cast. One example is a
description that no reply gave a row of its own. Another is a label for one person of
many, such as "a man in the crowd". Two names with such a label always stay separate.

One build asks at most 20 questions. After that, the rows stay separate, and the task
log says that no questions are left. A question uses the same reply budget and the same
three attempts as a window. The task log shows each question and its answer. The window
record in the provenance lists them under `questions`.

If two descriptions claim one name and no other row has it, the name gets its own row.
The default whole-book mode does the same. So a character does not disappear from the cast.

Progress appears in the existing Script task log, including window offsets,
roster size and estimated input/requested output tokens. Manual transport uses the
same windows, budgets, validation and paste panel. Cancel stops the task. Any
failure, empty final result or changed source preserves the
previous complete cast. There is no window checkpoint or partial-cast resume;
retry starts discovery from the beginning and asks its questions again.

Only a nonempty validated final cast is atomically published under the source-byte
hash. Its provenance records raw/prepared hashes, preprocessing, all window ranges,
window/request hashes, budgets, attempts and available token usage. New incremental
builds record `window_boundary_policy: paragraph-v1`. Progress totals use the actual
packed-window count, which can exceed a simple character-count estimate. Whitespace-only
windows remain in coverage with status `skipped_whitespace`, zero attempts and zero
usage; they do not send a model request or change the roster. Their request hash and
completion reason are null. New builds record `empty_window_policy: skip-whitespace-v1`. Source identity
is checked before preparation and again under the final publication lock. Incremental
completion reasons are recorded per window; there is no single top-level response.
Usage totals cover accepted window responses only, excluding discarded attempts and
questions about names. Each question records its own usage. A
missing usage field stays unknown rather than being counted as zero.
Configured profile limits check the full prompt, including the roster, before each
experimental window. If limits are undeclared, the provider can still reject a
request; the character target alone cannot guarantee model-context fit.

The switch also appends explicit canonical-name/alias associations to every Step 2
request, including the default prompt, alternate variants and custom presets.
The prompt preview uses the current experimental checkbox and synthetic sample aliases.
Request sizing uses the same evidence. Generation logs a diagnostic if the switch is on
but no cast aliases are loaded; building a cast remains optional. Step 2 validation/canonicalization remains
unchanged. The opt-in and alias evidence participate in checkpoint identity; legacy
prompts and checkpoint semantics stay unchanged with the switch off. Existing
alias-oriented variants retain their previous behavior when it is off.

Batch **Build a cast list for each book first** uses these saved settings, builds
only missing casts, and refuses to generate a book after its cast build fails.
Existing casts are reused. As before, book preflight is an estimate: a cast discovered
after preflight is checked against the actual request budget during generation.

CLI (uses the saved settings unless overridden):

~~~text
python -u app/cast_list.py synthetic.txt --out cast.json --incremental --source-chars 30000 --max-tokens 12000
python -u app/three_pass_generate.py synthetic.txt --cast-file cast.json --cast-aliases
~~~

Use --no-incremental or --no-cast-aliases to override the opt-in.

POST /api/cast_list/build accepts strip_front_matter plus optional incremental,
source_chars and max_tokens overrides. Omitted controls use the saved configuration.
POST /api/generate_script/batch/start accepts the same controls in cast_list_settings;
the batch snapshots them for all books, including its Step 2 alias switch.
The persistent generation keys are cast_list_incremental, cast_list_source_chars,
and cast_list_max_tokens. No provider credential or source text is stored in this
feature's provenance.
