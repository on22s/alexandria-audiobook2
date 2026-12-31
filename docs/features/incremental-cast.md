# Cast list in parts: incremental cast discovery (#1931)

The app builds the cast list in parts by default (#3781). To send the whole book in
one request instead, open Setup and turn on **Expert settings**. In **Script
strategy**, clear **Incremental cast and Step 2 aliases**, then select **Save
Configuration**.

The default applies only to settings that never held this option. If your saved
settings have it off, it stays off until you turn it on. The change also leaves saved
cast lists as they are. If such settings started a script run before the default
changed, that run resumes with the option off, unless you changed something else
about it. This covers the Script tab, batches, and the command line.

If you save this option for the first time while a batch is starting or before a book
in the batch starts, the batch stops and keeps the saved progress of its books. The
settings check runs when the batch starts and again before each book. Before you start
the batch again, set the option to match the setting the book started with: off if it
started off, on if it started on. The book then resumes. With the other setting, the
batch starts the book over and replaces its saved progress. If you had never saved the
option, a book that started before the default changed started with it off, unless you
turned it on for that run. A later book started with it on, unless you turned it off
for that run.

The batch also stops and keeps the saved progress if you save another setting that
its books use, such as the model or the temperature, while the batch is starting or
before a book starts. To resume the books, restore the settings they started with
before you start the batch again. A Setup save cannot remove a field that it already
added to `config.json`; if a book started without a saved field whose worker default
differs from Setup, set the matching value explicitly or edit `config.json`. A new
model or temperature can start a book over.

A batch can also stop a book because its saved checkpoint does not match the
current settings. To resume that book, put back the setting that you changed. To start
the book over, turn this option off.

Set **Cast source characters per request** (default 30,000) and **Cast reply budget
(tokens)** (default 8,000).
The reply budget also applies to the existing whole-book mode. Profile input,
output and total-context limits still apply; these controls do not enlarge them.

Build cast list processes every character of the same prepared source generation
uses, in consecutive windows. Each request includes the complete validated roster
with every retained alias from all earlier windows. Only source text counts toward
the character target; instructions and the growing roster also consume context.
The whole-book 1,200,000-character limit remains in whole-book mode. Building in
parts can process larger books without dropping a tail or truncating the roster.
Windows pack complete paragraphs and end at blank-line paragraph breaks, including
blank lines containing Unicode whitespace. Unicode line separators (U+2028) follow
the same rule; a single Unicode paragraph separator (U+2029) is also a paragraph
boundary. Publisher-colophon removal uses the same paragraph boundaries and retains the story
as an exact source substring, including its separators. Single wrapped line breaks stay inside their paragraph. Separators count toward
the strict character cap, and all whitespace is preserved.

If a paragraph plus its separator is longer than the cap, the builder closes any
current window and splits that paragraph into contiguous chunks within the cap
instead of refusing the build. For each chunk, when the cap is above 1, the builder avoids splitting a CRLF
pair. It chooses the cut point in this order: after the last line break
(`\r\n`, `\r`, `\n`, U+2028, or U+2029), after the last sentence-ending
punctuation (`.`, `!`, or `?`, with any trailing `"`, `'`, U+201D, U+2019,
`)`, or `]`) followed by whitespace, after the last run of whitespace, or as
a hard cut at the cap (one character earlier when the cap is above 1 and would
split `\r\n`). Oversized whitespace-only blocks split the same way, and each
whitespace-only chunk is skipped with no model request. You can raise **Cast
source characters per request** to avoid splitting a long paragraph, or add
blank-line breaks to paragraph-per-line text, though raising the cap cannot
override model context limits. Editing the source changes its byte identity:
existing casts remain bound to the old source, and a build pinned to the old hash
refuses. Select the edited source again before building a new cast. The builder
never silently exceeds the character cap. Smaller windows can still lose identity
context, so review the resulting cast. Accuracy improvements have not been
established.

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
that same canonical identity. A new name returned in its own row stays separate;
there is no fuzzy identity merge. However, a new name joins a known character's row
if the model reply lists it as an alias on that row, subject to the description and
family-name checks below. If two characters claim one alias, the builder drops that
alias and the build continues. The task log has a line for each row that loses the
alias, and the provenance lists it under `dropped_aliases`.
Protected narration, UNKNOWN and group aliases are refused and reported. The builder
discards a malformed reply, or a reply cut off at its token limit, and asks again. A
window has three attempts. If the last reply is malformed, the build reads the other
windows, saves a separate partial file and ends with an error. If the last reply is cut
off, the build stops at that window. It then saves a partial file only if it already
refused an earlier window. Other unfinished or unknown completion
reasons are refused in a build in parts even if the JSON parses. No repair of truncated JSON is attempted.

Some servers never report the completion reason `stop`. The task log then says that the provider did not
report it. Try again first. If it happens each time, you can send the whole book in one request, because
that build does not need `stop`. The book must fit in one request to your model.

- Wait until no batch is running before you clear the option. It is one option for all books. While it
  is off, do not resume a book that started with it on. That book would start over and lose its saved
  progress.
- After the build, check the cast for missing characters. Without `stop`, a whole-book build can save a
  reply that was cut off, and it gives no warning.
- Turn the option on again before you resume other books.

A description such as "the guard" or a title such as "the Doctor" does not join the rows
of two characters, because two characters can share it. That is also true if neither of
them has a name, such as the cook and the landlady. If only one character fits the
description, the description goes into the row of that character. If two characters fit,
the builder asks the model one short question: are the two one person? The question
contains short passages from the book. The builder also asks if two descriptions have the
same name, such as "the old man [Hart]" and "the old woman [Hart]".

A name does join rows. There are two exceptions. The first is a name that is part of two
different full names. Anne Keller and Anne of the Hill can be one Anne, but Clara Hart and
Toby Hart are two people. The second is a family name that gets a full name only later, such
as "Hart [Mabel]" and then "Hart [Clara Hart]". The replies look the same for one person and
for two people, so the builder asks the model. It also asks who "the cook [Hart]" is, if Hart
is part of the full name of a character.

If the answer is one person, the two rows become one row. If the answer is two people,
each character keeps a row, and no later part puts them into one row. The rows also stay
separate if the model gives no clear answer or if the request fails, and the build
continues. A description that fits two characters gets its own row.

The builder does not ask about a description that never came first in a row of a reply. It
also does not ask about a label for one person of many, such as "a man in the crowd". Such
a label doesn't join two names, even if the two characters have the same family name. So
"a woman in the crowd [Clara Hart, Hart]" and "Hart [Toby Hart]" stay two rows. But if the
replies have no full name for either of them, such as "a woman in the crowd [Mabel, Hart]" and
"Hart [Toby]", the builder can't see that Hart is a family name. Then the two share one row.

One build asks at most 20 questions. After that, the rows stay separate, and the task
log says that no questions are left. A question uses the same reply budget and the same
three attempts as a window. The task log shows each question and its answer. The window
record in the provenance lists them under `questions`.

So one character can have two rows. To join them, open **Review character identities and
source quotes** in the **Script** tab and use the current cast as a draft. Select the two
rows, choose **Merge selected** and approve the draft. Or give both rows the same voice.

Two descriptions can claim one name, such as "the guard [Toby]" and "the tall man [Toby]".
Then Toby gets his own row, so that he does not disappear from the cast. The
whole-book mode does the same, but there the name gets no row if a character who claims it
already has another name in the cast. A group is more than one person. So if a row for a group has
two names or more, and no other row has them, each of these names gets its own row.

Both modes refuse a label that the text does not have. They also refuse a single word that the
text has only with a small letter. For example, "the porter" in the text does not prove a
character with the name "Porter". The label "the porter" is accepted. At the end, the task
log names the characters that were left out and gives the reason. It shows 20 names for each
reason and counts the others.

The other names in the row of a refused label stay in the cast. A short name stays with the
fuller name that has it: "Porter [Hart, Clara Hart]" becomes "Clara Hart [Hart]". Other names
get a row each, because a refused label does not prove that they are one person. So
"Sisters [Masha, Olga]" becomes two rows, and "Porter [Hart, Toby]" too. A name that another row
has stays with that row. A description in the row of a refused label, such as "the guard", is
left out if the row also has a name. If another part has a row for "Clara", then "Porter
[Clara, Clara Hart]" adds the full name to it. The full name gets its own row if another
character claims one of the two, if an answer says that they are two people, or if the row for
"Clara" has another name that doesn't fit. If there are two names or more, the build adds them after the
last part. So they can't change who is who in the other parts.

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
window. If limits are undeclared, the provider can still reject a
request; the character target alone cannot guarantee model-context fit.

The switch also appends explicit canonical-name/alias associations to every Step 2
request, including the default prompt, alternate variants and custom presets.
The prompt preview uses the current checkbox and synthetic sample aliases.
Request sizing uses the same evidence. Generation logs a diagnostic if the switch is on
but no cast aliases are loaded; building a cast remains optional. Step 2 validation/canonicalization remains
unchanged. The switch and alias evidence participate in checkpoint identity; legacy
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

Use --no-incremental or --no-cast-aliases to turn it off for one run.

POST /api/cast_list/build accepts strip_front_matter plus optional incremental,
source_chars and max_tokens overrides. Omitted controls use the saved configuration.
POST /api/generate_script/batch/start accepts the same controls in cast_list_settings;
the batch snapshots them for all books, including its Step 2 alias switch. That
snapshot does not isolate a running batch from later Setup saves: changing a cast
control or saving cast_list_incremental for the first time while the batch runs still
fails the per-book settings check and stops the batch.
The persistent generation keys are cast_list_incremental, cast_list_source_chars,
and cast_list_max_tokens. A POST /api/config that leaves out the generation or
prompts section keeps its saved values. An explicit null resets the section.
No provider credential or source text is stored in this feature's provenance.
