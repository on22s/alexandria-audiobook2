# EPUB extraction report

In Script, select **Include an EPUB extraction report with this import** before
choosing an EPUB. Expand **EPUB import snapshot** after the upload succeeds.
The report is optional and local. It starts no model and changes no extraction
choices. The ordinary upload, admission, cancellation and publication protections
still apply. Uploading an EPUB remains an import action.

The snapshot binds the captured archive SHA-256 to the exact UTF-8 import-text
SHA-256. It records the package, spine indices and resource hashes, navigation
source/fallback, resolved targets, unresolved anchors, anchors inside omitted
hidden subtrees (`target_in_hidden_subtree`), duplicate navigation,
duplicate-anchor first-occurrence behavior, title insertion/suppression decisions,
omitted HTML `hidden` content in well-formed XHTML (`hidden_content` rows
recording omitted element counts and first element location, never the hidden
text), text inside the `<head>` of well-formed XHTML that is not spoken
(`omitted_content` rows with reason `xhtml_head_not_spoken`, whether the
chapter is a body inside the head, and the first line; never the text),
recovered case/NFC-mismatched resources (`resource_recovery` rows naming
the declared href, the member read and the contexts that fit the report budget),
duplicate ZIP member names (`duplicate_archive_member`), and skipped
missing/non-HTML/empty resources.

Hidden handling applies only where the browser itself parses the document as
XML: an `application/xhtml+xml` spine item that is well-formed XML. One shared
predicate answers that question for script extraction, read-aloud and
`load_epub`. In such a document, an element is hidden only when both Chrome and
Firefox render it hidden: the element is in the XHTML namespace
(`http://www.w3.org/1999/xhtml`) **and** carries an attribute whose name is
exactly lowercase `hidden` in no namespace. XML attribute names are
case-sensitive, so `HIDDEN` and `Hidden` are ordinary attributes; a namespaced
attribute such as `h:hidden` is not the null-namespace HTML attribute, even
when `h` is bound to the XHTML URI; and an element in no namespace (`xmlns=""`,
or a document with no `xmlns` at all) is not an HTML element. Attribute values
do not matter: `hidden=""`, `hidden="false"` and `hidden="until-found"` all hide
(`until-found` hides content from linear reading until interactive
find-in-page reveal). Hidden elements and all their descendants are omitted
from narration. An internal DTD subset that defaults `hidden` onto elements
(for example `<!ATTLIST p hidden CDATA "x">`) hides them too: Expat and both
browsers apply that default, and extraction engages the same XML walk for such
a document. Read-aloud's segment root is the first `<body>` that has no
hidden ancestor (a hidden `<body>` is not itself visible either); if bodies
exist but all sit inside hidden subtrees, no segments are emitted.
Because `hidden` is an HTML-only global attribute, it is not
applied to SVG or MathML elements with an explicit `xmlns` (a bare
`<svg>`/`<math>` inherits the XHTML namespace in XML and does take it); CSS
`display:none` and `aria-hidden` are not inferred or dropped.
XML has no HTML integration points either: an unprefixed child of an
explicitly namespaced SVG `foreignObject` or MathML `annotation-xml` stays in
the SVG/MathML namespace, so its `hidden` is not applied.

Malformed XHTML gets no hidden handling. Its output or refusal is byte-identical
to the code before this feature: hidden content is narrated whenever that code
narrated the document. That includes documents with bare
boolean attributes (`<p hidden>` without a value), unclosed tags, and HTML-only
entities such as `&nbsp;`, none of which are well-formed XML, so a quoted
`hidden` attribute cannot newly engage the strict parse. A malformed XHTML
document that already had a `script`/`style`/`title` opening is rejected by the
same strict parse as before, with the same error. This is a
documented leak, chosen because dropping visible text is worse than narrating
hidden text; it is never a visible drop.

Every other media type (`text/html` and any other non-XHTML type) follows HTML's
own rule since #3304. Script extraction, read-aloud and `load_epub` share it:

- A `hidden` attribute hides an HTML element and everything inside it. Its letter
  case and its value don't matter, so `HIDDEN` and `hidden="until-found"` hide too. On
  a `<head>` it hides nothing, because HTML5 moves everything a page shows out of it.
- SVG and MathML elements have no `hidden` attribute, so theirs hides nothing. HTML
  content inside `foreignObject`, `desc`, `mtext` and similar elements obeys it.
- `hidden` on an element whose end tag is missing hides nothing. A browser hides
  everything up to the end of the element around it, so one forgotten `</div>` would
  silence the rest of the chapter. An extra sentence is better than a lost one, so this
  differs from a browser on purpose. The tags don't show which of several open `div`
  elements lacks its end tag. `hidden` then hides nothing on any `div` that can be the
  one. HTML lets an author leave out some end tags, such as `</p>` and `</li>`. Such an
  element still hides up to the place where HTML5 ends it, unless the element around it
  lacks a required end tag.
- HTML5 doesn't always nest elements the way the tags do. A hidden table cell ends at
  a `caption`, a hidden paragraph ends at a block element, and a table moves other
  content out of itself. A tag inside a graphic, a formula, or an `<object>` doesn't end
  a paragraph outside it. Script extraction and `load_epub` stop hiding at such a tag and
  read the rest of the hidden element. That can read a hidden word, but it keeps the
  words that a browser shows. HTML5 also drops a table cell outside a table and a form
  inside a form, and closes an obsolete tag such as `<keygen>` at once, so `hidden` on
  these tags hides nothing. Several such mistakes in one hidden element can still lose a
  word. Read-aloud follows the XML nesting instead. It refuses the export when its text
  and the script differ.

A chapter with an HTML media type first goes to `selectolax` (#3756), which nests the
elements the way a browser does. `epub_html5.py` writes its result as XHTML, and script
extraction, `load_epub`, and read-aloud all read that XHTML. The app compares the result
with the rules above. If a letter, a digit, or a pause that they keep is missing or comes
in another order, the app reads the chapter by the rules above instead. A browser moves
the text of a badly nested table, for example. It does the same if `selectolax` isn't installed or
fails. The import result and the log then name the reason.

`selectolax` runs in a separate process (`epub_html5_helper.py`), because a damaged page can make
it crash, run for minutes, or fill the memory. The app starts that process at the first HTML
chapter of a book and ends it after the last one. The rules above read a chapter if the process
stops, needs more than 10 seconds or 400 MB for it, or cannot start, and if the chapter has more
than 8 MB. After three such failures, or 60 seconds in total, they read the rest of the book.

The report counts the hidden elements of these media types in the same `hidden_content`
row. When all text of a book is hidden, `load_epub` refuses it with the same message as
for XHTML.

`omitted_elements` counts outermost hidden elements that can omit text; a
hidden void element (`<br hidden>`, `<img hidden>`) is not counted because it
omits no text. `content_policy` names `html_hidden_not_spoken` only when hidden
omission actually applied to an included resource, so a hidden-free import keeps
the previous policy string unchanged.
For a document the shared predicate accepts, `load_epub` decides hidden
regions from the same raw-XML Expat walk the extraction pass uses, never from
`ebooklib`'s HTML reserialization (which lowercases attribute names and applies
HTML implied-end rules). Extraction and `load_epub` therefore agree on which
text is omitted; a hidden subtree is cut from the XML before the HTML parser
runs, so text cannot be moved out of it. A hidden element is only a subtree:
the walk cuts exactly its start tag through its matching end tag, wherever it
sits, including a hidden `<body>`, whether it is the real document body or a
`<body>` nested in `<template>`, `noscript` or `textarea`. `load_epub` then
parses what remains visible around it, so a hidden `<body>` beside visible
content keeps that visible content (the hidden body is not by itself "the
document is hidden"). The walk Expat-parses each
`application/xhtml+xml` spine item, which `load_epub` did not do before this
feature; it uses the extraction pass's own configuration (no entity
expansion, no external fetch) and is bounded by Expat's amplification limit.
An `application/xhtml+xml` member whose encoding declaration is unusable but
whose bytes are valid UTF-8 is recovered by the shared decoder as strict UTF-8.
#2514 makes `load_epub` run the hidden cut on that recovered text, exactly as
extraction does, so alignment no longer narrates hidden markup extraction
removed. Malformed recovered markup still declines hidden handling: extraction
raises its named refusal and `load_epub` narrates the member as before. A
literal U+FFFD in the recovered text is source text and is preserved.
`load_epub`'s existing `BeautifulSoup` text path still returns `''` for a
hidden-free UTF-16 chapter (unchanged from before this feature); a
hidden-bearing accepted document is substituted as UTF-8 and does load, so
encoding support is not claimed end-to-end. A spine document is entirely
hidden only when hidden omission actually removed narrated non-whitespace text
**and no visible text remains after the cut**. "Visible" is the shared walker's
answer on the substituted XML, not `ebooklib`'s body-only text. Flow content
outside `<body>` counts as visible, and `load_epub` keeps visible content after
`</body>` too. A head `<title>` does not count as visible, and a body `<title>`
does.
The shape does not matter: a hidden root, a hidden body with nothing visible
beside it, or all text inside hidden elements. In that case script extraction
returns no chapter text (with no navigation target it returns `''`; a
navigation entry that targets the hidden document still contributes its
visible table-of-contents label, exactly as it already did for an
otherwise-empty chapter), read-aloud returns no segments,
and `alexandria_alignment.load_epub` raises a `ValueError` naming hidden
elements when **every** considered spine document is entirely hidden. One
entirely hidden chapter in an otherwise visible book contributes no text and
does not refuse the book.
A document whose only hidden elements are void elements (for example
`<br hidden=""/><img hidden=""/>`) removed no text, so it behaves as before the
feature. An EPUB with one entirely hidden chapter and one empty visible chapter
is not in that class: `load_epub` returns the empty visible text, as it did
before this feature, instead of raising the hidden-specific error. A book with
no considered spine documents keeps the existing `no readable spine documents`
refusal.
A spine `itemref` with `linear="no"` is outside the EPUB primary reading
order, and extraction, `load_epub` and read-aloud make that one shared decision.
The whole document is skipped, including any prose it carries, so the script
never holds text the read-aloud EPUB has no document for. The spine row names
the reason `non_linear_spine_item`, and a navigation target that points at the
skipped document carries the same reason. The attribute is read exactly as
EPUB defines it: it defaults to `yes`, only the exact value `no` is non-linear,
and an explicit `yes` or any other (invalid) value keeps the historic "narrate"
outcome in every path. A non-linear entry is resolved before it is skipped, so a
missing or ambiguous archive member still refuses with the same diagnostic as a
linear entry. Read-aloud preserves the document's bytes in the built EPUB but
emits no SMIL overlay for it. A script saved before this rule was shared can
still contain that document's text; read-aloud then fails closed instead of
placing the audio against the wrong document, and the book must be re-imported
for the saved text to match.
Navigation targets pointing only to
anchors inside a hidden subtree do not resolve into visible text and do not
insert navigation labels; they are reported with reason
`target_in_hidden_subtree`. A navigation document listed in the
spine is a table of contents, not story text: it is skipped and its spine row
names the reason `navigation_document`, so it is never narrated. The whole
document is skipped, including any prose a book places in the same file (for
example a title page or foreword): extraction does not try to separate it,
which matches read-aloud. Whether that skipped file held non-TOC text is not
reported, because deciding it would need a second parse of the navigation
member beyond the parse the extractor already made. A book whose only text
document is its navigation document is refused at import with HTTP 400 (both
direct upload and Calibre import go through `upload_file`), so no extraction
report is delivered for it. A navigation document that is declared in the spine
but absent from the archive is advisory: the table of contents is dropped, the
spine row names `missing_archive_resource`, and the chapters still import. That
matches `main`, which imported these books, and read-aloud, which never narrates
a navigation document. Navigation outside the spine is reported. Content before
a resolved anchor is retained. Resource character
positions refer to plain text before title insertion and normalization; they are
not offsets into later edited text or audio.

Every navigation document is advisory, a missing or ambiguous in-spine (X)HTML
nav included. An ambiguous or absent navigation document, NCX, or navigation
target never aborts an import whose reading order is intact: the ambiguity is
recorded as a `navigation_source` row (`missing_or_malformed_navigation`) or a
`navigation_link` row (`ambiguous_navigation_target`, with `candidates` and the
target's `spine_index` when known), that table-of-contents entry stays
unresolved as before, and extraction continues as it did before #2324/#2325. A
navigation document listed in the spine is skipped whole when present; when
absent or ambiguous it contributes no text and no table of contents, its spine
row names `missing_archive_resource`, and the other chapters import. That is
the same outcome `main` had for these books, and read-aloud never narrates a
navigation document either.
Only text spine resources stop the import: a spine entry whose manifest media
type is not an HTML type is never read, so extraction imports the book and
records the entry as `non_html_resource` even when its archive member is missing
or ambiguous, as it did before #2324/#2325. An item that declares
`properties="nav"` with a non-HTML media type is not a navigation document: it
follows the non-text exception above and imports.
Read-aloud keeps refusing an ambiguous **navigation target** (it already failed
those builds on main) and names it `navigation target`, not a spine index. An
ambiguous EPUB 3 nav document or EPUB 2 NCX is advisory there too: the table of
contents is empty and no chapter is refused. A build still needs some usable
navigation for valid EPUB 3 output, so it refuses when neither the nav, the NCX
nor generated navigation can supply one; `main` failed those builds as well.

Read-aloud does **not** share extraction's non-text exception. `get_spine_documents`
refuses a missing or ambiguous non-navigation spine resource of any media type
with `Missing EPUB spine resource at spine index N: '<declared>' is not in the
archive` (or the shared ambiguous message). `main` also refused those builds,
later and with a generic message (`Built EPUB manifest references a missing
file`, or `Spine document is missing` for a text item), so the outcome is
unchanged while the message and the point of refusal differ. A unique
case-variant member is recovered and now builds where `main` refused. Extraction
keeps importing the same missing non-text entry as `non_html_resource`, as
described above; each reader's limit is stated here once.

### Resource recovery rows

`resource_recovery` records one row per `(href, member)` pair. `contexts` lists
the contexts admitted for that pair within the report budget, drawn from
`spine`, `navigation_document`, `ncx`, and `navigation_target`.
`reason` is `normalized_full_path` (NFC then casefold; the label covers both an
NFC-only and a case-only match); `href` is the declared path and
`member` the archive path actually read. A recovered `spine` row also carries
`declared_href` and `path_resolution`. The merge compares the full, untruncated
`(href, member)` pair: a field shortened to the 512-character display limit
still belongs to the same row and does not create a second one. Resolution is
exact path first, then `unicodedata.normalize("NFC", name).casefold()` on the
full path, so an NFD member matches the NFC href a package document usually
carries. `casefold` is broader than letter case: it also folds `ß` to `ss` and
ligatures such as `ﬁ` to `fi`. Two or more candidates still refuse. A recovery
candidate that is another manifest item's exact declared file is never used:
the declared file is treated as missing, so a text spine item refuses (#2324)
and a navigation lookup falls back to its advisory result. The OCF's reserved
members are never recovery candidates, unconditionally: `mimetype`, every
member under `META-INF/`, and the package document (the OPF path named by
`META-INF/container.xml`, and every member whose name ends `.opf`). They
are not manifest items, so the cross-item rule above does not cover them; a
missing chapter that declared `CONTENT.OPF`, `../MIMETYPE` or
`../meta-inf/CONTAINER.XML` therefore stays missing instead of narrating the
package metadata, the OCF media type or `container.xml`. An exact reference to
one of those members still resolves and reads exactly as before. A single
fold-only candidate that no other item declares is used and recorded as a
recovery. When
two or more distinct missing manifest items fold onto the same undeclared
member, that member is shared and resolving any of them refuses as ambiguous.
A dotted capital I (`'İ'.casefold()` is `i` plus U+0307) does not match a plain
`i`, so such a spine member stays unresolved and is refused.

Identical duplicate ZIP member names are not an ambiguity: extraction keeps
zipfile's own choice (the last copy, as before this change) and records a
`duplicate_archive_member` row with `member` and `count`. Two or more *different*
archive names matching one href are still ambiguous and refuse when the resource
is a text spine resource (a non-text spine entry is never read, so it keeps
importing, as above).

AA2 keeps its existing spine order, tolerant HTML parser, paragraph handling,
navigation-title insertion, invisible-character/space normalization, and blank-line
normalization. HTML document titles are not spoken or used as generated chapter
names. Without usable navigation, body text remains without a fabricated title.
The near-target title check is an existing heuristic, not authoritative chapter
identification. Malformed navigation can fall back to NCX or body text; malformed
packages still fail import unless the shared package parser's existing narrow
repair applies. Tolerantly extracted XHTML is not claimed to be XML-validated.

There are no proposed front/back-matter exclusions and no automatic note removal.
Emphasis/display formatting is not attached in this feature. Any later formatting
work must report unmatched spans and leave speech text unchanged; no unmatched
span is silently repaired by this report.

Report rows have a 128 KiB byte budget and 512-character fields. Half the row
budget is reserved for package/spine identity; navigation and policy detail cannot
consume it. A repeated `resource_recovery` merge that adds contexts or fields is
charged its serialized byte delta against the same detail budget as a new row.
When that update no longer fits, the row stays exactly as admitted (its earlier
contexts and `truncated_fields` included). `omitted_detail_updates` counts each
refused attempt, including repeated attempts to apply the same update. Large
books can still exceed either budget: `detail_complete`
becomes false, `omitted_rows_by_kind` counts missing rows per category, and
`truncated_fields` names shortened fields. Such a report is not complete resource
or target coverage. Truncation never changes the
imported text. Hashes remain full length. The report is an upload snapshot held
in the current page, not a saved historical receipt or proof about the current
editor. Source/book selection, failed upload and page reload clear it. Re-upload
to inspect changed source bytes; compare the text digest before reusing a report.
Existing uploads without a captured report are not reconstructed from filenames.

The API query `include_extraction_report=true` returns this snapshot for EPUB;
for TXT/Markdown it returns `extraction_report: null` (not applicable). Resource
text hashes cover text after navigation-label insertion, stripping and existing
normalization; archive-member hashes cover original bytes. Package details name
the selected rootfile and any existing narrow metadata repair. Empty body text
with an inserted navigation label is distinguished from extracted body text.

Synthetic tests compare report-on/off text bytes and source coverage, cover EPUB2
and EPUB3 navigation, duplicate/missing anchors, missing/malformed resources,
repeated HTML titles, spine/document order, changed identities, bounded detail,
and stale UI responses. They provide no real-book fidelity, browser layout,
accessibility, model or listening qualification. Archive paths and labels can
contain private information; sharing requires a separate user choice.

A spine `<itemref/>` with no `idref` is still dropped silently, exactly as
before #2324/#2325: the package is invalid and this change does not widen its
scope to it.
