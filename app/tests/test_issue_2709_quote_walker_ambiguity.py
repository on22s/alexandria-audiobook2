"""#2709 and #2708: the single-quote walkers must not certify a split they cannot settle.

Three chunks were certified with a wrong split on main:

- `‘Yes’ she said, holding up ‘Exhibit «Q»’ to the jurors’ faces.` read `Yes’`
  as a possessive, because the pair inside the quoted exhibit label counted
  as nested speech and the span could close at the word-final `jurors’`.
- `‘He said “run” an’ went ’ome,’ she said.` closed the speech at the dialect
  elision `an’`, leaving the real closer `,’` with no opener.
- `‘Yes’ she said, holding up 'Exhibit «Q»' to the jurors’ faces. “Run!” Mara
  yelled.` made the exhibit's `«Q»` speech, because the later double-quoted
  speech kept the single-quoted span from being adopted and the walker's
  recorded ambiguity was ignored.

Each walker now records the mark whose two readings both fit, and the analysis
marks the chunk uncertain: Auto and lexical ask the model, "quotes" keeps the
split `quote_forced`, and Skip refuses it (#2700). The splits the marks do
settle are certified as before. All text is synthetic.

The review of the first fix found three more gaps, pinned here too:

- An elision before the nested quote (`‘He was shoutin’ “Fire!” all night,’`)
  was recorded but never read, because the span it closed held no pair. The
  span the elision's other reading gives now counts.
- After an elision, an orphan closer that follows a letter (`’ome’ she said`)
  was not seen, so the no-comma form was still certified.
- The per-scan cache replayed only the first recorded mark, though the
  analysis reads where the marks lie.

The review of the second fix found two more:

- The elision test matched every lower-case word in `-in`, so `cabin’`,
  `train’` and `again’` read as elisions. A correct double-quoted chunk with a
  single-quoted term and a later `goin’` abstained, and Skip refused it. The
  elisions are now a closed list, and the elision reading may not close inside
  a double-quoted pair it opened.
- With two elisions before the nested quote (`goin’ an’ “home”,’`), the second
  elision was taken as the orphan closer and the real `,’` was never reached.
  An elision found by the search is now a candidate, and the search goes on.

The review of the third fix found three more:

- A single-quoted term inside a double-quoted speech abstained when dialect
  followed in the narration (`“They call it ‘courtin’,” Ma said. “Fine,” said
  the ol’ man.`). The elision reading cannot run past the closer of the speech
  that holds the term, so the search for its end now stops there.
- In narration, any later elision closed the elision reading, including a
  function word that needs a word after it (`to the ol’ man`). The listed
  function words are no longer closers. A later dropped g or an unlisted word
  can still close a British reading, and those chunks still abstain; they are
  pinned in `TRADE_OFFS`.
- Nothing pinned the pair guard's inch-mark skip, single list entries, or a
  recorded mark that sits at a span's closer.
"""
import contextlib
import io
import tracemalloc
import unittest

import pass_quality as pq
from pass_quality import analyze_outer_quote_regions
from three_pass_generate import is_marks_split_unvouched, quote_regions_decision

ISSUE_2709_EXHIBIT = "‘Yes’ she said, holding up ‘Exhibit «Q»’ to the jurors’ faces. Mara left."
ISSUE_2709_ELISION = "‘He said “run” an’ went ’ome,’ she said."
ISSUE_2708 = "‘Yes’ she said, holding up 'Exhibit «Q»' to the jurors’ faces. “Run!” Mara yelled."

# Chunks main certified with a wrong split. Each now abstains.
UNSETTLED = {
    "2709 exhibit": ISSUE_2709_EXHIBIT,
    "2709 exhibit, double-quoted label": (
        "‘Yes’ she said, holding up ‘Exhibit “Q”’ to the jurors’ faces. Mara left."),
    "2709 exhibit, straight quotes": (
        "'Yes' she said, holding up 'Exhibit \"Q\"' to the jurors' faces. Mara left."),
    "2709 exhibit, closer after a name": (
        "‘Yes’ she said, holding up ‘Exhibit «Q»’ to Tom’ he said."),
    "2709 exhibit, plural possessive speech": (
        "‘The dogs’ ‘game “fetch”’ is for the boys’ she said."),
    "2709 elision": ISSUE_2709_ELISION,
    "2709 elision, goin’": "‘He said “run” so I was goin’ home,’ she said.",
    "2709 elision, sentence end": "‘He said “run” an’ went ’ome.’ She left.",
    "2709 elision, after a paired closer": "‘He said “run” an’ went to “the inn”’ she said.",
    "2709 elision, dropped opener": "‘He said “run” and left’ she said. Go home,’ he said.",
    "2708": ISSUE_2708,
    "2708, double-quoted label": (
        "‘Yes’ she said, holding up 'Exhibit “Q”' to the jurors’ faces. “Run!” Mara yelled."),
    "2708, curly label": (
        "‘Yes’ she said, holding up ‘Exhibit «Q»’ to the jurors’ faces. “Run!” Mara yelled."),
    # Review M1: the elision closes a span that holds no pair, and the nested
    # quote after it was certified as the only speech.
    "elision before the nested quote": "‘He was shoutin’ “Fire!” all night,’ she said.",
    "elision before the nested quote, goin’": "‘I was goin’ “home”,’ she said.",
    "elision before the nested quote, sibling speech": (
        "‘We were singin’ “Jerusalem”,’ she said, ‘an’ then we went ’ome.’"),
    "elision before the nested quote, more speech": (
        "‘It was nothin’ “special”, really,’ she said."),
    "elision before the nested quote, sentence end": "‘We was singin’ “Jerusalem”.’ She smiled.",
    "elision before the nested quote, double-quoted book": (
        "“Go,” he said. She sang ‘I was goin’ “home”,’ the old song."),
    # Review L1: the real closer follows a letter, with no comma.
    "elision, no comma": "‘He said “run” an’ went ’ome’ she said.",
    "elision, comma after the closer": "‘He said “run” an’ went ’ome’, she said.",
    "elision, goin’, no comma": "‘He said “run” so I was goin’ home’ she said.",
    "elision, no comma, later double-quoted speech": (
        "‘He said “run” an’ went ’ome’ she said. “Go!” Tom yelled."),
    # Review 2 M1: every elision before the nested quote is an elision, with
    # or without a comma before the real closer.
    "elision before the nested quote, no comma": "‘I was goin’ “home” then’ she said.",
    "two elisions before the nested quote": "‘I was goin’ an’ “home” he said,’ she said.",
    "two elisions before the nested quote, no comma": (
        "‘I was goin’ an’ “home” he said’ she said."),
    "two elisions before the nested quote, straight quotes": (
        "'I was goin' an' \"home\" he said,' she said."),
    "two elisions before the nested quote, o’": "‘It was nothin’ o’ “note”,’ she said.",
    "two elisions before the nested quote, an’ and o’": (
        "‘Come an’ have a cup o’ “tea”,’ she said."),
    "three elisions before the nested quote": (
        "‘We was comin’ an’ singin’ “Jerusalem”,’ she said."),
    "three elisions before the nested quote, no comma": (
        "‘We was comin’ an’ singin’ “Jerusalem” all night’ she said."),
    # The closer after the pair is an elision, and so is the later mark that
    # can close the speech instead.
    "elision closer, later elision": "‘He said “run” an’ kept goin’ she said.",
    # The chain runs to its last dropped g, `goin’`, which can close the
    # speech after the pair; stopping at `singin’` would leave the pair
    # outside. The function word `an’` between them is never the closer.
    "three elisions, the last one after the pair": (
        "‘We was comin’ singin’ “Jerusalem” an’ goin’ she said."),
    # The elision reading may not end inside a pair that opened after the
    # closer, but an opener with no closer after it is no pair: the stray
    # straight mark does not hide `,’`. A low-high `„home“` closes at `“`,
    # and that `“` does not also open a pair that a later `”` would close.
    "elision before the nested quote, stray straight mark": (
        "‘I was goin’ an’ \"home “run” he said,’ she said."),
    "elision before a low-high nested quote, later speech": (
        "‘I was goin’ an’ „home“ he said,’ she said. “Go,” Tom said."),
    # Review 2 leftovers 1 and 2: elisions the `-in` pattern did not cover.
    "elision, no comma, wi’": "‘He said “run” wi’ Tom’ she said.",
    "elision, no comma, capital Goin’": "‘He said “run”. Goin’ home’ she said.",
    "ol’ before the nested quote, no comma": "‘The ol’ “Jerusalem” song’ she said.",
    # Review 3 nit 3: an opener whose only later closer is an inch mark is no
    # pair, so the later `goin’` does not lie inside it and can close the speech.
    "elision closer, later opener closed only by an inch mark": (
        "‘He said “run” an’ “stop, kept goin’ she said of the 6” board."),
    # Review 3 nit 4: the straight mark after `"Go"` both closes the straight
    # span `'. "Go"'` and can open a sibling speech. The possessive lookahead
    # at `dogs’` records it there, so a recorded mark sits exactly at the
    # closer of a span that holds a pair, and that counts.
    "recorded mark at the closer of a straight span": (
        "‘The dogs’ \"run\"'. \"Go\"', he said. 'No' she said’"),
    # A double-quoted pair that opens inside the span does not bound the
    # elision reading: the nested quote holds `goin’`, and the real closer
    # comes after the pair.
    "elision inside a nested quote": "‘He said “I was goin’ home” an’ left,’ she said.",
    "elision inside a nested quote, no comma": (
        "‘He said “I was goin’ home” then left’ she said."),
    # A double opener inside the term that is still open at its closer breaks
    # the nesting, so the speech around the term no longer bounds the elision
    # reading. The marks alone give a wrong split here.
    "stray opener inside a term in a speech": (
        "“They call it ‘a “real courtin’,” Ma said. “Fine,” Pa said, still whittlin’."),
    "stray guillemet inside a term in a speech": (
        "«They call it ‘a «real courtin’,» Ma said. «Fine,» Pa said, still whittlin’."),
    # A speech left open at the end of its paragraph never closed there. The
    # walk that starts afresh at the next blank line does not close it.
    "stray opener inside a term in a speech, later paragraph": (
        "“They call it ‘a “real courtin’,” Ma said. “Fine,” Pa said, still whittlin’."
        "\n\n“Go,” she said."),
    # Review 5 nit 1: the walk reads a pair around the term that closes in its
    # paragraph, but the analysis reads the same marks differently, so the
    # term may straddle a speech boundary. A `»` carried in from the previous
    # chunk is a closer to the analysis. An inch mark `6”` closes the speech
    # for the analysis. A padded straight mark (`the " mark`) opens no speech
    # in the walk but opens one in the analysis, which inverts the rest.
    "term inside a pair the analysis reads as a carried-in closer": (
        "rentre » ‘He said “run” an’ went ’ome,’ she said. « Bien », dit Pa."),
    "term inside a speech the analysis closes at an inch mark": (
        "Ma turned—“He wrote ‘6” board tea “courtin’” he we comin’?’ then fine goin’ "
        "goin’.” Pa said, still whittlin’."),
    "term inside a straight speech after a padded mark": (
        "Ma pointed at the \" mark. \"They call it 'courtin',\" she said. \"Fine,\" Pa said, "
        "still whittlin'."),
    # The analysis closes the speech on the stray `"` and leaves the `!` in
    # narration inside the walk's pair.
    "term inside a speech the analysis closes before its last word": (
        "“They call it ‘courtin’ an’ «so» goin’,\"!” Ma said."),
    # Every settled term is checked, not only the first or the last.
    "settled term, then a term the analysis reads differently": (
        "“They call it ‘courtin’ an’ «so» goin’,” Ma said. Ma turned—“He wrote ‘6” board "
        "tea “courtin’” he we comin’?’ then fine goin’ goin’.” Pa said, still whittlin’."),
    "a term the analysis reads differently, then a settled term": (
        "Ma turned—“He wrote ‘6” board tea “courtin’” he we comin’?’ then fine goin’ goin’.” "
        "Pa said, still whittlin’. “They call it ‘courtin’ an’ «so» goin’,” Ma said."),
    # The later double-quoted speech no longer keeps the speech-shaped second
    # span unadopted (#2568). The recorded sibling mark then withholds the
    # split. It was a #2709 known limit, certified wrong.
    "sibling mark with later double-quoted speech": (
        "‘Yes’ she said. ‘He said “run”,’ he said. “Go,” Ben said."),
}

# Splits the marks settle. Main certifies each, and so does the fix.
SETTLED = {
    # The continuing span closes after punctuation, so `dogs’` can only be a
    # possessive: the closer reading would leave `fun,’` with no opener.
    "closed nested quotation, punctuation closer": "‘The dogs’ ‘game “fetch”’ is fun,’ she said.",
    # The other convention closes its quotation before the span's closer.
    "other-convention quotation, later possessive": (
        "‘The dogs’ 'game “run”' was fun,’ Anna said to the boys’ mother."),
    # `boys’` is a possessive in narration, not a closer the speech left behind.
    "closer after a name, later possessive": (
        "‘He said “run” and Tom’ she said, and the boys’ bikes were gone."),
    # The later `,’` closes the sibling speech that opens before it.
    "closer after a name, sibling speech": (
        "‘He said “run” to Tom’ she said. ‘She said “go”,’ he said."),
    # `Hamlet’` closes the inner quotation; the outer speech goes on.
    "inner quotation closer": "‘He said “run” after reading ‘Hamlet’,’ she said.",
    "elision inside the speech": "‘He said “run” and got ’em out,’ she said.",
    # `.’s` is a possessive after an abbreviation, not a closer left behind.
    "closer after a name, abbreviation possessive": (
        "‘He said “run” to Tom’ she said of the U.S.’s army."),
    # A double-quoted book keeps its analysis: the single-quoted song title
    # holds no paired quote, so its elision doubt does not reach the chunk.
    "double-quoted book, elided title": (
        "“Go,” he said. Later she sang ‘Goin’ ’ome,’ the old song."),
    # Review L1 controls. The closer is no elision, so a later mark after a
    # letter (`ol’`) is not its orphan; a capitalised name (`Robin’`) is no
    # dropped g, and `Dan’` is no `an’`; and after an elision-like word,
    # `boys’` is a possessive.
    "closer after a name, later elision": "‘He said “run” and Tom’ she said, with an ol’ grin.",
    "closer after a name in -in, later elision": (
        "‘He said “run” to Robin’ she said, with an ol’ grin."),
    "closer after a name in -an, later elision": (
        "‘He said “run” to Dan’ she said, with an ol’ grin."),
    "closer after -in, later possessive": (
        "‘He shouted “run” in the rain’ she said, and the boys’ bikes were gone."),
    # Review L3: the label between the possessive and its closer holds no
    # pair, so it is a plain quoted word inside the speech, not a title that
    # could close it early. `players’` is a possessive too.
    "pairless label after a possessive": (
        "‘We heard “fetch” in the dogs’ ‘game’ at the players’ park,’ she said."),
    "pairless label after a possessive, other words": (
        "‘He said “run” to the dogs’ ‘pack’ near the farmers’ gate,’ she said."),
    # Review 2 M2: a double-quoted book keeps its analysis. An ordinary word in
    # `-in` closes its term, so a later `goin’` or `ol’` is no orphan closer.
    "double-quoted book, term in -in, later elision": (
        "He had always called the shed ‘the cabin’. “Come in,” he said. "
        "“I was just goin’ to make tea.”"),
    "double-quoted book, term in -ain, later elision": (
        "She still said ‘the train’ for the tram. “Hurry,” Ma said. “We’re goin’ to be late.”"),
    "double-quoted book, term in -in, straight quotes": (
        "He called the shed 'the cabin'. \"Come in,\" he said. \"I was just goin' to make tea.\""),
    "double-quoted book, term in -in, later ol’": (
        "He called it ‘the cabin’ and laughed. “Come in,” he said to the ol’ dog."),
    # The term itself ends in a real elision. The later `goin’` lies inside a
    # double-quoted speech that opens after the term, so the elision reading
    # would end inside that pair and does not fit.
    "double-quoted book, elided term, later elision inside speech": (
        "Ma called it ‘courtin’. “Come in,” he said. “I was just goin’ to make tea.”"),
    "double-quoted book, elided term, straight quotes": (
        "Ma called it 'courtin'. \"Come in,\" he said. \"I was just goin' to make tea.\""),
    "double-quoted book, elided term, guillemets": (
        "Ma called it ‘courtin’. «Come in,» he said. «I was just goin’ to make tea.»"),
    # A straight mark that closes the speech holding the term does not open a
    # pair, so the later `an'` lies inside the next speech, not outside it.
    "double-quoted book, elided term inside a speech, straight quotes": (
        "\"We stay by the 'courtin' tonight,\" he said, \"an' leave at dawn.\""),
    # British speech that ends on an ordinary word in `-in`.
    "speech ending in -in, later elision": "‘They said “stay” in the cabin’, Tom said, an’ left.",
    "speech ending in -ain, later elision": (
        "‘He said “run” in the rain’ she said. Tom kept goin’."),
    # The elision reading ends at the orphan `,’`; the later double-quoted
    # speech lies outside it.
    "double-quoted book, elided title, later speech": (
        "“Go,” he said. Later she sang ‘Goin’ ’ome,’ the old song. “Stop,” he said."),
    # A plural possessive in capitals is no orphan closer either.
    "elision closer, later capital plural possessive": (
        "‘I was goin’ she said, and “Run!” came from the BOYS’ room."),
    # Review 3 M1: the term lies inside a double-quoted speech, so the elision
    # reading would have to cross that speech's own closer. It has one reading.
    "term inside a speech, later ol’ in narration": (
        "“They call it ‘courtin’,” Ma said. “Fine,” said the ol’ man."),
    "term inside a speech, later unlisted elision in narration": (
        "“He kept sayin’ ‘I’m goin’,” Ma said. “Fine,” Pa said, still whittlin’."),
    "term inside a speech, straight quotes": (
        "\"They call it 'courtin',\" Ma said. \"Fine,\" said the ol' man."),
    "term inside a speech, function word term": (
        "“You should say ‘an’,” Ma said. “Fine,” said the ol’ man."),
    "term inside a speech, mid-speech": (
        "“They call it ‘courtin’ round here,” Ma said. “Fine,” Pa said, still whittlin’."),
    "term inside a speech, guillemets": (
        "«They call it ‘courtin’,» Ma said. «Fine,» said the ol’ man."),
    # A speech that runs on into a second paragraph opens it again, and the
    # term there lies inside that speech too.
    "term inside a speech, second paragraph": (
        "“We went to the dance.\n\n“They call it ‘courtin’,” Ma said. “Fine,” Pa said, "
        "still whittlin’."),
    # Review 3 L1: a function word needs a word after it, so it is never the
    # closer the elision reading looks for.
    "term in narration, later ol’": "Pap called it ‘courtin’. “Fine,” said the ol’ man.",
    "term in narration, later an’": "He called it ‘courtin’. “Come in,” he said, an’ left.",
    "term in narration, later o’": "He called it ‘courtin’. “Come in,” he said, with a cup o’ tea.",
    "term in narration, later wi’": "He called it ‘courtin’. “Come in,” he said, an’ sat wi’ Ma.",
    "term in narration, later th’": "He called it ‘courtin’. “Come in,” he said from th’ door.",
    "term in narration, comma, later ol’": "He wrote ‘courtin’, then said “go” to the ol’ man.",
    "term mornin’, later ol’": (
        "We said ‘mornin’ to the widow. “Mornin’,” she says to the ol’ man."),
    "term O’, later ol’": (
        "The hymn began ‘Abide with me, O’ and stopped. “Sing,” she said to the ol’ dog."),
    "term holding an’ with an s closer, later ol’": (
        "She ordered ‘fish an’ chips’ and said “thanks” to the ol’ man."),
    # Review 3 L2: the guard skips the inch mark `6”`, so `goin’` lies inside
    # the speech that opens at `“Get` and is no orphan.
    "term in narration, inch mark inside a later speech": (
        "Pa called it ‘courtin’. “Go,” he said. “Get the 6” board, I’m goin’ now,” he said."),
    "term in narration, inch mark and an’ inside a later speech": (
        "Pa called it ‘courtin’. “Go,” he said. “Get the 6” board an’ go,” he said."),
    # Review 4 L1: a straight speech glued to the narration before it opens
    # as a speech does, so it encloses the term.
    "term inside a straight speech after a dash": (
        "Ma turned—\"They call it 'courtin',\" she said. \"Fine,\" Pa said, still whittlin'."),
    "term inside a straight speech after a bracket": (
        "(\"They call it 'courtin',\" Ma said.) \"Fine,\" Pa said, still whittlin'."),
    "term inside a straight speech after a colon": (
        "Ma said:\"They call it 'courtin',\" she said. \"Fine,\" Pa said, still whittlin'."),
    "term inside a straight speech after an ellipsis": (
        "Ma paused...\"They call it 'courtin',\" she said. \"Fine,\" Pa said, still whittlin'."),
    "term inside a straight speech at the start of the chunk": (
        "\"They call it 'courtin',\" she said. \"Fine,\" Pa said, still whittlin'."),
    "term inside a straight speech after a bare comma": (
        "Ma said,\"They call it 'courtin',\" and Pa said, \"Fine,\" still whittlin'."),
    # Review 4 L2: both readings of the term lie inside one double-quoted
    # speech, so neither moves a speech boundary. A third-level quote closes
    # only its own level, and one still open at the term's closer leaves the
    # outer speech open.
    "three levels, closed third level, later dialect": (
        "“Ma told me, ‘Your Pa said “git” an’ I got,’ an’ that was that,” Jem said. "
        "Pa kept whittlin’."),
    "three levels, closed third level, plain narration": (
        "“Ma told me, ‘Your Pa said “git” an’ I got,’ and that was that,” Jem said. "
        "Pa kept still."),
    "three levels, third level open at the term's closer": (
        "“She said, ‘Tell him “I’m comin’,” will you?’ and left,” said Jem. "
        "Pa went on whittlin’."),
    "three levels, exclamation in the third level": (
        "“He said, ‘She shouted “Fire!” an’ ran,’ so we ran too,” said Jem. "
        "“Fine,” said the ol’ man."),
    "three levels, term closing the third level": (
        "“Ma said, ‘Pa calls it “courtin’”,’ an’ laughed,” Jem said. “Fine,” said the ol’ man."),
    # The elision reading may end before the speech's closer and put a pair
    # inside the term, but that is still inside the speech. An inch mark `6”`
    # is no closer of the speech, and neither is a guillemet.
    "term inside a speech, nested pair after an inch mark": (
        "“They call it ‘courtin’ by the 6” gate, «so» goin’,” Ma said."),
    "term inside a speech, nested guillemets": (
        "“They call it ‘courtin’ an’ «Q» an’ goin’,” Ma said."),
    # Review 4 L3: two pairs enclose the term. The outer speech runs on into
    # the next paragraph, so only the inner one closes in the term's paragraph.
    "term inside two speeches, outer one runs on": (
        "“He said, «They call it ‘courtin’,» then «stop» and left singin’.\n\n“And that "
        "was that,” Ma said."),
    # Review 4 nit V24: a straight speech that runs on opens the next paragraph
    # with its own mark, and that mark encloses the term.
    "term inside a straight speech, second paragraph": (
        "\"We went to the dance.\n\n\"They call it 'courtin',\" Ma said. \"Fine,\" Pa said, "
        "still whittlin'."),
    # Review 5 L1: one `”` pairs with both `“` and `„`. It closes only the
    # title `„Wojna”`, so the speech around the term stays open until its own
    # `,”`.
    "term inside a speech that quotes a „…” title": (
        "“He read „Wojna”, then ‘courtin’ an’ «so» singin’ all night,” Ma said."),
    # The `“` after the title opens a nested quote inside the speech. It
    # would close the title instead if the `”` had closed the speech.
    "term after a „…” title and a nested quote in one speech": (
        "“He read „Wojna”, then “so” and ‘courtin’ an’ «so» singin’ all night,” Ma said."),
    "term inside a Polish speech that quotes an English title": (
        "„He read “Wojna”, then ‘courtin’ an’ «so» singin’ all night,” Ma said."),
}

# Correct chunks main certifies that still abstain, by design. A term in
# narration ends in a listed elision, and a later mark after a dropped g or an
# unlisted word lies in narration. The marks fit a British speech as well
# (`‘courtin’. “Git,” he says, so I went on whittlin’`), so the analysis cannot
# choose between the readings and asks the model.
TRADE_OFFS = {
    "term in narration, later unlisted elision": (
        "Pap called it ‘courtin’. “Git,” he says, so I went on whittlin’."),
    "term in narration, later dropped g": (
        "We said ‘mornin’ to the widow. “Mornin’,” she says. Then Jim come along, singin’."),
    "term in narration, comma, later unlisted elision": (
        "He wrote ‘courtin’, then said “go” while whittlin’."),
    # `chips’` may be a plural possessive (`the boys’ and girls’ rooms`), so
    # the British reading runs on to `whittlin’`.
    "term holding an’ with an s closer, later unlisted elision": (
        "She ordered ‘fish an’ chips’ and said “thanks” while whittlin’."),
    # A speech left open at the end of one paragraph does not enclose a term
    # in the next, so the term is in narration. That holds with no mark before
    # the term in the second paragraph, and with a closed pair there.
    "speech left open in the paragraph before": (
        "“We went to the dance.\n\nPap called it ‘courtin’. “Git,” he says, "
        "so I went on whittlin’."),
    "speech left open in the paragraph before, closed pair first": (
        "“We went to the dance.\n\nPap said «no» and called it ‘courtin’. “Git,” he "
        "says, so I went on whittlin’."),
    # The term's own closer is missing, so its span runs past the closer of
    # the speech it opened in. That pair is closed at the span's closer and
    # no longer bounds the elision reading.
    "term opened in a speech that closes inside it": (
        "“They call it ‘courtin,” Ma said, still courtin’. “Fine,” Pa said, still whittlin’."),
}

# Known limits: main's certification is kept, and it is wrong. Each is a
# leftover of #2709, pinned so a later change is noticed.
KNOWN_LIMITS = {
    # The orphan check runs only after a word-final closer. After `!’` the
    # dropped opener before `Go home,’` leaves the speech in narration.
    "dropped opener after punctuation": "‘He said “run”!’ she said. Go home,’ he said.",
    # Review leftover 6: no possessive follows the label, so no walker records
    # a doubt. The later double-quoted speech keeps both spans unadopted, and
    # the label's `«Q»` is certified as speech.
    "label without a later possessive, later double-quoted speech": (
        "‘Yes’ she said, holding up 'Exhibit «Q»' to the jury. “Run!” Mara yelled."),
    # Review leftover 7: a double-quoted book keeps its analysis, which makes
    # the pair inside a single-quoted label speech.
    "double-quoted book, label holding a pair": (
        "“Go,” he said. She held up 'Exhibit «Q»' to the jurors’ faces."),
    # Review 2 leftover 3: after an elision, an orphan closer that follows an
    # `s` reads as a plural possessive (`the boys’ bikes`), so `docks’` is no
    # orphan and `He said run an` is certified as the speech.
    "elision closer, orphan after an s": "‘He said “run” an’ went to the docks’ she said.",
    # Review 2 leftover 4: the doubled closer after an elision follows a mark,
    # not a letter or punctuation, so it is no orphan.
    "elision closer, doubled closer": "‘He said “run”, so keep goin’’ she said.",
    # Review 3: a speech cannot end on the function word `wi’`, so it is no
    # closer, and nothing else after the pair closes the speech.
    "elision closer, only a function word after the pair": (
        "‘I was comin’ an’ “home” wi’ she said."),
}

# Every listed elision, pinned one by one (review 3 nit 2): dropping a word
# from the list, or adding one, must fail a test.
EXPECTED_ELIDED_WORDS = """
    an o ol wi th
    anythin askin beggin bein bleedin blessin breathin bringin burnin buyin
    callin carryin changin chasin climbin closin comin cookin courtin crawlin
    creepin cryin cursin cuttin dancin darlin doin dressin drinkin drivin dyin
    eatin evenin everythin fallin feelin fetchin fightin fishin fixin floatin
    flyin followin gamblin gatherin gettin goin grinnin growin hammerin hangin
    havin hearin helpin hidin hittin holdin hopin howlin huntin hurtin jumpin
    keepin kickin killin kissin knockin knowin laughin learnin leavin lettin
    listenin livin lookin losin lovin lyin makin meetin missin mornin movin
    mutterin nothin openin passin payin pickin playin puddin pullin pushin
    puttin ramblin readin ridin ringin risin rollin rovin runnin rushin sailin
    savin sayin screamin seein sellin sendin settin shakin shinin shootin
    shoutin showin shuttin singin sinkin sittin sleepin slippin smilin somethin
    speakin spendin standin startin stayin stealin stickin stoppin sufferin
    swimmin takin talkin teachin tellin thinkin throwin touchin travelin tryin
    turnin usin visitin waitin wakin walkin wantin watchin wearin whisperin
    whistlin winnin wishin wonderin workin writin yellin
""".split()


def _decide(source):
    analysis = analyze_outer_quote_regions(source)
    with contextlib.redirect_stdout(io.StringIO()):
        decisions = {mode: quote_regions_decision(mode, source, analysis)
                     for mode in ("auto", "lexical", "quotes")}
    return analysis, decisions


class QuoteWalkerAmbiguityTests(unittest.TestCase):
    def test_a_split_the_walkers_cannot_settle_is_not_certified(self):
        for label, source in UNSETTLED.items():
            with self.subTest(source=label):
                analysis, decisions = _decide(source)
                self.assertTrue(analysis["uncertain_single_quoted_speech"])
                self.assertEqual((None, None), decisions["auto"])
                self.assertEqual((None, None), decisions["lexical"])
                rows, resolution = decisions["quotes"]
                self.assertEqual("quote_forced", resolution)
                # "quotes" still returns what the marks say, uncertified.
                self.assertEqual(analysis["regions"], rows)
                self.assertTrue(is_marks_split_unvouched(analysis))

    def test_a_term_in_narration_before_later_dialect_still_abstains(self):
        # The trade-off is pinned so that a change to it is noticed.
        for label, source in TRADE_OFFS.items():
            with self.subTest(source=label):
                analysis, decisions = _decide(source)
                self.assertTrue(analysis["uncertain_single_quoted_speech"])
                self.assertEqual("quote_forced", decisions["quotes"][1])
                self.assertTrue(is_marks_split_unvouched(analysis))

    def test_a_chunk_entered_inside_a_straight_quoted_speech_is_certified(self):
        # The `,"` that closes the carried speech closes nothing in the chunk.
        # It is not opener-shaped, so it opens no pair, and `goin'` lies inside
        # the next speech rather than after a pair (review 3, mutant Y15).
        source = "We stay by the 'courtin' tonight,\" he said, \"goin' home at dawn.\""
        analysis = analyze_outer_quote_regions(source, initial_depth=1)
        self.assertFalse(analysis["uncertain_single_quoted_speech"])
        self.assertEqual([("SPOKEN", "We stay by the 'courtin' tonight,"), ("NARRATOR", "he said,"),
                          ("SPOKEN", "goin' home at dawn.")],
                         [(r["type"], r["text"]) for r in analysis["regions"]])

    def test_each_listed_elision_reads_as_one(self):
        # Each word in its own chunk: the term closer is an elision, so the
        # later `home’` can close the speech and the pair may lie inside it.
        self.assertEqual(sorted(EXPECTED_ELIDED_WORDS), sorted(pq._ELIDED_WORDS))
        for word in EXPECTED_ELIDED_WORDS:
            with self.subTest(word=word):
                analysis = analyze_outer_quote_regions(
                    f"‘He said “run” so I was {word}’ home’ she said.")
                self.assertTrue(analysis["uncertain_single_quoted_speech"])

    def test_the_issue_splits_are_the_marks_own(self):
        # The fix records doubt; it does not move a boundary. The regions are
        # main's, so the gate and the model see the same chunk as before.
        expected = {
            ISSUE_2709_EXHIBIT: [("SPOKEN", "Yes’ she said, holding up ‘Exhibit Q’ to the jurors"),
                                 ("NARRATOR", "faces. Mara left.")],
            ISSUE_2709_ELISION: [("SPOKEN", "He said run an"),
                                 ("NARRATOR", "went ’ome,’ she said.")],
            ISSUE_2708: [("NARRATOR", "‘Yes’ she said, holding up 'Exhibit"), ("SPOKEN", "Q"),
                         ("NARRATOR", "' to the jurors’ faces."), ("SPOKEN", "Run!"),
                         ("NARRATOR", "Mara yelled.")],
        }
        for source, regions in expected.items():
            with self.subTest(source=source):
                analysis = analyze_outer_quote_regions(source)
                self.assertEqual(regions, [(r["type"], r["text"]) for r in analysis["regions"]])

    def test_a_split_the_marks_settle_is_still_certified(self):
        for label, source in SETTLED.items():
            with self.subTest(source=label):
                analysis, decisions = _decide(source)
                self.assertFalse(analysis["uncertain_single_quoted_speech"])
                self.assertEqual("quote_presegmented", decisions["quotes"][1])
                self.assertFalse(is_marks_split_unvouched(analysis))

    def test_an_english_title_keeps_the_low_high_speech_open(self):
        # Both the elision walk and Auto must keep the term inside the speech (#2775).
        original = SETTLED["term inside a Polish speech that quotes an English title"]
        speech = "He read Wojna, then ‘courtin’ an’ so singin’ all night,"
        for source, spoken, tag in (
                (original, speech, "Ma said."),
                (original.replace(",” Ma", ",“ Ma"), speech, "Ma said."),
                (original.replace("«so»", "“so”"), speech, "Ma said."),
                (original.replace(",” Ma", "” – Ma"), speech[:-1], "– Ma said.")):
            with self.subTest(source=source):
                analysis, decisions = _decide(source)
                close = source.index(tag) - 2
                memo = {}
                pq._get_pairs_open_at(source, source.index("‘"), memo)
                self.assertEqual(close, memo["pair_closes"].get(0))
                self.assertEqual(source.index("”"), memo["pair_closes"].get(source.index("“")))
                self.assertEqual([(0, close)], pq._paired_quote_intervals(source, 0, len(source)))
                self.assertFalse(analysis["uncertain_single_quoted_speech"])
                expected = [{"type": "SPOKEN", "text": spoken}, {"type": "NARRATOR", "text": tag}]
                self.assertEqual(expected, analysis["regions"])
                for mode, decision in decisions.items():
                    self.assertEqual((expected, "quote_presegmented"), decision, mode)

        # With either closer missing, Skip would save the tag as speech.
        for source in (original.replace("Wojna”", "Wojna"), original.replace(",” Ma", ", Ma")):
            with self.subTest(missing_closer=source):
                analysis, decisions = _decide(source)
                self.assertTrue(analysis["uncertain_single_quoted_speech"])
                self.assertTrue(is_marks_split_unvouched(analysis))
                self.assertEqual((None, None), decisions["auto"])
                self.assertEqual("quote_forced", decisions["quotes"][1])

    def test_an_english_title_at_either_end_of_a_low_high_speech(self):
        # Score 1 L1: a title that opens the speech must not close the `„`.
        for source, spoken in (
                ("„“Home” is what we read,” Jem called.", "Home is what we read,"),
                ("„“Home” is what we read,“ Jem called.", "Home is what we read,"),
                ("„We read the book “Home”,” Jem called.", "We read the book Home,"),
                ("„We read the book “Home”,“ Jem called.", "We read the book Home,")):
            with self.subTest(source=source):
                analysis, decisions = _decide(source)
                close = source.index(" Jem") - 1
                self.assertEqual([(0, close)], pq._paired_quote_intervals(source, 0, len(source)))
                expected = [{"type": "SPOKEN", "text": spoken},
                            {"type": "NARRATOR", "text": "Jem called."}]
                self.assertEqual(expected, analysis["regions"])
                for mode, decision in decisions.items():
                    self.assertEqual((expected, "quote_presegmented"), decision, mode)

    def test_a_term_inside_one_speech_keeps_mains_regions(self):
        # Review 4 L1 and L2: the certified split is main's, read by hand.
        expected = {
            "Ma turned—\"They call it 'courtin',\" she said. \"Fine,\" Pa said, still whittlin'.": [
                ("NARRATOR", "Ma turned—"), ("SPOKEN", "They call it 'courtin',"),
                ("NARRATOR", "she said."), ("SPOKEN", "Fine,"),
                ("NARRATOR", "Pa said, still whittlin'.")],
            "“She said, ‘Tell him “I’m comin’,” will you?’ and left,” said Jem. "
            "Pa went on whittlin’.": [
                ("SPOKEN", "She said, ‘Tell him I’m comin’, will you?’ and left,"),
                ("NARRATOR", "said Jem. Pa went on whittlin’.")],
        }
        for source, regions in expected.items():
            with self.subTest(source=source):
                analysis = analyze_outer_quote_regions(source)
                self.assertFalse(analysis["uncertain_single_quoted_speech"])
                self.assertEqual(regions, [(r["type"], r["text"]) for r in analysis["regions"]])

    def test_a_cache_hit_replays_every_recorded_mark(self):
        # Review L2: the analysis reads where the marks lie (#2708), so a hit
        # on the per-scan cache must replay every mark the walk recorded, not
        # only the first. Here the possessive lookahead at `Yes’` records both
        # labels, `'A «Q»'` and `'B «R»'`.
        text = "‘Yes’ she said, holding up 'A «Q»' and 'B «R»' to the jurors’ faces."
        mark = text.index("Yes’") + 3
        later = text.index("jurors’") + 6
        expected = [text.index("'A"), text.index("'B")]
        walks = {
            "closer": lambda marks, memo: pq._record_single_quote_closer(
                text, mark, len(text), 0, marks, memo),
            "find": lambda marks, memo: pq._find_single_quote_closer(
                text, 1, len(text), "’", marks, memo),
            "opener between": lambda marks, memo: pq._record_single_quote_opener_between(
                text, mark + 1, later, marks, len(text), "’", memo),
            "possessive": lambda marks, memo: pq._record_possessive_continuation(
                text, mark, 0, len(text), marks, memo),
        }
        for label, walk in walks.items():
            with self.subTest(walk=label):
                memo = {}
                first, hit = [], []
                result = walk(first, memo)
                self.assertEqual(result, walk(hit, memo))
                self.assertEqual(expected, first)
                self.assertEqual(expected, hit)
        uncached = []
        pq._record_possessive_continuation(text, mark, 0, len(text), uncached, None)
        self.assertEqual(expected, uncached)

    def test_a_cache_hit_replays_each_mark_once(self):
        # Review L2: a cache entry keeps each distinct mark once. Nested hits
        # replay their entries into the entry being built, so an entry that
        # kept duplicates grew without bound on this input: 6,659 marks for
        # 12 positions at 200 characters, and out of memory at 400.
        text = ("‘a dogs’ 'b “c”' " * 12)[:200]
        marks = pq._scan_single_quoted_speech_spans(text)[2]
        self.assertTrue(marks)
        self.assertLessEqual(len(marks), len(text))

    def test_the_elision_words_are_a_closed_list(self):
        # Review 2 M2: no word shape separates a dropped g from an ordinary
        # word in `-in`, so only listed words read as elisions, in lower case
        # or with a capital first letter.
        for word in ("goin", "Goin", "nothin", "somethin", "an", "An", "o", "ol", "wi", "th"):
            with self.subTest(word=word):
                self.assertTrue(pq._is_elided_word_before(f"‘{word}’", len(word) + 1))
        for word in ("cabin", "train", "rain", "again", "within", "begin", "twin", "violin",
                     "origin", "Latin", "Berlin", "captain", "cousin", "Robin", "GOIN", "Dan",
                     "thin", "ruin", "satin"):
            with self.subTest(word=word):
                self.assertFalse(pq._is_elided_word_before(f"‘{word}’", len(word) + 1))
        # The word must start after a non-letter: `Dan` holds `an`.
        self.assertFalse(pq._is_elided_word_before("‘Dan’", 4))

    def test_the_closer_search_replays_each_mark_once(self):
        # Review 2 nit 3: each failing candidate closer replays its own walk's
        # marks, and two walks here record the same labels. The search's cache
        # entry keeps each label once, so the caller sees `'C`, `'B` and `'A`
        # once each, not `'C` three times.
        text = "‘x dogs’ 'A «Q»' cats’ 'B «R»' boys’ 'C «S»' end’ he said."
        marks = []
        self.assertEqual(text.index("end’") + 3,
                         pq._find_single_quote_closer(text, 1, len(text), "’", marks, {}))
        self.assertEqual([text.index("'C"), text.index("'B"), text.index("'A")], marks)

    def test_unclosed_openers_keep_the_pair_cache_small(self):
        # Each state in the cache of open pairs shares the levels under it. A
        # cache that copied every open position at each mark peaked near 300 MB
        # on 20,000 characters of `“a “b “c`, and 75,000 ran out of memory.
        text = "“a “b “c ‘goin’ " * 1250
        tracemalloc.start()
        try:
            pq._scan_single_quoted_speech_spans(text)
            peak = tracemalloc.get_traced_memory()[1]
        finally:
            tracemalloc.stop()
        self.assertLess(peak, 16 * 1024 * 1024)

    def test_narration_immediately_after_the_opener_keeps_the_split_uncertain(self):
        # The next mark is the only narration inside the pair that the
        # single-quote walker settled. Skipping it certifies the split (#2778).
        for source, depth in (('a "«‘i’’"', 1), ('o»“‘i’«’»', 0)):
            with self.subTest(source=source, initial_depth=depth):
                analysis = analyze_outer_quote_regions(
                    source, initial_depth=depth, auto_quote_roles=False)
                self.assertTrue(analysis["uncertain_single_quoted_speech"])
                self.assertEqual((None, None), quote_regions_decision(
                    "lexical", source, analysis, auto_quote_roles=False))

    def test_a_speech_closed_one_mark_early_still_holds_the_term(self):
        # Review 5 nit 1: the analysis closes the speech on the stray `"`, one
        # mark before the walk's closer, and repairs the `”` it leaves. The
        # whole term is still inside that speech, so main's split stays
        # certified. A space before the `”` is no narration, and neither is a
        # line break (#2778).
        for source in ("“They call it ‘courtin’ an’ singin’ so,\"” Ma said.",
                       "“They call it ‘courtin’ an’ singin’ so,\" ” Ma said.",
                       "“They call it ‘courtin’ an’ singin’ so,\"\n” Ma said."):
            with self.subTest(source=source):
                analysis, decisions = _decide(source)
                self.assertFalse(analysis["uncertain_single_quoted_speech"])
                self.assertEqual("quote_presegmented_repaired", decisions["quotes"][1])
                self.assertFalse(is_marks_split_unvouched(analysis))
                self.assertEqual([("SPOKEN", "They call it ‘courtin’ an’ singin’ so,"),
                                  ("NARRATOR", "Ma said.")],
                                 [(r["type"], r["text"]) for r in analysis["regions"]])

    def test_a_padded_straight_mark_opens_no_level(self):
        # Review 5 L2: a straight mark with whitespace on both sides is not
        # where a speech begins, so the walk opens no level at it. One with
        # whitespace only before it does open a level.
        for text in ('Ma pointed at the " mark.', 'Ma wrote " \n twice.'):
            with self.subTest(text=text):
                self.assertEqual({}, pq._get_open_pairs_after_mark(text, text.index('"'), {}))
        text = 'Ma said "They'
        position = text.index('"')
        self.assertEqual({'"': (position, None)},
                         pq._get_open_pairs_after_mark(text, position, {}))

    def test_known_limits_keep_mains_certification(self):
        for label, source in KNOWN_LIMITS.items():
            with self.subTest(source=label):
                analysis, decisions = _decide(source)
                self.assertFalse(analysis["uncertain_single_quoted_speech"])
                self.assertEqual("quote_presegmented", decisions["quotes"][1])


if __name__ == "__main__":
    unittest.main()
