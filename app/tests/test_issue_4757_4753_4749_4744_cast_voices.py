"""Cast voices after an edit in the same book or in another tab (#4757, #4753, #4749, #4744). All text is synthetic."""
import json
from pathlib import Path
import subprocess
import tracemalloc

import tests.hypothesis_profile  # noqa: F401
from hypothesis import example, given
from hypothesis import strategies as st

from routers import voice_library
from tests.frontend_source import build_frontend_js_dir
from tests.test_cast_apply_keeps_voices import BASS, TENOR
from tests.test_cast_notes_i18n import run_page
from tests.test_damaged_cast_and_books import LibraryCase
from tests.test_earlier_voice_offers import _DESCRIPTION_JOIN_REASON, CHANGED, OLD, SEPARATED, YARD, OfferCase, dropped, row
from tests.test_voice_collisions import english

STALE = "safety.voice.cast_changed_apply"
PAGE = Path(__file__).with_name("cast_panel_page.cjs")
# The page and the DOM of the Casting tests, without their checks.
CASTING_PAGE = r"""
const assert = require('node:assert/strict'), fs = require('node:fs'), path = require('node:path');
const page = fs.readFileSync(path.join(process.argv[2], 'app/tests/casting_ui_fixture.js'), 'utf8');
const end = page.indexOf('\n(async () => {');
assert(end > 0);
const {setup, settle} = new Function('require', page.slice(0, end) + '\nreturn {setup, settle};')(require);
const BOOK = 'a'.repeat(64), choices = [{key: 'abel', name: 'New Abel', source: 'cast'}, {key: 'reader', name: 'Reader', source: 'shared'}];
async function open(match = {}, apply = async () => ({count: 1, warnings: []})) {
    const env = setup(), send = env.w.API.post, answers = [match].flat();
    env.w.API.post = async (url, body) => {
        const answer = await send(url, body);
        if (url === '/api/voice_library/match') { return {...answer, ...(answers.length > 1 ? answers.shift() : answers[0])}; }
        return url === '/api/voice_library/apply' ? apply(env, body) : answer;
    };
    await env.w.loadCastingLibrary(); await settle();
    env.get('collection').value = 'Collection';
    env.review = async () => { env.get('match-collection').click(); await settle(); };
    env.panel = env.get('collection-review');
    env.apply = async () => { env.panel.querySelector('button').click(); await settle(); };
    env.bodies = () => env.calls.filter(call => call[1] === '/api/voice_library/apply').map(call => ({...call[2], mapping: {...call[2].mapping}}));
    await env.review();
    return env;
}
const refuse = (message, messageKey) => async () => { throw Object.assign(new Error(message), {status: 409, messageKey}); };
const body = token => ({cast: 'Collection', mapping: {ADAM: 'abel'}, book_token: BOOK, ...(token && {library_token: token})});
"""


class ReassignedDescriptionTests(OfferCase):
    def assert_offers(self, built, edited, speakers, offered, voices=None, gone=None):
        self.write_cast(*built, dropped_aliases=gone or [dropped("TOM", YARD, _DESCRIPTION_JOIN_REASON)])
        self.edit_cast(*edited)
        self.write_book(voices or {YARD: OLD}, speakers)
        self.assertEqual(offered, self.names())

    def assert_not_on_offer(self, name, speaker):
        response = self.give(name, speaker)
        self.assertEqual((409, CHANGED), (response.status_code, response.json().get("message_key")))

    def test_a_new_name_of_the_new_owner_is_not_a_removed_alias_of_somebody_who_is_still_there(self):
        """HARRY keeps his row, so MISS MABEL beside MABEL is a new name of MABEL and not of HAL (#4757)."""
        tom, harry, mabel, baker, guard = row("TOM"), row("HARRY"), row("MABEL"), row("THE BAKER"), row("THE GUARD")
        for label, home, left in (
                ("HAL is gone", row("HARRY", "HAL", YARD), harry),
                ("HARRY is gone, and HAL has the row", row("HARRY", "HAL", YARD), row("HAL")),
                ("HAL is gone, and HARRY has a new alias", row("HARRY", "HAL", YARD), row("HARRY", "HARRY REED")),
                ("the description came first", row(YARD, "HARRY", "HAL"), harry),
                ("only a description of HARRY is gone", row("HARRY", "THE BAKER", YARD), harry),
                ("there are only descriptions", row(YARD, "THE BAKER", "THE GUARD"), baker),
                ("only the other description stays", row(YARD, "THE BAKER", "THE GUARD"), guard)):
            for owner in (row("MABEL", YARD, "MISS MABEL"), row("MISS MABEL", "MABEL", YARD), row(YARD, "MISS MABEL", "MABEL")):
                with self.subTest(label, owner=owner):
                    self.assert_offers([tom, home, mabel], [tom, left, owner], ["TOM", "HARRY", "MISS MABEL"],
                                       [(YARD, ["MISS MABEL"])])
                    self.assert_not_on_offer(YARD, "TOM")
                    self.assertEqual(200, self.give(YARD, "MISS MABEL").status_code)

    def test_a_character_with_a_new_name_keeps_the_offers_of_its_description(self):
        """No clear name of HARRY is left, so HARRY REED can be him, also beside MABEL. OTTO alone can be HAL."""
        tom, mabel, baker = row("TOM"), row("MABEL"), row("THE BAKER")
        for label, home, edited, speaker in (
                ("HARRY is MABEL", row("HARRY", "HAL", YARD), [tom, row("MABEL", "HARRY REED", YARD)], "HARRY REED"),
                ("his other description stays", row("HARRY", "THE BAKER", YARD), [tom, baker, row("MABEL", "HARRY REED", YARD)], "HARRY REED"),
                ("OTTO is new", row("HARRY", "HAL", YARD), [tom, row("HARRY"), mabel, row("OTTO", YARD)], "OTTO")):
            with self.subTest(label):
                self.assert_offers([tom, home, mabel], edited, ["TOM", speaker], [(YARD, ["TOM", speaker])])

    def test_the_new_owner_does_not_get_the_voice_of_a_character_that_was_separated(self):
        """TOM has a voice and no lines. MABEL got the description, and TOM is somebody else (#4749)."""
        built = [row("TOM"), row("HARRY"), row(YARD), row("MABEL")]
        for reason in SEPARATED:
            for names in (("TOM", YARD), (YARD, "TOM")):
                gone = [dropped(*names, reason), dropped(*("HARRY" if name == "TOM" else name for name in names), reason)]
                for owner, others in (("MABEL", ("TOM", "HARRY")), ("HARRY", ("TOM", "MABEL")), ("OTTO", ("TOM", "HARRY", "MABEL"))):
                    with self.subTest(reason, names=names, owner=owner):
                        self.assert_offers(built, [*map(row, others), row(owner, YARD)], ["ANNA", owner],
                                           [(YARD, [owner])], {YARD: OLD, "TOM": OLD}, gone)
                        self.assert_not_on_offer("TOM", owner)

    def test_only_the_new_owner_loses_the_voice_of_the_separated_character(self):
        """Each card keeps its other links: a name in the same row, another separated description, and a row that nobody changed."""
        tom, mabel, guard = row("TOM"), row("MABEL"), row("THE GUARD")
        gone = [dropped("TOM", name, _DESCRIPTION_JOIN_REASON) for name in (YARD, "THE GUARD")]
        for label, edited, speakers, offered in (
                ("nobody has a new owner", [tom, mabel, guard, row(YARD)], [YARD, "THE GUARD", "MABEL"], [YARD, "THE GUARD"]),
                ("MABEL gets one of two", [tom, row("MABEL", YARD), guard], ["MABEL", "THE GUARD"], ["THE GUARD"]),
                ("the row of MABEL has TOM", [row("MABEL", "TOM", YARD), guard], ["MABEL", "THE GUARD"], ["MABEL", "THE GUARD"])):
            with self.subTest(label):
                self.assert_offers([tom, mabel, guard, row(YARD)], edited, speakers, [("TOM", offered)], {"TOM": OLD}, gone)

    def test_the_other_spelling_of_a_description_keeps_its_own_offers(self):
        """MABEL has THE FIANCEE now. THE FIANCÉE still has its row, so it can still get the voice of TOM."""
        old_name = "THE FIANCÉE"
        self.assert_offers([row("TOM"), row(old_name), row("MABEL")], [row("TOM"), row(old_name), row("MABEL", "THE FIANCEE")],
                           [old_name, "MABEL"], [("TOM", [old_name])], {"TOM": OLD}, [dropped(old_name, "TOM")])

    @given(aliases=st.lists(st.sampled_from(("HAL", "HARRY REED", "OLD HARRY")), unique=True, max_size=3), kept=st.sets(st.integers(0, 3), min_size=1),
           added=st.lists(st.sampled_from(("MISS MABEL", "MABEL REED")), unique=True, max_size=2),
           speaks=st.sampled_from(("MABEL", "MISS MABEL", "MABEL REED")), reason=st.sampled_from(SEPARATED[:2]), leads=st.booleans())
    @example(aliases=["HAL"], kept={0}, added=["MISS MABEL"], speaks="MISS MABEL", reason=_DESCRIPTION_JOIN_REASON, leads=False)
    def test_removed_aliases_never_decide_who_the_new_owner_is(self, aliases, kept, added, speaks, reason, leads):
        """While a name of HARRY and the name of MABEL are both there, only the row of MABEL gets offers."""
        names = ["HARRY", *aliases]
        left = [name for index, name in enumerate(names) if index in kept] or names[:1]
        record = ("TOM", YARD) if reason == _DESCRIPTION_JOIN_REASON else (YARD, "TOM")
        owner = row(YARD, "MABEL", *added) if leads else row("MABEL", *added, YARD)
        speaker = speaks if speaks in ("MABEL", *added) else "MABEL"
        self.assert_offers([row("TOM"), row(*names, YARD), row("MABEL")], [row("TOM"), row(*left), owner],
                           ["ANNA", speaker, *left], [(YARD, [speaker])], {YARD: OLD, "TOM": OLD}, [dropped(*record, reason)])


class WideCastTests(OfferCase):
    def get_peak(self, function, *args):
        tracemalloc.start()
        try:
            answer = function(*args)
            return answer, tracemalloc.get_traced_memory()[1]
        finally:
            tracemalloc.stop()

    def get_wide_cast(self, count):
        aliases = [f"ÉLIAS {number}" for number in range(count)]
        built = [row("TOM"), row("MABEL", *aliases), row(YARD)]
        document = {"cast": [row("TOM"), row("MABEL", YARD, *aliases)],
                    "provenance": {"built_cast": built, "dropped_aliases": [dropped(YARD, "TOM")]}}
        return document, ["TOM", "MABEL", *aliases]

    def test_the_links_of_a_wide_row_take_memory_for_each_alias_once(self):
        """A copy of the row for each alias takes 33 MB for 1,000 aliases (#4753)."""
        peaks = {}
        for count in (1000, 2000):
            document, speakers = self.get_wide_cast(count)
            (_, connected, _, labels), peaks[count] = self.get_peak(voice_library._get_connected_names, document, speakers)
            self.assertEqual(1, len({id(connected[speaker]) for speaker in speakers[1:]}))
            self.assertEqual(1, len({id(labels[speaker]) for speaker in speakers[1:]}))
        self.assertLess(peaks[1000], 4 * 1024**2)
        self.assertLess(peaks[2000], 3 * peaks[1000])

    def test_an_old_voice_that_is_in_no_row_reads_a_wide_row_once(self):
        """The old name can be a wrong spelling of any alias. Each speaker of the row had its own list of all the spellings (#4753)."""
        misread = "ÉLIAS 7".encode("utf-8").decode("cp1252").upper()
        for count, limit in ((100, 4), (1000, 16)):  # a list for each speaker takes 37 MB for 100 aliases, and 100 times that for 1,000
            document, speakers = self.get_wide_cast(count)
            offers, peak = self.get_peak(voice_library.get_earlier_voices, document, {misread: OLD}, speakers)
            self.assertEqual([{"name": misread, "speakers": speakers[1:]}], offers)
            self.assertLess(peak, limit * 1024**2, count)


class LibraryTokenTests(LibraryCase):
    MEMBER = {"name": "Anna", "config": TENOR, "known_as": ["Anna"]}
    BOOKS = ("one", "two")

    def setUp(self):
        super().setUp()
        self.shared = {"reader": {"name": "Reader", "config": BASS}}
        self.write_pools({"anna": self.MEMBER}, self.shared)
        self.write_book({}, ["ANNA"])
        for name in self.BOOKS:
            self.save_book(name, {}, ["ANNA"])

    def match_all(self):
        return (self.get_answer("POST", "/api/voice_library/match", name="series"),
                self.get_answer("POST", "/api/voice_library/match_bulk", name="series", script_names=[*self.BOOKS]))

    def apply_open(self, match, key="anna", **body):
        return self.send("POST", "/api/voice_library/apply", cast="series", mapping={"ANNA": key}, book_token=match["book_token"], **body)

    def apply_saved(self, key="anna", names=BOOKS, **body):
        return self.get_answer("POST", "/api/voice_library/apply_bulk", cast="series", mapping={"ANNA": key}, script_names=[*names], **body)["results"]

    def test_a_change_of_the_library_after_the_match_is_refused_everywhere(self):
        """Another tab changes what a reviewed key means. Nothing is saved, and a new match works again."""
        other = {"name": "Ben", "config": BASS}
        for label, key, members, shared in (
                ("another voice", "anna", {"anna": {**self.MEMBER, "config": BASS}}, self.shared),
                ("another name", "anna", {"anna": {**self.MEMBER, "name": "Hanna"}}, self.shared),
                ("one more member", "anna", {"anna": self.MEMBER, "ben": other}, self.shared),
                ("the member is gone, and a shared voice has its key", "anna", {}, {**self.shared, "anna": other}),
                ("the same voice is in the shared pool now", "anna", {}, {**self.shared, "anna": self.MEMBER}),
                ("a member hides the shared voice", "reader", {"anna": self.MEMBER, "reader": other}, self.shared),
                ("another shared voice", "reader", {"anna": self.MEMBER}, {"reader": {"name": "Reader", "config": TENOR}}),
                ("a damaged member", "anna", {"anna": self.MEMBER, "ben": 5}, self.shared)):
            with self.subTest(label):
                self.write_pools({"anna": self.MEMBER}, self.shared)
                self.config.write_text("{}", encoding="utf-8")
                before = [self.config.read_bytes(), *(self.save_book(name, {}, ["ANNA"]) for name in self.BOOKS)]
                match, bulk = self.match_all()
                self.assertRegex(match["library_token"], r"\A[0-9a-f]{64}\Z")
                self.assertEqual(match["library_token"], bulk["library_token"])
                self.write_pools(members, shared)
                library = self.library.read_bytes()
                reply = self.apply_open(match, key, library_token=match["library_token"])
                self.assertEqual((409, {"detail": english(STALE), "message_key": STALE}), (reply.status_code, reply.json()))
                for tokens in ({"library_token": bulk["library_token"]}, {"book_tokens": bulk["book_tokens"]},
                               {"library_token": bulk["library_token"], "book_tokens": bulk["book_tokens"]}):
                    for name, result in zip(self.BOOKS, self.apply_saved(key, **tokens), strict=True):
                        self.assert_row_refused({"message_values": {}, **result}, name, STALE)
                self.assertEqual(before, [self.config.read_bytes(), *(self.saved_file(name).read_bytes() for name in self.BOOKS)])
                self.assertEqual(library, self.library.read_bytes())
                match, bulk = self.match_all()
                self.assertEqual(200, self.apply_open(match, key, library_token=match["library_token"]).status_code)
                self.assertEqual([["ANNA"]] * 2, [result["applied"] for result in self.apply_saved(
                    key, library_token=bulk["library_token"], book_tokens=bulk["book_tokens"])])

    def test_a_change_that_no_reviewed_voice_can_see_keeps_the_review(self):
        """A favorite, another cast, the order of the members and a label that an apply remembers change no voice of this cast."""
        ben = {"name": "Ben", "config": BASS}
        self.write_pools({"anna": self.MEMBER, "ben": ben}, self.shared)
        match, bulk = self.match_all()
        self.library.write_text(json.dumps({"favorites": ["x"], "shared": self.shared, "casts": {
            "third": {"members": {"ben": 5}}, "series": {"members": {"ben": ben, "anna": {**self.MEMBER, "known_as": ["Anna", "ANNIE"]}}}}}),
            encoding="utf-8")
        self.assertEqual(match["library_token"], self.match_all()[0]["library_token"])
        for _ in range(2):  # the first apply remembers a label
            self.assertEqual(200, self.apply_open(match, library_token=match["library_token"]).status_code)
            results = self.apply_saved(library_token=bulk["library_token"], book_tokens=bulk["book_tokens"])
            self.assertEqual([["ANNA"]] * 2, [result["applied"] for result in results])

    def test_a_request_without_a_token_works_as_before(self):
        match, _ = self.match_all()
        self.write_pools({"anna": {**self.MEMBER, "config": BASS}}, self.shared)
        for body in ({}, {"library_token": None}):
            with self.subTest(body=body):
                self.assertEqual(200, self.apply_open(match, **body).status_code)
                self.assertEqual([["ANNA"]] * 2, [result["applied"] for result in self.apply_saved(**body)])
        self.assertEqual(BASS, {key: self.read_voices()["ANNA"].get(key) for key in BASS})
        for path, body in (("apply", {"book_token": match["book_token"]}), ("apply_bulk", {"script_names": ["one"]})):
            reply = self.send("POST", f"/api/voice_library/{path}", cast="series", mapping={"ANNA": "anna"}, library_token="new", **body)
            self.assertEqual(422, reply.status_code, reply.text)

    def test_a_change_during_a_bulk_apply_stops_the_books_that_follow(self):
        """The library is read again for each book, so the second book sees the change."""
        _, bulk = self.match_all()
        apply = voice_library._apply_cast_to_config_file

        def apply_then_change(*args, **kwargs):
            result = apply(*args, **kwargs)
            self.write_pools({"anna": {**self.MEMBER, "config": BASS}}, self.shared)
            return result
        before = self.saved_file("two").read_bytes()
        self.replace(voice_library, _apply_cast_to_config_file=apply_then_change)
        one, two = self.apply_saved(library_token=bulk["library_token"])
        self.assertEqual(["ANNA"], one["applied"])
        self.assert_row_refused({"message_values": {}, **two}, "two", STALE)
        self.assertEqual(before, self.saved_file("two").read_bytes())

    def test_a_cast_without_a_list_of_members_can_still_be_matched(self):
        self.library.write_text(json.dumps({"shared": self.shared, "favorites": [], "casts": {"series": {}}}), encoding="utf-8")
        match, bulk = self.match_all()
        self.assertEqual(match["library_token"], bulk["library_token"])
        self.assertEqual(200, self.apply_open(match, "reader", library_token=match["library_token"]).status_code)

    def test_a_library_with_damaged_text_still_has_a_token(self):
        self.library.write_text('{"shared": {"x": {"name": "\\ud800", "config": {"speed": NaN}}}, "favorites": [], '
                                '"casts": {"series": {"members": {"anna": {"name": "Anna", "config": {}}, "ben": 5}}}}', encoding="utf-8")
        token = voice_library._get_library_token(voice_library._load_voice_library(), "series")
        self.assertRegex(token, r"\A[0-9a-f]{64}\Z")

    def test_the_page_sends_the_token_of_the_review_and_shows_the_refusal(self):
        code = r"""
const assert = require('node:assert/strict');
const {setup, settle} = require(process.argv[1]);
(async () => {
    const f = setup();
    for (const token of ['a'.repeat(64), undefined]) {
        const opened = f.ui.openCastApply();
        f.requests.at(-1).resolve({book_token: 'reviewed', ...(token && {library_token: token}), warnings: [],
            proposals: [{character: 'Hero', line_count: 2, match: {key: 'CastAVoice', name: 'CastA', source: 'cast', score: 1, exact: true}}]});
        await opened;
        const done = f.submit(), request = f.requests.at(-1);
        assert.equal(request.path, '/api/voice_library/apply');
        assert.deepEqual(request.body, {cast: 'CastA', mapping: request.body.mapping, book_token: 'reviewed', ...(token && {library_token: token})});
        request.reject(Error('Reopen Apply cast'));
        await done;
        assert.match(f.snapshot()[1], /Reopen Apply cast/);
    }
})().catch(error => { console.error(error); process.exitCode = 1; });
"""
        page = subprocess.run(["node", "-e", code, str(PAGE), str(build_frontend_js_dir() / "app-core.js")],
                              capture_output=True, text=True, encoding="utf-8", timeout=30)
        self.assertEqual(0, page.returncode, page.stderr)


class CastingPageTests(LibraryCase):
    """The Casting page has its own review of a saved cast (#4744)."""
    def run_casting(self, code):
        root = Path(__file__).resolve().parents[2]
        page = subprocess.run(["node", "-", str(root)], input=CASTING_PAGE + "(async () => {" + code
                              + "})().catch(error => { console.error(error); process.exitCode = 1; });",
                              capture_output=True, text=True, encoding="utf-8", timeout=30)
        self.assertEqual(0, page.returncode, page.stderr)

    def test_the_page_sends_the_token_of_its_review(self):
        self.run_casting(r"""
for (const token of ['b'.repeat(64), undefined]) {
    const env = await open(token ? {library_token: token, choices} : {});
    await env.apply();
    assert.deepEqual(env.bodies(), [body(token)]);
    assert.match(env.panel.textContent, /Applied 1 voice\./);
}
""")

    def test_the_page_offers_the_voices_of_the_match_and_not_of_an_earlier_list(self):
        """The page reads the library before it asks for the match, so only the choices of the match belong to the token."""
        self.run_casting(r"""
const names = env => env.panel.querySelector('select').querySelectorAll('option').map(option => [option.value ?? option.attrs.value, option.textContent]);
assert.deepEqual(names(await open({choices})).slice(1), [['abel', 'New Abel'], ['reader', 'Reader']]);
assert.deepEqual(names(await open({choices: []})).slice(1), []);
assert.deepEqual(names(await open()).slice(1), [['abel', 'ABEL']]);
""")

    def test_a_changed_library_closes_the_review_and_a_new_one_works(self):
        self.run_casting(r"""
const message = 'The cast or book changed. Reopen Apply cast before submitting these matches.';
const panelMessage = 'The cast or book changed. Select Review saved cast for active book again before submitting these matches.';
const [old, fresh] = ['b'.repeat(64), 'c'.repeat(64)];
const env = await open([{library_token: old}, {library_token: fresh}], async (page, sent) => {
    if (sent.library_token === old) { await refuse(message, 'safety.voice.cast_changed_apply')(); }
    return {count: 1, warnings: []};
});
await env.apply();
assert.equal(env.panel.textContent, panelMessage);
assert.deepEqual([env.panel.querySelectorAll('button').length, env.panel.querySelectorAll('select').length], [0, 0]);
assert.deepEqual(env.errors, [['Apply collection', message]]);
await env.review(); await env.apply();
assert.deepEqual(env.bodies(), [body(old), body(fresh)]);
assert.match(env.panel.textContent, /Applied 1 voice\./);
assert.equal(env.errors.length, 1);
""")

    def test_another_failure_keeps_the_review(self):
        self.run_casting(r"""
for (const key of [undefined, 'error.voice.library_busy']) {
    const env = await open({}, refuse('Busy.', key));
    const review = env.panel.children[0], button = env.panel.querySelector('button');
    await env.apply();
    assert.deepEqual(env.errors, [['Apply collection', 'Busy.']]);
    assert.equal(env.panel.children[0], review);
    assert.equal(button.disabled, false);
}
""")

    def test_a_refusal_after_the_user_left_does_not_touch_the_newer_view(self):
        self.run_casting(r"""
const env = await open({}, async page => {
    page.get('collection').value = ''; page.get('collection').dispatchEvent({type: 'change'});
    page.panel.textContent = 'Newer view';
    await refuse('Changed.', 'safety.voice.cast_changed_apply')();
});
await env.apply();
assert.equal(env.panel.textContent, 'Newer view');
assert.deepEqual(env.errors, [['Apply collection', 'Changed.']]);
""")

    def test_the_server_refuses_what_the_page_sends_after_a_change_in_another_tab(self):
        """The real answer of match goes to the real page, and the real request of the page goes back to the server."""
        self.write_pools({"anna": {"name": "Anna", "config": TENOR}})
        self.write_book({}, ["ANNA"])
        match = self.get_answer("POST", "/api/voice_library/match", name="series")
        sent = run_page("ja", match=match, apply={"count": 1, "warnings": []})["sent"]
        [request] = [item[1] for item in sent if item[0] == "/api/voice_library/apply"]
        self.write_pools({"anna": {"name": "Anna", "config": BASS}})
        before = self.config.read_bytes()
        reply = self.send("POST", "/api/voice_library/apply", **request)
        self.assertEqual((409, STALE), (reply.status_code, reply.json().get("message_key")))
        self.assertEqual(before, self.config.read_bytes())
        self.write_pools({"anna": {"name": "Anna", "config": TENOR}})
        self.assertEqual(200, self.send("POST", "/api/voice_library/apply", **request).status_code)
