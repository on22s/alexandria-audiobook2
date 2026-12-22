"""Saving the Voices page keeps the finished audio of every voice that nobody edited (#3674).

The page sends every card with every save and shows some saved values in another form: a number seed
as text, a missing style as "". That alone must not reset a line. A real edit resets the lines of its
character, and so does a new design, which the persona program writes without touching the lines.
These tests run the real page code, routes, chunk store and persona program. All text is synthetic.
"""
import json
import socket
import subprocess
import threading
import time
import unittest

from tests.test_single_narrator_http_ui import CORE, VOICE, _NODE_HARNESS, _NODE_TAIL
from tests.test_support import create_test_api_server
from tests.test_voice_candidate_page_save import DESIGNED, LINES, MODELS, SUGGESTED, VoicesPageCase
from tests.test_voice_design_text_range import run_main, state_book
from tts import VOICE_RENDER_IDENTITY_FIELDS

DESIGNER = {"type": "clone", "ref_audio": "designed_voices/fern.wav", "ref_text": LINES[1], "description": "Soft alto."}
PRESET = {"type": "custom", "voice": "Ryan", "character_style": "", "seed": "-1"}
TRAINED = {"type": "lora", "adapter_id": "warm_tenor", "adapter_path": "lora_models/warm_tenor", "seed": 7}


class FinishedBookCase(VoicesPageCase):
    rewrites = False

    def open_finished_book(self, voice_config):
        """Every card of `voice_config` in its stored form, and every line rendered."""
        self.speaker = next(iter(voice_config))
        self.open_book(voice_config, list(voice_config)[1:])
        (self.root / "chunks.json").unlink(missing_ok=True)
        self.finish_lines()

    def finish_lines(self):
        from routers import voices
        rows = voices.project_manager.load_chunks()
        for index, row in enumerate(rows):
            audio = self.root / "voicelines" / f"{index}.mp3"
            audio.parent.mkdir(exist_ok=True)
            audio.write_bytes(b"synthetic audio")
            row.update(status="done", audio_path=f"voicelines/{index}.mp3")
        voices.project_manager.save_chunks(rows)

    def get_reset_speakers(self):
        rows = json.loads((self.root / "chunks.json").read_text())
        rows = rows["chunks"] if isinstance(rows, dict) else rows
        self.assertTrue(rows)
        for row in rows:
            self.assertIn((row["status"], bool(row["audio_path"])), {("done", True), ("pending", False)})
        return {row["speaker"] for row in rows if row["status"] == "pending"}

    def get_voices(self):
        """What `tts.get_voice_render_identity` compares, for every card and state."""
        saved = json.loads((self.root / "voice_config.json").read_text())
        cards = {(name, key): card for name, entry in saved.items()
                 for key, card in (("", entry), *entry.get("versions", {}).items())}
        return {key: {field: card.get(field, "no such key") for field in VOICE_RENDER_IDENTITY_FIELDS}
                for key, card in cards.items()}


class UneditedVoiceTests(FinishedBookCase):
    def test_no_stored_form_loses_its_audio(self):
        cards = {
            "PERSONA": DESIGNED,
            "DESIGNER": DESIGNER,
            "BROKEN": {**DESIGNED, "ref_text": "The tide is late.\nWe wait."},
            "DESCRIBED": {"type": "design", "description": "Bright, quick voice.", "seed": 7},
            "BROKEN DESIGN": {"type": "design", "description": "Bright,\r\nquick voice."},
            "TRAINED": TRAINED,
            "SUGGESTED": SUGGESTED,
            "PRESET": {"type": "custom", "voice": "Ryan", "seed": 7},
            "UNTYPED": {"voice": "Serena"},
            "OLD PRESET": {"type": "custom", "voice": "Ryan", "default_style": "Warm"},
            "OLD CLONE": {**DESIGNER, "default_style": "Warm"},
            "EMPTY": {**PRESET, "character_style": None, "default_style": None, "ref_audio": None, "members": None},
            "SWITCHED": {**DESIGNED, "voice": "Ryan", "adapter_id": "warm_tenor", "adapter_path": "lora_models/warm_tenor"},
            "FRACTION": {**DESIGNED, "seed": 7.5},  # the save route takes no such seed, so the page can't send it
            "CROWD": {"type": "ensemble", "members": ["PRESET", "PERSONA", "PRESET"], "seed": 7},  # not as the page lists them
            "ALIAS": {**PRESET, "seed": 7, "alias_of": "PERSONA"},
            "OLD ALIAS": {**PRESET, "seed": 7, "alias": "PERSONA"},
            "STYLED": {**DESIGNED, "style_timeline": [{"from_index": 0, "character_style": "Hushed"}]},
            "AGED": {**DESIGNED, "versions": {"storm": DESIGNER}, "version_timeline": [{"from_index": 0, "version_id": "storm"}]},
            "MARA": PRESET,
        }
        self.open_finished_book(cards)
        saved = self.get_voices()
        self.save_page({}, {})  # twice from one open page, then from a page that loaded the result
        self.save_page()
        self.assertEqual(saved, self.get_voices())
        self.assertEqual(set(), self.get_reset_speakers())
        self.save_page({"MARA": {"voice-select": "Serena"}})
        self.assertEqual({**saved, ("MARA", ""): {**saved["MARA", ""], "voice": "Serena"}}, self.get_voices())
        self.assertEqual({"MARA"}, self.get_reset_speakers())

    def test_states_keep_their_audio(self):
        self.speaker = "ARTHUR"
        targets, saved = state_book(self.root)
        first, second = (target["version_id"] for target in targets)
        saved["NARRATOR"] = PRESET
        saved["ARTHUR"]["version_timeline"] = [{"from_index": target["from_entry"], "version_id": target["version_id"]}
                                               for target in targets]
        states = saved["ARTHUR"]["versions"]
        states[first] = {**SUGGESTED, **{key: states[first][key] for key in ("age_group", "persona_state")}, "default_style": "Warm"}
        states[second] |= {"type": "design", "description": "Bright,\nquick voice.", "seed": 7, "ref_audio": None}
        (self.root / "voice_config.json").write_text(json.dumps(saved))
        self.finish_lines()
        before = self.get_voices()
        self.save_page({}, {"NARRATOR": {"voice-ready": ["on"]}})
        self.assertEqual(before, self.get_voices())
        self.assertEqual(set(), self.get_reset_speakers())
        self.save_page({second: {"voice-seed": "8"}})
        after = self.get_voices()
        self.assertEqual((before["ARTHUR", first], "8"), (after["ARTHUR", first], after["ARTHUR", second]["seed"]))
        rows = json.loads((self.root / "chunks.json").read_text())
        reset = {" ".join(row["text"].split()[2:3]) for row in rows if row["status"] == "pending"}
        self.assertEqual({"adult"}, reset)
        for voice_type, boxes in (("custom", {"voice", "character_style"}), ("design", {"description"})):
            self.save_page({first: {"voice-type": voice_type}})
            state = json.loads((self.root / "voice_config.json").read_text())["ARTHUR"]["versions"][first]
            self.assertEqual({"type", "seed", "description", *boxes}, set(VOICE_RENDER_IDENTITY_FIELDS) & set(state))

    def test_a_design_of_another_character_keeps_finished_audio(self):
        self.open_finished_book({"ALICE": DESIGNED, "BOB": {**DESIGNED, "ref_audio": "designed_voices/persona/b/preview.wav"}})
        voice = self.get_voices()["BOB", ""]
        self.save_page()  # the Design button saves the page first
        self.design(LINES[2])
        self.save_page()
        self.save_page({"ALICE": {"voice-type": "custom"}})
        self.assertEqual(voice, self.get_voices()["BOB", ""])
        self.assertEqual({"ALICE"}, self.get_reset_speakers())

    def test_persona_text_is_saved_and_is_not_a_voice(self):
        self.open_finished_book({"ALICE": DESIGNED, "BOB": PRESET})
        self.save_page({"ALICE": {"persona-description": "Low, slow voice."}})
        self.assertEqual({**DESIGNED, "description": "Low, slow voice."}["description"], self.get_card()["description"])
        self.assertIs(int, type(self.get_card()["seed"]))
        self.assertEqual(set(), self.get_reset_speakers())


class EditedVoiceTests(FinishedBookCase):
    def test_an_edit_of_each_compared_field_resets_that_character(self):
        self.open_finished_book({
            "CLONE": DESIGNED, "PRESET": {"type": "custom", "voice": "Ryan", "seed": 7}, "TRAINED": TRAINED, "SUGGESTED": SUGGESTED,
            "DESCRIBED": {"type": "design", "description": "Bright, quick voice.", "seed": 7},
            "CROWD": {"type": "ensemble", "members": ["ONE", "TWO"], "seed": 7}, "ONE": PRESET, "TWO": PRESET})
        for speaker, box, value, saved in (
                ("CLONE", "ref-audio", "clone_voices/b.wav", {"ref_audio": "clone_voices/b.wav"}),
                ("CLONE", "ref-text", LINES[2], {"ref_text": LINES[2]}),
                ("PRESET", "voice-select", "Serena", {"voice": "Serena"}),
                ("PRESET", "character-style", "Hushed", {"character_style": "Hushed"}),
                ("TRAINED", "lora-adapter-select", "dark_alto", {"adapter_id": "dark_alto", "adapter_path": "lora_models/dark_alto"}),
                ("TRAINED", "lora-character-style", "Hushed", {"character_style": "Hushed"}),
                ("SUGGESTED", "builtin-lora-style", "Hushed", {"character_style": "Hushed"}),
                ("DESCRIBED", "design-description", "Low, slow voice.", {"description": "Low, slow voice."}),
                ("CROWD", "ensemble-member", ["TWO"], {"members": ["TWO"]}),
                ("CLONE", "voice-type", "custom", {"type": "custom", "voice": "Aiden"})):
            with self.subTest(speaker=speaker, box=box):
                self.save_page({speaker: {box: value}})
                self.assertEqual(saved, {key: self.get_card(speaker)[key] for key in saved})
                self.assertEqual({speaker}, self.get_reset_speakers())
                self.finish_lines()
                self.save_page({}, {})
                self.assertEqual(set(), self.get_reset_speakers())

    def test_an_edit_that_was_saved_and_taken_back_is_saved_again(self):
        self.open_finished_book({"ALICE": DESIGNED, "BOB": {"type": "custom", "voice": "Ryan", "seed": 7}})
        self.save_page({"ALICE": {"ref-text": LINES[2]}, "BOB": {"voice-select": "Serena"}},
                       {"ALICE": {"ref-text": LINES[0]}, "BOB": {"voice-select": "Ryan"}})
        self.assertEqual((LINES[0], "Ryan"), (self.get_card()["ref_text"], self.get_card("BOB")["voice"]))

    def test_a_value_that_cannot_be_rendered_or_shown_is_still_repaired(self):
        self.open_finished_book({
            "NO SEED": {**DESIGNED, "seed": None}, "BLANK SEED": {**DESIGNED, "seed": ""}, "SPACED SEED": {**DESIGNED, "seed": " 7 "},
            "NO PATH": {**TRAINED, "adapter_path": None}, "NO NAME": {"type": "custom", "seed": 7},
            "CROWD": {"type": "ensemble", "members": ["NO NAME", "GONE"], "seed": 7},
            "ONE": PRESET, "TWO": PRESET, "ONE and TWO": {"type": "ensemble", "members": 7, "seed": 7}})  # the page suggests both
        self.save_page()
        saved = self.get_voices()
        self.assertEqual(["-1", "-1", "7"], [saved[name, ""]["seed"] for name in ("NO SEED", "BLANK SEED", "SPACED SEED")])
        self.assertEqual(("lora_models/warm_tenor", "Aiden", ["NO NAME"], ["ONE", "TWO"]),
                         (saved["NO PATH", ""]["adapter_path"], saved["NO NAME", ""]["voice"],
                          saved["CROWD", ""]["members"], saved["ONE and TWO", ""]["members"]))


# The cards that loadVoices() draws, read back for clones too. `job` is one persona run that the page
# watches: `run` is what happens on the server between its first status and its last.
TAB = r'''
const stored=JSON.parse(process.argv[5]);
context.window.localStorage={length:0,key:()=>null,getItem:key=>{if(stored.blocked){throw Error('blocked');}return stored[key]??null;},
 setItem(key,value){if(stored.blocked||stored.full){throw Error('refused');}stored[key]=value;},removeItem(key){delete stored[key];}};
let drawn='',cards=[];
document.querySelectorAll=selector=>{
 const html=elements['voices-list'].innerHTML;
 if(selector!=='.voice-card'){return [];}
 if(html!==drawn){
  drawn=html;
  const markup=html.split('<div class="card voice-card').slice(1);
  cards=parseCards(html).map((card,index)=>{
   const query=card.querySelector,read=pattern=>({value:(markup[index].match(pattern)||[])[1]||''});
   const boxes={'.ref-text':read(/form-control ref-text[^>]*value="([^"]*)"/),'.ref-audio':read(/form-control ref-audio[^>]*value="([^"]*)"/),
    '.persona-description':read(/persona-description[^>]*>([^<]*)</)};
   card.querySelector=selector=>boxes[selector]||query(selector);
   return card;
  });
 }
 return cards;
};
for(const id of ['persona-refresh-status','persona-refresh-retry','voices-logs','persona-status']){elements[id]=makeElement(id);}
let poll;
Object.assign(context,{_startPolling:(key,fetchStatus,options)=>{poll=options;},claimTaskStart(){},releaseTaskStart(){},createTaskLogRenderer:()=>()=>{},
 renderManualRequest(){},notifyJobDone(){},isTaskFailed:()=>false});
vm.runInContext(core.slice(core.indexOf('let personaVoiceRefreshRequest ='),core.indexOf('// --- Voices Tab ---')),context);
const load=async options=>{await vm.runInContext('loadVoices',context)(true,options);await vm.runInContext('flushVoiceSaves()',context);};
const save=async()=>{vm.runInContext('saveVoicesDebounced()',context);await vm.runInContext('flushVoiceSaves()',context);};
const edit=async(name,box,value)=>{document.querySelectorAll('.voice-card').find(card=>card.dataset.voice===name)._set(box,value);await save();};
const server=(name,body={})=>context.API.post('/test/'+name,body);
const reset=async()=>(await server('reset')).speakers;
const watch=()=>{vm.runInContext('pollPersonaStatus()',context);poll.onTick({running:true,logs:[]});};
const job=async(...run)=>{
 watch();
 for(const [name,body] of run){await server(name,body);poll.onTick({running:true,logs:[]});}
 poll.onTick({running:false,logs:[]});
 await poll.onDone({running:false,logs:[]});await vm.runInContext('flushVoiceSaves()',context);
};
'''
KEY = "alexandria.voices-before-persona.v1"


class NewDesignTests(FinishedBookCase):
    """The persona program replaces a voice and keeps the lines that the old one spoke. The page resets
    them once, as soon as it has drawn the new voice, and keeps the lines that are rendered after that."""
    CARDS = {"ALICE": DESIGNED, "BOB": {"type": "custom", "voice": "Ryan", "character_style": "", "seed": 7},
             "CARA": {**DESIGNED, "ref_audio": "designed_voices/persona/b/preview.wav"}}

    def setUp(self):
        super().setUp()
        self.saves = 0
        for path in ("/api/voice_design/list", "/api/clone_voices/list", "/api/lora/models"):
            self.app.get(path)(lambda: [])
        self.app.post("/test/design")(self.design_line)
        self.app.post("/test/render")(self.finish_lines)
        self.app.post("/test/saves")(lambda: {"count": self.saves})
        self.app.post("/test/reset")(lambda: {"speakers": sorted(self.get_reset_speakers())})

        @self.app.middleware("http")
        async def count_saves(request, call_next):
            self.saves += request.url.path == "/api/voice_config/save"
            return await call_next(request)

        sock = socket.socket()
        sock.bind(("127.0.0.1", 0))
        self.url = f"http://127.0.0.1:{sock.getsockname()[1]}"
        server = create_test_api_server(self.app)
        thread = threading.Thread(target=lambda: server.run(sockets=[sock]), daemon=True)
        thread.start()

        def stop():
            server.should_exit = True
            thread.join(5)
            sock.close()
            self.assertFalse(thread.is_alive())
        self.addCleanup(stop)
        deadline = time.monotonic() + 5
        while not server.started and time.monotonic() < deadline:
            time.sleep(0.01)
        self.assertTrue(server.started)
        self.open_finished_book(self.CARDS)

    def design_line(self, body: dict):
        run_main(str(self.root), ["--speaker", body.get("speaker", "ALICE"), f"--ref-text={LINES[body['line']]}"], engine=self.engine)

    def open_tab(self, scenario, stored=None):
        """Run one tab from its opening to its closing. -> the old voices that the browser still remembers."""
        result = subprocess.run(
            ["node", "-e", _NODE_HARNESS + TAB + scenario + "\nconsole.log(JSON.stringify(stored));" + _NODE_TAIL,
             str(CORE), str(VOICE), self.url, str(self.root / "voice_config.json"), json.dumps(stored or {})],
            capture_output=True, text=True, encoding="utf-8", timeout=60)
        self.assertEqual(0, result.returncode, result.stdout + result.stderr)
        left, summary = map(json.loads, result.stdout.strip().splitlines()[-2:])
        self.assertEqual(([], False), (summary["actionErrors"], summary["dirty"]))
        return {KEY: left[KEY]} if KEY in left else {}

    def test_an_open_page_resets_old_lines_once_per_design(self):
        for stored in ({}, {"blocked": True}, {"full": True}):
            with self.subTest(stored=stored):
                self.saves = 0
                self.open_finished_book(self.CARDS)
                self.open_tab(r'''
await load();
await job(['design',{line:1}]);
assert.deepStrictEqual(await reset(),['ALICE'],'the old voice spoke these lines');
await server('render');
await load();
assert.strictEqual((await server('saves')).count,1,'the new voice is saved once');
await edit('BOB','.character-style','Hushed');
assert.deepStrictEqual(await reset(),['BOB'],'the new voice spoke the lines of ALICE');
await server('render');
await job(['design',{line:2}],['design',{line:0,speaker:'CARA'}]);
assert.deepStrictEqual(await reset(),['ALICE','CARA']);
''', stored)

    def test_a_page_closed_during_the_run_resets_them_when_it_opens_again(self):
        left = self.open_tab("await load();watch();")
        self.assertIn(KEY, left)
        self.design(LINES[1])
        # A task guide reads the page and saves nothing, so the old voices stay remembered.
        left = self.open_tab("await load({skipDefaultSave:true});assert.deepStrictEqual(await reset(),[]);", left)
        self.assertIn(KEY, left)
        left = self.open_tab(r'''
watch();  // the run is still going, and its status arrives before the cards are drawn
await load();
assert.deepStrictEqual(await reset(),['ALICE']);
await server('render');
await edit('BOB','.character-style','Hushed');
assert.deepStrictEqual(await reset(),['BOB']);
''', left)
        self.assertEqual({}, left)

    def test_a_page_opened_during_the_run(self):
        """The first status can arrive before any card is drawn, and a task guide draws the new voice before the run ends."""
        self.open_tab(r'''
watch();
await load();
poll.onTick({running:true,logs:[]});
await server('design',{line:1});
await load({skipDefaultSave:true});
await job();
assert.deepStrictEqual(await reset(),['ALICE']);
''')
        self.assertEqual(1, self.saves)

    def test_a_run_that_changes_no_voice_saves_nothing(self):
        self.open_tab("await load();await job();await load();assert.deepStrictEqual(await reset(),[]);")
        self.assertEqual(0, self.saves)

    def test_voices_of_another_book_or_a_damaged_record_reset_nothing(self):
        left = self.open_tab("await load();watch();")
        self.open_finished_book({"ALICE": {**DESIGNED, "seed": 9}, "BOB": PRESET, "DANA": PRESET})
        for stored in (left, {KEY: "{"}, {KEY: "null"}, {KEY: "7"}):
            with self.subTest(stored=stored):
                self.assertEqual({}, self.open_tab("await load();assert.deepStrictEqual(await reset(),[]);", stored))
        self.assertEqual(0, self.saves)


if __name__ == "__main__":
    unittest.main()
