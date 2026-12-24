"""A batch from the Preparer page runs every book with the settings of a single start (#3963).

The page is the real index.html and app-workbench.js, the server is the real route. Only the Preparer is a stand-in.
"""
from contextlib import ExitStack
from html.parser import HTMLParser
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile
import unittest
from unittest.mock import patch

import alexandria_zip_publication as publication
import core
from routers import preparer
from tests import test_preparer_batch_uploads as batch_uploads
from tests.test_preparer_kept_work import KeptWorkCase

STATIC = Path(__file__).resolve().parent.parent / "static"
NO_MODEL = "Enter the path of the primary GGUF model under Advanced. The Preparer needs it for every book."
# These belong to one book. Everything else of a single start must also hold for a batch.
ONE_BOOK = {"audio_filename", "output_filename", "source_filename", "source_threshold", "keep_unaligned",
            "source_start", "source_start_text", "no_auto_anchor"}
SETTINGS = {"model": "model.gguf", "enrich_with_llm": True, "llm_model_path": "llm.gguf", "hf_token": "token",
            "enrich_speaker_attribution": True, "enrich_emotional_tone": True}
# Another value for each setting. A new setting needs a line here, and it must change the start of every book.
CHANGED = {
    "lang": "ja", "min_confidence": 0.5, "min_snr": 10, "audio_channel": "left", "model": "other.gguf",
    "fallback_model": "small.gguf", "chunk_size": 7.5, "min_chunk_duration": 3.0, "batch_size": 3, "resume": True,
    "force": True, "enrich_with_llm": False, "allow_cpu_fallback": True, "llm_model_path": "other-llm.gguf",
    "enrich_speaker_attribution": False, "enrich_narration_style": True, "enrich_emotional_tone": False,
    "diarize": True, "auto_detect_speakers": True, "hf_token": "other token"}


class RouteCase(unittest.TestCase):
    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        self.root = Path(stack.enter_context(tempfile.TemporaryDirectory()))
        api = batch_uploads.PreparerBatchUploadTests().setup_api(self.root, stack)
        self.client, self.uploads, _, self.state, self.claim, _ = api
        self.state["preparer"] = {"running": False, "cancel": False, "logs": []}
        self.runs, self.exit_codes = [], {}
        for name, value in (("BASE_DIR", str(self.root / "app")), ("ROOT_DIR", str(self.root)),
                            ("_stream_subprocess_to_logs", self.run_book)):
            stack.enter_context(patch.object(preparer, name, value))
        self.stack = stack

    def run_book(self, command, _folder, _state, *, env=None, **_options):
        """Stand in for the Preparer. Keep what the server starts, and the audio that the Preparer would read."""
        audio = command[command.index("--audio") + 1]
        self.runs.append(([os.path.basename(part) if os.path.isabs(part) else part for part in command[3:]],
                          (env or {}).get("HF_TOKEN"), Path(audio).read_bytes()))
        return self.exit_codes.get(os.path.basename(audio), 0), []

    def post_single(self, name, settings):
        config = {**settings, "audio_filename": name, "output_filename": Path(name).stem + ".zip"}
        return self.client.post("/api/preparer/start", data={"config_json": json.dumps(config)},
                                files={"audio_file": (name, name.encode(), "audio/wav")})

    def post_batch(self, names, settings, uploads=None):
        tasks = [{"audio_filename": name, "output_filename": Path(name).stem + ".zip"} for name in names]
        return self.client.post("/api/preparer/batch/upload_start",
                                data={"config_json": json.dumps({**settings, "tasks": tasks})},
                                files=[("audio_files", (name, name.encode(), "audio/wav")) for name in uploads or names])

    def get_runs(self, names, settings, *, batch):
        self.runs.clear()
        for answer in ([self.post_batch(names, settings)] if batch else
                       [self.post_single(name, settings) for name in names]):
            self.assertEqual(200, answer.status_code, answer.text)
        return list(self.runs)


class PreparerBatchRouteTests(RouteCase):
    def test_every_book_gets_the_complete_command(self):
        names = ["one.wav", "two.wav"]
        settings = {**SETTINGS, **CHANGED, "enrich_with_llm": True, "enrich_emotional_tone": True, "resume": False,
                    "diarize": False}
        expected = [
            (["--audio", f"{name}.wav", "--output", f"{name}.zip", "--lang", "ja", "--min-confidence", "0.5",
              "--min-snr", "10", "--chunk-size", "7.5", "--min-chunk-duration", "3.0", "--batch-size", "3",
              "--audio-channel", "left", "--force", "--model", "other.gguf", "--fallback-model", "small.gguf",
              "--enrich-with-llm", "--allow-cpu-fallback", "--llm-model-path", "other-llm.gguf",
              "--enrich-narration-style", "--enrich-emotional-tone", "--auto-detect-speakers"],
             "other token", f"{name}.wav".encode()) for name in ("one", "two")]
        self.assertEqual(expected, self.get_runs(names, settings, batch=True))
        self.assertEqual(expected, self.get_runs(names, settings, batch=False))
        self.assertEqual(["done", "done"], [task["status"] for task in self.state["batch_preparer"]["tasks"]])

    def test_a_new_setting_of_a_single_start_must_also_reach_a_batch(self):
        single, batch = (set(model.model_fields) for model in (preparer.PreparerConfig, preparer.BatchPreparerRequest))
        self.assertEqual(ONE_BOOK, single - batch, "A batch does not know this setting of a single start")
        self.assertEqual({"tasks"}, batch - single)
        self.assertEqual(batch - {"tasks", "skip_annotation"}, set(CHANGED), "Give the new setting another value above")
        # A task has its own channel, so that this one is only the fallback for clients without a channel per book.
        self.stack.enter_context(patch.object(preparer, "_has_unfinished_work", return_value=True))
        plain = self.get_runs(["one.wav"], SETTINGS, batch=True)
        self.assertEqual(plain, self.get_runs(["one.wav"], SETTINGS, batch=False))
        for name, value in CHANGED.items():
            with self.subTest(setting=name):
                changed = self.get_runs(["one.wav"], {**SETTINGS, name: value}, batch=True)
                self.assertNotEqual(plain, changed, "The Preparer never sees this setting")
                self.assertEqual(changed, self.get_runs(["one.wav"], {**SETTINGS, name: value}, batch=False))

    def test_without_a_model_nothing_is_uploaded_or_started(self):
        save = self.stack.enter_context(patch.object(preparer, "_save_upload_limited"))
        for settings in ({}, {"model": None}, {"model": ""}, {"model": "  "}):
            tasks = {"tasks": [{"audio_filename": "one.wav", "output_filename": "one.zip"}]}
            answers = (self.post_single("one.wav", settings), self.post_batch(["one.wav"], settings),
                       self.client.post("/api/preparer/batch/start", json={**settings, **tasks}))
            for answer in answers:
                with self.subTest(settings=settings, url=str(answer.url)):
                    self.assertEqual((400, NO_MODEL), (answer.status_code, answer.json()["detail"]))
        with self.assertRaises(core.AppError) as refused:
            preparer.ensure_preparer_settings(preparer.PreparerSettings())
        self.assertEqual("error.preparer.missing_model", refused.exception.message_key)
        save.assert_not_called()
        self.claim.assert_not_called()
        self.assertEqual(([], []), (self.runs, list(self.uploads.iterdir())))

    def test_a_batch_refuses_the_settings_that_a_single_start_refuses(self):
        self.stack.enter_context(patch.dict(os.environ, HF_TOKEN=""))
        for settings in ({"skip_annotation": True}, {"enrich_with_llm": True}, {"diarize": True},
                         {"enrich_with_llm": True, "llm_model_path": "llm.gguf"}):
            with self.subTest(settings=settings):
                single, batch = (self.post_single("one.wav", {"model": "model.gguf", **settings}),
                                 self.post_batch(["one.wav"], {"model": "model.gguf", **settings}))
                self.assertEqual((400, single.json()), (batch.status_code, batch.json()))
        self.assertEqual([], self.runs)

    def test_one_bad_book_does_not_stop_the_others_or_change_their_settings(self):
        self.exit_codes["two.wav"] = 2
        runs = self.get_runs(["one.wav", "two.wav", "three.wav"], SETTINGS, batch=True)
        self.assertEqual(["done", "failed", "done"], [task["status"] for task in self.state["batch_preparer"]["tasks"]])
        self.assertEqual(1, len({tuple(command[4:]) for command, _, _ in runs}))
        self.assertIn("--model", runs[-1][0])

    def test_a_new_batch_does_not_replace_a_dataset_of_several_volumes(self):
        """The volumes have other names than the dataset. Every page batch before #3963 failed, so nobody saw this."""
        outputs, parts = self.root / "outputs", ["vol01", "vol02"]

        def run(command, *arguments, **options):
            output = command[command.index("--output") + 1]
            names = [os.path.basename(output).replace(".zip", f"_{part}.zip") for part in parts]
            with publication.apply_zip_volume_set(output, names) as stage:
                for name in names:
                    (stage / name).write_bytes(name.encode())
            return self.run_book(command, *arguments, **options)

        def get_names(*books):
            return [command[3] for command, _, _ in self.get_runs(books, SETTINGS, batch=True)]

        self.stack.enter_context(patch.object(preparer, "_stream_subprocess_to_logs", run))
        # The Preparer refuses "one" at the end of its work if the volumes of "one_2" are there without a list for "one".
        self.assertEqual(["one_2.zip", "one_1.zip"], get_names("one_2.wav", "one.wav"))
        self.assertEqual(["two.zip"], get_names("two.wav"))
        parts[:] = ["Alice", "Bob"]
        self.assertEqual(["two_1.zip", "three.zip"], get_names("two.wav", "three.wav"))
        self.assertEqual(["three_1.zip"], get_names("three.wav"))
        self.assertEqual(12, len(list(outputs.glob("*.zip"))), "a finished dataset is gone")
        # The user takes a dataset away. Its name is free again.
        for path in [*outputs.glob("three_Alice.zip"), *outputs.glob("three_Bob.zip"), *outputs.glob("three_1*")]:
            path.unlink()
        self.assertEqual(["three.zip"], get_names("three.wav"))

    def test_a_dataset_without_a_volume_list_or_an_extension_is_not_replaced(self):
        outputs = self.root / "outputs"
        outputs.mkdir(exist_ok=True)

        def get_name(output):
            self.runs.clear()
            tasks = [{"audio_filename": "one.wav", "output_filename": output}]
            answer = self.client.post("/api/preparer/batch/upload_start",
                                      data={"config_json": json.dumps({**SETTINGS, "tasks": tasks})},
                                      files=[("audio_files", ("one.wav", b"one", "audio/wav"))])
            self.assertEqual(200, answer.status_code, answer.text)
            return self.runs[0][0][3]

        # Another dataset has a list of its own, so its name does not count.
        for name in ("old_SPEAKER_00.zip", "book_two.zip", "book_two.zip.volumes.json", "mine_vol01",
                     "bookshelf_vol01.zip"):
            (outputs / name).write_bytes(b"{}")
        self.assertEqual(["old_1.zip", "book.zip", "mine_1"], [get_name(name) for name in ("old.zip", "book.zip", "mine")])

    def test_a_stop_while_the_zips_are_published_does_not_lock_the_book(self):
        """The volumes that are already in place look like another dataset, and no name beside them can be published."""
        output, replace = self.root / "outputs/one.zip", os.replace
        output.parent.mkdir(exist_ok=True)

        def stop(source, target):
            replace(source, target)
            if "volumes-stage" in str(source):
                raise SystemExit

        names = ["one_vol01.zip", "one_vol02.zip"]
        with patch.object(os, "replace", stop), patch.object(publication, "_recover_publication", side_effect=SystemExit), \
                self.assertRaises(publication.ZipPublicationError):
            with publication.apply_zip_volume_set(output, names) as stage:
                for name in names:
                    (stage / name).write_bytes(b"half")
        self.assertTrue((output.parent / "one_vol01.zip").exists())
        self.assertEqual("one.zip", self.get_runs(["one.wav"], SETTINGS, batch=True)[0][0][3])
        self.assertEqual([], [path.name for path in output.parent.iterdir() if not path.name.endswith(".lock")])

    def test_every_book_starts_with_a_settled_folder(self):
        """A stop can also come while an earlier book of the same batch is published."""
        outputs, run_book, replace = self.root / "outputs", self.run_book, os.replace
        outputs.mkdir(exist_ok=True)

        def stop_publication(name):
            """The new ZIP is not in place yet, and nobody undoes the move."""
            def stop(source, target):
                replace(source, target)
                if "volumes-stage" in str(target):
                    raise SystemExit

            with patch.object(os, "replace", stop), self.assertRaises(publication.ZipPublicationError), \
                    patch.object(publication, "_recover_publication", side_effect=SystemExit):
                with publication.apply_zip_volume_set(outputs / name, [name]) as stage:
                    (stage / name).write_bytes(b"new")

        for name in ("one.zip", "zoo.zip"):
            with publication.apply_zip_volume_set(outputs / name, [name]) as stage:
                (stage / name).write_bytes(b"old " + name.encode())
        # The first record is damaged and the lock of the second one cannot be opened. The third one can be repaired.
        (outputs / "bad.zip.volumes.pending.json").write_bytes(b"")
        (outputs / "locked.zip.volumes.pending.json").write_bytes(b"{}")
        (outputs / ".locked.zip.volumes.lock").mkdir()
        stop_publication("zoo.zip")
        self.assertFalse((outputs / "zoo.zip").exists())
        seen = []

        def run(command, *arguments, **options):
            seen.append({path.name: path.read_bytes() for path in outputs.glob("*.zip")})
            if len(seen) == 1:
                stop_publication("one.zip")
            return run_book(command, *arguments, **options)

        self.stack.enter_context(patch.object(preparer, "_stream_subprocess_to_logs", run))
        with self.assertLogs(preparer.logger, "ERROR") as logs:
            self.get_runs(["new.wav", "two.wav"], SETTINGS, batch=True)
        self.assertEqual([{"one.zip": b"old one.zip", "zoo.zip": b"old zoo.zip"}] * 2, seen)
        self.assertEqual(["done", "done"], [task["status"] for task in self.state["batch_preparer"]["tasks"]])
        self.assertIn("Invalid ZIP publication journal", "\n".join(logs.output))

    def test_a_long_name_keeps_its_ending(self):
        """secure_filename() cuts a name at 150 bytes, which is about 44 Chinese characters."""
        for name in ("书" * 60, "a long title " * 12):
            with self.subTest(name=name):
                for batch in (True, False):
                    output = self.get_runs([name + ".wav"], SETTINGS, batch=batch)[0][0][3]
                    self.assertRegex(output, r"_[0-9a-f]{8}\.zip\Z")
                    self.assertLess(len(output.encode()), 160)
                (self.root / "outputs").mkdir(exist_ok=True)
                (self.root / "outputs" / output).write_bytes(b"finished")
                self.assertEqual(output.replace(".zip", "_1.zip"),
                                 self.get_runs([name + ".wav"], SETTINGS, batch=True)[0][0][3])
        self.assertEqual("short.zip", preparer._get_dataset_file_name("short.zip"))
        for ending in (".zip", ".ZIP", ".zip ", ".zip."):
            self.assertRegex(preparer._get_dataset_file_name("书" * 60 + ending), r"_[0-9a-f]{8}\.zip\Z")
        self.assertEqual("mine", preparer._get_dataset_file_name("mine"))
        self.assertEqual("", preparer._get_dataset_file_name(""))

    def test_a_book_that_cannot_be_read_stops_only_itself(self):
        def check(audio_path):
            if audio_path.endswith("two.wav"):
                raise PermissionError(13, "Permission denied", audio_path)
            return True

        self.stack.enter_context(patch.object(preparer, "_has_unfinished_work", check))
        with self.assertLogs(preparer.logger, "ERROR"):
            runs = self.get_runs(["one.wav", "two.wav", "three.wav"], {**SETTINGS, "resume": True}, batch=True)
        self.assertEqual(["one.wav", "three.wav"], [command[1] for command, _, _ in runs])
        self.assertEqual(["done", "failed", "done"], [task["status"] for task in self.state["batch_preparer"]["tasks"]])
        self.assertNotIn(str(self.root), "\n".join(self.state["batch_preparer"]["logs"]))

    def test_a_second_tab_cannot_change_a_running_batch(self):
        second = []
        run_book = self.run_book

        def run(*arguments, **options):
            if not second:   # the first book runs
                second.extend([self.post_batch(["two.wav"], {**SETTINGS, "force": True}),
                               self.post_batch(["two.wav"], {}), self.post_single("two.wav", SETTINGS)])
            return run_book(*arguments, **options)

        self.stack.enter_context(patch.object(preparer, "_stream_subprocess_to_logs", run))
        runs = self.get_runs(["one.wav", "two.wav"], {**SETTINGS, "chunk_size": 7.5}, batch=True)
        self.assertEqual([400, 400, 400], [answer.status_code for answer in second], [a.text for a in second])
        self.assertEqual([(True, False)] * 2, [("7.5" in command, "--force" in command) for command, _, _ in runs])

    def test_a_model_that_is_gone_stops_the_batch_before_the_next_book(self):
        checked = []

        def check(*paths):
            checked.append({label: path for path, label in paths})
            return preparer.HTTPException(400, "The model is gone") if len(checked) == 2 else None

        self.stack.enter_context(patch.object(preparer, "_revalidate_voicelab_paths", side_effect=check))
        books = ["one.wav", "two.wav", "three.wav"]
        self.assertEqual(1, len(self.get_runs(books, {**SETTINGS, "fallback_model": "small.gguf"}, batch=True)))
        self.assertEqual(["done", "failed", "pending"], [task["status"] for task in self.state["batch_preparer"]["tasks"]])
        self.assertEqual(("model.gguf", "small.gguf", "llm.gguf"),
                         tuple(checked[0][name] for name in ("model", "fallback_model", "llm_model_path")))
        self.assertIn("Aborted: The model is gone", self.state["batch_preparer"]["logs"])

    def test_file_names_with_spaces_quotes_and_other_alphabets(self):
        names = ["my book (1).wav", 'the "old" mill.wav', "it's 100% & more.wav", "a%22b.wav", "книга один.wav",
                 "本を読む.wav", "本を書く.wav", "-rf --force.wav"]
        runs = self.get_runs(names, SETTINGS, batch=True)
        self.assertEqual([name.encode() for name in names], [audio for _, _, audio in runs])
        self.assertEqual([preparer.secure_filename(name) for name in names], [command[1] for command, _, _ in runs])
        self.assertTrue(all("--force" not in command[4:] for command, _, _ in runs))
        self.assertEqual([command for command, _, _ in runs],
                         [command for command, _, _ in self.get_runs(names, SETTINGS, batch=False)])
        for task, upload in (('the "old" mill.wav', "the old mill.wav"), ("книга один.wav", "книга два.wav"),
                             ("a%22b.wav", "a%b.wav")):
            with self.subTest(task=task):
                self.assertEqual(400, self.post_batch([task], SETTINGS, [upload]).status_code)


class PreparerBatchResumeTests(KeptWorkCase):
    """--resume stops a book without unfinished work, and a batch can have both kinds of books."""

    def test_only_books_with_unfinished_work_get_resume(self):
        app = self.project / "app"
        self.stop_book(self.one, "clip of one", folder=app)
        self.stop_book(self.three, "clip of three", folder=self.project)
        with tempfile.TemporaryDirectory() as folder, ExitStack() as stack:
            client, uploads, captures, state, _, _ = batch_uploads.PreparerBatchUploadTests().setup_api(Path(folder), stack)
            stack.enter_context(patch.multiple(preparer, BASE_DIR=str(app), ROOT_DIR=str(self.project)))
            books = [self.one, self.two, self.three]
            for book in books:
                (uploads / book.name).write_bytes(book.read_bytes())
            request = {"model": "model.gguf", "resume": True, "tasks": [
                {"audio_filename": book.name, "output_filename": book.stem + ".zip"} for book in books]}
            for resume, expected in ((True, [True, False, True]), (False, [False] * 3)):
                captures.clear()
                answer = client.post("/api/preparer/batch/start", json={**request, "resume": resume})
                self.assertEqual(200, answer.status_code, answer.text)
                self.assertEqual(expected, ["--resume" in command for _, _, command in captures])
                notes = [line for line in state["batch_preparer"]["logs"] if "No unfinished work" in line]
                self.assertEqual(["[2] No unfinished work for this book. It starts from the beginning."] * resume, notes)
        self.assertEqual({"clip of one"}, self.get_clips(app))


class PageControls(HTMLParser):
    """Collect the controls of the Preparer page, and whether each one is visible in batch mode and for one book."""
    VOID = {"input", "br", "hr", "img", "meta", "link", "source", "wbr"}

    def __init__(self):
        super().__init__()
        self.open, self.controls = [], {}
        self.feed((STATIC / "index.html").read_text(encoding="utf-8"))

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        areas = [area for _, area in self.open if area]
        name = attrs.get("id") or ""
        if tag == "option" and self.controls and self.open[-1][0] == "select":
            control = self.controls.get(self.select)
            if control is not None:
                control["options"].append(attrs.get("value", ""))
                if "selected" in attrs:
                    control["value"] = attrs.get("value", "")
        if tag in ("input", "select", "textarea"):
            self.select = name
            if name.startswith("prep-"):
                self.controls[name] = {"type": attrs.get("type", tag), "value": attrs.get("value", ""),
                                       "checked": "checked" in attrs, "options": [],
                                       "one_book": "one" in areas, "only_batch": "batch" in areas}
        if tag not in self.VOID:
            area = ("one" if name == "prep-single-area" or "prep-single-only" in (attrs.get("class") or "").split()
                    else "batch" if name == "prep-batch-area" else None)
            self.open.append((tag, area))

    def handle_endtag(self, tag):
        while self.open and self.open.pop()[0] != tag:
            pass


PAGE = r'''
const fs=require('fs'),path=require('path'),vm=require('vm');
const folder=process.argv[1],controls=JSON.parse(process.argv[2]);
const source=fs.readFileSync(path.join(folder,'app-workbench.js'),'utf8'),core=fs.readFileSync(path.join(folder,'app-core.js'),'utf8');
const elements={},hidden=[{style:{}},{style:{}}];
const element=(id,extra={})=>({id,style:{},value:'',checked:false,files:[],setAttribute(){},removeAttribute(){},appendChild(){},...extra});
for(const [id,control] of Object.entries(controls)){elements[id]=element(id,{value:control.value||control.options[0]||'',checked:control.checked});}
const feedback=[],opened=[],toasts=[];let sent=[],accept=true;
const context={console,FormData,File,
 document:{getElementById:id=>elements[id]||(elements[id]=element(id)),querySelectorAll:selector=>selector==='.prep-single-only'?hidden:[],
  createElement:()=>element('',{firstElementChild:{appendChild(){}}})},
 t:(_key,text)=>text,escapeHtml:String,getTaskLabel:String,taskStatusLabel:String,createTaskLogRenderer:()=>()=>{},notifyJobDone(){},
 createUiMessageNode:(_tag,key,text)=>({key,text}),setFieldFeedback:(id,node)=>{if(node){feedback.push([id,node.key,node.text]);}},
 openConfigField:field=>opened.push(field.id),showToast:text=>toasts.push(text),showActionError:text=>toasts.push(text),
 API:{_handleError:async response=>{if(!response.ok){throw Error('refused');}}},
 createAudioChannelPicker:()=>({getSelection:()=>({channel:'left',token:null}),dispose(){},setDisabled(){}}),
 polls:[],_startPolling:(name,_fetch,options)=>context.polls.push(options),
 fetch:async(url,options)=>{const form=options.body;sent.push({url,config:JSON.parse(form.get('config_json')),files:[...form.values()].filter(v=>typeof v!=='string').map(f=>f.name)});return {ok:accept,json:async()=>({})};}};
context.window=context;vm.createContext(context);
const run=(code)=>vm.runInContext(code,context);
run(core.slice(core.indexOf('function getNumFieldValue('),core.indexOf('// "2000, 4000, 6000"')));
const begin=source.indexOf('let prepBatchQueue =');run(source.slice(begin,source.indexOf('// List/download the dataset ZIPs',begin)));
context._applyPreparerProgress=()=>{};context.loadPreparerOutputs=()=>{};
const books=['one.wav','two.wav'].map(name=>new File([name],name));
elements['prep-audio-file'].files=[books[0]];context.preparerChannelPicker=context.createAudioChannelPicker();
elements['prep-batch-files'].files=books;context.onPrepBatchFilesChange();
const start=async batch=>{elements['prep-batch-mode'].checked=batch;sent=[];await context.startPreparer();run('_applyPreparerControls(null)');return sent;};
(async()=>{const answer=await(async()=>{BODY})();console.log(JSON.stringify(answer));})().catch(error=>{console.error(error);process.exitCode=1;});
'''


class PreparerBatchPageTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.controls = PageControls().controls

    def run_page(self, body):
        result = subprocess.run(["node", "-e", PAGE.replace("BODY", body), str(STATIC / "js"), json.dumps(self.controls)],
                                capture_output=True, text=True, encoding="utf-8", timeout=30)
        self.assertEqual(0, result.returncode, result.stderr)
        return json.loads(result.stdout)

    def test_the_page_sends_every_setting_of_a_single_start_for_a_batch(self):
        single, batch = self.run_page("elements['prep-model'].value='m.gguf';return [await start(false),await start(true)];")
        self.assertEqual([["/api/preparer/start", ["one.wav"]], ["/api/preparer/batch/upload_start", ["one.wav", "two.wav"]]],
                         [[sent["url"], sent["files"]] for sent in single + batch])
        single, batch = single[0]["config"], batch[0]["config"]
        self.assertEqual(set(preparer.PreparerConfig.model_fields), set(single), "The page and the server know other settings")
        self.assertEqual(["left", "left"], [task["audio_channel"] for task in batch["tasks"]])
        # The channel is chosen for each book.
        shared = {name: value for name, value in single.items() if name not in ONE_BOOK | {"audio_channel"}}
        self.assertEqual(shared, {name: value for name, value in batch.items() if name != "tasks"})

    def test_every_control_that_a_batch_shows_changes_the_batch(self):
        not_settings = {"prep-batch-mode", "prep-audio-file", "prep-batch-files"}
        names = sorted(set(self.controls) - not_settings)
        self.assertGreater(len(names), 20)
        found = self.run_page(r'''
elements['prep-model'].value='m.gguf';const answer={plain:[(await start(false))[0].config,(await start(true))[0].config]};
for(const id of Object.keys(controls)){
 const node=elements[id],{type,options}=controls[id],before={value:node.value,checked:node.checked,files:node.files},changed={...before};
 if(type==='checkbox'){changed.checked=!node.checked;}else if(type==='file'){changed.files=[new File(['x'],'source.txt')];}
 else{changed.value=type==='number'?'3':options.find(option=>option!==node.value)||'changed';}
 answer[id]=[];for(const batch of [false,true]){Object.assign(node,changed);answer[id].push((await start(batch))[0].config);}
 Object.assign(node,before);
}
return answer;''')
        for name in names:
            with self.subTest(control=name):
                single, batch = (changed != plain for changed, plain in zip(found[name], found["plain"], strict=True))
                self.assertTrue(single, "A single start ignores this control")
                self.assertEqual(not self.controls[name]["one_book"], batch,
                                 "In batch mode, show the controls that count and only those")

    def test_without_a_model_the_page_sends_nothing(self):
        for value in ("", "  "):
            for batch in (False, True):
                with self.subTest(value=value, batch=batch):
                    answer = self.run_page(f'''
elements['prep-model'].value={json.dumps(value)};const first=await start({json.dumps(batch)});
const refused={{sent:first.length,feedback:[...feedback],opened:[...opened],files:elements['prep-batch-files'].files.length}};
elements['prep-model'].value='m.gguf';feedback.length=0;return {{...refused,next:(await start({json.dumps(batch)})).length,after:feedback}};''')
                    self.assertEqual({"sent": 0, "feedback": [["prep-model", "error.preparer.missing_model", NO_MODEL]],
                                      "opened": ["prep-model"], "files": 2, "next": 1, "after": []}, answer)

    def test_start_over_counts_for_one_accepted_batch(self):
        answer = self.run_page(r'''
elements['prep-model'].value='m.gguf';elements['prep-force'].checked=true;accept=false;const states=[];
for(const next of [false,true,true]){accept=next;const [{config}]=await start(true);states.push([config.force,elements['prep-force'].checked]);}
return states;''')
        self.assertEqual([[True, True], [True, False], [False, False]], answer)

    def test_batch_mode_hides_what_belongs_to_one_book(self):
        answer = self.run_page(r'''
const states=[];for(const batch of [true,false]){elements['prep-batch-mode'].checked=batch;context.togglePrepBatchMode();
 states.push([elements['prep-single-area'].style.display,elements['prep-batch-area'].style.display,hidden.map(node=>node.style.display)]);}
return states;''')
        self.assertEqual([["none", "block", ["none", "none"]], ["block", "none", ["", ""]]], answer)
        one_book = {name for name, control in self.controls.items() if control["one_book"]}
        self.assertEqual({"prep-audio-file", "prep-source-file", "prep-source-threshold", "prep-keep-unaligned",
                          "prep-source-start", "prep-source-start-text", "prep-no-auto-anchor", "prep-output"}, one_book)

    def test_the_refusal_is_the_same_text_on_the_page_and_the_server(self):
        source = (STATIC / "js/app-workbench.js").read_text(encoding="utf-8")
        self.assertEqual([NO_MODEL], re.findall(r"'error\.preparer\.missing_model', '([^']+)'", source))
        for language in ("en", "zh-CN", "ja", "es-419"):
            catalog = json.loads((STATIC / f"i18n/ui.{language}.json").read_text(encoding="utf-8"))
            self.assertTrue(catalog.get("messages", catalog).get("error.preparer.missing_model"), language)


if __name__ == "__main__":
    unittest.main()
