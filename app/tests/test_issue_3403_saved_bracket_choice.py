"""A saved script carries the bracket choice its run was admitted with (#3403).

Setup stays editable while a run is active. Every test here changes Setup's
square-bracket choice during the run, saves, loads the saved book and reads the
choice back from the route Setup uses. All text is synthetic (Rule 27).
"""
import contextlib
import hashlib
import io
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import uuid

from fastapi import FastAPI
from fastapi.testclient import TestClient
from hypothesis import example, given, strategies as st

import book_state_transaction as books
import bracket_roles as br
import core
from routers import ruijerd_script_batch, script, scripts_library
import script_selection_binding as binding
import three_pass_generate as worker
from tests import test_bracket_roles as bracket_tests
from tests import hypothesis_profile  # noqa: F401  (loads the bounded profile)
from tests.refactor_patch_helpers import patch_family, patch_target
from tests.script_router_family import SCRIPT_ROUTER_FAMILY
from tests.test_batch_replace_metadata import run_worker
from tests.test_recovery_validation_matrix import _Harness, _config, _factory, _payloads

ROLES_URL = "/api/generate_script/bracket_roles"
NARRATION = dict.fromkeys(br.BRACKET_SHAPES, "narration")


def save_setup_choice(client, square, model_system=False):
    """Choose the square-bracket role the way the Setup tab does."""
    view = client.get(ROLES_URL).json()
    response = client.post(ROLES_URL, json={
        "bracket_roles": {"square": square}, "model_system": model_system,
        "expected_book_token": view["book_token"]})
    if response.status_code != 200:
        raise AssertionError(response.text)


def load_choice(case, client, name):
    """-> (square role, model_system) Setup shows after loading a saved book."""
    loaded = client.post("/api/scripts/load", json={"name": name})
    case.assertEqual(200, loaded.status_code, loaded.text)
    view = client.get(ROLES_URL).json()
    case.assertEqual({**NARRATION, "square": view["bracket_roles"]["square"]}, view["bracket_roles"])
    return view["bracket_roles"]["square"], view.get(br.MODEL_SYSTEM_KEY, False)


class BatchChildTests(unittest.TestCase):
    """The child process itself saves the choice, whatever it exits with."""

    @contextlib.contextmanager
    def library(self, exit_code):
        """Run the real worker for every book, then report `exit_code`."""
        batch = bracket_tests.BatchOutputTests()
        with batch.fixture() as (root, client, states):
            self.logs = []

            def stream(command, *_args, **_kwargs):
                save_setup_choice(client, "system")
                self.logs.append(run_worker(root, command, batch.SCRIPT))
                return exit_code, []

            with patch_family(SCRIPT_ROUTER_FAMILY, "_stream_subprocess_to_logs", side_effect=stream):
                yield batch, root, client, states

    def test_a_child_that_fails_after_saving_leaves_its_own_choice(self):
        books = {
            # A leftover companion of a book that was replaced or removed by hand.
            "leftover": {"book_id": "old", br.BRACKET_ROLES_KEY: {"square": "system"}, br.MODEL_SYSTEM_KEY: True},
            "cleared": {br.BRACKET_ROLES_KEY: {"square": "system"}},
            "fresh": None}
        for exit_code in (1, -15):
            with self.subTest(exit_code=exit_code), self.library(exit_code) as (batch, root, client, states):
                for name, meta in books.items():
                    batch.saved(root, name, meta)
                    (root / "scripts" / f"{name}.json").unlink()
                batch.saved(root, "replaced", books["leftover"])
                batch.run_batch(client, root, [
                    {"filename": "leftover.txt", "bracket_roles": {"square": "speech"}},
                    {"filename": "cleared.txt"},
                    {"filename": "fresh.txt", "bracket_roles": {"square": "speech"}, "model_system": True},
                    {"filename": "replaced.txt", "bracket_roles": {"square": "speech"}}])
                self.assertEqual(["failed"] * 4, [task["status"] for task in states["batch_script"]["tasks"]])
                expected = {"leftover": ("speech", False), "cleared": ("narration", False),
                            "fresh": ("speech", True), "replaced": ("speech", False)}
                for name, choice in expected.items():
                    with self.subTest(book=name):
                        self.assertEqual(batch.SCRIPT, json.loads((root / "scripts" / f"{name}.json").read_bytes()))
                        self.assertEqual(choice, load_choice(self, client, name))

    def test_a_finished_child_keeps_the_other_metadata_and_needs_no_second_write(self):
        with self.library(0) as (batch, root, client, states):
            batch.saved(root, "leftover", {"speech_date_order": "dmy", br.BRACKET_ROLES_KEY: {"square": "system"}})
            (root / "scripts" / "leftover.json").unlink()
            with patch.object(ruijerd_script_batch, "atomic_json_write", side_effect=AssertionError("written twice")):
                batch.run_batch(client, root, [{"filename": "leftover.txt", "bracket_roles": {"square": "speech"}},
                                               {"filename": "plain.txt"}])
            self.assertEqual(["done"] * 2, [task["status"] for task in states["batch_script"]["tasks"]])
            self.assertEqual({"speech_date_order": "dmy",
                              br.BRACKET_ROLES_KEY: br.get_bracket_roles({"square": "speech"})},
                             json.loads((root / "scripts" / "leftover.meta.json").read_text()))
            self.assertFalse((root / "scripts" / "plain.meta.json").exists())

    def test_metadata_the_child_cannot_read_is_kept_and_reported(self):
        with self.library(1) as (batch, root, client, _states):
            for name, meta in (("damaged", "not json"), ("listed", '["not", "an", "object"]'),
                               ("nested", "[" * 100000 + "]" * 100000)):
                batch.saved(root, name, meta)
                (root / "scripts" / f"{name}.json").unlink()
                batch.run_batch(client, root, [{"filename": f"{name}.txt", "bracket_roles": {"square": "speech"}}])
                self.assertEqual(meta, (root / "scripts" / f"{name}.meta.json").read_text())
                self.assertEqual(batch.SCRIPT, json.loads((root / "scripts" / f"{name}.json").read_bytes()))
                self.assertIn(f"The bracket choice of {name}.json was not recorded: ", self.logs[-1])
                self.assertNotIn(str(root), self.logs[-1])


class BatchOutputOrderTests(unittest.TestCase):
    """The script's rename is the last step, so it never appears without its choice."""

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.output = Path(temp.name) / "my.book.json"
        self.meta = Path(temp.name) / "my.book.meta.json"
        self.old = b'{"book_id":"old", "three_pass_bracket_roles":{"square":"system"}}'
        self.meta.write_bytes(self.old)
        self.params = SimpleNamespace(bracket_roles=br.get_bracket_roles({"square": "speech"}), model_system=False)

    def save(self, guard=lambda: None):
        worker.save_batch_output(str(self.output), [{"text": "[Hello?]"}], params=self.params, before_replace=guard)

    def test_the_choice_is_saved_before_the_script_and_the_source_is_checked_last(self):
        seen = []

        def look(event):
            seen.append((event, self.output.exists(), json.loads(self.meta.read_bytes())[br.BRACKET_ROLES_KEY]["square"]))

        real_replace = worker.atomic_json_write.__globals__["os"].replace

        def replace(source, target):
            if Path(target) == self.output:
                look("rename")
            return real_replace(source, target)

        with patch.object(worker.atomic_json_write.__globals__["os"], "replace", side_effect=replace):
            self.save(lambda: look("source check"))
        self.assertEqual([("source check", False, "system"), ("source check", False, "speech"),
                          ("rename", False, "speech")], seen)
        self.assertEqual([{"text": "[Hello?]"}], json.loads(self.output.read_bytes()))

    def test_a_changed_source_saves_neither_the_script_nor_the_choice(self):
        with self.assertRaisesRegex(ValueError, "source changed"):
            self.save(unittest.mock.Mock(side_effect=ValueError("source changed")))
        self.assertFalse(self.output.exists())
        self.assertEqual(self.old, self.meta.read_bytes())

    def test_the_choice_is_written_under_the_metadata_lock_without_a_copy_fallback(self):
        events = []
        real_lock, real_write = worker.file_lock, worker.atomic_json_write

        @contextlib.contextmanager
        def lock(path):
            events.append(("lock", path))
            with real_lock(path):
                yield
            events.append(("unlock", path))

        def write(data, path, **options):
            if path == str(self.meta):
                events.append(("write", options))
            return real_write(data, path, **options)

        with patch.object(worker, "file_lock", lock), patch.object(worker, "atomic_json_write", write):
            self.save()
        self.assertEqual([("lock", str(self.meta)), ("write", {"allow_nonatomic_fallback": False}),
                          ("unlock", str(self.meta))], events)

    def test_a_failed_choice_write_still_saves_the_script(self):
        real_write = worker.atomic_json_write

        def write(data, path, **options):
            if path == str(self.meta):
                raise PermissionError(13, "refused", path)
            return real_write(data, path, **options)

        with patch.object(worker, "atomic_json_write", write), contextlib.redirect_stdout(io.StringIO()) as log:
            self.save()
        self.assertTrue(self.output.exists())
        self.assertIn("The bracket choice of my.book.json was not recorded: ", log.getvalue())
        self.assertNotIn(str(self.meta.parent), log.getvalue())


class SaveAsTests(unittest.TestCase):
    """Save As stores the choice of the run that wrote the active script."""

    @contextlib.contextmanager
    def book(self):
        harness = _Harness({}, config=_config(force_segment_llm=True), source_text=bracket_tests.SOURCE_E2E)
        with contextlib.closing(harness), contextlib.ExitStack() as stack:
            root = harness.root
            (root / "scripts").mkdir()
            state = json.loads((root / "state.json").read_text())
            (root / "state.json").write_text(json.dumps({**state, "active_book_id": "book"}))
            paths = {"DATA_DIR": root, "SCRIPTS_DIR": root / "scripts", "UPLOADS_DIR": root,
                     "SCRIPT_PATH": harness.script_path, "VOICE_CONFIG_PATH": root / "voice_config.json"}
            for owner in (core, *SCRIPT_ROUTER_FAMILY, scripts_library):
                for name, value in paths.items():
                    if hasattr(owner, name):
                        stack.enter_context(patch_target(owner, name, str(value)))
            for key in ("AUDIOBOOK_PATH", "M4B_PATH", "CHUNKS_PATH"):
                stack.enter_context(patch.object(scripts_library, key, str(
                    root / Path(getattr(scripts_library, key)).name)))
            stack.enter_context(patch.object(scripts_library, "process_state", harness.states))
            api = FastAPI()
            api.include_router(script.router)
            api.include_router(scripts_library.router)
            yield harness, stack.enter_context(TestClient(api))

    def generate(self, harness, client, *, during=(), fail=()):
        """Admit and run one real generation, changing Setup during its first request."""
        command, *_ = harness.admit()
        base = _factory(_payloads(), fail=fail)
        pending = [during] if during else []

        def factory(*args, **kwargs):
            model = base(*args, **kwargs)
            create = model.chat.completions.create

            def reply(**request):
                if pending:
                    save_setup_choice(client, *pending.pop())
                return create(**request)
            model.chat.completions.create = reply
            return model

        code = harness.worker(command, factory, policy="fail" if fail else None)
        self.assertEqual([], pending)
        return code

    def save_as(self, client, name="saved"):
        response = client.post("/api/scripts/save", json={"name": name})
        self.assertEqual(200, response.status_code, response.text)

    def test_save_as_stores_the_choice_the_run_started_with(self):
        for started, changed in ((("speech", False), ("system", True)),
                                 (("system", True), ("narration", False)),
                                 (("narration", False), ("speech", True))):
            with self.subTest(started=started, changed=changed), self.book() as (harness, client):
                save_setup_choice(client, *started)
                self.assertEqual(0, self.generate(harness, client, during=changed))
                self.save_as(client)
                self.assertEqual(changed[0], client.get(ROLES_URL).json()["bracket_roles"]["square"])
                self.assertEqual(started, load_choice(self, client, "saved"))

    def test_a_later_run_that_never_published_does_not_change_the_saved_choice(self):
        with self.book() as (harness, client):
            save_setup_choice(client, "speech")
            self.assertEqual(0, self.generate(harness, client))
            published = harness.script_path.read_bytes()
            save_setup_choice(client, "system", True)
            # The published run's finished checkpoint would only be replayed.
            Path(worker.three_pass_checkpoint_path(str(harness.script_path))).unlink()
            self.assertNotEqual(0, self.generate(harness, client, fail=("segment",)))
            state = json.loads((harness.root / "state.json").read_text())
            self.assertEqual("system", state["script_generation_options"]["bracket_roles"]["square"])
            self.assertEqual(published, harness.script_path.read_bytes())
            self.save_as(client)
            self.assertEqual(("speech", False), load_choice(self, client, "saved"))

    def test_a_retry_after_setup_changed_saves_the_first_choice(self):
        with self.book() as (harness, client):
            save_setup_choice(client, "speech")
            self.assertNotEqual(0, self.generate(harness, client, during=("system", True), fail=("segment",)))
            response = client.post("/api/generate_script/retry", json={})
            self.assertEqual(200, response.status_code, response.text)
            self.assertEqual(0, harness.worker(harness.scheduled[-1][4], _factory(_payloads())))
            self.save_as(client)
            self.assertEqual(("speech", False), load_choice(self, client, "saved"))

    def test_a_loaded_book_keeps_its_choice_when_saved_under_another_name(self):
        with self.book() as (harness, client):
            save_setup_choice(client, "speech", True)
            self.assertEqual(0, self.generate(harness, client))
            self.save_as(client, "first")
            # The script that the load replaces ran with another choice.
            save_setup_choice(client, "narration")
            Path(worker.three_pass_checkpoint_path(str(harness.script_path))).unlink()
            self.assertEqual(0, self.generate(harness, client))
            self.assertEqual(("speech", True), load_choice(self, client, "first"))
            save_setup_choice(client, "system")
            self.save_as(client, "second")
            self.assertEqual(("speech", True), load_choice(self, client, "second"))

    def test_a_run_without_an_app_identity_records_its_own_choice(self):
        # Such a run publishes through the command-line path, as a direct run does.
        with self.book() as (harness, client):
            save_setup_choice(client, "system")
            for square in ("speech", "narration"):
                with self.subTest(square=square):
                    argv = ["python", "-u", "three_pass_generate.py", str(harness.source)]
                    if square != "narration":
                        argv += ["--bracket-roles", json.dumps({"square": square})]
                    self.assertEqual(0, harness.worker(argv, _factory(_payloads())))
                    self.save_as(client)
                    self.assertEqual("system", client.get(ROLES_URL).json()["bracket_roles"]["square"])
                    self.assertEqual({br.BRACKET_ROLES_KEY: {**NARRATION, "square": square}}
                                     if square != "narration" else {},
                                     json.loads((harness.root / "state.json").read_text())[br.SCRIPT_BRACKET_CHOICE_KEY])
                    saved = json.loads((harness.root / "scripts" / "saved.meta.json").read_text())
                    self.assertEqual(br.get_bracket_roles({"square": square}), br.get_book_bracket_roles(saved))

    def test_a_script_without_a_record_keeps_the_setup_choice_and_a_damaged_one_refuses(self):
        with self.book() as (harness, client):
            save_setup_choice(client, "speech", True)
            harness.script_path.write_text(json.dumps([{"speaker": "MIRA", "text": "[Hello?]"}]))
            self.save_as(client)
            self.assertEqual(("speech", True), load_choice(self, client, "saved"))
            path = harness.root / "state.json"
            state = json.loads(path.read_text())
            saved = {item.name: item.read_bytes() for item in (harness.root / "scripts").glob("saved.*")}
            for damaged in (None, [], {br.BRACKET_ROLES_KEY: {"square": "loud"}}, {br.MODEL_SYSTEM_KEY: "yes"}):
                with self.subTest(damaged=damaged):
                    path.write_text(json.dumps({**state, br.SCRIPT_BRACKET_CHOICE_KEY: damaged}))
                    response = client.post("/api/scripts/save", json={"name": "saved"})
                    self.assertEqual((409, "Book state requires inspection; existing files were preserved."),
                                     (response.status_code, response.json()["detail"]))
                    self.assertEqual(saved, {item.name: item.read_bytes()
                                             for item in (harness.root / "scripts").glob("saved.*")})


class CommandLinePublicationTests(unittest.TestCase):
    """Only publication changes the record, and an unknown choice drops it."""

    def publish(self, state, **options):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "book.txt"
            source.write_text("[Hello?]")
            if state is not None:
                (root / "state.json").write_text(json.dumps(state))
            binding.publish_active_cli_generation(
                tmp, b'[{"text":"[Hello?]"}]', str(source), hashlib.sha256(source.read_bytes()).hexdigest(),
                expected_token=books.get_book_operation_token(tmp), before_replace=lambda: None, **options)
            path = root / "state.json"
            return json.loads(path.read_text()) if path.exists() else None

    def test_the_record_follows_the_script(self):
        key = br.SCRIPT_BRACKET_CHOICE_KEY
        old = {br.BRACKET_ROLES_KEY: br.get_bracket_roles({"square": "system"})}
        new = br.get_bracket_choice_fields(br.get_bracket_roles({"square": "speech"}), True)
        book = {"active_book_id": "book"}
        for state, options, expected in (
                ({**book, key: old}, {}, book),
                ({**book, key: old}, {"bracket_choice": {}}, {**book, key: {}}),
                ({**book, key: old}, {"bracket_choice": new}, {**book, key: new}),
                (book, {"bracket_choice": {}}, {**book, key: {}}),
                (book, {}, book),
                (None, {"bracket_choice": new}, {key: new}),
                # A default run with no book state has nothing to tell apart.
                (None, {"bracket_choice": {}}, None),
                (None, {}, None)):
            with self.subTest(state=state, options=options):
                self.assertEqual(expected, self.publish(state, **options))

    def test_an_app_run_without_stored_options_drops_the_old_record(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "book.txt"
            source.write_text("[Hello?]")
            (root / "state.json").write_text(json.dumps({
                "input_file_path": str(source), "active_book_id": "book", "script_generation_run_id": "a" * 32,
                "script_generation_base_sha256": None,
                br.SCRIPT_BRACKET_CHOICE_KEY: {br.BRACKET_ROLES_KEY: br.get_bracket_roles({"square": "system"})}}))
            selected = binding.capture_generation_selection(tmp, str(source))
            binding.publish_generated_script(tmp, selected["book_token"], str(source), selected["source_sha256"],
                                             b'[{"text":"[Hello?]"}]', expected_run_id="a" * 32)
            self.assertNotIn(br.SCRIPT_BRACKET_CHOICE_KEY, json.loads((root / "state.json").read_text()))


CHOICES = st.tuples(st.sampled_from(br.BRACKET_ROLES), st.booleans())
STEPS = st.lists(st.one_of(
    st.tuples(st.just("setup"), CHOICES),
    st.tuples(st.sampled_from(("run", "failed run", "command line", "load", "review")), st.none())), max_size=8)


class ChoiceFollowsTheScriptProperty(unittest.TestCase):
    """Whatever happens in between, Save As stores the choice of the run that
    wrote the active script (#3403)."""

    def choose(self, choice):
        script.save_bracket_roles(script.BracketRolesRequest(
            bracket_roles={"square": choice[0]}, model_system=choice[1],
            expected_book_token=script.get_bracket_roles_view()["book_token"]))

    def admit(self, root, setup):
        """What admission stores for a run: its options and id, in one write."""
        path = root / "state.json"
        state = json.loads(path.read_text())
        options = {"strip_front_matter": True, **({br.MODEL_SYSTEM_KEY: True} if setup[1] else {})}
        if roles := br.get_bracket_roles({"square": setup[0]}):
            options["bracket_roles"] = roles
        run_id = uuid.uuid4().hex
        active = root / "annotated_script.json"
        path.write_text(json.dumps({
            **state, "script_generation_options": options, "script_generation_run_id": run_id,
            "script_generation_base_sha256": hashlib.sha256(active.read_bytes()).hexdigest()}))
        return run_id

    @given(started=CHOICES, during=CHOICES, steps=STEPS)
    @example(started=("speech", False), during=("system", True), steps=[])
    @example(started=("speech", False), during=("system", True), steps=[("failed run", None)])
    @example(started=("narration", False), during=("speech", False), steps=[("load", None), ("setup", ("system", True))])
    @example(started=("speech", True), during=("speech", True), steps=[("command line", None), ("run", None)])
    @example(started=("speech", True), during=("narration", False), steps=[("run", None), ("load", None)])
    def test_save_as_stores_the_choice_of_the_run_that_wrote_the_script(self, started, during, steps):
        with contextlib.ExitStack() as stack:
            root = Path(stack.enter_context(tempfile.TemporaryDirectory())).resolve()
            (root / "scripts").mkdir()
            source, active = root / "book.txt", root / "annotated_script.json"
            source.write_text("[Hello?]")
            active.write_text('[{"speaker":"MIRA","text":"Old."}]')
            (root / "state.json").write_text(json.dumps({
                "input_file_path": str(source), "active_book_id": "book", "book_generation": "one"}))
            for owner in (core, *SCRIPT_ROUTER_FAMILY, scripts_library):
                for name, value in (("DATA_DIR", root), ("SCRIPTS_DIR", root / "scripts"), ("SCRIPT_PATH", active),
                                    ("VOICE_CONFIG_PATH", root / "voice_config.json"), ("CHUNKS_PATH", root / "chunks.json"),
                                    ("AUDIOBOOK_PATH", root / "book.mp3"), ("M4B_PATH", root / "book.m4b")):
                    if hasattr(owner, name):
                        stack.enter_context(patch_target(owner, name, str(value)))
            stack.enter_context(patch.object(scripts_library, "process_state", {}))
            # Which choice is stored is the question here, not whether it survives
            # a power cut; syncing every write took two thirds of the test's time.
            stack.enter_context(patch("os.fsync"))
            count = 0

            def write_script():
                nonlocal count
                count += 1
                return json.dumps([{"speaker": "MIRA", "text": f"[Hello?] {count}"}]).encode()

            def finish(run_id):
                selected = binding.capture_generation_selection(str(root), str(source))
                binding.publish_generated_script(
                    str(root), selected["book_token"], str(source), selected["source_sha256"],
                    write_script(), expected_run_id=run_id)

            self.choose(started)
            run_id = self.admit(root, started)
            self.choose(during)
            finish(run_id)
            scripts_library._save_script_sync(scripts_library.ScriptSaveRequest(name="first"))
            setup, expected = during, started
            for step, choice in steps:
                loaded = json.loads((root / "state.json").read_text())["input_file_path"] != str(source)
                if step == "setup":
                    self.choose(choice)
                    setup = choice
                elif step == "load":
                    scripts_library._load_script_sync(scripts_library.ScriptLoadRequest(name="first"))
                    setup = expected = started
                elif step == "review":
                    old = active.read_bytes()
                    binding.publish_controlled_script_edit(str(root), old, write_script())
                elif loaded:
                    continue  # A loaded script has no source text to generate from.
                elif step == "command line":
                    binding.publish_active_cli_generation(
                        str(root), write_script(), str(source), hashlib.sha256(source.read_bytes()).hexdigest(),
                        expected_token=books.get_book_operation_token(str(root)), before_replace=lambda: None,
                        bracket_choice=br.get_bracket_choice_fields(None, False))
                    expected = ("narration", False)
                else:
                    run_id = self.admit(root, setup)
                    if step == "run":
                        finish(run_id)
                        expected = setup
            scripts_library._save_script_sync(scripts_library.ScriptSaveRequest(name="saved"))
            _, roles, model_system = scripts_library._capture_saved_book_metadata("saved")
            self.assertEqual(expected, ((roles or NARRATION)["square"], model_system))


if __name__ == "__main__":
    unittest.main()
