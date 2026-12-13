"""Step 1 model SYSTEM labels (#3130). Synthetic source and fixture replies only."""
import contextlib
import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import book_state_transaction
import bracket_roles
import compact_pass1
import three_pass_generate as tp
import three_pass_run_spec
from pass_quality import is_completed_prefix_matching
from routers import script, scripts_library, voices
from tests import bracket_roles_support as support
from tests import test_bracket_roles as brackets
from tests import test_bracket_setup_js as setup
from tests import test_ui_api_error_js as ui
from tests.test_recovery_validation_matrix import _Harness, _config, _factory, _payloads
from utils import atomic_json_write


def get_rows(*pairs):
    return [{"type": kind, "text": text} for kind, text in pairs]


SOURCE = '[Listen!]\n\n[New skill.]\n\nLevel up!\n\n“Ready?” Mara asked.'
REPLY = get_rows(("SPOKEN", "[Listen!]"), ("SYSTEM", "[New skill.]"), ("SYSTEM", "Level up!"),
                 ("SPOKEN", "Ready?"), ("NARRATOR", "Mara asked."))
ROLES = {"square": "speech"}


class ModelSystemTests(unittest.TestCase):
    def test_requests_and_rejection_match_the_disabled_golden_only_when_off(self):
        # SDK arguments for ordinary, context and compact requests on 791bb82e0.
        source = '[Access granted.]\n\n“Ready?” Mara asked.'
        ordinary = support.get_marks_rows(source)
        labels = [{"n": n, "type": role} for n, role in enumerate(("NARRATOR", "SPOKEN", "NARRATOR"), 1)]
        for enabled in (False, True):
            params = support.get_params("llm")
            params.model_system = enabled
            requests = []
            for call, reply, context in ((tp.segment_chunk, ordinary, ()),
                                         (tp.segment_chunk_with_context, ordinary, ("before", "after")),
                                         (compact_pass1.segment_chunk_compact, labels, ())):
                client, _ = support.make_client(reply)
                with patch.object(client.chat.completions, "create", wraps=client.chat.completions.create) as create:
                    self.assertTrue(call(client, "m", source, *context, params))
                    create.assert_called_once()
                    requests.append(create.call_args.kwargs)
            for request in requests:
                prompt = request["messages"][0]["content"]
                for phrase in ('"SYSTEM"', "game windows", "status screens", "system announcements",
                               "with or without brackets"):
                    self.assertEqual(enabled, phrase in prompt, phrase)
            if not enabled:
                digest = hashlib.sha256(json.dumps(requests, ensure_ascii=False, sort_keys=True).encode())
                self.assertEqual("3ffbd0bc8a9f3ac8d6f8fa72a33063add3c625d87e537dc3baccc48f8c88fcaa", digest.hexdigest())
            report = tp.validate_segment_for_params("Level up.", get_rows(("SYSTEM", "Level up.")), params)
            self.assertEqual(enabled, report["passed"])
            self.assertEqual([] if enabled else ["invalid_type"], [f["code"] for f in report["findings"]])

    def test_model_overrides_speech_for_one_row_and_keeps_both_brackets(self):
        for mode in ("auto", "llm", "lexical"):
            with self.subTest(mode=mode):
                rows, calls = support.run_book(mode, SOURCE, REPLY, bracket_roles=ROLES, model_system=True)
                self.assertIn("SOURCE TEXT:", calls[0])
                self.assertEqual([r["text"] for r in REPLY], [r["text"] for r in rows])
                self.assertEqual(["MARA", "SYSTEM", "SYSTEM", "MARA", "NARRATOR"], [r["speaker"] for r in rows])
                self.assertEqual(["speech", "system", "system"], [r.get("bracket_role") for r in rows[:3]])
                voice = next(v for v in voices.get_voice_rows(rows, {}) if v["name"] == "SYSTEM")
                self.assertEqual("system", voice["reserved_role"])

    def test_exact_text_and_other_roles_still_bind(self):
        for mode in ("llm", "auto"):
            params = support.get_params(mode, bracket_roles=ROLES)
            params.model_system = True
            def passed(source, rows, params=params):
                return tp.validate_segment_for_params(source, rows, params)["passed"]
            self.assertTrue(passed(SOURCE, REPLY))
            self.assertFalse(passed(SOURCE, [*REPLY[:3], dict(REPLY[3], type="NARRATOR"), REPLY[4]]))
            self.assertFalse(passed(SOURCE, [*REPLY[:4], dict(REPLY[4], type="SPOKEN")]))
            for text, changed in (("Rank up", "up Rank"), ("[New skill.]", "New skill."),
                                  ("Rank up!", "rank up!"), ("Power 32", "Power 33"),
                                  (" ".join(str(i) for i in range(100)), " ".join(str(i) for i in range(99)))):
                with self.subTest(mode=mode, text=text):
                    self.assertTrue(passed(text, get_rows(("SYSTEM", text))))
                    self.assertFalse(passed(text, get_rows(("SYSTEM", changed))))
            self.assertFalse(passed("Rank up", get_rows(("ADMIN", "Rank up"))))

    def test_quoted_system_survives_auto_prefix_validation(self):
        source = 'The sign read “Closed” in red. “Ready?” Mara asked.'
        reply = get_rows(("NARRATOR", "The sign read “Closed” in red."),
                         ("SYSTEM", "Ready?"), ("NARRATOR", "Mara asked."))
        params = support.get_params("auto")
        params.model_system = True
        self.assertTrue(tp.get_segment_analysis(source, params)["auto_quote_spans"])
        self.assertTrue(tp.validate_segment_for_params(source, reply, params)["passed"])
        self.assertFalse(tp.validate_segment_for_params(source, [reply[0], dict(reply[1], text="Ready!"),
                                                                 reply[2]], params)["passed"])
        saved = bracket_roles.get_model_system_rows(reply)
        self.assertTrue(is_completed_prefix_matching(saved, [source], 1, auto_quote_roles=True, model_system=True))
        self.assertFalse(is_completed_prefix_matching(saved, [source], 1, auto_quote_roles=True))
        rows, _ = support.run_book("auto", source, reply, model_system=True)
        self.assertEqual("SYSTEM", rows[1]["speaker"])

    def test_compact_labels_reach_the_script_without_a_full_text_retry(self):
        source = "Rank up!\n\n[Skill unlocked.]"
        labels = [{"n": 1, "type": "SYSTEM"}, {"n": 2, "type": "SYSTEM"}]
        self.assertTrue(compact_pass1.parse_compact(json.dumps(labels), 2)[1])
        rows, calls = support.run_book("auto", source, labels, model_system=True, pass1_format="compact",
                                       bracket_roles=ROLES)
        self.assertIn("N1: Rank up!", calls[0])
        self.assertFalse(any("SOURCE TEXT:" in call or "Assign a speaker" in call for call in calls))
        self.assertEqual([("SYSTEM", "Rank up!"), ("SYSTEM", "[Skill unlocked.]")],
                         [(row["speaker"], row["text"]) for row in rows])

    def test_sizing_and_identity_follow_the_setting_and_quotes_only_stays_local(self):
        prints = set()
        for enabled in (False, True):
            params = support.get_params("auto")
            params.model_system = enabled
            spec = three_pass_run_spec.canonical_spec(
                prepared_text=SOURCE, model_name="m", chunk_size=3000, params=params, options={})
            self.assertEqual(enabled, "model_system" in spec["spec"]["params"])
            prints.add(spec["fingerprint"]["settings_sha256"])
            settings = script.get_script_sizing_settings(_config())
            report, _ = script.get_batch_script_sizing({"model_system": enabled}, SOURCE, settings, 32768, None, None)
            self.assertEqual(int(enabled), sum(r["stage"] == "segment" for r in report["requests"]))
        self.assertEqual(2, len(prints))
        self.assertEqual(support.run_book("quotes", SOURCE), support.run_book("quotes", SOURCE, model_system=True))

    def test_setup_saves_clears_and_reports_the_change(self):
        harness = _Harness({}, config=_config(), source_text=SOURCE)
        self.addCleanup(harness.close)
        url = "/api/generate_script/bracket_roles"
        original = harness.api("get", url).json()
        self.assertNotIn("model_system", original)
        body = {"expected_book_token": original["book_token"], "bracket_roles": ROLES}
        self.assertEqual(422, harness.api("post", url, dict(body, model_system="true")).status_code)
        self.assertEqual(200, harness.api("post", url, dict(body, model_system=True)).status_code)
        self.assertTrue(harness.api("get", url).json()["model_system"])
        self.assertTrue(harness.api("post", url, body).json()["model_system"])
        current = {"settings": {"model_system": True}}
        change, = script.get_setup_changes({}, current)
        self.assertEqual(("setup.strategy.tp-bracket-model-system.label", False, True),
                         (change["label_key"], change["was"], change["now"]))
        self.assertIn("SYSTEM (was on, now off)", script.format_setup_change(script.get_setup_changes(current, {})[0]))
        self.assertEqual(200, harness.api("post", url, dict(body, model_system=False)).status_code)
        self.assertNotIn("model_system", harness.api("get", url).json())

    def test_paste_and_retry_use_the_admitted_choice(self):
        source = 'MIRA waited.\n\n[Rank up!]\n\n“Ready?” MIRA asked.'
        harness = _Harness({}, config=_config(), source_text=source)
        self.addCleanup(harness.close)
        path = harness.root / "state.json"
        atomic_json_write({**json.loads(path.read_bytes()), "model_system": True,
                           bracket_roles.BRACKET_ROLES_KEY: ROLES}, path)
        command, _, _, receipt = harness.admit()
        self.assertIn("--model-system", command)
        for record in (receipt["options"], receipt["spec"]["settings"], receipt["spec"]["params"]):
            self.assertIs(record["model_system"], True)
        info = brackets._capture_run_info(self, lambda: self.assertNotEqual(
            0, harness.worker(command, _factory(_payloads(), fail=("segment",)), policy="fail")))
        self.assertTrue(info[-1]["model_system"])
        state = json.loads(path.read_bytes())
        state.pop("model_system")
        atomic_json_write(state, path)
        api = "/api/generate_script"
        changed = harness.api("post", api, {})
        self.assertEqual(409, changed.status_code, changed.text)
        self.assertIn("SYSTEM (was on, now off)", changed.text)
        detail = harness.api("get", api + "/recovery/detail").json()
        self.assertIn("SYSTEM", detail["prompt"]["system"])
        reply = get_rows(("NARRATOR", "MIRA waited."), ("SYSTEM", "[Rank up!]"),
                         ("SPOKEN", "Ready?"), ("NARRATOR", "MIRA asked."))
        before = harness.snapshot()
        invalid = harness.api("post", api + "/inject", {"chunk": 1, "entries": get_rows(("OTHER", source))})
        self.assertEqual(422, invalid.status_code)
        self.assertIn("SYSTEM", invalid.text)
        bad = [reply[0], dict(reply[1], text="[Rank up?]"), *reply[2:]]
        self.assertEqual(422, harness.api("post", api + "/inject", {"chunk": 1, "entries": bad}).status_code)
        self.assertEqual(before, harness.snapshot())
        response = harness.api("post", api + "/inject", {"chunk": 1, "entries": reply})
        self.assertEqual(200, response.status_code, response.text)
        response = harness.api("post", api + "/retry", {})
        self.assertEqual(200, response.status_code, response.text)
        command = harness.scheduled[-1][4]
        self.assertIn("--model-system", command)
        calls = []
        self.assertEqual(0, harness.worker(command, _factory(_payloads(), calls=calls)))
        self.assertNotIn("segment", calls)
        self.assertEqual("SYSTEM", harness.rows()[1]["speaker"])

    def test_old_run_stays_off_after_setup_opts_in(self):
        source = "Level up!"
        harness = _Harness({}, config=_config(force_segment_llm=True), source_text=source)
        self.addCleanup(harness.close)
        command, _, _, receipt = harness.admit()
        self.assertNotIn("model_system", receipt["spec"]["params"])
        self.assertNotEqual(0, harness.worker(command, _factory(_payloads(), fail=("segment",)), policy="fail"))
        path = harness.root / "state.json"
        atomic_json_write({**json.loads(path.read_bytes()), "model_system": True}, path)
        api = "/api/generate_script"
        response = harness.api("post", api, {})
        self.assertEqual(409, response.status_code, response.text)
        self.assertIn("SYSTEM (was off, now on)", response.text)
        response = harness.api("post", api + "/inject", {"chunk": 1, "entries": get_rows(("SYSTEM", source))})
        self.assertEqual(422, response.status_code, response.text)
        self.assertEqual(200, harness.api("post", api + "/retry", {}).status_code)
        self.assertNotIn("--model-system", harness.scheduled[-1][4])

    def test_system_on_a_borderline_angle_line_keeps_the_editor_choice(self):
        source = "<Menu>\n\n<Map>\n\n“Stop,” Mara said."
        reply = get_rows(("SYSTEM", "<Menu>"), ("NARRATOR", "<Map>"),
                         ("SPOKEN", "Stop,"), ("NARRATOR", "Mara said."))
        rows, _ = support.run_book("auto", source, reply, model_system=True, bracket_roles={"angle": "speech"})
        self.assertEqual("SYSTEM", rows[0]["speaker"])
        self.assertEqual({"model": "story", "role": "system", "origin": "model"}, rows[0]["html_choice"])
        self.assertEqual("html", rows[1]["html_choice"]["model"])

    def test_saved_book_keeps_the_switch_and_new_input_resets_it(self):
        from tests.test_saved_book_publication import SavedBookPublicationTests
        from fastapi.testclient import TestClient
        with SavedBookPublicationTests().fixture() as (root, api), TestClient(api) as client, contextlib.ExitStack() as stack:
            for key in ("AUDIOBOOK_PATH", "M4B_PATH", "CHUNKS_PATH"):
                stack.enter_context(patch.object(scripts_library, key, str(
                    root / Path(getattr(scripts_library, key)).name)))
            path = root / "state.json"
            path.write_text(json.dumps({"active_book_id": "book", "model_system": True}))
            self.assertEqual(200, client.post("/api/scripts/save", json={"name": "story"}).status_code)
            path.write_text(json.dumps({"active_book_id": "other"}))
            self.assertEqual(200, client.post("/api/scripts/load", json={"name": "story"}).status_code)
            self.assertIs(json.loads(path.read_bytes())["model_system"], True)
            source = root / "other.txt"
            source.write_text("A different story.")
            book_state_transaction.apply_book_input_selection(str(root), str(source), "other")
            self.assertNotIn("model_system", json.loads(path.read_bytes()))

    def test_batch_jobs_send_the_flag_only_for_the_selected_book(self):
        request = script.BatchScriptRequest(tasks=[script.BatchScriptTask(filename="a.txt", model_system=True),
                                                   script.BatchScriptTask(filename="b.txt")])
        self.assertNotIn("model_system", request.tasks[1].model_dump())
        with tempfile.TemporaryDirectory() as tmp, patch.object(script, "UPLOADS_DIR", tmp), \
                patch.object(script, "SCRIPTS_DIR", tmp):
            for task in request.tasks:
                (Path(tmp) / task.filename).write_text("Energy restored.")
            jobs = script.get_batch_script_request_jobs(request, _config())
            for job, enabled in zip(jobs, (True, False), strict=True):
                with patch.object(script, "_stream_subprocess_to_logs", return_value=(0, [])) as launch:
                    script._run_batch_script_from_snapshot(
                        dict(job, index=0, safe_stem="result"), {"logs": [], "tasks": [{}]},
                        None, {}, job["input_path"], "digest", None, "config")
                self.assertEqual(enabled, "--model-system" in launch.call_args.args[0])

    def test_native_cli_reads_the_flag_without_a_receipt(self):
        harness = _Harness({}, config=_config(), source_text="Level up!")
        self.addCleanup(harness.close)
        command = harness.admit_legacy() + ["--model-system"]
        payloads = dict(_payloads(), segment_by_source={"Level up!": get_rows(("SYSTEM", "Level up!"))})
        self.assertEqual(0, harness.worker(command, _factory(payloads)))
        self.assertEqual("SYSTEM", harness.rows()[0]["speaker"])

    def test_snapshot_uses_the_admitted_choice(self):
        from fastapi.testclient import TestClient
        from tests.test_snapshot_publication_source import SnapshotPublicationSourceTests
        with SnapshotPublicationSourceTests().fixture() as (root, api, _), TestClient(api) as client:
            state = root / "state.json"
            atomic_json_write({**json.loads(state.read_bytes()), "script_generation_options": {"model_system": True}},
                              state)
            response = client.post("/api/generate_script/snapshot", json={"name": "snapshot"})
            self.assertEqual(200, response.status_code, response.text)
            self.assertTrue(json.loads((root / "scripts" / "snapshot.meta.json").read_bytes())["model_system"])

    def test_setup_javascript_round_trip(self):
        html = (setup.STATIC / "index.html").read_text(encoding="utf-8")
        self.assertIn('id="tp-bracket-model-system"', html)
        ui.ApiErrorTranslationJsTests.run_js(self, setup.BRACKET_SETUP + r"""
const input=group.appendChild(new Element('input',{id:'tp-bracket-model-system'}));
context.API.post=async (path,body)=>{
    posts.push([path,body]);
    return response={...response,...body};
};
await switchBook('A.txt');
assert.strictEqual(input.checked,false);
input.checked=true;
await group.onchange();
assert.strictEqual(posts[0][1].model_system,true);
assert.strictEqual(posts[0][1].expected_book_token,'A');
await switchBook('A.txt');
assert.strictEqual(input.checked,true);
select('square').value='system';
await group.onchange();
assert.strictEqual(posts[1][1].model_system,true);
input.checked=false;
await group.onchange();
assert.strictEqual(posts[2][1].model_system,false);
response={...view('B'),model_system:true};
await switchBook('B.txt');
assert.strictEqual(input.checked,true);
response=view('C');
await switchBook('C.txt');
assert.strictEqual(input.checked,false);
""")
