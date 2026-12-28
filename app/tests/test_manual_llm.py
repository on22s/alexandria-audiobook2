"""Manual transport (#593): the user is the model. The client hands each
request to the data dir and waits; the endpoints are how the reply comes
back; the pipeline's own validation gates it."""
import asyncio
import contextlib
import json
import os
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from unittest.mock import patch

import core
import llm_provider
from llm_provider import ManualClient, make_llm_client
from routers import script
from tests.llm_provider_family import LLM_PROVIDER_FAMILY
from tests.test_support import HANG_SECONDS
from tests.refactor_patch_helpers import patch_family
from tests.script_router_family import SCRIPT_ROUTER_FAMILY


def _answer_when_pending(client, content, mismatch_first=False, previous_id=None, seen=None):
    """A thread standing in for the user: waits for pending.json, replies."""
    from utils import atomic_json_write, file_lock, safe_load_json
    stopped = threading.Event()
    failures = []
    def run():
        try:
            for _ in range(200):
                if stopped.wait(.02):
                    return
                if not os.path.isdir(client.dir):
                    continue
                with file_lock(client.pending_path):
                    req = safe_load_json(client.pending_path, None)
                    if isinstance(req, dict) and req.get("id") and req["id"] != previous_id:
                        break
            else:
                raise TimeoutError("manual fixture did not receive a pending request")
            if seen is not None:
                seen.update(req)
            if mismatch_first:
                with file_lock(client.pending_path):
                    atomic_json_write({"id": "not-this-one", "content": "stale"}, client.response_path)
                if stopped.wait(.1):
                    return
            with file_lock(client.pending_path):
                atomic_json_write({"id": req["id"], "content": content}, client.response_path)
        except Exception as error:
            failures.append(error)
    thread = threading.Thread(target=run, daemon=True)
    thread._manual_reply_stop = stopped
    thread._manual_reply_failures = failures
    thread.start()
    return thread


@contextlib.contextmanager
def _answer_pending(client, content, **kwargs):
    thread = _answer_when_pending(client, content, **kwargs)
    try:
        yield thread
    finally:
        thread._manual_reply_stop.set()
        thread.join()
        if thread._manual_reply_failures:
            raise AssertionError("manual reply fixture failed") from thread._manual_reply_failures[0]


class ManualClientTests(unittest.TestCase):

    def test_unreadable_pending_preserves_live_owner_and_answerability(self):
        from pathlib import Path
        from manual_llm_context import apply_manual_cancellation
        from utils import file_lock
        with tempfile.TemporaryDirectory() as directory:
            first = ManualClient(directory)
            second = ManualClient(directory)
            first.POLL_SECONDS = second.POLL_SECONDS = .01
            stopped = threading.Event()
            answers = {}
            failures = []
            def request_first():
                try:
                    with apply_manual_cancellation(stopped.is_set):
                        answers['first'] = first.create(model='fixture', messages=[]).choices[0].message.content
                except Exception as error:
                    failures.append(error)
            worker = threading.Thread(target=request_first, daemon=True)
            worker.start()
            try:
                deadline = time.monotonic() + 3
                while not os.path.exists(first.pending_path) and time.monotonic() < deadline:
                    time.sleep(.01)
                with file_lock(first.pending_path):
                    original = Path(first.pending_path).read_bytes()
                pending = json.loads(original)
                original_open = open
                def fail_pending_read(path, *args, **kwargs):
                    if os.fspath(path) == first.pending_path:
                        raise PermissionError('synthetic sharing violation')
                    return original_open(path, *args, **kwargs)
                deadline = time.monotonic() + 1
                with patch('builtins.open', side_effect=fail_pending_read), \
                     apply_manual_cancellation(lambda: time.monotonic() >= deadline):
                    with self.assertRaises(core.AppError) as raised:
                        second.create(model='fixture', messages=[])
                self.assertEqual(503, raised.exception.status_code)
                self.assertEqual('error.manual_llm.pending_read_failed', raised.exception.message_key)
                self.assertEqual(original, Path(first.pending_path).read_bytes())
                self.assertTrue(llm_provider.is_manual_request_owner_alive(pending))
                with patch_family(SCRIPT_ROUTER_FAMILY, 'DATA_DIR', directory):
                    accepted = asyncio.run(script.manual_llm_response(
                        script.ManualReply(id=pending['id'], content='Still answerable')))
                self.assertTrue(accepted['accepted'])
                worker.join(3)
                self.assertFalse(worker.is_alive())
                self.assertEqual({'first': 'Still answerable'}, answers)
                self.assertEqual([], failures)
                self.assertFalse(os.path.exists(first.pending_path))
            finally:
                stopped.set()
                worker.join(3)
                self.assertFalse(worker.is_alive())

    def test_corrupt_pending_is_not_replaceable(self):
        from pathlib import Path
        from manual_llm_context import apply_manual_cancellation
        for contents in (b'{', b'null', b'[]', b'{}', b'{"id": ""}', b'\xff'):
            with self.subTest(contents=contents), tempfile.TemporaryDirectory() as directory:
                client = ManualClient(directory)
                os.makedirs(client.dir, exist_ok=True)
                Path(client.pending_path).write_bytes(contents)
                deadline = time.monotonic() + 1
                with apply_manual_cancellation(lambda: time.monotonic() >= deadline):
                    with self.assertRaises(core.AppError) as raised:
                        client.create(model='fixture', messages=[])
                self.assertEqual(503, raised.exception.status_code)
                self.assertEqual('error.manual_llm.pending_corrupt', raised.exception.message_key)
                self.assertIn('manual_llm/pending.json', raised.exception.detail)
                self.assertIn('Cancel the manual request (or restart the app)', raised.exception.detail)
                self.assertIn('delete or rename this file', raised.exception.detail)
                self.assertNotIn(directory, raised.exception.detail)
                self.assertEqual(contents, Path(client.pending_path).read_bytes())
                self.assertFalse(os.path.exists(client.response_path))

    def test_cleanup_storage_error_preserves_original_failure_and_logs_request(self):
        from pathlib import Path
        for failure in (PermissionError('synthetic sharing violation'), ValueError('synthetic corrupt JSON')):
            with self.subTest(failure=failure), tempfile.TemporaryDirectory() as directory:
                client = ManualClient(directory)
                primary = RuntimeError('synthetic body failure')
                observed = {}
                original_open = open
                def fail_reads(path, *args, **kwargs):
                    if os.fspath(path) == client.response_path:
                        observed['bytes'] = Path(client.pending_path).read_bytes()
                        observed['pending'] = json.loads(observed['bytes'])
                        raise primary
                    if os.fspath(path) == client.pending_path and observed:
                        raise failure
                    return original_open(path, *args, **kwargs)
                with patch('builtins.open', side_effect=fail_reads), \
                     self.assertLogs('AlexandriaUI', level='ERROR') as logs:
                    with self.assertRaises(RuntimeError) as raised:
                        client.create(model='fixture', messages=[])
                self.assertIs(primary, raised.exception)
                self.assertEqual(observed['bytes'], Path(client.pending_path).read_bytes())
                self.assertFalse(llm_provider.is_manual_request_owner_alive(observed['pending']))
                self.assertIn(observed['pending']['id'], '\n'.join(logs.output))
                expected_key = ('error.manual_llm.pending_read_failed' if isinstance(failure, OSError)
                                else 'error.manual_llm.pending_corrupt')
                self.assertIn(expected_key, '\n'.join(logs.output))

    def test_cleanup_storage_error_after_success_is_logged_and_still_raised(self):
        import io
        from pathlib import Path
        with tempfile.TemporaryDirectory() as directory:
            client = ManualClient(directory)
            observed = {}
            original_open = open
            def answer_then_fail_cleanup(path, *args, **kwargs):
                if os.fspath(path) == client.response_path:
                    observed['bytes'] = Path(client.pending_path).read_bytes()
                    observed['pending'] = json.loads(observed['bytes'])
                    return io.StringIO(json.dumps({'id': observed['pending']['id'], 'content': 'Answer'}))
                if os.fspath(path) == client.pending_path and observed:
                    raise PermissionError('synthetic cleanup sharing violation')
                return original_open(path, *args, **kwargs)
            with patch('builtins.open', side_effect=answer_then_fail_cleanup), \
                 self.assertLogs('AlexandriaUI', level='ERROR') as logs:
                with self.assertRaises(core.AppError) as raised:
                    client.create(model='fixture', messages=[])
            self.assertEqual('error.manual_llm.pending_read_failed', raised.exception.message_key)
            self.assertEqual(observed['bytes'], Path(client.pending_path).read_bytes())
            self.assertFalse(llm_provider.is_manual_request_owner_alive(observed['pending']))
            self.assertIn(observed['pending']['id'], '\n'.join(logs.output))

    def test_failed_atomic_replacement_preserves_stale_pending(self):
        import errno
        from pathlib import Path
        from utils import atomic_json_write
        with tempfile.TemporaryDirectory() as tmp:
            client = ManualClient(tmp)
            os.makedirs(client.dir)
            stale = {"id": "abandoned", "owner_pid": 99999999, "owner_thread": 1}
            atomic_json_write(stale, client.pending_path)
            original = Path(client.pending_path).read_bytes()
            with patch("os.replace", side_effect=OSError(errno.EIO, "synthetic replace failure")):
                with self.assertRaisesRegex(OSError, "synthetic replace failure"):
                    client.create(model="fixture", messages=[])
            self.assertEqual(original, Path(client.pending_path).read_bytes())
            self.assertEqual([], list(Path(client.dir).glob(".tmp_*")))

    def test_stale_replacement_waits_for_pending_reader_to_close(self):
        import builtins
        from utils import atomic_json_write, file_lock
        reader_open = threading.Event()
        release_reader = threading.Event()
        writer_waiting = threading.Event()
        mutated = threading.Event()
        cancelled = threading.Event()
        failures = []
        results = {}
        real_open = builtins.open
        real_remove = os.remove
        real_replace = os.replace
        with tempfile.TemporaryDirectory() as tmp:
            client = ManualClient(tmp)
            client.POLL_SECONDS = .01
            os.makedirs(client.dir)
            stale = {"id": "abandoned", "owner_pid": 99999999, "owner_thread": 1}
            atomic_json_write(stale, client.pending_path)

            @contextlib.contextmanager
            def hold_reader(path, *args, **kwargs):
                with real_open(path, *args, **kwargs) as handle:
                    if (os.fspath(path) == client.pending_path
                            and threading.current_thread() is reader):
                        reader_open.set()
                        if not release_reader.wait(3):
                            raise TimeoutError("pending reader was not released")
                    yield handle

            @contextlib.contextmanager
            def observe_lock(path, *args, **kwargs):
                if threading.current_thread() is writer:
                    writer_waiting.set()
                with file_lock(path, *args, **kwargs):
                    yield

            def remove(path, *args, **kwargs):
                if os.fspath(path) == client.pending_path:
                    mutated.set()
                return real_remove(path, *args, **kwargs)

            def replace(source, target, *args, **kwargs):
                if os.fspath(target) == client.pending_path:
                    mutated.set()
                return real_replace(source, target, *args, **kwargs)

            def read():
                try:
                    results["stale"] = script.read_manual_pending()
                except Exception as error:
                    failures.append(error)

            def create():
                try:
                    with llm_provider.apply_manual_cancellation(cancelled.is_set):
                        results["reply"] = client.create(model="fixture", messages=[])
                except llm_provider.ManualRequestCancelled:
                    pass
                except Exception as error:
                    failures.append(error)

            reader = threading.Thread(target=read)
            writer = threading.Thread(target=create)
            with patch_family(SCRIPT_ROUTER_FAMILY, "DATA_DIR", tmp), \
                 patch("builtins.open", side_effect=hold_reader), \
                 patch("utils.file_lock", side_effect=observe_lock), \
                 patch_family(SCRIPT_ROUTER_FAMILY, "file_lock", side_effect=observe_lock), \
                 patch("os.remove", side_effect=remove), \
                 patch("os.replace", side_effect=replace):
                reader.start()
                try:
                    self.assertTrue(reader_open.wait(3))
                    writer.start()
                    self.assertTrue(writer_waiting.wait(3))
                    self.assertFalse(mutated.wait(.15), "writer mutated an open pending reader")
                    release_reader.set()
                    reader.join(3)
                    self.assertFalse(reader.is_alive())
                    deadline = time.monotonic() + 3
                    pending = None
                    while time.monotonic() < deadline:
                        pending = script.read_manual_pending()
                        if pending:
                            break
                        time.sleep(.01)
                    self.assertIsNotNone(pending)
                    self.assertNotEqual(stale["id"], pending["id"])
                    with file_lock(client.pending_path):
                        atomic_json_write({"id": pending["id"], "content": "fresh"}, client.response_path)
                    writer.join(3)
                    self.assertFalse(writer.is_alive())
                    self.assertEqual([], failures)
                    self.assertIsNone(results["stale"])
                    self.assertEqual("fresh", results["reply"].choices[0].message.content)
                    self.assertFalse(os.path.exists(client.pending_path))
                    self.assertFalse(os.path.exists(client.response_path))
                finally:
                    release_reader.set()
                    cancelled.set()
                    reader.join(3)
                    if writer.ident is not None:
                        writer.join(3)
                    self.assertFalse(reader.is_alive())
                    self.assertFalse(writer.is_alive())

    def test_review_portion_reassignment_preserves_metadata_through_manual_transport(self):
        from contextlib import redirect_stdout
        import io
        from generate_script import LLMGenParams
        from review_script import review_batch
        source = [{'speaker': 'NARRATOR', 'text': 'Rain fell. Please open the gate.',
                   'instruct': '', 'spoken': False, 'source_span': [0, 32]},
                  {'speaker': 'ALICE', 'text': 'Take the blue cup.', 'instruct': '',
                   'spoken': True, 'source_span': [34, 52], 'pause_after': 700}]
        reply = [{'speaker': 'NARRATOR', 'text': 'Rain fell.', 'instruct': ''},
                 {'speaker': 'ALICE', 'text': 'Please open the gate. Take the blue cup.', 'instruct': ''}]
        with tempfile.TemporaryDirectory() as directory, redirect_stdout(io.StringIO()):
            client = ManualClient(directory); client.POLL_SECONDS = .01
            with _answer_pending(client, json.dumps(reply)):
                output = review_batch(client, 'manual', source, 1, 1, LLMGenParams(), max_retries=0,
                    source_text='Rain fell. Please open the gate.\n\nTake the blue cup.')
            self.assertEqual([{**source[0], 'text': 'Rain fell.', 'source_span': [0, 10]},
                              {**source[0], 'text': 'Please open the gate.', 'speaker': 'ALICE',
                               'spoken': True, 'source_span': [11, 32]},
                              source[1]], output)
            self.assertFalse(os.path.exists(client.pending_path))
            self.assertFalse(os.path.exists(client.response_path))

    def test_cancelled_call_does_not_bind_cancellation_to_a_reused_client(self):
        from llm_provider import apply_manual_cancellation, ManualRequestCancelled
        with tempfile.TemporaryDirectory() as tmp:
            client = ManualClient(tmp);client.POLL_SECONDS = .01
            with apply_manual_cancellation(lambda: True):
                with self.assertRaises(ManualRequestCancelled):
                    client.create(model='fixture',messages=[])
            self.assertFalse(os.path.exists(client.pending_path))
            with _answer_pending(client, 'fresh response'):
                response = client.create(model='fixture',messages=[])
            self.assertEqual('fresh response',response.choices[0].message.content)
            self.assertFalse(os.path.exists(client.pending_path))

    def test_exception_releases_owned_request_and_thread_ident_reuse_cannot_revive_it(self):
        from pathlib import Path
        from types import SimpleNamespace
        import builtins
        real_open = builtins.open
        with tempfile.TemporaryDirectory() as tmp:
            client = ManualClient(tmp); client.POLL_SECONDS = .01
            observed = []
            def fail_response(path, *args, **kwargs):
                if os.path.abspath(os.fspath(path)) == os.path.abspath(client.response_path):
                    observed.append(json.loads(Path(client.pending_path).read_text()))
                    raise PermissionError('synthetic response-read failure')
                return real_open(path, *args, **kwargs)
            with patch('builtins.open', side_effect=fail_response):
                with self.assertRaisesRegex(PermissionError, 'response-read'):
                    client.create(model='fixture', messages=[])
            abandoned = observed[0]
            unrelated = SimpleNamespace(ident=abandoned['owner_thread'], is_alive=lambda: True)
            with patch.object(llm_provider.threading, 'enumerate', return_value=[unrelated]):
                self.assertFalse(llm_provider.is_manual_request_owner_alive(abandoned))
            self.assertFalse(os.path.exists(client.pending_path))
            with _answer_pending(client, 'fresh response'):
                result = client.create(model='fixture', messages=[])
            self.assertEqual('fresh response', result.choices[0].message.content)
            self.assertFalse(os.path.exists(client.pending_path))

    def test_posix_probe_does_not_terminate_real_child(self):
        child = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(30)'])
        identity = llm_provider.get_manual_process_identity(child.pid)
        try:
            self.assertTrue(llm_provider.is_manual_request_owner_alive({'owner_pid': child.pid, 'owner_process_identity': identity}))
            self.assertIsNone(child.poll())
        finally:
            child.terminate(); child.wait(timeout=3)
        self.assertFalse(llm_provider.is_manual_request_owner_alive({'owner_pid': child.pid, 'owner_process_identity': identity}))

    def test_windows_owner_probe_queries_birth_time_without_sending_a_signal(self):
        import ctypes
        from ctypes import wintypes
        from types import SimpleNamespace
        from unittest.mock import Mock
        def read_times(_handle, created, *_rest):
            ctypes.cast(created, ctypes.POINTER(wintypes.FILETIME)).contents.dwLowDateTime = 42
            return 1
        for wait_result, alive in ((258, True), (0, False)):
            with self.subTest(wait_result=wait_result):
                api = SimpleNamespace(OpenProcess=Mock(return_value=123),
                    WaitForSingleObject=Mock(return_value=wait_result),
                    GetProcessTimes=Mock(side_effect=read_times), CloseHandle=Mock(return_value=1))
                with patch.object(llm_provider.os, 'name', 'nt'), \
                     patch.object(ctypes, 'WinDLL', return_value=api, create=True), \
                     patch.object(llm_provider.os, 'kill', side_effect=AssertionError('destructive signal')):
                    self.assertEqual(alive, llm_provider.is_manual_request_owner_alive(
                        {'owner_pid':98765, 'owner_process_identity':'windows:42'}))
                api.OpenProcess.assert_called_once_with(0x101000, False, 98765)
                api.WaitForSingleObject.assert_called_once_with(123, 0)
                api.CloseHandle.assert_called_once_with(123)
        for error in (87, 5, 6):
            api = SimpleNamespace(OpenProcess=Mock(return_value=0), WaitForSingleObject=Mock(),
                                  GetProcessTimes=Mock(), CloseHandle=Mock())
            with patch.object(llm_provider.os, 'name', 'nt'), \
                 patch.object(ctypes, 'WinDLL', return_value=api, create=True), \
                 patch.object(ctypes, 'get_last_error', return_value=error, create=True):
                if error == 87:
                    self.assertIsNone(llm_provider.get_manual_process_identity(98765))
                else:
                    with self.assertRaises(OSError):
                        llm_provider.get_manual_process_identity(98765)
            api.GetProcessTimes.assert_not_called(); api.CloseHandle.assert_not_called()
        for wait_result, read_result in ((0xffffffff, 1), (258, 0)):
            api = SimpleNamespace(OpenProcess=Mock(return_value=123),
                WaitForSingleObject=Mock(return_value=wait_result), GetProcessTimes=Mock(return_value=read_result),
                CloseHandle=Mock(return_value=1))
            with patch.object(llm_provider.os, 'name', 'nt'), \
                 patch.object(ctypes, 'WinDLL', return_value=api, create=True), \
                 patch.object(ctypes, 'get_last_error', return_value=6, create=True):
                with self.assertRaises(OSError):
                    llm_provider.get_manual_process_identity(98765)
            api.CloseHandle.assert_called_once_with(123)

    def test_non_object_replies_keep_request_pending_until_valid_reply(self):
        import io
        from contextlib import redirect_stdout
        with tempfile.TemporaryDirectory() as tmp:
            client = ManualClient(tmp)
            bad_replies = [None, "bad", ["bad"]]
            pending_id = None
            polls = 0

            def publish_response(_seconds):
                nonlocal pending_id, polls
                polls += 1
                self.assertLessEqual(polls, 4, "client never accepted the valid response")
                self.assertFalse(os.path.exists(client.response_path))
                with open(client.pending_path) as handle:
                    pending = json.load(handle)
                if pending_id is None:
                    pending_id = pending["id"]
                self.assertEqual(pending_id, pending["id"])
                reply = bad_replies.pop(0) if bad_replies else {"id": pending_id, "content": "valid"}
                with open(client.response_path, "w") as handle:
                    json.dump(reply, handle)

            output = io.StringIO()
            with patch.object(llm_provider.time, "sleep", side_effect=publish_response), \
                 redirect_stdout(output):
                response = client.create(model="test", messages=[])
            self.assertEqual("valid", response.choices[0].message.content)
            self.assertEqual(4, polls)
            self.assertEqual(3, output.getvalue().count("JSON object"))
            self.assertEqual(1, client.sequence)
            self.assertFalse(os.path.exists(client.pending_path))
            self.assertFalse(os.path.exists(client.response_path))


    def test_dead_request_owner_is_replaced_when_a_new_request_starts(self):
        with tempfile.TemporaryDirectory() as tmp:
            client = ManualClient(tmp)
            client.POLL_SECONDS = 0.01
            os.makedirs(client.dir, exist_ok=True)
            with open(client.pending_path, "w", encoding="utf-8") as target:
                json.dump({"id": "abandoned", "owner_pid": 99999999,
                           "owner_thread": 1}, target)
            with open(client.response_path, "w", encoding="utf-8") as target:
                json.dump({"id": "abandoned", "content": "stale"}, target)
            with _answer_pending(client, "fresh", previous_id="abandoned"):
                answer = client.create(model="m", messages=[])
            self.assertEqual("fresh", answer.choices[0].message.content)
            self.assertFalse(os.path.exists(client.pending_path))

    def test_second_client_waits_without_erasing_first_pending_request(self):
        with tempfile.TemporaryDirectory() as tmp:
            first = ManualClient(tmp)
            first.POLL_SECONDS = 0.01
            answers = {}
            one = threading.Thread(target=lambda: answers.update(
                first=first.create(model="m", messages=[{"role": "user", "content": "first"}])
                .choices[0].message.content), daemon=True)
            one.start()
            for _ in range(200):
                if os.path.exists(first.pending_path):
                    break
                time.sleep(0.01)
            with open(first.pending_path, encoding="utf-8") as source:
                first_request = json.load(source)

            with patch("utils.get_runtime_data_dir", return_value=tmp):
                second = make_llm_client({"transport": "manual"}, 10)
            second.POLL_SECONDS = 0.01
            with open(first.pending_path, encoding="utf-8") as source:
                self.assertEqual(first_request, json.load(source))

            two = threading.Thread(target=lambda: answers.update(
                second=second.create(model="m", messages=[{"role": "user", "content": "second"}])
                .choices[0].message.content), daemon=True)
            two.start()
            time.sleep(0.05)
            with open(first.pending_path, encoding="utf-8") as source:
                self.assertEqual(first_request["id"], json.load(source)["id"])
            self.assertTrue(two.is_alive())

            with open(first.response_path, "w", encoding="utf-8") as target:
                json.dump({"id": first_request["id"], "content": "one"}, target)
            one.join(2)
            self.assertFalse(one.is_alive())
            second_request = None
            for _ in range(200):
                try:
                    with open(second.pending_path, encoding="utf-8") as source:
                        pending = json.load(source)
                    if pending["id"] != first_request["id"]:
                        second_request = pending
                        break
                except FileNotFoundError:
                    pass
                time.sleep(0.01)
            self.assertIsNotNone(second_request)
            with open(second.response_path, "w", encoding="utf-8") as target:
                json.dump({"id": second_request["id"], "content": "two"}, target)
            two.join(2)
            self.assertFalse(two.is_alive())
            self.assertEqual({"first": "one", "second": "two"}, answers)

    def test_request_is_written_reply_is_returned_and_files_are_cleaned(self):
        with tempfile.TemporaryDirectory() as tmp:
            client = ManualClient(tmp)
            with _answer_pending(client, '[{"n": 0, "speaker": "ELENA"}]'):
                response = client.chat.completions.create(
                    model="m", messages=[{"role": "system", "content": "S"}, {"role": "user", "content": "U"}],
                    temperature=0, max_tokens=500, response_format={"type": "json_schema"})
            self.assertEqual('[{"n": 0, "speaker": "ELENA"}]', response.choices[0].message.content)
            self.assertEqual("stop", response.choices[0].finish_reason)
            self.assertFalse(os.path.exists(client.pending_path))
            self.assertFalse(os.path.exists(client.response_path))

    def test_the_request_file_carries_the_exact_messages_and_a_sequence(self):
        with tempfile.TemporaryDirectory() as tmp:
            client = ManualClient(tmp)
            seen = {}

            with _answer_pending(client, "ok", seen=seen):
                client.create(model="m", messages=[{"role": "user", "content": "hello"}], temperature=0.1)
            self.assertEqual([{"role": "user", "content": "hello"}], seen["messages"])
            self.assertEqual(1, seen["sequence"])
            self.assertEqual(0.1, seen["params"]["temperature"])
            self.assertFalse(seen["params"]["json_schema"])
            with _answer_pending(client, "two"):
                client.create(model="m", messages=[])
            self.assertEqual(2, client.sequence)

    def test_pending_artifact_preserves_completion_contract_and_schema(self):
        import copy
        with tempfile.TemporaryDirectory() as tmp:
            client = ManualClient(tmp)
            schema = {"type": "json_schema", "json_schema": {
                "name": "annotation", "strict": True, "schema": {
                    "type": "object", "properties": {"speaker": {"type": "string"}},
                    "required": ["speaker"], "additionalProperties": False}}}
            kwargs = {"model": "o3", "messages": [{"role": "user", "content": "hello"}],
                      "max_completion_tokens": 512, "response_format": schema,
                      "top_p": 0.8, "seed": 123,
                      "extra_body": {"reasoning_effort": "high", "top_k": 20},
                      "timeout": object(), "extra_headers": {"Authorization": "secret"}}
            original = copy.deepcopy({k: v for k, v in kwargs.items() if k != "timeout"})
            seen = {}

            def answer(_seconds):
                self.assertFalse(seen, "request did not accept the matching reply")
                with open(client.pending_path, encoding="utf-8") as handle:
                    seen.update(json.load(handle))
                with open(client.response_path, "w", encoding="utf-8") as handle:
                    json.dump({"id": seen["id"], "content": '{"speaker":"NARRATOR"}'}, handle)

            with patch.object(llm_provider.time, "sleep", side_effect=answer):
                result = client.create(**kwargs)
            for key in ("max_completion_tokens", "response_format", "top_p", "seed", "extra_body"):
                self.assertEqual(kwargs[key], seen["params"][key])
            self.assertTrue(seen["params"]["json_schema"])
            self.assertNotIn("timeout", seen["params"])
            self.assertNotIn("extra_headers", seen["params"])
            self.assertNotIn("messages", seen["params"])
            self.assertEqual(kwargs["messages"], seen["messages"])
            self.assertEqual('{"speaker":"NARRATOR"}', result.choices[0].message.content)
            self.assertEqual(original, {k: v for k, v in kwargs.items() if k != "timeout"})
            self.assertFalse(os.path.exists(client.pending_path))
            self.assertFalse(os.path.exists(client.response_path))

    def test_a_reply_to_another_request_is_ignored(self):
        with tempfile.TemporaryDirectory() as tmp:
            client = ManualClient(tmp)
            with _answer_pending(client, "right", mismatch_first=True):
                response = client.create(model="m", messages=[])
            self.assertEqual("right", response.choices[0].message.content)

    def test_dispatch_returns_the_manual_client_only_for_that_transport(self):
        self.assertIsInstance(make_llm_client({"transport": "manual", "base_url": "http://x/v1",
                                               "api_key": "k", "model_name": "m"}, 10), ManualClient)
        self.assertIsInstance(make_llm_client({"base_url": "http://localhost:1234/v1",
                                               "api_key": "k", "model_name": "m"}, 10),
                              llm_provider.ConfiguredOpenAI)
        manual = make_llm_client({"transport": "manual"}, 10)
        self.assertIs(manual, manual.with_options(timeout=5))

    def test_a_manual_profile_is_never_on_this_gpu(self):
        config = {"llm_mode": "local", "llm": {"base_url": "http://localhost:1234/v1", "api_key": "k",
                                                 "model_name": "m", "transport": "manual"}}
        with patch.object(core, "load_app_config", return_value=config):
            self.assertFalse(core.llm_is_on_this_gpu())
        config["llm"]["transport"] = "http"
        with patch.object(core, "load_app_config", return_value=config):
            self.assertTrue(core.llm_is_on_this_gpu())


class ManualThreePassTests(unittest.TestCase):
    def test_a_three_pass_run_completes_with_a_person_answering_every_request(self):
        """Run the native file-reply fixture in an owned, bounded CPU child."""
        code = (
            "from tests.test_manual_llm import ManualThreePassTests; "
            "ManualThreePassTests()._run_manual_three_pass_fixture()"
        )
        env = {**os.environ, "PYTHONPATH": os.pathsep.join(os.path.abspath(path) for path in sys.path)}
        try:
            result = subprocess.run([sys.executable, "-c", code], env=env,
                                    capture_output=True, text=True, timeout=HANG_SECONDS)
        except subprocess.TimeoutExpired as error:
            self.fail(f"Manual three-pass fixture timed out: {error.stdout!r} {error.stderr!r}")
        self.assertEqual(0, result.returncode, result.stdout + result.stderr)

    def _run_manual_three_pass_fixture(self):
        """No HTTP: each request lands in the data dir, a stand-in user replies,
        the pipeline validates and moves on. Same three answers as the fake
        client fixtures elsewhere, delivered through the files."""
        import contextlib
        import faulthandler
        import three_pass_generate as tp
        from generate_script import LLMGenParams
        from utils import atomic_json_write, file_lock, safe_load_json
        source = "Elena entered the cold room. \"Tell me the truth.\""
        answers = [
            json.dumps([{"type": "NARRATOR", "text": "Elena entered the cold room."},
                        {"type": "SPOKEN", "text": "Tell me the truth."}]),
            json.dumps([{"n": 0, "head": "Elena entered the", "speaker": "NARRATOR"},
                        {"n": 1, "head": "Tell me the", "speaker": "ELENA"}]),
            json.dumps([{"n": 0, "head": "Elena entered the", "instruct": "Cold, still narration."},
                        {"n": 1, "head": "Tell me the", "instruct": "Firm, quiet demand."}]),
        ]
        # Arm the hang timer after heavy imports finish so slow startup does not
        # fail the fixture before the three-pass run begins (#3724).
        @contextlib.contextmanager
        def armed_hang_timer(seconds):
            faulthandler.dump_traceback_later(seconds, exit=True)
            try:
                yield
            finally:
                faulthandler.cancel_dump_traceback_later()

        with armed_hang_timer(15), tempfile.TemporaryDirectory() as tmp:
            client = ManualClient(tmp)
            client.POLL_SECONDS = .01
            sequences = []
            stopped = threading.Event()
            failures = []

            def person():
                try:
                    answered = None
                    for content in answers:
                        for _ in range(500):
                            if stopped.wait(.02):
                                return
                            if not os.path.isdir(client.dir):
                                continue
                            with file_lock(client.pending_path):
                                request = safe_load_json(client.pending_path, None)
                                if isinstance(request, dict) and request.get("id") != answered:
                                    sequences.append(request["sequence"])
                                    answered = request["id"]
                                    atomic_json_write({"id": answered, "content": content}, client.response_path)
                                    break
                        else:
                            raise TimeoutError("manual three-pass fixture did not receive a pending request")
                except Exception as error:
                    failures.append(error)
                    stopped.set()
            reply_thread = threading.Thread(target=person, daemon=True)
            reply_thread.start()
            try:
                with llm_provider.apply_manual_cancellation(stopped.is_set):
                    entries = tp.run_three_pass(client, "m", source,
                                                LLMGenParams(max_tokens=500, temperature=0.1, segmentation="llm"),
                                                chunk_size=6000)
            finally:
                stopped.set()
                reply_thread.join()
                self.assertEqual([], failures)
            self.assertFalse(os.path.exists(client.pending_path))
            self.assertFalse(os.path.exists(client.response_path))
        self.assertEqual(["Elena entered the cold room.", "Tell me the truth."],
                         [entry["text"] for entry in entries])
        self.assertTrue(all(entry.get("instruct") for entry in entries))
        self.assertEqual(["NARRATOR", "ELENA"], [e["speaker"] for e in entries])
        self.assertEqual([1, 2, 3], sequences)


class ManualEndpointTests(unittest.TestCase):
    def test_review_stage_hint_drops_previous_batch_validation_error(self):
        for marker in ('Reviewing batch 3/5 (2 entries)...',
                       'Reviewing batches 3-4/5 (2 concurrent requests)...'):
            with self.subTest(marker=marker):
                self.assertEqual(marker, script._stage_hint([
                    'Reviewing batch 2/5 (2 entries)...',
                    'Warning: BATCH 2/5 failed quality validation (attempt 1): invalid entries',
                    'Retrying... (attempt 2 of 3)', marker]))

    def test_review_stage_hint_preserves_new_validation_error(self):
        marker = 'Reviewing batch 3/5 (2 entries)...'
        warning = 'Warning: BATCH 3/5 failed quality validation (attempt 1): invalid entries'
        retry = 'Retrying... (attempt 2 of 3)'
        self.assertEqual(' · '.join((marker, warning, retry)),
                         script._stage_hint([marker, warning, retry]))

    def test_pending_and_response_round_trip_with_stage_hint(self):
        with tempfile.TemporaryDirectory() as tmp:
            client = ManualClient(tmp)
            state = script.process_state["script"]
            original = dict(state)
            try:
                state.update({"running": True, "logs": [
                    "Step 2 (speakers): window 2 of 4 - asking the model",
                    "Warning: ATTRIBUTE failed quality validation (attempt 1): expected 4 entries, got 2",
                    "Retrying... (attempt 2 of 4)"]})
                with patch_family(SCRIPT_ROUTER_FAMILY, "DATA_DIR", tmp):
                    self.assertIsNone(asyncio.run(script.manual_llm_pending())["pending"])
                    with self.assertRaises(core.AppError) as ctx:
                        asyncio.run(script.manual_llm_response(script.ManualReply(id="x", content="y")))
                    self.assertEqual(409, ctx.exception.status_code)
                    self.assertEqual("No request is waiting for a reply.", ctx.exception.detail)
                    self.assertEqual("error.manual_llm.no_pending_request", ctx.exception.message_key)
                    self.assertFalse(os.path.exists(client.dir))
                    done = {}
                    t = threading.Thread(target=lambda: done.update(
                        text=client.create(model="m", messages=[{"role": "user", "content": "Q"}])
                        .choices[0].message.content), daemon=True)
                    t.start()
                    for _ in range(200):
                        if os.path.exists(client.pending_path):
                            break
                        time.sleep(0.02)
                    status = asyncio.run(script.get_status("script"))
                    self.assertEqual(1, status["manual_request"]["sequence"])
                    self.assertIn("Retrying... (attempt 2 of 4)", status["manual_request"]["stage_hint"])
                    self.assertIn("Step 2 (speakers): window 2 of 4", status["manual_request"]["stage_hint"])
                    pending = asyncio.run(script.manual_llm_pending())["pending"]
                    self.assertEqual([{"role": "user", "content": "Q"}], pending["messages"])
                    with self.assertRaises(script.HTTPException) as ctx:
                        asyncio.run(script.manual_llm_response(script.ManualReply(id="wrong", content="y")))
                    self.assertEqual(409, ctx.exception.status_code)
                    reply = asyncio.run(script.manual_llm_response(
                        script.ManualReply(id=pending["id"], content="A")))
                    self.assertTrue(reply["accepted"])
                    t.join(5)
                    self.assertEqual("A", done.get("text"))
                    state["running"] = False
                    self.assertIsNone(asyncio.run(script.get_status("script"))["manual_request"])
            finally:
                state.clear()
                state.update(original)


class ManualPendingOwnershipTests(unittest.TestCase):
    def assert_pending_storage_error(self, method, route):
        from fastapi import FastAPI
        from fastapi.testclient import TestClient
        api = FastAPI()
        api.include_router(script.router)
        api.add_exception_handler(core.AppError, core.handle_app_error)
        for failure in (PermissionError('synthetic sharing violation'), ValueError('synthetic corrupt JSON')):
            with self.subTest(failure=failure), tempfile.TemporaryDirectory() as directory:
                path = self.write_pending(directory)
                original = path.read_bytes()
                original_open = open
                def fail_pending_read(filename, *args, **kwargs):
                    if os.fspath(filename) == str(path):
                        raise failure
                    return original_open(filename, *args, **kwargs)
                with patch_family(SCRIPT_ROUTER_FAMILY, 'DATA_DIR', directory), \
                     patch('builtins.open', side_effect=fail_pending_read):
                    with TestClient(api) as client:
                        response = client.request(method, route, **(
                            {'json': {'id': 'old-casting', 'content': 'Answer'}} if method == 'POST' else {}))
                self.assertEqual(503, response.status_code)
                expected = ({'detail': 'The pending manual LLM request could not be read. Try again.',
                             'message_key': 'error.manual_llm.pending_read_failed'}
                            if isinstance(failure, OSError) else {
                                'detail': 'The manual LLM request file manual_llm/pending.json in the data directory is corrupt. '
                                          'Cancel the manual request (or restart the app), then delete or rename '
                                          'this file before trying again.',
                                'message_key': 'error.manual_llm.pending_corrupt'})
                self.assertEqual(expected, response.json())
                self.assertEqual(original, path.read_bytes())
                self.assertFalse(path.with_name('response.json').exists())

    def test_pending_route_reports_storage_error_instead_of_no_request(self):
        self.assert_pending_storage_error('GET', '/api/manual_llm/pending')

    def test_reply_route_reports_storage_error_instead_of_no_request(self):
        self.assert_pending_storage_error('POST', '/api/manual_llm/response')

    """An old casting prompt must not become a new design task's request."""

    def test_reply_revalidates_identity_after_acquiring_slot_lock(self):
        from utils import atomic_json_write, file_lock
        with tempfile.TemporaryDirectory() as tmp:
            path = self.write_pending(tmp)

            @contextlib.contextmanager
            def replace_before_admission(target):
                with file_lock(target):
                    atomic_json_write({"id": "replacement", "sequence": 2}, path)
                    yield

            with patch_family(SCRIPT_ROUTER_FAMILY, "DATA_DIR", tmp), \
                 patch_family(SCRIPT_ROUTER_FAMILY, "file_lock", side_effect=replace_before_admission) as admission, \
                 patch_family(SCRIPT_ROUTER_FAMILY, "is_manual_request_owner_alive", return_value=True):
                with self.assertRaises(script.HTTPException) as raised:
                    asyncio.run(script.manual_llm_response(
                        script.ManualReply(id="old-casting", content="Stale answer")))
            self.assertEqual(409, raised.exception.status_code)
            admission.assert_called_once_with(str(path))
            self.assertFalse(path.with_name("response.json").exists())
            self.assertEqual("replacement", json.loads(path.read_text())["id"])

    def write_pending(self, folder, **owner):
        from pathlib import Path
        path = Path(llm_provider.manual_llm_dir(folder), "pending.json")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"id": "old-casting", "sequence": 1,
                                    "messages": [{"role": "user", "content": "Rank synthetic voices."}],
                                    **owner}), encoding="utf-8")
        return path

    def test_orphaned_prompt_is_not_attached_to_single_or_multiple_design_status(self):
        for count in (1, 3):
            with self.subTest(count=count), tempfile.TemporaryDirectory() as tmp:
                path = self.write_pending(tmp)
                original = path.read_bytes()
                states = {"persona": {"running": True, "logs": [f"Designing voice 1/{count}"]}}
                with patch_family(SCRIPT_ROUTER_FAMILY, "DATA_DIR", tmp), patch_family(SCRIPT_ROUTER_FAMILY, "process_state", states):
                    status = asyncio.run(script.get_status("persona"))
                self.assertTrue(status["running"])
                self.assertIsNone(status["manual_request"])
                self.assertEqual(original, path.read_bytes())
                self.assertNotIn("manual_request", states["persona"])

    def test_pending_endpoint_ignores_legacy_and_invalid_owners_without_deleting(self):
        for owner in ({}, {"owner_pid": True}, {"owner_pid": -1}, {"owner_pid": "123"}):
            with self.subTest(owner=owner), tempfile.TemporaryDirectory() as tmp:
                path = self.write_pending(tmp, **owner)
                original = path.read_bytes()
                with patch_family(SCRIPT_ROUTER_FAMILY, "DATA_DIR", tmp):
                    self.assertIsNone(asyncio.run(script.manual_llm_pending())["pending"])
                self.assertEqual(original, path.read_bytes())

    def test_reply_to_orphaned_prompt_is_refused_without_writing_or_deleting(self):
        from pathlib import Path
        from fastapi import FastAPI
        from fastapi.testclient import TestClient
        api = FastAPI()
        api.include_router(script.router)
        api.add_exception_handler(core.AppError, core.handle_app_error)
        with tempfile.TemporaryDirectory() as tmp:
            path = self.write_pending(tmp)
            original = path.read_bytes()
            with patch_family(SCRIPT_ROUTER_FAMILY, "DATA_DIR", tmp):
                with TestClient(api) as client:
                    refused = client.post("/api/manual_llm/response",
                                          json={"id": "old-casting", "content": "Stale answer"})
            self.assertEqual(409, refused.status_code)
            self.assertEqual({"detail": "No request is waiting for a reply.",
                              "message_key": "error.manual_llm.no_pending_request"}, refused.json())
            self.assertFalse(Path(path.parent, "response.json").exists())
            self.assertEqual(original, path.read_bytes())

    def test_reused_process_number_cannot_revive_a_prompt(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.write_pending(tmp, owner_pid=98765, owner_process_identity="previous-birth")
            with patch_family(SCRIPT_ROUTER_FAMILY, "DATA_DIR", tmp), \
                 patch_family(LLM_PROVIDER_FAMILY, "get_manual_process_identity", return_value="new-birth"):
                self.assertIsNone(script.read_manual_pending())

    def test_abandoned_same_process_request_cannot_borrow_a_live_thread(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.write_pending(tmp, owner_pid=os.getpid(), owner_thread=threading.get_ident())
            with patch_family(SCRIPT_ROUTER_FAMILY, "DATA_DIR", tmp):
                self.assertIsNone(script.read_manual_pending())

    def test_live_persona_manual_request_remains_answerable(self):
        with tempfile.TemporaryDirectory() as tmp:
            client = ManualClient(tmp)
            client.POLL_SECONDS = .01
            done = {}
            worker = threading.Thread(target=lambda: done.update(
                text=client.create(model="fixture", messages=[{"role": "user", "content": "Synthetic persona?"}])
                .choices[0].message.content), daemon=True)
            worker.start()
            try:
                deadline = time.monotonic() + 3
                while not os.path.exists(client.pending_path) and time.monotonic() < deadline:
                    time.sleep(.01)
                self.assertTrue(os.path.exists(client.pending_path))
                states = {"persona": {"running": True, "logs": ["Step 1 (persona): waiting"]}}
                with patch_family(SCRIPT_ROUTER_FAMILY, "DATA_DIR", tmp), patch_family(SCRIPT_ROUTER_FAMILY, "process_state", states):
                    pending = asyncio.run(script.manual_llm_pending())["pending"]
                    self.assertEqual("persona", pending["task"])
                    status = asyncio.run(script.get_status("persona"))
                    self.assertEqual(pending["id"], status["manual_request"]["id"])
                    reply = asyncio.run(script.manual_llm_response(
                        script.ManualReply(id=pending["id"], content="A warm synthetic voice.")))
                    self.assertTrue(reply["accepted"])
                worker.join(3)
                self.assertFalse(worker.is_alive())
                self.assertEqual("A warm synthetic voice.", done.get("text"))
                self.assertFalse(os.path.exists(client.pending_path))
                self.assertFalse(os.path.exists(client.response_path))
            finally:
                if worker.is_alive():
                    with open(client.pending_path, encoding="utf-8") as handle:
                        pending = json.load(handle)
                    from utils import atomic_json_write
                    atomic_json_write({"id": pending["id"], "content": "Cleanup answer"}, client.response_path)
                    worker.join(3)
                    self.assertFalse(worker.is_alive(), "manual fixture owner did not retire")

    def test_owner_probe_runs_off_event_loop_and_errors_stay_visible(self):
        caller = threading.get_ident()
        def fail_probe(pid):
            self.assertEqual(98765, pid)
            self.assertNotEqual(caller, threading.get_ident())
            raise OSError("synthetic owner probe failure")
        with tempfile.TemporaryDirectory() as tmp:
            path = self.write_pending(tmp, owner_pid=98765, owner_process_identity="birth")
            original = path.read_bytes()
            states = {"persona": {"running": True, "logs": []}}
            with patch_family(SCRIPT_ROUTER_FAMILY, "DATA_DIR", tmp), patch_family(SCRIPT_ROUTER_FAMILY, "process_state", states), \
                 patch_family(LLM_PROVIDER_FAMILY, "get_manual_process_identity", side_effect=fail_probe):
                for call in (lambda: script.get_status("persona"), script.manual_llm_pending,
                             lambda: script.manual_llm_response(script.ManualReply(id="old-casting", content="Answer"))):
                    with self.subTest(call=call), self.assertRaisesRegex(OSError, "owner probe failure"):
                        asyncio.run(call())
            self.assertEqual(original, path.read_bytes())


class ManualQueueJsonSafetyTests(unittest.TestCase):
    def _build_api(self):
        from fastapi import FastAPI
        api = FastAPI()
        api.include_router(script.router)
        api.add_exception_handler(core.AppError, core.handle_app_error)
        return api

    def test_deeply_nested_pending_is_corrupt_on_direct_read_and_routes(self):
        from pathlib import Path
        from fastapi.testclient import TestClient
        from manual_llm_context import apply_manual_cancellation
        depth_limit = getattr(llm_provider, "_MAX_MANUAL_JSON_DEPTH", 100)
        live_owner_prefix = (
            '{"id":"live-deep","sequence":1,"owner_pid":' + str(os.getpid())
            + ',"owner_thread":' + str(threading.get_ident()) + ',"messages":'
        )
        hostile_cases = (
            ("depth_1500_array", ("[" * 1500 + "]" * 1500).encode("utf-8")),
            ("depth_1500_object", ('{"a":' * 1500 + "1" + "}" * 1500).encode("utf-8")),
            ("depth_1500_live_dict", (live_owner_prefix + "[" * 1500 + "]" * 1500 + "}").encode("utf-8")),
            ("depth_over_limit_array", ('{"id":"live","messages":' + "[" * depth_limit + "]" * depth_limit + "}").encode("utf-8")),
            ("depth_over_limit_object", ('{"id":"live","m":' + '{"a":' * depth_limit + "1" + "}" * depth_limit + "}").encode("utf-8")),
            ("leading_closers_then_deep", ("]" * 50 + "[" * (depth_limit + 5)).encode("utf-8")),
            ("partial_close_then_over_limit", ('{"id":"live","a":' + "[" * 49 + "[],[" + "[" * (depth_limit - 50) + "]" * (depth_limit - 50) + "]" * 50 + "}").encode("utf-8")),
            ("overflow_float_live_dict", (live_owner_prefix + '[1e309]}').encode("utf-8")),
        )
        api = self._build_api()
        for label, payload in hostile_cases:
            with self.subTest(case=label), tempfile.TemporaryDirectory() as directory:
                client = ManualClient(directory)
                os.makedirs(client.dir, exist_ok=True)
                pending_file = Path(client.pending_path)
                pending_file.write_bytes(payload)
                with self.assertRaises(core.AppError) as direct_err:
                    llm_provider.read_manual_pending_locked(client.pending_path)
                self.assertEqual(503, direct_err.exception.status_code)
                self.assertEqual("error.manual_llm.pending_corrupt", direct_err.exception.message_key)
                self.assertEqual(payload, pending_file.read_bytes())

                deadline = time.monotonic() + 1
                with apply_manual_cancellation(lambda limit=deadline: time.monotonic() >= limit):
                    with self.assertRaises(core.AppError) as create_err:
                        client.create(model="fixture", messages=[])
                self.assertEqual(503, create_err.exception.status_code)
                self.assertEqual("error.manual_llm.pending_corrupt", create_err.exception.message_key)
                self.assertEqual(payload, pending_file.read_bytes())
                self.assertFalse(os.path.exists(client.response_path))

                with patch_family(SCRIPT_ROUTER_FAMILY, "DATA_DIR", directory), \
                     patch_family(SCRIPT_ROUTER_FAMILY, "is_manual_request_owner_alive", return_value=True), \
                     TestClient(api) as http_client:
                    for method, route, extra in (
                        ("GET", "/api/manual_llm/pending", {}),
                        ("POST", "/api/manual_llm/response", {"json": {"id": "live-deep", "content": "Answer"}}),
                    ):
                        resp = http_client.request(method, route, **extra)
                        self.assertEqual(503, resp.status_code, f"{label} {method} {route}: {resp.text[:200]}")
                        self.assertEqual("error.manual_llm.pending_corrupt", resp.json()["message_key"])
                self.assertEqual(payload, pending_file.read_bytes())

        # Exact boundary depth and literal brackets inside JSON strings stay accepted.
        with tempfile.TemporaryDirectory() as directory:
            client = ManualClient(directory)
            os.makedirs(client.dir, exist_ok=True)
            pending_file = Path(client.pending_path)
            at_boundary = '{"id":"boundary-ok","messages":' + "[" * (depth_limit - 1) + "]" * (depth_limit - 1) + "}"
            pending_file.write_text(at_boundary, encoding="utf-8")
            parsed = llm_provider.read_manual_pending_locked(client.pending_path)
            self.assertEqual("boundary-ok", parsed["id"])

            bracket_text = '"' + "[" * 200 + '\\"' + "]" * 200 + '"'
            with_string_brackets = {"id": "string-brackets", "messages": [{"role": "user", "content": bracket_text}]}
            pending_file.write_text(json.dumps(with_string_brackets), encoding="utf-8")
            parsed_brackets = llm_provider.read_manual_pending_locked(client.pending_path)
            self.assertEqual(bracket_text, parsed_brackets["messages"][0]["content"])

            # Unclosed string scanner edge cases: escaped newline, trailing lone backslash, trailing bracket.
            self.assertFalse(llm_provider._is_json_nesting_deeper_than('{"a":"x\\\n' + "[" * (depth_limit + 20)))
            self.assertFalse(llm_provider._is_json_nesting_deeper_than('{"a":"' + "[" * (depth_limit + 20) + "\\"))
            self.assertFalse(llm_provider._is_json_nesting_deeper_than('{"a":"[', limit=1))

            # Wide sibling containers (breadth > depth_limit, depth == 3) stay accepted.
            wide_pending = {
                "id": "wide-ok",
                "messages": [{"role": "user", "content": f"m{i}"} for i in range(depth_limit + 20)],
                "items": [[] for _ in range(depth_limit + 20)],
            }
            pending_file.write_text(json.dumps(wide_pending), encoding="utf-8")
            parsed_wide = llm_provider.read_manual_pending_locked(client.pending_path)
            self.assertEqual("wide-ok", parsed_wide["id"])
            self.assertEqual(depth_limit + 20, len(parsed_wide["messages"]))

    def test_deeply_nested_pending_during_cleanup_preserves_primary_failure(self):
        from pathlib import Path
        with tempfile.TemporaryDirectory() as directory:
            client = ManualClient(directory)
            primary = RuntimeError("synthetic body failure")
            observed = {}
            original_open = open

            def corrupt_then_fail(path, *args, **kwargs):
                if os.fspath(path) == client.response_path:
                    observed["pending"] = json.loads(Path(client.pending_path).read_bytes())
                    Path(client.pending_path).write_bytes(("[" * 1500 + "]" * 1500).encode("utf-8"))
                    raise primary
                return original_open(path, *args, **kwargs)

            with patch("builtins.open", side_effect=corrupt_then_fail), \
                 self.assertLogs("AlexandriaUI", level="ERROR") as logs:
                with self.assertRaises(RuntimeError) as raised:
                    client.create(model="fixture", messages=[])
            self.assertIs(primary, raised.exception)
            self.assertIn(observed["pending"]["id"], "\n".join(logs.output))
            self.assertIn("error.manual_llm.pending_corrupt", "\n".join(logs.output))

    def test_deeply_nested_and_nonfinite_responses_are_discarded_until_valid_reply(self):
        import io
        from contextlib import redirect_stdout
        from pathlib import Path
        depth_limit = getattr(llm_provider, "_MAX_MANUAL_JSON_DEPTH", 100)
        with tempfile.TemporaryDirectory() as tmp:
            client = ManualClient(tmp)
            pending_id = None
            polls = 0
            bad_payloads = None
            valid_content = "[" * 200 + "ok" + "]" * 200

            def publish_response(_seconds):
                nonlocal pending_id, polls, bad_payloads
                polls += 1
                self.assertLessEqual(polls, 14, "client never accepted the valid response")
                self.assertFalse(os.path.exists(client.response_path), f"bad response not discarded before poll {polls}")
                with open(client.pending_path, encoding="utf-8") as handle:
                    pending = json.load(handle)
                if pending_id is None:
                    pending_id = pending["id"]
                    bad_payloads = [
                        "[" * 1500 + "]" * 1500,
                        '{"a":' * 1500 + "1" + "}" * 1500,
                        '{"id":"' + pending_id + '","content":"deep","extra":' + "[" * 1500 + "]" * 1500 + "}",
                        '{"id":"' + pending_id + '","content":"over","extra":' + "[" * depth_limit + "]" * depth_limit + "}",
                        "]" * 50 + "[" * (depth_limit + 5),
                        '{"id":"' + pending_id + '","content":"nan","received":NaN}',
                        '{"id":"' + pending_id + '","content":"inf","received":Infinity}',
                        '{"id":"' + pending_id + '","content":"ninf","received":-Infinity}',
                        '{"id":"' + pending_id + '","content":"ovf","received":1e309}',
                        '{"id":"' + pending_id + '","content":"novf","received":-1e309}',
                        '{"id":"wrong","id":"' + pending_id + '","content":"dup"}',
                        '{"id":"' + pending_id + '","content":"digits","received":' + "9" * 5000 + "}",
                    ]
                self.assertEqual(pending_id, pending["id"])
                if bad_payloads:
                    Path(client.response_path).write_text(bad_payloads.pop(0), encoding="utf-8")
                else:
                    Path(client.response_path).write_text(
                        json.dumps({"id": pending_id, "content": valid_content}), encoding="utf-8")

            output = io.StringIO()
            with patch.object(llm_provider.time, "sleep", side_effect=publish_response), \
                 redirect_stdout(output):
                response = client.create(model="test", messages=[])
            self.assertEqual(valid_content, response.choices[0].message.content)
            self.assertEqual(13, polls)
            self.assertEqual(12, output.getvalue().count("Warning: manual LLM response is invalid"))
            self.assertFalse(os.path.exists(client.pending_path))
            self.assertFalse(os.path.exists(client.response_path))

    def test_partial_response_with_unclosed_brackets_is_preserved_until_complete(self):
        from pathlib import Path
        with tempfile.TemporaryDirectory() as tmp:
            client = ManualClient(tmp)
            pending_id = None
            polls = 0
            partial_text = None

            def step(_seconds):
                nonlocal pending_id, polls, partial_text
                polls += 1
                self.assertLessEqual(polls, 4, "client did not finish after reply completed")
                with open(client.pending_path, encoding="utf-8") as handle:
                    pending = json.load(handle)
                if pending_id is None:
                    pending_id = pending["id"]
                if polls == 1:
                    partial_text = '{"id":"' + pending_id + '","content":"' + "[" * 200
                    Path(client.response_path).write_text(partial_text, encoding="utf-8")
                elif polls == 2:
                    # Mid-write unclosed string with many literal brackets must not be deleted.
                    self.assertTrue(os.path.exists(client.response_path))
                    self.assertEqual(partial_text, Path(client.response_path).read_text(encoding="utf-8"))
                    Path(client.response_path).write_text(
                        json.dumps({"id": pending_id, "content": "finished"}), encoding="utf-8")

            with patch.object(llm_provider.time, "sleep", side_effect=step):
                response = client.create(model="test", messages=[])
            self.assertEqual("finished", response.choices[0].message.content)
            self.assertEqual(2, polls)

    def test_json_loads_recursion_error_fallback_is_handled_for_pending_and_response(self):
        from pathlib import Path
        with tempfile.TemporaryDirectory() as tmp:
            client = ManualClient(tmp)
            os.makedirs(client.dir, exist_ok=True)
            Path(client.pending_path).write_text('{"id":"ok"}', encoding="utf-8")
            with patch.object(llm_provider.json, "loads", side_effect=RecursionError("synthetic stack")):
                with self.assertRaises(core.AppError) as raised:
                    llm_provider.read_manual_pending_locked(client.pending_path)
            self.assertEqual(503, raised.exception.status_code)
            self.assertEqual("error.manual_llm.pending_corrupt", raised.exception.message_key)

        with tempfile.TemporaryDirectory() as tmp:
            client = ManualClient(tmp)
            pending_id = None
            polls = 0
            real_loads = llm_provider.json.loads
            raise_once = {"armed": False}

            def maybe_recurse(raw, *args, **kwargs):
                if raise_once["armed"]:
                    raise_once["armed"] = False
                    raise RecursionError("synthetic response recursion")
                return real_loads(raw, *args, **kwargs)

            def step(_seconds):
                nonlocal pending_id, polls
                polls += 1
                self.assertLessEqual(polls, 4)
                self.assertFalse(os.path.exists(client.response_path))
                with open(client.pending_path, encoding="utf-8") as handle:
                    pending = real_loads(handle.read())
                pending_id = pending["id"]
                if polls == 1:
                    raise_once["armed"] = True
                    Path(client.response_path).write_text('{"id":"x","content":"a"}', encoding="utf-8")
                else:
                    Path(client.response_path).write_text(
                        json.dumps({"id": pending_id, "content": "recovered"}), encoding="utf-8")

            with patch.object(llm_provider.json, "loads", side_effect=maybe_recurse), \
                 patch.object(llm_provider.time, "sleep", side_effect=step):
                response = client.create(model="test", messages=[])
            self.assertEqual("recovered", response.choices[0].message.content)
            self.assertEqual(2, polls)

    def test_nonfinite_and_oversized_manual_files_are_rejected(self):
        import io
        from pathlib import Path
        with tempfile.TemporaryDirectory() as tmp:
            client = ManualClient(tmp)
            os.makedirs(client.dir, exist_ok=True)
            pending_file = Path(client.pending_path)
            for constant in ("NaN", "Infinity", "-Infinity", "1e309", "-1e309"):
                payload = ('{"id":"live","created":' + constant + "}").encode("utf-8")
                pending_file.write_bytes(payload)
                with self.subTest(constant=constant):
                    with self.assertRaises(core.AppError) as raised:
                        llm_provider.read_manual_pending_locked(client.pending_path)
                    self.assertEqual(503, raised.exception.status_code)
                    self.assertEqual("error.manual_llm.pending_corrupt", raised.exception.message_key)
                    self.assertEqual(payload, pending_file.read_bytes())

            # Finite floats, integers, and multibyte UTF-8 strings stay preserved verbatim.
            finite_payload = '{"id":"float-ok","sequence":7,"created":1234.5,"note":"あ"}'
            pending_file.write_text(finite_payload, encoding="utf-8")
            parsed_finite = llm_provider.read_manual_pending_locked(client.pending_path)
            self.assertEqual(7, parsed_finite["sequence"])
            self.assertEqual(1234.5, parsed_finite["created"])
            self.assertEqual("あ", parsed_finite["note"])

            dup_payload = b'{"id":"first","id":"second"}'
            pending_file.write_bytes(dup_payload)
            with self.assertRaises(core.AppError) as dup_err:
                llm_provider.read_manual_pending_locked(client.pending_path)
            self.assertEqual(503, dup_err.exception.status_code)
            self.assertEqual("error.manual_llm.pending_corrupt", dup_err.exception.message_key)
            self.assertEqual(dup_payload, pending_file.read_bytes())

            # Size-cap boundary on pending.json (disk fstat, post-fstat UTF-8 growth, and bounded stream read).
            with patch_family(LLM_PROVIDER_FAMILY, "_MAX_MANUAL_JSON_BYTES", 64):
                exact = '{"id":"' + "a" * 55 + '"}'
                self.assertEqual(64, len(exact.encode("utf-8")))
                pending_file.write_text(exact, encoding="utf-8")
                self.assertEqual("a" * 55, llm_provider.read_manual_pending_locked(client.pending_path)["id"])

                # Real fstat rejects >64-byte file before buffer.read touches any bytes.
                fstat_bytes_read = []
                real_open = open

                def spy_open(p, *args, _log=fstat_bytes_read, **kwargs):
                    h = real_open(p, *args, **kwargs)
                    if os.fspath(p) == client.pending_path and hasattr(h, "buffer"):
                        real_buf_read = h.buffer.read

                        class _Buf:
                            def read(self, n=-1):
                                data = real_buf_read(n)
                                _log.append(len(data))
                                return data

                        class _Wrap:
                            def __init__(self, inner):
                                self._inner = inner
                                self.buffer = _Buf()

                            def __enter__(self):
                                return self

                            def __exit__(self, *a):
                                return self._inner.__exit__(*a)

                            def read(self, n=-1):
                                return self._inner.read(n)

                        return _Wrap(h)
                    return h

                over = '{"id":"' + "a" * 56 + '"}'
                self.assertEqual(65, len(over.encode("utf-8")))
                pending_file.write_text(over, encoding="utf-8")
                with patch("builtins.open", side_effect=spy_open):
                    with self.assertRaises(core.AppError) as disk_err:
                        llm_provider.read_manual_pending_locked(client.pending_path)
                self.assertEqual("error.manual_llm.pending_corrupt", disk_err.exception.message_key)
                self.assertEqual([], fstat_bytes_read)
                self.assertEqual(over.encode("utf-8"), pending_file.read_bytes())

                # Multibyte UTF-8: fewer than 64 characters but > 64 bytes on disk (caught by fstat and byte read).
                multibyte_over = '{"id":"' + "あ" * 20 + '"}'
                self.assertLess(len(multibyte_over), 64)
                self.assertGreater(len(multibyte_over.encode("utf-8")), 64)
                pending_file.write_text(multibyte_over, encoding="utf-8")
                with self.assertRaises(core.AppError) as multibyte_err:
                    llm_provider.read_manual_pending_locked(client.pending_path)
                self.assertEqual("error.manual_llm.pending_corrupt", multibyte_err.exception.message_key)

                # Post-fstat growth with 4-byte UTF-8 chars or trailing space still hits the 64-byte cap via buffer.read(65).
                import stat
                from unittest.mock import Mock
                four_byte_over = '{"id":"' + "\U0001f600" * 30 + '"}'
                self.assertLess(len(four_byte_over), 64)
                self.assertGreater(len(four_byte_over.encode("utf-8")), 64)
                over_padded = exact + " "
                self.assertEqual(65, len(over_padded))
                fake_small = Mock(st_mode=stat.S_IFREG | 0o600, st_dev=1, st_ino=1, st_size=64)
                for grow_payload in (four_byte_over, over_padded):
                    pending_file.write_text(grow_payload, encoding="utf-8")
                    bytes_read = []
                    seen_encodings = []

                    def spy_grow_open(p, *args, _bytes=bytes_read, _encs=seen_encodings, **kwargs):
                        if os.fspath(p) == client.pending_path:
                            _encs.append(kwargs.get("encoding"))
                        return spy_open(p, *args, _log=_bytes, **kwargs)

                    with self.subTest(grow_bytes=len(grow_payload.encode("utf-8"))), \
                         patch.object(llm_provider.os, "fstat", return_value=fake_small), \
                         patch("builtins.open", side_effect=spy_grow_open):
                        with self.assertRaises(core.AppError) as grow_err:
                            llm_provider.read_manual_pending_locked(client.pending_path)
                    self.assertEqual("error.manual_llm.pending_corrupt", grow_err.exception.message_key)
                    self.assertEqual([65], bytes_read)
                    self.assertEqual(["utf-8"], seen_encodings)

                with patch("builtins.open", return_value=io.StringIO(exact)):
                    self.assertEqual("a" * 55, llm_provider.read_manual_pending_locked(client.pending_path)["id"])
                for stream_payload in (over_padded, multibyte_over):
                    with self.subTest(stream_bytes=len(stream_payload.encode("utf-8"))), \
                         patch("builtins.open", return_value=io.StringIO(stream_payload)):
                        with self.assertRaises(core.AppError) as stream_err:
                            llm_provider.read_manual_pending_locked(client.pending_path)
                    self.assertEqual("error.manual_llm.pending_corrupt", stream_err.exception.message_key)

        # Rejected response whose file already vanished before unlink does not raise FileNotFoundError.
        with tempfile.TemporaryDirectory() as tmp:
            client = ManualClient(tmp)
            pending_id = None
            polls = 0
            original_open = open

            def open_with_vanished_bad_reply(path, *args, **kwargs):
                if os.fspath(path) == client.response_path and polls == 0:
                    return io.StringIO('{"id":"x","received":NaN}')
                return original_open(path, *args, **kwargs)

            def supply_real_reply(_seconds):
                nonlocal pending_id, polls
                polls += 1
                self.assertLessEqual(polls, 3)
                with original_open(client.pending_path, encoding="utf-8") as handle:
                    pending_id = json.load(handle)["id"]
                Path(client.response_path).write_text(
                    json.dumps({"id": pending_id, "content": "after-vanished"}), encoding="utf-8")

            with patch("builtins.open", side_effect=open_with_vanished_bad_reply), \
                 patch.object(llm_provider.time, "sleep", side_effect=supply_real_reply):
                reply = client.create(model="test", messages=[])
            self.assertEqual("after-vanished", reply.choices[0].message.content)
            self.assertEqual(1, polls)

        # Oversized response.json is discarded and does not stall waiting for a valid reply.
        with tempfile.TemporaryDirectory() as tmp:
            client = ManualClient(tmp)
            pending_id = None
            polls = 0
            real_read = llm_provider._read_manual_json_locked

            def capped_for_response(path):
                if os.fspath(path) == client.response_path:
                    with patch_family(LLM_PROVIDER_FAMILY, "_MAX_MANUAL_JSON_BYTES", 128):
                        return real_read(path)
                return real_read(path)

            def step(_seconds):
                nonlocal pending_id, polls
                polls += 1
                self.assertLessEqual(polls, 4)
                self.assertFalse(os.path.exists(client.response_path))
                with open(client.pending_path, encoding="utf-8") as handle:
                    pending = json.load(handle)
                pending_id = pending["id"]
                if polls == 1:
                    Path(client.response_path).write_text(
                        json.dumps({"id": pending_id, "content": "x" * 200}), encoding="utf-8")
                else:
                    Path(client.response_path).write_text(
                        json.dumps({"id": pending_id, "content": "ok"}), encoding="utf-8")

            with patch_family(LLM_PROVIDER_FAMILY, "_read_manual_json_locked", side_effect=capped_for_response), \
                 patch.object(llm_provider.time, "sleep", side_effect=step):
                response = client.create(model="test", messages=[])
            self.assertEqual("ok", response.choices[0].message.content)
            self.assertEqual(2, polls)

    def test_manual_queue_refuses_leaf_symlinks_fifos_and_directories_without_blocking(self):
        from pathlib import Path
        import stat
        from unittest.mock import Mock
        with tempfile.TemporaryDirectory() as tmp:
            client = ManualClient(tmp)
            os.makedirs(client.dir, exist_ok=True)
            outside = Path(tmp, "outside.json")
            outside.write_text('{"id":"secret-target","content":"leaked"}', encoding="utf-8")

            # Directory at pending.json -> 503 pending_read_failed.
            os.mkdir(client.pending_path)
            with self.assertRaises(core.AppError) as dir_err:
                llm_provider.read_manual_pending_locked(client.pending_path)
            self.assertEqual(503, dir_err.exception.status_code)
            self.assertEqual("error.manual_llm.pending_read_failed", dir_err.exception.message_key)
            os.rmdir(client.pending_path)

            # Real FIFO at pending.json (POSIX): fails fast without hanging.
            if hasattr(os, "mkfifo"):
                os.mkfifo(client.pending_path)
                with self.assertRaises(core.AppError) as fifo_err:
                    llm_provider.read_manual_pending_locked(client.pending_path)
                self.assertEqual(503, fifo_err.exception.status_code)
                self.assertEqual("error.manual_llm.pending_read_failed", fifo_err.exception.message_key)
                os.unlink(client.pending_path)

            # Real live & dangling leaf symlinks + symlinked parent dir.
            symlink_supported = False
            try:
                os.symlink(outside, client.pending_path)
                symlink_supported = True
            except (OSError, NotImplementedError):
                symlink_supported = False
            if symlink_supported:
                with self.assertRaises(core.AppError) as live_sym_err:
                    llm_provider.read_manual_pending_locked(client.pending_path)
                self.assertEqual(503, live_sym_err.exception.status_code)
                self.assertEqual("error.manual_llm.pending_read_failed", live_sym_err.exception.message_key)
                os.unlink(client.pending_path)

                os.symlink(Path(tmp, "missing.json"), client.pending_path)
                with self.assertRaises(core.AppError) as dead_sym_err:
                    llm_provider.read_manual_pending_locked(client.pending_path)
                self.assertEqual(503, dead_sym_err.exception.status_code)
                self.assertEqual("error.manual_llm.pending_read_failed", dead_sym_err.exception.message_key)
                os.unlink(client.pending_path)

                # Symlinked parent directory with a regular pending.json stays readable.
                Path(client.pending_path).write_text('{"id":"via-parent-link"}', encoding="utf-8")
                sym_parent = Path(tmp, "alias_data")
                os.symlink(tmp, sym_parent)
                via_alias = os.path.join(llm_provider.manual_llm_dir(str(sym_parent)), "pending.json")
                self.assertEqual("via-parent-link", llm_provider.read_manual_pending_locked(via_alias)["id"])
                os.unlink(sym_parent)

            # Portable descriptor, flag, and Windows-fallback checks (run on every OS).
            Path(client.pending_path).write_text('{"id":"regular"}', encoding="utf-8")
            fake_fifo = Mock(st_mode=stat.S_IFIFO | 0o600, st_size=0)
            opened_flags = []
            closed_fds = []
            real_os_open = os.open
            real_os_close = os.close

            def track_open(path, flags, *args, **kwargs):
                fd = real_os_open(path, flags, *args, **kwargs)
                if os.fspath(path) == client.pending_path:
                    opened_flags.append((fd, flags))
                return fd

            def track_close(fd):
                closed_fds.append(fd)
                return real_os_close(fd)

            with patch.object(llm_provider.os, "open", side_effect=track_open), \
                 patch.object(llm_provider.os, "fstat", return_value=fake_fifo), \
                 patch.object(llm_provider.os, "close", side_effect=track_close):
                with self.assertRaises(core.AppError) as mocked_fifo_err:
                    llm_provider.read_manual_pending_locked(client.pending_path)
            self.assertEqual("error.manual_llm.pending_read_failed", mocked_fifo_err.exception.message_key)
            self.assertEqual(1, len(opened_flags))
            fd_seen, flags_seen = opened_flags[0]
            self.assertEqual(getattr(os, "O_NOFOLLOW", 0), flags_seen & getattr(os, "O_NOFOLLOW", 0))
            self.assertEqual(getattr(os, "O_NONBLOCK", 0), flags_seen & getattr(os, "O_NONBLOCK", 0))
            self.assertIn(fd_seen, closed_fds)

            # Windows fallback (no O_NOFOLLOW): lstat rejects symlink before os.open is called,
            # and fstat must match non-zero (st_dev, st_ino) to block inode-swap TOCTOU.
            fake_symlink = Mock(st_mode=stat.S_IFLNK | 0o777, st_size=0)
            with patch.object(llm_provider.os, "O_NOFOLLOW", 0, create=True), \
                 patch.object(llm_provider.os, "lstat", return_value=fake_symlink), \
                 patch.object(llm_provider.os, "open", side_effect=AssertionError("must not open symlink")):
                with self.assertRaises(core.AppError) as win_sym_err:
                    llm_provider.read_manual_pending_locked(client.pending_path)
            self.assertEqual("error.manual_llm.pending_read_failed", win_sym_err.exception.message_key)
            for label, before_id, after_id in (
                ("swapped_ino", (1, 10), (1, 11)),
                ("swapped_dev", (1, 10), (2, 10)),
                ("half_zero_before", (1, 0), (1, 10)),
                ("half_zero_after", (1, 10), (1, 0)),
            ):
                fake_before = Mock(st_mode=stat.S_IFREG | 0o600, st_dev=before_id[0], st_ino=before_id[1], st_size=16)
                fake_after = Mock(st_mode=stat.S_IFREG | 0o600, st_dev=after_id[0], st_ino=after_id[1], st_size=16)
                closed_win_fds = []
                opened_win_fds = []

                def track_win_open(path, flags, *args, _opened=opened_win_fds, **kwargs):
                    fd = real_os_open(path, flags, *args, **kwargs)
                    if os.fspath(path) == client.pending_path:
                        _opened.append(fd)
                    return fd

                def track_win_close(fd, _closed=closed_win_fds):
                    _closed.append(fd)
                    return real_os_close(fd)

                with self.subTest(win_identity=label), \
                     patch.object(llm_provider.os, "O_NOFOLLOW", 0, create=True), \
                     patch.object(llm_provider.os, "lstat", return_value=fake_before), \
                     patch.object(llm_provider.os, "open", side_effect=track_win_open), \
                     patch.object(llm_provider.os, "fstat", return_value=fake_after), \
                     patch.object(llm_provider.os, "close", side_effect=track_win_close):
                    with self.assertRaises(core.AppError) as win_id_err:
                        llm_provider.read_manual_pending_locked(client.pending_path)
                self.assertEqual("error.manual_llm.pending_read_failed", win_id_err.exception.message_key)
                self.assertEqual(1, len(opened_win_fds))
                self.assertIn(opened_win_fds[0], closed_win_fds)
            # Google Drive, WebDAV and other FUSE drives on Windows report 0 for every file ID.
            for label, device, inode in (("file_id", 1, 10), ("no_file_id", 1, 0), ("no_ids_at_all", 0, 0)):
                fake_match = Mock(st_mode=stat.S_IFREG | 0o600, st_dev=device, st_ino=inode, st_size=16)
                with self.subTest(win_match=label), \
                     patch.object(llm_provider.os, "O_NOFOLLOW", 0, create=True), \
                     patch.object(llm_provider.os, "lstat", return_value=fake_match), \
                     patch.object(llm_provider.os, "fstat", return_value=fake_match):
                    self.assertEqual("regular", llm_provider.read_manual_pending_locked(client.pending_path)["id"])
            os.unlink(client.pending_path)

            # A pipe or link at response.json is thrown away unread, and the run waits for the real reply.
            def reply(content, path=None):
                with open(client.pending_path, encoding="utf-8") as handle:
                    pending = json.load(handle)
                Path(path or client.response_path).write_text(
                    json.dumps({"id": pending["id"], "content": content}), encoding="utf-8")

            def plant_live_link():
                reply("leaked", outside)
                os.symlink(outside, client.response_path)

            plants = {}
            if hasattr(os, "mkfifo"):
                plants["fifo"] = lambda: os.mkfifo(client.response_path)
            if symlink_supported:
                plants["live_link"] = plant_live_link
                plants["dangling_link"] = lambda: os.symlink(Path(tmp, "missing.json"), client.response_path)
            for label, plant in plants.items():
                steps = [plant, lambda: self.assertFalse(os.path.lexists(client.response_path)) or reply("real")]
                with self.subTest(irregular_reply=label), \
                     patch.object(llm_provider.time, "sleep", side_effect=lambda _s, _steps=steps: _steps.pop(0)()):
                    answer = client.create(model="test", messages=[])
                self.assertEqual("real", answer.choices[0].message.content)
                self.assertFalse(os.path.exists(client.pending_path))
            self.assertTrue(outside.exists())

            # A reply that another program replaces during the open is read at the next poll, not deleted.
            opens = []

            def swapped_once(path, flags, _real=llm_provider._open_manual_json_nofollow):
                if os.fspath(path) == client.response_path and os.path.exists(path):
                    opens.append(path)
                    if len(opens) == 1:
                        fake = Mock(st_mode=stat.S_IFREG | 0o600, st_dev=1, st_ino=1, st_size=16)
                        with patch.object(llm_provider.os, "O_NOFOLLOW", 0, create=True), \
                             patch.object(llm_provider.os, "lstat", return_value=fake):
                            return _real(path, flags)
                return _real(path, flags)

            steps = [lambda: reply("kept"), lambda: self.assertTrue(os.path.exists(client.response_path))]
            with patch_family(LLM_PROVIDER_FAMILY, "_open_manual_json_nofollow", side_effect=swapped_once), \
                 patch.object(llm_provider.time, "sleep", side_effect=lambda _s: steps.pop(0)()):
                answer = client.create(model="test", messages=[])
            self.assertEqual("kept", answer.choices[0].message.content)
            self.assertEqual(2, len(opens))

    def test_depth_scanner_memory_does_not_grow_with_escapes(self):
        import tracemalloc
        text = '{"a":"' + '\\n\\"\\\\' * 200_000 + '"}'
        tracemalloc.start()
        try:
            self.assertFalse(llm_provider._is_json_nesting_deeper_than(text))
            peak = tracemalloc.get_traced_memory()[1]
        finally:
            tracemalloc.stop()
        self.assertLess(peak, 4 * len(text))

    def test_sibling_llm_provider_json_readers_reject_deep_payloads_safely(self):
        import httpx2
        depth_limit = getattr(llm_provider, "_MAX_JSON_DEPTH", 100)
        deep_cases = (
            ("array_1500", ("[" * 1500 + "]" * 1500).encode("utf-8"), "application/json"),
            ("object_1500", ('{"a":' * 1500 + "1" + "}" * 1500).encode("utf-8"), "application/json"),
            ("array_over_limit", ("[" * (depth_limit + 1) + "]" * (depth_limit + 1)).encode("utf-8"), "application/json"),
            ("effort_envelope_1500",
             ('{"error":{"message":"reasoning_effort high is not supported","extra":'
              + "[" * 1500 + "]" * 1500 + "}}").encode("utf-8"),
             "application/json"),
            ("effort_envelope_over_limit",
             ('{"error":{"message":"reasoning_effort high is not supported","extra":'
              + "[" * (depth_limit - 1) + "]" * (depth_limit - 1) + "}}").encode("utf-8"),
             "application/json"),
            ("latin1_fallback_over_limit",
             b'{"note":"\xe9","error":{"message":"reasoning_effort high is not supported","extra":'
             + b"[" * (depth_limit - 1) + b"]" * (depth_limit - 1) + b"}}",
             "application/json; charset=latin-1"),
            ("bom_whitespace_envelope_over_limit",
             b'\xef\xbb\xbf \t\r\n{"error":{"message":"reasoning_effort high is not supported","extra":'
             + b"[" * (depth_limit - 1) + b"]" * (depth_limit - 1) + b"}}",
             "application/json"),
            ("whitespace_envelope_over_limit",
             b' \t\r\n{"error":{"message":"reasoning_effort high is not supported","extra":'
             + b"[" * (depth_limit - 1) + b"]" * (depth_limit - 1) + b"}}",
             "application/json"),
            ("utf16_envelope_over_limit",
             ('{"error":{"message":"reasoning_effort high is not supported","extra":'
              + "[" * (depth_limit - 1) + "]" * (depth_limit - 1) + "}}").encode("utf-16"),
             "application/json"),
        )
        for label, payload, content_type in deep_cases:
            with self.subTest(case=label):
                response = httpx2.Response(
                    500, content=payload,
                    headers={"content-type": content_type},
                    request=httpx2.Request("POST", "http://127.0.0.1:1234/v1/chat/completions"),
                )
                self.assertIsNone(llm_provider.get_reasoning_effort_error(response))
                self.assertIsNone(llm_provider._decode_script_json_bytes(payload))

        # Deep JSON arrays are stopped before json.loads runs on both UTF-8 and charset-fallback paths.
        for label, payload, content_type in (
            ("utf8_array_skip_loads", ("[" * (depth_limit + 1) + "]" * (depth_limit + 1)).encode("utf-8"), "application/json"),
            ("latin1_array_skip_loads", b'["\xe9",' + b"[" * depth_limit + b"]" * depth_limit + b"]", "application/json; charset=latin-1"),
        ):
            with self.subTest(skip_loads=label), \
                 patch.object(llm_provider.json, "loads", side_effect=AssertionError("must not parse deep array")):
                response = httpx2.Response(
                    500, content=payload,
                    headers={"content-type": content_type},
                    request=httpx2.Request("POST", "http://127.0.0.1:1234/v1/chat/completions"),
                )
                self.assertIsNone(llm_provider.get_reasoning_effort_error(response))

        self.assertTrue(llm_provider._is_deep_json_document("\ufeff" + "[" * (depth_limit + 1)))
        self.assertEqual({"ok": 1}, llm_provider._decode_script_json_bytes('{"ok":1}'.encode("utf-16")))

        # Plain-text refusal with many literal brackets still decodes as plain text (UTF-8 and charset fallback).
        for label, content, content_type in (
            ("utf8_plain", ("reasoning_effort high is not supported " + "[" * 150).encode("utf-8"), "text/plain"),
            ("latin1_plain", b"reasoning_effort high is not supported \xe9 " + b"[" * 150, "text/plain; charset=latin-1"),
        ):
            with self.subTest(plain=label):
                plain_refusal = httpx2.Response(
                    400, content=content, headers={"content-type": content_type},
                    request=httpx2.Request("POST", "http://127.0.0.1:1234/v1/chat/completions"),
                )
                diagnostic = llm_provider.get_reasoning_effort_error(plain_refusal)
                self.assertIsNotNone(diagnostic)
                self.assertEqual("error.llm.effort_unsupported", diagnostic["message_key"])


if __name__ == "__main__":
    unittest.main()
