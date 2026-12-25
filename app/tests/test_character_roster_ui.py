"""Run actual frontend handlers with the existing dependency-free DOM fixture."""
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import json
import subprocess
import threading
import unittest

from character_roster_import import get_roster_import_reconciliation
from tests.test_support import HANG_SECONDS


class CharacterRosterUiTests(unittest.TestCase):
    def test_import_target_mutations_preserve_explicit_mapping(self):
        root = Path(__file__).resolve().parents[2]

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *_args):
                pass

            def do_POST(self):
                if self.path != '/reconcile':
                    self.send_error(404)
                    return
                body = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
                payload = json.dumps(get_roster_import_reconciliation(
                    body['imported_roster'], body['import_id_mapping'],
                    body['proposal']['entries'])).encode('utf-8')
                self.send_response(200)
                self.send_header('Content-Type', 'application/json')
                self.send_header('Content-Length', str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

        with ThreadingHTTPServer(('127.0.0.1', 0), Handler) as server:
            worker = threading.Thread(target=server.serve_forever, daemon=True)
            worker.start()
            reconcile_url = f'http://127.0.0.1:{server.server_port}/reconcile'
            try:
                for action in ('split', 'retire'):
                    with self.subTest(action=action):
                        result = subprocess.run(
                            ['node', str(Path(__file__).with_name('character_roster_ui_fixture.js')),
                             str(root), action, reconcile_url],
                            capture_output=True, text=True, timeout=HANG_SECONDS)
                        self.assertEqual(0, result.returncode, result.stdout + result.stderr)
                        self.assertTrue(json.loads(result.stdout)['passed'])
            finally:
                server.shutdown()
                worker.join(timeout=5)

    def test_identity_actions_import_mapping_and_request_book_fences(self):
        root=Path(__file__).resolve().parents[2]
        result=subprocess.run(['node',str(Path(__file__).with_name('character_roster_ui_fixture.js')),str(root)],
                              capture_output=True,text=True,timeout=30)
        self.assertEqual(0,result.returncode,result.stdout+result.stderr)
        receipt=json.loads(result.stdout)
        self.assertTrue(receipt['passed']);self.assertGreaterEqual(receipt['assertions'],30)


if __name__=='__main__':unittest.main()
