"""Run the Voices cards, suggestion writes and autosave queue against a temporary book."""
import json
import socket
import subprocess
import threading
import time
from unittest.mock import patch

from fastapi import HTTPException
from routers import voices as voice_routes

from tests.frontend_source import build_frontend_js_dir
from tests.test_support import create_test_api_server
from tests.test_voice_candidate_page_save import TESTS, VoicesPageCase


class VoiceRefreshSaveTests(VoicesPageCase):
    speaker = 'ANNA'

    def run_page(self, scenario, *, narrator_strategy='global'):
        preset = {'type': 'custom', 'voice': 'Ryan', 'seed': '7'}
        carl = {**preset, 'alias_of': None, 'ready': False, 'voice_presentation': ''}
        voices = {'ANNA': preset, 'CARL': carl}
        speakers = ['CARL']
        if scenario.startswith('narrator '):
            voices['NARRATOR'] = dict(preset)
            if narrator_strategy is not None:
                voices['NARRATOR']['narrator_strategy'] = narrator_strategy
            speakers.append('NARRATOR')
        self.open_book(voices, speakers)
        with socket.socket() as sock:
            sock.bind(('127.0.0.1', 0))
            base = f'http://127.0.0.1:{sock.getsockname()[1]}'
            server = create_test_api_server(self.app)
            thread = threading.Thread(target=server.run, kwargs={'sockets': [sock]}, daemon=True)
            thread.start()
            try:
                deadline = time.monotonic() + 5
                while not server.started and thread.is_alive() and time.monotonic() < deadline:
                    time.sleep(0.01)
                self.assertTrue(server.started)
                page = subprocess.run(
                    ['node', str(TESTS / 'voice_card_page_save_fixture.js'),
                     str(build_frontend_js_dir() / 'app-core.js')],
                    input=json.dumps({'voices': [], 'models': [], 'refresh': {'base': base, 'scenario': scenario}}),
                    text=True, capture_output=True, timeout=30)
                self.assertEqual(0, page.returncode, page.stderr)
                return json.loads(page.stdout)
            finally:
                server.should_exit = True
                thread.join(5)
                self.assertFalse(thread.is_alive())

    def assert_carl_kept(self):
        saved = self.get_card('CARL')
        self.assertEqual('ANNA', saved.get('alias_of'))
        self.assertEqual('Deep and slow', saved.get('voice_presentation'))
        self.assertIs(True, saved.get('ready'))

    def assert_saved(self, page):
        self.assertNotIn('saveError', page)
        self.assertNotIn('draft', page)
        self.assertIn('fa-check', page['status'])
        self.assertEqual('Bright', page['style'])
        self.assertEqual('Bright', self.get_card()['character_style'])

    def test_suggest_preserves_another_tabs_changes_on_next_edit(self):
        page = self.run_page('two tabs')
        self.assert_carl_kept()
        self.assertEqual('ANNA', page['alias'])
        self.assert_saved(page)
        self.assertEqual('alto', self.get_card()['candidates'][0]['candidate_id'])

    def test_suggest_then_immediate_edit_saves_the_candidate_without_a_conflict(self):
        page = self.run_page('one tab')
        self.assert_saved(page)
        self.assertEqual('alto', self.get_card()['candidates'][0]['candidate_id'])

    def test_metadata_refresh_preserves_another_tabs_changes_on_next_edit(self):
        page = self.run_page('metadata')
        self.assert_carl_kept()
        self.assert_saved(page)

    def test_edit_during_reload_keeps_the_draft_and_refuses_a_stale_save(self):
        page = self.run_page('conflict')
        self.assert_carl_kept()
        self.assertEqual(409, page.get('saveError'))
        self.assertIn('Discard edits', page['status'])
        self.assertEqual('Bright', page['draft'])
        self.assertEqual('Bright', page['style'])
        self.assertNotIn('character_style', self.get_card())

    def test_edit_during_reload_without_a_remote_change_stays_visible_and_saves(self):
        self.assert_saved(self.run_page('local edit'))

    def test_save_acknowledged_while_the_catalog_loads_keeps_the_new_style(self):
        self.assert_saved(self.run_page('saved edit'))

    def test_failed_redraw_leaves_the_old_cards_on_the_old_revision(self):
        page = self.run_page('failed redraw')
        self.assert_carl_kept()
        self.assertEqual(409, page.get('saveError'))
        self.assertEqual('Bright', page['draft'])

    def test_remote_undo_to_last_rendered_revision_survives_the_next_save(self):
        page = self.run_page('restored revision')
        self.assertIs(False, self.get_card('CARL')['ready'])
        self.assert_saved(page)

    def test_suggest_keeps_the_design_line_and_count(self):
        self.assert_saved(self.run_page('design during suggest'))

    def test_suggest_keeps_a_pending_narrator_strategy_visible(self):
        self.assert_saved(self.run_page('narrator during suggest'))
        self.assertEqual('character', self.get_card('NARRATOR')['narrator_strategy'])

    def test_rejected_narrator_save_during_suggest_restores_the_saved_strategy(self):
        mutate = voice_routes._mutate_book_voice_entry

        def refuse_narrator(speaker, *args, **kwargs):
            if speaker == 'NARRATOR':
                raise HTTPException(status_code=409, detail='Book state busy')
            return mutate(speaker, *args, **kwargs)

        for strategy in ('global', None):
            with self.subTest(saved_strategy=strategy):
                with patch.object(voice_routes, '_mutate_book_voice_entry', side_effect=refuse_narrator):
                    self.assert_saved(self.run_page('narrator refused during suggest', narrator_strategy=strategy))
                self.assertEqual('alto', self.get_card()['candidates'][0]['candidate_id'])
                narrator = self.get_card('NARRATOR')
                if strategy is None:
                    self.assertNotIn('narrator_strategy', narrator)
                else:
                    self.assertEqual(strategy, narrator['narrator_strategy'])
