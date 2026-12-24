"""Property rule for the recovery of hidden .pending-<id> take folders (#3913).

A backup, a sync tool or a crash can leave such a folder in any state. All
inputs are synthetic.
"""
import json
import sys
import tempfile
import unittest
from pathlib import Path

from hypothesis import example, given, strategies as st

import audio_take_history
from book_state_transaction import ensure_book_state
from tests import hypothesis_profile, test_takes_repair_bundle

_STEPS = ('manifest away', 'manifest back', 'cut copy', 'change copy', 'copy away',
          'live away', 'live changes', 'line pending', 'foreign file', 'open book')


def _get_contents(root):
    return [path.read_bytes() for path in root.rglob('*.wav')]


class RetiredRecoveryRuleTests(unittest.TestCase):
    def test_uses_the_shared_profile(self):
        for item in hypothesis_profile.given_test_settings(sys.modules[__name__]).values():
            self.assertEqual(hypothesis_profile.ACTIVE_SETTINGS, item)

    @given(switch=st.booleans(), steps=st.lists(st.tuples(st.sampled_from(_STEPS), st.integers(0, 2)), max_size=6))
    @example(switch=True, steps=[('live away', 0), ('manifest away', 0)])
    @example(switch=False, steps=[('manifest away', 0), ('live changes', 1)])
    @example(switch=False, steps=[('cut copy', 0), ('manifest away', 0)])
    def test_opening_a_book_never_removes_the_last_copy_of_a_recording(self, switch, steps):
        """If this breaks, opening a book after a crash or a restored backup deletes recordings (#3913)."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            folder = test_takes_repair_bundle.RetiredTakeHistoryTests()._write_pending_of_three(root, switch=switch)
            manifest = (folder / 'manifest.json').read_bytes()
            for step, number in (*steps, ('open book', 0)):
                copies, live = sorted(folder.glob('*.wav')), sorted((root / 'voicelines').glob('*.wav'))
                copy = copies[number % len(copies)] if copies else None
                take = live[number % len(live)] if live else None
                if step == 'open book':
                    before = _get_contents(root)
                    audio_take_history._DEFERRED_PENDING.clear()  # a restart
                    with ensure_book_state(str(root)):
                        pass
                    after = _get_contents(root)
                    for content in before:  # a cut copy may go while the whole take is there
                        self.assertTrue(any(kept.startswith(content) for kept in after), steps)
                elif step == 'manifest away':
                    (folder / 'manifest.json').unlink(missing_ok=True)
                elif step == 'manifest back' and folder.is_dir():
                    (folder / 'manifest.json').write_bytes(manifest)
                elif step == 'foreign file' and folder.is_dir():
                    (folder / 'notes.txt').write_text('x', encoding='utf-8')
                elif step in ('cut copy', 'change copy') and copy:
                    data = copy.read_bytes()
                    copy.write_bytes(data[:-9] if step == 'cut copy' else data[:-1] + b'\x55')
                elif step == 'copy away' and copy:
                    copy.unlink()
                elif step == 'live away' and take:
                    take.unlink()
                elif step == 'live changes' and take:
                    take.write_bytes(take.read_bytes()[:-1] + b'\x66')
                elif step == 'line pending' and (root / 'chunks.json').exists():
                    rows = json.loads((root / 'chunks.json').read_text(encoding='utf-8'))
                    if rows:
                        rows[number % len(rows)]['status'] = 'pending'
                        (root / 'chunks.json').write_text(json.dumps(rows), encoding='utf-8')


if __name__ == '__main__':
    unittest.main()
