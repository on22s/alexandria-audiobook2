"""Portable names stay byte-bounded, collision-aware, and filesystem-usable."""
from pathlib import Path
import tempfile
import unittest

from hypothesis import example, given, strategies as st

from tests.hypothesis_profile import ACTIVE_SETTINGS
from utils import secure_filename


class PortableFilenameTests(unittest.TestCase):
    def test_reserved_device_check_matches_windows_component_rules(self):
        from utils import is_windows_reserved_device_name
        devices = ['CON', 'PRN', 'AUX', 'NUL', 'CONIN$', 'CONOUT$']
        devices += [prefix + digit for prefix in ('COM', 'LPT')
                    for digit in '123456789\u00b9\u00b2\u00b3']
        for device in devices:
            for name in (device, device.lower() + '.wav', device + ' .mp3'):
                with self.subTest(name=name):
                    self.assertTrue(is_windows_reserved_device_name(name))
        for name in ('', 'CONSOLE.wav', 'COM0.wav', 'COM10.mp3', 'LPT10.wav',
                     'ordinary file.wav', '\u58f0.wav'):
            with self.subTest(name=name):
                self.assertFalse(is_windows_reserved_device_name(name))

    def test_utf8_byte_cap_preserves_complete_codepoints_and_actual_staging_file(self):
        names=['声'*150,'Ж'*150,'abc声'*70,'a'*150,'声'*49+'ab','声'*49+'abc']
        with tempfile.TemporaryDirectory() as tmp:
            for name in names:
                with self.subTest(name=name[:12]):
                    safe=secure_filename(name)
                    self.assertLessEqual(len(safe.encode()),150)
                    self.assertEqual(safe,secure_filename(safe))
                    path=Path(tmp)/(safe+'.json.upload.'+'f'*32)
                    path.write_bytes(b'preserved staging payload')
                    self.assertEqual(b'preserved staging payload',path.read_bytes())
        self.assertNotEqual(secure_filename('声'*150+'one'),secure_filename('声'*150+'two'))
        self.assertEqual('a'*150,secure_filename('a'*150))
        self.assertEqual('声'*49+'abc',secure_filename('声'*49+'abc'))

    def test_leading_dots_and_spaces_are_removed(self):
        # A leading dot hides the file on Linux and macOS, and names a parent directory as "..".
        for name, expected in (('.env', 'env'), ('..hidden.wav', 'hidden.wav'), (' padded.wav', 'padded.wav'),
                               ('. .mixed.json', 'mixed.json'), ('.CON', '_CON'), ('../up.wav', '_up.wav'),
                               ('.', ''), ('..', ''), ('. .', ''), ('inner.dot.wav', 'inner.dot.wav')):
            with self.subTest(name=name):
                self.assertEqual(expected, secure_filename(name))

    @ACTIVE_SETTINGS
    @given(st.builds(''.join, st.tuples(st.text(alphabet='. /\\', max_size=4), st.text(max_size=12))))
    @example('.env')
    @example(' .env')
    def test_no_name_starts_or_ends_with_a_dot_or_space(self, name):
        safe = secure_filename(name)
        self.assertEqual(safe.strip('. '), safe)

    def test_reserved_devices_and_trailing_dots_spaces_are_normalized(self):
        devices=['CON','prn','AuX','NUL']
        devices += [prefix+str(n) for prefix in ('COM','LPT') for n in range(1,10)]
        devices += ['COM¹','COM²','LPT³']
        for device in devices:
            for name in (device,device+'.wav',device+' .txt'):
                with self.subTest(name=name):
                    safe=secure_filename(name)
                    self.assertTrue(safe.startswith('_'))
                    self.assertEqual(safe,secure_filename(safe))
        for name in ('adapter.','voice ','voice. .'):
            with self.subTest(name=name):
                safe=secure_filename(name)
                self.assertFalse(safe.endswith(('.', ' ')))
                self.assertTrue(safe)
        for name in ('CONSOLE','COM0','COM10','LPT10','声.wav','ordinary file.json'):
            self.assertEqual(name,secure_filename(name))
