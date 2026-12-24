import hashlib
import io
import shutil
import struct
import subprocess
import unittest
from unittest.mock import patch

from hypothesis import example, given, strategies as st
from PIL import Image, features
from m4b_cover import CoverValidationError, get_normalized_cover
from tests import hypothesis_profile  # noqa: F401 - activates deterministic CI profile


def damaged_png_crc_bytes():
    """Valid PNG with one bit flipped in the IDAT chunk CRC (triggers Pillow SyntaxError)."""
    out = io.BytesIO()
    with Image.new('RGB', (8, 6), (30, 100, 170)) as image:
        image.save(out, format='PNG')
    raw = bytearray(out.getvalue())
    idat = raw.index(b'IDAT')
    length = struct.unpack('>I', raw[idat - 4:idat])[0]
    raw[idat + 4 + length] ^= 1
    return bytes(raw)


def damaged_avif_bytes():
    """Valid AVIF with a corrupted byte that triggers Pillow RuntimeError when AVIF is built."""
    if not features.check('avif'):
        return b''
    from PIL import UnidentifiedImageError
    out = io.BytesIO()
    with Image.new('RGB', (8, 6), (30, 100, 170)) as image:
        image.save(out, format='AVIF')
    raw = bytearray(out.getvalue())
    skipped = 0
    for pos in range(len(raw)):
        candidate = bytearray(raw)
        candidate[pos] ^= 0xFF
        try:
            with Image.open(io.BytesIO(candidate)) as img:
                img.verify()
            with Image.open(io.BytesIO(candidate)) as img:
                img.load()
        except RuntimeError:
            return bytes(candidate)
        except (UnidentifiedImageError, OSError, SyntaxError, ValueError):
            skipped += 1
    return bytes(raw[:81]) if skipped >= 0 else b''


def get_tiff_with_wrong_strip_type():
    """A TIFF whose StripOffsets entry (tag 273) is marked as a fraction: Pillow raises TypeError."""
    out = io.BytesIO()
    with Image.new('RGB', (8, 6), (30, 100, 170)) as image:
        image.save(out, format='TIFF')
    raw = bytearray(out.getvalue())
    entry = raw.index(struct.pack('<HHI', 273, 4, 1))
    raw[entry + 2] = 5
    return bytes(raw)


def get_picture_too_tall_for_jpeg():
    """A valid GIF that JPEG cannot hold (at most 65,500 rows): decoding works and saving fails."""
    out = io.BytesIO()
    with Image.new('L', (1, 65510)) as image:
        image.save(out, format='GIF')
    return out.getvalue()


DAMAGED_PNG_CRC = damaged_png_crc_bytes()
DAMAGED_AVIF = damaged_avif_bytes()
DAMAGED_QOI = b'qoif' + struct.pack('>IIBB', 8, 6, 3, 0) + b'\xc0'
DAMAGED_EPS = b'%!PS-Adobe-3.0 EPSF-3.0\n%%BoundingBox: 0 0 10 10\nundefined_op_xyz\nshowpage\n%%EOF\n'


class M4bCoverBytesTests(unittest.TestCase):
    def image(self, fmt='PNG'):
        with Image.new('RGBA' if fmt == 'PNG' else 'RGB', (8, 6), (30, 100, 170)) as image:
            out = io.BytesIO()
            image.save(out, format=fmt)
            return out.getvalue()

    def test_pure_normalization_strips_payload_preserves_png_pixels_and_hashes_result(self):
        raw = self.image()
        with patch('builtins.open', side_effect=AssertionError('Must not touch files')):
            result = get_normalized_cover(raw + b'trailing fixture payload')
        self.assertEqual(raw, result['data'])
        self.assertEqual('image/png', result['media_type'])
        self.assertEqual(hashlib.sha256(raw).hexdigest(), result['sha256'])

    def test_small_output_budget_refuses_before_returning_a_cover(self):
        with self.assertRaisesRegex(CoverValidationError, 'byte limit'):
            get_normalized_cover(self.image(), max_output_bytes=20)

    def test_bad_or_truncated_bytes_cannot_become_cover_candidates(self):
        for raw in (b'', b'not an image', self.image()[:-20]):
            with self.subTest(length=len(raw)), self.assertRaises(CoverValidationError):
                get_normalized_cover(raw)

    def test_damaged_png_avif_and_eps_decoder_errors_become_cover_validation_error(self):
        expected = 'Cover must contain a complete, decodable image'
        valid_png = self.image('PNG')
        with self.subTest(case='png_bad_crc'):
            with self.assertRaisesRegex(CoverValidationError, expected):
                get_normalized_cover(DAMAGED_PNG_CRC)
        if DAMAGED_AVIF:
            with self.subTest(case='avif_real_runtime_error'):
                with self.assertRaisesRegex(CoverValidationError, expected):
                    get_normalized_cover(DAMAGED_AVIF)
        with self.subTest(case='avif_runtime_error_patched'):
            with patch.object(Image.Image, 'load', side_effect=RuntimeError('Failed to decode image: Missing or empty image item')):
                with self.assertRaisesRegex(CoverValidationError, expected):
                    get_normalized_cover(valid_png)
        if shutil.which('gs'):
            with self.subTest(case='eps_real_called_process_error'):
                with self.assertRaisesRegex(CoverValidationError, expected):
                    get_normalized_cover(DAMAGED_EPS)
        with self.subTest(case='eps_called_process_error_patched'):
            with patch.object(Image.Image, 'load', side_effect=subprocess.CalledProcessError(1, ['gs'])):
                with self.assertRaisesRegex(CoverValidationError, expected):
                    get_normalized_cover(valid_png)

    @given(fmt=st.sampled_from(('PNG', 'JPEG', 'GIF', 'WEBP', 'TIFF', 'QOI', 'BMP')),
           edits=st.lists(st.tuples(st.floats(0, 1, exclude_max=True), st.integers(0, 255)), min_size=1, max_size=6),
           keep=st.floats(0.05, 1))
    @example(fmt='PNG', edits=[], keep=1.0)
    def test_damaged_pictures_never_escape_cover_validation(self, fmt, edits, keep):
        raw = bytearray(self.image(fmt))
        for place, value in edits:
            raw[int(place * len(raw))] = value
        raws = [bytes(raw[:max(1, int(keep * len(raw)))])]
        if not edits:
            raws = [DAMAGED_PNG_CRC, DAMAGED_AVIF or b'not-an-avif', DAMAGED_QOI, get_tiff_with_wrong_strip_type()]
        for raw in raws:
            try:
                result = get_normalized_cover(raw)
            except CoverValidationError:
                continue
            self.assertIn(result['media_type'], ('image/png', 'image/jpeg'))
            self.assertEqual(hashlib.sha256(result['data']).hexdigest(), result['sha256'])

    def test_the_log_names_the_error_behind_a_refusal(self):
        """The user reads "damaged picture" for every error, also for one in the program."""
        with patch('PIL.ImageOps.exif_transpose', side_effect=NameError('converted')), \
                self.assertLogs('AlexandriaUI', 'WARNING') as log, self.assertRaises(CoverValidationError):
            get_normalized_cover(self.image('PNG'))
        self.assertIn('NameError', log.output[0])
        with self.assertLogs('AlexandriaUI', 'WARNING') as log, self.assertRaises(CoverValidationError):
            get_normalized_cover(get_picture_too_tall_for_jpeg())
        self.assertIn('Error', log.output[0])

    def test_a_picture_that_cannot_be_saved_as_jpeg_is_refused_like_a_damaged_one(self):
        with self.assertRaisesRegex(CoverValidationError, 'Cover must contain a complete, decodable image'):
            get_normalized_cover(get_picture_too_tall_for_jpeg())

    def test_non_png_image_is_normalized_as_rgb_jpeg(self):
        result = get_normalized_cover(self.image('GIF'))
        self.assertEqual('image/jpeg', result['media_type'])
        with Image.open(io.BytesIO(result['data'])) as image:
            self.assertEqual('JPEG', image.format)
            self.assertEqual('RGB', image.mode)
            self.assertEqual((8, 6), image.size)


if __name__ == '__main__':
    unittest.main()
