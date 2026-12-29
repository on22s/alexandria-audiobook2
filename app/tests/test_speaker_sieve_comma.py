"""A comma between a known speaker tag and the next quotation keeps the same speaker (#4578)."""
import contextlib
import io
import unittest

import three_pass_generate as tp
from generate_script import LLMGenParams
from tests.test_pass_boundary_retry_regressions import client_for


class SpeakerSieveCommaTests(unittest.TestCase):
    def test_a_comma_after_the_tag_needs_no_model_request(self):
        for source, tag in (('“Run,” Mara said, “take the lantern.”', 'Mara said,'),
                            ('"Run," Mara said, "take the lantern."', 'Mara said,'),
                            ('“Run,” said Mara,\t“take the lantern.”', 'said Mara,')):
            with self.subTest(source=source):
                rows = [{'type': 'SPOKEN', 'text': 'Run,'}, {'type': 'NARRATOR', 'text': tag},
                        {'type': 'SPOKEN', 'text': 'take the lantern.'}]
                client, calls = client_for([])
                with contextlib.redirect_stdout(io.StringIO()):
                    result, _ = tp.attribute_batch_voted(
                        client, 'fixture', rows, LLMGenParams(max_tokens=800, structured_output='off'),
                        ['MARA', 'TOM'], source_text=source, max_retries=0)
                self.assertEqual([], calls)
                self.assertEqual(['MARA', 'NARRATOR', 'MARA'], [row['speaker'] for row in result])


if __name__ == '__main__':
    unittest.main()
