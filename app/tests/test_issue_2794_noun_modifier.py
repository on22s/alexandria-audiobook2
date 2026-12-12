"""Hold the parse fixed while checking the noun modifier rule."""
import unittest
from unittest.mock import patch

import pass_quality
import quote_role_parser as parser


class NounModifierTests(unittest.TestCase):
    def test_lead_filter_admits_every_article_and_only_one_intervening_word(self):
        lead = pass_quality._AUTO_TERM_MODIFIER_LEAD
        for article in parser._ARTICLES:
            with self.subTest(article=article):
                self.assertRegex(f"It was {article.upper()} old ", lead)
                self.assertNotRegex(f"It was {article} very old ", lead)
        self.assertNotRegex("It was that old ", lead)

    def test_auxiliary_root_and_first_word_after_the_noun(self):
        # Supply the dependencies directly so a parser update cannot change
        # which condition rejects the phrase.
        from spacy.attrs import LOWER
        from spacy.tokens import Doc
        from spacy.vocab import Vocab

        vocab = Vocab(lex_attr_getters={LOWER: str.lower})
        for tail, pos, body, expected in [
                ("for", "ADP", "NOUN", True),     # "for racing" stops at the preposition
                ("still", "ADV", "NOUN", False),  # "still racing" reaches the verb
                ("was", "AUX", "NOUN", False),
                ("for", "ADP", "AUX", False)]:    # an auxiliary inside the quote
            with self.subTest(tail=tail, body=body):
                doc = Doc(vocab, words=["It", "was", "the", "old", "“", "Red", "”", "mode", tail, "racing"],
                          spaces=[True, True, True, True, False, False, True, True, True, False],
                          heads=[1, 1, 7, 7, 5, 7, 5, 1, 7, 8],
                          deps=["nsubj", "ROOT", "det", "amod", "punct", "nmod", "punct", "attr", "dep", "dep"],
                          pos=["PRON", "AUX", "DET", "ADJ", "PUNCT", body, "PUNCT", "NOUN", pos, "VERB"],
                          tags=["PRP", "VBD", "DT", "JJ", "``", "NN", "''", "NN", "", "VBG"])
                with patch.object(parser, "_ensure_parser", return_value=lambda text: doc), \
                     patch.object(parser, "_is_english_noun", return_value=True), \
                     patch.object(parser, "_can_be_verb", return_value=False):
                    self.assertEqual(expected, parser.is_quoted_noun_modifier(
                        doc.text, doc.text.index("“"), doc.text.index("”")))
