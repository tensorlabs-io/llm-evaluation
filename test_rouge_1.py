import unittest

from streamlit_app import rouge_1


class RougeOneRecallTests(unittest.TestCase):
    def test_single_match_does_not_cover_repeated_reference(self):
        self.assertEqual(rouge_1("cat", "cat cat"), 0.5)

    def test_clips_each_unigram_independently(self):
        self.assertAlmostEqual(rouge_1("red red blue", "red blue blue"), 2 / 3)

    def test_repeated_matches_count_up_to_reference_frequency(self):
        self.assertEqual(rouge_1("cat cat cat", "cat cat"), 1.0)

    def test_extra_words_do_not_reduce_recall(self):
        self.assertEqual(rouge_1("red blue green", "green blue"), 1.0)

    def test_case_and_whitespace(self):
        self.assertEqual(rouge_1("CAT\tdog", "dog  cat"), 1.0)

    def test_disjoint(self):
        self.assertEqual(rouge_1("red", "blue"), 0.0)

    def test_empty_reference(self):
        self.assertEqual(rouge_1("cat", "   "), 0.0)

    def test_empty_hypothesis(self):
        self.assertEqual(rouge_1("", "cat"), 0.0)
