import unittest

from medrag.arabic import jaccard, normalize, token_set, tokenize
from medrag.config import TextConfig


class TestNormalize(unittest.TestCase):
    def test_unifies_alef_and_yaa(self):
        self.assertEqual(normalize("أحمد"), normalize("احمد"))
        self.assertEqual(normalize("إبراهيم"), normalize("ابراهيم"))
        self.assertEqual(normalize("مستشفى"), normalize("مستشفي"))

    def test_strips_diacritics_and_tatweel(self):
        self.assertEqual(normalize("مَرَض"), "مرض")
        self.assertEqual(normalize("مـــرض"), "مرض")

    def test_removes_punctuation_and_lowercases(self):
        self.assertEqual(normalize("ألم، حرارة!"), "الم حراره")
        self.assertEqual(normalize("MRI Scan"), "mri scan")

    def test_handles_non_string(self):
        self.assertEqual(normalize(None), "")


class TestTokenize(unittest.TestCase):
    def test_drops_stopwords_and_short_tokens(self):
        tokens = tokenize("أعاني من ألم في المعدة بعد الأكل")
        self.assertIn("الم", tokens)
        self.assertNotIn("من", tokens)
        self.assertNotIn("في", tokens)

    def test_light_stem_is_applied(self):
        cfg = TextConfig(light_stem=True, strip_stopwords=False)
        self.assertEqual(tokenize("المعدة", cfg), ["معد"])
        cfg_no_stem = TextConfig(light_stem=False, strip_stopwords=False)
        self.assertEqual(tokenize("المعدة", cfg_no_stem), ["المعده"])

    def test_empty_input(self):
        self.assertEqual(tokenize(""), [])
        self.assertEqual(tokenize("من في على"), [])


class TestJaccard(unittest.TestCase):
    def test_identical(self):
        self.assertEqual(jaccard(token_set("حرارة وصداع"), token_set("حرارة وصداع")), 1.0)

    def test_disjoint(self):
        self.assertEqual(jaccard(token_set("حرارة"), token_set("سفر")), 0.0)

    def test_rejects_raw_strings(self):
        with self.assertRaises(TypeError):
            jaccard("حرارة", "حرارة")

    def test_token_set(self):
        self.assertEqual(token_set("المعدة المعدة"), {"معد"})


if __name__ == "__main__":
    unittest.main()
