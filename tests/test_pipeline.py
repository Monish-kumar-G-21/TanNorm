"""Tests for core normalization, signal preservation, training split and demo data."""
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from tannorm import TanNorm, extract_intensity, phonetic_skeleton, load_dataset, split_dataset, CLASSES


class TanNormTests(unittest.TestCase):
    def test_intensity_before_cleanup(self):
        model = TanNorm(dictionary={"semmaa": "semma", "nallaa": "nalla"})
        out = model.transform("padam semmaaaa nallaa irukku!!! 😍")
        self.assertEqual(out.normalized, "padam semma nalla irukku emojipos")
        self.assertEqual(out.intensity.elongation_count, 1)
        self.assertEqual(out.intensity.elongation_max_run, 4)
        self.assertEqual(out.intensity.exclam_count, 3)
        self.assertEqual(out.intensity.emoji_pos, 1)
        self.assertEqual(out.normalized_with_intensity.split()[0], out.intensity.as_token())

    def test_intensity_vector(self):
        features = extract_intensity("WOW!!! 😡")
        self.assertEqual(len(features.as_vector()), 10)
        self.assertEqual(features.emoji_neg, 1)
        self.assertGreater(features.caps_ratio, 0)
        self.assertGreaterEqual(features.intensity_score, 0)
        self.assertLessEqual(features.intensity_score, 1)

    def test_phonetic_variants(self):
        self.assertEqual(phonetic_skeleton("padam"), phonetic_skeleton("paadam"))
        self.assertEqual(phonetic_skeleton("padam"), phonetic_skeleton("patam"))

    def test_noise_removal(self):
        out = TanNorm().transform("hello @user https://example.org #movie!!!")
        self.assertNotIn("https", out.normalized)
        self.assertNotIn("@user", out.normalized)
        self.assertIn("movie", out.normalized)
        self.assertEqual(out.intensity.exclam_count, 3)

    def test_dictionary_roundtrip(self):
        model = TanNorm().fit(["padam nalla"] * 3 + ["paadam nalla", "patam nalla"])
        self.assertGreater(model.stats()["dictionary_size"], 0)
        with tempfile.TemporaryDirectory() as folder:
            model.save(folder)
            restored = TanNorm.from_dictionary_file(Path(folder) / "variant_dictionary.json")
            self.assertEqual(model.dictionary, restored.dictionary)
            self.assertEqual(model.normalize("paadam"), restored.normalize("paadam"))

    def test_sample_data_and_splits(self):
        df = load_dataset(ROOT / "data" / "sample_tamil_english.csv")
        self.assertEqual(len(df), 2220)
        self.assertEqual(set(df.label), set(CLASSES))
        train, validation, test = split_dataset(df, seed=42)
        self.assertEqual((len(train), len(validation), len(test)), (1554, 222, 444))
        self.assertFalse(set(train.text) & set(test.text))
        self.assertFalse(set(validation.text) & set(test.text))
        self.assertFalse(set(train.text) & set(validation.text))
        self.assertEqual(set(train.label), set(CLASSES))

    def test_empty_input(self):
        out = TanNorm().transform(None)
        self.assertEqual(out.normalized, "")
        self.assertTrue(0 <= out.intensity.intensity_score <= 1)


if __name__ == "__main__":
    unittest.main()
