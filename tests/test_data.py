"""Unit tests for the phoneme-balanced prompt curator and CER quality gate."""

from __future__ import annotations

import unittest

from nepali_tts.data.prompt_curator import (
    curate_phoneme_balanced_prompts,
    generate_domain_nepanglish_prompts,
)
from nepali_tts.data.quality import compute_cer, compute_per


class TestPromptCuratorAndQuality(unittest.TestCase):
    def test_domain_prompt_generation_and_curation(self) -> None:
        raw = generate_domain_nepanglish_prompts(target_count=600)
        self.assertGreaterEqual(len(raw), 500)

        selected, report = curate_phoneme_balanced_prompts(raw, target_count=150)
        self.assertEqual(len(selected), 150)
        self.assertEqual(report.selected_count, 150)
        # Should cover >75% of the entire unified Nepali+English IPA inventory even from 150 prompts!
        self.assertGreaterEqual(report.phoneme_coverage_pct, 75.0)
        self.assertGreaterEqual(report.unique_diphones_covered, 250)

    def test_cer_metric_handles_nepali_normalization(self) -> None:
        self.assertEqual(
            compute_cer("आज ४:३० बजे बैठक छ।", "आज साढे चार बजे बैठक छ"),
            0.0,
        )
        # Small typo yields low CER
        cer_small = compute_cer("नेपालको राजधानी काठमाडौं हो", "नेपालको राजधानी काठमांडू हो")
        self.assertGreater(cer_small, 0.0)
        self.assertLess(cer_small, 0.15)
        # Completely wrong hypothesis yields high CER
        cer_bad = compute_cer("नमस्ते, आजको मौसम राम्रो छ", "भोलि बिहान पानी पर्छ")
        self.assertGreater(cer_bad, 0.5)

    def test_per_handles_nepanglish_script_mismatch(self) -> None:
        # ASR often writes English words in Devanagari ('जुम मिटिङ' vs 'Zoom meeting').
        # Raw CER penalizes script differences heavily, while IPA PER stays low!
        ref = "आज साढे चार बजे Zoom meeting छ।"
        hyp = "आज साढे चार बजे जुम मिटिङ छ।"
        per = compute_per(ref, hyp)
        cer = compute_cer(ref, hyp)
        self.assertLess(per, 0.12)
        self.assertLess(per, cer)


if __name__ == "__main__":
    unittest.main()
