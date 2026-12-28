"""Comprehensive unit tests for the Nepali + Nepanglish TTS Frontend."""

from __future__ import annotations

import unittest

from nepali_tts.frontend import (
    SYMBOL_TO_ID,
    SYMBOLS,
    EnglishG2P,
    NepaliG2P,
    NepaliTTSFrontend,
    int_to_nepali_words,
    normalize_nepali_text,
)
from nepali_tts.frontend.tokenizer import BOS_ID, EOS_ID, PAD_ID, UNK_ID


class TestNepaliNormalizer(unittest.TestCase):
    def test_traditional_numbers_0_to_99(self) -> None:
        self.assertEqual(int_to_nepali_words(0), "शून्य")
        self.assertEqual(int_to_nepali_words(21), "एक्काइस")
        self.assertEqual(int_to_nepali_words(29), "उनन्तीस")
        self.assertEqual(int_to_nepali_words(49), "उनन्चास")
        self.assertEqual(int_to_nepali_words(79), "उनासी")
        self.assertEqual(int_to_nepali_words(99), "उनान्सय")

    def test_large_nepali_scales(self) -> None:
        self.assertEqual(int_to_nepali_words(100), "एक सय")
        self.assertEqual(int_to_nepali_words(2082), "दुई हजार बयासी")
        self.assertEqual(int_to_nepali_words(150000), "एक लाख पचास हजार")
        self.assertEqual(int_to_nepali_words(10000000), "एक करोड")
        self.assertEqual(int_to_nepali_words(-15), "माइनस पन्ध्र")

    def test_decimals_and_percentages(self) -> None:
        self.assertEqual(normalize_nepali_text("३.१४"), "तीन दशमलव एक चार")
        self.assertEqual(normalize_nepali_text("१२.५%"), "बाह्र दशमलव पाँच प्रतिशत")

    def test_currency(self) -> None:
        self.assertEqual(normalize_nepali_text("रु. ४,५००"), "चार हजार पाँच सय रुपैयाँ")
        self.assertEqual(
            normalize_nepali_text("Rs. 1,250.50"),
            "एक हजार दुई सय पचास रुपैयाँ पचास पैसा",
        )
        self.assertEqual(normalize_nepali_text("NPR 500"), "पाँच सय रुपैयाँ")

    def test_bs_dates(self) -> None:
        self.assertEqual(
            normalize_nepali_text("२०८२/०१/१५"),
            "दुई हजार बयासी साल वैशाख पन्ध्र गते",
        )
        self.assertEqual(
            normalize_nepali_text("2082-12-30"),
            "दुई हजार बयासी साल चैत तीस गते",
        )

    def test_nepali_time_expressions(self) -> None:
        self.assertEqual(normalize_nepali_text("४:३० बजे"), "साढे चार बजे")
        self.assertEqual(normalize_nepali_text("१:३० बजे"), "डेढ बजे")
        self.assertEqual(normalize_nepali_text("२:३० बजे"), "अढाई बजे")
        self.assertEqual(normalize_nepali_text("१०:१५ बजे"), "सवा दस बजे")
        self.assertEqual(normalize_nepali_text("९:४५ बजे"), "पौने दस बजे")
        self.assertEqual(normalize_nepali_text("४:२० बजे"), "चार बजेर बीस मिनेट")

    def test_phone_numbers_read_digit_by_digit(self) -> None:
        out = normalize_nepali_text("९८४१२३४५६७")
        self.assertIn("नौ आठ चार एक दुई तीन चार पाँच छ सात", out)
        out2 = normalize_nepali_text("+977-9841234567")
        self.assertIn("प्लस नौ सात सात", out2)

    def test_abbreviations(self) -> None:
        self.assertEqual(
            normalize_nepali_text("वि.सं. २०८२"),
            "विक्रम संवत् दुई हजार बयासी",
        )
        self.assertEqual(normalize_nepali_text("डा. शर्मा"), "डाक्टर शर्मा")
        self.assertEqual(normalize_nepali_text("ने.रा.बैंक"), "नेपाल राष्ट्र बैंक")
        self.assertEqual(normalize_nepali_text("१० कि.मि."), "दस किलोमिटर")


class TestNepaliG2P(unittest.TestCase):
    def setUp(self) -> None:
        self.g2p = NepaliG2P()

    def _ipa(self, word: str) -> str:
        return "".join(self.g2p.word_to_phonemes(word))

    def test_word_final_schwa_deletion(self) -> None:
        self.assertEqual(self._ipa("कलम"), "kʌlʌm")
        self.assertEqual(self._ipa("नेपाल"), "nepal")
        self.assertEqual(self._ipa("किताब"), "kit̪ab")
        self.assertEqual(self._ipa("मानिस"), "manis")
        self.assertEqual(self._ipa("सहर"), "sʌɦʌr")

    def test_nepali_final_schwa_retention(self) -> None:
        # Consonant clusters retain final schwa
        self.assertEqual(self._ipa("अन्त"), "ʌnt̪ʌ")
        self.assertEqual(self._ipa("शब्द"), "sʌbd̪ʌ")
        self.assertEqual(self._ipa("मात्र"), "mat̪rʌ")
        # Nepali imperatives & core function words retain final schwa
        self.assertEqual(self._ipa("गर"), "ɡʌrʌ")
        self.assertEqual(self._ipa("अब"), "ʌbʌ")
        self.assertEqual(self._ipa("तर"), "t̪ʌrʌ")
        self.assertEqual(self._ipa("छैन"), "tsʰʌinʌ")
        self.assertEqual(self._ipa("होइन"), "ɦoinʌ")
        # Nepali verb endings (-एर, -छ, -दैन) retain final schwa
        self.assertEqual(self._ipa("खाएर"), "kʰaerʌ")
        self.assertEqual(self._ipa("गरेर"), "ɡʌrerʌ")
        self.assertEqual(self._ipa("हुनेछ"), "ɦunetsʰʌ")
        self.assertEqual(self._ipa("हुँदैन"), "ɦũd̪ʌinʌ")

    def test_word_medial_schwa_deletion(self) -> None:
        self.assertEqual(self._ipa("कमला"), "kʌmla")
        self.assertEqual(self._ipa("सरकार"), "sʌrkar")
        self.assertEqual(self._ipa("जनता"), "dzʌnt̪a")

    def test_morphological_suffix_boundary(self) -> None:
        self.assertEqual(self._ipa("नेपालको"), "nepalko")
        self.assertEqual(self._ipa("किताबमा"), "kit̪abma")

    def test_nepali_phonology_sibilant_conjuncts_nasal(self) -> None:
        # श, ष, स merge to s in spoken Nepali
        self.assertEqual(self._ipa("शहर"), "sʌɦʌr")
        # Conjuncts क्ष, ज्ञ
        self.assertEqual(self._ipa("क्षेत्र"), "tsʰet̪rʌ")
        self.assertEqual(self._ipa("शिक्षा"), "siktsʰa")
        self.assertEqual(self._ipa("ज्ञान"), "ɡjan")
        # Nasalization (homorganic anusvara & chandrabindu)
        self.assertIn("ŋ", self.g2p.word_to_phonemes("मंगल"))
        self.assertIn("ĩ", self.g2p.word_to_phonemes("तपाईं"))


class TestNepanglishFrontend(unittest.TestCase):
    def setUp(self) -> None:
        self.frontend = NepaliTTSFrontend(use_cmudict=False)

    def test_symbol_table_uniqueness_and_lexicon_coverage(self) -> None:
        self.assertEqual(len(SYMBOLS), len(set(SYMBOLS)))
        # Every phoneme in the Nepali exception lexicon must exist in SYMBOLS
        for word, phones in self.frontend.nepali_g2p.lexicon.items():
            for p in phones:
                self.assertIn(p, SYMBOL_TO_ID, f"Missing symbol {p!r} from {word!r}")

    def test_english_g2p_lexicon_acronyms_and_fallback(self) -> None:
        en = EnglishG2P(use_cmudict=False)
        self.assertEqual(en.word_to_phonemes("Zoom"), ["z", "u", "m"])
        self.assertEqual(en.word_to_phonemes("meeting"), ["m", "i", "ʈ", "i", "ŋ"])
        self.assertEqual(en.word_to_phonemes("ATM"), ["eɪ", "ʈ", "i", "e", "m"])
        # Unseen English word uses fallback cleanly without errors
        oov = en.word_to_phonemes("blockchain")
        self.assertTrue(len(oov) >= 5)
        for p in oov:
            self.assertIn(p, SYMBOL_TO_ID)

    def test_full_nepanglish_sentence_no_unk(self) -> None:
        sentence = "आज ४:३० बजे Zoom meeting छ, रु. २,५०० eSewa बाट payment गर्नुहोस्!"
        ids, phonemes = self.frontend.text_to_ids(sentence)
        self.assertNotIn(UNK_ID, ids, f"Unexpected <unk> in phonemes: {phonemes}")
        # Check interspersed blank structure: [PAD, BOS, PAD, ..., PAD, EOS, PAD]
        self.assertEqual(ids[0], PAD_ID)
        self.assertEqual(ids[1], BOS_ID)
        self.assertEqual(ids[-2], EOS_ID)
        self.assertEqual(ids[-1], PAD_ID)
        # Verify both Nepali and English segments survived cleanly
        ipa_str = self.frontend.format_ipa(phonemes)
        self.assertIn("zum", ipa_str)
        self.assertIn("miʈiŋ", ipa_str)
        self.assertIn("peɪmenʈ", ipa_str)
        self.assertIn("saɖʱe", ipa_str)

    def test_danda_preserved_as_punctuation_token(self) -> None:
        ids, phonemes = self.frontend.text_to_ids("ढिला गर्नु हुँदैन।")
        self.assertNotIn(UNK_ID, ids)
        self.assertEqual(phonemes[-1], "।")
        self.assertIn("ɦũd̪ʌinʌ", self.frontend.format_ipa(phonemes))


if __name__ == "__main__":
    unittest.main()
