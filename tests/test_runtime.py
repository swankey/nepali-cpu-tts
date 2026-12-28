"""Unit tests for the zero-PyTorch runtime helpers and CLI inspect mode."""

from __future__ import annotations

import io
import unittest
from contextlib import redirect_stdout

from nepali_tts.runtime.cli import main as cli_main
from nepali_tts.runtime.engine import split_nepali_sentences


class TestRuntimeHelpers(unittest.TestCase):
    def test_sentence_splitting_nepali_danda(self) -> None:
        text = "नमस्ते! आज कस्तो छ? मेरो नाम नेपाल हो। भोलि भेटौँला।"
        chunks = split_nepali_sentences(text)
        self.assertEqual(len(chunks), 4)
        self.assertEqual(chunks[0], "नमस्ते!")
        self.assertEqual(chunks[2], "मेरो नाम नेपाल हो।")

    def test_cli_inspect_mode_succeeds_without_onnx(self) -> None:
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = cli_main(
                ["--inspect", "--text", "आज ४:३० बजे Zoom meeting छ, रु. ५०० तिर्नुहोस्।"]
            )
        self.assertEqual(rc, 0)
        out = buf.getvalue()
        self.assertIn("साढे चार बजे", out)
        self.assertIn("पाँच सय रुपैयाँ", out)
        self.assertIn("zum", out)


if __name__ == "__main__":
    unittest.main()
