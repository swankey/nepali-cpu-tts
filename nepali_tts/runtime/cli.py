"""Command-line interface for nepali-cpu-tts (frontend inspect + ONNX CPU synthesis)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from nepali_tts.frontend import NepaliTTSFrontend


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="nepali-tts",
        description="Commercial-friendly (Apache-2.0) CPU-only Nepali + Nepanglish TTS",
    )
    parser.add_argument(
        "--text",
        type=str,
        required=True,
        help="Input Nepali or Nepanglish text to inspect or synthesize.",
    )
    parser.add_argument(
        "--inspect",
        action="store_true",
        help="Inspect text normalization, schwa-aware IPA phonemes, and token IDs (no ONNX model needed).",
    )
    parser.add_argument(
        "--model-dir",
        type=Path,
        default=None,
        help="Path to exported ONNX model directory containing config.json.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("output.wav"),
        help="Output WAV path (default: output.wav).",
    )
    parser.add_argument(
        "--speaker",
        type=str,
        default="nepal_female",
        help="Speaker name or integer ID (default: nepal_female).",
    )
    parser.add_argument(
        "--speed",
        type=float,
        default=1.0,
        help="Speaking speed multiplier (1.0 = normal, >1.0 = faster, <1.0 = slower).",
    )
    parser.add_argument(
        "--threads",
        type=int,
        default=4,
        help="CPU threads for ONNX Runtime (default: 4).",
    )
    parser.add_argument(
        "--int8",
        action="store_true",
        help="Use INT8 quantized Matcha-TTS ONNX model if present.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    # Ensure clean UTF-8 printing on Windows terminals
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    parser = build_parser()
    args = parser.parse_args(argv)

    frontend = NepaliTTSFrontend()
    normalized = frontend.normalize(args.text)
    ids, phonemes = frontend.text_to_ids(args.text, normalize=True)

    if args.inspect or args.model_dir is None:
        print(f"Input:      {args.text}")
        print(f"Normalized: {normalized}")
        print(f"IPA:        {frontend.format_ipa(phonemes)}")
        print(f"Phonemes:   {len(phonemes)} | Model IDs: {len(ids)} (vocab={frontend.vocab_size})")
        if not args.inspect and args.model_dir is None:
            print("\nTip: Pass --model-dir <path_to_onnx_export> to synthesize 24 kHz WAV audio.")
        return 0

    from nepali_tts.runtime.engine import NepaliCPUTTS

    speaker: str | int = int(args.speaker) if args.speaker.isdigit() else args.speaker
    length_scale = 1.0 / max(args.speed, 0.25)

    tts = NepaliCPUTTS(
        model_dir=args.model_dir,
        num_threads=args.threads,
        use_int8=args.int8,
    )
    stats = tts.synthesize_to_file(
        text=args.text,
        output_wav=args.out,
        speaker=speaker,
        length_scale=length_scale,
    )
    print(
        f"Saved {args.out} ({stats.audio_seconds:.2f}s audio in "
        f"{stats.inference_seconds*1000:.1f} ms | CPU RTF={stats.rtf:.3f})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
