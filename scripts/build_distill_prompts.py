"""CLI script to curate a license-clean, phoneme-balanced Nepali + Nepanglish prompt file.

Examples:
  # Offline smoke-test corpus (250 prompts, zero network needed)
  python scripts/build_distill_prompts.py --target 250 --out data/prompts_smoke.txt

  # Full Colab Pro corpus (12,000 prompts: IndicCorpV2 CC0 + FLEURS CC-BY-4.0 + Nepanglish)
  python scripts/build_distill_prompts.py --target 12000 --use-hf-corpora --out data/prompts_full.txt
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Iterator, List

from nepali_tts.data.prompt_curator import (
    curate_phoneme_balanced_prompts,
    generate_domain_nepanglish_prompts,
    save_curated_prompts,
)


def _iter_hf_cc0_ccby_sentences(max_indiccorp: int = 35000) -> Iterator[str]:
    """Stream clean CC0/CC-BY-4.0 Nepali sentences from Hugging Face (for Colab Pro)."""
    from datasets import load_dataset  # type: ignore

    # 1. AI4Bharat IndicCorpV2 Nepali Devanagari (CC0-1.0, native Parquet streaming)
    print(f"Streaming up to {max_indiccorp} lines from ai4bharat/IndicCorpV2 (split=npi_Deva, CC0-1.0)...")
    try:
        indic = load_dataset(
            "ai4bharat/IndicCorpV2",
            "indiccorp_v2",
            split="npi_Deva",
            streaming=True,
        )
        seen = 0
        for row in indic:
            text = (row.get("text") or "").strip()
            if not text:
                continue
            for sent in text.replace("?", "?|").replace("!", "!|").replace("।", "।|").split("|"):
                sent = sent.strip()
                if sent:
                    yield sent
                    seen += 1
                    if seen >= max_indiccorp:
                        break
            if seen >= max_indiccorp:
                break
    except Exception as exc:
        print(f"Warning: could not stream ai4bharat/IndicCorpV2: {exc}")

    # 2. Google FLEURS Nepali train split (CC-BY-4.0, clean spoken-length sentences)
    print("Streaming google/fleurs (ne_np, train, CC-BY-4.0)...")
    try:
        fleurs = load_dataset("google/fleurs", "ne_np", split="train")
        for row in fleurs:
            txt = row.get("transcription") or row.get("raw_transcription") or ""
            if txt:
                yield txt
    except Exception as exc:
        print(f"Note: skipped google/fleurs ({exc}); IndicCorpV2 + domain prompts provide full coverage.")


def main(argv: List[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    parser = argparse.ArgumentParser(description="Build phoneme-balanced Nepali + Nepanglish TTS prompts.")
    parser.add_argument("--target", type=int, default=500, help="Number of prompts to curate.")
    parser.add_argument("--out", type=Path, required=True, help="Output prompts .txt path.")
    parser.add_argument("--report", type=Path, default=None, help="Optional JSON coverage report path.")
    parser.add_argument("--domain-count", type=int, default=1500, help="Offline Nepali/Nepanglish pool size.")
    parser.add_argument(
        "--use-hf-corpora",
        action="store_true",
        help="Also stream CC0 IndicCorpV2 + CC-BY-4.0 FLEURS from Hugging Face (recommended on Colab Pro).",
    )
    parser.add_argument("--max-indiccorp", type=int, default=35000, help="Max IndicCorpV2 sentences to scan.")
    args = parser.parse_args(argv)

    candidates: List[str] = generate_domain_nepanglish_prompts(target_count=args.domain_count)
    if args.use_hf_corpora:
        candidates.extend(_iter_hf_cc0_ccby_sentences(max_indiccorp=args.max_indiccorp))

    prompts, report = curate_phoneme_balanced_prompts(
        candidates=candidates,
        target_count=args.target,
    )
    report_path = args.report or args.out.with_suffix(".report.json")
    save_curated_prompts(prompts, report, args.out, report_path)

    print(f"Saved {len(prompts)} curated prompts -> {args.out}")
    print(json.dumps(asdict(report), indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
