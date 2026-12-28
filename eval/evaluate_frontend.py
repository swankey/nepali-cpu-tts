"""Evaluate Nepali + Nepanglish frontend latency, normalization, and zero-<unk> coverage."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

from nepali_tts.frontend import NepaliTTSFrontend
from nepali_tts.frontend.tokenizer import UNK_ID


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    bench_path = Path(__file__).resolve().parent / "benchmark_sentences.jsonl"
    rows = [json.loads(line) for line in bench_path.read_text(encoding="utf-8").splitlines() if line.strip()]

    frontend = NepaliTTSFrontend()
    unk_count = 0
    t0 = time.perf_counter()

    for row in rows:
        norm = frontend.normalize(row["text"])
        ids, phonemes = frontend.text_to_ids(row["text"], normalize=True)
        row_unks = ids.count(UNK_ID)
        unk_count += row_unks
        ipa = frontend.format_ipa(phonemes)
        print(f"[{row['id']} | {row['category']}]")
        print(f"  RAW : {row['text']}")
        print(f"  NORM: {norm}")
        print(f"  IPA : {ipa}  (unks={row_unks})")

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    print("-" * 72)
    print(
        f"Evaluated {len(rows)} benchmark sentences in {elapsed_ms:.2f} ms "
        f"({elapsed_ms / len(rows):.2f} ms/sentence) | Total <unk>: {unk_count}"
    )
    return 0 if unk_count == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
