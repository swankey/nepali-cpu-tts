# Nepali CPU TTS (`nepali-cpu-tts`)

Commercial-friendly (**Apache-2.0 / MIT**), natural-sounding **Nepali + Nepanglish (Nepali–English code-switched) Text-to-Speech** (~35M parameters, **24 kHz**) built to run **4×–10× faster than real-time on everyday Windows/macOS/Linux CPUs** with zero GPU and zero PyTorch required for end users.

## Architecture

1. **Pure-Python Apache-2.0 Frontend (`nepali_tts/frontend/`) — Zero GPL (`espeak-ng`-free):**
   - **Nepali Text Normalizer:** Traditional Nepali 0–99 numbers up to *kharba*, Bikram Sambat dates (`२०८२/०१/१५`), natural Nepali time (`साढे`, `सवा`, `पौने`, `डेढ`, `अढाई`), currency (`रु.`, `Rs.`, `NPR`), percentages, phone numbers, and Nepali abbreviations (`डा.`, `वि.सं.`, `ने.रा.बैंक`).
   - **Schwa-Aware Nepali G2P:** Nepali-specific phonology (distinct from Hindi), word-final & medial schwa deletion with cluster/imperative retentions, sibilant merger (`श/ष/स → s`), special conjuncts (`क्ष, ज्ञ, त्र, श्र`), and a curated JSON exception lexicon.
   - **Nepanglish Code-Switching Router:** Routes Latin-script English words & acronyms (`Zoom`, `meeting`, `eSewa`, `ATM`, `OTP`) through a curated Nepanglish lexicon + optional `cmudict` (BSD) + fallback into one unified ~78-symbol IPA vocabulary.
2. **Acoustic Model (Colab Pro Training):** **Matcha-TTS** (Optimal-Transport Conditional Flow Matching, ~20M params, **MIT**) at 24 kHz, 100-bin Mel, multi-speaker.
3. **Vocoder:** **`charactr/vocos-mel-24khz`** (~13.5M params, **MIT**) exported up to `(mag, cos_phase, sin_phase)` ONNX + pure-NumPy overlap-add Hann iSTFT (<3 ms on CPU, avoiding PyTorch complex-tensor ONNX export bugs).
4. **Zero-PyTorch CPU Runtime (`nepali_tts/runtime/`):** Needs only `onnxruntime`, `numpy`, and `soundfile`.

## License Firewall (100% Commercial-Friendly)

| Allowed Sources | Excluded Sources |
| :--- | :--- |
| `nepalgetonline/ngo-nepali-tts-v1` (Apache-2.0, CC-BY-4.0/CC0 data) | OpenSLR SLR143 (**CC-BY-NC-SA** — non-commercial) |
| IndicTTS Nepali (CC-BY-4.0) | OpenSLR SLR43 / SLR54 (**CC-BY-SA** — ShareAlike) |
| Mozilla Common Voice `ne-NP` (CC0) & FLEURS (CC-BY-4.0) | `espeak-ng` (**GPLv3**) |

## Quickstart (Local — Works Immediately)

### 1. Inspect Normalization & Schwa-Aware Nepanglish IPA (Zero Dependencies)
```bash
python -m nepali_tts.runtime.cli --inspect --text "आज ४:३० बजे Zoom meeting छ, रु. २,५०० eSewa बाट payment गर्नुहोस्!"
```

### 2. Run Unit Tests & Frontend Benchmark
```bash
python -m unittest discover -s tests -v
python eval/evaluate_frontend.py
```

### 3. Train on Google Colab Pro (L4 / A100)
Open the notebooks directly in Google Colab (they automatically clone `https://github.com/swankey/nepali-cpu-tts.git`):
1. `notebooks/01_data_prep_and_distill.ipynb` — Curates phoneme-balanced prompts (200 in `SMOKE_TEST`, 12,000 + `IndicCorpV2` CC0 + `FLEURS` CC-BY-4.0 in full mode), distills 24 kHz audio from `ngo-nepali-tts-v1` (Apache-2.0), optionally mixes `ai4bharat/Rasa` (CC-BY-4.0), runs Round-Trip ASR CER filtering, and computes `Vocos-24kHz` mel stats.
2. `notebooks/02_train_matcha_tts_24khz.ipynb` — Multi-speaker 24 kHz Matcha-TTS training (`bf16-mixed`, Google Drive auto-checkpointing & auto-resume).
3. `notebooks/03_export_onnx_and_benchmark.ipynb` — Exports `matcha_nepali_24khz.onnx`, `vocos_24khz_backbone.onnx`, optional INT8 quantization, `config.json`, and runs CPU RTF benchmarks via `NepaliCPUTTS`.

### 4. Synthesize Locally on Any CPU (No GPU, No PyTorch)
```bash
pip install -e ".[runtime]"
nepali-tts --model-dir ./export_onnx --speaker nepal_female --text "नमस्ते, आजको मौसम निकै रमाइलो छ।" --out hello.wav
```
