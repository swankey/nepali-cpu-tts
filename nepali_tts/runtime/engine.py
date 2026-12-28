"""Zero-PyTorch CPU-Only ONNX Runtime Engine for Nepali + Nepanglish TTS."""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

from nepali_tts.frontend import NepaliTTSFrontend

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[।?!])\s+|\n+")


@dataclass
class SynthesisStats:
    audio_seconds: float
    inference_seconds: float
    rtf: float
    sample_rate: int
    num_chunks: int


def split_nepali_sentences(text: str, max_chars: int = 240) -> List[str]:
    """Split long Nepali/Nepanglish text into natural synthesis chunks."""
    raw_chunks = [c.strip() for c in _SENTENCE_SPLIT_RE.split(text.strip()) if c.strip()]
    chunks: List[str] = []
    for chunk in raw_chunks:
        if len(chunk) <= max_chars:
            chunks.append(chunk)
        else:
            # Secondary split on commas/semicolons if a single sentence is very long
            sub_parts = re.split(r"(?<=[,;])\s+", chunk)
            buf = ""
            for part in sub_parts:
                if buf and len(buf) + 1 + len(part) > max_chars:
                    chunks.append(buf.strip())
                    buf = part
                else:
                    buf = f"{buf} {part}".strip() if buf else part
            if buf:
                chunks.append(buf.strip())
    return chunks


def istft_from_mag_cos_sin(
    mag: Any,
    cos_phase: Any,
    sin_phase: Any,
    n_fft: int = 1024,
    hop_length: int = 256,
) -> Any:
    """Pure-NumPy center-padded Hann-window overlap-add iSTFT matching Vocos-24kHz.

    Args:
        mag, cos_phase, sin_phase: Arrays of shape [n_bins, n_frames] (n_bins = n_fft//2 + 1).

    Returns:
        1D float32 waveform array.
    """
    import numpy as np

    spec = mag * (cos_phase + 1j * sin_phase)  # [513, T]
    frames = np.fft.irfft(spec, n=n_fft, axis=0)  # [1024, T]

    # Periodic Hann window matching torch.hann_window(n_fft, periodic=True)
    window = np.hanning(n_fft + 1)[:-1].astype(np.float32)
    frames = frames.astype(np.float32) * window[:, None]

    n_frames = frames.shape[1]
    expected_len = n_fft + hop_length * (n_frames - 1)
    y = np.zeros(expected_len, dtype=np.float32)
    win_sq = np.zeros(expected_len, dtype=np.float32)
    w2 = window * window

    for t in range(n_frames):
        pos = t * hop_length
        y[pos : pos + n_fft] += frames[:, t]
        win_sq[pos : pos + n_fft] += w2

    # Remove center reflect padding (n_fft // 2 on each side)
    pad = n_fft // 2
    y = y[pad:-pad]
    win_sq = np.maximum(win_sq[pad:-pad], 1e-8)
    wav = y / win_sq
    return np.clip(wav, -1.0, 1.0).astype(np.float32)


class NepaliCPUTTS:
    """Zero-PyTorch CPU inference engine for exported Matcha-TTS + Vocos-24kHz ONNX models."""

    def __init__(
        self,
        model_dir: Union[str, Path],
        num_threads: int = 4,
        use_int8: bool = False,
        use_cmudict: bool = True,
    ) -> None:
        import onnxruntime as ort

        self.model_dir = Path(model_dir)
        cfg_path = self.model_dir / "config.json"
        if not cfg_path.exists():
            raise FileNotFoundError(
                f"Missing runtime config at {cfg_path}. Run Notebook 03 to export ONNX models."
            )

        self.config: Dict[str, Any] = json.loads(cfg_path.read_text(encoding="utf-8"))
        self.sample_rate: int = int(self.config.get("sample_rate", 24000))
        self.n_fft: int = int(self.config.get("n_fft", 1024))
        self.hop_length: int = int(self.config.get("hop_length", 256))
        self.speakers: Dict[str, int] = dict(self.config.get("speakers", {"nepal_female": 0}))

        acoustic_name = self.config.get("acoustic_onnx", "matcha_nepali_24khz.onnx")
        if use_int8:
            int8_candidate = self.model_dir / acoustic_name.replace(".onnx", "_int8.onnx")
            if int8_candidate.exists():
                acoustic_name = int8_candidate.name

        acoustic_path = self.model_dir / acoustic_name
        vocoder_path = self.model_dir / self.config.get("vocoder_onnx", "vocos_24khz_backbone.onnx")

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = num_threads
        opts.inter_op_num_threads = 1
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

        self.acoustic_sess = ort.InferenceSession(
            str(acoustic_path), sess_options=opts, providers=["CPUExecutionProvider"]
        )
        self.vocoder_sess = ort.InferenceSession(
            str(vocoder_path), sess_options=opts, providers=["CPUExecutionProvider"]
        )
        self.frontend = NepaliTTSFrontend(use_cmudict=use_cmudict)

    def _resolve_speaker_id(self, speaker: Union[str, int]) -> int:
        if isinstance(speaker, int):
            return speaker
        if speaker in self.speakers:
            return int(self.speakers[speaker])
        raise ValueError(
            f"Unknown speaker {speaker!r}. Available: {sorted(self.speakers.keys())}"
        )

    def synthesize(
        self,
        text: str,
        speaker: Union[str, int] = 0,
        length_scale: float = 1.0,
        temperature: float = 0.667,
        sentence_pause_ms: int = 180,
    ) -> Tuple[Any, int, SynthesisStats]:
        """Synthesize Nepali or Nepanglish text into a 24 kHz float32 waveform on CPU."""
        import numpy as np

        spk_id = self._resolve_speaker_id(speaker)
        chunks = split_nepali_sentences(text)
        if not chunks:
            empty = np.zeros(1, dtype=np.float32)
            return empty, self.sample_rate, SynthesisStats(0.0, 0.0, 0.0, self.sample_rate, 0)

        pause = np.zeros(int(self.sample_rate * sentence_pause_ms / 1000.0), dtype=np.float32)
        wav_parts: List[Any] = []
        t0 = time.perf_counter()

        scales = np.array([temperature, length_scale], dtype=np.float32)
        spks = np.array([spk_id], dtype=np.int64)

        for idx, chunk in enumerate(chunks):
            ids, _ = self.frontend.text_to_ids(chunk, normalize=True, add_bos_eos=True, intersperse_blank=True)
            x = np.array([ids], dtype=np.int64)
            x_len = np.array([len(ids)], dtype=np.int64)

            mel, _ = self.acoustic_sess.run(
                None,
                {"x": x, "x_lengths": x_len, "scales": scales, "spks": spks},
            )
            mag, cos_p, sin_p = self.vocoder_sess.run(None, {"mel": mel})
            wav = istft_from_mag_cos_sin(
                mag[0], cos_p[0], sin_p[0], n_fft=self.n_fft, hop_length=self.hop_length
            )
            wav_parts.append(wav)
            if idx < len(chunks) - 1 and len(pause) > 0:
                wav_parts.append(pause)

        full_wav = np.concatenate(wav_parts) if len(wav_parts) > 1 else wav_parts[0]
        elapsed = time.perf_counter() - t0
        audio_sec = len(full_wav) / float(self.sample_rate)
        rtf = elapsed / max(audio_sec, 1e-6)
        stats = SynthesisStats(
            audio_seconds=round(audio_sec, 3),
            inference_seconds=round(elapsed, 3),
            rtf=round(rtf, 4),
            sample_rate=self.sample_rate,
            num_chunks=len(chunks),
        )
        return full_wav, self.sample_rate, stats

    def synthesize_to_file(
        self,
        text: str,
        output_wav: Union[str, Path],
        speaker: Union[str, int] = 0,
        length_scale: float = 1.0,
        temperature: float = 0.667,
    ) -> SynthesisStats:
        """Synthesize text directly to a 24 kHz 16-bit PCM WAV file."""
        import soundfile as sf

        wav, sr, stats = self.synthesize(
            text=text,
            speaker=speaker,
            length_scale=length_scale,
            temperature=temperature,
        )
        sf.write(str(output_wav), wav, sr, subtype="PCM_16")
        return stats
