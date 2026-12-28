"""Zero-PyTorch CPU ONNX Runtime package for nepali-cpu-tts."""

from nepali_tts.runtime.engine import NepaliCPUTTS, SynthesisStats, split_nepali_sentences

__all__ = ["NepaliCPUTTS", "SynthesisStats", "split_nepali_sentences"]
