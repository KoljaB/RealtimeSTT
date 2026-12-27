"""Optional source-built CUDA engines for one short utterance at a time."""

from importlib import import_module

from .base import (
    BaseTranscriptionEngine,
    TranscriptionEngineError,
    TranscriptionInfo,
    TranscriptionResult,
)


class _MegakernelEngine(BaseTranscriptionEngine):
    """Keep one transcriber resident, using only its fixed decoding preset."""

    def __init__(self, config):
        super().__init__(config)
        self._validate_config(config)
        try:
            self.backend = import_module(self.module_name).Transcriber()
        except Exception as exc:
            raise TranscriptionEngineError(
                f"Could not initialize {self.engine_name} ({self.module_name}): {exc}. "
                "Build the selected checkout, prepare its weights and source "
                "scripts/env.sh. See docs/engines/megakernel.md."
            ) from exc

    def _validate_config(self, config):
        if config.model != self.model_name:
            raise TranscriptionEngineError(f"{self.engine_name} requires model={self.model_name!r}")
        if config.device != "cuda" or config.gpu_device_index not in (0, [0]):
            raise TranscriptionEngineError(
                f"{self.engine_name} requires device='cuda' and gpu_device_index=0"
            )
        if config.compute_type not in ("default", *self.compute_types):
            raise TranscriptionEngineError(
                f"{self.engine_name} requires compute_type={self.compute_types[0]!r} or 'default'"
            )
        if config.beam_size != 1 or config.batch_size not in (0, 1) or config.vad_filter:
            raise TranscriptionEngineError(
                f"{self.engine_name} requires beam_size=1, batch_size=0 or 1 and "
                "vad_filter=False (faster_whisper_vad_filter=False on the recorder)"
            )
        # [-1] is the recorder's default, not a request for a custom token list.
        if config.initial_prompt or config.suppress_tokens not in (None, [-1]):
            raise TranscriptionEngineError(
                f"{self.engine_name} does not support initial_prompt or custom suppress_tokens"
            )
        if config.download_root or config.engine_options:
            raise TranscriptionEngineError(
                f"{self.engine_name} uses a prepared model; omit download_root and engine_options"
            )

    def transcribe(
        self, audio, language=None, use_prompt=True, *, sample_rate=16000, **kwargs
    ) -> TranscriptionResult:
        import numpy as np

        if language not in (None, "", self.language):
            expected = f"language={self.language!r}" if self.language else "no language hint"
            raise TranscriptionEngineError(f"{self.engine_name} requires {expected}")
        if kwargs.pop("word_timestamps", False):
            raise TranscriptionEngineError(f"{self.engine_name} does not provide word timestamps")
        if kwargs:
            raise TranscriptionEngineError(
                f"Unsupported {self.engine_name} options: {sorted(kwargs)}"
            )
        if (
            sample_rate != 16000
            or not isinstance(audio, np.ndarray)
            or audio.ndim != 1
            or audio.dtype != np.float32
            or not 0 < audio.size <= 480000
        ):
            raise TranscriptionEngineError(
                f"{self.engine_name} requires nonempty mono float32 PCM at 16000 Hz, "
                "at most 30 seconds"
            )

        # The transcriber checks for nonfinite samples and serializes calls.
        try:
            text = self.backend.transcribe(self._normalize_audio(audio), sample_rate=sample_rate)
        except Exception as exc:
            raise TranscriptionEngineError(
                f"{self.engine_name} transcription failed: {exc}"
            ) from exc
        if not isinstance(text, str):
            raise TranscriptionEngineError(f"{self.engine_name} did not return text")
        # Neither preset performs language detection or reports a confidence.
        return TranscriptionResult(
            text=text.strip(), info=TranscriptionInfo(language=self.language)
        )


class WhisperMegakernelEngine(_MegakernelEngine):
    """Transcribe English with the fixed Whisper large-v3 decoder."""

    engine_name = "whisper_megakernel"
    module_name = "wmk.transcriber"
    model_name = "large-v3"
    compute_types = ("float16", "fp16")
    language = "en"


class VoxtralMegakernelEngine(_MegakernelEngine):
    """Transcribe in the source language without an explicit language hint."""

    engine_name = "voxtral_megakernel"
    module_name = "vox.transcriber"
    model_name = "Voxtral-Mini-4B-Realtime-2602"
    compute_types = ("bfloat16", "bf16")
    language = None

    def warmup(self, audio):
        # The base warmup explicitly requests English, which Voxtral cannot force.
        self.transcribe(audio, use_prompt=False)
