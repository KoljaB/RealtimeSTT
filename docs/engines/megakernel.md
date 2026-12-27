# Whisper and Voxtral megakernels

These experimental engines transcribe **one complete utterance** at a time.
They reuse one local CUDA model across calls and decode greedily. Neither
provides incremental streaming, word timestamps or language detection.

| Engine | Required `model` | Precision | Language |
| --- | --- | --- | --- |
| `whisper_megakernel` | `large-v3` (not Turbo) | FP16 | English only. Omit `language` or pass `"en"`. |
| `voxtral_megakernel` | `Voxtral-Mini-4B-Realtime-2602` | BF16 | Transcribes in the source language. Leave `language` unset. |

## Prepare one engine

Use a separate Linux environment for each engine. Follow the build and weight
preparation instructions in [whisper-megakernel](https://github.com/infinityscroll/whisper-megakernel)
or [voxtral-megakernel](https://github.com/infinityscroll/voxtral-megakernel).
These are source builds, not PyPI packages. They require Python 3.12, PyTorch
2.15.0+cu132, CUDA 13.2.2 and one visible SM 120 GPU. The projects measured
an RTX PRO 6000 Blackwell; the desktop RTX 5090 target is unvalidated.
RealtimeSTT does not build the extension, download weights or fall back to CPU.

In Bash, `source scripts/env.sh` in the prepared engine checkout, then `cd`
back to the RealtimeSTT checkout. Keep that shell's `python` and `PYTHONPATH`:
the selected `wmk.transcriber` or `vox.transcriber` module and its compiled
extension must be importable together. Use a dedicated process because the
backend configures process-wide PyTorch settings.

## Transcribe a short recording

This example uses the packaged warmup WAV and the engine factory directly.
It does not require a microphone or installation of the recorder dependencies.

```python
import wave

import numpy as np
from RealtimeSTT.transcription_engines import TranscriptionEngineConfig, create_transcription_engine

name, model = "whisper_megakernel", "large-v3"
# In the Voxtral environment instead:
# name, model = "voxtral_megakernel", "Voxtral-Mini-4B-Realtime-2602"
config = TranscriptionEngineConfig(
    model=model, device="cuda", beam_size=1, batch_size=0, vad_filter=False,
)
engine = create_transcription_engine(name, config)
with wave.open("RealtimeSTT/assets/warmup_audio.wav", "rb") as wav:
    pcm = np.frombuffer(wav.readframes(wav.getnframes()), dtype="<i2")
    samples = pcm.astype(np.float32) / 32768.0
    print(engine.transcribe(samples, sample_rate=wav.getframerate()).text)
```

Pass a nonempty, finite mono `float32` NumPy array at 16 kHz. The entire
buffer, including silence, must fit in 480,000 samples (30 seconds). Longer
inputs fail rather than being truncated. `compute_type="default"` selects
the fixed precision above. Omit prompts, custom token suppression,
`download_root` and engine-specific options. `normalize_audio=True` enables
the usual RealtimeSTT peak normalization.

## Use with the recorder

For microphone input, construct the engine first as above so setup errors
surface before starting recorder workers. The recorder and backend must be
importable **in the same application interpreter**. Do not modify a benchmark
environment to install the recorder: RealtimeSTT pins `soundfile==0.13.1`
while Voxtral's research lock pins `0.14.0`. Use a separate application build
with compatible recorder and model dependencies. The factory-only example
above does not require reconciling these pins.

```python
from RealtimeSTT import AudioToTextRecorder

with AudioToTextRecorder(transcription_executor=engine, sample_rate=16000) as recorder:
    print(recorder.text())
```

The recorder passes an array without a rate, so keep its 16 kHz default.
To have the recorder construct the engine instead, pass `transcription_engine=name`,
`model=model`, `device="cuda"`, `beam_size=1`, `batch_size=0` and
`faster_whisper_vad_filter=False`. This disables **backend** filtering, not
recorder speech detection. The default `tiny` model and batched beam search
are not supported.

## Check the adapter

Run `python -m unittest -v tests.unit.test_megakernel_engine` for the mocked
CPU tests. To also transcribe the bundled LJ Speech fixture on a prepared GPU,
set `REALTIMESTT_RUN_MEGAKERNEL` to exactly one engine name from the table.
