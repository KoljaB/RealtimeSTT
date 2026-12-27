import os
import unittest
from dataclasses import replace
from unittest.mock import patch

try:
    import numpy as np
except ModuleNotFoundError:
    np = None

from RealtimeSTT.transcription_engines import (
    TranscriptionEngineConfig,
    TranscriptionEngineError,
    TranscriptionInfo,
    TranscriptionResult,
    create_transcription_engine,
    get_supported_transcription_engines,
)


LOAD_MODULE = "RealtimeSTT.transcription_engines.megakernel_engine.import_module"
WHISPER = TranscriptionEngineConfig(
    model="large-v3", device="cuda", beam_size=1, vad_filter=False, suppress_tokens=[-1]
)
VOXTRAL = replace(WHISPER, model="Voxtral-Mini-4B-Realtime-2602")


class MegakernelFactoryTests(unittest.TestCase):
    def test_both_presets_are_registered(self):
        names = get_supported_transcription_engines()
        self.assertIn("whisper_megakernel", names)
        self.assertIn("voxtral_megakernel", names)

    def test_missing_source_or_native_extension_reports_setup_instructions(self):
        for name, config, module in (
            ("whisper_megakernel", WHISPER, "wmk.transcriber"),
            ("voxtral_megakernel", VOXTRAL, "vox.transcriber"),
        ):
            with self.subTest(name=name), patch(
                LOAD_MODULE, side_effect=ModuleNotFoundError(module)
            ) as load:
                with self.assertRaisesRegex(TranscriptionEngineError, "env.sh") as error:
                    create_transcription_engine(name, config)
                load.assert_called_once_with(module)
                self.assertIsInstance(error.exception.__cause__, ModuleNotFoundError)

    def test_failed_initialization_keeps_the_device_error(self):
        with patch(LOAD_MODULE) as load:
            load.return_value.Transcriber.side_effect = RuntimeError("unsupported GPU")
            with self.assertRaisesRegex(TranscriptionEngineError, "unsupported GPU"):
                create_transcription_engine("voxtral_megakernel", VOXTRAL)
            load.return_value.Transcriber.assert_called_once_with()

    def test_rejects_incompatible_presets_before_loading_a_model(self):
        with patch(LOAD_MODULE) as load:
            for field, value in (
                ("model", "tiny"),
                ("model", "large-v3-turbo"),
                ("device", "cpu"),
                ("gpu_device_index", 1),
                ("gpu_device_index", [0, 1]),
                ("compute_type", "bf16"),
                ("beam_size", 5),
                ("batch_size", 16),
                ("vad_filter", True),
                ("initial_prompt", "names"),
                ("suppress_tokens", [123]),
                ("engine_options", {"temperature": 1}),
                ("download_root", "/models"),
            ):
                with self.subTest(field=field, value=value):
                    config = replace(WHISPER, **{field: value})
                    with self.assertRaisesRegex(TranscriptionEngineError, field):
                        create_transcription_engine("whisper_megakernel", config)
            with self.assertRaisesRegex(TranscriptionEngineError, "compute_type"):
                config = replace(VOXTRAL, compute_type="fp16")
                create_transcription_engine("voxtral_megakernel", config)
            load.assert_not_called()


@unittest.skipIf(np is None, "NumPy is required for audio tests")
class MegakernelEngineTests(unittest.TestCase):
    def setUp(self):
        self.load = self.enterContext(patch(LOAD_MODULE))
        self.transcriber = self.load.return_value.Transcriber
        self.decode = self.transcriber.return_value.transcribe
        self.decode.return_value = "  hello  "
        self.audio = np.array([0.0, -0.5, 0.25], dtype=np.float32)

    def test_whisper_reuses_one_transcriber_for_warmup_and_final_audio(self):
        engine = create_transcription_engine(
            "whisper-megakernel", replace(WHISPER, compute_type="float16", batch_size=1)
        )
        self.assertFalse(engine.supports_streaming)
        engine.warmup(self.audio)
        result = engine.transcribe(self.audio, language="en", word_timestamps=False)
        self.assertIsInstance(result, TranscriptionResult)
        self.assertEqual(result.text, "hello")
        self.assertEqual(result.info, TranscriptionInfo(language="en"))
        self.load.assert_called_once_with("wmk.transcriber")
        self.transcriber.assert_called_once_with()
        self.assertEqual(self.decode.call_count, 2)
        self.decode.assert_called_with(self.audio, sample_rate=16000)

    def test_voxtral_warmup_and_recorder_default_do_not_force_or_report_a_language(self):
        engine = create_transcription_engine(
            "voxtral-megakernel", replace(VOXTRAL, compute_type="bfloat16", gpu_device_index=[0])
        )
        engine.warmup(self.audio)
        result = engine.transcribe(self.audio, language="")
        self.load.assert_called_once_with("vox.transcriber")
        self.assertEqual(result, TranscriptionResult(text="hello", info=TranscriptionInfo()))
        self.assertEqual(self.decode.call_count, 2)
        self.decode.assert_called_with(self.audio, sample_rate=16000)
        with self.assertRaisesRegex(TranscriptionEngineError, "language"):
            engine.transcribe(self.audio, language="en", use_prompt=False)

    def test_normalization_preserves_input_and_float32(self):
        config = replace(WHISPER, normalize_audio=True)
        engine = create_transcription_engine("whisper_megakernel", config)
        engine.transcribe(self.audio)
        samples = self.decode.call_args.args[0]
        self.assertEqual(samples.dtype, np.float32)
        np.testing.assert_allclose(samples, [0, -0.95, 0.475])
        np.testing.assert_array_equal(self.audio, [0, -0.5, 0.25])

    def test_rejects_unavailable_features(self):
        engine = create_transcription_engine("whisper_megakernel", WHISPER)
        for option in ({"word_timestamps": True}, {"task": "translate"}, {"language": "fr"}):
            with self.subTest(option=option), self.assertRaises(TranscriptionEngineError):
                engine.transcribe(self.audio, **option)
        self.decode.assert_not_called()

    def test_only_mono_float32_windows_at_16_khz(self):
        engine = create_transcription_engine("voxtral_megakernel", VOXTRAL)
        for audio in (
            None, [0.0], self.audio.astype(np.int16), self.audio.astype(np.float64),
            self.audio[:, None], self.audio[:0], np.zeros(480001, np.float32),
        ):
            with self.subTest(kind=type(audio)), self.assertRaises(TranscriptionEngineError):
                engine.transcribe(audio)
        with self.assertRaises(TranscriptionEngineError):
            engine.transcribe(self.audio, sample_rate=8000)
        self.decode.assert_not_called()
        engine.transcribe(np.zeros(480000, np.float32))
        self.assertEqual(self.decode.call_args.args[0].size, 480000)

    def test_unexpected_backend_output_is_not_stringified(self):
        engine = create_transcription_engine("voxtral_megakernel", VOXTRAL)
        self.decode.return_value = None
        with self.assertRaisesRegex(TranscriptionEngineError, "did not return text"):
            engine.transcribe(self.audio)

    def test_backend_errors_preserve_the_cause_and_do_not_retry(self):
        engine = create_transcription_engine("whisper_megakernel", WHISPER)
        self.decode.side_effect = ValueError("nonfinite audio")
        with self.assertRaisesRegex(TranscriptionEngineError, "nonfinite audio") as error:
            engine.transcribe(np.array([np.nan], np.float32))
        self.assertIs(error.exception.__cause__, self.decode.side_effect)
        self.decode.assert_called_once()


class MegakernelGoldenTests(unittest.TestCase):
    def test_transcribe_ljspeech_with_selected_source_build(self):
        name = os.environ.get("REALTIMESTT_RUN_MEGAKERNEL")
        presets = {"whisper_megakernel": WHISPER, "voxtral_megakernel": VOXTRAL}
        if name not in presets:
            self.skipTest("Set REALTIMESTT_RUN_MEGAKERNEL to a prepared engine name")

        from tests.unit import test_additional_transcription_engines as fixtures

        audio, expected = fixtures.read_fixture_audio()
        engine = create_transcription_engine(name, presets[name])
        result = engine.transcribe(audio)
        self.assertIn(" ".join(expected.split()[-2:]), fixtures.normalize_transcript(result.text))


if __name__ == "__main__":
    unittest.main()
