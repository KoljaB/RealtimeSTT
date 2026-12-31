import collections
import queue
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np


try:
    from RealtimeSTT.core import wakeword
except ModuleNotFoundError as exc:
    wakeword = None
    IMPORT_ERROR = exc
else:
    IMPORT_ERROR = None

try:
    from RealtimeSTT.core import recording
except ModuleNotFoundError as exc:
    recording = None
    RECORDING_IMPORT_ERROR = exc
else:
    RECORDING_IMPORT_ERROR = None


class WakeWordTests(unittest.TestCase):
    def setUp(self):
        if wakeword is None:
            self.skipTest(f"wakeword import failed: {IMPORT_ERROR}")

    def test_bare_wake_words_default_to_porcupine(self):
        self.assertEqual(
            wakeword._normalize_wakeword_backend("", "jarvis"),
            "pvporcupine",
        )

    def test_no_wake_words_keep_backend_empty(self):
        self.assertEqual(
            wakeword._normalize_wakeword_backend("", ""),
            "",
        )

    def test_openwakeword_backend_normalizes_hyphen(self):
        self.assertEqual(
            wakeword._normalize_wakeword_backend("open-wakeword", ""),
            "open_wakeword",
        )

    def test_openwakeword_aliases_are_supported(self):
        for backend in ("oww", "openwakeword", "openwakewords", "open_wakewords"):
            with self.subTest(backend=backend):
                self.assertIn(
                    backend,
                    wakeword.OPENWAKEWORD_BACKENDS,
                )


    def test_porcupine_missing_dependency_mentions_extra(self):
        with patch(
            "RealtimeSTT.core.wakeword.import_module",
            side_effect=ModuleNotFoundError("No module named 'pvporcupine'"),
        ):
            with self.assertRaisesRegex(ModuleNotFoundError, r"RealtimeSTT\[porcupine\]"):
                wakeword._load_porcupine_module()

    def test_openwakeword_missing_dependency_mentions_extra(self):
        with patch(
            "RealtimeSTT.core.wakeword.import_module",
            side_effect=ModuleNotFoundError("No module named 'openwakeword'"),
        ):
            with self.assertRaisesRegex(ModuleNotFoundError, r"RealtimeSTT\[openwakeword\]"):
                wakeword._load_openwakeword_modules()


class WakeWordAudioRemovalTests(unittest.TestCase):
    SAMPLE_RATE = 16000
    FRAME_SAMPLES = 512
    PRE_RECORDING_FRAMES = 31

    def setUp(self):
        if recording is None:
            self.skipTest(f"recording import failed: {RECORDING_IMPORT_ERROR}")

    def _record_after_wake_word(self, wake_word_buffer_duration):
        """
        Runs the recording worker through a wake word detection and a recording.

        Returns all audio fed to the worker and the audio left in the recording.
        """
        fed = np.arange(
            (self.PRE_RECORDING_FRAMES + 2) * self.FRAME_SAMPLES, dtype=np.int16
        )
        chunks = [
            fed[start:start + self.FRAME_SAMPLES].tobytes()
            for start in range(0, len(fed), self.FRAME_SAMPLES)
        ]
        recorder = SimpleNamespace(
            is_running=True,
            is_recording=False,
            state="inactive",
            sample_rate=self.SAMPLE_RATE,
            use_extended_logging=False,
            on_recorded_chunk=None,
            handle_buffer_overflow=False,
            last_words_buffer=collections.deque(),
            audio_buffer=collections.deque(chunks[:self.PRE_RECORDING_FRAMES]),
            frames=[],
            listen_start=1,
            recording_stop_time=1,
            use_wake_words=True,
            wake_word_activation_delay=0,
            wake_word_buffer_duration=wake_word_buffer_duration,
            wake_word_timeout=5,
            wake_word_detect_time=0,
            wakeword_detected=False,
            on_wakeword_timeout=None,
            on_wakeword_detected=None,
            start_recording_on_voice_activity=False,
            stop_recording_on_voice_deactivity=False,
            on_vad_start=None,
            speech_end_silence_start=0,
            silero_check_time=0,
        )

        def start():
            recorder.is_recording = True

        recorder.start = start
        remaining = chunks[self.PRE_RECORDING_FRAMES:]

        def get(timeout=None):
            if not remaining:
                recorder.is_running = False
                raise queue.Empty
            return remaining.pop(0)

        recorder.audio_queue = SimpleNamespace(get=get)

        with patch.object(recording, "process_wakeword", return_value=0), \
                patch.object(recording, "is_voice_active", return_value=True):
            recording.run_recording_worker(recorder)

        return fed, np.frombuffer(b"".join(recorder.frames), dtype=np.int16)

    def test_removes_exactly_the_configured_duration(self):
        for name, duration, expected_samples in (
            ("nothing", 0, 0),
            ("less than one frame", 0.01, 160),
            ("whole frames", 0.32, 5120),
            ("default", 0.1, 1600),
            ("whole frames and a part", 0.25, 4000),
            ("documented openWakeWord value", 1.0, 16000),
        ):
            with self.subTest(name):
                fed, recorded = self._record_after_wake_word(duration)

                self.assertEqual(len(fed) - len(recorded), expected_samples)
                np.testing.assert_array_equal(recorded, fed[expected_samples:])

    def test_duration_longer_than_buffer_keeps_later_audio(self):
        # The pre-recording buffer and the frame with the wake word are gone,
        # the frame that arrives after them stays.
        fed, recorded = self._record_after_wake_word(5.0)

        np.testing.assert_array_equal(recorded, fed[-self.FRAME_SAMPLES:])


if __name__ == "__main__":
    unittest.main()
