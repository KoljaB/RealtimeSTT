import threading
import unittest
from unittest import mock

import numpy as np

from RealtimeSTT.core.lifecycle import abort_recording
from RealtimeSTT.core.transcription_api import (
    perform_final_transcription,
    text,
    transcribe,
)
from RealtimeSTT.transcription_engines import (
    TranscriptionInfo,
    TranscriptionResult,
)
from tests.unit.test_transcription_api import RecorderStub


class AbortRecorderStub(RecorderStub):
    """Recorder whose audio is ready, so text() goes straight to transcribing."""

    def __init__(self):
        super().__init__()
        self.state = "inactive"
        self.is_shut_down = False
        self._text_call_finished = None
        self.on_transcription_start = None
        self.spinner_transcribing_text = "transcribing"
        self.stop_calls = 0

    def wait_audio(self):
        pass

    def transcribe(self, word_timestamps=None):
        return transcribe(self, word_timestamps)

    def perform_final_transcription(self, audio_bytes=None, word_timestamps=None):
        return perform_final_transcription(
            self,
            audio_bytes,
            word_timestamps=word_timestamps,
        )

    def stop(self):
        self.stop_calls += 1
        self.is_recording = False


class AbortTests(unittest.TestCase):
    def assert_abort_returns(self, recorder):
        thread = threading.Thread(target=abort_recording, args=(recorder,), daemon=True)
        thread.start()
        thread.join(timeout=2.0)
        self.assertFalse(thread.is_alive(), "abort() did not return")

    def abort_just_before_response(self, response):
        """Runs text() and delivers its response only after abort() interrupted."""

        recorder = AbortRecorderStub()
        waiting = threading.Event()
        outcome = []

        def submit(recorder, *_args, **_kwargs):
            recorder.transcribe_count += 1

        def receive(recorder, timeout=0.1):
            waiting.set()
            recorder.interrupt_stop_event.wait(5.0)
            return response

        def call_text():
            try:
                outcome.append(text(recorder))
            except Exception as exc:
                outcome.append(exc)

        with mock.patch.multiple(
            "RealtimeSTT.core.transcription_api",
            submit_transcription_request=submit,
            receive_transcription_result=receive,
            logger=mock.Mock(),
        ):
            text_thread = threading.Thread(target=call_text, daemon=True)
            text_thread.start()
            self.assertTrue(waiting.wait(2.0))
            self.assertEqual(recorder.state, "transcribing")
            self.assert_abort_returns(recorder)
            text_thread.join(timeout=2.0)

        return recorder, outcome

    def test_abort_returns_when_result_arrives_after_interrupt(self):
        result = TranscriptionResult(
            text="too late",
            info=TranscriptionInfo(language="en", language_probability=1.0),
        )

        _recorder, outcome = self.abort_just_before_response(("success", result))

        self.assertEqual(outcome, [""])

    def test_abort_returns_when_transcription_fails_after_interrupt(self):
        _recorder, outcome = self.abort_just_before_response(("error", "boom"))

        self.assertEqual([str(item) for item in outcome], ["boom"])

    def test_abort_stops_recording_without_text_call(self):
        recorder = AbortRecorderStub()
        recorder.state = "recording"
        recorder.is_recording = True

        self.assert_abort_returns(recorder)

        self.assertEqual(recorder.stop_calls, 1)

    def test_repeated_abort_returns(self):
        recorder, _outcome = self.abort_just_before_response(("error", "boom"))

        self.assert_abort_returns(recorder)


if __name__ == "__main__":
    unittest.main()
