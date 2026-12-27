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
        self._text_condition = threading.Condition()
        self._text_calls = {}
        self._aborting = False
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

    def test_abort_from_transcription_callback_skips_backend_and_self_wait(self):
        recorder = AbortRecorderStub()
        recorder.on_transcription_start = lambda audio: abort_recording(recorder)
        recorder.perform_final_transcription = mock.Mock()
        with mock.patch.object(recorder._text_condition, "wait_for") as wait:
            self.assertEqual(text(recorder), "")
        wait.assert_not_called()
        recorder.perform_final_transcription.assert_not_called()
        self.assertFalse(recorder._text_calls)

    def test_stalled_backend_preserves_interrupt_until_exit(self):
        recorder = AbortRecorderStub()
        entered = threading.Event()
        release = threading.Event()

        def stalled(*args, **kwargs):
            entered.set()
            release.wait(5)

        recorder.perform_final_transcription = stalled
        worker = threading.Thread(target=text, args=(recorder,), daemon=True)
        worker.start()
        try:
            self.assertTrue(entered.wait(2))
            with self.assertLogs("realtimestt", level="WARNING") as logs:
                self.assert_abort_returns(recorder)
            self.assertIn("Timed out", logs.output[0])
            self.assertEqual(text(recorder), "")
            self.assertTrue(recorder.interrupt_stop_event.is_set())
        finally:
            release.set()
            worker.join(2)
        self.assertFalse(worker.is_alive())
        recorder.perform_final_transcription = lambda audio, **kwargs: "ready"
        self.assertEqual(text(recorder), "ready")

    def test_concurrent_abort_does_not_stop_twice_or_lose_interrupt(self):
        recorder = AbortRecorderStub()
        recorder.state = "recording"
        recorder.is_recording = True
        stopping = threading.Event()
        release = threading.Event()

        def stop():
            stopping.set()
            release.wait(5)

        recorder.stop = mock.Mock(side_effect=stop)
        first = threading.Thread(target=abort_recording, args=(recorder,), daemon=True)
        first.start()
        try:
            self.assertTrue(stopping.wait(2))
            self.assert_abort_returns(recorder)
            self.assertEqual(text(recorder), "")
            self.assertTrue(recorder.interrupt_stop_event.is_set())
        finally:
            release.set()
            first.join(2)
        recorder.stop.assert_called_once()
        self.assertFalse(first.is_alive())

    def test_overlapping_calls_both_receive_abort(self):
        recorder = AbortRecorderStub()
        recorder.state = "recording"
        ready = threading.Barrier(3)
        results = []

        def wait_audio():
            ready.wait(2)
            recorder.interrupt_stop_event.wait(2)

        recorder.wait_audio = wait_audio
        workers = [
            threading.Thread(target=lambda: results.append(text(recorder)), daemon=True)
            for _ in range(2)
        ]
        for worker in workers:
            worker.start()
        ready.wait(2)
        self.assert_abort_returns(recorder)
        for worker in workers:
            worker.join(2)
        self.assertEqual(results, ["", ""])
        self.assertFalse(recorder._text_calls)

    def test_repeated_abort_returns(self):
        recorder, _outcome = self.abort_just_before_response(("error", "boom"))

        self.assert_abort_returns(recorder)


if __name__ == "__main__":
    unittest.main()
