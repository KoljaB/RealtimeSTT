import unittest
from unittest import mock

from RealtimeSTT.audio_input import AudioInput


class AudioInputTests(unittest.TestCase):
    def _open_stream(self, **options):
        rates_by_channels = {
            1: {16000, 48000},
            2: {24000, 32000},
            4: {48000},
        }

        def is_format_supported(rate, *, input_device, input_channels, input_format):
            if rate not in rates_by_channels[input_channels]:
                raise ValueError("Unsupported sample rate")
            return True

        with mock.patch("RealtimeSTT.audio_input.pyaudio.PyAudio") as pyaudio:
            device = pyaudio.return_value
            device.get_device_info_by_index.return_value = {"maxInputChannels": 4}
            device.is_format_supported.side_effect = is_format_supported

            audio = AudioInput(input_device_index=0, **options)
            self.assertTrue(audio.setup())
            return device.open.call_args.kwargs

    def test_default_mono_prefers_target_rate(self):
        stream = self._open_stream()
        self.assertEqual(stream["channels"], 1)
        self.assertEqual(stream["rate"], 16000)

    def test_stereo_falls_back_to_highest_supported_stereo_rate(self):
        stream = self._open_stream(channels=2)
        self.assertEqual(stream["channels"], 2)
        self.assertEqual(stream["rate"], 32000)


if __name__ == "__main__":
    unittest.main()
