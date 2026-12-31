import unittest

import numpy as np

from RealtimeSTT_server import stt_server


class DecodeAndResampleTests(unittest.TestCase):
    def test_loud_samples_keep_their_sign(self):
        for peak in (32767, -32768):
            with self.subTest(peak=peak):
                # a full-scale square step makes the resampling filter ring past the PCM16 range
                loud = np.zeros(960, dtype=np.int16)
                loud[240:720] = peak
                resampled = np.frombuffer(
                    stt_server.decode_and_resample(loud.tobytes(), 48000, 16000), dtype=np.int16)

                self.assertEqual(len(resampled), 320)
                inside = resampled[82:238]
                self.assertTrue(np.all(inside > 30000 if peak > 0 else inside < -30000), inside)

    def test_packet_without_a_whole_sample_gives_no_audio(self):
        for samples in (0, 2):
            with self.subTest(samples=samples):
                self.assertEqual(stt_server.decode_and_resample(bytes(2 * samples), 48000, 16000), b"")


if __name__ == "__main__":
    unittest.main()
