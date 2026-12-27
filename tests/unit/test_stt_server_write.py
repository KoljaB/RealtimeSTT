import io
import json
import unittest
import wave
from unittest import mock

from websockets.exceptions import ConnectionClosedOK

from RealtimeSTT_server import stt_server


class ServerWavTests(unittest.IsolatedAsyncioTestCase):
    async def test_write_keeps_first_rate_across_connections(self):
        for rates in ((16000, 48000), (48000, 16000)):
            output = io.BytesIO()
            recorder = mock.Mock()
            with self.subTest(rates=rates), mock.patch.multiple(
                stt_server, writechunks=output, wav_file=None, recorder=recorder
            ):
                try:
                    for rate in rates:
                        metadata = json.dumps({"sampleRate": rate}).encode()
                        pcm = b"\x01\x00" * (rate // 10)
                        packet = len(metadata).to_bytes(4, "little") + metadata + pcm
                        client = mock.Mock()
                        client.recv = mock.AsyncMock(
                            side_effect=[packet, ConnectionClosedOK(None, None)]
                        )
                        await stt_server.data_handler(client)
                finally:
                    if stt_server.wav_file:
                        stt_server.wav_file.close()

                output.seek(0)
                with wave.open(output) as audio:
                    self.assertEqual(audio.getframerate(), rates[0])
                    self.assertEqual(audio.getnframes(), rates[0] // 5)
                sizes = [len(call.args[0]) for call in recorder.feed_audio.call_args_list]
                self.assertEqual(sizes, [3200, 3200])
