import asyncio
import unittest
from unittest import mock

from websockets.exceptions import ConnectionClosedOK

from RealtimeSTT_server import stt_server


class LeavingClient:
    """A client whose connection closes while the server uses it."""

    async def send(self, message):
        # data_handler sees the closed connection first and removes the client
        stt_server.data_connections.discard(self)
        raise ConnectionClosedOK(None, None)

    async def recv(self):
        # broadcast_audio_messages sees the closed connection first and removes the client
        stt_server.data_connections.discard(self)
        raise ConnectionClosedOK(None, None)


class DisconnectTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        for name, value in {"data_connections": set(), "audio_queue": asyncio.Queue(), "recorder": mock.Mock(),
                            "extended_logging": False}.items():
            patcher = mock.patch.object(stt_server, name, value, create=True)
            patcher.start()
            self.addCleanup(patcher.stop)

    async def test_broadcast_goes_on_after_a_client_leaves_during_a_send(self):
        staying = mock.AsyncMock()
        broadcast = asyncio.create_task(stt_server.broadcast_audio_messages())
        self.addCleanup(broadcast.cancel)
        for message in ("first", "second"):
            stt_server.data_connections.update({LeavingClient(), staying})
            stt_server.audio_queue.put_nowait(message)
            await asyncio.sleep(0.01)

        self.assertFalse(broadcast.done())
        self.assertEqual([call.args[0] for call in staying.send.await_args_list], ["first", "second"])
        self.assertEqual(stt_server.data_connections, {staying})

    async def test_audio_queue_is_cleared_when_the_broadcast_removed_the_client_first(self):
        with mock.patch("builtins.print"):
            await stt_server.data_handler(LeavingClient())

        stt_server.recorder.clear_audio_queue.assert_called_once_with()


if __name__ == "__main__":
    unittest.main()
