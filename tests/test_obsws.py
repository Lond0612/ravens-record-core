"""OBS WebSocket v5 クライアントと ObsVideoSource のローカルループバック検証テスト。"""

import base64
import hashlib
import json
import socket
import struct
import threading
import time

import cv2
import numpy as np

from ravens_record_core.system import obsws, videodevice

_WS_GUID = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11"


def _send_server_text(conn: socket.socket, obj: dict) -> None:
    payload = json.dumps(obj).encode("utf-8")
    n = len(payload)
    header = bytearray([0x81])
    if n < 126:
        header.append(n)
    elif n < 65536:
        header.append(126)
        header.extend(struct.pack("!H", n))
    else:
        header.append(127)
        header.extend(struct.pack("!Q", n))
    conn.sendall(bytes(header) + payload)


def _recv_client_json(conn: socket.socket) -> dict | None:
    try:
        _fin, opcode, payload = obsws._read_ws_frame(conn)
    except OSError:
        return None
    if opcode == 0x8:
        return None
    return json.loads(payload.decode("utf-8"))


class _MockObsServer:
    def __init__(self, password: str = "secret123", not_ready_first: int = 0):
        self.password = password
        self.salt = "testsalt"
        self.challenge = "testchallenge"
        self.not_ready_first = not_ready_first
        self.screenshot_calls = 0
        self.event_subs: int | None = None
        self._srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self._srv.bind(("127.0.0.1", 0))
        self.port = self._srv.getsockname()[1]
        self._srv.listen(4)
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._serve, daemon=True)
        self._thread.start()

        img = np.full((64, 96, 3), (10, 20, 200), dtype=np.uint8)
        ok, enc = cv2.imencode(".jpg", img)
        assert ok
        self._jpg_data_url = "data:image/jpeg;base64," + base64.b64encode(enc.tobytes()).decode("ascii")

    def _serve(self) -> None:
        self._srv.settimeout(0.5)
        while not self._stop.is_set():
            try:
                conn, _ = self._srv.accept()
            except socket.timeout:
                continue
            except OSError:
                break
            threading.Thread(target=self._handle, args=(conn,), daemon=True).start()

    def _handle(self, conn: socket.socket) -> None:
        try:
            buf = b""
            while b"\r\n\r\n" not in buf:
                chunk = conn.recv(4096)
                if not chunk:
                    return
                buf += chunk
            key = ""
            for line in buf.decode("latin1").splitlines():
                if line.lower().startswith("sec-websocket-key:"):
                    key = line.split(":", 1)[1].strip()
            accept = base64.b64encode(hashlib.sha1((key + _WS_GUID).encode("ascii")).digest()).decode("ascii")
            conn.sendall(
                f"HTTP/1.1 101 Switching Protocols\r\nUpgrade: websocket\r\nConnection: Upgrade\r\n"
                f"Sec-WebSocket-Accept: {accept}\r\n\r\n".encode("ascii")
            )
            _send_server_text(
                conn,
                {
                    "op": 0,
                    "d": {
                        "rpcVersion": 1,
                        "authentication": {"salt": self.salt, "challenge": self.challenge},
                    },
                },
            )
            ident = _recv_client_json(conn)
            assert ident and ident["op"] == 1
            expected_auth = obsws.compute_auth_response(self.password, self.salt, self.challenge)
            assert ident["d"]["authentication"] == expected_auth
            self.event_subs = ident["d"]["eventSubscriptions"]
            _send_server_text(conn, {"op": 2, "d": {"negotiatedRpcVersion": 1}})

            while not self._stop.is_set():
                req = _recv_client_json(conn)
                if req is None:
                    break
                if req.get("op") != 6:
                    continue
                d = req["d"]
                rtype = d["requestType"]
                rid = d["requestId"]
                if rtype == "GetSourceScreenshot":
                    self.screenshot_calls += 1
                    if self.screenshot_calls <= self.not_ready_first:
                        _send_server_text(
                            conn,
                            {
                                "op": 7,
                                "d": {
                                    "requestType": rtype,
                                    "requestId": rid,
                                    "requestStatus": {"result": False, "code": 207, "comment": "Not ready"},
                                },
                            },
                        )
                    else:
                        _send_server_text(
                            conn,
                            {
                                "op": 7,
                                "d": {
                                    "requestType": rtype,
                                    "requestId": rid,
                                    "requestStatus": {"result": True, "code": 100},
                                    "responseData": {"imageData": self._jpg_data_url},
                                },
                            },
                        )
                elif rtype == "StopRecord":
                    _send_server_text(
                        conn,
                        {
                            "op": 7,
                            "d": {
                                "requestType": rtype,
                                "requestId": rid,
                                "requestStatus": {"result": True, "code": 100},
                                "responseData": {"outputPath": "C:\\Videos\\test.mp4"},
                            },
                        },
                    )
                    time.sleep(0.05)
                    _send_server_text(
                        conn,
                        {
                            "op": 5,
                            "d": {
                                "eventType": "RecordStateChanged",
                                "eventData": {
                                    "outputActive": False,
                                    "outputState": "OBS_WEBSOCKET_OUTPUT_STOPPED",
                                    "outputPath": "C:\\Videos\\test.mp4",
                                },
                            },
                        },
                    )
        finally:
            try:
                conn.close()
            except OSError:
                pass

    def close(self) -> None:
        self._stop.set()
        try:
            self._srv.close()
        except OSError:
            pass


def test_obsws_auth_call_and_event_wait():
    srv = _MockObsServer(password="pw123")
    client = obsws.ObsWsClient("127.0.0.1", srv.port, "pw123")
    try:
        client.connect()
        assert client.connected
        assert srv.event_subs == obsws.EVENT_SUB_OUTPUTS

        waiter = client.register_event_waiter(
            "RecordStateChanged",
            lambda d: d.get("outputState") == "OBS_WEBSOCKET_OUTPUT_STOPPED",
        )
        res = client.call("StopRecord")
        assert res["requestStatus"]["result"] is True
        ev = client.wait_event_handle(waiter, timeout=2.0)
        assert ev is not None
        assert ev["outputPath"] == "C:\\Videos\\test.mp4"
    finally:
        client.close()
        srv.close()


def test_obs_video_source_retries_207_and_publishes_shm():
    srv = _MockObsServer(password="pw123", not_ready_first=1)
    try:
        shm1 = videodevice.configure(
            obs_host="127.0.0.1",
            obs_port=srv.port,
            obs_password="pw123",
            obs_source_name="UGREEN 25773",
        )
        assert shm1 is not None
        # 同じ設定なら再接続せず再利用
        shm2 = videodevice.configure(
            obs_host="127.0.0.1",
            obs_port=srv.port,
            obs_password="pw123",
            obs_source_name="UGREEN 25773",
        )
        assert shm1 == shm2

        deadline = time.monotonic() + 3.0
        frame = None
        while time.monotonic() < deadline:
            frame = videodevice.grab_frame()
            if frame is not None:
                break
            time.sleep(0.05)
        assert frame is not None
        assert frame.shape == (64, 96, 3)
        assert videodevice.get_obs_client() is not None
        assert srv.screenshot_calls >= 2
    finally:
        videodevice.stop()
        srv.close()
