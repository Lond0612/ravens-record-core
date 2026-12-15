"""
OBS WebSocket v5 軽量クライアント（標準ライブラリのみ・PyInstaller 依存追加なし）

- RFC 6455 WebSocket（テキストフレーム / PING-PONG / CLOSE / フラグメント結合）
- OBS WebSocket v5 プロトコル:
    op=0 Hello -> (SHA-256 認証) -> op=1 Identify -> op=2 Identified
    op=6 Request -> op=7 RequestResponse
    op=5 Event（例: RecordStateChanged）
- 1 本の接続を画面監視（GetSourceScreenshot）とクリップ録画（StartRecord / StopRecord）で
  スレッドセーフに共有できるよう、受信専用スレッドでレスポンスとイベントを振り分ける。
"""

from __future__ import annotations

import base64
import hashlib
import json
import os
import socket
import struct
import threading
import time
import uuid
from typing import Any, Callable, Optional

EVENT_SUB_NONE = 0
EVENT_SUB_OUTPUTS = 1 << 6  # 64: RecordStateChanged 等

_OP_HELLO = 0
_OP_IDENTIFY = 1
_OP_IDENTIFIED = 2
_OP_EVENT = 5
_OP_REQUEST = 6
_OP_REQUEST_RESPONSE = 7


class ObsWsError(RuntimeError):
    """OBS WebSocket 通信・プロトコルエラー。"""


class ObsWsRequestError(ObsWsError):
    """OBS WebSocket リクエスト失敗（status.result == False）。"""

    def __init__(self, request_type: str, code: int, comment: str = ""):
        self.request_type = request_type
        self.code = code
        self.comment = comment
        detail = f" ({comment})" if comment else ""
        super().__init__(f"{request_type} failed: code={code}{detail}")


def compute_auth_response(password: str, salt: str, challenge: str) -> str:
    """OBS WebSocket v5 仕様の SHA-256 認証レスポンスを計算する。"""
    secret_hash = hashlib.sha256((password + salt).encode("utf-8")).digest()
    secret_b64 = base64.b64encode(secret_hash).decode("ascii")
    auth_hash = hashlib.sha256((secret_b64 + challenge).encode("utf-8")).digest()
    return base64.b64encode(auth_hash).decode("ascii")


def _recv_exact(sock: socket.socket, n: int) -> bytes:
    chunks = bytearray()
    while len(chunks) < n:
        chunk = sock.recv(n - len(chunks))
        if not chunk:
            raise ConnectionError("OBS WebSocket connection closed")
        chunks.extend(chunk)
    return bytes(chunks)


def _encode_client_frame(opcode: int, payload: bytes) -> bytes:
    """クライアント→サーバーのマスク付き WebSocket フレームを組み立てる。"""
    length = len(payload)
    header = bytearray([0x80 | (opcode & 0x0F)])
    if length < 126:
        header.append(0x80 | length)
    elif length < 65536:
        header.append(0x80 | 126)
        header.extend(struct.pack("!H", length))
    else:
        header.append(0x80 | 127)
        header.extend(struct.pack("!Q", length))
    mask = os.urandom(4)
    header.extend(mask)
    masked = bytes(b ^ mask[i & 3] for i, b in enumerate(payload))
    return bytes(header) + masked


def _read_ws_frame(sock: socket.socket) -> tuple[bool, int, bytes]:
    b1, b2 = _recv_exact(sock, 2)
    fin = bool(b1 & 0x80)
    opcode = b1 & 0x0F
    masked = bool(b2 & 0x80)
    length = b2 & 0x7F
    if length == 126:
        length = struct.unpack("!H", _recv_exact(sock, 2))[0]
    elif length == 127:
        length = struct.unpack("!Q", _recv_exact(sock, 8))[0]
    mask = _recv_exact(sock, 4) if masked else None
    payload = _recv_exact(sock, length) if length else b""
    if mask is not None:
        payload = bytes(b ^ mask[i & 3] for i, b in enumerate(payload))
    return fin, opcode, payload


class _PendingCall:
    __slots__ = ("event", "response", "error")

    def __init__(self) -> None:
        self.event = threading.Event()
        self.response: Optional[dict[str, Any]] = None
        self.error: Optional[Exception] = None


class _EventWaiter:
    __slots__ = ("event_type", "predicate", "event", "data")

    def __init__(self, event_type: str, predicate: Optional[Callable[[dict[str, Any]], bool]]):
        self.event_type = event_type
        self.predicate = predicate
        self.event = threading.Event()
        self.data: Optional[dict[str, Any]] = None


class ObsWsClient:
    """OBS WebSocket v5 スレッドセーフ・クライアント。"""

    def __init__(
        self,
        host: str = "127.0.0.1",
        port: int = 4455,
        password: str = "",
        event_subscriptions: int = EVENT_SUB_OUTPUTS,
        connect_timeout: float = 5.0,
    ):
        self.host = (host or "127.0.0.1").strip() or "127.0.0.1"
        self.port = int(port or 4455)
        self.password = password or ""
        self.event_subscriptions = int(event_subscriptions)
        self.connect_timeout = float(connect_timeout)

        self._sock: Optional[socket.socket] = None
        self._send_lock = threading.Lock()
        self._state_lock = threading.Lock()
        self._pending: dict[str, _PendingCall] = {}
        self._waiters: list[_EventWaiter] = []
        self._recv_thread: Optional[threading.Thread] = None
        self._connected = False
        self._closed = False

    @property
    def connected(self) -> bool:
        with self._state_lock:
            return self._connected and not self._closed

    def connect(self) -> None:
        sock = socket.create_connection((self.host, self.port), timeout=self.connect_timeout)
        try:
            sock.settimeout(self.connect_timeout)
            self._handshake(sock)
            hello = self._read_json_blocking(sock)
            if hello.get("op") != _OP_HELLO:
                raise ObsWsError(f"Expected Hello (op=0), got op={hello.get('op')}")
            hello_data = hello.get("d") or {}
            ident_data: dict[str, Any] = {
                "rpcVersion": int(hello_data.get("rpcVersion") or 1),
                "eventSubscriptions": self.event_subscriptions,
            }
            auth = hello_data.get("authentication")
            if isinstance(auth, dict):
                ident_data["authentication"] = compute_auth_response(
                    self.password, str(auth.get("salt") or ""), str(auth.get("challenge") or "")
                )
            self._send_raw(sock, 0x1, json.dumps({"op": _OP_IDENTIFY, "d": ident_data}).encode("utf-8"))
            identified = self._read_json_blocking(sock)
            if identified.get("op") != _OP_IDENTIFIED:
                raise ObsWsError(f"OBS WebSocket Identify failed (op={identified.get('op')})")
            sock.settimeout(None)
        except Exception:
            try:
                sock.close()
            except Exception:
                pass
            raise

        with self._state_lock:
            self._sock = sock
            self._connected = True
            self._closed = False
            self._recv_thread = threading.Thread(
                target=self._recv_loop, args=(sock,), name="rrc-obsws-recv", daemon=True
            )
            self._recv_thread.start()

    def _handshake(self, sock: socket.socket) -> None:
        key = base64.b64encode(os.urandom(16)).decode("ascii")
        req = (
            f"GET / HTTP/1.1\r\n"
            f"Host: {self.host}:{self.port}\r\n"
            f"Upgrade: websocket\r\n"
            f"Connection: Upgrade\r\n"
            f"Sec-WebSocket-Key: {key}\r\n"
            f"Sec-WebSocket-Version: 13\r\n\r\n"
        )
        sock.sendall(req.encode("ascii"))
        buf = bytearray()
        while not buf.endswith(b"\r\n\r\n"):
            chunk = sock.recv(1)
            if not chunk:
                raise ConnectionError("OBS WebSocket handshake closed")
            buf.extend(chunk)
            if len(buf) > 32768:
                raise ObsWsError("OBS WebSocket handshake header too large")
        head = buf[:-4].decode("latin1", errors="replace")
        status_line = head.splitlines()[0] if head else ""
        if " 101 " not in status_line:
            raise ObsWsError(f"OBS WebSocket handshake rejected: {status_line}")

    def _send_raw(self, sock: socket.socket, opcode: int, payload: bytes) -> None:
        frame = _encode_client_frame(opcode, payload)
        with self._send_lock:
            sock.sendall(frame)

    def _read_message(self, sock: socket.socket) -> Optional[str]:
        fragments: list[bytes] = []
        while True:
            fin, opcode, payload = _read_ws_frame(sock)
            if opcode == 0x8:  # CLOSE
                return None
            if opcode == 0x9:  # PING -> PONG
                try:
                    self._send_raw(sock, 0xA, payload)
                except Exception:
                    return None
                continue
            if opcode == 0xA:  # PONG
                continue
            if opcode in (0x1, 0x2, 0x0):
                fragments.append(payload)
                if fin:
                    return b"".join(fragments).decode("utf-8", errors="replace")

    def _read_json_blocking(self, sock: socket.socket) -> dict[str, Any]:
        text = self._read_message(sock)
        if text is None:
            raise ConnectionError("OBS WebSocket closed during handshake")
        return json.loads(text)

    def _recv_loop(self, sock: socket.socket) -> None:
        err: Optional[Exception] = None
        try:
            while True:
                text = self._read_message(sock)
                if text is None:
                    break
                try:
                    msg = json.loads(text)
                except ValueError:
                    continue
                op = msg.get("op")
                data = msg.get("d") or {}
                if op == _OP_REQUEST_RESPONSE:
                    req_id = data.get("requestId")
                    with self._state_lock:
                        pending = self._pending.pop(req_id, None)
                    if pending is not None:
                        pending.response = data
                        pending.event.set()
                elif op == _OP_EVENT:
                    self._dispatch_event(data)
        except Exception as e:
            err = e
        finally:
            self._fail_all(err or ConnectionError("OBS WebSocket disconnected"))
            try:
                sock.close()
            except Exception:
                pass

    def _dispatch_event(self, data: dict[str, Any]) -> None:
        ev_type = str(data.get("eventType") or "")
        ev_data = data.get("eventData") or {}
        matched: list[_EventWaiter] = []
        with self._state_lock:
            remaining: list[_EventWaiter] = []
            for w in self._waiters:
                if w.event_type == ev_type and (w.predicate is None or w.predicate(ev_data)):
                    w.data = ev_data
                    matched.append(w)
                else:
                    remaining.append(w)
            self._waiters = remaining
        for w in matched:
            w.event.set()

    def _fail_all(self, err: Exception) -> None:
        with self._state_lock:
            self._connected = False
            pending_list = list(self._pending.values())
            self._pending.clear()
            waiters = list(self._waiters)
            self._waiters.clear()
        for p in pending_list:
            p.error = err
            p.event.set()
        for w in waiters:
            w.event.set()

    def register_event_waiter(
        self,
        event_type: str,
        predicate: Optional[Callable[[dict[str, Any]], bool]] = None,
    ) -> _EventWaiter:
        """イベント発火前に待機ハンドルを登録しておく（StopRecord 発行前のレース防止用）。"""
        waiter = _EventWaiter(event_type, predicate)
        with self._state_lock:
            self._waiters.append(waiter)
        return waiter

    def wait_event_handle(self, waiter: _EventWaiter, timeout: float = 10.0) -> Optional[dict[str, Any]]:
        waiter.event.wait(timeout)
        with self._state_lock:
            try:
                self._waiters.remove(waiter)
            except ValueError:
                pass
        return waiter.data

    def call(
        self,
        request_type: str,
        request_data: Optional[dict[str, Any]] = None,
        timeout: float = 5.0,
    ) -> dict[str, Any]:
        """OBS WebSocket リクエストを送信して RequestResponse の `d` を返す。"""
        with self._state_lock:
            if not self._connected or self._sock is None:
                raise ConnectionError("OBS WebSocket is not connected")
            sock = self._sock
            req_id = uuid.uuid4().hex
            pending = _PendingCall()
            self._pending[req_id] = pending

        payload: dict[str, Any] = {
            "op": _OP_REQUEST,
            "d": {
                "requestType": request_type,
                "requestId": req_id,
            },
        }
        if request_data:
            payload["d"]["requestData"] = request_data

        try:
            self._send_raw(sock, 0x1, json.dumps(payload).encode("utf-8"))
        except Exception as e:
            with self._state_lock:
                self._pending.pop(req_id, None)
            self._fail_all(e)
            raise

        if not pending.event.wait(timeout):
            with self._state_lock:
                self._pending.pop(req_id, None)
            raise TimeoutError(f"OBS WebSocket {request_type} timed out after {timeout}s")
        if pending.error is not None:
            raise pending.error
        return pending.response or {}

    def close(self) -> None:
        with self._state_lock:
            self._closed = True
            self._connected = False
            sock = self._sock
            self._sock = None
        if sock is not None:
            try:
                self._send_raw(sock, 0x8, b"")
            except Exception:
                pass
            try:
                sock.shutdown(socket.SHUT_RDWR)
            except Exception:
                pass
            try:
                sock.close()
            except Exception:
                pass
        self._fail_all(ConnectionError("OBS WebSocket closed"))
