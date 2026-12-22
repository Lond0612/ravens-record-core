"""
映像デバイス入力（ベータ: OBS 仮想カメラ / キャプチャボード直接入力）

ウィンドウの代わりに DirectShow / MediaFoundation 経由の映像デバイスから直接フレームを読み取る。
子プロセス（ScoreDetector / LoadingWatcher）が同じキャプチャボードを二重に開いて排他競合するのを防ぐため、
親プロセスだけがデバイスを開いて共有メモリ（mmap）へ最新フレームを書き出し、子プロセスは共有メモリから読む。
"""

from __future__ import annotations

import base64
import ctypes
import mmap
import os
import secrets
import struct
import sys
import threading
import time
import uuid
from ctypes import POINTER, Structure, byref, c_long, c_uint, c_ulong, c_void_p, c_wchar_p
from typing import Callable, Optional

import cv2
import numpy as np

from ravens_record_core import logger
from ravens_record_core.system.win32_compat import WINFUNCTYPE

# 共有メモリのレイアウト: [magic(4B), seq(8B), width(4B), height(4B), ts_ms(8B), reserved(4B)] + BGR 画素
_SHM_MAGIC = b"RRF1"
_SHM_HEADER = struct.Struct("<4sQIIQI")
_SHM_HEADER_SIZE = _SHM_HEADER.size
_SHM_MAX_W = 1920
_SHM_MAX_H = 1080
_SHM_SIZE = _SHM_HEADER_SIZE + (_SHM_MAX_W * _SHM_MAX_H * 3)

# この秒数以上新しいフレームが届かなければ「映像なし（未起動・切断）」とみなす
STALE_TIMEOUT_SEC = 5.0
# 読み取りに失敗したとき、再接続を試すまでの待機秒数
RECONNECT_INTERVAL_SEC = 1.5
# 共有メモリへ書き出す最大間隔の目安（高 fps デバイスで CPU を消費しすぎないよう軽く間引く）
TARGET_PUBLISH_INTERVAL_SEC = 1.0 / 20.0


# ---------------------------------------------------------------------------
# DirectShow デバイス列挙（Windows COM: ICreateDevEnum）
# ---------------------------------------------------------------------------

class _GUID(Structure):
    _fields_ = [
        ("Data1", ctypes.c_uint32),
        ("Data2", ctypes.c_uint16),
        ("Data3", ctypes.c_uint16),
        ("Data4", ctypes.c_ubyte * 8),
    ]


class _VARIANT(Structure):
    _fields_ = [
        ("vt", ctypes.c_ushort),
        ("wReserved1", ctypes.c_ushort),
        ("wReserved2", ctypes.c_ushort),
        ("wReserved3", ctypes.c_ushort),
        ("val", c_void_p),
        ("pad", c_void_p),
    ]


def _guid(text: str) -> _GUID:
    return _GUID.from_buffer_copy(uuid.UUID(text).bytes_le)


_CLSID_SYSTEM_DEVICE_ENUM = _guid("62BE5D10-60EB-11d0-BD3B-00A0C911CE86")
_IID_ICREATE_DEV_ENUM = _guid("29840822-5B84-11D0-BD3B-00A0C911CE86")
_CLSID_VIDEO_INPUT_CATEGORY = _guid("860BB310-5D01-11d0-BD3B-00A0C911CE86")
_IID_IPROPERTY_BAG = _guid("55272A00-42CB-11CE-8135-00AA004BB851")
_VT_BSTR = 8


def _com_vtable_fn(ptr: c_void_p, index: int, restype, *argtypes):
    vtbl = ctypes.cast(ptr, POINTER(POINTER(c_void_p)))[0]
    fn = WINFUNCTYPE(restype, c_void_p, *argtypes)(vtbl[index])
    return lambda *args: fn(ptr, *args)


def _com_release(ptr: Optional[c_void_p]) -> None:
    if ptr and ptr.value:
        try:
            _com_vtable_fn(ptr, 2, c_ulong)()
        except Exception:
            pass


def list_video_devices() -> list[dict]:
    """Windows の DirectShow 映像入力デバイス一覧を返す（index は OpenCV CAP_DSHOW と一致）。"""
    if sys.platform != "win32":
        return []
    ole32 = ctypes.WinDLL("ole32")
    oleaut32 = ctypes.WinDLL("oleaut32")
    ole32.CoInitializeEx.argtypes = [c_void_p, c_uint]
    ole32.CoInitializeEx.restype = c_long
    ole32.CoCreateInstance.argtypes = [POINTER(_GUID), c_void_p, c_uint, POINTER(_GUID), POINTER(c_void_p)]
    ole32.CoCreateInstance.restype = c_long
    oleaut32.VariantClear.argtypes = [POINTER(_VARIANT)]
    oleaut32.VariantClear.restype = c_long

    hr_init = ole32.CoInitializeEx(None, 0x2)  # COINIT_APARTMENTTHREADED
    need_uninit = hr_init in (0, 1)  # S_OK or S_FALSE
    dev_enum = c_void_p()
    moniker_enum = c_void_p()
    devices: list[dict] = []
    try:
        hr = ole32.CoCreateInstance(
            byref(_CLSID_SYSTEM_DEVICE_ENUM), None, 0x1, byref(_IID_ICREATE_DEV_ENUM), byref(dev_enum)
        )
        if hr < 0 or not dev_enum.value:
            return []
        # ICreateDevEnum::CreateClassEnumerator (vtable index 3)
        hr = _com_vtable_fn(dev_enum, 3, c_long, POINTER(_GUID), POINTER(c_void_p), c_uint)(
            byref(_CLSID_VIDEO_INPUT_CATEGORY), byref(moniker_enum), 0
        )
        if hr != 0 or not moniker_enum.value:
            return []

        # IEnumMoniker::Next (vtable index 3)
        next_fn = _com_vtable_fn(moniker_enum, 3, c_long, c_ulong, POINTER(c_void_p), POINTER(c_ulong))
        idx = 0
        while True:
            moniker = c_void_p()
            fetched = c_ulong(0)
            hr = next_fn(1, byref(moniker), byref(fetched))
            if hr != 0 or fetched.value == 0 or not moniker.value:
                break
            prop_bag = c_void_p()
            try:
                # IMoniker::BindToStorage (vtable index 9)
                hr_bag = _com_vtable_fn(moniker, 9, c_long, c_void_p, c_void_p, POINTER(_GUID), POINTER(c_void_p))(
                    None, None, byref(_IID_IPROPERTY_BAG), byref(prop_bag)
                )
                name = ""
                if hr_bag >= 0 and prop_bag.value:
                    var = _VARIANT()
                    # IPropertyBag::Read (vtable index 3)
                    hr_read = _com_vtable_fn(prop_bag, 3, c_long, c_wchar_p, POINTER(_VARIANT), c_void_p)(
                        "FriendlyName", byref(var), None
                    )
                    if hr_read >= 0 and var.vt == _VT_BSTR and var.val:
                        name = ctypes.wstring_at(var.val).strip()
                    oleaut32.VariantClear(byref(var))
                devices.append({"index": idx, "name": name or f"Video Device {idx}"})
                idx += 1
            finally:
                _com_release(prop_bag)
                _com_release(moniker)
    except Exception:
        return devices
    finally:
        _com_release(moniker_enum)
        _com_release(dev_enum)
        if need_uninit:
            try:
                ole32.CoUninitialize()
            except Exception:
                pass
    return devices


def resolve_device_index(name: Optional[str], fallback_index: Optional[int], devices: Optional[list[dict]] = None) -> Optional[int]:
    """デバイス名から現在の DirectShow インデックスを解決する（USB 抜き差しによる番号ズレを吸収）。
    デバイス一覧の取得に成功して該当名が見つからなかったときは、別デバイス（Web カメラ等）の誤接続を防ぐため None を返す。"""
    cleaned = (name or "").strip().lower()
    if cleaned:
        items = list_video_devices() if devices is None else devices
        for item in items:
            if (item.get("name") or "").strip().lower() == cleaned:
                return int(item["index"])
        for item in items:
            if cleaned in (item.get("name") or "").strip().lower():
                return int(item["index"])
        if items:
            return None
    return fallback_index


# ---------------------------------------------------------------------------
# 共有メモリ（mmap）による親子プロセス間の最新フレーム受け渡し
# ---------------------------------------------------------------------------

def _fit_frame(frame: np.ndarray) -> np.ndarray:
    """共有メモリに収まるよう、1920x1080 を超えるフレームだけ比率維持で縮小する。"""
    h, w = frame.shape[:2]
    if w <= _SHM_MAX_W and h <= _SHM_MAX_H:
        return np.ascontiguousarray(frame)
    scale = min(_SHM_MAX_W / w, _SHM_MAX_H / h)
    nw, nh = max(2, int(round(w * scale))), max(2, int(round(h * scale)))
    return np.ascontiguousarray(cv2.resize(frame, (nw, nh), interpolation=cv2.INTER_AREA))


class ShmFrameWriter:
    """親プロセス用: 共有メモリに最新 BGR フレームを seqlock 付きで書き出す。"""

    def __init__(self, name: str):
        self.name = name
        self._shm = mmap.mmap(-1, _SHM_SIZE, tagname=name)
        self._seq = 0
        self._shm[:_SHM_HEADER_SIZE] = b"\x00" * _SHM_HEADER_SIZE

    def write(self, frame: np.ndarray, ts_ms: Optional[int] = None) -> None:
        if self._shm is None or frame is None or frame.ndim != 3 or frame.shape[2] != 3:
            return
        img = _fit_frame(frame)
        if img.dtype != np.uint8:
            return
        h, w = img.shape[:2]
        n = img.nbytes
        if _SHM_HEADER_SIZE + n > _SHM_SIZE:
            return
        now_ms = int(time.time() * 1000) if ts_ms is None else ts_ms
        # seqlock: 奇数（書き込み中）→ 画素コピー → 偶数（確定）
        self._seq += 1
        self._shm[:_SHM_HEADER_SIZE] = _SHM_HEADER.pack(_SHM_MAGIC, self._seq, w, h, now_ms, 0)
        # tobytes() の一時コピー（1080p で約 6MB）を作らず、配列から直接写す
        self._shm[_SHM_HEADER_SIZE:_SHM_HEADER_SIZE + n] = memoryview(img).cast("B")
        self._seq += 1
        self._shm[:_SHM_HEADER_SIZE] = _SHM_HEADER.pack(_SHM_MAGIC, self._seq, w, h, now_ms, 0)

    def close(self) -> None:
        if self._shm is not None:
            try:
                self._shm.close()
            except Exception:
                pass
            self._shm = None


class ShmFrameReader:
    """子プロセス用: 共有メモリから最新 BGR フレームを読む（デバイスを二重に開かない）。"""

    def __init__(self, name: str):
        self.name = name
        self._shm: Optional[mmap.mmap] = None

    def _ensure_open(self) -> Optional[mmap.mmap]:
        if self._shm is None:
            try:
                self._shm = mmap.mmap(-1, _SHM_SIZE, tagname=self.name)
            except OSError:
                return None
        return self._shm

    def is_fresh(self, max_age_sec: float = STALE_TIMEOUT_SEC) -> bool:
        """確定した新しいフレームがあるか（ヘッダーだけ読む。画素はコピーしない）"""
        shm = self._ensure_open()
        if shm is None:
            return False
        magic, seq, w, h, ts_ms, _reserved = _SHM_HEADER.unpack(shm[:_SHM_HEADER_SIZE])
        if magic != _SHM_MAGIC or seq == 0 or not (0 < w <= _SHM_MAX_W and 0 < h <= _SHM_MAX_H):
            return False
        return max_age_sec <= 0 or (int(time.time() * 1000) - ts_ms) <= int(max_age_sec * 1000)

    def read(self, max_age_sec: float = STALE_TIMEOUT_SEC) -> Optional[np.ndarray]:
        shm = self._ensure_open()
        if shm is None:
            return None
        now_ms = int(time.time() * 1000)
        for _attempt in range(3):
            magic, seq1, w, h, ts_ms, _reserved = _SHM_HEADER.unpack(shm[:_SHM_HEADER_SIZE])
            if magic != _SHM_MAGIC or seq1 == 0 or (seq1 & 1) == 1:
                time.sleep(0.002)
                continue
            if w <= 0 or h <= 0 or w > _SHM_MAX_W or h > _SHM_MAX_H:
                return None
            if max_age_sec > 0 and (now_ms - ts_ms) > int(max_age_sec * 1000):
                return None
            n = w * h * 3
            # 共有メモリから直接 1 回だけコピーする（スライスで bytes を作ってから、さらに copy する二重コピーを避ける）
            view = np.frombuffer(shm, dtype=np.uint8, count=n, offset=_SHM_HEADER_SIZE)
            img = view.reshape((h, w, 3)).copy()
            del view  # mmap を close できるよう、参照を残さない
            magic2, seq2, *_rest = _SHM_HEADER.unpack(shm[:_SHM_HEADER_SIZE])
            if magic2 == _SHM_MAGIC and seq2 == seq1:
                return img
        return None

    def close(self) -> None:
        if self._shm is not None:
            try:
                self._shm.close()
            except Exception:
                pass
            self._shm = None


# ---------------------------------------------------------------------------
# カメラ / キャプチャボードのバックグラウンド読み取り（環境差分を吸収）
# ---------------------------------------------------------------------------

def _backend_candidates(allow_msmf: bool = True) -> list[tuple[str, int]]:
    out: list[tuple[str, int]] = []
    if hasattr(cv2, "CAP_DSHOW"):
        out.append(("dshow", cv2.CAP_DSHOW))
    if allow_msmf:
        if hasattr(cv2, "CAP_MSMF"):
            out.append(("msmf", cv2.CAP_MSMF))
        out.append(("any", cv2.CAP_ANY))
    elif not out:
        out.append(("any", cv2.CAP_ANY))
    return out


class VideoDeviceSource:
    """親プロセスで 1 本だけ映像デバイスを開き、最新フレームの保持と共有メモリ配信を行う。"""

    def __init__(self, device_name: Optional[str], device_index: Optional[int], shm_name: str):
        self.device_name = (device_name or "").strip() or None
        self.device_index = device_index
        self.shm_name = shm_name
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._frame: Optional[np.ndarray] = None
        self._frame_at: float = 0.0
        self._backend: Optional[str] = None
        self._resolved_index: Optional[int] = None
        self._resolution: Optional[tuple[int, int]] = None
        self._writer = ShmFrameWriter(shm_name)
        self._thread = threading.Thread(target=self._loop, name="rrc-video-device", daemon=True)
        self._thread.start()

    def _read_initial_frame(self, cap: cv2.VideoCapture, attempts: int = 5, delay: float = 0.05) -> Optional[np.ndarray]:
        """オープン直後の空フレームや初期化待ちを吸収するウォームアップ読み取り。"""
        for i in range(attempts):
            if self._stop.is_set():
                return None
            ok, frame = cap.read()
            if ok and frame is not None and frame.size > 0:
                return frame
            if i + 1 < attempts:
                self._stop.wait(delay)
        return None

    def _open_capture(self) -> tuple[Optional[cv2.VideoCapture], Optional[str], Optional[int]]:
        devices = list_video_devices() if self.device_name else None
        idx = resolve_device_index(self.device_name, self.device_index, devices=devices)
        if idx is None or idx < 0:
            return None, None, None
        # DirectShow と MSMF は複数デバイス環境で番号体系が異なることがあるため、
        # 名前指定かつ複数デバイスがあるときは誤デバイス接続を防ぐため DSHOW のみ試す
        allow_msmf = (self.device_name is None) or (devices is not None and len(devices) <= 1)
        for bname, bflag in _backend_candidates(allow_msmf=allow_msmf):
            cap = None
            try:
                cap = cv2.VideoCapture(idx, bflag)
                if not cap.isOpened():
                    cap.release()
                    continue
                # 1080p を優先要求（未対応デバイスでも失敗せず、デバイス既定の解像度でそのまま開く）
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1920)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 1080)
                if hasattr(cv2, "CAP_PROP_BUFFERSIZE"):
                    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                frame = self._read_initial_frame(cap)
                fmt_note = ""
                if frame is None and hasattr(cv2, "CAP_PROP_FOURCC") and hasattr(cv2, "VideoWriter_fourcc"):
                    # USB 2.0 等で無圧縮 YUY2 1080p60 の帯域が足りない環境向けに MJPG へフォールバック
                    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
                    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1920)
                    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 1080)
                    frame = self._read_initial_frame(cap)
                    if frame is not None:
                        fmt_note = ", format=MJPG"
                if frame is not None:
                    self._store_frame(frame)
                    h, w = frame.shape[:2]
                    self._backend = bname
                    self._resolved_index = idx
                    self._resolution = (w, h)
                    logger.log(
                        f"[映像デバイス] 接続しました: {self.device_name or f'#{idx}'} "
                        f"(index={idx}, backend={bname}{fmt_note}, {w}x{h})"
                    )
                    return cap, bname, idx
                cap.release()
            except Exception:
                if cap is not None:
                    try:
                        cap.release()
                    except Exception:
                        pass
        return None, None, None

    def _store_frame(self, frame: np.ndarray) -> None:
        img = _fit_frame(frame)
        now = time.monotonic()
        with self._lock:
            self._frame = img
            self._frame_at = now
        self._writer.write(img)

    def _loop(self) -> None:
        cap: Optional[cv2.VideoCapture] = None
        last_warn = 0.0
        last_publish = 0.0
        try:
            while not self._stop.is_set():
                if cap is None:
                    cap, _, _ = self._open_capture()
                    if cap is None:
                        now = time.monotonic()
                        if now - last_warn >= 15.0:
                            logger.log(
                                f"[映像デバイス] デバイスを開けません（対象: {self.device_name or self.device_index}）。"
                                "OBS 仮想カメラが開始されているか、他アプリが占有していないか確認してください。"
                            )
                            last_warn = now
                        self._stop.wait(RECONNECT_INTERVAL_SEC)
                        continue
                    last_publish = time.monotonic()

                ok, frame = cap.read()
                if not ok or frame is None or frame.size == 0:
                    logger.log("[映像デバイス] 映像の読み取りが途切れました。再接続を試みます。")
                    try:
                        cap.release()
                    except Exception:
                        pass
                    cap = None
                    self._stop.wait(RECONNECT_INTERVAL_SEC)
                    continue

                now = time.monotonic()
                _notify_frame_sinks(frame, now)
                if now - last_publish >= TARGET_PUBLISH_INTERVAL_SEC:
                    self._store_frame(frame)
                    last_publish = now
                # 間引いた回は読み捨てるだけ（デバイスのバッファ滞留を防ぐ。高 fps・4K 入力で毎回縮小・保持しない）
        finally:
            if cap is not None:
                try:
                    cap.release()
                except Exception:
                    pass
            self._writer.close()

    def is_available(self) -> bool:
        with self._lock:
            return self._frame is not None and (time.monotonic() - self._frame_at) <= STALE_TIMEOUT_SEC

    def grab(self) -> Optional[np.ndarray]:
        with self._lock:
            if self._frame is None or (time.monotonic() - self._frame_at) > STALE_TIMEOUT_SEC:
                return None
            return self._frame.copy()

    def stop(self) -> None:
        self._stop.set()
        if self._thread.is_alive():
            self._thread.join(timeout=3.0)


class ObsVideoSource:
    """OBS WebSocket v5 の GetSourceScreenshot から 1920x1080 フレームを取得し共有メモリへ配信する。"""

    def __init__(
        self,
        host: str,
        port: int,
        password: str,
        source_name: str,
        shm_name: str,
        quality: int = 85,
    ):
        self.obs_host = (host or "127.0.0.1").strip() or "127.0.0.1"
        self.obs_port = int(port or 4455)
        self.obs_password = password or ""
        self.obs_source_name = (source_name or "").strip()
        self.shm_name = shm_name
        self.quality = int(quality)
        self._lock = threading.Lock()
        self._client_lock = threading.Lock()
        self._client = None
        self._stop = threading.Event()
        self._frame: Optional[np.ndarray] = None
        self._frame_at: float = 0.0
        self._writer = ShmFrameWriter(shm_name)
        self._thread = threading.Thread(target=self._loop, name="rrc-obs-source", daemon=True)
        self._thread.start()

    def get_client(self):
        with self._client_lock:
            if self._client is not None and self._client.connected:
                return self._client
            return None

    def _store_frame(self, frame: np.ndarray) -> None:
        img = _fit_frame(frame)
        now = time.monotonic()
        with self._lock:
            self._frame = img
            self._frame_at = now
        self._writer.write(img)

    def _decode_screenshot(self, image_data: str) -> Optional[np.ndarray]:
        if not image_data:
            return None
        b64 = image_data.split(",", 1)[1] if "," in image_data else image_data
        raw = base64.b64decode(b64)
        buf = np.frombuffer(raw, dtype=np.uint8)
        frame = cv2.imdecode(buf, cv2.IMREAD_COLOR)
        if frame is None or frame.size == 0:
            return None
        return frame

    def _loop(self) -> None:
        from ravens_record_core.system.obsws import EVENT_SUB_OUTPUTS, ObsWsClient

        backoff = RECONNECT_INTERVAL_SEC
        last_warn = 0.0
        logged_connected = False
        try:
            while not self._stop.is_set():
                client = self.get_client()
                if client is None:
                    logged_connected = False
                    new_client = ObsWsClient(
                        host=self.obs_host,
                        port=self.obs_port,
                        password=self.obs_password,
                        event_subscriptions=EVENT_SUB_OUTPUTS,
                    )
                    try:
                        new_client.connect()
                        with self._client_lock:
                            self._client = new_client
                        backoff = RECONNECT_INTERVAL_SEC
                    except Exception as e:
                        now = time.monotonic()
                        if now - last_warn >= 15.0:
                            logger.log(
                                f"[OBS ソース] OBS WebSocket ({self.obs_host}:{self.obs_port}) に接続できません: {e}"
                            )
                            last_warn = now
                        self._stop.wait(backoff)
                        backoff = min(backoff * 1.5, 10.0)
                        continue
                    client = new_client

                t0 = time.monotonic()
                try:
                    res = client.call(
                        "GetSourceScreenshot",
                        {
                            "sourceName": self.obs_source_name,
                            "imageFormat": "jpg",
                            "imageWidth": 1920,
                            "imageHeight": 1080,
                            "imageCompressionQuality": self.quality,
                        },
                        timeout=3.0,
                    )
                except Exception as e:
                    now = time.monotonic()
                    if now - last_warn >= 15.0:
                        logger.log(f"[OBS ソース] 映像の取得が途切れました。再接続します: {e}")
                        last_warn = now
                    with self._client_lock:
                        if self._client is client:
                            self._client = None
                    client.close()
                    self._stop.wait(backoff)
                    backoff = min(backoff * 1.5, 10.0)
                    continue

                status = res.get("requestStatus") or {}
                if not status.get("result"):
                    code = int(status.get("code") or 0)
                    if code == 207:
                        # OBS 起動直後の初期化中: 切断せず短く待って再試行
                        self._stop.wait(0.5)
                        continue
                    now = time.monotonic()
                    if now - last_warn >= 15.0:
                        logger.log(
                            f"[OBS ソース] ソース「{self.obs_source_name}」を取得できません "
                            f"(code={code}: {status.get('comment') or ''})"
                        )
                        last_warn = now
                    self._stop.wait(backoff)
                    backoff = min(backoff * 1.5, 10.0)
                    continue

                backoff = RECONNECT_INTERVAL_SEC
                image_data = (res.get("responseData") or {}).get("imageData") or ""
                frame = self._decode_screenshot(image_data)
                if frame is not None:
                    now = time.monotonic()
                    if not logged_connected:
                        h, w = frame.shape[:2]
                        logger.log(
                            f"[OBS ソース] 接続しました: {self.obs_source_name} "
                            f"({self.obs_host}:{self.obs_port}, {w}x{h})"
                        )
                        logged_connected = True
                    _notify_frame_sinks(frame, now)
                    self._store_frame(frame)

                # アプリ内録画中は 30fps 目安、通常監視時は 20fps 目安で間隔調整
                target_interval = (1.0 / 30.0) if _has_frame_sinks() else TARGET_PUBLISH_INTERVAL_SEC
                elapsed = time.monotonic() - t0
                if elapsed < target_interval:
                    self._stop.wait(target_interval - elapsed)
        finally:
            with self._client_lock:
                c = self._client
                self._client = None
            if c is not None:
                c.close()
            self._writer.close()

    def is_available(self) -> bool:
        with self._lock:
            return self._frame is not None and (time.monotonic() - self._frame_at) <= STALE_TIMEOUT_SEC

    def grab(self) -> Optional[np.ndarray]:
        with self._lock:
            if self._frame is None or (time.monotonic() - self._frame_at) > STALE_TIMEOUT_SEC:
                return None
            return self._frame.copy()

    def stop(self) -> None:
        self._stop.set()
        with self._client_lock:
            c = self._client
        if c is not None:
            c.close()
        if self._thread.is_alive():
            self._thread.join(timeout=3.0)


# ---------------------------------------------------------------------------
# モジュール単位のシングルトン状態（親: VideoDeviceSource / ObsVideoSource / 子: ShmFrameReader）
# ---------------------------------------------------------------------------

_state_lock = threading.Lock()
_source: Optional[VideoDeviceSource | ObsVideoSource] = None
_reader: Optional[ShmFrameReader] = None
_active_shm: Optional[str] = None
_sinks_lock = threading.Lock()
_frame_sinks: list[Callable[[np.ndarray, float], None]] = []


def _has_frame_sinks() -> bool:
    with _sinks_lock:
        return bool(_frame_sinks)


def get_obs_client():
    """ObsVideoSource が稼働中なら、その共有 OBS WebSocket クライアントを返す。"""
    with _state_lock:
        src = _source
    if isinstance(src, ObsVideoSource):
        return src.get_client()
    return None


def register_frame_sink(callback: Callable[[np.ndarray, float], None]) -> None:
    """ネイティブ FPS の生フレームを受け取るコールバックを登録する（クリップ直接録画向け）。
    コールバック内で frame をインプレース変更したり長時間ブロックしてはならない。"""
    with _sinks_lock:
        if callback not in _frame_sinks:
            _frame_sinks.append(callback)


def unregister_frame_sink(callback: Callable[[np.ndarray, float], None]) -> None:
    """登録済みのフレームシンクを解除する。"""
    with _sinks_lock:
        try:
            _frame_sinks.remove(callback)
        except ValueError:
            pass


def _notify_frame_sinks(frame: np.ndarray, ts_monotonic: float) -> None:
    with _sinks_lock:
        if not _frame_sinks:
            return
        sinks = list(_frame_sinks)
    for sink in sinks:
        try:
            sink(frame, ts_monotonic)
        except Exception:
            # 録画側などの例外で映像デバイスの読み取りループを止めない
            pass


def _init_from_env_if_child() -> None:
    """子プロセス起動時、環境変数 RRC_VIDEO_FRAME_SHM が渡されていれば自動で共有メモリリーダーになる。"""
    global _reader, _active_shm
    shm = (os.environ.get("RRC_VIDEO_FRAME_SHM") or "").strip()
    if shm and _source is None and _reader is None:
        _reader = ShmFrameReader(shm)
        _active_shm = shm


_init_from_env_if_child()


def configure(
    name: Optional[str] = None,
    index: Optional[int] = None,
    shm_name: Optional[str] = None,
    obs_host: Optional[str] = None,
    obs_port: Optional[int] = None,
    obs_password: Optional[str] = None,
    obs_source_name: Optional[str] = None,
) -> Optional[str]:
    """映像デバイス入力 / OBS ソース入力を有効化または無効化する。親プロセスでは生成した共有メモリ名を返す。"""
    global _source, _reader, _active_shm
    cleaned_name = (name or "").strip() or None
    cleaned_shm = (shm_name or "").strip() or None
    cleaned_obs_source = (obs_source_name or "").strip() or None
    cleaned_obs_host = (obs_host or "127.0.0.1").strip() or "127.0.0.1"
    cleaned_obs_port = int(obs_port or 4455)
    cleaned_obs_password = obs_password or ""

    with _state_lock:
        # 同じ設定で既に稼働中なら再オープンせず再利用する（起動時の二重オープン防止）
        if cleaned_shm is not None:
            if _source is None and _reader is not None and _active_shm == cleaned_shm:
                return _active_shm
        elif cleaned_obs_source is not None:
            if (
                _reader is None
                and isinstance(_source, ObsVideoSource)
                and _source.obs_host == cleaned_obs_host
                and _source.obs_port == cleaned_obs_port
                and _source.obs_password == cleaned_obs_password
                and _source.obs_source_name == cleaned_obs_source
                and _active_shm is not None
            ):
                return _active_shm
        elif cleaned_name is not None or index is not None:
            if (
                _reader is None
                and _source is not None
                and not isinstance(_source, ObsVideoSource)
                and getattr(_source, "device_name", None) == cleaned_name
                and getattr(_source, "device_index", None) == index
                and _active_shm is not None
            ):
                return _active_shm

        # 設定が変わった・無効化されたときだけ既存の接続を閉じる
        had_device_source = _source is not None and not isinstance(_source, ObsVideoSource)
        if _source is not None:
            _source.stop()
            _source = None
        if _reader is not None:
            _reader.close()
            _reader = None
        _active_shm = None

        if cleaned_shm is not None:
            _reader = ShmFrameReader(cleaned_shm)
            _active_shm = cleaned_shm
            return cleaned_shm

        if cleaned_obs_source is not None:
            generated_shm = f"Local\\RavensRecordVideoFrame_{os.getpid()}_{secrets.token_hex(8)}"
            try:
                _source = ObsVideoSource(
                    cleaned_obs_host,
                    cleaned_obs_port,
                    cleaned_obs_password,
                    cleaned_obs_source,
                    generated_shm,
                )
            except OSError as e:
                logger.log(f"[OBS ソース] 共有メモリを用意できません: {e!r}")
                return None
            _active_shm = generated_shm
            return generated_shm

        if cleaned_name is None and index is None:
            return None

        if had_device_source:
            # 排他ロック型 UVC デバイスのドライバ解放を少し待ってから再オープンする
            time.sleep(0.2)

        generated_shm = f"Local\\RavensRecordVideoFrame_{os.getpid()}_{secrets.token_hex(8)}"
        try:
            _source = VideoDeviceSource(cleaned_name, index, generated_shm)
        except OSError as e:
            # 共有メモリを作れない（メモリ不足など）: 映像デバイス監視なしで起動を続ける
            logger.log(f"[映像デバイス] 共有メモリを用意できません: {e!r}")
            return None
        _active_shm = generated_shm
        return generated_shm


def is_active() -> bool:
    with _state_lock:
        return _source is not None or _reader is not None


def is_available() -> bool:
    with _state_lock:
        src, rdr = _source, _reader
    if src is not None:
        return src.is_available()
    if rdr is not None:
        return rdr.is_fresh()
    return False


def grab_frame() -> Optional[np.ndarray]:
    from ravens_record_core.system import perf
    return perf.measure("device", _grab_frame)


def _grab_frame() -> Optional[np.ndarray]:
    with _state_lock:
        src, rdr = _source, _reader
    if src is not None:
        return src.grab()
    if rdr is not None:
        return rdr.read()
    return None


def current_shm_name() -> Optional[str]:
    with _state_lock:
        return _active_shm


def stop() -> None:
    global _source, _reader, _active_shm
    with _state_lock:
        src, rdr = _source, _reader
        _source = None
        _reader = None
        _active_shm = None
    if src is not None:
        src.stop()
    if rdr is not None:
        rdr.close()
