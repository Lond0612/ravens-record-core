"""映像デバイス入力（ベータ）の共有メモリ受け渡し・デバイス名解決・Config 引き継ぎテスト。"""

import os
import time

import numpy as np

from ravens_record_core.config import Config
from ravens_record_core.monitor import base as monitor_base
from ravens_record_core.system import videodevice


def test_resolve_device_index_by_name_and_fallback():
    devices = [
        {"index": 0, "name": "Integrated Webcam"},
        {"index": 1, "name": "OBS Virtual Camera"},
        {"index": 2, "name": "Game Capture HD60 X"},
    ]
    assert videodevice.resolve_device_index("OBS Virtual Camera", 0, devices=devices) == 1
    assert videodevice.resolve_device_index("obs virtual", 0, devices=devices) == 1
    assert videodevice.resolve_device_index("HD60", 0, devices=devices) == 2
    # 列挙に成功して該当名が無ければ、別デバイス誤接続防止のため None を返す
    assert videodevice.resolve_device_index("Unknown Device", 2, devices=devices) is None
    # 列挙が空（取得失敗）のときだけフォールバック番号を使う
    assert videodevice.resolve_device_index("Unknown Device", 2, devices=[]) == 2
    assert videodevice.resolve_device_index(None, 1, devices=devices) == 1


def test_shm_writer_and_reader_roundtrip_and_downscale():
    shm_name = f"Local\\RavensRecordVideoTest_{os.getpid()}_{int(time.time() * 1000)}"
    writer = videodevice.ShmFrameWriter(shm_name)
    reader = videodevice.ShmFrameReader(shm_name)
    try:
        frame = np.full((720, 1280, 3), 42, dtype=np.uint8)
        frame[10, 20] = (10, 20, 30)
        writer.write(frame)
        got = reader.read(max_age_sec=5.0)
        assert got is not None
        assert got.shape == (720, 1280, 3)
        assert tuple(got[10, 20]) == (10, 20, 30)

        # 4K 入力は共有メモリ上限（1920x1080）へ比率維持で自動縮小される
        big = np.zeros((2160, 3840, 3), dtype=np.uint8)
        writer.write(big)
        got_big = reader.read(max_age_sec=5.0)
        assert got_big is not None
        assert got_big.shape == (1080, 1920, 3)

        # 古いタイムスタンプは stale として None を返す
        writer.write(frame, ts_ms=int((time.time() - 30.0) * 1000))
        assert reader.read(max_age_sec=5.0) is None
    finally:
        reader.close()
        writer.close()


def _shm_name(tag: str) -> str:
    return f"Local\\RavensRecordVideoTest_{tag}_{os.getpid()}_{time.monotonic_ns()}"


def test_shm_reader_rejects_torn_and_invalid_headers():
    shm_name = _shm_name("torn")
    writer = videodevice.ShmFrameWriter(shm_name)
    reader = videodevice.ShmFrameReader(shm_name)
    try:
        # まだ何も書いていない（seq == 0）
        assert reader.read() is None
        assert reader.is_fresh() is False

        writer.write(np.full((90, 160, 3), 7, dtype=np.uint8))
        assert reader.is_fresh() is True

        # 書き込み中（seq が奇数）のままなら、読まない
        hdr = videodevice._SHM_HEADER
        magic, seq, w, h, ts, _ = hdr.unpack(writer._shm[:hdr.size])
        writer._shm[:hdr.size] = hdr.pack(magic, seq + 1, w, h, ts, 0)
        assert reader.read() is None

        # 共有メモリの上限を超える大きさが書かれていても、範囲外を読まない
        writer._shm[:hdr.size] = hdr.pack(magic, seq + 2, 4000, 3000, ts, 0)
        assert reader.read() is None
        assert reader.is_fresh() is False

        # 違う magic は無視する
        writer._shm[:hdr.size] = hdr.pack(b"XXXX", seq + 2, w, h, ts, 0)
        assert reader.read() is None
    finally:
        reader.close()
        writer.close()


def test_shm_writer_ignores_non_bgr_frames():
    shm_name = _shm_name("gray")
    writer = videodevice.ShmFrameWriter(shm_name)
    reader = videodevice.ShmFrameReader(shm_name)
    try:
        writer.write(np.zeros((10, 10), dtype=np.uint8))          # グレースケール
        writer.write(np.zeros((10, 10, 4), dtype=np.uint8))       # BGRA
        writer.write(np.zeros((10, 10, 3), dtype=np.float32))     # uint8 以外
        assert reader.read() is None
        # 非連続な配列（スライス）でも正しく写る
        base = np.arange(20 * 30 * 3, dtype=np.uint8).reshape((20, 30, 3))
        writer.write(base[:, ::2])
        got = reader.read()
        assert got is not None
        assert np.array_equal(got, base[:, ::2])
    finally:
        reader.close()
        writer.close()


def test_reader_close_after_read_does_not_leak_exports():
    shm_name = _shm_name("close")
    writer = videodevice.ShmFrameWriter(shm_name)
    reader = videodevice.ShmFrameReader(shm_name)
    try:
        writer.write(np.full((4, 4, 3), 1, dtype=np.uint8))
        got = reader.read()
        assert got is not None
    finally:
        reader.close()  # 読んだ配列が mmap を参照していると BufferError になる
        writer.close()
    assert reader._shm is None
    got[0, 0] = (9, 9, 9)  # 返した配列はコピー（共有メモリを閉じても使える）


def test_module_reader_mode_and_stop(monkeypatch):
    shm_name = _shm_name("module")
    writer = videodevice.ShmFrameWriter(shm_name)
    try:
        assert videodevice.configure(shm_name=shm_name) == shm_name
        assert videodevice.is_active() is True
        assert videodevice.is_available() is False
        writer.write(np.full((36, 64, 3), 5, dtype=np.uint8))
        assert videodevice.is_available() is True
        frame = videodevice.grab_frame()
        assert frame is not None and frame.shape == (36, 64, 3)
    finally:
        videodevice.stop()
        writer.close()
    assert videodevice.is_active() is False
    assert videodevice.grab_frame() is None
    assert videodevice.configure() is None  # 何も指定しなければ無効のまま


def test_resolve_device_index_prefers_exact_match_and_ignores_blank():
    devices = [
        {"index": 0, "name": "OBS Virtual Camera 2"},
        {"index": 1, "name": "OBS Virtual Camera"},
    ]
    assert videodevice.resolve_device_index("OBS Virtual Camera", None, devices=devices) == 1
    assert videodevice.resolve_device_index("   ", 3, devices=devices) == 3
    assert videodevice.resolve_device_index("nothing", None, devices=devices) is None


def test_config_ignores_bad_device_index_env():
    restored = Config.from_env(environ={"RRC_VIDEO_DEVICE_INDEX": "abc"})
    assert restored.video_device_index is None


def test_config_video_device_env_roundtrip():
    cfg = Config(
        video_device_name="OBS Virtual Camera",
        video_device_index=1,
        video_frame_shm="Local\\TestShm",
    )
    env = cfg.to_env()
    assert env["RRC_VIDEO_DEVICE_NAME"] == "OBS Virtual Camera"
    assert env["RRC_VIDEO_DEVICE_INDEX"] == "1"
    assert env["RRC_VIDEO_FRAME_SHM"] == "Local\\TestShm"

    restored = Config.from_env(environ=env)
    assert restored.video_device_name == "OBS Virtual Camera"
    assert restored.video_device_index == 1
    assert restored.video_frame_shm == "Local\\TestShm"


def test_is_process_running_uses_videodevice_when_active(monkeypatch):
    monkeypatch.setattr(videodevice, "is_active", lambda: True)
    monkeypatch.setattr(videodevice, "is_available", lambda: True)
    assert monitor_base.is_process_running("armoredcore6.exe") is True

    monkeypatch.setattr(videodevice, "is_available", lambda: False)
    assert monitor_base.is_process_running("armoredcore6.exe") is False


def test_backend_candidates_restricts_msmf_when_disallowed():
    restricted = [name for name, _ in videodevice._backend_candidates(allow_msmf=False)]
    assert "msmf" not in restricted
    assert "dshow" in restricted or restricted == ["any"]


def test_configure_generates_randomized_shm_name(monkeypatch):
    seen: list[str] = []

    class DummySource:
        def __init__(self, name, idx, shm_name):
            self.device_name = name
            self.device_index = idx
            seen.append(shm_name)

        def stop(self):
            pass

    monkeypatch.setattr(videodevice, "VideoDeviceSource", DummySource)
    try:
        n1 = videodevice.configure(name="OBS Virtual Camera", index=0)
        videodevice.stop()
        n2 = videodevice.configure(name="OBS Virtual Camera", index=0)
        assert n1 is not None and n2 is not None
        assert n1 != n2
        assert n1.startswith("Local\\RavensRecordVideoFrame_")
        assert len(n1.rsplit("_", 1)[-1]) == 16
    finally:
        videodevice.stop()


def test_configure_reuses_same_device_without_reopening(monkeypatch):
    created = 0
    stopped = 0

    class DummySource:
        def __init__(self, name, idx, shm_name):
            nonlocal created
            created += 1
            self.device_name = name
            self.device_index = idx
            self.shm_name = shm_name

        def stop(self):
            nonlocal stopped
            stopped += 1

    monkeypatch.setattr(videodevice, "VideoDeviceSource", DummySource)
    monkeypatch.setattr(videodevice.time, "sleep", lambda _s: None)
    try:
        shm1 = videodevice.configure(name="OBS Virtual Camera", index=1)
        shm2 = videodevice.configure(name="OBS Virtual Camera", index=1)
        assert shm1 == shm2
        assert created == 1
        assert stopped == 0

        # デバイスが変わったときだけ作り直す
        shm3 = videodevice.configure(name="UGREEN 25773", index=0)
        assert shm3 != shm1
        assert created == 2
        assert stopped == 1
    finally:
        videodevice.stop()


def test_open_capture_falls_back_to_mjpg_and_warms_up(monkeypatch):
    import cv2

    mjpg_fourcc = cv2.VideoWriter_fourcc(*"MJPG")
    frame = np.full((720, 1280, 3), 128, dtype=np.uint8)

    class DummyCap:
        def __init__(self, _idx, _flag):
            self.fourcc = None
            self.reads = 0

        def isOpened(self):
            return True

        def set(self, prop, value):
            if prop == cv2.CAP_PROP_FOURCC:
                self.fourcc = value
                self.reads = 0
            return True

        def read(self):
            self.reads += 1
            # デフォルト形式では失敗し続け、MJPG へ切り替えた後 2 フレーム目で成功する
            if self.fourcc == mjpg_fourcc and self.reads >= 2:
                return True, frame
            return False, None

        def release(self):
            pass

    monkeypatch.setattr(videodevice.cv2, "VideoCapture", DummyCap)
    monkeypatch.setattr(videodevice, "list_video_devices", lambda: [{"index": 1, "name": "UGREEN 25773"}])

    src = videodevice.VideoDeviceSource.__new__(videodevice.VideoDeviceSource)
    src.device_name = "UGREEN 25773"
    src.device_index = 0
    src._lock = videodevice.threading.Lock()
    src._stop = videodevice.threading.Event()
    src._frame = None
    src._frame_at = 0.0
    src._backend = None
    src._resolved_index = None
    src._resolution = None
    src._writer = type("W", (), {"write": lambda self, _f: None})()

    cap, bname, idx = src._open_capture()
    assert cap is not None
    assert idx == 1
    assert cap.fourcc == mjpg_fourcc
    assert src._resolution == (1280, 720)
