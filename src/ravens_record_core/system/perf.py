"""監視負荷。回数と経過時間だけを集計し、画像・文字列を保持しない。"""

import mmap
import os
import struct
import threading
import time
import uuid

TEST = os.getenv("RRC_PERF_TEST", "")
INTERVAL = 300
CATEGORIES = ("dxgi", "printwindow", "gdi", "mss", "device", "mode", "status")
_ROW = struct.Struct("<QddQ")  # 呼び出し回数、合計秒、最大秒、制限で省いた回数
_SIZE = _ROW.size * len(CATEGORIES)
_ENV = "RRC_PERF_COUNTERS"


class Counters:
    def __init__(self):
        self.name = None
        self.data = bytearray(_SIZE)
        self.lock = threading.Lock()
        if os.name == "nt":
            # ロード・スコア監視の子も同じ小さな領域に加算。記録やディスクへの書き込みは親だけ。
            try:
                import win32event
                name = os.environ.get(_ENV) or "rr-perf-" + uuid.uuid4().hex
                mutex = win32event.CreateMutex(None, False, name + "-lock")
                self.data = mmap.mmap(-1, _SIZE, tagname=name)
                self.name = name
                self._mutex = mutex
                self._event = win32event
            except (ImportError, OSError, ValueError):
                pass  # 共有できない環境はプロセス内だけ集計

    def _acquire(self):
        if not self.name:
            return self.lock.acquire()
        # 子が強制停止された場合もロックを引き継ぐ。計測のために撮影を待たせない。
        return self._event.WaitForSingleObject(self._mutex, 1) in (0, 128)

    def _release(self):
        if self.name:
            self._event.ReleaseMutex(self._mutex)
        else:
            self.lock.release()

    def add(self, kind, elapsed=None):
        if not self._acquire():
            return
        try:
            offset = CATEGORIES.index(kind) * _ROW.size
            count, total, peak, skipped = _ROW.unpack_from(self.data, offset)
            if elapsed is None:
                skipped += 1
            else:
                count += 1
                total += elapsed
                peak = max(peak, elapsed)
            _ROW.pack_into(self.data, offset, count, total, peak, skipped)
        finally:
            self._release()

    def take(self):
        if not self._acquire():
            return None
        try:
            snapshot = self.data[:]
            self.data[:] = bytes(_SIZE)
        finally:
            self._release()
        return dict(zip(CATEGORIES, _ROW.iter_unpack(snapshot)))


counts = Counters()


def measure(kind, fn, *args, **kwargs):
    start = time.perf_counter()
    try:
        return fn(*args, **kwargs)
    finally:
        counts.add(kind, time.perf_counter() - start)


def summary():
    rows = counts.take()
    if rows is None:
        return None
    parts = []
    for kind, (n, total, peak, skipped) in rows.items():
        text = f"{kind}={n}/{total * 1000:.1f}/{peak * 1000:.1f}"
        if kind in ("mode", "status"):
            text += f"/{skipped}"
        parts.append(text)
    return "[負荷 5分] 回数/合計ms/最大ms[/OCR省略] " + " ".join(parts)


class Reporter:
    """ロビー待機などで監視ループが長時間戻らない間も5分ごとに出す。"""

    def __init__(self, log):
        self.log = log
        self._stop = None

    def start(self):
        if self._stop is not None:
            return
        counts.take()
        self._stop = threading.Event()
        threading.Thread(target=self._run, args=(self._stop,), daemon=True, name="rrc-perf").start()

    def _run(self, stop):
        while not stop.wait(INTERVAL):
            line = summary()
            if line:
                self.log(line)

    def stop(self):
        if self._stop is not None:
            self._stop.set()
            self._stop = None


class IdleOcrGate:
    """待機中に形で読めなかったときの再試行。監視本体と画面の見張りで共有する。"""

    def __init__(self, kind):
        self.kind = kind
        self._last = None
        self._unlimited = False
        self._lock = threading.Lock()

    def allow(self, likely=False):
        with self._lock:
            now = time.monotonic()
            if (TEST != "ocr_always" and not self._unlimited and not likely
                    and self._last is not None and now - self._last < 3.0):
                counts.add(self.kind)
                return False
            self._last = now
            return True

    def unlimit(self):
        with self._lock:
            self._unlimited = True
