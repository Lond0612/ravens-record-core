"""
ゲームの画面の撮影（ロード画面の監視プロセス用。フルスクリーン・ボーダーレス・ウィンドウのどれでも撮れるように）

撮影の方式（上から順に試し、撮れない・真っ黒のままなら次へ切り替える）
  1. dxgi        … DXGI Desktop Duplication。画面に表示されている内容を GPU から直接読む。
                   フルスクリーン（排他を含む）でも撮れる。ゲームが手前にあるときだけ使う（隠れていると、手前の別の窓が写るため）。
  2. printwindow … PrintWindow（クライアント領域だけ）。ゲームが裏に回っていても撮れる。
                   フルスクリーンでは真っ黒・古い画面になることがある。
  3. gdi         … 画面のコピー（mss）。ゲームが手前にあるときだけ。

座標は、画面の拡大率（DPI）の影響を受けない実際の画素で扱う（enable_dpi_awareness() を最初に呼ぶ）。
"""

import ctypes
import math
import threading
import time
import uuid
from ctypes import POINTER, Structure, byref, c_int64, c_long, c_uint, c_void_p, wintypes
from dataclasses import dataclass
from typing import Optional

import cv2
import numpy as np

from ravens_record_core.system import perf
from ravens_record_core.system.win32_compat import WINFUNCTYPE, win32con, win32gui, win32ui, win_dll

user32 = win_dll("user32", use_last_error=True)
_shell32 = None  # _fullscreen_app_running で初めて使うときに読み込み、あとは使い回す


def enable_dpi_awareness() -> None:
    """このプロセスを「モニターごとの DPI 対応」にする（座標・撮影の大きさを実際の画素にそろえる）。"""
    try:
        user32.SetProcessDpiAwarenessContext(c_void_p(-4))  # PER_MONITOR_AWARE_V2
        return
    except Exception:
        pass  # 古い Windows には無い API。下の別の方法を試す
    try:
        ctypes.WinDLL("shcore").SetProcessDpiAwareness(2)
    except Exception:
        pass  # どちらも使えなければ、DPI 対応なしで続ける（撮影はできる）


# ---------------------------------------------------------------------------
# ウィンドウの状態（画面モードの判定）
# ---------------------------------------------------------------------------

class _MONITORINFO(Structure):
    _fields_ = [("cbSize", wintypes.DWORD), ("rcMonitor", wintypes.RECT), ("rcWork", wintypes.RECT), ("dwFlags", wintypes.DWORD)]


@dataclass
class WindowState:
    hwnd: int
    client: tuple          # クライアント領域（画面の座標。left, top, right, bottom）
    monitor: int           # HMONITOR
    monitor_rect: tuple    # モニターの範囲（画面の座標）
    foreground: bool       # 手前にあるか
    minimized: bool
    mode: str              # fullscreen / borderless / windowed

    @property
    def width(self) -> int:
        return self.client[2] - self.client[0]

    @property
    def height(self) -> int:
        return self.client[3] - self.client[1]


def _fullscreen_app_running() -> bool:
    """Windows が「全画面の Direct3D のアプリが動いている」とみなしているか（排他フルスクリーンの目安）"""
    global _shell32
    try:
        if _shell32 is None:
            _shell32 = ctypes.WinDLL("shell32")
        state = c_uint(0)
        if _shell32.SHQueryUserNotificationState(byref(state)) == 0:
            return state.value == 3  # QUNS_RUNNING_D3D_FULL_SCREEN
    except Exception:
        pass  # 分からなければ、下の「全画面ではない」とみなす
    return False


def client_off_monitor(st: "WindowState") -> bool:
    """クライアント領域が、モニターの範囲からはみ出しているか"""
    c, m = st.client, st.monitor_rect
    return c[0] < m[0] or c[1] < m[1] or c[2] > m[2] or c[3] > m[3]


def window_state(hwnd) -> Optional[WindowState]:
    try:
        minimized = bool(win32gui.IsIconic(hwnd))
        l, t, r, b = win32gui.GetClientRect(hwnd)
        sl, st = win32gui.ClientToScreen(hwnd, (l, t))
        client = (sl, st, sl + (r - l), st + (b - t))
        hmon = user32.MonitorFromWindow(wintypes.HWND(hwnd), 2)  # MONITOR_DEFAULTTONEAREST
        info = _MONITORINFO()
        info.cbSize = ctypes.sizeof(_MONITORINFO)
        user32.GetMonitorInfoW(c_void_p(hmon), byref(info))
        m = info.rcMonitor
        mon_rect = (m.left, m.top, m.right, m.bottom)
        foreground = win32gui.GetForegroundWindow() == hwnd
    except Exception:
        return None  # ウィンドウが閉じた直後などで失敗する（撮れなかった扱い）
    covers = client == mon_rect
    has_caption = bool(win32gui.GetWindowLong(hwnd, win32con.GWL_STYLE) & win32con.WS_CAPTION) and not covers
    if covers and foreground and _fullscreen_app_running():
        mode = "fullscreen"
    elif covers or not has_caption:
        mode = "borderless"
    else:
        mode = "windowed"
    return WindowState(hwnd, client, int(hmon or 0), mon_rect, foreground, minimized, mode)


# ---------------------------------------------------------------------------
# 1. DXGI Desktop Duplication（ctypes で COM を直接呼ぶ）
# ---------------------------------------------------------------------------

class _GUID(Structure):
    _fields_ = [("Data1", ctypes.c_uint32), ("Data2", ctypes.c_uint16), ("Data3", ctypes.c_uint16), ("Data4", ctypes.c_ubyte * 8)]


def _iid(text: str) -> _GUID:
    return _GUID.from_buffer_copy(uuid.UUID(text).bytes_le)


IID_IDXGIFactory1 = _iid("770aae78-f26f-4dba-a829-253c83d1b387")
IID_IDXGIOutput1 = _iid("00cddea8-939b-4b83-a340-a685226666cc")
IID_ID3D11Texture2D = _iid("6f15aaf2-d208-4e89-9ab4-489535d34f9c")

DXGI_ERROR_NOT_FOUND = 0x887A0002
DXGI_ERROR_ACCESS_LOST = 0x887A0026
DXGI_ERROR_WAIT_TIMEOUT = 0x887A0027
DXGI_FORMAT_B8G8R8A8_UNORM = 87


class _DXGI_OUTPUT_DESC(Structure):
    _fields_ = [("DeviceName", ctypes.c_wchar * 32), ("DesktopCoordinates", wintypes.RECT),
                ("AttachedToDesktop", wintypes.BOOL), ("Rotation", c_uint), ("Monitor", c_void_p)]


class _POINTER_POSITION(Structure):
    _fields_ = [("Position", wintypes.POINT), ("Visible", wintypes.BOOL)]


class _FRAME_INFO(Structure):
    _fields_ = [("LastPresentTime", c_int64), ("LastMouseUpdateTime", c_int64), ("AccumulatedFrames", c_uint),
                ("RectsCoalesced", wintypes.BOOL), ("ProtectedContentMaskedOut", wintypes.BOOL),
                ("PointerPosition", _POINTER_POSITION), ("TotalMetadataBufferSize", c_uint),
                ("PointerShapeBufferSize", c_uint)]


class _TEXTURE2D_DESC(Structure):
    _fields_ = [("Width", c_uint), ("Height", c_uint), ("MipLevels", c_uint), ("ArraySize", c_uint),
                ("Format", c_uint), ("SampleCount", c_uint), ("SampleQuality", c_uint), ("Usage", c_uint),
                ("BindFlags", c_uint), ("CPUAccessFlags", c_uint), ("MiscFlags", c_uint)]


class _BOX(Structure):
    _fields_ = [("left", c_uint), ("top", c_uint), ("front", c_uint), ("right", c_uint), ("bottom", c_uint), ("back", c_uint)]


class _MAPPED(Structure):
    _fields_ = [("pData", c_void_p), ("RowPitch", c_uint), ("DepthPitch", c_uint)]


class DxgiError(Exception):
    def __init__(self, what: str, hr: int):
        super().__init__(f"{what} に失敗しました (0x{hr & 0xFFFFFFFF:08X})")
        self.hr = hr & 0xFFFFFFFF


def _com(ptr, index: int, *argtypes, restype=c_long):
    """COM のメソッド（vtable の index 番目）を呼べる関数にする（開くときなど、まれに呼ぶもの用）"""
    vtbl = ctypes.cast(ptr, POINTER(POINTER(c_void_p)))[0]
    fn = WINFUNCTYPE(restype, c_void_p, *argtypes)(vtbl[index])
    return lambda *args: fn(ptr, *args)


# 撮影のたびに呼ぶ COM のメソッドの型（毎回 WINFUNCTYPE を作らないよう、ここで 1 度だけ作る）。1 つ目の引数は this
_FN_RELEASE = WINFUNCTYPE(c_uint, c_void_p)                                                  # IUnknown::Release (2)
_FN_QUERY_INTERFACE = WINFUNCTYPE(c_long, c_void_p, POINTER(_GUID), POINTER(c_void_p))       # IUnknown::QueryInterface (0)
_FN_ACQUIRE_NEXT_FRAME = WINFUNCTYPE(c_long, c_void_p, c_uint, POINTER(_FRAME_INFO), POINTER(c_void_p))  # IDXGIOutputDuplication (8)
_FN_RELEASE_FRAME = WINFUNCTYPE(c_long, c_void_p)                                            # IDXGIOutputDuplication (14)
_FN_TEXTURE_GET_DESC = WINFUNCTYPE(None, c_void_p, POINTER(_TEXTURE2D_DESC))                 # ID3D11Texture2D::GetDesc (10)
_FN_COPY_SUBRESOURCE_REGION = WINFUNCTYPE(None, c_void_p, c_void_p, c_uint, c_uint, c_uint, c_uint, c_void_p, c_uint,
                                          POINTER(_BOX))                                     # ID3D11DeviceContext (46)
_FN_MAP = WINFUNCTYPE(c_long, c_void_p, c_void_p, c_uint, c_uint, c_uint, POINTER(_MAPPED))  # ID3D11DeviceContext (14)
_FN_UNMAP = WINFUNCTYPE(None, c_void_p, c_void_p, c_uint)                                    # ID3D11DeviceContext (15)


def _method(ptr, index: int, proto):
    """COM のメソッド（vtable の index 番目）を、型 proto の関数として返す（呼ぶときは 1 つ目の引数に ptr を渡す）"""
    vtbl = ctypes.cast(ptr, POINTER(POINTER(c_void_p)))[0]
    return proto(vtbl[index])


def _ok(hr: int, what: str) -> None:
    if hr < 0:
        raise DxgiError(what, hr)


def _release(ptr) -> None:
    if ptr:
        try:
            _method(ptr, 2, _FN_RELEASE)(ptr)
        except Exception:
            pass  # 解放の失敗は、後始末の途中なので無視する


class DesktopDuplication:
    """1 台のモニターの表示内容を、DXGI Desktop Duplication で読む。"""

    _MAX_CACHE = 2

    def __init__(self, hmonitor: int):
        self.hmonitor = hmonitor
        self.device = self.context = self.dupl = None
        self._stagings: dict[tuple[int, int, int], c_void_p] = {}
        self.origin = (0, 0)
        self.size = (0, 0)
        self._last_frames: dict[tuple[int, int, int, int], np.ndarray] = {}
        self.reopened = 0
        self._bind_none()
        self._open()

    def _bind_none(self) -> None:
        # 撮影のたびに呼ぶメソッド（_open で dupl・context から取り出して覚える。close で忘れる）
        self._acquire_next_frame = self._release_frame = None
        self._copy_subresource_region = self._map = self._unmap = None

    def _bind(self) -> None:
        self._acquire_next_frame = _method(self.dupl, 8, _FN_ACQUIRE_NEXT_FRAME)
        self._release_frame = _method(self.dupl, 14, _FN_RELEASE_FRAME)
        self._copy_subresource_region = _method(self.context, 46, _FN_COPY_SUBRESOURCE_REGION)
        self._map = _method(self.context, 14, _FN_MAP)
        self._unmap = _method(self.context, 15, _FN_UNMAP)

    def _open(self) -> None:
        dxgi = ctypes.WinDLL("dxgi")
        d3d11 = ctypes.WinDLL("d3d11")
        factory = c_void_p()
        _ok(dxgi.CreateDXGIFactory1(byref(IID_IDXGIFactory1), byref(factory)), "CreateDXGIFactory1")
        adapter_ptr = output_ptr = None
        try:
            i = 0
            while adapter_ptr is None:
                adapter = c_void_p()
                hr = _com(factory, 12, c_uint, POINTER(c_void_p))(i, byref(adapter))  # EnumAdapters1
                if (hr & 0xFFFFFFFF) == DXGI_ERROR_NOT_FOUND:
                    break
                _ok(hr, "EnumAdapters1")
                j = 0
                while True:
                    output = c_void_p()
                    hr = _com(adapter, 7, c_uint, POINTER(c_void_p))(j, byref(output))  # EnumOutputs
                    if (hr & 0xFFFFFFFF) == DXGI_ERROR_NOT_FOUND:
                        break
                    _ok(hr, "EnumOutputs")
                    desc = _DXGI_OUTPUT_DESC()
                    _ok(_com(output, 7, POINTER(_DXGI_OUTPUT_DESC))(byref(desc)), "IDXGIOutput::GetDesc")
                    if (desc.Monitor or 0) == self.hmonitor:
                        if desc.Rotation not in (0, 1):
                            _release(output)
                            raise DxgiError("回転したモニターの撮影", 0x80004001)
                        r = desc.DesktopCoordinates
                        self.origin = (r.left, r.top)
                        self.size = (r.right - r.left, r.bottom - r.top)
                        adapter_ptr, output_ptr = adapter, output
                        break
                    _release(output)
                    j += 1
                if adapter_ptr is None:
                    _release(adapter)
                i += 1
            if output_ptr is None:
                raise DxgiError("ゲームのモニターの検索", 0x887A0002)

            device, context, level = c_void_p(), c_void_p(), c_uint()
            # D3D11CreateDevice(adapter, D3D_DRIVER_TYPE_UNKNOWN, NULL, flags, NULL, 0, D3D11_SDK_VERSION, ...)
            _ok(d3d11.D3D11CreateDevice(adapter_ptr, 0, None, 0, None, 0, 7, byref(device), byref(level), byref(context)),
                "D3D11CreateDevice")
            self.device, self.context = device, context
            output1 = c_void_p()
            _ok(_com(output_ptr, 0, POINTER(_GUID), POINTER(c_void_p))(byref(IID_IDXGIOutput1), byref(output1)),
                "QueryInterface(IDXGIOutput1)")
            try:
                dupl = c_void_p()
                _ok(_com(output1, 22, c_void_p, POINTER(c_void_p))(device, byref(dupl)), "DuplicateOutput")
                self.dupl = dupl
                self._bind()
            finally:
                _release(output1)
        finally:
            _release(output_ptr)
            _release(adapter_ptr)
            _release(factory)

    def close(self) -> None:
        self._bind_none()
        for tex in self._stagings.values():
            _release(tex)
        self._stagings.clear()
        self._last_frames.clear()
        for name in ("dupl", "context", "device"):
            _release(getattr(self, name))
            setattr(self, name, None)

    def _get_staging(self, fmt: int, w: int, h: int) -> c_void_p:
        key = (fmt, w, h)
        tex = self._stagings.get(key)
        if tex is not None:
            return tex
        while len(self._stagings) >= self._MAX_CACHE:
            _release(self._stagings.pop(next(iter(self._stagings))))
        desc = _TEXTURE2D_DESC(w, h, 1, 1, fmt, 1, 0, 3, 0, 0x20000, 0)  # USAGE_STAGING, CPU_ACCESS_READ
        tex = c_void_p()
        _ok(_com(self.device, 5, POINTER(_TEXTURE2D_DESC), c_void_p, POINTER(c_void_p))(byref(desc), None, byref(tex)),
            "CreateTexture2D")
        self._stagings[key] = tex
        return tex

    def _cached_frame(self, box_key: tuple[int, int, int, int]) -> Optional[np.ndarray]:
        cached = self._last_frames.get(box_key)
        if cached is not None:
            return cached
        left, top, right, bottom = box_key
        for (l0, t0, r0, b0), frame in self._last_frames.items():
            if l0 <= left and t0 <= top and right <= r0 and bottom <= b0:
                cropped = np.ascontiguousarray(frame[top - t0:bottom - t0, left - l0:right - l0])
                if len(self._last_frames) >= self._MAX_CACHE:
                    self._last_frames.pop(next(iter(self._last_frames)))
                self._last_frames[box_key] = cropped
                return cropped
        return None

    def grab(self, rect: tuple, timeout_ms: int = 30) -> Optional[np.ndarray]:
        """画面の座標の範囲 rect（left, top, right, bottom）を BGR で返す。画面が変わっていなければ前回の画像。"""
        ox, oy = self.origin
        left, top = max(rect[0] - ox, 0), max(rect[1] - oy, 0)
        right, bottom = min(rect[2] - ox, self.size[0]), min(rect[3] - oy, self.size[1])
        if right - left < 16 or bottom - top < 16:
            return None
        box_key = (left, top, right, bottom)

        info = _FRAME_INFO()
        resource = c_void_p()
        hr = self._acquire_next_frame(self.dupl, timeout_ms, byref(info), byref(resource))
        code = hr & 0xFFFFFFFF
        if code == DXGI_ERROR_WAIT_TIMEOUT:
            return self._cached_frame(box_key)  # 前回から表示が変わっていない
        if code == DXGI_ERROR_ACCESS_LOST:
            # 画面モードの切り替え・UAC など。作り直す（作り直した直後は、画面が変わるまで画像がない）
            self.close()
            self._open()
            self.reopened += 1
            return None
        _ok(hr, "AcquireNextFrame")
        if info.LastPresentTime == 0:
            # マウスの動きだけ（画面の中身は更新されていない。作った直後は真っ黒のこともある）。前回の画像のまま
            _release(resource)
            self._release_frame(self.dupl)
            return self._cached_frame(box_key)
        w, h = right - left, bottom - top
        try:
            tex = c_void_p()
            _ok(_method(resource, 0, _FN_QUERY_INTERFACE)(resource, byref(IID_ID3D11Texture2D), byref(tex)),
                "QueryInterface(ID3D11Texture2D)")
            try:
                desc = _TEXTURE2D_DESC()
                _method(tex, 10, _FN_TEXTURE_GET_DESC)(tex, byref(desc))
                if desc.Format != DXGI_FORMAT_B8G8R8A8_UNORM:
                    raise DxgiError(f"画面の形式 {desc.Format} の読み取り", 0x80004001)
                staging = self._get_staging(desc.Format, w, h)
                box = _BOX(left, top, 0, right, bottom, 1)
                # CopySubresourceRegion(dst, 0, 0, 0, 0, src, 0, box)
                self._copy_subresource_region(self.context, staging, 0, 0, 0, 0, tex, 0, byref(box))
            finally:
                _release(tex)
        finally:
            _release(resource)
            self._release_frame(self.dupl)

        mapped = _MAPPED()
        _ok(self._map(self.context, staging, 0, 1, 0, byref(mapped)), "Map")
        try:
            buf = (ctypes.c_ubyte * (mapped.RowPitch * h)).from_address(mapped.pData)
            arr = np.frombuffer(buf, dtype=np.uint8).reshape(h, mapped.RowPitch // 4, 4)[:, :w, :3]
            frame = np.ascontiguousarray(arr)
        finally:
            self._unmap(self.context, staging, 0)
        self._last_frames.clear()
        self._last_frames[box_key] = frame
        return frame


# ---------------------------------------------------------------------------
# 2. PrintWindow（クライアント領域だけ） / 3. 画面のコピー
# ---------------------------------------------------------------------------

PW_CLIENTONLY_RENDERFULLCONTENT = 3


def printwindow_client(hwnd) -> Optional[np.ndarray]:
    l, t, r, b = win32gui.GetClientRect(hwnd)
    w, h = r - l, b - t
    if w <= 0 or h <= 0:
        return None
    hwnd_dc = win32gui.GetWindowDC(hwnd)
    mfc_dc = win32ui.CreateDCFromHandle(hwnd_dc)
    save_dc = mfc_dc.CreateCompatibleDC()
    bitmap = win32ui.CreateBitmap()
    bitmap.CreateCompatibleBitmap(mfc_dc, w, h)
    save_dc.SelectObject(bitmap)
    try:
        if ctypes.windll.user32.PrintWindow(hwnd, save_dc.GetSafeHdc(), PW_CLIENTONLY_RENDERFULLCONTENT) != 1:
            return None
        info = bitmap.GetInfo()
        img = np.frombuffer(bitmap.GetBitmapBits(True), dtype=np.uint8).reshape(info["bmHeight"], info["bmWidth"], 4)
        return cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
    finally:
        win32gui.DeleteObject(bitmap.GetHandle())
        save_dc.DeleteDC()
        mfc_dc.DeleteDC()
        win32gui.ReleaseDC(hwnd, hwnd_dc)


def gdi_grab(rect: tuple) -> Optional[np.ndarray]:
    from mss import mss
    l, t, r, b = rect
    if r - l <= 0 or b - t <= 0:
        return None
    with mss() as sct:
        shot = sct.grab({"left": l, "top": t, "width": r - l, "height": b - t})
    return cv2.cvtColor(np.array(shot), cv2.COLOR_BGRA2BGR)


# ---------------------------------------------------------------------------
# 方式の選択・切り替え
# ---------------------------------------------------------------------------

# この秒数、真っ黒のままなら、別の方式でも撮って比べる（暗転は 1〜2 秒なので、それより長く）
BLACK_PROBE_SEC = 4.0
# 真っ黒とみなす明るさ（最大値）
BLACK_MAX = 8
# 失敗した方式を、もう一度試すまでの秒数
RETRY_SEC = 20.0
# 方式が変わったとログに出すのは、新しい方式がこの回数続いたとき
STABLE_FRAMES = 5
# PrintWindow の画像がこの秒数まったく変わらなければ、撮影が止まっている可能性としてログに残す
STALE_WARN_SEC = 15.0


def _is_black(img: np.ndarray) -> bool:
    return img is None or int(img[::8, ::8].max()) <= BLACK_MAX


class FrameSource:
    """ゲームのクライアント領域を撮る。方式は自動で選び、撮れない・真っ黒のままなら切り替える。"""

    def __init__(self, log=None, label: str = "[ロード画面監視]"):
        self._log = log or (lambda m: None)
        self._label = label
        self._last_sig: Optional[bytes] = None
        self._same_since: Optional[float] = None
        self._stale_warned = False
        self._dxgi: Optional[DesktopDuplication] = None
        self._disabled_until: dict[str, float] = {}
        self._black_since: Optional[float] = None
        self.backend: Optional[str] = None   # いま主に使っている方式
        self.last_state: Optional[WindowState] = None
        self.switches = 0
        self._candidate: Optional[str] = None
        self._streak = 0
        self._dxgi_reopened = 0
        self.last_dxgi_use = 0.0        # 最後に DXGI で撮った時刻（本体の撮影は、使わない時間が続いたら閉じる）

    def close(self) -> None:
        if self._dxgi is not None:
            self._dxgi_reopened += self._dxgi.reopened
            self._dxgi.close()
            self._dxgi = None

    def _disable(self, name: str, reason: str) -> None:
        self._disabled_until[name] = time.monotonic() + RETRY_SEC
        note_capture_failure(name, reason)
        self._log(f"{self._label} 撮影方式 {name} を一時的に使いません: {reason}")
        if name == "dxgi":
            self.close()

    def _order(self, st: WindowState) -> list[str]:
        if st.foreground and not client_off_monitor(st):
            return ["dxgi", "printwindow", "gdi"]
        # ウィンドウが画面からはみ出している（画面より大きいウィンドウ表示など）: 画面から切り出すと端が欠けて、
        # 画面の割合がずれる（試合中の表示を読めない）ので、ウィンドウそのものを撮る
        # 裏に回っている: 画面に見えているのは別の窓なので、ウィンドウそのものを撮る方式だけ
        return ["printwindow"]

    def _grab_with(self, name: str, st: WindowState, subrect: Optional[tuple[int, int, int, int]] = None) -> Optional[np.ndarray]:
        if name == "dxgi":
            if self._dxgi is None or self._dxgi.hmonitor != st.monitor:
                self.close()
                self._dxgi = DesktopDuplication(st.monitor)
            self.last_dxgi_use = time.monotonic()
            rect = st.client
            if subrect is not None:
                x0, y0, x1, y1 = subrect
                if 0 <= x0 < x1 <= st.width and 0 <= y0 < y1 <= st.height:
                    cl, ct = st.client[0], st.client[1]
                    rect = (cl + x0, ct + y0, cl + x1, ct + y1)
            return self._dxgi.grab(rect)
        if name == "printwindow":
            return printwindow_client(st.hwnd)
        return gdi_grab(st.client)

    def grab(self, hwnd, subrect: Optional[tuple[int, int, int, int]] = None) -> Optional[np.ndarray]:
        st = window_state(hwnd)
        self.last_state = st
        if st is None or st.minimized or st.width <= 0 or st.height <= 0:
            return None
        now = time.monotonic()
        candidates = [n for n in self._order(st) if self._disabled_until.get(n, 0) <= now]
        for name in candidates:
            try:
                if subrect is None:
                    img = perf.measure(name, self._grab_with, name, st)
                else:
                    img = perf.measure(name, self._grab_with, name, st, subrect)
            except Exception as e:
                self._disable(name, repr(e))
                continue
            if img is None:
                continue  # この回は撮れなかった（DXGI で画面が変わっていない等）。次の方式で撮る
            self._note_backend(name, st)
            if subrect is None:
                self._check_black(name, st, img, candidates)
            self._check_stale(name, st, img)
            return img
        return None

    def _check_stale(self, name: str, st: WindowState, img: np.ndarray) -> None:
        """PrintWindow の画像が長く変わらない（Windows がウィンドウの中身を更新していない）ときに、ログに残す（調査用）。
        AC6 はロビーでも背景が動くため、まったく同じ画像が続くのは、撮影が止まっている可能性が高い"""
        if name != "printwindow":
            self._same_since, self._last_sig = None, None
            return
        sig = img[::16, ::16].tobytes()
        now = time.monotonic()
        if sig != self._last_sig:
            self._last_sig, self._same_since, self._stale_warned = sig, now, False
            return
        if not self._stale_warned and self._same_since is not None and now - self._same_since >= STALE_WARN_SEC:
            self._stale_warned = True
            self._log(f"{self._label} [警告] PrintWindow の画像が{STALE_WARN_SEC:.0f}秒以上変わっていません"
                      f"（撮影が止まっている可能性。画面モード={st.mode}、手前={'はい' if st.foreground else 'いいえ'}）")

    def _note_backend(self, name: str, st: WindowState) -> None:
        """使った方式を記録する。ログは、同じ方式が STABLE_FRAMES 回続いて変わったときだけ（1 回だけの代わりは出さない）"""
        if name == self.backend:
            return
        self._streak = self._streak + 1 if name == self._candidate else 1
        self._candidate = name
        if self.backend is not None and self._streak < STABLE_FRAMES:
            return
        if self.backend is not None:
            self.switches += 1
        self._log(f"{self._label} 撮影方式: {name}（画面モード={st.mode}, {st.width}x{st.height}, "
                  f"手前={'はい' if st.foreground else 'いいえ'}）")
        self.backend = name
        self._black_since = None

    @property
    def dxgi_reopened(self) -> int:
        return self._dxgi_reopened + (self._dxgi.reopened if self._dxgi is not None else 0)

    def _check_black(self, name: str, st: WindowState, img: np.ndarray, candidates: list[str]) -> None:
        """真っ黒が長く続くときは、ほかの方式で撮って比べ、そちらに中身があれば切り替える"""
        now = time.monotonic()
        if not _is_black(img):
            self._black_since = None
            return
        if self._black_since is None:
            self._black_since = now
            return
        if now - self._black_since < BLACK_PROBE_SEC:
            return
        self._black_since = now
        for other in candidates:
            if other == name:
                continue
            try:
                probe = self._grab_with(other, st)
            except Exception:
                continue  # ほかの撮り方が失敗したら、その撮り方は候補から外すだけ
            if not _is_black(probe):
                self._disable(name, f"真っ黒のままでした（{other} では写っています）")
                return


# ---------------------------------------------------------------------------
# 本体（main.py のプロセス）の撮影: モード・対戦状態・ロード監視などの読み取りで共有する
# ---------------------------------------------------------------------------
# 以前は PrintWindow だけで撮っていた。ゲームの描画方式によっては、Windows がウィンドウの中身を更新しなくなり、
# PrintWindow が古い画面を返し続ける（2026-10-12: 試合の開始から終わりまで、ロビーの画面を読み続けて記録されなかった）。
# ゲームが手前にあるときは、画面に表示されている内容を読む DXGI を使う（FrameSource と同じ選び方）。
# 画面の見張りのスレッドと本体のスレッドの両方から呼ばれるため、ロックで 1 つずつ撮る。

_shared_lock = threading.Lock()
_shared_source: Optional[FrameSource] = None
_idle_watch_started = False

# DXGI（Desktop Duplication）を開いている間は、フルスクリーンのゲームの表示が、デスクトップの合成を通されることがある。
# 高いリフレッシュレート（240Hz など）のモニターでカクつく原因になりうるため（2026-11 の報告）、本体の撮影で
# DXGI をこの秒数使わなかったら閉じる（AC6 を閉じた・最小化した・裏に回したあとまで、開いたままにしない）
DXGI_IDLE_CLOSE_SEC = 30.0


def _close_idle_dxgi() -> None:
    while True:
        time.sleep(5.0)
        with _shared_lock:
            src = _shared_source
            if src is not None and src._dxgi is not None and time.monotonic() - src.last_dxgi_use >= DXGI_IDLE_CLOSE_SEC:
                src.close()


# 撮影の失敗の回数と最後の理由（方式ごと。このプロセスの分だけ。調査用）
capture_failures: dict = {}


def note_capture_failure(name: str, reason: str) -> None:
    item = capture_failures.setdefault(name, {"count": 0, "last": None})
    item["count"] += 1
    item["last"] = str(reason)[:200]


def grab_client(hwnd, subrect: Optional[tuple[int, int, int, int]] = None) -> Optional[np.ndarray]:
    """ゲームのクライアント領域を BGR で返す（撮れなければ None）。subrect 指定時は DXGI のみ部分取得を試みる。"""
    global _shared_source, _idle_watch_started
    with _shared_lock:
        if _shared_source is None:
            from ravens_record_core import logger
            _shared_source = FrameSource(log=logger.log, label="[撮影]")
        if not _idle_watch_started:
            _idle_watch_started = True
            threading.Thread(target=_close_idle_dxgi, name="rrc-dxgi-idle", daemon=True).start()
        try:
            if subrect is None:
                return _shared_source.grab(hwnd)
            return _shared_source.grab(hwnd, subrect=subrect)
        except PermissionError:
            # ロック画面などで撮影を拒否されたときは、監視を止めず次のフレームを待つ。
            return None


def monitor_fallback_allowed(hwnd) -> bool:
    """ゲームのウィンドウを撮れなかったとき、モニター全体を撮って代わりにしてよいか。
    ゲームのウィンドウがいちばん手前にあるときだけ（モニターに写っているのがゲームの画面のとき）。
    ゲームが見つからない・裏にある・最小化中にモニターを撮ると、手前の別のアプリ（ブラウザ・音楽アプリなど）を読んでしまう（2026-11）"""
    if hwnd is None:
        return False
    try:
        return (not win32gui.IsIconic(hwnd)) and win32gui.GetForegroundWindow() == hwnd
    except Exception:
        return False  # ウィンドウが閉じた直後などで失敗する（モニターを撮らない側に倒す）


# ---------------------------------------------------------------------------
# 16:9 以外の画面（黒い帯）
# ---------------------------------------------------------------------------
# AC6 の画面は 16:9。16:10 のモニター（1920x1200 など）や、横長のモニターでは、上下・左右に黒い帯が付くことがある。
# 読み取りの範囲（ROI）は 16:9 の画面に対する割合で決めているため、帯が付くと、右上の「マッチングしています」などが
# 範囲から外れる。帯が真っ黒なときだけ、帯を除いた 16:9 の部分を返す（帯が黒くなければ、そのまま）。

GAME_ASPECT = 16 / 9
# 16:9 からこの差以内の画面（ウィンドウ表示で 1920x1061・1421x810 など）は、ゲームが黒い帯なしでウィンドウいっぱいに
# 引き伸ばして描く（2026-12-01、届いた見本で、表示の位置の割合が 16:9 と同じだった）。全体を 16:9 として読めばよい
STRETCH_TOLERANCE = 0.06
_BAR_MIN_PX = 4          # これより細い差は、帯とみなさない
_BAR_BRIGHT = 32         # これより明るい画素を、帯の外（ゲームの絵）とみなす
_BAR_BRIGHT_RATIO = 0.002  # 帯の中で、明るい画素がこの割合未満なら、真っ黒の帯


def _is_black_strip(strip: np.ndarray) -> bool:
    return strip.size > 0 and float((strip.max(axis=2) > _BAR_BRIGHT).mean()) < _BAR_BRIGHT_RATIO


# ---- 帯の位置を画像から求める（v1.7.2〜）----
# 画像の比率が 16:9 のままでも、中に帯があることがある（例: モニター 2560x1440・ゲームの解像度 2560x1080 のボーダーレスでは、
# 2560x1440 の中央に 1920x1080 の絵が、上下左右に黒い帯つきで描かれる）。比率だけでは分からないので、
# 画像の端から続く真っ黒な行・列を数えて、中央にある 16:9 の絵の範囲を求める（上下だけ・左右だけ・上下左右のどれも）。
# 暗い場面を帯と取り違えないよう、16:9・中央・十分な大きさのときだけ帯とみなし、同じ範囲が続いたときだけ使う。

_CONTENT_STEP = 4             # 間引いて調べる（画素の間隔）
_CONTENT_EDGE_RATIO = 0.02    # 画面のどこにも、明るい画素がこの割合以上の行が無ければ（ほぼ真っ黒）、判定しない
_CORNER_SKIP = 0.1            # 帯を数えるとき、画面の端からこの割合は除く（四隅の FPS 表示などを無視する）
_CONTENT_MIN_AREA = 0.3      # 絵の範囲が、画像のこの割合より小さければ、帯とみなさない


def _band_len(ratios: np.ndarray) -> int:
    n = 0
    for r in ratios:
        if r >= _BAR_BRIGHT_RATIO:
            break
        n += 1
    return n


def find_content_rect(img: Optional[np.ndarray]) -> Optional[tuple[int, int, int, int]]:
    """黒い帯の内側にある、中央の 16:9 の絵の範囲 (x0, y0, x1, y1)。帯が無ければ画像全体。分からなければ None"""
    if img is None or img.ndim != 3 or img.size == 0:
        return None
    h, w = img.shape[:2]
    step = _CONTENT_STEP
    bright = img[::step, ::step].max(axis=2) > _BAR_BRIGHT
    # 行は左右の端、列は上下の端を除いて数える（四隅に出る FPS 表示などで、帯が帯でなくなるのを防ぐ。2026-11-30 の実機で、
    # 右上の「60 FPS」のために上の帯を見つけられず、21:9 のロビーを読めなかった）
    bh, bw = bright.shape
    mh, mw = int(bh * _CORNER_SKIP), int(bw * _CORNER_SKIP)
    rows, cols = bright[:, mw:bw - mw].mean(axis=1), bright[mh:bh - mh, :].mean(axis=0)
    if rows.size == 0 or cols.size == 0 or rows.max() < _CONTENT_EDGE_RATIO:
        return None  # ほぼ真っ黒（暗転・ロード）: 判定しない
    top, bottom = _band_len(rows) * step, _band_len(rows[::-1]) * step
    left, right = _band_len(cols) * step, _band_len(cols[::-1]) * step
    if max(top, bottom, left, right) < _BAR_MIN_PX:
        return (0, 0, w, h)
    ih, iw = h - top - bottom, w - left - right
    if ih <= 0 or iw <= 0:
        return None
    # 横長の帯（16:9 の窓の中に、ゲームが 21:9 などの絵を上下に帯を付けて描く）: 帯の高さに合わせた中央の 16:9 を返す。
    # ロビー・メニューは、もともとこの範囲に描かれる（2026-11-30 の録画で確かめた）。試合中の絵（帯いっぱい）でも同じ範囲になるので、
    # ロビーと試合中で範囲が入れ替わらない（ContentLocator の確定が外れない）
    band = _wide_band_rect(w, h, top, bottom, left, right, step)
    if band is not None:
        return band
    # 絵の端が暗いと、測った範囲は少し小さくなる。長い方の辺に合わせて、ちょうど 16:9 にする
    if iw / ih > GAME_ASPECT:
        cw, ch = iw, int(round(iw / GAME_ASPECT))
    else:
        cw, ch = int(round(ih * GAME_ASPECT)), ih
    tol = max(step * 2, int(0.02 * max(cw, ch)))
    if abs(iw - cw) > tol or abs(ih - ch) > tol:
        return None  # 16:9 にならない: 帯ではなく、暗い場面
    if abs(left - right) > tol or abs(top - bottom) > tol:
        return None  # 中央に無い: 帯ではない
    if cw > w or ch > h or cw * ch < _CONTENT_MIN_AREA * w * h:
        return None
    x0, y0 = (w - cw) // 2, (h - ch) // 2
    if x0 < _BAR_MIN_PX and y0 < _BAR_MIN_PX:
        return (0, 0, w, h)
    return (x0, y0, x0 + cw, y0 + ch)


_WIDE_BAND_MIN_ASPECT = 2.0   # これより横長の帯だけを、横長の絵の帯とみなす（21:9 = 2.33、32:9 = 3.56）
_WIDE_BAND_MIN_HEIGHT = 0.4   # 帯の高さが、画像のこの割合より小さければ、帯とみなさない（暗い場面の取り違えを防ぐ）


def _wide_band_rect(w: int, h: int, top: int, bottom: int, left: int, right: int, step: int) -> Optional[tuple[int, int, int, int]]:
    """上下に黒い帯があり、中が横長（21:9 など）の絵なら、帯の高さに合わせた中央の 16:9 の範囲。違えば None"""
    ih, iw = h - top - bottom, w - left - right
    tol = max(step * 2, int(0.02 * h))
    if top < _BAR_MIN_PX or abs(top - bottom) > tol or abs(left - right) > tol or left > tol:
        return None  # 上下の帯がそろっていない・左右にも帯がある: 横長の絵の帯ではない
    if iw / ih < _WIDE_BAND_MIN_ASPECT or ih < _WIDE_BAND_MIN_HEIGHT * h:
        return None
    cw = int(round(ih * GAME_ASPECT))
    x0 = (w - cw) // 2
    return (x0, top, x0 + cw, top + ih)


def _close(a: tuple, b: tuple, px: int = 8) -> bool:
    return all(abs(x - y) <= px for x, y in zip(a, b))


class ContentLocator:
    """画像の大きさごとに、帯の内側の範囲を覚えておく（毎回は調べない）。
    同じ範囲が CONFIRM 回・CONFIRM_SEC 秒以上続いたら確定し、確定後は RECHECK_SEC 秒ごとに確かめ直す。
    違う範囲が BREAK 回続いたら確定を外す（ボーダーレスでは、ウィンドウの大きさのままゲームの解像度だけ変わることがあるため）。
    判定できない画像（暗転など）では、確定したものを保つだけ。"""
    CONFIRM, CONFIRM_SEC, RECHECK_SEC, BREAK, MAX_SIZES = 3, 1.0, 5.0, 3, 4
    # 確定する前（暗転中なども）は、調べるのをこの秒数に 1 回までにする（読み取りのたびに呼ばれるため。1 回 2〜4ms）
    PROBE_SEC = 0.25

    def __init__(self, clock=time.monotonic):
        self.clock = clock
        self._lock = threading.Lock()
        self._states: dict[tuple[int, int], dict] = {}

    def rect(self, img: np.ndarray) -> Optional[tuple[int, int, int, int]]:
        h, w = img.shape[:2]
        now = self.clock()
        with self._lock:
            st = self._states.get((w, h))
            if st is None:
                if len(self._states) >= self.MAX_SIZES:
                    self._states.pop(next(iter(self._states)))
                st = self._states[(w, h)] = {"locked": None, "cand": None, "n": 0, "t0": 0.0, "next": 0.0, "breaks": 0}
            if now < st["next"]:
                return st["locked"]
            r = find_content_rect(img)
            st["next"] = now + (self.RECHECK_SEC if st["locked"] is not None else self.PROBE_SEC)
            if r is None:
                return st["locked"]
            if st["locked"] is not None:
                if _close(r, st["locked"]):
                    st["breaks"] = 0
                    return st["locked"]
                st["breaks"] += 1
                if st["breaks"] < self.BREAK:
                    st["next"] = now + 0.5
                    return st["locked"]
                st["locked"], st["breaks"] = None, 0
            if st["cand"] is not None and _close(r, st["cand"]):
                st["n"] += 1
            else:
                st["cand"], st["n"], st["t0"] = r, 1, now
            if st["n"] >= self.CONFIRM and now - st["t0"] >= self.CONFIRM_SEC:
                st["locked"], st["next"] = st["cand"], now + self.RECHECK_SEC
            if st["locked"] is None and r != (0, 0, w, h):
                # まだ確定していなくても、いま見つかった帯の内側を使う（ロビーにいる短い間に、見出しを 5 秒おきに読むだけでは
                # 確定が間に合わず、対戦の開始を見逃したため。2026-11-30。find_content_rect は 16:9・中央・十分な大きさのときだけ返す）
                return r
            return st["locked"]

    def locked_rect(self, size: tuple[int, int]) -> Optional[tuple[int, int, int, int]]:
        """確定済みかつ再確認の時期が来ていなければ、その範囲を返す。そうでなければ None。"""
        now = self.clock()
        with self._lock:
            st = self._states.get(size)
            if st is None or st["locked"] is None or now >= st["next"]:
                return None
            return st["locked"]


_locator = ContentLocator()

# 待機中の見張り（モード・マッチング状態）で使う上部帯の高さの割合（MODE_ROI 最大 9%、STATUS_ROI 最大 13% を余裕を持って含む）
TOP_BAND_RATIO = 0.16


def locked_menu_rect(size: tuple[int, int]) -> Optional[tuple[tuple[int, int, int, int], bool]]:
    """ContentLocator が確定済みかつ再確認不要なら (16:9 メニュー領域 (x0, y0, x1, y1), trimmed)。そうでなければ None。"""
    w, h = size
    if w <= 0 or h <= 0:
        return None
    rect = _locator.locked_rect((w, h))
    if rect is None:
        return None
    if rect != (0, 0, w, h):
        return rect, True
    if w / h > GAME_ASPECT + STRETCH_TOLERANCE:
        content_w = int(round(h * GAME_ASPECT))
        x0 = (w - content_w) // 2
        return (x0, 0, x0 + content_w, h), True
    return rect, False


def top_band_plan(hwnd, ratio: float = TOP_BAND_RATIO) -> Optional[tuple[tuple[int, int, int, int], tuple[int, int, bool]]]:
    """確定済みかつ再確認不要なウィンドウについて、上部帯の (subrect, (元幅, 元高さ, trimmed)) を返す。"""
    try:
        l, t, r, b = win32gui.GetClientRect(hwnd)
    except Exception:
        return None  # ウィンドウが閉じた直後などでサイズ取得に失敗したら全画面撮影に任せる
    w, h = r - l, b - t
    locked = locked_menu_rect((w, h))
    if locked is None:
        return None
    (mx0, my0, mx1, my1), trimmed = locked
    mw, mh = mx1 - mx0, my1 - my0
    band_h = max(16, int(math.ceil(mh * ratio)))
    if mw < 16 or band_h >= mh:
        return None
    return (mx0, my0, mx1, my0 + band_h), (mw, mh, trimmed)


def game_area(img: Optional[np.ndarray]) -> tuple[Optional[np.ndarray], bool]:
    """黒い帯を除いたゲームの画面と、除いたかどうか"""
    if img is None or img.ndim != 3 or img.size == 0:
        return img, False
    h, w = img.shape[:2]
    if w <= 0 or h <= 0:
        return img, False
    # 帯の位置が確定していれば、その内側（上下だけ・左右だけ・上下左右のどれも）
    rect = _locator.rect(img)
    if rect is not None and rect != (0, 0, w, h):
        x0, y0, x1, y1 = rect
        return img[y0:y1, x0:x1], True
    # まだ確定していないときは、画像の比率から帯を予想する（v1.4.12〜）
    if w / h < GAME_ASPECT - 0.02:
        content_h = int(round(w / GAME_ASPECT))
        bar = (h - content_h) // 2
        if bar >= _BAR_MIN_PX and _is_black_strip(img[:bar]) and _is_black_strip(img[h - bar:]):
            return img[bar:bar + content_h], True
    elif w / h > GAME_ASPECT + 0.02:
        content_w = int(round(h * GAME_ASPECT))
        bar = (w - content_w) // 2
        if bar >= _BAR_MIN_PX and _is_black_strip(img[:, :bar]) and _is_black_strip(img[:, w - bar:]):
            return img[:, bar:bar + content_w], True
    return img, False


def menu_area(img: Optional[np.ndarray]) -> tuple[Optional[np.ndarray], bool]:
    """ロビー・マッチングの表示・リザルト・紹介の映像を読むための 16:9 の画面と、切り出したかどうか（v1.4.12〜）。
    横長のモニター（21:9 など）でゲームが横いっぱいに描いているとき、これらの UI は中央の 16:9 に収まり、
    左右には景色が広く描かれるだけ（紹介の映像の見本で確かめた）。そのため、帯が黒くなくても中央の 16:9 を使う。
    対戦中の表示（AP・残り時間・スコアのマスなど）も同じ（hud_area。7680x1440 の対戦中の見本で確かめた）。"""
    area, trimmed = game_area(img)
    if trimmed or area is None or area.ndim != 3 or area.size == 0:
        return area, trimmed
    h, w = area.shape[:2]
    if w / h > GAME_ASPECT + STRETCH_TOLERANCE:  # 16:9 に近い横長は、引き伸ばして描いているので切り出さない
        content_w = int(round(h * GAME_ASPECT))
        x0 = (w - content_w) // 2
        return area[:, x0:x0 + content_w], True
    return area, False


def hud_area(img: Optional[np.ndarray]) -> tuple[Optional[np.ndarray], bool]:
    """対戦中の表示（AP・衝撃値・残り時間・スコアのマス・EN など）を読むための 16:9 の画面と、切り出したかどうか（v2.5.3〜）。
    横長のモニターでゲームが横いっぱいに描いているとき、対戦中の表示も中央の 16:9 に収まり、左右は景色だけ
    （2026-12-04、7680x1440 の対戦中の見本で、中央の 16:9 が 1920x1080 と同じ配置になることを確かめた）。中身は menu_area と同じ"""
    return menu_area(img)
