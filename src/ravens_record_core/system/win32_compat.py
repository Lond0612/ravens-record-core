"""
Windows 専用のモジュール（pywin32 の win32gui などと ctypes.windll）を、どの OS でも読み込めるようにする。

Windows では本物をそのまま渡す。Windows 以外（Linux + Proton など）では、代わりの最小の置き換えを渡す。
Linux では AC6 本体のウィンドウを探せず、直接撮影もできない（監視は OBS ソースを使う）。
置き換えは「ウィンドウが 1 つも無い」として振る舞い、それ以外の機能を呼ぶと OSError にする。
"""

import ctypes
import sys

IS_WINDOWS = sys.platform == "win32"


class _NoWindows:
    """Windows 以外での win32gui・win32process・win32ui・win32con・windll の代わり"""

    def __init__(self, name: str):
        self._name = name

    def EnumWindows(self, callback, extra) -> None:  # noqa: N802 - pywin32 と同じ名前にする
        return None

    def IsWindowVisible(self, hwnd) -> bool:  # noqa: N802
        return False

    def IsIconic(self, hwnd) -> bool:  # noqa: N802
        return False

    def GetWindowText(self, hwnd) -> str:  # noqa: N802
        return ""

    def GetForegroundWindow(self) -> int:  # noqa: N802
        return 0

    def GetWindowThreadProcessId(self, hwnd) -> tuple[int, int]:  # noqa: N802
        return 0, 0

    def __getattr__(self, attr: str):
        raise OSError(f"{self._name}.{attr} は Windows でしか使えません")


if IS_WINDOWS:
    from ctypes import windll  # noqa: F401

    import win32con  # noqa: F401
    import win32gui  # noqa: F401
    import win32process  # noqa: F401
    import win32ui  # noqa: F401

    WINFUNCTYPE = ctypes.WINFUNCTYPE

    def win_dll(name: str, **kwargs):
        return ctypes.WinDLL(name, **kwargs)
else:
    windll = _NoWindows("windll")
    win32con = _NoWindows("win32con")
    win32gui = _NoWindows("win32gui")
    win32process = _NoWindows("win32process")
    win32ui = _NoWindows("win32ui")
    # COM の関数の型は、定義だけはできるようにする（Windows 以外では呼ばれない）
    WINFUNCTYPE = ctypes.CFUNCTYPE

    def win_dll(name: str, **kwargs):
        return _NoWindows(name)
