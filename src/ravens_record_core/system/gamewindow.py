"""
AC6 のプロセス・ウィンドウの見つけ方（各検出器・monitor パッケージで共通）

基本は、実行ファイル名（armoredcore6.exe）で探す。
ただし、環境によっては（セキュリティソフト・権限の違いなど）、ゲームのプロセス名を取得できないことがあり、
そのときは名前で探しても見つからない（2026-10: 英語圏のユーザーで、ゲーム中もずっと「AC6の起動を待機中」になった）。
そこで、プロセス名を取得できないウィンドウに限って、タイトルが「ARMORED CORE」で始まるものを、ゲームとみなす。
名前を取得できるウィンドウ（ブラウザで AC6 の動画を開いている、など）は、タイトルが一致してもゲームとはみなさない。

AC6 が見つからないときに、原因を調べるための診断の文（diagnose）も出す。
"""

import os
from typing import Optional

import psutil

from ravens_record_core.system.win32_compat import win32gui, win32process

# ゲームのウィンドウのタイトル（英語版・日本語版とも「ARMORED CORE™ VI FIRES OF RUBICON™」）
GAME_TITLE_PREFIX = "ARMORED CORE"

# 指定ウィンドウ監視（ベータ）用のタイトル条件（None のときは従来の AC6 本体監視）
_target_window_title: Optional[str] = (os.environ.get("RRC_TARGET_WINDOW_TITLE") or "").strip() or None

_EXCLUDED_WINDOW_EXES = frozenset({
    "ravensrecord.exe",
    "rrc.exe",
    "explorer.exe",
    "textinputhost.exe",
    "applicationframehost.exe",
    "searchhost.exe",
    "startmenuexperiencehost.exe",
    "shellexperiencehost.exe",
    "systemsettings.exe",
    "taskmgr.exe",
})


def set_target_window_title(title: Optional[str]) -> None:
    """指定ウィンドウ監視のタイトル条件を設定する（None または空文字で通常の AC6 監視に戻す）。"""
    global _target_window_title
    cleaned = (title or "").strip()
    _target_window_title = cleaned or None


def get_target_window_title() -> Optional[str]:
    """現在設定されている指定ウィンドウのタイトル条件（通常モードなら None）。"""
    return _target_window_title


def process_name(pid: int) -> Optional[str]:
    """プロセス名。取得できない（権限がない・終了した）ときは None。"""
    try:
        return psutil.Process(pid).name() or None
    except (psutil.NoSuchProcess, psutil.AccessDenied, psutil.ZombieProcess, OSError):
        return None


def cached_process_name(pid: int, names: Optional[dict[int, Optional[str]]]) -> Optional[str]:
    """process_name を、names（ウィンドウを 1 回列挙する間だけ使う pid → 名前）に覚えて返す。
    1 つのプロセスが多くのウィンドウを持つ（ブラウザなど）とき、同じプロセスを何度も開かないため。names が None なら毎回取得する"""
    if names is None:
        return process_name(pid)
    if pid not in names:
        names[pid] = process_name(pid)
    return names[pid]


def _window_pid(hwnd) -> Optional[int]:
    try:
        return win32process.GetWindowThreadProcessId(hwnd)[1]
    except Exception:
        return None  # 閉じたばかりのウィンドウなどで失敗する（そのウィンドウは対象にしない）


def _is_game_title(title: str) -> bool:
    return (title or "").strip().upper().startswith(GAME_TITLE_PREFIX)


def is_game_window(hwnd, exe_name: str, names: Optional[dict[int, Optional[str]]] = None) -> bool:
    """このウィンドウが、ゲーム（exe_name）のものか。names: cached_process_name を参照（ウィンドウを列挙する間の名前の控え）"""
    pid = _window_pid(hwnd)
    if pid is None:
        return False
    name = cached_process_name(pid, names)
    if _target_window_title is not None:
        if name is None or name.lower() != exe_name.lower():
            return False
        try:
            title = (win32gui.GetWindowText(hwnd) or "").strip()
        except Exception:
            return False
        return _target_window_title.lower() in title.lower()
    if name is not None:
        return name.lower() == exe_name.lower()
    # プロセス名を取得できないときだけ、ウィンドウのタイトルで判断する
    return _is_game_title(win32gui.GetWindowText(hwnd))


def find_target_window(exe_name: str, title_substr: Optional[str] = None) -> Optional[int]:
    """指定ウィンドウ監視（ベータ）: exe_name とタイトル部分一致で見えているウィンドウを探す。"""
    target_title = (title_substr if title_substr is not None else _target_window_title) or ""
    target_title = target_title.strip().lower()
    if not exe_name or not target_title:
        return None
    found: list[int] = []
    names: dict[int, Optional[str]] = {}

    def handler(hwnd, _):
        if found or not win32gui.IsWindowVisible(hwnd):
            return
        try:
            title = (win32gui.GetWindowText(hwnd) or "").strip()
        except Exception:
            return
        if target_title not in title.lower():
            return
        pid = _window_pid(hwnd)
        if pid is None:
            return
        name = cached_process_name(pid, names)
        if name is not None and name.lower() == exe_name.lower():
            found.append(hwnd)

    try:
        win32gui.EnumWindows(handler, None)
    except Exception:
        return None
    return found[0] if found else None


def list_capturable_windows() -> list[dict]:
    """指定ウィンドウ監視（ベータ）の候補ウィンドウ一覧（表示中かつ一定サイズ以上）。"""
    results: list[dict] = []
    names: dict[int, Optional[str]] = {}

    def handler(hwnd, _):
        if not win32gui.IsWindowVisible(hwnd) or win32gui.IsIconic(hwnd):
            return
        try:
            title = (win32gui.GetWindowText(hwnd) or "").strip()
            if not title:
                return
            l, t, r, b = win32gui.GetClientRect(hwnd)
        except Exception:
            return
        w, h = r - l, b - t
        if w < 200 or h < 120:
            return
        pid = _window_pid(hwnd)
        if pid is None:
            return
        exe = cached_process_name(pid, names)
        if not exe or exe.lower() in _EXCLUDED_WINDOW_EXES:
            return
        results.append({"exe": exe, "title": title, "width": w, "height": h})

    try:
        win32gui.EnumWindows(handler, None)
    except Exception:
        return []
    results.sort(key=lambda item: (item["exe"].lower(), item["title"].lower()))
    return results


def find_game_window_by_title(exe_name: str) -> Optional[int]:
    """プロセス名では見つからないときの予備: タイトルが「ARMORED CORE」で、プロセス名を取得できない表示中のウィンドウ。"""
    found: list[int] = []
    names: dict[int, Optional[str]] = {}

    def handler(hwnd, _):
        if found or not win32gui.IsWindowVisible(hwnd):
            return
        if not _is_game_title(win32gui.GetWindowText(hwnd)):
            return
        pid = _window_pid(hwnd)
        if pid is None:
            return
        name = cached_process_name(pid, names)
        if name is None or name.lower() == exe_name.lower():
            found.append(hwnd)

    try:
        win32gui.EnumWindows(handler, None)
    except Exception:
        return None  # ウィンドウを列挙できないときは、見つからなかった扱い
    return found[0] if found else None


def diagnose(exe_name: str) -> str:
    """AC6 が見つからないときの診断の文（ログ用）。関連しそうなプロセス・ウィンドウと、名前を取得できないプロセスの数。"""
    related_procs: list[str] = []
    unnamed = 0
    total = 0
    try:
        for proc in psutil.process_iter(["name"]):
            total += 1
            name = proc.info.get("name")
            if not name:
                unnamed += 1
                continue
            lowered = name.lower()
            if "armored" in lowered or "protected_game" in lowered or lowered == exe_name.lower():
                related_procs.append(f"{name}(pid={proc.pid})")
    except Exception as e:
        related_procs.append(f"一覧の取得に失敗: {e!r}")

    windows: list[str] = []

    def handler(hwnd, _):
        try:
            title = win32gui.GetWindowText(hwnd)
        except Exception:
            return  # 題名を読めないウィンドウは、診断の一覧に載せない
        if "ARMORED" not in (title or "").upper():
            return
        pid = _window_pid(hwnd)
        name = process_name(pid) if pid is not None else None
        visible = "表示" if win32gui.IsWindowVisible(hwnd) else "非表示"
        windows.append(f"'{title}'(pid={pid}, プロセス={name or '?'}, {visible})")

    try:
        win32gui.EnumWindows(handler, None)
    except Exception as e:
        windows.append(f"ウィンドウの列挙に失敗: {e!r}")

    return (f"[診断] '{exe_name}' が見つかりません。関連するプロセス: {', '.join(related_procs) or 'なし'} / "
            f"名前を取得できないプロセス: {unnamed}/{total} 件 / "
            f"タイトルに ARMORED を含むウィンドウ: {', '.join(windows) or 'なし'}")
