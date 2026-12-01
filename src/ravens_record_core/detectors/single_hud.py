"""
シングル戦（1 対 1）の試合中の表示の読み取り

読むもの（1920x1080 にそろえた画面。team_hud.to_1080 を使う）:
  - 左右の 1 番の欄の 2 本のバー:
    - 下のバー（AP）: 左から白で満たされ、減った分は暗い（0〜100%）
    - 上のバー（衝撃値）: 中央から左右へ黄色〜橙〜赤で広がる（0〜100%）。TA 展開中（水色がかった白）は None
  - 上部中央の残り時間（team_hud.read_timer がずれて読めない 21:9 などの画面では、周囲のずれを探して読む）
読まないもの: プレイヤー名、MATCH ID。

21:9（16:9 の中に上下の帯つき）を 1920x1080 に拡大すると、バーは上下 1〜2px・左右 ±3px ほどずれうるため、
決め打ちの行ではなく近くの行を探し、左右の両端 3px は枠の線を避けて数えない。
"""

from __future__ import annotations

from typing import Optional

import cv2
import numpy as np

from ravens_record_core.detectors import team_hud

# バーの左右の余白（両端の枠線を数えない）
BAR_X_MARGIN = 3
# AP の行を探す上下の範囲（team_hud.TA_AP_Y[side][0] からのオフセット。実測で 21:9 は -2px ほどずれる）
AP_SEARCH_DY = range(-4, 4)
# 白の右端までのうち、白が占める割合の下限（これ未満はバーではなく背景のノイズとみなす）
AP_FILL_RATIO_MIN = 0.8
# AP が 0 のときに「バーの枠が見えている」とみなす条件（中身が暗く、上下または左右の縁が中身より明るい）
AP_EMPTY_INNER_MAX = 120.0
AP_FRAME_CONTRAST = 20.0
AP_FRAME_MIN_BRIGHT = 40.0
AP_FRAME_RATIO_MIN = 0.6

# 衝撃値の行: 見つけた AP の行からの上方向オフセットと、その前後の探索幅
IMP_OFFSET_Y = 12
IMP_SEARCH_DY = range(-2, 3)
# 衝撃値の色（OpenCV の HSV: H は 0〜179。黄色〜橙〜赤）
IMP_HUE_MAX = 35
IMP_HUE_RED_MIN = 170
IMP_SAT_MIN = 80
IMP_VAL_MIN = 120

# 残り時間のずれ探索（21:9 などで数 px ずれた画面向け）
TIMER_SEARCH_DX = range(-8, 9, 2)
TIMER_SEARCH_DY = range(-4, 5, 2)

# 最後に残り時間の読み取りに成功したずれ (dx, dy)
_timer_shift: tuple[int, int] = (0, 0)


def _bar_hsv(f: np.ndarray, x0: int, x1: int, y: int) -> np.ndarray:
    """バーの中身の 3 行を縦に中央値でまとめて、横 1 列ずつの HSV にする"""
    row = np.median(f[y:y + team_hud.TA_BAR_H, x0:x1, :3], axis=0).astype(np.uint8)
    return cv2.cvtColor(row[np.newaxis, :, :], cv2.COLOR_BGR2HSV)[0]


def _is_ta_bar(hsv: np.ndarray) -> bool:
    """上のバーが TA（ターミナルアーマー）の色か"""
    uh, us, uv = hsv[:, 0], hsv[:, 1], hsv[:, 2]
    ratio = float(((uh >= team_hud.TA_HUE[0]) & (uh <= team_hud.TA_HUE[1])
                   & (us >= team_hud.TA_SAT[0]) & (us <= team_hud.TA_SAT[1])
                   & (uv >= team_hud.TA_VAL_MIN)).mean())
    return ratio >= team_hud.TA_UPPER_RATIO


def _has_frame_at(gray: np.ndarray, x0: int, x1: int, ix0: int, ix1: int, y: int) -> bool:
    """AP が空（白が無い）のとき、行 y にバーの枠（暗い中身の周囲に明るい縁）が見えているか"""
    h, w = gray.shape
    bar_h = team_hud.TA_BAR_H
    if y < 2 or y + bar_h + 2 > h or x0 < 2 or x1 + 2 > w:
        return False
    inner = gray[y:y + bar_h, ix0:ix1]
    inner_med = float(np.median(inner))
    if inner_med >= AP_EMPTY_INNER_MAX:
        return False
    thresh = max(inner_med + AP_FRAME_CONTRAST, AP_FRAME_MIN_BRIGHT)

    # 上下の枠線: 中身のすぐ上（2 行の最大）とすぐ下（2 行の最大）が、ともに横幅の一定割合以上で明るい
    top_edge = gray[y - 2:y, ix0:ix1].max(axis=0)
    bot_edge = gray[y + bar_h:y + bar_h + 2, ix0:ix1].max(axis=0)
    if (float((top_edge >= thresh).mean()) >= AP_FRAME_RATIO_MIN
            and float((bot_edge >= thresh).mean()) >= AP_FRAME_RATIO_MIN):
        return True

    # 左右の端の枠線: 両端（x0 付近・x1 付近）の縦の縁が、ともに明るい
    left_edge = gray[y:y + bar_h, x0 - 2:x0 + BAR_X_MARGIN].max(axis=1)
    right_edge = gray[y:y + bar_h, x1 - BAR_X_MARGIN:x1 + 2].max(axis=1)
    return int((left_edge >= thresh).sum()) >= 2 and int((right_edge >= thresh).sum()) >= 2


def _read_ap(f: np.ndarray, gray: np.ndarray, side: str) -> tuple[Optional[float], Optional[int]]:
    """片側の AP（0〜100、小数 1 桁）と、見つけた AP の行 y。バーが見つからなければ (None, None)"""
    x0, x1 = team_hud.TA_BAR_X[side]
    ix0, ix1 = x0 + BAR_X_MARGIN, x1 - BAR_X_MARGIN
    width = ix1 - ix0
    base_y = team_hud.TA_AP_Y[side][0]
    h = f.shape[0]
    bar_h = team_hud.TA_BAR_H

    best_right = 0
    best_ys: list[int] = []
    any_white = False

    for dy in AP_SEARCH_DY:
        y = base_y + dy
        if y < 0 or y + bar_h > h:
            continue
        hsv = _bar_hsv(f, ix0, ix1, y)
        white = (hsv[:, 1] < team_hud.TA_AP_WHITE_SAT_MAX) & (hsv[:, 2] >= team_hud.TA_AP_WHITE_VAL_MIN)
        idx = np.flatnonzero(white)
        if idx.size == 0:
            continue
        any_white = True
        right = int(idx[-1]) + 1
        if float(white[:right].mean()) < AP_FILL_RATIO_MIN:
            continue
        if right > best_right:
            best_right = right
            best_ys = [y]
        elif right == best_right:
            best_ys.append(y)

    if best_ys:
        # 同じ最大の右端を持つ行が複数あるときは、その中央の行をバーの位置とする
        ap_y = best_ys[len(best_ys) // 2]
        return round(best_right / width * 100.0, 1), ap_y

    if any_white:
        # 白はあるがバーの条件（右端まで 80% 以上が白）を満たす行が無い → バーではない
        return None, None

    # どの行にも白が 1 列も無い: AP が 0 か、そもそもバーが無い画面かを見分ける
    frame_ys = [base_y + dy for dy in AP_SEARCH_DY if _has_frame_at(gray, x0, x1, ix0, ix1, base_y + dy)]
    if frame_ys:
        return 0.0, frame_ys[len(frame_ys) // 2]

    # TA 展開中は AP が空になり、上のバーが水色がかった白になる
    for dy in AP_SEARCH_DY:
        uy = base_y + dy - IMP_OFFSET_Y
        if 0 <= uy and uy + bar_h <= h and _is_ta_bar(_bar_hsv(f, ix0, ix1, uy)):
            return 0.0, base_y + dy

    return None, None


def _read_imp(f: np.ndarray, side: str, ap_y: int) -> Optional[float]:
    """片側の衝撃値（0〜100、小数 1 桁）。TA 展開中は None。
    衝撃値は中央から広がり、色（黄〜赤）は枠の灰色と見分けられるので、AP と違って両端を除かずバーの幅全体で数える"""
    x0, x1 = team_hud.TA_BAR_X[side]
    ix0, ix1 = x0, x1
    width = ix1 - ix0
    center_y = ap_y - IMP_OFFSET_Y
    h = f.shape[0]
    bar_h = team_hud.TA_BAR_H

    max_count = 0
    checked = False
    for dy in IMP_SEARCH_DY:
        uy = center_y + dy
        if uy < 0 or uy + bar_h > h:
            continue
        checked = True
        hsv = _bar_hsv(f, ix0, ix1, uy)
        if _is_ta_bar(hsv):
            return None
        uh, us, uv = hsv[:, 0], hsv[:, 1], hsv[:, 2]
        colored = ((uh <= IMP_HUE_MAX) | (uh >= IMP_HUE_RED_MIN)) & (us >= IMP_SAT_MIN) & (uv >= IMP_VAL_MIN)
        count = int(colored.sum())
        if count > max_count:
            max_count = count

    if not checked:
        return None
    return round(max_count / width * 100.0, 1)


def read_bars(f: np.ndarray) -> Optional[dict[str, dict[str, Optional[float]]]]:
    """左右 1 番の欄の AP・衝撃値を読む {"own": {"ap": ..., "imp": ...}, "opp": {...}}（0〜100、小数 1 桁）。
    f は team_hud.to_1080 でそろえた 1920x1080 の BGR 画面（大きさが違えば None）"""
    if f is None or f.ndim != 3 or f.shape[0] != team_hud.H or f.shape[1] != team_hud.W or f.shape[2] < 3:
        return None
    gray = cv2.cvtColor(f[:, :, :3], cv2.COLOR_BGR2GRAY)
    out: dict[str, dict[str, Optional[float]]] = {}
    for side in ("own", "opp"):
        ap, ap_y = _read_ap(f, gray, side)
        imp = _read_imp(f, side, ap_y) if ap_y is not None else None
        out[side] = {"ap": ap, "imp": imp}
    return out


def _read_timer_at(f: np.ndarray, dx: int, dy: int, max_sec: int) -> tuple[Optional[int], float]:
    """数字の枠を (dx, dy) ずらして残り時間を読む。(秒 | None, 4 枠の最小の近さ)"""
    templates = team_hud._DIGITS.get("timer")
    if not templates:
        return None, -1.0
    h, w = f.shape[:2]
    digits: list[str] = []
    min_score = 1.0
    y0, y1 = team_hud.TIMER_Y[0] + dy, team_hud.TIMER_Y[1] + dy
    if y0 < 0 or y1 > h:
        return None, -1.0
    for a, b in team_hud.TIMER_CELLS:
        x0, x1 = a + dx, b + dx
        if x0 < 0 or x1 > w:
            return None, -1.0
        cell = team_hud.crop(f, (x0, y0, x1, y1))
        if cell.size == 0:
            return None, -1.0
        d, s = team_hud._best(team_hud.norm_cell(cell), templates)
        if d is None or s < team_hud.MIN_TIMER:
            return None, -1.0
        if s < min_score:
            min_score = s
        digits.append(d)
    mm, ss = int("".join(digits[:2])), int("".join(digits[2:]))
    if ss >= 60 or mm * 60 + ss > max_sec:
        return None, -1.0
    return mm * 60 + ss, min_score


def read_timer(f: np.ndarray, max_sec: int = 300) -> Optional[int]:
    """残り時間（秒）。読めなければ None。
    まず前回うまくいったずれ（初期は team_hud.read_timer）を試し、読めなければ周囲のずれを探して記憶する"""
    global _timer_shift
    if f is None:
        return None

    prev_shift = _timer_shift
    if prev_shift != (0, 0):
        val, _ = _read_timer_at(f, prev_shift[0], prev_shift[1], max_sec)
        if val is not None:
            return val

    val = team_hud.read_timer(f, max_sec)
    if val is not None:
        _timer_shift = (0, 0)
        return val

    if not team_hud._DIGITS.get("timer"):
        return None

    best_val: Optional[int] = None
    best_score = -1.0
    best_shift: Optional[tuple[int, int]] = None
    for dy in TIMER_SEARCH_DY:
        for dx in TIMER_SEARCH_DX:
            if (dx, dy) == (0, 0) or (dx, dy) == prev_shift:
                continue
            cand, score = _read_timer_at(f, dx, dy, max_sec)
            if cand is not None and score > best_score:
                best_val, best_score, best_shift = cand, score, (dx, dy)

    if best_val is not None and best_shift is not None:
        _timer_shift = best_shift
        return best_val
    return None
