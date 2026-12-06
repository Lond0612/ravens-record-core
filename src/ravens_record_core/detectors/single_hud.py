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
# 衝撃値の色（OpenCV の HSV: H は 0〜179）。ふだんは黄色（H 21〜25）、たまると橙（H 8〜15）。どちらも明るく鮮やか。
# バーは半透明なので、空のバーの後ろの爆発・赤い光（H 0〜4・178〜179）が透けて見える。赤は数えない（2026-12-01 の誤検知）
IMP_HUE_MIN = 5
IMP_HUE_MAX = 35
IMP_SAT_MIN = 90
IMP_VAL_MIN = 170
IMP_GAP_MAX = 4          # 色の付いた列の切れ目（3 等分の区切りの暗い線）として、つなげてよい幅
IMP_CENTER_TOL = 0.08    # 色の付いた帯が、バーの中央（± 幅のこの割合）を含んでいること（中央から広がるため）
IMP_FRAME_DY = 4         # 衝撃値の行の、この px 上の枠の行（灰色）。ここまで同じ色なら、後ろの景色が透けているだけ
IMP_FRAME_COLORED_MAX = 0.5
# スタッガー中: 衝撃値のバー全体が赤くなり（満タンの橙から変わる）、3 秒ほどかけて薄れてから空になる（2026-11-30 の録画で確かめた）
RED_HUE_LOW_MAX = 5       # 赤: H がこれ以下か、
RED_HUE_HIGH_MIN = 165    # これ以上
RED_SAT_MIN = 40
RED_VAL_MIN = 100
RED_FULL_RATIO = 0.85     # バーのこの割合以上が赤なら「バー全体が赤い」
RED_IMP_MAX = 30.0        # 黄〜橙の帯がこれ以上あるときは、赤とみなさない

# 残り時間のずれ探索（21:9 などで数 px ずれた画面向け）
TIMER_SEARCH_DX = range(-8, 9, 2)
TIMER_SEARCH_DY = range(-4, 5, 2)

# ずれを探しても読めなかったあと、この回数の呼び出しは周囲を探さない（残り時間の無い画面で、毎回 40 か所以上を探さないため。
# 回数で数えるのは、録画を速く読む道具でも、試合中と同じ間引きになるように）
TIMER_SEARCH_SKIP = 4

# 最後に残り時間の読み取りに成功したずれ (dx, dy)
_timer_shift: tuple[int, int] = (0, 0)
# 周囲を探さずに済ませる、残りの呼び出しの回数
_timer_search_skip = 0


def _bar_hsv(f: np.ndarray, x0: int, x1: int, y: int) -> np.ndarray:
    """バーの中身の 3 行を縦に中央値でまとめて、横 1 列ずつの HSV にする"""
    row = np.median(f[y:y + team_hud.TA_BAR_H, x0:x1, :3], axis=0).astype(np.uint8)
    return cv2.cvtColor(row[np.newaxis, :, :], cv2.COLOR_BGR2HSV)[0]


class _BarRows:
    """片側の上のバー（x0〜x1）の、行ごとの HSV（_bar_hsv）を 1 回だけ計算して、衝撃値・赤・水色の読み取りで使い回す"""

    def __init__(self, f: np.ndarray, x0: int, x1: int):
        self.f, self.x0, self.x1 = f, x0, x1
        self._memo: dict[int, np.ndarray] = {}

    def __call__(self, y: int) -> np.ndarray:
        hsv = self._memo.get(y)
        if hsv is None:
            hsv = self._memo[y] = _bar_hsv(self.f, self.x0, self.x1, y)
        return hsv


def _upper_rows(f: np.ndarray, side: str, rows: Optional[_BarRows]) -> _BarRows:
    if rows is None:
        x0, x1 = team_hud.TA_BAR_X[side]
        rows = _BarRows(f, x0, x1)
    return rows


def _blue_ratio(hsv: np.ndarray) -> float:
    """上のバーのうち、水色（TA・PA のときの色。team_hud の TA の色と同じ）の割合"""
    uh, us, uv = hsv[:, 0], hsv[:, 1], hsv[:, 2]
    return float(((uh >= team_hud.TA_HUE[0]) & (uh <= team_hud.TA_HUE[1])
                  & (us >= team_hud.TA_SAT[0]) & (us <= team_hud.TA_SAT[1])
                  & (uv >= team_hud.TA_VAL_MIN)).mean())


def _read_blue(f: np.ndarray, side: str, ap_y: int, rows: Optional[_BarRows] = None) -> float:
    """衝撃値のバーが水色の割合（0〜1）。TA（AP が空）・PA（パルスアーマー。AP は残る）のとき、衝撃値の代わりに水色になり、
    満タンから中央へ縮んで消える。どちらかは、AP と合わせて single_flow が決める"""
    rows = _upper_rows(f, side, rows)
    h = f.shape[0]
    best = 0.0
    for dy in IMP_SEARCH_DY:
        uy = ap_y - IMP_OFFSET_Y + dy
        if 0 <= uy and uy + team_hud.TA_BAR_H <= h:
            best = max(best, _blue_ratio(rows(uy)))
    return round(best, 2)


def _is_ta_bar(hsv: np.ndarray) -> bool:
    """上のバーが TA（ターミナルアーマー）の色か"""
    uh, us, uv = hsv[:, 0], hsv[:, 1], hsv[:, 2]
    ratio = float(((uh >= team_hud.TA_HUE[0]) & (uh <= team_hud.TA_HUE[1])
                   & (us >= team_hud.TA_SAT[0]) & (us <= team_hud.TA_SAT[1])
                   & (uv >= team_hud.TA_VAL_MIN)).mean())
    return ratio >= team_hud.TA_UPPER_RATIO


def _has_frame_at(f: np.ndarray, x0: int, x1: int, ix0: int, ix1: int, y: int) -> bool:
    """AP が空（白が無い）のとき、行 y にバーの枠（暗い中身の周囲に明るい縁）が見えているか。
    グレーにするのは、バーの周り（上下・左右 2px）だけ（画面全体をグレーにしない）"""
    h, w = f.shape[:2]
    bar_h = team_hud.TA_BAR_H
    if y < 2 or y + bar_h + 2 > h or x0 < 2 or x1 + 2 > w:
        return False
    # 切り出した範囲の座標にそろえる（行 y - 2・列 x0 - 2 が 0）
    gray = cv2.cvtColor(np.ascontiguousarray(f[y - 2:y + bar_h + 2, x0 - 2:x1 + 2, :3]), cv2.COLOR_BGR2GRAY)
    oy, ox = y - 2, x0 - 2
    y, x0, x1, ix0, ix1 = y - oy, x0 - ox, x1 - ox, ix0 - ox, ix1 - ox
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


def _read_ap(f: np.ndarray, side: str) -> tuple[Optional[float], Optional[int]]:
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
    frame_ys = [base_y + dy for dy in AP_SEARCH_DY if _has_frame_at(f, x0, x1, ix0, ix1, base_y + dy)]
    if frame_ys:
        return 0.0, frame_ys[len(frame_ys) // 2]

    # TA 展開中は AP が空になり、上のバーが水色がかった白になる
    for dy in AP_SEARCH_DY:
        uy = base_y + dy - IMP_OFFSET_Y
        if 0 <= uy and uy + bar_h <= h and _is_ta_bar(_bar_hsv(f, ix0, ix1, uy)):
            return 0.0, base_y + dy

    return None, None


def _imp_mask(hsv: np.ndarray) -> np.ndarray:
    h, sat, val = hsv[:, 0], hsv[:, 1], hsv[:, 2]
    return (h >= IMP_HUE_MIN) & (h <= IMP_HUE_MAX) & (sat >= IMP_SAT_MIN) & (val >= IMP_VAL_MIN)


def _center_run(mask: np.ndarray) -> tuple[int, int]:
    """色の付いた列のうち、中央を含む続いた帯（IMP_GAP_MAX までの切れ目はつなげる）の (始まり, 終わり)。無ければ (0, 0)"""
    n = len(mask)
    c = n // 2
    tol = max(1, int(round(n * IMP_CENTER_TOL)))
    idx = np.flatnonzero(mask)
    if idx.size == 0:
        return 0, 0
    runs = []
    start = prev = int(idx[0])
    for i in idx[1:]:
        i = int(i)
        if i - prev - 1 > IMP_GAP_MAX:
            runs.append((start, prev + 1))
            start = i
        prev = i
    runs.append((start, prev + 1))
    for a, b in runs:
        if a <= c + tol and b >= c - tol:
            return a, b
    return 0, 0


def _red_ratio(hsv: np.ndarray) -> float:
    h, sat, val = hsv[:, 0], hsv[:, 1], hsv[:, 2]
    return float((((h <= RED_HUE_LOW_MAX) | (h >= RED_HUE_HIGH_MIN)) & (sat >= RED_SAT_MIN) & (val >= RED_VAL_MIN)).mean())


def _read_red(f: np.ndarray, side: str, ap_y: int, rows: Optional[_BarRows] = None) -> tuple[bool, bool]:
    """(衝撃値のバー全体が赤いか, そのとき枠の行まで赤いか)。スタッガー中はバー全体が赤くなるが、後ろの赤い景色が透けているだけの
    こともある（そのときは枠の行まで赤い）。スタッガーかどうかは、赤が続くか・撃破されていないかと合わせて single_flow が決める"""
    rows = _upper_rows(f, side, rows)
    h = f.shape[0]
    best, best_y = 0.0, None
    for dy in IMP_SEARCH_DY:
        uy = ap_y - IMP_OFFSET_Y + dy
        if 0 <= uy and uy + team_hud.TA_BAR_H <= h:
            r = _red_ratio(rows(uy))
            if r > best:
                best, best_y = r, uy
    if best < RED_FULL_RATIO or best_y is None:
        return False, False
    fy = best_y - IMP_FRAME_DY
    bg = fy >= 0 and _red_ratio(rows(fy)) >= RED_FULL_RATIO * 0.6
    return True, bool(bg)


def _read_imp(f: np.ndarray, side: str, ap_y: int, rows: Optional[_BarRows] = None) -> Optional[float]:
    """片側の衝撃値（0〜100、小数 1 桁）。TA 展開中・後ろの景色が透けて読めないときは None。
    衝撃値はバーの中央から左右へ広がるので、中央を含む黄〜橙の帯の長さを、バーの幅全体で割る（スタッガー中の赤は数えない）"""
    x0, x1 = team_hud.TA_BAR_X[side]
    rows = _upper_rows(f, side, rows)
    width = x1 - x0
    center_y = ap_y - IMP_OFFSET_Y
    h = f.shape[0]
    bar_h = team_hud.TA_BAR_H

    best = 0
    best_y = None
    checked = False
    for dy in IMP_SEARCH_DY:
        uy = center_y + dy
        if uy < 0 or uy + bar_h > h:
            continue
        checked = True
        hsv = rows(uy)
        if _is_ta_bar(hsv):
            return None
        a, b = _center_run(_imp_mask(hsv))
        if b - a > best:
            best, best_y, best_run = b - a, uy, (a, b)

    if not checked:
        return None
    if best_y is not None and best_y - IMP_FRAME_DY >= 0:
        # 枠の行まで同じ色なら、バーの中身ではなく後ろの景色（爆発の光など）
        frame = _imp_mask(rows(best_y - IMP_FRAME_DY))[best_run[0]:best_run[1]]
        if frame.size and float(frame.mean()) > IMP_FRAME_COLORED_MAX:
            return None
    return round(best / width * 100.0, 1)


def read_bars(f: np.ndarray) -> Optional[dict[str, dict[str, Optional[float]]]]:
    """左右 1 番の欄の AP・衝撃値を読む {"own": {"ap": ..., "imp": ...}, "opp": {...}}（0〜100、小数 1 桁）。
    f は team_hud.to_1080 でそろえた 1920x1080 の BGR 画面（大きさが違えば None）"""
    if f is None or f.ndim != 3 or f.shape[0] != team_hud.H or f.shape[1] != team_hud.W or f.shape[2] < 3:
        return None
    out: dict[str, dict[str, Optional[float]]] = {}
    for side in ("own", "opp"):
        ap, ap_y = _read_ap(f, side)
        rows = _upper_rows(f, side, None)  # 上のバーの行の HSV は、衝撃値・赤・水色で 1 回だけ計算する
        imp = _read_imp(f, side, ap_y, rows) if ap_y is not None else None
        red, red_bg = _read_red(f, side, ap_y, rows) if ap_y is not None else (False, False)
        if red and imp is not None and imp >= RED_IMP_MAX:
            red, red_bg = False, False  # 満タン近くの濃い橙を、赤と取り違えない（スタッガー中は黄〜橙の帯が無い）
        blue = _read_blue(f, side, ap_y, rows) if ap_y is not None else 0.0
        out[side] = {"ap": ap, "imp": imp, "red": red, "red_bg": red_bg, "blue": blue}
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
    global _timer_shift, _timer_search_skip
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
    if _timer_search_skip > 0:
        _timer_search_skip -= 1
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
    _timer_search_skip = TIMER_SEARCH_SKIP
    return None
