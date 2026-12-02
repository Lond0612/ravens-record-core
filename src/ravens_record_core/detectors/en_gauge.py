"""
自分の EN（エネルギー）ゲージの読み取り

画面の中央下にある横長の EN ゲージから、自分の EN 残量（0〜100%）を読む。
座標は 1920x1080 にそろえた画面（team_hud.to_1080）で実測した値を使う。
- ゲージの中身は x = 664〜1256、縦は y = 917〜923（中心 y ≈ 920、太さ約 7px）
- 左右の端（x ≈ 660・1259）に白い縦の目盛り（端の印）がある
- 残量は左から詰まる。ふだんは白っぽい水色、残りが約 25% を下回ると赤に変わる
- 使い切ると（EN 切れ）、回復が始まるまでゲージ全体が赤一色になる（そのあと復元時補充 EN の量まで一度に戻る）
- 空いている部分は半透明の暗い灰色（背景の明るさで少し変わる）
- すぐ上（y ≈ 899、x ≈ 750〜1170）にある自分の衝撃値の細いバー（黄色）は読まない
"""

from __future__ import annotations

from typing import Optional

import numpy as np

from ravens_record_core.detectors import team_hud

# ゲージの中身の範囲（1920x1080 座標。左右の目盛りを避けた内側、上下は端のにじみを避けた中心 5 行 y = 918〜922）
BAR_X0 = 664
BAR_X1 = 1256
BAR_Y0 = 918
BAR_Y1 = 923

# 左右の端の白い縦の目盛り（ゲージが表示されていることの確かめに使う）
TICK_LEFT_X = 660
TICK_RIGHT_X = 1259
TICK_SEARCH_DX = 2          # 21:9 などの拡大で 1〜2px ずれうるため、左右 ±2px の範囲で探す（662 < BAR_X0、1257 > BAR_X1 で中身と重ならない）
TICK_Y0 = 918               # ゲージの中心 5 行（y = 918〜922）で縦線を見る
TICK_Y1 = 923
TICK_BRIGHT_MIN = 150.0     # 白い目盛りの明るさ（BGR 平均）の下限（解像度の変換で 1px の線が少し薄れても拾える値）
TICK_CHROMA_MAX = 60.0      # 白っぽい色（彩度が低い: 3 色の最大と最小の差がこの値以下。色付きの光を目盛りと取り違えない）
TICK_MIN_ROWS = 4           # 5 行のうち、この行数以上が白ければ縦の目盛り（1 点のノイズを弾く）
TICK_CONTRAST_MIN = 25.0    # 周囲（外側・上下）よりこの値以上明るいこと（真っ白な画面のフェードなどを目盛りと取り違えない）
TICK_OUTER_GAP = 3          # 目盛りの中心から外側の背景を見るまでの余白（px）
TICK_OUTER_WIDTH = 5        # 外側の背景を測る横幅（px）
TICK_VERT_GAP = 5           # 目盛りの上下の背景を見るまでの余白（px。目盛り自体の高さを避ける）
TICK_VERT_HEIGHT = 5        # 上下の背景を測る縦幅（px）

# 中身（白っぽい水色）: 明るい場面では BGR (205, 200, 185) 以上だが、暗い場面では (187, 183, 163)（明るさ約 178）まで下がった
# （録画で確認）。空き（明るさ 115 以下）とは十分に離れているので、150 まで下げる
FILL_WHITE_BRIGHT_MIN = 150.0
FILL_WHITE_CHROMA_MAX = 55.0

# 中身（赤: 残り約 25% 未満）: 実測では R > 170, G < 90, B < 90 くらい。圧縮による揺れの余裕を持たせる
FILL_RED_R_MIN = 165.0
FILL_RED_GB_MAX = 95.0

# 空き（暗い灰色）: 実測では明るさ 30〜90 くらい。半透明で背景が明るいと少し上がるため上限に余裕を持たせる。
# 赤茶色の景色が透けると彩度が 70 前後まで上がった（BGR (44, 53, 112) など。録画で確認）。暗いので赤い中身（R 165 以上）とは混ざらない
EMPTY_BRIGHT_MAX = 115.0
EMPTY_CHROMA_MAX = 90.0

# 読み違いの除外
UNKNOWN_RATIO_MAX = 0.30    # 「中身」でも「空き」でもない列がこの割合を超えたら、ゲージが無い・景色が透けているとみなす
RED_RATIO_MAX = 0.40        # 赤い中身がこの割合を超え、EN 切れの赤一色にも届かないものは、被弾などの赤い光が重なっているとみなす
                            # （残量の赤は 25% 未満でしか出ない）
OUT_RED_RATIO_MIN = 0.85    # ゲージのほぼ全体が赤一色なら EN 切れ（使い切ったあとの回復待ち。この間はゲージ全体が赤くなる。録画で確認）


def _has_tick(f1080: np.ndarray, cx: int, is_left: bool) -> bool:
    """左右どちらかの端に白い縦の目盛りがあるか"""
    for x in range(cx - TICK_SEARCH_DX, cx + TICK_SEARCH_DX + 1):
        col = f1080[TICK_Y0:TICK_Y1, x, :3].astype(np.float32)
        bright = col.mean(axis=1)
        chroma = col.max(axis=1) - col.min(axis=1)
        if int(((bright >= TICK_BRIGHT_MIN) & (chroma <= TICK_CHROMA_MAX)).sum()) < TICK_MIN_ROWS:
            continue
        col_bright = float(bright.mean())
        if is_left:
            ox0, ox1 = x - TICK_OUTER_GAP - TICK_OUTER_WIDTH, x - TICK_OUTER_GAP
        else:
            ox0, ox1 = x + TICK_OUTER_GAP + 1, x + TICK_OUTER_GAP + 1 + TICK_OUTER_WIDTH
        outer_med = float(np.median(f1080[TICK_Y0:TICK_Y1, ox0:ox1, :3].astype(np.float32).mean(axis=2)))
        above = f1080[TICK_Y0 - TICK_VERT_GAP - TICK_VERT_HEIGHT:TICK_Y0 - TICK_VERT_GAP, x - 1:x + 2, :3]
        below = f1080[TICK_Y1 + TICK_VERT_GAP:TICK_Y1 + TICK_VERT_GAP + TICK_VERT_HEIGHT, x - 1:x + 2, :3]
        vert = np.concatenate([above.reshape(-1, 3), below.reshape(-1, 3)], axis=0).astype(np.float32).mean(axis=1)
        vert_med = float(np.median(vert))
        if col_bright - min(outer_med, vert_med) >= TICK_CONTRAST_MIN:
            return True
    return False


def read_en(f1080: np.ndarray) -> Optional[dict]:
    """1920x1080 の BGR 画面から自分の EN ゲージを読む。
    {"en": 0〜100 の float（小数 1 桁）, "low": bool（赤）, "out": bool（EN 切れ）}、ゲージが無い・読めないときは None。
    EN 切れ（ゲージ全体が赤一色）のときは en = 0・low = True・out = True"""
    if (f1080 is None or f1080.ndim != 3
            or f1080.shape[0] != team_hud.H or f1080.shape[1] != team_hud.W or f1080.shape[2] < 3):
        return None
    # 端の目盛りはどちらか片方でよい（EN が満タンのときは、右の目盛りが中身とつながって周りより明るく見えず、見つからない。録画で確認）。
    # ゲージが無い場面は、下の「中身でも空きでもない列」の割合でも弾く
    if not (_has_tick(f1080, TICK_LEFT_X, is_left=True) or _has_tick(f1080, TICK_RIGHT_X, is_left=False)):
        return None

    strip = f1080[BAR_Y0:BAR_Y1, BAR_X0:BAR_X1, :3].astype(np.float32)
    col_bgr = strip.mean(axis=0)  # 各列の中心 5 行の平均色 (width, 3)
    b, g, r = col_bgr[:, 0], col_bgr[:, 1], col_bgr[:, 2]
    bright = col_bgr.mean(axis=1)
    chroma = col_bgr.max(axis=1) - col_bgr.min(axis=1)

    white_fill = (bright >= FILL_WHITE_BRIGHT_MIN) & (chroma <= FILL_WHITE_CHROMA_MAX)
    red_fill = (r >= FILL_RED_R_MIN) & (g <= FILL_RED_GB_MAX) & (b <= FILL_RED_GB_MAX)
    fill = white_fill | red_fill
    empty = (bright <= EMPTY_BRIGHT_MAX) & (chroma <= EMPTY_CHROMA_MAX)
    unknown = ~(fill | empty)

    if float(unknown.mean()) > UNKNOWN_RATIO_MAX:
        return None
    if float(red_fill.mean()) >= OUT_RED_RATIO_MIN:
        return {"en": 0.0, "low": True, "out": True}
    if float(red_fill.mean()) > RED_RATIO_MAX:
        return None

    # 段差の当てはめ: 境目 k（0〜width）ごとに「左側の中身の数 + 右側の空きの数」が最大になる位置を境目にする
    width = BAR_X1 - BAR_X0
    left_fill = np.concatenate(([0], np.cumsum(fill.astype(np.int32))))
    left_empty = np.concatenate(([0], np.cumsum(empty.astype(np.int32))))
    scores = left_fill + (int(left_empty[-1]) - left_empty)
    best_ks = np.flatnonzero(scores == scores.max())
    boundary = float(best_ks.mean())

    k = int(round(boundary))
    red_in_fill = int(red_fill[:k].sum())
    white_in_fill = int(white_fill[:k].sum())
    low = red_in_fill > 0 and red_in_fill >= white_in_fill

    return {"en": round(boundary / width * 100.0, 1), "low": low, "out": False}
