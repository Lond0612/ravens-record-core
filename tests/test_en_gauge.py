"""自分の EN ゲージの読み取り（en_gauge）: 合成した 1080p の画面で残量・赤・目盛り・背景の弾きを確かめる（画面は撮らない）"""

from __future__ import annotations

import unittest

import numpy as np

from ravens_record_core.detectors import en_gauge, team_hud

# テストで描く BGR の色
COLOR_BG = (25, 25, 25)
COLOR_TICK = (230, 230, 225)
COLOR_FILL_WHITE = (220, 215, 200)
COLOR_FILL_RED = (40, 40, 220)
COLOR_EMPTY = (60, 60, 60)
COLOR_BRIGHT_BG = (130, 130, 130)  # 空き（115 以下）でも中身（150 以上）でもない明るさ
COLOR_IMP_YELLOW = (130, 225, 252)


def _make_frame(
    pct: float | None = None,
    fill_color: tuple[int, int, int] = COLOR_FILL_WHITE,
    left_tick: bool = True,
    right_tick: bool = True,
    bg: tuple[int, int, int] = COLOR_BG,
    empty_color: tuple[int, int, int] = COLOR_EMPTY,
) -> np.ndarray:
    """1920x1080 の合成画面を作る（暗い背景に、左右の目盛りと左から pct% の中身・残りは暗い灰色）"""
    f = np.full((team_hud.H, team_hud.W, 3), bg, np.uint8)
    if left_tick:
        f[917:924, en_gauge.TICK_LEFT_X] = COLOR_TICK
    if right_tick:
        f[917:924, en_gauge.TICK_RIGHT_X] = COLOR_TICK
    if pct is not None:
        x0, x1 = en_gauge.BAR_X0, en_gauge.BAR_X1
        fill_w = int(round((x1 - x0) * pct / 100.0))
        f[917:924, x0:x1] = empty_color
        if fill_w > 0:
            f[917:924, x0:x0 + fill_w] = fill_color
    return f


class ReadEnTest(unittest.TestCase):
    def test_reads_white_en_levels(self):
        for pct in (0, 10, 50, 100):
            with self.subTest(pct=pct):
                out = en_gauge.read_en(_make_frame(pct=pct))
                self.assertIsNotNone(out)
                self.assertAlmostEqual(out["en"], float(pct), delta=2.0)
                self.assertFalse(out["low"])

    def test_reads_red_low_en(self):
        out = en_gauge.read_en(_make_frame(pct=20, fill_color=COLOR_FILL_RED))
        self.assertIsNotNone(out)
        self.assertAlmostEqual(out["en"], 20.0, delta=2.0)
        self.assertTrue(out["low"])

    def test_rejects_excessive_red(self):
        """赤い中身が 40% を超え、赤一色（85% 以上）に届かないときは、赤い光の重なりとして None"""
        self.assertIsNone(en_gauge.read_en(_make_frame(pct=60, fill_color=COLOR_FILL_RED)))

    def test_full_red_is_en_out(self):
        """ゲージ全体が赤一色なら EN 切れ（回復待ち）: en = 0・out = True"""
        out = en_gauge.read_en(_make_frame(pct=100, fill_color=COLOR_FILL_RED))
        self.assertEqual(out, {"en": 0.0, "low": True, "out": True})
        self.assertFalse(en_gauge.read_en(_make_frame(pct=50))["out"])

    def test_rejects_missing_ticks(self):
        """左右の端の目盛りが両方とも無ければ None。片方あれば読む（満タンのときは右の目盛りが中身とつながって見つからない）"""
        self.assertIsNone(en_gauge.read_en(_make_frame(pct=50, left_tick=False, right_tick=False)))
        self.assertAlmostEqual(en_gauge.read_en(_make_frame(pct=50, left_tick=False, right_tick=True))["en"], 50, delta=2)
        self.assertAlmostEqual(en_gauge.read_en(_make_frame(pct=100, left_tick=True, right_tick=False))["en"], 100, delta=2)

    def test_rejects_bright_unclassified_background(self):
        """景色が明るくて中身にも空きにも分けられない列が 30% を超えたら None"""
        f = _make_frame(pct=50)
        mid = (en_gauge.BAR_X0 + en_gauge.BAR_X1) // 2
        f[917:924, en_gauge.BAR_X0:mid] = COLOR_BRIGHT_BG
        self.assertIsNone(en_gauge.read_en(f))

        # 画面全体が一様に白く光っているときも目盛りとして誤認しない
        self.assertIsNone(en_gauge.read_en(np.full((team_hud.H, team_hud.W, 3), 240, np.uint8)))

    def test_ignores_upper_impact_bar_and_point_noise(self):
        """すぐ上の衝撃値のバー（黄色）や空の部分の小さなノイズには引っ張られない"""
        f = _make_frame(pct=50)
        f[897:902, 750:1170] = COLOR_IMP_YELLOW
        f[917:924, 1100:1105] = COLOR_FILL_WHITE
        out = en_gauge.read_en(f)
        self.assertIsNotNone(out)
        self.assertAlmostEqual(out["en"], 50.0, delta=2.0)
        self.assertFalse(out["low"])

    def test_wrong_frame_size_returns_none(self):
        self.assertIsNone(en_gauge.read_en(np.zeros((100, 100, 3), np.uint8)))
        self.assertIsNone(en_gauge.read_en(None))


if __name__ == "__main__":
    unittest.main()
