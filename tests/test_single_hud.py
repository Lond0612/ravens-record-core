"""シングル戦の HUD 読み取り（single_hud）: 合成した画面でバーと残り時間の読み取りを確かめる（画面は撮らない）"""

from __future__ import annotations

import unittest
from unittest import mock

import cv2
import numpy as np

from ravens_record_core.detectors import single_hud, team_hud

# テストで描く BGR の色
COLOR_AP_WHITE = (255, 255, 240)
COLOR_IMP_YELLOW = (130, 225, 252)
COLOR_IMP_RED = (20, 20, 240)
COLOR_IMP_RED_HIGH_H = (60, 20, 240)
COLOR_TA = (255, 250, 188)
COLOR_FRAME = (90, 90, 90)


def _blank_1080() -> np.ndarray:
    return np.zeros((team_hud.H, team_hud.W, 3), np.uint8)


def _draw_bars(
    f: np.ndarray,
    side: str,
    ap_pct: float | None = None,
    imp_pct: float | None = None,
    dy: int = 0,
    imp_color: tuple[int, int, int] = COLOR_IMP_YELLOW,
) -> None:
    """合成画面に 1 番の欄の AP（左から）・衝撃値（中央から）の帯を描く"""
    x0, x1 = team_hud.TA_BAR_X[side]
    width = x1 - x0
    ay = team_hud.TA_AP_Y[side][0] + dy
    uy = team_hud.TA_UPPER_Y[side][0] + dy
    h = team_hud.TA_BAR_H

    if ap_pct is not None and ap_pct > 0:
        w = int(round(width * ap_pct / 100.0))
        f[ay:ay + h, x0:x0 + w] = COLOR_AP_WHITE
    if imp_pct is not None and imp_pct > 0:
        w = int(round(width * imp_pct / 100.0))
        cx = (x0 + x1) // 2
        lx = max(x0, cx - w // 2)
        rx = min(x1, lx + w)
        f[uy:uy + h, lx:rx] = imp_color


def _draw_empty_ap_frame(f: np.ndarray, side: str, dy: int = 0) -> None:
    """中身が暗い AP=0 のバーの枠線（上下・左右）を描く"""
    x0, x1 = team_hud.TA_BAR_X[side]
    ay = team_hud.TA_AP_Y[side][0] + dy
    h = team_hud.TA_BAR_H
    f[ay - 1, x0:x1] = COLOR_FRAME
    f[ay + h, x0:x1] = COLOR_FRAME
    f[ay:ay + h, x0] = COLOR_FRAME
    f[ay:ay + h, x1 - 1] = COLOR_FRAME


class ReadBarsTest(unittest.TestCase):
    def test_reads_ap_and_centered_impact(self):
        f = _blank_1080()
        _draw_bars(f, "own", ap_pct=70, imp_pct=30)
        _draw_bars(f, "opp", ap_pct=70, imp_pct=30)
        out = single_hud.read_bars(f)
        self.assertIsNotNone(out)
        for side in ("own", "opp"):
            self.assertAlmostEqual(out[side]["ap"], 70.0, delta=2.5)
            self.assertAlmostEqual(out[side]["imp"], 30.0, delta=2.5)

    def test_reads_bars_shifted_vertically_by_two_pixels(self):
        for dy in (-2, 2):
            with self.subTest(dy=dy):
                f = _blank_1080()
                _draw_bars(f, "own", ap_pct=70, imp_pct=30, dy=dy)
                _draw_bars(f, "opp", ap_pct=50, imp_pct=60, dy=dy)
                out = single_hud.read_bars(f)
                self.assertAlmostEqual(out["own"]["ap"], 70.0, delta=2.5)
                self.assertAlmostEqual(out["own"]["imp"], 30.0, delta=2.5)
                self.assertAlmostEqual(out["opp"]["ap"], 50.0, delta=2.5)
                self.assertAlmostEqual(out["opp"]["imp"], 60.0, delta=2.5)

    def test_orange_impact_is_counted(self):
        """たまったときの橙も衝撃値として数える"""
        f = _blank_1080()
        _draw_bars(f, "own", ap_pct=100, imp_pct=90, imp_color=(40, 120, 240))  # BGR の橙（H 10 前後）
        out = single_hud.read_bars(f)
        self.assertAlmostEqual(out["own"]["imp"], 90.0, delta=2.5)
        self.assertFalse(out["own"]["red"])

    def test_full_red_bar_is_red_not_impact(self):
        """バー全体が赤い（スタッガー中の見た目）は、衝撃値としては数えず red にする"""
        f = _blank_1080()
        _draw_bars(f, "own", ap_pct=100, imp_pct=100, imp_color=COLOR_IMP_RED)
        _draw_bars(f, "opp", ap_pct=100, imp_pct=100, imp_color=COLOR_IMP_RED_HIGH_H)
        out = single_hud.read_bars(f)
        for side in ("own", "opp"):
            self.assertEqual(out[side]["imp"], 0.0)
            self.assertTrue(out[side]["red"])
            self.assertFalse(out[side]["red_bg"])

    def test_ta_bar_returns_none_for_impact(self):
        f = _blank_1080()
        _draw_bars(f, "own", ap_pct=100, imp_pct=60, imp_color=COLOR_TA)
        # AP が空で上のバーが TA の色（実際の TA 展開中）: ap=0.0, imp=None
        _draw_bars(f, "opp", ap_pct=0, imp_pct=80, imp_color=COLOR_TA)
        out = single_hud.read_bars(f)
        self.assertAlmostEqual(out["own"]["ap"], 100.0, delta=1.0)
        self.assertIsNone(out["own"]["imp"])
        self.assertEqual(out["opp"]["ap"], 0.0)
        self.assertIsNone(out["opp"]["imp"])

    def test_no_bars_returns_none(self):
        out = single_hud.read_bars(_blank_1080())
        self.assertEqual(out, {side: {"ap": None, "imp": None, "red": False, "red_bg": False, "blue": 0.0} for side in ("own", "opp")})

    def test_empty_ap_with_frame_distinguished_from_no_bar(self):
        # バーの枠が見えていて中身が暗い（AP 0）は 0.0、枠が無い側は None
        f = _blank_1080()
        _draw_empty_ap_frame(f, "own", dy=-2)
        _draw_bars(f, "own", ap_pct=None, imp_pct=40, dy=-2)
        out = single_hud.read_bars(f)
        self.assertEqual(out["own"]["ap"], 0.0)
        self.assertAlmostEqual(out["own"]["imp"], 40.0, delta=2.5)
        self.assertIsNone(out["opp"]["ap"])
        self.assertIsNone(out["opp"]["imp"])

    def test_sparse_white_noise_returns_none(self):
        # 白の右端までの充填率が 80% 未満のノイズは AP バーとみなさない
        f = _blank_1080()
        _, x1 = team_hud.TA_BAR_X["own"]
        ay = team_hud.TA_AP_Y["own"][0]
        f[ay:ay + team_hud.TA_BAR_H, x1 - 15:x1 - 5] = COLOR_AP_WHITE
        out = single_hud.read_bars(f)
        self.assertIsNone(out["own"]["ap"])
        self.assertIsNone(out["own"]["imp"])

    def test_wrong_frame_size_returns_none(self):
        self.assertIsNone(single_hud.read_bars(np.zeros((100, 100, 3), np.uint8)))
        self.assertIsNone(single_hud.read_bars(None))


class ReadTimerTest(unittest.TestCase):
    def setUp(self):
        single_hud._timer_shift = (0, 0)
        single_hud._timer_search_skip = 0

    def tearDown(self):
        single_hud._timer_shift = (0, 0)
        single_hud._timer_search_skip = 0

    def test_skips_shift_search_for_a_while_after_failure(self):
        """周囲を探しても読めなかったあとは、TIMER_SEARCH_SKIP 回の呼び出しで周囲を探さない（残り時間の無い画面で重くしない）"""
        _, templates = self._synthetic_templates()
        f = _blank_1080()
        with mock.patch.object(team_hud, "_DIGITS", {"timer": templates}), \
                mock.patch.object(single_hud, "_read_timer_at", wraps=single_hud._read_timer_at) as at:
            self.assertIsNone(single_hud.read_timer(f))
            searched = at.call_count
            self.assertGreater(searched, 10)
            for _ in range(single_hud.TIMER_SEARCH_SKIP):
                self.assertIsNone(single_hud.read_timer(f))
            self.assertEqual(at.call_count, searched)  # この間は探さない
            self.assertIsNone(single_hud.read_timer(f))
            self.assertEqual(at.call_count, searched * 2)  # また探す

    @staticmethod
    def _synthetic_templates() -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
        """互いに直交する 4 種類の数字パターン（12x16 の生画像と正規化テンプレート）"""
        h, w = team_hud.CELL_H, team_hud.CELL_W
        raw: dict[str, np.ndarray] = {}
        for k in ("0", "1", "2", "3"):
            raw[k] = np.zeros((h, w), np.uint8)
        raw["0"][:, :w // 2] = 255
        raw["1"][:h // 2, :] = 255
        raw["2"][:h // 2, :w // 2] = 255
        raw["2"][h // 2:, w // 2:] = 255
        raw["3"][:, :3] = 255
        raw["3"][:, 6:9] = 255
        templates = {k: team_hud._unit(v.astype(np.float32)) for k, v in raw.items()}
        return raw, templates

    @staticmethod
    def _draw_timer_digits(f: np.ndarray, raw: dict[str, np.ndarray], text: str, dx: int, dy: int) -> None:
        y0, y1 = team_hud.TIMER_Y[0] + dy, team_hud.TIMER_Y[1] + dy
        for ch, (a, b) in zip(text, team_hud.TIMER_CELLS):
            cell = cv2.resize(raw[ch], (b - a, y1 - y0), interpolation=cv2.INTER_NEAREST)
            f[y0:y1, a + dx:b + dx] = cell[:, :, np.newaxis]

    def test_uses_team_hud_read_timer_first(self):
        f = _blank_1080()
        with mock.patch.object(team_hud, "read_timer", return_value=145) as m:
            self.assertEqual(single_hud.read_timer(f), 145)
        m.assert_called_once_with(f, 300)
        self.assertEqual(single_hud._timer_shift, (0, 0))

    def test_team_clock_shift_starts_timeline(self):
        from ravens_record_core.detectors.team_timeline import TeamTimeline

        raw, templates = self._synthetic_templates()
        f = _blank_1080()
        self._draw_timer_digits(f, raw, "0213", dx=6, dy=-4)
        timeline = TeamTimeline()
        with mock.patch.dict(team_hud._DIGITS, timer=templates), mock.patch.object(team_hud, "available", return_value=True):
            self.assertIsNone(team_hud.read_timer(f, 180))
            timeline.observe(100.0, f)
        self.assertTrue(timeline.started)
        self.assertEqual(timeline.last_t, 47.0)

    def test_searches_shift_and_remembers_it(self):
        raw, templates = self._synthetic_templates()
        f = _blank_1080()
        # (dx=+6, dy=-4) に "0213"（02:13 = 133 秒）を描く
        self._draw_timer_digits(f, raw, "0213", dx=6, dy=-4)
        with mock.patch.object(team_hud, "_DIGITS", {"timer": templates}):
            self.assertIsNone(team_hud.read_timer(f, 300))
            self.assertEqual(single_hud.read_timer(f), 133)
            self.assertEqual(single_hud._timer_shift, (6, -4))

            # 次回は記憶したずれを最初に試す（team_hud.read_timer へ落ちずに読める）
            with mock.patch.object(team_hud, "read_timer", side_effect=AssertionError("should use cached shift")):
                self.assertEqual(single_hud.read_timer(f), 133)

    def test_rejects_invalid_seconds_and_over_max_sec(self):
        f = _blank_1080()

        def read_fixed(digits: tuple[str, ...], max_sec: int) -> int | None:
            idx = 0

            def fake_best(_cell, _templates):
                nonlocal idx
                d = digits[idx % 4]
                idx += 1
                return d, 1.0

            with (
                mock.patch.object(team_hud, "_DIGITS", {"timer": {"0": None}}),
                mock.patch.object(team_hud, "norm_cell", side_effect=lambda c: c),
                mock.patch.object(team_hud, "_best", side_effect=fake_best),
            ):
                return single_hud.read_timer(f, max_sec=max_sec)

        # 03:20（200 秒）は max_sec=180 を超えるため None、max_sec=300 なら 200
        self.assertIsNone(read_fixed(("0", "3", "2", "0"), max_sec=180))
        self.assertEqual(read_fixed(("0", "3", "2", "0"), max_sec=300), 200)
        # 秒が 60 以上（01:60）は None
        self.assertIsNone(read_fixed(("0", "1", "6", "0"), max_sec=300))


if __name__ == "__main__":
    unittest.main()
