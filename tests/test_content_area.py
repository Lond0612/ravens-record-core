"""黒い帯の内側（ゲームの絵の範囲）を求める: screencap.find_content_rect / ContentLocator / game_area（v1.7.2〜）"""

import unittest
from unittest import mock

import numpy as np

from ravens_record_core.system import screencap


def picture(w: int, h: int, seed: int = 0) -> np.ndarray:
    """ゲームの絵の代わり（端まで明るい画素がある、まだらな画像）"""
    rng = np.random.default_rng(seed)
    return rng.integers(40, 220, size=(h, w, 3), dtype=np.uint8)


def boxed(w: int, h: int, rect: tuple) -> np.ndarray:
    """w x h の真っ黒な画像の rect の範囲に、絵を置く"""
    x0, y0, x1, y1 = rect
    img = np.zeros((h, w, 3), np.uint8)
    img[y0:y1, x0:x1] = picture(x1 - x0, y1 - y0)
    return img


def near(a, b, px=4) -> bool:
    return a is not None and all(abs(x - y) <= px for x, y in zip(a, b))


class FindContentRectTest(unittest.TestCase):
    def test_bands_on_all_sides(self):
        # モニター 2560x1440・ゲーム 2560x1080 のボーダーレス: 中央に 1920x1080
        img = boxed(2560, 1440, (320, 180, 2240, 1260))
        self.assertTrue(near(screencap.find_content_rect(img), (320, 180, 2240, 1260)))

    def test_left_and_right_only(self):
        img = boxed(2560, 1080, (320, 0, 2240, 1080))
        self.assertTrue(near(screencap.find_content_rect(img), (320, 0, 2240, 1080)))

    def test_top_and_bottom_only(self):
        img = boxed(1920, 1200, (0, 60, 1920, 1140))
        self.assertTrue(near(screencap.find_content_rect(img), (0, 60, 1920, 1140)))

    def test_no_bands(self):
        self.assertEqual(screencap.find_content_rect(picture(1920, 1080)), (0, 0, 1920, 1080))

    def test_full_width_ultrawide_is_kept(self):
        # 横いっぱいに描いている 21:9（帯が黒くない）は、そのまま（中央の 16:9 は menu_area が切る）
        self.assertEqual(screencap.find_content_rect(picture(3440, 1440)), (0, 0, 3440, 1440))

    def test_black_frame_is_undecided(self):
        self.assertIsNone(screencap.find_content_rect(np.zeros((1440, 2560, 3), np.uint8)))

    def test_dark_scene_with_small_light_is_not_band(self):
        img = np.zeros((1080, 1920, 3), np.uint8)
        img[980:1000, 1500:1800] = 200  # ロード画面の進行バーのような明かりだけ
        self.assertIsNone(screencap.find_content_rect(img))

    def test_off_centre_picture_is_not_band(self):
        img = boxed(2560, 1440, (0, 100, 1920, 1180))  # 16:9 だが中央に無い
        self.assertIsNone(screencap.find_content_rect(img))

    def test_wide_band_in_16_9_window_gives_centre_16_9(self):
        # 16:9 の窓に、ゲームが 21:9 の絵を上下の帯つきで描く（2026-11-30 の録画）: 帯の高さに合わせた中央の 16:9
        img = boxed(1920, 1080, (0, 129, 1920, 951))
        r = screencap.find_content_rect(img)
        self.assertTrue(near(r, (960 - 731, 129, 960 + 730, 951), px=8), r)

    def test_wide_band_and_lobby_box_give_same_rect(self):
        # ロビー（帯の高さの 16:9 の枠）と試合中（帯いっぱい）で、同じ範囲になる（確定が外れない）
        lobby = boxed(1920, 1080, (245, 138, 1674, 942))
        match = boxed(1920, 1080, (0, 138, 1920, 942))
        self.assertTrue(near(screencap.find_content_rect(lobby), screencap.find_content_rect(match), px=8))

    def test_corner_overlay_does_not_break_bars(self):
        # 帯の隅に FPS 表示などの小さな明るい文字があっても、帯とみなす（2026-11-30 の実機: 右上の「60 FPS」）
        for rect in ((245, 138, 1674, 942), (0, 138, 1920, 942)):
            img = boxed(1920, 1080, rect)
            img[2:14, 1880:1918] = 255  # 右上
            img[1066:1078, 2:60] = 255  # 左下
            r = screencap.find_content_rect(img)
            self.assertTrue(near(r, (245, 138, 1674, 942), px=8), (rect, r))

    def test_thin_wide_strip_is_not_band(self):
        img = boxed(1920, 1080, (0, 400, 1920, 680))  # 暗い場面の中の、細長い明るい帯
        self.assertIsNone(screencap.find_content_rect(img))

    def test_non_16_9_picture_is_not_band(self):
        img = boxed(2560, 1440, (640, 180, 1920, 1260))  # 中央だが 16:9 ではない
        self.assertIsNone(screencap.find_content_rect(img))


class ContentLocatorTest(unittest.TestCase):
    def setUp(self):
        self.t = 0.0
        self.loc = screencap.ContentLocator(clock=lambda: self.t)

    def feed(self, img, times: int, step: float = 0.5):
        out = None
        for _ in range(times):
            out = self.loc.rect(img)
            self.t += step
        return out

    def test_locks_after_repeated_detection_and_keeps_through_dark_frames(self):
        img = boxed(2560, 1440, (320, 180, 2240, 1260))
        self.assertTrue(near(self.loc.rect(img), (320, 180, 2240, 1260)))  # 確定する前でも、見つかった範囲を使う（2026-11-30〜）
        locked = self.feed(img, 5)
        self.assertTrue(near(locked, (320, 180, 2240, 1260)))
        dark = np.zeros_like(img)
        for _ in range(20):
            self.assertEqual(self.loc.rect(dark), locked)  # 暗転では確定を保つ
            self.t += 0.5

    def test_unlocks_when_resolution_changes_in_same_window(self):
        self.feed(boxed(2560, 1440, (320, 180, 2240, 1260)), 6)
        self.assertEqual(self.feed(picture(2560, 1440), 40), (0, 0, 2560, 1440))

    def test_sizes_are_kept_separately(self):
        a = boxed(2560, 1440, (320, 180, 2240, 1260))
        b = picture(1920, 1080)
        for _ in range(6):
            self.loc.rect(a)
            self.loc.rect(b)
            self.t += 0.5
        self.assertTrue(near(self.loc.rect(a), (320, 180, 2240, 1260)))
        self.assertEqual(self.loc.rect(b), (0, 0, 1920, 1080))


class ContentLocatorThrottleTest(unittest.TestCase):
    def test_probes_at_most_every_probe_sec_before_locked(self):
        t = [0.0]
        loc = screencap.ContentLocator(clock=lambda: t[0])
        dark = np.zeros((1080, 1920, 3), np.uint8)
        with mock.patch.object(screencap, "find_content_rect", wraps=screencap.find_content_rect) as spy:
            for _ in range(100):  # 1 秒の間に 100 回呼ばれても
                loc.rect(dark)
                t[0] += 0.01
        self.assertLessEqual(spy.call_count, 5)


class GameAreaTest(unittest.TestCase):
    def setUp(self):
        self.t = 0.0
        patcher = mock.patch.object(screencap, "_locator", screencap.ContentLocator(clock=lambda: self.t))
        patcher.start()
        self.addCleanup(patcher.stop)

    def settle(self, img):
        for _ in range(6):
            screencap.game_area(img)
            self.t += 0.5

    def test_bands_on_all_sides_are_trimmed_once_settled(self):
        img = boxed(2560, 1440, (320, 180, 2240, 1260))
        area, trimmed = screencap.game_area(img)
        self.assertTrue(trimmed)  # 比率は 16:9 でも、確定する前から切る（ロビーにいる短い間に読めるように。2026-11-30〜）
        self.settle(img)
        area, trimmed = screencap.game_area(img)
        self.assertTrue(trimmed)
        self.assertTrue(abs(area.shape[1] - 1920) <= 4 and abs(area.shape[0] - 1080) <= 4)

    def test_menu_area_uses_the_trimmed_picture(self):
        img = boxed(2560, 1440, (320, 180, 2240, 1260))
        self.settle(img)
        area, trimmed = screencap.menu_area(img)
        self.assertTrue(trimmed)
        self.assertTrue(abs(area.shape[1] - 1920) <= 4)

    def test_hud_area_is_center_16_9_on_wide_full_picture(self):
        """横いっぱいに描いている 7680x1440（帯が黒くない）でも、対戦中の表示は中央の 16:9 で読む。16:9 はそのまま"""
        area, trimmed = screencap.hud_area(picture(7680, 1440))
        self.assertTrue(trimmed)
        self.assertEqual(area.shape[:2], (1440, 2560))
        area, trimmed = screencap.hud_area(picture(1920, 1080))
        self.assertFalse(trimmed)
        self.assertEqual(area.shape[:2], (1080, 1920))

    def test_left_right_bands_are_trimmed_before_settled(self):
        # 比率が 16:9 でなければ、確定する前から比率で切る（これまでどおり）
        area, trimmed = screencap.game_area(boxed(2560, 1080, (320, 0, 2240, 1080)))
        self.assertTrue(trimmed)
        self.assertEqual(area.shape[:2], (1080, 1920))

    def test_plain_16_9_is_untouched(self):
        img = picture(1920, 1080)
        self.settle(img)
        area, trimmed = screencap.game_area(img)
        self.assertFalse(trimmed)
        self.assertIs(area, img)


class FrameBlackCheckTest(unittest.TestCase):
    def test_is_black_accepts_none(self):
        # 帯の判定用の関数が同じ名前で上書きしていて、None で例外になっていた
        self.assertTrue(screencap._is_black(None))
        self.assertTrue(screencap._is_black(np.zeros((90, 160, 3), np.uint8)))
        self.assertFalse(screencap._is_black(picture(160, 90)))


if __name__ == "__main__":
    unittest.main()
