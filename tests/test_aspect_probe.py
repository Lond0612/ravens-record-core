"""
画面の縦横比の記録（aspect_probe）のテスト
実行: python -m unittest discover -s tests -v
"""

import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from ravens_record_core import runtime  # noqa: E402
from ravens_record_core.system import aspect_probe  # noqa: E402


def frame(w, h, value=80):
    return np.full((h, w, 3), value, np.uint8)


class AspectProbeTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.env = mock.patch.dict(os.environ, {"RRC_DATA_DIR": self.tmp.name})
        self.env.start()
        # 設定は最初に読んだときのもので固定されるため、このテストの一時フォルダで読み直す（ほかのテストのフォルダに書かないように）
        self.saved_config = runtime._config
        runtime._config = None
        aspect_probe._logged = False

    def tearDown(self):
        runtime._config = self.saved_config
        self.env.stop()
        self.tmp.cleanup()

    def test_size_and_kind(self):
        self.assertEqual(aspect_probe.size_text(frame(1920, 1080)), "1920x1080")
        self.assertFalse(aspect_probe.is_unsupported(frame(1920, 1080)))
        self.assertFalse(aspect_probe.is_unsupported(frame(2560, 1440)))
        self.assertTrue(aspect_probe.is_unsupported(frame(3440, 1440)))   # 横長で、ゲームが横いっぱい

    def test_black_bars_are_supported(self):
        img = frame(3440, 1440, 0)                                          # 左右に黒い帯、中央が 16:9
        bar = (3440 - 2560) // 2
        img[:, bar:bar + 2560] = 80
        self.assertFalse(aspect_probe.is_unsupported(img))

    def test_samples_are_saved_once_per_scene(self):
        aspect_probe.observe(frame(1920, 1080), "loading")
        self.assertFalse(aspect_probe.samples_dir().exists())
        aspect_probe.observe(frame(3440, 1440), "loading")
        aspect_probe.observe(frame(3440, 1440, 90), "loading")
        aspect_probe.observe(frame(3440, 1440), "after_match")
        names = sorted(p.name for p in aspect_probe.samples_dir().glob("*.png"))
        self.assertEqual(names, ["after_match_3440x1440.png", "loading_3440x1440.png"])


    def test_done_size_is_not_saved(self):
        aspect_probe.mark_done("3440x1440")
        aspect_probe.observe(frame(3440, 1440), "loading")
        aspect_probe.observe(frame(7680, 1440), "loading")
        names = sorted(p.name for p in aspect_probe.samples_dir().glob("*.png"))
        self.assertEqual(names, ["loading_7680x1440.png"])

    def test_near_16_9_window_is_supported(self):
        """16:9 に近いウィンドウ（1920x1061・1421x810 など）は、ゲームが引き伸ばして描くので対応済み（見本を集めない）"""
        for w, h in ((1920, 1061), (1908, 1049), (1920, 1048), (1421, 810)):
            self.assertFalse(aspect_probe.is_unsupported(frame(w, h)), (w, h))
        self.assertTrue(aspect_probe.is_unsupported(frame(2560, 1600)))  # 16:10 は対象外のまま

    def test_near_16_9_menu_is_not_cropped(self):
        """16:9 に近い横長は、中央を切り出さずに全体を使う（21:9 は中央の 16:9 を切り出す）"""
        from ravens_record_core.system import screencap
        area, cropped = screencap.menu_area(frame(1920, 1061))
        self.assertEqual((area.shape[1], area.shape[0], cropped), (1920, 1061, False))
        area, cropped = screencap.menu_area(frame(3440, 1440))
        self.assertEqual((area.shape[1], cropped), (2560, True))

    def test_in_match_has_its_own_done_marker(self):
        """試合中の場面はあとから足したので、ほかの場面を送り終えた大きさでも集める（送ったら別の印）"""
        aspect_probe.mark_done("3440x1440")
        aspect_probe.observe(frame(3440, 1440), "loading")
        aspect_probe.observe(frame(3440, 1440), aspect_probe.IN_MATCH_SCENE)
        names = sorted(p.name for p in aspect_probe.samples_dir().glob("*.png"))
        self.assertEqual(names, ["in_match_3440x1440.png"])
        (aspect_probe.samples_dir() / "in_match_3440x1440.png").unlink()
        aspect_probe.mark_done("3440x1440", aspect_probe.IN_MATCH_SCENE)
        aspect_probe.observe(frame(3440, 1440), aspect_probe.IN_MATCH_SCENE)
        self.assertEqual(list(aspect_probe.samples_dir().glob("*.png")), [])

    def test_team_match_scenes_have_their_own_done_markers(self):
        """チーム戦の試合中の場面も、ほかの場面や対戦中（in_match）を送り終えた大きさで集める（場面ごとに別の印）"""
        aspect_probe.mark_done("7680x1440")
        aspect_probe.mark_done("7680x1440", aspect_probe.IN_MATCH_SCENE)
        aspect_probe.observe(frame(7680, 1440), aspect_probe.TEAM_MATCH_SCENE)
        aspect_probe.observe(frame(7680, 1440), aspect_probe.TEAM_MATCH_LATE_SCENE)
        names = sorted(p.name for p in aspect_probe.samples_dir().glob("*.png"))
        self.assertEqual(names, ["team_match_7680x1440.png", "team_match_late_7680x1440.png"])
        for n in names:
            (aspect_probe.samples_dir() / n).unlink()
        aspect_probe.mark_done("7680x1440", aspect_probe.TEAM_MATCH_SCENE)
        aspect_probe.observe(frame(7680, 1440), aspect_probe.TEAM_MATCH_SCENE)
        self.assertEqual(list(aspect_probe.samples_dir().glob("*.png")), [])


if __name__ == "__main__":
    unittest.main()
