"""負荷を下げた読み取り・探し方が、以前と同じ結果になるか（画面は撮らない）

  - team_hud.read_targets: 細い縦の帯だけをグレーにしても、画面全体をグレーにしたときと同じ
  - single_hud.read_bars: AP が空のときの枠の判定（周りだけグレーにする）が、画面全体をグレーにしたときと同じ。上のバーの行は 1 回だけ計算する
  - rate_digits / shape_match: 正規化しておいたテンプレートとの内積が、以前の正規化相互相関と同じ
  - monitor.base.is_process_running: 名前だけで列挙し、名前を取得できないときだけ実行ファイルの場所を見る
  - gamewindow / score_detector: 1 回の列挙で同じプロセスの名前を何度も取得しない。見つけたウィンドウを覚えておく
  - match_status_detector.detect_status: 文字の無い範囲では Tesseract を呼ばない
  - ScreenStateWatcher: capture_fn を渡すと、1 回の読み取りで 1 回だけ撮って、両方の読み取りに渡す
"""

from __future__ import annotations

import unittest
from types import SimpleNamespace
from unittest import mock

import cv2
import numpy as np
import psutil

from ravens_record_core.detectors import match_status_detector as ms
from ravens_record_core.detectors import score_detector as sd
from ravens_record_core.detectors import single_hud, team_hud
from ravens_record_core.detectors.screen_state_watcher import ScreenStateWatcher
from ravens_record_core.monitor import base
from ravens_record_core.ocr import rate_digits, shape_match
from ravens_record_core.system import gamewindow


def _ref_score(a: np.ndarray, b: np.ndarray) -> float:
    """以前の正規化相互相関（rate_digits・shape_match の _score）"""
    a = a - a.mean()
    b = b - b.mean()
    denom = float(np.sqrt((a * a).sum() * (b * b).sum()))
    return float((a * b).sum() / denom) if denom > 0 else 0.0


def _ref_read_targets(f: np.ndarray) -> dict[str, list[int]]:
    """以前の read_targets（画面全体をグレーにして読む）"""
    g = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY).astype(np.float32)
    out = {}
    for side, x in team_hud.TARGET_X.items():
        counts = []
        for y0 in team_hud.TARGET_SLOT_Y[side]:
            n = 0
            for dy in team_hud.TARGET_SEG_DY:
                if team_hud.target_contrast(g, x, y0 + dy) < team_hud.TARGET_LIT:
                    break
                n += 1
            counts.append(n)
        out[side] = counts
    return out


def _ref_has_frame_at(gray: np.ndarray, x0: int, x1: int, ix0: int, ix1: int, y: int) -> bool:
    """以前の _has_frame_at（画面全体のグレーで読む）"""
    h, w = gray.shape
    bar_h = team_hud.TA_BAR_H
    if y < 2 or y + bar_h + 2 > h or x0 < 2 or x1 + 2 > w:
        return False
    inner = gray[y:y + bar_h, ix0:ix1]
    inner_med = float(np.median(inner))
    if inner_med >= single_hud.AP_EMPTY_INNER_MAX:
        return False
    thresh = max(inner_med + single_hud.AP_FRAME_CONTRAST, single_hud.AP_FRAME_MIN_BRIGHT)
    top_edge = gray[y - 2:y, ix0:ix1].max(axis=0)
    bot_edge = gray[y + bar_h:y + bar_h + 2, ix0:ix1].max(axis=0)
    if (float((top_edge >= thresh).mean()) >= single_hud.AP_FRAME_RATIO_MIN
            and float((bot_edge >= thresh).mean()) >= single_hud.AP_FRAME_RATIO_MIN):
        return True
    left_edge = gray[y:y + bar_h, x0 - 2:x0 + single_hud.BAR_X_MARGIN].max(axis=1)
    right_edge = gray[y:y + bar_h, x1 - single_hud.BAR_X_MARGIN:x1 + 2].max(axis=1)
    return int((left_edge >= thresh).sum()) >= 2 and int((right_edge >= thresh).sum()) >= 2


def _hud_frame(rng: np.random.Generator) -> np.ndarray:
    """暗い背景に、AP が空のバーの枠と、被ターゲット数の目盛りを、ばらばらに描いた画面"""
    f = rng.integers(0, 60, (team_hud.H, team_hud.W, 3), dtype=np.uint8)
    for side in ("own", "opp"):
        x0, x1 = team_hud.TA_BAR_X[side]
        y = team_hud.TA_AP_Y[side][0] + int(rng.integers(-4, 4))
        c = int(rng.integers(30, 200))
        if rng.integers(0, 2):
            f[y - 2:y, x0:x1] = c
            f[y + 3:y + 5, x0:x1] = c
        else:
            f[y:y + 3, x0 - 2:x0 + 3] = c
            f[y:y + 3, x1 - 3:x1 + 2] = c
        x = team_hud.TARGET_X[side]
        for y0 in team_hud.TARGET_SLOT_Y[side]:
            for dy in team_hud.TARGET_SEG_DY[:int(rng.integers(0, 4))]:
                f[y0 + dy:y0 + dy + 16, x - 1:x + 2] = int(rng.integers(40, 255))
    return f


class TeamHudTargetsTest(unittest.TestCase):
    def test_same_as_full_frame_gray(self):
        rng = np.random.default_rng(1)
        lit = 0
        for _ in range(40):
            f = _hud_frame(rng)
            got = team_hud.read_targets(f)
            self.assertEqual(got, _ref_read_targets(f))
            lit += sum(sum(v) for v in got.values())
        self.assertGreater(lit, 0)  # 光っているマスも確かめている

    def test_slot_templates_are_built_once(self):
        want = {k[len("slot"):]: v for k, v in team_hud._TEMPLATES.items() if k.startswith("slot")}
        self.assertEqual(set(team_hud._SLOT_TEMPLATES), set(want))


class SingleHudBarsTest(unittest.TestCase):
    def test_frame_check_same_as_full_frame_gray(self):
        rng = np.random.default_rng(2)
        found = 0
        for _ in range(40):
            f = _hud_frame(rng)
            gray = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)
            for side in ("own", "opp"):
                x0, x1 = team_hud.TA_BAR_X[side]
                ix0, ix1 = x0 + single_hud.BAR_X_MARGIN, x1 - single_hud.BAR_X_MARGIN
                for dy in single_hud.AP_SEARCH_DY:
                    y = team_hud.TA_AP_Y[side][0] + dy
                    want = _ref_has_frame_at(gray, x0, x1, ix0, ix1, y)
                    self.assertEqual(single_hud._has_frame_at(f, x0, x1, ix0, ix1, y), want)
                    found += want
        self.assertGreater(found, 0)

    def test_frame_check_near_the_edges(self):
        f = np.full((team_hud.H, team_hud.W, 3), 200, np.uint8)
        self.assertFalse(single_hud._has_frame_at(f, 10, 40, 13, 37, 1))                      # 上の端
        self.assertFalse(single_hud._has_frame_at(f, 1, 40, 4, 37, 100))                      # 左の端
        self.assertFalse(single_hud._has_frame_at(f, 10, team_hud.W - 1, 13, team_hud.W - 4, 100))  # 右の端

    def test_upper_bar_rows_are_computed_once_per_side(self):
        f = np.zeros((team_hud.H, team_hud.W, 3), np.uint8)
        for side in ("own", "opp"):
            x0, x1 = team_hud.TA_BAR_X[side]
            ay = team_hud.TA_AP_Y[side][0]
            f[ay:ay + team_hud.TA_BAR_H, x0:x0 + (x1 - x0) // 2] = (255, 255, 240)
        upper_x = {team_hud.TA_BAR_X[s] for s in ("own", "opp")}
        calls: list[tuple] = []
        real = single_hud._bar_hsv

        def spy(img, x0, x1, y):
            calls.append((x0, x1, y))
            return real(img, x0, x1, y)

        with mock.patch.object(single_hud, "_bar_hsv", side_effect=spy):
            out = single_hud.read_bars(f)
        self.assertAlmostEqual(out["own"]["ap"], 50.0, delta=2.5)
        upper = [c for c in calls if (c[0], c[1]) in upper_x]
        self.assertEqual(len(upper), len(set(upper)))  # 同じ行を 2 回計算しない
        self.assertLessEqual(len(upper), 2 * (len(single_hud.IMP_SEARCH_DY) + 1))


class TemplateScoreTest(unittest.TestCase):
    def test_score_matches_previous_formula(self):
        rng = np.random.default_rng(3)
        for shape in ((28, 20), (24, 66), (5, 5)):
            for _ in range(20):
                a = rng.random(shape, dtype=np.float32)
                b = rng.random(shape, dtype=np.float32)
                self.assertAlmostEqual(shape_match._score(a, b), _ref_score(a, b), places=5)
                self.assertAlmostEqual(rate_digits._score(a, b), _ref_score(a, b), places=5)
        flat = np.full((4, 4), 0.5, np.float32)
        self.assertEqual(shape_match._score(flat, rng.random((4, 4), dtype=np.float32)), 0.0)

    def test_template_unit_is_cached_per_array(self):
        t = np.arange(12, dtype=np.float32).reshape(3, 4)
        u1 = shape_match.template_unit(t)
        self.assertIs(shape_match.template_unit(t), u1)
        self.assertAlmostEqual(float(np.dot(u1, u1)), 1.0, places=5)
        other = t * 2 + 1  # 別の配列は、別に計算する
        self.assertIsNot(shape_match.template_unit(other), u1)

    def test_shape_scores_match_previous(self):
        rng = np.random.default_rng(4)
        templates = {"A": [rng.random((24, 60), dtype=np.float32), rng.random((24, 64), dtype=np.float32)],
                     "B": [rng.random((24, 62), dtype=np.float32)],
                     "C": [rng.random((24, 200), dtype=np.float32)]}  # 縦横の比が違う（比べない）
        for _ in range(10):
            target = rng.random((24, int(rng.integers(55, 70))), dtype=np.float32)
            got = shape_match.scores(target, templates)
            want: dict[str, float] = {}
            aspect = target.shape[1] / target.shape[0]
            for label, samples in templates.items():
                for s in samples:
                    sa = s.shape[1] / s.shape[0]
                    if abs(aspect - sa) > sa * shape_match.MAX_ASPECT_DIFF:
                        continue
                    r = cv2.resize(target, (s.shape[1], s.shape[0]), interpolation=cv2.INTER_LINEAR)
                    want[label] = max(want.get(label, -1.0), _ref_score(r, s))
            self.assertEqual(set(got), set(want))
            for k in want:
                self.assertAlmostEqual(got[k], want[k], places=5)

    def test_classify_glyph_matches_previous(self):
        rng = np.random.default_rng(5)
        size = (rate_digits.GLYPH_H, rate_digits.GLYPH_W)
        templates = {str(d): [rng.random(size, dtype=np.float32) for _ in range(2)] for d in range(10)}
        with mock.patch.object(rate_digits, "TEMPLATES", templates):
            for _ in range(10):
                glyph = rng.integers(0, 256, (int(rng.integers(10, 40)), int(rng.integers(5, 25))), dtype=np.uint8)
                target = rate_digits.normalize_glyph(glyph)
                want = max(((d, _ref_score(target, s)) for d, ss in templates.items() for s in ss), key=lambda kv: kv[1])
                got = rate_digits.classify_glyph(glyph)
                self.assertEqual(got[0], want[0])
                self.assertAlmostEqual(got[1], want[1], places=5)


class _Proc:
    def __init__(self, name, exe=None, exe_error=None):
        self.info = {"name": name}
        self._exe, self._exe_error = exe, exe_error
        self.exe_calls = 0

    def exe(self):
        self.exe_calls += 1
        if self._exe_error is not None:
            raise self._exe_error
        return self._exe


class IsProcessRunningTest(unittest.TestCase):
    def run_with(self, procs, target="game.exe"):
        with mock.patch.object(base.psutil, "process_iter", return_value=procs) as it:
            result = base.is_process_running(target)
        it.assert_called_once_with(["name"])  # 'exe' は列挙のときに求めない
        return result

    def test_name_match_does_not_read_exe(self):
        procs = [_Proc("other.exe"), _Proc("GAME.exe")]
        self.assertTrue(self.run_with(procs))
        self.assertEqual(sum(p.exe_calls for p in procs), 0)

    def test_exe_is_read_only_when_name_is_missing(self):
        named = _Proc("other.exe", exe="C:/x/game.exe")
        unnamed = _Proc(None, exe="C:/Games/AC6/game.exe")
        self.assertTrue(self.run_with([named, unnamed]))
        self.assertEqual(named.exe_calls, 0)
        self.assertEqual(unnamed.exe_calls, 1)

    def test_exe_errors_are_skipped(self):
        procs = [_Proc("", exe_error=psutil.AccessDenied(1)), _Proc(None, exe_error=OSError("gone")), _Proc("other.exe")]
        self.assertFalse(self.run_with(procs))


class WindowSearchTest(unittest.TestCase):
    def test_process_name_is_fetched_once_per_pid(self):
        pids = {1: 10, 2: 10, 3: 10, 4: 20}
        with mock.patch.object(gamewindow, "_window_pid", side_effect=lambda h: pids[h]), \
             mock.patch.object(gamewindow, "process_name", side_effect=lambda pid: {10: "browser.exe", 20: "game.exe"}[pid]) as pn:
            names: dict = {}
            found = [h for h in pids if gamewindow.is_game_window(h, "game.exe", names)]
        self.assertEqual(found, [4])
        self.assertEqual(pn.call_count, 2)

    def test_target_window_cache(self):
        alive = {"ok": True}
        with mock.patch.object(sd, "find_target_window", return_value=111) as find, \
             mock.patch.object(sd.win32gui, "IsWindow", side_effect=lambda h: alive["ok"]), \
             mock.patch.object(sd.win32gui, "IsWindowVisible", return_value=True):
            cache = sd.TargetWindowCache("game.exe", research_sec=5.0)
            self.assertEqual(cache.get(0.0), 111)
            self.assertEqual(cache.get(0.2), 111)
            self.assertEqual(cache.get(4.9), 111)
            self.assertEqual(find.call_count, 1)        # 覚えている間は探さない
            self.assertEqual(cache.get(5.0), 111)
            self.assertEqual(find.call_count, 2)        # 一定の間隔で探し直す
            alive["ok"] = False
            cache.get(5.2)
            self.assertEqual(find.call_count, 3)        # 閉じたら、すぐに探し直す

    def test_not_found_is_searched_every_time(self):
        with mock.patch.object(sd, "find_target_window", return_value=None) as find:
            cache = sd.TargetWindowCache("game.exe")
            self.assertIsNone(cache.get(0.0))
            self.assertIsNone(cache.get(0.2))
            self.assertEqual(find.call_count, 2)


class StatusTesseractGuardTest(unittest.TestCase):
    def setUp(self):
        from ravens_record_core.detectors import match_status_detector as detector
        from ravens_record_core.system import perf

        self.enterContext(mock.patch.object(detector, "_idle_ocr", perf.IdleOcrGate("status")))

    def test_dark_roi_does_not_start_tesseract(self):
        roi = np.zeros((54, 1113, 3), np.uint8)
        with mock.patch.object(ms.ocr_shapes, "read", return_value=None), \
             mock.patch.object(ms, "_ocr_langs", "eng"), \
             mock.patch.object(ms.pytesseract, "image_to_string") as tess:
            result = ms.detect_status(roi)
        tess.assert_not_called()
        self.assertIsNone(result.status)

    def test_roi_with_text_still_uses_tesseract(self):
        roi = np.zeros((54, 400, 3), np.uint8)
        cv2.putText(roi, "Matchmaking", (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (60, 230, 250), 2)
        with mock.patch.object(ms.ocr_shapes, "read", return_value=None), \
             mock.patch.object(ms, "_ocr_langs", "eng"), \
             mock.patch.object(ms.tesseract_setup, "ensure"), \
             mock.patch.object(ms.pytesseract, "image_to_string", return_value="Matchmaking") as tess:
            result = ms.detect_status(roi)
        tess.assert_called_once()
        self.assertEqual(result.status, "MATCHING")


class WatcherSharedCaptureTest(unittest.TestCase):
    def test_one_capture_is_shared(self):
        shot = (1234, np.zeros((4, 4, 3), np.uint8))
        capture = mock.Mock(return_value=shot)
        mode_fn = mock.Mock(return_value=SimpleNamespace(mode="SINGLE"))
        status_fn = mock.Mock(return_value=SimpleNamespace(status=None, raw_text=""))
        w = ScreenStateWatcher(mode_fn=mode_fn, status_fn=status_fn, capture_fn=capture)
        w.tick()
        capture.assert_called_once_with()
        mode_fn.assert_called_once_with(shot)
        status_fn.assert_called_once_with(shot)
        self.assertEqual(w.context_mode, "SINGLE")

    def test_without_capture_fn_calls_without_arguments(self):
        w = ScreenStateWatcher(mode_fn=lambda: SimpleNamespace(mode="TEAM"),
                               status_fn=lambda: SimpleNamespace(status=None, raw_text=""))
        w.tick()
        self.assertEqual(w.context_mode, "TEAM")

    def test_detectors_use_the_given_shot(self):
        from ravens_record_core.detectors import mode_detector as md
        img = np.zeros((1080, 1920, 3), np.uint8)
        with mock.patch.object(md, "find_target_window", side_effect=AssertionError("探し直した")), \
             mock.patch.object(ms, "find_target_window", side_effect=AssertionError("探し直した")), \
             mock.patch.object(md.screencap, "grab_client", side_effect=AssertionError("撮り直した")), \
             mock.patch.object(md, "detect_mode", return_value=md.ModeResult(mode="SINGLE", raw_text="")) as dm, \
             mock.patch.object(ms, "detect_status", return_value=ms.StatusResult(status="MATCHING", raw_text="")) as ds:
            self.assertEqual(md.detect_current_screen_mode("game.exe", shot=(1, img)).mode, "SINGLE")
            self.assertEqual(ms.detect_current_match_status("game.exe", shot=(1, img)).status, "MATCHING")
        self.assertEqual(dm.call_args[0][0].shape[:2], (int(1080 * md.MODE_ROI_PERCENT["height"]), int(1920 * md.MODE_ROI_PERCENT["width"])))
        self.assertEqual(ds.call_count, 1)


if __name__ == "__main__":
    unittest.main()
