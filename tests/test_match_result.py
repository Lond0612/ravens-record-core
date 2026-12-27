"""
スコアを読めなかった試合の勝敗の推測と、試合が流れたとみなすことのテスト

  - レートが変わっていなければ DRAW（順位は、ほかの人の試合でも動くので手がかりにしない。2026-11 に、順位の
    302 → 303 から LOSE と記録していた）
  - レートを読めなかったときだけ、順位で推測する
  - スコアが無く、レートも変わっていない試合は、流れたとみなす（読み取りの問題にしない）

実行: python -m unittest tests.test_match_result
"""

import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import importlib  # noqa: E402

ms = importlib.import_module("ravens_record_core.match_session")
post_match = importlib.import_module("ravens_record_core.monitor.post_match")


def session(score=None, rate=(None, None), position=(None, None)):
    s = ms.MatchSession()
    if score is not None:
        s.score_my, s.score_enemy = score
    s.rate_before, s.rate_after = rate
    s.rate_position_before, s.rate_position_after = position
    return s


class ResultTest(unittest.TestCase):
    def test_score_decides(self):
        self.assertEqual(session(score=(2, 1), rate=(1500, 1490)).result, "WIN")
        self.assertEqual(session(score=(0, 2)).result, "LOSE")

    def test_rate_change_decides_without_score(self):
        self.assertEqual(session(rate=(1500, 1508)).result, "WIN")
        self.assertEqual(session(rate=(1500, 1494)).result, "LOSE")

    def test_unchanged_rate_is_draw_even_if_position_moved(self):
        self.assertEqual(session(rate=(1522, 1522), position=(302, 303)).result, "DRAW")
        self.assertEqual(session(rate=(1522, 1522), position=(303, 302)).result, "DRAW")

    def test_position_is_used_only_without_rate(self):
        self.assertEqual(session(rate=(None, None), position=(302, 300)).result, "WIN")
        self.assertEqual(session(rate=(1522, None), position=(300, 302)).result, "LOSE")
        self.assertEqual(session().result, "DRAW")


class OtherMatchTest(unittest.TestCase):
    def test_late_banner_after_map_timeout_is_discarded_once(self):
        from ravens_record_core.detectors import score_detector
        from ravens_record_core.monitor import loop, map_detection

        ctx = mock.Mock()
        monitor = loop.Monitor(ctx)
        monitor.screen = mock.Mock()
        monitor.detector_process = mock.Mock(returncode=0)
        monitor.detector_process.poll.return_value = 0
        s = monitor.match_session = session()
        with (mock.patch.object(map_detection, "MapDetectionSession") as detector,
              mock.patch.object(map_detection, "capture_frame_with_fallback"),
              mock.patch.object(map_detection, "is_process_running", return_value=True),
              mock.patch.object(map_detection, "log")):
            result = detector.return_value.step.return_value
            result.state = map_detection.PreMatchSequenceState.TIMEOUT
            result.just_transitioned = False
            monitor._detect_map(skip=False)
        self.assertTrue(s.map_timed_out)
        started = 1700000000.0
        with mock.patch.object(ms.time, "time", return_value=started), mock.patch.object(ms, "_log_info"):
            s.mark_match_started()
        flow = {"rounds": [{"start_t": started + 646, "limit": 300}]}
        with (tempfile.TemporaryDirectory() as tmp, mock.patch.object(score_detector, "log"),
              mock.patch.object(post_match, "_wait_for_lobby_return", return_value=False),
              mock.patch.object(post_match, "_read_rate_after") as rate,
              mock.patch.object(s, "close") as save, mock.patch.object(ms, "_log_warn"),
              mock.patch.object(loop, "log"), mock.patch.object(post_match, "log")):
            s.score_log_path = str(Path(tmp) / "score.json")
            score_detector.save_match_log(2, 0, s.score_log_path, basis="end_banner", flow=flow, banner_empty_boxes=True)
            self.assertTrue(monitor._on_unknown_screen())
            self.assertFalse(monitor._on_unknown_screen())
            save.assert_not_called()
            rate.assert_not_called()
        ctx.hooks.on_match_saved.assert_not_called()
        ctx.hooks.on_match_settled.assert_called_once_with(s, post_match.VERDICT_ABORTED, None)
        self.assertTrue(s.is_closed)
        self.assertIsNone(monitor.match_session)
        monitor.screen.set_active.assert_called_once_with(True)

    def test_requires_all_signs_in_first_round(self):
        s = session(score=(2, 0))
        s.map_timed_out = s.banner_empty_boxes = True
        s.score_basis = "end_banner"
        s.score_started_at = 1000
        late = {"start_t": 1600, "limit": 121}
        s.flow = {"rounds": [late]}
        self.assertTrue(post_match._suspect_other_match(s))
        for key, value in [("map_timed_out", False), ("banner_empty_boxes", False), ("score_basis", "result_screen"),
                           ("score_started_at", None), ("score_enemy", None), ("flow", None)]:
            with self.subTest(key=key), mock.patch.object(s, key, value):
                self.assertFalse(post_match._suspect_other_match(s))
        for first in ({"start_t": 1599.9, "limit": 300}, {"start_t": 1600, "limit": 120},
                      {"start_t": 1600}, {"limit": 300}):
            s.flow = {"rounds": [first, late]}
            self.assertFalse(post_match._suspect_other_match(s))


class AbortedTest(unittest.TestCase):
    def test_no_score_and_unchanged_rate_is_aborted(self):
        self.assertTrue(post_match.match_aborted(session(rate=(1522, 1522))))

    def test_not_aborted(self):
        self.assertFalse(post_match.match_aborted(session(score=(1, 2), rate=(1522, 1522))))  # スコアがある
        self.assertFalse(post_match.match_aborted(session(rate=(1522, 1516))))               # レートが動いた
        self.assertFalse(post_match.match_aborted(session(rate=(1522, None))))               # 対戦後を読めなかった
        self.assertFalse(post_match.match_aborted(session(rate=(None, None))))

    def test_quick_lobby_return_without_score_is_aborted(self):
        # S ランク以外（レートで比べられない）: 相手の切断などで、試合の開始からすぐロビーへ戻された
        s = session()
        s.in_match_sec = 48.0
        self.assertTrue(post_match.match_aborted(s))

    def test_long_match_without_score_is_not_aborted(self):
        s = session()
        s.in_match_sec = post_match.ABORTED_SHORT_SEC + 1
        self.assertFalse(post_match.match_aborted(s))  # ふつうの長さの試合でスコアを読めなかった（読み取りの問題）

    def test_quick_return_with_score_is_not_aborted(self):
        s = session(score=(0, 2))
        s.in_match_sec = 30.0
        self.assertFalse(post_match.match_aborted(s))

    def test_in_match_sec_from_lobby_return(self):
        s = ms.MatchSession()
        self.assertIsNone(s.in_match_sec)
        s.note_lobby_return()
        self.assertIsNone(s.in_match_sec)  # 試合が始まっていない
        s.mark_match_started()
        s.note_lobby_return()
        self.assertGreaterEqual(s.in_match_sec, 0.0)


if __name__ == "__main__":
    unittest.main()
