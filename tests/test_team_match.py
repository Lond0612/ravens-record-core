"""チーム戦（v1.8〜）: リザルト画面の読み取りの組み立てと、記録の流れ（画面は使わない）"""

import unittest
from datetime import datetime, timezone
from unittest import mock

from ravens_record_core.detectors import team_match
from ravens_record_core.detectors.team_match import TeamResult
from ravens_record_core.hooks import Hooks
from ravens_record_core.monitor import team


def result(own_side="ALPHA", outcomes=("lose", "win"), points=(610, 847), own_points=335, map_match="LOCステーション31"):
    r = TeamResult(outcomes=dict(zip(("ALPHA", "BETA"), outcomes)), points=dict(zip(("ALPHA", "BETA"), points)),
                   own_side=own_side, own_points=own_points)
    if map_match:
        r.map_raw, r.map_match, r.map_score, r.map_lang = map_match, map_match, 1.0, "ja"
    return r


class ParseTest(unittest.TestCase):
    def test_points(self):
        self.assertEqual(team_match.parse_points("610PT"), 610)
        self.assertEqual(team_match.parse_points("1,119PT"), 1119)
        self.assertEqual(team_match.parse_points("847 PT"), 847)
        self.assertIsNone(team_match.parse_points("PT"))
        self.assertIsNone(team_match.parse_points(""))
        self.assertIsNone(team_match.parse_points("123456PT"))  # 桁が多すぎる: 読み誤り


class TeamResultTest(unittest.TestCase):
    def test_result_from_own_side_outcome(self):
        self.assertEqual(result().result, "lose")
        self.assertEqual(result(own_side="BETA").result, "win")

    def test_result_from_points_when_outcome_unread(self):
        self.assertEqual(result(outcomes=(None, None), points=(900, 800)).result, "win")
        self.assertEqual(result(outcomes=(None, None), points=(700, 700)).result, "draw")
        self.assertIsNone(result(outcomes=(None, None), points=(700, None)).result)
        self.assertIsNone(result(own_side=None).result)

    def test_merge_fills_missing(self):
        a = result(outcomes=(None, "win"), points=(None, 847), own_points=None, map_match=None)
        a.own_side = None
        a.merge(result())
        self.assertEqual((a.outcomes, a.points, a.own_side, a.own_points, a.map_match),
                         ({"ALPHA": "lose", "BETA": "win"}, {"ALPHA": 610, "BETA": 847}, "ALPHA", 335, "LOCステーション31"))
        self.assertTrue(a.complete)


class PointsCheckTest(unittest.TestCase):
    """陣営の合計の読み落とし（実機: 「717PT」を 17 と読んだ）を、3 人の和と試合中の表示で直す"""

    def result(self, beta_total):
        return TeamResult(outcomes={"ALPHA": "win", "BETA": "lose"}, points={"ALPHA": 869, "BETA": beta_total}, own_side="ALPHA",
                          own_points=225, rows={"ALPHA": [357, 287, 225], "BETA": [266, 231, 220]})

    def test_verified(self):
        r = self.result(717)
        self.assertTrue(r.all_verified)
        self.assertEqual(r.settle_points(869, 700), [])
        self.assertEqual(r.points["BETA"], 717)

    def test_dropped_digit_fixed_by_row_sum_and_hud(self):
        r = self.result(17)
        self.assertFalse(r.verified("BETA"))
        self.assertEqual(len(r.settle_points(869, 717)), 1)
        self.assertEqual(r.points["BETA"], 717)

    def test_one_zero_corrected_only_when_row_sum_and_hud_agree(self):
        r = self.result(717)
        r.points["ALPHA"] = 0
        self.assertEqual(r.settle_points(850, 717, "win"), [])
        self.assertEqual(r.points["ALPHA"], 0)
        self.assertEqual(len(r.settle_points(869, 717, "win")), 1)
        self.assertEqual(r.points["ALPHA"], 869)

    def test_voided_keeps_both_zeros_even_when_row_sums_and_hud_agree(self):
        r = self.result(0)
        r.points["ALPHA"] = 0
        r.outcomes = {}
        self.assertEqual(r.settle_points(869, 717), [])
        self.assertEqual(r.points, {"ALPHA": 0, "BETA": 0})
        self.assertEqual(r.result, "draw")

    def test_no_agreement_keeps_screen_value(self):
        r = self.result(17)
        r.rows["BETA"][2] = None
        self.assertEqual(r.settle_points(869, 717), [])
        self.assertEqual(r.points["BETA"], 17)

    def test_merge_prefers_verified(self):
        r = self.result(17)
        r.merge(self.result(717))
        self.assertEqual(r.points["BETA"], 717)


class PayloadTest(unittest.TestCase):
    at = datetime(2026, 11, 22, 12, 9, 58, tzinfo=timezone.utc)

    def payload(self, *args):
        return team_match.build_payload(self.at, self.at, *args, None, None, "1.8.0")

    def test_from_result_screen(self):
        p = self.payload(result(own_side="BETA"), None, "ALPHA")
        self.assertEqual((p["result"], p["result_basis"], p["own_side"], p["own_points"], p["opp_points"], p["own_score"]),
                         ("win", "result_screen", "BETA", 847, 610, 335))
        self.assertEqual(p["map_hint"], {"match": "LOCステーション31", "score": 1.0, "lang": "ja"})
        self.assertNotIn("match_id", p)  # 試合の ID は読まない・入れない
        self.assertNotIn("own_place", p)  # チームの中での順位は記録しない

    def test_banner_only(self):
        p = self.payload(None, "win", "BETA")
        self.assertEqual((p["result"], p["result_basis"], p["own_side"], p["own_points"], p["map_hint"]), ("win", "banner", "BETA", None, None))

    def test_nothing_read(self):
        self.assertIsNone(self.payload(None, None, None)["result"])

    def test_unknown_side_checks_banner_without_assigning_rows(self):
        r = TeamResult(rows={"ALPHA": [900, None, None]})
        for own, opp, expected in ((0, 901, (None, 901)), (800, 901, (None, None)), (800, 700, (800, 700))):
            p = self.payload(r, "win", None)
            team_match.fill_hud_points(p, r, {"own": own, "opp": opp})
            self.assertIsNone(p["own_side"])
            self.assertEqual((p["own_points"], p["opp_points"]), expected)

    def test_hud_checks_rows_and_keeps_measured_zero(self):
        for rows, value, expected in (([273, 100, None], 350, None), ([273, 100, 50], 500, None),
                                      ([273, 100, 50], 423, 423)):
            r = TeamResult(points={"ALPHA": 0}, rows={"BETA": rows})
            p = self.payload(r, "win", "BETA")
            team_match.fill_hud_points(p, r, {"own": value, "opp": 100})
            self.assertEqual((p["own_points"], p["opp_points"]), (expected, 0))

    def test_own_row_missing_uses_hud_side_outcome(self):
        # 自分の行の白い枠が見つからない（own_side None）が、試合中の画面で読んだ陣営の勝敗がリザルト画面にある
        r = result(own_side=None)
        r.outcomes = {"ALPHA": "lose", "BETA": "win"}
        p = self.payload(r, "win", "BETA")
        self.assertEqual((p["result"], p["result_basis"], p["own_side"], p["own_points"], p["opp_points"], p["own_score"]),
                         ("win", "result_screen", "BETA", 847, 610, None))

    def test_own_row_missing_and_banner_disagrees_uses_banner(self):
        r = result(own_side=None)
        r.outcomes = {"ALPHA": "lose", "BETA": "win"}
        p = self.payload(r, "lose", "BETA")
        self.assertEqual((p["result"], p["result_basis"]), ("lose", "banner"))


class Recorder(Hooks):
    def __init__(self):
        self.calls = []

    def on_team_match_started(self):
        self.calls.append("started")

    def on_team_match(self, payload, path):
        self.calls.append("saved")
        return True

    def on_team_match_ended(self, payload):
        self.calls.append(("ended", payload is not None))


class FlowTest(unittest.TestCase):
    def setUp(self):
        self.hooks = Recorder()
        self.ctx = mock.Mock(hooks=self.hooks)
        self.ctx.config.app_version = "1.8.0"
        for p in (mock.patch.object(team, "start_loading_watcher"), mock.patch.object(team, "stop_loading_watcher"),
                  mock.patch.object(team.matchlog, "write_team_match", return_value=None)):
            p.start()
            self.addCleanup(p.stop)

    def run_flow(self, ended, rate=(None, "not_s_rank", None)):
        with mock.patch.object(team, "_read_rate_before", return_value=rate), \
             mock.patch.object(team, "_watch_until_result", return_value=ended), \
             mock.patch.object(team, "_wait_for_team_lobby", return_value=True) as lobby, \
             mock.patch.object(team, "_read_rate_after", return_value=(1810, 455)):
            return team.record_team_match(self.ctx), lobby

    def test_saved_with_result(self):
        payload, lobby = self.run_flow((result(), None, "ALPHA"))
        self.assertEqual(payload["result"], "lose")
        self.assertEqual(self.hooks.calls, ["started", "saved", ("ended", True)])
        lobby.assert_not_called()  # S ランクでなければ、対戦後のレートは読まない

    def test_s_rank_reads_rate_after(self):
        payload, lobby = self.run_flow((result(), None, "ALPHA"), rate=(1800, None, 467))
        self.assertEqual((payload["rate_before"], payload["rate_after"]), (1800, 1810))
        self.assertEqual((payload["place_before"], payload["place_after"]), (467, 455))

    def test_not_saved_when_match_did_not_finish(self):
        payload, _ = self.run_flow(None)
        self.assertIsNone(payload)
        self.assertEqual(self.hooks.calls, ["started", ("ended", False)])

    def test_ended_is_called_even_when_monitoring_fails(self):
        with mock.patch.object(team, "_record", side_effect=RuntimeError("x")):
            with self.assertRaises(RuntimeError):
                team.record_team_match(self.ctx)
        self.assertEqual(self.hooks.calls, ["started", ("ended", False)])

    def test_partial_result_keeps_win_and_timeline_without_zero_total(self):
        r = TeamResult(points={"BETA": 901}, rows={"ALPHA": [273, None, None], "BETA": [472, 252, 177]})
        timeline = team.TeamTimeline()
        timeline.started = True
        timeline.fields["opp"].value = 901
        timeline.changes.append((170.0, "opp", 0, 901))
        with mock.patch.object(team, "_capture", return_value=None), mock.patch.object(team, "TeamTimeline", return_value=timeline):
            p, _ = self.run_flow((r, "win", "ALPHA"))
        self.assertEqual((p["result"], p["result_basis"], p["own_points"], p["opp_points"]), ("win", "banner", None, 901))
        self.assertIn(["p", 170.0, 0, 901, 0, 0, 901], p["timeline"])

    def test_row_sum_and_hud_agree_but_contradict_banner(self):
        r = TeamResult(own_side="ALPHA", points={"BETA": 901}, rows={"ALPHA": [300, 300, 200]})
        with mock.patch.object(team, "_capture", return_value=None), \
                mock.patch.object(team.TeamTimeline, "hud_totals", return_value={"own": 800, "opp": 902}):
            p, _ = self.run_flow((r, "win", "ALPHA"))
        self.assertEqual((p["result"], p["own_points"], p["opp_points"]), ("win", None, 901))

    def test_missing_result_screen_falls_back_to_hud_totals(self):
        fake_timeline = mock.MagicMock()
        fake_timeline.hud_totals.return_value = {"own": 820, "opp": 540}
        fake_timeline.finish.return_value = None
        fake_timeline.start_epoch.return_value = None
        with mock.patch.object(team, "TeamTimeline", return_value=fake_timeline):
            payload, _ = self.run_flow((None, "win", "ALPHA"))
        self.assertEqual(payload["result"], "win")
        self.assertEqual(payload["result_basis"], "banner")
        self.assertEqual((payload["own_points"], payload["opp_points"]), (820, 540))


class DimmedResultTest(unittest.TestCase):
    """ランクポイント変動のダイアログで暗くなったリザルト画面"""

    def test_own_frame(self):
        self.assertTrue(team_match._is_own_frame(207.9, 110.0))   # ふだん
        self.assertTrue(team_match._is_own_frame(53.0, 29.2))     # 暗くなったとき（差 24・比 1.8）
        self.assertFalse(team_match._is_own_frame(110.0, 103.7))  # 枠のない行どうし
        self.assertFalse(team_match._is_own_frame(29.2, 25.8))
        self.assertFalse(team_match._is_own_frame(12.0, 5.0))     # 真っ暗（差が小さい）

    def test_voided(self):
        r = TeamResult(points={"ALPHA": 0, "BETA": 0})
        self.assertTrue(r.voided)
        self.assertFalse(TeamResult(points={"ALPHA": 0, "BETA": 120}).voided)
        self.assertFalse(TeamResult(points={"ALPHA": None, "BETA": 0}).voided)
        self.assertFalse(TeamResult().voided)

    def test_stretch_dim(self):
        import numpy as np
        dim = np.full((20, 40, 3), 20, np.uint8)
        dim[5:15, 10:30] = 55   # 暗くなった文字
        out = team_match._stretch_dim(dim)
        self.assertGreaterEqual(int(out.max()), 200)
        bright = dim.copy()
        bright[5:15, 10:30] = 220
        self.assertIs(team_match._stretch_dim(bright), bright)


class WatchUntilResultThrottleTest(unittest.TestCase):
    """残り時間が表示されている試合中はリザルト判定を省き、HUD 消失直後から 0.3 秒間隔で検出する"""

    def test_skips_result_while_timer_visible_and_polls_fast_when_hud_gone(self):
        import numpy as np

        ctx = mock.Mock(trigger_exe="game.exe")
        ctx.stop_requested.return_value = False
        now = [0.0]
        sleeps: list[float] = []
        # 1 回目: ロード中 (timer_visible=False) → 2・3 回目: 試合中 (timer_visible=True) →
        # 4 回目: HUD 消失 (timer_visible=False) → 5 回目: リザルト画面
        timer_states = [True, True, True, False]
        frame = np.zeros((1080, 1920, 3), np.uint8)
        timeline = mock.MagicMock()
        timeline.started = False
        timeline.timer_visible = False

        def observe(_wall, _frame):
            visible = timer_states.pop(0) if timer_states else False
            timeline.timer_visible = visible
            if visible:
                timeline.started = True

        timeline.observe.side_effect = observe
        result_checks = []
        expected = result()

        def read_result(_frame, with_map=True):
            result_checks.append(len(sleeps))
            return expected if len(result_checks) >= 3 else None

        def fake_sleep(sec):
            sleeps.append(sec)
            now[0] += sec

        with mock.patch.object(team, "is_process_running", return_value=True), \
                mock.patch.object(team, "_capture", return_value=frame), \
                mock.patch.object(team.time, "monotonic", side_effect=lambda: now[0]), \
                mock.patch.object(team.time, "sleep", side_effect=fake_sleep), \
                mock.patch.object(team.team_match, "read_team_result", side_effect=read_result), \
                mock.patch.object(team, "_read_result_screen", return_value=expected), \
                mock.patch.object(team.match_end, "read_own_side", return_value="ALPHA"), \
                mock.patch.object(team, "detect_current_screen_mode", return_value=mock.Mock(mode=None)):
            out = team._watch_until_result(ctx, started=0.0, timeline=timeline)

        self.assertIsNotNone(out)
        self.assertIs(out[0], expected)
        # 2・3 回目（timer_visible=True の間）はリザルト判定が呼ばれない
        self.assertEqual(result_checks, [0, 3, 4])
        # HUD が消えた直後（4 回目の sleep）は 0.3 秒（BANNER_POLL_SEC）になる
        self.assertEqual(sleeps[-1], team.BANNER_POLL_SEC)


if __name__ == "__main__":
    unittest.main()
