"""
いまいる対戦の種類（on_screen_mode。自分用オーバーレイの切り替え・隠すのに使う）の決め方のテスト
ゲームを使わない。Monitor の _update_screen_mode に、見出しの読み取りの結果を順に渡す。
実行: python -m unittest discover -s tests -v
"""

import sys
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from ravens_record_core.config import Config  # noqa: E402
from ravens_record_core.hooks import Hooks  # noqa: E402
from ravens_record_core.monitor import base as monitor_base  # noqa: E402
from ravens_record_core.monitor import loop as monitor_loop  # noqa: E402


class Recorder(Hooks):
    def __init__(self) -> None:
        self.modes = []

    def on_screen_mode(self, mode):
        self.modes.append(mode)


class ScreenModeTests(unittest.TestCase):
    def setUp(self):
        self.hooks = Recorder()
        ctx = monitor_base.MonitorContext(Config(trigger_exe="nonexistent_rrc_test.exe"), hooks=self.hooks)
        self.monitor = monitor_loop.Monitor(ctx)

    def feed(self, now, header, idle=True):
        self.monitor._update_screen_mode(now, header, idle)

    def test_lobbies_switch_mode(self):
        self.feed(0, "SINGLE")
        self.feed(5, "TEAM")
        self.feed(10, "CUSTOM")
        self.assertEqual(self.hooks.modes, ["single", "team", None])

    def test_short_gap_keeps_mode_long_gap_hides(self):
        self.feed(0, "SINGLE")
        self.feed(10, None)   # マッチング中・チャット中など、少しの間読めない
        self.assertEqual(self.hooks.modes, ["single"])
        self.feed(10 + monitor_loop.SCREEN_MODE_LOST_SEC, None)  # メニューなどへ移った
        self.assertEqual(self.hooks.modes, ["single", None])

    def test_match_in_progress_keeps_mode(self):
        self.feed(0, "SINGLE")
        self.feed(100, None, idle=False)  # 試合の途中は、見出しが無くても変えない
        self.assertEqual(self.hooks.modes, ["single"])

    def test_same_mode_is_reported_once(self):
        for t in range(5):
            self.feed(t, "TEAM")
        self.assertEqual(self.hooks.modes, ["team"])


class TeamInRankedMatchTests(unittest.TestCase):
    """ランクマッチの試合の途中で TEAM と読めたときに、チーム戦とみなすか（_team_confirmed_in_match）"""

    def setUp(self):
        ctx = monitor_base.MonitorContext(Config(trigger_exe="nonexistent_rrc_test.exe"), hooks=Hooks())
        self.monitor = monitor_loop.Monitor(ctx)

    def test_shape_read_is_trusted_at_once(self):
        self.assertTrue(self.monitor._team_confirmed_in_match("[形] TEAM", 0.0))

    def test_text_read_needs_two_reads(self):
        self.assertFalse(self.monitor._team_confirmed_in_match("RANK MATCH: TEAM", 0.0))
        self.assertTrue(self.monitor._team_confirmed_in_match("RANK MATCH: TEAM", 5.0))

    def test_text_reads_far_apart_are_not_trusted(self):
        self.assertFalse(self.monitor._team_confirmed_in_match("TEAM", 0.0))
        self.assertFalse(self.monitor._team_confirmed_in_match("TEAM", monitor_loop.TEAM_CONFIRM_SEC + 1))


class _FakeScreen:
    def __init__(self, context_mode=None):
        self.context_mode = context_mode
        self.active = False

    def set_active(self, active: bool) -> None:
        self.active = active

    def note_mode(self, mode) -> None:
        if mode in ("SINGLE", "TEAM", "CUSTOM"):
            self.context_mode = mode


class LobbyTransitionModeTests(unittest.TestCase):
    """ロビー間の遷移で、見出しが一時的に読めない（context_mode 経由）場合でも screen_mode が明示的に切り替わる"""

    def _make_monitor(self, initial_mode: str | None, context_mode: str | None):
        hooks = Recorder()
        ctx = monitor_base.MonitorContext(
            Config(trigger_exe="nonexistent_rrc_test.exe", record_team=True, record_custom=True),
            hooks=hooks,
        )
        mon = monitor_loop.Monitor(ctx)
        mon.screen = _FakeScreen(context_mode)
        mon.screen_mode = initial_mode
        mon.last_header_at = time.monotonic()
        return mon, hooks

    def test_team_to_single_via_context_switches_mode_and_transitions_immediately(self):
        mon, hooks = self._make_monitor(initial_mode="team", context_mode="TEAM")

        def leave_team_for_single(_ctx, screen):
            screen.context_mode = "SINGLE"

        with (
            patch.object(monitor_loop, "is_process_running", return_value=True),
            patch.object(monitor_loop, "detect_current_screen_mode", return_value=SimpleNamespace(mode=None, raw_text="")),
            patch.object(monitor_loop, "run_team_lobby", side_effect=leave_team_for_single),
            patch.object(mon, "_on_ranked_lobby") as on_ranked,
        ):
            wait1 = mon.step()
            self.assertEqual(wait1, 0.0)
            wait2 = mon.step()
            self.assertEqual(wait2, monitor_loop.CHECK_INTERVAL_SEC)
            on_ranked.assert_called_once()

        self.assertEqual(mon.screen_mode, "single")
        self.assertEqual(hooks.modes, ["single"])

    def test_single_to_team_via_context_switches_mode_and_transitions_immediately(self):
        mon, hooks = self._make_monitor(initial_mode="single", context_mode="SINGLE")

        def leave_single_for_team(_mode_result):
            mon.screen.context_mode = "TEAM"

        with (
            patch.object(monitor_loop, "is_process_running", return_value=True),
            patch.object(monitor_loop, "detect_current_screen_mode", return_value=SimpleNamespace(mode=None, raw_text="")),
            patch.object(mon, "_on_ranked_lobby", side_effect=leave_single_for_team),
            patch.object(monitor_loop, "run_team_lobby") as on_team,
        ):
            wait1 = mon.step()
            self.assertEqual(wait1, 0.0)
            wait2 = mon.step()
            self.assertEqual(wait2, monitor_loop.CHECK_INTERVAL_SEC)
            on_team.assert_called_once()

        self.assertEqual(mon.screen_mode, "team")
        self.assertEqual(hooks.modes, ["team"])

    def test_custom_room_via_context_hides_mode(self):
        mon, hooks = self._make_monitor(initial_mode="team", context_mode="CUSTOM")

        with (
            patch.object(monitor_loop, "is_process_running", return_value=True),
            patch.object(monitor_loop, "detect_current_screen_mode", return_value=SimpleNamespace(mode=None, raw_text="")),
            patch.object(monitor_loop, "run_custom_match_room") as on_custom,
        ):
            mon.step()
            on_custom.assert_called_once()

        self.assertIsNone(mon.screen_mode)
        self.assertEqual(hooks.modes, [None])


class InMatchParentPollThrottleTests(unittest.TestCase):
    """ScoreDetector 稼働中は親プロセスの detect_current_screen_mode を 3.0 秒間隔に間引きつつ、終了監視は 0.5 秒を維持する"""

    def test_throttles_mode_check_during_match_and_resumes_on_exit(self):
        ctx = monitor_base.MonitorContext(Config(trigger_exe="nonexistent_rrc_test.exe"), hooks=Hooks())
        mon = monitor_loop.Monitor(ctx)
        mon.screen = _FakeScreen("SINGLE")
        proc = SimpleNamespace(poll=lambda: None, returncode=0)
        mon.detector_process = proc
        now = [100.0]

        with patch.object(monitor_loop, "is_process_running", return_value=True), \
                patch.object(monitor_loop.time, "monotonic", side_effect=lambda: now[0]), \
                patch.object(monitor_loop, "detect_current_screen_mode",
                             return_value=SimpleNamespace(mode=None, raw_text="")) as detect:
            # 100.0〜103.0 を 0.5 秒刻みで 7 回実行 → 100.0 と 103.0 の 2 回だけ呼ばれる
            for step_i in range(7):
                now[0] = 100.0 + step_i * 0.5
                self.assertEqual(mon.step(), monitor_loop.IN_MATCH_INTERVAL_SEC)
            self.assertEqual(detect.call_count, 2)
            # ScoreDetector が終了した直後（103.5）は待たずに即チェックされる
            proc.poll = lambda: 0
            now[0] = 103.5
            mon.step()
            self.assertEqual(detect.call_count, 3)
            self.assertIsNone(mon.detector_process)


if __name__ == "__main__":
    unittest.main()
