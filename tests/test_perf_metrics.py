import os
import unittest
from unittest.mock import Mock, patch

from ravens_record_core.system import perf


class MetricsTests(unittest.TestCase):
    def setUp(self):
        counter = patch.object(perf, "counts", perf.Counters())
        counter.start()
        self.addCleanup(counter.stop)

    def test_elapsed_peak_skip_and_reset(self):
        with patch.object(perf.time, "perf_counter", side_effect=[1, 1.125, 2, 2.25]):
            self.assertEqual(perf.measure("mode", lambda: "secret"), "secret")
            with self.assertRaises(OSError):
                perf.measure("mode", Mock(side_effect=OSError()))
        perf.counts.add("mode")
        line = perf.summary()
        self.assertIn("mode=2/375.0/250.0/1", line)
        self.assertNotIn("secret", line)
        self.assertIn("mode=0/0.0/0.0/0", perf.summary())

    def test_one_line_per_five_minutes(self):
        log, stop = Mock(), Mock()
        stop.wait.side_effect = [False, True]
        perf.Reporter(log)._run(stop)
        stop.wait.assert_called_with(300)
        log.assert_called_once()
        self.assertNotIn("\n", log.call_args.args[0])

    @unittest.skipUnless(os.name == "nt", "Windows の子プロセス用")
    def test_child_counter_is_shared(self):
        self.assertTrue(perf.counts.name)
        with patch.dict(os.environ, {perf._ENV: perf.counts.name}):
            child = perf.Counters()
            child.add("dxgi", 0.25)
            self.assertIn("dxgi=1/250.0/250.0", perf.summary())
            child.data.close()


class HoldOnlyTests(unittest.TestCase):
    def test_no_capture_and_release_on_exit(self):
        from ravens_record_core.monitor import loop

        ctx = Mock()
        monitor = loop.Monitor(ctx)
        monitor.screen = Mock()
        monitor._perf = Mock()
        self.enterContext(patch.object(perf, "TEST", "hold_only"))
        self.enterContext(patch.object(loop, "log"))
        running = self.enterContext(patch.object(loop, "is_process_running", return_value=True))
        self.enterContext(patch.object(loop, "find_target_window", return_value=42))
        state = self.enterContext(patch.object(loop.screencap, "window_state"))
        state.return_value.monitor = 12
        dxgi = self.enterContext(patch.object(loop.screencap, "DesktopDuplication"))
        dxgi.return_value.hmonitor = 12
        detect = self.enterContext(patch.object(loop, "detect_current_screen_mode"))
        for _ in range(2):
            self.assertEqual(monitor.step(), loop.CHECK_INTERVAL_SEC)
        dxgi.assert_called_once_with(12)
        dxgi.return_value.grab.assert_not_called()
        detect.assert_not_called()
        monitor.screen.set_active.assert_called_with(False)
        running.return_value = False
        with patch.object(monitor, "_on_game_not_running"):
            monitor.step()
        dxgi.return_value.close.assert_called_once()
