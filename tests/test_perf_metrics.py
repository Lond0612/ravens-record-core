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


    @unittest.skipUnless(os.name == "nt", "Windows の共有カウンター")
    def test_windows_counter_failure_keeps_capture_backend(self):
        import numpy as np
        import pywintypes

        from ravens_record_core.system import screencap

        error = pywintypes.error(5, "WaitForSingleObject", "test")
        with patch("win32event.CreateMutex", side_effect=error):
            local = perf.Counters()
        self.assertIsNone(local.name)
        local.add("mode", 0.1)
        self.assertEqual(local.take()["mode"][0], 1)
        src = screencap.FrameSource()
        state = Mock(minimized=False, foreground=True, width=32, height=32)
        image = np.full((32, 32, 3), 127, np.uint8)
        with patch.object(screencap, "window_state", return_value=state), \
                patch.object(src, "_order", return_value=["dxgi", "printwindow"]), \
                patch.object(src, "_grab_with", return_value=image) as grab, \
                patch.object(perf.counts._event, "WaitForSingleObject", side_effect=error) as wait:
            self.assertIs(src.grab(1), image)
            grab.assert_called_once_with("dxgi", state)
            self.assertFalse(src._disabled_until)
            wait.assert_called_once_with(perf.counts._mutex, 0)
            self.assertIsNone(perf.counts.take())

    def test_original_exception_survives_metric_failure(self):
        original = ValueError("capture")
        with patch.object(perf.counts, "add", side_effect=RuntimeError("metrics")):
            with self.assertRaises(ValueError) as raised:
                perf.measure("mode", Mock(side_effect=original))
            self.assertIs(raised.exception, original)
            self.assertEqual(perf.measure("mode", lambda: 42), 42)

    def test_reporter_detaches_event_before_signalling(self):
        reporter = perf.Reporter(Mock())
        event = reporter._stop = Mock()
        event.set.side_effect = lambda: self.assertIsNone(reporter._stop)
        reporter.stop()
        reporter.stop()
        event.set.assert_called_once()


class HoldOnlyTests(unittest.TestCase):
    def test_foreground_and_window_changes(self):
        from ravens_record_core.monitor import loop

        monitor = loop.Monitor(Mock())
        state = Mock(monitor=12, client=(0, 0, 800, 600), mode="windowed", foreground=True, minimized=False)
        self.enterContext(patch.object(loop, "log"))
        self.enterContext(patch.object(loop, "find_target_window", return_value=42))
        self.enterContext(patch.object(loop.screencap, "window_state", return_value=state))
        dxgi = self.enterContext(patch.object(loop.screencap, "DesktopDuplication"))
        monitor._hold_only()
        state.client = (0, 0, 1024, 768)
        monitor._hold_only()
        state.mode = "borderless"
        monitor._hold_only()
        self.assertEqual(dxgi.call_count, 3)
        self.assertEqual(dxgi.return_value.close.call_count, 2)
        state.foreground = False
        monitor._hold_only()
        monitor._hold_only()
        self.assertEqual(dxgi.return_value.close.call_count, 3)
        self.assertIsNone(monitor._held_dxgi)
        state.foreground = True
        monitor._hold_only()
        self.assertEqual(dxgi.call_count, 4)

    def test_stops_children_before_metrics(self):
        from ravens_record_core.monitor import loop

        monitor = loop.Monitor(Mock())
        score = self.enterContext(patch.object(monitor, "stop_score_detector"))
        custom = self.enterContext(patch.object(loop, "stop_custom_score_detector"))
        loading = self.enterContext(patch.object(loop, "stop_loading_watcher"))
        screen = self.enterContext(patch.object(loop, "stop_screen_watcher"))
        with patch.object(monitor._perf, "stop", side_effect=RuntimeError()), self.assertRaises(RuntimeError):
            monitor.stop_everything()
        for stop in (score, custom, loading, screen):
            stop.assert_called_once()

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
        state.return_value.foreground = True
        state.return_value.minimized = False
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
