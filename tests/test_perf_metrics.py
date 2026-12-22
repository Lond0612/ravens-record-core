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
