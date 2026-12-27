"""ロビーで「マッチングしています / 対戦を開始します」を読めないときの知らせ（status_unreadable）: 誤報を減らす決まり（画面は使わない）"""

import unittest
from unittest import mock

import cv2
import numpy as np

from ravens_record_core.detectors import match_status_detector as sd
from ravens_record_core.monitor import match_start


def strip(band: bool):
    img = np.zeros((54, 1113, 3), np.uint8)
    if band:
        cv2.putText(img, "Matchmaking", (800, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 255), 2)
    return img


def unread(band: bool):
    with mock.patch.object(sd, "keep_unread_strips", False):
        sd._note_read(strip(band), sd.StatusResult(status=None, raw_text=""))


class StreakTest(unittest.TestCase):
    def setUp(self):
        sd.reset_band_streak()

    def test_streak_survives_short_gaps_and_resets_on_long_ones(self):
        for _ in range(5):
            unread(True)
        unread(False)
        unread(False)            # 2 回までの切れ目は続いているとみなす（帯の点滅）
        for _ in range(3):
            unread(True)
        self.assertEqual(sd.health_snapshot()["band_unread_streak_max"], 8)
        for _ in range(3):
            unread(False)        # 3 回切れたら数え直す
        unread(True)
        self.assertEqual(sd.health_snapshot()["band_unread_streak_max"], 8)

    def test_recognized_read_resets_streak(self):
        for _ in range(4):
            unread(True)
        sd._note_read(np.zeros((4, 4, 3), np.uint8), sd.StatusResult(status="MATCHING", raw_text="マッチング"))
        unread(True)
        self.assertEqual(sd._streak["n"], 1)


class ReportTest(unittest.TestCase):
    def setUp(self):
        sd.reset_band_streak()
        self.ctx = mock.Mock(status_unreadable_reported=False)
        self.watcher = mock.Mock(status_read_count=0, context_mode="SINGLE", last_mode=None)

    def test_lines_and_frames_do_not_trigger_report(self):
        yellow = (0, 255, 255)
        with mock.patch.object(sd, "keep_unread_strips", True), mock.patch.object(sd, "_keep_strip"):
            start = sd.health_snapshot()["band_unread"]
            for height, width in ((54, 1113), (72, 1484)):
                line = np.zeros((height, width, 3), np.uint8)
                frame = line.copy()
                cv2.line(line, (20, 12), (width - 20, 12), yellow, 2)
                cv2.rectangle(frame, (60, 8), (width - 60, height - 8), yellow, 2)
                for i in range(60):
                    sd._note_read(line if i % 2 else frame, sd.StatusResult(None, ""))
            snapshot = sd.health_snapshot()
            self.assertEqual(snapshot["band_excluded"], 120)
            self.assertFalse(snapshot["band_last"]["visible"])
            self.assertEqual(snapshot["band_unread"], start)
            match_start._maybe_report_status_unreadable(self.ctx, self.watcher, 5160, snapshot["band_unread"] - start)
            self.ctx.hooks.on_issue.assert_not_called()

    def test_late_band_is_reported_once_with_wait_details(self):
        img = strip(True)
        with mock.patch.object(sd.time, "monotonic", return_value=100) as clock, \
             mock.patch.object(sd, "keep_unread_strips", True), mock.patch.object(sd, "_keep_strip"):
            sd.reset_band_streak()
            start = sd.health_snapshot()["band_unread"]
            for i in range(61):
                clock.return_value = 100 + 5101 + i
                sd._note_read(img, sd.StatusResult(None, ""))
                reads = sd.health_snapshot()["band_unread"] - start
                match_start._maybe_report_status_unreadable(self.ctx, self.watcher, 5101 + i, reads)
                if i == 58:
                    self.ctx.hooks.on_issue.assert_not_called()
            self.ctx.hooks.on_issue.assert_called_once()
            detail = self.ctx.hooks.on_issue.call_args.kwargs["detail"]["status_reader"]
            self.assertEqual(detail["band_first"]["elapsed_sec"], 5101)
            self.assertEqual(detail["band_last"]["elapsed_sec"], 5160)
            self.assertGreater(detail["band_last"]["components"], 1)
            self.assertGreater(detail["band_last"]["fraction"], sd.BAND_MIN_FRACTION)
            self.assertGreaterEqual(detail["band_last"]["xywh"][0], 800)
            sd.reset_band_streak()
            snapshot = sd.health_snapshot()
            self.assertIsNone(snapshot["band_first"])
            self.assertIsNone(snapshot["band_last"])
            self.assertEqual(snapshot["band_excluded"], 0)

    def test_scattered_band_reads_are_not_reported(self):
        for _ in range(70):      # 60 回以上読めなかったが、続いてはいない（ロビーのほかの表示の黄色）
            unread(True)
            for _ in range(3):
                unread(False)
        match_start._maybe_report_status_unreadable(self.ctx, self.watcher, 1000.0, 70)
        self.ctx.hooks.on_issue.assert_not_called()

    def test_sustained_unreadable_band_is_reported(self):
        for _ in range(70):
            unread(True)
        match_start._maybe_report_status_unreadable(self.ctx, self.watcher, 1000.0, 70)
        self.ctx.hooks.on_issue.assert_called_once()


if __name__ == "__main__":
    unittest.main()
