"""実機・OCR言語データを使わず待機中の判定と起動回数を検証する。"""

import unittest
from unittest.mock import patch

import cv2
import numpy as np

from ravens_record_core.detectors import match_status_detector as status
from ravens_record_core.detectors import mode_detector as mode
from ravens_record_core.system import perf


class IdleOcrTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.object(perf, "TEST", ""))
        self.enterContext(patch.object(perf, "counts", perf.Counters()))
        self.enterContext(patch.object(status, "_ocr_langs", "eng"))
        self.enterContext(patch.object(mode, "_last_in_match_ocr", 0.0))
        for detector, name in ((mode, "mode"), (status, "status")):
            self.enterContext(patch.object(detector, "_idle_ocr", perf.IdleOcrGate(name)))
        self.enterContext(patch.object(mode.ocr_shapes, "read", return_value=None))
        self.enterContext(patch.object(mode.tesseract_setup, "ensure"))
        self.ocr = self.enterContext(patch.object(mode.pytesseract, "image_to_string", return_value=""))
        self.clock = self.enterContext(patch.object(perf.time, "monotonic", return_value=0))
        self.img = np.zeros((54, 400, 3), np.uint8)
        cv2.putText(self.img, "Matchmaking", (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 2)

    def test_ten_ticks(self):
        for t in range(10):
            self.clock.return_value = t
            status.detect_status(self.img)
            mode.detect_mode(self.img)
        rows = perf.counts.take()
        self.assertEqual(rows["mode"][::3], (8, 6))
        self.assertEqual(rows["status"][::3], (4, 6))

    def test_grayscale_rescue(self):
        status.detect_status(self.img)
        self.ocr.return_value = "Matchmaking"
        for t in range(1, 7):
            self.clock.return_value = t
            self.assertEqual(status.detect_status(self.img).status, "MATCHING" if t >= 3 else None)

    def test_weak_yellow_does_not_unlock_gray(self):
        faint = self.img.copy()
        faint[faint[:, :, 0] > 0] = (228, 251, 255)
        self.assertTrue(status._likely_band(faint))
        self.assertFalse(status.band_visible(faint))
        self.ocr.return_value = "Matchmaking"
        for _ in range(2):
            self.assertEqual(status.detect_status(faint).status, "MATCHING")
        self.assertIsNone(status.detect_status(self.img).status)

    def test_mode_success_unlocks_idle_only(self):
        self.ocr.side_effect = ["", "CUSTOM MATCH", "TEAM", "TEAM"]
        self.assertEqual(mode.detect_mode(self.img).mode, "CUSTOM")
        self.assertEqual(mode.detect_mode(self.img).mode, "TEAM")
        self.clock.return_value = 100
        self.assertEqual(mode.detect_mode(self.img, in_match=True).mode, "TEAM")
        self.assertIsNone(mode.detect_mode(self.img, in_match=True).mode)

    def test_ocr_always_keeps_shape_priority(self):
        perf.TEST = "ocr_always"
        for _ in range(3):
            status.detect_status(self.img)
            mode.detect_mode(self.img)
        self.assertEqual(self.ocr.call_count, 9)
        mode.ocr_shapes.read.return_value = "TEAM"
        self.assertEqual(mode.detect_mode(self.img).mode, "TEAM")
        self.assertEqual(self.ocr.call_count, 9)

    def test_idle_shape_restores_limit_without_resetting_time(self):
        self.ocr.return_value = "TEAM"
        self.assertEqual(mode.detect_mode(self.img).mode, "TEAM")
        self.clock.return_value = 1
        with patch.object(mode.ocr_shapes, "read", return_value="TEAM"):
            self.assertEqual(mode.detect_mode(self.img).mode, "TEAM")
        self.ocr.return_value = ""
        for t in range(1, 10):
            self.clock.return_value = t
            mode.detect_mode(self.img)
            self.assertEqual(self.ocr.call_count, 1 + 2 * (t // 3))

    def test_without_idle_shape_stays_unlimited_even_after_in_match_shape(self):
        self.ocr.return_value = "TEAM"
        mode.detect_mode(self.img)
        with patch.object(mode.ocr_shapes, "read", return_value="TEAM"):
            mode.detect_mode(self.img, in_match=True)
        self.ocr.return_value = ""
        for t in range(1, 6):
            self.clock.return_value = t
            mode.detect_mode(self.img)
            self.assertEqual(self.ocr.call_count, 1 + 2 * t)

    def test_in_match_ocr_does_not_unlock_idle(self):
        self.clock.return_value = 100
        mode.detect_mode(self.img)
        self.ocr.return_value = "TEAM"
        self.assertEqual(mode.detect_mode(self.img, in_match=True).mode, "TEAM")
        self.assertIsNone(mode.detect_mode(self.img).mode)
