"""チーム戦の試合の流れ（team_timeline）: 読み取りの結果を差し替えて、出来事と集計のまとめ方を確かめる（画面は使わない）"""

import unittest
from unittest import mock

import numpy as np

from ravens_record_core.detectors import team_timeline
from ravens_record_core.detectors.team_timeline import TeamTimeline


class Script:
    """1 回の observe ごとに、読み取りの結果を順に返す"""

    def __init__(self, steps):
        self.steps = steps
        self.i = -1

    def next(self):
        self.i += 1
        return self.steps[min(self.i, len(self.steps) - 1)]


def run(steps, emblem_scores=None, own_side="ALPHA", finals=(None, None, None), match_sec=180, timer_calls=None):
    """steps: [{"timer": 残り秒, "own":, "opp":, "score":, "feed": [(種類, 陣営, 番号)], "reboot": bool}]（1 秒ごと）"""
    s = Script(steps)
    cur = {}
    hud = team_timeline.team_hud
    patches = [
        mock.patch.object(hud, "available", return_value=True),
        mock.patch.object(hud, "to_1080", side_effect=lambda f: (cur.clear(), cur.update(s.next()), f)[2]),
        mock.patch.object(hud, "read_timer", side_effect=lambda f, max_sec=180: (timer_calls.append(max_sec) if timer_calls is not None else None, cur.get("timer"))[1]),
        mock.patch.object(hud, "read_field", side_effect=lambda f, k: cur.get(k)),
        mock.patch.object(hud, "read_feed", side_effect=lambda f: cur.get("feed", [])),
        mock.patch.object(hud, "is_rebooting", side_effect=lambda f: cur.get("reboot", False)),
        mock.patch.object(hud, "read_targets", side_effect=lambda f: cur.get("targets")),
        mock.patch.object(hud, "read_ta", side_effect=lambda f: cur.get("ta")),
        mock.patch.object(hud, "read_priority", side_effect=lambda f: cur.get("priority")),
        mock.patch.object(team_timeline.en_gauge, "read_en", side_effect=lambda f: cur.get("en")),
        mock.patch.object(hud, "emblem_scores", return_value=emblem_scores or [0.0, 0.0, 0.0]),
        mock.patch.object(team_timeline.match_end, "read_own_side", return_value=own_side),
    ]
    for p in patches:
        p.start()
    try:
        tl = TeamTimeline(emblem=np.zeros((10, 10, 3), np.uint8) if emblem_scores else None, match_sec=match_sec)
        for i, st in enumerate(steps):
            tl.observe(st.get("wall", 1000.0 + i), np.zeros((4, 4, 3), np.uint8))
        return tl.finish(own_side, *finals)
    finally:
        for p in patches:
            p.stop()


def step(timer, own=0, opp=0, score=0, feed=(), reboot=False, ta=None, priority=None):
    return {"timer": timer, "own": own, "opp": opp, "score": score, "feed": list(feed), "reboot": reboot, "ta": ta, "priority": priority}


class TimelineTest(unittest.TestCase):
    def test_points_are_confirmed_by_two_reads_and_split_into_self_and_mates(self):
        steps = [step(180 - i) for i in range(5)]
        steps += [step(175, own=141, score=124), step(174, own=141, score=124), step(173, own=141, score=124)]
        steps += [step(172, own=41, score=124), step(171, own=141, score=124)]  # 一度だけの読み誤り（桁の欠け）は使わない
        out = run(steps)
        pts = [e for e in out["timeline"] if e[0] == "p"]
        self.assertEqual(pts, [["p", 5.0, 141, 0, 141, 124, 0]])  # 自チーム +141（自分 +124・味方 +17）

    def test_feed_rows_counted_once_while_visible(self):
        kill = ("destroyed", "BETA", 3)
        prio = ("priority", "ALPHA", 2)
        steps = [step(180 - i) for i in range(3)]
        steps += [step(177, feed=[kill]), step(176, feed=[]), step(175, feed=[kill, prio]), step(174, feed=[kill, prio])]
        steps += [step(173 - i) for i in range(8)]
        steps += [step(165, feed=[kill])]  # 5 秒より後に、また同じ機体が撃破された
        out = run(steps)
        self.assertEqual([e for e in out["timeline"] if e[0] in "dq"],
                         [["d", 3.0, "b", 3], ["q", 5.0, "a", 2], ["d", 15.0, "b", 3]])
        self.assertEqual((out["summary"]["team_kills"], out["summary"]["team_deaths"]), (2, 0))

    def test_own_slot_from_emblem(self):
        out = run([step(180 - i) for i in range(3)], emblem_scores=[0.1, 0.79, 0.2])
        self.assertEqual((out["summary"]["own_slot"], out["summary"]["own_slot_basis"]), (2, "emblem"))

    def test_same_emblem_falls_back_to_own_death(self):
        # 番号 1 と 3 が同じエンブレム: 自分が撃破された時刻の、自チームの「撃破」の番号で決める
        steps = [step(180 - i) for i in range(10)]
        steps += [step(170, reboot=True, feed=[("destroyed", "ALPHA", 3)]), step(169, reboot=True)]
        steps += [step(168 - i) for i in range(3)]
        out = run(steps, emblem_scores=[0.8, 0.1, 0.8])
        self.assertEqual((out["summary"]["own_slot"], out["summary"]["own_slot_basis"]), (3, "death"))
        self.assertEqual(out["summary"]["own_deaths"], 1)
        self.assertEqual(out["summary"]["team_deaths"], 1)
        self.assertIn(["r", 10.0], out["timeline"])
        self.assertIn(["u", 12.0], out["timeline"])

    def test_own_death_at_the_end_without_reboot_is_counted(self):
        # 試合の終わりぎわに撃破された（REBOOTING が出る前に試合が終わった）: 自分の番号の「撃破」でも数える
        steps = [step(180 - i) for i in range(10)]
        steps += [step(170, feed=[("destroyed", "ALPHA", 2)])] + [step(169 - i) for i in range(4)] + [step(165, reboot=True)]
        steps += [step(164 - i) for i in range(10)] + [step(154, feed=[("destroyed", "ALPHA", 2)])]
        out = run(steps, emblem_scores=[0.1, 0.8, 0.1])
        self.assertEqual(out["summary"]["own_deaths"], 2)

    def test_same_emblem_without_death_stays_unknown(self):
        out = run([step(180 - i) for i in range(3)], emblem_scores=[0.8, 0.1, 0.8])
        self.assertIsNone(out["summary"]["own_slot"])

    def test_priority_seconds_per_side_and_slot(self):
        steps = [step(180 - i) for i in range(10)]
        steps += [step(170, feed=[("priority", "BETA", 1)])] + [step(169 - i) for i in range(50)]
        steps += [step(119, feed=[("priority", "BETA", 2)])] + [step(118 - i) for i in range(3)]
        out = run(steps)
        self.assertEqual(out["summary"]["priority_sec"], {"b": {"1": 51, "2": 119}})  # 10〜61 秒目は 1 番、61 秒目から最後（180）までは 2 番

    def test_final_points_from_result_screen(self):
        out = run([step(180 - i, own=0) for i in range(3)], finals=(610, 847, 335))
        self.assertEqual([e for e in out["timeline"] if e[0] == "p"], [["p", 180.0, 610, 847, 610, 335, 847]])

    def test_nothing_before_hud(self):
        self.assertIsNone(run([{"timer": None}] * 3))


class TargetSeriesTest(unittest.TestCase):
    def test_targets_per_second_with_short_gaps_filled(self):
        a = {"own": [1, 0, 0], "opp": [0, 2, 0]}
        b = {"own": [0, 3, 0], "opp": [0, 0, 1]}
        steps = [step(180 - i) for i in range(2)]                    # 0〜1 秒目: 目盛りを読めない（None）
        steps += [{**step(178), "targets": a}, {**step(177), "targets": b}]   # 2 秒目・3 秒目
        steps += [step(176 - i) for i in range(5)]                   # 4〜8 秒目: 読めない（2 秒までは直前の値で埋める）
        out = run(steps)
        own1 = out["summary"]["targets"]["own"][0]
        self.assertEqual(len(own1), 180)
        self.assertEqual(own1[:9], "..1000...")
        self.assertEqual(out["summary"]["targets"]["own"][1][:6], "..0333")
        self.assertEqual(out["summary"]["targets"]["opp"][2][:6], "..0111")
        self.assertTrue(own1[9:].strip(".") == "")

    def test_no_targets_key_when_never_read(self):
        out = run([step(180 - i) for i in range(3)])
        self.assertNotIn("targets", out["summary"])


class EnSeriesTest(unittest.TestCase):
    def test_en_per_second_uses_median_and_none_for_unread(self):
        steps = [
            {**step(180), "wall": 1000.0},                                                      # 0 秒目: 読めない
            {**step(179), "wall": 1001.0, "en": {"en": 80.0, "low": False}},                    # 1 秒目: 3 回 → 中央値 70.6 → 71
            {**step(179), "wall": 1001.3, "en": {"en": 60.0, "low": False}},
            {**step(179), "wall": 1001.6, "en": {"en": 70.6, "low": False}},
            {**step(178), "wall": 1002.6, "en": {"en": 20.0, "low": True}},                     # 2 秒目: 20
            {**step(177), "wall": 1003.6},                                                      # 3 秒目: 読めない
        ]
        out = run(steps)
        en = out["summary"]["en"]
        self.assertEqual(len(en), 180)
        self.assertEqual(en[:4], [None, 71, 20, None])
        self.assertTrue(all(v is None for v in en[4:]))

    def test_en_length_matches_custom_match_sec(self):
        steps = [{**step(300), "en": {"en": 100.0, "low": False}}, step(299)]
        out = run(steps, match_sec=300)
        en = out["summary"]["en"]
        self.assertEqual(len(en), 300)
        self.assertEqual(en[0], 100)
        self.assertIsNone(en[1])

    def test_no_en_key_when_never_read(self):
        out = run([step(180 - i) for i in range(3)])
        self.assertNotIn("en", out["summary"])

    def test_spectated_timeline_excludes_en(self):
        from ravens_record_core.detectors import team_match
        steps = [
            {**step(180), "targets": {"own": [1, 0, 0], "opp": [0, 0, 0]}, "en": {"en": 85.0, "low": False}},
            step(179),
        ]
        out = run(steps)
        self.assertIn("en", out["summary"])
        spectated = team_match.spectated_timeline(out)
        self.assertNotIn("en", spectated["summary"])
        self.assertIn("targets", spectated["summary"])


class ReadTargetsTest(unittest.TestCase):
    def test_counts_lit_cells_from_the_top(self):
        hud = team_timeline.team_hud
        f = np.full((1080, 1920, 3), 120, np.uint8)

        def cell(side, slot, k, value):
            x, y = hud.TARGET_X[side], hud.TARGET_SLOT_Y[side][slot] + hud.TARGET_SEG_DY[k]
            f[y:y + 16, x - 1:x + 2] = value

        cell("own", 0, 0, 230); cell("own", 0, 1, 230); cell("own", 0, 2, 80)   # 1 番: 2 機にロックされている
        cell("opp", 2, 0, 230); cell("opp", 2, 1, 80); cell("opp", 2, 2, 230)   # 相手 3 番: 途中が暗いので 1
        self.assertEqual(hud.read_targets(f), {"own": [2, 0, 0], "opp": [0, 0, 1]})
        self.assertIsNone(hud.read_targets(np.zeros((4, 4, 3), np.uint8)))


class ReadTaTest(unittest.TestCase):
    def test_detects_ta_bar_with_empty_ap(self):
        hud = team_timeline.team_hud
        f = np.zeros((1080, 1920, 3), np.uint8)
        x0, x1 = hud.TA_BAR_X["opp"]
        uy = hud.TA_UPPER_Y["opp"][0]
        ay = hud.TA_AP_Y["opp"][0]

        # opp 1 番: 上のバーが TA の色（水色がかった白）、AP のバーは暗いまま
        f[uy:uy + hud.TA_BAR_H, x0:x1] = (255, 250, 188)
        self.assertEqual(hud.read_ta(f), {"own": [False, False, False], "opp": [True, False, False]})

        # 上のバーが TA の色でも、AP のバーが白で残っていれば False
        f[ay:ay + hud.TA_BAR_H, x0:x1] = (255, 255, 240)
        self.assertEqual(hud.read_ta(f), {"own": [False, False, False], "opp": [False, False, False]})

        # AP のバーが空でも、上のバーが黄色なら False
        f[ay:ay + hud.TA_BAR_H, x0:x1] = (0, 0, 0)
        f[uy:uy + hud.TA_BAR_H, x0:x1] = (130, 225, 252)
        self.assertEqual(hud.read_ta(f), {"own": [False, False, False], "opp": [False, False, False]})

        # TA のバーは 5 秒かけて減る: 左から 6 割だけ TA の色でも True（AP は空）
        f[uy:uy + hud.TA_BAR_H, x0:x1] = (0, 0, 0)
        f[uy:uy + hud.TA_BAR_H, x0:x0 + (x1 - x0) * 6 // 10] = (255, 250, 188)
        self.assertEqual(hud.read_ta(f)["opp"], [True, False, False])
        # 3 割しか無ければ False（消えかけ・ほかの色のにじみ）
        f[uy:uy + hud.TA_BAR_H, x0:x1] = (0, 0, 0)
        f[uy:uy + hud.TA_BAR_H, x0:x0 + (x1 - x0) * 3 // 10] = (255, 250, 188)
        self.assertEqual(hud.read_ta(f)["opp"], [False, False, False])

        # 大きさの違う画面は None
        self.assertIsNone(hud.read_ta(np.zeros((4, 4, 3), np.uint8)))


class TaTimelineTest(unittest.TestCase):
    @staticmethod
    def _ta(own=(), opp=()):
        return {
            "own": [i in own for i in (1, 2, 3)],
            "opp": [i in opp for i in (1, 2, 3)],
        }

    def test_two_consecutive_reads_record_ta_at_first_time(self):
        off = self._ta()
        opp1 = self._ta(opp=(1,))
        steps = [step(180 - i, ta=off) for i in range(5)]
        steps += [step(175, ta=opp1), step(174, ta=opp1), step(173, ta=off)]
        out = run(steps, own_side="ALPHA")
        self.assertEqual([e for e in out["timeline"] if e[0] == "t"], [["t", 5.0, "b", 1]])

    def test_single_true_is_ignored(self):
        off = self._ta()
        opp1 = self._ta(opp=(1,))
        steps = [step(180 - i, ta=off) for i in range(5)]
        steps += [step(175, ta=opp1), step(174, ta=off), step(173, ta=opp1), step(172, ta=off)]
        out = run(steps, own_side="ALPHA")
        self.assertEqual([e for e in out["timeline"] if e[0] == "t"], [])

    def test_sustained_ta_counted_once_until_two_false_reads(self):
        off = self._ta()
        opp1 = self._ta(opp=(1,))
        steps = [step(180 - i, ta=off) for i in range(5)]          # 0〜4 秒目
        steps += [step(175 - i, ta=opp1) for i in range(6)]        # 5〜10 秒目: 6 回続けて True
        steps += [step(169, ta=off), step(168, ta=opp1)]           # 11〜12 秒目: False 1 回だけでは解除されない
        steps += [step(167, ta=off), step(166, ta=off)]            # 13〜14 秒目: False 2 回で解除
        steps += [step(165, ta=opp1), step(164, ta=opp1)]          # 15〜16 秒目: 2 回目の展開
        out = run(steps, own_side="ALPHA")
        self.assertEqual([e for e in out["timeline"] if e[0] == "t"],
                         [["t", 5.0, "b", 1], ["t", 15.0, "b", 1]])

    def test_beta_side_maps_own_to_b_and_opp_to_a(self):
        off = self._ta()
        both = self._ta(own=(2,), opp=(3,))
        steps = [step(180 - i, ta=off) for i in range(5)]
        steps += [step(175, ta=both), step(174, ta=both)]
        out = run(steps, own_side="BETA")
        self.assertEqual([e for e in out["timeline"] if e[0] == "t"],
                         [["t", 5.0, "b", 2], ["t", 5.0, "a", 3]])

    def test_unknown_own_side_omits_ta_events(self):
        off = self._ta()
        opp1 = self._ta(opp=(1,))
        steps = [step(180 - i, ta=off) for i in range(3)]
        steps += [step(177, ta=opp1), step(176, ta=opp1)]
        out = run(steps, own_side=None)
        self.assertEqual([e for e in out["timeline"] if e[0] == "t"], [])


class LongMatchTest(unittest.TestCase):
    def test_five_minute_room_reads_timer_above_three_minutes(self):
        calls = []
        steps = [step(300 - i) for i in range(3)] + [step(297, own=100), step(296, own=100)]
        out = run(steps, match_sec=300, timer_calls=calls)
        self.assertEqual(set(calls), {300})   # 残り時間は、ルームの制限時間まで読む
        self.assertEqual([e[:3] for e in out["timeline"] if e[0] == "p"], [["p", 3.0, 100]])
        self.assertEqual(len(out["summary"]["targets"]["own"][0]) if "targets" in out["summary"] else 300, 300)

    def test_read_timer_limit(self):
        hud = team_timeline.team_hud
        digits = iter(["0", "5", "0", "0"] * 2)
        with mock.patch.object(hud, "_DIGITS", {"timer": {"0": None}}),                 mock.patch.object(hud, "timer_cells", return_value=[np.zeros((4, 4))] * 4),                 mock.patch.object(hud, "norm_cell", side_effect=lambda c: c),                 mock.patch.object(hud, "_best", side_effect=lambda c, t: (next(digits), 1.0)):
            self.assertIsNone(hud.read_timer(np.zeros((4, 4, 3), np.uint8)))            # ランクマッチ: 3:00 より長いのは読み誤り
            self.assertEqual(hud.read_timer(np.zeros((4, 4, 3), np.uint8), 300), 300)   # 5 分のルーム


class ReadPriorityTest(unittest.TestCase):
    @staticmethod
    def _draw_mark(f, side, slot):
        hud = team_timeline.team_hud
        x = (hud.PRIORITY_X[side][0] + hud.PRIORITY_X[side][1]) // 2
        y = hud.TARGET_SLOT_Y[side][slot - 1]
        # 実測の黄色い「!」（HSV: H=25, S=185, V=220 → BGR 約 (60, 195, 220)）
        bgr = (60, 195, 220)
        f[y + 1:y + 9, x:x + 2] = bgr
        f[y + 11:y + 13, x:x + 2] = bgr

    def test_detects_single_mark_none_and_rejects_noise(self):
        hud = team_timeline.team_hud
        f = np.full((1080, 1920, 3), 35, np.uint8)
        self.assertEqual(hud.read_priority(f), (None, None))

        # opp 1 番に「!」
        self._draw_mark(f, "opp", 1)
        self.assertEqual(hud.read_priority(f), ("opp", 1))

        # own 2 番にも同時に出たらノイズとみなして None
        self._draw_mark(f, "own", 2)
        self.assertIsNone(hud.read_priority(f))

        # own 2 番だけなら ("own", 2)
        f[:] = 35
        self._draw_mark(f, "own", 2)
        self.assertEqual(hud.read_priority(f), ("own", 2))

        # 枠全体が黄色い爆発は「!」ではない → (None, None)
        f[:] = 35
        x0, x1 = hud.PRIORITY_X["opp"]
        y0 = hud.TARGET_SLOT_Y["opp"][0]
        f[y0 + hud.PRIORITY_DY[0]:y0 + hud.PRIORITY_DY[1], x0:x1] = (60, 195, 220)
        self.assertEqual(hud.read_priority(f), (None, None))

        # 大きさの違う画面は None
        self.assertIsNone(hud.read_priority(np.zeros((4, 4, 3), np.uint8)))


class PriorityTimelineTest(unittest.TestCase):
    def test_priority_cleared_and_reappears_without_feed(self):
        none = (None, None)
        opp1 = ("opp", 1)
        # 0〜9 秒目: 誰もプライオリティでない（開始直後に解除イベントは出さない）
        steps = [step(180 - i, priority=none) for i in range(10)]
        # 10〜29 秒目: BETA 1 がプライオリティ（流れる表示 + HUD「!」。重複しない）
        steps += [step(170, feed=[("priority", "BETA", 1)], priority=opp1)]
        steps += [step(169 - i, priority=opp1) for i in range(19)]
        # 30〜39 秒目: BETA 1 撃破で「!」が消える（2 回連続で解除確定、時刻は最初に消えた 30.0）
        steps += [step(150 - i, priority=none) for i in range(10)]
        # 40〜49 秒目: 再出撃で流れる表示なしに「!」が復帰（時刻は 40.0）
        steps += [step(140 - i, priority=opp1) for i in range(10)]
        out = run(steps, own_side="ALPHA")
        qs = [e for e in out["timeline"] if e[0] == "q"]
        self.assertEqual(qs, [["q", 10.0, "b", 1], ["q", 30.0, None, None], ["q", 40.0, "b", 1]])
        # 10〜30 (20 秒) + 40〜180 (140 秒) = 160 秒
        self.assertEqual(out["summary"]["priority_sec"], {"b": {"1": 160}})

    def test_single_none_frame_does_not_clear_priority(self):
        opp1 = ("opp", 1)
        steps = [step(180 - i, priority=(None, None)) for i in range(5)]
        steps += [step(175, feed=[("priority", "BETA", 1)], priority=opp1)]
        steps += [step(174, priority=opp1), step(173, priority=(None, None)), step(172, priority=opp1)]
        out = run(steps, own_side="ALPHA")
        qs = [e for e in out["timeline"] if e[0] == "q"]
        self.assertEqual(qs, [["q", 5.0, "b", 1]])
        self.assertEqual(out["summary"]["priority_sec"], {"b": {"1": 175}})

    def test_cross_team_switch_closes_previous_team_priority(self):
        steps = [step(180 - i) for i in range(10)]
        steps += [step(170, feed=[("priority", "BETA", 1)])] + [step(169 - i) for i in range(49)]
        steps += [step(120, feed=[("priority", "ALPHA", 2)])] + [step(119 - i) for i in range(5)]
        out = run(steps, own_side="ALPHA")
        # 10〜60 (50 秒) は BETA 1、60〜180 (120 秒) は ALPHA 2（両陣営が重なって合計 180 秒を超えない）
        self.assertEqual(out["summary"]["priority_sec"], {"b": {"1": 50}, "a": {"2": 120}})


class StartEpochTest(unittest.TestCase):
    def test_start_epoch_converts_monotonic_offset_to_wall_clock(self):
        tl = TeamTimeline()
        self.assertIsNone(tl.start_epoch())
        tl.offset = 500.0  # observe の時刻（monotonic）で、0 秒目が 500
        with mock.patch.object(team_timeline.time, "monotonic", return_value=530.0),                 mock.patch.object(team_timeline.time, "time", return_value=1_700_000_030.0):
            self.assertAlmostEqual(tl.start_epoch(), 1_700_000_000.0)


if __name__ == "__main__":
    unittest.main()
