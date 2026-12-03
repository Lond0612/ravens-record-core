"""シングル戦の試合の流れ（single_flow）: HUD の読み取りを差し替えて、ラウンド分け・外れ値・スタッガー・負け判定を確かめる（画面は使わない）"""

from __future__ import annotations

import unittest
from unittest import mock

import numpy as np

from ravens_record_core.detectors import single_flow
from ravens_record_core.detectors.single_flow import SingleFlow


def _step(
    t: float,
    timer: int | None,
    own_ap: float | None = 100.0,
    opp_ap: float | None = 100.0,
    own_imp: float | None = 0.0,
    opp_imp: float | None = 0.0,
    own_red: bool = False,
    opp_red: bool = False,
    opp_red_bg: bool = False,
    opp_blue: float = 0.0,
    own_en: float | None = None,
) -> dict:
    bars = {"own": {"ap": own_ap, "imp": own_imp, "red": own_red},
            "opp": {"ap": opp_ap, "imp": opp_imp, "red": opp_red, "red_bg": opp_red_bg, "blue": opp_blue}}
    en = {"en": own_en, "low": own_en < 25.0} if own_en is not None else None
    return {"t": t, "timer": timer, "bars": bars, "en": en}


def _run(steps: list[dict]) -> dict:
    """steps の順に SingleFlow.observe を呼び、finish() の結果を返す"""
    cur: dict = {}
    frame = np.zeros((4, 4, 3), np.uint8)
    with (
        mock.patch.object(single_flow.team_hud, "to_1080", side_effect=lambda f: f),
        mock.patch.object(single_flow.single_hud, "read_timer", side_effect=lambda f, max_sec=300: cur.get("timer")),
        mock.patch.object(single_flow.single_hud, "read_bars", side_effect=lambda f: cur.get("bars")),
        mock.patch.object(single_flow.en_gauge, "read_en", side_effect=lambda f: cur.get("en")),
    ):
        flow = SingleFlow()
        for st in steps:
            cur.clear()
            cur.update(st)
            flow.observe(st["t"], frame)
        return flow.finish()


class SingleFlowRoundsTest(unittest.TestCase):
    def test_splits_two_rounds_by_timer_jump_and_drops_short_round(self):
        steps = [
            # 3 秒分だけの短いノイズ: 5 秒分未満なので捨てられる（次で残り時間が 170 → 180 へ増える）
            *[_step(float(i), 172 - i) for i in range(3)],
            # ラウンド 1: 残り 180 → 172（9 秒分）、最後に相手 AP が 0
            *[_step(10.0 + i, 180 - i, own_ap=85.0, opp_ap=100.0 - i * 10.0) for i in range(7)],
            _step(17.0, 173, own_ap=85.0, opp_ap=1.0),
            _step(18.0, 172, own_ap=85.0, opp_ap=0.0),
            # ラウンド 2: 残り時間が 172 → 180 へ 5 秒以上増えたため別ラウンド、最後に自分 AP が 0
            *[_step(30.0 + i, 180 - i, own_ap=60.0, opp_ap=70.0) for i in range(5)],
            _step(35.0, 175, own_ap=0.0, opp_ap=70.0),
        ]
        out = _run(steps)
        self.assertEqual(out["v"], 1)
        self.assertEqual(len(out["rounds"]), 2)
        r1, r2 = out["rounds"]
        self.assertEqual((r1["n"], r1["limit"], r1["start_t"], r1["loser"]), (1, 180, 10.0, "opp"))
        self.assertEqual((r2["n"], r2["limit"], r2["start_t"], r2["loser"]), (2, 180, 30.0, "own"))

    def test_splits_rounds_by_eight_second_unread_gap(self):
        steps = [
            # ラウンド 1: 6 秒分
            *[_step(float(i), 180 - i) for i in range(6)],
            # 8 秒間（t=6..13）タイマーが読めない → t=14 で新ラウンド（残り時間が 180 から始まり直す）
            *[_step(float(t), None) for t in range(6, 14)],
            *[_step(14.0 + i, 180 - i) for i in range(6)],
        ]
        out = _run(steps)
        self.assertEqual(len(out["rounds"]), 2)
        self.assertEqual(out["rounds"][0]["limit"], 180)
        self.assertEqual(out["rounds"][1]["limit"], 180)
        self.assertEqual(out["rounds"][1]["start_t"], 14.0)

    def test_eight_second_gap_with_timer_still_counting_is_same_round(self):
        """読めない間も残り時間がそのまま減り続けていたら（表示が隠れていただけ）、同じラウンドの続き"""
        steps = [
            *[_step(float(i), 180 - i) for i in range(6)],
            *[_step(float(t), None) for t in range(6, 14)],
            *[_step(14.0 + i, 166 - i) for i in range(6)],
        ]
        out = _run(steps)
        self.assertEqual(len(out["rounds"]), 1)
        self.assertEqual(out["rounds"][0]["samples"][-1][0], 19)

    def test_seven_second_gap_stays_in_same_round(self):
        steps = [
            *[_step(float(i), 180 - i) for i in range(6)],
            # 7 秒間（t=6..12）だけ読めない → t=13 は 7 秒差なので同じラウンドのまま
            *[_step(float(t), None) for t in range(6, 13)],
            *[_step(13.0 + i, 167 - i) for i in range(5)],
        ]
        out = _run(steps)
        self.assertEqual(len(out["rounds"]), 1)
        self.assertEqual(len(out["rounds"][0]["samples"]), 11)


class SingleFlowProcessingTest(unittest.TestCase):
    def test_aggregates_per_second_ap_median_and_imp_max(self):
        steps = [
            # 経過 0 秒（残り 180）に 4 標本
            _step(10.00, 180, own_ap=80.0, opp_ap=100.0, own_imp=10.0, opp_imp=0.0),
            _step(10.25, 180, own_ap=82.0, opp_ap=98.0, own_imp=45.0, opp_imp=20.0),
            _step(10.50, 180, own_ap=84.0, opp_ap=96.0, own_imp=88.6, opp_imp=15.0),
            _step(10.75, 180, own_ap=100.0, opp_ap=94.0, own_imp=5.0, opp_imp=5.0),
            # 残りの 4 秒分（合計 5 秒分にする）
            *[_step(11.0 + i, 179 - i, own_ap=83.0, opp_ap=90.0) for i in range(4)],
        ]
        out = _run(steps)
        r = out["rounds"][0]
        self.assertEqual(r["start_t"], 10.0)
        # own_ap 中央値 = 83.0、opp_ap 中央値 = 97.0、own_imp 最大値 = 88.6 → 89、opp_imp 最大値 = 20、own_en = None
        self.assertEqual(r["samples"][0], [0, 83, 97, 89, 20, None])

    def test_replaces_ap_outlier_when_neighbors_are_close(self):
        # 2 秒目（50）は前後（100, 98）から 15 以上離れ、前後差が 2（<= 5）なので平均 99 に置きかわる
        # 5 秒目（50）は前後（98, 70）の差が 28（> 5）なので置きかわらない
        own_aps = [100.0, 100.0, 50.0, 98.0, 98.0, 50.0, 70.0, 70.0]
        steps = [_step(float(i), 180 - i, own_ap=ap) for i, ap in enumerate(own_aps)]
        out = _run(steps)
        got = [row[1] for row in out["rounds"][0]["samples"]]
        self.assertEqual(got, [100, 100, 99, 98, 98, 50, 70, 70])

    def _stagger_steps(self, before_imp=90.0, red_count=5, red_bg=False, ap_after=60.0):
        """相手の衝撃値が before_imp までたまり、t=3.0 からバー全体が赤い標本が red_count 個（0.25 秒おき）続く"""
        steps = [_step(i * 0.25, 180 - int(i * 0.25), opp_imp=min(before_imp, 20.0 * i)) for i in range(12)]  # 0〜2.75 秒
        for k in range(red_count):
            t = 3.0 + k * 0.25
            steps.append(_step(t, 180 - int(t), opp_ap=ap_after, opp_imp=0.0, opp_red=True, opp_red_bg=red_bg))
        for k in range(12):
            t = 3.0 + red_count * 0.25 + k * 0.25
            steps.append(_step(t, 180 - int(t), opp_ap=ap_after, opp_imp=0.0))
        return steps

    def test_stagger_is_red_bar(self):
        """バー全体が赤い状態が 0.75 秒以上（4 標本以上）続いたらスタッガー。その間の衝撃値は 100"""
        out = _run(self._stagger_steps())
        r = out["rounds"][0]
        self.assertEqual(r["events"], [["stagger", 3, "opp"]])
        self.assertEqual(next(row[4] for row in r["samples"] if row[0] == 3), 100)

    def test_stagger_counts_red_time_not_samples(self):
        """赤は標本の数ではなく秒で数える: 0.4 秒おき（試合中に読む間隔が長いとき）でも、赤が 1.5 秒続けばスタッガー"""
        steps = [_step(i * 0.4, 180 - int(i * 0.4), opp_imp=10.0) for i in range(10)]  # 0〜3.6 秒
        steps += [_step(4.0 + k * 0.4, 176 - int(k * 0.4), opp_ap=60.0, opp_imp=0.0, opp_red=True) for k in range(4)]  # 4.0〜5.2 秒
        steps += [_step(5.6 + k * 0.4, 174 - int(k * 0.4), opp_ap=60.0, opp_imp=0.0) for k in range(10)]
        events = _run(steps)["rounds"][0]["events"]
        self.assertEqual([(e[0], e[2]) for e in events], [("stagger", "opp")])  # 時刻は 0 秒目の推定（0.4 秒おき）で少しずれる

    def test_quick_drop_without_red_is_not_stagger(self):
        """満タン近くから一気に下がっただけ（すぐに戻る衝撃が抜けただけ）は、スタッガーにしない"""
        out = _run(self._stagger_steps(red_count=0))
        self.assertEqual(out["rounds"][0]["events"], [])

    def test_red_after_low_impact_is_stagger(self):
        """一発で満タンになることがあるので、直前の衝撃値が低くても、赤が続けばスタッガー"""
        out = _run(self._stagger_steps(before_imp=40.0))
        self.assertEqual(out["rounds"][0]["events"], [["stagger", 3, "opp"]])

    def test_three_red_samples_are_not_stagger(self):
        """赤い標本が 3 つだけ（景色の赤い光が途切れ途切れに透けたもの）は、スタッガーにしない"""
        reds = (3.0, 3.25, 3.75)  # 0.75 秒の幅に、赤が 3 つ（3.5 秒で 1 つ途切れる）
        steps = [_step(st["t"], st["timer"], opp_imp=0.0, opp_red=True) if st["t"] in reds else st
                 for st in self._stagger_steps(red_count=0)]
        self.assertEqual(_run(steps)["rounds"][0]["events"], [])

    def test_red_when_destroyed_within_a_second_is_not_stagger(self):
        """AP のバーが減りきるまで少しかかる: 赤くなってから 1 秒以内に AP 0 なら、撃破の赤（スタッガーにしない）"""
        steps = self._stagger_steps(ap_after=30.0)
        steps = [_step(st["t"], st["timer"], opp_ap=0.0, opp_imp=0.0, opp_red=st["bars"]["opp"]["red"])
                 if st["t"] >= 3.75 else st for st in steps]  # 赤くなって 0.75 秒後に AP 0
        self.assertEqual(_run(steps)["rounds"][0]["events"], [])

    def test_stagger_right_after_background_red_is_found(self):
        """景色の赤が透けた標本（枠まで赤い）に続いてスタッガーが始まっても、スタッガーとして拾う"""
        def steps_with(red_count):
            # はじめの 12 標本（3.0〜5.75 秒）は枠まで赤い（景色）、そのあとはきれいな赤
            return [_step(st["t"], st["timer"], opp_ap=60.0, opp_imp=0.0, opp_red=True, opp_red_bg=True)
                    if 3.0 <= st["t"] < 6.0 else st for st in self._stagger_steps(red_count=red_count)]
        self.assertEqual(_run(steps_with(15))["rounds"][0]["events"], [])  # きれいな赤が 3 つでは足りない
        self.assertEqual(_run(steps_with(17))["rounds"][0]["events"], [["stagger", 6.0, "opp"]])  # 5 つなら拾う

    def test_misread_restart_mid_round_is_joined_back(self):
        """ラウンドの途中で 1 回だけ大きな値（始まりのような値）を読んでも、そこで別のラウンドにしない"""
        steps = [_step(i * 0.25, 120 - int(i * 0.25)) for i in range(200)]  # 0〜49.75 秒（残り 120 → 71）
        steps.append(_step(50.0, 118))  # 読み違い
        steps += [_step(53.25 + i * 0.25, 67 - int(i * 0.25)) for i in range(40)]  # 3.25 秒後から、残り 67 → 58
        rounds = _run(steps)["rounds"]
        self.assertEqual(len(rounds), 1)
        self.assertEqual(rounds[0]["limit"], 120)
        self.assertEqual(rounds[0]["samples"][-1][0], 62)

    def test_misread_restart_then_same_second_is_joined_back(self):
        """読み違いの直後に、同じ秒（残り 113 のまま）の続きを読んでも、別のラウンドにしない
        （v2.4.4 で 0.2 秒ごとに読むようになり、この形で 2 フェーズ目の後半が 3 フェーズ目になった）"""
        steps = [_step(i * 0.2, 120 - int(i * 0.2)) for i in range(36)]  # 0〜7.0 秒（残り 120 → 113）
        steps.append(_step(7.2, 118))  # 読み違い（始まりに近い値）
        steps += [_step(7.4 + i * 0.2, 120 - int(7.4 + i * 0.2)) for i in range(100)]  # 同じ秒（113 が 3 回）の続きから
        rounds = _run(steps)["rounds"]
        self.assertEqual(len(rounds), 1)
        self.assertEqual(rounds[0]["limit"], 120)

    def test_misread_restart_after_low_misread_is_joined_back(self):
        """区切りの直前の値が少し小さく読み違えていても（残り 113 を 111）、続きならつなぐ"""
        steps = [_step(i * 0.2, 120 - int(i * 0.2)) for i in range(37)]  # 残り 120 → 113
        steps.append(_step(7.4, 111))  # 少し小さい読み違い
        steps.append(_step(7.6, 118))  # 始まりに近い読み違い
        steps += [_step(7.8 + i * 0.2, 120 - int(7.8 + i * 0.2)) for i in range(100)]
        rounds = _run(steps)["rounds"]
        self.assertEqual(len(rounds), 1)

    def test_first_sample_timer_misread_does_not_shift_round(self):
        """ラウンドの始めの 1 回だけの読み違い（大きすぎる残り時間）で、ラウンド全体がずれない"""
        steps = [_step(0.0, 189)] + [_step(0.25 + i * 0.25, 120 - int(i * 0.25)) for i in range(40)]
        r = _run(steps)["rounds"][0]
        self.assertEqual(r["limit"], 120)
        self.assertEqual(r["samples"][0][0], 0)

    def test_short_red_or_background_red_is_not_stagger(self):
        """赤が一瞬（0.75 秒未満）だけ・枠まで赤い（景色が透けている）ものは、スタッガーにしない"""
        self.assertEqual(_run(self._stagger_steps(red_count=2))["rounds"][0]["events"], [])
        self.assertEqual(_run(self._stagger_steps(red_bg=True))["rounds"][0]["events"], [])

    def _armor_steps(self, ap=60.0, blue_count=12, imp=None):
        """相手の衝撃値のバーが t=3.0 から水色（満タンから縮む）になる"""
        steps = [_step(i * 0.25, 180 - int(i * 0.25), opp_imp=10.0) for i in range(12)]
        for k in range(blue_count):
            t = 3.0 + k * 0.25
            steps.append(_step(t, 180 - int(t), opp_ap=ap, opp_imp=imp, opp_blue=max(0.1, 0.95 - k * 0.05)))
        for k in range(8):
            t = 3.0 + blue_count * 0.25 + k * 0.25
            steps.append(_step(t, 180 - int(t), opp_ap=ap, opp_imp=0.0))
        return steps

    def test_pa_when_blue_and_ap_remains(self):
        """衝撃値のバーが水色になり、AP が残っていれば PA（時刻は 0 秒目からの経過秒、0.1 秒まで）"""
        self.assertEqual(_run(self._armor_steps())["rounds"][0]["events"], [["pa", 3.0, "opp"]])

    def test_ta_when_blue_and_ap_empty(self):
        self.assertEqual(_run(self._armor_steps(ap=0.0))["rounds"][0]["events"], [["ta", 3.0, "opp"]])

    def test_only_the_longest_armor_per_side_in_a_round(self):
        """コア拡張は 1 フェーズに 1 回: 同じ側に水色が 2 回見えたら、長く続いたほう（あとの 4 秒）だけを残す"""
        steps = self._armor_steps(blue_count=6)  # 3.0 秒から 1.5 秒の水色
        t0 = steps[-1]["t"] + 5.0
        for k in range(16):  # あとから 4 秒の水色
            t = t0 + k * 0.25
            steps.append(_step(t, 180 - int(t), opp_ap=60.0, opp_imp=None, opp_blue=max(0.1, 0.95 - k * 0.05)))
        for k in range(8):
            t = t0 + 4.0 + k * 0.25
            steps.append(_step(t, 180 - int(t), opp_ap=60.0, opp_imp=0.0))
        events = _run(steps)["rounds"][0]["events"]
        self.assertEqual([e[0] for e in events], ["pa"])
        self.assertAlmostEqual(events[0][1], t0, delta=0.11)

    def test_short_blue_or_blue_with_impact_is_not_armor(self):
        """水色が一瞬だけ・水色の間も黄色の衝撃値が見える（景色が水色に光っただけ）は、PA・TA にしない"""
        self.assertEqual(_run(self._armor_steps(blue_count=2))["rounds"][0]["events"], [])
        self.assertEqual(_run(self._armor_steps(imp=12.0))["rounds"][0]["events"], [])

    def test_red_when_destroyed_is_not_stagger(self):
        """撃破されて（AP 0）赤くなったものは、スタッガーにしない"""
        self.assertEqual(_run(self._stagger_steps(ap_after=0.0))["rounds"][0]["events"], [])

    def test_start_t_from_first_timer_ticks(self):
        """ラウンドの始めに残り時間が limit のまま止まっていても、0 秒目は減り始めた変わり目から逆算する"""
        steps = [_step(10.0 + i * 0.25, 120) for i in range(12)]  # 10.0〜12.75 は 2:00 のまま
        t = 13.0
        for rem in range(119, 110, -1):  # 13.0 秒に 1:59 へ変わる → 0 秒目は 12.0
            for k in range(4):
                steps.append(_step(t + k * 0.25, rem))
            t += 1.0
        out = _run(steps)
        self.assertEqual(out["rounds"][0]["start_t"], 12.0)

    def test_single_frame_impact_spike_is_smoothed(self):
        """前後が近い値のまま 1 標本だけ跳ねた衝撃値（爆発の光など）は、山にしない"""
        imps = [20.0, 22.0, 100.0, 21.0, 20.0, 20.0, 20.0, 20.0]
        steps = [_step(float(i), 180 - i, opp_imp=v) for i, v in enumerate(imps)]
        out = _run(steps)
        self.assertEqual(max(row[4] for row in out["rounds"][0]["samples"]), 22)

    def test_timer_misread_does_not_split_round(self):
        """残り時間の 1 回だけの読み違い（34 → 23 → 33）では、ラウンドを分けない"""
        rems = [40, 39, 38, 37, 36, 35, 34, 23, 33, 32, 31]
        steps = [_step(float(i), r) for i, r in enumerate(rems)]
        out = _run(steps)
        self.assertEqual(len(out["rounds"]), 1)
        self.assertNotIn(17, [row[0] for row in out["rounds"][0]["samples"]])

    def test_loser_none_on_double_ko_or_timeout(self):
        double_ko = [
            *[_step(float(i), 180 - i, own_ap=50.0, opp_ap=50.0) for i in range(4)],
            _step(4.0, 176, own_ap=0.0, opp_ap=1.0),
        ]
        self.assertIsNone(_run(double_ko)["rounds"][0]["loser"])

        timeout = [_step(float(i), 180 - i, own_ap=40.0, opp_ap=60.0) for i in range(6)]
        self.assertIsNone(_run(timeout)["rounds"][0]["loser"])

    def test_ignores_both_none_ap_and_keeps_one_sided_sample(self):
        steps = [
            _step(0.0, 180, own_ap=None, opp_ap=None),           # 両方 None: 標本として使わない
            _step(1.0, 179, own_ap=100.0, opp_ap=None, own_imp=10.0, opp_imp=None),
            *[_step(2.0 + i, 178 - i, own_ap=90.0, opp_ap=80.0) for i in range(4)],
        ]
        out = _run(steps)
        r = out["rounds"][0]
        self.assertEqual(r["limit"], 179)
        self.assertEqual(r["start_t"], 1.0)
        self.assertEqual(r["samples"][0], [0, 100, None, 10, None, None])

    def test_aggregates_per_second_en_median(self):
        """samples の 6 番目（index 5）に秒ごとの自分の EN の中央値（整数、読めなければ None）が入る"""
        steps = [
            # 経過 0 秒: 90.0 / 80.0 / 82.0 / None → 中央値 82
            _step(10.00, 180, own_en=90.0),
            _step(10.25, 180, own_en=80.0),
            _step(10.50, 180, own_en=82.0),
            _step(10.75, 180, own_en=None),
            # 経過 1 秒: 70.4 / 70.8 → 中央値 70.6 → 71
            _step(11.00, 179, own_en=70.4),
            _step(11.50, 179, own_en=70.8),
            # 経過 2 秒: 読めない → None
            _step(12.00, 178, own_en=None),
            # 経過 3〜4 秒
            _step(13.00, 177, own_en=50.0),
            _step(14.00, 176, own_en=40.0),
        ]
        out = _run(steps)
        r = out["rounds"][0]
        self.assertEqual([row[5] for row in r["samples"]], [82, 71, None, 50, 40])


if __name__ == "__main__":
    unittest.main()


class FlowInScoreLogTest(unittest.TestCase):
    """スコアの JSON に試合の流れを書き、試合の記録（MatchSession）に読み込む（v2.4.3〜）"""

    def test_score_log_carries_flow_into_session(self):
        import json
        import tempfile
        from pathlib import Path
        from ravens_record_core.detectors import score_detector
        from ravens_record_core.match_session import MatchSession
        from ravens_record_core.monitor import post_match
        flow = {"v": 1, "rounds": [{"n": 1, "limit": 120, "start_t": 1.0, "samples": [[0, 100, 100, 0, 0]], "events": [], "loser": None}]}
        with tempfile.TemporaryDirectory() as d:
            path = str(Path(d) / "score.json")
            with mock.patch.object(score_detector, "log"):
                score_detector.save_match_log(2, 1, path, flow=flow)
            self.assertEqual(json.loads(Path(path).read_text(encoding="utf-8"))["flow"], flow)
            session = MatchSession.open()
            session.score_log_path = path
            post_match._load_score(session)
        self.assertEqual(session.flow, flow)
        self.assertEqual(session.to_dict()["flow"], flow)

    def test_empty_flow_is_not_written(self):
        import json
        import tempfile
        from pathlib import Path
        from ravens_record_core.detectors import score_detector
        with tempfile.TemporaryDirectory() as d:
            path = str(Path(d) / "score.json")
            with mock.patch.object(score_detector, "log"):
                score_detector.save_match_log(2, 0, path, flow={"v": 1, "rounds": []})
            self.assertNotIn("flow", json.loads(Path(path).read_text(encoding="utf-8")))

    def test_recorder_throttles_and_survives_errors(self):
        from ravens_record_core.detectors import score_detector
        rec = score_detector.SingleFlowRecorder()
        calls = []
        rec._flow = mock.Mock(observe=mock.Mock(side_effect=lambda t, f: calls.append(t) or (_ for _ in ()).throw(ValueError("x"))))
        with mock.patch.object(score_detector, "log"), mock.patch.object(score_detector.time, "time", return_value=1764550000.0):
            for i in range(20):
                rec.observe(i * 0.25, np.zeros((2, 2, 3), np.uint8))
        self.assertEqual(len(calls), score_detector.SingleFlowRecorder.MAX_ERRORS)  # 0.25 秒おき・5 回続けて失敗で止まる
        self.assertEqual(calls[0], 0.25)  # 流れには monotonic の時刻を渡す（時計合わせで飛ばないように）

    def test_recorder_error_count_resets_on_success(self):
        """失敗のあいだに成功があれば、数え直す（ときどきの失敗では止めない）"""
        from ravens_record_core.detectors import score_detector
        rec = score_detector.SingleFlowRecorder()
        calls = []

        def observe(t, f):
            calls.append(t)
            if len(calls) % 2 == 0:
                raise ValueError("x")
        rec._flow = mock.Mock(observe=mock.Mock(side_effect=observe))
        with mock.patch.object(score_detector, "log"):
            for i in range(1, 41):
                rec.observe(i * 0.25, np.zeros((2, 2, 3), np.uint8))
        self.assertEqual(len(calls), 40)

    def test_recorder_start_t_is_wall_clock(self):
        """ラウンドの start_t は、最後に time.time() の時刻に直す"""
        from ravens_record_core.detectors import score_detector
        rec = score_detector.SingleFlowRecorder()
        rec._wall_offset = 1000.0
        rec._flow = mock.Mock(finish=mock.Mock(return_value={"v": 1, "rounds": [{"start_t": 5.5}]}))
        self.assertEqual(rec.finish()["rounds"][0]["start_t"], 1005.5)
