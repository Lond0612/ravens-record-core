"""
シングル戦（1 対 1）の試合の流れをラウンドごとにまとめる（読み取りは single_hud.py）

試合中（または録画から）、画面を順に渡す（observe）。最後に finish() でラウンドごとの推移と出来事にする。

finish() の返り値:
  {
    "v": 1,
    "rounds": [
      {
        "n": 1,               # ラウンド番号（1 始まり。短すぎるラウンドを除いたあとで振る）
        "limit": 180,         # そのラウンドの最大の残り時間（秒）
        "start_t": 1234.5,    # 経過 0 秒にあたる t（残り時間が 1 減った変わり目から逆算。無ければ limit だった最初の標本の t）
        "samples": [[経過秒, 自分の AP, 相手の AP, 自分の衝撃値, 相手の衝撃値], ...],
        "events": [["stagger", 経過秒, "own" | "opp"], ...],
        "loser": "own" | "opp" | None,
      }
    ]
  }

名前・MATCH ID などの個人に関わる情報は読まない・入れない。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np

from ravens_record_core.detectors import single_hud, team_hud

FORMAT_VERSION = 1

# ラウンドの区切り
ROUND_JUMP_SEC = 5       # 残り時間が前の値よりこれ以上増え、かつ
ROUND_RESTART_NEAR = 10  # そのラウンドの最大の残り時間のこの秒数以内まで戻ったら、新しいラウンド（読み違いからの戻りでは分けない）
TIMER_DROP_MAX = 3       # 直前の値よりこれより大きく減った残り時間は、読み違いとして使わない（TIMER_DROP_WINDOW 秒以内のとき）
TIMER_DROP_WINDOW = 3.0
ROUND_GAP_SEC = 8.0      # 残り時間が読めない時間がこれ以上続いたら、新しいラウンド
MIN_ROUND_SAMPLES = 5    # 経過秒ごとの標本がこれ未満のラウンドは捨てる

# AP の外れ値の置きかえ（前後の標本との差）
OUTLIER_DIFF = 15.0
OUTLIER_NEIGHBOR_MAX = 5.0

# スタッガーの検出（まとめる前の標本で、側ごとに判定）
# スタッガー: 衝撃値が満タン近く（橙）までたまったあと、バー全体が赤に変わった瞬間。赤いまま 3 秒ほどで空になる。
# （満タン近くから一気に下がるだけなら、すぐに戻る分の衝撃が抜けただけ。後ろの赤い景色が透けて全体が赤く見えることもあるので、
#   直前に満タン近くだったときだけスタッガーとみなす。2026-12-01、11/30 の録画で確かめた）
STAGGER_HIGH = 80.0          # 直前にこれ以上たまっていて、
STAGGER_AFTER_HIGH_SEC = 1.5  # その時刻からこの秒数以内にバー全体が赤くなったらスタッガー
STAGGER_END_MISSES = 2        # 赤くない標本がこの数続いたら、スタッガーが終わった
STAGGER_MIN_SEC = 0.75        # 赤がこの秒数以上続いたときだけスタッガー（景色が一瞬透けただけのものを除く）
STAGGER_BG_MAX = 0.7          # 赤い標本のうち、枠の行まで赤い（景色が透けている）ものがこの割合を超えたら、スタッガーにしない
STAGGER_DEAD_AP = 2.0         # 赤くなった直後（STAGGER_DEAD_SEC 以内）に、その側の AP がこれ以下なら、撃破されて赤くなっただけ
STAGGER_DEAD_SEC = 0.5        # （スタッガーのあとに撃破されたものは、スタッガーとして残す）
STAGGER_IMP = 100.0           # スタッガー中の衝撃値（グラフでは満タンのまま）

# ラウンドの負け（最後の 3 標本で AP がこれ以下の側）
LOSER_TAIL = 3
LOSER_AP_MAX = 2.0


@dataclass(frozen=True)
class _RawSample:
    t: float
    rem: int
    own_ap: Optional[float]
    opp_ap: Optional[float]
    own_imp: Optional[float]
    opp_imp: Optional[float]
    own_red: bool = False   # 衝撃値のバー全体が赤い（スタッガー中の見た目）
    opp_red: bool = False
    own_red_bg: bool = False  # そのとき枠の行まで赤い（後ろの赤い景色が透けている）
    opp_red_bg: bool = False


def _median_or_none(vals: list[float]) -> Optional[float]:
    return float(np.median(vals)) if vals else None


def _max_or_none(vals: list[float]) -> Optional[float]:
    return float(max(vals)) if vals else None


def _fix_ap_outliers(values: list[Optional[float]]) -> list[Optional[float]]:
    """AP が前後の両方から 15 以上離れ、前後の差が 5 以内なら、前後の平均で置きかえる"""
    out = list(values)
    for i in range(1, len(values) - 1):
        prev, cur, nxt = values[i - 1], values[i], values[i + 1]
        if prev is None or cur is None or nxt is None:
            continue
        if abs(cur - prev) >= OUTLIER_DIFF and abs(cur - nxt) >= OUTLIER_DIFF and abs(prev - nxt) <= OUTLIER_NEIGHBOR_MAX:
            out[i] = (prev + nxt) / 2.0
    return out


IMP_SPIKE = 30.0  # 前後の両方よりこれ以上高い 1 標本だけの値で、
IMP_SPIKE_NEIGHBOR_MAX = 10.0  # 前後の差がこれ以内なら、跳ね（爆発の光など）として前後の大きい方に置きかえる（たまって一気に落ちる山は残す）


def _smooth_impacts(raw: list[_RawSample]) -> list[_RawSample]:
    """衝撃値の、1 標本だけ跳ねた値をならす（爆発の光などで山やスタッガーを作らないため）。
    前後の両方より IMP_SPIKE 以上高く、前後の差が IMP_SPIKE_NEIGHBOR_MAX 以内で、前後とも読めているときだけ置きかえる
    （スタッガーの山は前より後が大きく下がるので、置きかえない）"""
    def despike(vals: list[Optional[float]]) -> list[Optional[float]]:
        out = list(vals)
        for i in range(1, len(vals) - 1):
            prev, cur, nxt = vals[i - 1], vals[i], vals[i + 1]
            if prev is None or cur is None or nxt is None:
                continue
            if cur - prev >= IMP_SPIKE and cur - nxt >= IMP_SPIKE and abs(prev - nxt) <= IMP_SPIKE_NEIGHBOR_MAX:
                out[i] = max(prev, nxt)
        return out
    own = despike([s.own_imp for s in raw])
    opp = despike([s.opp_imp for s in raw])
    return [_RawSample(s.t, s.rem, s.own_ap, s.opp_ap, own[i], opp[i], s.own_red, s.opp_red, s.own_red_bg, s.opp_red_bg)
            for i, s in enumerate(raw)]


def _stagger_span(raw: list[_RawSample], side: str, i0: int) -> tuple[int, bool]:
    """i0 番目（赤くなった標本）から、赤が続く範囲の終わり（含まない）と、それがスタッガーとみなせるか"""
    reds = bgs = 0
    misses = 0
    end = i0
    dead = False
    for j in range(i0, len(raw)):
        s = raw[j]
        red = s.own_red if side == "own" else s.opp_red
        ap = s.own_ap if side == "own" else s.opp_ap
        if ap is not None and ap <= STAGGER_DEAD_AP and s.t - raw[i0].t <= STAGGER_DEAD_SEC:
            dead = True
        if red:
            misses = 0
            reds += 1
            bgs += 1 if (s.own_red_bg if side == "own" else s.opp_red_bg) else 0
            end = j + 1
        else:
            misses += 1
            if misses >= STAGGER_END_MISSES:
                break
    duration = raw[end - 1].t - raw[i0].t if end > i0 else 0.0
    ok = not dead and reds > 0 and duration >= STAGGER_MIN_SEC and bgs / reds <= STAGGER_BG_MAX
    return end, ok


def _apply_staggers(raw: list[_RawSample], limit: int) -> tuple[list[_RawSample], list[list]]:
    """まとめる前の標本から、側ごとにスタッガーを拾う: STAGGER_HIGH 以上だったあと STAGGER_AFTER_HIGH_SEC 以内に
    バー全体が赤くなり、その赤が STAGGER_MIN_SEC 以上続き、景色が透けているだけでなく、撃破されてもいないとき。
    スタッガー中の衝撃値は STAGGER_IMP にした標本の列と、出来事の列を返す"""
    imps = {"own": [s.own_imp for s in raw], "opp": [s.opp_imp for s in raw]}
    events: list[tuple[int, str]] = []
    for side in ("own", "opp"):
        vals = imps[side]
        last_high_t: Optional[float] = None
        i = 0
        while i < len(raw):
            s = raw[i]
            red = s.own_red if side == "own" else s.opp_red
            if red and last_high_t is not None and s.t - last_high_t <= STAGGER_AFTER_HIGH_SEC:
                end, ok = _stagger_span(raw, side, i)
                last_high_t = None
                if ok:
                    events.append((limit - s.rem, side))
                    for j in range(i, end):
                        vals[j] = STAGGER_IMP
                    i = end
                    continue
            if vals[i] is not None and vals[i] >= STAGGER_HIGH and not red:
                last_high_t = s.t
            i += 1
    out = [_RawSample(s.t, s.rem, s.own_ap, s.opp_ap, imps["own"][i], imps["opp"][i], s.own_red, s.opp_red, s.own_red_bg, s.opp_red_bg)
           for i, s in enumerate(raw)]
    events.sort(key=lambda e: (e[0], 0 if e[1] == "own" else 1))
    return out, [["stagger", sec, side] for sec, side in events]


def _decide_loser(samples: list[list[Optional[int]]]) -> Optional[str]:
    """最後の 3 標本で AP が 2 以下の側（両方またはどちらも該当しなければ None）"""
    tail = samples[-LOSER_TAIL:]
    own_ko = any(row[1] is not None and row[1] <= LOSER_AP_MAX for row in tail)
    opp_ko = any(row[2] is not None and row[2] <= LOSER_AP_MAX for row in tail)
    if own_ko == opp_ko:
        return None
    return "own" if own_ko else "opp"


def _round_int(v: Optional[float]) -> Optional[int]:
    return int(round(v)) if v is not None else None


START_TICK_GAP_SEC = 0.6  # 残り時間が 1 減った変わり目として使う、前後の標本の間の上限
START_TICKS = 5           # 0 秒目を出すのに使う、はじめの変わり目の数（中央の値を使う）


def _start_from_ticks(raw: list[_RawSample], limit: int) -> float:
    """経過 0 秒にあたる t。ラウンドの始めは残り時間が limit のまま数秒止まるので、最初に limit を読んだ時刻ではなく、
    残り時間が 1 減った変わり目（r に変わった瞬間 = 経過 limit - r 秒）から逆算する（はじめの数か所の中央の値）。
    変わり目が無ければ、残り時間が limit だった最初の標本の t"""
    starts = []
    for prev, cur in zip(raw, raw[1:]):
        if prev.rem - cur.rem == 1 and cur.t - prev.t <= START_TICK_GAP_SEC:
            starts.append(cur.t - (limit - cur.rem))
            if len(starts) >= START_TICKS:
                break
    if starts:
        return float(sorted(starts)[len(starts) // 2])
    return next(s.t for s in raw if s.rem == limit)


def _build_round(raw: list[_RawSample], n: int) -> Optional[dict]:
    """1 ラウンド分の生標本をまとめる。経過秒ごとの標本が MIN_ROUND_SAMPLES 未満なら None"""
    if not raw:
        return None
    raw = _smooth_impacts(raw)
    raw, events = _apply_staggers(raw, max(s.rem for s in raw))
    limit = max(s.rem for s in raw)
    start_t = _start_from_ticks(raw, limit)

    by_sec: dict[int, list[_RawSample]] = {}
    for s in raw:
        by_sec.setdefault(limit - s.rem, []).append(s)

    secs = sorted(by_sec)
    if len(secs) < MIN_ROUND_SAMPLES:
        return None

    own_aps = [_median_or_none([s.own_ap for s in by_sec[sec] if s.own_ap is not None]) for sec in secs]
    opp_aps = [_median_or_none([s.opp_ap for s in by_sec[sec] if s.opp_ap is not None]) for sec in secs]
    own_imps = [_max_or_none([s.own_imp for s in by_sec[sec] if s.own_imp is not None]) for sec in secs]
    opp_imps = [_max_or_none([s.opp_imp for s in by_sec[sec] if s.opp_imp is not None]) for sec in secs]

    own_aps = _fix_ap_outliers(own_aps)
    opp_aps = _fix_ap_outliers(opp_aps)

    samples = [
        [sec, _round_int(own_ap), _round_int(opp_ap), _round_int(own_imp), _round_int(opp_imp)]
        for sec, own_ap, opp_ap, own_imp, opp_imp in zip(secs, own_aps, opp_aps, own_imps, opp_imps)
    ]
    return {
        "n": n,
        "limit": limit,
        "start_t": round(start_t, 3),
        "samples": samples,
        "events": events,
        "loser": _decide_loser(samples),
    }


class SingleFlow:
    """シングル戦の画面を順に受け取り、ラウンドごとの試合の流れを組み立てる"""

    def __init__(self, max_sec: int = 300) -> None:
        self.max_sec = max_sec
        self._rounds: list[list[_RawSample]] = []
        self._current: list[_RawSample] = []
        self._last_rem: Optional[int] = None
        self._last_t: Optional[float] = None
        self._round_max: Optional[int] = None
        self._unread_since: Optional[float] = None

    def _close_current(self) -> None:
        if self._current:
            self._rounds.append(self._current)
            self._current = []
        self._last_rem = None
        self._last_t = None
        self._round_max = None

    def observe(self, t: float, frame: Optional[np.ndarray]) -> None:
        """時刻 t（単調増加・秒）の画面を読む"""
        if frame is None:
            return
        f = team_hud.to_1080(frame)
        rem = single_hud.read_timer(f) if self.max_sec == 300 else single_hud.read_timer(f, self.max_sec)
        if rem is None:
            if self._unread_since is None:
                self._unread_since = t
            return

        gap = (t - self._unread_since) if self._unread_since is not None else 0.0
        self._unread_since = None
        if self._current and gap >= ROUND_GAP_SEC:
            self._close_current()

        bars = single_hud.read_bars(f)
        if bars is None:
            return
        own_bar = bars.get("own") or {}
        opp_bar = bars.get("opp") or {}
        own_ap, opp_ap = own_bar.get("ap"), opp_bar.get("ap")
        if own_ap is None and opp_ap is None:
            return

        if self._current and self._last_rem is not None:
            if (rem - self._last_rem >= ROUND_JUMP_SEC and self._round_max is not None
                    and rem >= self._round_max - ROUND_RESTART_NEAR):
                self._close_current()
            elif rem - self._last_rem >= ROUND_JUMP_SEC:
                return  # 読み違いの値（前の値より大きく増えたが、ラウンドの始まりの値ではない）
            elif (self._last_rem - rem > TIMER_DROP_MAX and self._last_t is not None
                    and t - self._last_t <= TIMER_DROP_WINDOW):
                return  # 読み違いの値（短い間に大きく減った）

        self._current.append(_RawSample(
            t=float(t),
            rem=int(rem),
            own_ap=own_ap,
            opp_ap=opp_ap,
            own_imp=own_bar.get("imp"),
            opp_imp=opp_bar.get("imp"),
            own_red=bool(own_bar.get("red")),
            opp_red=bool(opp_bar.get("red")),
            own_red_bg=bool(own_bar.get("red_bg")),
            opp_red_bg=bool(opp_bar.get("red_bg")),
        ))
        self._last_rem = int(rem)
        self._last_t = float(t)
        self._round_max = int(rem) if self._round_max is None else max(self._round_max, int(rem))

    def finish(self) -> dict:
        """集めた標本から、ラウンドごとの試合の流れを dict にして返す"""
        all_raw = [*self._rounds, *([self._current] if self._current else [])]
        rounds: list[dict] = []
        for raw in all_raw:
            built = _build_round(raw, len(rounds) + 1)
            if built is not None:
                rounds.append(built)
        return {"v": FORMAT_VERSION, "rounds": rounds}
