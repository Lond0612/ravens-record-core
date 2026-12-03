"""
シングル戦（1 対 1）の試合の流れをラウンドごとにまとめる（読み取りは single_hud.py・en_gauge.py）

試合中（または録画から）、画面を順に渡す（observe）。最後に finish() でラウンドごとの推移と出来事にする。

finish() の返り値:
  {
    "v": 1,
    "rounds": [
      {
        "n": 1,               # ラウンド番号（1 始まり。短すぎるラウンドを除いたあとで振る）
        "limit": 180,         # そのラウンドの最大の残り時間（秒）
        "start_t": 1234.5,    # 経過 0 秒にあたる t（残り時間が 1 減った変わり目から逆算。無ければ limit だった最初の標本の t）
        "samples": [[経過秒, 自分の AP, 相手の AP, 自分の衝撃値, 相手の衝撃値, 自分の EN], ...],  # 自分の EN は 0〜100 の整数（無ければ None。古いデータは 5 要素）
        "events": [[種類, 経過秒, "own" | "opp"], ...],  # 種類: "stagger" / "pa"（パルスアーマー）/ "ta"（ターミナルアーマー）。経過秒は 0.1 秒まで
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

from ravens_record_core.detectors import en_gauge, single_hud, team_hud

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
# スタッガー: 衝撃値のバー全体が赤に変わった瞬間（赤く点滅しながら数秒で空になる）。
# 一発で満タンになることがあるので、直前の衝撃値は見ない。後ろの赤い景色が透けて全体が赤く見えるものは、
# 枠の行まで赤い・赤が途切れ途切れで短い、で除く（2026-12-01、11/28〜12/1 の録画 11 本で確かめた）
STAGGER_END_MISSES = 2        # 赤くない標本がこの数続いたら、スタッガーが終わった
STAGGER_MIN_SEC = 0.75        # 赤がこの秒数以上続いたときだけスタッガー（景色が一瞬透けただけのものを除く）
STAGGER_MIN_RED_SEC = 0.95    # 赤い標本の数 × 読む間隔がこの秒数以上のときだけ（景色の赤い光は途切れ途切れで、0.25 秒おきに 3 つ以下だった。
                              #   本物は 4 つ以上。試合中と録画で読む間隔が違っても同じ基準になるよう、数ではなく秒で数える）
STAGGER_BG_MAX = 0.7          # 赤い標本のうち、枠の行まで赤い（景色が透けている）ものがこの割合を超えたら、スタッガーにしない
STAGGER_DEAD_AP = 2.0         # 赤くなった直後（STAGGER_DEAD_SEC 以内）に、その側の AP がこれ以下なら、撃破されて赤くなっただけ
STAGGER_DEAD_SEC = 1.0        # （AP のバーが減りきるまで少しかかるため 1 秒。録画 11 本で、スタッガーのあとに撃破されたものは
                              #   赤くなってから 1.75 秒以上あとだった。それはスタッガーとして残す）
STAGGER_IMP = 100.0           # スタッガー中の衝撃値（グラフでは満タンのまま）

# TA・PA（パルスアーマー）: 衝撃値のバーが水色になる（満タンから中央へ縮んで消える）。AP が空なら TA、残っていれば PA（任意で使う）。
# （2026-12-01、11/30 の録画で確かめた）
ARMOR_START = 0.6     # 水色がこの割合以上になったら始まり（始まりは満タン近く。同じ側に複数見つかれば、いちばん確からしい 1 つだけ）
ARMOR_KEEP = 0.08      # この割合以上の水色が続く間は、同じ TA・PA（縮んでいくため）
ARMOR_END_MISSES = 3   # 水色が無い標本がこの数続いたら終わり
ARMOR_MIN_SEC = 0.75   # 水色がこの秒数以上続いたものだけ（景色の一瞬の水色を除く）
ARMOR_AP_MIN = 0.5     # 始まりの AP（中央の値）がこれより大きければ PA、以下なら TA（TA の間は AP のバーが空になる）
ARMOR_AP_SAMPLES = 4   # 始まりの AP を見る標本の数
ARMOR_IMP_MAX = 3.0    # 水色の間に、黄〜橙の衝撃値がこれより多く見える標本が半分を超えたら、景色が水色に光っただけ
# コア拡張（PA・TA）は、1 フェーズに 1 回しか使えない（どちらか一方を積む）。同じ側の候補が複数見つかったら（景色や攻撃の光で
# 水色に見えたものが混じる）、いちばん確からしい 1 つだけを残す: 水色が長く続いたもの（PA は約 10 秒かけて縮む）→ 始まりの水色が多いもの
# （2026-12-04、1 フェーズに PA が 2〜7 回出ていた記録を受けて）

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
    own_blue: float = 0.0     # 衝撃値のバーが水色の割合（TA・PA）
    opp_blue: float = 0.0
    own_en: Optional[float] = None  # 自分の EN 残量（0〜100。読めなければ None）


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
    return [_RawSample(s.t, s.rem, s.own_ap, s.opp_ap, own[i], opp[i], s.own_red, s.opp_red, s.own_red_bg, s.opp_red_bg,
                       s.own_blue, s.opp_blue, s.own_en)
            for i, s in enumerate(raw)]


def _sample_interval(raw: list[_RawSample]) -> float:
    """標本を読んだ間隔（秒。前後の差の中央の値）。2 つ未満なら 0.25"""
    gaps = [b.t - a.t for a, b in zip(raw, raw[1:]) if b.t > a.t]
    return float(np.median(gaps)) if gaps else 0.25


def _stagger_span(raw: list[_RawSample], side: str, i0: int, interval: float = 0.25) -> tuple[int, bool, bool]:
    """i0 番目（赤くなった標本）から、赤が続く範囲の終わり（含まない）と、それがスタッガーとみなせるか、撃破されて赤くなったか"""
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
    ok = (not dead and reds > 0 and reds * interval >= STAGGER_MIN_RED_SEC and duration >= STAGGER_MIN_SEC
          and bgs / reds <= STAGGER_BG_MAX)
    return end, ok, dead


def _elapsed(t: float, start_t: float) -> float:
    """出来事の時刻: ラウンドの 0 秒目からの経過秒（0.1 秒まで。残り時間の整数の秒だと、最大 1 秒ずれるため）"""
    return round(max(0.0, t - start_t), 1)


def _apply_staggers(raw: list[_RawSample], start_t: float) -> tuple[list[_RawSample], list[list]]:
    """まとめる前の標本から、側ごとにスタッガーを拾う: 衝撃値のバー全体が赤くなり（スタッガー中の赤い点滅）、その赤が
    STAGGER_MIN_SEC 以上・赤い標本が STAGGER_MIN_RED_SEC 秒分以上続き、景色が透けているだけでなく、撃破されてもいないとき。
    直前の衝撃値は見ない（一発で満タンになることがあり、その前の値は当てにならない）。
    スタッガー中の衝撃値は STAGGER_IMP にした標本の列と、出来事の列を返す"""
    imps = {"own": [s.own_imp for s in raw], "opp": [s.opp_imp for s in raw]}
    events: list[tuple[float, str]] = []
    interval = _sample_interval(raw)
    for side in ("own", "opp"):
        vals = imps[side]
        i = 0
        while i < len(raw):
            s = raw[i]
            if not (s.own_red if side == "own" else s.opp_red):
                i += 1
                continue
            end, ok, dead = _stagger_span(raw, side, i, interval)
            if ok:
                events.append((_elapsed(s.t, start_t), side))
                for j in range(i, end):
                    vals[j] = STAGGER_IMP
                i = max(end, i + 1)
            elif dead:
                i = max(end, i + 1)  # 撃破されて赤くなった範囲は、途中から数え直さない（撃破の赤をスタッガーにしないため）
            else:
                # 景色の赤が透けた標本に続いて本物のスタッガーが始まることがあるので、次の、枠の行まで赤くない赤から数え直す
                i = next((j for j in range(i + 1, end)
                          if (raw[j].own_red if side == "own" else raw[j].opp_red)
                          and not (raw[j].own_red_bg if side == "own" else raw[j].opp_red_bg)), max(end, i + 1))
    out = [_RawSample(s.t, s.rem, s.own_ap, s.opp_ap, imps["own"][i], imps["opp"][i], s.own_red, s.opp_red, s.own_red_bg, s.opp_red_bg,
                      s.own_blue, s.opp_blue, s.own_en)
           for i, s in enumerate(raw)]
    events.sort(key=lambda e: (e[0], 0 if e[1] == "own" else 1))
    return out, [["stagger", sec, side] for sec, side in events]


def _armor_events(raw: list[_RawSample], start_t: float) -> list[tuple[float, str, str]]:
    """TA・PA の始まり [(経過秒, "ta" | "pa", 側)]。衝撃値のバーが水色になり（ARMOR_START 以上）、ARMOR_MIN_SEC 以上続いたもの。
    始まりの AP が残っていれば PA、空なら TA。コア拡張は 1 フェーズに 1 回なので、各側でいちばん確からしい 1 つだけを返す"""
    out: list[tuple[float, str, str]] = []
    for side in ("own", "opp"):
        best: Optional[tuple[tuple[float, float], tuple[float, str, str]]] = None  # ((続いた秒数, 始まりの水色), 候補)
        i = 0
        while i < len(raw):
            blue = raw[i].own_blue if side == "own" else raw[i].opp_blue
            if blue < ARMOR_START:
                i += 1
                continue
            start, misses, end = i, 0, i + 1
            for j in range(i + 1, len(raw)):
                b = raw[j].own_blue if side == "own" else raw[j].opp_blue
                if b >= ARMOR_KEEP:
                    misses, end = 0, j + 1
                else:
                    misses += 1
                    if misses >= ARMOR_END_MISSES:
                        break
            span = raw[start:end]
            imps = [(s.own_imp if side == "own" else s.opp_imp) for s in span]
            yellow = sum(1 for v in imps if v is not None and v > ARMOR_IMP_MAX)
            dur = raw[end - 1].t - raw[start].t
            if dur >= ARMOR_MIN_SEC and yellow * 2 <= len(span):
                aps = [a for a in ((s.own_ap if side == "own" else s.opp_ap) for s in raw[start:start + ARMOR_AP_SAMPLES]) if a is not None]
                kind = "pa" if aps and float(np.median(aps)) > ARMOR_AP_MIN else "ta"
                score = (dur, raw[start].own_blue if side == "own" else raw[start].opp_blue)
                if best is None or score > best[0]:
                    best = (score, (_elapsed(raw[start].t, start_t), kind, side))
            i = end
        if best is not None:
            out.append(best[1])
    return out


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


LIMIT_MIN_COUNT = 2  # ラウンドの最大の残り時間には、この数以上の標本で読めた値だけを使う（1 回だけの読み違いで、ラウンド全体がずれないように）


def _round_limit(raw: list[_RawSample]) -> int:
    """ラウンドの最大の残り時間。LIMIT_MIN_COUNT 回以上読めた値の最大（1 秒に数回読むので、正しい値は何度も出る）。
    そういう値が無ければ、ただの最大"""
    counts: dict[int, int] = {}
    for s in raw:
        counts[s.rem] = counts.get(s.rem, 0) + 1
    repeated = [r for r, c in counts.items() if c >= LIMIT_MIN_COUNT]
    return max(repeated) if repeated else max(counts)


def _build_round(raw: list[_RawSample], n: int) -> Optional[dict]:
    """1 ラウンド分の生標本をまとめる。経過秒ごとの標本が MIN_ROUND_SAMPLES 未満なら None"""
    if not raw:
        return None
    raw = _smooth_impacts(raw)
    limit = _round_limit(raw)
    raw = [s for s in raw if s.rem <= limit]  # 最大より大きい、1 回だけの読み違いは捨てる
    start_t = _start_from_ticks(raw, limit)
    raw, events = _apply_staggers(raw, start_t)
    events = sorted(events + [[kind, sec, side] for sec, kind, side in _armor_events(raw, start_t)],
                    key=lambda e: (e[1], 0 if e[2] == "own" else 1, e[0]))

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
    own_ens = [_median_or_none([s.own_en for s in by_sec[sec] if s.own_en is not None]) for sec in secs]

    own_aps = _fix_ap_outliers(own_aps)
    opp_aps = _fix_ap_outliers(opp_aps)

    samples = [
        [sec, _round_int(own_ap), _round_int(opp_ap), _round_int(own_imp), _round_int(opp_imp), _round_int(own_en)]
        for sec, own_ap, opp_ap, own_imp, opp_imp, own_en in zip(secs, own_aps, opp_aps, own_imps, opp_imps, own_ens)
    ]
    return {
        "n": n,
        "limit": limit,
        "start_t": round(start_t, 3),
        "samples": samples,
        "events": events,
        "loser": _decide_loser(samples),
    }


EARLY_SAMPLES = 2  # ラウンドの始めの、この数までの標本は、あとの値と食い違えば読み違いとして捨てる
CONTINUE_TOL_SEC = 3.0  # 区切りの前後で、残り時間の減り方と時刻の進み方の差がこの秒数以内なら、同じラウンドの続き
CONTINUE_REM_TOL = TIMER_DROP_MAX  # 後ろの区切りの最大の残り時間が、前の区切りの最後の値よりこの数まで大きくても続きとみなす
                                   # （同じ秒の続き〈113 → 113〉や、前の最後の値の小さめの読み違い〈113 を 111〉。
                                   #  v2.4.4 で 0.2 秒ごとに読むようになり、同じ秒の続きで分かれたままになっていた）


def _join_continued(segments: list[list[_RawSample]]) -> list[list[_RawSample]]:
    """読み違い（ラウンドの始まりのような大きな値）で分かれてしまった区切りを、前のラウンドにつなぎ直す。
    後ろの区切りの最大の残り時間（何度も読めた値）が、前の区切りの最後の残り時間 + CONTINUE_REM_TOL 以下で、
    その間の時刻の進み方と残り時間の減り方が CONTINUE_TOL_SEC 以内で合えば、同じラウンドの続き（大きすぎる値は捨てる）。
    本物の新しいラウンドは、残り時間が始まりの値まで戻るのに時刻は進んでいるので、時刻の条件で分かれたままになる"""
    out: list[list[_RawSample]] = []
    for seg in segments:
        if out and seg and out[-1]:
            prev = out[-1]
            limit = _round_limit(seg)
            body = [s for s in seg if s.rem <= limit]
            last = prev[-1]
            if (body and limit <= last.rem + CONTINUE_REM_TOL
                    and abs((body[0].t - last.t) - (last.rem - body[0].rem)) <= CONTINUE_TOL_SEC):
                out[-1] = prev + body
                continue
        out.append(seg)
    return out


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
                if len(self._current) > EARLY_SAMPLES:
                    return  # 読み違いの値（短い間に大きく減った）
                # ラウンドの始めの数標本しかないときは、そちらが読み違い（大きすぎる値）だったとみなして捨て、今の値から始め直す
                # （そうしないと、読み違いの大きな値がラウンドの最大になり、正しい値を捨て続け、次のラウンドの始まりも見逃す）
                self._current = []
                self._round_max = None

        en = en_gauge.read_en(f)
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
            own_blue=float(own_bar.get("blue") or 0.0),
            opp_blue=float(opp_bar.get("blue") or 0.0),
            own_en=en["en"] if en is not None else None,
        ))
        self._last_rem = int(rem)
        self._last_t = float(t)
        self._round_max = int(rem) if self._round_max is None else max(self._round_max, int(rem))

    def finish(self) -> dict:
        """集めた標本から、ラウンドごとの試合の流れを dict にして返す"""
        all_raw = _join_continued([*self._rounds, *([self._current] if self._current else [])])
        rounds: list[dict] = []
        for raw in all_raw:
            built = _build_round(raw, len(rounds) + 1)
            if built is not None:
                rounds.append(built)
        return {"v": FORMAT_VERSION, "rounds": rounds}
