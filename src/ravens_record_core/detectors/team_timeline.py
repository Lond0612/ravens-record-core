"""
チーム戦の試合の流れ（タイムライン）をまとめる（v1.8〜。読み取りは team_hud.py・en_gauge.py）

試合中、約 1 秒ごとに画面を渡す（observe）。試合の終わりに、リザルト画面の読み取りと合わせて、記録にする（finish）。

時刻は「試合の何秒目か」（残り時間 3:00 からの経過。残り時間が読めない画面は、直前に読めたところからの経過で補う）。

出来事（timeline。時刻順。短い配列で持つ）:
  ["p", t, 自チームの合計, 相手の合計, 自チームの増え, 自分の SCORE の増え, 相手の増え]
      ポイントの変化。自チームの増え − 自分の増え = 味方（自分以外）の得たポイント。読めなかったところは null
  ["d", t, "a" | "b", 番号]   撃破（撃破された機体。a = ALPHA・b = BETA）
  ["q", t, "a" | "b" | null, 番号 | null]  プライオリティ・ターゲットの変更（null は解除・誰もプライオリティでない状態）
  ["r", t]                    自分が撃破された（MAIN SYSTEM REBOOTING が出た）
  ["u", t]                    自分が再出撃した（REBOOTING が消えた）
  ["t", t, "a" | "b", 番号]   TA（ターミナルアーマー）を展開した
ポイントは、2 回続けて同じ値が読めたら採用する（減らない・1 回で 400 を超えて増えない）。最後の合計は、リザルト画面の値で補う。
流れる表示の行は数秒出ている。直近 FEED_MEMORY_SEC 秒に見た同じ行（陣営・番号・種類）の数を超えた分だけを、新しい出来事にする
（行の動き出しなどで、ある回だけ読めなかった行を、次の回に二重に数えないため。同じ機体が数秒のうちに 2 回撃破されることは無い）。

集計（summary）:
  team_kills / team_deaths: 相手・自チームの撃破された数（流れる表示の色）
  own_deaths: 自分の撃破された数（自分の番号の「撃破」と、それに当たらない REBOOTING。試合の終わりぎわの撃破は REBOOTING が出ない）
  own_slot / own_slot_basis: 自分の番号と、その決め方（emblem: エンブレム / death: 自分が撃破された時刻の「撃破」の番号）
  priority_sec: {"a": {"1": 秒, ...}, "b": {...}} 陣営・番号ごとに、プライオリティだった秒数
  targets: {"own": [1番, 2番, 3番], "opp": [...]} 被ターゲット数（その機体をロックしていた敵の数）の、試合の秒ごとの並び。
      1 秒 1 文字の "0"〜"3"（読めなかった秒は "."）。own = 自チーム（画面の左の欄）・opp = 相手（右の欄）。
      読み取りは約 1 秒ごとなので、読めなかった秒は、TARGET_FILL_SEC 秒以内の直前の値で埋める
  en: 自分の EN 残量（0〜100 の整数。読めなかった秒は null）の、試合の秒ごとの並び（長さは試合の長さ。
      同じ秒に複数回読めたときは中央値。一度も読めなければ入れない。観戦では spectated_timeline が除く）
"""

from __future__ import annotations

import time
from collections import Counter, deque
from typing import Optional

import numpy as np

from ravens_record_core.detectors import en_gauge, match_end, single_hud, team_hud

MATCH_SEC = 180
MAX_STEP = 400          # 1 回の読み取りで増えうるポイントの上限（それより大きい増えは読み誤り）
MERGE_SEC = 2.5         # この秒数以内のポイントの変化は、1 つの出来事にまとめる
DEATH_MATCH_SEC = 6.0   # 自分の REBOOTING と、自チームの「撃破」を同じ出来事とみなす時刻の差（REBOOTING は撃破の 4 秒ほどあとに出る）
FEED_MEMORY_SEC = 5.0   # 流れる表示の行を、同じ行とみなす時間
TARGET_FILL_SEC = 2     # 被ターゲット数: 読めなかった秒を、直前の値で埋める上限
TA_CONFIRM = 2          # TA: 展開・終了とみなす連続の読み取り回数
PRIORITY_CONFIRM = 2    # プライオリティの「!」マーク: 変化（付与・解除）とみなす連続の読み取り回数
SIDE_CODE = {"ALPHA": "a", "BETA": "b"}


class _Confirmed:
    """2 回続けて同じ値が読めたら採用する数字（減らない・急に増えすぎない）"""

    def __init__(self) -> None:
        self.value = 0
        self.pending: Optional[int] = None
        self.pending_t: Optional[float] = None

    def feed(self, v: Optional[int], t: float) -> Optional[tuple[float, int, int]]:
        """新しく採用したら (最初に読めた時刻, 前の値, 新しい値)"""
        if v is None or v == self.value or v < self.value or v - self.value > MAX_STEP:
            self.pending = None
            return None
        if self.pending == v:
            old, self.value, self.pending = self.value, v, None
            return self.pending_t, old, v
        self.pending, self.pending_t = v, t
        return None


class TeamTimeline:
    def __init__(self, emblem: Optional[np.ndarray] = None, debug: Optional[list] = None, match_sec: int = MATCH_SEC) -> None:
        self.emblem = emblem
        self.match_sec = match_sec   # 試合の長さ（ランクマッチは 3 分。チームのカスタムマッチは、ルームの制限時間）
        self.debug = debug   # 渡すと、1 回ごとの読み取りを足す（調査用。monitor/team.py の TeamDebug）
        self.started = False
        self.offset: Optional[float] = None      # 実際の時刻 − 試合の秒（残り時間から）
        self.last_t = 0.0
        self.timer_visible = False
        self.fields = {k: _Confirmed() for k in ("own", "opp", "score")}
        self.changes: list[tuple[float, str, int, int]] = []
        self.events: list[list] = []
        self.feed_seen: deque = deque()   # (時刻, その回に見えた行の数え)
        self.target_reads: dict[int, dict] = {}   # 試合の秒 → その秒に最後に読めた被ターゲット数
        self.en_reads: dict[int, list[float]] = {}   # 試合の秒 → その秒に読めた自分の EN（0〜100）
        self.ta_active: dict[tuple[str, int], bool] = {}
        self.ta_pending: dict[tuple[str, int], float] = {}
        self.ta_off: dict[tuple[str, int], int] = {}
        self.ta_events: list[tuple[float, str, int]] = []   # (時刻, "own" | "opp", 番号 1〜3)
        self.priority_hud: tuple[Optional[str], Optional[int]] = (None, None)
        self.priority_pending: Optional[tuple[Optional[str], Optional[int]]] = None
        self.priority_pending_t: Optional[float] = None
        self.priority_pending_n = 0
        self.priority_hud_events: list[tuple[float, Optional[str], Optional[int]]] = []
        self.rebooting = False
        self.hud_side: Optional[str] = None
        self.emblem_slot: Optional[int] = None
        self.emblem_candidates: list[int] = []
        self.emblem_tries = 0

    # ---- 試合中 ----------------------------------------------------------

    def observe(self, wall: float, frame: np.ndarray) -> None:
        if not team_hud.available() or frame is None:
            return
        f = team_hud.to_1080(frame)
        # シングルと同じ時計。固定の位置で読めない画面では周囲のずれも探す。
        remaining = single_hud.read_timer(f, self.match_sec)
        self.timer_visible = remaining is not None   # この回に残り時間が読めたか（チームのカスタムマッチで、試合の終わりを探す手がかり）
        if remaining is not None:
            t = float(self.match_sec - remaining)
            est = wall - t
            # 残り時間は 1 秒刻みなので、実際の時刻との差は、いちばん大きいもの（秒の変わり目に近いもの）を使う
            self.offset = est if self.offset is None else max(self.offset, est) if abs(est - self.offset) < 3 else est
            self.started = True
        elif not self.started or self.offset is None:
            return
        t = round(min(max(wall - self.offset, 0.0), self.match_sec + 5), 1)
        self.last_t = t

        if self.hud_side is None:
            self.hud_side = match_end.read_own_side(frame)
        emblem_scores = None
        if self.emblem is not None and self.emblem_slot is None and self.emblem_tries < 20:
            self.emblem_tries += 1
            emblem_scores = team_hud.emblem_scores(f, self.emblem)
            slot, candidates = team_hud.own_slot_from_emblem(emblem_scores)
            if slot is not None:
                self.emblem_slot = slot
            elif candidates:
                self.emblem_candidates = sorted(set(self.emblem_candidates) | set(candidates))

        reads = {}
        for field, conf in self.fields.items():
            reads[field] = team_hud.read_field(f, field)
            got = conf.feed(reads[field], t)
            if got is not None:
                self.changes.append((got[0], field, got[1], got[2]))

        feed = team_hud.read_feed(f)
        for kind, side, slot in self._new_rows(t, feed):
            self.events.append(["q" if kind == "priority" else "d", t, SIDE_CODE[side], slot])

        targets = team_hud.read_targets(f)
        if targets is not None and 0 <= t < self.match_sec:
            self.target_reads[int(t)] = targets

        ta = team_hud.read_ta(f)
        if ta is not None and 0 <= t < self.match_sec:
            self._update_ta(t, ta)

        priority = team_hud.read_priority(f) if remaining is not None and 0 <= t < self.match_sec else None
        if priority is not None:
            self._update_priority(t, priority)

        en = en_gauge.read_en(f)
        if en is not None and 0 <= t < self.match_sec:
            self.en_reads.setdefault(int(t), []).append(en["en"])

        rebooting = team_hud.is_rebooting(f)
        if self.debug is not None:
            self.debug.append({"wall": round(wall, 2), "t": t, "timer": remaining, **reads, "feed": feed, "reboot": rebooting,
                               "targets": targets, "ta": ta, "priority": priority, "en": en["en"] if en is not None else None,
                               "emblem": [round(s, 3) for s in emblem_scores] if emblem_scores else None, "side": self.hud_side})
        if rebooting != self.rebooting:
            self.events.append(["r" if rebooting else "u", t])
            self.rebooting = rebooting

    def _new_rows(self, t: float, rows: list) -> list:
        """直近 FEED_MEMORY_SEC 秒に見た数を超えた分の行"""
        while self.feed_seen and t - self.feed_seen[0][0] > FEED_MEMORY_SEC:
            self.feed_seen.popleft()
        now = Counter(rows)
        new = []
        for row, n in now.items():
            seen = max((c[row] for _, c in self.feed_seen), default=0)
            new += [row] * max(0, n - seen)
        self.feed_seen.append((t, now))
        return new

    def _update_ta(self, t: float, ta: dict[str, list[bool]]) -> None:
        """TA の読み取りを反映する。2 回続けて True で展開、いったん 2 回続けて False で次を数えられるようにする"""
        for side in ("own", "opp"):
            flags = ta.get(side)
            if not flags:
                continue
            for i, on in enumerate(flags):
                key = (side, i + 1)
                if self.ta_active.get(key):
                    if on:
                        self.ta_off[key] = 0
                    else:
                        self.ta_off[key] = self.ta_off.get(key, 0) + 1
                        if self.ta_off[key] >= TA_CONFIRM:
                            self.ta_active[key] = False
                            self.ta_off[key] = 0
                elif on:
                    if key in self.ta_pending:
                        self.ta_events.append((self.ta_pending.pop(key), side, i + 1))
                        self.ta_active[key] = True
                        self.ta_off[key] = 0
                    else:
                        self.ta_pending[key] = t
                else:
                    self.ta_pending.pop(key, None)

    def _update_priority(self, t: float, state: tuple[Optional[str], Optional[int]]) -> None:
        """左右の欄の黄色い「!」マークの読み取りを反映する。PRIORITY_CONFIRM 回続けて同じ状態になったら変化として記録する"""
        if state == self.priority_hud:
            self.priority_pending = None
            self.priority_pending_t = None
            self.priority_pending_n = 0
            return
        if self.priority_pending == state:
            self.priority_pending_n += 1
            if self.priority_pending_n >= PRIORITY_CONFIRM:
                self.priority_hud = state
                self.priority_hud_events.append((self.priority_pending_t, state[0], state[1]))
                self.priority_pending = None
                self.priority_pending_t = None
                self.priority_pending_n = 0
        else:
            self.priority_pending = state
            self.priority_pending_t = t
            self.priority_pending_n = 1

    def start_epoch(self) -> Optional[float]:
        """試合の流れの 0 秒目の時刻（time.time() の値）。observe に渡した時刻は time.monotonic() なので、いまの差で直す。
        残り時間を一度も読めていなければ None"""
        if self.offset is None:
            return None
        return time.time() - (time.monotonic() - self.offset)

    # ---- 試合の終わり -------------------------------------------------------

    def hud_totals(self) -> dict:
        """試合中の表示で最後に読めた合計 {"own", "opp", "score"}（リザルト画面の読み取りの確かめに使う）。読めていなければ {}"""
        return {k: c.value for k, c in self.fields.items()} if self.started else {}

    def finish(self, own_side: Optional[str], final_own: Optional[int], final_opp: Optional[int],
               final_score: Optional[int]) -> Optional[dict]:
        """記録にする {"timeline": [...], "summary": {...}}。試合中の表示を一度も読めなければ None"""
        if not self.started:
            return None
        own_side = own_side or self.hud_side
        # 最後の合計をリザルト画面の値で補う（最後の撃破が、読む前に試合が終わったときなど）
        end_t = float(self.match_sec)
        for field, final in (("own", final_own), ("opp", final_opp), ("score", final_score)):
            conf = self.fields[field]
            if final is not None and final > conf.value:
                self.changes.append((end_t, field, conf.value, final))
                conf.value = final
        non_q = [e for e in self.events if e[0] != "q"]
        feed_q = [e for e in self.events if e[0] == "q"]
        timeline = self._point_events() + non_q + self._priority_timeline(own_side, feed_q) + self._ta_timeline(own_side)
        timeline.sort(key=lambda e: (e[1], "pdqrut".index(e[0])))
        summary = self._summary(timeline, own_side)
        targets = self._target_series()
        if targets is not None:
            summary["targets"] = targets
        en = self._en_series()
        if en is not None:
            summary["en"] = en
        return {"timeline": timeline, "summary": summary}

    def _priority_timeline(self, own_side: Optional[str], feed_q: list[list]) -> list[list]:
        """流れる表示のプライオリティ更新（feed_q）と、HUD の「!」マークの変化を時刻順に統合する。
        「!」マークで誰もプライオリティでなくなった瞬間を ["q", t, None, None] として記録し、
        撃破後の再出撃などで流れる表示が出ずに復帰した場合も補う"""
        if not self.priority_hud_events:
            return feed_q
        own_code = SIDE_CODE.get(own_side) if own_side else None
        opp_code = ("b" if own_code == "a" else "a") if own_code else None
        raw: list[tuple[float, int, Optional[str], Optional[int]]] = [
            (e[1], 0, e[2], e[3]) for e in feed_q
        ]
        for t, side, slot in self.priority_hud_events:
            if side is None:
                raw.append((t, 1, None, None))
            elif own_code:
                raw.append((t, 1, own_code if side == "own" else opp_code, slot))
        raw.sort(key=lambda x: (x[0], x[1]))
        out: list[list] = []
        holder: Optional[tuple[str, int]] = None
        for t, _, code, slot in raw:
            if code is None or slot is None:
                if holder is not None:
                    out.append(["q", t, None, None])
                    holder = None
            elif holder != (code, slot):
                out.append(["q", t, code, slot])
                holder = (code, slot)
        return out

    def _ta_timeline(self, own_side: Optional[str]) -> list[list]:
        """控えておいた TA の展開を、陣営コード（a / b）に直して出来事にする。陣営が分からなければ空"""
        own_code = SIDE_CODE.get(own_side) if own_side else None
        if not own_code:
            return []
        opp_code = "b" if own_code == "a" else "a"
        return [["t", t, own_code if side == "own" else opp_code, slot] for t, side, slot in self.ta_events]

    def _target_series(self) -> Optional[dict]:
        """被ターゲット数の、試合の秒ごとの並び（summary の targets）。一度も読めていなければ None"""
        if not self.target_reads:
            return None
        out = {side: [[] for _ in range(3)] for side in ("own", "opp")}
        last, last_sec = None, None
        for sec in range(self.match_sec):
            read = self.target_reads.get(sec)
            if read is not None:
                last, last_sec = read, sec
            elif last is None or sec - last_sec > TARGET_FILL_SEC:
                last = None
            for side in out:
                for i in range(3):
                    out[side][i].append(str(last[side][i]) if last is not None else ".")
        return {side: ["".join(chars) for chars in slots] for side, slots in out.items()}

    def _en_series(self) -> Optional[list[Optional[int]]]:
        """自分の EN の、試合の秒ごとの並び（summary の en。0〜100 の整数、読めなかった秒は None）。一度も読めていなければ None"""
        if not self.en_reads:
            return None
        return [
            int(round(float(np.median(self.en_reads[sec])))) if sec in self.en_reads else None
            for sec in range(self.match_sec)
        ]

    def _point_events(self) -> list[list]:
        """ポイントの変化を、近い時刻どうしまとめて ["p", t, 自チーム, 相手, 自チームの増え, 自分の増え, 相手の増え]"""
        out: list[list] = []
        totals = {"own": 0, "opp": 0}
        group: list[tuple[float, str, int, int]] = []

        def flush() -> None:
            if not group:
                return
            d = {"own": 0, "opp": 0, "score": 0}
            for _, field, old, new in group:
                d[field] += new - old
                if field in totals:
                    totals[field] = new
            out.append(["p", round(group[0][0], 1), totals["own"], totals["opp"], d["own"], d["score"], d["opp"]])
            group.clear()

        for change in sorted(self.changes):
            if group and change[0] - group[0][0] > MERGE_SEC:
                flush()
            group.append(change)
        flush()
        return out

    def _summary(self, timeline: list[list], own_side: Optional[str]) -> dict:
        own_code = SIDE_CODE.get(own_side) if own_side else None
        downs = [e for e in timeline if e[0] == "d"]
        reboots = [e[1] for e in timeline if e[0] == "r"]
        slot, basis = self.emblem_slot, "emblem" if self.emblem_slot else None
        if slot is None and own_code:
            # 自分が撃破された時刻に出た、自チームの「撃破」の番号（同じエンブレムの味方がいるときは、その候補の中から）
            hits = Counter(e[3] for e in downs for r in reboots
                           if e[2] == own_code and abs(e[1] - r) <= DEATH_MATCH_SEC
                           and (not self.emblem_candidates or e[3] in self.emblem_candidates))
            if hits:
                best, n = hits.most_common(1)[0]
                if n * 2 > sum(hits.values()):
                    slot, basis = best, "death"
        own_downs = [e[1] for e in downs if own_code and slot is not None and e[2] == own_code and e[3] == slot]
        own_deaths = len(own_downs) + sum(1 for r in reboots if not any(abs(r - d) <= DEATH_MATCH_SEC for d in own_downs))
        priority: dict[str, dict[str, float]] = {}
        holder: Optional[tuple[str, int, float]] = None
        for e in timeline:
            if e[0] != "q":
                continue
            t, side, s = e[1], e[2], e[3]
            if holder is not None:
                prev_side, prev_s, since = holder
                if prev_side == side and prev_s == s:
                    continue
                priority.setdefault(prev_side, {}).setdefault(str(prev_s), 0.0)
                priority[prev_side][str(prev_s)] += max(0.0, t - since)
                holder = None
            if side in ("a", "b") and s is not None:
                holder = (side, s, t)
        if holder is not None:
            prev_side, prev_s, since = holder
            priority.setdefault(prev_side, {}).setdefault(str(prev_s), 0.0)
            priority[prev_side][str(prev_s)] += max(0.0, self.match_sec - since)
        priority = {side: {k: round(v) for k, v in m.items()} for side, m in priority.items()}
        return {
            "team_kills": sum(1 for e in downs if own_code and e[2] != own_code) if own_code else None,
            "team_deaths": sum(1 for e in downs if own_code and e[2] == own_code) if own_code else None,
            "own_deaths": own_deaths,
            "own_slot": slot,
            "own_slot_basis": basis,
            "priority_sec": priority,
        }

