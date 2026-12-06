"""
決まった言葉（見出し・帯・状態の文・PT など）を、ゲームの文字の形（テンプレート）と照らし合わせて読む（Tesseract とは別の読み取りの経路）。

レート・順位の数字（rate_digits.py）と同じ考え方を、1 文字ずつではなく、言葉のかたまりごとに使う。
・文字の画素（対象ごとの色・明るさで決める）を囲む範囲を切り出し、高さを TEXT_H にそろえる（濃淡のまま。明るさは 0〜1 に伸ばし、少しぼかす）
・テンプレート（shape_templates.py）のうち、縦横の比が近いものと、重なり具合（正規化相互相関）を比べる
・いちばん近い値が MIN_SCORE 以上で、2 番目の値（別の言葉）より MARGIN 以上近いときだけ、その値にする。それ以外は None
  （None のときは、呼び出し側が今までどおり Tesseract で読む。テンプレートは運営者の録画（日本語のゲーム）から作るため、
   ほかの言語のゲーム（フォントが違う）では、たいてい None になり、Tesseract の読み方のまま）
"""

from __future__ import annotations

import weakref
from typing import Optional

import cv2
import numpy as np

TEXT_H = 24
MIN_SCORE = 0.80
MARGIN = 0.05
MAX_ASPECT_DIFF = 0.15   # 縦横の比が、これより違うテンプレートとは比べない（言葉の長さが違う）
MIN_PART_HEIGHT = 0.25   # 範囲の高さに対する、文字とみなすかたまりの高さの下限（点のような汚れを外す）
MAX_PART_HEIGHT = 0.95   # 上限（範囲いっぱいの縦の線・枠を外す）


def text_box(mask: np.ndarray, min_height: float = MIN_PART_HEIGHT) -> Optional[tuple[int, int, int, int]]:
    """文字の画素（mask）のうち、文字らしい高さ（範囲の高さに対する割合 min_height〜MAX_PART_HEIGHT）のかたまりをすべて囲む範囲 (x0, y0, x1, y1)。無ければ None"""
    mask = mask.astype(np.uint8)
    h = mask.shape[0]
    count, _, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    boxes = []
    for i in range(1, count):
        x, y, w, hh, area = stats[i]
        if hh < h * min_height or hh > h * MAX_PART_HEIGHT or area < 4:
            continue
        boxes.append((x, y, x + w, y + hh))
    if not boxes:
        return None
    return min(b[0] for b in boxes), min(b[1] for b in boxes), max(b[2] for b in boxes), max(b[3] for b in boxes)


def normalize(gray: np.ndarray) -> np.ndarray:
    """切り出した文字の濃淡の画像を、比べる形にそろえる（縦横の比は保って高さを TEXT_H に。明るさを 0〜1 に伸ばし、少しぼかす）"""
    h, w = gray.shape[:2]
    scale = TEXT_H / h
    width = max(1, int(round(w * scale)))
    resized = cv2.resize(gray, (width, TEXT_H), interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC).astype(np.float32)
    lo, hi = float(resized.min()), float(resized.max())
    resized = (resized - lo) / (hi - lo) if hi > lo else np.zeros_like(resized)
    return cv2.GaussianBlur(resized, (3, 3), 0)


def cut(gray: np.ndarray, mask: np.ndarray, min_height: float = MIN_PART_HEIGHT) -> Optional[np.ndarray]:
    """文字の範囲を切り出して、比べる形にしたもの。文字が無ければ None"""
    box = text_box(mask, min_height)
    if box is None:
        return None
    x0, y0, x1, y1 = box
    if x1 - x0 < 2 or y1 - y0 < 2:
        return None
    # 文字でない画素（背景の模様）は暗くする。文字の画素の縁は残す
    keep = cv2.dilate(mask.astype(np.uint8), np.ones((3, 3), np.uint8))[y0:y1, x0:x1]
    return normalize(gray[y0:y1, x0:x1].astype(np.float32) * keep)


def _score(a: np.ndarray, b: np.ndarray) -> float:
    """正規化相互相関（-1〜1）。unit_vector どうしの内積と同じ値"""
    return float(np.dot(unit_vector(a), unit_vector(b)))


def unit_vector(a: np.ndarray) -> np.ndarray:
    """平均を引いて長さ 1 にした 1 次元の float32（内積が正規化相互相関になる）。どの画素も同じ明るさなら 0 のまま（近さ 0）"""
    v = a.astype(np.float32).ravel()
    v = v - v.mean()
    n = float(np.sqrt(np.dot(v, v)))
    return v / n if n > 0 else v


# テンプレートの unit_vector を、テンプレートごとに 1 度だけ計算して覚えておく（id → (配列への弱参照, 結果)）。
# テンプレートは決まった配列なので、毎回の比較で平均・長さを計算し直さない。配列が消えたら、その分は忘れる
_unit_cache: dict[int, tuple[weakref.ref, np.ndarray]] = {}


def template_unit(sample: np.ndarray) -> np.ndarray:
    """テンプレート sample の unit_vector（覚えておいたもの）"""
    key = id(sample)
    hit = _unit_cache.get(key)
    if hit is not None and hit[0]() is sample:
        return hit[1]
    unit = unit_vector(sample)
    try:
        ref = weakref.ref(sample, lambda _r, key=key: _unit_cache.pop(key, None))
    except TypeError:
        return unit  # 弱参照を作れない配列は覚えない
    _unit_cache[key] = (ref, unit)
    return unit


def scores(target: np.ndarray, templates: dict[str, list[np.ndarray]]) -> dict[str, float]:
    """言葉ごとの、いちばん近いテンプレートとの近さ（-1〜1）。縦横の比が近いテンプレートが無い言葉は入らない"""
    out: dict[str, float] = {}
    aspect = target.shape[1] / target.shape[0]
    resized_units: dict[tuple[int, int], np.ndarray] = {}  # テンプレートの大きさごとに、拡大・縮小した target の unit_vector（同じ大きさは 1 回だけ）
    for label, samples in templates.items():
        for sample in samples:
            sample_aspect = sample.shape[1] / sample.shape[0]
            if abs(aspect - sample_aspect) > sample_aspect * MAX_ASPECT_DIFF:
                continue
            size = (sample.shape[1], sample.shape[0])
            t = resized_units.get(size)
            if t is None:
                t = resized_units[size] = unit_vector(cv2.resize(target, size, interpolation=cv2.INTER_LINEAR))
            s = float(np.dot(t, template_unit(sample)))
            if s > out.get(label, -1.0):
                out[label] = s
    return out


def classify(target: Optional[np.ndarray], templates: dict[str, list[np.ndarray]],
             min_score: float = MIN_SCORE, margin: float = MARGIN) -> tuple[Optional[str], float]:
    """いちばん近い言葉と、その近さ。十分に近くない・2 番目と差が無いときは (None, 近さ)"""
    if target is None or not templates:
        return None, 0.0
    ranked = sorted(scores(target, templates).items(), key=lambda kv: kv[1], reverse=True)
    if not ranked:
        return None, 0.0
    label, best = ranked[0]
    second = ranked[1][1] if len(ranked) > 1 else -1.0
    if best < min_score or best - second < margin:
        return None, best
    return label, best
