"""
シングル戦の録画（mp4 など）から試合の流れ JSON を作る道具

    python -m ravens_record_core.tools.single_flow_video <mp4> [--step 0.25] [--out flow.json]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Optional

import cv2

from ravens_record_core.detectors.single_flow import SingleFlow
from ravens_record_core.system import screencap


def extract_flow(video_path: Path | str, step: float = 0.25) -> dict:
    """録画ファイルを step 秒おきに読み、SingleFlow.finish() の結果を返す。
    各ラウンドには動画上の開始秒 video_start_sec（= start_t）も入れる"""
    if step <= 0:
        raise ValueError("step は 0 より大きい秒数を指定してください")
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise FileNotFoundError(f"動画を開けませんでした: {video_path}")
    flow = SingleFlow()
    # 黒い帯の位置（screencap の ContentLocator）は、実際の時刻で確定・間引きをするため、録画を速く読むと確定する前の間引きで
    # 帯の内側が返らず、21:9 の録画でずれた範囲を読んでしまう。読むあいだは、動画の時刻で数える ContentLocator に入れかえる
    video_now = [0.0]
    saved_locator = screencap._locator
    screencap._locator = screencap.ContentLocator(clock=lambda: video_now[0])
    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        frame_idx = 0
        next_t = 0.0
        while True:
            if not cap.grab():
                break
            t = frame_idx / fps if fps > 0 else float(cap.get(cv2.CAP_PROP_POS_MSEC)) / 1000.0
            frame_idx += 1
            if t + 1e-9 < next_t:
                continue
            video_now[0] = t
            ok, frame = cap.retrieve()
            if not ok or frame is None:
                continue
            flow.observe(t, frame)
            while next_t <= t + 1e-9:
                next_t += step
    finally:
        cap.release()
        screencap._locator = saved_locator

    result = flow.finish()
    for r in result["rounds"]:
        r["video_start_sec"] = r["start_t"]
    return result


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m ravens_record_core.tools.single_flow_video",
        description="シングル戦の録画ファイルから、ラウンドごとの試合の流れ（JSON）を作ります。",
    )
    parser.add_argument("video", type=Path, help="録画ファイル（mp4 など）")
    parser.add_argument("--step", type=float, default=0.25, help="画面を読む間隔（秒。既定は 0.25）")
    parser.add_argument("--out", type=Path, default=None, help="JSON の出力先（省略時は標準出力）")
    return parser


def main(argv: Optional[list[str]] = None) -> None:
    args = build_parser().parse_args(sys.argv[1:] if argv is None else argv)
    if args.step <= 0:
        raise SystemExit("--step は 0 より大きい秒数を指定してください")
    result = extract_flow(args.video, step=args.step)
    text = json.dumps(result, ensure_ascii=False, indent=2)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text + "\n", encoding="utf-8")
    else:
        print(text)


if __name__ == "__main__":
    main()
