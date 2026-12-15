"""
設定（Config）

監視対象のゲーム・保存先・Tesseract の場所など、実行のしかたを 1 か所にまとめる。
ライブラリの中では環境変数を直接読まない（読むのは Config.from_env だけ）。

子プロセス（スコアの監視・ロード画面の監視）には、to_env() の環境変数で同じ設定を渡す。
子プロセスは Config.from_env() で受け取るので、親と子で監視対象や保存先がずれない。

  RRC_TRIGGER_EXE    監視するゲームの実行ファイル名（テストで、実際に動いているゲームに触れないよう差し替える）
  RRC_DATA_DIR       保存先（ログ・試合ごとの JSON・判定の控え）
  RRC_TESSERACT_DIR  tesseract.exe のあるフォルダ
  RRC_JSON_LOGS      1 なら、標準出力のログを JSON Lines にする
"""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass, field, replace
from pathlib import Path

DEFAULT_TRIGGER_EXE = "armoredcore6.exe"
DEFAULT_DATA_DIR_NAME = "RavensRecordCore"


def default_data_dir() -> Path:
    """既定の保存先（%LOCALAPPDATA%\\RavensRecordCore）"""
    base = os.environ.get("LOCALAPPDATA") or str(Path.home())
    return Path(base) / DEFAULT_DATA_DIR_NAME


@dataclass(frozen=True)
class Config:
    trigger_exe: str = DEFAULT_TRIGGER_EXE
    target_window_title: str | None = None  # 指定ウィンドウ監視（ベータ）: 実行ファイル名とタイトル部分一致で対象ウィンドウを絞る
    video_device_name: str | None = None    # 映像デバイス監視（ベータ）: OBS 仮想カメラ / キャプチャボードのデバイス名
    video_device_index: int | None = None   # 映像デバイス監視（ベータ）: フォールバック用の DirectShow インデックス
    video_frame_shm: str | None = None      # 映像デバイス / OBS ソース監視: 親→子プロセスへ最新フレームを渡す共有メモリ名
    obs_host: str | None = None             # OBS ソース監視（ベータ）: OBS WebSocket ホスト（既定 127.0.0.1）
    obs_port: int | None = None             # OBS ソース監視（ベータ）: OBS WebSocket ポート（既定 4455）
    obs_password: str | None = None         # OBS ソース監視（ベータ）: OBS WebSocket パスワード
    obs_source_name: str | None = None      # OBS ソース監視（ベータ）: GetSourceScreenshot 対象のソース名
    data_dir: Path = field(default_factory=default_data_dir)
    tesseract_dir: Path | None = None   # None なら、同梱 → PATH → よくあるインストール先の順に探す
    json_logs: bool = False             # 標準出力のログを JSON Lines にする
    record_custom: bool = True          # カスタムマッチも記録する
    record_team: bool = True            # チーム戦（RANK MATCH: TEAM）も記録する（v1.8〜）
    app_version: str | None = None      # 試合ごとの JSON に書く、使う側のアプリのバージョン（無ければライブラリのバージョン）

    @property
    def logs_dir(self) -> Path:
        """ログ・試合ごとの JSON の保存先"""
        return self.data_dir / "logs"

    @property
    def target_name(self) -> str:
        """監視するゲームの実行ファイル名（フルパスを渡されたときも、名前だけ）"""
        return os.path.basename(self.trigger_exe)

    @classmethod
    def from_env(cls, environ: dict | None = None, **overrides) -> "Config":
        env = os.environ if environ is None else environ
        values: dict = {}
        if env.get("RRC_TRIGGER_EXE"):
            values["trigger_exe"] = env["RRC_TRIGGER_EXE"]
        if env.get("RRC_TARGET_WINDOW_TITLE"):
            values["target_window_title"] = env["RRC_TARGET_WINDOW_TITLE"]
        if env.get("RRC_VIDEO_DEVICE_NAME"):
            values["video_device_name"] = env["RRC_VIDEO_DEVICE_NAME"]
        if env.get("RRC_VIDEO_DEVICE_INDEX"):
            try:
                values["video_device_index"] = int(env["RRC_VIDEO_DEVICE_INDEX"])
            except ValueError:
                pass
        if env.get("RRC_VIDEO_FRAME_SHM"):
            values["video_frame_shm"] = env["RRC_VIDEO_FRAME_SHM"]
        if env.get("RRC_OBS_HOST"):
            values["obs_host"] = env["RRC_OBS_HOST"]
        if env.get("RRC_OBS_PORT"):
            try:
                values["obs_port"] = int(env["RRC_OBS_PORT"])
            except ValueError:
                pass
        if env.get("RRC_OBS_PASSWORD"):
            values["obs_password"] = env["RRC_OBS_PASSWORD"]
        if env.get("RRC_OBS_SOURCE_NAME"):
            values["obs_source_name"] = env["RRC_OBS_SOURCE_NAME"]
        if env.get("RRC_DATA_DIR"):
            values["data_dir"] = Path(env["RRC_DATA_DIR"])
        if env.get("RRC_TESSERACT_DIR"):
            values["tesseract_dir"] = Path(env["RRC_TESSERACT_DIR"])
        if env.get("RRC_JSON_LOGS") == "1":
            values["json_logs"] = True
        values.update({k: v for k, v in overrides.items() if v is not None})
        return cls(**values)

    def to_env(self) -> dict[str, str]:
        """子プロセスへ渡す環境変数（from_env で同じ設定に戻る）"""
        env = {"RRC_TRIGGER_EXE": self.trigger_exe, "RRC_DATA_DIR": str(self.data_dir)}
        if self.target_window_title:
            env["RRC_TARGET_WINDOW_TITLE"] = self.target_window_title
        if self.video_device_name:
            env["RRC_VIDEO_DEVICE_NAME"] = self.video_device_name
        if self.video_device_index is not None:
            env["RRC_VIDEO_DEVICE_INDEX"] = str(self.video_device_index)
        if self.video_frame_shm:
            env["RRC_VIDEO_FRAME_SHM"] = self.video_frame_shm
        if self.tesseract_dir is not None:
            env["RRC_TESSERACT_DIR"] = str(self.tesseract_dir)
        if self.json_logs:
            env["RRC_JSON_LOGS"] = "1"
        return env

    def with_changes(self, **changes) -> "Config":
        return replace(self, **changes)


def is_frozen() -> bool:
    """PyInstaller などで 1 つの実行ファイルにまとめられているか"""
    return bool(getattr(sys, "frozen", False))
