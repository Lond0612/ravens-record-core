# ravens-record-core

[日本語](#日本語) | [English](#english)

---

## 日本語

**ARMORED CORE VI FIRES OF RUBICON** のランクマッチ（シングル・チーム戦）・カスタムマッチを、ゲームの画面から自動で判定して記録する Python ライブラリです（非公式）。
戦績記録アプリ [RAVEN'S RECORD](https://ravens-record.com) の判定部分を切り出したもので、RAVEN'S RECORD 自身もこのライブラリを使っています。

ゲームのメモリやファイルには触れません。ゲームのウィンドウを撮影し、画面に出ている文字や表示を読むだけです。

### できること

- **ランクマッチ（シングル）**
  - ロビーで「対戦を開始します」を見つけて、試合の記録を始める
  - ロード画面の終わりを確かめ、試合前の映像からマップを判定する
  - 試合中のスコアのマス・勝敗の帯・リザルト画面から、最終スコアと勝敗を決める
  - 対戦前・対戦後のレート（S ランクの順位）を読む
- **ランクマッチ（チーム戦、3 対 3）**
  - リザルト画面から、勝敗・両チームのポイント・自分の陣営とポイント・マップを読む（チームの中の順位は記録しない）
  - 試合中の表示から、試合の流れ（ポイントの推移・撃破・被撃破・プライオリティ・ターゲット）と集計（チームの撃破・被撃破、自分が撃破された数、自分の番号）をまとめる
  - S ランクなら、対戦前・対戦後のレートを読む
  - プレイヤー名・試合の ID は読みません
- **画面の種類**: いまシングル / チーム戦のどちらの画面にいるかを、フック `on_screen_mode` で知らせる
- **試合の流れ（シングル）**: ラウンドごとに、両者の AP・衝撃値と自分の EN の推移、スタッガー・パルスアーマー・ターミナルアーマーの時刻をまとめる
- **カスタムマッチ（シングル）**
  - ルーム画面の設定（対戦形式・制限時間・メンバー交代方式・マップ）を読む
  - 自分が出た対戦はスコアを、観戦した対戦は ALPHA / BETA のラウンド数を記録する
  - プレイヤー名などの個人の情報は読みません
- **カスタムマッチ（チーム）**
  - 自分が出た対戦も観戦した対戦も、両チームのポイント・マップ・試合の流れを記録する（観戦は ALPHA / BETA で記録）
- **ログ**
  - 判定の経過を JSON Lines（1 行 1 件の JSON）で出す
  - 試合が終わるたびに、結果を 1 つの JSON ファイルに保存する
- **映像の取り方（Beta）**: ゲームのウィンドウのほかに、OBS のソース（OBS WebSocket v5）と映像デバイス（キャプチャーボード）からも読める（`Config` で指定。下の「使い方（Python）」）

### 必要なもの

- Windows 10 / 11（Windows 以外では、OBS のソースからの読み取りだけを想定しています。試験中）
- Python 3.15 以上（[uv](https://docs.astral.sh/uv/) を推奨）
- [Tesseract OCR](https://github.com/UB-Mannheim/tesseract/wiki)（言語データ `eng`・`jpn`・`kor` を入れる）
- ゲームの画面モードは **ボーダーレス** がおすすめです。フルスクリーンでも記録できますが、試合中に別の画面に切り替えるとゲームが最小化され、その間は画面を読めません

### 使い方（コマンド）

```bash
git clone https://github.com/Lond0612/ravens-record-core.git
cd ravens-record-core
uv sync
uv run python -m ravens_record_core --log-file events.jsonl
```

ゲームの起動を待ち、試合を見つけるたびに記録します。止めるときは Ctrl+C です。

| オプション | 内容 |
|---|---|
| `--data-dir DIR` | 保存先（既定は `%LOCALAPPDATA%\RavensRecordCore`） |
| `--log-file FILE` | イベントを JSON Lines でファイルに追記する |
| `--events-only` | `--log-file` に、ふつうのログ行を書かない |
| `--json` | 標準出力のログを JSON Lines にする |
| `--tesseract-dir DIR` | `tesseract.exe` のあるフォルダ（指定しなければ PATH などから探す） |
| `--no-custom` | カスタムマッチを記録しない |
| `--no-team` | ランクマッチのチーム戦を記録しない |
| `--trigger-exe NAME` | 監視するゲームの実行ファイル名（テスト用） |

### 使い方（Python）

```python
from pathlib import Path
from ravens_record_core import Config, Hooks, Recorder


class MyHooks(Hooks):
    def on_match_saved(self, session, path):
        print("記録しました:", session.result, session.score_my, session.score_enemy, path)

    def on_custom_match(self, kind, payload, path):
        print("カスタムマッチ:", kind, payload)
        return True


Recorder(Config(data_dir=Path("my-logs")), MyHooks()).run()
```

- `Config` … 監視対象・保存先・Tesseract の場所など（`config.py`）
- 別の映像から読むとき（Beta）は、`Config` にどちらかを指定します。映像には、ゲームの画面が 16:9 で全体に映っている必要があります
  - OBS のソース: `obs_source_name`（ほかに `obs_host`・`obs_port`・`obs_password`。既定は `127.0.0.1:4455`。OBS の WebSocket サーバーをオンにしておく）
  - 映像デバイス: `video_device_name` または `video_device_index`
- `Hooks` … 記録の途中に処理を差し込むところ。必要なメソッドだけ上書きします（`hooks.py`）。
  差し込んだ処理が例外を投げても、記録は止まりません
- 状態の変化やイベントは、`ravens_record_core.logger.add_sink(関数)` で受け取れます

`import ravens_record_core` しただけでは、画面・ファイル・環境変数には何もしません。

### ログの形

**イベント（JSON Lines）**

```json
{"ts":"2026-11-15T21:00:00+09:00","level":"info","event":"status","message":"対戦中です（スコアを監視しています）","state":"in_match","msg_key":"status.inMatch"}
```

主なイベントは `status`・`match_detected`・`map_detected`・`score_confirmed`・`score_missing`・`match_saved`・`custom_match_saved` です。一覧は [`events.py`](src/ravens_record_core/events.py) を見てください。

**試合ごとの JSON**（`<保存先>/logs/`）

| ファイル | 中身 |
|---|---|
| `YYYY-MM-DD_HH-MM-SS_自分-相手_session.json` | ランクマッチ。マップ・スコア・勝敗・対戦前後のレートと順位・終わった日時・スコアの根拠など |
| `YYYY-MM-DD_HH-MM-SS_custom_自分-相手.json` | 自分が出たカスタムマッチ。読んだ設定・マップの照合結果・ラウンド数 |
| `YYYY-MM-DD_HH-MM-SS_custom_spectated_A-B.json` | 観戦したカスタムマッチ。ALPHA / BETA のラウンド数 |
| `YYYY-MM-DD_HH-MM-SS_team_自分-相手.json` | チーム戦。勝敗・両チームのポイント・自分の陣営とポイント・マップ・試合の流れ（`timeline`）と集計（`summary`） |

読めなかったスコアは `X` です。項目の説明は [`match_session.py`](src/ravens_record_core/match_session.py) と [`matchlog.py`](src/ravens_record_core/matchlog.py) にあります。

### 仕組み（ざっくり）

| 段階 | 主なファイル |
|---|---|
| 画面の撮影（DXGI / PrintWindow / mss） | `system/screencap.py` |
| OBS のソース・映像デバイスからの読み取り | `system/videodevice.py`・`system/obsws.py` |
| 見出し（SINGLE / TEAM / CUSTOM MATCH）・「マッチングしています」の読み取り | `detectors/mode_detector.py`・`detectors/match_status_detector.py`・`ocr/` |
| ロード画面の終わり（別プロセス） | `detectors/loading_sequence_detector.py`・`detectors/loading_screen_watcher.py` |
| マップの判定（色のヒストグラムの照合） | `detectors/map_detector.py`・`data/labels_pool.json` |
| スコア・勝敗（別プロセス） | `detectors/score_detector.py`・`detectors/match_end.py` |
| チーム戦（リザルト・試合中の表示・試合の流れ） | `monitor/team.py`・`detectors/team_match.py`・`detectors/team_hud.py`・`detectors/team_timeline.py` |
| シングルの試合の流れ | `detectors/single_flow.py`・`detectors/single_hud.py`・`detectors/en_gauge.py` |
| カスタムマッチ（シングル・チーム） | `monitor/custom.py`・`monitor/custom_team.py`・`detectors/custom_match.py` |
| レート | `detectors/rate_detector.py`・`ocr/rate_digits.py` |
| 全体の流れ | `monitor/loop.py` |

マップの特徴量（`data/labels_pool.json`）は、ゲームの画面から作った色の分布の数値です。画面の画像そのものは含めていません。

#### 文字のテンプレートは同梱していません（注意）

文字の形のテンプレート（`ocr/shape_templates.py`・`ocr/rate_digit_templates.py`）は、ゲームの画面に描かれた文字から作るため、このリポジトリには含めていません。無いときは、見出し・状態・リザルト・レートなどを Tesseract だけで読みます（テンプレートがあるときより、読み違い・読めないことが増えます）。

自分の環境で作る場合は、自分で撮った画面・録画から見本を切り出し（`scripts/harvest_ocr_samples.py`）、`scripts/make_shape_templates.py`・`scripts/make_rate_digit_templates.py` を実行してください。作ったテンプレートは `.gitignore` 済みで、コミットされません。ゲームの画面から作ったものなので、配布・公開はしないでください。

同梱のマップの見本は 5 マップで計 32 件と少なめで、画面の設定や解像度によっては判定が外れやすくなります。外れる環境では、`<保存先>/map_templates_cache.json` に見本を足せます（形は `{"feature_version": ..., "shared": {マップ名: [特徴量, ...]}, "own": {...}}`。`shared` があれば同梱の見本の代わりに使い、`own` は足します。詳しくは `detectors/map_detector.py` の `template_cache_path()`）。

チーム戦の試合中の表示のテンプレート（`ocr/team_hud_templates.py`）も同梱していません。無いときは、チーム戦はリザルト画面だけから記録します（試合の流れは記録しません）。自分のチーム戦の録画から `scripts/make_team_hud_templates.py` で作れます。

### テスト

```bash
uv run python -m unittest discover -s tests
```

テストはゲームを使いません（監視対象を存在しない名前に差し替えます）。

### ライセンス・注意

- ライブラリのコードは [MIT License](LICENSE) です。
- これは非公式のツールで、株式会社フロム・ソフトウェア、株式会社バンダイナムコエンターテインメントとは関係ありません。
  ARMORED CORE は、それぞれの権利者の商標または登録商標です。
- Tesseract OCR は別のソフトウェアです（Apache License 2.0）。

---

## English

An unofficial Python library that automatically detects and records **ARMORED CORE VI FIRES OF RUBICON** ranked and custom matches from the game screen.
It is the detection core of the match-tracking app [RAVEN'S RECORD](https://ravens-record.com), which uses this library itself.

It never touches the game's memory or files. It only captures the game window and reads what is shown on screen.

### Features

- **Ranked matches (team, 3v3)**: reads the result, both teams' points, your side and points, and the map from the result screen (your place in the team is not recorded). From the in-match HUD it builds the match flow (points over time, kills, deaths, priority target) and a summary (team kills and deaths, your deaths, your slot). Reads the rating in S rank. It never reads player names or the match ID.
- **Screen mode**: tells you whether you are on the single or team screens through the `on_screen_mode` hook.
- **Ranked matches (single)**: detects the match start in the lobby. It then confirms the end of the loading screen, identifies the map from the pre-match intro, and decides the final score and result. It also reads the rating (and S-rank place) before and after the match.
- **Match flow (single)**: per round, the AP and impact gauges of both sides, your EN, and the times of staggers, Pulse Armor and Terminal Armor.
- **Custom matches (team)**: records both teams' points, the map and the match flow, for matches you play and matches you spectate (as ALPHA / BETA).
- **Custom matches (single)**: reads the room settings (format, time limit, swap mode, map). It records your own matches (score) and spectated matches (ALPHA / BETA rounds). It never reads player names.
- **Logs**: writes progress events as JSON Lines, and saves one JSON file per finished match.
- **Video sources (beta)**: besides the game window, it can read from an OBS source (OBS WebSocket v5) or a video device (capture card). Set them in `Config`: `obs_source_name` (with `obs_host`, `obs_port`, `obs_password`) or `video_device_name` / `video_device_index`. The video must show the whole game screen in 16:9.

### Requirements

- Windows 10 / 11 (on other systems only reading from an OBS source is intended; experimental)
- Python 3.15+ ([uv](https://docs.astral.sh/uv/) recommended)
- [Tesseract OCR](https://github.com/UB-Mannheim/tesseract/wiki) with the `eng`, `jpn` and `kor` language data
- **Borderless** mode is recommended. Fullscreen also works, but if you switch to another window during a match the game is minimized and cannot be read while minimized.

### Command line

```bash
git clone https://github.com/Lond0612/ravens-record-core.git
cd ravens-record-core
uv sync
uv run python -m ravens_record_core --log-file events.jsonl
```

It waits for the game to start, then records every match it finds. Press Ctrl+C to stop. Run with `--help` for all options: data directory, Tesseract folder, JSON output, and disabling custom or team matches (`--no-custom`, `--no-team`).

### Python API

```python
from pathlib import Path
from ravens_record_core import Config, Hooks, Recorder


class MyHooks(Hooks):
    def on_match_saved(self, session, path):
        print("saved:", session.result, session.score_my, session.score_enemy, path)


Recorder(Config(data_dir=Path("my-logs")), MyHooks()).run()
```

- Subclass `Hooks` and override only what you need (see `hooks.py`). Exceptions raised in your hooks never stop recording.
- You can receive status changes and other events with `ravens_record_core.logger.add_sink(callable)`.
- Importing the package has no side effects: it does not touch the screen, files or environment variables.

### Output

- **Events (JSON Lines)** carry `ts`, `level`, `event` and `message`, plus extra fields per event. See [`events.py`](src/ravens_record_core/events.py) for the list.
- **One JSON file per match** is written to `<data dir>/logs/`:
  - `*_session.json`: a ranked match
  - `*_custom_*.json`: a custom match you played
  - `*_custom_spectated_*.json`: a spectated custom match
  - `*_team_*.json`: a team match (with the match flow `timeline` and `summary`)

  Field descriptions are in [`match_session.py`](src/ravens_record_core/match_session.py) and [`matchlog.py`](src/ravens_record_core/matchlog.py).

Code comments are written in Japanese.

### Map detection accuracy

The bundled map samples are few (32 across the 5 maps), so detection may miss more often with some display settings or resolutions. You can add your own samples in `<data dir>/map_templates_cache.json` (`{"feature_version": ..., "shared": {map name: [features, ...]}, "own": {...}}`; `shared` replaces the bundled samples and `own` is added to them). See `template_cache_path()` in `detectors/map_detector.py`.

### License and notice

- The code is released under the [MIT License](LICENSE).
- This is an unofficial tool. It is not affiliated with FromSoftware, Inc. or Bandai Namco Entertainment Inc. ARMORED CORE is a trademark or registered trademark of its respective owners.
- The bundled map features are numeric colour-distribution data derived from the game screen; no screenshots are included.
- **Glyph templates are not included.** The glyph templates (`ocr/shape_templates.py`, `ocr/rate_digit_templates.py`, `ocr/team_hud_templates.py`) are made from text rendered on the game screen, so they are not part of this repository. Without the team HUD templates, team matches are recorded from the result screen only (no match flow); make them from your own team-match recordings with `scripts/make_team_hud_templates.py`. Without them, headings, status, results and rates are read with Tesseract only (more misreads and misses than with templates). To make your own, cut samples from your own screenshots or recordings (`scripts/harvest_ocr_samples.py`) and run `scripts/make_shape_templates.py` and `scripts/make_rate_digit_templates.py`. The generated files are git-ignored; since they are derived from the game screen, please do not distribute them.
- Tesseract OCR is separate software (Apache License 2.0).
