# DeinterlacePlayer（v0.2.0）

録画TS（1080i H.264）を iPhone で、bwdif インターレース解除＋59.94fps化して再生する個人用試作アプリ。
設計背景は `../design.md` を参照。

## 構成

- SwiftUI 最小UI（iOS 17+）
- 再生エンジン: [MPVKit](https://github.com/mpvkit/MPVKit)（GPL版プロダクト `MPVKit-GPL`、libsmbclient入り）経由の libmpv
- SMBブラウズ: [AMSMB2](https://github.com/amosavian/AMSMB2)（v4.0.3ピン留め）で一覧取得、再生は mpv の `smb://`
- v0.2.0 追加: SMBブラウズ、終了ボタン、解除方式切替（bwdif/w3fdif/yadif/estdif/なし＋60/30fps。
  mcdeint/nnedi は MPVKit の FFmpeg ビルド未収録のため無効表示）、レジューム、倍速、
  ジェスチャー（スワイプシーク/音量、ダブルタップ±10秒）、画面ロック、アスペクト比切替、設定画面
  - MPVKit はバイナリ配布のみで Swift ラッパーは無い。`import Libmpv` で C API を直接使う
  - 描画は MPVKit Demo と同じ MoltenVK 経由 `vo=gpu-next`
  - `Player/MPVViewController.swift` と `Player/MetalLayer.swift` は MPVKit Demo（Demo-iOS）を元に改変
- mpv オプション:
  - `hwdec=no`（Apple チップの HW デコーダは MBAFF インターレース H.264 非対応のため固定）
  - `vf=bwdif=mode=send_field`（フィールドごとに1フレーム出力＝59.94fps化、parity は auto）
  - `cache=yes` / `cache-secs=10` / `demuxer-readahead-secs=10` /
    `demuxer-max-bytes=512MiB` / `demuxer-max-back-bytes=128MiB`（先読み数秒）
  - `sid=no`（字幕なし。ARIB字幕は将来課題）
  - `keep-open=yes`
- ファイル選択: ドキュメントピッカー（.ts / .m2ts / .mts）。セキュリティスコープ付きアクセスを再生中保持。
  前回ファイルのブックマーク保存あり（下記「未確定事項」参照）
- デバッグ表示: 左上に `estimated-vf-fps` / `frame-drop-count` / `decoder-frame-drop-count`

## セットアップ

### CI（GitHub Actions）

`.github/workflows/build.yml` が macos ランナーで以下を行う:

1. XcodeGen をインストールし `xcodegen generate` で `.xcodeproj` を生成
2. 未署名で Release ビルド（`generic/platform=iOS`）
3. `Payload/` に包んで `DeinterlacePlayer-unsigned.ipa` をアーティファクト化
4. タグ（`v*`）ビルド時は GitHub Release にも添付

IPA は LiveContainer / SideStore で導入する想定。

### ローカル（Mac がある場合）

```sh
brew install xcodegen
xcodegen generate
open DeinterlacePlayer.xcodeproj
```

Xcode でデバッグ実行する場合は、Metal API Validation を Off にすること
（Edit Scheme → Run → Diagnostics。MPVKit Demo のコメントより、HDR 再生等でクラッシュする場合がある）。

## 既知の未確定事項

1. **MPVKit のピン留め**: `project.yml` では revision `d9194243...`（2026-12-12 時点の main HEAD）に
   固定している。MPVKit は README で「学習用、頻繁にはメンテしない」と明記されているため、
   更新時は実機確認してから revision を上げること。
2. **ブックマーク復元時のファイルアクセス**: iOS では macOS 用の `.withSecurityScope` ブックマークが使えない。
   `minimalBookmark` で解決した URL に `startAccessingSecurityScopedResource` が効くかは実機未確認。
   効かない場合は「前回のファイル」ボタンが再生失敗するので、毎回ピッカーで選ぶ運用になる
   （コード内 TODO コメント参照）。
3. **ドキュメントピッカーの UTI**: .ts は `public.mpeg-2-transport-stream`（`UTType.mpeg2TransportStream`）。
   録画ファイルがこの UTI で判定されるかは実機未確認のため、拡張子由来の型と `.movie` も併記している。
   それでも選択できない場合は `allowedContentTypes` に `.data` を足すのが代替案。
4. **LiveContainer 内での動作**: MoltenVK 描画・ファイルアクセスが LiveContainer 環境で問題なく動くか未確認。
5. **発熱・バッテリー**: ソフトウェアデコード＋bwdif 常時処理。まず5分再生で品質と発熱の初期傾向を確認する計画
   （`../design.md` の検証ステップ参照）。
6. **代替エンジン候補**: MPVKit で問題が出た場合の代替として、README が本番用途向けに挙げる
   AetherEngine、または edde746/mpv-build（プリビルド XCFramework の SwiftPM 配布）がある。
   ただし API 互換ではないため、乗り換え時は `Player/` 配下の書き換えが必要。

## ライセンス

- MPVKit（GPL版プロダクト `MPVKit-GPL`）: GPL v3.0（SMB対応のため v0.2.0 で切替）
- AMSMB2: MIT（libsmb2 は LGPL v2.1、動的リンク）
- 本アプリのコード: 個人用試作
