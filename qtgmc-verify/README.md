# QTGMC検証 (QTGMCVerify)

nnedi3 Metal 実装の検証用アプリ v0.2.0。本体プレイヤーとは別アプリ。

目的:
- GoldenVectors 照合による Metal 実装の正しさ確認
- 合成チャートでの RMSE / prescreener 通過率
- 1920x540 フィールド → 1920x1080 の GPU dispatch 時間実測
  （素朴な1カーネル版と2パスcompaction版の比較、高周波チャートと
  平坦多めチャートの2負荷。輝度のみ）

設定: n32 / s32x4 / qual1 / pscrn2（デフォルト）。

## 重みファイルについて

`nnedi3_weights.bin` はライセンスが不明なため、リポジトリにも IPA にも
同梱しない。アプリ起動後に「重みをダウンロード」で公式入手先
（vapoursynth-nnedi3）から取得するか、「ファイルから選ぶ」でローカル
ファイルを指定する。どちらもサイズ 13,574,928 バイトと SHA-256 を
検証してからアプリのサンドボックスに保存し、次回起動時に再利用する。

## ビルド

GitHub Actions ワークフロー `.github/workflows/build-qtgmc-verify.yml`
（タグ `qtgmc-v*` または手動実行）で unsigned IPA をビルドする。
XcodeGen で `project.yml` からプロジェクトを生成する。
