# STATUS

## 概要
LibRaw Enhanced：LibRaw の Python ラッパー（rawpy 互換 API）。Apple Silicon の Metal アクセラレーションを持つ。C++ 拡張は `core/`（pybind11）、Python 層は `libraw_enhanced/`。ShadeWave の `external/` 配下で開発している。

## 環境・コマンド
- パッケージ管理と実行は pixi（`pixi.toml`、osx-arm64、Python 3.11）。
- LibRaw のビルドは `pixi run build-libraw`（`external/LibRaw-master` から `.pixi/libraw-install` へ）。
- 拡張のインストールは `pixi run install-libraw-enhanced`、テストは `pixi run test`。
- ハイライト復元の試作は、環境 `-e highlight` を使い、repo の外の試作フォルダで行う。

## バージョン
- 正本は `libraw_enhanced/_version.py`。現在 0.20.0（太陽を明るくする処理 `postprocess(sun_glow=True)` を既定でオン）。0.19.0（ブランチ hotpixel: `postprocess(hot_pixels=)` を追加。渡さなければ出力は 0.18.1 とビット一致）。0.18.1（0.18.1 はレビュー指摘の修正、出力は 0.18.0 と同じ。0.18.0: 現像中の最大メモリ削減: V10L の作業面の早期解放と共有の面を飽和の周りだけに、デフリンジの GPU 作業領域削減、`defringe(color_matrix=)` で出力の色行列を同じ呼び出しで掛ける。出力は 0.17.0 とビット一致）。0.17.0 は mode 3 の 8・16bit 出力に出力の肩 B（`output_tonemap=False` で切る）。

## 全体の決定事項
- V10L の post の psync は既定で 1/4 の格子で解く（`LIBRAW_ENHANCED_V10L_PSYNC_FAST=0` で厳密。12/25 ユーザー承認）。
- X-Trans の V10L の 2 回目のデモザイクは既定で緩み低減版の近似（`LIBRAW_ENHANCED_V10L_DEMOSAIC2_FAST=0` で厳密、`=1` で近似 1、`=2`・その他の値・未設定は緩み低減版。値は前後の空白を除いた完全一致で判定。Bayer は変えない。12/25 ユーザー承認、0.15.0）。
- V10L の post の点の計算は GPU 設定の時に Metal（double の所は float-float）で行う（`LIBRAW_ENHANCED_V10L_POST_F32=0` で CPU。CPU との差は丸め程度。12/25 採用、0.15.1）。
- `highlight_mode` 3 の復元は V10L が既定（`LIBRAW_ENHANCED_V10L=0` で旧 `recover_highlights`。対象外の写真と失敗時は自動で旧復元）。12/26 に 4〜6 の後段は削除し、4 以上は 3 と同じ（Python は 1 回だけ警告）。GPU 版詳細保持トーンマップ（`lre.detail_preserving_tonemap`）は CPU と同じく縁を補正する（12/26 承認、0.16.0 で main に取り込み済み）。
- `highlight_mode` 3 の 8/16bit 出力は、ガンマの前に局所ハイライト肩を掛ける（`output_tonemap=True` が既定。k=0.6・α=0.7・上限 0.95・W=+2EV、参照実装 `tools/highlight_recovery/prototypes/v116_output_tonemap/otm.py`）。float32 出力は変えない（12/26、比較ページの B をユーザーが選択。ブランチ `output-tonemap`、main へは未マージ）。
- ライセンスは GPL-3.0-or-later（RawTherapee 由来のコードを含む）。
- push はユーザーの指示があるまで行わない。作業ブランチは `claude/project-thread-88mmiy`。
- 写真の原本フォルダの中は変更しない。使うファイルはコピーして使う。
- Metal の負荷をかける作業は、事前に確認する。

## 個別の作業
- RAW ハイライト復元：`status/RAWハイライト復元.md`（進行中。V10L は 0.16.0 で既定、ShadeWave は 12/26 に PV3 へ切り替え済み）。
