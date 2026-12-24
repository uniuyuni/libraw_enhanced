# IMGP1858：ハイライトを下げる表示実験

2026-11-13。ユーザーから、カメラ内現像より上空が濃く移行範囲が狭く見えるとの指摘と、ハイライトを下げた画像の生成依頼を受けた。

[全画面・任意位置の拡大比較](/Users/uniuyuni/ResearchData/libraw_enhanced/highlight-recovery/codex-2026-11-13/raw/outputs/IMGP1858-highlight-display/index.html) · [一覧](/Users/uniuyuni/ResearchData/libraw_enhanced/highlight-recovery/codex-2026-11-13/raw/outputs/IMGP1858-highlight-display/comparison.jpg)

③のgreen-linear.npyを変更せず、表示だけを変更。変更なし、ハイライト弱、ハイライト強、全体露出-1 EVを原寸6020×4016 PNGで保存した。上側だけを空間的に補正するマスク等は入れていない。

ハイライトは基準露出を適用した線形sRGBのYに対し、Y≤0.18を維持し、上側に `Y'=0.18+(Y-0.18)/(1+a*(Y-0.18))` を適用。a=0.5/2が弱/強。RGBを共通係数でスケールし、その後は同じ既存診断表示へ通す。AdobeのHighlightsスライダーの再現ではない。

同じ撮影のIMGP1858.JPGをRAWの隣から発見。PENTAX K-70、2026-11-06 15:06:42、6000×4000、EXIF ColorSpace=sRGB。同一撮影の参照として追加したが、撮影時の真の色の正解ではない。SIFT/affine登録は2121 inliers、残差中央値約0.50px。Lightroomは先に作成済みの標準表示を参照し、ここでは輝度合わせを行わない。

目視では、カメラJPEGとLightroomは比較的近く、③の上空の方が濃い。弱/強のハイライト抑制は明るい空を暗くするが、カメラJPEGの淡い上空をそのまま再現する処理にはならなかった。Lightroomが誤っているとは判断しない。単純な明部圧縮だけでなく、復元、色変換、トーン表示のどこに差があるかは別途切り分けが必要。

元の全画面ビューアの「色だけ比較」はLightroomの画素ごとのYを③へ合わせるため、カメラJPEGとの明暗や幅の比較には使わない。通常の「書き出し表示」と区別する。この比較に使ったLightroom書き出しのメタデータはHighlights=-100、Exposure=0、Adobe Standard。

検証：変更なしのPNGは従来③と最大0階調差。元floatのSHA-256は生成前後で同一。2つのunittestが成功し、単調性、しきい値での一次微分の接続、暗部保持、圧縮時のRGB比保持を確認した。表示の色域処理による見える彩度の変化までは禁止していない。

コード：Terraによる `scripts/evaluate_sky_highlight_display.py`、親エージェントによる `scripts/build_sky_highlight_viewer.py`。復元アルゴリズムや既存11枚の画像は変更していない。
