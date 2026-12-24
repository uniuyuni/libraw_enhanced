# Astra提案の試作：中心保持を変えない二つの対照

試作0.1.2。アプリ未導入。ユーザーの指示で、[Astraレビュー](highlight-recovery-astra-review-2026-11-12.md)の最小比較を実施した。

[4枚9地点の比較](/Users/uniuyuni/ResearchData/libraw_enhanced/highlight-recovery/codex-2026-11-12/raw/outputs/highlight-core-astra-prototypes/index.html)

## 変更を分けた3案

| 案 | 空間尺度 | confidenceによる元の補正への拘束の弱化 |
|---|---:|---:|
| 採用基準：前回の右端 | 24px | 0.85 |
| A：拘束を弱めない | 24px | 0 |
| B：尺度だけを変更 | 12px | 0.85 |

全案で同じ80% headroom入力を使う。weight=1の既存補正を固定、weight=0も固定、0<weight<1のみ色の連続場を解く。追加G/B比制約は0。中心の白寄りの補正を変える案ではない。AとBは組み合わせず、それぞれ基準から一つだけ条件を変えた。

Aの事前拘束は `1/weight²`。追加比制約も使わないため、色場の計算へ7×7の残存色補間とconfidenceを渡す必要がなくなった。比較用スクリプトは基準とBのためにこれらを準備するが、Aの計算自体はNoneを受け取り、依存しない。速度改善の量は測っていない。

## 結果と現在の判断

**画質で明確に勝る案とは判断せず、ユーザー評価済みの中心保持24pxを維持する。**

Aは基準に非常に近かった。共通露出の8bit表示で、紫陽花の最大差は1階調、他の確認地点でも最大2階調。全9地点でRGB成分差の99パーセンタイルは0だった。接続帯での色差の95パーセンタイルも、紫陽花では約0.000064〜0.000094 EVと小さい。画質改善を主張する結果ではなく、依存を減らす簡略化候補として扱う。

Bは接続帯の色をAより明確に変えた。紫陽花の接続帯の色差の95パーセンタイルは約0.030〜0.124 EV。花びら・葉・枝・細線の局所的な色のつながりが変わる。花火の一部で緑の点状の色づきが弱まる例も見えたが、実際の発光色の正解はなく、改善とは断定しない。既存の色を保つことと、滑らかにつなぐことの優劣はユーザーの画像評価も必要。

この色差は、カメラRGBのlog色度2自由度の差をEVへ換算した長さであり、真の色からの誤差や知覚均等な色差ではない。

## 実写・数値検証

- X-T5紫陽花3地点、花火2地点、Bayer IMGP1858の枝と空2地点、X-T5 Room 2地点。全4枚9地点×3案=27解が収束。
- 基準の9切り抜きは、ユーザーが選んだ前回右端の保存floatと完全一致。
- 中心の固定部分とweight=0は、全案でRGB値が完全一致。
- 保存ROIの入力に対する最大線形sRGB Y差は約9.29×10⁻⁸。HDR floatを保持し、表示用クリップを復元結果へ戻さない。
- Roomの輝度高周波成分の標準偏差比はA/Bとも1.0（数値誤差範囲）。400%の最近傍表示と暗い表示も作成・確認した。
- 単体9テスト成功。既存7項目に加え、既知のピンク面への色の混入を減らすことと、Bayer全4位相・X-Trans全36位相の斜めハイライトで一定色相を壊さないことを検証した。位相テストは合成画像であり、実写の全条件を保証しない。
- 0EVの共通トーン表示、−2/−4 EVのトーン圧縮なし、クリップしない共通露出を準備。紫陽花は同じ明るさと表示条件のLightroomも参照可能。

[計測値](/Users/uniuyuni/ResearchData/libraw_enhanced/highlight-recovery/codex-2026-11-12/raw/outputs/highlight-core-astra-prototypes/validation.json) · [Room400%](/Users/uniuyuni/ResearchData/libraw_enhanced/highlight-recovery/codex-2026-11-12/raw/outputs/highlight-core-astra-prototypes/room-400-common.png)

## 範囲と再生成

今回の2案は初期比較の段階。全11枚21地点および新案の全画面処理にはまだ拡張していない。明確な改善を確認した案だけ拡張するというレビュー方針に沿う。全体画像は従来24pxの位置確認用で、新案の全画面出力ではない。空の長いグラデーションを別の処理で修正する実験は行っていない。

```
OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 pixi run python scripts/evaluate_highlight_core_variants.py --output /Users/uniuyuni/ResearchData/libraw_enhanced/highlight-recovery/codex-2026-11-12/raw/outputs/highlight-core-astra-prototypes
```

haloを含む入力キャッシュを保存した。次の係数比較ではRAWを再デコードせず同じ入力を使える。
