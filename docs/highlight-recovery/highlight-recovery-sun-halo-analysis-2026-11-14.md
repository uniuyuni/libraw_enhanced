# _DSF3426 太陽のハロー：線形値とマスク

ユーザーが指摘した太陽まわりの輪について、復元なし基準、ratio／affineの直接置換、同じ適用領域内で補正量をσ=3で平滑化した結果を同じ線形Yで比較した。解析範囲は native crop `(y=2590,x=1200,h=192,w=3600)`、flip 5。この追加サンプルには③を生成していない。既存出力は変更していない。

## 確認できたこと

ratioの「適用しない」最大連結領域は9,225画素で、crop座標 y47〜159、x839〜943。復元なし基準のY中央値は1.0104で、直接置換・平滑化後とも芯の値は完全に保持される。芯の96.8%では、その画素周囲6×6の範囲に検出上の有効CFA写真サイトがない。これは検出上の局所的な観測不足を示すもので、飽和領域内部の真の輝度を知ったことにはならない。

芯の外側1画素幅の中央値は次の通り。いずれも同じ321画素、線形Yである。

| 工程 | 復元なし基準 | ratio | affine |
|---|---:|---:|---:|
| 直接置換 | 1.0104 | 8.2871 | 9.3816 |
| σ=3 後 | 1.0104 | 3.0794 | 3.2963 |

したがって、**周縁が明るく、未適用の中心が相対的に暗い段差は、平滑化より前の直接置換ですでに生じている**。sigma=3は中心直近の極端なピークを下げる一方、外側3〜9pxの中央値はratioで1.1193→1.3728（復元なし基準は1.0799）に広がる。この実装は有効な適用領域内のlogゲインを正規化ガウス平均し、マスク外を復元なし基準のまま残すため、境界を跨いで芯を埋める処理ではない。

直接置換の最大ゲインはcrop `(y=104,x=943)`、復元なし基準 Y=1.01044 に対し ratio Y=17.8962（17.71倍）、affine Y=20.6112（20.40倍）。σ=3 後の最大はratio 5.02倍、affine 5.49倍。これらは候補アルゴリズムの推定値であり、太陽の真の輝度ではない。両方式ともsupportと適用マスクはこの画像では一致し、σ=3前後でも同じマスクだった。

候補モデルのq／A／B推定が有効サンプルの乏しい場所で過大になっている問題と、適用マスクの内外で値が切り替わる問題は区別する必要がある。この実測だけでは過大値のどの項が主因か、適切な太陽中心輝度がいくつか、改善案が他の画像でも安全かは決められない。

## 成果物

- [9行中央値の断面](/Users/uniuyuni/Documents/Codex/2026-11-14/raw/outputs/sun-halo-trials/analysis/sun-profile.png)、[数値CSV](/Users/uniuyuni/Documents/Codex/2026-11-14/raw/outputs/sun-halo-trials/analysis/sun-horizontal-profile.csv)
- [マスク重ね図](/Users/uniuyuni/Documents/Codex/2026-11-14/raw/outputs/sun-halo-trials/analysis/sun-mask-overlay.png)、[全統計JSON](/Users/uniuyuni/Documents/Codex/2026-11-14/raw/outputs/sun-halo-trials/analysis/metrics.json)
- [再現用スクリプト](../../tools/highlight_recovery/analyze_sun_recovery_halo.py)。pixiで実行し、既存referenceと入力CFA・マスクの一致を確認した。
