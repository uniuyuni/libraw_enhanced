# 単一観測と2種類のtruth v0.1.0

`manifest.json` の固定仕様に従う64×64人工RGB 1例。24×24中央で観測[1.2,0.65,1.2]を共有し、truth Aを中性[1.2,1.2,1.2]とする（Gだけ人為的に低下）、truth Bを観測と同じ本物マゼンタとする。固定参照パッチは全画面比に影響する人工条件。4つの既存bridgeをphase2およびphase3で再生し、同じ中央に対する色方向（RGB/Y）、Y、Gの平均絶対誤差を `results.json` に保存する。Yは線形sRGB重み。

legacyのLoCA段は中央576画素を変化させたが、下限除去を含む2政策ではこの入力のLoCA段による変化は0。中性truthならlegacyが誤差を減らし、マゼンタtruthならphase2からlegacyで誤差が増える。同一観測だけでは2つのtruthを区別できず、どちらを望ましいとするかは別の情報や事前仮定に依存する。ただしこの人工例は実写の発生頻度や有効性を推定しない。

phase2には元のG/RB推定が含まれるため、phase3誤差の全てをLoCAの寄与とみなさない。RGBの作り物でありCFAやレンズによる物理LoCAを再現せず、本物の偽色補正が維持される証明ではない。負値・HDR非対象fixtureはbridge段のno-opに限る。入力ファイルとコードの前後hashは一致。

再現はShadeWaveをcwdに `pixi run python /Users/uniuyuni/Prototype/highlight-loca-identifiability-20261115/run.py`。manifestおよびresultsは上書きされる。
