# RAWハイライト復元でBayerの通常CPU入力を照合

[前回の全画面比較](RAWハイライト復元_赤飽和の全画面現像回帰2026-11-29.md)では、観測RAWから黒レベルだけを引いたモザイクを試験用CPUデモザイクへ渡すと、通常CPUと最大0.083〜0.087の差があった。通常経路は黒引き後、ホワイトバランス前にBayerのG1/G2均衡補正を行う。[通常経路](/Users/uniuyuni/PythonProjects/ShadeWave/external/libraw_enhanced/core/libraw_wrapper.cpp#L1695) · [BayerのG1/G2処理](/Users/uniuyuni/PythonProjects/ShadeWave/external/libraw_enhanced/core/libraw_wrapper.cpp#L523)

## 通常の前処理出力から再生

既存のCPU前処理出力を32bit float、単位WBで取得し、メタデータが示す14bitの出力スケール16,383で整数DNへ戻した。元の前処理出力へ戻した再正規化は2枚とも全画素でビット一致。CFA配列に従って各画素の観測色を取り出し、通常CPUの4チャネルWBとデモザイク正規化値16,319を渡した。

|RAW|黒引きだけの試験経路で異なった画素|前処理を再生した試験経路で異なった画素|G2の変更点|
|---|---:|---:|---:|
|IMGP1299|23,707,466|0|5,040,449|
|IMGP1858|21,505,687|0|3,779,066|

比較対象は出力4,016×6,020画素、RGB全成分、通常CPUの復元前。画像端も含めて一致した。IMGP1299のR・G1・BのDNは黒引きだけの入力と一致。IMGP1858のRには黒レベル64を下回る20点があり、通常経路の前処理では0となる。黒レベルとの差は最大7 DN、Rの差分数と最大量が一致。G1とBの差分は0。前処理はG2の測定値そのものを均衡補正するので、復元候補の根拠に使う元RAWの有効マスクと、デモザイクへ渡す前処理済みDNは区別する。

## 次の検証

無修正の再生が2枚とも一致したため、前回の局所RGB差分を注入する対照から、通常の前処理を再生した全画面のCFAへR補完値だけを渡す対照へ進める。まず既存の固定領域で残存色と元の屋根の無変更を確認し、人工飽和の屋根では4原点の利得が現像後に残るかを確認する。フリンジ処理後の対象外、境界、HDR／負値は引き続き採用条件。

今回は無修正のBayer CPU再生まで。補完値を入れた全画面の回帰、倍率色収差、太陽③・X-Trans、製品統合は未実施。処理スクリプトや製品デモザイクに本番変更は加えていない。

[再現スクリプト](../../tools/highlight_recovery/prototypes/raw-council-completion-20261123/bayer-parity-1129/probe.py) · [赤い花の照合](../../tools/highlight_recovery/prototypes/raw-council-completion-20261123/bayer-parity-1129/1299.json) · [屋根の照合](../../tools/highlight_recovery/prototypes/raw-council-completion-20261123/bayer-parity-1129/roof.json)
