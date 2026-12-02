# LoCA実写CFA残差・ブロック集計 v0.1.0

保存済み_DSF4124のpetals/leaves ROIにおけるboth−legacyの有効CFA絶対残差を色別に集計。結果は `results.json`、事前固定した計画・入力hashは `manifest.json`。再現はShadeWaveをcwdに `pixi run python /Users/uniuyuni/Prototype/highlight-loca-statistics-20261115/run.py`。出力は上書きされる。

24×24の非重複完全ブロックをROI左上から作り、色別に有効点がないブロックを除外。各ブロックの平均絶対残差差を等重みで2000回再標本化し、2.5/97.5パーセンタイルを示す。ブロック平均と全ROI全有効画素の平均は重みもカバー範囲も異なる。花弁は下端12行・右端12列がブロック解析から外れる。全画素MAEは端も含む。CFAのvalidは既存empirical判定であり、校正済みの真値ではない。

区間は再標本化感度区間であり、空間依存の残るブロックや選択済みの1画像2領域を母集団の独立標本と見なさない。95%の被覆や母集団信頼区間を保証せず、p値や採用判定を出さない。全同一／全ブロック同符号／空ブロックの手計算fixtureと入力hash前後一致を記録する。
