# LoCA 実写4政策 v0.1.0

`manifest.json` は実行前の固定仕様と入力hash、`ledger.json` は4政策の完了状態・基準再現・指標、各領域の `linear.npz` と固定露出0/−4EV・400% PNGは同一座標128×128を保存する。`roi-independent-summary.json` は保存済みROIだけの政策相互比較と色別CFA残差最大値。比較PNGは写真としての彩度や画質の正解を保証しない。CFA残差は既存empirical validによる観測との差で、物理飽和と校正済み誤差は保証しない。

入力RAWはCPUのみで1枚再読み出し、4独立bridgeは全画面phase3を同じ条件で走査。変えたのは局所比欠測時skipと.95下限のみ。全画面G保持＋24px色場を再計算。現行は元bridge出力と保存されたsource/greenすべて全要素一致。試作は本番変更なし。G低下、core差、対象外差はいずれも実測としてledgerに記録し、保持を仮定しない。負値/HDR no-op fixtureはbridgeに限る。偽色真陽性が未確定のため、偽色補正の維持や本番採用を主張できない。ROIでの同一性を全画面の同一性とみなさない。

再現はShadeWaveをcwdに `pixi run python /Users/uniuyuni/Prototype/highlight-loca-factorial-real-20261115/run.py`、続いて `pixi run python /Users/uniuyuni/Prototype/highlight-loca-factorial-real-20261115/roi_summary.py`。同フォルダの既存出力は上書きされる。scratch-source.npy / scratch-colour.npyは最終both政策の全画面一時配列であり、全政策の保存ではない。
