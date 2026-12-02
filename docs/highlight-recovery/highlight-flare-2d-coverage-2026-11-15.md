# 太陽周囲2D RAW観測の範囲

2026-11-15。CPUのLibRaw unpack-only APIで元RAFを読んだ。RAWデモザイクや既存RGBの再現像、Metal、光源輝度推定、PSF fit、フレア除去は行っていない。本番・原本は変更していない。

## 結果

旧192px幅stripから拡張し、native active座標 `[1668,1066,2048,2048]` を取得した。既存coreの重心はactive `(行2692.647, 列2090.064)`、RAW上端余白6pxを加えたraw座標は `[1674,1066,2048,2048]`。active領域内であることを検証した。flip 5は反時計回り90度としてRGBとvalidを同じ向きに表示する。

重複 `[2590,1200,192,1914]` のCFA・既存validはprobeと完全一致し、strip側validとも完全一致。正規化mosaicの最大差は2.98e-8（浮動小数演算による丸め幅、許容1e-7以下）。旧core 9,225画素はすべて新領域へ座標どおり移した。色別パターンのnative slot値はこの領域では0,1,2のみで3は現れない。元の4-slot番号を保持し、集計および旧判定では3をGの1へ統合する。

既存empirical plateauは全RAWのピークとタイル近傍を使うため、全RAWのDNを一度取得し、旧式の全画面判定を再現後にROIを切り出した。候補はR/G=16383、B=16323。validはこの経験的判定に基づくもので、校正された飽和／非飽和の保証ではない。ROI外は未取得・unknownであり、censorではない。CFA 1画素は1色の観測である。正規化は `(DN − 色別black) / 15361`、WB前。黒1022、センサーmetadataのwhite16383、WBとtransformは保存probeを使用し、WBはmetadataと照合。値をクリップせず、負値56サイト・範囲−0.0018228〜1.0を保持した。画面外のHDRの有無は分からない。

|中心からの半径px|理想格子の全CFA数|ROI内|既存valid|候補censor|
|---|---:|---:|---:|---:|
|0–32|3,215|3,215|0|3,215|
|32–64|9,651|9,651|2,109|7,542|
|64–96|16,092|16,092|16,092|0|
|96–128|22,510|22,510|22,510|0|
|128–192|64,333|64,333|64,333|0|
|192–256|90,085|90,085|90,085|0|
|256–384|257,366|257,366|257,366|0|
|384–512|360,301|360,301|360,301|0|
|512–768|1,029,420|1,029,420|1,029,420|0|
|768–1024|1,441,227|1,441,131|1,441,131|0|
|1024–1280|1,852,942|781,547|781,547|0|
|1280–1448|1,439,850|118,652|118,652|0|

768pxまでは上記の全円環を取得し、矩形境界までの最短距離は中心から約1022px。768–1024pxの96サイトはROI外、1024pxより外は大きく欠ける。理想格子は画素格子上の全CFA数で、ROI外を観測したとする意味ではない。各半径帯・16扇形・各色の期待数／ROI内数／valid／候補censor／ROI外unknownと、valid画素の同色p10・中央値・p90（WB前）は `results.json` にある。扇形はnativeの `floor((atan2(行差,列差)+π)*8/π)` で0〜15。

[配置図](/Users/uniuyuni/PythonProjects/ShadeWave/tests/results/flare-2d-coverage-v1/coverage.png)は同じ切出しの処理済み基準RGBを−4EVで表示し、その隣にvalidを示す。太陽の下には雲状構造、港湾設備、地平線と水面があり、下方向では空だけの定数・平面背景を一律に仮定できない。色・方向別の中央値は[図](/Users/uniuyuni/PythonProjects/ShadeWave/tests/results/flare-2d-coverage-v1/sector-medians.png)を参照。RGBは構図の参照であり、各画素が3色を直接測ったRAWではない。画素を都合よく物体除外しておらず、カウントや中央値からフレアと背景の分離や光学応答の等方性を主張できない。

太陽周囲の広がりにはレンズ内迷光だけでなく大気の前方散乱によるcircumsolar aureoleもあり得る（[Optica原著](https://opg.optica.org/ao/abstract.cfm?uri=ao-42-3-492)、[NASA資料](https://ntrs.nasa.gov/citations/19760043800)）。本画像での存在・寄与は未確定。空の勾配、物体、大気散乱、レンズ迷光を単一profileから分離できたとは言わない。

## 次の最小検証

観測条件と利用可能な校正・追加露出の有無を確認し、同条件の独立したレンズ／センサー応答測定、または露光を変えた未飽和RAWを取得できるかを検討する。今ある画像だけで応答の尺度や背景を自由に決めた中心輝度は算出しない。

## 再現と監査

`pixi run python scripts/audit_flare_2d_coverage.py`。結果は `tests/results/flare-2d-coverage-v1/linear.npz`（RAW DN・mosaic・native4／統合3 CFA・valid・旧core・同座標RGB・metadata）、`results.json`（分母・分位数・hash・条件）、PNGに保存。経験的候補判定は外部 `ShadeWave_proto/highlight/raw/plateau_map.py` を使用し、コードhashも記録。元RAFのSHA-256はmanifest値 `afab62cab26bb22acb23a6394de7a4e1af29dfc595cdb778e252f43ced3b5a16` と一致し、入力・script・判定コードの前後hashが一致した。範囲外ROIをローカル検査で拒否し、実際の読み出し範囲の検証は既存 `read_sensor_observation` に依存する。未校正のノイズ、色信頼度、物理飽和はunknownのまま。

## 親レビュー

rootは取得/座標/集計コードと配置図を確認。入力・実行script・原本の全記録hashを再照合し、全行のexpected=captured+unknownおよびcaptured=valid+censorを独立検証した。保存mosaicをDNへ逆算して丸めると元uint16 DNと全要素一致し、負値56サイトも保持。旧stripとのCFA/valid/core完全一致と、半径64〜768pxの全円環に既存validがあることを再確認した。記録 `root-review.json`。G2を落とす可能性のあった集計は、元slotを保持したうえで統合3色へ数えるよう修正済み。

この取得で外側の観測不足は軽減したが、フレア分離はまだ行っていない。追加校正が得られない場合でも、固定した複数の背景仮定で外側成分の見積もりがどれほど変わるかという感度診断は可能。その結果を中心の絶対輝度や実測フレアとして報告せず、校正の必要性/推定可能範囲を確認する材料とする。
