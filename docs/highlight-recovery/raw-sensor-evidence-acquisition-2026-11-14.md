# RAWセンサー情報の取得基盤（LibRaw Enhanced 0.14.4）

## 観測マップの自動生成（0.14.4追補）

`read_sensor_observation` でGPUを初期化せず矩形uint16 CFAのRAW領域を取得し、`build_sensor_maps` でCFA・有効領域・光学マスク・黒／白候補・飽和判定の既知／未知を別々の配列へ生成する。領域ごとに処理でき、ROIと全体cropの一致も検証。読出し失敗をゼロ画像へ置き換えない。黒の反復パターンはactive原点、G1/G2は別スロットを維持する。[ライブラリAPIと制限](/Users/uniuyuni/PythonProjects/ShadeWave/external/libraw_enhanced/docs/sensor-observation-maps.md)。

ノイズ分散・正解確率は生成しない。白閾値の信号domainと全スロットでの適用性が未検証なら、厳格な観測支持は未知のまま。X-T5では共通白16383未満の青16323に2185サイトのplateauがあり、共通白による候補と旧経験的クリップ候補が食い違った。既存候補を根拠なく解除せず、両者を別保存し、診断用の相対支持は両候補を除外する。両候補とも校正値ではない。

実K-70／X-T5のRAWと保存probeはCFA一致、正規化信号差はそれぞれ0／約2.98e-8。原本hash不変。root再検証で関連39テスト成功。成果物は `tests/results/sensor-confidence-maps/` の日本語viewer、PNG、NPZとソース／使用バイナリhashを含むJSON。RAW座標での表示であり、flip後の画面座標とは区別する。全画素へ適用可能なAPIだが、実写検証と表示は限定ROI。校正済み信頼度・デモザイク後共分散・灰色リング解消は未達。本番RGB処理は変更していない。

## 取得基盤の実装記録

RAW unpack直後、デモザイク前のセンサー関連情報を取得するAPIと、情報の校正状態・単位を保って扱うPython側の基盤を追加した。`libraw_enhanced.read_sensor_metadata(path)` は画像処理アクセラレーターを初期化せず、CPUでファイルを開いてunpackする。通常の `RawImage.sensor_metadata` はunpack直後の独立したsnapshotを返す。既存の `signal_metadata` は最後の現像処理に関する別APIのまま。

LibRaw由来のsnapshotは、RAW／有効領域の寸法とmargin、flip、原点別CFAパターン、黒レベル・4色スロット・反復黒テーブル、白レベル、デコーダー曲線、WB、色行列、DNGレベル・色校正、ISO・露光時間などを保持する。BayerのG1/G2を合算しない。CFAのfull RAW原点とactive原点を区別する。これらはLibRawが解釈した値であり、ファイルの生タグだけでなく既定値やカメラデータベース由来を含み得る。画素アスペクト比を物理画素ピッチと見なさない。デコーダー曲線の同一性は記録するが、DNG元タグと同じであることや適用段階は未確認。温度の報告値はセンサー／カメラ／環境を別々に保存し、sentinelと存在条件が未確認のため校正には使わない。色変換行列は波長別の分光感度ではない。

ローカルLibRaw 0.22.0の公開構造にはDNG NoiseProfileがないため、`cores.sensor_evidence` は任意の `tifffile` でDNGの追加タグを取得する。DNGVersion、CFA RAWのサイズ、縮小画像除外、ActiveAreaとnative CFA配置が一致する**一意のRAW IFD**のみを選択し、NoiseProfileのDOUBLE型、長さ、有限値と係数符号を検証する。曖昧なIFDや不正値、必要な幾何情報の欠落は未対応とし、previewや最初のタグへフォールバックしない。ノイズ係数はDNG規格の正規化線形domainでの分散モデル `S*x+O` として保存し、plane順を勝手にLibRaw 4スロットへ割り当てない。黒・白・線形化・opcode等のdomainタグは別記し、変換段と対応が未確認なら取得済みでも自動適用しない。

正規化のconsumerは、検証済みの同一黒引き・線形domainで `z=k*x` と明示された場合に限り、`Var(z)=k*S*z+k²*O`、WB後は当該実測色の `WB²` を掛ける。提供された正規化信号は非負の潜在信号として扱い、実測RAWを勝手にゼロへ直さない。ノイズモデルはファイル由来の経験的モデルで、光電子単位のショット／読出しノイズや固定パターン・相関まで校正したものではない。観測側は明示した4スロットを保持し、3色専用のY推定へ4スロットをそのまま渡す場合は拒否する。

外部校正providerはカメラ・ISOと、独立に指定されたRAW mode、domain、黒基準、正規化、plane順、単位、温度条件の一致を要求し、校正payloadのcanonical JSON SHA256を照合する。必要条件や独立scopeが欠ける場合は `unknown`。分光感度、電子変換ゲイン、full-well、電子単位の読出しノイズは未供給なら `None` であり、WB・ISO・色行列から捏造しない。

実入力のCPU metadata監査では、X-T5 `_DSF3426.RAF` はRAW 7872×5196、有効7752×5178、margin (6,0)、6×6 CFAでスロット0/1/2。K-70 `IMGP1858.PEF` はRAW 6080×4064、有効6020×4016、margin (32,60)、8×2反復CFAでスロット0/1/2/3を保持。両方でRAW原点とactive原点の位相関係が一致し、太陽の既存probe CFAとも一致した。これらはDNGではなく、NoiseProfileの有無やノイズ校正を推測できない。両入力の画像ハッシュは不変。詳細は `tests/results/sensor-evidence/` のmetadataと結果JSON。

単体テストは、DNGタグの取得・欠落・不正型、big-endian、SubIFD、曖昧IFD、破損ファイル、黒引き／正規化・WB²・4スロット、独立scopeとpayload hash不一致、G2を含むcrop位相、既存signal_metadataの既定動作を確認した。合成DNGタグfixtureであり、実カメラのDNGノイズ校正を確認したものではない。metadata-only APIの最終実行ではMetal初期化ログはなく、GPU処理も行わない。開発初期に既存の通常 `RawImage` を一度生成した際は従来どおりMetalデバイス初期化が試行され、この環境ではデバイス取得が失敗した。CPUのみのmetadata専用APIを追加して以後はその経路を使った。現像RGBアルゴリズムは変更していないが、実RAWのpostprocess出力の再計測はこのmetadata専用監査では行っていない。

現段階は情報の収集・来歴と未校正状態の保持基盤であり、実画像の校正済みノイズモデルや全画素信頼度マップは生成していない。ショットノイズは信号依存モデルとして扱うため、未供給時に単一の電子数へ置き換えない。

### 4スロット観測の受渡し（追補）

観測evidenceのprototypeを0.1.2、collectorを0.1.1へ更新し、`slot_count=4` の明示でBayerのG1/G2を別スロットのまま渡せるようにした。`measured_wb` は宣言した3または4スロットと同じ長さのWBを要求し、WB後分散はそれぞれの観測色のWB²で変換する。低周波支持・有効サンプル数・条件付き分散も4スロット別に集計する。既定は従来どおり3スロットで、範囲内にスロット3が存在しない切り出しでも明示した4スロット契約は保持する。RGBやYへの統合は行わず、既存の3色専用Y adapterは4スロット入力を拒否する。RAW再現像やGPU処理は行っていない。

native `libraw_enhanced` はShadeWave本体とは独立したnested Git repositoryであり、親repository側はexternalを追跡しない。native変更の共有・配布には別repositoryでの更新とリリースが必要。この追補ではnative 0.14.3を変更していない。

実データの追加確認として、K-70の保存済み空CFAから先頭256×256を読み、nativeのactive原点パターンを保存crop原点 `(1200,2900)` に合わせた。4スロットのG2だけを比較用にGへ畳んだ配置は旧キャッシュCFAと全65,536サイト一致し、R/G1/B/G2はいずれも16,384サイト、全て有効だった。4スロットのWB適用とsigma3集計は完了し、分散は全スロットunknownのまま。WBはnative camera WBをG1で正規化した診断用相対値で、適用済み現像WBとは断定しない。DN値から黒引きは行っていない。入力・コードのハッシュと結果は `tests/results/four-slot-evidence/results.json` に記録し、RAW再デコード・GPU処理は行っていない。
