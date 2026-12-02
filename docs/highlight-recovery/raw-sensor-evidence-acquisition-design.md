# デモザイク前のセンサー情報取得と信頼度接続

2026-11-14。現行LibRawヘッダー・native/Python APIと公式仕様を確認した実装設計。ユーザー要求に従い、今回は**実際に取得できる前段情報を製品APIへ追加し、分散を安全に利用できる範囲までadapterを接続する**。全センサー情報の100%取得や未知の物理特性の推定は約束しない。外部libraw_enhancedはパッチ0.14.3候補、アプリ版は変更しない。CPUのみ、カラーデモザイク・既存画素処理は変更しない。

## APIと取得時点

既存 `ProcessedImageData.signal_metadata` は現像で実際に使ったWB・黒・正規化maximum等の記録としてそのまま残す。新しい `LibRawWrapper.get_sensor_metadata()` とPythonの `raw.sensor_metadata` はopen/unpack後、デモザイク前の独立したsnapshotを返す。high-levelのloadは自動unpackするため、通常はload直後に取得できる。open直後とunpack後を区別したstageを入れ、処理で変更される色・最大値を後から前段値として報告しない。close/失敗/reloadでcacheを消し、戻り値の変更が内部に影響しないcopyを返す。

前段snapshotとsignal_metadataを結ぶadapterは、正規化domain・crop・WB・slot対応を照合する。前段値を後段の「実際に適用した値」で上書きしない。両方を保持して差を説明する。

各項目の最小表現：

```
value, status, source, units, domain, stage, applicability, reason
status = retrieved | supplied_calibration | empirical_estimate |
         unavailable | unsupported
source = libraw_interpreted:<field> | dng_tag:<IFD,tag> | calibration:<id>
```

`retrieved`は正確さの保証ではない。LibRawにはファイル値・既定値・内部計算値が混在するので、出典を追えない項目は `libraw_interpreted` とする。別に `calibration_state=unknown/metadata_model/sensor_calibrated/empirical` を持ち、取得と校正を区別する。値0が正当な黒レベル等もあるため、0だけで欠測判定しない。

## 取得項目：現行ローカルヘッダーで確認済み

確認元：`.pixi/libraw-install/include/libraw/libraw_types.h`、`external/libraw_enhanced/core/libraw_wrapper.{h,cpp}`、`python_bindings.cpp`、`libraw_enhanced/high_level_api.py`。

| 群 | フィールドと用途 | 注意 |
|---|---|---|
| 識別 | idata.make/model、normalized_make/model、software、dng_version、raw_count、is_foveon、colors | 校正適合のキー。RAW多画像は選択画像を記録 |
| 座標 | sizes.raw_width/height、width/height、top/left_margin、raw_pitch、flip、pixel_aspect、raw_inset_crops[2] | raw_pitchはbyte stride、pixel_aspectは形状比でµm pitchではない |
| マスク領域 | sizes.mask[8][4]、raw active rectangle | 利用可能なら黒統計の候補。マスク外周が全て光学黒とは仮定しない |
| CFA | filters、cdesc、colors、xtrans[6][6]、xtrans_abs[6][6]、実座標COLOR | full-sensor originとvisible originを区別。回転前の配列とorientationを別保存 |
| 黒 | color.black、cblack[0:4]、repeat dims cblack[4:6]、tile、black_stat[8] | total/per-slot/repeatを保存。black_statはsum/countでnoise varianceではない |
| 白・レンジ | maximum、linear_max[4]、data_maximum、raw_bps、fmaximum、fnorm | data_maximumは処理段階依存。linear_maxの0は未提供。maximumを真のfull-wellと呼ばない |
| WB | cam_mul[4]、pre_mul[4]、as_shot_wb_applied | as-shot/daylightと実際に適用したWBを区別 |
| 色変換 | cmatrix[3][4]、ccm[3][4]、rgb_cam[3][4]、cam_xyz[4][3] | 行列の方向・来歴を保持。分光感度ではない |
| DNG校正 | dng_color[2] parsedfields/illuminant/calibration/colormatrix/forwardmatrix | local ABIは2組。DNG第三校正等を全て取得したと主張しない |
| DNGレベル | dng_levels parsedfields、整数/float黒、whitelevel[4]、analogbalance、asshotneutral、default_crop、user_crop、LinearResponseLimit | parsedfieldsで存在を解釈。値が埋まっているだけでタグ由来と断定しない |
| 露出 | other.iso_speed/shutter/aperture/focal_len、makernotes.common.real_ISO | nominal ISOとreal_ISOを区別。ISOからノイズ係数を勝手に作らない |
| 温度 | common.SensorTemperature、SensorTemperature2、CameraTemperature、AmbientTemperature、exifAmbientTemperature | camera/ambientをsensor温度へ代入しない。sentinelと存在条件が未確認ならreported/unknown扱い |
| 線形化 | color.curve[65536]、decoder flags | curveは元DNG LinearizationTableと同一とは限らず、identity/nonidentityと適用状態を分離 |
| opcode | dng_levels.rawopcodes[3] len/data | 各listの存在・長さ・hashを保存。未実装なら内容や適用済みを推測しない |

G1/G2はnativeの4slotを保持する。色が同じGでも別のWB/黒/ノイズを持てる。X-Transの3色とBayerの4slotを同一indexとして扱わず、`sensor_slot_to_colour` と `noise_plane_to_slot` を明示する。CFA index3をB等に折り畳まない。

色フィルターについて取得できるのは、色の配置・ラベル・WB・色変換／DNG校正まで。波長ごとの透過率、センサーQE、cross-talk、full-well電子数、真のread-noise電子数はこれらから一意に得られない。通常APIにないためunavailableとし、後述providerが明示単位で供給した場合だけ使用する。メーカー別SensorWidth/Heightはpixel単位の可能性があり物理寸法と解釈しない。物理pixel pitchは単位付き校正情報がある場合のみ受け入れる。

bad pixelのgenericな埋込座標listはlocal公開構造にない。`params.bad_pixels`は利用者が与えるpathであり、RAW内の欠陥画素一覧ではない。供給されたlistは座標系・sourceとともに保持し、DNG bad-pixel opcodeは未解釈ならunsupported。private MakerNoteやICC全blobを集めるだけで信号処理へ利用済みと見せない。

## DNG NoiseProfile：取得と利用を分離

Adobe公式DNG1.7.1 §NoiseProfileを確認した。tag51041はDOUBLE、値は(scale,offset)の組、countは2または2×ColorPlanes。scale>0、offset>=0を要求する。1組は全plane共通、複数組はCFAPlaneColor順。線形[0,1]domainで `variance(x)=scale*x+offset`。これは白色・独立成分のモデルで、固定パターンや全相関は含まない。NoiseReductionAppliedがある場合は既に低減された残差ノイズの可能性を保持する。[Adobe公式仕様、pp59–61](https://helpx.adobe.com/content/dam/help/en/camera-raw/digital-negative/jcr_content/root/content/flex/items/position/position-par/download_section_733958301/download-1/DNG_Spec_1_7_1_0.pdf)

**local LibRawのdng_levels/colordataにはNoiseProfileメンバーがない。** native APIが公開していないのに取得済みにはできない。今バッチでDNG読取りを加えるなら、利用可能な標準ライブラリtifffileによる限定readerで選択RAW IFDを特定し、NoiseProfile・CFAPlaneColor・白/黒・必要なdomainタグを取得する。IFD0のpreviewにある値をRAWへ適用しない。複数RAW IFDから一意に選べない場合は取得候補を保存してconsumer適用をunsupportedにする。

自作TIFFパーサーは追加しない。tifffileで読めた場合もadapter側で型・count・総要素数・IFD深さ／最大件数・finite値を検査し、parse例外をunsupportedへ変換する。未知BigTIFFや特殊containerはunsupportedとして明記し、全形式へ対応したとしない。拡張子だけでDNG判定しない。正常なtag欠落はunavailable、破損型/countはunsupported。n=3をRGB順と決めずCFAPlaneColorへ照合する。両green slotへ同一G planeを割り当てるなら、その共有をprovenanceに残す。

BaselineNoiseだけから仕様例のa,bを自動生成しない。ユーザー要求の物理情報利用に対しては、概算を実校正と見せる損失の方が大きい。元のBaselineNoiseを取得できるならrelative metadataとして保存する。

## consumerの単位変換と利用条件

以下は代数的な変換であり新しいノイズ推定ではない。

- 元DNで `Var(D)=a_D*(D-B)+b_D`、同じ黒差引きで `s=(D-B)/M` なら `a_s=a_D/M`、`b_s=b_D/M²`。
- 元モデルの正規化xと実処理sが `s=k*x` なら `a_s=k*a_x`、`b_s=k²*b_x`。
- WB後は分散にWB²。WB後変数w=WB*sで係数表現するなら `a_w=WB*a_s`、`b_w=WB²*b_s`。分散を一度変換した後に係数へ再びWB²を掛けない。

DNG線形化後の規格domainは黒差引き後で、分母はWhiteLevelから**plane内の最大computed black level**を引く。現行ShadeWaveのnormalization_maximumと一致するとは限らない。空間repeat/DeltaH/Vを再現できない場合や、元curve/opcodeの適用状態が不明な場合、取得profileを保管しても自動分散適用は保留する。[Adobe公式仕様、p99](https://helpx.adobe.com/content/dam/help/en/camera-raw/digital-negative/jcr_content/root/content/flex/items/position/position-par/download_section_733958301/download-1/DNG_Spec_1_7_1_0.pdf)

profileに一致する線形domainが確認できる時だけ、非飽和サイトへ分散を渡す。負の測定は黒付近のノイズとして許容し、分散評価には非負の潜在信号推定を用いるという近似を明記する。観測値そのものを0に書き換えない。飽和サイトは観測寄与0だが分散0とはしない。近飽和ノイズの打切りや応答低下をこのaS+bだけで解決したとしない。

実測ノイズ係数がない場合は `variance=None, state=unknown` のまま、既存unit-relative weights経路を保持する。raw最大値・ISO・G比・bit depthからa/bや電子数を作らない。デモザイク後のRGB共分散は未校正として別扱いし、未測定2色へ同じvarianceをコピーしない。

## 校正providerの最小契約

`resolve_sensor_calibration(metadata, supplied=None)` は純粋関数にする。fileで取得した値を破壊せず、選択されたeffective modelと候補一覧・採用理由を返す。

供給校正はid/version/hash、make/model（必要時serial）、ISOまたは適用ISO範囲、温度条件、raw mode、domain、black reference、normalization、plane labels、a/b、単位、出典を必須とする。実測electronモデルを供給するなら変換gainも必須。未知ISOへ暗黙補間しない。explicit overrideは一致条件を満たす時だけ優先し、file NoiseProfileは二番目、empiricalは明示指定時のみ。製品が自動撮影やネットから校正を取得したことにしない。

1) 値取得、2) 適合検査、3) domain変換、4) confidence bundleへの接続を分ける。値取得に成功してもunsupported-domainなら利用不可とする。ユーザー供給校正も検証せずsensor_calibratedにしない。

## 今バッチの実装・確認項目

- native snapshot＋Python property＋schemaテスト。旧signal_metadata・RGB出力は不変。前段snapshotをprocess後に再取得しても前段の値を保つ。
- 型と存在が確認できる全群を取得。未提供・unsupportedは空値と理由を返す。温度の0を欠測として勝手に落とさない。未知sentinelはsourceを確認し、曖昧なら自動校正に使わない。
- 安全なDNG profile readerと供給校正providerを実装し、合成TIFF/DNG fixturesでplane順、shared plane、endian、SubIFD、破損count/offset、複数IFD不一致を確認する。
- noise adapterはdomain変換・WB²・四slot対応・未知時no-opをテスト。spatial black未対応・非線形変換不明等の拒否理由を確認する。
- 実BayerとX-TransをCPUでload/unpackし、前段metadata、CFA原点とvisible crop、black/white/WB、未知noise状態を監査する。fixtureのDNG成功と実RAWでNoiseProfileなしを混同しない。
- source/path/hash/LibRaw版/外部module版と結果を保存。LibRaw由来・供給校正・経験推定をビューア／レポートで分ける。センサー情報が取れたことと、その情報で画質が改善したことは別の判定にする。

LibRawのblack、curve、maximum、WBはファイル値だけでなく計算値・組込み値も含み、処理段階で変わる。公開APIの説明とローカルABIを照合した上でsnapshotを取る必要がある。[LibRaw公式データ構造](https://www.libraw.org/docs/API-datastruct.html)

本設計は元の4日本語研究資料の「観測・推定・不確実性・状態を分ける」方針を実装へ接続するもの。ノイズや分光特性の欠測を隠さず、取得済みの情報を今後のRAW推定・細部処理へ一貫して渡せることが今バッチの完了条件である。


## DNG標準readerの選択とdomain適合チェック

今回の環境で利用可能なtifffileをPython側の補完取得に使う。LibRaw native公開構造に存在しないNoiseProfileをnative由来と表示しない。DNGVersionはIFD0で確認し、IFD/SubIFDの候補のPhotometricInterpretation（CFA=32803、LinearRaw=34892）、NewSubfileTypeの縮小画像フラグ、サイズ、ActiveArea、CFAパターンをnative snapshotへ照合する。LinearRawは取得候補として識別できるが、今回のCFA consumerへは適用しない。previewのRGB IFDを選ばない。一致するRAW候補が複数ありLibRawの選択IFDを識別できなければunsupported-ambiguous。

一意に選択したIFDから、NoiseProfile、CFAPlaneColor、WhiteLevel、BlackLevelRepeatDim／BlackLevel／BlackLevelDeltaH／V、ActiveArea、LinearizationTable、OpcodeList1／2／3、NoiseReductionAppliedを読む。profileのplane数だけ合っていてもplane順・黒・線形化状態が不一致なら適用不可。BlackLevelやWhiteLevelの標準defaultを使う場合はその由来をdng_spec_defaultと明記する。未処理opcodeが値を変える可能性、decoderによりcurveが既適用の可能性を解消できない場合、係数を勝手に現行domainへ持ち込まない。

厳格な初回consumerは、非線形LinearizationTableがない／同じ適用段が確認できる、値に影響するopcodeがない／適用が照合済み、空間黒の全項が解釈できる、という条件を満たすケースに限定してよい。ただし「profile absent」と「profile present but domain unsupported」を必ず分ける。一般的なDNG全対応と称さず、未対応の情報も存在と理由を保持する。

プライバシー上もAPIの目的を限定する。GPS、artist、description、巨大private MakerNote、通常のcamera/lens serialは収集しない。個体別校正providerがserial適合を必要とする場合だけ、明示供給キーとして扱う。file path/hashは入力由来の追跡用である。black_statはmasked-area由来のsum/countがあるという情報で、暗電流・読み出しノイズの校正結果ではない。
