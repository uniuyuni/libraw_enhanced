# Sensor mapから色・Y推定への試作接続

`observation_from_sensor_maps` はRAW DNから報告blackを引いて指定最大値で正規化し、既存のCFA観測evidenceへ渡す。4スロットを保持し、負値とHDR値をクリップしない。active領域のblackが欠落・非有限の場合や、正規化最大値が不正な場合は拒否する。active外はblackも正規化結果も未知でよい。未知のノイズ分散は `None` のまま保ち、単位・domainが未対応の分散を勝手に変換しない。

既定のstrict policyでは、センサーマップの `observation_valid` と追加censor候補の既知性を守り、候補を除外する。追加候補がなければLibRaw白レベルによる報告候補を相対的な候補として扱う。センサーレベルdomain未検証のマップではstrict支持は0であり、未知を有効と見なさない。invalidとclippedは別々で、invalid画素全体を飽和に変換しない。

`use_relative_candidates=True` を明示した場合だけ、測定済み・active・既知の光学mask外で候補に含まれないサイトを相対支持として使う。未知の候補を確実に非飽和と証明するものではなく、この仮定・候補のsource/state・正規化単位をprovenanceに記録する。得られた4スロット観測は、別途slot対応とresponse gain・domain・来歴を明示すれば試作 `estimate_from_observation` に渡せる。これは本番現像や物理的に完全な信頼度マップではない。

`tests/test_sensor_map_consumer_bridge.py` はstrict未知、明示relative、invalidと候補の区別、G1/G2保持、元入力不変、負値/HDR、黒・最大値の不正、既存色/Y推定との接続を検証する。native library・GPU・RAW再現像には触れない。
