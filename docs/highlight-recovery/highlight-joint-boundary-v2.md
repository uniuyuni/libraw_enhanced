# 統合境界solver v2：gain単位とcore条件の診断

`scripts/highlight_joint_boundary_v2.py` は、既存solverを保持した独立試作。正則化対象を潜在係数 `h` から、実際の低周波logゲイン `g=W·G3(h)` に変更し、既存較正のlog gain尺度と同じ量を拘束する。解析gradientも `g` を通してGaussian随伴へ伝播する。追加の見た目重みや下限は導入していない。潜在係数のゼロ初期化、最適化時の画素数による共通スケール、適用外の保持、未収束時の正式出力fallbackは維持する。

`core_mode='fixed'` では旧来どおりcoreを保持し、`'free'` では同じsolverがcoreも可変にできる。自由化しても観測validやprior支持を追加しない。64px抑制を含むかどうかは呼出側が `gain_weight` として指定する。coreの出力はpriorと周囲から推定した表示候補であり、隠れた実測真値ではない。

固定較正は既存 `tests/results/joint-boundary-synthetic-calibration-v2/` を再利用し、再学習していない。これは既存③を再現しない合成CPUデモザイクproxy由来の暫定尺度である。実g²だけの正則化では係数空間に弱く拘束される方向があり得るため、収束や実写画質は別途確認する。

10件の単体テストで、変更後目的の有限差分gradient、Gaussian随伴、小さいWでの実g基準、core自由の小合成収束と観測数不変、適用外保持、HDR、未収束候補の分離を確認した。旧solverおよびその較正manifestに記録されたハッシュは不変。これは画像の目視合格や本番採用を意味しない。

core自由時は `prior_support` の明示を必須とする。有限なqが存在するだけでcoreのprior支持を自動生成しない。加えて、activeがcoreを含みWがcoreで正でなければ、coreのYゲインは自由化されない。Gaussianは厳密な帯域制限ではなく、h罰を外したことで滑らかさに関する拘束も変わる。係数空間の小特異値方向ではgradientだけで停留を十分判定できない可能性があり、今回のv2は採用を保証しない。

最新のv0.3.0は全画素hではなく、センサー絶対座標に固定した3px格子の係数をbilinear補間してからsigma3 Gaussianへ通す。勾配はその厳密な転置 `BᵀGᵀW` を使い、raw_originの明示が必要。診断には実gの最大更新量を別記する。3pxは既存sigma3に基づく固定選択であり、数学的に一意の正解や帯域遮断の保証ではない。全画素h版の元sourceは `tests/results/joint-boundary-synthetic-calibration-v2/source-highlight-joint-boundary-v2-pixel-h.py` に保存した。画像を見た格子探索や尺度再校正は行っていない。

### 数値条件の見直し（v0.4.0）

3px格子版の非no-op比較で300反復でも停止条件を満たさなかったため、較正と目的関数を変えずにgainの座標表現を正規直交化した。各軸で `S=Gaussian·B` を作り、標準的な浮動小数点rank閾値でSVDの数値範囲を取り、`g=W·Uy·D·Uxᵀ` とする。除外した数値ゼロ方向を除き従来の3px `W·G·B·c` と同じ像空間であり、`Uyᵀ·(W·grad_g)·Ux` を随伴に使う。閾値と除外次元を診断に保存する。

停止時の最大log更新は係数座標に依存させず、実際の `Δz` と `Δg` の最大で評価し、係数更新量は別記する。Wのゼロ・微小値がもたらす悪条件は残り、正規直交化だけで収束や画質を保証しない。overflow試行時のgradient形状も修正した。旧3px coarse sourceは `tests/results/joint-boundary-synthetic-calibration-v2/source-highlight-joint-boundary-v2-coarse.py` に保存。旧実装と画像・目的値・色gradientが一致すること、各随伴と有限差分など13テストを確認した。実写と合成の数値再評価は別工程。

### 色の初期値だけの数値改善（v0.5.0）

直交基底でも一部が反復上限に達したため、目的関数や較正値を変えず、色のprior＋隣接差だけの二次部分を疎線形系として解いて初期値に使う。priorも固定境界も持たない連結成分は元の色を保持する。得た色をそのまま採用せず、gain初期値0の全目的関数で有限かつ基底初期値より減少する場合に限り、固定step `1, 1/2, …, 1/256` の最初の候補を使う。すべて不成立なら元の初期値を使う。これは新しい色モデルや後処理ではない。L-BFGS履歴は固定20に変更した。

基底初期E、疎系候補のE、採用した初期E、step、線形残差と連結成分の状態を診断に保存。色二次目的の減少、アンカーのない成分の保持、全Eを増やす初期値の拒否、core自由・外側保持・gradientなど16件のテストを確認した。旧v0.4ソースは `tests/results/joint-boundary-synthetic-calibration-v2/source-highlight-joint-boundary-v2-orthobasis.py` に保存。実画像での収束は別途測る。
