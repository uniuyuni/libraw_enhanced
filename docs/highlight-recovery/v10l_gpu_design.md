# V10L（PD）と現像の GPU（Metal）化 設計（草案 12/22）

状態：実装中（7 節）。ユーザー決定（12/22）：GPU 化まで進め（10:39）、その後に近似も試す（12:13）。目標は 1233 で 4〜5 秒、Room で 7〜9 秒（1 秒未満は届かない）。方針（12/22 夜）：見た目が最適なことが最重要で、GPU 版のビット一致は不要。**12/23 に段 1 の GPU 版をビット一致へ戻した（7 節の末尾、v62_cr）。**CPU 版（GPU を使わない時）の出力は変えない。

## 1. 現状（実測、HEAD 66b80b4、load 5〜12 の背景負荷あり）
出典：<prototype-dir>/highlight-daily-20261202/adopted/site/v51_gpu/notes51.md・bench51.json。

| 段 | 1233（Bayer 24MP） | Room（X-Trans 40MP） |
|---|---|---|
| imread＋準備＋WB | 0.45 | 0.75 |
| V10L prepare（plateau・site_sat・near_clip） | 0.63 | 1.27 |
| デモザイク 1 回目（CPU AMaZE／X-Trans 3 パス） | 0.49 | 1.16 |
| LCA 推定＋適用 | 0.37 | 0.75 |
| V10L 本体（stage1 3.1／5.9、pd_fill 0.9／1.3、demosaic2 0.6／1.2、post 2.7／4.6） | 7.32 | 13.25 |
| 軸上色収差 | 0.88 | 1.56 |
| defringe | 3.90 | 7.04 |
| 合計 | 13.8 | 25.4 |

既存 Metal：WB・Linear・AMaZE・X-Trans 1/3 パス・色変換・ガンマ・トーン系・軸上色収差・defringe。AMaZE と X-Trans 3 パスは `if (false)` で CPU 固定（理由不明）。軸上色収差と defringe の Metal 版は CPU 版と一致しない（最大差 0.27、1e-2 超が 0.02〜0.05%、fastMathEnabled=YES）。CPU と GPU の一致テストは無い。

## 2. 方針
1. **CPU 版は正本として残す。** 出力は変えない（Python 参照とのビット一致も維持）。GPU は別経路で、Metal が使えない・失敗した時は CPU 版に戻る（今の `Accelerator::should_use_gpu()` と同じ判定＋例外時の戻り）。
2. **GPU 経路の基準は許容差。（12/23：段 1 は GPU の float-float 関数＋境目付近だけ CPU の libm でビット一致になった。7 節末尾。以下は 12/22 の判断。）** Metal に double は無く、exp・log・pow は libm と最後の桁が一致しない（全 float 入力の網羅比較で logf 約 1230 万／21.4 億、expf 約 7000 万／22.4 億が不一致。v57_gpu_stage1/tx*.log）。ビット一致は求めない。合格：24 枚の mode3 最終出力で CPU 版との差が 1/65535 程度に収まり、それを超える画素はごく少数の孤立点で、4 倍・8 倍、−2／−4 EV で見えないこと。しきい値で丸め差が増幅される所（飽和判定・門・分岐・中央値・max(V,m)）は特に確かめ、増幅が出る所は CPU と同じ判定にする。これを超える差は近似と同じ扱い（比較ビューアーでユーザーに見せ、承認後に入れる）。
3. **log・exp・pow は GPU に移してよい**（丸め差は許容）。段と段の間のコピーと待ちを減らし、途中の値を GPU に置いたまま続けて処理する。double が要る所は f32 で足りるかを差で確かめ、足りなければ CPU に残す（ヒストグラムの double 累積・中央値など、点数の少ない所は CPU の OpenMP で十分）。
4. **面の計算を GPU に。** pyramid F/K/M、sepE・blur_s2・ガウス（psync）、own_place・source・variance の画素処理、N1L、デモザイク（2 回）、軸上色収差・defringe。
5. **データはユニファイドメモリで共有。** V10L の面を `AlignedFloatVec`（ページ整列）にし、`newBufferWithBytesNoCopy` でコピー無し。GPU 段を続けて 1 つのコマンドバッファに積み、CPU 段との境目でだけ同期する。
6. **疎な処理。** Room は idx2 が 1.7%（64 画素タイルの 9.3%）。GPU でも CPU でも、idx2 を含むタイルだけ計算する（psync の need マスクと同じ考え）。

## 3. 段の順番（GPU 経路）
imread（CPU）→ 準備・WB（GPU）→ prepare：ヒストグラムの数え上げ（GPU、整数）＋ピーク・中央値（CPU）→ デモザイク 1 回目（GPU）→ LCA 推定（CPU、要調査）→ stage1：面（GPU）／点（CPU）→ pd_fill：面（GPU）／点（CPU）→ demosaic2（GPU）→ post：psync_model・sepE（GPU）／点（CPU）→ LCA 適用・軸上色収差・defringe（GPU）→ 出力。

## 4. 検証
- 段ごと：GPU 段の出力を CPU 版の同じ段と比べる（最大差、1/65535・1e-3・1e-2 超の画素数、孤立率）。テストは小さい合成入力で許容差を確かめ（許容値の根拠をコメントに）、Metal が無い環境では skip。
- 全体：24 枚の mode3 出力を CPU 版と比べ、2 節の合格基準。差の大きい所を 4 倍・8 倍、−2／−4 EV で目視。
- CPU 版：GPU オフの出力の sha（v49_speed/bench49.py の 5 枚）と、Python 参照とのビット一致テストを維持。CPU の並列化もビット一致。

## 5. 未決・リスク
- 1 秒未満の可否：V10L を 0 にしても、残り（imread・prepare・LCA・デモザイク 2 回・軸上色収差・defringe の GPU 版）が 1233 で約 3 秒、Room で約 5.6 秒（GPU フラグ時の実測からの概算）。全段の GPU 化と疎化が要る。試作で見込みを出す。
- 既存の defringe・軸上色収差の Metal 版は CPU と一致しない。fastMath を切って差を測り、見た目を確認してから使う。
- AMaZE・X-Trans 3 パスの Metal 版が `if (false)` の理由。
- シェーダーを cwd 相対で探している（インストール先で見つからない恐れ）。
- リポジトリの約束「カラーデモザイクは変更しない」（CLAUDE.md）。デモザイク（1 回目・demosaic2）を Metal 版に替えると出力が変わりうるので、デモザイクの GPU 化はユーザーの明示の承認を得てから。承認が無ければデモザイクは CPU のまま（1233 で計約 1.1 秒、Room で約 2.4 秒が残る）。

## 6. 試作：stage1 の pyramid F/K/M（<prototype-dir>/highlight-daily-20261202/adopted/site/v52_metal_pyr/）
- Metal 7 カーネル（fastMathEnabled=NO、fp contract off、fma 明示）。CPU 版と 1233・Room の F/K/M 全 16 面で**ビット一致**。
- 時間（秒、壁時計／GPU）：1233 1.58→0.43／0.35、Room 2.99→0.64／0.58。初回コンパイル 0.07〜0.2 秒。
- 見込み（推定）：全面 GPU 化で現像全体 1233 約 4〜5 秒、Room 約 7〜9 秒。**1 秒未満には届かない**。残るのは pyramid 以外の stage1、psync_model、デモザイク 2 回、imread、LCA、defringe。
- 割り算・fma・加算順だけの段はビット一致を保って GPU 化できる見込み。log・exp・pow・double を含む段は一致しない前提で許容差が要る。

## 7. 実装の記録（12/22）
| commit | 内容 | 時間（1233 / Room、秒） | CPU との一致 |
|---|---|---|---|
| 248a179 | pyramid F/K/M | 1.58→0.43 / 2.99→0.64 | ビット一致 |
| 7795c4c | defringe・軸上色収差の Metal 版を CPU に合わせる | （差の修正のみ） | 0.01 超は孤立点のみ（24 枚） |
| e02b96c | psync と nblur を 1 コマンドバッファで | psync_model 1.30→0.73 / 2.23→0.88、fill_sync 0.55→0.30 / 0.88→0.42 | ビット一致 |
| 2278cb4 | 段 1 の own_place・share・variance | 4 段合計 min 4.10→3.20 / 7.15→5.75 | ビット一致（log/exp/pow は CPU） |
| （未 commit、12/22 夜） | 段 1 を GPU に置いたまま：own_place・share・源・分散・ピラミッド F/K/M を続けて流す。log・exp・pow も GPU。共有の面（Ssat・Slab・Pf）はコピー無しで CPU の後段が読む | 段 1（stage1 の lap、min）1233 2.18→1.25 / Room 3.55→1.67 秒（A B 交互 3 ラウンド、load 11〜22）。V10L 全体（min）8.43→7.17 / 12.86→10.99 秒 | 許容差（idx・idx2・φ・共有の面はビット一致、ℓ・x は ulp〜1e-4、後段のデモザイク 2 回目と defringe で局所的に増幅。24 枚の表は v59_gpu_resident/stats）（12/23 ビット一致版で置き換え。本節末尾） |
- ぼかしだけを 1 回ずつ GPU に投げる形は、往復と待ちで相殺されて効かなかった（v55、不採用）。
- 時間は別作業の負荷（load 12〜37）の下で、A B 交互の min・中央値。最後に静かな時に現像全体を測り直す。
- 12/22 夜の方針（2 節）で、2278cb4 で CPU に残した log/exp/pow は GPU に移してよくなった。

### 段 1 の GPU 常駐版（12/22 夜、v59_gpu_resident）
- 流れ：start（own_place・share を 1 つのコマンドバッファ、続けて 5×5 の膨張・源・分散を次のコマンドバッファに積む）→ wait_share（Pf を CPU が直接読み idx2・φ を決める）→ take_shared（Ssat・Slab・Pf をコピー無しで CPU の後段へ。持ち主は共有ポインタ）→ wait_var（a と log var を CPU が読んで中央値 v0）→ pyr_fm（a の補正・ピラミッド F・M）→ pyr_k。CPU が待つのはこの 4 回（前は own_place・share×3・variance・ピラミッド 3 回の計 9 回前後）。
- CPU に残したもの：idx2 の走査と φ の取り出し（判定そのもの。Pf はビット一致なので CPU と同じ集合）、ヒストグラムと中央値 v0（double の累積）、ピラミッドの結果からの ℓ・κ・fill3・N1L（double）。
- 判定：idx・idx2・φ・共有の面は log/exp/pow を使わずビット一致。源の「M が lnfl を超える」判定は境界で a≒1e-7 以下なので、取り違えても a の重みへの影響が無視できる（推測の根拠：lnfl＝log(1e-3·smax)、境界では tmv≲4e-3、a＝tmv³）。中央値 v0 の区間は log var の最後の桁で動きうる（実 RAW 5 枚のうち IMGP1299 で ℓ の差が 7.8e-5 まで広がったのがその例と推測。確認はしていない）。
- 差の増幅：x の差は最大 2e-4（24 枚）。その後のデモザイク 2 回目（CPU、触っていない）の判断が割れて V6s が局所的に最大 0.088 変わる（_DSF6748 で確認）。最終出力ではさらに defringe（GPU）が増幅する（IMGP1233 は V1 の差 1e-3 に対し最終 0.2）。24 枚で最終出力の 1/65535 超が計 45.7 万画素（1e-3 超 2194、1e-2 超 116）。方針の合格基準（ごく少数の孤立点）を満たさない画像があるので、本体に入れるかはユーザーの目視後に決める。
- GPU オフ（use_gpu_acceleration=False）は 5 枚とも sha 一致（v49_speed の baseline.json）。
- 共有の面は GPU の共有メモリを CPU の後段（pd_fill・post）がコピー無しで読む（PlaneView、持ち主は共有ポインタ）。処理後は footprint が 43 MB（GPU オフ相当）に戻る。MTLBuffer は手放しても実体が残る（原因未特定）ので、中身は purgeable で明示的に返している。
- 失敗時（Metal 不可・コマンド失敗）は、途中の GPU の結果を捨てて最初から CPU 版で流し直す（GpuFail）。強制失敗で CPU 版とビット一致を確認（一時コードは戻した）。

### 段 1 の log・exp・pow をビット一致に（12/23、v62_cr）
- 目標：段 1 の GPU 版を CPU 版とビット一致にする。CPU の出力は変えない。12/22 夜の「許容差」は取り下げ（2 節の注）。
- 棚卸し（v62_cr/design.md）：GPU の段 1 が使う超越関数は pow(m,4)・log(Q)/4・exp(M)/s と pow(t,3)・log(var) の 5 か所。指数は定数（4・3）、log・exp の入力は ok の画素で M∈(−7,1.5)、t∈[1e-3,1]、var≥1e-12。sqrt は無い。除算は Metal（fastMath 無し）が CPU と一致（32 億組で不一致 0）。
- 方式：GPU は float-float（f32 2 個）で log・exp・x^4・x^3 を計算（`core/highlight_v10l_metal_cr.h`、+ * fma と除算だけ。Metal の組み込み超越関数は使わない）。結果 y=h+l が丸めの中点から 1/32 ulp 以内（約 6%）なら bad として積み、CPU が libm で作り直す。libm の誤差は RN から 0.5+τ ulp 以内（τ の実測最大 0.0139）で、1/32=0.031 は τ の 2.25 倍なので、bad でない要素は libm と必ず一致する。
  - 表（libm と違う入力の一覧）を採らなかった理由：定義域内の不一致が約 310 万点（exp 158 万・pow4 95 万・pow3 53 万・log 790）で、作るのに 19〜35 秒。OS で libm が変われば作り直し。境目付近の再計算は表も構築もキャッシュも要らない。
  - 全定義域の全数検証（デバイス上、v62_cr/crver）：不一致 0。log は正の正規数 21.3 億すべて、exp は |x|≤80 の 22.4 億、pow4 は x∈[2^-19,2^31) の 4.2 億、pow3 は x∈[2^-24,2^42) の 5.5 億。保護範囲の外は bad（CPU の libm）。
  - 画素単位の再計算：pow4 は先に 1 面を作って bad を CPU の powf で上書き。log(Q) は bad の (色, 画素, q) を CPU の logf で上書き。源は exp×3・pow3 のどれかが bad なら M の 3 面を残して画素を積み、CPU が a・u・v を作り直す。分散は log(var) が bad なら b0..b3 を残して CPU が作り直す。リストが容量（N/3）を超えたら GpuFail（CPU 版で流し直す）。
  - 待ちは 4 → 6 回（pow4・share・源・分散・ピラミッド F/M・K）。
- 実行ごとの自己点検：front_gpu_start の先頭で固定の標本 4×2^18 点を GPU と libm で比べ、bad でないのに違う点があれば GpuFail（`libm disagrees ...` と 1 行ログ、CPU の libm 計算に戻る）。費用は約 17 ms（初回はシェーダーのコンパイルで +240 ms）。
- 検証：24 枚の mode3 最終出力・V1・x・ℓ・V6s がビット一致（use_gpu=True で METAL=0 と 1、n_diff=0、GPU の失敗ログ無し、v62_cr/stats）。GPU オフは 5 枚 sha 一致（v62_cr/gpuoff62.json）。テストは許容差をビット一致に戻し、GPU が動かなければ失敗（skip しない）、強制失敗（LIBRAW_ENHANCED_V10L_FRONT_FAIL=段）で CPU 版とビット一致。
- 速度（段 1 の lap、min/中央値、A＝HEAD の CPU の log/exp/pow、B＝12/22 の試作、C＝今回。A B C 交互 3 ラウンド×2 回）：1233 は A 1.93/2.09、B 1.24/1.37、C 1.32/1.42（load 8〜14）。Room は A 2.57/2.61、B 1.46/1.48、C 1.63/1.66（load 4〜7）。C は B より約 0.1〜0.17 秒遅いが A より 31〜37% 速い。GPU 時間は B と同じ（1233 0.8 秒、Room 1.2 秒）。処理後の footprint は 47〜52 MB（A 44、B 40）。bad として CPU で直した要素数（Room）：pow4 259 万、log(Q) 751 万（3 色）、源 752 万、log(var) 206 万。
- 残り：CPU 側と GPU 側で 1 つの関数を共有する案（CPU 出力が変わる）は未実装（ユーザーの承認が要る）。
- 残した指摘（12/23 レビュー）：統計グローバル・wait_* の autoreleasepool（N1）と二重 setup（N5）は、動作に影響せず今回の範囲外なので残した。

### post・pd_fill の疎な sepE と N 全面の CPU 処理の除去（12/23〜24、v65_post_gpu）
- 計測で分かったこと：post の sepE 5 回（delta_bar・lattice・spread×3）は GPU 時間が合計 0.13〜0.22 秒（1233）でも、壁時計は 0.8〜2.3 秒かかっていた。残りは CPU 側の面の作成（N 要素の 0 埋め・書き込み）、毎回の MTLBuffer の確保（3N×2 面、Room で約 1 GB）、結果の全面の読み出し。
- 変更（CPU の出力は不変）：
  - `sepe_sparse_metal`（metal.mm）：面ごとに（位置, 値）の並びだけを渡し、GPU が X を 0 埋め→scatter→ぼかし（これまでと同じ核）→idx2 の位置だけ gather。バッファは使い回し（metal_release_buffers で手放す）。CPU は O(点数)。失敗（強制失敗 LIBRAW_ENHANCED_V10L_POST_FAIL=1 を含む）なら 1 行ログを出して CPU（密な面を作って sep_e）に戻る。
  - post：carrier（c）は全面を作らず 1 点ずつ（carrier_at）、P0 は idx2 の順の [n2,3]（読むのは idx2 だけ）。
  - pd_fill：N1L（smooth_fill_edge）の sepE 2 面も疎な Metal 版。valid・lo・lam の全面をやめ idx2 の順の配列に。案 G の持ち上げの wf も 1 点ずつ。`v10l_pd_fill` に use_metal 引数（既定 False）。
- 新しい数学は無い（log・exp・pow を GPU に足していない。sepE の核は既存でビット一致を確認済み）ので、全数検証の対象は無い。double の log・exp（post のモデル・lattice・shortfall・spread、pd_fill の持ち上げ）は CPU に残した：Metal に double が無く、double の libm と一致する GPU 実装は float-float（約 46bit）では足りず、点ごとに閉じない（spread の入力が隣の点の結果）ため境目の再計算も使えない。これらは n2（idx2、全画素の約 1.7〜2%）点の OpenMP ループで、費用の中心ではない。
- 検証（b958f8c＋3 パッチ）：GPU オフの sha 5 枚が v49_speed/baseline.json と一致。24 枚で use_gpu=True の METAL=0 と 1 が最終出力・V1・x・ℓ・V6s・idx・idx2・δ とも n_diff=0（v65_post_gpu/run24full.out）。
- 速度（A＝b958f8c、C＝+3 パッチ、A C 交互 3 回×（暖機を除く 2 回）、min / 中央値、他のジョブの負荷が大きい）：Room の post 4.65/5.89→3.93/4.77、pd_fill 1.96/2.68→1.15/1.82、sepE の壁時計 2.30/2.54→0.62/0.96。1233 は post 2.41/3.70→2.66/3.99、pd_fill 0.76/1.42→0.73/1.06 で、差は計測のばらつき内（sepE の壁時計は 0.99/1.22→0.38/0.53）。

### post の psync を 1/4 の格子で解く（12/25、v94_approx3・v99_psync_default）
- post の模型の同期除去（psync_model）は、既定で位相の格子を 1/4 にして解く（4×4 の箱の平均 → σ/4 のぼかし → 平均と引き算 → 双一次で戻す）。`LIBRAW_ENHANCED_V10L_PSYNC_FAST=0` で厳密な経路に戻る（未設定と "0" 以外は 1/4）。CPU 版と Metal 版はビット一致（24 枚の V10L デバッグ配列の sha256。最終出力の sha256 は厳密な経路と同じく use_gpu の有無で異なる。v99_psync_default/sha/pre）。
- 厳密との差は 24 枚の最終出力で最大 0.231（_DSF6748、同じ写真で 1e-2 超 216 画素）。自色が実測のサイトの V1 は不変。
- 時間（静かな機械、v95_remeasure の実測）：IMGP1233 は psync 0.61→0.29 秒、現像全体 5.08→4.77 秒。Room は 0.75→0.53 秒、7.60→7.38 秒。
- 現行の基準の sha は `<prototype-dir>/highlight-daily-20261202/adopted/site/v99_psync_default/sha/sha24_gpu1.json`・`sha24_gpu0.json`（24 枚、v81_new_ref/sha と同じキー構成）。v81 と違うキーは P・V1・out だけ（20 枚。残り 4 枚は全キー一致）。`=0` では 24 枚の全キーが GPU・CPU とも v81 と一致する。GPU/CPU の合格条件は V10L のデバッグ配列（out 以外の全キー）の一致で、最終出力（out）は後段の GPU と CPU の違いで経路ごとに別の値になるため、基準を経路ごとに持つ。

### 2 回目のデモザイクと高速化（12/25、0.15.0、v96_speedreview・v98_dirinterp・v102_integrate）
- 厳密な経路は入力が変わったタイルだけをやり直す（Bayer は Metal、X-Trans は CPU。全面の実行とビット一致）。
- X-Trans 3 パスの 2 回目は、既定で 1-pass の差分に自色の細部を足す近似（CPU）。`LIBRAW_ENHANCED_V10L_DEMOSAIC2_FAST=0` で厳密、`=1` で近似 1（値は前後の空白を除いた完全一致。定義は predemosaic_stage1_design_v10l.md 5.12）。
- 現行の基準の sha は `<prototype-dir>/highlight-daily-20261202/adopted/site/v102_integrate/sha/sha24_gpu1.json`・`sha24_gpu0.json`（v99_psync_default と同じキー構成）。`=0` では 24 枚の全キーが v99 と一致し、Bayer は未設定でも v99 と一致する。post-f32 以降、この基準は `LIBRAW_ENHANCED_V10L_POST_F32=0` の時のもの（gpu0 は変わらない）。

### post の点の計算を GPU に（v103_post_f32）
- GPU 設定では案 A の経路（delta_bar の sepE・模型・lattice の P0・案 A の L1 と持ち上げ・明るさ合わせ・下限）を 1 つのコマンドバッファで回す。CPU との同期は psync と合わせて 2 回（以前は sepE ごとに 5 回と psync）。psync は先に済ませる（delta_bar と互いに読まない）。
- CPU が double で計算する所は float-float（約 2^-44、`metal_cr.h` の log・exp の本体）で同じ式・同じ順序。float の所は float。CPU 版（double）は基準として残し、GPU 版との差は丸め程度。
- 二択の判定：l1 の `b==pf` は両側が同じ式なので連続（差があっても出力は丸め程度）。L の `r0>0`・`r0>r1` は float の v と m から決まる shortfall を使い、log の差が 1 ulp の差を保つ精度（float-float）で CPU と同じ向きになる。
- `LIBRAW_ENHANCED_V10L_POST_F32=0`（または `POST_METAL=0`）で CPU の点の計算に戻る。GPU が失敗したら P・V1 に触らず CPU 版で続ける。非 GPU と `lattice_fix=false`・`case_a=false` の経路は CPU のまま。
