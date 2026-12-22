# V10L（PD）と現像の GPU（Metal）化 設計（草案 12/22）

状態：実装中（7 節）。ユーザー決定（12/22）：GPU 化まで進め（10:39）、その後に近似も試す（12:13）。目標は 1233 で 4〜5 秒、Room で 7〜9 秒（1 秒未満は届かない）。方針（12/22 夜）：見た目が最適なことが最重要で、GPU 版のビット一致は不要。CPU 版（GPU を使わない時）の出力は変えない。

## 1. 現状（実測、HEAD 66b80b4、load 5〜12 の背景負荷あり）
出典：~/Prototype/highlight-daily-20261202/adopted/site/v51_gpu/notes51.md・bench51.json。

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
2. **GPU 経路の基準は許容差。** Metal に double は無く、exp・log・pow は libm と最後の桁が一致しない（全 float 入力の網羅比較で logf 約 1230 万／21.4 億、expf 約 7000 万／22.4 億が不一致。v57_gpu_stage1/tx*.log）。ビット一致は求めない。合格：24 枚の mode3 最終出力で CPU 版との差が 1/65535 程度に収まり、それを超える画素はごく少数の孤立点で、4 倍・8 倍、−2／−4 EV で見えないこと。しきい値で丸め差が増幅される所（飽和判定・門・分岐・中央値・max(V,m)）は特に確かめ、増幅が出る所は CPU と同じ判定にする。これを超える差は近似と同じ扱い（比較ビューアーでユーザーに見せ、承認後に入れる）。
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

## 6. 試作：stage1 の pyramid F/K/M（~/Prototype/highlight-daily-20261202/adopted/site/v52_metal_pyr/）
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
- ぼかしだけを 1 回ずつ GPU に投げる形は、往復と待ちで相殺されて効かなかった（v55、不採用）。
- 時間は別作業の負荷（load 12〜37）の下で、A B 交互の min・中央値。最後に静かな時に現像全体を測り直す。
- 12/22 夜の方針（2 節）で、2278cb4 で CPU に残した log/exp/pow は GPU に移してよくなった。
