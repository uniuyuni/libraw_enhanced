# V10L（PD）と現像の GPU（Metal）化 設計（草案 12/22）

状態：草案。pyramid の試作済み（6 節）。ユーザー決定（12/22）：GPU 化まで進める。目標は現像全体（imread〜postprocess）で 1 枚 1 秒未満。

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
2. **GPU 経路の基準は許容差。** Metal に double は無く、exp・log・pow は libm と最後の桁が一致しないため、ビット一致は求めない。許容差（案）：mode3 出力で |差| ≤ 1/65535 の画素が 99.99% 以上、最大差は比較ビューアーで目視して承認（見た目に関わる差はユーザー承認後に既定へ）。
3. **double が要る所は CPU に残す。** idx2 の点ごとの double 演算（fill3・pd_lift・post_model・L1 の 3 パス）、ヒストグラムの double 累積、中央値、直線当てはめ。点数が少ないので OpenMP で十分。
4. **面の計算を GPU に。** pyramid F/K/M、sepE・blur_s2・ガウス（psync）、own_place・source・variance の画素処理、N1L、デモザイク（2 回）、軸上色収差・defringe。
5. **データはユニファイドメモリで共有。** V10L の面を `AlignedFloatVec`（ページ整列）にし、`newBufferWithBytesNoCopy` でコピー無し。GPU 段を続けて 1 つのコマンドバッファに積み、CPU 段との境目でだけ同期する。
6. **疎な処理。** Room は idx2 が 1.7%（64 画素タイルの 9.3%）。GPU でも CPU でも、idx2 を含むタイルだけ計算する（psync の need マスクと同じ考え）。

## 3. 段の順番（GPU 経路）
imread（CPU）→ 準備・WB（GPU）→ prepare：ヒストグラムの数え上げ（GPU、整数）＋ピーク・中央値（CPU）→ デモザイク 1 回目（GPU）→ LCA 推定（CPU、要調査）→ stage1：面（GPU）／点（CPU）→ pd_fill：面（GPU）／点（CPU）→ demosaic2（GPU）→ post：psync_model・sepE（GPU）／点（CPU）→ LCA 適用・軸上色収差・defringe（GPU）→ 出力。

## 4. 検証
- 段ごと：GPU 段の出力を CPU 版の同じ段と比べる（最大絶対・相対差、1/65535 超の割合）。テストは小さい合成入力で、Metal が無い環境では skip。
- 全体：24 枚の mode3 出力を CPU 版と比べ、上の許容差。差の大きい所を比較ビューアーで目視。
- CPU 版：既存の Python 参照とのビット一致テストをそのまま維持。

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
