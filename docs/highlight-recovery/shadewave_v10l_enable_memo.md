# ShadeWave で V10L を有効にする設計メモ（2026-12-25、読むだけで作成。ShadeWave は未変更）

libraw_enhanced 0.15.1（main 7c5b9c8）時点。行番号はこの時点のもの。事実はコードで確認済み、（推測）と書いたものは未検証。

## 1. 今の状態
- V10L の門は環境変数だけ：`core/libraw_wrapper.cpp:1784` `v10l_gate_open()`（`LIBRAW_ENHANCED_V10L` の先頭が '1' の時だけ）。使う所は 2283（`highlight_mode > 2 && v10l_gate_open()`）。1773 に「採用したらこの確認を外す」TODO。
- 門が閉じていると mode 3〜6 は旧 `recover_highlights`（2384）→ モードごとの段（1498-1523：4 微小コントラスト、5 詳細保持トーンマップ＋微小コントラスト、6 標準トーンマップ＋微小コントラスト）。ShadeWave は今、PV1 も PV2 も旧復元を通っている。
- 門が開いても対象外は旧復元に戻る（1791-1812：3 色 CFA 以外、SuperCCD、X-Trans の Linear、Bayer の DCB・half_size など）。
- ShadeWave の選び方：`config.py:29` `decode_process: "pv1"`、`cores/decode_profile.py:24` `DEFAULT_PROCESS = PV1`。
  - PV1：mode 5、ProPhoto 出力、トーンマップ等はデコーダー内。
  - PV2：mode 3、カメラ RGB、ShadeWave 側でハイライト段（トーンマップ＋微小コントラスト）→ 軸上色収差 → defringe → 行列。
- 本現像と書き出しだけが通る（`imageset.py:384` `_load_raw_process`、`export.py` も同じ）。サムネイル・最初のプレビューは埋め込み JPEG、予備のサムネイルは mode 0 なので影響なし。
- `.pmck` に処理方式は保存されない。`auto_exposure` も保存されず毎回計算（`imageset.py:468-481`）。→ 既定を変えると既存の全編集の見た目が変わる。
- `config.set_config` は設定を丸ごと保存するので、一度設定を変えた利用者の config.json には `"pv1"` が書かれ、既定を変えても効かない（現在の `<photo-dir>/Shade Wave/config.json` には `decode_process` は無い）。
- `imageset.py:424` の `raw.recover_highlights(...)`：`RawImage` にこのメソッドは無い（`_wrapper.recover_highlights` はある）。AI デモザイク（設定 `ai_demosaic`、既定 False）の時だけ通り、AttributeError → 読み込み失敗（推測、コードから）。直しても旧復元で、AI 経路は `preprocess=True` なので V10L は通らない。

## 2. 門の外し方（12/25 夜に改訂）
前提（コーディネーター経由の方針）：PV1・PV2 は旧復元の絵のまま残し、新しい PV3 だけ V10L。読み込みは 2 並行（`file_cache_system.py:279,285`、プロセスまたはスレッド）なので、呼び出しごとに新旧を選べる必要があり、環境変数をその都度切り替える方法は使えない（スレッド経路では競合、プロセス経路でも順序に依存）。libraw で既定オンにするだけ（旧案 A）では PV1・PV2 も変わるので足りない。

| 案 | 内容 | 長所 | 短所 |
|---|---|---|---|
| B1（おすすめ） | postprocess に `highlight_recovery: str = "auto"` を末尾に足す。"v10l"＝V10L、"legacy"＝旧復元、"auto"＝今の環境変数の門（未設定なら旧）。`ProcessingParams` に 1 項目、dict の解釈（`libraw_wrapper.cpp:3907` 付近）、門の条件（2283）を「引数が auto 以外なら引数、auto なら環境変数」に | 呼び出しごとに決まり、スレッド・プロセスとも安全。mode の番号は変えない。libraw の他の利用者は今と同じ（既定 auto）。ShadeWave は PV3 のプロファイルに "v10l"、PV1・PV2 に "legacy" を明示 | 設計書の「新しい引数は作らない」決定（predemosaic_stage1_design_v10l.md:48-66、251）を改める。ShadeWave の PV1 の凍結テスト（`tests/test_decode_profile.py:49-70`）の直し |
| B2 | 新しい mode 番号（例 7〜10＝V10L 版の 3〜6） | 引数を増やさない | `libraw_wrapper.cpp:3545` で `highlight_mode` を LibRaw 本体の `params.highlight`（3〜9 は LibRaw の再構築）にもそのまま渡している。1507-1517・2354-2405・2548・2593 などの `> 2`・`> 3`・`> 5` の比較も全部写し替えが要る。漏れると LibRaw の内部処理や段が変わる危険 |
| C | ShadeWave が環境変数を立てる | .so を変えない | プロファイルごとに切れない（PV1・PV2 も変わる）。不採用 |

戻し方：設定で処理方式を PV1／PV2 に戻す（PV3 だけが V10L なので、これで旧の絵に戻る）。libraw 側の緊急の切り替えとして、環境変数で "v10l" を "legacy" に強制する（例 `LIBRAW_ENHANCED_V10L=0`）を足すかは任意。

## 3. 案 2（PV2 からトーンマップと細部強調を外す）
- 内容：mode 3 で読み込み、ShadeWave 側のハイライト段（`detail_preserving_tonemap`・`enhance_micro_contrast`）を掛けない。出力段の肩（`cores/highlight_shoulder.py`、表示と書き出しで既に掛かっている）に任せる。自動露出だけ、旧トーンマップの曲線（ACES、0.55〜0.90 で効き始め、`site/v33_tm/sw33.py:35-37` の画素ごとの写し）を掛けた写しで計算し、画像には掛けない。PV1 は残す。
- 試作の結果（status）：6 枚で自動露出の差 −0.21〜+0.10 段。0 EV で肩の白（3.07）を超える画素 0.15〜1.93%（今は 0〜0.004%）。mode 4 は mode 3 とほぼ同じ（細部強調はトーンマップで縮んだ所にしか効かない）。
- 形：新しい処理 id `pv3` を足すのがおすすめ（PV2 の重いテストの意味を変えずに済む）。

## 4. 変更箇所（案 B1＋pv3 の場合）
- libraw：`core/accelerator.h:108` の ProcessingParams に項目、`libraw_wrapper.cpp:3907` 付近の解釈、2283 の門と 1773 の TODO、`high_level_api.py:237・405` の引数と dict。テスト（引数 v10l／legacy／auto で門の結果が決まる、auto は今と同じ）。設計書の決定の改訂。版 0.16.0。
- `cores/decode_profile.py`
  - 102-141：DecodeProfile に「自動露出に曲線を使う」フラグ、`pv3` を追加（mode 3、highlight_stage=False、色収差段と行列はそのまま）。
  - 24：`DEFAULT_PROCESS = PV3`。
  - 80・192-212：色収差段の基準 `reference_level` は `_HIGHLIGHT_STAGE_MODE = 5`（ハイライト段を通した飽和値）で求めている。pv3 では mode 3 の値に（プロファイルごとに持つ）。
  - 75：`edge_reference = 2.169` は「ハイライト段の後の入力」の中央値。pv3 で測り直す要否を確認。
- `imageset.py`
  - 468-476：pv3 の時は曲線を掛けた写しで Ev を計算。
  - 422-424：`recover_highlights` の呼び先（同じ変更で直すか別件か）。
- `config.py:24-29`：既定を `"pv3"` に。
- 既存の編集（12/26 ユーザー決定「全部新方式に切り替える」）：`.pmck` に処理 id は保存しない。既存の編集もすべて PV3 で表示する（見た目は変わる）。`.pmck` は書き換えない。
- config.json の 1 回だけの移行：保存済みの `decode_process` が `"pv1"`・`"pv2"` でも新方式になるよう、移行済みの印（例 `decode_process_migrated: 1`）が無い config で値を `"pv3"` に置き換え、印を書く。移行前の config.json は同じフォルダに退避（例 `config.json.pre_pv3`、既にあれば上書きしない）。移行後に利用者が PV1／PV2 を選んだ場合は印があるので尊重する。`"pv2"` も同じく移行の対象（12/26 コーディネーター経由で確定）。
- PV1・PV2 は設定で戻せるよう旧復元のまま残す（B1 で "legacy" を明示）。

## 5. 現像時間・メモリ（status の実測、M1 16GB、GPU あり）
- 静かな時の実測（0.15.0、postprocess、3 回）：1233 4.39 秒・Room 6.11・6748 6.63。旧復元 1.90・3.42・3.39（12/25 朝 v95 の中央値）。差は +2.5〜3.2 秒、約 1.8〜2.3 倍。0.15.1（post の GPU 化）で混雑下の相対比較 −0.04〜−0.59 秒、静かな時の測り直しは未実施。
- メモリ（12/23）：Metal ピーク 1233 +0.8GB、Room +1.4GB。読み込みプールは 2 並行（`file_cache_system.py:279,285`）。
- GPU なしの最新の実測は無い（12/23 で 1233 20.2 秒、Room 40.2 秒）。
- 2 枚同時（12/26、v111、混雑下）：40MP 2 枚同時は PV1 でもスワップ。PV3 は圧縮量が約 2 倍、時間 1.6〜1.9 倍。単独では PV3 のフットプリントが PV1 より +1.2〜1.3GB。
- 方針案（コーディネーター）：PV3 の時は読み込みプールを 1 にする（1 枚ずつ）。順に読む場合と同時の場合の合計時間比較は v113 で測定中。

## 6. テスト計画
- 既存の直し：`tests/test_decode_profile.py`（49-111：PV1 凍結、PV2 との差 6 キー、既定 PV1）、`tests/_decode_baseline_helper.py`、`tests/test_chroma_reference.py:235-281`、重い `test_decode_pv2_library.py`（pv3 を足すなら変えない）。libraw の門のテスト 2 本。
- 追加：pv3 の引数の凍結／pv3 でハイライト段を呼ばない／自動露出の曲線（純関数、0.55 以下は恒等、0.90 以上は ACES 比、連続、画像は不変）／色収差段の基準がプロファイルと一致／実 RAW で V10L のログが出る・対象外は旧に戻る（重い）／設定の互換（pv1 あり・無し・不正）／戻し方で旧の sha と一致。

## 7. ユーザーに決めてもらう点（12/26 までに決まったものは §8）
1. 門の外し方：B1（postprocess の引数 highlight_recovery、設計書の決定の改訂）でよいか。
2.（方針済み）PV1・PV2 は旧復元のまま、PV3 を足す。
3. PV3 を新規の既定にするか。
4.（決定 12/26）既存の編集も全部 PV3 に切り替える。.pmck への処理 id 保存は作らない。config.json は 1 回だけ移行（§4）。
5. 肩の白を超える画素 0.15〜1.93%、自動露出の差 −0.21〜+0.10 段を受け入れるか。
6. 色収差段の基準（mode・edge_reference）を pv3 用に合わせ直してよいか。
7. 現像時間 +3〜5 秒・メモリ +0.8〜1.4GB を、2 並行の本現像で許すか（プール 1 にするか）。
8. 戻し方の形（設定フラグ／環境変数／プロファイル）。
9. AI デモザイク経路の `recover_highlights` を同じ変更で直すか。
10. 進め方：status の方針（ShadeWave の変更は試作を見せてから）どおり、比較ページ → 実装 → テスト。

## 8. 決定と実装範囲（2026-12-26、ユーザーのカード「実装に進む」「直す」とコーディネーター経由の方針）
- 門は B1：postprocess の引数 `highlight_recovery`（"auto"／"v10l"／"legacy"、既定 "auto"＝今の環境変数の門）。設計書の「新しい引数は作らない」を改める。版 0.16.0。
- libraw に取り込むもの：shader-path（80462ba、シェーダーを .so の場所から探す）、defringe-alias（929498b、単独の defringe も in-place）、dt-edgefix（d1b7d9e）を**既定の動作に**（環境変数の切り替えは外す。PV1・PV2 の縁の帯が消え、自動露出も写真によって変わる。ユーザー承認済み）。
- ShadeWave（別ブランチ）：
  - `pv3` を追加して既定に（mode 3、`highlight_recovery="v10l"`、ShadeWave 側のハイライト段＝トーンマップ・微小コントラストなし、色収差段と行列はそのまま）。PV1・PV2 は `highlight_recovery="legacy"` を明示して旧復元のまま。
  - 色収差段の基準 `reference_level` は pv3 では `highlight_stage_saturation_level(3)`（比較ページの再現と同じ）。`edge_reference` は今の値のまま（測り直しは別件）。
  - 自動露出：pv3 は旧トーンマップ曲線の写し（`site/v33_tm/sw33.py:35-37`、比較ページの `proxy_curve`）を掛けた写しで今の式（normalize_image → calc_ev_from_image → ×0.75）。**定数は足さない**。孤立画素の処理は入れない（ユーザー確認前）。
  - pv3 のときは読み込みを 1 枚ずつ（プール 1）。
  - config.json の 1 回だけの移行（§4）。移行の試験は一時コピーの config で行い、利用者の実際の config.json には触らない（動作確認後にコーディネーターから合図）。`.pmck` は書き換えない。
  - `imageset.py:424` の存在しない `raw.recover_highlights` の呼び出しを直す（AI デモザイク経路）。
  - 改良トーンマップ（output_tonemap）は入れない。
- 手順：libraw の統合ブランチ → 24 枚回帰（変わるのは mode 5/6 の旧トーンマップを通る絵だけのはず、基準を置き直すなら理由を記録）と全テスト → ShadeWave のブランチで実装とテスト → レビュー → 報告。.so の置き換えと ShadeWave の普段のブランチへのマージは、報告の後。push しない。

## 9. 方針変更（2026-12-26 00:30、ユーザー「いいよ、全部改善してるから。むしろPV1,2は削除してもいいぐらい」）
§8 のうち次を改める。
- PV1・PV2 は ShadeWave から削除し、PV3 だけにする。PV1・PV2 の選択肢、専用の分岐、画像へのトーンマップ・微小コントラストの適用、使われなくなったコードを消す（別ブランチ、段階ごとのコミット、git の履歴から戻せる形）。消す前に参照を /usr/bin/grep で確認。
- `highlight_recovery` 引数は追加しない。V10L の門の環境変数 `LIBRAW_ENHANCED_V10L=1` の条件を外して既定で有効に（使えない写真は今ある逃げ道で旧 recover_highlights）。mode 0/1 は現状のまま（12/18 の決定を維持）。
- libraw の mode 5/6 と旧復元のコードは残す。縁の修正（dt-edgefix）は既定の動作として入れる。shader-path・defringe-alias も入れる。
- 自動露出：旧トーンマップの曲線を計算に使う部分は残す（PV3 の露出の値が変わらないことを確認）。孤立画素の処理は入れない。
- config・.pmck に pv1/pv2 と記録されていても、読むときに PV3 として扱う。ファイルは書き換えないので config.json の移行処理は不要。.pmck の編集内容（露出などの値）が失われないことをテストで確認。
- pv3 のときの 1 枚ずつ読み込み、`imageset.py:424` の AI デモザイク経路の修正は §8 のとおり。
- .so の置き換えと普段使いのブランチへのマージは、結果をコーディネーターに報告してから。push しない。
