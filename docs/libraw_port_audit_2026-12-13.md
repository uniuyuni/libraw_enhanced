# LibRaw 移植監査（2026-12-13）

対象: `/Users/uniuyuni/LibraryProjects/libraw_enhanced`（main, 3bb0eb1）の C++ 移植と Python API。
目的: LibRaw `dcraw_process` / rawpy `postprocess` と「意図せず」食い違っている箇所の洗い出し。コードは変更していない。

## 0. 前提と検証方法

| 項目 | 内容 |
|---|---|
| リンクしている LibRaw | `_core.cpython-311-darwin.so` は `@rpath/libraw.26.dylib` を参照。LibRaw 0.22（master スナップショット、`LIBRAW_SHLIB_CURRENT 26`） |
| 参照した LibRaw ソース | このリポジトリには `external/LibRaw-master` も `.pixi/libraw-install` も無い。同じ版のソースが `~/PythonProjects/ShadeWave/external/libraw_enhanced/external/LibRaw-master` にあり、それを読んだ（以下 `LibRaw:` はこのツリーの相対パス） |
| 実行確認 | このリポジトリの `.so`（2026-06-14 ビルド）を、`DYLD_LIBRARY_PATH` で上記 ShadeWave 側の `libraw.26.dylib` に向けて CPU のみで実行。**そのままでは import できない**（`libraw.26.dylib` が見つからない）。`use_gpu_acceleration=False`、デモザイクは Linear |
| 使った画像 | `tests/fixtures/X-T4 Sakura.RAF`、`tests/fixtures/temp/` の A6000 ARW、D3 NEF、IQ4 IIQ、M11 DNG、GR IIIx DNG、A1 DNG、GFX 50S RAF、OM-3 ORF、5DS CR2、Z5II NEF、X2D 3FR |
| やっていないこと | ビルド、Metal 経路の実行、rawpy との出力の突き合わせ（数値比較）、縦位置画像での回転確認、`test-fast` / `test-full` |
| 確度の表記 | **実行**＝実行で確認、**コード**＝コードを読んで確認、**推定**＝コードからの推定で未実行 |

補足: ShadeWave 側の作業コピー（ブランチ `claude/project-thread-88mmiy`、HEAD 4dec4f1）でも、1・5・6・7・8 番の該当コードは同じ形で残っている（grep で確認、他は未確認）。

## 1. 処理順の比較

| # | LibRaw `dcraw_process`（`LibRaw:src/postprocessing/dcraw_process.cpp`） | こちら（`core/libraw_wrapper.cpp` `process_raw_to_rgb`） | 差 |
|---|---|---|---|
| 1 | `raw2image_ex(subtract_inline)` :47（黒引きとデータ最大値の計測を同時に行う） | `convert_raw_to_image` :1893（コピーのみ） | 黒引きは次段。`sizes` / `idata` を元に戻さない |
| 2 | `remove_zeroes` / `bad_pixels` / `subtract(dark_frame)` :55-71 | `remove_zeroes` のみ :1499-1501 | bad_pixels、dark_frame は未実装 |
| 3 | `adjust_bl` + `subtract_black_internal` :83-87 | `adjust_bl` + `apply_black_level_correction` :1521-1524 | 同等。ただし `data_maximum` を測らない |
| 4 | `adjust_maximum` :89-90（黒引き後・WB 前の整数値） | ここでは呼ばない（:1527 はコメントアウト） | **WB 後に移動**（下の 8） |
| 5 | `user_sat` :92-93 | :1594 | 位置が後ろ |
| 6 | `green_matching`（`O.green_matching && !O.half_size` のときだけ）:110-113 | 無条件 :1537 | **既定 0 なのに常に実行** |
| 7 | `scale_colors`（WB 係数、65535/maximum への拡大、クリップ、ウェーブレット、色収差）:118-122 | `scale_colors`（係数のみ）:1549 → `apply_white_balance` :1576 | クリップなし、ウェーブレットなし |
| 8 | — | `adjust_maximum`（WB 後の float）:1589 | **単位が混ざる** |
| 9 | `pre_interpolate` :127 | :1601 | half_size の意味が違う |
| 10 | `exp_bef` :140-145 | なし | exp_shift 未実装 |
| 11 | `fbdd` → デモザイク :168-200 | `demosaic_compute` :1652 | fbdd なし。アルゴリズム対応が違う |
| 12 | `mix_green`、`median_filter` :204-217 | なし | 未実装 |
| 13 | `blend_highlights`（2）/`recover_highlights`（3 以上）:219-229 | 独自 `recover_highlights`（3 以上）:1692 | 0・1・2 は同じ結果 |
| 14 | `fuji_rotate` :231 | :1724 | 同等 |
| 15 | `convert_to_rgb`（`rgb_cam`、ヒストグラム）:254 | CA 補正・defringe の後に `convert_color_space` :1849 | 行列の作り方が別物 |
| 16 | `stretch` :260 | なし | 未実装 |
| 17 | 出力時にガンマ、自動明るさ、回転（`LibRaw:src/postprocessing/mem_image.cpp:277`） | `gamma_correct` :1857、整数出力のみ 0〜1 に切る :1866 | 自動明るさ・回転なし |

## 2. 誤りと見られるもの（影響の大きい順）

| 順 | 問題 | 場所 | LibRaw / rawpy の動作 | こちらの動作 | 影響 | 確度 | 直し方の案 |
|---|---|---|---|---|---|---|---|
| 1 | **色変換行列が無彩色を保たない** | `core/camera_matrices.cpp:132-137`（`xyz_rgb` を単位行列に差し替え）、`:261-268`（「D50 から」の白色点変換） | `cam_xyz_coeff` は `cam_xyz × xyz_rgb(sRGB, D65)` の各行を和 1 に正規化してから逆行列を取る。カメラ空間の (1,1,1) は必ず sRGB の (1,1,1) になる（`LibRaw:src/utils/utils_dcraw.cpp:282`、`postprocessing_utils_dcrdefs.cpp:21`） | XYZ のまま行を正規化するので、カメラの (1,1,1) が XYZ (1,1,1)（等エネルギー白）になる。それを D50 とみなして D65 へ変換し sRGB 行列を掛ける | 実測で、WB 済みの無彩色 (1,1,1) が sRGB **(1.026, 0.971, 1.249)**、XYZ (0.996, 1.003, 1.322)、AdobeRGB (1.010, 0.971, 1.237)、ProPhoto (1.039, 0.984, 1.212) になる（X-T4、A6000 で同値）。全出力が青〜マゼンタ寄り。白飛び部も白にならない | **実行** | LibRaw が開いた時点で持つ `imgdata.color.rgb_cam` と `out_rgb` の表をそのまま使う。独自経路を残すなら白を D65（または D50）に正規化する |
| 2 | **既定の Clip（0）で RAW 段のクリップをしない** | `core/libraw_wrapper.cpp:836`（常に最小係数で割る）、`:1692`（3 以上だけ処理）、`:1866`（整数出力だけ最後に切る） | `highlight==0` のとき WB 後に 65535 で切る。飽和部は 3 色とも上限で白になる（`postprocessing_utils_dcrdefs.cpp:207-210`、`postprocessing_utils.cpp:144-190`） | WB 後も切らず、色変換とガンマの後に成分ごとに 0〜1 へ切るだけ | X-T4 の G 飽和画素 1,439 個で、カメラ RGB 平均 (1.10, 1.00, 1.15)、8 bit sRGB 平均 (251, 242, 253)。3 色とも 255 は 1.8%、80% は G<250。**白飛びがピンク〜マゼンタになる** | **実行** | モード 0 では WB 後・デモザイク前に全チャンネルを 1.0（＝飽和）で切る。float 出力で超白を残したいならモードを分ける |
| 3 | **`adjust_maximum` を WB 後の値で行っている** | `:1012-1091`、呼び出し `:1586-1596`、しきい値 `:1665` | 黒引き後・WB 前の整数データの最大値 `data_maximum` と `maximum` を比べる（`LibRaw:src/utils/utils_libraw.cpp:450-463`、計測は `subtract_black.cpp:68,83`、`raw2image.cpp:556`） | WB 係数を掛けた float の最大値と、係数なしの `maximum` を比べる。X-T4 のログ: `maximum 15362`、`data_maximum 30046.6`（＝B の 15302 × 1.9636） | (a) 飽和がある写真では常に「調整なし」。(b) 飽和がなく、R×係数や B×係数が 0.75〜1.0×maximum に入ると白レベルを誤って下げ、全体が明るくなる。(c) `threshold = maximum / data_maximum` が WB と絵柄で変わる（X-T4 で 0.511）。ハイライト復元の候補判定 `:1178` がこの値に依存 | **コード**＋ログ | 黒引きの中でチャンネル別に最大値を測り、WB の前に LibRaw と同じ式で判定する。飽和しきい値は「チャンネル別の飽和値 × そのチャンネルの係数」で持つ |
| 4 | 3 の走査が X-Trans で Bayer 用の色判定を使う | `:1053`（`fcol_bayer(row, col, filters)`、`filters=9`） | — | 8 行に 7 行は全画素で R チャンネル、残り 1 行は G/B を 1 画素おきに読む。ネイティブでない位置は 0 | X-Trans では G と B の最大値をほとんど見ていない。3 の誤差が増える | **コード** | `cfa_channel_at`（`:593`）を使う |
| 5 | **green matching が常に走る** | 定義 `:498-587`、呼び出し `:1537` | 既定 `green_matching = 0`（`LibRaw:src/utils/init_close_utils.cpp:92`）。`O.green_matching && !O.half_size` のときだけ（`dcraw_process.cpp:110`）。G2 の位置は `FC()==3` で探す。上限は 0xffff（`postprocessing_utils_dcrdefs.cpp:260-311`） | スイッチなし。G2 を (1,0) に固定（`:520-521`）。`maximum` で切る（`:578`）。half_size でも実行。飽和判定 `< maximum*0.95` は黒引き前の `maximum` と黒引き後の値を比べている（`:573`） | A6000 で G2 約 600 万個のうち 200〜300 万個を書き換え（half_size でも 35 万個）。黒レベルが大きい機種（例: 14 bit で黒 1021 なら飽和値は 0.9377×maximum）では飽和した G2 も「飽和していない」と判定され、最大 ±1% ほど動く。**デモザイク前の飽和サイト判定を壊す**。確認した 10 機種はすべて `filters=0xb4b4b4b4` で (1,0) が当たり。GRBG/GBRG の配置では何も起きない（機種で挙動が変わる） | **実行**（件数）＋**コード** | 既定で無効にし、パラメータを足すなら LibRaw と同じ条件（half_size では実行しない、`FC==3` で位置決め、0xffff 上限）にする |
| 6 | **`user_wb` が届かず、既定値がデイライト WB を消す** | `libraw_enhanced/high_level_api.py:424-426`（`user_wb_0..3` で送る）、`core/libraw_wrapper.cpp:2944-3052`（受け取るキーが無い）、`core/accelerator.h:103`（既定 {1,1,1,1}）、`:2756-2759`、`:617` | `user_mul[0]` が 0 なら使わない。`use_camera_wb=False` かつ `use_auto_wb=False` ではデイライト用の `pre_mul` を使う（`postprocessing_utils_dcrdefs.cpp:121-122`） | `user_mul` に常に 1 が入るので `pre_mul=(1,1,1,1)` で上書き。`user_wb` の指定値は捨てられる | `user_wb=(3,1,1,1)` の出力が既定と完全一致。`use_camera_wb=False` では WB が (1,1,1,1)（緑かぶり、平均 R/G/B = 0.289/0.364/0.219） | **実行** | 既定を {0,0,0,0} にし、`user_wb_*` を受け取る。`process()` の「未初期化」判定（`:2597-2605`、`user_wb` が全部 0 だと全パラメータを既定に戻す）は別の旗に替える |
| 7 | **傾き付きの独自ガンマが壊れている** | `core/cpu_accelerator.cpp:2990-2994`、`core/metal/gamma_correct.metal:47-54`、分岐 `core/accelerator.cpp:341-353` | `gamma_curve` は直線部とべき乗部が連続につながる（`LibRaw:src/utils/curves.cpp:92`）。rawpy の既定は (2.222, 4.5) | CPU: `v < 1/s` なら `v*s`、それ以外は `v^(1/p)`。(2.222, 4.5) では 0.222 まで直線で 1.0 に達し、そこで 0.51 に落ちる。GPU は別の式 | 実測（sRGB、`gamma=(2.222,4.5)`）: 線形 0.11→0.49、0.20→**0.90**、0.24→**0.53**、0.47→0.71。**階調が逆転する**。rawpy の既定値をそのまま渡すと起きる。CPU と GPU でも結果が違う | **実行**（CPU）、GPU は**コード** | LibRaw の `gamma_curve` と同じ係数計算に置き換え、CPU と Metal で同じ式にする |
| 8 | **Rec2020 出力が不定値** | `core/camera_matrices.cpp:268`（`output_color_space < 8` のときだけ行列を埋める。Rec2020 は 8） | — | 白色点変換後の行列が未初期化のまま使われる | 実測: 無彩色 (1,1,1) が (−0.81, −0.59, 2.37)（X-T4）、(−0.75, 0.61, 1.64)（A6000）。行列の 1 列が 0 | **実行** | 条件を `<= 8` にし、配列を初期化する（1 の修正に含められる） |
| 9 | **Phase One / Leaf 用の独自コピーが画像を壊す** | `:2246-2335`、`:2497-2523` | 特別扱いは無い。通常の `copy_bayer` を使う（`LibRaw:src/preprocessing/raw2image.cpp`） | メーカー名に "Phase One" / "Leaf" があると、`raw_image[i]` を余白と行ピッチを無視して読み、色を `((row&1)<<1)\|(col&1)` で決める | IQ4 150MP で B チャンネルが全面 0、奇数行が全面 0。Kodak は LibRaw の表記が "Kodak" なので偶然通らない | **実行**（IQ4） | 特別扱いと `get_*_color` を削除して通常経路に通す |
| 10 | **ファイル内の色行列を使わない** | `:1608-1615`、`:1840-1846`、`core/camera_matrices.cpp:60-118` | `rgb_cam` は DNG の埋め込み行列やメーカーノートの行列を反映済み（`use_camera_matrix=1` が既定、`init_close_utils.cpp:70`） | メーカー名と機種名で `adobe_coeff` の表を引くだけ。無ければ単位行列 | Leica M11 DNG、OM-3、Z5II、X2D 100C で「表に無い → 単位行列」。色変換なしで出力される（M11 は DNG に行列がある） | **実行**（ログ） | 1 と同じく `imgdata.color.rgb_cam` を使う |
| 11 | **回転（EXIF の向き）を適用しない** | `user_flip` は `:2742` で設定するだけ。回転の処理はどこにも無い | 出力時に `sizes.flip` / `user_flip` で回転（`mem_image.cpp`、`init_close_utils.cpp:71` 既定 −1＝自動） | 常にセンサーの向きのまま | 縦位置の写真が横向きで出る。rawpy と形状（H, W）が逆になる | **コード**（縦位置での実行は未実施） | 出力直前に回転を入れる。互換性に影響するので要確認 |
| 12 | **パラメータが次の呼び出しに残る** | `:2785-2807`（`no_auto_scale`、`user_black`、`user_sat`、`bad_pixels` は「指定があるときだけ」書く） | rawpy は毎回すべての値を設定し直す | 一度指定すると、同じオブジェクトでは既定に戻らない。`bad_pixels` は呼び出し側の一時オブジェクトの文字列を指したまま | `user_sat=4000` の後に引数なしで呼ぶと、出力が `user_sat=4000` と完全一致 | **実行**（user_sat） | 毎回無条件に代入する（−1 や 0 も書く）。`bad_pixels` は `current_params` 側の文字列を指す |
| 13 | AMaZE の飽和点が正規化と合っていない | `core/cpu_accelerator.cpp:1198-1204`、呼び出し `core/libraw_wrapper.cpp:1652-1654` | （RawTherapee 由来）最大係数で正規化したデータに対し `clip_pt = 1/initialGain`、`initialGain = 最大係数/最小係数`（G を含む） | データは最小係数で正規化（G の飽和＝1.0）。`initialGain` は `cam_mul` の R と B だけの比。実際に使った WB（自動、手動）とも無関係 | A6000（2.5, 1, 1.8）で `clip_pt=0.72`、電球光のような WB ではさらに低い。飽和の手前の明るい領域が飽和扱いの補間に切り替わり、解像と色が落ちる。X-T 系は R と B の係数が近く偶然 1 に近い（ただし X-Trans は別経路） | **推定** | このパイプラインの正規化では `clip_pt = 1.0`（G の飽和）とし、実際に掛けた係数を渡す |
| 14 | 自動 WB が LibRaw と別物 | `:636-667`、`:843-846` | 8×8 ブロック単位で、`maximum−25` を超える画素を含むブロックを除いて平均（`postprocessing_utils_dcrdefs.cpp:123-160`）。その後に最小係数で正規化 | 全画素の単純平均（飽和画素を含む）。正規化しない | 白飛びが多い写真で色がずれる。R や B の平均が G より大きいと係数が 1 未満になり、飽和部が 1.0 に届かない | **コード** | LibRaw のブロック平均に合わせ、正規化を共通にする |
| 15 | 受け付けるが何も起きないパラメータ | `core/accelerator.h:83-177` にあるが使われない | それぞれ LibRaw で実装されている | `bright`、`no_auto_bright`、`auto_bright_thr`、`exp_shift`、`exp_preserve_highlights`、`noise_thr`、`fbdd_noise_reduction`、`median_filter_passes`、`four_color_rgb`、`dcb_iterations`、`dcb_enhance`、`bad_pixels_path`、`highlight_mode=1,2` | `bright=2, exp_shift=2` の出力が既定と完全一致。`Blend` が `Clip` と完全一致 | **実行**（bright、exp_shift、Blend）、他は**コード** | 実装するか、指定されたら例外か警告を出す。docstring から外す |
| 16 | デモザイクの指定が黙って置き換わる | `core/accelerator.cpp:99-128` | `user_qual` 0〜4、11、12 を選べる（`dcraw_process.cpp:175-200`）。rawpy の既定は AHD | Bayer は Linear / DCB / AAHD / AMaZE 以外すべて AMaZE（「Unknown algorithm」と表示）。X-Trans は Linear 以外すべて 3 パス。API の既定は `VNG` だが実際は AMaZE | 名前と中身が違う。DCB は反復回数と強調の指定が渡らない（`core/accelerator.cpp:120`） | **コード** | 既定を `AMaZE` と明記し、未対応の値はエラーにする |
| 17 | `half_size` が LibRaw の半分サイズと別物 | `:2394-2490`（2×2 を 1 画素へ書く）、`core/cpu_accelerator.cpp:2826-2850`（1 色だけ取る）、`:59-81` | 2×2 を 1 画素の RGB にまとめ、補間しない（`raw2image.cpp:53`、`LibRaw:src/demosaic/misc_demosaic.cpp:28,84-96`） | 2×2 のうち 1 サイトだけを取った半解像度のモザイクを作り、もう一度デモザイクする。X-Trans 用の穴埋め条件が逆（`core/cpu_accelerator.cpp:69`、LibRaw は「R も B も 0 の位置」を探す） | 実測: 半分サイズは全解像度の 2×2 平均と平均 4〜7% ずれ、平均輝度も +2〜+11% 高い。X-Trans では `preprocess=True` の出力の 11% の画素に複数チャンネルの値が入る。受光サイトの 3/4 を捨てるのでノイズと偽色が増える | **実行** | LibRaw と同じく 2×2 から直接 RGB を作る（G は平均）。変更は見た目が変わるので要確認 |
| 18 | `chromatic_aberration` の旧経路 | `:885-939` | half 相当の疎でない面に対して拡大縮小（`postprocessing_utils_dcrdefs.cpp:222-252`、`raw2image.cpp:53` で shrink） | 3/4 が 0 のモザイク面を双線形で再標本化 | 値が 0 と混ざり R/B が暗くまだらになる。コード内コメントが既知の不具合として記載 | **コード** | 引数を廃止するか、新しい `lateral_ca_correction` に振り向ける |
| 19 | モザイクでない RAW（sRAW、線形 DNG、Foveon） | `:2148-2244` | `color4_image` / `color3_image` を行ピッチと余白込みでコピーし、補間を飛ばす（`raw2image.cpp:501-535`、`dcraw_process.cpp:151`） | ピッチと余白を無視してコピーし、その後も Bayer 前提で進む（`filters=0` だと全画素を R と判定） | 正しく現像できない見込み。dp quattro X3F は開く段階で失敗（−2）したため未確認 | **推定** | 対応しないなら開いた時点で明示的にエラーにする |
| 20 | `get_threshold()` が直前の現像に依存 | `:3095-3106` | — | 現像前は 1.0、現像後は 3 の「WB 後の最大値」で割った値 | 単体の `recover_highlights` / `enhance_micro_contrast` の既定しきい値が呼ぶ順序で変わる | **コード** | 3 の修正後の値を返す |
| 21 | 状態を元に戻さない | `:2111-2120`（`color` だけ復元）、`ioparams.shrink` を設定しない | `raw2image_start` は `color`、`sizes`、`idata`、内部出力パラメータをすべて復元する（`raw2image.cpp:18-60`） | `sizes` と `idata.filters` はクロップで書き換えたまま。`remove_zeroes`（`:152`）と Fuji 回転（`:1725`）は古い `shrink` を読む | クロップを使うと 2 回目以降がずれる（Python からは現状クロップを指定できない）。half_size と Fuji ハニカムの組み合わせで位置がずれる見込み | **コード** | LibRaw と同じ 4 つを復元し、`shrink` を設定する |
| 22 | `stretch`（画素の縦横比）が無い | — | `pixel_aspect != 1` の機種で引き伸ばす（`LibRaw:src/postprocessing/aspect_ratio.cpp:70`） | 何もしない | 古い一部機種で縦横比が狂う | **コード** | 必要なら移植 |
| 23 | green matching の件数表示が毎回違う | `:579`（並列ループ内の `++`） | — | 同じ入力で 2,247,048 と 3,199,538（A6000） | 表示だけ。画素値には影響しない | **実行** | `reduction(+:processed_pixels)` |

## 3. 意図的と見られる差（誤りとは扱わない）

| 差 | 場所 | LibRaw / rawpy | こちら | 備考 |
|---|---|---|---|---|
| float パイプラインで超白を残す | `:836`、`:1864-1876` | 16 bit 整数、65535 で頭打ち | 最小係数で正規化（G の飽和＝1.0）、float32 出力は切らない | 設計として妥当。ただしモード 0 の整数出力は 2 の問題になる |
| 自動明るさ補正が無い | — | `no_auto_bright=False` が既定で、上位 1% が飛ぶまで明るくする | 常に補正なし（`no_auto_bright=True` 相当） | 引数は受け付けるので 15 の対象 |
| 既定ガンマが色空間ごとの曲線 | `core/accelerator.cpp:341-353`、`core/cpu_accelerator.cpp:2919-2968` | 既定 (2.222, 4.5) を全色空間に適用 | `gamma=(0,0)` のとき sRGB/P3 は sRGB 曲線、AdobeRGB/WideGamut は 2.222、ProPhoto は 1.8、Rec2020 は BT.2020。Raw/XYZ/ACEScg は指定に関係なく常に線形。(1,1) は線形 | rawpy は XYZ や raw にもガンマを掛ける点が違う |
| 既定値 | `high_level_api.py:155-230` | `use_camera_wb=False`、`output_bps=8`、AHD | `use_camera_wb=True`、`output_bps=16`、実質 AMaZE / X-Trans 3 パス | 16 の名前の問題は別 |
| ハイライト 3 以上は独自方式、4〜6 は拡張 | `:1097-1385`、`:1692-1720` | 3〜9 は `recover_highlights` の強さ | 3＝独自の復元、4〜6＝マイクロコントラスト／トーンマップ付き | 研究中の領域 |
| 色空間 6 が ACEScg（AP1） | `constants.py:20`、`camera_matrices.cpp` | rawpy の 6 は ACES（AP0） | AP1 の行列 | 名前で明示されている |
| 追加段（横・軸上色収差、defringe） | `:1783-1830` | なし | 既定で無効 | — |
| `dcraw_process` へのフォールバック無効 | `:2644-2661` | — | 失敗時はエラー | 「テスト用」とコメント |
| 黒レベル処理 | `:224-401`、`:403-493` | `adjust_bl` / `subtract_black_internal` | 読み比べて同等（ユーザー指定、2×2 パターン、Fuji RAF DNG、共通部分の移動） | 問題なし |
| カメラ WB の係数計算 | `:748-796` | `white[8][8]`、`as_shot_wb_applied`、Nikon sRAW | 同じ | 問題なし |
| Fuji ハニカムのコピーと回転 | `:2394-2450`、`:1724-1777` | `copy_fuji_uncropped` / `fuji_rotate` | 移植済み | 21 の `shrink` を除き同等 |

## 4. ハイライト復元と色への影響のまとめ

- **色**: 1（無彩色が青寄りになる行列）と 10（行列なしで出る機種）が全出力に効く。Lightroom より黄色味が少なく見える差の一部は 1 が原因の可能性がある（仮説。Lightroom との比較では未検証）。
- **飽和の判定**: 3・4 により、飽和の基準が「WB 後の最大値」に引きずられる。5 は飽和した G2 サイトを最大 ±1% 動かす。デモザイク前のサイト単位で段 1 を作る場合、**green matching を外し、チャンネル別の飽和値を WB 前に確定する**のが前提になる。
- **白飛びの色**: 2 により、復元を使わない既定モードではピンクになる。復元モードの評価で「方式なし」と比べるとき、比較対象そのものが LibRaw の Clip と違う。
- **デモザイク**: 13 は Bayer の明るい領域で補間方式が切り替わるしきい値がずれている疑い。葉の格子の消失など G 飽和付近の症状と関係しうる（未検証）。

## 5. 推奨する順序

1. 見た目を変えない修正: 8（Rec2020）、9（Phase One / Leaf）、12（残るパラメータ）、23、6 のうち `user_wb` の受け渡し。
2. green matching の既定無効化（5）と `adjust_maximum` の位置と単位の修正（3・4）。段 1 を RAW サイト単位へ移す作業の前提。
3. **ユーザー確認が要るもの**（全出力の見た目が変わる）: 1・10（色行列）、2（Clip の白飛び）、7（ガンマ）、11（回転）、17（half_size）、6 のうち既定 WB の変更。これまでの目視判定はすべて 1 の青寄りの行列の上で行われているので、直すなら判定のやり直し範囲を先に決める。
4. 15・16（効かない引数、名前と違うデモザイク）は、実装か明示的なエラーかを決める。

## 6. 未確認の点

- 11（回転）、13（AMaZE）、14（自動 WB）、19（モザイクでない RAW）は実行していない。
- Metal 経路は実行していない。CPU との差はガンマの式（7）だけコードで確認した。Metal の WB、色変換、デモザイクの中身は読んでいない。
- rawpy 本体との数値比較はしていない。LibRaw の動作はソースの読み取りによる。
- 実行は 2026-06-14 ビルドの `.so` による。現在のソースと食い違っていれば結果が変わるが、ログの値（XYZ の (0.996, 1.003, 1.322) など）は現ソースからの手計算と一致した。
