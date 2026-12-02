# ハイライト復元：公開実装の直接調査（2026-11-13）

対象は darktable 5.6.1（タグ日 2026-08-26、commit `03179f8e080aa9cedebfe14b098b7ba88940a292`）と RawTherapee 5.13（タグ日 2026-07-25、commit `1924179107995b01b73cdc7f4fe91e44fc8227a7`）。以下は公開コードから読める処理と公式説明であり、同一 RAW による性能比較ではない。カメラ JPEG の非公開処理も推定できない。

## 1. 境界を滑らかにするため、有効画素も変わり得る

darktable guided laplacians は Bayer の近傍から補間 RGB とチャンネル別・全体クリップマスクを作り、マスクを box mean でぼかしてから縮小する。最終的に拡大した復元値と入力 RAW photosite を、ぼかした全体マスクで混合し再モザイクする。従って、検出境界の外側や生きているチャンネルも影響を受け得る。これは境界連続性を目的とする実装上の仕組みであり、あらゆる画像で境界の連続性を数学的に保証するとは言えない。[マスクと最終合成](https://github.com/darktable-org/darktable/blob/03179f8e080aa9cedebfe14b098b7ba88940a292/src/iop/hlreconstruct/laplacian.c#L645-L669)、[合成式](https://github.com/darktable-org/darktable/blob/03179f8e080aa9cedebfe14b098b7ba88940a292/src/iop/hlreconstruct/laplacian.c#L180-L198)。

多重スケールの高周波で近傍分散が最大の RGB チャンネルをガイドに選び、局所回帰で各チャンネルの細部を推定する。R が残り G/B が飽和した場面では R の構造を利用できる可能性があるが、R が必ず選ばれるわけではない。RGB と比率／ノルムの再構築を反復し、周辺から勾配を伝える。[ガイド選択と回帰](https://github.com/darktable-org/darktable/blob/03179f8e080aa9cedebfe14b098b7ba88940a292/src/iop/hlreconstruct/laplacian.c#L265-L315)。[公式マニュアル](https://darktable-org.github.io/dtdocs/en/module-reference/processing-modules/highlight-reconstruction/)は最大の滑らかさを狙う設計とし、Bayer 限定、スポット光・鏡面反射中心と説明する。

## 2. 生存チャンネルと近傍色の使い方は実装ごとに異なる

RawTherapee Color Propagation は周辺から複数方向に色を伝播し、候補色を推定色相との近さで重み付けする。[候補の混合](https://github.com/RawTherapee/RawTherapee/blob/1924179107995b01b73cdc7f4fe91e44fc8227a7/rtengine/hilite_recon.cc#L1052-L1107)。R のみ生存して G/B がクリップした場合、G と B それぞれを、R の実測値と伝播した色比から推定し、元の飽和值より低くしない。全チャンネル飽和は色候補を所定輝度へスケールするため、その内部の元輝度は観測されていない。[出力式](https://github.com/RawTherapee/RawTherapee/blob/1924179107995b01b73cdc7f4fe91e44fc8227a7/rtengine/hilite_recon.cc#L1109-L1143)。

ただしその直後に輝度上限を超えれば RGB 全体を縮小するため、生存 R の値が常に保存されるわけではない。任意の blur 使用時は guided filter でマスクを滑らかにし、補間した RGB を混合するため、周辺の未クリップ画素も変わり得る。[輝度制限と混合](https://github.com/RawTherapee/RawTherapee/blob/1924179107995b01b73cdc7f4fe91e44fc8227a7/rtengine/hilite_recon.cc#L1145-L1218)。

対照的に darktable inpaint opposed は色ごとにクリップ領域を少し膨張し、隣接する適度に明るい未クリップ photosite の対向チャンネルとの差を全体集約し、飽和値に基準値＋平均差を使う。未クリップ photosite は保持する。[近傍と平均](https://github.com/darktable-org/darktable/blob/03179f8e080aa9cedebfe14b098b7ba88940a292/src/iop/hlreconstruct/opposed.c#L295-L339)、[出力](https://github.com/darktable-org/darktable/blob/03179f8e080aa9cedebfe14b098b7ba88940a292/src/iop/hlreconstruct/opposed.c#L360-L405)。RawTherapee の同名モードも膨張マスクの未クリップ色差平均を用いクリップ値を置換するが、こちらは WB に依存する係数を使った RGB で処理する。[RT opposed](https://github.com/RawTherapee/RawTherapee/blob/1924179107995b01b73cdc7f4fe91e44fc8227a7/rtengine/hilite_recon.cc#L1348-L1383)、[推定と出力](https://github.com/RawTherapee/RawTherapee/blob/1924179107995b01b73cdc7f4fe91e44fc8227a7/rtengine/hilite_recon.cc#L1518-L1587)。これらのハードな判定自体は、境界の滑らかさを保証しない。

## 3. 境界の参照色選択と全飽和部分は別問題

darktable segmentation は各色面で飽和領域を分割し、周辺の未飽和部分から局所的に滑らかな候補を選ぶ。対向色平均との差を cube root 空間で移植して、飽和した photosite を復元する。全色飽和領域では境界勾配と距離を使い、ぼかしと sigmoid の境界抑制を適用する。[アルゴリズム説明](https://github.com/darktable-org/darktable/blob/03179f8e080aa9cedebfe14b098b7ba88940a292/src/iop/hlreconstruct/segbased.c#L33-L78)、[部分飽和の出力](https://github.com/darktable-org/darktable/blob/03179f8e080aa9cedebfe14b098b7ba88940a292/src/iop/hlreconstruct/segbased.c#L593-L614)、[全飽和部分](https://github.com/darktable-org/darktable/blob/03179f8e080aa9cedebfe14b098b7ba88940a292/src/iop/hlreconstruct/segbased.c#L658-L696)。

夕焼けのように色が連続的に変わる場面で、単一候補や広い伝播範囲が正しいという保証はない。公式説明も隣接する別の色の混入、広い半径による別色の侵入、領域のまとめ過ぎに注意し、全飽和復元はもっともらしい見かけだと明記する。[公式マニュアル](https://darktable-org.github.io/dtdocs/en/module-reference/processing-modules/highlight-reconstruction/)。

## 4. 彩度・白への遷移は復元とは別の設計軸

RawTherapee の dcraw 由来 Blend は部分的に画素を opponent 成分に変換して彩度を減らし、輝度に応じた混合と高輝度でのさらなる無彩色化を行う。実際にクリップしていないチャンネルも変更され得る。ソース自体はグレー化への副作用を明記する。[Blend](https://github.com/RawTherapee/RawTherapee/blob/1924179107995b01b73cdc7f4fe91e44fc8227a7/rtengine/rawimagesource.cc#L3671-L3800)。

darktable の早期 RAW 復元は入力色プロファイルと色順応の前にあり、そこで白を確定しない。後段の filmic 再構成では色を使った伝播と無彩色化が可能と説明される。[公式マニュアル](https://darktable-org.github.io/dtdocs/en/module-reference/processing-modules/highlight-reconstruction/)。色推定・白へのロールオフ・輝度トーンマッピングは別の操作であり、共通輝度カーブだけで色相やクリップ境界が自動的に直ると結論できない。

## 残る検証課題

- 同じ RAW と同程度の露出・WB・トーン表示で各方式を比較し、境界を横切る線形 RGB と表示後の色相／明度の勾配を測る。RAW クリップ分類の急変は観測値自体の不連続を意味しない。
- R のみ生存した領域で、局所的な色比・勾配の延長と広域平均のどちらが夕焼けの実測外縁に沿うか。色の異なる隣接物の混入も確認する。
- 有効画素をどこまで動かすと継ぎ目が減り、色や明るさの損失が許容範囲を超えるか。部分飽和と全飽和で別々に測る。
- センサー近傍の再構成と色順応後の彩度・白への遷移を分け、HDR 出力を含め、輝度圧縮の前後で色相・階調を比較する。
