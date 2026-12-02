# LoCA 小前向き対照 v0.1.0

線形RGBの無彩色・マゼンタ各1縦エッジを、全色σ1の共通Gaussian、R/B σ2・G σ1の色別Gaussianの計4例で検証。これらのPSFは任意の未校正仮定で、実カメラの光学像や色収差の再現とはしない。白1にクリップしたX-Trans CFAを既存CPUデモザイクへ通す。LibRaw `COLOR(y,x)` を小helperで直接取得し、demosaic wrapperと同じ第4色→G変換を使う。X-T5 RAWはデモザイク用カメラ設定とCFA取得に用い、RAW画像再デコードはしない。

`manifest.json` に実行前の条件と入力hash、`ledger.json` にfixture・全例の状態・CFA各色残差・位相別評価・coverage・前後hash一致を記録。各 `*.npz` は元scene、共通σ1理想色、各色σのclip前sensor RGB、CFA/clip/valid/before、各政策phase2/3/finalを保持。色方向・Y/G誤差は共通σ1理想参照とsensor参照に分ける。評価は固定x80:112・y12:180から理想参照の全色飽和を除く。sensor側の全色飽和やsampled CFA飽和は別記する。clip前sensor RGBは仮定された観測側の参照であり実際の測定ではない。

`comparison.png` は中央48×48の理想・sensor・before・legacy final・both finalを各4倍、固定−2EVで並べる。理想とsensorはclip前でHDRを含み、before以降はクリップされたRAWから生成するため、画像の差をLoCAだけに帰属しない。LoCAの追加効果はphase2→phase3差で見る。finalは各政策に共通headroom/G保持/24px色場を適用。負値/HDR no-opはbridgeのみの検査。fixtureは共通PSF無彩色のRGB一致とCFA sample/clipの手計算を含む。

再現：ShadeWaveをcwdに `pixi run python /Users/uniuyuni/Prototype/highlight-loca-forward-20261117/run.py`。出力は上書きされる。固定した4例以外の探索、ノイズ、実写正解、物理PSF校正、製品採用を含まない。
