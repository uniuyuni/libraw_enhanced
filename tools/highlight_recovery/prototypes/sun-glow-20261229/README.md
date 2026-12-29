# sun glow（太陽を明るくする処理）を今の復元（PD、0.19.0）につなぐ試作

- 日付：2026-12-29。設計：`docs/highlight-recovery/sun_option_design.md`（17.4 節が最新）、暖色の柔らかい芯は 12/15 の案 B（V8）。
- `hl_core.py`・`hl_sunopt.py`・`sun_locate.py`・`sun_exif.py`：12/11〜15 の試作の写し（計算は変えていない）。元は `<prototype-dir>/highlight-daily-20261202/adopted/`。
- `sun_glow.py`：段 2・3 の入口。`run_v7.py` の S7 と `run_v8.py` の S8（core=soft）の差し替えをまとめた。段 1 は製品の V1 を使う。
- `run_photo.py`：1 枚を製品で現像（CPU）→ V1 に sun glow → 倍率色収差・デフリンジ・行列・自動露出・肩を ShadeWave と同じ関数で掛けて比べる。
- 出力：`<prototype-dir>/libraw_enhanced/sun-glow-20261229/`（作り直せる）。
- 実行：`SHADEWAVE_ROOT=<shadewave-dir> <shadewave-dir>/.pixi/envs/default/bin/python run_photo.py _DSF3204`

製品版は `core/sun_glow.cpp`。この試作は数式の参照（`tests/v10l/test_sun_glow.py` と `compare_cpp.py` が比べる）。
