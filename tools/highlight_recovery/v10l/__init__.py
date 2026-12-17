"""RAW ハイライト復元 V10L（デモザイク前の段 1 から V1 まで）の C++ 実装用の、固定した Python 参照。

設計書：docs/highlight-recovery/predemosaic_stage1_design_v10l.md
試作の正本：~/Prototype/highlight-daily-20261202/adopted/site/hl_site.py（定数・式は試作が正）。
  plateau.py … 可視範囲だけで動く plateau（5.1）と s_k（sat_levels）
  ref.py     … V10L 経路に分岐を固定した純粋関数（グローバル状態なし）
"""
