# LoCA 固定近傍支持監査 v0.1.0

ShadeWave をカレントディレクトリにして `pixi run python /Users/uniuyuni/Prototype/highlight-council-loca-support-20261115/loca_support_audit.py` を実行。manifest.json は5ケースと定義、入力・スクリプトのSHA-256を検証前に記録し、結果の results.json には事後hash一致とfixture・独立scalar再計算を記録する。再実行はこのフォルダのmanifest・resultsを上書きする。

元の全画面由来ROIの before から highlight を列挙し、rb_added 固定近傍を参照。2pxのROI端を除く。実写閾値は同じ元画像の results.json global、合成は元の監査スクリプトに固定された0.5。LoCA gateと5×5の比は元 ablation.cpp を再現。比はfloat32、重み積算はfloat64。ratio取得は実測CFA信頼度を意味しない。取得失敗の比1による旧目標Gと現Gとの差は、補正量でもskip後の値でもない。取得時の差は旧目標G−下限を除いた目標Gで、上限は共通。いずれもalpha前。

入力のraw再デコード、グローバル比の再計算、実際のLoCA適用や補正、後段評価はしていない。固定近傍はin-placeの走査・伝播を再現せず、全画面適用や実写画質・真陽性の実証ではない。入力は一切変更しない。
